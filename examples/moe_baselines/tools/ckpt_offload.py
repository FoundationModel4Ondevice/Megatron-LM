#!/usr/bin/env python3
"""체크포인트 S3 이관(tools/prune_ckpt.py 의 자동 삭제를 대체). 표준 라이브러리 + 호스트의 aws cli 만 쓴다.

  ckpt_offload.py <ckpt_dir> <s3_prefix> [--keep-latest 2] [--marker-dir DIR] [--upload-timeout S] [--list-timeout S]
                  [--max-seconds S] [--fail-threshold 3] [--dry-run]

  <s3_prefix> 예: s3://sr-gpu-data-bucket/AI-LMM/moe-baselines/checkpoints/<RUN_NAME>  ->  <s3_prefix>/iter_XXXXXXX/...

한 번 실행(pass)에 하는 일:
  1) 저장이 끝난 iter(= latest_checkpointed_iteration.txt 이하; 트래커는 저장이 끝난 뒤 갱신되므로 저장 중인 디렉터리는
     항상 트래커보다 크다)를 오래된 것부터 전부 올린다: `aws s3 cp --recursive`(sync 아님: 같은 RUN_NAME 의 예전 런이 남긴
     같은 이름·크기의 객체를 믿지 않으려고 항상 다시 올린다).
  2) 검증: list-objects-v2 로 그 iter 접두어 아래 키 -> 크기 표를 받아 로컬(하위 폴더 포함)과 키 집합·크기가 모두 같아야 한다
     (객체 수·바이트 합도 같아짐; 원격에만 있는 키도 불일치). 통과하면 마커 <marker_dir>/iter_XXXXXXX.json 을 남긴다
     (로컬 파일마다 크기·mtime 을 기록: 나중에 같은 iter 가 다시 저장되면 마커가 무효가 되어 다시 올린다).
  3) 로컬 삭제는 "마커가 지금의 로컬과 맞음 AND 삭제 직전 S3 재검증 통과 AND 트래커 미만 AND 최신 KEEP_LATEST 개가 아님" 일 때만.
     iter_XXXXXXX -> iter_XXXXXXX.offload-deleting 으로 이름을 바꾼 뒤 지운다(중간에 끊기면 다음 pass 가 마저 지운다).
  aws 오류·시간 초과·검증 실패·aws 없음은 로그만 남기고 그 iter 는 절대 지우지 않는다(종료코드 1; 런처는 무시한다).
  트래커가 없거나 정수가 아니면 아무것도 안 한다. 여러 pass 가 겹치지 않게 <marker_dir>/.lock 을 flock 하고, 트래커·디렉터리
  목록도 잠금 안에서 읽는다.
  --max-seconds: pass 전체 마감(런처의 마지막 pass 용). aws 호출마다 남은 시간만 주고, 마감 뒤에는 새 iter 를 시작하지 않는다.
    못 올린 것은 로컬에 남아 다음 잡의 루프가 올린다.
  실패한 pass 마다 [OFFLOAD-FAILING] 줄을 찍고, 연속 --fail-threshold(기본 3)번 실패하면 <marker_dir>/STATUS 에 실패 내용과
    아직 안 올라간 iter 를 쓴다. 성공한 pass 가 STATUS 와 연속 실패 수(<marker_dir>/fail_count)를 지운다.
  검증은 키·크기만 본다(내용 무결성은 aws cli 의 요청별 MD5/CRC 검사에 맡긴다).
"""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TRACKER = "latest_checkpointed_iteration.txt"
ITER_RE = re.compile(r"^iter_(\d{7})$")
DELETING = ".offload-deleting"
DEFAULT_AWS_CONFIG = "/groups/AI-LMM/users/taehwak.kwon/data/fineweb-edu-prep/aws_s3.cfg"


DEADLINE = None   # time.monotonic() 기준 pass 마감(--max-seconds)


def remaining(timeout):
    if DEADLINE is None:
        return timeout
    left = DEADLINE - time.monotonic()
    if left <= 0:
        raise AwsError("pass 마감(--max-seconds) 지남 — 남은 것은 로컬에 두고 다음 pass 로")
    return min(timeout, left)


def log(msg):
    print(f"[offload {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class AwsError(Exception):
    pass


def read_tracker(ckpt_dir: Path):
    try:
        text = (ckpt_dir / TRACKER).read_text().strip()
    except OSError:
        return None
    return int(text) if re.fullmatch(r"\d+", text) else None   # 'release' 등은 None


def manifest(d: Path):
    """{상대경로: [크기, mtime_ns]} — 하위 폴더 포함 파일만."""
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            p = Path(root) / f
            st = p.stat()
            out[str(p.relative_to(d))] = [st.st_size, st.st_mtime_ns]
    return out


def split_s3(uri):
    m = re.fullmatch(r"s3://([^/]+)/(.*)", uri)
    if not m:
        raise ValueError(uri)
    return m.group(1), m.group(2)


def aws(args, timeout):
    exe = shutil.which("aws")
    if exe is None:
        raise AwsError("aws cli 없음(PATH) — 컨테이너 안이면 정상: 이관은 배치 노드(호스트)에서만 된다")
    env = dict(os.environ)
    env.setdefault("AWS_CONFIG_FILE", DEFAULT_AWS_CONFIG)
    timeout = remaining(timeout)
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise AwsError(f"aws {args[0]} {args[1]} 시간 초과({timeout:.0f}s)")
    if r.returncode != 0:
        raise AwsError(f"aws {args[0]} {args[1]} rc={r.returncode}: {(r.stderr or r.stdout).strip()[-500:]}")
    return r.stdout


def remote_sizes(iter_uri, timeout):
    bucket, key = split_s3(iter_uri)
    out = aws(["s3api", "list-objects-v2", "--bucket", bucket, "--prefix", key, "--output", "json"], timeout)
    contents = json.loads(out).get("Contents", []) if out.strip() else []
    return {c["Key"][len(key):]: int(c["Size"]) for c in contents}


def verify(local_man, iter_uri, timeout):
    """(ok, 설명). 키 집합과 키별 크기가 모두 같아야 ok."""
    rem = remote_sizes(iter_uri, timeout)
    loc = {k: v[0] for k, v in local_man.items()}
    desc = (f"local {len(loc)} files {sum(loc.values()):,} B / s3 {len(rem)} objects {sum(rem.values()):,} B")
    if rem == loc:
        return True, desc
    missing = sorted(set(loc) - set(rem))[:3]
    extra = sorted(set(rem) - set(loc))[:3]
    size = sorted(k for k in set(loc) & set(rem) if loc[k] != rem[k])[:3]
    return False, f"{desc}; missing {missing} extra {extra} size-mismatch {size}"


def marker_ok(marker: Path, man):
    try:
        return json.loads(marker.read_text()).get("files") == man
    except (OSError, ValueError):
        return False


def upload(d: Path, iter_uri, marker: Path, a):
    man = manifest(d)
    if not man:
        raise AwsError(f"{d.name}: 빈 디렉터리 — 올리지 않음")
    log(f"upload {d} -> {iter_uri} ({len(man)} files, {sum(v[0] for v in man.values()):,} B)")
    aws(["s3", "cp", "--recursive", "--only-show-errors", str(d), iter_uri], a.upload_timeout)
    ok, desc = verify(man, iter_uri, a.list_timeout)
    if not ok:
        raise AwsError(f"{d.name}: 검증 실패 — {desc}")
    if manifest(d) != man:
        raise AwsError(f"{d.name}: 업로드 중 로컬이 바뀜 — 마커 안 남김")
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps({"s3": iter_uri, "nfiles": len(man), "nbytes": sum(v[0] for v in man.values()),
                               "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": man}))
    os.replace(tmp, marker)
    log(f"verified {d.name}: {desc}")


def run_pass(a, marker_dir: Path):
    """(rc, 실패한 iter 이름 목록). 잠금을 잡은 뒤 호출된다."""
    ck = a.ckpt_dir
    tracker = read_tracker(ck)
    if tracker is None or not ck.is_dir():
        return 0, []
    prefix = a.s3_prefix.rstrip("/")
    iters = sorted(int(m.group(1)) for d in ck.iterdir()
                   if d.is_dir() and not d.is_symlink() and (m := ITER_RE.match(d.name)))
    eligible = [i for i in iters if i <= tracker]                 # 저장이 끝난 것
    keep = set(eligible[-a.keep_latest:] if a.keep_latest > 0 else []) | {tracker}
    delete = [i for i in eligible if i < tracker and i not in keep]
    if a.dry_run:
        log(f"dry-run: tracker {tracker}, upload candidates {eligible}, delete-if-verified {delete}")
        return 0, []
    failed = []
    # 지난 pass 가 지우다 끊긴 것(이름 바꾼 뒤 = 이미 검증·마커 완료) 마저 지움
    for d in ck.iterdir():
        if d.is_dir() and d.name.endswith(DELETING):
            log(f"finish delete {d}")
            shutil.rmtree(d, ignore_errors=True)
    for i in eligible:
        d, name = ck / f"iter_{i:07d}", f"iter_{i:07d}"
        iter_uri, marker = f"{prefix}/{name}/", marker_dir / f"{name}.json"
        try:
            fresh = marker_ok(marker, manifest(d))
            if fresh and i in delete:           # 지우기 직전에는 S3 를 다시 본다
                fresh, desc = verify(manifest(d), iter_uri, a.list_timeout)
                if not fresh:
                    log(f"{name}: 마커는 있지만 S3 재검증 실패({desc}) — 다시 올린다")
            if not fresh:
                upload(d, iter_uri, marker, a)
            if i in delete:
                gone = ck / f"{name}{DELETING}"
                os.rename(d, gone)
                shutil.rmtree(gone)
                log(f"deleted local {d} (on S3: {iter_uri})")
        except (AwsError, OSError, ValueError) as e:
            failed.append(f"{name} ({str(e)[:200]})")
            log(f"[ERROR] {name}: {e} — 로컬은 그대로 둔다")
    return (1 if failed else 0), failed


def record(marker_dir: Path, rc, failed, why, threshold):
    """연속 실패 수·STATUS 관리. 실패한 pass 마다 [OFFLOAD-FAILING] 을 찍는다."""
    count_f, status = marker_dir / "fail_count", marker_dir / "STATUS"
    if rc == 0:
        count_f.unlink(missing_ok=True)
        status.unlink(missing_ok=True)
        return
    try:
        n = int(count_f.read_text()) + 1
    except (OSError, ValueError):
        n = 1
    count_f.write_text(str(n))
    msg = f"{n} consecutive failed offload passes; kept local, not verified on S3: {'; '.join(failed) or why}"
    log(f"[OFFLOAD-FAILING] {msg}")
    if n >= threshold:
        status.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {msg}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt_dir", type=Path)
    ap.add_argument("s3_prefix")
    ap.add_argument("--keep-latest", type=int, default=2)
    ap.add_argument("--marker-dir", type=Path, default=None, help="기본 <ckpt_dir>/../s3_offload")
    ap.add_argument("--upload-timeout", type=float, default=4 * 3600)
    ap.add_argument("--list-timeout", type=float, default=600)
    ap.add_argument("--max-seconds", type=float, default=None, help="pass 전체 마감(초)")
    ap.add_argument("--fail-threshold", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"s3://[^/]+/.*[^/]", a.s3_prefix.rstrip("/")):
        ap.error(f"s3_prefix 는 s3://<bucket>/<prefix> 여야 한다: {a.s3_prefix}")
    global DEADLINE
    DEADLINE = None if a.max_seconds is None else time.monotonic() + a.max_seconds
    marker_dir = a.marker_dir or a.ckpt_dir.parent / "s3_offload"
    try:
        marker_dir.mkdir(parents=True, exist_ok=True)
        with open(marker_dir / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                rc, failed = run_pass(a, marker_dir)
                why = ""
            except Exception as e:   # 어떤 오류도 삭제로 이어지지 않는다(삭제는 검증 뒤에만 일어남); 로그만
                log(f"[ERROR] {type(e).__name__}: {e}")
                rc, failed, why = 1, [], f"{type(e).__name__}: {e}"
            if not a.dry_run:
                record(marker_dir, rc, failed, why, a.fail_threshold)
            return rc
    except Exception as e:
        log(f"[ERROR] [OFFLOAD-FAILING] {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
