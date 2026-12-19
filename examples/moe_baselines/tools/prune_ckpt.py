#!/usr/bin/env python3
"""체크포인트 정리: <ckpt_dir>/iter_XXXXXXX 중 오래된 것을 지운다 (표준 라이브러리만 사용).

보존: (1) latest_checkpointed_iteration.txt 가 가리키는 iter, (2) 그 iter 이하 중 최신 KEEP_LATEST(기본 2)개,
      (3) KEEP_EVERY(기본 10000)의 배수 iter.
삭제 대상은 트래커 iter *미만*인 것만이다. 저장 중인 디렉터리(트래커는 저장이 끝난 뒤에 갱신되므로 트래커보다 큼)와
형식이 다른 이름은 건드리지 않는다. 트래커가 없거나 정수가 아니면 아무것도 지우지 않는다.

  prune_ckpt.py <ckpt_dir> [--keep-latest 2] [--keep-every 10000] [--dry-run]
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

TRACKER = "latest_checkpointed_iteration.txt"
ITER_RE = re.compile(r"^iter_(\d{7})$")


def read_tracker(ckpt_dir: Path):
    try:
        text = (ckpt_dir / TRACKER).read_text().strip()
    except OSError:
        return None
    return int(text) if re.fullmatch(r"\d+", text) else None   # 'release' 등은 None


def plan(ckpt_dir: Path, keep_latest: int = 2, keep_every: int = 10000):
    """(삭제할 iter 목록, 남길 iter 목록). 트래커가 없으면 ([], [])."""
    tracker = read_tracker(ckpt_dir)
    if tracker is None or not ckpt_dir.is_dir():
        return [], []
    iters = sorted(
        int(m.group(1)) for d in ckpt_dir.iterdir()
        if d.is_dir() and not d.is_symlink() and (m := ITER_RE.match(d.name))
    )
    eligible = [i for i in iters if i <= tracker]        # 저장이 끝난 것
    keep = set(eligible[-keep_latest:]) | {tracker}
    if keep_every > 0:
        keep |= {i for i in eligible if i % keep_every == 0}
    delete = [i for i in eligible if i < tracker and i not in keep]
    return delete, sorted(keep | {i for i in iters if i > tracker})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt_dir", type=Path)
    ap.add_argument("--keep-latest", type=int, default=2)
    ap.add_argument("--keep-every", type=int, default=10000)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    delete, keep = plan(a.ckpt_dir, a.keep_latest, a.keep_every)
    for i in delete:
        d = a.ckpt_dir / f"iter_{i:07d}"
        print(f"[prune] {'would delete' if a.dry_run else 'delete'} {d}", flush=True)
        if not a.dry_run:
            shutil.rmtree(d, ignore_errors=True)
    if delete or a.dry_run:
        print(f"[prune] keep {keep}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
