#!/bin/bash
# =============================================================================================
# 학습 데이터(Megatron .bin/.idx 목록)를 S3 에서 aws cli 로 직접 이 노드의 NVMe 로 복사하고, NVMe 경로로 바꾼 목록을 쓴다.
# 노드마다 한 번, 컨테이너 밖(호스트: aws·python3·flock 필요)에서 돈다(launch.sh 가 srun --ntasks-per-node 1 로 부름).
# /s3 FUSE 는 쓰지 않는다(aisystem 노드는 권한 거부): 목록·크기·내용 모두 S3 API 로 본다.
#
#   stage_sim.sh SRC_LIST DST_DIR     복사 + DST_DIR/sim.tsv 작성
#   stage_sim.sh --check SRC_LIST     복사 없이 목록 형식과 모든 .bin/.idx 객체가 S3 에 있는지만 본다(launch.sh 사전 점검용)
#
#   SRC_LIST : "가중치 prefix 가중치 prefix ..." 목록(공백 구분). s3://<bucket>/<key> 이거나 FUSE 경로 $S3_FUSE_ROOT/<key>
#              (= s3://$S3_BUCKET/<key>, 기본 /s3 -> sr-gpu-data-bucket). prefix 도 같은 형식이고 목록이 있는 폴더 아래여야 한다.
#              기본 사용: /s3/AI-LMM/fineweb-edu/llama32-simbatch350/sim.s3.tsv (68 클러스터, 약 1.27 TB)
#   DST_DIR  : NVMe 폴더. 목록 폴더 기준 상대 경로를 그대로 따라 복사하고(sim/c0000/data.bin ...), 목록은 DST_DIR/sim.tsv.
#              가중치 글자와 순서는 원본 목록 그대로 둔다(같은 blend). prefix 만 DST_DIR 아래로 바뀐다.
#
#   - 이미 같은 크기로 있는 파일은 건너뛴다(재시작·재개 때 0초에 가깝다). 받을 때는 <파일>.partial 로 받아 크기를 맞춘 뒤 mv.
#   - 같은 노드의 여러 잡은 DST_DIR/.lock 의 flock 으로 차례로 돈다. 잠금을 잡은 뒤 이전에 죽은 잡의 *.partial* 를 지운다.
#   - 복사 전에 NVMe 여유 공간(STAGE_RESERVE_GB 만큼 남김)을 확인하고, 원본 객체가 하나라도 없으면 받지 않고 실패한다.
#   - 실패한 파일은 STAGE_RETRIES(기본 3)번까지 다시 받는다. 끝나면 모든 파일 크기를 S3 목록 크기와 대조하고,
#     하나라도 다르면 rc 1 + DST_DIR/sim.tsv 삭제(학습이 시작되지 않게). 내용 무결성은 aws cli 의 전송 검사에 맡긴다.
#   - 시간 한도: 전체 STAGE_TIMEOUT 초(기본 3600; 넘으면 aws 까지 프로세스 그룹째 죽이고 rc 124), 잠금 대기
#     STAGE_LOCK_TIMEOUT 초(기본 1800; 넘으면 rc 1). 받을 파일이 있으면 복사 전에 DST_DIR/sim.tsv 를 지우므로
#     중간에 끝나도(시간 초과 포함) 목록은 남지 않는다.
#   손잡이: PARALLEL(동시 파일 수, 기본 32), STAGE_AWS_CONFIG(기본 research/runs/tools/aws_fast.cfg: 파일당
#     max_concurrent_requests 64, chunk 64MB — 이 스크립트 안에서만 AWS_CONFIG_FILE 로 쓴다), S3_BUCKET, S3_FUSE_ROOT.
#   실측(aisystem node-17, aws-cli 1.42, /opt/dlami/nvme ext4, 12-20): 전체 1.36 TB(=1.24 TiB) 136 파일을 PARALLEL 32 로
#     433 s(평균 3.14 GB/s, 이후 sync 81 s). 처음 1분은 S3 에서 6~8 GB/s 로 받다가 page cache 의 dirty 한도(약 400 GB)에
#     닿으면 NVMe writeback 속도(약 2.6 GB/s)에 묶인다 — 그래서 PARALLEL 16/24/32/48 차이는 크지 않다. 이미 받았으면 약 4 s.
# =============================================================================================
set -euo pipefail
# 전체 시간 한도: 자기 자신을 timeout 아래에서 다시 띄운다. GNU timeout 은 프로세스 그룹째(xargs·aws 포함) 신호를 보낸다.
if [ -z "${_STAGE_TIMED:-}" ]; then
  T=${STAGE_TIMEOUT:-3600}
  rc=0; _STAGE_TIMED=1 timeout -k 30 "$T" bash "$0" "$@" || rc=$?
  [ $rc = 124 ] || [ $rc = 137 ] && echo "[stage] $(hostname -s) ERROR: STAGE_TIMEOUT ${T}s 초과 — 중단(목록 없음)" >&2
  exit $rc
fi
CHECK=0; [ "${1:-}" = --check ] && { CHECK=1; shift; }
{ [ $CHECK = 1 ] && [ $# = 1 ]; } || { [ $CHECK = 0 ] && [ $# = 2 ]; } \
  || { echo "usage: stage_sim.sh SRC_LIST DST_DIR | stage_sim.sh --check SRC_LIST" >&2; exit 2; }
SRC_LIST=$1 DST=${2:-}
P=${PARALLEL:-32}
RETRIES=${STAGE_RETRIES:-3}
RESERVE=$(( ${STAGE_RESERVE_GB:-50} * 1000000000 ))
S3_BUCKET=${S3_BUCKET:-sr-gpu-data-bucket}
S3_FUSE_ROOT=${S3_FUSE_ROOT:-/s3}
export AWS_CONFIG_FILE=${STAGE_AWS_CONFIG:-/groups/AI-LMM/users/taehwak.kwon/research/runs/tools/aws_fast.cfg}
H=$(hostname -s)
die() { echo "[stage] $H ERROR: $*" >&2; exit 1; }
retry() { local a; for ((a = 1; a <= RETRIES; a++)); do "$@" && return 0; [ $a = "$RETRIES" ] || sleep $a; done; return 1; }
command -v aws > /dev/null || die "aws cli 없음(PATH) — 컨테이너 밖 호스트에서 돌려야 한다"
[ -f "$AWS_CONFIG_FILE" ] || die "aws 설정 없음: $AWS_CONFIG_FILE (STAGE_AWS_CONFIG)"

to_uri() {   # FUSE 경로 또는 s3:// -> s3://
  case "$1" in
    s3://*) echo "$1" ;;
    "$S3_FUSE_ROOT"/*) echo "s3://$S3_BUCKET/${1#"$S3_FUSE_ROOT"/}" ;;
    *) return 1 ;;
  esac
}
LIST_URI=$(to_uri "$SRC_LIST") || die "S3 경로로 바꿀 수 없는 목록: $SRC_LIST (s3://... 또는 $S3_FUSE_ROOT/...)"
ROOT_URI=${LIST_URI%/*}                     # s3://bucket/a/b
BUCKET=${ROOT_URI#s3://}; BUCKET=${BUCKET%%/*}
ROOT_KEY=${ROOT_URI#s3://"$BUCKET"/}

W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
retry aws s3 cp --only-show-errors "$LIST_URI" "$W/list" || die "목록 받기 실패: $LIST_URI"

# 목록 -> 가중치(글자 그대로)·상대 prefix
mapfile -t TOKS < <(tr -s ' \t\r' '\n\n\n' < "$W/list" | sed '/^$/d')
[ ${#TOKS[@]} -gt 0 ] && [ $(( ${#TOKS[@]} % 2 )) = 0 ] || die "목록 형식 오류(가중치 prefix 쌍이 아님): $SRC_LIST"
WEIGHTS=(); RELS=(); FILES=()
for ((i = 0; i < ${#TOKS[@]}; i += 2)); do
  w=${TOKS[$i]}; p=${TOKS[$((i + 1))]}
  [[ $w =~ ^[0-9.eE+-]+$ ]] || die "가중치가 숫자가 아님: $w"
  u=$(to_uri "$p") || die "prefix 를 S3 경로로 바꿀 수 없음: $p"
  case "$u" in "$ROOT_URI"/*) ;; *) die "prefix 가 목록 폴더($ROOT_URI) 아래가 아님: $p" ;; esac
  r=${u#"$ROOT_URI"/}
  WEIGHTS+=("$w"); RELS+=("$r"); FILES+=("$r.idx" "$r.bin")
done

# S3 객체 크기(한 번의 list 호출, aws cli 가 페이지를 이어 준다)
list_objs() { aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$ROOT_KEY/" --output json > "$W/objs.json"; }
retry list_objs \
  || die "S3 목록 조회 실패: $ROOT_URI/"
declare -A SZ
while IFS=$'\t' read -r k s; do SZ[$k]=$s; done < <(python3 -c '
import json, sys
root, path = sys.argv[1], sys.argv[2]
txt = open(path).read().strip()
for o in (json.loads(txt).get("Contents", []) if txt else []):
    print(o["Key"][len(root):] + "\t" + str(o["Size"]))' "$ROOT_KEY/" "$W/objs.json")
missing=0; need=0
for f in "${FILES[@]}"; do
  if [ -z "${SZ[$f]:-}" ]; then echo "[stage] $H 없음: $ROOT_URI/$f" >&2; missing=$((missing + 1)); else need=$((need + SZ[$f])); fi
done
[ $missing = 0 ] || die "S3 에 없는 객체 $missing 개($ROOT_URI)"
if [ $CHECK = 1 ]; then
  echo "[stage] check OK: $LIST_URI — ${#RELS[@]} prefix, ${#FILES[@]} files $((need / 1000000000)) GB"
  exit 0
fi

mkdir -p "$DST"
exec 9> "$DST/.lock"
LOCK_T=${STAGE_LOCK_TIMEOUT:-1800}
flock -n 9 || { echo "[stage] $H 다른 잡이 $DST 를 복사 중 — 잠금 기다림(최대 ${LOCK_T}s)"
  flock -w "$LOCK_T" 9 || die "잠금 대기 STAGE_LOCK_TIMEOUT ${LOCK_T}s 초과: $DST/.lock"; }
find "$DST" -name '*.partial*' -type f -delete   # 죽은 잡이 남긴 임시 파일(aws 의 <dst>.<random> 포함)

lsize() { stat -c %s "$DST/$1" 2>/dev/null || echo -1; }
have=0
for f in "${FILES[@]}"; do [ "$(lsize "$f")" = "${SZ[$f]}" ] && have=$((have + SZ[$f])); done
free=$(df -B1 --output=avail "$DST" | tail -1)
G() { echo "$(( $1 / 1000000000 ))GB"; }
echo "[stage] $H ${#FILES[@]} files $(G $need) (이미 있음 $(G $have)) $ROOT_URI -> $DST (free $(G "$free"), PARALLEL $P, cpus $(nproc))"
[ $((need - have + RESERVE)) -le "$free" ] || die "NVMe 공간 부족: 받을 $(G $((need - have))) + 남길 $(G $RESERVE) > free $(G "$free")"

t0=$(date +%s.%N)
# 받을 파일이 있으면 데이터가 바뀌는 중이므로 예전 목록부터 지운다(중간에 죽거나 시간 초과여도 목록이 남지 않게).
# 다 있으면 지우지 않는다: 같은 노드에서 막 시작한 다른 잡이 아직 목록을 읽기 전일 수 있다.
for f in "${FILES[@]}"; do [ "$(lsize "$f")" = "${SZ[$f]}" ] || { rm -f "$DST/sim.tsv"; break; }; done
for ((a = 1; a <= RETRIES; a++)); do
  todo=()
  for f in "${FILES[@]}"; do [ "$(lsize "$f")" = "${SZ[$f]}" ] || todo+=("$f" "${SZ[$f]}"); done
  [ ${#todo[@]} = 0 ] && break
  echo "[stage] $H 시도 $a/$RETRIES: $(( ${#todo[@]} / 2 )) files"
  # 파일마다: .partial 로 받고 크기가 맞을 때만 mv. 실패는 여기서 넘기고 다음 시도·마지막 대조에서 잡는다.
  printf '%s\n' "${todo[@]}" | xargs -P "$P" -n 2 bash -c '
    dst=$1 root=$2 f=$3 s=$4   # xargs 가 "파일 크기" 를 고정 인자 뒤에 붙인다
    mkdir -p "$(dirname "$dst/$f")"
    if aws s3 cp --only-show-errors "$root/$f" "$dst/$f.partial" && [ "$(stat -c %s "$dst/$f.partial")" = "$s" ]; then
      mv -f "$dst/$f.partial" "$dst/$f"
    else
      echo "[stage] 받기 실패: $f" >&2; rm -f "$dst/$f.partial"*; exit 0
    fi' _ "$DST" "$ROOT_URI" || true
  find "$DST" -name '*.partial*' -type f -delete
done
t1=$(date +%s.%N)

bad=0
for f in "${FILES[@]}"; do
  [ "$(lsize "$f")" = "${SZ[$f]}" ] || { echo "[stage] $H SIZE_MISMATCH $f local $(lsize "$f") s3 ${SZ[$f]}" >&2; bad=$((bad + 1)); }
done
if [ $bad != 0 ]; then rm -f "$DST/sim.tsv"; die "크기 불일치 $bad 개 — 목록을 쓰지 않는다(학습 시작 안 함)"; fi

# 목록: 가중치 글자·순서 그대로, prefix 만 NVMe 로. 임시 파일 후 mv 로 반쯤 쓴 목록이 보이지 않게 한다.
for ((i = 0; i < ${#RELS[@]}; i++)); do printf '%s\t%s\n' "${WEIGHTS[$i]}" "$DST/${RELS[$i]}"; done > "$DST/sim.tsv.tmp"
mv -f "$DST/sim.tsv.tmp" "$DST/sim.tsv"
python3 -c 'import sys; b, t = int(sys.argv[1]), float(sys.argv[2]) - float(sys.argv[3])
print(f"[stage] STAGE_OK {sys.argv[4]} copied {b/1e9:.1f} GB in {t:.0f}s ({b/1e9/max(t, 1e-9):.2f} GB/s)  list: {sys.argv[5]}")' \
  "$((need - have))" "$t1" "$t0" "$H" "$DST/sim.tsv"
