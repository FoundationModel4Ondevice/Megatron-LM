#!/bin/bash
# =============================================================================================
# 학습 데이터(Megatron .bin/.idx 목록)를 S3 에서 이 노드의 NVMe 로 복사하고, NVMe 경로로 바꾼 목록을 쓴다.
# 노드마다 한 번, 컨테이너 밖에서 돈다(launch.sh 가 srun --ntasks-per-node 1 로 부름). /s3 를 직접 mmap 하지 않기 위함.
#
#   stage_sim.sh SRC_LIST DST_DIR
#     SRC_LIST : "가중치 prefix 가중치 prefix ..." 목록(공백 구분). prefix 는 SRC_LIST 가 있는 폴더 아래여야 한다.
#                기본 사용: /s3/AI-LMM/fineweb-edu/llama32-simbatch350/sim.s3.tsv
#     DST_DIR  : NVMe 폴더. SRC_LIST 폴더 기준 상대 경로를 그대로 따라 복사하고, 목록은 DST_DIR/sim.tsv 로 쓴다.
#
#   이어받기: 크기가 같은 파일은 건너뛴다(.partial 로 받아 mv). 같은 노드의 다른 잡과는 flock 으로 순서를 맞춘다.
#   PARALLEL(기본 16): S3 FUSE 는 스트림 8~16 개에서 노드당 약 1.7 GB/s(AGENTS.md). 1.27 TB sim 은 약 13분.
#   끝나면 모든 파일 크기를 원본과 대조하고, 하나라도 다르면 rc 1(목록을 쓰지 않음).
# =============================================================================================
set -euo pipefail
[ $# = 2 ] || { echo "usage: stage_sim.sh SRC_LIST DST_DIR" >&2; exit 2; }
SRC_LIST=$1 DST=$2
SRC_ROOT=${SRC_ROOT:-$(dirname "$SRC_LIST")}   # 목록이 원본 폴더 밖에 있을 때(부분 목록 등) SRC_ROOT 로 지정
P=${PARALLEL:-16}
[ -f "$SRC_LIST" ] || { echo "[stage] 목록 없음: $SRC_LIST" >&2; exit 1; }
mkdir -p "$DST"; exec 9>"$DST/.lock"; flock 9

# 상대 경로 목록(prefix.idx, prefix.bin)
mapfile -t TOKS < <(tr -s ' \t' '\n\n' < "$SRC_LIST" | sed '/^$/d')
[ $(( ${#TOKS[@]} % 2 )) = 0 ] && [ ${#TOKS[@]} -gt 0 ] || { echo "[stage] 목록 형식 오류: $SRC_LIST" >&2; exit 1; }
FILES=()
for ((i = 1; i < ${#TOKS[@]}; i += 2)); do
  p=${TOKS[$i]}
  case "$p" in "$SRC_ROOT"/*) ;; *) echo "[stage] prefix 가 $SRC_ROOT 아래가 아님: $p" >&2; exit 1 ;; esac
  FILES+=("${p#"$SRC_ROOT"/}.idx" "${p#"$SRC_ROOT"/}.bin")
done

need=0; have=0
for f in "${FILES[@]}"; do
  s=$(stat -c %s "$SRC_ROOT/$f"); need=$((need + s))
  [ "$(stat -c %s "$DST/$f" 2>/dev/null || echo -1)" = "$s" ] && have=$((have + s))
done
free=$(df -B1 --output=avail "$DST" | tail -1)
echo "[stage] $(hostname -s) ${#FILES[@]} files $((need / 1000000000))GB (이미 있음 $((have / 1000000000))GB) -> $DST (free $((free / 1000000000))GB)"
[ $((need - have)) -lt "$free" ] || { echo "[stage] NVMe 공간 부족" >&2; exit 1; }

t0=$(date +%s)
printf '%s\n' "${FILES[@]}" | xargs -P "$P" -I{} bash -c '
  s=$(stat -c %s "$3/$1"); [ "$(stat -c %s "$2/$1" 2>/dev/null || echo -1)" = "$s" ] && exit 0
  mkdir -p "$(dirname "$2/$1")" && cp "$3/$1" "$2/$1.partial" && mv "$2/$1.partial" "$2/$1"' _ {} "$DST" "$SRC_ROOT"

bad=0
for f in "${FILES[@]}"; do
  [ "$(stat -c %s "$DST/$f" 2>/dev/null || echo -1)" = "$(stat -c %s "$SRC_ROOT/$f")" ] || { echo "[stage] SIZE_MISMATCH $f" >&2; bad=1; }
done
[ $bad = 0 ] || exit 1
# 목록: 가중치는 그대로, prefix 만 NVMe 로. 임시 파일 후 mv 로 반쯤 쓴 목록이 보이지 않게 한다.
for ((i = 0; i < ${#TOKS[@]}; i += 2)); do
  printf '%s\t%s\n' "${TOKS[$i]}" "$DST/${TOKS[$((i + 1))]#"$SRC_ROOT"/}"
done > "$DST/sim.tsv.tmp"
mv "$DST/sim.tsv.tmp" "$DST/sim.tsv"
echo "[stage] STAGE_OK $(hostname -s) $(( $(date +%s) - t0 ))s  list: $DST/sim.tsv"
