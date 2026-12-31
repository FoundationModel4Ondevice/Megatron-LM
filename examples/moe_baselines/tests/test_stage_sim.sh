#!/bin/bash
# tools/stage_sim.sh: (1) 복사·목록 변환, (2) 다시 돌리면 건너뜀, (3) 크기가 다른 사본은 다시 받음,
# (4) 원본 밖 prefix 는 거부, (5) 깨진 사본(.partial) 은 목록에 안 들어감.
set -u
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
S=$(cd "$(dirname "$0")/.." && pwd)/tools/stage_sim.sh
fail=0; ok() { echo "ok   $1"; }; no() { echo "FAIL $1"; fail=1; }
mkdir -p "$D/src/sim/c0000" "$D/src/sim/c0001"
for c in c0000 c0001; do head -c 1000 /dev/urandom > "$D/src/sim/$c/data.bin"; head -c 40 /dev/urandom > "$D/src/sim/$c/data.idx"; done
printf '0.25\t%s\n0.75\t%s\n' "$D/src/sim/c0000/data" "$D/src/sim/c0001/data" > "$D/src/sim.s3.tsv"

bash "$S" "$D/src/sim.s3.tsv" "$D/dst" > "$D/log1" 2>&1 && ok "rc 0" || { no "rc 0"; cat "$D/log1"; }
cmp -s "$D/src/sim/c0001/data.bin" "$D/dst/sim/c0001/data.bin" && ok "복사 내용" || no "복사 내용"
[ "$(cat "$D/dst/sim.tsv")" = "$(printf '0.25\t%s\n0.75\t%s' "$D/dst/sim/c0000/data" "$D/dst/sim/c0001/data")" ] && ok "목록 변환" || no "목록 변환"
python3 "$(dirname "$S")/check_data_list.py" "$D/dst/sim.tsv" > /dev/null && ok "check_data_list 통과" || no "check_data_list 통과"

touch -d '2000-01-01' "$D/dst/sim/c0000/data.bin"
bash "$S" "$D/src/sim.s3.tsv" "$D/dst" > /dev/null 2>&1
[ "$(stat -c %Y "$D/dst/sim/c0000/data.bin")" = "$(date -d 2000-01-01 +%s)" ] && ok "같은 크기는 건너뜀" || no "같은 크기는 건너뜀"

head -c 10 /dev/zero > "$D/dst/sim/c0001/data.bin"
bash "$S" "$D/src/sim.s3.tsv" "$D/dst" > /dev/null 2>&1 && cmp -s "$D/src/sim/c0001/data.bin" "$D/dst/sim/c0001/data.bin" \
  && ok "크기 다르면 다시 받음" || no "크기 다르면 다시 받음"

printf '1\t/elsewhere/data\n' > "$D/src/bad.tsv"
bash "$S" "$D/src/bad.tsv" "$D/dst2" > /dev/null 2>&1 && no "원본 밖 prefix 거부" || ok "원본 밖 prefix 거부"

rm "$D/src/sim/c0001/data.idx"
bash "$S" "$D/src/sim.s3.tsv" "$D/dst3" > /dev/null 2>&1 && no "원본 파일 없으면 실패" || ok "원본 파일 없으면 실패"
[ ! -f "$D/dst3/sim.tsv" ] && ok "실패 시 목록 안 씀" || no "실패 시 목록 안 씀"
exit $fail
