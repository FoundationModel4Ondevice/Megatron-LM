#!/bin/bash
# launch.sh 의 데이터 단계 시험(가짜 aws = tests/fake_aws.py):
#   I1: STAGE_DATA=1 본 런 사전 점검은 /s3 를 읽을 수 있어도 항상 stage_sim.sh --check(aws) — FUSE 로 읽지 않는다.
#   M1: ensure_sqsh·복사·NVMe 목록 점검이 실패하면 [ERROR] 줄이 로그에 남고 rc!=0 (set -euo pipefail 아래).
#   M2: 복사가 멈추면 STAGE_TIMEOUT 뒤 [ERROR] 줄 + rc!=0, 목록 없음.
set -u
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
T=$(cd "$(dirname "$0")" && pwd); L=$T/../launch.sh
fail=0; ok() { echo "ok   $1"; }; no() { echo "FAIL $1"; fail=1; }
mkdir -p "$D/bin" "$D/s3/bkt/AI/sim350/sim/c0000" "$D/fuse/AI/sim350"
printf '#!/bin/bash\nexec python3 %q "$@"\n' "$T/fake_aws.py" > "$D/bin/aws"; chmod +x "$D/bin/aws"; touch "$D/fast.cfg"
export PATH="$D/bin:$PATH" FAKE_S3_ROOT=$D/s3 S3_BUCKET=bkt S3_FUSE_ROOT=$D/fuse STAGE_AWS_CONFIG=$D/fast.cfg STAGE_RESERVE_GB=0
R=$D/s3/bkt/AI/sim350
head -c 1000 /dev/urandom > "$R/sim/c0000/data.bin"; head -c 40 /dev/urandom > "$R/sim/c0000/data.idx"
printf '1\t%s\n' "$D/fuse/AI/sim350/sim/c0000/data" > "$R/sim.s3.tsv"
# FUSE 쪽에도 읽을 수 있는 목록을 둔다(.bin/.idx 는 없음): FUSE 로 점검하면 실패, aws 로 점검하면 통과.
cp "$R/sim.s3.tsv" "$D/fuse/AI/sim350/sim.s3.tsv"
export SIM_S3_LIST=$D/fuse/AI/sim350/sim.s3.tsv SIM_NVME_DIR=$D/nvme
unset SIM_DATA_LIST STAGE_DATA

# I1
bash "$L" dense --dry-run > "$D/o1" 2>&1
grep -q "\[stage\] check OK" "$D/o1" && ! grep -q "data-check\|WARN" "$D/o1" && ok "I1: /s3 읽혀도 aws --check 로 점검" \
  || { no "I1: aws --check"; grep -E "check|WARN|ERROR" "$D/o1"; }
mv "$R/sim/c0000/data.idx" "$D/idx.bak"
bash "$L" dense --dry-run > "$D/o2" 2>&1
grep -q "없음: s3://bkt/AI/sim350/sim/c0000/data.idx" "$D/o2" && grep -q "WARN.*데이터 점검 실패" "$D/o2" \
  && ok "I1: S3 에 객체 없으면 점검 실패(FUSE 목록이 있어도)" || { no "I1: 객체 없음"; grep -E "check|WARN|ERROR|없음" "$D/o2"; }
mv "$D/idx.bak" "$R/sim/c0000/data.idx"
SIM_DATA_LIST=$D/nolist.tsv bash "$L" dense --dry-run > "$D/o3" 2>&1
grep -q "data-check: 데이터 목록 파일 없음: $D/nolist.tsv" "$D/o3" && ! grep -q "\[stage\]" "$D/o3" \
  && ok "SIM_DATA_LIST 지정이면 예전처럼 check_data_list" || no "SIM_DATA_LIST 지정"

# M1/M2: launch.sh 의 ensure_sqsh·데이터 단계 블록을 떼어 가짜 srun 으로 돌린다.
{ echo 'set -euo pipefail'
  echo "HERE=$T/.. LOG=$D/log LOCAL=0 STAGE_DATA=1 NNODES=1"
  echo 'SIM_DATA_LIST=$SIM_NVME_DIR/sim.tsv'
  # 가짜 srun: 옵션을 버리고 명령을 그대로 실행. FAKE_SRUN_RC 가 있으면 명령 대신 그 rc 로 끝남.
  echo 'srun() { [ -n "${FAKE_SRUN_RC:-}" ] && { echo "fake srun rc $FAKE_SRUN_RC"; return "$FAKE_SRUN_RC"; }
    while [ $# -gt 0 ] && { [[ $1 == --* ]] || [[ $1 =~ ^[0-9]+$ ]]; }; do shift; done; "$@"; }'
  sed -n '/^if \[ "\$LOCAL" = 0 \] && \[ "\${SKIP_ENSURE_SQSH/,/^{ \[ "\$SMOKE" = 0 \]/p' "$L" | sed '$d'
  echo 'echo REACHED_TRAINING | tee -a "$LOG"'; } > "$D/block.sh"
grep -q 'stage_sim.sh" "$SIM_S3_LIST" "$SIM_NVME_DIR"' "$D/block.sh" || no "블록 추출"
blk() { rm -f "$D/log"; bash "$D/block.sh" > /dev/null 2>&1; }

SKIP_ENSURE_SQSH=0 FAKE_SRUN_RC=1 blk; rc=$?
[ $rc != 0 ] && grep -q "\[ERROR\] ensure_sqsh 실패" "$D/log" && ! grep -q REACHED "$D/log" && ok "M1: ensure_sqsh 실패 -> [ERROR] 로그, rc $rc" || no "M1: ensure_sqsh (rc $rc)"
SKIP_ENSURE_SQSH=1 FAKE_SRUN_RC=3 blk; rc=$?
[ $rc != 0 ] && grep -q "\[ERROR\] 데이터 NVMe 복사 실패" "$D/log" && ! grep -q REACHED "$D/log" && ok "M1: 복사 실패 -> [ERROR] 로그, rc $rc" || no "M1: 복사 실패 (rc $rc)"
SKIP_ENSURE_SQSH=1 blk; rc=$?
[ $rc = 0 ] && grep -q STAGE_OK "$D/log" && grep -q REACHED "$D/log" && [ -f "$D/nvme/sim.tsv" ] && ok "정상: 실제 stage_sim 으로 복사 후 학습 단계" || { no "정상 경로 (rc $rc)"; cat "$D/log"; }
rm "$D/nvme/sim.tsv"; printf 'x' >> "$D/nvme/sim/c0000/data.bin"
SKIP_ENSURE_SQSH=1 FAKE_AWS_MODE=hang_get STAGE_TIMEOUT=3 blk; rc=$?
[ $rc != 0 ] && grep -q "STAGE_TIMEOUT 3s 초과" "$D/log" && grep -q "\[ERROR\] 데이터 NVMe 복사 실패" "$D/log" && [ ! -f "$D/nvme/sim.tsv" ] && ! grep -q REACHED "$D/log" \
  && ok "M2: 복사가 멈추면 STAGE_TIMEOUT 뒤 [ERROR]·rc $rc·목록 없음" || { no "M2: STAGE_TIMEOUT (rc $rc)"; cat "$D/log"; }
SKIP_ENSURE_SQSH=1 blk > /dev/null; rm -f "$D/nvme/sim/c0000/data.idx"
# 복사는 통과시키고(가짜 srun rc 0) NVMe 목록 점검만 실패하게
SKIP_ENSURE_SQSH=1 FAKE_SRUN_RC=0 blk; rc=$?
[ $rc != 0 ] && grep -q "\[ERROR\] NVMe 데이터 점검 실패" "$D/log" && ! grep -q REACHED "$D/log" && ok "M1: NVMe 목록 점검 실패 -> [ERROR] 로그, rc $rc" || { no "M1: NVMe 점검 (rc $rc)"; cat "$D/log"; }
exit $fail
