#!/bin/bash
# S2: ReMoE 프리셋(remoe_qb, remoe_qb_ce)의 런처 경로 — 컨테이너·GPU 불필요, 전부 --dry-run(폴더는 임시 RUNS_ROOT 에만).
#   bash examples/moe_baselines/tests/test_launch_remoe_guard.sh
#   1) 정상 dry-run: --pretrained-checkpoint(token_qb)·--train-data-skip-samples 12207104·--load/--save 는 새 런 폴더,
#      2,000 iter·AdamW 5e-5 linear·wd 0·β2 0.999·분산 optimizer 없음·speed off·--freeze-all-but-router.
#   2) 체크포인트 폴더 가드: RUN_DIR/CKPT_DIR 이 사전학습 런과 겹치면(같은 이름, 하위 폴더, symlink 경유) rc 1, 아무 폴더도 안 만듦.
#   3) 이어 돌리기 거부(PRESET_NO_RESUME), sweep 은 RUN_NAME 필수, CE 대조군은 λ 0, smoke 도 사전학습 가중치에서 시작.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
L=$HERE/launch.sh
REPO=$(cd "$HERE/../.." && pwd)
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
export RUNS_ROOT=$D/runs REPO_ROOT=$REPO SIM_DATA_LIST=$D/none.tsv DATA_CACHE=$D/cache
REAL_PRE=/groups/AI-LMM/users/taehwak.kwon/research/runs/token_qb/checkpoints
fail=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; fail=1; }
has() { grep -q -- "$1" <<< "$2"; }

# 1. 정상
out=$(bash "$L" remoe_qb --dry-run 2>&1); rc=$?
cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--pretrained-checkpoint $REAL_PRE " "$cmd" && has "--train-data-skip-samples 12207104 " "$cmd" \
   && has "--save $RUNS_ROOT/remoe_qb/checkpoints " "$cmd" && has "--load $RUNS_ROOT/remoe_qb/checkpoints " "$cmd" \
   && has "--train-iters 2000 --lr-warmup-iters 200 --lr-decay-style linear --lr 5e-5 --min-lr 0 " "$cmd" \
   && has "--adam-beta2 0.999 --weight-decay 0 --clip-grad 1.0 --optimizer adam --adam-eps 1e-8 --moe-router-skip-muon --seed 1 " "$cmd" \
   && ! has "--use-distributed-optimizer" "$cmd" && ! has "--overlap-grad-reduce" "$cmd" && ! has "--overlap-param-gather" "$cmd" \
   && has "--micro-batch-size 1 --global-batch-size 8 " "$cmd" && has "--moe-token-dispatcher-type alltoall " "$cmd" \
   && ! has "--moe-router-fusion" "$cmd" && ! has "--cuda-graph-impl" "$cmd" && ! has "--overlap-moe-expert-parallel-comm" "$cmd" \
   && has "--freeze-all-but-router --moe-remoe-lambda-kl 0.45 --moe-remoe-lambda-reuse 0.2 --moe-remoe-lambda-smooth 0.05 --moe-remoe-lambda-lag 0.05 --moe-remoe-lambda-ws 0.01 " "$cmd" \
   && has "--moe-remoe-reuse-warmup-steps 400 --moe-remoe-loc-warmup-steps 800 --moe-remoe-track-metrics" "$cmd" \
   && has "^ scale    : 1 node x 8 GPU = DP 8, micro 1, grad-acc 1, global 8 x 8192" "$out" \
   && has "^ init     : finetune from $REAL_PRE" "$out" && has "^ speed    : off" "$out" && has "optimizer adam (router adam)" "$out"; then ok "remoe_qb dry-run"
else bad "remoe_qb dry-run rc=$rc"; fi
out=$(bash "$L" remoe_qb_ce --dry-run 2>&1); rc=$?; cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--save $RUNS_ROOT/remoe_qb_ce/checkpoints " "$cmd" \
   && has "--moe-remoe-lambda-kl 0 --moe-remoe-lambda-reuse 0 --moe-remoe-lambda-smooth 0 --moe-remoe-lambda-lag 0 --moe-remoe-lambda-ws 0 " "$cmd" \
   && has "--moe-remoe-track-metrics" "$cmd" && has "--train-data-skip-samples 12207104 " "$cmd" && has "--freeze-all-but-router" "$cmd"; then
  ok "remoe_qb_ce dry-run (λ 0, same freeze/data/schedule)"
else bad "remoe_qb_ce dry-run rc=$rc"; fi
# CE 대조군은 env λ 로 바꿀 수 없다
out=$(REMOE_LAMBDA_REUSE=0.2 bash "$L" remoe_qb_ce --dry-run 2>&1); rc=$?
if [ $rc = 0 ] && has "--moe-remoe-lambda-reuse 0 " "$(tail -1 <<< "$out")"; then ok "remoe_qb_ce ignores REMOE_LAMBDA_*"
else bad "remoe_qb_ce env λ rc=$rc"; fi

# smoke: 사전학습 가중치에서 시작(--load/--save 없음)
out=$(bash "$L" remoe_qb --smoke 20 --local --dry-run 2>&1); rc=$?; cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--exit-interval 20 --pretrained-checkpoint $REAL_PRE --ckpt-format torch_dist " "$cmd" \
   && ! has "--save " "$cmd" && ! has "--load " "$cmd"; then ok "smoke loads the pretrained weights"
else bad "smoke rc=$rc"; fi

# 2. 가드: 가짜 사전학습 체크포인트(임시 폴더)로 겹침을 만든다.
mkdir -p "$D/runs/token_qb/checkpoints"; echo 47684 > "$D/runs/token_qb/checkpoints/latest_checkpointed_iteration.txt"
ln -s "$D/runs" "$D/link"
before=$(find "$D" | sort)
guard_case() {  # <이름> <env...> -- <launch 인자...>
  local name=$1; shift; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  local o r; o=$(env "${envs[@]}" bash "$L" "$@" --dry-run 2>&1); r=$?
  if [ $r = 1 ] && has "^\[ERROR\] 체크포인트 폴더 가드" "$o" && ! has "^ run \|^sbatch \|^srun " "$o"; then ok "guard: $name"
  else bad "guard: $name rc=$r: $(grep ERROR <<< "$o" | head -1)"; fi
}
for extra in "" "--submit" "--smoke 5 --local"; do
  # shellcheck disable=SC2086
  guard_case "RUN_NAME=token_qb ${extra:-(srun)}" REMOE_PRETRAINED_CKPT="$D/runs/token_qb/checkpoints" RUN_NAME=token_qb -- remoe_qb $extra
done
guard_case "symlinked RUNS_ROOT" RUNS_ROOT="$D/link" REMOE_PRETRAINED_CKPT="$D/runs/token_qb/checkpoints" RUN_NAME=token_qb -- remoe_qb
guard_case "RUN_DIR inside the pretrained run" REMOE_PRETRAINED_CKPT="$D/runs/token_qb/checkpoints" RUN_NAME=token_qb/ft -- remoe_qb
guard_case "pretrained path with ./ and trailing /" REMOE_PRETRAINED_CKPT="$D/runs/./token_qb/checkpoints/" RUN_NAME=token_qb -- remoe_qb_ce
guard_case "RUN_DIR contains the pretrained run" REMOE_PRETRAINED_CKPT="$D/runs/token_qb/checkpoints" RUNS_ROOT="$D" RUN_NAME=runs -- remoe_qb
# 실제 경로(srun dry-run 은 폴더를 만들지 않는다): runs/token_qb 로 이름을 주면 거부
guard_case "real runs/token_qb" RUNS_ROOT=/groups/AI-LMM/users/taehwak.kwon/research/runs RUN_NAME=token_qb -- remoe_qb
after=$(find "$D" | sort)
[ "$before" = "$after" ] && ok "guard cases created no files" || { bad "guard cases created files"; diff <(echo "$before") <(echo "$after"); }

# 3. 이어 돌리기 거부
mkdir -p "$D/runs/remoe_qb/checkpoints"; echo 1000 > "$D/runs/remoe_qb/checkpoints/latest_checkpointed_iteration.txt"
out=$(bash "$L" remoe_qb --dry-run 2>&1); rc=$?
if [ $rc = 1 ] && has "PRESET_NO_RESUME" "$out"; then ok "resume refused"; else bad "resume rc=$rc"; fi
rm -rf "$D/runs/remoe_qb"
# sweep 은 RUN_NAME 필수
out=$(REMOE_LAMBDA_REUSE=0.4 bash "$L" remoe_qb --dry-run 2>&1); rc=$?
if [ $rc = 1 ] && has "RUN_NAME 을 따로" "$out"; then ok "sweep without RUN_NAME refused"; else bad "sweep guard rc=$rc"; fi
out=$(REMOE_LAMBDA_REUSE=0.4 RUN_NAME=remoe_qb_r0.4 bash "$L" remoe_qb --dry-run 2>&1); rc=$?
if [ $rc = 0 ] && has "--moe-remoe-lambda-reuse 0.4 " "$(tail -1 <<< "$out")"; then ok "sweep with RUN_NAME"; else bad "sweep rc=$rc"; fi
# REPO_ROOT 에 구현이 없으면 거부
out=$(REPO_ROOT=/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM bash "$L" remoe_qb --dry-run 2>&1); rc=$?
if [ $rc = 1 ] && has "ReMoE 구현이 없다" "$out"; then ok "REPO_ROOT without ReMoE refused"; else bad "REPO_ROOT rc=$rc"; fi
# sbatch DRY_RUN
for v in remoe_qb remoe_qb_ce; do
  out=$(DRY_RUN=1 bash "$HERE/runs/$v.sbatch" 2>&1); rc=$?
  if [ $rc = 0 ] && has "^ run      : $v (preset $v)  mode srun" "$out" && has "^srun --nodes 1 " "$out"; then ok "$v.sbatch DRY_RUN"
  else bad "$v.sbatch rc=$rc"; fi
done
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
