#!/bin/bash
# Oracle-MoE 프리셋(oracle_warmup, oracle_collect, oracle_a, oracle_b)과 launch.sh 손잡이(PRESET_LOAD_DIR, SMOKE_LOAD) — 컨테이너·GPU
#   불필요, 전부 --dry-run(폴더는 임시 RUNS_ROOT 에만). bash examples/moe_baselines/tests/test_launch_oracle.sh
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
L=$HERE/launch.sh
REPO=$(cd "$HERE/../.." && pwd)
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
export RUNS_ROOT=$D/runs REPO_ROOT=$REPO SIM_DATA_LIST=$D/none.tsv DATA_CACHE=$D/cache
# --local(거부 경로 시험)용 가짜 데이터 목록: 데이터 점검을 통과해야 그 뒤의 검사까지 간다. 학습은 시작 전에 거부된다.
touch "$D/fake.bin" "$D/fake.idx"; echo "1.0 $D/fake" > "$D/fake.tsv"
fail=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; fail=1; }
has() { grep -q -- "$1" <<< "$2"; }
SRC=$D/token_qb_it2000/checkpoints; mkdir -p "$SRC/iter_0002000"; echo 2000 > "$SRC/latest_checkpointed_iteration.txt"

# 1. oracle_warmup: 원본에서 전체 재개, 저장은 자기 폴더, 2384 에서 끝, token_qb 와 같은 인자(PARAM_KEY token, speed full)
out=$(ORACLE_WARMUP_SRC=$SRC bash "$L" oracle_warmup --dry-run 2>&1); rc=$?; cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--save $RUNS_ROOT/oracle_warmup/checkpoints --load $SRC --save-interval 2000 " "$cmd" \
   && has "--exit-interval 2384 " "$cmd" && has "--train-iters 47684 --lr-warmup-iters 2000 --lr-decay-style cosine --lr 5e-3 --min-lr 0.0005 " "$cmd" \
   && has "--moe-router-load-balancing-type quantile_balancing --moe-router-quantile-balancing-estimation-scope global_batch --moe-router-qb-num-bins 1000 " "$cmd" \
   && ! has "--moe-oracle" "$cmd" && has "^ resume   : from $SRC " "$out" && has "key token)" "$out" && has "^ speed    : full" "$out"; then
  ok "oracle_warmup resumes token_qb iter 2000 -> saves own folder, exits 2384"
else bad "oracle_warmup rc=$rc"; echo "$out" | tail -5; fi
# token_qb 프리셋과 인자가 같다(--load/--save/--exit-interval/tensorboard 만 다름)
norm() { tail -1 | tr ' ' '\n' | grep -v -E "^(/.*(checkpoints|tensorboard).*|--exit-interval|2384|_[0-9_]+)$" | grep -v -E "tensorboard|jobid" | tr '\n' ' '; }
a=$(ORACLE_WARMUP_SRC=$SRC bash "$L" oracle_warmup --dry-run 2>&1 | norm); b=$(bash "$L" token_qb --dry-run 2>&1 | norm)
a=${a//oracle_warmup/X}; b=${b//token_qb/X}
if [ "$a" = "$b" ]; then ok "oracle_warmup = token_qb arguments"; else bad "oracle_warmup args differ from token_qb"; diff <(tr ' ' '\n' <<< "$a") <(tr ' ' '\n' <<< "$b") | head; fi
# 자기 폴더에 트래커가 생기면(첫 저장 뒤) 자기 폴더에서 이어 간다
mkdir -p "$RUNS_ROOT/oracle_warmup/checkpoints"; echo 2384 > "$RUNS_ROOT/oracle_warmup/checkpoints/latest_checkpointed_iteration.txt"
out=$(ORACLE_WARMUP_SRC=$SRC bash "$L" oracle_warmup --dry-run 2>&1); cmd=$(tail -1 <<< "$out")
if has "--load $RUNS_ROOT/oracle_warmup/checkpoints " "$cmd" && ! has "^ resume" "$out"; then ok "after its first save, oracle_warmup loads its own folder"
else bad "oracle_warmup own-folder resume"; fi
rm -rf "$RUNS_ROOT/oracle_warmup"
# 원본 없음 -> 실제 실행은 거부(dry-run 은 경고만), 자기 폴더와 겹치는 원본은 거부
out=$(SIM_DATA_LIST=$D/fake.tsv ORACLE_WARMUP_SRC=$D/nothing bash "$L" oracle_warmup --local 2>&1); rc=$?
if [ $rc != 0 ] && has "PRESET_LOAD_DIR 에 체크포인트 없음" "$out"; then ok "missing PRESET_LOAD_DIR refused"; else bad "missing PRESET_LOAD_DIR rc=$rc"; fi
out=$(ORACLE_WARMUP_SRC=$RUNS_ROOT/oracle_warmup/checkpoints bash "$L" oracle_warmup --dry-run 2>&1); rc=$?
if [ $rc = 1 ] && has "원본을 덮어쓸 수 있어" "$out"; then ok "PRESET_LOAD_DIR == CKPT_DIR refused"; else bad "overlap rc=$rc"; fi
out=$(ORACLE_WARMUP_SRC=$RUNS_ROOT/oracle_warmup bash "$L" oracle_warmup --dry-run 2>&1); rc=$?
if [ $rc = 1 ]; then ok "PRESET_LOAD_DIR above CKPT_DIR refused"; else bad "parent overlap rc=$rc"; fi

# 2. oracle_a: 처음부터, 학습 gate on a_t, QB 유지, speed off, PARAM_KEY oracle_a
out=$(bash "$L" oracle_a --dry-run 2>&1); rc=$?; cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--moe-oracle-routing learned " "$cmd" && has "--moe-router-load-balancing-type quantile_balancing " "$cmd" \
   && has "--moe-router-topk 4 --moe-router-score-function sigmoid " "$cmd" && has "--load $RUNS_ROOT/oracle_a/checkpoints " "$cmd" \
   && ! has "--cuda-graph" "$cmd" && ! has "--moe-router-fusion" "$cmd" && has "--moe-token-dispatcher-type alltoall " "$cmd" \
   && has "957,615,360 params/rank (key oracle_a)" "$out" && has "^ speed    : off" "$out"; then ok "oracle_a dry-run"
else bad "oracle_a rc=$rc"; fi
# MOE_SPEED=full 은 Megatron config 가 거부할 조합(attn CUDA graph) — 런처는 통과시키지만 여기서 인자를 확인해 둔다
out=$(MOE_SPEED=a2a_nocg bash "$L" oracle_a --dry-run 2>&1); cmd=$(tail -1 <<< "$out")
if has "--moe-router-fusion --overlap-moe-expert-parallel-comm" "$cmd" && ! has "--cuda-graph" "$cmd"; then ok "oracle_a MOE_SPEED=a2a_nocg (no CUDA graph)"
else bad "oracle_a a2a_nocg"; fi

# 3. oracle_b: 균형 없음, z-loss 없음, centroid, 체크포인트 필수, PARAM_KEY oracle_b
out=$(bash "$L" oracle_b --dry-run 2>&1); rc=$?; cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--moe-router-load-balancing-type none --moe-aux-loss-coeff 0 " "$cmd" && ! has "quantile" "$cmd" \
   && ! has "z-loss" "$cmd" && has "--moe-oracle-routing centroid --moe-oracle-rank 64 --moe-oracle-scale 4 " "$cmd" \
   && has "--moe-router-topk 4 --moe-router-score-function sigmoid " "$cmd" && has "--expert-model-parallel-size 8 " "$cmd" \
   && has "954,600,704 params/rank (key oracle_b)" "$out" && has "체크포인트 없음(dry-run" "$out"; then ok "oracle_b dry-run"
else bad "oracle_b rc=$rc"; fi
out=$(SIM_DATA_LIST=$D/fake.tsv bash "$L" oracle_b --local 2>&1); rc=$?
if [ $rc = 1 ] && has "체크포인트에서만 시작한다" "$out"; then ok "oracle_b refuses to start without a checkpoint"; else bad "oracle_b REQUIRE_CKPT rc=$rc"; fi

# 4. SMOKE_LOAD: 정확히 N step(시작 + N 에서 종료), 저장 없음
out=$(SMOKE_LOAD=$SRC bash "$L" oracle_b --smoke 30 --local --dry-run 2>&1); rc=$?; cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--exit-interval 2030 --load $SRC --ckpt-format torch_dist --use-checkpoint-opt_param-scheduler " "$cmd" \
   && ! has "--save " "$cmd" && has "exit at iteration 2030, no save" "$out"; then ok "SMOKE_LOAD smoke: 30 steps from 2000, no save"
else bad "SMOKE_LOAD rc=$rc"; fi
out=$(bash "$L" oracle_a --smoke 30 --local --dry-run 2>&1); cmd=$(tail -1 <<< "$out")
if has "--exit-interval 30 " "$cmd" && ! has "--load " "$cmd" && ! has "--save " "$cmd"; then ok "plain smoke unchanged"; else bad "plain smoke"; fi
out=$(SIM_DATA_LIST=$D/fake.tsv SMOKE_LOAD=$D/nothing bash "$L" oracle_b --smoke 30 --local 2>&1); rc=$?
if [ $rc = 1 ] && has "SMOKE_LOAD 에 체크포인트 없음" "$out"; then ok "SMOKE_LOAD without tracker refused"; else bad "SMOKE_LOAD missing rc=$rc"; fi

# 5. oracle_collect: 가중치만(finetune), 1노드, speed off, Paloma 끔, 수집 인자
out=$(ORACLE_COLLECT_SRC=$SRC ORACLE_COLLECT_OUT=$D/col/at bash "$L" oracle_collect --smoke 1 --dry-run 2>&1); rc=$?; cmd=$(tail -1 <<< "$out")
if [ $rc = 0 ] && has "--exit-interval 1 --pretrained-checkpoint $SRC --ckpt-format torch_dist " "$cmd" \
   && has "--moe-oracle-collect $D/col/at --moe-oracle-collect-rows 65536 --moe-oracle-collect-seqs 64" "$cmd" \
   && ! has "--paloma" "$cmd" && ! has "--cuda-graph" "$cmd" && ! has "--save " "$cmd" && has "^ scale    : 1 node" "$out" \
   && has "key token)" "$out"; then ok "oracle_collect smoke-1 dry-run"
else bad "oracle_collect rc=$rc"; echo "$out" | tail -3; fi

# 6. 다른 프리셋은 그대로(PRESET_LOAD_DIR 기본 빈 값)
out=$(bash "$L" token_qb --dry-run 2>&1); cmd=$(tail -1 <<< "$out")
if has "--save $RUNS_ROOT/token_qb/checkpoints --load $RUNS_ROOT/token_qb/checkpoints " "$cmd" && ! has "^ resume" "$out"; then ok "token_qb unchanged"
else bad "token_qb changed"; fi
[ -d "$RUNS_ROOT/oracle_warmup/checkpoints" ] && bad "dry-run created a checkpoint folder"
exit $fail
