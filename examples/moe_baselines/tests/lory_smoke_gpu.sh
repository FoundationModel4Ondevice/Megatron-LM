#!/bin/bash
# E2 GPU gate (1 node, 8 GPU, inside research/runs/tools/gtest.sh GPUS=8):
#   warm: lory_warmup --smoke 50 (saves iter 50) -> up: lory_upcycle.py -> ctrl: copy of the warmup ckpt, 1 more step on the
#   1-expert preset -> lory: lory --smoke 100 from the upcycled ckpt.
#   Continuity check (ruling 3, |diff| < 1e-3): 'lm loss' at iteration 51 in $S/ctrl.out vs $S/lory.out (same batch, same weights).
#   12-20 result: 9.943043 vs 9.943043. Output: research/runs/{e2_lory_warmup,e2_ctrl,e2_lory}_smoke, logs in $S (S=runs/scratch-e2).
#   GPUS=8 research/runs/tools/gtest.sh bash examples/moe_baselines/tests/lory_smoke_gpu.sh   (STAGES="warm up ctrl lory")
set -u
cd /groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM
R=/groups/AI-LMM/users/taehwak.kwon/research/runs; S=${OUT:-$R/scratch-e2}; mkdir -p $S
export SIM_DATA_LIST=/groups/AI-LMM/users/taehwak.kwon/exp/fwe-simbatch/full/rehearsal/out3/sim.tsv
export SMOKE_CKPT=1 PRUNE_CKPT=0 SAVE_INTERVAL=100000
L=examples/moe_baselines/launch.sh
STAGES=${STAGES:-"warm up ctrl lory"}
for i in $(seq 60); do U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "${U:-0}" -lt 2048 ] && break; sleep 5; done
echo "gpu max used before start: $U MiB"
for st in $STAGES; do case $st in
  warm) rm -rf $R/e2_lory_warmup_smoke; RUN_NAME=e2_lory_warmup bash $L lory_warmup --smoke 50 --local > $S/warm.out 2>&1; rc=$?; echo "warm rc=$rc"; [ $rc = 0 ] || exit 1;;
  up)   rm -rf $R/e2_lory_smoke; python examples/moe_baselines/tools/lory_upcycle.py --src $R/e2_lory_warmup_smoke/checkpoints \
          --dst $R/e2_lory_smoke/checkpoints --num-experts 16 --expect-iteration 50 ${UP_EXTRA:-} > $S/up.out 2>&1; rc=$?; echo "up rc=$rc"; [ $rc = 0 ] || exit 1;;
  ctrl) rm -rf $R/e2_ctrl_smoke; mkdir -p $R/e2_ctrl_smoke; cp -r $R/e2_lory_warmup_smoke/checkpoints $R/e2_ctrl_smoke/
        MICRO_BATCH=1 RUN_NAME=e2_ctrl bash $L lory_warmup --smoke 51 --local > $S/ctrl.out 2>&1; rc=$?; echo "ctrl rc=$rc";;
  lory) RUN_NAME=e2_lory bash $L lory --smoke ${LORY_END:-100} --local > $S/lory.out 2>&1; echo "lory rc=$?";;
esac; done
grep -h -E " iteration +51/" $S/ctrl.out $S/lory.out | sed -E 's/.*lm loss: ([0-9.E+-]+).*/loss@51 \1/'
