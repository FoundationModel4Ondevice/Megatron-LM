#!/bin/bash
# E2 GPU gate: warmup -> upcycle -> Lory, with the switch-continuity, optimizer-carry and Lory self-resume checks.
#   1 node x 8 GPU inside a moe-gpu-dev job (never a production job):
#     GTEST_JOB=<dev jobid> GPUS=8 research/runs/tools/gtest.sh bash examples/moe_baselines/tests/lory_smoke_gpu.sh
#   Stages (STAGES, default all, in this order; N = WARM_ITERS default 50, M = RESUME_END default N+10):
#     warm   lory_warmup --smoke N (1 expert, saves iter N)
#     up     tools/lory_upcycle.py -> e2_lory_smoke iter N (16 experts); hardlink copy -> e2_loryB_smoke
#     ctrl   control: copy of the warmup checkpoint, 1 more step on the 1-expert preset (micro 1), saves N+1
#     a1     Lory run A: N -> N+1 from the upcycled checkpoint, saves N+1 (Lory's own 16-expert save)
#     switch I2: |loss@N+1 ctrl - Lory| < 1e-3 (fails the script); I4: optimizer state carried (lory_ckpt_compare.py switch)
#     a2     Lory run A resumed from its own iter N+1 -> M, saves M
#     b      Lory run B: N -> M straight through from the (copied) upcycled checkpoint, saves M
#     c      Lory run C: the same as B again (noise floor: training is not bitwise deterministic)
#     resume I3: A loaded iter N+1 and continued at N+2; loss@N+1..M A vs B within 1e-3; state at M: |A-B| within
#            3x the B-vs-C run-to-run difference (or 2% of the state's movement N+1 -> M), per tensor
#     clean  deletes every e2_*_smoke run dir (KEEP=1 keeps them)
#   Every stage fails the script (exit 1) on a non-zero rc or a failed check. Logs: $OUT (default runs/scratch-e2).
#   No S3: smoke runs have OFFLOAD_CKPT=0. Data: the full sim list on /groups (SIM_DATA_LIST, --local does not stage).
set -u
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
cd "$REPO" || exit 1
R=/groups/AI-LMM/users/taehwak.kwon/research/runs; S=${OUT:-$R/scratch-e2}; mkdir -p "$S"
export SIM_DATA_LIST=${SIM_DATA_LIST:-/groups/AI-LMM/users/taehwak.kwon/exp/fwe-simbatch/full/out/sim.tsv}
export SMOKE_CKPT=1 SAVE_INTERVAL=100000 OFFLOAD_CKPT=0
unset MOE_SPEED
N=${WARM_ITERS:-50}; N1=$((N + 1)); M=${RESUME_END:-$((N + 10))}
L=examples/moe_baselines/launch.sh
CMP=(python examples/moe_baselines/tests/lory_ckpt_compare.py)
STAGES=${STAGES:-"warm up ctrl a1 switch a2 b c resume clean"}
WCK=$R/e2_lory_warmup_smoke/checkpoints; ACK=$R/e2_lory_smoke/checkpoints; BCK=$R/e2_loryB_smoke/checkpoints
CCK=$R/e2_ctrl_smoke/checkpoints; C2CK=$R/e2_loryC_smoke/checkpoints
it() { printf 'iter_%07d' "$1"; }
die() { echo "[$(date +%T)] FAIL: $*"; exit 1; }
step() {  # step <name> <cmd...>: run, log to $S/<name>.out, fail on rc != 0
  local name=$1; shift
  echo "[$(date +%T)] $name: $*"
  "$@" > "$S/$name.out" 2>&1; local rc=$?
  echo "[$(date +%T)] $name rc=$rc"
  [ "$rc" = 0 ] || { tail -5 "$S/$name.out"; die "$name rc=$rc ($S/$name.out)"; }
}
# Copy of a checkpoint dir: iteration dirs as hardlinks (the trainer only reads them; saves make new dirs),
#   trackers as real copies (saves rewrite them in place).
clone() { rm -rf "$2"; mkdir -p "$2"; cp -al "$1"/iter_* "$2/" && cp "$1"/latest_* "$2/"; }

for i in $(seq 60); do U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "${U:-0}" -lt 2048 ] && break; sleep 5; done
echo "gpu max used before start: $U MiB"
for st in $STAGES; do case $st in
  warm) rm -rf "$R/e2_lory_warmup_smoke"
        step warm env RUN_NAME=e2_lory_warmup bash $L lory_warmup --smoke "$N" --local ;;
  up)   rm -rf "$R/e2_lory_smoke" "$R/e2_loryB_smoke"
        step up python examples/moe_baselines/tools/lory_upcycle.py --src "$WCK" --dst "$ACK" --num-experts 16 \
          --expect-iteration "$N"
        clone "$ACK" "$BCK" || die "copy for run B" ;;
  ctrl) clone "$WCK" "$CCK" || die "copy for ctrl"
        step ctrl env MICRO_BATCH=1 RUN_NAME=e2_ctrl bash $L lory_warmup --smoke "$N1" --local ;;
  a1)   step lory_a1 env RUN_NAME=e2_lory bash $L lory --smoke "$N1" --local ;;
  switch)
        echo "[I2] loss continuity at the switch (same batch $N1, same function)"
        "${CMP[@]}" loss --log-a "$S/ctrl.out" --log-b "$S/lory_a1.out" --iters "$N1" --tol 1e-3 || die "I2 continuity"
        echo "[I4] optimizer state through the upcycle"
        "${CMP[@]}" switch --base "$WCK/$(it "$N")" --ctrl "$CCK/$(it "$N1")" --lory "$ACK/$(it "$N1")" \
          --log-ctrl "$S/ctrl.out" --log-lory "$S/lory_a1.out" --experts 16 || die "I4 carry-over" ;;
  a2)   step lory_a2 env RUN_NAME=e2_lory bash $L lory --smoke "$M" --local ;;
  b)    step lory_b env RUN_NAME=e2_loryB bash $L lory --smoke "$M" --local ;;
  c)    rm -rf "$C2CK"; mkdir -p "$C2CK" && cp -al "$ACK/$(it "$N")" "$C2CK/" && echo "$N" > "$C2CK/latest_checkpointed_iteration.txt" \
          && cp "$WCK/latest_train_state.pt" "$C2CK/" || die "copy for run C"
        step lory_c env RUN_NAME=e2_loryC bash $L lory --smoke "$M" --local ;;
  resume)
        echo "[I3] Lory resumes from its own 16-expert checkpoint"
        grep -qE "successfully loaded checkpoint from $ACK .* at iteration $N1 *\$" "$S/lory_a2.out" \
          || die "lory_a2 did not load $ACK at iteration $N1"
        first=$(grep -m1 -oE ' iteration +[0-9]+/' "$S/lory_a2.out" | grep -oE '[0-9]+')
        [ "$first" = $((N1 + 1)) ] || die "lory_a2 first iteration $first, want $((N1 + 1))"
        echo "  ok   loaded iter $N1 from $ACK, first trained iteration $first"
        echo "  noise floor: run A and run B from the same upcycled checkpoint at $N1:"
        "${CMP[@]}" loss --log-a "$S/lory_a1.out" --log-b "$S/lory_b.out" --iters "$N1" --tol 1e-3 || die "A1 vs B at $N1"
        "${CMP[@]}" loss --log-a "$S/lory_a2.out" --log-b "$S/lory_b.out" --iters $(seq $((N1 + 1)) "$M") --tol 1e-3 \
          || die "I3 loss after resume"
        "${CMP[@]}" same --a "$ACK/$(it "$M")" --b "$BCK/$(it "$M")" --ref "$ACK/$(it "$N1")" --noise "$C2CK/$(it "$M")" \
          || die "I3 state after resume" ;;
  clean)
        if [ "${KEEP:-0}" = 1 ]; then echo "KEEP=1: run dirs kept"
        else du -sh "$R"/e2_*_smoke 2>/dev/null; rm -rf "$R"/e2_*_smoke; echo "[$(date +%T)] removed e2_*_smoke"; fi ;;
  *) die "unknown stage $st" ;;
esac; done
echo "[$(date +%T)] ALL PASS ($STAGES)"
