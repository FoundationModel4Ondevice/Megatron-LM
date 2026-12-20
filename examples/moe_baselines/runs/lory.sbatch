#!/bin/bash
#SBATCH --job-name=moe-lory
#SBATCH --partition=gpu-dit-queue
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --exclude=gpu-dit-queue-st-p5-node-2
#SBATCH --output=/groups/AI-LMM/users/taehwak.kwon/research/runs/lory/logs/sbatch_%j.out
# =============================================================================================
# 본 런 제출 스크립트 — Lory(Run 4) 100B 전체 파이프라인, 2노드 x 8 GPU(DP 16, EP 1):
#   1) warmup  : preset lory_warmup(expert 1개) 를 iteration 2,384(5B 토큰)까지 -> research/runs/lory_warmup/checkpoints
#   2) upcycle : tools/lory_upcycle.py 가 warmup 마지막 체크포인트의 expert 를 16개로 복제(라우터 새 init, 옵티마이저 상태·
#                iteration·LR 스케줄·데이터 위치 유지) -> research/runs/lory/checkpoints/iter_0002384
#   3) lory    : preset lory 가 2,385 step 부터 47,684 step 까지(같은 LR 스케줄·데이터 순서) -> research/runs/lory/checkpoints
#
#   sbatch examples/moe_baselines/runs/lory.sbatch                  # gpu-dit-queue (node-2 제외). gpu-aisystem-queue 에는 제출하지 않는다
#   DRY_RUN=1 bash examples/moe_baselines/runs/lory.sbatch          # 제출 없이 단계 판단과 각 단계의 명령만 출력
#
#   이어 돌리기(어느 단계에서 끊겨도): 같은 스크립트를 다시 sbatch 한다. 단계는 디스크 상태로 정한다.
#     - runs/lory/checkpoints 에 트래커가 있으면 1·2 를 건너뛰고 3 을 최신 체크포인트에서 이어간다.
#     - 없으면: warmup 트래커가 2,384 가 아니면 1 을 (그 체크포인트에서 이어) 돌리고, 2 -> 3.
#     - upcycle 은 임시 디렉터리에 쓰고 rename 한 뒤 트래커를 마지막에 쓴다: 중간에 끊기면 다음 실행이 처음부터 다시 한다.
#     - upcycle 은 <lory>/checkpoints 에 warmup 다음 iteration(트래커·iter_*)이 하나라도 있으면 --force 여부와 상관없이 거부한다:
#       Lory 가 자기 체크포인트를 저장한 뒤에는 2,384 로 되감기지 않는다(tools/lory_upcycle.py).
#   체크포인트: launch.sh 가 각 런(lory_warmup, lory)을 S3(OFFLOAD_S3_ROOT/<런 이름>/iter_*)로 이관한다. 로컬 삭제는 S3 검증이 끝나고
#     트래커가 가리키는 iter 도 최신 2개도 아닌 것만(tools/ckpt_offload.py, 자동 prune 없음). 그래서 warmup 의 마지막 iter_0002384
#     (warmup 폴더의 트래커이자 최신)는 로컬에 남고, upcycle 이 로컬에서 읽는다. 그래도 없으면 upcycle 전에 [ERROR] 로 끝낸다
#     (S3 에서 research/runs/lory_warmup/checkpoints/iter_0002384 로 되돌린 뒤 다시 sbatch).
#   데이터: launch.sh 가 단계마다(warmup, lory) 노드 NVMe 로 S3 원본을 복사한다(tools/stage_sim.sh; 두 번째는 이미 있는 파일을 건너뜀).
#   Paloma 검증: iteration 0(warmup 시작), 500 step 마다, 각 단계의 마지막 step(warmup 은 --exit-interval 2384, upcycle 전 모델)에서.
#     Lory 는 2,384 에서 이어 시작하므로 시작 평가는 없고 2,500 부터 500 마다 + 47,684.
#   속도 설정: Lory·warmup 은 off 만 된다(launch.sh 2b절). MOE_SPEED 를 off 가 아닌 값으로 주면 노드에서 아무것도 하기 전에 끝낸다.
#   재개는 같은 DP 크기(같은 노드 수)에서만(token.sbatch 참고). 저장 주기 2000 step(SAVE_INTERVAL).
#   런 이름: RUN_NAME(기본 lory), WARM_RUN_NAME(기본 lory_warmup). --output 경로는 바뀌지 않으므로 필요하면 sbatch -o 도 같이.
#   제출: 다른 본 런처럼 고정 worktree 에서(아래 REPO 줄을 그 worktree 로 바꾼 사본을 sbatch). 이 파일의 나머지 경로(launch.sh,
#     upcycle, REPO_ROOT = 학습 코드)는 모두 REPO 에서 나온다.
#   제출 전 조건: research/runs/lory/logs 폴더(Slurm 은 --output 폴더를 안 만든다). 데이터 점검은 launch.sh 가 한다.
#   시험: tests/test_lory_pipeline.sh(가짜 런처로 단계 판단), tests/lory_smoke_gpu.sh(1노드 GPU: 전환 loss·옵티마이저 상태·Lory 재개).
#     2노드(DP 16) 전체 파이프라인은 아직 실제로 돌려 보지 않았다.
# =============================================================================================
set -euo pipefail
REPO=/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM
HERE=${LORY_SBATCH_TEST_DIR:-$REPO/examples/moe_baselines}   # (tests/test_lory_pipeline.sh 만 가짜 런처로 바꾼다)
export REPO_ROOT=$REPO   # common.sh 의 학습 코드 경로(pretrain_gpt.py·PYTHONPATH)도 같은 worktree 로: 환경에 다른 값이 있어도
RUNS_ROOT=${RUNS_ROOT:-/groups/AI-LMM/users/taehwak.kwon/research/runs}
if [ "${MOE_SPEED:-off}" != off ]; then
  echo "[ERROR] MOE_SPEED=$MOE_SPEED: Lory·warmup 은 off 만(launch.sh 2b절)" >&2; exit 1
fi
DRY=()
if [ "${DRY_RUN:-0}" = 1 ]; then DRY=(--dry-run); else
  # 노드 목록 안전장치: node-2 가 섞였으면 바로 끝낸다(파티션을 바꿔 제출해도 같음).
  if scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -qx gpu-dit-queue-st-p5-node-2; then
    echo "[ERROR] gpu-dit-queue-st-p5-node-2 가 할당됐다 — 제외 노드" >&2; exit 1
  fi
fi
export NNODES=${SLURM_NNODES:-2} RUNS_ROOT
LORY_RUN=${RUN_NAME:-lory}
WARM_RUN=${WARM_RUN_NAME:-lory_warmup}
WARM_ITERS=${LORY_WARMUP_ITERS:-2384}   # 5B 토큰 = 2,384 x 256 x 8192
NUM_EXPERTS=16
WARM_CK=$RUNS_ROOT/$WARM_RUN/checkpoints
LORY_CK=$RUNS_ROOT/$LORY_RUN/checkpoints
CONTAINER_IMAGE=${CONTAINER_IMAGE:-/opt/dlami/nvme/$(id -un)/images/ngc-pytorch-26.11-py3.sqsh}
tracker() { local t; t=$(cat "$1/latest_checkpointed_iteration.txt" 2>/dev/null || true); echo "${t:-0}"; }
say() { echo "[lory.sbatch $(date +%H:%M:%S)] $*"; }

if [ -s "$LORY_CK/latest_checkpointed_iteration.txt" ]; then
  say "lory 체크포인트 있음(iter $(tracker "$LORY_CK")): warmup·upcycle 건너뜀"
else
  # ---- 1) warmup -------------------------------------------------------------------------------
  W=$(tracker "$WARM_CK")
  if [ "$W" -gt "$WARM_ITERS" ]; then
    say "[ERROR] warmup 트래커 $W > $WARM_ITERS — warmup 이 너무 멀리 갔다(손으로 확인)" >&2; exit 1
  elif [ "$W" != "$WARM_ITERS" ]; then
    say "1) warmup: $WARM_RUN iter $W -> $WARM_ITERS"
    RUN_NAME=$WARM_RUN LORY_WARMUP_ITERS=$WARM_ITERS bash "$HERE/launch.sh" lory_warmup "${DRY[@]}"
    if [ "${DRY_RUN:-0}" != 1 ] && [ "$(tracker "$WARM_CK")" != "$WARM_ITERS" ]; then
      say "[ERROR] warmup 이 끝났는데 트래커가 $(tracker "$WARM_CK") (기대 $WARM_ITERS)" >&2; exit 1
    fi
  else
    say "1) warmup 완료(iter $W)"
  fi
  # ---- 2) upcycle (컨테이너, 노드 1개, CPU) -------------------------------------------------------
  WARM_ITER_DIR=$WARM_CK/$(printf 'iter_%07d' "$WARM_ITERS")
  if [ "${DRY_RUN:-0}" != 1 ] && [ ! -d "$WARM_ITER_DIR" ]; then
    say "[ERROR] $WARM_ITER_DIR 가 로컬에 없다(트래커는 $WARM_ITERS). S3 이관본에서 되돌린 뒤 다시 sbatch" >&2; exit 1
  fi
  say "2) upcycle: $WARM_CK (iter $WARM_ITERS) -> $LORY_CK, expert 1 -> $NUM_EXPERTS"
  UP=(python "$HERE/tools/lory_upcycle.py" --src "$WARM_CK" --dst "$LORY_CK"
      --num-experts "$NUM_EXPERTS" --expect-iteration "$WARM_ITERS")
  if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${UP[@]}"; echo
  else
    mkdir -p "$RUNS_ROOT/$LORY_RUN/logs"
    # ensure_sqsh 와 upcycle 을 같은 노드(할당의 첫 노드)에 고정한다: 이미지는 노드 로컬 NVMe 에 있다.
    NODE1=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
    if [ "${SKIP_ENSURE_SQSH:-0}" != 1 ]; then
      srun --nodes 1 --ntasks 1 -w "$NODE1" /groups/AI-LMM/users/taehwak.kwon/exp/engram-host-speed/ensure_sqsh.sh
    fi
    if ! srun --nodes 1 --ntasks 1 -w "$NODE1" --container-image "$CONTAINER_IMAGE" \
        --container-mounts /groups:/groups,/users:/users --no-container-mount-home --container-workdir "$REPO" \
        env PYTHONPATH="$REPO" "${UP[@]}" 2>&1 | tee -a "$RUNS_ROOT/$LORY_RUN/logs/upcycle_${SLURM_JOB_ID}.log" \
       || [ "$(tracker "$LORY_CK")" != "$WARM_ITERS" ]; then
      say "[ERROR] upcycle 실패(트래커 $(tracker "$LORY_CK"))" >&2; exit 1
    fi
  fi
fi

# ---- 3) Lory: 최신 체크포인트에서 이어간다(launch.sh --load) ------------------------------------
say "3) lory: $LORY_RUN"
RUN_NAME=$LORY_RUN exec bash "$HERE/launch.sh" lory "${DRY[@]}"
