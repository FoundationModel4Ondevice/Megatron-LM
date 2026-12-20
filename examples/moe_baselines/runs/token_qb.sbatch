#!/bin/bash
#SBATCH --job-name=moe-token-qb
#SBATCH --partition=gpu-dit-queue
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --exclude=gpu-dit-queue-st-p5-node-2
#SBATCH --output=/groups/AI-LMM/users/taehwak.kwon/research/runs/token_qb/logs/sbatch_%j.out
# =============================================================================================
# 본 런 제출 스크립트 — preset "token_qb" 100B (47,684 step), 2노드 x 8 GPU(DP 16; EP 8 이 노드 안). Token MoE 를 Quantile Balancing(결정 34)으로, 처음부터.
#   aux-loss token 런(runs/token.sbatch, 잡 643894)을 대체한다 — 그 폴더(research/runs/token)는 보존. 실제 학습 인자·검사는 launch.sh 가 맡는다.
#
#   sbatch examples/moe_baselines/runs/token_qb.sbatch                         # gpu-dit-queue (node-2 제외). gpu-aisystem-queue 에는 제출하지 않는다
#   DRY_RUN=1 bash examples/moe_baselines/runs/token_qb.sbatch                # 제출 없이 최종 srun/torchrun 명령만 출력
#
#   이어 돌리기: 같은 스크립트를 다시 sbatch 하면 research/runs/token_qb/checkpoints 의 최신 체크포인트에서 이어간다(--load).
#   재개는 같은 DP 크기(같은 노드 수)에서만: layer-wise torch_dist 체크포인트는 DP rank 마다 담당 행렬이 달라 2노드 -> 4노드 같은 변경은 안 된다.
#   저장 주기 2000 step(SAVE_INTERVAL 로 바꿈). 런 이름은 RUN_NAME 으로 바꿀 수 있다(sbatch --export=ALL,RUN_NAME=...);
#   이때 --output 경로는 바뀌지 않으므로 필요하면 sbatch -o 도 같이 준다.
#   데이터: 잡 시작 때 노드마다 S3 원본(common.sh SIM_S3_LIST)을 NVMe(SIM_NVME_DIR)로 복사한 뒤 학습한다(launch.sh, tools/stage_sim.sh). 제출 전에는 S3 목록의 .bin/.idx 를 점검한다.
#     없으면 launch.sh 가 노드에서 바로 [ERROR] 로 끝낸다(--submit 은 제출 전에 막음).
#   주의: Slurm 은 --output 폴더를 만들지 않는다 — research/runs/<run>/logs 가 있어야 한다(token_qb 는 F5 에서 만들어 둠).
#   옵티마이저·구조는 route_prev_01 레시피(MuonH lr 5e-3, XSA, fan-in init) — launch.sh 2절.
# =============================================================================================
set -euo pipefail
REPO=/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM
DRY=()
if [ "${DRY_RUN:-0}" = 1 ]; then DRY=(--dry-run); else
  # 노드 목록 안전장치: node-2 가 섞였으면 바로 끝낸다(파티션을 바꿔 제출해도 같음).
  if scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -qx gpu-dit-queue-st-p5-node-2; then
    echo "[ERROR] gpu-dit-queue-st-p5-node-2 가 할당됐다 — 제외 노드" >&2; exit 1
  fi
fi
export NNODES=${SLURM_NNODES:-2} RUN_NAME=${RUN_NAME:-token_qb}
exec bash "$REPO/examples/moe_baselines/launch.sh" token_qb "${DRY[@]}"
