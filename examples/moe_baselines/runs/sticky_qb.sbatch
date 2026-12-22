#!/bin/bash
#SBATCH --job-name=moe-sticky-qb
#SBATCH --partition=gpu-dit-queue
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --exclude=gpu-dit-queue-st-p5-node-2
#SBATCH --output=/groups/AI-LMM/users/taehwak.kwon/research/runs/sticky_qb/logs/sbatch_%j.out
# =============================================================================================
# 본 런 제출 스크립트 — preset "sticky_qb" 100B (47,684 step), 2노드 x 8 GPU(DP 16; EP 8 이 노드 안).
#   StickyMoE(arXiv 2607.08780) = token_qb + routing-consistency loss(λ = STICKY_LAMBDA, 필수). 처음부터.
#
#   STICKY_LAMBDA=0.1 sbatch examples/moe_baselines/runs/sticky_qb.sbatch          # gpu-dit-queue (node-2 제외)
#   DRY_RUN=1 STICKY_LAMBDA=0.1 bash examples/moe_baselines/runs/sticky_qb.sbatch   # 제출 없이 최종 srun/torchrun 명령만 출력
#
#   코드 트리: 이 플래그(--moe-router-consistency-loss-coeff)는 Megatron-LM-b2(브랜치 baselines-2)에만 있다.
#     그래서 REPO 와 REPO_ROOT(common.sh: pretrain_gpt.py·PYTHONPATH)를 b2 로 둔다. research/Megatron-LM 은 쓰지 않는다.
#     잡이 도는 동안 b2 트리(이 스크립트·launch.sh·프리셋·megatron/)를 고치지 않는다.
#   런 이름: 기본 sticky_qb_l<λ> (research/runs/sticky_qb_l<λ>/{logs,checkpoints,tensorboard}). RUN_NAME 으로 바꿀 수 있다.
#   제출 전: Slurm 은 --output 폴더를 만들지 않는다 — research/runs/sticky_qb/logs 를 먼저 만든다(모든 λ 의 sbatch 로그가 여기에).
#   이어 돌리기: 같은 STICKY_LAMBDA(같은 RUN_NAME)로 다시 sbatch 하면 최신 체크포인트에서 이어간다. 같은 노드 수에서만.
#   그 밖의 동작(데이터 S3 -> NVMe 복사, 파라미터 검사, 체크포인트 이관)은 token_qb.sbatch 와 같다(launch.sh).
# =============================================================================================
set -euo pipefail
: "${STICKY_LAMBDA:?set STICKY_LAMBDA (StickyMoE λ), e.g. STICKY_LAMBDA=0.1 sbatch ...}"
REPO=/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM-b2
DRY=()
if [ "${DRY_RUN:-0}" = 1 ]; then DRY=(--dry-run); else
  # 노드 목록 안전장치: node-2 가 섞였으면 바로 끝낸다(파티션을 바꿔 제출해도 같음).
  if scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -qx gpu-dit-queue-st-p5-node-2; then
    echo "[ERROR] gpu-dit-queue-st-p5-node-2 가 할당됐다 — 제외 노드" >&2; exit 1
  fi
fi
export STICKY_LAMBDA REPO_ROOT=$REPO
export NNODES=${SLURM_NNODES:-2} RUN_NAME=${RUN_NAME:-sticky_qb_l${STICKY_LAMBDA}}
exec bash "$REPO/examples/moe_baselines/launch.sh" sticky_qb "${DRY[@]}"
