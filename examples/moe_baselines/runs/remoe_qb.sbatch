#!/bin/bash
#SBATCH --job-name=moe-remoe-qb
#SBATCH --partition=gpu-dit-queue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --exclude=gpu-dit-queue-st-p5-node-2
#SBATCH --output=/groups/AI-LMM/users/taehwak.kwon/research/runs/remoe_qb/logs/sbatch_%j.out
# =============================================================================================
# 제출 스크립트 — preset "remoe_qb": ReMoE(arXiv 2605.27081) router-only 파인튜닝 — token_qb(iter 47684) 위, 전체 손실(λ_KL 0.45, λ_R 0.2, λ_S/λ_Lag 0.05, λ_WS 0.01).
#   1노드 x 8 GPU(EP 8, DP 8), micro 1, global 8 x 8192, 2,000 update(약 131M 토큰), AdamW 5e-5.
#   데이터는 사전학습이 쓴 앞 12,207,104 샘플 뒤부터(--train-data-skip-samples). 자세한 내용: presets/remoe_qb.sh.
#
#   sbatch examples/moe_baselines/runs/remoe_qb.sbatch          # gpu-dit-queue (node-2 제외) — 아직 제출하지 않음
#   DRY_RUN=1 bash examples/moe_baselines/runs/remoe_qb.sbatch  # 제출 없이 최종 srun/torchrun 명령만 출력
#
#   코드 트리: 이 플래그들(--freeze-all-but-router, --moe-remoe-*, --train-data-skip-samples)은 Megatron-LM-b2(브랜치
#     baselines-2)에만 있다. REPO 와 REPO_ROOT 를 b2 로 둔다. 잡이 도는 동안 b2 트리를 고치지 않는다.
#   체크포인트: runs/token_qb/checkpoints 는 읽기만 한다(--pretrained-checkpoint). 저장은 runs/<RUN_NAME>/checkpoints.
#     launch.sh 가드가 RUN_DIR·CKPT_DIR 이 token_qb 와 겹치면 시작하지 않는다.
#   이어 돌리기 불가: P_ref(원래 router)가 체크포인트에 없다 — 실패하면 새 RUN_NAME 으로 처음부터(약 30분 내외 추정).
#   제출 전: Slurm 은 --output 폴더를 만들지 않는다 — research/runs/remoe_qb/logs 를 먼저 만든다(두 프리셋의 sbatch 로그가 여기에).
#   데이터 겹침 확인(잡이 데이터 인덱스를 만든 뒤, CPU): python3 examples/moe_baselines/tools/check_data_skip.py
# =============================================================================================
set -euo pipefail
REPO=/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM-b2
DRY=()
if [ "${DRY_RUN:-0}" = 1 ]; then DRY=(--dry-run); else
  # 노드 목록 안전장치: node-2 가 섞였으면 바로 끝낸다(파티션을 바꿔 제출해도 같음).
  if scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -qx gpu-dit-queue-st-p5-node-2; then
    echo "[ERROR] gpu-dit-queue-st-p5-node-2 가 할당됐다 — 제외 노드" >&2; exit 1
  fi
fi
export REPO_ROOT=$REPO NNODES=${SLURM_NNODES:-1}
exec bash "$REPO/examples/moe_baselines/launch.sh" remoe_qb "${DRY[@]}"
