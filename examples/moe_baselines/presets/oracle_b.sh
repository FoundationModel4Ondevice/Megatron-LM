# Oracle-MoE 변형 B — "Oracle-MoE (simplified)"(설계 docs/plans/2026-12-25-oracle-moe-design.md 2.2, 결정 #56).
#   원문(Zhou et al., ICML 2025)의 세 기둥: token-MoE warm-up(oracle_warmup, 2,384 step) -> oracle space(SVD r=64 + spherical
#   K-means k=64, 한 번, 고정) -> 학습 gate 없는 최근접 중심 라우팅. 원문의 semantic group 평균 대신 같은 층 attention 출력 a_t.
#   logits = 4 · cos(normalize((a_t − μ) P), Ĉ) (no_grad, 고정 버퍼) -> top-4 of sigmoid(logits) = 가장 가까운 중심 4개,
#   가중치 = 고른 4개의 sigmoid 를 합 1 로 정규화(거리가 가까울수록 큼, 학습 안 됨 — 결정 #56 Ruling).
#   균형 장치 없음(12-25 사용자: 원문대로): QB bias 없음(load-balancing none), aux loss 0, z-loss 없음. 설계 문서의 oracle_qb 대신
#   이 이름(oracle_b)을 쓴다. dropless 그대로 — 쏠리면 expert 쪽 메모리가 늘 수 있다(OOM 시 MICRO_BATCH=1).
#   나머지(모델·expert·shared·EP 8·스케줄·데이터)는 token_qb 와 같다. 체크포인트에서만 시작(REQUIRE_CKPT): tools/oracle_init.py 가
#   runs/oracle_warmup iter 2384 를 runs/oracle_b/checkpoints/iter_0002384 로 바꿔 둔다(gate·QB 버퍼·gate 옵티마이저 상태 삭제,
#   oracle 버퍼 추가, 나머지 그대로) -> 2,385 부터 47,684 까지 같은 스케줄·데이터 순서.
#   파라미터: token − 23 x 64 x 1280 = total 4,753,067,264 / active 683,281,664 / rank 로그(EP 8) 954,600,704 (PARAM_KEY=oracle_b;
#   oracle 버퍼 23 x (2048 + 2048x64 + 64x64)는 파라미터 아님).
#   속도 off(oracle_a 와 같은 이유).
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
if [ ! -f "$REPO_ROOT/megatron/core/transformer/moe/oracle_router.py" ]; then
  echo "[ERROR] $PRESET: REPO_ROOT=$REPO_ROOT 에 oracle 구현이 없다 — REPO_ROOT=<Megatron-LM-oracle> 로 실행" >&2
  exit 1
fi
PARAM_KEY=oracle_b
REQUIRE_CKPT=1
PRESET_SPEED=off
MOE_ARGS=(
  --num-experts 64
  --moe-layer-freq '[0]*1+[1]*23'
  --moe-ffn-hidden-size 768
  --moe-shared-expert-intermediate-size 1024
  --moe-router-topk 4
  --moe-router-score-function sigmoid
  --moe-router-load-balancing-type none
  --moe-aux-loss-coeff 0
  --moe-router-dtype fp32
  --moe-token-dispatcher-type alltoall
  --moe-grouped-gemm
  --moe-permute-fusion
  --expert-model-parallel-size 8
  --moe-per-layer-logging
  --moe-oracle-routing centroid
  --moe-oracle-rank 64
  --moe-oracle-scale 4
)
