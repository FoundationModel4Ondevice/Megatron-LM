# Token MoE(Run 2, QB): token.sh 와 같고 균형만 다르다 — 결정 34(12-20 사용자): aux loss 대신 Quantile Balancing(Kimi K3 방식).
#   1:23 배치(첫 1층 dense FFN 4096, 나머지 23층 MoE), 64 x 768 SwiGLU top-4 + shared 1024, FP32 라우터, dropless, EP 8,
#   alltoall(PRESET_SPEED=full 이면 flex/ncclep + router fusion + EP overlap + attn CUDA graph).
#   균형 = quantile_balancing, estimation scope global_batch(K3 히스토그램, bins 1000), aux coeff 0, z-loss 없음(K3 와 같게).
#   gating = sigmoid(global_batch QB 가 요구; transformer_config.py). top-k(4) 확률은 합 1 로 정규화된다(moe_utils: sigmoid, topk > 1).
#   QB 상태: 라우터 버퍼 expert_bias(=K3 beta, 체크포인트에 저장)·qb_bin_bounds(저장)·qb_histogram(global batch 마다 0 으로 초기화, 저장 안 함).
#   버퍼는 파라미터가 아니라 기대 파라미터 수는 token 과 같다 → PARAM_KEY=token
#   (total 4,754,951,424 / active 685,165,824 / 로그(rank, EP 8) 956,484,864).
#   token.sh 는 손대지 않는다 — 보관된 aux-loss 런(잡 643894)의 기록.
PARAM_KEY=token
# micro 2: token.sh 와 같다(micro 4 는 1노드 smoke OOM). env MICRO_BATCH 로 덮어쓸 수 있다.
MICRO_BATCH=${MICRO_BATCH:-2}
MODEL_ARGS=()
MOE_ARGS=(
  --num-experts 64
  --moe-layer-freq '[0]*1+[1]*23'
  --moe-ffn-hidden-size 768
  --moe-shared-expert-intermediate-size 1024
  --moe-router-topk 4
  --moe-router-score-function sigmoid
  --moe-router-load-balancing-type quantile_balancing
  --moe-router-quantile-balancing-estimation-scope global_batch
  --moe-router-qb-num-bins 1000
  --moe-aux-loss-coeff 0
  --moe-router-dtype fp32
  --moe-token-dispatcher-type alltoall
  --moe-grouped-gemm
  --moe-permute-fusion   # route_prev_01 SPEED_ARGS(261024_route_prev/common.sh)
  --expert-model-parallel-size 8
  --moe-per-layer-logging
)
EXTRA_ARGS=()
# 속도 전용 설정(launch.sh 2b절): token.sh 와 같은 full. QB global_batch 는 fused router(TE QB 히스토그램 출력)로 돈다.
PRESET_SPEED=full
