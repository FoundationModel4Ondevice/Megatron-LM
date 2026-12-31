# Token MoE(Run 2): 1:23 배치(첫 1층 dense FFN 4096, 나머지 23층 MoE), 64 x 768 SwiGLU top-4 + shared 1024, softmax,
#   FP32 라우터, dropless(capacity factor 없음), alltoall, EP 8. 균형 = global_aux_loss 1e-2 + z-loss 1e-3.
#   기대 파라미터: total 4,754,951,424 / active 685,165,824 / 로그(rank, EP 8) 956,484,864 (expected_params.json "token").
#   Galvatron launch_moe.sh MOE_PRESET=active64, DENSE_FIRST=1 과 같은 값.
PARAM_KEY=token
# micro 4 는 1노드 smoke 에서 OOM(12-19: 출력층 bf16 logits 7.8GiB 할당 실패, 73GiB 사용 중). EP 8 이라 4노드도 GPU 당 메모리는 같다.
#   Galvatron launch_moe.sh 의 MoE 기본값도 2. env MICRO_BATCH 로 덮어쓸 수 있다.
MICRO_BATCH=${MICRO_BATCH:-2}
MODEL_ARGS=()
MOE_ARGS=(
  --num-experts 64
  --moe-layer-freq '[0]*1+[1]*23'
  --moe-ffn-hidden-size 768
  --moe-shared-expert-intermediate-size 1024
  --moe-router-topk 4
  --moe-router-score-function softmax
  --moe-router-load-balancing-type global_aux_loss
  --moe-aux-loss-coeff 1e-2
  --moe-z-loss-coeff 1e-3
  --moe-router-dtype fp32
  --moe-token-dispatcher-type flex   # 12-20 속도: ncclep(TE ep). 수식 같음, runs/speed/REPORT.md
  --moe-router-fusion
  --overlap-moe-expert-parallel-comm
  --moe-grouped-gemm
  --moe-permute-fusion   # route_prev_01 SPEED_ARGS(261024_route_prev/common.sh)
  --expert-model-parallel-size 8
  --moe-per-layer-logging
)
EXTRA_ARGS=(--cuda-graph-impl transformer_engine --cuda-graph-modules attn)
export CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_GRAPH_REGISTER=0
