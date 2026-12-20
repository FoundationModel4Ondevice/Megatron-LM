# Lory(Run 4) 1단계 — dense warmup(결정: 100B 안에 포함, 5B 토큰 = 2,384 step).
#   구조는 Lory(lory.sh) 그대로에 expert 1개: 1:23 배치, MoE 층 = merge FFN 3072(SwiGLU, expert 1개라 merge 는 자명:
#   softmax 1개 = 1.0) + shared 1024 = dense 런의 FFN 4096 과 같은 폭. 라우터는 Linear(1280 -> 1)(출력 무관, grad 0).
#   LR 스케줄은 100B 전체(launch.sh: train-iters 47,684, warmup 2000, cosine 5e-3 -> 5e-4) 그대로이고,
#   EXIT_INTERVAL=2384 에서 저장 후 끝난다(--exit-interval). 데이터 순서도 47,684 step 기준 그대로(train-iters 를 줄이면
#   데이터셋 인덱스가 달라지므로 줄이지 않는다).
#   이어서 tools/lory_upcycle.py 가 이 체크포인트의 expert 를 16개로 복제하고(라우터 새 init) lory.sh 가 2,385 step 부터
#   이어간다. 전체 파이프라인: runs/lory.sbatch.
#   기대 파라미터: dense + 23 x 1280(라우터 1행) = 683,311,104 (expected_params.json "lory_warmup", EP 1).
PARAM_KEY=lory_warmup
# 683M 모델(dense 와 같은 크기): dense 와 같은 micro 4.
MICRO_BATCH=${MICRO_BATCH:-4}
EXIT_INTERVAL=${LORY_WARMUP_ITERS:-2384}
MODEL_ARGS=()
MOE_ARGS=(
  --num-experts "${_LORY_EXPERTS:-1}"   # lory.sh 가 16 으로 바꿔 source 한다
  --moe-layer-freq '[0]*1+[1]*23'
  --moe-ffn-hidden-size 3072
  --moe-shared-expert-intermediate-size 1024
  # Lory 는 top-k 가 없다(전체 softmax merge). 값은 쓰이지 않는다: moe_flops 는 Lory 면 merge FFN 1개 + merge 비용으로
  #   센다(E2). 1 은 E1 결정(active 파라미터 = topk 1 개)과 맞춘 것.
  --moe-router-topk 1
  --moe-router-pre-softmax   # TransformerConfig 가 topk 1 에 요구한다. Lory 는 TopKRouter 를 안 써서 효과 없음.
  --moe-router-score-function softmax
  # 논문: load-balancing loss·z-loss 없음(_validate_moe_lory 가 강제).
  --moe-router-load-balancing-type none
  --moe-router-dtype fp32
  --moe-lory
  --moe-lory-segment-size 256
  --expert-model-parallel-size 1
)
EXTRA_ARGS=()
# 속도 설정 없음(F4): attn CUDA graph(graph)는 _validate_moe_lory 가 거부("CUDA graphs are not supported"), dispatcher·EP 가 없어
#   a2a/full 도 해당 없음. lory.sh 도 이 값을 물려받는다.
PRESET_SPEED=off
