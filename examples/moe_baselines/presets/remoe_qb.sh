# ReMoE(ICML 2026, arXiv 2605.27081 "Boosting Expert Reuse through Router Fine-Tuning in Memory-Constrained MoE LLM
#   Inference") — 학습이 끝난 Token MoE QB(runs/token_qb, iter 47684) 위에서 router 만 파인튜닝한다(사전학습 아님).
#   계획 docs/plans/2026-12-22-baselines-2-impl.md S2 Ruling, 조사 docs/plans/2026-12-22-baseline-research-findings.json(ReMoE).
#
#   손실(논문 Eq.3, App. D.1): L = CE + λ_KL·KL(P‖sg P_ref) + α_r(t)·λ_R·Reuse + α_l(t)·(λ_S·Smooth + λ_Lag·Lag + λ_WS·WS)
#     λ_KL 0.45, λ_Reuse 0.2(warmup 400), λ_Smooth 0.05·λ_Lag 0.05·λ_WS 0.01(warmup 800), D={1,2,4,8,16}, 층 평균.
#     P_t = router 의 정규화 sigmoid(bias 없는 raw logits; sticky_qb 와 같은 g), E_{t-1} = QB bias 가 들어간 실제 top-4(stop-grad).
#     P_ref = 로드한 token_qb router 의 FP32 사본(학습 시작 때 한 번). 구현: megatron/core/transformer/moe/remoe.py,
#     router.py TopKRouter.apply_remoe_loss, training.py _freeze_all_but_router·_setup_remoe_reference.
#   논문에 없는 값(플래그로 바꿀 수 있다): W(working-set 창) = 16(논문 lag 최대값), KL·entropy 의 ε 없음(정확한 log-prob),
#     두 warmup 은 App. D.1 대로 따로(같게 두면 Eq.3 의 α_t 하나), α_t = min(1, t/T_warm), t = 지금 계산하는 update 번호(1부터).
#   우리 적응: 8192 행에 여러 문서가 이어 붙어 있어 문서 경계(EOD)를 넘는 pair(t, t−d)와 경계를 걸친 WS 창은 뺀다
#     (논문은 요청마다 캐시를 비우고 시퀀스 하나 = 예제 하나). Trust-KL 은 모든 토큰.
#
#   학습 대상: router gate 만(--freeze-all-but-router: 23 x 64 x 1280 = 1,884,160). QB expert_bias 는 고정(frozen_expert_bias —
#     논문의 L_aux = 0 에 해당, 히스토그램·bias 갱신 없음). 임베딩·attention·expert·shared expert 는 고정.
#   옵티마이저(App. D.1 의 max_steps·warmup_steps·grad_accum·lr=5e-5 는 HF Trainer 이름·기본값 → 나머지도 HF 기본값으로 읽음):
#     AdamW lr 5e-5, linear warmup 200 → linear decay 0 (2,000 update), weight decay 0, β=(0.9, 0.999), eps 1e-8, clip 1.0.
#     분산 optimizer 는 쓰지 않는다(PRESET_DIST_OPT=0: 학습 파라미터가 router 뿐).
#   배치: 1노드 x 8 GPU(EP 8, DP 8), micro 1, global 8 x 8192 = 65,536 토큰/update(논문 8 시퀀스/update 와 시퀀스 수가 같다),
#     2,000 update = 16,000 샘플 = 131M 토큰(100B 의 0.13%).
#   데이터: 같은 sim 목록·seed 1·길이 8192 로, 사전학습이 쓴 앞 12,207,104 샘플(47,684 x 256) 바로 뒤부터
#     (--train-data-skip-samples 12207104). 각 성분 GPTDataset 은 섞인 1 epoch 이고 순서가 요청 크기와 무관, blend 인덱스는
#     앞부분이 같다 → 사전학습과 겹치지 않는다(경계 토큰 1개씩만 공유). 검증: tools/check_data_skip.py(캐시로, CPU).
#   속도: PRESET_SPEED=off(alltoall, router fusion·EP overlap·CUDA graph 없음) — 문서 id 를 forward step 이 라우터로 넘기는
#     방식이 EP-overlap 1F1B·CUDA graph 와 안 맞고(config 가 거부), CPU 테스트한 경로 그대로 돈다.
#   체크포인트: runs/token_qb/checkpoints 를 읽기만 한다(--pretrained-checkpoint; 이 런의 CKPT_DIR 이 비었을 때 finetune 로드:
#     가중치만, optimizer·rng·iteration 은 새로). 저장은 runs/<RUN_NAME>/checkpoints. launch.sh 가드가 RUN_DIR·CKPT_DIR 이
#     token_qb 와 겹치면 시작하지 않는다. P_ref 는 체크포인트에 없으므로 이어 돌리기 불가(PRESET_NO_RESUME, 코드도 거부).
#   이 플래그들은 Megatron-LM-b2(브랜치 baselines-2)에만 있다 — REPO_ROOT 가 그 트리를 가리켜야 한다(아래 검사).
#   대조군: remoe_qb_ce.sh(같은 freeze·데이터·스케줄, λ 모두 0 — CE 만).
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
if [ ! -f "$REPO_ROOT/megatron/core/transformer/moe/remoe.py" ]; then
  echo "[ERROR] $PRESET: REPO_ROOT=$REPO_ROOT 에 ReMoE 구현이 없다 — REPO_ROOT=<Megatron-LM-b2> 로 실행" >&2
  exit 1
fi
# 하이퍼파라미터를 env(REMOE_LAMBDA_*·REMOE_LAGS·REMOE_WINDOW)로 바꾸는 sweep 은 RUN_NAME 을 꼭 따로 준다.
if [ -z "${RUN_NAME:-}" ]; then
  for v in REMOE_LAMBDA_KL REMOE_LAMBDA_REUSE REMOE_LAMBDA_SMOOTH REMOE_LAMBDA_LAG REMOE_LAMBDA_WS REMOE_LAGS REMOE_WINDOW; do
    if [ -n "${!v:-}" ]; then echo "[ERROR] $PRESET: $v 를 바꿨으면 RUN_NAME 을 따로 정한다(기본 런 이름과 섞이지 않게)" >&2; exit 1; fi
  done
fi
RUN_NAME=${RUN_NAME:-remoe_qb}
# 원본 사전학습 체크포인트(읽기 전용). 바꿀 때는 REMOE_PRETRAINED_CKPT.
PRESET_PRETRAINED_CKPT=${REMOE_PRETRAINED_CKPT:-/groups/AI-LMM/users/taehwak.kwon/research/runs/token_qb/checkpoints}
PRESET_NO_RESUME=1
PRESET_TRAIN_DATA_SKIP_SAMPLES=12207104   # = 47,684 x 256 (token_qb 가 소비한 샘플)
PRESET_TRAIN_ITERS=2000
PRESET_WARMUP_ITERS=200
PRESET_LR_DECAY_STYLE=linear
PRESET_WEIGHT_DECAY=0
PRESET_ADAM_BETA2=0.999
PRESET_DIST_OPT=0
PRESET_SPEED=off
OPTIMIZER=adam
ROUTER_OPT=adam    # 전체가 AdamW(OPTIMIZER=adam) — 요약 줄에 router adam 으로 보이게. --moe-router-skip-muon 은 Muon 이 없으니 무영향
LR=5e-5
MIN_LR=0
NNODES=${NNODES:-1}
MICRO_BATCH=1
GBS=8
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
MOE_ARGS+=(
  --freeze-all-but-router
  --moe-remoe-lambda-kl "${REMOE_LAMBDA_KL:-0.45}"
  --moe-remoe-lambda-reuse "${REMOE_LAMBDA_REUSE:-0.2}"
  --moe-remoe-lambda-smooth "${REMOE_LAMBDA_SMOOTH:-0.05}"
  --moe-remoe-lambda-lag "${REMOE_LAMBDA_LAG:-0.05}"
  --moe-remoe-lambda-ws "${REMOE_LAMBDA_WS:-0.01}"
  --moe-remoe-lags "${REMOE_LAGS:-1,2,4,8,16}"
  --moe-remoe-window "${REMOE_WINDOW:-16}"
  --moe-remoe-reuse-warmup-steps 400
  --moe-remoe-loc-warmup-steps 800
  --moe-remoe-track-metrics
)
