# StickyMoE(Sticky Routing, arXiv 2607.08780): Token MoE QB(token_qb.sh)와 손실 하나만 다르다 — routing-consistency loss.
#   L = CE + λ · mean_l mean_{B·(S−1)} ||g_t − g_{t−1}||²  (층 평균: 층마다 λ/23, 논문과 같은 스케일; EOD 경계 마스킹 없음 = 논문)
#   g_t = 정규화 sigmoid(bias 없는 raw logits 의 sigmoid 를 합 1 로; QB bias 에 불변) — 계획 2026-12-22-baselines-2-impl.md Ruling.
#   구현: megatron/core/transformer/moe/router.py TopKRouter.apply_consistency_loss, 순수 함수 moe/router_consistency.py.
#   λ 는 고정하지 않는다: STICKY_LAMBDA(보정 후 결정, 필수). 런 이름 기본값에 λ 를 넣는다(sticky_qb_l<λ>).
#   새 파라미터·버퍼 없음 → PARAM_KEY=token(token_qb 와 같다). PRESET_SPEED=full 그대로(손실은 fused QB 앞의 logits 에 붙는다).
#   이 플래그는 Megatron-LM-b2(브랜치 baselines-2)에만 있다 — REPO_ROOT 가 그 트리를 가리켜야 한다(아래 검사).
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
: "${STICKY_LAMBDA:?set STICKY_LAMBDA (StickyMoE λ, e.g. STICKY_LAMBDA=0.1)}"
if [ ! -f "$REPO_ROOT/megatron/core/transformer/moe/router_consistency.py" ]; then
  echo "[ERROR] sticky_qb: REPO_ROOT=$REPO_ROOT 에 consistency loss 구현이 없다 — REPO_ROOT=<Megatron-LM-b2> 로 실행" >&2
  exit 1
fi
RUN_NAME=${RUN_NAME:-sticky_qb_l${STICKY_LAMBDA}}
MOE_ARGS+=(
  --moe-router-consistency-loss-coeff "${STICKY_LAMBDA}"
)
