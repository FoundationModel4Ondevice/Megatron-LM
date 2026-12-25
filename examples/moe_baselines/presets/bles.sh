# Token MoE + BlES 손실(CoSMoEs, Meta Reality Labs, arXiv 2503.00245 §2.3 "Block-wise Expert Selection").
#   구조·라우팅은 Token MoE(token.sh)와 완전히 같다(1:23, 64 x 768 top-4 + shared 1024, 토큰 단위 라우팅). 학습 손실에만
#   MoE 층마다 coeff x H_norm x L_norm 을 더한다:
#     H_norm = 연속한 두 토큰 사이에 top-4 expert 자리 중 바뀐 비율(미분 없음, 논문 식 4–5 = ExRep 지표)
#     L_norm = 연속한 두 토큰의 라우터 softmax 차이(L1)의 평균(식 6). 손실 = H_norm x L_norm(식 7).
#   논문 확인(2026-12-20, arXiv v1 + 출판본 ACL ALVR 2026 workshop, 2026.alvr-main.4): 식 2–7 은 두 판이 같다. 계수·temperature·
#     층 합산 방식·옵티마이저 설정은 어느 판에도 없고 부록도 없다. 공식 코드("곧 공개" 문구뿐)·비공식 구현도 찾지 못했다.
#     그래서 우리가 정한 값: 계수(BLES_COEFF, 기본 0.1 — 본 런 전에 짧은 sweep 으로 정할 것), temperature(BLES_TAU, 기본 1),
#     층 합산(층마다 계수를 곱해 더함 — load balancing 손실과 같은 방식).
#   load balancing: 출판본은 "모델 전체가 아니라 층마다 따로 계산한다(layer-wise)"고 적었다(v1 의 "sequence level" 표현을 고침).
#     Megatron 의 aux 손실은 원래 층마다 계산하므로 다른 런과 같은 global_aux_loss 1e-2 가 논문 조건을 만족한다.
#     (BLES_LB 로 바꿀 수 있다: aux_loss = micro-batch 단위 Switch 손실, seq_aux_loss = sequence 단위.)
#   크기: 논문은 expert 8개 top-2, 24층 d 1440(1.37B active / 3.75B), FineWeb-Edu, seq 2048, 310k step.
#   파라미터 수는 token 과 같다(expected_params.json "token"). 로그: bles_loss, expert_replacement(층별, TensorBoard).
# shellcheck source=token.sh
source "$(dirname "${BASH_SOURCE[0]}")/token.sh"
PARAM_KEY=token
MOE_ARGS+=(--moe-bles-loss-coeff "${BLES_COEFF:-0.1}" --moe-bles-temperature "${BLES_TAU:-1.0}")
if [ -n "${BLES_LB:-}" ]; then
  for i in "${!MOE_ARGS[@]}"; do   # (if, not &&: launch.sh runs under set -e)
    if [ "${MOE_ARGS[$i]}" = --moe-router-load-balancing-type ]; then MOE_ARGS[i + 1]=$BLES_LB; fi
  done
  # 다른 균형 손실은 router fusion 경로에서 검증하지 않았다 — 속도 설정을 끈다.
  PRESET_SPEED=off
fi
