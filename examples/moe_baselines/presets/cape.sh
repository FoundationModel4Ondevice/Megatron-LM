# CAPE-MoE(arXiv 2612.24005 §3.1–3.2, vivo AI Lab): Token MoE QB(token_qb.sh)와 같은 레시피(MuonH·XSA·fan-in, 데이터·스케줄,
#   64 x 768 top-4 + shared 1024, FP32 라우터, dropless, alltoall, EP 8)에 6:18 층 배치(stepped·ours_6x18 과 같음)와 CAPE 라우팅.
#   - stage 2개: MoE 18층을 9층씩 나눈다. stage 1(7–15층)은 6층(마지막 dense 층) 출력, stage 2(16–24층)는 15층 출력을 읽는다.
#     stage router = RMSNorm -> Linear(1280 -> 448) -> SiLU -> 층마다 Linear(448 -> 64). 모든 토큰에서 logits 을 낸다(토큰 단위).
#   - pool: segment 32 토큰마다, 층마다 expert 8개(= 2 x top-k; 논문 32 = 2 x top-16). 4개는 segment 첫 토큰(anchor)의 top-4,
#     나머지 4개는 r = 0.25·p_anchor + 0.75·(이전 segment 의 평균 p) 에서 anchor top-4 밖의 상위 4개(식 1). 첫 segment 는 anchor top-8.
#     pool 은 anchor 이전 위치만 쓰므로 인과적이고 segment 동안 고정된다. 마커 없음.
#   - 토큰 라우팅(식 2): 각 토큰이 pool 안에서 top-4 를 고르고, 고른 4개의 가중합 + shared.
#   - 온디바이스 로딩 비용은 Stepped/Ours(C=16, 층당 4개)와 같게 맞췄다: 32 토큰마다 8개 = 16 토큰마다 4개.
#   - 균형(결정 35 를 따름, 논문에는 균형 장치 없음 — 우리 변경): token_qb·stepped·ours 와 같은 global_batch QB
#     (sigmoid, bins 1000, aux 0, z-loss 없음). 점수 s = sigmoid(logits), 층마다 K3 bias b(CapeRouter 의 expert_bias 버퍼).
#     b 는 '선택' 두 곳에만 더한다: pool = top-4 of s_anchor + b, 이어서 r + b 의 상위 4개(r 은 식 1 을 sigmoid 점수로 계산);
#     토큰 = pool 안에서 top-4 of s + b. 가중치는 고른 s 를 합 1 로 정규화(bias 없음, token_qb 와 같음).
#     pool 에도 bias 를 넣는 이유: pool 에 못 든 expert 는 토큰 쪽 bias 로는 부하를 받을 수 없다
#       (CPU 시뮬레이션, E 64: 토큰에만 넣으면 max/mean 8.4 에서 멈추고, 둘 다 넣으면 10.5 -> 1.2).
#     히스토그램: (토큰 행, expert)마다 margin = max(token_cut - s, min(anchor_cut - s_anchor, rest_cut - r)) 하나 —
#       'expert 가 그 토큰에서 뽑히려면 필요한 bias'(megatron/core/transformer/moe/cape.py 머리말).
#     softmax + global_aux_loss 1e-2 + z-loss 1e-3 판(12-21 smoke 를 돈 예전 설정)은 코드에 남아 있다:
#       token.sh 를 source 하고 아래 MOE_ARGS 를 그대로 쓰면 된다.
#   - 논문과 다른 점: SwiftKV SingleInputKV(§3.3, stage 2 의 K/V 를 20층 출력에서 만드는 추론 비용 절감)는 구현하지 않았다.
#     shared expert 는 sigmoid gate 없이 항상 더한다(다른 런과 같음). pool 선택에는 gradient 를 흘리지 않는다(논문에 명시 없음).
#     gating 은 softmax(논문) 대신 sigmoid(QB 규칙). pool 점수도 softmax 확률 대신 sigmoid 점수.
#     크기: 논문은 32층(8 dense + 24 MoE), d 1536, 298 x 288 top-16(pool 32), 총 9.98B / active 1.00B, 300B 토큰, AdamW.
#   - 층별 gate 는 없다(CapeRouter). 파라미터 수: stage router 1,665,536(stepped 생성기보다 190,976 많음) — expected_params.json "cape".
#   TensorBoard: cape/pool_reuse(이전 segment pool 과 겹치는 비율 = 논문 식 3 의 r), cape/out_of_pool_mass, moe/first_layer_*(7층).
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
PARAM_KEY=cape
# 속도 설정 없음: stepped 와 같은 이유(stage router 가 TransformerBlock.forward 에서만 돈다 — EP overlap·CUDA graph·flex 는
#   _validate_moe_cape 가 거부하고, router fusion 은 pool 마스크를 건너뛴다).
PRESET_SPEED=off
for i in "${!MOE_ARGS[@]}"; do   # (if, not &&: launch.sh runs under set -e)
  if [ "${MOE_ARGS[$i]}" = --moe-layer-freq ]; then MOE_ARGS[i + 1]='[0]*6+[1]*18'; fi
done
MOE_ARGS+=(
  --moe-cape
  --moe-cape-segment-size 32
  --moe-cape-pool-size 8
  --moe-cape-anchor-topk 4
  --moe-cape-history-weight 0.75
  --moe-cape-num-stages 2
  --moe-cape-router-hidden 448
)
