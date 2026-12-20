# Stepped MoE(Run 5, arXiv 2610.07348 §2.3–2.4): Token MoE QB(token_qb.sh)와 같은 레시피(MuonH·XSA·fan-in, 데이터·스케줄,
#   64 x 768 top-4 + shared 1024, FP32 라우터, dropless, alltoall, EP 8)에 6:18 층 배치(ours_6x18 과 같음)와 Stepped 라우팅.
#   - 마스크 생성기: 6층(마지막 dense 층) 출력에서 segment(16 토큰)의 첫 토큰 hidden 하나 -> Linear(1280 -> 18 x 64)
#     -> 18개 MoE 층의 마스크를 한 번에 정한다. segment s = 토큰 [16s, 16s+15], 모두 16s 이후라 인과적. 마커 없음.
#   - SoftTopK(CoDA Eq.10 정확해) λ, ε = 0.1·std(logits)(--stepped-eps-rel, detach), 선택 = λ 의 top-4 index.
#     routed expert 출력은 라우팅 가중치 없이 합(probs = 정확히 1.0, backward 는 λ straight-through) + shared.
#   - 균형(결정 35, 원문에는 균형 장치 없음 — 우리 변경): token_qb 와 같은 global_batch QB(bins 1000, aux 0, z-loss 없음).
#     MoE 층마다 K3 bias 를 '선택'에만 더한다: 선택 = top-4 of sigmoid(생성기 logits) + expert_bias(층별 라우터 버퍼).
#     λ(SoftTopK, straight-through gradient 경로)는 bias 없는 logits 그대로. bias 0 이면 λ 의 top-4 와 같다(둘 다 logits 에
#     단조). 히스토그램은 segment 행마다 한 번(segment = 16 토큰 고정이라 토큰 가중과 같은 bias). --moe-router-score-function
#     sigmoid 는 QB 규칙상 필요할 뿐 Stepped 의 probs(0/1 마스크 x 0.25)에는 쓰이지 않는다.
#   - 층별 gate 는 없다(SteppedRouter). 생성기 weight(1152 x 1280)는 라우터와 같은 취급(ROUTER_OPT: 기본 MuonH,
#     adam 이면 --moe-router-skip-muon 으로 생성기도 Adam). 파라미터 수는 ours_6x18 과 같다(18 x 64 x 1280 =
#     생성기 크기): expected_params.json "stepped".
#   TensorBoard: stepped/logit_std, stepped/eps, stepped/frozen_frac(5번째 λ < 1e-3 인 (segment, 층) 비율),
#     moe/first_layer_*(7층).
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
PARAM_KEY=stepped
# 속도 설정 없음(F4, runs/speed/REPORT_F4.md): flex·CUDA graph 는 _validate_moe_stepped 가 거부하고, EP overlap(a2a_nocg)은
#   combined-1F1B 경로가 생성기(TransformerBlock.forward 에서만 호출)를 건너뛰어 iteration 1 부터 라우팅이 틀리고(gn 2.77 vs 3.44)
#   iteration 2 에서 param_and_grad_buffer assert(아마 grad 를 못 받은 생성기). router fusion 만(fused aux loss)은 6.28 vs 6.23 s/step
#   (다른 노드, 약 1% 차) 으로 이득 없음(QB 에선 SteppedRouter 가 비융합 stepped_qb_select 만 써서 fusion 은 무관).
PRESET_SPEED=off
for i in "${!MOE_ARGS[@]}"; do   # (if, not &&: launch.sh runs under set -e)
  if [ "${MOE_ARGS[$i]}" = --moe-layer-freq ]; then MOE_ARGS[i + 1]='[0]*6+[1]*18'; fi
done
MOE_ARGS+=(
  --moe-stepped
  --moe-stepped-segment-size 16
  --stepped-eps-rel 0.1
  # 사용자 결정(12-20): routed expert 합에 상수 1/k = 0.25 를 곱한다. 다른 모델(정규화된 top-4 가중치, 합 1)과
  #   routed 출력 크기를 맞춘다. 마스크·가중치 없는 합 구조는 그대로(논문값 1.0 이면 초기 loss 가 느렸다: D2 smoke).
  --moe-stepped-routed-scale 0.25
)
