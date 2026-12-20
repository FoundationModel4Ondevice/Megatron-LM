# Stepped MoE(Run 5, arXiv 2610.07348 §2.3–2.4): Token MoE(token.sh)와 같은 레시피(MuonH·XSA·fan-in, 데이터·스케줄,
#   64 x 768 top-4 + shared 1024, FP32 라우터, dropless, alltoall, EP 8)에 6:18 층 배치(ours_6x18 과 같음)와 Stepped 라우팅.
#   - 마스크 생성기: 6층(마지막 dense 층) 출력에서 segment(16 토큰)의 첫 토큰 hidden 하나 -> Linear(1280 -> 18 x 64)
#     -> 18개 MoE 층의 마스크를 한 번에 정한다. segment s = 토큰 [16s, 16s+15], 모두 16s 이후라 인과적. 마커 없음.
#   - SoftTopK(CoDA Eq.10 정확해) λ, ε = 0.1·std(logits)(--stepped-eps-rel, detach), 선택 = λ 의 top-4 index.
#     routed expert 출력은 라우팅 가중치 없이 합(probs = 정확히 1.0, backward 는 λ straight-through) + shared.
#   - 균형: global_aux_loss 1e-2(P_i = λ/k, f_i = 선택 수) + z-loss 1e-3(생성기 logits, MoE 층마다).
#   - 층별 gate 는 없다(SteppedRouter). 생성기 weight(1152 x 1280)는 라우터와 같은 취급(ROUTER_OPT: 기본 MuonH,
#     adam 이면 --moe-router-skip-muon 으로 생성기도 Adam). 파라미터 수는 ours_6x18 과 같다(18 x 64 x 1280 =
#     생성기 크기): expected_params.json "stepped".
#   TensorBoard: stepped/logit_std, stepped/eps, stepped/frozen_frac(5번째 λ < 1e-3 인 (segment, 층) 비율),
#     moe/first_layer_*(7층).
# shellcheck source=token.sh
source "$(dirname "${BASH_SOURCE[0]}")/token.sh"
PARAM_KEY=stepped
# 속도 설정 없음(F4, runs/speed/REPORT_F4.md): flex·CUDA graph 는 _validate_moe_stepped 가 거부하고, EP overlap(a2a_nocg)은
#   combined-1F1B 경로가 생성기(TransformerBlock.forward 에서만 호출)를 건너뛰어 iteration 1 부터 라우팅이 틀리고(gn 2.77 vs 3.44)
#   iteration 2 에서 param_and_grad_buffer assert(아마 grad 를 못 받은 생성기). router fusion 만(fused aux loss)은 6.28 vs 6.23 s/step
#   (다른 노드, 약 1% 차) 으로 이득 없음.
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
