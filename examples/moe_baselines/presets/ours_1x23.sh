# Ours(Run 7): Token MoE(token.sh)와 같은 구조·균형(1:23, 64 x 768 top-4 + shared 1024, global_aux_loss 1e-2 + z-loss 1e-3,
#   MuonH·XSA·fan-in 레시피)에 숨긴 <chunk> 마커 라우팅(route_prev_01 방식, C = 16)을 더한다.
#   - 마커: 진짜 토큰 16개마다 앞에 <chunk>(id 128002 = <|reserved_special_token_0|>), 모델 길이 8192 + 512. loss mask 0.
#     attention 에서 숨김: 진짜 토큰은 마커를 못 보고, 마커는 앞의 진짜 토큰과 자기만 본다(split attention, 마커는 진짜 토큰 뒤에 저장).
#   - 라우팅(route prev): chunk k 의 진짜 토큰은 마커 k(chunk k-1 까지 읽음)의 gate logits 로, 마커 k 는 마커 k-1 로 라우팅된다.
#     샘플의 첫 마커는 shared expert 만(routed probs 0, aux·z-loss·expert 부하 통계에서 제외). 나머지 마커 행은 통계에 들어간다.
#   - 파라미터 수는 token 과 같다(마커 id 는 vocab 안, 라우터 추가 파라미터 없음): expected_params.json "ours_1x23".
# shellcheck source=token.sh
source "$(dirname "${BASH_SOURCE[0]}")/token.sh"
PARAM_KEY=ours_1x23
PRESET_SPEED=a2a_nocg   # chunk 라우팅은 flex, 마커는 CUDA graph 를 거부 → alltoall 속도 조합에서 graph 뺀 것(launch.sh 2b절, runs/speed/REPORT_F4.md)
MOE_ARGS+=(
  --moe-chunk-size 16
  --moe-chunk-lead -1
  --moe-chunk-pooling last
  --moe-chunk-external-anchors
)
EXTRA_ARGS+=(
  --chunk-marker-interval 16
  --chunk-marker-token-id 128002
  --rope-from-position-ids
  --chunk-marker-hide
  --chunk-marker-split-attention
  --chunk-marker-move-last
)
# (split attention 의 할당자 단편화 OOM 대책 expandable_segments 는 launch.sh 가 모든 프리셋에 켠다.)
