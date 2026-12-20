# Next MoE(Run 6): Token MoE QB(token_qb.sh)와 같은 구조·균형에 C = 1 chunk 라우팅(마커 없음).
#   토큰 t 는 토큰 t-1 의 gate logits 로 라우팅된다(pooling last). 토큰 0 은 shared expert 만
#   (routed probs 0, QB 히스토그램·expert 부하 통계에서 제외). 파라미터 수는 token 과 같다.
#   균형(결정 35) = token_qb 와 같은 global_batch QB(sigmoid, bins 1000, aux 0, z-loss 없음); hidden_avg.sh 주석 참고.
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
PARAM_KEY=next_moe
PRESET_SPEED=a2a   # chunk 라우팅은 flex 를 거부 → alltoall 속도 조합(launch.sh 2b절, smoke: runs/speed/REPORT_F4.md)
MOE_ARGS+=(
  --moe-chunk-size 1
  --moe-chunk-lead 0
  --moe-chunk-pooling last
)
