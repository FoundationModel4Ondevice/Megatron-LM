# Hidden-Avg Chunk MoE(Run 3): Token MoE(token.sh)와 같은 구조·균형에 chunk 라우팅만 더한다.
#   C = 16, pooling mean: chunk c 의 토큰은 이전 chunk(c-1)의 gate logits 평균으로 라우팅된다
#   (라우터가 bias 없는 linear 라 = 이전 chunk 평균 hidden 의 logits). 첫 chunk 는 shared expert 만
#   (routed probs 0, aux·z-loss·expert 부하 통계에서 제외). 라우터 파라미터가 늘지 않아 파라미터 수는 token 과 같다.
# shellcheck source=token.sh
source "$(dirname "${BASH_SOURCE[0]}")/token.sh"
PARAM_KEY=hidden_avg
PRESET_SPEED=off   # token.sh 의 속도 설정(full)은 이 프리셋 smoke 확인 전까지 끔(task F1)
MOE_ARGS+=(
  --moe-chunk-size 16
  --moe-chunk-lead 0
  --moe-chunk-pooling mean
)
