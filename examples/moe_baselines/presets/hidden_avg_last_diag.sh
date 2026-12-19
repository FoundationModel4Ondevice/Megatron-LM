# 진단용(런 아님): hidden_avg 에서 pooling 만 last 로 바꾼다 — hidden_avg 의 step time 증가가 mean pooling 비용인지 chunk 동일 라우팅 불균형인지 구분.
# shellcheck source=hidden_avg.sh
source "$(dirname "${BASH_SOURCE[0]}")/hidden_avg.sh"
MOE_ARGS+=(--moe-chunk-pooling last)
