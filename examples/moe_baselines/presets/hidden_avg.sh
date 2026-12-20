# Hidden-Avg Chunk MoE(Run 3): Token MoE QB(token_qb.sh)와 같은 구조·균형에 chunk 라우팅만 더한다.
#   C = 16, pooling mean: chunk c 의 토큰은 이전 chunk(c-1)의 gate logits 평균으로 라우팅된다
#   (라우터가 bias 없는 linear 라 = 이전 chunk 평균 hidden 의 logits). 첫 chunk 는 shared expert 만
#   (routed probs 0, QB 히스토그램·expert 부하 통계에서 제외). 라우터 파라미터가 늘지 않아 파라미터 수는 token 과 같다.
#   균형(결정 35) = token_qb 와 같은 global_batch QB(sigmoid, bins 1000, aux 0, z-loss 없음). 선택 = top-4 of
#   sigmoid(pooled logits) + expert_bias(chunk 의 결정, chunk 의 모든 토큰에 같게). K3 히스토그램은 토큰 행마다
#   한 번(= chunk 결정을 C 번, 고정 C 라 chunk 단위와 같은 bias; F6 report). router fusion(a2a)이 켜져 있어도
#   학습 forward 는 shared-only 행을 빼야 해서 비융합 히스토그램 경로로 간다(TE 커널에 행 마스크 없음).
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
PARAM_KEY=hidden_avg
PRESET_SPEED=a2a   # chunk 라우팅은 flex 를 거부 → alltoall 속도 조합(launch.sh 2b절, smoke: runs/speed/REPORT_F4.md)
MOE_ARGS+=(
  --moe-chunk-size 16
  --moe-chunk-lead 0
  --moe-chunk-pooling mean
)
