# StickyMoE λ 파일럿(12-23 사용자 승인): sticky_qb 와 모델·손실·스케줄(47,684 step 기준 LR)이 같고,
#   2,000 step 에서 체크포인트를 저장하고 끝낸다(EXIT_INTERVAL — lory_warmup 과 같은 방식).
#   2,000 인 이유: Token QB 의 S3 체크포인트가 iter_0002000 이라 같은 시점끼리 교체율·Paloma 를 비교할 수 있다(따로 λ=0 대조군 불필요).
#   런 이름 기본값 sticky_pilot_l<λ> — 본 런(sticky_qb_l<λ>)과 체크포인트 폴더가 겹치지 않는다.
: "${STICKY_LAMBDA:?set STICKY_LAMBDA (StickyMoE λ, e.g. STICKY_LAMBDA=0.3)}"
RUN_NAME=${RUN_NAME:-sticky_pilot_l${STICKY_LAMBDA}}
# shellcheck source=sticky_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/sticky_qb.sh"
EXIT_INTERVAL=2000
