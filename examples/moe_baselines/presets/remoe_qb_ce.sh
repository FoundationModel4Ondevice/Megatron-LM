# ReMoE 대조군(CE-only router 파인튜닝): remoe_qb.sh 와 freeze(router 만)·QB bias 고정·데이터(사전학습 뒤 구간)·스케줄
#   (AdamW 5e-5, 2,000 update, global 8 x 8192)·체크포인트 로드/가드가 모두 같고, ReMoE 손실 λ 만 전부 0 이다(논문 Table 2/4/6 의
#   CE-only fine-tune). --moe-remoe-track-metrics 로 KL(P‖P_ref)·Reuse·Smooth·Lag·WS·EOR 은 gradient 없이 기록만 한다
#   → 두 런의 EOR·KL 을 같은 정의로 비교. 런 이름 기본 remoe_qb_ce.
RUN_NAME=${RUN_NAME:-remoe_qb_ce}
REMOE_LAMBDA_KL=0 REMOE_LAMBDA_REUSE=0 REMOE_LAMBDA_SMOOTH=0 REMOE_LAMBDA_LAG=0 REMOE_LAMBDA_WS=0
# shellcheck source=remoe_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/remoe_qb.sh"
