# Dense 기준 런(Run 1): L24 h1280 FFN 4096, MoE 없음. 기대 파라미터 683,281,664 (expected_params.json "dense").
# 프리셋 계약: launch.sh 가 source 한다. 채우는 것 — MODEL_ARGS / MOE_ARGS / EXTRA_ARGS (bash 배열; 공통 구조·학습 인자 뒤에 붙음),
#   PARAM_KEY(expected_params.json 키), 필요하면 MICRO_BATCH 기본값.
PARAM_KEY=dense
MODEL_ARGS=()
MOE_ARGS=()
EXTRA_ARGS=()
