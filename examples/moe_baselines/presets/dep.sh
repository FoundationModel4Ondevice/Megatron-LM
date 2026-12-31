# DeepEP 비교 전용 래퍼 프리셋(scratch 워크트리 Megatron-LM-deepep 에만). DEP_BASE(token|token_qb) 를 읽고:
#   DEP_DISP=<alltoall|flex> : --moe-token-dispatcher-type 값을 바꾼다(MOE_SPEED=off 인 '단독' 변형용)
#   DEP_ARGS="..."           : EXTRA_ARGS 에 덧붙임(예: --moe-flex-dispatcher-backend deepep)
source "$HERE/presets/${DEP_BASE:-token}.sh"
if [ -n "${DEP_DISP:-}" ]; then
  for i in "${!MOE_ARGS[@]}"; do [ "${MOE_ARGS[$i]}" = --moe-token-dispatcher-type ] && MOE_ARGS[$((i+1))]=$DEP_DISP; done
fi
read -r -a _dep_extra <<< "${DEP_ARGS:-}"
EXTRA_ARGS+=("${_dep_extra[@]}")
