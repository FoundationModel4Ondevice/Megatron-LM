# Speed-experiment wrapper preset (worktree only). Sources SPEED_BASE (default token) then applies:
#   SPEED_EP=<n>      : replace --expert-model-parallel-size (and PARAM_KEY -> <base>_ep<n>)
#   SPEED_ARGS="..."  : extra Megatron args appended to EXTRA_ARGS
#   SPEED_DROP="a b"  : MOE_ARGS flags (no-value) to remove
source "$HERE/presets/${SPEED_BASE:-token}.sh"
if [ -n "${SPEED_EP:-}" ]; then
  for i in "${!MOE_ARGS[@]}"; do
    [ "${MOE_ARGS[$i]}" = --expert-model-parallel-size ] && MOE_ARGS[$((i+1))]=$SPEED_EP
  done
  PARAM_KEY=${PARAM_KEY}_ep${SPEED_EP}
fi
if [ -n "${SPEED_DROP:-}" ]; then
  _keep=(); for a in "${MOE_ARGS[@]}"; do case " $SPEED_DROP " in *" $a "*) ;; *) _keep+=("$a") ;; esac; done; MOE_ARGS=("${_keep[@]}")
fi
read -r -a _speed_extra <<< "${SPEED_ARGS:-}"
EXTRA_ARGS+=("${_speed_extra[@]}")
