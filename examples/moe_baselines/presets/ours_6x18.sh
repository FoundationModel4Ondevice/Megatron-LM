# Ours 6:18(Run 8): ours_1x23.sh 와 같고, 첫 6층 dense FFN 4096 + 18층 MoE(64 experts). 총 3.87B / active 685M
#   (expected_params.json "ours_6x18").
# shellcheck source=ours_1x23.sh
source "$(dirname "${BASH_SOURCE[0]}")/ours_1x23.sh"
PARAM_KEY=ours_6x18
for i in "${!MOE_ARGS[@]}"; do   # (if, not &&: launch.sh runs under set -e)
  if [ "${MOE_ARGS[$i]}" = --moe-layer-freq ]; then MOE_ARGS[i + 1]='[0]*6+[1]*18'; fi
done
