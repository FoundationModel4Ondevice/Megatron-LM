# Oracle-MoE 변형 A — StickyMoE(arXiv 2607.08780 §5.3)의 단순화 Oracle-MoE(결정 #56, 12-25 사용자: A 와 B 둘 다).
#   token_qb 와 같은 모델·QB(global_batch, bins 1000, sigmoid, aux 0, z-loss 없음)·top-4·스케줄이고, 라우터 입력만 다르다:
#   학습되는 gate Linear(2048 -> 64) 가 MoE 입력 h_t(1280) 대신 같은 층 attention 출력 a_t(linear_proj 앞, XSA·output gate 뒤,
#   16 heads x 128 = 2048, detach — StickyMoE model.py 의 self._attn_output = y.detach())를 읽는다. 처음부터 47,684 step.
#   top-4·sigmoid·QB 유지는 결정 #56 Ruling(다른 학습 gate 베이스라인과 같게; StickyMoE 원문은 top-2·softmax·aux 0.01).
#   구현: megatron/core/transformer/moe/oracle_router.py OracleLearnedRouter(--moe-oracle-routing learned).
#   파라미터: token + 23 x 64 x (2048 - 1280) = total 4,756,081,920 / active 686,296,320 / rank 로그(EP 8) 957,615,360 (PARAM_KEY=oracle_a).
#   속도 off: attn CUDA graph 는 a_t 를 꺼낼 수 없어 config 가 거부(full/a2a/graph 불가). a2a_nocg(router fusion + EP overlap)는
#     config 가 받지만 GPU smoke 에서 off 와 라우팅이 같은지 확인하기 전에는 쓰지 않는다.
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
if [ ! -f "$REPO_ROOT/megatron/core/transformer/moe/oracle_router.py" ]; then
  echo "[ERROR] $PRESET: REPO_ROOT=$REPO_ROOT 에 oracle 구현이 없다 — REPO_ROOT=<Megatron-LM-oracle> 로 실행" >&2
  exit 1
fi
PARAM_KEY=oracle_a
PRESET_SPEED=off
MOE_ARGS+=(
  --moe-oracle-routing learned
)
