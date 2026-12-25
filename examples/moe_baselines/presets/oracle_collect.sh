# Oracle-MoE B 의 oracle space 표본 수집(설계 2.2 (b)): warm-up 체크포인트(token-MoE QB 구조)로 forward 하며
#   MoE 층마다 attention 출력 a_t(linear_proj 앞, XSA 뒤, 2048 차원)를 무작위 행으로 저장한다.
#   --smoke 1 로 돌린다: 가중치만 읽고(PRESET_PRETRAINED_CKPT = finetune 로드, iteration 0 → 데이터는 학습 앞쪽 = 이미 본 샘플)
#   1 iteration 뒤 끝난다(저장 없음). 수집은 첫 iteration 의 forward 안에서 끝난다:
#   rank 마다 앞 ceil(64 / world) 시퀀스, 시퀀스마다 1024 위치(1노드 = 8 rank x 8 시퀀스 x 1024 = 층당 65,536 행).
#   출력: ${ORACLE_COLLECT_OUT}.rank<r>.pt (기본 runs/oracle_b/oracle_space/collect/at) — tools/oracle_fit.py 가 읽는다.
#   원본: ORACLE_COLLECT_SRC(기본 runs/oracle_warmup/checkpoints, 트래커가 가리키는 iter).
#   속도 off: attn CUDA graph 안에서는 a_t 를 꺼낼 수 없다(config 가 거부). Paloma 끔. PARAM_KEY=token(같은 모델).
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
if [ ! -f "$REPO_ROOT/megatron/core/transformer/moe/oracle_router.py" ]; then
  echo "[ERROR] $PRESET: REPO_ROOT=$REPO_ROOT 에 oracle 구현이 없다 — REPO_ROOT=<Megatron-LM-oracle> 로 실행" >&2
  exit 1
fi
PRESET_PRETRAINED_CKPT=${ORACLE_COLLECT_SRC:-/groups/AI-LMM/users/taehwak.kwon/research/runs/oracle_warmup/checkpoints}
ORACLE_COLLECT_OUT=${ORACLE_COLLECT_OUT:-/groups/AI-LMM/users/taehwak.kwon/research/runs/oracle_b/oracle_space/collect/at}
NNODES=${NNODES:-1}
PRESET_SPEED=off
PALOMA_VAL=0; PALOMA_ARGS=()
MOE_ARGS+=(
  --moe-oracle-collect "$ORACLE_COLLECT_OUT"
  --moe-oracle-collect-rows "${ORACLE_COLLECT_ROWS:-65536}"
  --moe-oracle-collect-seqs "${ORACLE_COLLECT_SEQS:-64}"
)
