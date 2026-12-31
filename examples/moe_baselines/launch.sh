#!/bin/bash
# =============================================================================================
# MoE baseline 공용 런처.
#
#   launch.sh <preset> [--smoke N] [--local | --submit] [--dry-run]
#
#   <preset>  : presets/<preset>.sh (dense | token | ...). 프리셋은 MODEL_ARGS / MOE_ARGS / EXTRA_ARGS(bash 배열)와
#               PARAM_KEY(expected_params.json 키)를 채우고, 이 파일이 Global Constraints(구조·데이터·배치·스케줄)를 공통으로 붙인다.
#   --smoke N : 같은 스케줄 그대로 N step 후 종료(--exit-interval N). 런 이름 <run>_smoke, 체크포인트 저장/로드 없음.
#             SMOKE_CKPT=1 이면 smoke 도 체크포인트 저장·로드(재개 시험용, SAVE_INTERVAL 로 주기 지정).
#   --local   : srun 없이 지금 셸(컨테이너 안)에서 torchrun 1노드로 띄운다. GPU 개발 잡 smoke 용:
#                 GPUS=8 research/runs/tools/gtest.sh env SIM_DATA_LIST=<리허설 sim.tsv> bash examples/moe_baselines/launch.sh token --smoke 50 --local
#   --submit  : 로그인 노드에서 본 런 제출. 자기 자신을 sbatch 로 PARTITION 에 NNODES 노드로 올린다(아래 srun 경로로 실행됨).
#                 PARTITION=gpu-dit-queue(기본; --exclude=gpu-dit-queue-st-p5-node-2 자동). gpu-aisystem-queue 에는 제출하지 않는다
#                 예) bash examples/moe_baselines/launch.sh token --submit
#   --dry-run : 계산값과 최종 명령만 출력(--submit 과 함께 주면 sbatch 명령).
#
#   본 런(기본 경로): sbatch 할당 안에서 실행한다. 먼저 노드마다(컨테이너 밖) ensure_sqsh.sh 로 컨테이너 이미지를 로컬 NVMe 에
#     준비하고(있으면 바로 끝남, SKIP_ENSURE_SQSH=1 로 건너뜀), 노드마다 컨테이너 task 1개(srun + pyxis)가
#     torchrun(c10d rendezvous)을 띄운다. NNODES(기본 2) x GPUS_PER_NODE(기본 8), TP 1, PP 1, EP 8(token 류).
#     기존 잡에 붙여 시험할 때는 SRUN_EXTRA="--jobid=<id> --overlap --gres=gpu:8" 처럼 srun 인자를 덧붙인다.
#
#   출력: research/runs/<run>/{logs,checkpoints,tensorboard} (저장소 밖). 같은 <run> 으로 다시 실행하면 체크포인트에서 이어간다.
#
#   파라미터 검사: 학습 로그의 "number of parameters on (...) model parallel rank (...): N" 을 expected_params.json 의
#     logged_per_rank(EP 샤드 기준)와 비교해 0.1% 넘게 다르면 학습을 죽이고 exit 3. 줄이 PARAM_WAIT 초(기본 3600) 안에 안 나와도 죽인다.
#
#   환경변수 손잡이: RUN_NAME, NNODES, GPUS_PER_NODE, MICRO_BATCH(기본 4), LR(기본 5e-3), OPTIMIZER(기본 muonh | adam), ROUTER_OPT(기본 muonh | adam), ARCH(기본 1: XSA·fan-in),
#     SEED(기본 1), MASTER_PORT, SIM_DATA_LIST(common.sh), PARAM_WAIT, SRUN_EXTRA, CONTAINER_IMAGE,
#     PARTITION, SBATCH_EXTRA(--submit 용 sbatch 추가 인자), SKIP_ENSURE_SQSH,
#     LOG_EXPERT_LOAD(기본 1), PRUNE_CKPT(기본 1; 최신 2개 + 10000 배수만 유지), PRUNE_EVERY(초, 기본 600).
# =============================================================================================
set -euo pipefail
# sbatch 는 스크립트를 spool 로 복사해 실행하므로 --submit 이 MOE_BASELINES_DIR 로 원래 위치를 넘긴다.
HERE=${MOE_BASELINES_DIR:-$(cd "$(dirname "$(readlink -f "$0")")" && pwd)}

usage() { sed -n '4,10p' "$0" >&2; exit 1; }
[ $# -ge 1 ] || usage
PRESET=$1; shift
SMOKE=0; LOCAL=0; DRY_RUN=0; SUBMIT=0
ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=${2:?--smoke N}; shift 2 ;;
    --local) LOCAL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --submit) SUBMIT=1; shift ;;
    *) echo "[ERROR] 모르는 인자: $1" >&2; usage ;;
  esac
done
PRESET_FILE=$HERE/presets/${PRESET}.sh
[ -f "$PRESET_FILE" ] || { echo "[ERROR] 프리셋 없음: $PRESET_FILE" >&2; exit 1; }

# shellcheck source=common.sh
source "$HERE/common.sh"     # DATA_ARGS, TOKENIZER_ARGS, SEQ, GBS, PYTHONPATH, REPO_ROOT
# 할당자: 모든 프리셋에 같은 설정(런 간 공정성). split attention(ours)은 이게 없으면 단편화로 OOM 이 난다(C2).
#   srun/torchrun 환경으로 넘긴다(아래 CMD). 바깥에서 PYTORCH_CUDA_ALLOC_CONF 를 주면 그 값을 쓴다.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
MODEL_ARGS=(); MOE_ARGS=(); EXTRA_ARGS=(); PARAM_KEY=""
# shellcheck source=presets/dense.sh
source "$PRESET_FILE"
[ -n "$PARAM_KEY" ] || { echo "[ERROR] $PRESET_FILE 가 PARAM_KEY 를 정하지 않았다" >&2; exit 1; }

# 데이터 사전 점검: 목록 파일과 모든 prefix 의 .bin/.idx 가 있어야 한다(없으면 노드를 잡기 전에 끝낸다).
#   STAGE_DATA=1(본 런 기본)이면 NVMe 사본은 잡 안에서 만들므로 여기서는 S3 원본 목록을 본다. --dry-run 은 경고만 한다.
#   --local 은 컨테이너 안이라 복사하지 않는다: NVMe 사본이 이미 있거나 SIM_DATA_LIST 를 따로 줘야 한다.
[ "$STAGE_DATA" = 1 ] && [ "$LOCAL" = 0 ] && PRECHECK_LIST=$SIM_S3_LIST || PRECHECK_LIST=$SIM_DATA_LIST
if ! python3 "$HERE/tools/check_data_list.py" "$PRECHECK_LIST"; then
  if [ "$DRY_RUN" = 1 ]; then echo "[WARN] 데이터 점검 실패(dry-run 이라 계속): $PRECHECK_LIST" >&2
  else echo "[ERROR] 데이터 점검 실패: $PRECHECK_LIST" >&2; exit 1; fi
fi
# NVMe 위 데이터는 컨테이너에 따로 마운트한다(/groups·/users 만 기본 마운트).
DATA_MOUNT=""
case "$SIM_DATA_LIST" in /opt/dlami/nvme/*) d=$(dirname "$SIM_DATA_LIST"); DATA_MOUNT=",$d:$d" ;; esac

# ---------------------------------------------------------------------------------------------
# 1. 규모·길이 (Global Constraints)
# ---------------------------------------------------------------------------------------------
NNODES=${NNODES:-2}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
[ "$LOCAL" = 1 ] && NNODES=1
WORLD=$(( NNODES * GPUS_PER_NODE ))
MICRO_BATCH=${MICRO_BATCH:-4}
TRAIN_ITERS=47684          # 100B 토큰 = 47,684 step x 256 x 8192 (스케줄은 전체 길이 기준, smoke 도 같음)
WARMUP_ITERS=2000
LR=${LR:-5e-3}             # 레시피(route_prev_01) 값: MuonH 상대 step(Adam 쪽은 같은 수를 절대 lr 로 받는다).
MIN_LR=${MIN_LR:-$(python3 -c "print('%g' % (float('${LR}') / 10))")}
SEED=${SEED:-1}
SAVE_INTERVAL=${SAVE_INTERVAL:-2000}   # 2노드(16 GPU) 기준 약 2.6h 마다(4노드 ~31h 런 추정의 2배)
PARAM_WAIT=${PARAM_WAIT:-3600}

if [ $(( GBS % (MICRO_BATCH * WORLD) )) -ne 0 ]; then
  echo "[ERROR] GBS($GBS) 가 MICRO_BATCH($MICRO_BATCH) x DP($WORLD) 로 나누어떨어지지 않는다" >&2; exit 1
fi
GRAD_ACC=$(( GBS / (MICRO_BATCH * WORLD) ))

RUN_NAME=${RUN_NAME:-$PRESET}
[ "$SMOKE" != 0 ] && RUN_NAME="${RUN_NAME}_smoke"
RUNS_ROOT=${RUNS_ROOT:-/groups/AI-LMM/users/taehwak.kwon/research/runs}
RUN_DIR=$RUNS_ROOT/$RUN_NAME
STAMP=$(date +%y%m%d_%H%M%S)
LOG=$RUN_DIR/logs/${STAMP}.log
CKPT_DIR=$RUN_DIR/checkpoints
TB_DIR=$RUN_DIR/tensorboard/$STAMP

# --submit: 이 파일을 sbatch 로 올린다. 잡 안에서는 같은 인자(--submit·--dry-run 제외)로 srun 경로를 탄다.
PARTITION=${PARTITION:-gpu-dit-queue}
if [ "$SUBMIT" = 1 ]; then
  [ "$LOCAL" = 0 ] || { echo "[ERROR] --submit 과 --local 은 같이 못 쓴다" >&2; exit 1; }
  INNER_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do case "$a" in --submit|--dry-run) ;; *) INNER_ARGS+=("$a") ;; esac; done
  EXCL=(); [ "$PARTITION" = gpu-dit-queue ] && EXCL=(--exclude=gpu-dit-queue-st-p5-node-2)
  mkdir -p "$RUN_DIR/logs"
  export MOE_BASELINES_DIR=$HERE
  # shellcheck disable=SC2206
  SB=(sbatch --job-name "moe-$RUN_NAME" --partition "$PARTITION" --nodes "$NNODES" --ntasks-per-node 1
      --gres "gpu:$GPUS_PER_NODE" --exclusive --mem 0 "${EXCL[@]}"
      --output "$RUN_DIR/logs/sbatch_%j.out" --export ALL ${SBATCH_EXTRA:-}
      "$HERE/launch.sh" "$PRESET" "${INNER_ARGS[@]}")
  if [ "$DRY_RUN" = 1 ]; then printf '%q ' "${SB[@]}"; echo; exit 0; fi
  exec "${SB[@]}"
fi

# ---------------------------------------------------------------------------------------------
# 2. 옵티마이저 — route_prev_01 레시피(Galvatron 261010_chunk_moe/run1.sh + 261024_route_prev/common.sh):
#    MuonH lr 5e-3, --muon-coefficient-type simple --muon-num-ns-steps 8, momentum 0.95 Nesterov(muonh 기본),
#    linear_qkv 는 head 마다 hyperball. 임베딩·norm 은 같은 lr 의 Adam(eps 1e-10, beta2 0.95, wd 0.1; 1D 는 wd 0).
#    MuonH 행렬엔 weight decay 가 적용되지 않는다(고정 반지름이 대신함).
#    --use-distributed-optimizer = layer-wise 분산(행렬마다 담당 rank 가 NS·상태, 갱신 후 all-gather), 체크포인트 torch_dist.
#    라우터 gate: route_prev_01 은 SKIP_MUON=0 → MuonH(결정 18 "라우터도 MuonH"). ROUTER_OPT=adam 이면
#    --moe-router-skip-muon 으로 임베딩·norm 과 같은 Adam(결정 18 의 대체안: 부하 쏠림이 지속되면 모든 런을 같이 바꾼다).
#    OPTIMIZER=adam 은 A2 비교용으로 남긴다(eps 1e-8).
# ---------------------------------------------------------------------------------------------
OPTIMIZER=${OPTIMIZER:-muonh}
ROUTER_OPT=${ROUTER_OPT:-muonh}
case "$OPTIMIZER" in
  # --overlap-param-gather: route_prev_01 SPEED_ARGS(261024_route_prev/common.sh). layer-wise 도 다음 forward 와 겹쳐 all-gather.
  muonh) OPT_ARGS=(--optimizer muonh --muon-coefficient-type simple --muon-num-ns-steps 8 --adam-eps 1e-10
                   --use-distributed-optimizer --overlap-param-gather) ;;
  adam)  OPT_ARGS=(--optimizer adam --adam-eps 1e-8 --use-distributed-optimizer --overlap-param-gather) ;;
  *) echo "[ERROR] OPTIMIZER=$OPTIMIZER 지원 안 함(muonh|adam)" >&2; exit 1 ;;
esac
case "$ROUTER_OPT" in
  muonh) ;;
  adam) [ "${#MOE_ARGS[@]}" -gt 0 ] && OPT_ARGS+=(--moe-router-skip-muon) ;;
  *) echo "[ERROR] ROUTER_OPT=$ROUTER_OPT 지원 안 함(muonh|adam)" >&2; exit 1 ;;
esac
# 구조 기능(route_prev_01): XSA, fan-in init(행렬 N(0,1/fan_in), 임베딩은 --init-method-std 0.02). ARCH=0 이면 끈다.
#   XSA 는 backward 에서 재계산(값·grad 동일). 안 하면 fp32 중간값 ~12GB 로 dense micro 4 가 첫 step 에 OOM(12-19 smoke).
# XSA 재계산(--exclusive-self-attention-recompute): @jit_fuser 복원 후 dense micro 4·token 모두 필요 없음
# (12-19 A/B 20 step: dense 3.85 vs 3.89 s/step, peak 55.2 vs 55.8GB; token 6.98 vs 7.02, 39.5 vs 39.8GB). 기본 끔.
XSA_RECOMPUTE=${XSA_RECOMPUTE:-0}
if [ "${ARCH:-1}" = 1 ]; then
  ARCH_HOOK_ARGS=(--exclusive-self-attention --init-method-fan-in)
  [ "$XSA_RECOMPUTE" = 1 ] && ARCH_HOOK_ARGS+=(--exclusive-self-attention-recompute)
else ARCH_HOOK_ARGS=(); fi

# ---------------------------------------------------------------------------------------------
# 3. Megatron 인자 (Galvatron 261010_chunk_moe/run1.sh + launch_moe.sh 와 같은 값, upstream 이름)
# ---------------------------------------------------------------------------------------------
# tied embedding: --untie-embeddings-and-output-weights 를 넣지 않는다.
COMMON_MODEL_ARGS=(
  --num-layers 24 --hidden-size 1280 --ffn-hidden-size 4096
  --num-attention-heads 16 --kv-channels 128 --group-query-attention --num-query-groups 2
  --seq-length "$SEQ" --max-position-embeddings "$SEQ"
  --position-embedding-type rope --rotary-percent 1.0 --rotary-base 500000
  --normalization RMSNorm --norm-epsilon 1e-5 --swiglu --disable-bias-linear --qk-layernorm
  --attention-dropout 0.0 --hidden-dropout 0.0
  --init-method-std 0.02
  "${ARCH_HOOK_ARGS[@]}"
)
# 문서 경계: Galvatron 과 같이 attention 은 8192 전체 causal(문서 경계를 넘음), 위치 0..8191 연속, EOD 입력 위치 loss 제외.
#   (Galvatron 의 --reset-position-ids/--reset-attention-mask 는 그쪽에서도 효과가 없어서 뺐다.)
# 검증: sim 은 분할 불가(--split 100,0,0) → --eval-iters 0.
# shellcheck disable=SC2206
COMMON_DATA_ARGS=($DATA_ARGS $TOKENIZER_ARGS --no-create-attention-mask-in-dataloader --eod-mask-loss --num-workers 4)
COMMON_TRAIN_ARGS=(
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
  --transformer-impl transformer_engine --bf16
  --micro-batch-size "$MICRO_BATCH" --global-batch-size "$GBS"
  --train-iters "$TRAIN_ITERS" --lr-warmup-iters "$WARMUP_ITERS" --lr-decay-style cosine
  --lr "$LR" --min-lr "$MIN_LR"
  --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 1.0
  "${OPT_ARGS[@]}"
  --overlap-grad-reduce
  --seed "$SEED"
  --eval-iters 0 --eval-interval 1000
  --log-interval 1 --log-throughput --tensorboard-dir "$TB_DIR"
  --distributed-timeout-minutes 120
  # vocab 128k: 비융합 CE 는 micro 4 에서 fp32 logits(4x8192x128256 = 15.7GiB)를 또 만들어 OOM(12-19 dense smoke) → TE 융합 CE.
  --cross-entropy-loss-fusion --cross-entropy-fusion-impl te
  --manual-gc --manual-gc-interval 100
)
if [ "$SMOKE" != 0 ]; then
  RUN_ARGS=(--exit-interval "$SMOKE")   # 체크포인트 저장·로드 없음
  # SMOKE_CKPT=1: 재개 시험용. 본 런과 같은 저장 인자로 <run>_smoke/checkpoints 에 저장·로드한다.
  [ "${SMOKE_CKPT:-0}" = 1 ] && RUN_ARGS+=(--save "$CKPT_DIR" --load "$CKPT_DIR" --save-interval "$SAVE_INTERVAL"
                                          --ckpt-format torch_dist --use-checkpoint-opt_param-scheduler)
else
  RUN_ARGS=(--save "$CKPT_DIR" --load "$CKPT_DIR" --save-interval "$SAVE_INTERVAL" --ckpt-format torch_dist
            --use-checkpoint-opt_param-scheduler)
fi
TRAIN_ARGS=("${COMMON_MODEL_ARGS[@]}" "${COMMON_DATA_ARGS[@]}" "${COMMON_TRAIN_ARGS[@]}" "${RUN_ARGS[@]}"
            "${MODEL_ARGS[@]}" "${MOE_ARGS[@]}" "${EXTRA_ARGS[@]}")
# (routed_tokens 는 활성화 재계산이나 SP 없는 TP>1 에서 배수로 늘어난다. max/mean·0토큰 수는 영향 없음.)
# 첫 MoE 층(--moe-layer-freq 에서 유도: 1:23 → 2층, 6:18 → 7층)의 전역 expert 부하(max/평균, 0 토큰 expert 수)를 TensorBoard
#   moe/first_layer_* 와 텍스트 로그에 낸다(결정 18: MuonH 라우터 붕괴 감시). MoE 프리셋에만 붙는다. LOG_EXPERT_LOAD=0 으로 끔.
[ "${#MOE_ARGS[@]}" -gt 0 ] && [ "${LOG_EXPERT_LOAD:-1}" = 1 ] && TRAIN_ARGS+=(--moe-log-expert-load)

# ---------------------------------------------------------------------------------------------
# 4. 실행 명령
# ---------------------------------------------------------------------------------------------
MASTER_PORT=${MASTER_PORT:-29500}
if [ "$LOCAL" = 1 ]; then
  CMD=(torchrun --nnodes 1 --nproc-per-node "$GPUS_PER_NODE" --master-addr 127.0.0.1 --master-port "$MASTER_PORT"
       "$REPO_ROOT/pretrain_gpt.py" "${TRAIN_ARGS[@]}")
else
  if [ -z "${SLURM_JOB_ID:-}" ]; then
    [ "$DRY_RUN" = 1 ] || { echo "[ERROR] srun 경로는 sbatch 할당 안에서 실행한다(1노드 시험은 --local)" >&2; exit 1; }
    SLURM_JOB_ID="<jobid>"; MASTER_ADDR=${MASTER_ADDR:-"<first-node>"}   # dry-run 표시용
  fi
  CONTAINER_IMAGE=${CONTAINER_IMAGE:-/opt/dlami/nvme/$(id -un)/images/ngc-pytorch-26.11-py3.sqsh}
  MASTER_ADDR=${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -1)}
  # shellcheck disable=SC2206
  CMD=(srun --nodes "$NNODES" --ntasks-per-node 1 ${SRUN_EXTRA:-}
       --container-image "$CONTAINER_IMAGE" --container-mounts "/groups:/groups,/users:/users${DATA_MOUNT}" --no-container-mount-home
       --container-workdir "$REPO_ROOT"
       env PYTHONPATH="$PYTHONPATH" CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
       ${PYTORCH_CUDA_ALLOC_CONF:+PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF}
       ${NCCL_GRAPH_REGISTER:+NCCL_GRAPH_REGISTER=$NCCL_GRAPH_REGISTER}
       torchrun --nnodes "$NNODES" --nproc-per-node "$GPUS_PER_NODE"
       --rdzv-backend c10d --rdzv-endpoint "$MASTER_ADDR:$MASTER_PORT" --rdzv-id "${SLURM_JOB_ID}_${STAMP}"
       "$REPO_ROOT/pretrain_gpt.py" "${TRAIN_ARGS[@]}")
fi
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}

cat <<EOF
================================================================================
 run      : $RUN_NAME (preset $PRESET$([ "$SMOKE" != 0 ] && echo ", smoke $SMOKE step" || true))  mode $([ "$LOCAL" = 1 ] && echo local || echo srun)
 scale    : ${NNODES} node x ${GPUS_PER_NODE} GPU = DP ${WORLD}, micro ${MICRO_BATCH}, grad-acc ${GRAD_ACC}, global ${GBS} x ${SEQ}
 schedule : ${TRAIN_ITERS} iters, warmup ${WARMUP_ITERS}, cosine ${LR} -> ${MIN_LR}, optimizer ${OPTIMIZER} (router ${ROUTER_OPT}), arch ${ARCH_HOOK_ARGS[*]:-off}
 data     : ${SIM_DATA_LIST}
 alloc    : PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-<unset>}
 expected : $(python3 -c "import json;print(f\"{json.load(open('$HERE/expected_params.json'))['$PARAM_KEY']['logged_per_rank']:,}\")") params/rank (key $PARAM_KEY)
 log      : ${LOG}
================================================================================
EOF

if [ "$DRY_RUN" = 1 ]; then
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

# ---------------------------------------------------------------------------------------------
# 5. 띄우고 파라미터 수 검사
# ---------------------------------------------------------------------------------------------
mkdir -p "$RUN_DIR/logs" "$TB_DIR"
if [ "$LOCAL" = 0 ] && [ "${SKIP_ENSURE_SQSH:-0}" != 1 ]; then
  # 노드마다 한 번, 컨테이너 밖에서: 로컬 NVMe 에 이미지가 없으면 받아 둔다(fwe-simbatch post.sbatch 와 같은 방식).
  # shellcheck disable=SC2086
  srun --nodes "$NNODES" --ntasks-per-node 1 ${SRUN_EXTRA:-} \
    /groups/AI-LMM/users/taehwak.kwon/exp/engram-host-speed/ensure_sqsh.sh 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "[ERROR] ensure_sqsh 실패" | tee -a "$LOG"; exit 1; }
fi
if [ "$LOCAL" = 0 ] && [ "$STAGE_DATA" = 1 ]; then
  # 노드마다 한 번, 컨테이너 밖에서: S3 원본을 NVMe 로 복사(이어받기·크기 대조)하고 NVMe 목록 SIM_DATA_LIST 를 만든다.
  # shellcheck disable=SC2086
  srun --nodes "$NNODES" --ntasks-per-node 1 ${SRUN_EXTRA:-} \
    bash "$HERE/tools/stage_sim.sh" "$SIM_S3_LIST" "$SIM_NVME_DIR" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "[ERROR] 데이터 NVMe 복사 실패" | tee -a "$LOG"; exit 1; }
  python3 "$HERE/tools/check_data_list.py" "$SIM_DATA_LIST" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "[ERROR] NVMe 데이터 점검 실패: $SIM_DATA_LIST" | tee -a "$LOG"; exit 1; }
fi
{ [ "$SMOKE" = 0 ] || [ "${SMOKE_CKPT:-0}" = 1 ]; } && mkdir -p "$CKPT_DIR"
printf '%s\n' "${CMD[@]}" > "$RUN_DIR/logs/${STAMP}.args.txt"
cp "$PRESET_FILE" "$RUN_DIR/logs/${STAMP}.preset.sh"
git -C "$REPO_ROOT" rev-parse HEAD > "$RUN_DIR/logs/${STAMP}.commit" 2>/dev/null || true

"${CMD[@]}" > >(tee -a "$LOG") 2>&1 &
TRAIN_PID=$!

# 체크포인트 정리(PRUNE_CKPT=0 으로 끔): 저장 1회 ~45GB x 24회 x 8런이 /groups 를 채우지 않도록 최신 2개 + 10000 배수만 남긴다.
#   launch.sh 는 잡당 배치 노드에서 한 번만 돌므로 정리 루프도 자연히 프로세스 1개다(학습 rank 와 무관).
#   tools/prune_ckpt.py 는 latest_checkpointed_iteration.txt 보다 오래된 iter 만 지운다(트래커는 저장이 끝난 뒤 갱신되므로
#   저장 중인 디렉터리는 항상 트래커보다 크다 -> 건드리지 않음). 트래커가 없으면 아무것도 안 지운다.
PRUNE_PID=""
# 정리 실패(권한·python3 없음 등)는 학습 종료코드 RC 를 가리면 안 되므로 항상 || true.
run_prune() { python3 "${PRUNE_SCRIPT:-$HERE/tools/prune_ckpt.py}" "$CKPT_DIR" 2>&1 | tee -a "$LOG" || true; }
if [ "${PRUNE_CKPT:-1}" = 1 ] && { [ "$SMOKE" = 0 ] || [ "${SMOKE_CKPT:-0}" = 1 ]; }; then
  # 루프는 자기 프로세스 그룹(setsid)에서 돌려 stop_prune 이 sleep·python 자식까지 같이 죽인다.
  export -f run_prune; export HERE CKPT_DIR LOG PRUNE_SCRIPT
  setsid bash -c 'while sleep "${PRUNE_EVERY:-600}"; do run_prune; done' &
  PRUNE_PID=$!
fi
stop_prune() { [ -n "$PRUNE_PID" ] && { kill -TERM -- "-$PRUNE_PID" 2>/dev/null || kill "$PRUNE_PID" 2>/dev/null; }; return 0; }

stop_training() {
  kill -TERM "$TRAIN_PID" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$TRAIN_PID" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "$TRAIN_PID" 2>/dev/null || true
}
trap 'stop_prune; stop_training; exit 130' INT TERM

set +e
python3 "$HERE/tools/check_params.py" --preset "$PARAM_KEY" --log "$LOG" --wait "$PARAM_WAIT" --pid "$TRAIN_PID" \
  2>&1 | tee -a "$LOG"
CHECK_RC=${PIPESTATUS[0]}
if [ "$CHECK_RC" = 1 ] || { [ "$CHECK_RC" = 2 ] && kill -0 "$TRAIN_PID" 2>/dev/null; }; then
  echo "[param-check] 파라미터 수 검사 실패(rc $CHECK_RC) — 학습을 중단한다" | tee -a "$LOG"
  stop_prune
  stop_training
  wait "$TRAIN_PID" 2>/dev/null
  exit 3
fi
wait "$TRAIN_PID"
RC=$?
set -e
stop_prune
[ -z "$PRUNE_PID" ] || run_prune   # 마지막 한 번 더(실패해도 RC 는 그대로)
echo "[launch] 학습 종료 rc=$RC" | tee -a "$LOG"
exit "$RC"
