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
#             SMOKE_LOAD=<체크포인트 폴더> 이면 그 체크포인트에서 전체 재개(iteration·옵티마이저·스케줄)해 정확히 N step 돌고
#             저장 없이 끝난다(--exit-interval = 시작 iteration + N). Oracle B 처럼 체크포인트에서만 시작하는 프리셋의 GPU smoke 용.
#   --local   : srun 없이 지금 셸(컨테이너 안)에서 torchrun 1노드로 띄운다. GPU 개발 잡 smoke 용:
#                 GPUS=8 research/runs/tools/gtest.sh env SIM_DATA_LIST=<리허설 sim.tsv> bash examples/moe_baselines/launch.sh token --smoke 50 --local
#   --submit  : 로그인 노드에서 본 런 제출. 자기 자신을 sbatch 로 PARTITION 에 NNODES 노드로 올린다(아래 srun 경로로 실행됨).
#                 PARTITION=gpu-dit-queue(기본; --exclude=gpu-dit-queue-st-p5-node-2 자동). gpu-aisystem-queue 는 우선권이 없어 PREEMPT_GUARD 와 함께만 쓴다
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
#     SEED(기본 1), MASTER_PORT, SIM_DATA_LIST·STAGE_DATA·SIM_S3_LIST·SIM_NVME_DIR(common.sh — 본 런은 S3 -> 노드 NVMe 복사 후 학습)·STAGE_TIMEOUT(3600)·STAGE_LOCK_TIMEOUT(1800)·STAGE_CHECK_TIMEOUT(300)·PARALLEL(tools/stage_sim.sh), PARAM_WAIT, SRUN_EXTRA, CONTAINER_IMAGE,
#     PARTITION, SBATCH_EXTRA(--submit 용 sbatch 추가 인자), SKIP_ENSURE_SQSH,
#     LOG_EXPERT_LOAD(기본 1), MOE_EP(EP 8 프리셋의 EP 를 바꿈: 4|2|1, 기본은 프리셋 값 8 — 비교 smoke 용), MOE_SPEED(full | a2a | a2a_nocg | graph | off; 비우면 프리셋의 PRESET_SPEED — 아래 2b절),
#     OFFLOAD_CKPT(본 런 기본 1, smoke 기본 0 — 아래 5절), OFFLOAD_EVERY(초, 기본 600), OFFLOAD_FINAL_TIMEOUT(초, 기본 1800),
#     OFFLOAD_S3_ROOT(기본 s3://sr-gpu-data-bucket/AI-LMM/moe-baselines/checkpoints; 시험은 .../moe-baselines/_test/...),
#     PALOMA_VAL(기본 1)·PALOMA_INTERVAL(기본 500)·PALOMA_AT_START·PALOMA_MANIFEST·PALOMA_SUBSETS·PALOMA_MICRO_BATCH(paloma.sh — Paloma 검증).
#   CUDA_DEVICE_MAX_CONNECTIONS 는 MOE_SPEED/PRESET_SPEED 가 정한다(off·graph 1, full·a2a·a2a_nocg 32). 환경변수로 준 값은 무시한다.
#   체크포인트는 자동으로 지우지 않는다(예전 PRUNE_CKPT 제거): S3 이관·검증이 끝난 것만, 최신 2개를 빼고 로컬에서 지운다.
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
# shellcheck source=paloma.sh
source "$HERE/paloma.sh"     # PALOMA_ARGS(Paloma 검증, 기본 켬; PALOMA_VAL=0 이면 끔)
# 할당자: 모든 프리셋에 같은 설정(런 간 공정성). split attention(ours)은 이게 없으면 단편화로 OOM 이 난다(C2).
#   srun/torchrun 환경으로 넘긴다(아래 CMD). 바깥에서 PYTORCH_CUDA_ALLOC_CONF 를 주면 그 값을 쓴다.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
MODEL_ARGS=(); MOE_ARGS=(); EXTRA_ARGS=(); PARAM_KEY=""
# 프리셋이 정할 수 있는 것: EXIT_INTERVAL(본 런을 이 iteration 에서 저장 후 끝냄; 스케줄은 그대로 47,684 기준 — lory_warmup),
#   REQUIRE_CKPT=1(체크포인트를 읽는 실행인데 CKPT_DIR 에 체크포인트가 없으면 시작하지 않음 — lory: 처음부터 학습 방지).
EXIT_INTERVAL=""; REQUIRE_CKPT=0
#   학습 후 단계(ReMoE 등)용 — 비우면 아래 기본값(100B 사전학습 스케줄)과 같다. env 로는 못 바꾸고 프리셋만 정한다:
#   PRESET_TRAIN_ITERS·PRESET_WARMUP_ITERS·PRESET_LR_DECAY_STYLE·PRESET_WEIGHT_DECAY·PRESET_ADAM_BETA2,
#   PRESET_DIST_OPT=0(--use-distributed-optimizer·--overlap-param-gather·--overlap-grad-reduce 를 뺀다),
#   PRESET_PRETRAINED_CKPT(--pretrained-checkpoint: 런 체크포인트 폴더가 비었을 때만 이 폴더에서 finetune 로드 —
#     가중치만, iteration 0. 저장은 언제나 이 런의 CKPT_DIR. 아래 "체크포인트 폴더 가드"),
#   PRESET_NO_RESUME=1(CKPT_DIR 에 체크포인트가 있으면 시작하지 않음), PRESET_TRAIN_DATA_SKIP_SAMPLES(--train-data-skip-samples).
PRESET_TRAIN_ITERS=""; PRESET_WARMUP_ITERS=""; PRESET_LR_DECAY_STYLE=""; PRESET_WEIGHT_DECAY=""; PRESET_ADAM_BETA2=""
PRESET_DIST_OPT=1; PRESET_PRETRAINED_CKPT=""; PRESET_NO_RESUME=0; PRESET_TRAIN_DATA_SKIP_SAMPLES=""
#   PRESET_LOAD_DIR: 런 체크포인트 폴더(CKPT_DIR)에 트래커가 없을 때만 --load 를 이 폴더로 — 전체 재개(iteration·옵티마이저·
#     스케줄·데이터 위치; finetune 이 아님). 저장은 언제나 CKPT_DIR. 첫 저장 뒤에는 CKPT_DIR 에서 이어 간다(oracle_warmup:
#     token_qb iter 2000 -> 2384). REQUIRE_CKPT 는 이 폴더의 트래커로도 만족한다.
PRESET_LOAD_DIR=""
#   PRESET_SPEED(off | graph | a2a | a2a_nocg | full): 속도 전용 설정 묶음(2b절). 기본 off(dense 등). env MOE_SPEED 가 있으면 그것을 쓴다(A/B smoke).
PRESET_SPEED=off
# shellcheck source=presets/dense.sh
source "$PRESET_FILE"
[ -n "$PARAM_KEY" ] || { echo "[ERROR] $PRESET_FILE 가 PARAM_KEY 를 정하지 않았다" >&2; exit 1; }
# stepped·Lory 는 속도 설정 off 만(2b절): 노드를 잡기 전(--submit 포함)에 거부한다.
_speed_req=${MOE_SPEED:-$PRESET_SPEED}
if [ "$_speed_req" != off ]; then
  for a in "${MOE_ARGS[@]}"; do
    case "$a" in --moe-stepped|--moe-lory)
      echo "[ERROR] MOE_SPEED/PRESET_SPEED=$_speed_req: $a 프리셋($PRESET)은 off 만 허용(launch.sh 2b절)" >&2; exit 1 ;;
    esac
  done
fi

# 데이터 사전 점검: 목록 파일과 모든 prefix 의 .bin/.idx 가 있어야 한다(없으면 노드를 잡기 전에 끝낸다).
#   STAGE_DATA=1(본 런 기본)이면 NVMe 사본은 잡 안에서 만들므로 여기서는 S3 원본 목록을 aws 로 본다(stage_sim.sh --check:
#   목록 형식·가중치·prefix 위치·모든 객체 존재). /s3 FUSE 는 어디서도 읽지 않는다(멈춘 마운트에 노드가 묶이지 않게). --dry-run 은 경고만 한다.
#   --local 은 컨테이너 안이라 복사하지 않는다: NVMe 사본이 이미 있고 컨테이너에 보이거나, SIM_DATA_LIST 를 따로 줘야 한다.
if [ "$STAGE_DATA" = 1 ] && [ "$LOCAL" = 0 ]; then
  PRECHECK_LIST=$SIM_S3_LIST
  PRECHECK=(env STAGE_TIMEOUT="${STAGE_CHECK_TIMEOUT:-300}" bash "$HERE/tools/stage_sim.sh" --check "$SIM_S3_LIST")
else
  PRECHECK_LIST=$SIM_DATA_LIST; PRECHECK=(python3 "$HERE/tools/check_data_list.py" "$SIM_DATA_LIST")
fi
if ! "${PRECHECK[@]}"; then
  if [ "$DRY_RUN" = 1 ]; then echo "[WARN] 데이터 점검 실패(dry-run 이라 계속): $PRECHECK_LIST" >&2
  else
    echo "[ERROR] 데이터 점검 실패: $PRECHECK_LIST" >&2
    [ "$LOCAL" = 1 ] && [ "$STAGE_DATA" = 1 ] && echo "[ERROR] --local 은 S3 에서 복사하지 않는다 — SIM_DATA_LIST=<리허설 sim.tsv> 를 주거나 NVMe 사본을 먼저 만든다(tools/stage_sim.sh)" >&2
    exit 1
  fi
fi
# NVMe 위 데이터는 컨테이너에 따로 마운트한다(/groups·/users 만 기본 마운트).
DATA_MOUNT=""
case "$SIM_DATA_LIST" in /opt/dlami/nvme/*) d=$(dirname "$SIM_DATA_LIST"); DATA_MOUNT=",$d:$d" ;; esac
if [ "$PALOMA_VAL" = 1 ] && [ ! -f "$PALOMA_MANIFEST" ]; then
  if [ "$DRY_RUN" = 1 ]; then echo "[WARN] Paloma manifest 없음(dry-run 이라 계속): $PALOMA_MANIFEST" >&2
  else echo "[ERROR] Paloma manifest 없음: $PALOMA_MANIFEST (tools/build_paloma.py 로 만들거나 PALOMA_VAL=0)" >&2; exit 1; fi
fi

# ---------------------------------------------------------------------------------------------
# 1. 규모·길이 (Global Constraints)
# ---------------------------------------------------------------------------------------------
NNODES=${NNODES:-2}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
[ "$LOCAL" = 1 ] && NNODES=1
WORLD=$(( NNODES * GPUS_PER_NODE ))
MICRO_BATCH=${MICRO_BATCH:-4}
TRAIN_ITERS=${PRESET_TRAIN_ITERS:-47684}   # 100B 토큰 = 47,684 step x 256 x 8192 (스케줄은 전체 길이 기준, smoke 도 같음)
WARMUP_ITERS=${PRESET_WARMUP_ITERS:-2000}
LR_DECAY_STYLE=${PRESET_LR_DECAY_STYLE:-cosine}
WEIGHT_DECAY=${PRESET_WEIGHT_DECAY:-0.1}
ADAM_BETA2=${PRESET_ADAM_BETA2:-0.95}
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
RUN_NAME_BASE=$RUN_NAME
[ "$SMOKE" != 0 ] && RUN_NAME="${RUN_NAME}_smoke"
RUNS_ROOT=${RUNS_ROOT:-/groups/AI-LMM/users/taehwak.kwon/research/runs}
RUN_DIR=$RUNS_ROOT/$RUN_NAME
STAMP=$(date +%y%m%d_%H%M%S)
LOG=$RUN_DIR/logs/${STAMP}.log
CKPT_DIR=$RUN_DIR/checkpoints
TB_DIR=$RUN_DIR/tensorboard/$STAMP

# 체크포인트 폴더 가드(PRESET_PRETRAINED_CKPT 프리셋 — ReMoE 등): 사전학습 런의 체크포인트를 절대 덮어쓰지 않는다.
#   이 런의 RUN_DIR(smoke 면 _smoke 를 붙이기 전 이름의 폴더도)이 사전학습 런 폴더(체크포인트 폴더의 부모)와 같거나 그
#   안/밖으로 겹치면, 또는 CKPT_DIR 이 사전학습 체크포인트 폴더와 겹치면 시작하지 않는다(--dry-run·--submit 포함, 어떤
#   폴더도 만들기 전에).
if [ -n "$PRESET_PRETRAINED_CKPT" ]; then
  _pre_ck=$(realpath -m "$PRESET_PRETRAINED_CKPT"); _pre_run=$(dirname "$_pre_ck")
  _ck=$(realpath -m "$CKPT_DIR"); _bad=""
  case "$_ck/" in "$_pre_ck/"*) _bad="CKPT_DIR($_ck) 가 사전학습 체크포인트 폴더($_pre_ck) 안" ;; esac
  [ -z "$_bad" ] && case "$_pre_ck/" in "$_ck/"*) _bad="사전학습 체크포인트($_pre_ck) 가 CKPT_DIR($_ck) 안" ;; esac
  for _run in "$(realpath -m "$RUN_DIR")" "$(realpath -m "$RUNS_ROOT/$RUN_NAME_BASE")"; do
    [ -z "$_bad" ] && case "$_run/" in "$_pre_run/"*) _bad="런 폴더($_run) 가 사전학습 런 폴더($_pre_run) 안" ;; esac
    [ -z "$_bad" ] && case "$_pre_run/" in "$_run/"*) _bad="사전학습 런 폴더($_pre_run) 가 런 폴더($_run) 안" ;; esac
  done
  if [ -n "$_bad" ]; then
    echo "[ERROR] 체크포인트 폴더 가드: $_bad — 사전학습 체크포인트를 덮어쓸 수 있어 시작하지 않는다(RUN_NAME 을 바꾼다)" >&2; exit 1
  fi
  if [ "$DRY_RUN" = 0 ] && [ ! -s "$_pre_ck/latest_checkpointed_iteration.txt" ]; then
    echo "[ERROR] 사전학습 체크포인트 없음: $_pre_ck" >&2; exit 1
  fi
fi
# PRESET_LOAD_DIR 가드: 이 런의 CKPT_DIR 과 같은 폴더면 의미가 없고(트래커가 생기면 어차피 CKPT_DIR), 겹치면 원본을 덮어쓸 수 있다.
LOAD_DIR=$CKPT_DIR; LOAD_FROM_PRESET=0
if [ -n "$PRESET_LOAD_DIR" ]; then
  _ld=$(realpath -m "$PRESET_LOAD_DIR"); _ck=$(realpath -m "$CKPT_DIR")
  case "$_ck/" in "$_ld/"*) echo "[ERROR] PRESET_LOAD_DIR($_ld) 가 CKPT_DIR($_ck) 와 같거나 그 위 — 원본을 덮어쓸 수 있어 시작하지 않는다" >&2; exit 1 ;; esac
  case "$_ld/" in "$_ck/"*) echo "[ERROR] PRESET_LOAD_DIR($_ld) 가 CKPT_DIR($_ck) 안 — 시작하지 않는다" >&2; exit 1 ;; esac
  if [ "$SMOKE" = 0 ] && [ ! -s "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
    LOAD_DIR=$PRESET_LOAD_DIR; LOAD_FROM_PRESET=1
    if [ "$DRY_RUN" = 0 ] && [ ! -s "$PRESET_LOAD_DIR/latest_checkpointed_iteration.txt" ]; then
      echo "[ERROR] PRESET_LOAD_DIR 에 체크포인트 없음: $PRESET_LOAD_DIR" >&2; exit 1
    fi
  fi
fi
if [ "$PRESET_NO_RESUME" = 1 ] && [ -s "$CKPT_DIR/latest_checkpointed_iteration.txt" ]; then
  echo "[ERROR] 프리셋 $PRESET 은 이어 돌리기를 지원하지 않는다(PRESET_NO_RESUME): $CKPT_DIR 에 체크포인트가 있다 — 새 RUN_NAME 으로" >&2; exit 1
fi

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
# PRESET_DIST_OPT=0: 분산 optimizer·param gather/grad reduce overlap 을 뺀다(파라미터 대부분이 얼어 있는 router-only 학습).
GRAD_REDUCE_ARGS=(--overlap-grad-reduce)
if [ "$PRESET_DIST_OPT" = 0 ]; then
  _opt=(); for a in "${OPT_ARGS[@]}"; do case "$a" in --use-distributed-optimizer|--overlap-param-gather) ;; *) _opt+=("$a") ;; esac; done
  OPT_ARGS=("${_opt[@]}"); GRAD_REDUCE_ARGS=()
fi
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
# 2b. 속도 전용 설정(수식 같음; runs/speed/REPORT.md 최적 조합, 사용자 승인 12-20). 파라미터·버퍼·옵티마이저 상태를 바꾸지 않아
#     체크포인트 호환. 프리셋마다 1노드 25 step smoke 로 같은 seed 기존 설정 대비 loss@1/@20·grad norm@1 이 잡음 안임을 확인한
#     프리셋만 PRESET_SPEED 를 켠다(.superpowers/sdd/2026-12-19-moe-baselines-impl/task-F1-report.md).
#   full : --moe-token-dispatcher-type alltoall -> flex(기본 backend ncclep, TE ep), --moe-router-fusion,
#          --overlap-moe-expert-parallel-comm, attn CUDA graph(TE), CUDA_DEVICE_MAX_CONNECTIONS=32, NCCL_GRAPH_REGISTER=0.
#   a2a  : full 에서 flex 만 뺀 것 — alltoall dispatcher 그대로 + --moe-router-fusion + --overlap-moe-expert-parallel-comm
#          + attn CUDA graph + CUDA_DEVICE_MAX_CONNECTIONS=32 + NCCL_GRAPH_REGISTER=0. flex 를 거부하는 chunk 라우팅 프리셋용
#          (token 1노드 5.99 vs full 5.87 s/step, runs/speed/REPORT.md Phase 2 #3; 프리셋별 smoke: runs/speed/REPORT_F4.md).
#   a2a_nocg: a2a 에서 attn CUDA graph(와 NCCL_GRAPH_REGISTER=0)를 뺀 것. CUDA graph 를 거부하는 ours_* 용
#          (--chunk-marker-interval 이 거부). stepped 에는 못 쓴다(EP overlap 이 생성기를 건너뜀 — 아래 off 줄).
#   graph: attn CUDA graph 만(+ NCCL_GRAPH_REGISTER=0). Lory 용으로 만들었으나 _validate_moe_lory 가 CUDA graph 를 거부해 못 쓴다(F4).
#   off: 아무것도 안 바꿈. stepped·Lory 는 off 만 허용(아래 검사가 다른 값을 거부; F4: stepped 는 flex·CUDA graph 를 config 가 거부하고
#        EP overlap 은 생성기를 건너뛰어 틀린 라우팅 후 assert, Lory 는 CUDA graph 를 config 가 거부하고 dispatcher 가 없다).
#   NCCL_GRAPH_REGISTER=0: expandable_segments 와 CUDA graph 를 같이 쓰려면 필요(arguments.py assert).
# ---------------------------------------------------------------------------------------------
# MOE_EP: --expert-model-parallel-size 8 인 프리셋의 EP 를 바꾼다(PARAM_KEY -> <key>_ep<k>, expected_params.json).
#   expert init RNG 가 EP rank 에 걸려 iter 1 loss 부터 달라진다: 모든 MoE 런은 같은 EP 여야 한다(기본 8 유지).
if [ -n "${MOE_EP:-}" ]; then
  _ep_i=-1
  for i in "${!MOE_ARGS[@]}"; do [ "${MOE_ARGS[$i]}" = --expert-model-parallel-size ] && _ep_i=$((i + 1)); done
  { [ "$_ep_i" -ge 0 ] && [ "${MOE_ARGS[$_ep_i]}" = 8 ]; } \
    || { echo "[ERROR] MOE_EP 는 --expert-model-parallel-size 8 프리셋에만(프리셋 $PRESET)" >&2; exit 1; }
  if [ "$MOE_EP" != 8 ]; then MOE_ARGS[_ep_i]=$MOE_EP; PARAM_KEY=${PARAM_KEY}_ep${MOE_EP}; fi
fi
SPEED=${MOE_SPEED:-$PRESET_SPEED}
CDMC=1; SPEED_ENV=()
case "$SPEED" in
  off) ;;
  full|a2a|a2a_nocg|graph)
    if [ "$SPEED" != graph ]; then
      # full: alltoall -> flex. a2a: alltoall 그대로. 둘 다 router fusion + EP overlap 을 dispatcher 뒤에 붙인다.
      _disp=alltoall; [ "$SPEED" = full ] && _disp=flex
      _sped=(); _found=0
      for a in "${MOE_ARGS[@]}"; do
        if [ "$_found" = 1 ]; then
          [ "$a" = alltoall ] || { echo "[ERROR] MOE_SPEED=$SPEED 은 alltoall dispatcher 프리셋에만(지금: $a)" >&2; exit 1; }
          _sped+=("$_disp" --moe-router-fusion --overlap-moe-expert-parallel-comm); _found=2; continue
        fi
        _sped+=("$a"); [ "$a" = --moe-token-dispatcher-type ] && _found=1
      done
      [ "$_found" = 2 ] || { echo "[ERROR] MOE_SPEED=$SPEED: 프리셋에 --moe-token-dispatcher-type 없음" >&2; exit 1; }
      MOE_ARGS=("${_sped[@]}"); CDMC=32
    fi
    if [ "$SPEED" != a2a_nocg ]; then
      EXTRA_ARGS+=(--cuda-graph-impl transformer_engine --cuda-graph-modules attn)
      SPEED_ENV=(NCCL_GRAPH_REGISTER=0); export NCCL_GRAPH_REGISTER=0
    fi ;;
  *) echo "[ERROR] MOE_SPEED/PRESET_SPEED=$SPEED 지원 안 함(full|a2a|a2a_nocg|graph|off)" >&2; exit 1 ;;
esac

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
# 검증: sim 은 분할 불가(--split 100,0,0) → Megatron 기본 검증은 --eval-iters 0 으로 끄고, Paloma 검증(paloma.sh)을 따로 붙인다.
# shellcheck disable=SC2206
COMMON_DATA_ARGS=($DATA_ARGS $TOKENIZER_ARGS --no-create-attention-mask-in-dataloader --eod-mask-loss --num-workers 4)
COMMON_TRAIN_ARGS=(
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
  --transformer-impl transformer_engine --bf16
  --micro-batch-size "$MICRO_BATCH" --global-batch-size "$GBS"
  --train-iters "$TRAIN_ITERS" --lr-warmup-iters "$WARMUP_ITERS" --lr-decay-style "$LR_DECAY_STYLE"
  --lr "$LR" --min-lr "$MIN_LR"
  --adam-beta1 0.9 --adam-beta2 "$ADAM_BETA2" --weight-decay "$WEIGHT_DECAY" --clip-grad 1.0
  "${OPT_ARGS[@]}"
  "${GRAD_REDUCE_ARGS[@]}"
  --seed "$SEED"
  --eval-iters 0 --eval-interval 1000
  --log-interval 1 --log-throughput --tensorboard-dir "$TB_DIR"
  --distributed-timeout-minutes 120
  # vocab 128k: 비융합 CE 는 micro 4 에서 fp32 logits(4x8192x128256 = 15.7GiB)를 또 만들어 OOM(12-19 dense smoke) → TE 융합 CE.
  --cross-entropy-loss-fusion --cross-entropy-fusion-impl te
  --manual-gc --manual-gc-interval 100
)
if [ "$SMOKE" != 0 ]; then
  SMOKE_EXIT=$SMOKE
  if [ -n "${SMOKE_LOAD:-}" ] && [ "${SMOKE_CKPT:-0}" != 1 ]; then
    # 시작 iteration + N 에서 끝낸다(그 사이의 어떤 iteration 도 그 수의 배수가 아니다): 정확히 N step.
    _st=$(cat "$SMOKE_LOAD/latest_checkpointed_iteration.txt" 2>/dev/null || true)
    if [[ "$_st" =~ ^[0-9]+$ ]]; then SMOKE_EXIT=$(( _st + SMOKE ))
    elif [ "$DRY_RUN" = 1 ]; then echo "[WARN] SMOKE_LOAD 트래커 없음(dry-run 이라 계속): $SMOKE_LOAD" >&2
    else echo "[ERROR] SMOKE_LOAD 에 체크포인트 없음: $SMOKE_LOAD" >&2; exit 1; fi
  fi
  RUN_ARGS=(--exit-interval "$SMOKE_EXIT")   # 체크포인트 저장·로드 없음(SMOKE_LOAD 면 로드만)
  [ -n "${SMOKE_LOAD:-}" ] && [ "${SMOKE_CKPT:-0}" != 1 ] && RUN_ARGS+=(--load "$SMOKE_LOAD" --ckpt-format torch_dist
                                                                         --use-checkpoint-opt_param-scheduler)
  # SMOKE_CKPT=1: 재개 시험용. 본 런과 같은 저장 인자로 <run>_smoke/checkpoints 에 저장·로드한다.
  [ "${SMOKE_CKPT:-0}" = 1 ] && RUN_ARGS+=(--save "$CKPT_DIR" --load "$CKPT_DIR" --save-interval "$SAVE_INTERVAL"
                                          --ckpt-format torch_dist --use-checkpoint-opt_param-scheduler)
else
  RUN_ARGS=(--save "$CKPT_DIR" --load "$LOAD_DIR" --save-interval "$SAVE_INTERVAL" --ckpt-format torch_dist
            --use-checkpoint-opt_param-scheduler)
  if [ -n "$EXIT_INTERVAL" ]; then RUN_ARGS+=(--exit-interval "$EXIT_INTERVAL"); fi
fi
# PRESET_PRETRAINED_CKPT: 런 폴더가 비었으면 사전학습 체크포인트에서 finetune 로드(가중치만). smoke 도 같은 가중치에서 시작한다
#   (smoke 는 --load/--save 가 없으므로 언제나 사전학습 체크포인트를 읽는다 — 무작위 초기화로 돌지 않게).
if [ -n "$PRESET_PRETRAINED_CKPT" ]; then
  RUN_ARGS+=(--pretrained-checkpoint "$PRESET_PRETRAINED_CKPT")
  [ "$SMOKE" != 0 ] && [ "${SMOKE_CKPT:-0}" != 1 ] && RUN_ARGS+=(--ckpt-format torch_dist)
fi
[ -n "$PRESET_TRAIN_DATA_SKIP_SAMPLES" ] && RUN_ARGS+=(--train-data-skip-samples "$PRESET_TRAIN_DATA_SKIP_SAMPLES")
if [ "$REQUIRE_CKPT" = 1 ] && { [ "$SMOKE" = 0 ] || [ "${SMOKE_CKPT:-0}" = 1 ]; } \
   && [ ! -s "$CKPT_DIR/latest_checkpointed_iteration.txt" ] \
   && { [ "$LOAD_FROM_PRESET" = 0 ] || [ ! -s "$LOAD_DIR/latest_checkpointed_iteration.txt" ]; }; then
  if [ "$DRY_RUN" = 1 ]; then echo "[WARN] 체크포인트 없음(dry-run 이라 계속): $CKPT_DIR" >&2
  else echo "[ERROR] 프리셋 $PRESET 은 체크포인트에서만 시작한다(REQUIRE_CKPT): $CKPT_DIR 에 없음" >&2; exit 1; fi
fi
TRAIN_ARGS=("${COMMON_MODEL_ARGS[@]}" "${COMMON_DATA_ARGS[@]}" "${COMMON_TRAIN_ARGS[@]}" "${RUN_ARGS[@]}"
            "${MODEL_ARGS[@]}" "${MOE_ARGS[@]}" "${EXTRA_ARGS[@]}" "${PALOMA_ARGS[@]}")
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
       env PYTHONPATH="$PYTHONPATH" CUDA_DEVICE_MAX_CONNECTIONS=$CDMC
       ${PYTORCH_CUDA_ALLOC_CONF:+PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF}
       "${SPEED_ENV[@]}"
       torchrun --nnodes "$NNODES" --nproc-per-node "$GPUS_PER_NODE"
       --rdzv-backend c10d --rdzv-endpoint "$MASTER_ADDR:$MASTER_PORT" --rdzv-id "${SLURM_JOB_ID}_${STAMP}"
       "$REPO_ROOT/pretrain_gpt.py" "${TRAIN_ARGS[@]}")
fi
export CUDA_DEVICE_MAX_CONNECTIONS=$CDMC

SUMMARY_EXTRA=""
[ -n "$PRESET_PRETRAINED_CKPT" ] && SUMMARY_EXTRA+=$'\n'" init     : finetune from ${PRESET_PRETRAINED_CKPT} (weights only, iteration 0 when ${CKPT_DIR} is empty)"
[ -n "$PRESET_TRAIN_DATA_SKIP_SAMPLES" ] && SUMMARY_EXTRA+=$'\n'" data skip: first ${PRESET_TRAIN_DATA_SKIP_SAMPLES} samples of the blended train set"
[ "$LOAD_FROM_PRESET" = 1 ] && SUMMARY_EXTRA+=$'\n'" resume   : from ${LOAD_DIR} (full resume; saves go to ${CKPT_DIR})"
[ "$SMOKE" != 0 ] && [ -n "${SMOKE_LOAD:-}" ] && [ "${SMOKE_CKPT:-0}" != 1 ] && SUMMARY_EXTRA+=$'\n'" smoke    : resume from ${SMOKE_LOAD}, exit at iteration ${SMOKE_EXIT}, no save"
cat <<EOF
================================================================================
 run      : $RUN_NAME (preset $PRESET$([ "$SMOKE" != 0 ] && echo ", smoke $SMOKE step" || true))  mode $([ "$LOCAL" = 1 ] && echo local || echo srun)
 scale    : ${NNODES} node x ${GPUS_PER_NODE} GPU = DP ${WORLD}, micro ${MICRO_BATCH}, grad-acc ${GRAD_ACC}, global ${GBS} x ${SEQ}
 schedule : ${TRAIN_ITERS} iters, warmup ${WARMUP_ITERS}, ${LR_DECAY_STYLE} ${LR} -> ${MIN_LR}, optimizer ${OPTIMIZER} (router ${ROUTER_OPT}), arch ${ARCH_HOOK_ARGS[*]:-off}${SUMMARY_EXTRA}
 data     : ${SIM_DATA_LIST}
 alloc    : PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-<unset>}
 speed    : ${SPEED} (CUDA_DEVICE_MAX_CONNECTIONS=${CDMC}${SPEED_ENV[*]:+ ${SPEED_ENV[*]}})
 paloma   : $([ "$PALOMA_VAL" = 1 ] && echo "every ${PALOMA_INTERVAL} iters$([ "$PALOMA_AT_START" = 1 ] && echo " + iteration 0")${PALOMA_SUBSETS:+, subsets ${PALOMA_SUBSETS}} ($PALOMA_MANIFEST)" || echo off)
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
# 우선권 없는 파티션 양보(PREEMPT_GUARD=<runs/tools/job_guard.sh>): 남의 잡이 노드를 기다리면 이 잡이 스스로 취소한다(12-22 사용자,
#   gpu-aisystem-queue). 학습 전에 자기 시험(squeue·sacct·scancel 이 배치 노드에서 되는지)을 통과해야 시작하고, 실패하면 학습하지 않는다.
#   감시는 데이터 복사·이미지 준비 동안에도 돈다. 루프는 자기 프로세스 그룹(setsid)이라 끝날 때 그룹째 정리한다.
# 같은 런 폴더에 잡이 둘 붙지 않게(같은 체크포인트·S3 접두어에 동시에 쓰면 망가짐) 잡 동안 잠근다(/groups 는 Lustre flock 마운트).
if [ "$LOCAL" = 0 ]; then
  exec 8>"$RUN_DIR/logs/run.lock"
  flock -n 8 || { echo "[ERROR] 다른 잡이 이미 $RUN_DIR 를 쓰고 있다(run.lock) — 시작하지 않는다" | tee -a "$LOG"; exit 1; }
fi
GUARD_PID=""; WATCHDOG_PID=""
if [ -n "${PREEMPT_GUARD:-}" ] && [ "$LOCAL" = 0 ]; then
  if ! bash "$PREEMPT_GUARD" "$RUN_DIR" --selftest; then
    echo "[ERROR] PREEMPT_GUARD 자기 시험 실패($RUN_DIR/logs/guard.log) — 감시 없이 학습하지 않는다" | tee -a "$LOG"; exit 1
  fi
  setsid bash "$PREEMPT_GUARD" "$RUN_DIR" &
  GUARD_PID=$!
  echo "[guard] 양보 감시 시작 pid $GUARD_PID ($PREEMPT_GUARD)" | tee -a "$LOG"
  # 감시가 죽으면(rc 2: 대기열을 계속 못 읽음, 또는 kill) 감시 없이 돌지 않도록 이 스크립트에 TERM 을 보내 학습을 멈춘다.
  #   표지(preempted_)를 남겨 resubmit_loop.sh 가 나중에 이어 학습하게 한다.
  ( trap 'exit 0' TERM INT   # scancel(사용자·양보)로 함께 TERM 을 받으면 표지 없이 조용히 끝낸다
    while kill -0 "$GUARD_PID" 2>/dev/null; do sleep 15; done
    echo "[guard] 양보 감시가 끝남 — 감시 없이 학습하지 않으므로 중단한다" | tee -a "$LOG"
    echo "$(date -u +%FT%TZ) watchdog: guard exited" > "$RUN_DIR/logs/preempted_${SLURM_JOB_ID}"
    kill -TERM $$ ) &
  WATCHDOG_PID=$!
fi
stop_guard() {
  [ -n "$WATCHDOG_PID" ] && { kill "$WATCHDOG_PID" 2>/dev/null || true; }
  [ -n "$GUARD_PID" ] && { kill -TERM -- "-$GUARD_PID" 2>/dev/null || kill "$GUARD_PID" 2>/dev/null || true; }
  return 0
}
trap stop_guard EXIT   # 마지막 이관까지 감시를 유지하고(그 사이 양보하면 다음 잡이 이어 올린다) 스크립트가 끝날 때 정리
if [ "$LOCAL" = 0 ] && [ "${SKIP_ENSURE_SQSH:-0}" != 1 ]; then
  # 노드마다 한 번, 컨테이너 밖에서: 로컬 NVMe 에 이미지가 없으면 받아 둔다(fwe-simbatch post.sbatch 와 같은 방식).
  # shellcheck disable=SC2086
  # (set -e 아래에서 실패한 파이프는 바로 끝나므로 if ! 로 받아야 [ERROR] 줄이 로그에 남는다.)
  if ! srun --nodes "$NNODES" --ntasks-per-node 1 ${SRUN_EXTRA:-} \
      /groups/AI-LMM/users/taehwak.kwon/exp/engram-host-speed/ensure_sqsh.sh 2>&1 | tee -a "$LOG"; then
    echo "[ERROR] ensure_sqsh 실패" | tee -a "$LOG"; exit 1
  fi
fi
if [ "$LOCAL" = 0 ] && [ "$STAGE_DATA" = 1 ]; then
  # 노드마다 한 번, 컨테이너 밖에서: S3 원본을 NVMe 로 복사(이어받기·크기 대조)하고 NVMe 목록 SIM_DATA_LIST 를 만든다.
  #   시간 한도 STAGE_TIMEOUT(기본 3600 s)·잠금 대기 STAGE_LOCK_TIMEOUT(기본 1800 s)은 stage_sim.sh 가 지킨다(srun 이 env 를 넘긴다).
  # shellcheck disable=SC2086
  if ! srun --nodes "$NNODES" --ntasks-per-node 1 ${SRUN_EXTRA:-} \
      bash "$HERE/tools/stage_sim.sh" "$SIM_S3_LIST" "$SIM_NVME_DIR" 2>&1 | tee -a "$LOG"; then
    echo "[ERROR] 데이터 NVMe 복사 실패(시간 초과 포함, STAGE_TIMEOUT=${STAGE_TIMEOUT:-3600}s) — 학습 시작 안 함" | tee -a "$LOG"; exit 1
  fi
  if ! python3 "$HERE/tools/check_data_list.py" "$SIM_DATA_LIST" 2>&1 | tee -a "$LOG"; then
    echo "[ERROR] NVMe 데이터 점검 실패: $SIM_DATA_LIST" | tee -a "$LOG"; exit 1
  fi
fi
{ [ "$SMOKE" = 0 ] || [ "${SMOKE_CKPT:-0}" = 1 ]; } && mkdir -p "$CKPT_DIR"
printf '%s\n' "${CMD[@]}" > "$RUN_DIR/logs/${STAMP}.args.txt"
cp "$PRESET_FILE" "$RUN_DIR/logs/${STAMP}.preset.sh"
git -C "$REPO_ROOT" rev-parse HEAD > "$RUN_DIR/logs/${STAMP}.commit" 2>/dev/null || true

"${CMD[@]}" > >(tee -a "$LOG") 2>&1 &
TRAIN_PID=$!

# 체크포인트 S3 이관(OFFLOAD_CKPT; 본 런 기본 1, smoke 기본 0 — smoke 체크포인트가 본 접두어에 올라가지 않게):
#   tools/ckpt_offload.py 가 저장이 끝난 iter(latest_checkpointed_iteration.txt 이하)를 전부
#   $OFFLOAD_S3_ROOT/<RUN_NAME>/iter_XXXXXXX/ 로 올리고 키·크기를 검증한 뒤 마커(<run>/s3_offload/)를 남긴다. 로컬 삭제는
#   "검증 완료 AND 최신 2개가 아님" 일 때만. aws 오류·검증 실패는 로그만 남기고 지우지 않는다. aws cli 는 호스트에만 있어
#   배치 노드(컨테이너 밖)에서 돈다: launch.sh 는 잡당 배치 노드에서 한 번만 돌므로 루프도 프로세스 1개다(학습 rank 와 무관).
#   --local(컨테이너 안)에서는 aws 가 없어 로그만 남긴다.
#   트래커가 가리키는 iter 와 최신 2개는 절대 로컬에서 지우지 않는다(ckpt_offload.py --keep-latest 2). runs/lory.sbatch 와
#   tools/lory_upcycle.py 가 이것에 기댄다: warmup 런의 트래커와 iter_0002384 를 로컬에서 읽고, upcycle 결과를 lory 런 폴더에 쓴다.
OFFLOAD_PID=""
OFFLOAD_S3="${OFFLOAD_S3_ROOT:-s3://sr-gpu-data-bucket/AI-LMM/moe-baselines/checkpoints}/$RUN_NAME"
export AWS_CONFIG_FILE=${AWS_CONFIG_FILE:-/groups/AI-LMM/users/taehwak.kwon/data/fineweb-edu-prep/aws_s3.cfg}
# 이관 실패(aws·권한·python3 없음 등)는 학습 종료코드 RC 를 가리면 안 되므로 항상 || true.
#   OFFLOAD_ARGS: 도구에 덧붙일 인자(마지막 pass 의 --max-seconds). 연속 3번 실패하면 <run>/s3_offload/STATUS 가 생기고
#   실패한 pass 마다 로그에 [OFFLOAD-FAILING] 이 찍힌다(성공하면 STATUS 삭제).
# shellcheck disable=SC2086
run_offload() { python3 "${OFFLOAD_SCRIPT:-$HERE/tools/ckpt_offload.py}" "$CKPT_DIR" "$OFFLOAD_S3" ${OFFLOAD_ARGS:-} 2>&1 | tee -a "$LOG" || true; }
OFFLOAD_CKPT=${OFFLOAD_CKPT:-$([ "$SMOKE" = 0 ] && echo 1 || echo 0)}
if [ "$OFFLOAD_CKPT" = 1 ] && { [ "$SMOKE" = 0 ] || [ "${SMOKE_CKPT:-0}" = 1 ]; }; then
  # 루프는 자기 프로세스 그룹(setsid)에서 돌려 stop_offload 가 sleep·python·aws 자식까지 같이 죽인다.
  #   (끊긴 업로드는 마커가 없어 다음 pass 가 처음부터 다시 올린다. ckpt_offload.py 는 flock 으로 pass 가 겹치지 않게 한다.)
  export -f run_offload; export HERE CKPT_DIR LOG OFFLOAD_SCRIPT OFFLOAD_S3
  setsid bash -c 'while sleep "${OFFLOAD_EVERY:-600}"; do run_offload; done' &
  OFFLOAD_PID=$!
fi
stop_offload() {
  if [ -n "$OFFLOAD_PID" ]; then
    kill -TERM -- "-$OFFLOAD_PID" 2>/dev/null || kill "$OFFLOAD_PID" 2>/dev/null || true
    wait "$OFFLOAD_PID" 2>/dev/null || true
  fi
  return 0
}

stop_training() {
  kill -TERM "$TRAIN_PID" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$TRAIN_PID" 2>/dev/null || return 0; sleep 1; done
  kill -KILL "$TRAIN_PID" 2>/dev/null || true
}
trap 'stop_guard; stop_offload; stop_training; exit 130' INT TERM

set +e
python3 "$HERE/tools/check_params.py" --preset "$PARAM_KEY" --log "$LOG" --wait "$PARAM_WAIT" --pid "$TRAIN_PID" \
  2>&1 | tee -a "$LOG"
CHECK_RC=${PIPESTATUS[0]}
if [ "$CHECK_RC" = 1 ] || { [ "$CHECK_RC" = 2 ] && kill -0 "$TRAIN_PID" 2>/dev/null; }; then
  echo "[param-check] 파라미터 수 검사 실패(rc $CHECK_RC) — 학습을 중단한다" | tee -a "$LOG"
  stop_offload
  stop_training
  wait "$TRAIN_PID" 2>/dev/null
  exit 3
fi
wait "$TRAIN_PID"
RC=$?
set -e
# 학습 종료 표지: 이 뒤(마지막 이관)에 양보로 취소돼도 resubmit_loop.sh 가 다시 제출하지 않게(완료·오류 모두).
#   양보로 학습 도중 끝나면 TERM trap 이 먼저 exit 하므로 이 줄에 오지 않는다.
[ "$LOCAL" = 0 ] && echo "$RC" > "$RUN_DIR/logs/train_rc_${SLURM_JOB_ID}"
stop_offload
# 마지막 pass 한 번 더(마지막 체크포인트까지 올림). 2노드를 붙잡지 않게 OFFLOAD_FINAL_TIMEOUT 초(기본 1800)로 묶는다:
#   도구가 --max-seconds 로 스스로 멈추고(aws 호출마다 남은 시간만), 그래도 안 끝나면 OFFLOAD_FINAL_GRACE 초(기본 120) 뒤
#   프로세스 그룹째 죽인다. 못 올린 것은 로컬에 남아(마커 없음 = 안 지움) 다음 잡의 루프가 올린다.
#   이 동안 TERM/INT(시간 제한·scancel)가 와도 종료코드는 학습 RC 다: 백그라운드 + wait 라서 trap 이 바로 돈다.
if [ -n "$OFFLOAD_PID" ]; then
  FINAL_T=${OFFLOAD_FINAL_TIMEOUT:-1800}
  OFFLOAD_ARGS="--max-seconds $FINAL_T" setsid bash -c run_offload &
  FINAL_PID=$!
  setsid bash -c "sleep $(( FINAL_T + ${OFFLOAD_FINAL_GRACE:-120} )); kill -TERM -- -$FINAL_PID 2>/dev/null" &
  WATCH_PID=$!
  stop_watch() { kill -TERM -- "-$WATCH_PID" 2>/dev/null || true; wait "$WATCH_PID" 2>/dev/null || true; }
  stop_final() { kill -TERM -- "-$FINAL_PID" 2>/dev/null || true; stop_watch; }
  trap 'stop_final; echo "[launch] 마지막 이관 중 신호 — 학습 rc=$RC 로 끝냄" | tee -a "$LOG"; exit "$RC"' INT TERM
  wait "$FINAL_PID" || true
  stop_watch
  trap 'exit "$RC"' INT TERM
fi
echo "[launch] 학습 종료 rc=$RC" | tee -a "$LOG"
exit "$RC"
