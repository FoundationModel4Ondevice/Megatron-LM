#!/bin/bash
# MoE baseline 8런 공통 설정 — 런처/프리셋이 source 한다.
# 데이터: fwe-simbatch sim. 기본 원본은 팀 S3(SIM_S3_LIST; FUSE 경로 /s3/<key> = s3://sr-gpu-data-bucket/<key>).
#   예전 Lustre 사본 exp/fwe-simbatch/full/out/sim.tsv 와 가중치·순서·파일 크기가 같고 .idx 는 전부, .bin 은 표본 구간이 바이트 단위로 같다(F3 검증).
#   srun 본 런은 잡 시작 때 노드마다 aws cli 로 NVMe(SIM_NVME_DIR)에 복사한 뒤(tools/stage_sim.sh) 그 사본을 읽는다(STAGE_DATA=1).
#   리허설·Lustre 등 다른 목록은 SIM_DATA_LIST 로 지정한다 — 이때는 복사하지 않는다(STAGE_DATA 기본 0).
SIM_S3_LIST=${SIM_S3_LIST:-/s3/AI-LMM/fineweb-edu/llama32-simbatch350/sim.s3.tsv}
SIM_NVME_DIR=${SIM_NVME_DIR:-/opt/dlami/nvme/$(id -un)/data/llama32-simbatch350}
if [ -z "${SIM_DATA_LIST:-}" ]; then STAGE_DATA=${STAGE_DATA:-1}; SIM_DATA_LIST=$SIM_NVME_DIR/sim.tsv
else STAGE_DATA=${STAGE_DATA:-0}; fi
# 토크나이저는 로컬 사본(Llama-3.2-1B, vocab 128,256)을 쓴다.
TOKENIZER_DIR=${TOKENIZER_DIR:-/groups/AI-LMM/users/taehwak.kwon/data/tokenizers/Llama-3.2-1B}

# --data-args-path: 파일 내용을 공백 기준으로 분리해 "가중치 경로 가중치 경로 ..." 로 읽는다(sim.tsv 형식과 일치).
# --split 100,0,0: sim 은 .bin 하나가 문서 수 개(번들)뿐이라 문서 단위 분할이 불가능(1% = 0문서 → 인덱스 빌드 무한루프).
#   그래서 전부 학습에 쓰고, 학습 프리셋은 --eval-iters 0 으로 검증을 끈다.
# --data-cache-path: 데이터셋 인덱스 캐시(저장소 밖).
DATA_CACHE=${DATA_CACHE:-/groups/AI-LMM/users/taehwak.kwon/research/runs/cache}
DATA_ARGS="--data-args-path ${SIM_DATA_LIST} --split 100,0,0 --data-cache-path ${DATA_CACHE}"
TOKENIZER_ARGS="--tokenizer-type HuggingFaceTokenizer --tokenizer-model ${TOKENIZER_DIR}"

# 런타임 전제 두 가지:
#  1) 컨테이너에 transformers 가 없어 research/runs/pylibs 에 따로 설치했다
#     (pip install --no-deps --target pylibs transformers "huggingface-hub>=2.4,<3" "tokenizers>=0.23.1,<0.24" safetensors).
#     그 경로를 PYTHONPATH 에 넣는다(PYLIBS 로 덮어쓸 수 있음).
#     MuonH(--optimizer muonh)는 emerging_optimizers 가 필요해 같은 곳에 v0.5.0 을 설치했다(upstream pyproject 의 pin):
#       pip install --no-deps --target pylibs "emerging_optimizers @ git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.5.0"
#     Galvatron 은 0.3.0 이었지만 upstream 은 0.5.0 에만 있는 emerging_optimizers.legacy_soap 을 import 해서
#     0.3.0 이면 emerging optimizer 전체가 꺼진다. 0.3.0 은 비교 테스트 골든 생성용으로만 runs/ref_pylibs/eo030 에 따로 둔다.
#  2) 학습/검사 전에 `make -C megatron/core/datasets` 로 helpers_cpp 를 한 번 빌드해야 한다(공유 FS, gitignore).
REPO_ROOT=${REPO_ROOT:-/groups/AI-LMM/users/taehwak.kwon/research/Megatron-LM}
PYLIBS=${PYLIBS:-/groups/AI-LMM/users/taehwak.kwon/research/runs/pylibs}
PYTHONPATH=${REPO_ROOT}:${PYLIBS}${PYTHONPATH:+:${PYTHONPATH}}

SEQ=8192
GBS=256   # 256 x 8192 = 2M 토큰/step. MBS 는 프리셋에서 정한다.

export PYTHONPATH REPO_ROOT PYLIBS DATA_CACHE DATA_ARGS TOKENIZER_ARGS SEQ GBS SIM_DATA_LIST TOKENIZER_DIR SIM_S3_LIST SIM_NVME_DIR STAGE_DATA
