#!/bin/bash
# MoE baseline 8런 공통 설정 — 런처/프리셋이 source 한다.
# 데이터: fwe-simbatch sim. 리허설 때는 SIM_DATA_LIST 로 리허설 목록을 지정한다.
SIM_DATA_LIST=${SIM_DATA_LIST:-/groups/AI-LMM/users/taehwak.kwon/exp/fwe-simbatch/full/out/sim.tsv}
# 토크나이저는 로컬 사본(Llama-3.2-1B, vocab 128,256)을 쓴다.
TOKENIZER_DIR=${TOKENIZER_DIR:-/groups/AI-LMM/users/taehwak.kwon/data/tokenizers/Llama-3.2-1B}

# --data-args-path: 파일 내용을 공백 기준으로 분리해 "가중치 경로 가중치 경로 ..." 로 읽는다(sim.tsv 형식과 일치).
# --split 100,0,0: sim 은 .bin 하나가 문서 수 개(번들)뿐이라 문서 단위 분할이 불가능(1% = 0문서 → 인덱스 빌드 무한루프).
#   그래서 전부 학습에 쓰고, 학습 프리셋은 --eval-iters 0 으로 검증을 끈다.
DATA_ARGS="--data-args-path ${SIM_DATA_LIST} --split 100,0,0"
TOKENIZER_ARGS="--tokenizer-type HuggingFaceTokenizer --tokenizer-model ${TOKENIZER_DIR}"

SEQ=8192
GBS=256   # 256 x 8192 = 2M 토큰/step. MBS 는 프리셋에서 정한다.

export DATA_ARGS TOKENIZER_ARGS SEQ GBS SIM_DATA_LIST TOKENIZER_DIR
