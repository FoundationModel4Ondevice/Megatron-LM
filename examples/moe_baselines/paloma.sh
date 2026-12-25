#!/bin/bash
# Paloma 검증 인자(task F2) — launch.sh 가 source 한다. 모든 프리셋(본 런·smoke)에 기본으로 켜진다.
#   평가: megatron/training/paloma_eval.py(16개 subset 전체 토큰을 정확히 한 번, subset 별 loss·bpb + macro 평균 → 로그·TensorBoard
#   paloma/*). 데이터: tools/build_paloma.py 가 만든 subset 별 indexed dataset + manifest.json.
#   환경변수 손잡이:
#     PALOMA_VAL(기본 1; 0 이면 끔), PALOMA_INTERVAL(기본 500 step), PALOMA_AT_START(기본 1: 새로 시작하는 런은 iteration 0 에서도 평가),
#     PALOMA_MANIFEST(기본 아래), PALOMA_SUBSETS(쉼표 목록; 시험용 — 비우면 16개 전부), PALOMA_MICRO_BATCH(비우면 학습 micro batch).
PALOMA_VAL=${PALOMA_VAL:-1}
PALOMA_MANIFEST=${PALOMA_MANIFEST:-/groups/AI-LMM/users/taehwak.kwon/data/paloma/llama32/manifest.json}
PALOMA_INTERVAL=${PALOMA_INTERVAL:-500}
PALOMA_AT_START=${PALOMA_AT_START:-1}
PALOMA_ARGS=()
case "$PALOMA_VAL" in
  0) ;;
  1)
    PALOMA_ARGS=(--paloma-manifest "$PALOMA_MANIFEST" --paloma-interval "$PALOMA_INTERVAL")
    [ "$PALOMA_AT_START" = 1 ] || PALOMA_ARGS+=(--no-paloma-at-start)
    [ -z "${PALOMA_SUBSETS:-}" ] || PALOMA_ARGS+=(--paloma-subsets "$PALOMA_SUBSETS")
    [ -z "${PALOMA_MICRO_BATCH:-}" ] || PALOMA_ARGS+=(--paloma-micro-batch-size "$PALOMA_MICRO_BATCH")
    # LES probe(megatron/training/les_probe.py): Paloma 평가 중에 expert 로딩 통계를 잰다(les/*).
    #   LES_PROBE=1 이면 켬(기본 0). PALOMA_ONLY=1 이면 불러온 체크포인트를 한 번 평가하고 학습·저장 없이 끝낸다.
    [ "${LES_PROBE:-0}" != 1 ] || PALOMA_ARGS+=(--les-probe)
    [ "${PALOMA_ONLY:-0}" != 1 ] || PALOMA_ARGS+=(--paloma-only)
    ;;
  *) echo "[ERROR] PALOMA_VAL=$PALOMA_VAL 지원 안 함(0|1)" >&2; exit 1 ;;
esac
