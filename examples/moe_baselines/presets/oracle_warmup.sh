# Oracle-MoE B 의 token-MoE warm-up(결정 #56, 12-25 사용자: 2,384 step = LoRY 와 같은 5%).
#   token_qb 와 모델·균형(QB)·데이터·LR 스케줄(47,684 step 기준 warmup 2000, cosine 5e-3 -> 5e-4)이 모두 같고,
#   token_qb 의 iter_0002000(S3 s3://sr-gpu-data-bucket/AI-LMM/moe-baselines/checkpoints/token_qb/iter_0002000/,
#   로컬 사본 runs/token_qb_it2000/checkpoints)에서 전체 재개(iteration·옵티마이저·스케줄·데이터 위치)해 2,384 에서 저장 후 끝낸다.
#   --load 는 PRESET_LOAD_DIR(launch.sh): 이 런 폴더(runs/oracle_warmup/checkpoints)에 트래커가 없을 때만 원본을 읽고,
#   저장은 언제나 이 런 폴더(원본은 읽기만). 원본 폴더는 ORACLE_WARMUP_SRC 로 바꿀 수 있다.
#   2,384 는 EXIT_INTERVAL(lory_warmup·sticky_qb_pilot 와 같은 방식, train-iters 는 그대로 47,684 — 데이터 인덱스 유지).
#   PARAM_KEY=token, PRESET_SPEED=full(token_qb 그대로; 속도 설정은 수식·체크포인트 호환, 결정 28).
#   다음 단계: oracle_collect(이 체크포인트로 a_t 수집) -> tools/oracle_fit.py -> tools/oracle_init.py -> oracle_b.
# shellcheck source=token_qb.sh
source "$(dirname "${BASH_SOURCE[0]}")/token_qb.sh"
EXIT_INTERVAL=2384
REQUIRE_CKPT=1
PRESET_LOAD_DIR=${ORACLE_WARMUP_SRC:-/groups/AI-LMM/users/taehwak.kwon/research/runs/token_qb_it2000/checkpoints}
