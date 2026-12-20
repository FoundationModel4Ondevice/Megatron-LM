# Lory(Run 4, arXiv 2405.03133) 2단계: 16 x 3072 SwiGLU expert 를 segment(256 토큰)마다 softmax 가중치로 merge(§3.1, Alg. 1),
#   segment k 는 segment k-1 의 평균 hidden 으로 라우팅(segment 0 은 자기 평균 + stop-grad) + shared 1024. 1:23 배치.
#   라우터 Linear(1280 -> 16), FP32. load-balancing·z-loss 없음. EP 1(expert 는 DP 로 복제), 패킹 없음.
#   단독으로 처음부터 돌리지 않는다: lory_warmup.sh(2,384 step) -> tools/lory_upcycle.py(expert 1 -> 16 복제) 로 만든
#   체크포인트에서 이어간다(REQUIRE_CKPT=1: 체크포인트가 없으면 launch.sh 가 거부). 전체 파이프라인: runs/lory.sbatch.
#   기대 파라미터: total 4,753,538,304 / active 683,752,704 / 로그(rank, EP 1) = total (expected_params.json "lory").
# shellcheck source=lory_warmup.sh
# micro 1: 4.75B 파라미터가 rank 마다 통째로 있다(bf16 param + fp32 grad ~28GB, 1노드 smoke 에서 학습 전 47GB).
#   micro 2 는 1노드 smoke(E2, 12-20)에서 첫 step grad-norm all-reduce 에서 OOM.
_LORY_MB=${MICRO_BATCH:-1}
_LORY_EXPERTS=16
source "$(dirname "${BASH_SOURCE[0]}")/lory_warmup.sh"
PARAM_KEY=lory
EXIT_INTERVAL=""
REQUIRE_CKPT=1
MICRO_BATCH=$_LORY_MB
