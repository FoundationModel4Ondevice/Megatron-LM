#!/bin/bash
# tools/stage_sim.sh 시험(가짜 aws = tests/fake_aws.py, S3 = 로컬 폴더). FUSE 경로는 만들지 않는다(읽으면 안 됨).
#   bash examples/moe_baselines/tests/test_stage_sim.sh   -> 모두 ok 면 rc 0
set -u
D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
T=$(cd "$(dirname "$0")" && pwd)
S=$T/../tools/stage_sim.sh
fail=0; ok() { echo "ok   $1"; }; no() { echo "FAIL $1"; fail=1; }

# 가짜 aws: PATH 앞에 두고, 받은 AWS_CONFIG_FILE 을 남긴다.
mkdir -p "$D/bin" "$D/s3"
cat > "$D/bin/aws" <<EOF
#!/bin/bash
echo "\${AWS_CONFIG_FILE:-<unset>}" >> "$D/s3/cfg.log"
exec python3 "$T/fake_aws.py" "\$@"
EOF
chmod +x "$D/bin/aws"
export PATH="$D/bin:$PATH" FAKE_S3_ROOT=$D/s3 S3_BUCKET=bkt S3_FUSE_ROOT=$D/fuse STAGE_AWS_CONFIG=$D/fast.cfg STAGE_RESERVE_GB=0
touch "$D/fast.cfg"
R=$D/s3/bkt/AI/sim350          # 원본 = s3://bkt/AI/sim350/
mkdir -p "$R/sim/c0000" "$R/sim/c0001" "$R/rand/c0000"
for c in c0000 c0001; do head -c 1000 /dev/urandom > "$R/sim/$c/data.bin"; head -c 40 /dev/urandom > "$R/sim/$c/data.idx"; done
echo x > "$R/rand/c0000/data.bin"   # 목록에 없는 객체는 받지 않는다
# FUSE 형식 경로(/s3/<key> 에 해당) 목록. 가중치 글자는 그대로 옮겨야 한다(1e-3 포함). 순서는 c0001 이 먼저.
printf '0.75\t%s\n1e-3\t%s\n' "$D/fuse/AI/sim350/sim/c0001/data" "$D/fuse/AI/sim350/sim/c0000/data" > "$R/sim.s3.tsv"
LIST=$D/fuse/AI/sim350/sim.s3.tsv
gets() { grep -c "^s3 cp .*s3://bkt/AI/sim350/sim/" "$D/s3/calls.log" 2>/dev/null || true; }
run() { bash "$S" "$@" > "$D/log" 2>&1; }

# 1. 복사·목록 변환
run "$LIST" "$D/dst" && ok "rc 0" || { no "rc 0"; cat "$D/log"; }
cmp -s "$R/sim/c0001/data.bin" "$D/dst/sim/c0001/data.bin" && cmp -s "$R/sim/c0000/data.idx" "$D/dst/sim/c0000/data.idx" \
  && ok "복사 내용" || no "복사 내용"
[ "$(cat "$D/dst/sim.tsv" 2>/dev/null)" = "$(printf '0.75\t%s\n1e-3\t%s' "$D/dst/sim/c0001/data" "$D/dst/sim/c0000/data")" ] \
  && ok "목록: 가중치 글자·순서 그대로, 경로만 NVMe" || no "목록 변환"
python3 "$T/../tools/check_data_list.py" "$D/dst/sim.tsv" > /dev/null 2>&1 && ok "check_data_list 통과" || no "check_data_list 통과"
[ "$(gets)" = 4 ] && ok "목록의 4개 파일만 받음" || no "목록의 4개 파일만 받음 ($(gets))"
[ ! -e "$D/dst/rand" ] && [ -z "$(find "$D/dst" -name '*.partial*' 2>/dev/null)" ] && ok "부산물 없음" || no "부산물 없음"
[ -s "$D/s3/cfg.log" ] && ! grep -qv "^$D/fast.cfg\$" "$D/s3/cfg.log" && ok "AWS_CONFIG_FILE=STAGE_AWS_CONFIG" || no "AWS_CONFIG_FILE=STAGE_AWS_CONFIG"
grep -q "STAGE_OK" "$D/log" && ok "STAGE_OK 출력" || no "STAGE_OK 출력"

# 2. 다시 돌리면 받지 않음(크기 같으면 건너뜀)
touch -d '2000-01-01' "$D/dst/sim/c0000/data.bin" 2>/dev/null; n0=$(gets)
run "$LIST" "$D/dst" && [ "$(gets)" = "$n0" ] && [ "$(stat -c %Y "$D/dst/sim/c0000/data.bin" 2>/dev/null)" = "$(date -d 2000-01-01 +%s)" ] \
  && ok "재실행: 다운로드 0회" || no "재실행: 다운로드 0회"

# 3. 크기가 다른 사본은 다시 받고, 남은 임시 파일(.partial*)은 지운다
mkdir -p "$D/dst/sim/c0000" "$D/dst/sim/c0001"
head -c 10 /dev/zero > "$D/dst/sim/c0001/data.bin"
head -c 500 /dev/zero > "$D/dst/sim/c0000/data.bin.partial.Xy12z9"; head -c 5 /dev/zero > "$D/dst/sim/c0000/data.idx.partial"
run "$LIST" "$D/dst" && cmp -s "$R/sim/c0001/data.bin" "$D/dst/sim/c0001/data.bin" && ok "크기 다르면 다시 받음" || no "크기 다르면 다시 받음"
[ -z "$(find "$D/dst" -name '*.partial*')" ] && ok "남은 .partial 정리" || no "남은 .partial 정리"

# 4. s3:// 목록도 받는다
run "s3://bkt/AI/sim350/sim.s3.tsv" "$D/dst_uri" && [ "$(cat "$D/dst_uri/sim.tsv")" = "$(printf '0.75\t%s\n1e-3\t%s' "$D/dst_uri/sim/c0001/data" "$D/dst_uri/sim/c0000/data")" ] \
  && ok "s3:// 목록" || no "s3:// 목록"

# 5. 원본 폴더 밖 prefix·FUSE 밖 목록은 거부
printf '1\t/elsewhere/data\n' > "$R/bad.tsv"
run "$D/fuse/AI/sim350/bad.tsv" "$D/dst2" && no "원본 밖 prefix 거부" || ok "원본 밖 prefix 거부"
run "/tmp/not-fuse/sim.tsv" "$D/dst2" && no "S3 로 바꿀 수 없는 목록 경로 거부" || ok "S3 로 바꿀 수 없는 목록 경로 거부"

# 6. --check: 복사 없이 목록·객체만 점검
run --check "$LIST" && grep -q "4 files" "$D/log" && ok "--check 정상" || { no "--check 정상"; cat "$D/log"; }

# 7. 원본 객체가 없으면 복사 전에 실패, 목록 안 씀
mv "$R/sim/c0000/data.idx" "$D/idx.bak"; n0=$(gets)
run --check "$LIST" && no "--check: 객체 없음 실패" || ok "--check: 객체 없음 실패"
run "$LIST" "$D/dst3" && no "객체 없으면 실패" || ok "객체 없으면 실패"
[ ! -f "$D/dst3/sim.tsv" ] && [ "$(gets)" = "$n0" ] && ok "복사 시작 전 실패·목록 안 씀" || no "복사 시작 전 실패·목록 안 씀"
mv "$D/idx.bak" "$R/sim/c0000/data.idx"

# 8. 받은 크기가 틀리면(재시도해도) 실패하고, 예전 목록도 지운다
FAKE_AWS_MODE=short_get run "$LIST" "$D/dst4" && no "짧은 다운로드면 실패" || ok "짧은 다운로드면 실패"
[ ! -f "$D/dst4/sim.tsv" ] && ok "짧은 다운로드: 목록 안 씀" || no "짧은 다운로드: 목록 안 씀"
head -c 10 /dev/zero > "$D/dst/sim/c0001/data.bin"
FAKE_AWS_MODE=short_get run "$LIST" "$D/dst" && no "기존 폴더 재복사 실패" || ok "기존 폴더 재복사 실패"
[ ! -f "$D/dst/sim.tsv" ] && ok "실패 시 예전 목록 삭제" || no "실패 시 예전 목록 삭제"

# 9. 다운로드 실패: 한 번 실패는 재시도로 복구, 계속 실패면 rc!=0·목록 없음·임시 파일 없음
FAKE_AWS_MODE=fail_get_once run "$LIST" "$D/dst5" && cmp -s "$R/sim/c0001/data.bin" "$D/dst5/sim/c0001/data.bin" \
  && ok "한 번 실패는 재시도로 복구" || { no "한 번 실패는 재시도로 복구"; cat "$D/log"; }
FAKE_AWS_MODE=fail_get STAGE_RETRIES=2 run "$LIST" "$D/dst6" && no "계속 실패하면 rc!=0" || ok "계속 실패하면 rc!=0"
[ ! -f "$D/dst6/sim.tsv" ] && [ -z "$(find "$D/dst6" -name '*.partial*' 2>/dev/null)" ] && ok "계속 실패: 목록·임시 파일 없음" || no "계속 실패: 목록·임시 파일 없음"

# 10. NVMe 여유 공간이 모자라면 복사 전에 실패
n0=$(gets)
STAGE_RESERVE_GB=100000000 run "$LIST" "$D/dst7" && no "공간 부족이면 실패" || ok "공간 부족이면 실패"
[ "$(gets)" = "$n0" ] && grep -q "공간 부족" "$D/log" && ok "공간 부족: 다운로드 0회" || no "공간 부족: 다운로드 0회"

# 11. 같은 노드의 두 잡이 동시에 돌면 flock 으로 차례로: 두 번째는 받지 않는다
n0=$(gets)
FAKE_AWS_MODE=slow_get bash "$S" "$LIST" "$D/dst8" > "$D/logA" 2>&1 & pa=$!
sleep 0.2
FAKE_AWS_MODE=slow_get bash "$S" "$LIST" "$D/dst8" > "$D/logB" 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
[ $ra = 0 ] && [ $rb = 0 ] && [ $(( $(gets) - n0 )) = 4 ] && grep -q "기다림" "$D/logB" && ok "동시 실행: flock 으로 한 번만 받음" \
  || no "동시 실행: flock ($ra $rb $(( $(gets) - n0 )))"

# 12. 전체 시간 한도(M2): 다운로드가 멈추면 STAGE_TIMEOUT 뒤 aws 까지 죽이고 rc!=0, 예전 목록도 남지 않음
cp -r "$D/dst" "$D/dst9"; run "$LIST" "$D/dst9" > /dev/null; head -c 10 /dev/zero > "$D/dst9/sim/c0001/data.bin"
[ -f "$D/dst9/sim.tsv" ] || no "시간 한도 준비: 예전 목록"
s0=$(date +%s)
FAKE_AWS_MODE=hang_get STAGE_TIMEOUT=3 run "$LIST" "$D/dst9"; rc=$?; el=$(( $(date +%s) - s0 ))
[ $rc = 124 ] && [ $el -lt 15 ] && grep -q "STAGE_TIMEOUT 3s 초과" "$D/log" && ok "STAGE_TIMEOUT: rc 124, ${el}s, [ERROR] 줄" \
  || { no "STAGE_TIMEOUT (rc $rc, ${el}s)"; cat "$D/log"; }
[ ! -f "$D/dst9/sim.tsv" ] && ok "STAGE_TIMEOUT: 목록 없음" || { no "STAGE_TIMEOUT: 목록 없음"; cat "$D/log"; ls -la "$D/dst9" "$D/dst9/sim/c0001"; }
sleep 1; pgrep -f "$T/fake_aws.py" > /dev/null && no "STAGE_TIMEOUT: aws 프로세스 남음" || ok "STAGE_TIMEOUT: aws 프로세스 안 남음"

# 13. 잠금 대기 한도(M2): 다른 잡이 잠금을 쥐고 있으면 STAGE_LOCK_TIMEOUT 뒤 rc!=0, 받지 않음
mkdir -p "$D/dst10"; flock "$D/dst10/.lock" sleep 6 & pl=$!; sleep 0.3; n0=$(gets)
STAGE_LOCK_TIMEOUT=1 run "$LIST" "$D/dst10"; rc=$?
[ $rc != 0 ] && grep -q "STAGE_LOCK_TIMEOUT 1s 초과" "$D/log" && [ "$(gets)" = "$n0" ] && [ ! -f "$D/dst10/sim.tsv" ] \
  && ok "STAGE_LOCK_TIMEOUT: rc!=0, 다운로드 0회, 목록 없음" || { no "STAGE_LOCK_TIMEOUT (rc $rc)"; cat "$D/log"; }
kill $pl 2>/dev/null; wait $pl 2>/dev/null

exit $fail
