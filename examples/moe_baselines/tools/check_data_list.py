#!/usr/bin/env python3
"""학습 전 데이터 목록 사전 점검(표준 라이브러리만; 컨테이너 밖에서도 돈다).

--data-args-path 파일(sim.tsv)은 공백으로 나눠 "가중치 경로 가중치 경로 ..." 로 읽힌다.
목록 파일이 없거나, 비었거나, 어떤 경로 prefix 에 .bin/.idx 가 없으면 non-zero 로 끝낸다.
종료 코드: 0 = 정상, 1 = 문제 있음.
"""
import os
import sys


def check_data_list(path):
    """문제 목록(빈 리스트면 정상)."""
    if not os.path.isfile(path):
        return [f'데이터 목록 파일 없음: {path}']
    with open(path) as f:
        toks = f.read().split()
    if not toks:
        return [f'데이터 목록이 비었다: {path}']
    if len(toks) % 2:
        return [f'토큰 수 {len(toks)} 가 홀수 — "가중치 경로" 쌍이 아니다: {path}']
    errs = []
    for w, prefix in zip(toks[0::2], toks[1::2]):
        try:
            float(w)
        except ValueError:
            errs.append(f'가중치가 숫자가 아님: {w!r} (prefix {prefix})')
            continue
        for ext in ('.bin', '.idx'):
            if not os.path.isfile(prefix + ext):
                errs.append(f'없음: {prefix}{ext}')
    return errs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print('usage: check_data_list.py <sim.tsv>', file=sys.stderr)
        return 2
    errs = check_data_list(argv[0])
    for e in errs[:20]:
        print(f'[ERROR] data-check: {e}', file=sys.stderr)
    if len(errs) > 20:
        print(f'[ERROR] data-check: ... 외 {len(errs) - 20}건', file=sys.stderr)
    if errs:
        return 1
    print(f'[data-check] OK: {argv[0]} ({len(open(argv[0]).read().split()) // 2} prefix)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
