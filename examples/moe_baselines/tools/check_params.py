#!/usr/bin/env python3
"""학습 로그의 파라미터 수를 expected_params.json 과 대조한다(표준 라이브러리만 사용; 컨테이너 밖에서도 돈다).

Megatron 이 찍는 줄(upstream pretrain_gpt 경로는 megatron/training/models/dist_utils.py,
  training.py get_model 은 "gtp_weight_remat" 로 괄호 안 문구만 다르다 — 괄호 안은 따지지 않는다):
  " > number of parameters on (tensor, gtp_remat, pipeline) model parallel rank (0, 0, 0): 956484864"
rank 로컬 합(EP 샤드)이므로 expected_params.json 의 logged_per_rank 와 비교한다.

종료 코드: 0 = 일치(상대오차 ≤ tol), 1 = 불일치, 2 = 로그에서 줄을 못 찾음(시간 초과 또는 감시 프로세스 종료).

사용:
  check_params.py --preset token --log run.log                    # 이미 끝난 로그
  check_params.py --preset token --log run.log --wait 3600 --pid N  # 줄이 나올 때까지 기다림(N 이 죽으면 중단)
  check_params.py --preset token --line "<로그 줄>"
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXPECTED = os.path.join(HERE, '..', 'expected_params.json')
PARAM_RE = re.compile(r'number of parameters on \([^)]*\) model parallel rank \([^)]*\):\s*([\d,]+)')
DEFAULT_TOL = 1e-3  # 0.1%


def parse_param_count(text):
    """텍스트에서 첫 파라미터 줄의 값을 int 로. 없으면 None."""
    m = PARAM_RE.search(text)
    return int(m.group(1).replace(',', '')) if m else None


def load_expected(preset, path=DEFAULT_EXPECTED):
    with open(path) as f:
        table = json.load(f)
    if preset not in table:
        raise KeyError(f'preset {preset!r} 가 {path} 에 없다 (있는 것: {sorted(table)})')
    return int(table[preset]['logged_per_rank'])


def check_count(actual, expected, tol=DEFAULT_TOL):
    """(ok, 메시지)."""
    rel = abs(actual - expected) / expected
    ok = rel <= tol
    msg = (f"[param-check] {'PASS' if ok else 'FAIL'}: logged {actual:,} vs expected {expected:,} "
           f"(rel diff {rel:.4%}, tol {tol:.2%})")
    return ok, msg


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_for_count(log_path, wait, pid=None, poll=5.0):
    deadline = time.time() + wait
    while True:
        if os.path.exists(log_path):
            with open(log_path, errors='replace') as f:
                n = parse_param_count(f.read())
            if n is not None:
                return n
        if time.time() >= deadline or (pid is not None and not _pid_alive(pid)):
            return None
        time.sleep(poll)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--log')
    src.add_argument('--line')
    ap.add_argument('--expected', default=DEFAULT_EXPECTED)
    ap.add_argument('--tol', type=float, default=DEFAULT_TOL)
    ap.add_argument('--wait', type=float, default=0, help='로그에 줄이 나올 때까지 기다리는 최대 초')
    ap.add_argument('--pid', type=int, help='이 프로세스가 끝나면 기다리기를 멈춘다')
    args = ap.parse_args(argv)

    expected = load_expected(args.preset, args.expected)
    if args.line is not None:
        actual = parse_param_count(args.line)
    else:
        actual = wait_for_count(args.log, args.wait, args.pid)
    if actual is None:
        print(f'[param-check] NOT FOUND: "number of parameters" 줄이 없다 (preset {args.preset})', flush=True)
        return 2
    ok, msg = check_count(actual, expected, args.tol)
    print(msg + f' preset={args.preset}', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
