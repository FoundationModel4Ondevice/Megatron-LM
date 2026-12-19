"""CPU 단위 테스트: 파라미터 검사(check_params)와 추정값(estimate_params)."""
import json
import os
import sys

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools')
sys.path.insert(0, TOOLS)

import check_params as cp  # noqa: E402
import estimate_params as ep  # noqa: E402

LINE = (' > number of parameters on (tensor, gtp_weight_remat, pipeline) '
        'model parallel rank (0, 0, 0): {}')


def test_reference_values():
    exp = ep.build_expected()
    assert exp['dense']['total'] == 683_281_664
    assert exp['token']['total'] == 4_754_951_424
    assert exp['token']['active'] == 685_165_824
    assert exp['dense']['logged_per_rank'] == 683_281_664
    # EP 8 rank 로컬: non_expert + routed/8
    assert exp['token']['logged_per_rank'] == 956_484_864
    # chunk 라우팅(Hidden-Avg, Next MoE)은 라우터 파라미터를 더하지 않는다
    assert exp['hidden_avg'] == exp['token'] and exp['next_moe'] == exp['token']


def test_json_matches_estimator():
    with open(cp.DEFAULT_EXPECTED) as f:
        assert json.load(f) == ep.build_expected()


@pytest.mark.parametrize('text,val', [
    (LINE.format(956484864), 956484864),
    ('[rank0]: ' + LINE.format('956,484,864'), 956484864),
    ('noise\nmore\n' + LINE.format(683281664) + '\n' + LINE.format(1), 683281664),  # 첫 줄
    # 실제 smoke 로그 줄(megatron/training/models/dist_utils.py 의 문구)
    (' > number of parameters on (tensor, gtp_remat, pipeline) model parallel rank (0, 0, 0): 683281664', 683281664),
    ('no param line here', None),
])
def test_parse(text, val):
    assert cp.parse_param_count(text) == val


@pytest.mark.parametrize('preset,actual,rc', [
    ('dense', 683281664, 0),
    ('token', 956484864, 0),
    ('token', 956484864 + 900_000, 0),      # 0.094% → 통과
    ('token', 956484864 + 1_000_000, 1),    # 0.105% → 실패
    ('token', 4754951424, 1),                # EP 샤드가 아닌 전체 수 → 실패
    ('dense', 956484864, 1),                 # 프리셋 혼동 → 실패
])
def test_cli_line(preset, actual, rc):
    assert cp.main(['--preset', preset, '--line', LINE.format(actual)]) == rc


def test_cli_log_file(tmp_path):
    log = tmp_path / 'run.log'
    log.write_text('building model\n' + LINE.format(683281664) + '\niteration 1\n')
    assert cp.main(['--preset', 'dense', '--log', str(log)]) == 0
    assert cp.main(['--preset', 'token', '--log', str(log)]) == 1


def test_cli_not_found(tmp_path):
    log = tmp_path / 'run.log'
    log.write_text('crashed before model build\n')
    assert cp.main(['--preset', 'dense', '--log', str(log), '--wait', '0']) == 2


def test_wait_stops_when_pid_dead(tmp_path):
    # 존재하지 않는 pid → 바로 멈추고 NOT FOUND
    log = tmp_path / 'run.log'
    log.write_text('')
    assert cp.main(['--preset', 'dense', '--log', str(log), '--wait', '600', '--pid', '999999999']) == 2


def test_unknown_preset():
    with pytest.raises(KeyError):
        cp.main(['--preset', 'nope', '--line', LINE.format(1)])
