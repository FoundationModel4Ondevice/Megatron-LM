"""CPU 테스트: 런처의 데이터 목록 사전 점검(tools/check_data_list.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import check_data_list as cdl  # noqa: E402

REHEARSAL = '/groups/AI-LMM/users/taehwak.kwon/exp/fwe-simbatch/full/rehearsal/out3/sim.tsv'


def _make_prefix(d, name, exts=('.bin', '.idx')):
    p = d / name
    for e in exts:
        (d / (name + e)).write_bytes(b'')
    return str(p)


def test_missing_list(tmp_path):
    assert cdl.main([str(tmp_path / 'nope.tsv')]) == 1


def test_empty_list(tmp_path):
    f = tmp_path / 'sim.tsv'
    f.write_text('\n')
    assert cdl.main([str(f)]) == 1


def test_missing_prefix(tmp_path):
    ok = _make_prefix(tmp_path, 'c0')
    half = _make_prefix(tmp_path, 'c1', exts=('.bin',))  # .idx 없음
    f = tmp_path / 'sim.tsv'
    f.write_text(f'0.5\t{ok}\n0.5\t{half}\n')
    assert cdl.main([str(f)]) == 1
    assert cdl.check_data_list(str(f)) == [f'없음: {half}.idx']


def test_all_present(tmp_path):
    f = tmp_path / 'sim.tsv'
    f.write_text(''.join(f'0.5\t{_make_prefix(tmp_path, n)}\n' for n in ('c0', 'c1')))
    assert cdl.main([str(f)]) == 0


@pytest.mark.skipif(not os.path.exists(REHEARSAL), reason='리허설 목록 없음')
def test_rehearsal_list_passes():
    assert cdl.main([REHEARSAL]) == 0
