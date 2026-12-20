"""CPU 테스트: Paloma 평가 행 계획(megatron/training/paloma_eval.py) — 모든 target 을 정확히 한 번, 패딩 토큰 없음.

컨테이너 안에서: tools/ctest.sh python -m pytest examples/moe_baselines/tests/test_paloma_eval.py -q
"""
import json
import os

import numpy as np
import pytest
import torch

from megatron.training import paloma_eval as pe

EOD, BOS = 128001, 128000
MANIFEST = '/groups/AI-LMM/users/taehwak.kwon/data/paloma/llama32/manifest.json'


def _stream(rng, n_docs, max_len):
    docs = [np.concatenate([[BOS], rng.integers(0, 1000, rng.integers(0, max_len)), [EOD]]) for _ in range(n_docs)]
    return np.concatenate(docs).astype(np.int32)


def _coverage(stream, s, dp, mbs):
    """Target index -> times scored, over all ranks' micro-batches; also checks rank lockstep."""
    rows = pe.plan_rows(len(stream), s)
    hits = np.zeros(len(stream), np.int64)
    counts = set()
    for r in range(dp):
        micros = pe.rank_rows(rows, r, dp, mbs)
        counts.add(len(micros))
        for m in micros:
            b = pe.make_batch(stream, m, s, EOD)
            assert b['tokens'].shape == (mbs, s) and b['labels'].shape == (mbs, s)
            for k, (a, _) in enumerate(m):
                # inputs/labels are the stream itself (no pad token anywhere)
                assert torch.equal(b['tokens'][k], torch.from_numpy(stream[a:a + s].astype(np.int64)))
                assert torch.equal(b['labels'][k], torch.from_numpy(stream[a + 1:a + s + 1].astype(np.int64)))
                idx = np.nonzero(b['loss_mask'][k].numpy())[0]
                hits[a + 1 + idx] += 1
            assert torch.equal(b['position_ids'][0], torch.arange(s))
    assert len(counts) == 1, f'ranks run different numbers of micro-batches: {counts}'
    return hits


@pytest.mark.parametrize('s', [16, 64])
@pytest.mark.parametrize('dp,mbs', [(8, 2), (16, 2), (8, 4), (1, 1), (16, 1)])
def test_every_target_once(s, dp, mbs):
    rng = np.random.default_rng(s * 100 + dp * 10 + mbs)
    for n_docs, max_len in [(1, 3 * s), (7, s // 2), (40, 2 * s), (3, 10 * s)]:
        stream = _stream(rng, n_docs, max_len)
        if len(stream) < s + 1:
            continue
        hits = _coverage(stream, s, dp, mbs)
        expected = np.ones(len(stream), np.int64)
        expected[0] = 0                                  # first token is no target
        expected[1:][stream[:-1] == EOD] = 0             # --eod-mask-loss: target after input EOD
        assert np.array_equal(hits, expected)
        assert hits.sum() == pe.expected_scored_targets(stream, EOD)


def test_exact_multiple_has_no_overlap():
    s = 8
    rows = pe.plan_rows(3 * s + 1, s)
    assert rows == [(0, 0), (8, 0), (16, 0)]


def test_last_row_right_aligned():
    s = 8
    rows = pe.plan_rows(3 * s + 4, s)          # targets 1..27: rows 0..2 cover 1..24, last 25..27
    assert rows[-1] == (3 * s + 4 - s - 1, 3 * s - (3 * s + 4 - s - 1))
    assert rows[-1] == (19, 5)


def test_short_stream_rejected():
    with pytest.raises(ValueError):
        pe.plan_rows(8, 8)


def test_loss_counts_and_sums_masked_only():
    mask = torch.tensor([[1., 0., 1.], [0., 0., 1.]])
    out = torch.tensor([[1., 100., 2.], [100., 100., 3.]])
    loss, n, rep = pe._paloma_loss(mask, out)
    assert int(n) == 3 and float(loss) == 6.0
    assert rep['paloma'].dtype == torch.float64 and rep['paloma'].tolist() == [6.0, 3.0]


@pytest.mark.skipif(not os.path.isfile(MANIFEST), reason='manifest not built')
def test_real_manifest_coverage():
    """Built subsets: counts in the manifest match the streams, and the plan covers them (DP 16 x 2)."""
    man = json.load(open(MANIFEST))
    assert len(man['subsets']) == 16
    entries = pe.load_manifest(MANIFEST, 'ptb,wikitext_103')
    for e in entries:
        hits = _coverage(e['stream'], 8192, 16, 2)
        assert hits.sum() == e['scored_targets']
        assert hits.max() == 1


@pytest.mark.parametrize('it,interval,train_iters,exit_interval,due', [
    (500, 500, 47684, None, True),          # interval point
    (501, 500, 47684, None, False),
    (47684, 500, 47684, None, True),        # final iteration, not an interval point
    (47500, 500, 47684, None, True),
    (2384, 500, 47684, 2384, True),         # lory_warmup exit-interval
    (2000, 500, 47684, 2384, True),         # interval point (once)
    (2383, 500, 47684, 2384, False),
    (25, 10, 47684, 25, True),              # smoke --exit-interval 25
    (20, 10, 47684, 25, True),
    (21, 10, 47684, 25, False),
    (47684, 0, 47684, None, False),         # off
    (25, 0, 47684, 25, False),
])
def test_paloma_due(it, interval, train_iters, exit_interval, due):
    assert pe.paloma_due(it, interval, train_iters, exit_interval) is due


@pytest.mark.parametrize('argv,msg', [
    (['--paloma-interval', '-5', '--paloma-manifest', MANIFEST], 'must be positive'),
    (['--paloma-manifest', MANIFEST], 'needs --paloma-interval'),
    (['--paloma-interval', '10', '--paloma-manifest', MANIFEST, '--paloma-micro-batch-size', '0'],
     'paloma-micro-batch-size must be positive'),
    (['--paloma-interval', '10', '--paloma-manifest', '/nonexistent/manifest.json'], 'needs --paloma-manifest'),
])
def test_paloma_arg_validation(argv, msg):
    """_validate_paloma_args (called from validate_args) rejects bad Paloma settings."""
    import argparse

    from megatron.training import arguments

    p = argparse.ArgumentParser()
    arguments._add_validation_args(p)
    args = p.parse_known_args(argv)[0]
    args.pipeline_model_parallel_size = args.context_parallel_size = 1
    args.sequence_packing_scheduler = None
    with pytest.raises(AssertionError, match=msg):
        arguments._validate_paloma_args(args)


def test_paloma_arg_validation_accepts_good():
    import argparse

    from megatron.training import arguments

    p = argparse.ArgumentParser()
    arguments._add_validation_args(p)
    for argv in ([], ['--paloma-interval', '500', '--paloma-manifest', MANIFEST, '--paloma-micro-batch-size', '2']):
        args = p.parse_known_args(argv)[0]
        args.pipeline_model_parallel_size = args.context_parallel_size = 1
        args.sequence_packing_scheduler = None
        arguments._validate_paloma_args(args)
