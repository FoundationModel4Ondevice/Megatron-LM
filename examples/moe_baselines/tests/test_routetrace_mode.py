"""CPU test: bench_eval.py ``routetrace`` mode end to end on a toy model (fake scorer, gloo world 1).

Checks the row grid / traced windows, the full-stream NLL check against a pg19.json, the summary json, the
npz trace and that cache_sim reads it. The real-checkpoint run is the GPU check in
research/eval/MEASUREMENT.md.

  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python -m pytest examples/moe_baselines/tests/test_routetrace_mode.py -q
"""
import json
import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bench'))
sys.path.insert(0, HERE)

bench_eval = pytest.importorskip('bench_eval')
import cache_sim as cs  # noqa: E402
from test_route_trace import (  # noqa: E402,F401
    H, DenseMLP, FakeRMSNorm, IdentityOp, Layer, MoEMLP, Toy, cpu_gating, make_router,
)

EOD, BOS = 128001, 128000
S = 32


@pytest.fixture(scope='module', autouse=True)
def gloo():
    import torch.distributed as dist

    if not dist.is_initialized():
        os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
        os.environ.setdefault('MASTER_PORT', '29655')
        dist.init_process_group('gloo', rank=0, world_size=1)
    yield


def _manifest(tmp_path, n_tokens=1000):
    rng = np.random.default_rng(0)
    docs, n = [], 0
    while n < n_tokens:
        d = np.concatenate([[BOS], rng.integers(0, 500, rng.integers(20, 120)), [EOD]])
        docs.append(d)
        n += len(d)
    stream = np.concatenate(docs)[:n_tokens].astype(np.int32)
    prefix = str(tmp_path / 'pg19')
    stream.tofile(prefix + '.bin')
    scored = int(len(stream) - 1 - np.count_nonzero(stream[:-1] == EOD))
    man = dict(eod=EOD, subsets=[dict(name='pg19', prefix=prefix, tokens=len(stream), scored_targets=scored,
                                      utf8_bytes=4 * len(stream))])
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(man))
    return str(path), stream


class FakeScorer:
    """Scorer.forward stand-in: runs the toy model (routers fire) and returns a fixed per-token NLL."""

    marker_interval = 0

    def __init__(self, model):
        self.model = model
        self.emb = torch.nn.Embedding(130000, H)

    def forward(self, tokens, labels, loss_mask):
        with torch.no_grad():
            h = self.emb(tokens).transpose(0, 1).contiguous()  # [S, 1, H]
            self.model[0](h)
        return (labels.float() % 7) / 7.0 + 0.5, None


def _args(tmp_path, manifest, **kw):
    a = types.SimpleNamespace(
        expert_model_parallel_size=1, cuda_graph_impl='none', bench_trace_manifest=manifest,
        bench_pg19_manifest=None, bench_trace_subset=None, bench_trace_windows=5, bench_trace_full_nll=1,
        bench_trace_ref=None, bench_trace_tol=1e-6, bench_trace_allow_no_ref=0, bench_les_k=3, seq_length=S, bench_tag='',
        bench_out=str(tmp_path / 'out'), load='/x/runs/toy/checkpoints', chunk_marker_interval=0)
    a.__dict__.update(kw)
    return a


def _model(TopKRouter):
    torch.manual_seed(0)
    routers = [make_router(TopKRouter) for _ in range(3)]
    toy = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    toy.config = types.SimpleNamespace(hidden_size=1280, moe_ffn_hidden_size=768, gated_linear_unit=True)
    return [toy]


def _expected_loss(stream):
    import megatron.training.paloma_eval as pe

    tot, cnt = 0.0, 0
    for row in pe.plan_rows(len(stream), S):
        b = pe.make_batch(stream, [row], S, EOD)
        nll = (b['labels'][0].double() % 7) / 7.0 + 0.5
        tot += float((nll * b['loss_mask'][0].double()).sum())
        cnt += int(b['loss_mask'][0].sum())
    return tot / cnt


def test_routetrace_mode(tmp_path, cpu_gating):
    manifest, stream = _manifest(tmp_path)
    model = _model(cpu_gating)
    os.makedirs(tmp_path / 'out')
    ref = _expected_loss(stream)
    (tmp_path / 'out' / 'pg19.json').write_text(json.dumps({'paloma/pg19/loss': ref}))
    summ = bench_eval.run_routetrace(_args(tmp_path, manifest), model, FakeScorer(model), 123)
    n_rows = -(-(len(stream) - 1) // S)
    assert summ['rows'] == n_rows and summ['scored_rows'] == n_rows
    assert summ['traced_rows'][0] == 0 and summ['traced_rows'][-1] == n_rows - 1 and len(summ['traced_rows']) == 5
    assert summ['failures'] == [] and summ['nll_check']['abs_diff'] < 1e-6
    assert summ['nll_check']['scored_targets'] == summ['nll_check']['manifest_scored_targets']
    assert summ['selection_selfcheck_min_per_layer'] == [1.0, 1.0, 1.0]
    lc = summ['les_first_layer_norm_check']
    assert lc['kind'] == 'fused' and lc['max_rel_err'] < 1e-5 and lc['tol'] == 0.02
    sc = summ['sticky_calibration']
    assert len(sc['l_cons_per_layer']) == 3 and sc['l_cons_layer_mean'] > 0
    lam = sc['lambda_for_fraction_of_ce']['0.01']
    assert lam * sc['l_cons_layer_mean'] == pytest.approx(0.01 * sc['ce'])
    with open(tmp_path / 'out' / 'routetrace_pg19.json') as f:
        assert json.load(f)['trace'].endswith('routing/pg19.npz')
    tr = cs.load_trace(str(tmp_path / 'out' / 'routing' / 'pg19.npz'))
    assert tr['sel'].shape == (5, 3, S, 2) and tr['pred'].shape == (5, 3, S, 3)
    assert tr['tokens'].shape == (5, S) and tr['nll'].dtype == np.float32
    assert tr['meta']['routed_params'] == 0  # the toy has no expert weights: cache_sim must refuse it
    # cache_sim on the trace (params from the trace meta overridden to a consistent toy)
    tr['meta'].update(num_experts=8, unit_params=cs.UNIT_768, total_params=10 ** 6 + 3 * 8 * cs.UNIT_768,
                      routed_params=3 * 8 * cs.UNIT_768)
    res = cs.simulate(tr, grid=(2, 4), les_k=(2, 3), steady_from=8)
    assert res['grid'][0]['lru']['loads']['per_token'] > 0
    les4 = res['grid'][2]['les']  # slots 4, top-k 2: K = 3 > k is OM-only, c = 1 < k is clamped to 2
    assert 'fk_K3' not in les4 and les4['om_K3']['clamped'] and les4['om_K3']['c'] == 2
    assert les4['fk_K2']['c'] == 2 and not les4['fk_K2']['clamped']
    # traced subset only, mismatching reference -> SystemExit after writing the outputs
    (tmp_path / 'out' / 'pg19.json').write_text(json.dumps({'paloma/pg19/loss': ref + 1.0}))
    with pytest.raises(SystemExit, match='checks failed'):
        bench_eval.run_routetrace(_args(tmp_path, manifest), model, FakeScorer(model), 123)
    summ2 = bench_eval.run_routetrace(_args(tmp_path, manifest, bench_trace_full_nll=0, bench_tag='sub'),
                                      model, FakeScorer(model), 123)
    assert summ2['scored_rows'] == 5 and 'ref' not in summ2['nll_check']
    assert os.path.exists(tmp_path / 'out' / 'routing' / 'sub.npz')


def test_routetrace_dense(tmp_path, cpu_gating):
    manifest, stream = _manifest(tmp_path)
    toy = Toy([Layer(DenseMLP(), IdentityOp()), Layer(DenseMLP(), IdentityOp())])
    toy.config = types.SimpleNamespace(hidden_size=1280, moe_ffn_hidden_size=None, gated_linear_unit=True)
    os.makedirs(tmp_path / 'out')
    # full-NLL run without a reference loss: a failure unless waived
    with pytest.raises(SystemExit, match='no reference loss'):
        bench_eval.run_routetrace(_args(tmp_path, manifest), [toy], FakeScorer([toy]), 1)
    summ = bench_eval.run_routetrace(_args(tmp_path, manifest, bench_trace_allow_no_ref=1), [toy],
                                     FakeScorer([toy]), 1)
    assert summ['num_moe_layers'] == 0 and summ['failures'] == []
    tr = cs.load_trace(str(tmp_path / 'out' / 'routing' / 'pg19.npz'))
    assert 'sel' not in tr and tr['nll'].shape == (5, S)
    res = cs.simulate(tr)
    assert res['dense']['loads_per_token'] == 0.0 and res['dense']['resident_params'] == summ['total_params']


def test_routetrace_les_first_layer_gate(tmp_path, cpu_gating):
    """The first MoE layer's LES predictor check fails the run when it is out of tolerance or did not run."""
    manifest, stream = _manifest(tmp_path)
    model = _model(cpu_gating)
    os.makedirs(tmp_path / 'out')
    (tmp_path / 'out' / 'pg19.json').write_text(json.dumps({'paloma/pg19/loss': _expected_loss(stream)}))
    with pytest.raises(SystemExit, match='relative error'):
        bench_eval.run_routetrace(_args(tmp_path, manifest, bench_les_norm_tol=-1.0), model, FakeScorer(model), 1)
    # a dense MLP that bypasses its fused fc1 module: the check never runs -> failure
    dense = model[0].decoder.layers[0].mlp
    dense.forward = lambda h: torch.zeros_like(h)
    with pytest.raises(SystemExit, match='fused-norm check missing'):
        bench_eval.run_routetrace(_args(tmp_path, manifest), model, FakeScorer(model), 1)
    # LES off: no check required
    summ = bench_eval.run_routetrace(_args(tmp_path, manifest, bench_les_k=0), model, FakeScorer(model), 1)
    assert summ['failures'] == [] and 'les_first_layer_norm_check' not in summ
