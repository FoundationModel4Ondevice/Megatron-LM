"""tools/oracle_fit.py and tools/oracle_init.py (Oracle-MoE variant B). CPU only.

  pytest examples/moe_baselines/tests/test_oracle_tools.py -q      (needs torch; megatron only for the router test)
"""
import importlib.util
import io
import os
from itertools import combinations

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, '..', 'tools', f'{name}.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


of = _load('oracle_fit')
oi = _load('oracle_init')


def ari(a, b):
    """Adjusted Rand index of two labelings (plain implementation)."""
    a, b = a.tolist(), b.tolist()
    n = len(a)
    from collections import Counter

    comb2 = lambda x: x * (x - 1) / 2  # noqa: E731
    cont = Counter(zip(a, b))
    sum_ij = sum(comb2(v) for v in cont.values())
    sum_a = sum(comb2(v) for v in Counter(a).values())
    sum_b = sum(comb2(v) for v in Counter(b).values())
    exp = sum_a * sum_b / comb2(n)
    mx = (sum_a + sum_b) / 2
    return (sum_ij - exp) / (mx - exp)


def _planted(n=8192, D=256, r=64, k=64, seed=0, noise=0.08):
    """Rows whose centred r-dim projection clusters (by direction) around k planted unit centres."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(D, r, generator=g))[0]          # [D, r]
    cent = torch.nn.functional.normalize(torch.randn(k, r, generator=g), dim=-1)
    labels = torch.randint(k, (n,), generator=g)
    radius = 3 + torch.rand(n, 1, generator=g)                          # direction matters, not norm
    z = cent[labels] + noise * torch.randn(n, r, generator=g)
    x = (radius * torch.nn.functional.normalize(z, dim=-1)) @ basis.t()
    x = x + 0.02 * torch.randn(n, D, generator=g) + 5.0                 # small off-subspace noise, offset mean
    return x, labels, cent, basis


def test_fit_recovers_planted_clusters():
    x, labels, _, basis = _planted()
    space, stats = of.fit_layer(x, rank=64, k=64, n_init=3, max_iter=100, seed=1)
    z = of.project(x, space['mean'], space['proj'])
    got = (z @ space['centroids'].t()).argmax(1)
    assert ari(got, labels) > 0.95
    assert stats['explained_var'] > 0.9
    # the fitted subspace is the planted one
    s = torch.linalg.svdvals(basis.t().double() @ space['proj'].double())
    assert s.min() > 0.99
    assert torch.allclose(space['centroids'].norm(dim=-1), torch.ones(64), atol=1e-5)
    assert sum(stats['cluster_sizes']) == x.shape[0]


def test_fit_is_deterministic():
    x, *_ = _planted(n=2048, D=64, r=8, k=8, seed=3)
    a, sa = of.fit_layer(x, rank=8, k=8, seed=5)
    b, sb = of.fit_layer(x, rank=8, k=8, seed=5)
    for key in a:
        assert torch.equal(a[key], b[key])
    assert sa == sb


def test_fit_handles_zero_rows():
    """XSA makes a_0 = 0 at every sequence start: zero rows must not break normalization."""
    x, *_ = _planted(n=2048, D=64, r=8, k=8, seed=4)
    x[:100] = 0
    space, stats = of.fit_layer(x, rank=8, k=8, seed=1)
    for v in space.values():
        assert torch.isfinite(v).all()
    z = of.project(x, space['mean'], space['proj'])
    assert torch.isfinite(z).all() and z[:100].norm(dim=-1).min() > 0.99  # mean is subtracted first


def test_kmeans_reseeds_empty_clusters():
    g = torch.Generator().manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(3, 4, generator=g), dim=-1).repeat_interleave(20, 0)
    c, labels, info = of.spherical_kmeans(z, 3, n_init=1, seed=0)
    assert torch.bincount(labels, minlength=3).min() > 0
    with pytest.raises(ValueError):
        of.spherical_kmeans(z[:2], 3)


def test_fit_files_roundtrip(tmp_path):
    prefix = str(tmp_path / 'col' / 'at')
    os.makedirs(tmp_path / 'col')
    x, *_ = _planted(n=1024, D=32, r=4, k=4, seed=2)
    for rank in range(2):
        torch.save({'layers': {1: x[rank * 512:(rank + 1) * 512].bfloat16(),
                               2: x[rank * 512:(rank + 1) * 512].bfloat16()}}, f'{prefix}.rank{rank:05d}.pt')
    out = str(tmp_path / 'space' / 'oracle_space.pt')
    obj = of.fit(prefix, out, rank=4, k=4, n_init=1)
    assert os.path.exists(out) and os.path.exists(out + '.stats.json')
    assert set(obj['layers']) == {1, 2} and obj['stats'][1]['rows'] == 1024
    torch.save({'layers': {1: x[:10].bfloat16()}}, f'{prefix}.rank00002.pt')
    with pytest.raises(ValueError, match='disagree'):
        of.fit(prefix, out, rank=4, k=4)


# ------------------------------------------------------------------------------------------------
# oracle_init
# ------------------------------------------------------------------------------------------------
H, D, E, R = 8, 12, 6, 3
MOE = (1, 2)


def _warm_sd(seed=0):
    """Flat state dict laid out like the token_qb torch_dist checkpoint (seen in iter_0002000)."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, dt=torch.bfloat16: torch.randn(*s, generator=g).to(dt)  # noqa: E731
    sd = {}
    mats = [('decoder.layers.0.mlp.linear_fc1.weight', (4, H))]
    for i in MOE:
        p = f'decoder.layers.{i}.mlp.'
        mats += [(p + 'router.weight', (E, H)), (p + 'experts.experts.linear_fc1.weight', (2 * E * 4, H)),
                 (p + 'shared_experts.linear_fc1.weight', (4, H))]
        sd[p + 'router.expert_bias'] = r(E, dt=torch.float32)
        sd[p + 'router.qb_bin_bounds'] = torch.tensor([-1.0, 1.0])
    for k, shape in mats:
        sd[k] = r(*shape)
        sd[f'chained_0.optimizer.state.fp32_param.{k}'] = r(*shape, dt=torch.float32)
        sd[f'chained_0.optimizer.state.momentum_buffer.{k}'] = r(*shape, dt=torch.float32)
    sd['embedding.word_embeddings.weight'] = r(11, H)
    sd['decoder.layers.1.self_attention.linear_qkv._extra_state/shard_0_1'] = io.BytesIO(b'\x00extra')
    sd['rng_state/shard_0.0.0_1.1.16'] = io.BytesIO(b'rng-bytes')
    sd['common_state/shard_0_1'] = io.BytesIO(b'common')
    sd['chained_1.optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_param_torch:bfloat16.bucket_idx_0.exp_avg'] = r(30, dt=torch.float32)
    return sd


def _space(layers=MOE, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {'version': 1, 'rank': R, 'k': E, 'layers': {
        i: {'mean': torch.randn(D, generator=g), 'proj': torch.randn(D, R, generator=g),
            'centroids': torch.nn.functional.normalize(torch.randn(E, R, generator=g), dim=-1)}
        for i in layers}}


def test_classify():
    assert oi.classify('decoder.layers.3.mlp.router.weight') == ('gate', 3)
    assert oi.classify('chained_0.optimizer.state.momentum_buffer.decoder.layers.3.mlp.router.weight') == ('gate_state', 3)
    assert oi.classify('optimizer.state.exp_avg.decoder.layers.4.mlp.router.weight') == ('gate_state', 4)
    assert oi.classify('decoder.layers.3.mlp.router.expert_bias') == ('qb_buffer', 3)
    assert oi.classify('decoder.layers.3.mlp.router.logit_qb_bin_bounds') == ('qb_buffer', 3)
    assert oi.classify('decoder.layers.3.mlp.router.oracle_proj') == ('oracle_buffer', 3)
    assert oi.classify('decoder.layers.3.mlp.experts.experts.linear_fc1.weight') is None
    assert oi.classify('embedding.word_embeddings.weight') is None
    for bad in ('decoder.layers.3.mlp.router.bias', 'chained_0.optimizer.state.x.decoder.layers.3.mlp.router.expert_bias',
                'something.decoder.layers.3.mlp.router.weight'):
        with pytest.raises(ValueError):
            oi.classify(bad)


def test_init_state_dict():
    sd = _warm_sd()
    out, counts = oi.init_state_dict(sd, _space())
    assert counts == {'gate': 2, 'gate_state': 4, 'qb_buffer': 4, 'other': len(sd) - 10, 'oracle_buffer': 6}
    dropped = {k for k in sd if '.mlp.router.' in k}
    assert len(dropped) == 10
    added = {f'decoder.layers.{i}.mlp.router.{b}' for i in MOE for b in oi.ORACLE_BUFFERS}
    assert set(out) == (set(sd) - dropped) | added
    for k in set(sd) - dropped:
        assert out[k] is sd[k]  # untouched (tensors and raw bytes)
    sp = _space()
    for i in MOE:
        p = f'decoder.layers.{i}.mlp.router.'
        assert torch.equal(out[p + 'oracle_proj'], sp['layers'][i]['proj'])
        assert out[p + 'oracle_centroids'].dtype == torch.float32


def test_init_rejects_bad_space():
    with pytest.raises(ValueError, match='layers'):
        oi.init_state_dict(_warm_sd(), _space(layers=(1,)))
    sp = _space()
    sp['layers'][1]['centroids'] = sp['layers'][1]['centroids'] * 2
    with pytest.raises(ValueError, match='unit rows'):
        oi.init_state_dict(_warm_sd(), sp)
    sp = _space()
    sp['layers'][2]['centroids'] = sp['layers'][2]['centroids'][:-1]
    with pytest.raises(ValueError, match='expected'):
        oi.init_state_dict(_warm_sd(), sp)
    sd = _warm_sd()
    sd['decoder.layers.1.mlp.router.oracle_mean'] = torch.zeros(D)
    with pytest.raises(ValueError, match='already has oracle'):
        oi.init_state_dict(sd, _space())


def _write_src(tmp_path, iteration=2384):
    src = tmp_path / 'warm'
    it = src / f'iter_{iteration:07d}'
    os.makedirs(it)
    oi.write_dcp(_warm_sd(), str(it))
    (it / 'train_state.pt').write_bytes(b'ts')
    os.makedirs(it / 'tokenizer')
    (it / 'tokenizer' / 'tok.json').write_text('{}')
    (src / 'latest_checkpointed_iteration.txt').write_text(str(iteration))
    sp = tmp_path / 'space.pt'
    torch.save(_space(), sp)
    return str(src), str(sp)


def test_init_dcp_roundtrip_idempotent_and_no_rewind(tmp_path):
    src, sp = _write_src(tmp_path)
    dst = str(tmp_path / 'oracle_b')
    assert oi.init(src, dst, sp, expect_iteration=2384) == 2384
    it = os.path.join(dst, 'iter_0002384')
    got = oi.read_dcp(it)
    ref, _ = oi.init_state_dict(_warm_sd(), _space())
    assert set(got) == set(ref)
    for k, v in ref.items():
        if isinstance(v, torch.Tensor):
            assert got[k].dtype == v.dtype and torch.equal(got[k], v), k
        else:
            assert got[k].getvalue() == v.getvalue()
    assert open(os.path.join(dst, 'latest_checkpointed_iteration.txt')).read() == '2384'
    assert os.path.exists(os.path.join(it, 'train_state.pt')) and os.path.exists(os.path.join(it, 'tokenizer', 'tok.json'))
    assert os.path.exists(os.path.join(it, 'oracle_space.pt'))
    mtime = os.path.getmtime(os.path.join(it, '.metadata'))
    assert oi.init(src, dst, sp) is None  # idempotent: already done
    assert os.path.getmtime(os.path.join(it, '.metadata')) == mtime
    assert oi.init(src, dst, sp, force=True) == 2384
    os.makedirs(os.path.join(dst, 'iter_0003000'))
    for force in (False, True):
        with pytest.raises(RuntimeError, match='rewind|after the warm-up'):
            oi.init(src, dst, sp, force=force)


def test_init_checks_iteration_and_local_source(tmp_path):
    src, sp = _write_src(tmp_path)
    with pytest.raises(ValueError, match='expected 2000'):
        oi.init(src, str(tmp_path / 'd1'), sp, expect_iteration=2000)
    with open(os.path.join(src, 'latest_checkpointed_iteration.txt'), 'w') as f:
        f.write('2500')
    with pytest.raises(FileNotFoundError):
        oi.init(src, str(tmp_path / 'd2'), sp)


def test_init_output_loads_into_oracle_router(tmp_path, monkeypatch):
    """The written keys are exactly the OracleCentroidRouter state dict of each MoE layer."""
    pytest.importorskip('megatron.core')
    import tempfile

    import torch.distributed as dist

    from megatron.core import parallel_state as ps
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.oracle_router import OracleCentroidRouter
    from megatron.core.transformer.transformer_config import TransformerConfig

    monkeypatch.setattr(torch.cuda, 'current_device', lambda: torch.device('cpu'))
    dist.init_process_group('gloo', init_method=f'file://{tempfile.mktemp()}', rank=0, world_size=1)
    ps.initialize_model_parallel(1, 1)
    try:
        cfg = TransformerConfig(num_layers=3, hidden_size=H, num_attention_heads=2, kv_channels=D // 2,
                                num_moe_experts=E, moe_router_topk=2, moe_layer_freq=[0, 1, 1],
                                moe_router_load_balancing_type='none', moe_router_score_function='sigmoid',
                                add_bias_linear=False, moe_oracle_routing='centroid', moe_oracle_rank=R,
                                use_cpu_initialization=True)
        out, _ = oi.init_state_dict(_warm_sd(), _space())
        for i in MOE:
            r = OracleCentroidRouter(cfg, pg_collection=ProcessGroupCollection.use_mpu_process_groups())
            p = f'decoder.layers.{i}.mlp.router.'
            sub = {k[len(p):]: v for k, v in out.items() if k.startswith(p)}
            assert set(sub) == set(r.state_dict())
            r.load_state_dict(sub, strict=True)
            assert torch.equal(r.oracle_centroids, _space()['layers'][i]['centroids'])
    finally:
        ps.destroy_model_parallel()
        dist.destroy_process_group()
