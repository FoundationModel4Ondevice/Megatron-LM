"""tools/lory_upcycle.py (E2): warmup (1 expert) -> Lory (E experts) checkpoint rewrite. CPU only.

  pytest examples/moe_baselines/tests/test_lory_upcycle.py -q      (needs torch; megatron only for the layer test)
"""
import importlib.util
import io
import math
import os

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('lory_upcycle', os.path.join(HERE, '..', 'tools', 'lory_upcycle.py'))
lu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lu)

H, F, E = 8, 6, 16
L1 = 'decoder.layers.1.mlp'


def _warmup_sd(seed=0):
    """Flat state dict laid out like a Megatron torch_dist checkpoint of the 1-expert warmup."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, dt=torch.bfloat16: torch.randn(*s, generator=g).to(dt)  # noqa: E731
    sd = {}
    for k, shape in [
        (f'{L1}.experts.linear_fc1.weight', (2 * F, H)),
        (f'{L1}.experts.linear_fc2.weight', (H, F)),
        (f'{L1}.router.weight', (1, H)),
        (f'{L1}.shared_experts.linear_fc1.weight', (4, H)),
        ('decoder.layers.0.mlp.linear_fc1.weight', (2 * F, H)),  # dense layer: has no 'experts.'
        ('embedding.word_embeddings.weight', (11, H)),
    ]:
        sd[k] = r(*shape)
        # Real layout (E2 smoke): MuonH is chained optimizer 0 -> 'chained_0.optimizer.state.<name>.<key>'.
        sd[f'chained_0.optimizer.state.fp32_param.{k}'] = sd[k].float() + 1e-3 * r(*shape, dt=torch.float32)
        sd[f'chained_0.optimizer.state.momentum_buffer.{k}'] = r(*shape, dt=torch.float32)
    sd['decoder.layers.1.self_attention.linear_qkv._extra_state/shard_0_1'] = io.BytesIO(b'\x00extra')
    sd['rng_state/shard_0_8'] = io.BytesIO(b'rng-bytes')
    sd['common_state/shard_0_1'] = io.BytesIO(b'common')
    # Adam (chained 1) distributed-optimizer flat bucket over embeddings/norms: copied as is.
    sd['chained_1.optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_param_torch:bfloat16.bucket_idx_0.exp_avg'] = r(30, dt=torch.float32)
    return sd


def test_classify():
    assert lu.classify(f'{L1}.experts.linear_fc1.weight') == 'expert'
    assert lu.classify(f'optimizer.state.exp_avg_sq.{L1}.experts.linear_fc2.weight') == 'expert'
    assert lu.classify(f'{L1}.router.weight') == 'router_model'
    assert lu.classify(f'optimizer.state.fp32_param.{L1}.router.weight') == 'router_fp32'
    assert lu.classify(f'optimizer.state.momentum_buffer.{L1}.router.weight') == 'router_state'
    assert lu.classify(f'chained_0.optimizer.state.fp32_param.{L1}.router.weight') == 'router_fp32'
    assert lu.classify(f'chained_0.optimizer.state.momentum_buffer.{L1}.router.weight') == 'router_state'
    assert lu.classify(f'chained_0.optimizer.state.momentum_buffer.{L1}.experts.linear_fc2.weight') == 'expert'
    with pytest.raises(ValueError):
        lu.classify(f'chained_0.something.{L1}.router.weight')
    assert lu.classify(f'{L1}.shared_experts.linear_fc1.weight') == 'other'
    assert lu.classify('decoder.layers.0.mlp.linear_fc1.weight') == 'other'
    with pytest.raises(ValueError):
        lu.classify(f'{L1}.experts.linear_fc1.weight_extra')
    with pytest.raises(ValueError):
        lu.classify(f'{L1}.router.expert_bias')


def test_upcycle_state_dict():
    sd = _warmup_sd()
    out, counts = lu.upcycle_state_dict(sd, E, seed=3)
    assert counts == {'expert': 6, 'router_model': 1, 'router_fp32': 1, 'router_state': 1, 'other': 13}
    assert set(out) == set(sd)
    for k, v in sd.items():
        kind = lu.classify(k) if isinstance(v, torch.Tensor) else 'other'
        if kind == 'expert':  # every expert (weight and every optimizer state) is the warmup one
            assert out[k].shape == (E * v.shape[0], v.shape[1]) and out[k].dtype == v.dtype
            assert torch.equal(out[k].view(E, *v.shape), v[None].expand(E, *v.shape))
        elif kind == 'other':
            assert out[k] is v  # untouched (tensors and raw bytes)
    rk = f'{L1}.router.weight'
    w, w32 = out[rk], out[f'chained_0.optimizer.state.fp32_param.{rk}']
    assert w.shape == (E, H) and w.dtype == torch.bfloat16 and w32.dtype == torch.float32
    assert torch.equal(w, w32.to(torch.bfloat16))  # model weight = bf16(fp32 main copy)
    assert w32.std().item() == pytest.approx(1 / math.sqrt(H), rel=0.3)  # fan-in N(0, 1/H)
    assert torch.equal(out[f'chained_0.optimizer.state.momentum_buffer.{rk}'], torch.zeros(E, H))
    # Deterministic in the seed, different across seeds.
    assert torch.equal(lu.upcycle_state_dict(sd, E, seed=3)[0][rk], w)
    assert not torch.equal(lu.upcycle_state_dict(sd, E, seed=4)[0][rk], w)
    assert lu.upcycle_state_dict(sd, E, router_std=0.02, seed=3)[0][rk].float().std() < 0.05


def test_upcycle_rejects_multi_expert_source():
    sd = _warmup_sd()
    sd[f'{L1}.router.weight'] = torch.zeros(4, H, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='1 expert'):
        lu.upcycle_state_dict(sd, E)
    with pytest.raises(ValueError, match='no Lory'):
        lu.upcycle_state_dict({'a.weight': torch.zeros(2, 2)}, E)


def _write_src(root, iteration=50):
    src = os.path.join(root, 'warm')
    d = lu.iter_dir(src, iteration)
    os.makedirs(d)
    sd = _warmup_sd()
    lu.write_dcp(sd, d)
    torch.save({'iteration': iteration, 'opt_param_scheduler': {'num_steps': 123}}, os.path.join(d, 'common.pt'))
    os.makedirs(os.path.join(d, 'tokenizer'))
    with open(os.path.join(d, 'tokenizer', 'tok.json'), 'w') as f:
        f.write('{}')
    with open(os.path.join(d, 'metadata.json'), 'w') as f:
        f.write('{"sharded_backend": "torch_dist"}')
    with open(os.path.join(src, lu.TRACKER), 'w') as f:
        f.write(str(iteration))
    torch.save({'iteration': iteration}, os.path.join(src, lu.TRAIN_STATE_TRACKER))
    return src, sd


def test_dcp_roundtrip_and_upcycle(tmp_path):
    src, sd = _write_src(str(tmp_path))
    back = lu.read_dcp(lu.iter_dir(src, 50))
    assert set(back) == set(sd)
    for k, v in sd.items():
        if isinstance(v, io.BytesIO):
            assert back[k].getvalue() == v.getvalue()  # raw bytes survive both planners
        else:
            assert torch.equal(back[k], v)

    dst = os.path.join(str(tmp_path), 'lory')
    os.makedirs(os.path.join(dst, 'iter_0000050.upcycle_tmp'))  # leftover of an interrupted run
    assert lu.upcycle(src, dst, E, expect_iteration=50) == 50
    out = lu.read_dcp(lu.iter_dir(dst, 50))
    k = f'{L1}.experts.linear_fc1.weight'
    assert out[k].shape == (E * 2 * F, H) and torch.equal(out[k][2 * F : 4 * F], sd[k])
    assert out['rng_state/shard_0_8'].getvalue() == b'rng-bytes'
    assert torch.load(os.path.join(lu.iter_dir(dst, 50), 'common.pt'))['opt_param_scheduler'] == {'num_steps': 123}
    assert open(os.path.join(lu.iter_dir(dst, 50), 'metadata.json')).read() == '{"sharded_backend": "torch_dist"}'
    assert open(os.path.join(lu.iter_dir(dst, 50), 'tokenizer', 'tok.json')).read() == '{}'
    assert lu.read_tracker(dst) == 50
    assert os.path.exists(os.path.join(dst, lu.TRAIN_STATE_TRACKER))
    assert sorted(os.listdir(dst)) == sorted([lu.TRACKER, lu.TRAIN_STATE_TRACKER, 'iter_0000050'])
    # Idempotent: a second call does nothing.
    mtime = os.path.getmtime(os.path.join(lu.iter_dir(dst, 50), '.metadata'))
    assert lu.upcycle(src, dst, E) is None
    assert os.path.getmtime(os.path.join(lu.iter_dir(dst, 50), '.metadata')) == mtime
    # Source untouched.
    assert set(lu.read_dcp(lu.iter_dir(src, 50))) == set(sd)


def test_upcycle_checks_iteration(tmp_path):
    src, _ = _write_src(str(tmp_path), iteration=40)
    with pytest.raises(ValueError, match='expected 2384'):
        lu.upcycle(src, os.path.join(str(tmp_path), 'lory'), E, expect_iteration=2384)
    assert not os.path.exists(os.path.join(str(tmp_path), 'lory', lu.TRACKER))


@pytest.mark.parametrize('force', [False, True])
@pytest.mark.parametrize('later', ['tracker', 'iter_dir', 'tmp_dir', 'offload_deleting', 'no_tracker'])
def test_upcycle_never_rewinds_a_lory_run(tmp_path, later, force):
    """dst holds Lory's own later checkpoints: refused with or without --force, nothing changes (I5/M2)."""
    src, _ = _write_src(str(tmp_path), iteration=50)
    dst = os.path.join(str(tmp_path), 'lory')
    assert lu.upcycle(src, dst, E, expect_iteration=50) == 50
    names = {'iter_dir': 'iter_0004000', 'tmp_dir': 'iter_0004000.upcycle_tmp',
             'offload_deleting': 'iter_0002000.offload-deleting', 'tracker': 'iter_0004000', 'no_tracker': 'iter_0004000'}
    os.makedirs(os.path.join(dst, names[later]))
    if later == 'tracker':
        with open(os.path.join(dst, lu.TRACKER), 'w') as f:
            f.write('4000')
    if later == 'no_tracker':  # tracker lost, Lory's iter_0004000 still there: must not become 50 again
        os.remove(os.path.join(dst, lu.TRACKER))
    before = sorted(os.listdir(dst))
    mtime = os.path.getmtime(os.path.join(lu.iter_dir(dst, 50), '.metadata'))
    with pytest.raises(RuntimeError, match='rewind'):
        lu.upcycle(src, dst, E, expect_iteration=50, force=force)
    assert sorted(os.listdir(dst)) == before
    assert os.path.getmtime(os.path.join(lu.iter_dir(dst, 50), '.metadata')) == mtime
    if later == 'tracker':
        assert lu.read_tracker(dst) == 4000


def test_upcycle_force_rewrites_same_iteration(tmp_path):
    src, _ = _write_src(str(tmp_path), iteration=50)
    dst = os.path.join(str(tmp_path), 'lory')
    assert lu.upcycle(src, dst, E, expect_iteration=50) == 50
    assert lu.upcycle(src, dst, E, expect_iteration=50) is None
    assert lu.upcycle(src, dst, E, expect_iteration=50, force=True) == 50
    assert lu.read_tracker(dst) == 50


def test_upcycle_needs_local_source_iteration(tmp_path):
    """Tracker says 50 but iter_0000050 is gone from local disk (e.g. offloaded): clear error, no tracker."""
    import shutil

    src, _ = _write_src(str(tmp_path), iteration=50)
    shutil.rmtree(lu.iter_dir(src, 50))
    dst = os.path.join(str(tmp_path), 'lory')
    with pytest.raises(FileNotFoundError, match='not on local disk'):
        lu.upcycle(src, dst, E, expect_iteration=50)
    assert not os.path.exists(os.path.join(dst, lu.TRACKER))


def test_read_dcp_subset(tmp_path):
    src, sd = _write_src(str(tmp_path), iteration=50)
    k = f'{L1}.experts.linear_fc1.weight'
    part = lu.read_dcp(lu.iter_dir(src, 50), [k, 'common_state/shard_0_1'])
    assert set(part) == {k, 'common_state/shard_0_1'}
    assert torch.equal(part[k], sd[k]) and part['common_state/shard_0_1'].getvalue() == b'common'


def test_upcycled_lory_layer_equals_warmup_layer():
    """The point of the upcycle: LoryMLP with the tiled experts and a fresh router computes the
    warmup layer's function (1 expert, merge weight exactly 1) for any routing, in bf16 too."""
    pytest.importorskip('megatron.core')
    import torch.nn.functional as Fn

    from megatron.core.transformer.moe.lory import LoryMLP
    from megatron.core.transformer.transformer_config import TransformerConfig

    def cfg(e):
        return TransformerConfig(
            num_layers=2, hidden_size=H, num_attention_heads=2, num_moe_experts=e,
            moe_ffn_hidden_size=F, moe_layer_freq=[0, 1], moe_router_load_balancing_type='none',
            moe_lory=True, moe_lory_segment_size=4, add_bias_linear=False, gated_linear_unit=True,
            activation_func=Fn.silu, use_cpu_initialization=True,
        )

    for dtype, tol in [(torch.float64, 1e-12), (torch.bfloat16, 0.0)]:
        torch.manual_seed(0)
        warm = LoryMLP(cfg(1)).to(dtype)
        lory = LoryMLP(cfg(E)).to(dtype)
        sd = {f'{L1}.{k}': v for k, v in warm.state_dict().items()}
        out, _ = lu.upcycle_state_dict(sd, E, seed=1)
        lory.load_state_dict({k[len(L1) + 1 :]: v.to(dtype) for k, v in out.items()})
        with torch.no_grad():
            lory.router.weight.mul_(30.0)  # far-from-uniform merge weights
        x = torch.randn(12, 2, H, dtype=dtype)
        assert lory.routing_weights(x).std() > 0.05
        y_w, y_l = warm(x)[0], lory(x)[0]
        if tol == 0.0:  # bf16: sum_e p_e W rounds back to W unless sum_e p_e is off by > 2^-9
            assert (y_w.float() - y_l.float()).abs().max() <= 2e-2 * y_w.float().abs().max()
        else:
            torch.testing.assert_close(y_l, y_w, atol=tol, rtol=tol)
