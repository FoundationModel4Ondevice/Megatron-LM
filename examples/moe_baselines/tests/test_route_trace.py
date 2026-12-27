"""CPU tests: routing-trace recorder (examples/moe_baselines/bench/route_trace.py).

Pure tensor functions, and the RouteRecorder hooks on a toy model whose routers are real ``TopKRouter``
objects (constructed without process groups; ``Router.gating`` patched to a CPU linear because the real
one moves the weight to CUDA). The real-router / real-checkpoint path is the GPU check in
research/eval/MEASUREMENT.md.

Needs torch + megatron importable (Python >= 3.11), no GPU:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python -m pytest examples/moe_baselines/tests/test_route_trace.py -q
(container: research/runs/tools/ctest.sh with the working directory/PYTHONPATH of this worktree).
"""
import os
import sys
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bench'))
import route_trace as rt  # noqa: E402

NONE = rt.NONE


# ---------------------------------------------------------------------------------------------
# pure functions
# ---------------------------------------------------------------------------------------------
def test_selected_experts_bool_map_and_shared_only_rows():
    E, k = 8, 2
    probs = torch.zeros(4, E)
    rmap = torch.zeros(4, E, dtype=torch.bool)
    probs[0, 3], probs[0, 5] = 0.3, 0.7
    rmap[0, [3, 5]] = True
    probs[1, 1], probs[1, 0] = 0.6, 0.4
    rmap[1, [0, 1]] = True
    rmap[2, [6, 7]] = True  # shared-only row: fake round-robin map with zero probs
    out = rt.selected_experts(probs, rmap, k)
    assert out.dtype == torch.uint8
    assert out[0].tolist() == [5, 3]  # by gate weight
    assert out[1].tolist() == [1, 0]
    assert out[2].tolist() == [NONE, NONE] and out[3].tolist() == [NONE, NONE]
    bad = probs.clone()
    bad[0, 3] = 0.0  # one of two selected experts has zero weight
    with pytest.raises(RuntimeError, match='expected 0 or 2'):
        rt.selected_experts(bad, rmap, k)


def test_selected_experts_compact_indices():
    idx = torch.tensor([[4, 1], [2, 7], [0, 1]])
    probs = torch.tensor([[0.2, 0.8], [0.5, 0.5], [0.0, 0.0]])
    out = rt.selected_experts(probs, idx, 2)
    assert out[0].tolist() == [1, 4]
    assert sorted(out[1].tolist()) == [2, 7]
    assert out[2].tolist() == [NONE, NONE]


def test_selection_scores_topk_and_normalized():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(50, 16, generator=g)
    bias = torch.randn(16, generator=g) * 0.1
    ref = (torch.sigmoid(logits) + bias).topk(4, -1).indices
    assert torch.equal(rt.topk_select(logits, 'sigmoid', bias, 4), ref)
    refl = (logits + bias).topk(4, -1).indices
    assert torch.equal(rt.topk_select(logits, 'sigmoid', bias, 4, 'logit'), refl)
    gs = rt.normalized_scores(logits, 'sigmoid')
    torch.testing.assert_close(gs.sum(-1), torch.ones(50))
    torch.testing.assert_close(gs, torch.sigmoid(logits) / torch.sigmoid(logits).sum(-1, keepdim=True))
    s, pairs, sw, a = rt.consistency_stats(gs)
    assert pairs == 49
    assert s == pytest.approx(float(((gs[1:] - gs[:-1]) ** 2).sum()), rel=1e-6)
    assert sw == int((gs.argmax(-1)[1:] != gs.argmax(-1)[:-1]).sum())
    const = torch.full((10, 4), 0.25)
    assert rt.consistency_stats(const)[:3] == (0.0, 9, 0)


def test_same_set_check():
    T, C, k = 64, 16, 2
    anchor = (torch.arange(T) // C) * C - 1  # chunk_anchor_positions(T, C, lead=0)
    sel = torch.full((T, k), NONE, dtype=torch.uint8)
    for c in range(1, T // C):
        sel[c * C:(c + 1) * C] = torch.tensor([c, c + 10], dtype=torch.uint8)
    sel[C + 3] = torch.tensor([c + 10 for c in [1]] + [1], dtype=torch.uint8)  # same set, other order
    rt.same_set_check(sel, anchor, 'ok')
    bad = sel.clone()
    bad[2 * C + 5, 0] = 33
    with pytest.raises(AssertionError, match='differs'):
        rt.same_set_check(bad, anchor, 'bad')
    bad = sel.clone()
    bad[0] = torch.tensor([1, 2], dtype=torch.uint8)  # shared-only chunk with experts
    with pytest.raises(AssertionError, match='shared-only'):
        rt.same_set_check(bad, anchor, 'bad')


def test_same_set_check_marker_route_prev():
    """Marker route-prev anchors (chunk_router.marker_route_prev_anchors): marker m+1 must use the set of
    chunk m (both route from marker m); marker 0 none."""
    cr = pytest.importorskip('megatron.core.transformer.moe.chunk_router')
    C, M = 4, 3
    R = C * M
    is_marker = torch.zeros(1, R + M, dtype=torch.bool)
    is_marker[0, R:] = True  # stored last
    before = torch.arange(M) * C
    anchors = cr.marker_route_prev_anchors(is_marker, before, R)[:, 0]
    sets = {R + m: torch.tensor([m, m + 20], dtype=torch.uint8) for m in range(M)}  # set routed from marker m
    sel = torch.stack([sets[int(a)] if a >= 0 else torch.tensor([NONE, NONE], dtype=torch.uint8)
                       for a in anchors])
    rt.same_set_check(sel, anchors, 'markers')
    assert sel[R].tolist() == [NONE, NONE]  # marker 0
    assert torch.equal(sel[R + 1], sel[0]) and torch.equal(sel[R + 2], sel[C])  # marker m+1 == chunk m


def test_rms_norm_and_windows():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5, 1, 32, generator=g).to(torch.bfloat16)
    w = torch.randn(32, generator=g)
    y = rt.rms_norm(x, w, 1e-5)
    xf = x.float()
    ref = xf / torch.sqrt((xf * xf).mean(-1, keepdim=True) + 1e-5) * w
    torch.testing.assert_close(y.float(), ref.to(torch.bfloat16).float())
    torch.testing.assert_close(rt.rms_norm(x, w - 1, 1e-5, zero_centered=True).float(), y.float())
    assert rt.window_rows(1205, 128)[0] == 0 and rt.window_rows(1205, 128)[-1] == 1204
    assert len(rt.window_rows(1205, 128)) == 128
    assert rt.window_rows(10, 0) == list(range(10)) == rt.window_rows(10, 50)


# ---------------------------------------------------------------------------------------------
# recorder on a toy model with real TopKRouter objects
# ---------------------------------------------------------------------------------------------
H, E, K, S = 16, 8, 2, 40


class IdentityOp(torch.nn.Module):  # name matches megatron's IdentityOp
    def forward(self, x):
        return x


def _ref_rmsnorm(x, gain, eps):
    """Reference RMSNorm written independently of route_trace.rms_norm (fp64, then the input dtype)."""
    xd = x.double()
    return (xd / torch.sqrt(xd.square().mean(-1, keepdim=True) + eps) * gain.double()).to(x.dtype)


class FakeRMSNorm(torch.nn.Module):
    """Stand-in for TE RMSNorm (attributes weight / eps / zero_centered_gamma), own formula."""

    def __init__(self, zero_centered=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(H) + 0.5)
        self.eps = 1e-5
        self.zero_centered_gamma = zero_centered

    def forward(self, x):
        return _ref_rmsnorm(x, self.weight + (1.0 if self.zero_centered_gamma else 0.0), self.eps)


class FakeLayerNormLinear(torch.nn.Module):
    """Stand-in for a TE LayerNormLinear with fused RMSNorm (attribute names as in TE / Megatron's wrapper):
    returns (linear(norm(x)), None). ``true_zero_centered`` is what the forward really does, the attribute
    ``zero_centered_gamma`` what it reports (a mismatch emulates a misread norm)."""

    def __init__(self, zero_centered=False, true_zero_centered=None, out=H):
        super().__init__()
        self.layer_norm_weight = torch.nn.Parameter(torch.rand(H) + 0.5)
        self.weight = torch.nn.Parameter(torch.randn(out, H))  # the linear weight (must not be used as norm)
        self.eps = 1e-5
        self.normalization = 'RMSNorm'
        self.zero_centered_gamma = zero_centered
        self.true_zero_centered = zero_centered if true_zero_centered is None else true_zero_centered

    def norm_out(self, x):
        return _ref_rmsnorm(x, self.layer_norm_weight + (1.0 if self.true_zero_centered else 0.0), self.eps)

    def forward(self, x):
        return torch.nn.functional.linear(self.norm_out(x), self.weight), None


class DenseMLP(torch.nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.linear_fc1 = FakeLayerNormLinear(**kw)

    def forward(self, h):
        y, _ = self.linear_fc1(h)
        return 0.0 * y[..., :h.shape[-1]]


def make_router(topkrouter_cls, cls_name=None, chunk=None, segment=None):
    """A real TopKRouter object (no process groups) whose forward mirrors the real routing with the real
    pure functions: moe_utils.topk_routing_with_score_function (token), chunk_router pooling at the anchor +
    round_robin_routing_map with zero probs for shared-only rows (chunk), stepped.compute_stepped_routing /
    stepped_layer_route with routed scale 0.25 (Stepped; the segment's first token stands in for the generator)."""
    from megatron.core.transformer.moe import stepped as st
    from megatron.core.transformer.moe.chunk_router import chunk_anchor_positions, round_robin_routing_map
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
    from megatron.core.transformer.moe.router import TopKRouter

    cls = topkrouter_cls if cls_name is None else type(cls_name, (TopKRouter,), {})
    r = cls.__new__(cls)
    torch.nn.Module.__init__(r)
    r.weight = torch.nn.Parameter(torch.randn(E, H) * 0.5)
    r.bias = None
    r.config = types.SimpleNamespace(moe_router_topk=K, num_moe_experts=E, moe_router_dtype='fp32',
                                     layernorm_epsilon=1e-5, moe_stepped_segment_size=4)
    r.register_buffer('expert_bias', torch.randn(E) * 0.05)
    r.score_function = 'sigmoid'
    r.qb_bias_space = 'score'
    r.topk = K
    if chunk is not None:
        r.external_anchors, r.chunk_size, r.chunk_lead = False, chunk, 0
    if segment is not None:
        r.config.moe_stepped_segment_size = segment

    def forward(self, input, padding_mask=None, input_ids=None, packed_seq_params=None):
        logits = torch.nn.functional.linear(input.float(), self.weight.float()).reshape(-1, E)
        n = logits.shape[0]
        if segment is not None:
            seg_logits = logits[::segment].reshape(n // segment, 1, 1, E)
            routing = st.compute_stepped_routing(seg_logits, K, 0.1, segment)
            probs, rmap, _, _ = st.stepped_layer_route(routing, 0, E, 0.25)
            return probs.detach(), rmap
        if chunk is not None:  # route every chunk from its anchor; chunk 0 shared-only
            anchor = chunk_anchor_positions(n, chunk, 0)
            logits = logits[anchor.clamp(min=0)]
        probs, rmap = topk_routing_with_score_function(
            logits, K, score_function='sigmoid', expert_bias=self.expert_bias, fused=False)
        if chunk is not None:
            so = (anchor < 0)[:, None]
            probs = probs.masked_fill(so, 0.0)
            rmap = torch.where(so, round_robin_routing_map(n, E, K, logits.device), rmap)
        return probs, rmap

    r.forward = types.MethodType(forward, r)
    return r


class MoEMLP(torch.nn.Module):
    def __init__(self, router):
        super().__init__()
        self.router = router

    def forward(self, x):
        self.router(x, None)
        return torch.zeros_like(x)


class Layer(torch.nn.Module):
    def __init__(self, mlp, norm):
        super().__init__()
        self.pre_mlp_layernorm = norm
        self.mlp = mlp

    def forward(self, h):
        return h + 0.1 * torch.tanh(h) + self.mlp(self.pre_mlp_layernorm(h))


class Decoder(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, h):
        for l in self.layers:
            h = l(h)
        return h


class Toy(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.decoder = Decoder(layers)

    def forward(self, h):
        return self.decoder(h)


@pytest.fixture
def cpu_gating(monkeypatch):
    router_mod = pytest.importorskip('megatron.core.transformer.moe.router')

    def gating(self, input):
        return torch.nn.functional.linear(input.float(), self.weight.float())

    monkeypatch.setattr(router_mod.Router, 'gating', gating)
    return router_mod.TopKRouter


def _inputs_per_layer(model, h):
    """Real hidden at the MLP input of every layer (for the reference predictions)."""
    acts = {}
    hs = []
    for i, l in enumerate(model.decoder.layers):
        hs.append(h)
        acts[i] = l.pre_mlp_layernorm(h)
        h = l(h)
    return hs, acts


def test_recorder_token_model_les_stats_and_selfcheck(cpu_gating):
    TopKRouter = cpu_gating
    torch.manual_seed(0)
    routers = [make_router(TopKRouter) for _ in range(3)]
    model = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    rec = rt.RouteRecorder(model, les_k=3).attach()
    assert rec.L == 3 and rec.layer_numbers == [1, 2, 3] and rec.les_k == 3
    h = torch.randn(S, 1, H)
    rec.arm()
    model(h)
    out = rec.finish(None)
    hs, acts = _inputs_per_layer(model, h)
    for i, r in enumerate(routers):
        x = acts[i + 1]
        lg = torch.nn.functional.linear(x.float(), r.weight).reshape(-1, E)
        ref = rt.topk_select(lg, 'sigmoid', r.expert_bias, K)
        assert (np.sort(out['sel'][i], 1) == np.sort(ref.numpy(), 1)).all()
        # LES: layer i predicted from the previous layer's MoE input (layer 0: dense input, manual norm)
        if i == 0:
            xp = model.decoder.layers[0].mlp.linear_fc1.norm_out(hs[0])  # the fused module's own norm
        else:
            xp = acts[i]
        lp = torch.nn.functional.linear(xp.float(), r.weight).reshape(-1, E)
        assert (out['pred'][i] == rt.topk_select(lp, 'sigmoid', r.expert_bias, 3).numpy()).all()
        g = rt.normalized_scores(lg, 'sigmoid')
        s, pairs, sw, a = rt.consistency_stats(g)
        assert out['lcons_sum'][i] == pytest.approx(s, rel=1e-6) and out['switch_g'][i] == sw
        assert (out['top1_g'][i] == a.numpy()).all()
        assert (out['top1_b'][i] == ref[:, 0].numpy()).all()
    assert out['pairs'] == S - 1
    assert min(out['selfcheck']) == 1.0
    assert all(nc is not None and nc[1] == 1.0 for nc in out['normcheck'])
    assert out['densecheck']['kind'] == 'fused' and out['densecheck']['rel_err'] < 1e-5
    # unarmed forwards are not recorded; a second router call in one armed forward is an error
    model(h)
    rec.arm()
    model(h)
    with pytest.raises(RuntimeError, match='twice'):
        routers[0](acts[1], None)
    rec.disarm()
    # marker-style real-row mapping: finish picks the given storage rows in order
    rec.arm()
    model(h)
    real = torch.arange(S - 1, -1, -2)
    out2 = rec.finish(real)
    assert (out2['sel'][:, :] == out['sel'][:, real.numpy()]).all()
    rec.detach()
    assert not any(r._forward_hooks for r in routers)


def test_recorder_chunk_router_layout_check(cpu_gating):
    TopKRouter = cpu_gating
    torch.manual_seed(1)
    routers = [make_router(TopKRouter, 'ChunkTopKRouter', chunk=8) for _ in range(2)]
    model = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    rec = rt.RouteRecorder(model, les_k=4).attach()
    assert rec.les_k == 0 and 'disabled' in rec.les_note  # LES only for token routers
    rec.arm()
    model(torch.randn(S, 1, H))
    out = rec.finish(None)
    assert out['layout_checked'] == 2
    assert (out['sel'][:, :8] == NONE).all() and (out['sel'][:, 8:] != NONE).all()
    assert 'lcons_sum' not in out and 'pred' not in out
    # a router that breaks chunk constancy is caught
    orig = routers[1].forward

    def broken(self, input, *a, **kw):
        probs, rmap = orig(input, *a, **kw)
        rmap, probs = rmap.clone(), probs.clone()
        row = 9
        e_old = int(rmap[row].nonzero()[0])
        e_new = int((~rmap[row]).nonzero()[0])
        rmap[row, e_old], rmap[row, e_new] = False, True
        probs[row, e_new], probs[row, e_old] = probs[row, e_old], 0.0
        return probs, rmap

    routers[1].forward = types.MethodType(broken, routers[1])
    rec.arm()
    with pytest.raises(AssertionError, match='differs'):
        model(torch.randn(S, 1, H))
    rec.detach()


def test_save_trace_roundtrip(tmp_path):
    cs = pytest.importorskip('cache_sim')
    W, L, T, k = 2, 3, 64, 2
    rng = np.random.default_rng(0)
    wins = []
    for w in range(W):
        sel = np.stack([np.sort(np.stack([rng.choice(8, k, replace=False) for _ in range(T)]), 1)
                        for _ in range(L)]).astype(np.uint8)
        wins.append(dict(sel=sel, top1_g=sel[..., 0], top1_b=sel[..., 0], tokens=np.full(T, 5, np.int32),
                         nll=np.ones(T, np.float32), loss_mask=np.ones(T, bool), start=np.int64(w * T),
                         lcons_sum=np.ones(L), switch_g=np.ones(L, np.int64), pairs=np.int64(T - 1)))
    meta = dict(num_moe_layers=L, num_experts=8, topk=k, unit_params=cs.UNIT_768,
                total_params=100 + L * 8 * cs.UNIT_768, routed_params=L * 8 * cs.UNIT_768)
    p = str(tmp_path / 'x.npz')
    rt.save_trace(p, wins, meta)
    tr = cs.load_trace(p)
    assert tr['sel'].shape == (W, L, T, k) and tr['meta']['topk'] == k and 'pred' not in tr
    res = cs.simulate(tr, grid=(2, 4), les_k=())
    assert res['grid'][0]['lru']['peak_resident_params'] == 100 + L * k * cs.UNIT_768


def test_selected_experts_on_real_routing_functions():
    """Real router outputs (CPU): token top-k with QB bias, chunk shared-only rows, Stepped hard map."""
    mu = pytest.importorskip('megatron.core.transformer.moe.moe_utils')
    cr = pytest.importorskip('megatron.core.transformer.moe.chunk_router')
    st = pytest.importorskip('megatron.core.transformer.moe.stepped')
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(64, 16, generator=g)
    bias = torch.randn(16, generator=g) * 0.2
    probs, rmap = mu.topk_routing_with_score_function(logits, 4, score_function='sigmoid', expert_bias=bias,
                                                      fused=False)
    sel = rt.selected_experts(probs, rmap, 4)
    ref = rt.topk_select(logits, 'sigmoid', bias, 4)
    assert torch.equal(sel.long().sort(1).values, ref.sort(1).values)
    # slot 0 = largest gate weight = largest unbiased sigmoid among the selected
    assert torch.equal(sel[:, 0].long(), torch.where(rmap, torch.sigmoid(logits), -1.0).argmax(1))
    # shared-only rows: real round-robin map with zero probs -> no expert
    so = torch.zeros(64, dtype=torch.bool)
    so[:16] = True
    p2 = probs.masked_fill(so[:, None], 0.0)
    m2 = torch.where(so[:, None], cr.round_robin_routing_map(64, 16, 4, 'cpu'), rmap)
    sel2 = rt.selected_experts(p2, m2, 4)
    assert (sel2[:16] == NONE).all() and torch.equal(sel2[16:], sel[16:])
    # Stepped: forward probs exactly routed_scale on the selected experts (all tied), constant per segment
    seg = 8
    routing = st.compute_stepped_routing(torch.randn(8, 1, 2, 16, generator=g), 4, 0.1, seg)
    for layer in range(2):
        p, m, _, _ = st.stepped_layer_route(routing, layer, 16, 0.25)
        s3 = rt.selected_experts(p.detach(), m, 4)
        assert (s3 != NONE).all()
        rt.same_set_check(s3, (torch.arange(64) // seg) * seg, 'stepped')
        got = torch.zeros(64, 16, dtype=torch.bool).scatter_(1, s3.long(), True)
        assert torch.equal(got, m)


def test_recorder_stepped_router(cpu_gating):
    TopKRouter = cpu_gating
    torch.manual_seed(2)
    routers = [make_router(TopKRouter, 'SteppedRouter', segment=4) for _ in range(2)]
    model = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    rec = rt.RouteRecorder(model, les_k=4).attach()
    assert rec.les_k == 0 and rec.kinds == ['SteppedRouter', 'SteppedRouter']
    rec.arm()
    model(torch.randn(S, 1, H))
    out = rec.finish(None)
    assert out['layout_checked'] == 2 and (out['sel'] != NONE).all()
    for l in range(2):
        for s0 in range(0, S, 4):
            assert (np.sort(out['sel'][l, s0:s0 + 4], 1) == np.sort(out['sel'][l, s0], 0)).all()
    rec.detach()


def test_recorder_unknown_router_kind_fails_closed(cpu_gating):
    TopKRouter = cpu_gating
    r = make_router(TopKRouter, 'SomeNewRouter')
    model = Toy([Layer(DenseMLP(), IdentityOp()), Layer(MoEMLP(r), FakeRMSNorm())])
    rec = rt.RouteRecorder(model).attach()
    rec.arm()
    with pytest.raises(RuntimeError, match='no chunk-constancy rule'):
        model(torch.randn(S, 1, H))
    rec.detach()


# ---------------------------------------------------------------------------------------------
# LES first-MoE-layer predictor: manual RMSNorm vs the dense layer's fused LayerNormLinear
# ---------------------------------------------------------------------------------------------
_CFG = types.SimpleNamespace(layernorm_epsilon=1e-5, layernorm_zero_centered_gamma=False)


@pytest.mark.parametrize('zc', [False, True])
def test_fused_norm_linear_check(zc):
    torch.manual_seed(3)
    fc1 = FakeLayerNormLinear(zero_centered=zc, out=3 * H)
    with torch.no_grad():
        fc1.layer_norm_weight.mul_(0.2)  # gains away from 1 so that a +1 mismatch is visible
    h = torch.randn(S, 1, H)
    ok = rt.fused_norm_linear_check(h, fc1, fc1(h), _CFG)
    assert ok['kind'] == 'fused' and ok['rel_err'] < 1e-5
    # bf16 module: the input is cast to the norm dtype as the TE wrapper does; error stays at bf16 level
    fb = FakeLayerNormLinear(zero_centered=zc, out=3 * H).to(torch.bfloat16)
    assert rt.fused_norm_linear_check(h.float(), fb, fb(h.to(torch.bfloat16)), _CFG)['rel_err'] < 1e-2
    # the module really uses (1 + w) but reports zero_centered_gamma the other way (or vice versa)
    bad = FakeLayerNormLinear(zero_centered=zc, true_zero_centered=not zc, out=3 * H)
    with torch.no_grad():
        bad.layer_norm_weight.mul_(0.2)
    assert rt.fused_norm_linear_check(h, bad, bad(h), _CFG)['rel_err'] > 0.2
    # a different gain inside the module than the one read from layer_norm_weight
    gain = FakeLayerNormLinear(zero_centered=zc, out=3 * H)
    y = gain(h)
    with torch.no_grad():
        gain.layer_norm_weight.copy_(torch.rand(H) + 0.5)
    assert rt.fused_norm_linear_check(h, gain, y, _CFG)['rel_err'] > 0.05


def test_fused_norm_requires_layer_norm_weight():
    class NoGain(torch.nn.Module):  # LayerNormLinear-like module without a layer_norm_weight
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(H, H))
            self.normalization = 'RMSNorm'

    m = NoGain()
    h = torch.randn(S, 1, H)
    with pytest.raises(ValueError, match='layer_norm_weight'):
        rt.fused_norm_linear_check(h, m, torch.nn.functional.linear(h, m.weight), _CFG)
    with pytest.raises(ValueError, match='layer_norm_weight'):
        rt._norm_params(m, _CFG, fused=True)
    assert rt._norm_params(m, _CFG)[0] is m.weight  # standalone norms keep reading .weight


def test_recorder_les_first_layer_checks(cpu_gating):
    TopKRouter = cpu_gating
    torch.manual_seed(4)
    routers = [make_router(TopKRouter) for _ in range(2)]
    # a misread fused norm (reported zero_centered_gamma does not match the forward) is recorded as a large error
    dense = DenseMLP(zero_centered=False, true_zero_centered=True)
    with torch.no_grad():
        dense.linear_fc1.layer_norm_weight.mul_(0.2)
    model = Toy([Layer(dense, IdentityOp())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    rec = rt.RouteRecorder(model, les_k=2).attach()
    rec.arm()
    model(torch.randn(S, 1, H))
    out = rec.finish(None)
    assert out['densecheck']['kind'] == 'fused' and out['densecheck']['rel_err'] > 0.2
    rec.detach()
    # standalone pre-MLP norm on the dense layer: the MLP input is the real norm output, nothing to check
    model2 = Toy([Layer(DenseMLP(), FakeRMSNorm())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    rec2 = rt.RouteRecorder(model2, les_k=2).attach()
    rec2.arm()
    model2(torch.randn(S, 1, H))
    assert rec2.finish(None)['densecheck'] == {'kind': 'standalone'}
    rec2.detach()
    # LES needs a layer before the first MoE layer and adjacent MoE layers
    with pytest.raises(ValueError, match='no layer before'):
        rt.RouteRecorder(Toy([Layer(MoEMLP(r), FakeRMSNorm()) for r in routers]), les_k=2).attach()
    gap = Toy([Layer(DenseMLP(), IdentityOp()), Layer(MoEMLP(routers[0]), FakeRMSNorm()),
               Layer(DenseMLP(), IdentityOp()), Layer(MoEMLP(routers[1]), FakeRMSNorm())])
    with pytest.raises(ValueError, match='adjacent'):
        rt.RouteRecorder(gap, les_k=2).attach()
    rt.RouteRecorder(gap, les_k=0).attach().detach()  # without LES the layout is fine


# ---------------------------------------------------------------------------------------------
# CAPE (segment pool, token top-k inside it) and Oracle-MoE (per-token routing on a_t)
# ---------------------------------------------------------------------------------------------
def test_cape_pool_rows_and_subset_check():
    seg, P = 4, 3
    pool = torch.zeros(3, 1, E, dtype=torch.bool)
    pool[0, 0, [0, 1, 2]] = True
    pool[1, 0, [2, 3, 4]] = True
    pool[2, 0, [5, 6, 7]] = True
    rows = rt.cape_pool_rows(pool, seg)
    assert rows.shape == (12, E)
    assert torch.equal(rows[:4], pool[0, 0].expand(4, E)) and torch.equal(rows[8:], pool[2, 0].expand(4, E))
    assert torch.equal(rt.cape_pool_rows(pool[:, 0], seg), rows)
    with pytest.raises(RuntimeError, match='micro-batch 1'):
        rt.cape_pool_rows(pool.expand(3, 2, E), seg)
    sel = torch.tensor([[0, 1], [2, 1], [0, 2], [1, 0], [3, 4], [2, 4], [4, 3], [3, 2],
                        [5, 6], [7, 5], [6, 7], [5, 7]], dtype=torch.uint8)
    rt.pool_subset_check(sel, rows, P, 'ok')
    bad = sel.clone()
    bad[5, 1] = 0  # segment 1 pool is {2, 3, 4}
    with pytest.raises(AssertionError, match='row 5 uses expert'):
        rt.pool_subset_check(bad, rows, P)
    none = sel.clone()
    none[9] = NONE
    with pytest.raises(AssertionError, match='row 9 uses no routed expert'):
        rt.pool_subset_check(none, rows, P)
    with pytest.raises(AssertionError, match='expected 4'):
        rt.pool_subset_check(sel, rows, 4)


CAPE_SEG, CAPE_POOL = 8, 4


def make_cape_router(TopKRouter, layer_number):
    """A real TopKRouter subclass named CapeRouter: logits from the CPU gating, pool from the real
    ``get_cape_routing(layer_number)``, top-k of the sigmoid inside the pool (the stock routing on the
    pool-masked logits; real moe_utils function)."""
    from megatron.core.transformer.moe.cape import get_cape_routing
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    r = make_router(TopKRouter, 'CapeRouter')
    r.layer_number = layer_number
    r.config.moe_cape_pool_size = CAPE_POOL
    r.expert_bias = None

    def forward(self, input, padding_mask=None, input_ids=None, packed_seq_params=None):
        logits = torch.nn.functional.linear(input.float(), self.weight.float()).reshape(-1, E)
        routing = get_cape_routing(self.layer_number)
        rows = rt.cape_pool_rows(routing.pool, routing.segment_size)
        return topk_routing_with_score_function(logits.masked_fill(~rows, -1e4), K, score_function='sigmoid',
                                                fused=False)

    r.forward = types.MethodType(forward, r)
    return r


def _set_cape_pools(routers, n_rows, seed):
    """Real cape_pools on random stage logits; set_cape_routing for every CAPE layer."""
    cape = pytest.importorskip('megatron.core.transformer.moe.cape')
    g = torch.Generator().manual_seed(seed)
    stage_logits = torch.randn(n_rows, 1, len(routers), E, generator=g)
    pool = cape.cape_pools(stage_logits, CAPE_SEG, CAPE_POOL, 2, 0.75)
    cape.clear_cape_routing()
    for j, r in enumerate(routers):
        cape.set_cape_routing(r.layer_number, cape.CapeLayerRouting(stage_logits[:, :, j], pool[:, :, j], CAPE_SEG))
    return pool


def test_recorder_cape_router_pool_check(cpu_gating):
    TopKRouter = cpu_gating
    cape = pytest.importorskip('megatron.core.transformer.moe.cape')
    torch.manual_seed(4)
    routers = [make_cape_router(TopKRouter, n) for n in (2, 3)]
    model = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    rec = rt.RouteRecorder(model, les_k=4).attach()
    assert rec.kinds == ['CapeRouter', 'CapeRouter'] and rec.needs_layout == [True, True]
    assert rec.les_k == 0 and 'disabled' in rec.les_note
    pool = _set_cape_pools(routers, S, 0)
    rec.arm()
    model(torch.randn(S, 1, H))
    out = rec.finish(None)
    assert out['layout_checked'] == 2 and (out['sel'] != NONE).all()
    assert 'lcons_sum' not in out and 'selfcheck' not in out and 'pred' not in out
    for j in range(2):
        rows = rt.cape_pool_rows(pool[:, :, j], CAPE_SEG).numpy()
        assert rows[np.arange(S)[:, None], out['sel'][j].astype(np.int64)].all()
    # token choice varies inside a segment (no same-set rule): at least one segment has two sets
    keys = np.sort(out['sel'], -1)
    assert any(len({tuple(x) for x in keys[j, s0:s0 + CAPE_SEG]}) > 1 for j in range(2) for s0 in range(0, S, CAPE_SEG))
    # a router that picks an expert outside its segment pool is caught
    orig = routers[1].forward

    def broken(self, input, *a, **kw):
        probs, rmap = orig(input, *a, **kw)
        rmap, probs = rmap.clone(), probs.clone()
        row = 9
        out_pool = ~rt.cape_pool_rows(pool[:, :, 1], CAPE_SEG)[row]
        e_old = int(rmap[row].nonzero()[0])
        e_new = int((out_pool & ~rmap[row]).nonzero()[0])
        rmap[row, e_old], rmap[row, e_new] = False, True
        probs[row, e_new], probs[row, e_old] = probs[row, e_old], 0.0
        return probs, rmap

    routers[1].forward = types.MethodType(broken, routers[1])
    rec.arm()
    with pytest.raises(AssertionError, match='outside its segment pool'):
        model(torch.randn(S, 1, H))
    rec.detach()
    cape.clear_cape_routing()


def make_oracle_router(TopKRouter, cls_name='OracleCentroidRouter'):
    """A real TopKRouter subclass named like the Oracle routers whose forward calls ``self.gating`` (as
    TopKRouter.forward does) on a different input than the MoE input (stands in for a_t), then the stock
    sigmoid top-k without bias (Oracle B: no load balancing)."""
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    r = make_router(TopKRouter, cls_name)
    r.expert_bias = None
    r.a_t = None

    def forward(self, input, padding_mask=None, input_ids=None, packed_seq_params=None):
        a = torch.tanh(input) * 2.0 + 0.3  # not the MoE input: the logits cannot be recomputed from it
        logits = self.gating(a).reshape(-1, E)
        return topk_routing_with_score_function(logits, K, score_function='sigmoid', fused=False)

    r.forward = types.MethodType(forward, r)
    return r


@pytest.mark.parametrize('cls_name', ['OracleCentroidRouter', 'OracleLearnedRouter'])
def test_recorder_oracle_router(cpu_gating, cls_name):
    TopKRouter = cpu_gating
    torch.manual_seed(5)
    routers = [make_oracle_router(TopKRouter, cls_name) for _ in range(3)]
    model = Toy([Layer(DenseMLP(), IdentityOp())] + [Layer(MoEMLP(r), FakeRMSNorm()) for r in routers])
    rec = rt.RouteRecorder(model, les_k=4).attach()
    assert rec.needs_layout == [False] * 3 and rec.per_token == [True] * 3 and rec.token_router == [False] * 3
    assert rec.les_k == 0 and 'disabled' in rec.les_note
    assert all('gating' in vars(r) for r in routers)
    h = torch.randn(S, 1, H)
    rec.arm()
    model(h)
    out = rec.finish(None)
    assert out['layout_checked'] == 0 and (out['sel'] != NONE).all()
    _, acts = _inputs_per_layer(model, h)
    for i, r in enumerate(routers):
        a = torch.tanh(acts[i + 1]) * 2.0 + 0.3
        lg = torch.nn.functional.linear(a.float(), r.weight).reshape(-1, E)
        ref = rt.topk_select(lg, 'sigmoid', None, K)
        assert (np.sort(out['sel'][i], 1) == np.sort(ref.numpy(), 1)).all()
        assert (out['top1_b'][i] == ref[:, 0].numpy()).all()
        s, pairs, sw, top1 = rt.consistency_stats(rt.normalized_scores(lg, 'sigmoid'))
        assert out['lcons_sum'][i] == pytest.approx(s, rel=1e-6) and out['switch_g'][i] == sw
        assert (out['top1_g'][i] == top1.numpy()).all()
    assert min(out['selfcheck']) == 1.0 and out['normcheck'] == [None] * 3 and 'pred' not in out
    # unarmed forwards capture nothing; detach restores the class gating
    model(h)
    assert rec.buf is None
    rec.detach()
    assert not any('gating' in vars(r) for r in routers) and not any(r._forward_hooks for r in routers)
