# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""ReMoE router fine-tuning (ICML 2026, arXiv 2605.27081) — CPU tests (S2, baselines-2).

Runs on CPU (no TE): the pure loss terms against hand-computed values, the config validation,
a real TopKRouter with global-batch Quantile Balancing (the token_qb router, unfused path) on a
1-rank gloo group, the router-only freeze, the P_ref setup and the train-data skip:

    PYTHONPATH=<repo> python -m pytest tests/unit_tests/transformer/moe/test_remoe.py -q
"""
import math
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core.transformer.moe import remoe
from megatron.core.transformer.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    compute_normalized_router_scores,
)

E = 8


# ---------------------------------------------------------------------------------------------
# Hand-computed reference values (plain Python floats, paper Eq. 2, 5, 7, 9, 10, 11-12)
# ---------------------------------------------------------------------------------------------
def _kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q))


def _symkl(p, q):
    return 0.5 * (_kl(p, q) + _kl(q, p))


def _entropy(p):
    return -sum(a * math.log(a) for a in p)


P1 = [0.5, 0.25, 0.25]
P2 = [0.25, 0.5, 0.25]
P3 = [0.1, 0.3, 0.6]
U = [1 / 3, 1 / 3, 1 / 3]


def _logp(rows):
    """[T][E] probabilities -> [T, 1, E] log-probs (one batch row)."""
    return torch.tensor(rows, dtype=torch.float64).log().unsqueeze(1)


def _sel(ids, n=3):
    """list of per-position expert-id lists -> [T, 1, n] bool."""
    m = torch.zeros(len(ids), 1, n, dtype=torch.bool)
    for t, ks in enumerate(ids):
        for k in ks:
            m[t, 0, k] = True
    return m


def test_terms_hand_computed_top1_biased_selection():
    """T=3, top-1. The selection E_t is the biased one (1, 2, 0), not argmax P (0, 1, 2):
    the reuse mass must read P_t at the *routed* experts of t-1."""
    logp = _logp([P1, P2, P3])
    ref = _logp([U, U, U])
    sel = _sel([[1], [2], [0]])
    out = remoe.remoe_terms(logp, ref, sel, topk=1, lags=[1, 2], window=3)

    kl = (_kl(P1, U) + _kl(P2, U) + _kl(P3, U)) / 3
    rho = (P2[1] + P3[2]) / 2  # m_2 = P2[E_1={1}], m_3 = P3[E_2={2}]
    rho_unbiased = (P2[0] + P3[1]) / 2
    smooth = (_symkl(P2, P1) + _symkl(P3, P2)) / 2
    lag = (0.5 * _symkl(P2, P1) + 0.5 * (_symkl(P3, P2) + _symkl(P3, P1))) / 2
    pbar = [(a + b + c) / 3 for a, b, c in zip(P1, P2, P3)]
    eor = (0 + 0) / 2  # E: {1} -> {2} -> {0}, no overlap

    torch.testing.assert_close(out["kl"].item(), kl, rtol=1e-12, atol=0)
    torch.testing.assert_close(out["reuse"].item(), -math.log(rho + 1e-8), rtol=1e-12, atol=0)
    assert abs(out["reuse"].item() + math.log(rho_unbiased + 1e-8)) > 0.1
    torch.testing.assert_close(out["smooth"].item(), smooth, rtol=1e-12, atol=0)
    torch.testing.assert_close(out["lag"].item(), lag, rtol=1e-12, atol=0)
    torch.testing.assert_close(out["ws"].item(), _entropy(pbar), rtol=1e-12, atol=0)
    assert out["eor"].item() == eor


def test_terms_hand_computed_top2_and_eor():
    """top-2: m_t = (1/K) * sum of P_t over the two experts routed at t-1; EOR = |E_t & E_t-1|/K."""
    logp = _logp([P1, P2, P3])
    sel = _sel([[0, 1], [1, 2], [1, 2]])
    out = remoe.remoe_terms(logp, None, sel, topk=2, lags=[1], window=2)
    rho = ((P2[0] + P2[1]) / 2 + (P3[1] + P3[2]) / 2) / 2
    torch.testing.assert_close(out["reuse"].item(), -math.log(rho + 1e-8), rtol=1e-12, atol=0)
    torch.testing.assert_close(out["eor"].item(), (0.5 + 1.0) / 2, rtol=1e-12, atol=0)
    assert out["kl"].item() == 0  # no reference -> Trust term skipped
    # lag with D={1} equals smooth; WS with W=2: one window (positions 1, 2), T=3 -> n=1
    torch.testing.assert_close(out["lag"], out["smooth"])
    pbar = [(a + b) / 2 for a, b in zip(P1, P2)]
    torch.testing.assert_close(out["ws"].item(), _entropy(pbar), rtol=1e-12, atol=0)


def test_terms_document_boundary_masking():
    """doc ids (0, 0, 1): the pair (2, 3) and every lag into document 0 are dropped; the
    paper's (T-1) becomes the valid adjacent-pair count (1); a WS window across the boundary is
    dropped. Trust-KL still uses all three tokens."""
    logp = _logp([P1, P2, P3])
    ref = _logp([U, U, U])
    sel = _sel([[1], [2], [0]])
    doc = torch.tensor([[0], [0], [1]])
    out = remoe.remoe_terms(logp, ref, sel, topk=1, lags=[1, 2], window=3, doc_ids=doc)
    torch.testing.assert_close(
        out["kl"].item(), (_kl(P1, U) + _kl(P2, U) + _kl(P3, U)) / 3, rtol=1e-12, atol=0
    )
    torch.testing.assert_close(out["reuse"].item(), -math.log(P2[1] + 1e-8), rtol=1e-12, atol=0)
    torch.testing.assert_close(out["smooth"].item(), _symkl(P2, P1), rtol=1e-12, atol=0)
    torch.testing.assert_close(out["lag"].item(), 0.5 * _symkl(P2, P1), rtol=1e-12, atol=0)
    assert out["ws"].item() == 0  # the only W=3 window crosses the boundary
    out2 = remoe.remoe_terms(logp, ref, sel, topk=1, lags=[1, 2], window=2, doc_ids=doc)
    pbar = [(a + b) / 2 for a, b in zip(P1, P2)]
    torch.testing.assert_close(out2["ws"].item(), _entropy(pbar), rtol=1e-12, atol=0)


def test_terms_rows_averaged_and_padding():
    """Two rows: every term is the mean of the per-row values; padding drops tokens."""
    a = _logp([P1, P2, P3])
    b = _logp([P3, P1, P2])
    logp = torch.cat([a, b], dim=1)
    sel = torch.cat([_sel([[1], [2], [0]]), _sel([[0], [0], [1]])], dim=1)
    both = remoe.remoe_terms(logp, None, sel, topk=1, lags=[1, 2], window=3)
    ra = remoe.remoe_terms(a, None, sel[:, :1], topk=1, lags=[1, 2], window=3)
    rb = remoe.remoe_terms(b, None, sel[:, 1:], topk=1, lags=[1, 2], window=3)
    for k in ("reuse", "smooth", "lag", "ws", "eor"):
        torch.testing.assert_close(both[k], (ra[k] + rb[k]) / 2)
    # padding the last token of row a == dropping it
    valid = torch.ones(3, 2, dtype=torch.bool)
    valid[2, 0] = False
    padded = remoe.remoe_terms(logp[:, :1], None, sel[:, :1], topk=1, lags=[1], window=2,
                               valid=valid[:, :1])
    short = remoe.remoe_terms(logp[:2, :1], None, sel[:2, :1], topk=1, lags=[1], window=2)
    for k in ("reuse", "smooth", "lag", "ws"):
        torch.testing.assert_close(padded[k], short[k])


def test_gradient_directions():
    """Reuse is one-way (no gradient to P at t = 1, the previous step only supplies the
    stop-gradient set); Smooth reaches both P_t and P_{t-1}; Trust never reaches P_ref."""
    torch.manual_seed(0)
    z = torch.randn(4, 1, E, dtype=torch.float64, requires_grad=True)
    zr = torch.randn(4, 1, E, dtype=torch.float64, requires_grad=True)
    logp = remoe.routing_log_probs(z, "softmax")
    sel = torch.zeros(4, 1, E, dtype=torch.bool)
    sel[:, 0, :2] = True
    out = remoe.remoe_terms(logp, remoe.routing_log_probs(zr, "softmax"), sel, topk=2,
                            lags=[1], window=4)
    (g_reuse,) = torch.autograd.grad(out["reuse"], z, retain_graph=True)
    assert g_reuse[0].abs().sum() == 0 and g_reuse[1:].abs().sum() > 0
    (g_s,) = torch.autograd.grad(out["smooth"], z, retain_graph=True)
    assert all(g_s[t].abs().sum() > 0 for t in range(4))
    out["kl"].backward()
    assert zr.grad is None or zr.grad.abs().sum() == 0


@pytest.mark.parametrize("score_function", ["sigmoid", "softmax"])
def test_routing_log_probs_match_normalized_scores(score_function):
    x = torch.randn(5, 3, E) * 4
    torch.testing.assert_close(
        remoe.routing_log_probs(x, score_function).exp(),
        compute_normalized_router_scores(x, score_function),
    )


def test_document_ids_and_helpers():
    toks = torch.tensor([[5, 9, 7, 8, 9, 9, 3]])
    assert remoe.document_ids(toks, 9).tolist() == [[0, 0, 1, 1, 1, 2, 3]]
    assert remoe.parse_lags("16, 1,2,4,8,2") == [1, 2, 4, 8, 16]
    with pytest.raises(ValueError):
        remoe.parse_lags("0,1")
    assert remoe.warmup_alpha(0, 400) == 0 and remoe.warmup_alpha(200, 400) == 0.5
    assert remoe.warmup_alpha(800, 400) == 1 and remoe.warmup_alpha(3, 0) == 1
    with pytest.raises(RuntimeError, match="EOD id"):
        remoe.set_microbatch_tokens(toks, None)
    remoe.set_microbatch_tokens(None, None)  # clearing needs no EOD id
    assert remoe.get_microbatch_doc_ids() is None
    ids = torch.tensor([[1, 3], [-1, 0]])
    assert remoe.routing_map_to_mask(ids, 4).tolist() == [
        [False, True, False, True], [True, False, False, False]
    ]


def test_layer_loss_weights_and_warmups():
    t = {k: torch.tensor(v) for k, v in
         dict(kl=1.0, reuse=2.0, smooth=3.0, lag=4.0, ws=5.0).items()}
    v = remoe.remoe_layer_loss(t, lambda_kl=0.45, lambda_reuse=0.2, lambda_smooth=0.05,
                               lambda_lag=0.05, lambda_ws=0.01, alpha_reuse=0.5, alpha_loc=0.25)
    torch.testing.assert_close(
        v.item(), 0.45 + 0.5 * 0.2 * 2 + 0.25 * (0.05 * 3 + 0.05 * 4 + 0.01 * 5)
    )


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------
def _cfg(**kw):
    from megatron.core.transformer.transformer_config import TransformerConfig

    base = dict(
        num_layers=3, hidden_size=16, num_attention_heads=4, num_moe_experts=E,
        moe_ffn_hidden_size=16, use_cpu_initialization=True, moe_router_topk=2,
        moe_router_dtype="fp32", add_bias_linear=False, moe_layer_freq=[0, 1, 1],
        moe_router_load_balancing_type="quantile_balancing",
        moe_router_quantile_balancing_estimation_scope="global_batch",
        moe_router_qb_num_bins=100, moe_aux_loss_coeff=0.0, moe_router_score_function="sigmoid",
    )
    base.update(kw)
    return TransformerConfig(**base)


PAPER = dict(moe_remoe_lambda_kl=0.45, moe_remoe_lambda_reuse=0.2, moe_remoe_lambda_smooth=0.05,
             moe_remoe_lambda_lag=0.05, moe_remoe_lambda_ws=0.01)


def test_config_defaults_and_enabled():
    c = _cfg()
    assert not c.moe_remoe_enabled and not c.freeze_all_but_router
    assert c.moe_remoe_lags == "1,2,4,8,16" and c.moe_remoe_window == 16
    assert c.moe_remoe_reuse_warmup_steps == 400 and c.moe_remoe_loc_warmup_steps == 800
    assert _cfg(**PAPER).moe_remoe_enabled
    assert _cfg(moe_remoe_track_metrics=True).moe_remoe_enabled
    assert not _cfg(freeze_all_but_router=True).moe_remoe_enabled


@pytest.mark.parametrize(
    "bad, match",
    [
        (dict(moe_remoe_lambda_reuse=-0.1), "must be >= 0"),
        (dict(moe_remoe_lags="0,1"), "positive integers"),
        (dict(moe_remoe_window=0), "window"),
        (dict(overlap_moe_expert_parallel_comm=True), "overlap_moe_expert_parallel_comm"),
        (dict(cuda_graph_impl="transformer_engine", cuda_graph_modules=["attn"]), "CUDA graphs"),
        (dict(moe_num_hash_layers=1), "hash routing"),
        (dict(moe_expert_capacity_factor=1.0), "token dropping"),
    ],
)
def test_config_rejects(bad, match):
    kw = dict(PAPER)
    kw.update(bad)
    with pytest.raises(ValueError, match=match):
        _cfg(**kw)


def test_metric_names_tracked_only_when_enabled():
    from megatron.training.training import REMOE_METRIC_NAMES, _moe_loss_metric_names

    assert not set(REMOE_METRIC_NAMES) & set(_moe_loss_metric_names(_cfg()))
    assert set(REMOE_METRIC_NAMES) <= set(_moe_loss_metric_names(_cfg(**PAPER)))


# ---------------------------------------------------------------------------------------------
# TopKRouter (global-batch QB, unfused) on a 1-rank gloo group, CPU buffers
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def cpu_model_parallel(monkeypatch):
    from megatron.core import parallel_state as ps
    from megatron.core.transformer.moe.moe_logging import destroy_moe_metrics_tracker

    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    path = tempfile.mktemp()
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=0, world_size=1)
    ps.initialize_model_parallel(1, 1)
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0))
    remoe.set_microbatch_doc_ids(None)
    remoe.set_train_step(10_000)  # warmups done unless a test sets the step
    yield
    remoe.set_microbatch_doc_ids(None)
    remoe.set_train_step(0)
    destroy_moe_metrics_tracker()
    MoEAuxLossAutoScaler.main_loss_backward_scale = None
    ps.destroy_model_parallel()
    dist.destroy_process_group()


S_, B_, H_ = 13, 3, 16
NUM_MOE = 2  # moe_layer_freq [0, 1, 1]
EOD = 99


def _router(weight=None, bias=None, snapshot=True, **kw):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.router import TopKRouter

    r = TopKRouter(_cfg(**kw), pg_collection=ProcessGroupCollection.use_mpu_process_groups())
    r.set_layer_number(2)
    if weight is not None:
        with torch.no_grad():
            r.weight.copy_(weight)
    if bias is not None:
        r.expert_bias.copy_(bias)
    if snapshot:
        r.snapshot_remoe_reference()
    return r.train()


def _setup(seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(E, H_, generator=g) * 0.5
    b = torch.randn(E, generator=g) * 0.05
    x0 = torch.randn(S_, B_, H_, generator=g)
    probe = torch.randn(S_ * B_, E, generator=g)
    tokens = torch.randint(0, 50, (B_, S_), generator=g)
    tokens[0, 4] = EOD
    tokens[1, 7] = EOD
    tokens[1, 8] = EOD
    return w, b, x0, probe, tokens


def _run(router, x0, probe):
    x = x0.clone().requires_grad_(True)
    probs, rmap = router(x)
    (probs * probe).sum().backward()
    return probs.detach(), rmap, router.weight.grad.clone(), x.grad.clone()


def _ref_router_loss(w, w_ref, x, bias, tokens, lam, step=10_000, topk=2):
    """Independent re-derivation: logits -> normalized sigmoid, E_t = top-k of
    sigmoid(z) + expert_bias (QB score space), document ids from the tokens."""
    z = torch.einsum("sbh,eh->sbe", x.float(), w)
    zr = torch.einsum("sbh,eh->sbe", x.float(), w_ref)
    s = torch.sigmoid(z)
    p = s / s.sum(-1, keepdim=True)
    sr = torch.sigmoid(zr)
    pr = sr / sr.sum(-1, keepdim=True)
    idx = (s + bias).topk(topk, dim=-1).indices
    sel = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, idx, True)
    doc = remoe.document_ids(tokens, EOD).t()
    out = remoe.remoe_terms(p.log(), pr.log(), sel, topk=topk, lags=[1, 2, 4, 8, 16], window=16,
                            doc_ids=doc)
    loss = remoe.remoe_layer_loss(
        out, lambda_kl=lam["moe_remoe_lambda_kl"], lambda_reuse=lam["moe_remoe_lambda_reuse"],
        lambda_smooth=lam["moe_remoe_lambda_smooth"], lambda_lag=lam["moe_remoe_lambda_lag"],
        lambda_ws=lam["moe_remoe_lambda_ws"], alpha_reuse=remoe.warmup_alpha(step, 400),
        alpha_loc=remoe.warmup_alpha(step, 800),
    )
    return loss, out, sel


def test_router_kl_zero_at_snapshot_and_ref_not_in_state_dict(cpu_model_parallel):
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    w, b, x0, _, tokens = _setup()
    r = _router(w, b, **PAPER)
    remoe.set_microbatch_tokens(tokens, EOD)
    r(x0)
    vals = get_moe_metrics_tracker().metrics["remoe_kl"].values
    assert vals[1] == 0  # P == P_ref exactly right after the snapshot
    sd = r.state_dict()
    assert not any("remoe" in k for k in sd), list(sd)
    assert r.remoe_ref_weight.dtype == torch.float32
    assert r.remoe_ref_weight.data_ptr() != r.weight.data_ptr()


def test_router_forward_unchanged_and_grad_equals_reference(cpu_model_parallel):
    """Full paper loss: probs / routing_map bitwise equal to the plain router; the grad
    difference equals autograd of (1/num_moe_layers) * reference loss for the router weight and
    the input hidden states. The reference is computed with a perturbed router (P != P_ref) and
    the biased QB selection as E_{t-1}."""
    w, b, x0, probe, tokens = _setup()
    w_ref = w + 0.3 * torch.randn_like(w)
    remoe.set_microbatch_tokens(tokens, EOD)
    p0, m0, gw0, gx0 = _run(_router(w, b, snapshot=False), x0, probe)
    r1 = _router(w_ref, b, **PAPER)  # snapshot the reference gate, then move the gate
    with torch.no_grad():
        r1.weight.copy_(w)
    p1, m1, gw1, gx1 = _run(r1, x0, probe)
    assert torch.equal(p0, p1) and torch.equal(m0, m1)

    wr = w.clone().requires_grad_(True)
    xr = x0.clone().requires_grad_(True)
    loss, out, sel = _ref_router_loss(wr, w_ref, xr, b, tokens, PAPER)
    assert torch.equal(sel.reshape(-1, E), m1)  # E_t is the router's actual (biased) selection
    assert out["kl"] > 0
    (loss / NUM_MOE).backward()
    assert wr.grad.abs().sum() > 0 and xr.grad.abs().sum() > 0
    torch.testing.assert_close(gw1 - gw0, wr.grad, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(gx1 - gx0, xr.grad, rtol=1e-4, atol=1e-6)


def test_router_reuse_uses_biased_selection(cpu_model_parallel):
    """A large expert_bias on expert 0 makes the selection differ from the unbiased top-k;
    the logged reuse term matches the biased selection, not the unbiased one."""
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    w, _, x0, _, tokens = _setup(3)
    bias = torch.zeros(E)
    bias[0] = 5.0
    r = _router(w, bias, **PAPER)
    remoe.set_microbatch_tokens(tokens, EOD)
    _, rmap = r(x0)
    assert rmap.reshape(S_, B_, E)[..., 0].all()  # expert 0 always routed
    logged = get_moe_metrics_tracker().metrics["remoe_reuse"].values[1]
    _, out_b, _ = _ref_router_loss(w, w, x0, bias, tokens, PAPER)
    _, out_u, sel_u = _ref_router_loss(w, w, x0, torch.zeros(E), tokens, PAPER)
    assert not torch.equal(sel_u.reshape(-1, E), rmap)
    torch.testing.assert_close(logged, out_b["reuse"].float())
    assert abs(logged - out_u["reuse"]) > 1e-3


def test_router_warmup_follows_train_step(cpu_model_parallel):
    """At step 200: alpha_reuse 0.5, alpha_loc 0.25 (warmups 400 / 800); remoe_loss logs it."""
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    w, b, x0, _, tokens = _setup(4)
    w_ref = w + 0.2 * torch.randn_like(w)
    r = _router(w_ref, b, **PAPER)
    with torch.no_grad():
        r.weight.copy_(w)
    remoe.set_microbatch_tokens(tokens, EOD)
    remoe.set_train_step(200)
    r(x0)
    logged = get_moe_metrics_tracker().metrics["remoe_loss"].values[1]
    ref, _, _ = _ref_router_loss(w, w_ref, x0, b, tokens, PAPER, step=200)
    torch.testing.assert_close(logged, ref.float())


def test_router_track_only_does_not_change_grads(cpu_model_parallel):
    """CE-only control: all lambdas 0 + track_metrics -> metrics logged, grads bitwise equal
    to the plain router."""
    from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker

    w, b, x0, probe, tokens = _setup(5)
    remoe.set_microbatch_tokens(tokens, EOD)
    base = _run(_router(w, b, snapshot=False), x0, probe)
    tracked = _run(_router(w, b, moe_remoe_track_metrics=True), x0, probe)
    for a, c in zip(base, tracked):
        assert torch.equal(a, c)
    m = get_moe_metrics_tracker().metrics
    assert m["remoe_eor"].values[1] > 0 and m["remoe_loss"].values[1] == 0


def test_router_requires_doc_context_and_matching_shape(cpu_model_parallel):
    w, b, x0, _, tokens = _setup(6)
    r = _router(w, b, **PAPER)
    with pytest.raises(RuntimeError, match="no document ids"):
        r(x0)
    remoe.set_microbatch_tokens(tokens[:, :-1], EOD)
    with pytest.raises(RuntimeError, match="stale or mismatched"):
        r(x0)
    r2 = _router(w, b, snapshot=False, **PAPER)
    remoe.set_microbatch_tokens(tokens, EOD)
    with pytest.raises(RuntimeError, match="reference gate not set"):
        r2(x0)
    # no masking -> no context needed
    r3 = _router(w, b, moe_remoe_mask_doc_boundaries=False, **PAPER)
    remoe.set_microbatch_doc_ids(None)
    r3(x0)


def test_router_no_loss_in_eval_or_no_grad(cpu_model_parallel, monkeypatch):
    from megatron.core.transformer.moe import router as router_mod

    w, b, x0, _, _ = _setup(7)
    called = []
    monkeypatch.setattr(router_mod, "remoe_terms", lambda *a, **k: called.append(1))
    r = _router(w, b, **PAPER)
    with torch.no_grad():
        r(x0)
    r.eval()
    r(x0)
    assert not called


# ---------------------------------------------------------------------------------------------
# Router-only freeze, frozen QB bias, P_ref setup
# ---------------------------------------------------------------------------------------------
class _TinyMoE(torch.nn.Module):
    """embedding -> TopKRouter + a 'expert' linear + output: enough to check the freeze."""

    def __init__(self, router):
        super().__init__()
        self.embed = torch.nn.Linear(H_, H_)
        self.router = router
        self.expert = torch.nn.Linear(H_, H_)
        self.head = torch.nn.Linear(H_, 4)

    def forward(self, x):
        h = self.embed(x)
        probs, _ = self.router(h)
        y = self.expert(h) * probs.reshape(S_, B_, E).sum(-1, keepdim=True)
        return self.head(y).sum()


def test_freeze_all_but_router_grads_and_frozen_qb_bias(cpu_model_parallel):
    from megatron.core.distributed.finalize_model_grads import (
        _update_router_expert_bias_with_quantile,
    )
    from megatron.training.training import _freeze_all_but_router

    w, b, x0, _, tokens = _setup(8)
    cfg_kw = dict(PAPER, freeze_all_but_router=True)
    model = _TinyMoE(_router(w, b, **cfg_kw)).train()
    _freeze_all_but_router([model])
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["router.weight"]
    assert model.router.frozen_expert_bias

    remoe.set_microbatch_tokens(tokens, EOD)
    bias_before = model.router.expert_bias.clone()
    params_before = {n: p.detach().clone() for n, p in model.named_parameters()}
    loss = model(x0)
    loss.backward()
    assert model.router.weight.grad is not None and model.router.weight.grad.abs().sum() > 0
    for n, p in model.named_parameters():
        if n != "router.weight":
            assert p.grad is None, n
    assert model.router.qb_histogram.sum() == 0  # no K3 histogram accumulation
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    opt.step()
    _update_router_expert_bias_with_quantile([model], model.router.config)
    assert torch.equal(model.router.expert_bias, bias_before)
    for n, p in model.named_parameters():
        same = torch.equal(p.detach(), params_before[n])
        assert same == (n != "router.weight"), n

    # Control (not vacuous): the same step without the freeze moves the QB bias.
    ctrl = _TinyMoE(_router(w, b, **PAPER)).train()
    ctrl(x0).backward()
    assert ctrl.router.qb_histogram.sum() > 0
    _update_router_expert_bias_with_quantile([ctrl], ctrl.router.config)
    assert not torch.equal(ctrl.router.expert_bias, bias_before)


def test_freeze_all_but_router_rejects_model_without_router():
    from megatron.training.training import _freeze_all_but_router

    with pytest.raises(RuntimeError, match="no router parameters"):
        _freeze_all_but_router([torch.nn.Linear(2, 2)])


def test_setup_remoe_reference(cpu_model_parallel):
    from megatron.training.training import _setup_remoe_reference

    w, b, *_ = _setup(9)
    r = _router(w, b, snapshot=False, **PAPER)
    with pytest.raises(RuntimeError, match="must start from the pretrained checkpoint"):
        _setup_remoe_reference([r], SimpleNamespace(effective_finetune=False, iteration=0))
    with pytest.raises(RuntimeError, match="Resuming"):
        _setup_remoe_reference([r], SimpleNamespace(effective_finetune=True, iteration=5))
    assert r.remoe_ref_weight is None
    assert _setup_remoe_reference([r], SimpleNamespace(effective_finetune=True, iteration=0)) == 1
    assert torch.equal(r.remoe_ref_weight, w)
    plain = _router(w, b, snapshot=False)
    assert _setup_remoe_reference([plain], SimpleNamespace(effective_finetune=False,
                                                           iteration=7)) == 0


# ---------------------------------------------------------------------------------------------
# Train-data skip (dataset target size and sampler start)
# ---------------------------------------------------------------------------------------------
def test_train_data_skip_num_samples_and_loader_offset(monkeypatch):
    from megatron.training import training as T
    from megatron.training.config import TrainingConfig, ValidationConfig

    train = TrainingConfig(train_iters=2000, global_batch_size=8, train_data_skip_samples=12207104)
    val = ValidationConfig(eval_iters=0, eval_interval=1000)
    n_train, _, _ = T.calculate_train_valid_test_num_samples(train, val, iteration=0)
    assert n_train == 12207104 + 16000
    base = TrainingConfig(train_iters=2000, global_batch_size=8)
    assert T.calculate_train_valid_test_num_samples(base, val, iteration=0)[0] == 16000
    with pytest.raises(ValueError, match="phase transitions"):
        T.calculate_train_valid_test_num_samples(
            TrainingConfig(train_iters=2000, global_batch_size=8, train_samples=16000,
                           train_data_skip_samples=5, phase_transition_iterations=[1000]),
            val, iteration=0)

    seen = {}
    cfg = SimpleNamespace(train=train, validation=val)
    state = SimpleNamespace(iteration=37, consumed_train_samples=37 * 8, consumed_valid_samples=8)
    monkeypatch.setattr(T, "get_run_config", lambda: cfg)
    monkeypatch.setattr(T, "get_train_state", lambda: state)
    monkeypatch.setattr(T, "build_train_valid_test_datasets", lambda p: ("tr", None, None))
    monkeypatch.setattr(T.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(T, "broadcast_data_flags", lambda **k: None)

    def loader(ds, consumed):
        seen.setdefault(ds, consumed)
        return None if ds is None else object()

    monkeypatch.setattr(T, "build_pretraining_data_loader", loader)
    T.build_train_valid_test_data_loaders(lambda n: None)
    assert seen["tr"] == 12207104 + 37 * 8
