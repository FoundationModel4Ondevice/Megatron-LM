# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""ChunkTopKRouter (B2) on one GPU: GPUS=1 research/runs/tools/gtest.sh python -m pytest <this> -q.

The router gate moves its weights to CUDA and Utils initializes NCCL, so these do not run on CPU.
The CPU side (placeholder gradient cut, config validation) is in test_chunk_router.py.
"""
from typing import cast

import pytest
import torch

import megatron.core.transformer.moe.router as router_mod
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.transformer.moe.chunk_router import ChunkTopKRouter, pool_anchor_logits
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.moe_logging import get_expert_load_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils

S, H, E, K = 64, 16, 8, 2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (gtest.sh)")


def _config(C=None, pooling="last", aux=1e-2, z=1e-3, shared=None, **kw):
    return TransformerConfig(
        num_layers=1,
        hidden_size=H,
        num_attention_heads=4,
        num_moe_experts=E,
        moe_ffn_hidden_size=16,
        moe_shared_expert_intermediate_size=shared,
        use_cpu_initialization=True,
        moe_router_load_balancing_type="global_aux_loss",
        moe_router_topk=K,
        moe_aux_loss_coeff=aux,
        moe_z_loss_coeff=z,
        moe_router_dtype="fp32",
        moe_token_dispatcher_type="alltoall",
        add_bias_linear=False,
        moe_chunk_size=C,
        moe_chunk_pooling=pooling,
        **kw,
    )


def _layer(config):
    submodules = get_submodules(
        get_gpt_layer_local_submodules(num_experts=E, moe_grouped_gemm=False).mlp
    )
    assert isinstance(submodules, MoESubmodules)
    return MoELayer(config, submodules, layer_number=1).cuda().train()


def _x(B, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(S, B, H, device="cuda", generator=g)


class _Spy:
    """Records the aux-loss and z-loss values the router computes."""

    def __init__(self, monkeypatch):
        self.aux, self.z = [], []
        orig_aux, orig_z = router_mod.switch_load_balancing_loss_func, router_mod.z_loss_func

        def aux(*a, **k):
            out = orig_aux(*a, **k)
            self.aux.append(out.detach().clone())
            return out

        def z(*a, **k):
            out = orig_z(*a, **k)
            self.z.append(out.detach().clone())
            return out

        monkeypatch.setattr(router_mod, "switch_load_balancing_loss_func", aux)
        monkeypatch.setattr(router_mod, "z_loss_func", z)

    def pop(self):
        assert len(self.aux) == 1 and len(self.z) == 1, (len(self.aux), len(self.z))
        out = (self.aux[0], self.z[0])
        self.aux, self.z = [], []
        return out


class TestChunkTopKRouter:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    def teardown_method(self, method):
        MoEAuxLossAutoScaler.main_loss_backward_scale = None
        Utils.destroy_model_parallel()

    def test_moe_layer_picks_chunk_router(self):
        assert isinstance(_layer(_config(16, "mean")).router, ChunkTopKRouter)
        assert type(_layer(_config(None)).router) is TopKRouter

    @pytest.mark.parametrize("C,pooling", [(16, "mean"), (16, "last"), (1, "last")])
    def test_shared_only_rows_excluded_from_aux(self, monkeypatch, C, pooling):
        """global aux loss and z-loss == stock routing on the pooled logits of the routed rows only
        (rows >= C). Counting the shared-only rows would change both (z-loss: each zero row adds
        (ln E)^2; aux: extra tokens)."""
        spy = _Spy(monkeypatch)
        B = 3
        router = cast(ChunkTopKRouter, _layer(_config(C, pooling)).router)
        x = _x(B)
        router(x)
        aux_c, z_c = spy.pop()

        stock = cast(TopKRouter, _layer(_config(None)).router)
        stock.weight.data.copy_(router.weight.data)
        with torch.no_grad():
            raw = x @ router.weight.t().float()
        pooled, shared = pool_anchor_logits(raw, C, 0, pooling)
        assert shared[:C].all() and not shared[C:].any()
        stock.routing(pooled[C:].contiguous())
        aux_ref, z_ref = spy.pop()
        torch.testing.assert_close(aux_c, aux_ref)
        torch.testing.assert_close(z_c, z_ref)

        if pooling == "last" and C > 1:
            # perturbing the inputs nobody legitimately reads (0..C-2) changes nothing
            router.reset_global_aux_loss_tracker()
            y = x.clone()
            y[: C - 1] += 5 * torch.randn_like(y[: C - 1])
            router(y)
            aux_p, z_p = spy.pop()
            assert torch.equal(aux_p, aux_c) and torch.equal(z_p, z_c)

    @pytest.mark.parametrize("C,pooling", [(16, "mean"), (1, "last")])
    def test_shared_only_rows_zero_output(self, C, pooling):
        """Routed output of shared-only rows is exactly 0 and sends no gradient anywhere."""
        layer = _layer(_config(C, pooling, aux=0.0, z=0.0))
        B = 2
        x = _x(B, seed=1).requires_grad_(True)
        out, _ = layer(x)
        assert torch.equal(out[:C], torch.zeros_like(out[:C]))
        assert out[C:].abs().amax(dim=-1).gt(0).all()  # routed rows produce output
        (out[:C] * torch.randn_like(out[:C])).sum().backward()
        assert torch.equal(x.grad, torch.zeros_like(x.grad))
        for name, p in layer.named_parameters():
            assert p.grad is None or torch.equal(p.grad, torch.zeros_like(p.grad)), name

    def test_shared_only_rows_probs_and_round_robin(self):
        router = _layer(_config(16, "mean")).router
        B = 2
        probs, routing_map = router(_x(B))
        so = slice(0, 16 * B)  # rows s * B + b with s < 16
        assert torch.equal(probs[so], torch.zeros_like(probs[so]))
        assert routing_map[so].sum(1).eq(K).all()
        assert routing_map[so].sum(0).max() - routing_map[so].sum(0).min() <= 1  # spread evenly
        assert probs[16 * B :].gt(0).sum(1).eq(K).all()

    @pytest.mark.parametrize("C,pooling", [(16, "mean"), (16, "last"), (1, "last")])
    def test_batch_columns_independent_and_match_reference(self, C, pooling):
        """[S, B, H] pooling runs over S per column: a B=3 call equals three B=1 calls and an
        explicit per-(t, b) reference (catches S/B mix-ups in the flatten)."""
        router = _layer(_config(C, pooling)).router
        B = 3
        x = _x(B, seed=2)
        x[:, 1] *= -2.0
        x[:, 2] = x[:, 2].flip(0)
        probs, rmap = router(x)
        probs, rmap = probs.view(S, B, E), rmap.view(S, B, E)
        W = router.weight.detach().float()
        for b in range(B):
            p_b, m_b = router(x[:, b : b + 1].contiguous())
            torch.testing.assert_close(probs[:, b], p_b.view(S, E))
            # routed rows only: the round-robin experts of shared-only rows follow the flat row index
            assert torch.equal(rmap[C:, b], m_b.view(S, E)[C:])
            for t in range(C, S):
                c = t // C
                window = x[c * C - 1 : c * C, b] if pooling == "last" else x[(c - 1) * C : c * C, b]
                logits = window.float().mean(0) @ W.t()
                scores = torch.softmax(logits, -1)
                top = scores.topk(K).indices
                assert set(rmap[t, b].nonzero().flatten().tolist()) == set(top.tolist()), (t, b)
                # stock softmax (no pre-softmax): renormalized over the chosen experts
                ref = torch.softmax(logits[top], -1)
                torch.testing.assert_close(probs[t, b, top], ref, rtol=1e-4, atol=1e-6)

    def test_router_level_gradient_on_raw_logits(self, monkeypatch):
        """With aux + z-loss on, the raw gate logits of the first chunk get only the legitimate
        gradient: 'mean' -> equal for all 16 positions (chunk 1 reads each with weight 1/16; the
        placeholder would add extra to position 0); 'last' -> exactly 0 on positions 0..14."""
        captured = {}
        orig = router_mod.router_gating_linear

        def gating(*a, **k):
            out = orig(*a, **k)
            out.retain_grad()
            captured["raw"] = out
            return out

        monkeypatch.setattr(router_mod, "router_gating_linear", gating)
        B = 2
        for pooling in ("mean", "last"):
            router = _layer(_config(16, pooling)).router
            probs, _ = router(_x(B, seed=3))
            (probs * torch.randn_like(probs)).sum().backward()
            g = captured["raw"].grad  # [S, B, E]
            if pooling == "mean":
                assert g[0].abs().max() > 0
                torch.testing.assert_close(g[:16], g[:1].expand(16, B, E), rtol=1e-5, atol=1e-9)
            else:
                assert torch.equal(g[:15], torch.zeros_like(g[:15]))
                assert g[15].abs().max() > 0

    def test_expert_load_metric_excludes_shared_only(self, monkeypatch):
        recorded = []
        tracker = get_expert_load_tracker()
        monkeypatch.setattr(tracker, "record", lambda counts, group=None: recorded.append(counts))
        router = _layer(_config(16, "mean", moe_log_expert_load=True)).router
        B = 2
        router(_x(B))
        assert len(recorded) == 1
        assert int(recorded[0].sum()) == (S - 16) * B * K
