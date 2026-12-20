# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import pytest
import torch

from megatron.core.transformer.moe.stepped import hard_mask_st, soft_topk


@pytest.mark.parametrize("shape", [(7, 64), (3, 5, 18, 64)])
def test_soft_topk_sum_and_range(shape):
    torch.manual_seed(0)
    lam = soft_topk(torch.randn(*shape), k=4)
    assert lam.shape == torch.Size(shape) and lam.dtype == torch.float32
    assert lam.min() >= 0 and lam.max() <= 1 + 1e-6
    assert torch.allclose(lam.sum(-1), torch.full(shape[:-1], 4.0), atol=1e-3)


def test_hard_mask_exactly_k_ones_with_ties():
    lam = torch.zeros(5, 64)  # all ties
    m = hard_mask_st(lam, 4)
    assert set(m.unique().tolist()) <= {0.0, 1.0}
    assert (m.sum(-1) == 4).all()
    assert torch.equal(m, hard_mask_st(lam, 4))  # deterministic


def test_hard_mask_st_gradient_equals_lambda_gradient():
    torch.manual_seed(0)
    x = torch.randn(6, 64, requires_grad=True)
    w = torch.randn(6, 64)
    (hard_mask_st(soft_topk(x, 4), 4) * w).sum().backward()
    g_st = x.grad.clone()
    x.grad = None
    (soft_topk(x, 4) * w).sum().backward()
    assert torch.allclose(g_st, x.grad) and g_st.abs().sum() > 0


def test_large_logits_finite_and_topk_agrees():
    torch.manual_seed(0)
    x = (torch.randn(32, 64) * 50).clamp(-50, 50).requires_grad_(True)
    lam = soft_topk(x, 4)
    assert torch.isfinite(lam).all()
    (lam * torch.randn_like(lam)).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.allclose(lam.sum(-1), torch.full((32,), 4.0), atol=1e-3)
    y = torch.randn(256, 64)
    lam = soft_topk(y, 4)
    assert torch.equal(lam.topk(4, -1).indices.sort(-1).values, y.topk(4, -1).indices.sort(-1).values)


def test_bf16_input_upcast():
    lam = soft_topk(torch.randn(4, 64, dtype=torch.bfloat16), 4)
    assert lam.dtype == torch.float32


def test_exact_matches_gradcheck_and_k1_softmax():
    torch.manual_seed(0)
    x = torch.randn(3, 8, dtype=torch.float32)
    assert torch.allclose(soft_topk(x, 1, eps=1.0), torch.softmax(x / 1.0, -1), atol=1e-4)
    # gradient of exact solution vs finite differences (fp64 not supported inside .float(); loose tol)
    x = torch.randn(2, 8, requires_grad=True)
    w = torch.randn(2, 8)
    (soft_topk(x, 3, eps=0.5) * w).sum().backward()
    num = torch.zeros_like(x)
    for i in range(2):
        for j in range(8):
            d = torch.zeros_like(x)
            d[i, j] = 1e-2
            num[i, j] = ((soft_topk(x + d, 3, eps=0.5) - soft_topk(x - d, 3, eps=0.5)) * w).sum() / 2e-2
    assert torch.allclose(x.grad, num, atol=2e-2)


def test_paper_literal_iterations_runs_and_differentiable():
    x = torch.randn(4, 64, requires_grad=True)
    lam = soft_topk(x, 4, exact=False)
    lam.sum().backward()
    assert torch.isfinite(lam).all() and torch.isfinite(x.grad).all()
