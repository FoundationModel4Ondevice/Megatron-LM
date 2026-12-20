# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Stepped MoE (arXiv 2610.07348) building blocks: SoftTopK with a straight-through hard mask."""

import torch


def _soft_topk_iterative(s, k, n_iter, eps, eps0, beta):
    """CoDA Eq. (11) iterations with ε-scaling (Appendix C.2), fp32, log-space. Autograd flows through."""
    log_k = torch.log(torch.tensor(float(k), dtype=s.dtype, device=s.device))
    b = torch.zeros_like(s)
    e = eps0
    for _ in range(n_iter):
        e = max(beta * e, eps)
        a = e * (log_k - torch.logsumexp((s + b) / e, dim=-1, keepdim=True))
        b = torch.clamp(-s - a, max=0.0)
    # One more a-update with the final b (half-step of Eq. 11) so that Σλ = k.
    a = e * (log_k - torch.logsumexp((s + b) / e, dim=-1, keepdim=True))
    return torch.exp((s + b + a) / e)


def _soft_topk_exact(s, k, eps, n_bisect=40):
    """Exact solution of CoDA Eq. (10): λ = min(1, exp((s + a)/ε)), scalar a with Σλ = k.

    This is the fixed point that the Eq. (11) updates converge to (b = min(-s - a, 0) ⇒
    exp((s+a+b)/ε) = min(1, exp((s+a)/ε))). Solved by bisection on a (Σλ is monotone in a), then a
    value-neutral Newton step so that autograd yields the implicit-function gradient dλ/ds of the exact solution.
    """
    n = s.shape[-1]
    with torch.no_grad():
        kth = s.topk(k, dim=-1).values[..., -1:]  # a_hi: top-k saturate => Σλ >= k
        hi = -kth
        lo = -s.amax(-1, keepdim=True) + eps * (torch.log(torch.tensor(float(k) / n)))  # Σλ <= k
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            tot = torch.exp(torch.clamp((s + mid) / eps, max=0.0)).sum(-1, keepdim=True)
            big = tot > k
            hi = torch.where(big, mid, hi)
            lo = torch.where(big, lo, mid)
        a0 = 0.5 * (lo + hi)
    u = (s + a0) / eps
    lam0 = torch.exp(torch.clamp(u, max=0.0))
    # d Σλ / d a (detached): unsaturated entries contribute λ/ε
    g_a = (lam0 * (u < 0)).sum(-1, keepdim=True).detach() / eps
    g_a = g_a.clamp_min(1e-3)  # plateau rows (top-k saturated, gap >> ε): gradient ≈ 0 anyway
    # Value-neutral Newton step: a = a0 - (g(s, a0) - g(s, a0).detach()) / g_a. Value is a0; autograd gives
    # da/ds = -(∂g/∂s)/(∂g/∂a), the implicit-function gradient of the exact solution.
    g = torch.exp(torch.clamp((s + a0) / eps, max=0.0)).sum(-1, keepdim=True)
    a = a0 - (g - g.detach()) / g_a
    return torch.exp(torch.clamp((s + a) / eps, max=0.0))


def soft_topk(
    logits: torch.Tensor,
    k: int,
    n_iter: int = 20,
    eps: float = 0.03,
    eps0: float = 4.0,
    beta: float = 0.7,
    exact: bool = True,
) -> torch.Tensor:
    """Soft top-k over the last dim (CoDA, Lei et al. 2023, arXiv 2304.04947).

    Problem, Eq. (10): ``λ = argmax s^T λ + ε H(λ)  s.t.  1^T λ = k, λ ∈ [0,1]^n``,
    ``H(λ) = Σ -λ_i log λ_i``. Solution form ``λ = exp((s + b + a)/ε)``; the paper obtains (a, b) with the
    Eq. (11) updates (a' = ε ln k - ε ln Σ exp((s+b)/ε); b' = min(-s - a', 0)), T=20 iterations with the
    ε-scaling heuristic of Appendix C.2 (ε_0=4, β=0.7, ε=0.03).

    ``exact=False`` runs exactly that (paper-literal; autograd through the iterations). It does NOT meet
    Σλ=k / λ≤1 at T=20, ε=0.03 for well-separated logits (coordinate descent converges slowly). Default
    ``exact=True`` solves the same problem (10) to convergence (λ = min(1, exp((s+a)/ε)); bisection +
    implicit-gradient Newton step); ``n_iter``/``eps0``/``beta`` are then unused.

    All math in fp32 (log-space/clamped exponents; stable for |logits| ~ 50 at ε=0.03).

    Args:
        logits: [..., E] (any float dtype; upcast to fp32).
        k: sum of the output over the last dim.
    Returns:
        fp32 [..., E], values in [0, 1], Σ = k.
    """
    s = logits.float()
    assert 0 < k <= s.shape[-1], f"k={k} must be in (0, {s.shape[-1]}]"
    if exact:
        return _soft_topk_exact(s, k, eps)
    return _soft_topk_iterative(s, k, n_iter, eps, eps0, beta)


def hard_mask_st(lam: torch.Tensor, k: int) -> torch.Tensor:
    """Straight-through hard mask: forward = exact top-k 0/1 of ``lam``, backward = grad of ``lam``.

    Ties are broken deterministically by ``torch.topk`` (exactly k ones per row).
    """
    idx = lam.detach().topk(k, dim=-1, sorted=True).indices
    hard = torch.zeros_like(lam).scatter_(-1, idx, 1.0)
    return hard + lam - lam.detach()
