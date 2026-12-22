# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""ReMoE router fine-tuning losses (ICML 2026, arXiv 2605.27081, "Boosting Expert Reuse through
Router Fine-Tuning in Memory-Constrained MoE LLM Inference") — torch-only pure functions plus the
per-micro-batch context the router reads (document ids from the token ids, training step).

Objective (paper Eq. 3, App. D.1):

    L = L_CE + lambda_KL * L_Trust
             + alpha_reuse(t) * lambda_Reuse * L_Reuse
             + alpha_loc(t)   * (lambda_Smooth * L_Smooth + lambda_Lag * L_Lag + lambda_WS * L_WS)

with alpha(t) = min(1, t / T_warm) and two warmups (App. D.1 lists reuse_warmup_steps=400 and
loc_warmup_steps=800; equal values recover Eq. 3's single alpha_t). Every term is computed per MoE
layer from P_t (the routing distribution over routed experts) and averaged over MoE layers.

Per training sequence (one batch row) and per layer (paper Eq. 2, 5, 7, 9, 10, 11-12):
  * Trust (Eq. 5):  (1/T) sum_t KL(P_t || stopgrad P_t^ref); P^ref = frozen snapshot gate on h_t.
  * Reuse (Eq. 2, 7): m_t = (1/K) sum_{k in stopgrad E_{t-1}} P_t^(k); rho = mean_{t>=2} m_t;
    L = -log(rho + eps) (eps = 1e-8 in the paper) — the log is taken once per sequence.
  * Smooth (Eq. 9): mean_{t>=2} SymKL(P_t, P_{t-1}), gradients to both sides.
  * Lag (Eq. 10): (1/(T-1)) sum_{t>=2} (1/|D|) sum_{d in D, t-d>=1} SymKL(P_t, P_{t-d}).
  * WS (Eq. 11-12): mean over the n = floor(T/W) non-overlapping windows of H(mean_window P).
Rows are then averaged over the batch.

Adaptation to packed pretraining rows (ours, not in the paper): a row holds several documents
(EOD-separated) and the paper's unit is one request per sequence with a cold cache. A pair
(t, t-d) counts only when both positions are in the same document (and neither is padding); the
paper's (T-1) becomes the number of valid adjacent pairs of the row; a WS window counts only
when all its tokens are in one document. The Trust term uses every non-padding token.

Numerics: log-probabilities are exact (log_softmax, or logsigmoid - logsumexp for the
normalized sigmoid), so KL / SymKL / entropy need no epsilon; only Reuse has the paper's 1e-8.
"""
from typing import Dict, List, Optional, Sequence

import torch

# ---------------------------------------------------------------------------------------------
# Routing distribution
# ---------------------------------------------------------------------------------------------


def routing_log_probs(logits: torch.Tensor, score_function: str) -> torch.Tensor:
    """log P over the last axis: softmax, or the normalized sigmoid sigma(z)/sum sigma(z) (the
    distribution moe_utils.compute_normalized_router_scores gives for sigmoid gating), in fp32."""
    z = logits.float()
    if score_function == "softmax":
        return torch.log_softmax(z, dim=-1)
    if score_function == "sigmoid":
        ls = torch.nn.functional.logsigmoid(z)
        return ls - torch.logsumexp(ls, dim=-1, keepdim=True)
    raise ValueError(f"ReMoE: unsupported score function {score_function!r} (sigmoid|softmax)")


def _kl(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """KL(P || Q) over the last axis from log-probabilities."""
    return (logp.exp() * (logp - logq)).sum(-1)


def _symkl(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """SymKL(P, Q) = (KL(P||Q) + KL(Q||P)) / 2 = sum (P - Q)(log P - log Q) / 2."""
    return 0.5 * ((logp.exp() - logq.exp()) * (logp - logq)).sum(-1)


def document_ids(tokens: torch.Tensor, eod_token: int) -> torch.Tensor:
    """[B, S] token ids -> [B, S] document ids: the number of EOD tokens strictly before each
    position, so an EOD belongs to the document it ends and the next token starts a new one."""
    is_eod = (tokens == eod_token).to(torch.int64)
    return torch.cumsum(is_eod, dim=1) - is_eod


def parse_lags(lags) -> List[int]:
    """'1,2,4,8,16' or a sequence of ints -> sorted unique positive ints."""
    if isinstance(lags, str):
        vals = [int(x) for x in lags.replace(" ", "").split(",") if x != ""]
    else:
        vals = [int(x) for x in lags]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"ReMoE lags must be positive integers, got {lags!r}")
    return sorted(set(vals))


def warmup_alpha(step: int, warmup_steps: int) -> float:
    """alpha_t = min(1, t / T_warm) (paper Eq. 3); T_warm <= 0 means no warmup."""
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, max(0, step) / float(warmup_steps))


# ---------------------------------------------------------------------------------------------
# Per-layer terms, layout [S, B, E]
# ---------------------------------------------------------------------------------------------


def _pair_valid(doc: torch.Tensor, valid: torch.Tensor, d: int) -> torch.Tensor:
    """[S-d, B] bool: (t, t-d) for t = d..S-1 is within one document and both are real tokens."""
    return (doc[d:] == doc[:-d]) & valid[d:] & valid[:-d]


def remoe_terms(
    logp: torch.Tensor,
    logp_ref: Optional[torch.Tensor],
    selected: torch.Tensor,
    *,
    topk: int,
    lags: Sequence[int],
    window: int,
    reuse_eps: float = 1e-8,
    doc_ids: Optional[torch.Tensor] = None,
    valid: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """The ReMoE per-layer terms for one MoE layer, each averaged over batch rows.

    Args:
        logp: [S, B, E] log P_t of the trainable gate (gradients flow through it).
        logp_ref: [S, B, E] log P_t^ref of the frozen snapshot (detached here), or None to skip
            the Trust term.
        selected: [S, B, E] bool, the experts actually routed at each position (E_t, with the
            router's selection bias); detached — the reuse target E_{t-1} is stop-gradient.
        topk: K (|E_t|) for the 1/K of the reuse mass.
        lags: the lag set D (paper: {1, 2, 4, 8, 16}).
        window: W of the working-set term.
        reuse_eps: the 1e-8 inside -log(rho + eps).
        doc_ids: [S, B] document id per position (pairs across documents are masked), or None.
        valid: [S, B] bool, False = padding (excluded everywhere), or None.

    Returns:
        dict with scalar tensors "kl", "reuse", "smooth", "lag", "ws" and, detached, "eor" (the
        mean adjacent-step top-K overlap |E_t & E_{t-1}| / K over valid pairs, paper Eq. 1).
    """
    S, B, _ = logp.shape
    dev = logp.device
    if doc_ids is None:
        doc_ids = torch.zeros(S, B, dtype=torch.int64, device=dev)
    if valid is None:
        valid = torch.ones(S, B, dtype=torch.bool, device=dev)
    sel = selected.detach().to(logp.dtype)
    zero = logp.sum() * 0.0  # keeps the graph and dtype for empty means
    out: Dict[str, torch.Tensor] = {}

    def row_mean(values: torch.Tensor, mask: torch.Tensor):
        """values/mask [T', B] -> per-row mean over mask [B], rows-with-any mask [B]."""
        m = mask.to(values.dtype)
        cnt = m.sum(0)
        return (values * m).sum(0) / cnt.clamp_min(1), cnt > 0

    def batch_mean(per_row: torch.Tensor, has: torch.Tensor) -> torch.Tensor:
        """Mean over the rows that have at least one counted item (0 if none; no host sync)."""
        h = has.to(per_row.dtype)
        return (per_row * h).sum() / h.sum().clamp_min(1)

    # Trust-KL (Eq. 5): every real token.
    if logp_ref is not None:
        kl_t = _kl(logp, logp_ref.detach())
        out["kl"] = batch_mean(*row_mean(kl_t, valid))
    else:
        out["kl"] = zero

    if S < 2:
        for k in ("reuse", "smooth", "lag", "ws"):
            out[k] = zero
        out["eor"] = zero.detach()
        return out

    adj = _pair_valid(doc_ids, valid, 1)  # [S-1, B]
    p = logp.exp()

    # Reuse (Eq. 2, 7): rho per row, log once per row.
    m_t = (p[1:] * sel[:-1]).sum(-1) / float(topk)
    rho, has_adj = row_mean(m_t, adj)
    out["reuse"] = batch_mean(-torch.log(rho + reuse_eps), has_adj)

    # EOR (Eq. 1), for logging.
    with torch.no_grad():
        ir = (sel[1:] * sel[:-1]).sum(-1) / float(topk)
        out["eor"] = batch_mean(*row_mean(ir, adj)).detach()

    # Smooth (Eq. 9).
    out["smooth"] = batch_mean(*row_mean(_symkl(logp[1:], logp[:-1]), adj))

    # Lag (Eq. 10): sum over lags / |D|, normalized by the number of valid adjacent pairs.
    n_adj = adj.to(logp.dtype).sum(0)  # [B]  (= T-1 without boundaries)
    lag_sum = torch.zeros(B, dtype=logp.dtype, device=dev)
    for d in lags:
        if d >= S:
            continue
        pv = _pair_valid(doc_ids, valid, d).to(logp.dtype)
        lag_sum = lag_sum + (_symkl(logp[d:], logp[:-d]) * pv).sum(0)
    lag_row = lag_sum / float(len(lags)) / n_adj.clamp_min(1)
    out["lag"] = batch_mean(lag_row, n_adj > 0)

    # Working set (Eq. 11-12): entropy of the window-mean distribution, windows inside one doc.
    n = S // window
    if n == 0:
        out["ws"] = zero
    else:
        lw = logp[: n * window].reshape(n, window, B, -1)
        # log of the window mean, exactly: logsumexp over the window - log W
        log_mean = torch.logsumexp(lw, dim=1) - torch.log(
            torch.tensor(float(window), dtype=logp.dtype, device=dev)
        )
        ent = -(log_mean.exp() * log_mean).sum(-1)  # [n, B]
        dw = doc_ids[: n * window].reshape(n, window, B)
        vw = valid[: n * window].reshape(n, window, B)
        win_ok = (dw == dw[:, :1]).all(1) & vw.all(1)
        out["ws"] = batch_mean(*row_mean(ent, win_ok))
    return out


def remoe_layer_loss(
    terms: Dict[str, torch.Tensor],
    *,
    lambda_kl: float,
    lambda_reuse: float,
    lambda_smooth: float,
    lambda_lag: float,
    lambda_ws: float,
    alpha_reuse: float,
    alpha_loc: float,
) -> torch.Tensor:
    """lambda_KL * KL + alpha_reuse * lambda_Reuse * Reuse
    + alpha_loc * (lambda_Smooth * Smooth + lambda_Lag * Lag + lambda_WS * WS) (unscaled by the
    layer count)."""
    return (
        lambda_kl * terms["kl"]
        + alpha_reuse * lambda_reuse * terms["reuse"]
        + alpha_loc
        * (
            lambda_smooth * terms["smooth"]
            + lambda_lag * terms["lag"]
            + lambda_ws * terms["ws"]
        )
    )


def routing_map_to_mask(routing_map: torch.Tensor, num_experts: int) -> torch.Tensor:
    """bool [N, E] routing map, or dense top-k ids [N, K] (-1 = no route) -> bool [N, E]."""
    if routing_map.dtype == torch.bool:
        return routing_map
    ids = routing_map.long()
    ok = ids >= 0
    mask = torch.zeros(ids.shape[0], num_experts, dtype=torch.bool, device=ids.device)
    mask.scatter_(1, ids.masked_fill(~ok, 0), ok)
    return mask


# ---------------------------------------------------------------------------------------------
# Per-micro-batch context (set by the training forward step, read by the routers)
# ---------------------------------------------------------------------------------------------
# The GPT model does not pass token ids to its layers, so the forward step publishes the current
# micro-batch's document ids here (like marker_attention.set_marker_layout). Config validation
# limits ReMoE to schedules that run one micro-batch's forward right after its forward step
# (no pipeline parallelism, no EP-overlap 1F1B, no CUDA graphs); the router also checks shapes.
_DOC_IDS: Optional[torch.Tensor] = None
_TRAIN_STEP: int = 0


def set_microbatch_doc_ids(doc_ids: Optional[torch.Tensor]) -> None:
    """Publish the current micro-batch's [B, S] document ids (None clears)."""
    global _DOC_IDS
    _DOC_IDS = doc_ids


def set_microbatch_tokens(tokens: Optional[torch.Tensor], eod_token: int) -> None:
    """Publish the document ids of the current micro-batch's [B, S] token ids (None clears)."""
    if tokens is not None and eod_token is None:
        # Without an EOD id every row would be one document and the masking would do nothing.
        raise RuntimeError(
            "ReMoE document-boundary masking needs the tokenizer's EOD id (got None); set "
            "--no-moe-remoe-mask-doc-boundaries to train without it."
        )
    set_microbatch_doc_ids(None if tokens is None else document_ids(tokens, eod_token))


def get_microbatch_doc_ids() -> Optional[torch.Tensor]:
    """The [B, S] document ids published by the current forward step, or None."""
    return _DOC_IDS


def set_train_step(step: int) -> None:
    """The 1-based index of the optimizer update being computed (alpha_t's t)."""
    global _TRAIN_STEP
    _TRAIN_STEP = int(step)


def get_train_step() -> int:
    """The step set by set_train_step (0 before training starts)."""
    return _TRAIN_STEP
