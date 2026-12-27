"""Routing-trace recorder for the offline swap / DRAM-residency measurement (research/eval/MEASUREMENT.md).

Used by bench_eval.py ``--bench-modes routetrace``: forward hooks on every ``TopKRouter`` subclass
(TopKRouter, ChunkTopKRouter, SteppedRouter, CapeRouter, OracleCentroidRouter / OracleLearnedRouter) record, for one window forward (micro-batch 1), the routed
experts each row actually uses:

* ``sel = routing_map & (probs != 0)`` (bool map) or the compact indices with ``probs != 0``: chunk routing's
  shared-only rows carry a fake round-robin map with zero probs and become "no expert" (255);
* every row must have 0 or k experts; slots are ordered by gate weight (slot 0 = largest);
* rows are mapped to real tokens in position order with the micro-batch's marker layout (Ours: marker rows
  dropped, exactly like scorer.py maps the NLL);
* chunk models: rows routed from the same anchor (fixed grid, marker route-prev anchors, Stepped segments)
  must use the same expert set, anchor -1 rows none (asserted per forward).
* CAPE (``CapeRouter``): every row uses k experts and they are a subset of its segment's pool (the stage
  router's ``get_cape_routing(layer).pool``), and every pool has ``moe_cape_pool_size`` experts (asserted per
  forward, counted as the layout check). Token choice varies inside a segment, so there is no same-set rule.
* Oracle-MoE (``OracleCentroidRouter`` / ``OracleLearnedRouter``): per-token routers on the attention output
  a_t, no constancy rule (like a token router). Their logits are captured from their own ``gating`` call
  (an instance wrapper while attached), so the self-check and the calibration statistics below use the
  router's real logits; the LES predictor (MoE-input weights) does not apply to them.

Extra per-layer statistics (token and Oracle routers, real rows, adjacent pairs inside the window):
* StickyMoE calibration: sum_t ||g_t - g_{t-1}||^2 with g = normalised sigmoid (``compute_normalized_router_
  scores``, the same g the sticky loss uses), and top-1 switches of argmax g (Eq. 18);
* ``top1_g`` argmax g, ``top1_b`` argmax of the biased selection score, per token;
* self-check: the selection recomputed from the router's own input/weights/bias reproduces the recorded set.

LES predictor (``les_k`` > 0, token routers only): the prediction for MoE layer i at token t is
topK(sigmoid(W_router^i . x) + expert_bias^i) where x is the previous layer's MoE input (pre-MLP RMSNorm
output). For the first MoE layer the previous layer is dense with its norm fused into TE LayerNormLinear,
so x = RMSNorm(h, linear_fc1.layer_norm_weight) is recomputed. That recomputation is checked on every traced
window against the real fused module: linear(RMSNorm(h), linear_fc1.weight) must reproduce linear_fc1's own
output (``fused_norm_linear_check``; bench_eval fails the run if the check is missing or above
``--bench-les-norm-tol``). The same manual RMSNorm is also checked on every MoE layer against its real pre-MLP
norm output (top-k agreement). LES needs adjacent MoE layers after at least one leading layer (asserted).

Lory (LoryRouter is not a TopKRouter) is not traced: TODO, it is accounted analytically
(cache_sim.lory_accounting).

The pure tensor functions at the top need only torch (CPU tests: tests/test_route_trace.py).
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import numpy as np
import torch

NONE = 255
_ROUTER_RE = re.compile(r'(?:^|\.)decoder\.layers\.(\d+)\.mlp\.router$')
# Per-token routers whose logits do not come from TopKRouter.gating on the MoE input (captured instead).
ORACLE_KINDS = ('OracleCentroidRouter', 'OracleLearnedRouter')


# ------------------------------------------------------------------------------------------------
# pure functions
# ------------------------------------------------------------------------------------------------
def selected_experts(probs: torch.Tensor, routing_map: torch.Tensor, k: int) -> torch.Tensor:
    """Router output -> uint8 ``[N, k]`` of the experts each row really uses (255 = none), sorted by gate
    weight (descending). ``routing_map``: bool ``[N, E]`` (probs ``[N, E]``) or indices ``[N, k]``
    (probs ``[N, k]``). Raises if a row has neither 0 nor k experts."""
    if routing_map.dtype == torch.bool:
        if probs.shape != routing_map.shape:
            raise RuntimeError(f'probs {tuple(probs.shape)} vs routing_map {tuple(routing_map.shape)}')
        use = routing_map & (probs != 0)
        cnt = use.sum(1)
        w = torch.where(use, probs.float().abs(), torch.full_like(probs, -1.0, dtype=torch.float32))
        vals, idx = w.topk(k, dim=1)
    else:
        if routing_map.shape[1] != k or probs.shape != routing_map.shape:
            raise RuntimeError(f'compact routing {tuple(routing_map.shape)} / probs {tuple(probs.shape)}')
        use = (probs != 0) & (routing_map >= 0)
        cnt = use.sum(1)
        w = torch.where(use, probs.float().abs(), torch.full_like(probs, -1.0, dtype=torch.float32))
        vals, order = w.sort(dim=1, descending=True)
        idx = routing_map.long().gather(1, order)
    bad = (cnt != 0) & (cnt != k)
    if bool(bad.any()):
        r = int(bad.nonzero()[0, 0])
        raise RuntimeError(f'row {r} uses {int(cnt[r])} experts (expected 0 or {k})')
    out = idx.to(torch.uint8)
    out[cnt == 0] = NONE
    return out


def selection_scores(logits: torch.Tensor, score_function: str, expert_bias: Optional[torch.Tensor],
                     bias_space: str = 'score') -> torch.Tensor:
    """Scores the router ranks on (moe_utils.topk_routing_with_score_function): sigmoid (or softmax)
    of fp32 logits, plus the expert bias in score or logit space."""
    lf = logits.float()
    if score_function == 'sigmoid':
        s = torch.sigmoid(lf)
    elif score_function == 'softmax':
        s = torch.softmax(lf, dim=-1)
    elif score_function == 'sqrtsoftplus':
        s = torch.nn.functional.softplus(lf).sqrt()
    else:
        raise ValueError(score_function)
    if expert_bias is not None:
        s = (lf if bias_space == 'logit' else s) + expert_bias.float()
    return s


def topk_select(logits, score_function, expert_bias, k, bias_space='score') -> torch.Tensor:
    """Top-k expert ids ``[N, k]`` (long) by the biased selection score, descending."""
    return selection_scores(logits, score_function, expert_bias, bias_space).topk(k, dim=-1).indices


def normalized_scores(logits: torch.Tensor, score_function: str) -> torch.Tensor:
    """g = normalised gate distribution (moe_utils.compute_normalized_router_scores)."""
    if score_function == 'softmax':
        return torch.softmax(logits, dim=-1, dtype=torch.float32)
    if score_function == 'sigmoid':
        s = torch.sigmoid(logits.float())
    elif score_function == 'sqrtsoftplus':
        s = torch.nn.functional.softplus(logits.float()).sqrt()
    else:
        raise ValueError(score_function)
    return s / (s.sum(dim=-1, keepdim=True) + 1e-20)


def consistency_stats(g: torch.Tensor):
    """g ``[T, E]`` (real tokens in order) -> (sum_t ||g_t - g_{t-1}||^2 as float64, pairs, top-1
    switches of argmax g, argmax g ``[T]``)."""
    d = (g[1:] - g[:-1]).double().pow(2).sum(-1)
    a = g.argmax(-1)
    return float(d.sum()), int(d.numel()), int((a[1:] != a[:-1]).sum()), a


def same_set_check(sel: torch.Tensor, anchor: torch.Tensor, what: str = '') -> None:
    """Rows with the same anchor >= 0 must use the same expert set; anchor < 0 rows no expert.
    sel uint8 ``[N, k]``, anchor long ``[N]``."""
    key = sel.long().sort(dim=1).values
    neg = anchor < 0
    if bool(neg.any()) and not bool((sel[neg] == NONE).all()):
        raise AssertionError(f'{what}: shared-only (anchor -1) rows use routed experts')
    pos = ~neg
    if not bool(pos.any()):
        return
    rows = torch.arange(sel.shape[0], device=sel.device)
    a = anchor.clamp(min=0)
    first = torch.full((int(a.max()) + 1,), sel.shape[0], dtype=torch.long, device=sel.device)
    first.scatter_reduce_(0, a[pos], rows[pos], reduce='amin')
    rep = first[a[pos]]
    if not bool((key[pos] == key[rep]).all()):
        bad = int(rows[pos][(key[pos] != key[rep]).any(1)][0])
        raise AssertionError(f'{what}: row {bad} differs from the other rows of its anchor {int(anchor[bad])}')


def cape_pool_rows(pool: torch.Tensor, segment_size: int) -> torch.Tensor:
    """CAPE pool of one sample ``[Ns, E]`` (or ``[Ns, 1, E]``) -> bool ``[Ns * segment_size, E]`` per token row
    (the same expansion as ``CapeRouter.gating`` at micro-batch 1)."""
    if pool.dim() == 3:
        if pool.shape[1] != 1:
            raise RuntimeError(f'CAPE pool {tuple(pool.shape)}: micro-batch 1 only')
        pool = pool[:, 0]
    ns, E = pool.shape
    return pool.bool().unsqueeze(1).expand(ns, segment_size, E).reshape(ns * segment_size, E)


def pool_subset_check(sel: torch.Tensor, pool_rows: torch.Tensor, pool_size: Optional[int] = None,
                      what: str = '') -> None:
    """CAPE layout rule: every row uses its k experts (no 'none' row) and they lie inside the row's pool;
    with ``pool_size`` every row's pool has exactly that many experts. sel uint8 ``[N, k]``, pool_rows bool
    ``[N, E]``."""
    if sel.shape[0] != pool_rows.shape[0]:
        raise AssertionError(f'{what}: {sel.shape[0]} rows vs pool rows {pool_rows.shape[0]}')
    none = (sel == NONE).any(1)
    if bool(none.any()):
        raise AssertionError(f'{what}: row {int(none.nonzero()[0, 0])} uses no routed expert (CAPE routes every token)')
    if pool_size is not None:
        n = pool_rows.sum(1)
        if bool((n != pool_size).any()):
            r = int((n != pool_size).nonzero()[0, 0])
            raise AssertionError(f'{what}: row {r} pool has {int(n[r])} experts, expected {pool_size}')
    inside = pool_rows.gather(1, sel.long())
    if not bool(inside.all()):
        r = int((~inside.all(1)).nonzero()[0, 0])
        raise AssertionError(f'{what}: row {r} uses expert(s) outside its segment pool')


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, zero_centered: bool = False) -> torch.Tensor:
    """TE RMSNorm in fp32, output in the input dtype."""
    xf = x.float()
    w = weight.float() + (1.0 if zero_centered else 0.0)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w
    return y.to(x.dtype)


def window_rows(num_rows: int, windows: int) -> List[int]:
    """``windows`` evenly spaced row indices of ``range(num_rows)`` (all rows if windows <= 0 or more)."""
    if windows <= 0 or windows >= num_rows:
        return list(range(num_rows))
    return sorted(set(int(round(x)) for x in np.linspace(0, num_rows - 1, windows)))


def save_trace(path: str, wins: List[dict], meta: dict) -> None:
    """Stack per-window dicts (route_trace.RouteRecorder.finish + nll/tokens/mask added by the caller)
    and write a compressed npz (cache_sim.load_trace)."""
    out = {}
    for key in ('sel', 'pred', 'top1_g', 'top1_b', 'tokens', 'nll', 'loss_mask', 'lcons_sum', 'switch_g',
                'pairs', 'start'):
        vals = [w[key] for w in wins if w.get(key) is not None]
        if vals and len(vals) == len(wins):
            out[key] = np.stack([np.asarray(v) for v in vals])
    np.savez_compressed(path, meta=np.array(json.dumps(meta, default=str)), **out)


# ------------------------------------------------------------------------------------------------
# recorder (needs megatron; imported lazily)
# ------------------------------------------------------------------------------------------------
def _norm_params(mod, config, fused: bool = False):
    """(weight, eps, zero_centered) of a TE RMSNorm or of the norm fused into a TE LayerNormLinear
    (``fused=True``: ``layer_norm_weight`` is required; its ``weight`` is the linear weight and must never be
    taken as the norm gain)."""
    norm_type = getattr(mod, 'normalization', 'RMSNorm')
    if norm_type != 'RMSNorm':
        raise ValueError(f'{type(mod).__name__}: normalization {norm_type}, only RMSNorm is supported')
    w = getattr(mod, 'layer_norm_weight', None)
    if w is None and fused:
        raise ValueError(f'{type(mod).__name__}: fused norm without layer_norm_weight')
    if w is None:
        w = getattr(mod, 'weight', None)
    eps = getattr(mod, 'eps', None)
    if eps is None:
        eps = config.layernorm_epsilon
    zc = bool(getattr(mod, 'zero_centered_gamma', getattr(config, 'layernorm_zero_centered_gamma', False)))
    return w, float(eps), zc


def fused_norm_linear_check(h: torch.Tensor, mod, out, config) -> dict:
    """Check the manual RMSNorm used for the first MoE layer's LES prediction against a real fused
    LayerNormLinear (TE ``linear_fc1`` of the dense layer): recompute ``linear(RMSNorm(h, layer_norm_weight),
    weight)`` and compare it with the module's own output ``out`` (tensor or (tensor, bias) tuple).
    Returns the relative Frobenius error and the max abs difference (fp32)."""
    w, eps, zc = _norm_params(mod, config, fused=True)
    if w.shape[-1] != h.shape[-1]:
        raise ValueError(f'norm weight {tuple(w.shape)} vs hidden {tuple(h.shape)}')
    y = out[0] if isinstance(out, (tuple, list)) else out
    x = h.to(w.dtype) if h.dtype != w.dtype else h  # the TE wrapper casts its input to the norm dtype
    xn = rms_norm(x, w, eps, zc)
    ref = torch.nn.functional.linear(xn, mod.weight.to(xn.dtype))
    b = getattr(mod, 'bias', None)
    returned_bias = isinstance(out, (tuple, list)) and len(out) > 1 and out[1] is not None
    if b is not None and b.numel() == ref.shape[-1] and not returned_bias:
        ref = ref + b.to(ref.dtype)
    if ref.shape != y.shape:
        raise ValueError(f'recomputed fc1 output {tuple(ref.shape)} vs real {tuple(y.shape)}')
    d = ref.float() - y.float()
    return dict(kind='fused', rel_err=float(d.norm() / y.float().norm().clamp_min(1e-30)),
                max_abs=float(d.abs().max()))


class RouteRecorder:
    """Hooks on every router of ``model`` (micro-batch 1, PP 1, no CUDA graphs). ``arm()`` before a window
    forward, ``finish()`` after it."""

    def __init__(self, model, les_k: int = 0, stats: bool = True, check: bool = True):
        from megatron.core.transformer.moe.router import TopKRouter

        self.les_k, self.stats, self.check = les_k, stats, check
        self.les_note = None
        self.kinds, self.token_router, self.oracle_router, self.needs_layout = [], [], [], []
        self.routers: List = []
        numbers: List[int] = []
        layers = {}
        for name, m in model.named_modules():
            if type(m).__name__ == 'LoryRouter':
                raise NotImplementedError('route_trace: Lory is not traced (TODO); use cache_sim.lory_accounting')
            mt = _ROUTER_RE.search(name)
            if mt and isinstance(m, TopKRouter):
                numbers.append(int(mt.group(1)))
                self.routers.append(m)
            ml = re.search(r'(?:^|\.)decoder\.layers\.(\d+)$', name)
            if ml:
                layers[int(ml.group(1))] = m
        order = sorted(range(len(numbers)), key=lambda i: numbers[i])
        self.routers = [self.routers[i] for i in order]
        self.layer_numbers = [numbers[i] for i in order]
        self.L = len(self.routers)
        self.layers = layers
        self.handles = []
        self.wrapped = []
        self.armed = False
        if self.L == 0:  # dense model: nothing to hook (the caller still scores the NLL)
            self.k = self.E = self.les_k = 0
            return
        cfg = self.routers[0].config
        self.config = cfg
        self.k, self.E = int(cfg.moe_router_topk), int(cfg.num_moe_experts)
        assert self.E <= NONE, self.E
        self.kinds = [type(r).__name__ for r in self.routers]
        self.token_router = [type(r) is TopKRouter for r in self.routers]
        self.oracle_router = [k in ORACLE_KINDS for k in self.kinds]
        # per-token routers (with real logits for the self-check / statistics)
        self.per_token = [t or o for t, o in zip(self.token_router, self.oracle_router)]
        # routers whose forward must pass a layout rule (chunk / Stepped constancy, CAPE pool subset)
        self.needs_layout = [not p for p in self.per_token]
        if les_k and not all(self.token_router):
            # the LES predictor is defined for per-token routers only (token_qb, sticky, remoe)
            self.les_k = 0
            self.les_note = f'LES prediction disabled: routers {sorted(set(self.kinds))}'
        if self.les_k > self.E:
            raise ValueError(f'les_k {les_k} > num_experts {self.E}')
        self.TopKRouter = TopKRouter

    # --- hooks -------------------------------------------------------------------------------
    def attach(self):
        if self.les_k:  # validate before any hook is registered
            first = self.layer_numbers[0]
            if first < 1 or first - 1 not in self.layers:
                raise ValueError(f'LES: no layer before the first MoE layer {first}')
            if self.layer_numbers != list(range(first, first + self.L)):
                raise ValueError(f'LES: MoE layers must be adjacent, got {self.layer_numbers}')
        for i, r in enumerate(self.routers):
            self.handles.append(r.register_forward_hook(self._make_hook(i), with_kwargs=True))
            if self.oracle_router[i]:
                self._wrap_gating(i, r)
            if self.token_router[i] and self.check:
                layer = self.layers[self.layer_numbers[i]]
                norm = layer.pre_mlp_layernorm
                if not getattr(norm, 'returns_residual', False) and type(norm).__name__ != 'IdentityOp':
                    self.handles.append(norm.register_forward_pre_hook(self._make_norm_hook(i)))
        if self.les_k:
            prev = self.layers[self.layer_numbers[0] - 1]
            self.handles.append(prev.mlp.register_forward_pre_hook(self._dense_hook))
            if type(prev.pre_mlp_layernorm).__name__ == 'IdentityOp':
                self.handles.append(prev.mlp.linear_fc1.register_forward_hook(self._fc1_hook))
        return self

    def _wrap_gating(self, i, r):
        """Capture the Oracle router's own logits (``gating`` output, rows ``s * B + b``) while armed."""
        if 'gating' in vars(r):
            raise RuntimeError(f'router {i}: gating already wrapped on the instance')
        orig = r.gating

        def gating(*a, _orig=orig, **kw):
            out = _orig(*a, **kw)
            if getattr(self, 'armed', False):
                self.buf['logits'][i] = out.detach().reshape(-1, self.E)
            return out

        r.gating = gating
        self.wrapped.append(r)

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        for r in getattr(self, 'wrapped', []):
            vars(r).pop('gating', None)
        self.wrapped = []

    def arm(self):
        self.armed = True
        self.buf: Dict = dict(sel={}, pred={}, top1_g={}, top1_b={}, lcons={}, selfcheck={}, normcheck={}, logits={},
                              prenorm={}, n_rows=None, layout_checked=0, densecheck=None)

    def disarm(self):
        self.armed = False

    def _router_logits(self, r, x):
        """Per-token logits of router ``r`` on input ``x`` [S, B, H] (TopKRouter.gating: no chunk pooling)."""
        with torch.no_grad():
            return self.TopKRouter.gating(r, x).reshape(-1, self.E)

    def _predict(self, r, x):
        lg = self._router_logits(r, x)
        idx = topk_select(lg, r.score_function, r.expert_bias, self.les_k, getattr(r, 'qb_bias_space', 'score'))
        return idx.to(torch.uint8)

    def _dense_hook(self, module, args):
        if not getattr(self, 'armed', False):
            return
        h = args[0]
        fc1 = module.linear_fc1
        w, eps, zc = _norm_params(fc1, self.config, fused=True)
        prev_layer = self.layers[self.layer_numbers[0] - 1]
        if type(prev_layer.pre_mlp_layernorm).__name__ == 'IdentityOp':
            if w is None:
                raise RuntimeError('dense layer before the first MoE layer has neither a pre-MLP norm nor a fused one')
            x = rms_norm(h.to(w.dtype) if h.dtype != w.dtype else h, w, eps, zc)
        else:  # mlp input is already normed by the real (standalone) norm: exact, nothing to check
            x = h
            self.buf['densecheck'] = dict(kind='standalone')
        self.buf['pred'][0] = self._predict(self.routers[0], x)

    def _fc1_hook(self, module, args, output):
        if not getattr(self, 'armed', False):
            return
        with torch.no_grad():
            self.buf['densecheck'] = fused_norm_linear_check(args[0], module, output, self.config)

    def _make_norm_hook(self, i):
        def hook(module, args):
            if getattr(self, 'armed', False):
                self.buf['prenorm'][i] = (args[0], module)
        return hook

    def _make_hook(self, i):
        def hook(module, args, kwargs, output):
            if not getattr(self, 'armed', False):
                return
            if i in self.buf['sel']:
                raise RuntimeError(f'router {i} ran twice in one armed forward (one window per forward)')
            x = args[0] if args else kwargs['input']
            probs, rmap = output
            S, B = x.shape[0], x.shape[1]
            if B != 1:
                raise RuntimeError(f'routetrace needs micro-batch 1, got {B}')
            if probs.shape[0] != S * B:
                raise RuntimeError(f'router {i}: {probs.shape[0]} rows for input {S}x{B}')
            with torch.no_grad():
                sel = selected_experts(probs.detach(), rmap.detach(), self.k)
                self.buf['sel'][i] = sel
                if self.check:
                    anchor = self._anchors(module, S, x.device)
                    if anchor is not None:
                        same_set_check(sel, anchor, f'router {i} ({type(module).__name__})')
                        self.buf['layout_checked'] += 1
                    elif type(module).__name__ == 'CapeRouter':
                        self._cape_check(module, sel, S, f'router {i} (CapeRouter)')
                        self.buf['layout_checked'] += 1
                    elif self.needs_layout[i]:
                        raise RuntimeError(f'router {i}: no chunk-constancy rule for {type(module).__name__} '
                                           '(add it to RouteRecorder._anchors)')
                if self.per_token[i]:
                    if self.token_router[i]:
                        lg = self._router_logits(module, x)
                    else:
                        lg = self.buf['logits'].pop(i, None)
                        if lg is None:
                            raise RuntimeError(f'router {i} ({type(module).__name__}): gating output not captured')
                        if lg.shape[0] != S * B:
                            raise RuntimeError(f'router {i}: captured logits {tuple(lg.shape)} for {S}x{B} rows')
                    bias_space = getattr(module, 'qb_bias_space', 'score')
                    sc = selection_scores(lg, module.score_function, module.expert_bias, bias_space)
                    top = sc.topk(self.k, dim=-1).indices
                    self.buf['top1_b'][i] = top[:, 0].to(torch.uint8)
                    agree = (top.sort(1).values == sel.long().sort(1).values).all(1).float().mean()
                    self.buf['selfcheck'][i] = float(agree)
                    if self.stats:
                        self.buf['lcons'][i] = normalized_scores(lg, module.score_function)
                    # manual RMSNorm of the pre-norm input vs the real router input
                    pre = self.buf['prenorm'].pop(i, None)
                    if pre is not None:
                        h, norm = pre
                        w, eps, zc = _norm_params(norm, self.config)
                        xm = rms_norm(h, w, eps, zc)
                        tm = topk_select(self._router_logits(module, xm), module.score_function,
                                         module.expert_bias, self.k, bias_space)
                        self.buf['normcheck'][i] = (
                            float((xm.float() - x.float()).abs().max()),
                            float((tm.sort(1).values == top.sort(1).values).all(1).float().mean()))
                    if self.les_k and i + 1 < self.L:
                        self.buf['pred'][i + 1] = self._predict(self.routers[i + 1], x)
        return hook

    def _cape_check(self, module, sel, S, what):
        from megatron.core.transformer.moe.cape import get_cape_routing

        routing = get_cape_routing(module.layer_number)
        if routing is None:
            raise RuntimeError(f'{what}: no CAPE routing for layer {module.layer_number} in this forward')
        rows = cape_pool_rows(routing.pool, int(routing.segment_size))
        if rows.shape[0] != S:
            raise RuntimeError(f'{what}: pool covers {rows.shape[0]} rows, input has {S}')
        pool_subset_check(sel, rows.to(sel.device), getattr(self.config, 'moe_cape_pool_size', None), what)

    def _anchors(self, module, S, device):
        name = type(module).__name__
        if name == 'ChunkTopKRouter':
            if module.external_anchors:
                from megatron.core.transformer.moe.chunk_router import get_external_chunk_anchors

                return get_external_chunk_anchors()[:, 0].to(device)
            from megatron.core.transformer.moe.chunk_router import chunk_anchor_positions

            return chunk_anchor_positions(S, module.chunk_size, module.chunk_lead, device)
        if name == 'SteppedRouter':
            seg = int(self.config.moe_stepped_segment_size)
            return (torch.arange(S, device=device) // seg) * seg
        return None

    # --- per window ----------------------------------------------------------------------------
    def finish(self, real_rows: Optional[torch.Tensor]) -> dict:
        """Collect the armed forward. ``real_rows``: storage rows of the real tokens in position order
        (None = every row is a real token)."""
        self.armed = False
        b = self.buf
        if self.L == 0:
            return {}
        missing = [i for i in range(self.L) if i not in b['sel']]
        if missing:
            raise RuntimeError(f'routers {missing} did not run in the armed forward (CUDA graphs?)')

        def pick(t):
            return t if real_rows is None else t[real_rows]

        out = dict(sel=torch.stack([pick(b['sel'][i]) for i in range(self.L)]).cpu().numpy())
        T = out['sel'].shape[1]
        if self.les_k:
            missing = [i for i in range(self.L) if i not in b['pred']]
            if missing:
                raise RuntimeError(f'no LES prediction for MoE layers {missing} (dense pre-hook not hit?)')
            out['pred'] = torch.stack([pick(b['pred'][i]) for i in range(self.L)]).cpu().numpy()
            out['densecheck'] = b['densecheck']  # None = the fused-norm check did not run (bench_eval fails)
        if all(self.per_token):
            out['top1_b'] = torch.stack([pick(b['top1_b'][i]) for i in range(self.L)]).cpu().numpy()
            out['selfcheck'] = [b['selfcheck'][i] for i in range(self.L)]
            out['normcheck'] = [b['normcheck'].get(i) for i in range(self.L)]
            if self.stats:
                lc, sw, t1 = [], [], []
                for i in range(self.L):
                    s, pairs, n_sw, a = consistency_stats(pick(b['lcons'][i]))
                    lc.append(s)
                    sw.append(n_sw)
                    t1.append(a.to(torch.uint8))
                out['lcons_sum'] = np.array(lc, np.float64)
                out['switch_g'] = np.array(sw, np.int64)
                out['pairs'] = np.int64(T - 1)
                out['top1_g'] = torch.stack(t1).cpu().numpy()  # already real rows
        out['layout_checked'] = b['layout_checked']
        self.buf = None
        return out


def model_param_counts(model, config) -> dict:
    """Total / routed-expert parameter counts of the (EP 1, unsharded) model and the 768-unit size."""
    seen, total, routed = set(), 0, 0
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        if '.mlp.experts.' in name:
            routed += p.numel()
    mult = 3 if getattr(config, 'gated_linear_unit', False) else 2
    ffn = getattr(config, 'moe_ffn_hidden_size', None) or 0
    return dict(total_params=int(total), routed_params=int(routed),
                unit_params=int(mult * config.hidden_size * ffn))
