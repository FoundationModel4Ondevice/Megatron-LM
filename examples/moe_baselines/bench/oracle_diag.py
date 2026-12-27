"""Diagnostic (bench_eval ``--bench-modes oraclediag``, one GPU): why does an Oracle-MoE request score
differently at different padded lengths / inside a padded batch (selftest pass_a)?

Scores the selftest request (BOS + ctx + greedy continuation) as one row right-padded with EOD to several
lengths, and once inside a padded batch, with hooks on every MoE layer recording for the real positions:
the router input x (pre-MLP norm output), the Oracle router's a_t (``set_oracle_input``), its logits
(``gating``) and the selected experts. Compares every variant with the first one (padded length 128):
first layer where x / a_t / logits differ, positions whose expert set differs, and the top-k margin
(k-th minus (k+1)-th sigmoid score) at those positions. Writes <bench-out>/oracle_diag.json.
"""
import json
import os

import torch

EOD, BOS = 128001, 128000


def _pad_row(ids, L):
    t = torch.full((L,), EOD, dtype=torch.long)
    t[: len(ids)] = torch.tensor(ids)
    return t


def run_oracle_diag(args, model, scorer, lm, write_json):
    import torch.distributed as dist

    from route_trace import _ROUTER_RE, selected_experts

    if dist.get_world_size() != 1:
        raise SystemExit('[oraclediag] one GPU (NPROC=1)')
    routers = []
    for name, m in model[0].named_modules():
        mt = _ROUTER_RE.search(name)
        if mt and hasattr(m, 'set_oracle_input'):
            routers.append((int(mt.group(1)), m))
    routers.sort(key=lambda t: t[0])
    if not routers:
        raise SystemExit('[oraclediag] no Oracle routers')
    k = int(routers[0][1].topk)
    rec = {}
    handles, wrapped = [], []
    for li, r in routers:
        def mk(li=li, r=r):
            orig_set, orig_gate = r.set_oracle_input, r.gating

            def set_in(a, _o=orig_set):
                rec.setdefault(li, {})['a'] = a.detach().float().clone()
                return _o(a)

            def gate(inp, _o=orig_gate):
                out = _o(inp)
                rec.setdefault(li, {})['logits'] = out.detach().float().clone()
                return out

            r.set_oracle_input, r.gating = set_in, gate
            wrapped.append(r)

            def pre(mod, a, kw):
                x = a[0] if a else kw['input']
                rec.setdefault(li, {})['x'] = x.detach().float().clone()

            def post(mod, a, kw, out):
                probs, rmap = out
                rec.setdefault(li, {})['sel'] = selected_experts(probs.detach(), rmap.detach(), k)
            handles.append(r.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(r.register_forward_hook(post, with_kwargs=True))
            # the attention sink was bound to the original set_oracle_input: rebind it
            attn = [m for nm, m in model[0].named_modules() if nm.endswith(f'decoder.layers.{li}.self_attention')]
            if len(attn) != 1 or getattr(attn[0], 'oracle_sink', None) is None:
                raise SystemExit(f'[oraclediag] layer {li}: attention with oracle_sink not found')
            attn[0].oracle_sink = set_in
        mk()

    ctx = lm.enc("The capital of France is Paris. The capital of Germany is")
    cont = [20437, 13, 578, 6864, 315, 279]
    ids = [BOS] + ctx + cont
    n = len(ids)
    filler = [[BOS] + lm.enc("Lorem ipsum " * j) + lm.enc(" dolor") for j in (3, 40, 200)]

    def run(rows, L, which):
        toks = torch.stack([_pad_row(r, L) for r in rows])
        labels = torch.cat([toks[:, 1:], torch.full((toks.shape[0], 1), EOD)], 1)
        mask = torch.zeros_like(toks, dtype=torch.float)
        mask[which, : n - 1] = 1.0
        rec.clear()
        nll, _ = scorer.forward(toks, labels, mask)
        B = toks.shape[0]
        out = {}
        for li, d in rec.items():
            S = d['x'].shape[0]
            e = {'x': d['x'][:n, which], 'a': d['a'][:n, which],
                 'logits': d['logits'].reshape(S, B, -1)[:n, which],
                 'sel': d['sel'].reshape(S, B, -1)[:n, which]}
            out[li] = e
        ll = -float(nll[which, n - 1 - len(cont): n - 1].double().sum())
        return out, ll

    variants = [('len128', [ids], 128, 0), ('len256', [ids], 256, 0), ('len2048', [ids], 2048, 0),
                ('len8192', [ids], 8192, 0)]
    Lb = max(128, -(-max(len(r) for r in filler + [ids]) // 128) * 128)
    variants.append((f'batch7_len{Lb}', filler + [ids] + filler, Lb, 3))
    base, base_ll = run(*variants[0][1:])
    res = {'n_real': n, 'k': k, 'layers': [li for li, _ in routers], 'variants': {}}
    for name, rows, L, which in variants:
        cur, ll = run(rows, L, which)
        v = {'ll': ll, 'll_diff_vs_len128': ll - base_ll, 'layers': []}
        first = {}
        for li, _ in routers:
            b, c = base[li], cur[li]
            dx = float((b['x'] - c['x']).abs().max())
            da = float((b['a'] - c['a']).abs().max())
            dl = float((b['logits'] - c['logits']).abs().max())
            same = (b['sel'].long().sort(1).values == c['sel'].long().sort(1).values).all(1)
            pos = (~same).nonzero().flatten().tolist()
            sc = torch.sigmoid(b['logits']).sort(1, descending=True).values
            margin = (sc[:, k - 1] - sc[:, k])
            for key, val in (('x', dx), ('a', da), ('logits', dl)):
                if val > 0 and key not in first:
                    first[key] = li
            if pos and 'sel' not in first:
                first['sel'] = li
            v['layers'].append(dict(layer=li, max_abs_dx=dx, max_abs_da=da, max_abs_dlogit=dl, sel_diff_pos=pos,
                                    margin_at_diff=[float(margin[p]) for p in pos],
                                    min_margin=float(margin.min())))
        v['first_layer_diff'] = first
        res['variants'][name] = v
        print(f'[oraclediag] {name}: ll {ll:.6f} (vs len128 {ll - base_ll:+.6f}) first diff {first}', flush=True)
    for h in handles:
        h.remove()
    write_json(os.path.join(args.bench_out, 'oracle_diag.json'), res)
    return res
