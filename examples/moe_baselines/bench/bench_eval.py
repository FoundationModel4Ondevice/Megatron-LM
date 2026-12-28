"""Offline benchmark evaluation of a moe_baselines checkpoint (no training).

Launched by run_bench.sh under torchrun with the run's own model arguments (eval_args.py). Loads
the checkpoint (no optimizer, QB router buffers restored from the checkpoint), then runs the modes
in ``--bench-modes`` (comma list):

  paloma   the in-training Paloma scorer (megatron/training/paloma_eval.py) on --paloma-manifest:
           reproduces the logged "[paloma] iteration N" numbers.
  pg19     the same scorer on --bench-pg19-manifest (PG19 test as one stream; build_pg19.py).
  selftest scorer checks: one request alone == inside a padded batch; is_greedy on a greedy
           continuation (True) and a perturbed one (False); generate vs loglikelihood agreement.
  lmeval   lm-evaluation-harness tasks (--bench-tasks "task:shots,..."), scored by scorer.py
           through pretrain_gpt.forward_step.
  routetrace  routing trace for the swap / DRAM-residency measurement (route_trace.py, cache_sim.py,
           research/eval/MEASUREMENT.md): --bench-trace-windows evenly spaced rows of the PG19 stream
           (the pg19 mode's row grid) are traced; with --bench-trace-full-nll 1 every row is scored and
           the stream loss is compared with <bench-out>/pg19.json. One GPU, EP 1, no CUDA graphs.

Results go to --bench-out (rank 0 writes).
"""
import json
import math
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pretrain_gpt import forward_step  # noqa: E402  (the run's own forward_step)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from megatron.core.enums import ModelType  # noqa: E402
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.utils import get_attr_wrapped_model, get_model_config  # noqa: E402
from megatron.training import get_args, print_rank_0  # noqa: E402
from megatron.training.argument_utils import (  # noqa: E402
    gpt_config_from_args,
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args  # noqa: E402
from megatron.training.global_vars import set_run_config  # noqa: E402
from megatron.training.initialize import initialize_megatron  # noqa: E402


def add_bench_args(parser):
    g = parser.add_argument_group('bench eval')
    g.add_argument('--bench-modes', type=str, required=True)
    g.add_argument('--bench-out', type=str, required=True)
    g.add_argument('--bench-tasks', type=str, default='')
    g.add_argument('--bench-limit', type=float, default=None)
    g.add_argument('--bench-max-tokens', type=int, default=32768)
    g.add_argument('--bench-gen-rows', type=int, default=64)
    g.add_argument('--bench-pg19-manifest', type=str, default=None)
    g.add_argument('--bench-tag', type=str, default='')
    g.add_argument('--bench-trace-manifest', type=str, default=None,
                   help='routetrace stream (default: --bench-pg19-manifest)')
    g.add_argument('--bench-trace-subset', type=str, default=None,
                   help='manifest subset to trace (default: the only one)')
    g.add_argument('--bench-trace-windows', type=int, default=128,
                   help='evenly spaced rows to trace (<= 0: all rows)')
    g.add_argument('--bench-trace-full-nll', type=int, default=1,
                   help='1: score every row of the stream (NLL check against --bench-trace-ref)')
    g.add_argument('--bench-trace-ref', type=str, default=None,
                   help='stream-scorer json to compare the loss with (default <bench-out>/pg19.json)')
    g.add_argument('--bench-trace-tol', type=float, default=1e-4)
    g.add_argument('--bench-trace-allow-no-ref', type=int, default=0,
                   help='1: a missing reference loss is not a failure (full-NLL run without a pg19 result)')
    g.add_argument('--bench-les-k', type=int, default=8,
                   help='LES lookahead prediction width recorded (token routers only; 0 = off)')
    g.add_argument('--bench-les-norm-tol', type=float, default=0.02,
                   help='max relative error of linear(manual RMSNorm(h)) vs the dense layer\'s fused TE '
                        'LayerNormLinear output (first MoE layer\'s LES predictor input; calibrate on GPU)')
    return parser


def setup():
    args = parse_and_validate_args(
        extra_args_provider=add_bench_args, args_defaults={'tokenizer_type': 'GPT2BPETokenizer'}
    )
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    cfg = pretrain_cfg_container_from_args(args, model_cfg, data_cfg=gpt_data_config_from_args(args))
    set_run_config(cfg)
    cfg.validate()
    cfg.finalize()
    pgc = initialize_megatron(training=True)
    if not isinstance(pgc, ProcessGroupCollection):
        pgc = ProcessGroupCollection.use_mpu_process_groups()
    from megatron.training.global_vars import get_train_state
    from megatron.training.training import _get_forward_backward_func, setup_model_and_optimizer

    model, optimizer, _ = setup_model_and_optimizer(
        ModelType.encoder_or_decoder, None, {}, cfg_container=cfg, pg_collection=pgc
    )
    assert optimizer is None
    iteration = get_train_state().iteration
    for m in model:
        m.eval()
    config = get_model_config(model[0])
    fb = _get_forward_backward_func(pgc, config)
    return get_args(), cfg, model, config, fb, pgc, iteration


def qb_summary(model):
    """QB router state restored from the checkpoint (expert_bias must not be all zeros)."""
    out = []
    for name, buf in model[0].named_buffers():
        if name.endswith('expert_bias'):
            out.append((name, float(buf.float().abs().mean()), float(buf.float().std())))
    return out


def write_json(path, obj):
    if dist.get_rank() == 0:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + '.tmp', 'w') as f:
            json.dump(obj, f, indent=1, default=str)
        os.replace(path + '.tmp', path)


def run_paloma(args, model, config, fb, pgc, iteration, manifest, tag):
    import megatron.training.paloma_eval as pe

    saved = (args.paloma_manifest, args.paloma_subsets)
    args.paloma_manifest, args.paloma_subsets = manifest, None
    pe._SUBSETS = None
    t0 = time.time()
    try:
        out = pe.evaluate_paloma(forward_step, model, config, iteration, fb, pg_collection=pgc)
    finally:
        args.paloma_manifest, args.paloma_subsets = saved
        pe._SUBSETS = None
    for m in model:
        m.eval()
    out['manifest'] = manifest
    out['seconds'] = time.time() - t0
    write_json(os.path.join(args.bench_out, f'{tag}.json'), out)
    return out


def selftest(args, scorer, lm):
    """Scorer checks (rank 0 writes selftest.json):
    (a) one request scored alone == the same request inside a padded batch of other lengths;
    (b) is_greedy: True for the model's own greedy continuation (generated ids, not re-encoded),
        False after perturbing its last token;
    (c) anchor against a full 8192 training-layout row (paloma_eval.make_batch, Paloma ptb row 0):
        loglikelihood(ctx=ids[1:1025], cont=ids[1025:2049]) == sum of the row's NLL at targets
        1025..2048; and a 3-token span the full row predicts greedily gives is_greedy True.
    """
    import numpy as np

    import megatron.training.paloma_eval as pe

    res = {}
    ctx_text = "The capital of France is Paris. The capital of Germany is"
    ctx = lm.enc(ctx_text)
    text, gen_ids = scorer.generate([(ctx, ["\n\n"], 6)], lm.dec, return_ids=True)[0]
    gen_ids = [t for t in gen_ids if t != 128001][:6]
    filler = [(lm.enc("Lorem ipsum " * k), lm.enc(" dolor")) for k in (3, 40, 200)]
    alone = scorer.loglikelihood([(ctx, gen_ids)])[0]
    batched = scorer.loglikelihood(filler + [(ctx, gen_ids)] + filler)[3]
    bad = list(gen_ids)
    bad[-1] = (bad[-1] + 17) % 128000
    pert = scorer.loglikelihood([(ctx, bad)])[0]
    res.update(context=ctx_text, greedy_text=text, greedy_ids=gen_ids, alone=alone,
               in_padded_batch=batched, batch_abs_diff=abs(alone[0] - batched[0]), perturbed=pert)
    res['pass_a_batch_invariance'] = res['batch_abs_diff'] < 1e-2 and alone[1] == batched[1]
    res['pass_b_is_greedy'] = bool(alone[1]) and not bool(pert[1])

    entries = pe.load_manifest(args.paloma_manifest, 'ptb')
    stream = entries[0]['stream']
    S = args.seq_length
    if scorer.lory:
        res.update(_selftest_lory_c(args, scorer, pe, stream, S, entries[0]['eod']))
        print_rank_0(f'[bench selftest] {json.dumps(res)}')
        write_json(os.path.join(args.bench_out, 'selftest.json'), res)
        return res
    batch = pe.make_batch(stream, [(0, 0)], S, entries[0]['eod'])
    nll, am = scorer.forward(batch['tokens'], batch['labels'], torch.ones_like(batch['loss_mask']))
    nll, am = nll[0].double().cpu(), am[0].cpu()
    lab = batch['labels'][0]
    ids = [int(x) for x in np.asarray(stream[: S + 1])]
    assert ids[0] == 128000
    row_sum = -float(nll[1024:2048].sum())
    ll = scorer.loglikelihood([(ids[1:1025], ids[1025:2049])])[0]
    ok = (am == lab)
    p = next(p for p in range(1100, S - 3) if bool(ok[p:p + 3].all()))
    span = scorer.loglikelihood([(ids[1:p + 1], ids[p + 1:p + 4])])[0]
    res.update(anchor_row_sum=row_sum, anchor_ll=ll[0], anchor_abs_diff=abs(row_sum - ll[0]),
               anchor_row_greedy=bool(ok[1024:2048].all()), anchor_ll_greedy=ll[1],
               anchor_span_pos=p, anchor_span=span,
               anchor_span_row_sum=-float(nll[p:p + 3].sum()))
    res['pass_c_anchor'] = (res['anchor_abs_diff'] < 0.05 and ll[1] == res['anchor_row_greedy']
                            and bool(span[1])
                            and abs(span[0] - res['anchor_span_row_sum']) < 1e-2)
    print_rank_0(f'[bench selftest] {json.dumps(res)}')
    write_json(os.path.join(args.bench_out, 'selftest.json'), res)
    return res


def _selftest_lory_c(args, scorer, pe, stream, S, eod):
    """(c) for Lory (prompt routing, scorer.py). The row-anchor of the other models does not apply
    (a training-layout row uses segment routing, a scored request prompt routing), so:
    (c1) training-layout anchor with prompt routing switched off: loglikelihood(ctx=ids[1:1025],
         cont=ids[1025:2049]) under segment routing (length 2048 = 8 segments, no padding) == the full
         8192 row's NLL at targets 1025..2048 -- checks the scorer's BOS/target/mask plumbing for Lory;
    (c2) no leak: with prompt routing, the NLL at the prompt positions of BOS+ids[1:1025] is the same
         whether the row ends there (padded) or continues with either of two different continuations
         in one batch -- the merge depends on the prompt only, not on continuation or padding;
    (c3) generation = route once: the greedy continuation computed step by step (generate) equals the
         argmax of one forward over prompt+continuation with the prompt routing fixed.
    Also reports prompt- vs segment-routed scores of the same request (informational)."""
    import numpy as np

    out = {}
    batch = pe.make_batch(stream, [(0, 0)], S, eod)
    nll, _ = scorer.forward(batch['tokens'], batch['labels'], torch.ones_like(batch['loss_mask']))
    nll = nll[0].double().cpu()
    ids = [int(x) for x in np.asarray(stream[: S + 1])]
    assert ids[0] == 128000
    row_sum = -float(nll[1024:2048].sum())
    # segment routing needs multiples of the segment size, also for the other ranks' dummy rows
    old_mult, scorer.multiple = scorer.multiple, math.lcm(scorer.multiple, args.moe_lory_segment_size)
    scorer.lory_prompt = False
    try:
        ll_seg = scorer.loglikelihood([(ids[1:1025], ids[1025:2049])])[0]
    finally:
        scorer.lory_prompt, scorer.multiple = True, old_mult
    ll_prompt = scorer.loglikelihood([(ids[1:1025], ids[1025:2049])])[0]
    out.update(anchor_row_sum=row_sum, anchor_ll_segment=ll_seg[0], anchor_abs_diff=abs(row_sum - ll_seg[0]),
               anchor_ll_prompt_routing=ll_prompt[0], prompt_minus_segment=ll_prompt[0] - ll_seg[0])
    out['pass_c1_anchor_segment'] = out['anchor_abs_diff'] < 0.05

    P = 1025  # BOS + ids[1:1025]
    rows = [ids[:P], ids[:P] + ids[1025:2049], ids[:P] + ids[3000:4024]]
    L = 2048
    tok = torch.full((3, L), 128001, dtype=torch.long)
    lab = torch.full((3, L), 128001, dtype=torch.long)
    for r, row in enumerate(rows):
        n = min(len(row), L)
        tok[r, :n] = torch.tensor(row[:n])
        lab[r, : n - 1] = torch.tensor(row[1:n])
    nll3, _ = scorer.forward(tok, lab, torch.ones((3, L)), prompt_lens=[P, P, P])
    p3 = nll3[:, : P - 1].double().cpu()  # targets inside the prompt
    alone, _ = scorer.forward(tok[:1, :1152].clone(), lab[:1, :1152].clone(), torch.ones((1, 1152)), prompt_lens=[P])
    pa = alone[0, : P - 1].double().cpu()
    parts = dict(cont1_vs_prompt_only_in_batch=float((p3[1] - p3[0]).abs().max()),
                 cont2_vs_prompt_only_in_batch=float((p3[2] - p3[0]).abs().max()),
                 alone_len1152_vs_batch_len2048=float((pa - p3[0]).abs().max()))
    d = max(parts.values())
    out.update(noleak_max_abs_diff=d, noleak_parts=parts, noleak_prompt_nll_mean=float(p3[0].mean()))
    out['pass_c2_no_leak'] = d < 1e-2

    ctx = ids[1:200]
    _, gen = scorer.generate([(ctx, ['\x00never'], 8)], lambda t: '', return_ids=True)[0]
    seq = [128000] + ctx + gen
    t = torch.full((1, 256), 128001, dtype=torch.long)
    t[0, : len(seq)] = torch.tensor(seq)
    _, am = scorer.forward(t, t.clone(), torch.zeros((1, 256)), prompt_lens=[len(ctx) + 1])
    once = am[0, len(ctx): len(seq) - 1].cpu().tolist()
    out.update(gen_stepwise=gen, gen_route_once=once)
    out['pass_c3_generate_route_once'] = once == gen
    out['pass_c_anchor'] = out['pass_c1_anchor_segment'] and out['pass_c2_no_leak'] and out['pass_c3_generate_route_once']
    return out


def _git_commit():
    import subprocess

    try:
        c = subprocess.run(['git', '-C', REPO, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', REPO, 'diff', '--quiet']).returncode != 0
        return c + ('-dirty' if dirty else '')
    except Exception:  # noqa: BLE001
        return 'unknown'


def run_routetrace(args, model, scorer, iteration):
    """Trace the routed experts of evenly spaced stream rows (route_trace.py) and score the stream.

    Writes <bench-out>/routing/<name>.npz (cache_sim.py input) and <bench-out>/routetrace_<name>.json
    (NLL check, StickyMoE calibration statistics, recorder self-checks). Exits non-zero after writing
    if a check fails."""
    import numpy as np

    import megatron.training.paloma_eval as pe
    from route_trace import RouteRecorder, model_param_counts, save_trace, window_rows

    if dist.get_world_size() != 1 or args.expert_model_parallel_size != 1:
        raise SystemExit('[routetrace] runs on one GPU at EP 1 (NPROC=1 EP=1)')
    if (getattr(args, 'cuda_graph_impl', None) or 'none') != 'none':
        raise SystemExit('[routetrace] CUDA graphs skip the router hooks: run with --cuda-graph-impl none')
    manifest = args.bench_trace_manifest or args.bench_pg19_manifest
    if not manifest:
        raise SystemExit('[routetrace] needs --bench-trace-manifest or --bench-pg19-manifest')
    entries = pe.load_manifest(manifest, args.bench_trace_subset)
    if len(entries) != 1:
        raise SystemExit(f'[routetrace] {manifest}: pick one subset (--bench-trace-subset), have '
                         f'{[e["name"] for e in entries]}')
    e = entries[0]
    name = args.bench_tag or e['name']
    S = args.seq_length
    rows = pe.plan_rows(e['tokens'], S)
    chosen = window_rows(len(rows), args.bench_trace_windows)
    chosen_set = set(chosen)
    run_rows = range(len(rows)) if args.bench_trace_full_nll else chosen
    inner = model[0]
    rec = RouteRecorder(inner, les_k=args.bench_les_k).attach()
    counts = model_param_counts(inner, get_model_config(inner))
    print_rank_0(f'[routetrace] {name}: {len(rows)} rows of {S}, tracing {len(chosen)}, scoring '
                 f'{len(run_rows)}; {rec.L} MoE layers {sorted(set(rec.kinds))}, k={rec.k}, '
                 f'LES K={rec.les_k} {rec.les_note or ""}; params {counts}')
    wins = []
    nll_sum, scored = 0.0, 0
    t0 = time.time()
    for n, r in enumerate(run_rows):
        batch = pe.make_batch(e['stream'], [rows[r]], S, e['eod'])
        traced = r in chosen_set
        if traced:
            rec.arm()
        nll, _ = scorer.forward(batch['tokens'], batch['labels'], batch['loss_mask'])
        m = batch['loss_mask'][0].to(device=nll.device, dtype=torch.float64)
        nll_sum += float((nll[0].double() * m).sum())
        scored += int(m.sum())
        if traced:
            real = None
            if scorer.marker_interval:
                from megatron.core.transformer.marker_attention import get_marker_layout

                real = (~get_marker_layout().is_marker[0]).nonzero().squeeze(1)
            w = rec.finish(real)
            if rec.L and w['sel'].shape[1] != S:
                raise RuntimeError(f"trace has {w['sel'].shape[1]} real rows, expected {S}")
            w.update(start=np.int64(rows[r][0]), tokens=batch['tokens'][0].numpy().astype(np.int32),
                     nll=nll[0].float().cpu().numpy(), loss_mask=batch['loss_mask'][0].numpy() > 0)
            wins.append(w)
        if (n + 1) % 100 == 0:
            print_rank_0(f'[routetrace] {n + 1}/{len(run_rows)} rows, {time.time() - t0:.0f}s')
    rec.detach()
    seconds = time.time() - t0

    # --- summary ---------------------------------------------------------------------------------
    summ = dict(name=name, manifest=manifest, iteration=iteration, load=args.load, commit=_git_commit(),
                seq_length=S, rows=len(rows), traced_rows=chosen, scored_rows=len(run_rows),
                num_moe_layers=rec.L, router_kinds=sorted(set(rec.kinds)), layer_numbers=getattr(rec, 'layer_numbers', []),
                topk=rec.k, num_experts=rec.E, les_k=rec.les_k, les_note=rec.les_note, seconds=seconds, **counts)
    loss = nll_sum / scored
    tr_nll = np.concatenate([w['nll'][w['loss_mask']] for w in wins]).astype(np.float64)
    summ['traced_windows_loss'] = float(tr_nll.mean())
    check = dict(stream_loss=loss, scored_targets=scored)
    failures = []
    if args.bench_trace_full_nll:
        check['manifest_scored_targets'] = e['scored_targets']
        if scored != e['scored_targets']:
            failures.append(f"scored {scored} targets, manifest {e['scored_targets']}")
        ref_path = args.bench_trace_ref or os.path.join(args.bench_out, f"{e['name']}.json")
        if os.path.exists(ref_path):
            with open(ref_path) as f:
                ref = json.load(f)
            key = f"paloma/{e['name']}/loss"
            if key in ref:
                check.update(ref=ref_path, ref_loss=ref[key], abs_diff=abs(loss - ref[key]))
                if check['abs_diff'] > args.bench_trace_tol:
                    failures.append(f"stream loss {loss:.6f} != {ref_path} {ref[key]:.6f}")
            else:
                check['ref'] = f'{ref_path} has no {key} (no comparison)'
        else:
            check['ref'] = f'{ref_path} not found (no comparison)'
        if 'ref_loss' not in check and not args.bench_trace_allow_no_ref:
            failures.append(f"no reference loss: {check['ref']} (run the pg19 mode first, or "
                            '--bench-trace-allow-no-ref 1)')
    summ['nll_check'] = check
    if rec.L:
        summ['layout_checked_routers_per_window'] = sorted({w['layout_checked'] for w in wins})
        n_chunk = sum(1 for t in rec.token_router if not t)
        if any(w['layout_checked'] < n_chunk for w in wins):
            failures.append(f'chunk-constancy checked on fewer than the {n_chunk} chunk/stepped routers')
        if wins and 'selfcheck' in wins[0]:
            sc = np.array([w['selfcheck'] for w in wins])  # [W, L]
            summ['selection_selfcheck_min_per_layer'] = sc.min(0).tolist()
            if sc.min() < 0.999:
                failures.append(f'recomputed selection disagrees with the router (min agreement {sc.min():.5f})')
            nc = [[x for x in w['normcheck'] if x is not None] for w in wins]
            if nc and nc[0]:
                arr = np.array(nc)  # [W, L', 2]
                summ['rmsnorm_check'] = dict(max_abs_diff=float(arr[..., 0].max()),
                                             min_topk_agreement=float(arr[..., 1].min()))
                if arr[..., 1].min() < 0.99:
                    failures.append(f'manual RMSNorm top-k agreement {arr[..., 1].min():.4f} < 0.99')
        if rec.les_k:
            # first MoE layer's LES predictor input = manual RMSNorm with the dense layer's fused norm weight:
            # checked against the real fused module on every traced window (route_trace.fused_norm_linear_check)
            dc = [w.get('densecheck') for w in wins]
            tol = getattr(args, 'bench_les_norm_tol', 0.02)
            if not dc or any(d is None for d in dc):
                failures.append('LES first-MoE-layer predictor: fused-norm check missing on '
                                f'{sum(d is None for d in dc)}/{len(dc)} windows')
            else:
                rel = [d['rel_err'] for d in dc if d.get('kind') == 'fused']
                summ['les_first_layer_norm_check'] = dict(
                    kind=dc[0]['kind'], tol=tol, max_rel_err=max(rel) if rel else None,
                    max_abs_diff=max(d['max_abs'] for d in dc if d.get('kind') == 'fused') if rel else None)
                if rel and max(rel) > tol:
                    failures.append(f'LES first-MoE-layer predictor: manual RMSNorm vs fused LayerNormLinear '
                                    f'relative error {max(rel):.4g} > {tol}')
        if wins and 'lcons_sum' in wins[0]:
            lc = np.stack([w['lcons_sum'] for w in wins]).sum(0)
            pairs = float(sum(int(w['pairs']) for w in wins))
            sw = np.stack([w['switch_g'] for w in wins]).sum(0)
            per_layer = lc / pairs
            mean_l = float(per_layer.mean())
            ce = summ['traced_windows_loss']
            summ['sticky_calibration'] = dict(
                g='normalised ' + str(getattr(rec.routers[0], 'score_function', '?')),
                l_cons_per_layer=per_layer.tolist(), l_cons_layer_mean=mean_l,
                sr_g_per_layer=(sw / pairs).tolist(), sr_g_mean=float((sw / pairs).mean()), ce=ce,
                note='sticky loss = lambda * mean_l L_cons (coefficient lambda / num_moe_layers per layer)',
                lambda_for_fraction_of_ce={str(fr): (fr * ce / mean_l if mean_l > 0 else None)
                                           for fr in (0.001, 0.01, 0.1)})
    summ['failures'] = failures
    meta = dict(num_moe_layers=rec.L, num_experts=rec.E, topk=rec.k, les_k=rec.les_k,
                router_kinds=summ['router_kinds'], layer_numbers=summ['layer_numbers'], seq_length=S,
                chunk_marker_interval=getattr(args, 'chunk_marker_interval', 0) or 0,
                moe_chunk_size=getattr(args, 'moe_chunk_size', None),
                moe_stepped_segment_size=getattr(args, 'moe_stepped_segment_size', None)
                if getattr(args, 'moe_stepped', False) else None,
                iteration=iteration, load=args.load, manifest=manifest, subset=e['name'],
                rows=len(rows), traced_rows=chosen, commit=summ['commit'], **counts)
    os.makedirs(os.path.join(args.bench_out, 'routing'), exist_ok=True)
    path = os.path.join(args.bench_out, 'routing', f'{name}.npz')
    save_trace(path, wins, meta)
    summ['trace'] = path
    write_json(os.path.join(args.bench_out, f'routetrace_{name}.json'), summ)
    print_rank_0(f'[routetrace] {json.dumps({k: summ[k] for k in ("nll_check", "failures", "traced_windows_loss")})}')
    if failures:
        raise SystemExit(f'[routetrace] checks failed: {failures}')
    return summ


def _patch_multi_target_fewshot():
    """lm-eval 0.4.13 bug: a few-shot example whose target is a list of choice *indices*
    (webqs: every accepted answer) reaches build_qa_turn as ``a=[0, ...]`` and ``a[0]`` is an int,
    so any webqs run with num_fewshot > 0 asserts. Map it to the text of its first choice, as older
    lm-eval did (target list -> first target -> choice text). Only list-of-int targets with choices
    are touched."""
    import inspect

    from lm_eval.api import task as T

    cls = T.ConfigurableTask if hasattr(T.ConfigurableTask, 'build_qa_turn') else T.Task
    orig = cls.build_qa_turn
    params = list(inspect.signature(orig).parameters)

    def patched(*a, **kw):
        bound = inspect.signature(orig).bind(*a, **kw)
        ans, ch = bound.arguments.get('a'), bound.arguments.get('c')
        if isinstance(ans, list) and ans and isinstance(ans[0], int) and ch:
            bound.arguments['a'] = ch[ans[0]]
        return orig(*bound.args, **bound.kwargs)

    assert 'a' in params and 'c' in params, params
    setattr(cls, 'build_qa_turn', patched)


def probe(args, scorer, lm):
    """Diagnostic: one fixed request scored alone at several padded lengths."""
    ctx = lm.enc("The capital of France is Paris. The capital of Germany is")
    cont = [20437, 13, 578, 6864, 315, 279]
    old = scorer.multiple
    out = {}
    for mult in (64, 128, 256, 2048, 8192):
        scorer.multiple = mult
        out[mult] = scorer.loglikelihood([(ctx, cont)])[0][0]
    scorer.multiple = old
    print_rank_0(f'[bench probe] {json.dumps(out)}')


def run_lmeval(args, scorer, lm):
    import lm_eval
    from lm_eval.utils import handle_non_serializable

    from lm_eval.tasks import TaskManager

    _patch_multi_target_fewshot()
    t0 = time.time()
    tm = TaskManager()  # index the task yamls once (slow on Lustre)
    print_rank_0(f'[bench lmeval] task index built in {time.time() - t0:.0f}s')
    summary = {}
    for spec in [s for s in args.bench_tasks.split(',') if s]:
        task, shots = spec.split(':')
        t0 = time.time()
        f0, d0 = scorer.forwards, scorer.dummy_forwards
        res = lm_eval.simple_evaluate(
            model=lm, tasks=[task], num_fewshot=int(shots), limit=args.bench_limit,
            log_samples=True, random_seed=0, numpy_random_seed=1234, torch_random_seed=1234,
            fewshot_random_seed=1234, task_manager=tm,
        )
        sec = time.time() - t0
        if dist.get_rank() == 0:
            samples = res.pop('samples', {})
            res['bench'] = dict(seconds=sec, rank0_forwards=scorer.forwards - f0,
                                rank0_dummy_forwards=scorer.dummy_forwards - d0, world=scorer.world,
                                truncated=getattr(scorer, 'truncated', 0))
            os.makedirs(args.bench_out, exist_ok=True)
            with open(os.path.join(args.bench_out, f'lmeval_{task}_{shots}shot.json'), 'w') as f:
                json.dump(res, f, indent=1, default=handle_non_serializable)
            with open(os.path.join(args.bench_out, f'samples_{task}_{shots}shot.jsonl'), 'w') as f:
                for sub, rows in samples.items():
                    for r in rows:
                        f.write(json.dumps({'task': sub, **r}, default=handle_non_serializable) + '\n')
            summary[spec] = {k: v for k, v in res['results'].items()}
            print_rank_0(f'[bench lmeval] {spec}: {json.dumps(res["results"].get(task, {}), default=str)} ({sec:.0f}s)')
    return summary


def main():
    args, cfg, model, config, fb, pgc, iteration = setup()
    assert args.tensor_model_parallel_size == 1 and args.pipeline_model_parallel_size == 1
    assert args.context_parallel_size == 1
    info = dict(iteration=iteration, load=args.load, world=dist.get_world_size(),
                ep=args.expert_model_parallel_size, qb=qb_summary(model)[:3], tag=args.bench_tag)
    print_rank_0(f'[bench] loaded {json.dumps(info)}')
    write_json(os.path.join(args.bench_out, 'load_info.json'), info)
    modes = args.bench_modes.split(',')
    scorer = lm = None
    if {'selftest', 'lmeval', 'probe', 'routetrace'} & set(modes):
        from scorer import Scorer

        vocab = get_attr_wrapped_model(model[0], 'vocab_size')
        scorer = Scorer(model, forward_step, fb, pgc, args, vocab_size=min(vocab, 128256),
                        max_tokens=args.bench_max_tokens, max_len=args.seq_length)
    if {'selftest', 'lmeval', 'probe'} & set(modes):
        from megatron_lm import MegatronLM

        lm = MegatronLM(scorer, args.tokenizer_model, gen_rows=args.bench_gen_rows)
    for mode in modes:
        if mode == 'paloma':
            run_paloma(args, model, config, fb, pgc, iteration, args.paloma_manifest, 'paloma')
        elif mode == 'pg19':
            run_paloma(args, model, config, fb, pgc, iteration, args.bench_pg19_manifest, 'pg19')
        elif mode == 'probe':
            probe(args, scorer, lm)
        elif mode == 'selftest':
            selftest(args, scorer, lm)
        elif mode == 'lmeval':
            run_lmeval(args, scorer, lm)
        elif mode == 'routetrace':
            run_routetrace(args, model, scorer, iteration)
        else:
            raise SystemExit(f'unknown mode {mode}')
    dist.barrier()
    print_rank_0('[bench] done')


if __name__ == '__main__':
    main()
