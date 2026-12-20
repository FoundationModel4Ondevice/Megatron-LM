#!/usr/bin/env python3
"""Checkpoint checks of the E2 GPU smoke (tests/lory_smoke_gpu.sh). CPU, torch only; loads a sample of keys.

  lory_ckpt_compare.py loss  --log-a A.out --log-b B.out --iters 51 [--tol 1e-3]
      'lm loss' at the given iterations must be printed in both logs and agree within --tol (exit 1 otherwise).

  lory_ckpt_compare.py switch --base <warm iter_N> --ctrl <ctrl iter_N+1> --lory <lory iter_N+1>
                              --log-ctrl ctrl.out --log-lory lory.out --experts 16
      Optimizer-state carry-over through the upcycle (I4). Control = the 1-expert warmup checkpoint run one more
      step; Lory = the upcycled checkpoint run one step, same batch. The function is identical at the switch, so
      every non-expert parameter gets the same raw gradient in both arms and only the global clip coefficient
      differs: r = c_lory / c_ctrl = gradnorm_ctrl / gradnorm_lory (both above --clip-grad 1.0). Each optimizer
      state s with decay beta then satisfies  s_lory(N+1) - beta*s(N) = r^k * (s_ctrl(N+1) - beta*s(N))  (k = 1 for
      Adam exp_avg / MuonH momentum, 2 for exp_avg_sq), *only if* the loaded s(N) is the carried state at the right
      layout. A reset (zero) state or a misaligned Adam bucket breaks it by O(1). For the tiled experts the sum of
      the 16 blocks' increments equals r * the control's increment (sum_e dL/dW_e = dL/dW for identical experts).
      Also: the Adam update (param N+1 - param N) agrees, and common_state's optimizer step counts are equal.
      The MuonH weight update is printed but not gated (Newton-Schulz on low-rank early momenta; see cmd_switch).

  lory_ckpt_compare.py same --a <iter_M of run A> --b <iter_M of run B> --ref <iter_K of run A> --noise <iter_M of C>
      Resume (I3): A was interrupted at K and resumed from its own Lory checkpoint; B and C ran straight through from
      the same start. Training is not bitwise deterministic (the same checkpoint gives loss@K 1e-5 apart), and
      Newton-Schulz amplifies that in the MuonH weights and in the routers (zero gradient: pure noise), so the
      tolerance is the run-to-run difference: per key |A - B| <= max(3 * |B - C|, 0.02 * |A(M) - A(K)|).
      A resume that lost or misplaced state differs by O(|A(M) - A(K)|).
"""
import argparse
import importlib.util
import io
import math
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('lory_upcycle', os.path.join(HERE, '..', 'tools', 'lory_upcycle.py'))
lu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lu)

ADAM = 'chained_1.optimizer.distributed.dp_group_idx_0.gbuf_idx_0.dtype_param_torch:bfloat16.bucket_idx_0.'
MOM = 'chained_0.optimizer.state.momentum_buffer.'
FP32 = 'chained_0.optimizer.state.fp32_param.'
BETA_MUON, BETA1, BETA2 = 0.95, 0.9, 0.95   # launch.sh: muonh momentum 0.95 (EMA: lerp_), --adam-beta1/2
LAYERS = (1, 12, 23)                       # sampled MoE layers (layer 0 is dense)
EXPERT_LAYER = 12
LOSS_RE = re.compile(r' iteration +(\d+)/ .*?lm loss: ([0-9.Ee+-]+) .*?grad norm: ([0-9.Ee+-]+)')

failures = []


def check(ok, msg):
    print(('  ok   ' if ok else '  FAIL ') + msg)
    if not ok:
        failures.append(msg)


def d(t):
    return t.double()


def rel(a, b):
    return float((d(a) - d(b)).norm() / max(float(d(b).norm()), 1e-300))


def cos(a, b):
    return float((d(a) * d(b)).sum() / max(float(d(a).norm() * d(b).norm()), 1e-300))


def ratio(a, b):
    return float(d(a).norm() / max(float(d(b).norm()), 1e-300))


def parse_log(path):
    """{iteration: (lm loss, grad norm)} from a training log."""
    out = {}
    with open(path, errors='replace') as f:
        for line in f:
            m = LOSS_RE.search(line)
            if m:
                out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return out


def common_steps(blob):
    """Optimizer step counts and scheduler step from a common_state byte object."""
    blob.seek(0)
    obj = torch.load(blob, map_location='cpu', weights_only=False)
    found = {}

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ('step', 'num_steps', 'iteration') and isinstance(v, (int, float, torch.Tensor)):
                    found[f'{path}.{k}'] = float(v)
                else:
                    walk(v, f'{path}.{k}')
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f'{path}[{i}]')

    walk(obj, 'common')
    return found


def nonexpert_keys(layers=LAYERS):
    ks = []
    for L in layers:
        for w in ('self_attention.linear_qkv.weight', 'self_attention.linear_proj.weight',
                  'mlp.shared_experts.linear_fc1.weight', 'mlp.shared_experts.linear_fc2.weight'):
            ks.append(f'decoder.layers.{L}.{w}')
    ks += ['decoder.layers.0.mlp.linear_fc1.weight', 'decoder.layers.0.mlp.linear_fc2.weight']
    return ks


def expert_keys(L=EXPERT_LAYER):
    return [f'decoder.layers.{L}.mlp.experts.linear_fc1.weight', f'decoder.layers.{L}.mlp.experts.linear_fc2.weight']


def cmd_loss(a):
    la, lb = parse_log(a.log_a), parse_log(a.log_b)
    for it in a.iters:
        va, vb = la.get(it), lb.get(it)
        if va is None or vb is None:
            check(False, f'loss@{it}: missing ({a.log_a}: {va}, {a.log_b}: {vb})')
            continue
        diff = abs(va[0] - vb[0])
        check(diff < a.tol, f'loss@{it}: {va[0]:.6f} vs {vb[0]:.6f}  |diff| {diff:.2e} < {a.tol:g}')


def cmd_switch(a):
    it = int(re.search(r'iter_(\d+)', a.ctrl.rstrip('/')).group(1))
    gc = parse_log(a.log_ctrl).get(it)
    gl = parse_log(a.log_lory).get(it)
    if gc is None or gl is None:
        check(False, f'grad norm at {it} missing (ctrl {gc}, lory {gl})')
        return
    check(gc[1] > 1.0 and gl[1] > 1.0, f'both grad norms above clip 1.0 (ctrl {gc[1]}, lory {gl[1]})')
    r = gc[1] / gl[1]
    print(f'  clip-coefficient ratio r = c_lory/c_ctrl = {gc[1]}/{gl[1]} = {r:.4f}')
    ne = nonexpert_keys()
    adam = [ADAM + n for n in ('exp_avg', 'exp_avg_sq', 'param')]
    keys = adam + [MOM + k for k in ne] + [FP32 + k for k in ne] + ['common_state/shard_0_1']
    ek = expert_keys()
    base = lu.read_dcp(a.base, keys + [MOM + k for k in ek])
    ctrl = lu.read_dcp(a.ctrl, keys + [MOM + k for k in ek])
    lory = lu.read_dcp(a.lory, keys + [MOM + k for k in ek])

    print('[I4] common_state step counters (ctrl vs lory)')
    sc, sl = common_steps(ctrl['common_state/shard_0_1']), common_steps(lory['common_state/shard_0_1'])
    check(len(sc) > 0 and sc == sl, f'{len(sc)} step/iteration counters equal: {sorted(set(sc.values()))}')

    def state_check(name, s0, sc_, sl_, beta, power):
        inc_c, inc_l = sc_ - beta * s0, sl_ - beta * s0
        want = r ** power
        c = cos(inc_l, inc_c)
        q = ratio(inc_l, inc_c) / want
        carried = rel(sl_, sc_)
        reset = rel(sc_ - beta * s0, sc_)   # how far a reset (zero-start) state would land from the control
        check(c > 0.99 and abs(q - 1) < 0.05 and carried < 0.25 * reset,
              f'{name}: increment cos {c:.5f}, |inc_lory|/|inc_ctrl| / r^{power} = {q:.4f}; '
              f'rel(lory, ctrl) {carried:.3e} vs reset counterfactual {reset:.3e}')

    print('[I4] Adam (chained_1) flat bucket: embeddings + norms')
    state_check('exp_avg', base[ADAM + 'exp_avg'], ctrl[ADAM + 'exp_avg'], lory[ADAM + 'exp_avg'], BETA1, 1)
    state_check('exp_avg_sq', base[ADAM + 'exp_avg_sq'], ctrl[ADAM + 'exp_avg_sq'], lory[ADAM + 'exp_avg_sq'], BETA2, 2)
    dp_c = ctrl[ADAM + 'param'] - base[ADAM + 'param']
    dp_l = lory[ADAM + 'param'] - base[ADAM + 'param']
    check(cos(dp_l, dp_c) > 0.99 and abs(ratio(dp_l, dp_c) - 1) < 0.05,
          f'Adam update (param N+1 - N): cos {cos(dp_l, dp_c):.5f}, norm ratio {ratio(dp_l, dp_c):.4f}')

    print('[I4] MuonH momentum, non-expert params (layers %s + dense layer 0)' % (LAYERS,))
    for k in ne:
        state_check(k, base[MOM + k], ctrl[MOM + k], lory[MOM + k], BETA_MUON, 1)
    # Diagnostic only, not a gate: at step ~50 the MuonH momenta are numerically low-rank (E2 fix 1: 99% of the
    # singular values of linear_proj/qkv momentum are < 1% of the largest), and Newton-Schulz lifts those near-zero
    # directions towards 1, so a 0.5% input difference can turn the update by tens of degrees (cos 0.5-0.99 measured)
    # although the exact polar factors U V^T of the two momenta agree to cos 0.9999. The carry-over is decided by the
    # optimizer *state* checks above and below.
    print('[I4] (info) MuonH update of non-expert params (fp32 main copy, N+1 - N), not gated')
    for k in ne:
        dc, dl = ctrl[FP32 + k] - base[FP32 + k], lory[FP32 + k] - base[FP32 + k]
        print(f'  info {k}: cos {cos(dl, dc):.5f}, norm ratio {ratio(dl, dc):.4f}')

    print(f'[I4] MuonH momentum of the tiled experts (layer {EXPERT_LAYER}): sum over {a.experts} blocks')
    for k in ek:
        s0, sc_, sl_ = base[MOM + k], ctrl[MOM + k], lory[MOM + k]
        blocks = (sl_ - BETA_MUON * s0.repeat(a.experts, 1)).reshape(a.experts, *s0.shape)
        inc_c = sc_ - BETA_MUON * s0
        tot = blocks.sum(0)
        c = cos(tot, inc_c)
        q = ratio(tot, inc_c) / r
        # carried: each block = beta*s0 + its own share; reset would make each block only its share.
        per_block = max(rel(sl_.reshape(a.experts, *s0.shape)[e], sc_) for e in range(a.experts))
        reset = rel(inc_c / a.experts, sc_)
        check(c > 0.99 and abs(q - 1) < 0.05 and per_block < 0.25 * reset,
              f'{k}: sum-of-blocks increment cos {c:.5f}, ratio / r = {q:.4f}; '
              f'max block rel(lory_e, ctrl) {per_block:.3e} vs reset counterfactual {reset:.3e}')


def cmd_same(a):
    ne = nonexpert_keys()
    keys = ([ADAM + n for n in ('exp_avg', 'exp_avg_sq', 'param')]
            + [p + k for p in (MOM, FP32) for k in ne + expert_keys()]
            + [p + f'decoder.layers.{L}.mlp.router.weight' for p in (MOM, FP32) for L in LAYERS])
    A, B, R = lu.read_dcp(a.a, keys), lu.read_dcp(a.b, keys), lu.read_dcp(a.ref, keys)
    C = lu.read_dcp(a.noise, keys)
    print(f'[I3] {len(keys)} state tensors: resumed (A) vs uninterrupted (B); noise floor B vs C (both uninterrupted)')
    worst = 0.0
    for k in keys:
        moved = float(d(A[k] - R[k]).norm())
        diff = float(d(A[k] - B[k]).norm())
        noise = float(d(B[k] - C[k]).norm())
        tol = max(3 * noise, 0.02 * moved)
        worst = max(worst, diff / max(tol, 1e-300))
        check(diff <= tol, f'{k.replace("chained_", "c")}: |A-B| {diff:.3e}, |B-C| {noise:.3e}, '
                           f'|A(M)-A(K)| {moved:.3e}, |A-B|/tol {diff / max(tol, 1e-300):.2f}')
    print(f'  worst |A-B|/tol {worst:.2f}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('loss')
    p.add_argument('--log-a', required=True)
    p.add_argument('--log-b', required=True)
    p.add_argument('--iters', type=int, nargs='+', required=True)
    p.add_argument('--tol', type=float, default=1e-3)
    p = sub.add_parser('switch')
    for n in ('--base', '--ctrl', '--lory', '--log-ctrl', '--log-lory'):
        p.add_argument(n, required=True)
    p.add_argument('--experts', type=int, default=16)
    p = sub.add_parser('same')
    for n in ('--a', '--b', '--ref', '--noise'):
        p.add_argument(n, required=True)
    a = ap.parse_args(argv)
    {'loss': cmd_loss, 'switch': cmd_switch, 'same': cmd_same}[a.cmd](a)
    if failures:
        print(f'FAIL ({len(failures)})')
        return 1
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
