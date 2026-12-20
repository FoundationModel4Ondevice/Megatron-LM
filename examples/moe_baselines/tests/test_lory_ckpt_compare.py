"""tests/lory_ckpt_compare.py (the E2 GPU smoke's checks) on synthetic logs and checkpoints. CPU only.

  pytest examples/moe_baselines/tests/test_lory_ckpt_compare.py -q
The checks must fail when they should: a loss off by >= 1e-3 or missing (I2), a reset or misaligned optimizer state (I4),
a resumed state that drifted (I3).
"""
import importlib.util
import io
import os

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('lory_ckpt_compare', os.path.join(HERE, 'lory_ckpt_compare.py'))
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)
lu = cc.lu

E = 4
GN_CTRL, GN_LORY = 5.0, 4.0
R = GN_CTRL / GN_LORY


def _log(path, lines):
    with open(path, 'w') as f:
        for it, loss, gn in lines:
            f.write(f' [2026-12-20 13:16:51.7] iteration {it:8d}/   47684 | consumed samples: 1 | '
                    f'learning rate: 1.2E-04 | global batch size:   256 | lm loss: {loss:.6E} | loss scale: 1.0 | '
                    f'grad norm: {gn:.3f} | number of skipped iterations:   0 |\n')
    return path


@pytest.fixture(autouse=True)
def _reset_failures():
    cc.failures.clear()
    yield
    cc.failures.clear()


def test_loss_pass_fail_missing(tmp_path):
    a = _log(tmp_path / 'a.out', [(51, 9.943043, 5.1)])
    assert cc.main(['loss', '--log-a', str(a), '--log-b', str(_log(tmp_path / 'b.out', [(51, 9.943043, 4.7)])),
                    '--iters', '51']) == 0
    cc.failures.clear()
    assert cc.main(['loss', '--log-a', str(a), '--log-b', str(_log(tmp_path / 'c.out', [(51, 9.944100, 4.7)])),
                    '--iters', '51']) == 1                         # |diff| 1.06e-3
    cc.failures.clear()
    assert cc.main(['loss', '--log-a', str(a), '--log-b', str(_log(tmp_path / 'd.out', [(50, 9.9, 4.7)])),
                    '--iters', '51']) == 1                         # line missing (crashed stage)


def _common(step):
    buf = io.BytesIO()
    torch.save({'iteration': step, 'optimizer': {'param_groups': [{'step': step}]}, 'opt_param_scheduler': {'num_steps': step * 256}}, buf)
    return buf


def _state_sets(g):
    """base / ctrl / lory flat state dicts (only the keys the switch check reads)."""
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    base, inc = {}, {}
    n = 64
    for name in ('exp_avg', 'exp_avg_sq', 'param'):
        base[cc.ADAM + name] = r(n).abs() if name == 'exp_avg_sq' else r(n)
        inc[cc.ADAM + name] = r(n).abs() * 0.05 if name == 'exp_avg_sq' else r(n) * 0.05
    for k in cc.nonexpert_keys():
        for p in (cc.MOM, cc.FP32):
            base[p + k] = r(6, 4)
            inc[p + k] = r(6, 4) * 0.05
    for k in cc.expert_keys():
        base[cc.MOM + k] = r(6, 4)
        inc[cc.MOM + k] = r(6, 4) * 0.05
    return base, inc


def _write(path, sd):
    os.makedirs(path)
    lu.write_dcp(sd, path)
    return path


def _switch_case(tmp_path, mode):
    g = torch.Generator().manual_seed(0)
    base, inc = _state_sets(g)
    ctrl, lory = {}, {}
    for k, s0 in base.items():
        if k.endswith('param') and k.startswith(cc.ADAM):
            ctrl[k] = s0 + inc[k]
            lory[k] = s0 + inc[k] * (1.002 if mode == 'carried' else 3.0)
            continue
        beta = cc.BETA1 if k.endswith('exp_avg') else cc.BETA2 if k.endswith('exp_avg_sq') else cc.BETA_MUON
        power = 2 if k.endswith('exp_avg_sq') else 1
        ctrl[k] = beta * s0 + inc[k]
        if any(k.endswith(e) for e in cc.expert_keys()):
            # Lory experts: block e gets share w_e of the (r-scaled) increment; carried state beta*s0 in every block.
            w = torch.softmax(torch.randn(E, generator=g), 0)
            start = s0.repeat(E, 1) * beta if mode != 'reset' else torch.zeros(E * s0.shape[0], *s0.shape[1:])
            lory[k] = start + torch.cat([w[e] * R * inc[k] for e in range(E)])
        else:
            start = beta * s0 if mode != 'reset' else 0 * s0
            lory[k] = start + (R ** power) * inc[k]
        if mode == 'misaligned' and k.startswith(cc.ADAM):
            lory[k] = torch.roll(lory[k], 7)
    for k in cc.expert_keys():
        base[cc.FP32 + k] = torch.zeros(1)   # not read by the check
    base['common_state/shard_0_1'] = _common(50)
    ctrl['common_state/shard_0_1'] = _common(51)
    lory['common_state/shard_0_1'] = _common(51 if mode != 'step_reset' else 1)
    for k in cc.nonexpert_keys():   # MuonH update direction: same in both arms
        ctrl[cc.FP32 + k] = base[cc.FP32 + k] + inc[cc.FP32 + k]
        lory[cc.FP32 + k] = base[cc.FP32 + k] + inc[cc.FP32 + k] * 1.01
    root = tmp_path / mode
    b = _write(str(root / 'warm' / 'iter_0000050'), base)
    c = _write(str(root / 'ctrl' / 'iter_0000051'), ctrl)
    lo = _write(str(root / 'lory' / 'iter_0000051'), lory)
    lc = _log(root / 'ctrl.out', [(51, 9.9, GN_CTRL)])
    ll = _log(root / 'lory.out', [(51, 9.9, GN_LORY)])
    return cc.main(['switch', '--base', b, '--ctrl', c, '--lory', lo, '--log-ctrl', str(lc), '--log-lory', str(ll),
                    '--experts', str(E)])


def test_switch_carried_passes(tmp_path):
    assert _switch_case(tmp_path, 'carried') == 0


@pytest.mark.parametrize('mode', ['reset', 'misaligned', 'step_reset'])
def test_switch_detects_lost_state(tmp_path, mode):
    assert _switch_case(tmp_path, mode) == 1


def test_same(tmp_path):
    g = torch.Generator().manual_seed(1)
    keys = ([cc.ADAM + n for n in ('exp_avg', 'exp_avg_sq', 'param')]
            + [p + k for p in (cc.MOM, cc.FP32) for k in cc.nonexpert_keys() + cc.expert_keys()]
            + [p + f'decoder.layers.{L}.mlp.router.weight' for p in (cc.MOM, cc.FP32) for L in cc.LAYERS])
    ref = {k: torch.randn(8, generator=g) for k in keys}
    a = {k: v + torch.randn(8, generator=g) for k, v in ref.items()}          # moved by O(1) between K and M
    b_ok = {k: v + 1e-4 * torch.randn(8, generator=g) for k, v in a.items()}  # nondeterminism-sized
    c = {k: v + 1e-4 * torch.randn(8, generator=g) for k, v in b_ok.items()}  # run-to-run noise floor
    k0 = cc.MOM + cc.nonexpert_keys()[0]
    noisy = cc.FP32 + cc.nonexpert_keys()[1]
    for d_ in (a, b_ok, c):   # a key with large run-to-run noise (NS-amplified): tolerated through the floor
        d_[noisy] = ref[noisy] + 0.5 * torch.randn(8, generator=g)
    a_bad = dict(a)
    a_bad[k0] = a[k0] + 0.1 * torch.randn(8, generator=g)          # resumed run: one state drifted beyond the floor
    pr, pa, pc = _write(str(tmp_path / 'r'), ref), _write(str(tmp_path / 'a'), a), _write(str(tmp_path / 'c'), c)
    pok, pbad = _write(str(tmp_path / 'bok'), b_ok), _write(str(tmp_path / 'abad'), a_bad)
    assert cc.main(['same', '--a', pa, '--b', pok, '--ref', pr, '--noise', pc]) == 0
    cc.failures.clear()
    assert cc.main(['same', '--a', pbad, '--b', pok, '--ref', pr, '--noise', pc]) == 1
