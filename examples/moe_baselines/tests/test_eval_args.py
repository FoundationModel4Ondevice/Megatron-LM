"""CPU test: eval_args.py keeps the model-defining arguments and drops training-only ones, including the
baselines-2 (StickyMoE / ReMoE) flags this worktree's parser does not know.

  python -m pytest examples/moe_baselines/tests/test_eval_args.py -q
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bench'))

import eval_args  # noqa: E402


def _run(tmp_path, extra):
    run = tmp_path / 'run'
    (run / 'logs').mkdir(parents=True)
    (run / 'checkpoints').mkdir()
    (run / 'checkpoints' / 'latest_checkpointed_iteration.txt').write_text('2000\n')
    cmd = ['torchrun', '--nproc-per-node', '8', '/x/pretrain_gpt.py', '--num-layers', '24', '--num-experts', '64',
           '--moe-router-topk', '4', '--save', '/x/ck', '--global-batch-size', '256'] + extra
    (run / 'logs' / '261223_000000.args.txt').write_text('\n'.join(cmd) + '\n')
    return eval_args.build(str(run), 1, 1, None, None)


def test_baselines2_training_flags_dropped(tmp_path):
    sticky = ['--moe-router-consistency-loss-coeff', '0.3']
    remoe = ['--freeze-all-but-router', '--moe-remoe-lambda-kl', '0.45', '--moe-remoe-lags', '1,2,4,8,16',
             '--moe-remoe-track-metrics', '--no-moe-remoe-mask-doc-boundaries', '--moe-remoe-window', '16',
             '--train-data-skip-samples', '12207104', '--pretrained-checkpoint', '/x/token_qb/checkpoints',
             '--finetune', '--moe-router-skip-muon']
    _, step, out = _run(tmp_path, sticky + remoe)
    assert step == 2000
    for gone in ('--moe-router-consistency-loss-coeff', '0.3', '--freeze-all-but-router', '--moe-remoe-lambda-kl',
                 '0.45', '1,2,4,8,16', '--moe-remoe-track-metrics', '--no-moe-remoe-mask-doc-boundaries',
                 '--train-data-skip-samples', '12207104', '--pretrained-checkpoint', '/x/token_qb/checkpoints',
                 '--finetune', '--save', '/x/ck'):
        assert gone not in out, gone
    # model-defining arguments survive, the evaluator's own are appended
    assert out[:6] == ['--num-layers', '24', '--num-experts', '64', '--moe-router-topk', '4']
    assert '--moe-router-skip-muon' in out
    assert out[out.index('--load') + 1].endswith('run/checkpoints') and out[out.index('--ckpt-step') + 1] == '2000'
