#!/usr/bin/env python3
"""Megatron arguments for an offline evaluation of a finished moe_baselines run.

  python eval_args.py <run_dir> [--ep N] [--world N] [--ckpt-step N] [--manifest PATH]

Reads the run's newest ``logs/*.args.txt`` (the exact command the launcher ran), keeps every
model-defining argument after ``pretrain_gpt.py`` and replaces the training-only ones:

* checkpoint: ``--load <run>/checkpoints --ckpt-step N`` (read only), no optimizer / RNG state,
  ``--skip-train``, ``--exit-on-missing-checkpoint``; no ``--save``, TensorBoard or GC settings.
* parallelism: TP 1, PP 1 as trained; ``--expert-model-parallel-size`` from ``--ep`` (torch_dist
  reshards the experts on load); micro batch 1, global batch = world size (only for validation,
  the evaluator builds its own batches).
* speed-only settings (launch.sh section 2b) are dropped: flex/DeepEP dispatcher -> alltoall,
  router fusion, EP comm overlap, CUDA graphs. They do not change the model's function.
* data: the training data list lives on node NVMe, so ``--mock-data`` replaces it (no dataset is
  built; the evaluator feeds its own batches through ``pretrain_gpt.forward_step``).
* Paloma: ``--paloma-manifest`` from ``--manifest`` (default: the run's own), interval 1 (needed by
  argument validation only; nothing trains).
* training-only flags of the baselines-2 runs (StickyMoE consistency loss, ReMoE router fine-tune:
  losses, router-only freeze, fine-tune load and data skip) are dropped: this worktree's parser does not
  know them and they do not change the forward (the losses return early unless training with grad
  enabled; the checkpoint holds the same tensors).

Prints one argument per line (NUL-free) for ``mapfile``.
"""
import argparse
import glob
import os
import sys

# Flags that take one value and are replaced or dropped.
DROP_WITH_VALUE = {
    '--save', '--load', '--tensorboard-dir', '--save-interval', '--data-args-path', '--data-path',
    '--data-cache-path', '--split', '--num-workers', '--micro-batch-size', '--global-batch-size',
    '--expert-model-parallel-size', '--cuda-graph-impl', '--cuda-graph-modules',
    '--moe-token-dispatcher-type', '--paloma-manifest', '--paloma-interval', '--eval-interval',
    '--eval-iters', '--distributed-timeout-minutes', '--manual-gc-interval', '--exit-interval',
    '--paloma-subsets', '--paloma-micro-batch-size', '--wandb-project', '--wandb-exp-name',
    '--ckpt-step', '--moe-flex-dispatcher-backend', '--log-interval',
    # baselines-2 (StickyMoE / ReMoE): training-only
    '--moe-router-consistency-loss-coeff', '--train-data-skip-samples', '--pretrained-checkpoint',
}
# Prefixes of training-only flags (with or without a value): ReMoE losses / schedules / metrics.
DROP_PREFIX = ('--moe-remoe-', '--no-moe-remoe-')
# Boolean flags that are dropped.
DROP_FLAG = {
    '--overlap-moe-expert-parallel-comm', '--overlap-param-gather',
    '--overlap-grad-reduce', '--log-throughput', '--moe-log-expert-load', '--moe-per-layer-logging',
    '--manual-gc', '--use-checkpoint-opt_param-scheduler', '--no-paloma-at-start',
    '--delay-wgrad-compute', '--moe-shared-expert-overlap',
    '--freeze-all-but-router', '--finetune',
}


def newest_args(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, 'logs', '*.args.txt')))
    if not files:
        raise SystemExit(f'[eval_args] no logs/*.args.txt in {run_dir}')
    return files[-1]


def model_args(path):
    with open(path) as f:
        toks = [l.rstrip('\n') for l in f]
    for i, t in enumerate(toks):
        if t.endswith('pretrain_gpt.py'):
            return toks[i + 1:]
    raise SystemExit(f'[eval_args] {path}: no pretrain_gpt.py in the command')


def build(run_dir, ep, world, ckpt_step, manifest):
    src = newest_args(run_dir)
    toks = model_args(src)
    out, i, seen = [], 0, {}
    while i < len(toks):
        t = toks[i]
        has_val = i + 1 < len(toks) and not toks[i + 1].startswith('--')
        val = toks[i + 1] if has_val else None
        if t in DROP_WITH_VALUE:
            seen[t] = val
            i += 2 if has_val else 1
            continue
        if t in DROP_FLAG:
            i += 1
            continue
        if t.startswith(DROP_PREFIX):
            i += 2 if has_val else 1
            continue
        out.append(t)
        if has_val:
            out.append(val)
            i += 2
        else:
            i += 1
    for flag in ('--tensor-model-parallel-size', '--pipeline-model-parallel-size'):
        if flag in out and out[out.index(flag) + 1] != '1':
            raise SystemExit(f'[eval_args] {flag} != 1 is not supported by the evaluator')
    if ckpt_step is None:
        with open(os.path.join(run_dir, 'checkpoints', 'latest_checkpointed_iteration.txt')) as f:
            ckpt_step = int(f.read().strip())
    out += [
        '--load', os.path.join(run_dir, 'checkpoints'), '--ckpt-step', str(ckpt_step),
        '--no-load-optim', '--no-load-rng', '--skip-train', '--exit-on-missing-checkpoint',
        '--mock-data', '--micro-batch-size', '1', '--global-batch-size', str(world),
        '--eval-iters', '0', '--eval-interval', '1000', '--log-interval', '1',
        '--distributed-timeout-minutes', '60',
        '--paloma-manifest', manifest or seen.get('--paloma-manifest') or '', '--paloma-interval', '1',
    ]
    if '--num-experts' in out:
        out += ['--expert-model-parallel-size', str(ep), '--moe-token-dispatcher-type', 'alltoall']
    return src, ckpt_step, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run_dir')
    p.add_argument('--ep', type=int, default=1)
    p.add_argument('--world', type=int, default=1)
    p.add_argument('--ckpt-step', type=int, default=None)
    p.add_argument('--manifest', default=None)
    a = p.parse_args()
    src, step, out = build(a.run_dir, a.ep, a.world, a.ckpt_step, a.manifest)
    print(f'[eval_args] from {src}, checkpoint step {step}', file=sys.stderr)
    print('\n'.join(out))


if __name__ == '__main__':
    main()
