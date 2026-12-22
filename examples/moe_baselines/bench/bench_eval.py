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

Results go to --bench-out (rank 0 writes).
"""
import json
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
    if {'selftest', 'lmeval', 'probe'} & set(modes):
        from megatron_lm import MegatronLM
        from scorer import Scorer

        vocab = get_attr_wrapped_model(model[0], 'vocab_size')
        scorer = Scorer(model, forward_step, fb, pgc, args, vocab_size=min(vocab, 128256),
                        max_tokens=args.bench_max_tokens, max_len=args.seq_length)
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
        else:
            raise SystemExit(f'unknown mode {mode}')
    dist.barrier()
    print_rank_0('[bench] done')


if __name__ == '__main__':
    main()
