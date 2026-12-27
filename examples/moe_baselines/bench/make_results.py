#!/usr/bin/env python3
"""Collect bench results into a markdown table.

  python make_results.py <results_root> <label>=<run> [<label>=<run> ...]

Reads <results_root>/<run>/{paloma,pg19,selftest,load_info}.json and lmeval_<task>_<k>shot.json
(raw lm-eval output). Prints the main table (value +- stderr, in %) and a secondary table with
the other metric of each task.
"""
import json
import math
import os
import sys

# column, task file stem, metric key, secondary metric key, chance (%)
COLS = [
    ('MMLU (5s, acc)', 'mmlu_5shot', 'mmlu', 'acc,none', None, 25.0),
    ('ARC-C (0s, acc_norm)', 'arc_challenge_0shot', 'arc_challenge', 'acc_norm,none', 'acc,none', 25.0),
    ('HellaSwag (0s, acc_norm)', 'hellaswag_0shot', 'hellaswag', 'acc_norm,none', 'acc,none', 25.0),
    ('WinoGrande (0s, acc)', 'winogrande_0shot', 'winogrande', 'acc,none', None, 50.0),
    ('GSM8K (8s CoT, EM strict)', 'gsm8k_cot_8shot', 'gsm8k_cot', 'exact_match,strict-match',
     'exact_match,flexible-extract', 0.0),
    ('PIQA (0s, acc_norm)', 'piqa_0shot', 'piqa', 'acc_norm,none', 'acc,none', 50.0),
    ('LAMBADA (0s, acc)', 'lambada_openai_0shot', 'lambada_openai', 'acc,none', 'perplexity,none', 0.0),
    ('SciQ (0s, acc_norm)', 'sciq_0shot', 'sciq', 'acc_norm,none', 'acc,none', 25.0),
    ('WebQS (1s, EM)', 'webqs_1shot', 'webqs', 'exact_match,none', None, 0.0),
]


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def fmt(res, key):
    if res is None or key not in res:
        return 'n/a'
    v = res[key]
    se = res.get(key.replace(',', '_stderr,', 1))
    if key.startswith('perplexity'):
        return f'{v:.2f}' + (f' ± {se:.2f}' if isinstance(se, float) else '')
    return f'{100 * v:.2f}' + (f' ± {100 * se:.2f}' if isinstance(se, (int, float)) else '')


def main():
    root = sys.argv[1]
    runs = [a.split('=', 1) for a in sys.argv[2:]]
    head = ['Model', 'PG19 ppl', 'PG19 bpb'] + [c[0] for c in COLS]
    rows, rows2, sec = [], [], []
    for label, run in runs:
        d = os.path.join(root, run)
        pg = load(os.path.join(d, 'pg19.json'))
        r = [label]
        if pg:
            r += [f"{math.exp(pg['paloma/pg19/loss']):.2f}", f"{pg['paloma/pg19/bpb']:.4f}"]
        else:
            r += ['n/a', 'n/a']
        r2 = [label]
        total = 0.0
        for _, stem, task, key, key2, _ in COLS:
            lm = load(os.path.join(d, f'lmeval_{stem}.json'))
            res = lm['results'].get(task) if lm else None
            r.append(fmt(res, key))
            if key2:
                r2.append(f'{key2.split(",")[0]}{"/" + key2.split(",")[1] if "none" not in key2 else ""}: ' + fmt(res, key2))
            if lm:
                total += lm['bench']['seconds']
        rows.append(r)
        rows2.append(r2)
        sec.append((label, total))
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    out.append('| chance | – | – | ' + ' | '.join(f'{c[5]:.0f}' for c in COLS) + ' |')
    out.append('')
    h2 = ['Model'] + [c[0].split(' (')[0] for c in COLS if c[4]]
    out += ['| ' + ' | '.join(h2) + ' |', '|' + '---|' * len(h2)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows2]
    out.append('')
    for label, s in sec:
        out.append(f'- {label}: lm-eval wall time {s / 60:.1f} min (sum over tasks)')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
