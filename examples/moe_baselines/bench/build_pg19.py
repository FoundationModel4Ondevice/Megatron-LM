#!/usr/bin/env python3
"""PG19 test split as one Paloma-style evaluation stream (build_paloma.py processing).

  python build_pg19.py --books DIR --list test_files.txt --out DIR

Input: the 100 PG19 test books (official deepmind-gutenberg files ``test/<id>.txt``, listed in
deepmind/pg19 ``data/test_files.txt``), read as UTF-8 text unchanged. They are written in list
order (text mode, CRLF -> LF like the HF deepmind/pg19 loader) to ``<raw>/pg19/val/test.jsonl.gz`` (one book = one document, field "text") and built with
build_paloma.build_subset: document = BOS + encode(text) + EOD, int32, one stream; manifest with
tokens, utf8_bytes and scored_targets (training --eod-mask-loss rule). The stream is scored by
megatron/training/paloma_eval.py: non-overlapping rows of seq_length (8192) across book boundaries.
"""
import argparse
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import build_paloma  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--books', required=True)
    p.add_argument('--list', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tokenizer', default=build_paloma.TOKENIZER)
    a = p.parse_args()
    names = [l.strip() for l in open(a.list) if l.strip()]
    raw = os.path.join(a.out, 'raw')
    os.makedirs(os.path.join(raw, 'pg19', 'val'), exist_ok=True)
    with gzip.open(os.path.join(raw, 'pg19', 'val', 'test.jsonl.gz'), 'wt', encoding='utf-8') as f:
        for n in names:
            with open(os.path.join(a.books, os.path.basename(n)), encoding='utf-8') as b:  # text mode: CRLF -> LF, as deepmind/pg19 pg19.py reads
                f.write(json.dumps({'id': n, 'text': b.read()}) + '\n')
    print(f'[build_pg19] {len(names)} books')
    return build_paloma.main(['--raw', raw, '--out', a.out, '--tokenizer', a.tokenizer, '--subsets', 'pg19'])


if __name__ == '__main__':
    sys.exit(main())
