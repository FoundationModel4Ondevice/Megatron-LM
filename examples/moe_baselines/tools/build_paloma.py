#!/usr/bin/env python3
"""Paloma 검증 데이터 빌더(task F2): subset 별 Megatron indexed dataset + manifest(JSON).

  python build_paloma.py [--raw DIR] [--out DIR] [--tokenizer DIR] [--subsets a,b,...]

원본: <raw>/<subset>/val/*.jsonl.gz (allenai/paloma val, 필드 "text"). 파일 이름 순, 파일 안 줄 순으로 읽는다.
문서 = BOS(128000) + encode(text, add_special_tokens=False) + EOD(128001), int32. 학습 데이터(fwe-simbatch
write_bins.py st_tokenize)와 같은 토크나이저 파일·같은 호출(tokenizers.Tokenizer.encode_batch)·같은 규칙이다.
subset 하나 = Megatron indexed dataset 하나(<out>/<subset>.{bin,idx}, 문서 하나 = sequence 하나). 문서를 순서대로
이어 붙인 .bin 전체가 평가 스트림이다(megatron/training/paloma_eval.py).

manifest(<out>/manifest.json) 의 subset 별 값:
  docs, tokens(BOS/EOD 포함 스트림 길이 T), utf8_bytes(토크나이즈한 text 그대로의 UTF-8 바이트 수, bpb 분모),
  scored_targets = (T - 1) - #{p < T-1 : stream[p] == EOD}: 평가에서 loss 에 들어가는 target 수.
    학습의 --eod-mask-loss 와 같은 규칙(입력이 EOD 인 위치의 target, 즉 다음 문서의 BOS 는 제외)이다.
    문서마다 본문 토큰 + EOD 가 target 이고 BOS 는 target 이 아니다. 평가가 매번 이 수와 맞는지 검사한다.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import sys
import time

import numpy as np

RAW = '/groups/AI-LMM/users/taehwak.kwon/data/paloma/raw'
OUT = '/groups/AI-LMM/users/taehwak.kwon/data/paloma/llama32'
TOKENIZER = '/groups/AI-LMM/users/taehwak.kwon/data/tokenizers/Llama-3.2-1B'
# marin experiments/datasets/paloma.py 와 같은 16개
SUBSETS = [
    '4chan_meta_sep', 'c4_100_domains', 'c4_en', 'dolma-v1_5', 'dolma_100_programing_languages',
    'dolma_100_subreddits', 'falcon-refinedweb', 'gab', 'm2d2_s2orc_unsplit', 'm2d2_wikipedia_unsplit',
    'manosphere_meta_sep', 'mc4', 'ptb', 'redpajama', 'twitterAAE_HELM_fixed', 'wikitext_103',
]
BATCH = 2048


def scored_targets(stream, eod):
    """평가에서 loss 에 들어가는 target 수: 모든 위치 p < T-1 의 target stream[p+1] 중 입력이 EOD 가 아닌 것."""
    return int(len(stream) - 1 - np.count_nonzero(stream[:-1] == eod))


def write_idx(path, seq_lens):
    """Megatron IndexedDataset .idx (version 1, int32, 문서 하나 = sequence 하나)."""
    from struct import pack
    seq_lens = np.asarray(seq_lens, np.int32)
    ptr = np.zeros(len(seq_lens), np.int64)
    if len(seq_lens) > 1:
        ptr[1:] = np.cumsum(seq_lens[:-1].astype(np.int64)) * 4
    doc_idx = np.arange(len(seq_lens) + 1, dtype=np.int64)
    with open(path + '.tmp', 'wb') as f:
        f.write(b'MMIDIDX\x00\x00'); f.write(pack('<Q', 1)); f.write(pack('<B', 4))  # 4 = int32
        f.write(pack('<Q', len(seq_lens))); f.write(pack('<Q', len(doc_idx)))
        f.write(seq_lens.tobytes(order='C')); f.write(ptr.tobytes(order='C')); f.write(doc_idx.tobytes(order='C'))
    os.replace(path + '.tmp', path)


def iter_texts(files):
    for fn in files:
        with gzip.open(fn, 'rt', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)['text']


def build_subset(name, raw, out, tok, bos, eod):
    files = sorted(glob.glob(os.path.join(raw, name, 'val', '*.jsonl.gz')))
    if not files:
        raise SystemExit(f'[build_paloma] {name}: 원본 파일 없음 ({raw}/{name}/val/*.jsonl.gz)')
    prefix = os.path.join(out, name)
    lens, n_bytes, buf = [], 0, []
    sha = hashlib.sha256()

    def flush(w):
        for e in tok.encode_batch(buf, add_special_tokens=False):
            arr = np.empty(len(e.ids) + 2, np.int32); arr[0] = bos; arr[1:-1] = e.ids; arr[-1] = eod
            b = arr.tobytes(); w.write(b); sha.update(b); lens.append(len(arr))
        buf.clear()

    with open(prefix + '.bin.tmp', 'wb') as w:
        for text in iter_texts(files):
            n_bytes += len(text.encode('utf-8'))
            buf.append(text)
            if len(buf) == BATCH:
                flush(w)
        if buf:
            flush(w)
    os.replace(prefix + '.bin.tmp', prefix + '.bin')
    write_idx(prefix + '.idx', lens)
    stream = np.memmap(prefix + '.bin', dtype=np.int32, mode='r')
    assert len(stream) == sum(lens)
    return dict(
        name=name, prefix=prefix, files=[os.path.relpath(f, raw) for f in files],
        docs=len(lens), tokens=int(len(stream)), utf8_bytes=int(n_bytes),
        scored_targets=scored_targets(stream, eod),
        eod_in_body=int(np.count_nonzero(stream == eod) - len(lens)),
        bos_in_body=int(np.count_nonzero(stream == bos) - len(lens)),
        bin_sha256=sha.hexdigest(),
    )


def verify_with_megatron(entry):
    """Megatron 의 IndexedDataset 으로 다시 읽어 문서 수·길이·첫/끝 토큰을 확인(컨테이너 안에서만)."""
    try:
        from megatron.core.datasets.indexed_dataset import IndexedDataset
    except ImportError:
        return False
    ds = IndexedDataset(entry['prefix'])
    assert len(ds) == entry['docs'], (len(ds), entry['docs'])
    assert int(ds.sequence_lengths.sum()) == entry['tokens']
    for i in (0, len(ds) - 1):
        d = ds[i]
        assert d[0] == 128000 and d[-1] == 128001, (entry['name'], i, d[:3], d[-3:])
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', default=RAW)
    p.add_argument('--out', default=OUT)
    p.add_argument('--tokenizer', default=TOKENIZER)
    p.add_argument('--subsets', default=','.join(SUBSETS))
    a = p.parse_args(argv)
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(a.tokenizer)
    bos, eod = hf.bos_token_id, hf.eos_token_id
    assert (bos, eod) == (128000, 128001), (bos, eod)
    tok = Tokenizer.from_file(os.path.join(a.tokenizer, 'tokenizer.json'))
    os.makedirs(a.out, exist_ok=True)
    entries = []
    for name in a.subsets.split(','):
        t0 = time.time()
        e = build_subset(name, a.raw, a.out, tok, bos, eod)
        e['megatron_read_ok'] = verify_with_megatron(e)
        entries.append(e)
        print(f"[build_paloma] {name}: docs {e['docs']:,} tokens {e['tokens']:,} scored {e['scored_targets']:,} "
              f"bytes {e['utf8_bytes']:,} bytes/token {e['utf8_bytes'] / e['scored_targets']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    manifest = dict(
        format=1,
        source='allenai/paloma val (marin experiments/datasets/paloma.py 의 16 subset)',
        raw=a.raw, tokenizer=a.tokenizer, bos=bos, eod=eod, dtype='int32',
        document='BOS + Tokenizer.encode(text, add_special_tokens=False).ids + EOD',
        scored_targets_rule='targets stream[p+1] for p < T-1 with stream[p] != EOD (training --eod-mask-loss)',
        bytes_rule="sum(len(text.encode('utf-8'))) over the tokenized texts",
        subsets=entries,
    )
    path = os.path.join(a.out, 'manifest.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(manifest, f, indent=1)
    os.replace(path + '.tmp', path)
    print(f'[build_paloma] manifest {path}: {len(entries)} subsets, '
          f"tokens {sum(e['tokens'] for e in entries):,}, scored {sum(e['scored_targets'] for e in entries):,}, "
          f"bytes {sum(e['utf8_bytes'] for e in entries):,}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
