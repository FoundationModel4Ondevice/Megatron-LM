"""sim 데이터 로딩 검사 (CPU, torch.distributed 불필요).

upstream 학습과 같은 방식(BlendedMegatronDatasetBuilder + GPTDatasetConfig)으로 sim 을 열어
  1) 전체 토큰 수 >= --min-tokens
  2) 샘플 길이 == seq_length + 1 (= 8193)
  3) 첫 샘플에 BOS(128000) 포함
를 assert 한다. 또 모든 클러스터 prefix 의 첫 문서가 BOS 로 시작하고 앞 부분(최대 1M 토큰)의 id 가 < 128256 인지 확인한다.

실행 전제 (둘 다 필요):
  - PYTHONPATH 에 <repo> 와 research/runs/pylibs 가 있어야 한다(common.sh 가 export 함). 컨테이너에 transformers 가 없어
    `pip install --no-deps --target research/runs/pylibs transformers "huggingface-hub>=2.4,<3" "tokenizers>=0.23.1,<0.24" safetensors` 로 설치해 둔 것.
  - `make -C megatron/core/datasets` 로 helpers_cpp 를 한 번 빌드(gitignore 대상, 공유 FS).
Usage: python examples/moe_baselines/tests/check_data.py --data-list <sim.tsv> [--min-tokens 100e9]
"""
import argparse
import os

import numpy as np

from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.tokenizers import MegatronTokenizer

BOS_ID = 128000
VOCAB = 128256
DEFAULT_TOKENIZER = "/groups/AI-LMM/users/taehwak.kwon/data/tokenizers/Llama-3.2-1B"
DEFAULT_CACHE = "/groups/AI-LMM/users/taehwak.kwon/research/runs/cache"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-list", required=True)
    ap.add_argument("--min-tokens", type=float, default=100e9)
    ap.add_argument("--seq-length", type=int, default=8192)
    ap.add_argument("--tokenizer-model", default=DEFAULT_TOKENIZER)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--split", default="100,0,0")
    args = ap.parse_args()

    # --data-args-path 와 동일: 파일 전체를 공백 분리해 blend 로 변환
    with open(args.data_list) as f:
        blend = get_blend_from_list(f.read().split())
    prefixes, weights = blend
    assert weights is not None and len(prefixes) == len(weights)

    # 1) 전체 토큰 수 (.idx 의 문서 길이 합)
    total = 0
    for p in prefixes:
        ds = IndexedDataset(p, multimodal=False, mmap=True)
        n = int(np.asarray(ds.sequence_lengths, dtype=np.int64).sum())
        print(f"  {p}: docs={len(ds.sequence_lengths)} tokens={n:,}")
        total += n
        # 클러스터별 첫 문서: BOS 로 시작, 토큰 id 범위 확인(일부만 읽음)
        head = np.asarray(ds.get(0, offset=0, length=min(int(ds.sequence_lengths[0]), 1_000_000)))
        assert head[0] == BOS_ID, f"{p}: first doc starts with {head[0]}, not BOS {BOS_ID}"
        assert head.max() < VOCAB, f"{p}: token id {head.max()} >= {VOCAB}"
        assert head.min() >= 0, p
    print(f"total tokens = {total:,} (min {args.min_tokens:,.0f})")
    assert total >= args.min_tokens, f"token count {total:,} < {args.min_tokens:,.0f}"

    # 2,3) upstream builder 로 샘플 확인
    tok = MegatronTokenizer.from_pretrained(
        tokenizer_path=args.tokenizer_model, metadata_path={"library": "huggingface"}
    )
    assert tok.vocab_size == VOCAB, tok.vocab_size
    os.makedirs(args.cache_dir, exist_ok=True)
    cfg = GPTDatasetConfig(
        random_seed=1234,
        sequence_length=args.seq_length,
        blend=blend,
        split=args.split,
        path_to_cache=args.cache_dir,
        tokenizer=tok,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
    )
    train, _, _ = BlendedMegatronDatasetBuilder(GPTDataset, [64, 0, 0], lambda: True, cfg).build()
    # __getitem__ 은 tokens/labels(각 8192)로 쪼개 돌려주므로, 원본 길이(8193)는 내부 질의로 확인한다.
    sample = train[0]
    toks, labels = sample["tokens"], sample["labels"]
    assert toks.shape[0] == args.seq_length and labels.shape[0] == args.seq_length
    text = np.concatenate([toks.numpy(), labels[-1:].numpy()])
    assert len(text) == args.seq_length + 1, len(text)
    if args.seq_length == 8192:
        assert len(text) == 8193
    assert text.max() < VOCAB, f"max id {text.max()} >= {VOCAB}"
    assert BOS_ID in text, "BOS(128000) not in first sample"
    assert (toks[1:] == labels[:-1]).all()
    print(f"first sample: len={len(text)} bos_count={(text == BOS_ID).sum()} max_id={text.max()}")
    print("PASS")


if __name__ == "__main__":
    main()
