"""lm-evaluation-harness model backed by the Megatron scorer (scorer.py).

lm-eval builds the requests (prompts, few-shot sampling) and computes the metrics; this class only
tokenizes and scores. Every rank runs lm-eval identically (same seeds, same request list); the
scorer splits the work across ranks and all-gathers the answers, so lm-eval sees world_size 1.

Tokenization follows lm-eval's HFLM: trailing whitespace of the context moves to the continuation,
``whole = enc(context + continuation)``, ``context_enc = enc(context)``, continuation =
``whole[len(context_enc):]``. Encoding is the training tokenizer file (tokenizers.Tokenizer,
add_special_tokens=False); the scorer prepends BOS.
"""
from __future__ import annotations

import os
from typing import List, Tuple

from lm_eval.api.model import LM


class MegatronLM(LM):
    def __init__(self, scorer, tokenizer_dir: str, gen_rows: int = 64, max_gen_toks: int = 256):
        super().__init__()
        from tokenizers import Tokenizer

        self.scorer = scorer
        self.tok = Tokenizer.from_file(os.path.join(tokenizer_dir, 'tokenizer.json'))
        self.gen_rows = gen_rows
        self.max_gen_toks = max_gen_toks

    def enc(self, s: str) -> List[int]:
        return self.tok.encode(s, add_special_tokens=False).ids

    def dec(self, ids: List[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
        n = len(context) - len(context.rstrip())
        if n > 0:
            continuation = context[-n:] + continuation
            context = context[:-n]
        whole = self.enc(context + continuation)
        ctx = self.enc(context)
        return ctx, whole[len(ctx):]

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        items = []
        for r in requests:
            context, continuation = r.args
            if context == "":
                items.append(([], self.enc(continuation)))
            else:
                items.append(self.encode_pair(context, continuation))
        return self.scorer.loglikelihood(items)

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("rolling loglikelihood: use the Paloma-style stream scorer (PG19)")

    def generate_until(self, requests, disable_tqdm: bool = False):
        items = []
        eos_text = self.dec([128001])
        for r in requests:
            context, kw = r.args
            kw = dict(kw or {})
            if kw.get('do_sample'):
                raise ValueError('only greedy generation is supported')
            until = kw.get('until') or []
            if isinstance(until, str):
                until = [until]
            until = list(until) + [eos_text]
            items.append((self.enc(context), until, int(kw.get('max_gen_toks', self.max_gen_toks))))
        return self.scorer.generate(items, self.dec, max_rows=self.gen_rows)
