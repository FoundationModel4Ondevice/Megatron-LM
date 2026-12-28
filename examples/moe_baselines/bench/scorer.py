"""Megatron-side scoring for the offline benchmark evaluation (bench_eval.py).

Every forward goes through the run's own ``pretrain_gpt.forward_step`` (so ``<chunk>`` markers,
marker routing and any preset-specific batch handling are exactly as in training), with a loss
function that only stashes the per-token NLL, and a forward hook on the output layer that stashes
the per-position argmax (for lm-eval's ``is_greedy`` and for greedy generation).

Conventions
* Every sequence is ``BOS + tokens`` (training documents start with BOS 128000).
* Right padding with EOD to a multiple of 128; padded positions are never read (causal attention,
  dropless routing).
* With markers, outputs are mapped back to real-token order with the micro-batch's marker layout
  (``is_marker``), so scores always refer to the same real targets for every model.
* All ranks run the same number of forwards (expert-parallel dispatch is a collective): work is
  dealt round-robin and ranks without work run a fully-masked dummy row. TP = PP = CP = 1, so every
  rank is a data-parallel replica of the dense part and WORLD is the lockstep group.
  NOTE (2026-12-22): only EP 1 is validated for lm-eval scoring. At EP 4 (token_qb) short-request
  scores drifted (selftest (a) |diff| 0.03; ARC-C per-choice up to 0.5 nats vs EP 1), cause not found.
  Paloma-style 8192 rows agree at EP 4.
* Lory (``LoryMLP`` layers): its first segment routes on its own mean, so right padding would enter
  the routing. loglikelihood / generate therefore use the paper's inference routing (Lory App. G.2,
  ``lory.lory_prompt_routing``): each row's merge is decided once from the mean over its prompt
  (BOS + context; padding and continuation excluded) and used for every position. ``forward``
  without ``prompt_lens`` (Paloma-style rows) keeps the training (segment) routing. Every other model
  ignores ``prompt_lens``.
"""
from __future__ import annotations

import contextlib
import math
import time
from functools import partial
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

BOS, EOD = 128000, 128001


def _has_lory(model) -> bool:
    try:
        from megatron.core.transformer.moe.lory import LoryMLP
    except ImportError:
        return False
    return any(isinstance(m, LoryMLP) for chunk in model for m in chunk.modules())


def _pad_len(n: int, multiple: int) -> int:
    return max(multiple, int(math.ceil(n / multiple)) * multiple)


class Scorer:
    def __init__(self, model, forward_step, fb_func, pg_collection, args, vocab_size: int,
                 max_tokens: int = 32768, max_len: int = 8192):
        from megatron.core.utils import get_attr_wrapped_model

        self.model = model
        self.fb = fb_func
        self.pgc = pg_collection
        self.args = args
        self.vocab = vocab_size
        self.max_tokens = max_tokens
        self.max_len = max_len
        interval = getattr(args, 'chunk_marker_interval', 0) or 0
        self.marker_interval = interval
        # Rows are right-padded to a multiple of 128: at a padded length of 64 the same request scored
        # differently (dense: 0.03 nats over 6 tokens, and not the same value in two processes; cause
        # not identified), while lengths 128/256/2048/8192 agree bitwise across runs.
        self.multiple = 128 if not interval else math.lcm(128, interval)
        self.lory = _has_lory(model)
        self.lory_prompt = self.lory  # selftest switches it off for the training-layout anchor
        self.step = partial(forward_step, loss_func=self._loss)
        self._nll: Optional[torch.Tensor] = None
        self._argmax: Optional[torch.Tensor] = None
        out_layer = get_attr_wrapped_model(model[0], 'output_layer')
        out_layer.register_forward_hook(self._hook)
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.forwards = 0
        self.dummy_forwards = 0

    # --- model plumbing -------------------------------------------------------------------
    def _hook(self, module, inputs, output):
        logits = output[0] if isinstance(output, tuple) else output  # [s, b, V]
        self._argmax = logits[..., : self.vocab].argmax(dim=-1).transpose(0, 1).contiguous()

    def _loss(self, loss_mask, output_tensor, *, model=None):
        self._nll = output_tensor.detach().float()
        z = output_tensor.sum() * 0.0
        return z, loss_mask.sum().to(torch.int).detach(), {"n": loss_mask.sum().detach()}

    def _route_ctx(self, prompt_lens):
        """Lory prompt routing for this forward (no-op for every other model / without lengths)."""
        if not (self.lory and self.lory_prompt and prompt_lens is not None):
            return contextlib.nullcontext()
        from megatron.core.transformer.moe.lory import lory_prompt_routing

        return lory_prompt_routing(list(prompt_lens))

    def forward(self, tokens: torch.Tensor, labels: torch.Tensor, loss_mask: torch.Tensor,
                prompt_lens: Optional[Sequence[int]] = None):
        """tokens/labels/loss_mask: CPU [B, L]. Returns per-token NLL and argmax, [B, L] (real-token
        order), on GPU. ``prompt_lens`` [B]: leading prompt positions per row (used by Lory only)."""
        b, l = tokens.shape
        batch = {
            "tokens": tokens, "labels": labels, "loss_mask": loss_mask.float(),
            "position_ids": torch.arange(l, dtype=torch.long).unsqueeze(0).expand(b, l).contiguous(),
        }
        self._nll = self._argmax = None
        with torch.no_grad(), self._route_ctx(prompt_lens):
            self.fb(
                forward_step_func=self.step, data_iterator=iter([batch]), model=self.model,
                num_microbatches=1, seq_length=l, micro_batch_size=b, forward_only=True,
                pg_collection=self.pgc,
            )
        self.forwards += 1
        nll, am = self._nll, self._argmax
        if nll is None or am is None:
            raise RuntimeError("forward produced no NLL / logits (loss func or output hook not hit)")
        if self.marker_interval:
            from megatron.core.transformer.marker_attention import get_marker_layout

            real = ~get_marker_layout().is_marker[0].to(nll.device)
            nll, am = nll[:, real], am[:, real]
        if nll.shape != (b, l) or am.shape != (b, l):
            raise RuntimeError(f"unexpected output shapes {tuple(nll.shape)} {tuple(am.shape)} for {(b, l)}")
        return nll, am

    def _dummy(self):
        t = torch.full((1, self.multiple), EOD, dtype=torch.long)
        t[0, 0] = BOS
        self.forward(t, t.clone(), torch.zeros_like(t, dtype=torch.float), prompt_lens=[1])
        self.dummy_forwards += 1

    def lockstep(self, work: Iterator[Callable[[], None]]):
        """Run this rank's thunks (each does exactly one forward) in lockstep with all ranks."""
        flag = torch.zeros(1, dtype=torch.int32, device="cuda")
        it = iter(work)
        while True:
            thunk = next(it, None)
            flag.fill_(0 if thunk is None else 1)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag.item() == 0:
                return
            if thunk is None:
                self._dummy()
            else:
                thunk()

    def gather(self, local: dict) -> dict:
        objs = [None] * self.world
        dist.all_gather_object(objs, local)
        out = {}
        for o in objs:
            out.update(o)
        return out

    # --- loglikelihood ----------------------------------------------------------------------
    def _seq(self, ctx: Sequence[int], cont: Sequence[int]) -> Tuple[List[int], int]:
        full = [BOS] + list(ctx) + list(cont)
        if len(full) > self.max_len + 1:
            full = [BOS] + full[-self.max_len:]
            self.truncated += 1
        return full, len(cont)

    def loglikelihood(self, items: List[Tuple[Sequence[int], Sequence[int]]]) -> List[Tuple[float, bool]]:
        """items: (context ids, continuation ids) without BOS. Returns (sum logprob, is_greedy)."""
        self.truncated = 0
        seqs = [self._seq(c, x) for c, x in items]
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))
        batches, cur, cur_len = [], [], 0
        for i in order:
            L = _pad_len(len(seqs[i][0]) - 1, self.multiple)
            if cur and (len(cur) + 1) * max(cur_len, L) > self.max_tokens:
                batches.append(cur)
                cur, cur_len = [], 0
            cur.append(i)
            cur_len = max(cur_len, L)
        if cur:
            batches.append(cur)
        mine = batches[self.rank :: self.world]
        local = {}

        def run(idx):
            L = _pad_len(max(len(seqs[i][0]) - 1 for i in idx), self.multiple)
            tok = torch.full((len(idx), L), EOD, dtype=torch.long)
            lab = torch.full((len(idx), L), EOD, dtype=torch.long)
            msk = torch.zeros((len(idx), L))
            plen = []
            for r, i in enumerate(idx):
                full, nc = seqs[i]
                n = len(full) - 1
                tok[r, :n] = torch.tensor(full[:-1])
                lab[r, :n] = torch.tensor(full[1:])
                msk[r, n - nc : n] = 1
                plen.append(max(1, n - nc + 1))  # BOS + context (input positions before the first target)
            nll, am = self.forward(tok, lab, msk, prompt_lens=plen)
            m = msk.cuda().bool()
            labc = lab.cuda()
            ll = (-(nll * m).sum(1)).double().cpu().tolist()
            greedy = ((am == labc) | ~m).all(1).cpu().tolist()
            for r, i in enumerate(idx):
                local[i] = (ll[r], bool(greedy[r]))

        self.lockstep(partial(run, b) for b in mine)
        res = self.gather(local)
        assert len(res) == len(items), (len(res), len(items))
        return [res[i] for i in range(len(items))]

    # --- greedy generation ------------------------------------------------------------------
    def generate(self, items, decode: Callable[[List[int]], str], max_rows: int = 64,
                 return_ids: bool = False):
        """items: (context ids without BOS, until strings, max_gen_toks). Greedy, no KV cache: every
        step recomputes the whole sequence through forward_step. Returns continuation strings cut
        at the first stop string (stop strings are not included), like lm-eval's HF model."""
        order = sorted(range(len(items)), key=lambda i: -len(items[i][0]))
        mine = order[self.rank :: self.world]
        groups = [mine[k : k + max_rows] for k in range(0, len(mine), max_rows)]
        local = {}

        def cut(text, until):
            pos = [text.find(u) for u in until if u and u in text]
            return text[: min(pos)] if pos else None

        def work():
            for g in groups:
                rows = {i: [BOS] + list(items[i][0]) for i in g}
                plen0 = {i: len(rows[i]) for i in g}  # prompt fixed for the whole generation (Lory)
                gen = {i: [] for i in g}
                active = list(g)
                while active:
                    def step(active=tuple(active)):
                        lens = [len(rows[i]) for i in active]
                        L = _pad_len(max(lens), self.multiple)
                        tok = torch.full((len(active), L), EOD, dtype=torch.long)
                        for r, i in enumerate(active):
                            tok[r, : lens[r]] = torch.tensor(rows[i])
                        _, am = self.forward(tok, tok.clone(), torch.zeros((len(active), L)),
                                             prompt_lens=[min(plen0[i], lens[r]) for r, i in enumerate(active)])
                        nxt = am[torch.arange(len(active), device=am.device),
                                 torch.tensor(lens, device=am.device) - 1].cpu().tolist()
                        for r, i in enumerate(active):
                            rows[i].append(nxt[r])
                            gen[i].append(nxt[r])
                    yield step
                    still = []
                    for i in active:
                        until, max_new = items[i][1], items[i][2]
                        text = decode(gen[i])
                        c = cut(text, until)
                        if c is not None:
                            local[i] = (c, gen[i])
                        elif gen[i][-1] == EOD or len(gen[i]) >= max_new or len(rows[i]) >= self.max_len:
                            local[i] = (decode([t for t in gen[i] if t != EOD]), gen[i])
                        else:
                            still.append(i)
                    active = still

        self.lockstep(work())
        res = self.gather(local)
        assert len(res) == len(items), (len(res), len(items))
        return [res[i] if return_ids else res[i][0] for i in range(len(items))]
