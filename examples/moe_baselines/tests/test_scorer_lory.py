"""CPU tests: Lory prompt routing plumbing in the bench scorer (examples/moe_baselines/bench/scorer.py).

The scorer is built without a model or process group (``object.__new__``); ``fb`` is a fake
forward that records whether ``lory_prompt_routing`` is active and with which per-row lengths.
Checks: every non-Lory model gets exactly the old forward (routing never activated, whatever
``prompt_lens``); Lory gets BOS+context lengths per row for loglikelihood and the fixed prompt
length during generation; ``lory_prompt = False`` falls back to the training routing.

  CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python -m pytest examples/moe_baselines/tests/test_scorer_lory.py -q
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bench'))
import scorer as sc  # noqa: E402
from megatron.core.transformer.moe import lory  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_cuda(monkeypatch):
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self, *a, **k: self)


def _scorer(is_lory):
    s = object.__new__(sc.Scorer)
    s.lory = s.lory_prompt = is_lory
    s.marker_interval = 0
    s.multiple = 128
    s.max_tokens = 4096
    s.max_len = 8192
    s.vocab = 128256
    s.forwards = s.dummy_forwards = 0
    s.rank, s.world = 0, 1
    s.model = None
    s.pgc = None
    s.step = None
    s.calls = []

    def fb(*, data_iterator, **kw):
        batch = next(data_iterator)
        b, l = batch['tokens'].shape
        active = lory.lory_prompt_routing_active()
        s.calls.append((b, l, lory._PROMPT_LENGTHS.tolist() if active else None))
        s._nll = torch.zeros(b, l)
        am = torch.full((b, l), 7, dtype=torch.long)
        s._argmax = am

    s.fb = fb
    s.lockstep = lambda work: [t() for t in work]
    s.gather = lambda local: dict(local)
    return s


ITEMS = [([5, 6, 7], [8, 9]), ([1] * 300, [2]), ([4], [3, 3, 3])]


def test_non_lory_never_activates_prompt_routing():
    s = _scorer(False)
    s.loglikelihood(ITEMS)
    s.generate([([1, 2, 3], ['\x00'], 3)], lambda t: '')
    s.forward(torch.zeros(1, 128, dtype=torch.long), torch.zeros(1, 128, dtype=torch.long),
              torch.zeros(1, 128), prompt_lens=[5])
    s._dummy()
    assert s.calls and all(c[2] is None for c in s.calls)


def test_lory_loglikelihood_prompt_lengths():
    s = _scorer(True)
    s.loglikelihood(ITEMS)
    # one batch, sorted by length (longest first): BOS + context per row
    assert s.calls == [(3, 384, [301, 4, 2])]


def test_lory_generate_prompt_fixed():
    s = _scorer(True)
    s.generate([([1, 2, 3], ['\x00'], 3), ([1] * 10, ['\x00'], 2)], lambda t: '')
    assert [c[2] for c in s.calls] == [[11, 4], [11, 4], [4]]
    s.calls.clear()
    s._dummy()
    assert s.calls == [(1, 128, [1])]


def test_lory_prompt_off_uses_training_routing():
    s = _scorer(True)
    s.lory_prompt = False
    s.loglikelihood(ITEMS)
    assert all(c[2] is None for c in s.calls)
    assert not lory.lory_prompt_routing_active()


def test_has_lory():
    from megatron.core.transformer.transformer_config import TransformerConfig
    import torch.nn.functional as F

    cfg = TransformerConfig(num_layers=2, hidden_size=16, num_attention_heads=4, num_moe_experts=4,
                            moe_ffn_hidden_size=12, moe_layer_freq=[0, 1],
                            moe_router_load_balancing_type='none', moe_lory=True,
                            moe_lory_segment_size=8, add_bias_linear=False, gated_linear_unit=True,
                            activation_func=F.silu, use_cpu_initialization=True)
    assert sc._has_lory([torch.nn.Sequential(torch.nn.Linear(2, 2), lory.LoryMLP(cfg))])
    assert not sc._has_lory([torch.nn.Sequential(torch.nn.Linear(2, 2))])
