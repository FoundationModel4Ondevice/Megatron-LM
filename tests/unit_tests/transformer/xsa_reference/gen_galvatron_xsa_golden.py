"""Generate exclusive self-attention (XSA) goldens from the *original* Galvatron-LM code.

Not a test: run once in the ngc-pytorch-26.11 container (CPU) with Galvatron-LM first on sys.path
and not this repository (``-I`` drops PYTHONPATH):

    cd /tmp && python -I -c "import sys; \\
      sys.path[:0] = ['/groups/AI-LMM/users/taehwak.kwon/workspace/Galvatron-LM']; \\
      sys.argv = ['gen', '<repo>/tests/unit_tests/transformer/xsa_reference/galvatron_xsa_golden.pt']; \\
      exec(open('<repo>/tests/unit_tests/transformer/xsa_reference/gen_galvatron_xsa_golden.py').read())"

Inputs are q/k/v in Megatron's sbhd layout with GQA (16 query heads, 2 KV groups as in the
baseline model, small head_dim/sequence). Core attention is plain causal softmax attention in
fp32 (``core_attention`` below, shared verbatim with the test); the XSA step is Galvatron's
``Attention._apply_exclusive_self_attention`` called on a stub carrying the per-partition sizes.
Outputs are stored for fp32 and bf16 inputs. Generated 2026-12-19 from Galvatron-LM a44ac0367.
"""

import sys
from types import SimpleNamespace

import torch

SQ, B, NP, NG, HN = 12, 2, 16, 2, 16


def make_qkv(seed: int = 4321):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(SQ, B, NP, HN, generator=g)
    k = torch.randn(SQ, B, NG, HN, generator=g)
    v = torch.randn(SQ, B, NG, HN, generator=g)
    v[3, 1, 0] = 0.0  # a zero value vector must leave the output unchanged
    return q, k, v


def core_attention(q, k, v):
    """Causal softmax attention, sbhd in / [sq, b, np * hn] out, in the dtype of q."""
    sq, b, np_, hn = q.shape
    ng = k.size(2)
    kk = k.repeat_interleave(np_ // ng, dim=2).float()
    vv = v.repeat_interleave(np_ // ng, dim=2).float()
    qf = q.float()
    scores = torch.einsum("sbhd,tbhd->bhst", qf, kk) / hn**0.5
    mask = torch.ones(sq, sq, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(mask, float("-inf"))
    out = torch.einsum("bhst,tbhd->sbhd", scores.softmax(-1), vv)
    return out.reshape(sq, b, np_ * hn).to(q.dtype)


def main(out_path):
    from megatron.core.transformer.attention import Attention

    stub = SimpleNamespace(
        hidden_size_per_attention_head=HN,
        num_attention_heads_per_partition=NP,
        num_query_groups_per_partition=NG,
    )
    q, k, v = make_qkv()
    results = {}
    for dtype in (torch.float32, torch.bfloat16):
        qd, kd, vd = q.to(dtype), k.to(dtype), v.to(dtype)
        core = core_attention(qd, kd, vd)
        results[str(dtype)] = {
            "core": core,
            "xsa": Attention._apply_exclusive_self_attention(stub, core, vd),
        }
    torch.save({"q": q, "k": k, "v": v, "shape": (SQ, B, NP, NG, HN), "results": results}, out_path)
    print("saved", out_path, {k_: v_["xsa"].shape for k_, v_ in results.items()})


if __name__ == "__main__":
    main(sys.argv[1])
