"""Verbatim copies of Galvatron-LM's XSA functions (megatron/core/transformer/attention.py @ a44ac0367).

Used by test_exclusive_self_attention.py to compare the port in the same process (bitwise), next
to the stored goldens (which were produced on another node and differ by CPU reduction order).
``apply_exclusive_self_attention`` is Galvatron's ``Attention._apply_exclusive_self_attention``
as a free function of a stub ``self``. ``@jit_fuser`` is kept as in Galvatron (here it resolves to
this repository's ``megatron.core.jit.jit_fuser``, i.e. torch.compile).
"""

import torch
from torch import Tensor

from megatron.core.jit import jit_fuser


@jit_fuser
def _remove_own_value_component(x: Tensor, v: Tensor) -> Tensor:
    """Project ``x`` onto the orthogonal complement of ``v`` along the last dim.

    Used by exclusive self-attention: a token's per-head attention output loses the part that
    points along the token's own value vector. Computed in fp32 and returned in the dtype of
    ``x``. ``x`` and ``v`` are [tokens, heads, head_dim]; a zero ``v`` leaves ``x`` unchanged.
    """
    x_dtype = x.dtype
    x = x.float()
    v_unit = torch.nn.functional.normalize(v.float(), dim=-1)
    x = x - torch.sum(x * v_unit, dim=-1, keepdim=True) * v_unit
    return x.to(x_dtype)


def apply_exclusive_self_attention(self, core_attn_out: Tensor, value: Tensor) -> Tensor:
    """Remove each token's own-value component from its per-head attention output.

    Args:
        core_attn_out: Core attention output [sq, b, np * hn] ([t, 1, np * hn] when packed).
        value: The same tokens' own value tensor [sq, b, ng, hn] ([t, ng, hn] when packed).
    """
    hn = self.hidden_size_per_attention_head
    np = self.num_attention_heads_per_partition
    ng = self.num_query_groups_per_partition
    # [sq, b, np * hn] -> [sq * b, np, hn]; [sq, b, ng, hn] -> [sq * b, ng, hn]
    x = core_attn_out.reshape(-1, np, hn)
    v = value.reshape(-1, ng, hn)
    assert x.size(0) == v.size(0), (
        "exclusive_self_attention: token count mismatch between core attention output "
        f"{tuple(core_attn_out.shape)} and value {tuple(value.shape)}"
    )
    if ng != np:
        # Repeat each group's value for its query heads: [sq * b, ng, hn] -> [sq * b, np, hn]
        v = v.repeat_interleave(np // ng, dim=1)
    return _remove_own_value_component(x, v).reshape(core_attn_out.shape)
