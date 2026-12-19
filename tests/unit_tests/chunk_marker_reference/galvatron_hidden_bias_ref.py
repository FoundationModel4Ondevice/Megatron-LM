# Verbatim copies of Galvatron-LM megatron/training/chunk_markers.py hidden_marker_bias and
# variable_hidden_bias (commit a44ac0367). Do not edit.
from functools import lru_cache

import torch


@lru_cache(maxsize=4)
def hidden_marker_bias(
    batch_size: int, seq_length: int, interval: int, device_str: str, dtype: torch.dtype
) -> torch.Tensor:
    """Attention bias ``[batch, 1, S', S']`` (TE ``post_scale_bias``, used with the causal mask):
    ``-inf`` where the key is a marker and the query is another position, else 0.

    The batch dimension is materialized because cuDNN's backward rejects ``11ss``/``1hss`` biases
    of this size (TE 2.18, cuDNN 9.10); ``b1ss`` runs on the fused kernel.
    """
    is_marker = torch.zeros(seq_length, dtype=torch.bool, device=device_str)
    is_marker[:: interval + 1] = True
    bias = torch.zeros(seq_length, seq_length, dtype=dtype, device=device_str)
    bias[:, is_marker] = float("-inf")
    idx = torch.arange(seq_length, device=device_str)[is_marker]
    bias[idx, idx] = 0
    return bias[None, None].expand(batch_size, 1, seq_length, seq_length).contiguous()



def variable_hidden_bias(is_marker: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Attention bias ``[batch, 1, L, L]``: ``-inf`` where the key is a marker and the query another position."""
    b, length = is_marker.shape
    bias = torch.zeros(b, 1, length, length, dtype=dtype, device=is_marker.device)
    bias.masked_fill_(is_marker[:, None, None, :], float('-inf'))
    idx = torch.arange(length, device=is_marker.device)
    diag = is_marker.nonzero()
    bias[diag[:, 0], 0, diag[:, 1], diag[:, 1]] = 0
    return bias
