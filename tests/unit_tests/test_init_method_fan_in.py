# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""--init-method-fan-in (ported from Galvatron-LM).

Every attention / MLP / expert / router weight matrix ~ N(0, 1/fan_in) with no depth scaling of the
output projections; the word embedding (= tied output layer) keeps N(0, --init-method-std).
CPU: the init function and the CLI -> TransformerConfig path. GPU: a small GPT built from that
config (TE spec, GQA, QK-norm, dense layer + MoE layer with grouped experts, shared expert and
router), checking the measured std of every parameter.
"""

import math
import sys

import pytest
import torch

from megatron.core.utils import fan_in_init_method


def _config_from_cli(extra=()):
    from megatron.training.argument_utils import core_transformer_config_from_args
    from megatron.training.arguments import parse_args

    argv = sys.argv
    sys.argv = [
        "test",
        "--num-layers", "2",
        "--hidden-size", "256",
        "--ffn-hidden-size", "512",
        "--num-attention-heads", "4",
        "--group-query-attention", "--num-query-groups", "2",
        "--kv-channels", "64",
        "--normalization", "RMSNorm",
        "--qk-layernorm",
        "--swiglu",
        "--disable-bias-linear",
        "--init-method-std", "0.02",
        "--init-method-fan-in",
        *extra,
    ]
    try:
        args = parse_args()
    finally:
        sys.argv = argv
    args.params_dtype = torch.float32
    return core_transformer_config_from_args(args)


def test_fan_in_init_function():
    t = torch.empty(512, 1280)
    torch.manual_seed(0)
    fan_in_init_method()(t)
    torch.manual_seed(0)
    ref = torch.nn.init.normal_(torch.empty(512, 1280), mean=0.0, std=1.0 / math.sqrt(1280))
    torch.testing.assert_close(t, ref, rtol=0, atol=0)
    assert abs(t.std().item() * math.sqrt(1280) - 1.0) < 0.01
    # Receptive-field dims count toward fan_in (conv-style weights).
    c = fan_in_init_method()(torch.empty(64, 32, 4))
    assert abs(c.std().item() * math.sqrt(32 * 4) - 1.0) < 0.03
    with pytest.raises(ValueError):
        fan_in_init_method()(torch.empty(16))


def test_cli_sets_fan_in_and_embedding_std():
    cfg = _config_from_cli()
    for fn in (cfg.init_method, cfg.output_layer_init_method):
        w = fn(torch.empty(1024, 256))
        assert abs(w.std().item() * 16.0 - 1.0) < 0.02  # 1/sqrt(256) = 1/16
    emb = cfg.embedding_init_method(torch.empty(4096, 256))
    assert abs(emb.std().item() / 0.02 - 1.0) < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (TE model)")
def test_model_parameter_stds():
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        cfg = _config_from_cli(
            [
                "--num-experts", "4",
                "--moe-ffn-hidden-size", "256",
                "--moe-shared-expert-intermediate-size", "256",
                "--moe-router-topk", "2",
                "--moe-grouped-gemm",
                "--moe-layer-freq", "[0]+[1]",
                "--moe-router-dtype", "fp32",
                "--moe-token-dispatcher-type", "alltoall",
            ]
        )
        model = GPTModel(
            config=cfg,
            transformer_layer_spec=get_gpt_decoder_block_spec(cfg, use_transformer_engine=True),
            vocab_size=8192,
            max_sequence_length=64,
            position_embedding_type="rope",
            share_embeddings_and_output_weights=True,
        ).cuda()
        checked = set()
        for name, p in model.named_parameters():
            w = p.detach().float()
            if name == "embedding.word_embeddings.weight":
                assert abs(w.std().item() / 0.02 - 1.0) < 0.02, (name, w.std().item())
                checked.add("embedding")
                continue
            if w.dim() != 2:
                continue  # norms (ones)
            expected = 1.0 / math.sqrt(w.shape[1])
            tol = 4.0 / math.sqrt(w.numel()) + 0.01  # sampling error of the std
            assert abs(w.std().item() / expected - 1.0) < tol, (name, tuple(w.shape), w.std().item(), expected)
            for key in ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2", "router", "shared_experts", "experts"):
                if key in name:
                    checked.add(key)
        assert checked >= {
            "embedding", "linear_qkv", "linear_proj", "linear_fc1", "linear_fc2",
            "router", "shared_experts", "experts",
        }, checked
    finally:
        Utils.destroy_model_parallel()
