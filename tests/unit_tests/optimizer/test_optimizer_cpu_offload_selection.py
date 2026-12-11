# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only tests for selecting the parameters of optimizer CPU offload."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

import megatron.core.optimizer as optimizer_factory
from megatron.core.optimizer import (
    _get_param_groups,
    check_config_overrides_consistency,
    get_engram_config_overrides,
    get_standard_config_overrides,
)
from megatron.core.optimizer.optimizer_config import OptimizerConfig, ParamKey
from megatron.core.optimizer_param_scheduler import (
    ParamGroupOverride,
    combine_param_group_overrides,
)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.engram = nn.Embedding(16, 4)
        self.engram.weight.is_engram_embedding = True
        self.word_embeddings = nn.Embedding(16, 4)
        self.proj = nn.Linear(4, 4, bias=False)


def _offload_config(**kwargs):
    return OptimizerConfig(
        optimizer='adam',
        lr=0.01,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        optimizer_cpu_offload=True,
        **kwargs,
    )


def _cpu_offload_overrides(config):
    return {
        key: override
        for key, override in get_standard_config_overrides(config).items()
        if "cpu_offload" in override
    }


def test_no_cpu_offload_override_by_default():
    assert _cpu_offload_overrides(_offload_config()) == {}
    assert _cpu_offload_overrides(OptimizerConfig()) == {}


@pytest.mark.parametrize("sequence_type", [tuple, list])
def test_standard_overrides_select_names_and_attrs(sequence_type):
    """Lists (argparse, YAML) and tuples give the same hashable ParamKey."""
    config = _offload_config(
        optimizer_cpu_offload_param_names=sequence_type(["*.word_embeddings.weight"]),
        optimizer_cpu_offload_param_attrs=sequence_type(["is_engram_embedding"]),
    )
    config.validate()
    overrides = _cpu_offload_overrides(config)
    assert overrides == {
        ParamKey(
            name=("*.word_embeddings.weight",), attr=("is_engram_embedding",)
        ): ParamGroupOverride(cpu_offload=True)
    }
    check_config_overrides_consistency(config, get_standard_config_overrides(config))


def test_standard_overrides_select_attrs_only():
    config = _offload_config(optimizer_cpu_offload_param_attrs=("is_engram_embedding",))
    (key,) = _cpu_offload_overrides(config)
    assert key == ParamKey(attr=("is_engram_embedding",))

    model = ToyModel()
    matched = {name for name, param in model.named_parameters() if key.matches(param, name)}
    assert matched == {"engram.weight"}

    unmarked = nn.Parameter(torch.zeros(2))
    assert not key.matches(unmarked, "engram.weight")
    unmarked.is_engram_embedding = False
    assert not key.matches(unmarked, "engram.weight")


def test_standard_overrides_select_names_only():
    config = _offload_config(optimizer_cpu_offload_param_names=("word_embeddings.*", "proj.*"))
    (key,) = _cpu_offload_overrides(config)
    model = ToyModel()
    matched = {name for name, param in model.named_parameters() if key.matches(param, name)}
    assert matched == {"word_embeddings.weight", "proj.weight"}


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_selected_params_form_cpu_offload_param_groups(mock_get_world_size):
    """The override reaches the param-group dicts that HybridDeviceOptimizer reads."""
    model = ToyModel()
    config = _offload_config(optimizer_cpu_offload_param_attrs=("is_engram_embedding",))
    groups = _get_param_groups([model], config, get_standard_config_overrides(config))

    selected = [group for group in groups if group.get("cpu_offload") is True]
    assert len(selected) == 1
    assert len(selected[0]["params"]) == 1 and selected[0]["params"][0] is model.engram.weight
    # Selection leaves the learning rate and weight decay of the group at their defaults.
    assert selected[0]["default_config"] is True
    assert selected[0]["wd_mult"] == 1.0
    for group in groups:
        if group is not selected[0]:
            # Every other group is pinned to the GPU, so the optimizers that own no selected
            # parameter (another chunk, or the dense/expert split) ignore the fraction too.
            assert group["cpu_offload"] is False
            assert all(param is not model.engram.weight for param in group["params"])


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_no_cpu_offload_key_without_selection(mock_get_world_size):
    """Without a selection the param groups are exactly what they were before."""
    config = OptimizerConfig(lr=0.01)
    groups = _get_param_groups([ToyModel()], config, get_standard_config_overrides(config))
    assert all("cpu_offload" not in group for group in groups)


def test_engram_overrides_offload_optimizer_state():
    """The Engram flag adds cpu_offload=True to the Engram table override only when asked."""
    overrides = get_engram_config_overrides(_offload_config(), offload_optimizer_state=True)
    ((key, override),) = overrides.items()
    assert key == ParamKey(attr="is_engram_embedding")
    assert override["cpu_offload"] is True
    assert check_config_overrides_consistency(_offload_config(), overrides)

    plain = get_engram_config_overrides(_offload_config())
    assert "cpu_offload" not in next(iter(plain.values()))


def test_engram_offload_requires_optimizer_cpu_offload():
    with pytest.raises(ValueError, match="requires optimizer_cpu_offload"):
        get_engram_config_overrides(OptimizerConfig(lr=1e-4), offload_optimizer_state=True)


def test_engram_offload_and_generic_attr_selection_combine():
    """The Engram flag and --optimizer-cpu-offload-param-attrs is_engram_embedding agree."""
    config = _offload_config(optimizer_cpu_offload_param_attrs=("is_engram_embedding",))
    overrides = {
        **get_standard_config_overrides(config),
        **get_engram_config_overrides(config, offload_optimizer_state=True),
    }
    param = torch.nn.Parameter(torch.zeros(2, 2))
    param.is_engram_embedding = True
    matching = [o for k, o in overrides.items() if k.matches(param, "engram.weight")]
    combined = combine_param_group_overrides(matching)
    assert combined["cpu_offload"] is True


@pytest.mark.parametrize(
    "field", ["optimizer_cpu_offload_param_names", "optimizer_cpu_offload_param_attrs"]
)
def test_selection_requires_optimizer_cpu_offload(field):
    config = OptimizerConfig(**{field: ("is_engram_embedding",)})
    with pytest.raises(ValueError, match="require optimizer_cpu_offload"):
        config.validate()


def test_cpu_offload_override_requires_optimizer_cpu_offload():
    overrides = {ParamKey(attr="is_engram_embedding"): ParamGroupOverride(cpu_offload=True)}
    with pytest.raises(ValueError, match="requires optimizer_cpu_offload"):
        check_config_overrides_consistency(OptimizerConfig(), overrides)
    assert check_config_overrides_consistency(_offload_config(), overrides)

    # Pinning parameters to the GPU asks nothing of the hybrid device optimizer.
    pinned = {ParamKey(attr="is_engram_embedding"): ParamGroupOverride(cpu_offload=False)}
    assert check_config_overrides_consistency(OptimizerConfig(), pinned)
    assert check_config_overrides_consistency(_offload_config(), pinned)


class _HybridDeviceOptimizerProbe(Exception):
    """Raised in place of constructing a HybridDeviceOptimizer, which needs CUDA."""


@pytest.mark.parametrize(
    "config_kwargs, group_flags, expected_fraction",
    [
        pytest.param({}, [None, None], 1.0, id="fraction"),
        pytest.param({}, [False, None], 1.0, id="pinned-to-gpu"),
        pytest.param({}, [True, None], 0.0, id="selected-group"),
        # Another optimizer of the same model (e.g. the expert one) may own no selected
        # parameter; it must not fall back to the fraction.
        pytest.param(
            {"optimizer_cpu_offload_param_attrs": ("is_engram_embedding",)},
            [None, None],
            0.0,
            id="selection-configured-without-selected-group",
        ),
    ],
)
def test_factory_ignores_fraction_in_selection_mode(
    monkeypatch, config_kwargs, group_flags, expected_fraction
):
    seen = {}

    def probe(param_groups, **kwargs):
        seen.update(kwargs)
        raise _HybridDeviceOptimizerProbe

    monkeypatch.setattr(optimizer_factory, "HybridDeviceOptimizer", probe)
    param_groups = []
    for flag in group_flags:
        group = {"params": [nn.Parameter(torch.zeros(2))]}
        if flag is not None:
            group["cpu_offload"] = flag
        param_groups.append(group)

    # optimizer_offload_fraction=1.0 is the command line default.
    config = _offload_config(optimizer_offload_fraction=1.0, **config_kwargs)
    with pytest.raises(_HybridDeviceOptimizerProbe):
        optimizer_factory._get_megatron_optimizer_based_on_param_groups(
            config, model_chunks=[], param_groups=param_groups
        )
    assert seen["offload_fraction"] == expected_fraction
