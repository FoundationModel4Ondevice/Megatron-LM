# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain and SFT GPT."""

# Capture the true program start time BEFORE any heavy imports.
import time

_PROGRAM_START_TIME = time.time()


from megatron.rank_log_setup import suppress_duplicate_logs_off_rank0

# Quiet the duplicate warnings before the heavy imports below: torch raises its
# own deprecations while it is being imported, so a filter installed any later
# cannot reach them.
suppress_duplicate_logs_off_rank0()

from functools import partial
from typing import Optional

import torch

from gpt_builders import gpt_builder
from megatron.core import mpu
from megatron.core.context_parallel import ContextParallelBatch, get_batches_on_this_cp_rank
from megatron.core.context_parallel.module import get_cp_boundary_layout
from megatron.core.datasets.data_schedule import get_batch_on_this_rank_for_sequence_packing
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.package_info import __version__ as mcore_version
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import get_context_parallel_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.multi_token_prediction import (
    mtp_on_this_rank as mtp_on_this_rank_func,
)
from megatron.core.utils import (
    StragglerDetector,
    flatten_batch_for_packed_sequences,
    get_attr_wrapped_model,
    get_batch_on_this_tp_rank,
    get_te_version,
    get_torch_version,
)
from megatron.training import (
    get_args,
    get_timers,
    inprocess_restart,
    pretrain,
    print_rank_0,
    set_startup_timestamps,
)
from megatron.training.argument_utils import (
    gpt_config_from_args,
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.datasets.providers import build_gpt_datasets, is_dataset_built_on_rank
from megatron.training.datasets.utils import get_dataset_input_length
from megatron.training.global_vars import get_run_config, set_run_config
from megatron.training.initialize import _get_embedding_ranks as get_embedding_ranks
from megatron.training.losses import build_loss_func, language_model_loss
from megatron.training.training import update_seqlen_stats_from_cu_seqlens
from megatron.training.utils import is_first_or_last_pipeline_stage

try:
    from megatron.post_training.arguments import add_modelopt_args
    from megatron.post_training.model_config import (
        apply_modelopt_model_config,
        distillation_config_from_args,
    )
    from megatron.post_training.utils import should_use_modelopt_config

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

stimer = StragglerDetector()

# Canonical, ordered schema of the fields ``get_batch`` returns. Kept alphabetical
# to match the historical ``sorted(batch.keys())`` order that callers unpack into.
BATCH_KEYS = [
    "attention_mask",
    "cu_seqlens",
    "cu_seqlens_padded",
    "dynamic_cp_group",
    "labels",
    "local_cp_size",
    "loss_mask",
    "max_seqlen",
    "position_ids",
    "tokens",
]


def get_batch(
    data_iterator,
    vp_stage: Optional[int] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
):
    """Generate a batch."""

    cfg = get_run_config()

    if cfg.model.transformer.sequence_packing_scheduler is not None:
        if pg_collection is None:
            # Compatibility for direct entrypoint callers; Core receives explicit groups.
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "pp", "cp", "tp_cp", "dynamic_cp", "dynamic_tp_cp"]
            )
        return get_batch_on_this_rank_for_sequence_packing(
            data_iterator,
            vpp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size,
            mtp_on_this_rank=mtp_on_this_rank_func(
                layout=cfg.model.transformer.pipeline_model_parallel_layout,
                mtp_num_layers=cfg.model.transformer.mtp_num_layers,
                ignore_virtual=False,
                vp_stage=vp_stage,
                pp_group=pg_collection.pp,
                vp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size or 1,
            ),
            vp_stage=vp_stage,
            dynamic_cp=cfg.model.transformer.dynamic_context_parallel,
            pg_collection=pg_collection,
            config=cfg.model.transformer,
            return_context_parallel_batch=True,
        )

    # The data section's predicates and the dataset's fields; the packing path above needs
    # neither them nor the length.
    cp_size = cfg.model.transformer.context_parallel_size
    tp_rank = mpu.get_tensor_model_parallel_rank()
    has_cu_seqlens = cfg.data.has_cu_seqlens()
    # Use the caller's pipeline group when it is given, so a model on its own grid places MTP by
    # the same group the model uses (GPTModel/HybridModel read pg_collection.pp).
    pp_group = pg_collection.pp if pg_collection is not None else None
    if pp_group is None:
        pp_group = mpu.get_pipeline_model_parallel_group()
    mtp_on_this_rank = mtp_on_this_rank_func(
        layout=cfg.model.transformer.pipeline_model_parallel_layout,
        mtp_num_layers=cfg.model.transformer.mtp_num_layers,
        ignore_virtual=False,
        vp_stage=vp_stage,
        pp_group=pp_group,
        vp_size=cfg.model.transformer.virtual_pipeline_model_parallel_size or 1,
    )
    # Dynamic CP always uses the sequence-packing path above.
    assert not cfg.model.transformer.dynamic_context_parallel

    if (
        not is_first_or_last_pipeline_stage(vp_stage)
        and not mtp_on_this_rank
        and not has_cu_seqlens
    ):
        return [None for _ in BATCH_KEYS]

    # The dataset's row width (the derived pack width for SFT).
    seq_length = get_dataset_input_length(cfg.data.dataset)
    batch = {}
    if tp_rank == 0:
        batch = next(data_iterator)
        for key in BATCH_KEYS:
            batch[key] = (
                batch[key].cuda(non_blocking=True)
                if key in batch and batch[key] is not None
                else None
            )

    # Read after the early return above: an intermediate stage without cu_seqlens never looks at
    # the dataset (a loader-only section has none).
    create_attention_mask_in_dataloader = cfg.data.creates_attention_mask()
    batch = get_batch_on_this_tp_rank(
        batch,
        broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
        broadcast_group=mpu.get_tensor_model_parallel_group(),
        has_cu_seqlens=has_cu_seqlens,
        dynamic_cp=False,
        create_attention_mask_in_dataloader=create_attention_mask_in_dataloader,
        cp_size=cp_size,
        tp_rank=tp_rank,
        micro_batch_size=cfg.train.micro_batch_size,
        seq_length=seq_length,
        mtp_on_this_rank=mtp_on_this_rank,
        pipeline_model_parallel_size=cfg.model.transformer.pipeline_model_parallel_size,
        is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
        is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
    )

    batch = flatten_batch_for_packed_sequences(batch)

    boundary = get_cp_boundary_layout(cfg.model.transformer)
    cp_batch = get_batches_on_this_cp_rank(
        batch,
        boundary_layout=boundary,
        dynamic_cp=False,
        cp_group=get_context_parallel_group(),
        additional_layouts={
            cfg.model.transformer.attention_cp_layout,
            cfg.model.transformer.linear_attention_cp_layout,
        }
        - {boundary},
        sequence_parallel=cfg.model.transformer.sequence_parallel,
        tp_group=mpu.get_tensor_model_parallel_group(),
        tp_cp_group=(
            mpu.get_tensor_and_context_parallel_group()
            if cfg.model.transformer.sequence_parallel
            else None
        ),
        tokens_per_sample=seq_length,
    )
    return cp_batch.prepare_module_layouts()


_HIDE_BIAS_CACHE: dict = {}


def _insert_chunk_markers(
    args, vocab_size, tokens, labels, loss_mask, position_ids, attention_mask, packed_seq_params,
    padding_mask,
):
    """<chunk> markers (megatron/training/chunk_markers.py, --chunk-marker-interval): every row of
    seq_length real tokens becomes seq_length + seq_length / interval positions. Every real token
    keeps its target and loss mask (EOD masking included); marker rows get loss mask 0, so the loss
    is normalised by the same real-target count as without markers.

    Also sets the micro-batch's marker layout (megatron/core/transformer/marker_attention.py,
    ``get_marker_layout()``: ``is_marker [b, L]`` in storage order, read by attention and by the
    marker routing). Returns ``extra_block_kwargs`` for the model: the hide bias when
    --chunk-marker-hide runs without --chunk-marker-split-attention, else None."""
    from megatron.core.transformer.marker_attention import (
        marker_hide_bias,
        regular_marker_layout,
        set_marker_layout,
    )
    from megatron.training.chunk_markers import insert_regular_chunk_markers

    if packed_seq_params is not None or attention_mask is not None or padding_mask is not None:
        raise ValueError("chunk markers support only plain [batch, seq] batches without masks")
    marker_id = args.chunk_marker_token_id
    if not 0 <= marker_id < vocab_size:
        raise ValueError(f"--chunk-marker-token-id {marker_id} is outside the vocab ({vocab_size})")
    if position_ids is None:
        position_ids = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
    num_real = tokens.shape[1]
    tokens, labels, loss_mask, position_ids, is_marker = insert_regular_chunk_markers(
        tokens, labels, loss_mask, position_ids, args.chunk_marker_interval, marker_id,
        move_last=args.chunk_marker_move_last,
    )
    split = args.chunk_marker_hide and args.chunk_marker_split_attention
    # Same layout for every micro-batch of this shape (regular placement): cached.
    layout = regular_marker_layout(
        tokens.shape[0], args.chunk_marker_interval, num_real, tokens.device,
        move_last=args.chunk_marker_move_last, split=split,
    )
    first = not getattr(_insert_chunk_markers, "logged", False)
    if first:
        # The cached layout must be the one the insertion produced (checked once: host sync).
        assert torch.equal(layout.is_marker, is_marker), "marker layout differs from the insertion"
        if args.chunk_marker_move_last:
            assert torch.equal(layout.before, position_ids[:, num_real:]), (
                "markers stored last: real tokens before each marker != its RoPE position"
            )
    set_marker_layout(layout)
    if getattr(args, 'moe_chunk_external_anchors', False):
        # Marker routing (route prev): real token of chunk m -> marker m, marker m -> marker m - 1,
        # marker 0 -> -1 (shared experts only). Same for every micro-batch of the layout: cached.
        from megatron.core.transformer.moe.chunk_router import (
            marker_route_prev_anchors,
            set_external_chunk_anchors,
        )

        anchors = getattr(layout, "route_prev_anchors", None)
        if anchors is None:
            anchors = marker_route_prev_anchors(
                layout.is_marker, layout.before, layout.num_real, layout.perm
            )
            layout.route_prev_anchors = anchors
        set_external_chunk_anchors(anchors)
    extra_block_kwargs = None
    if args.chunk_marker_hide and not split:
        dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
        key = (tuple(is_marker.shape), str(is_marker.device), dtype)
        if key not in _HIDE_BIAS_CACHE:
            _HIDE_BIAS_CACHE.clear()
            _HIDE_BIAS_CACHE[key] = marker_hide_bias(is_marker, dtype)
        extra_block_kwargs = {"attention_bias": _HIDE_BIAS_CACHE[key]}
    if first:
        _insert_chunk_markers.logged = True
        routed_by = (", MoE routed by markers (route prev)"
                     if getattr(args, 'moe_chunk_external_anchors', False) else "")
        mode = "visible" if not args.chunk_marker_hide else (
            "hidden, split attention" if split else "hidden, attention bias")
        print_rank_0(
            f"[chunk markers] id={marker_id} interval={args.chunk_marker_interval}: "
            f"model seq {tokens.shape[1]} ({int(is_marker[0].sum())} markers, {mode}, "
            f"{'stored last' if args.chunk_marker_move_last else 'interleaved'}"
            f"{routed_by}), "
            f"real targets in this micro-batch {int(loss_mask.sum())}"
        )
    # Every sample has the same marker layout: one row of RoPE positions keeps the [s, 1, 1, d]
    # embedding (and the fused RoPE kernel) under --rope-from-position-ids.
    return tokens, labels, loss_mask, position_ids[:1].contiguous(), extra_block_kwargs


def forward_step(
    data_iterator,
    model: GPTModel,
    return_schedule_plan: bool = False,
    *,
    loss_func=language_model_loss,
):
    """Forward training step.

    Args:
        data_iterator : Input data iterator
        model (GPTModel): The GPT Model
        return_schedule_plan (bool): Whether to return the schedule plan instead of the output tensor
    """
    cfg = get_run_config()
    timers = get_timers()

    # Get the batch.
    timers('batch-generator', log_level=2).start()
    with stimer(bdata=True):
        vp_stage = get_attr_wrapped_model(model, "vp_stage")
        batch = get_batch(
            data_iterator, vp_stage, pg_collection=get_attr_wrapped_model(model, "pg_collection")
        )

        # Only populated by the has_cu_seqlens (--sft) 10-tuple branch below;
        # stays None for the 6-/7-tuple (unpacked) batch shapes.
        cu_seqlens = None
        cu_seqlens_padded = None

        if isinstance(batch, ContextParallelBatch):
            values = batch.get_batch()
            tokens, labels, loss_mask, attention_mask, position_ids = (
                values.get(key)
                for key in ("tokens", "labels", "loss_mask", "attention_mask", "position_ids")
            )
            padding_mask = values.get("padding_mask")
            packed_seq_params = batch.get_packed_seq_params()
            if packed_seq_params is not None:
                cu_seqlens = values["cu_seqlens"].squeeze(0)
                cu_seqlens_padded = packed_seq_params.cu_seqlens_q_padded
                if cfg.model.transformer.sequence_packing_scheduler is None:
                    update_seqlen_stats_from_cu_seqlens(cu_seqlens)
        elif len(batch) == 7:
            (
                tokens,
                labels,
                loss_mask,
                attention_mask,
                position_ids,
                packed_seq_params,
                padding_mask,
            ) = batch
        elif len(batch) == 6:
            tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params = batch
            padding_mask = None
        else:
            (
                attention_mask,
                cu_seqlens,
                cu_seqlens_padded,
                dynamic_cp_group,
                labels,
                local_cp_size,
                loss_mask,
                max_seqlen,
                position_ids,
                tokens,
            ) = batch

            padding_mask = None
            packed_seq_params = None
            if cu_seqlens is not None:
                # Squeeze the batch dim: the batch dict keeps cu_seqlens as (1, N)
                # for consistency, but PackedSeqParams and TE expect 1-D.
                cu_seqlens = cu_seqlens.squeeze(0)
                if cu_seqlens_padded is not None:
                    cu_seqlens_padded = cu_seqlens_padded.squeeze(0)
                # Use real (unpadded) cu_seqlens to feed the FLOPs accounting: varlen
                # attention only computes work for real tokens within each chunk.
                update_seqlen_stats_from_cu_seqlens(cu_seqlens)
                cu_seqlens_for_params = (
                    cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
                )  # TODO(asolergi-nv): Currently there is a bug forcing cu_seqlens to be cu_seqlens_padded
                packed_seq_params = PackedSeqParams(
                    qkv_format="thd",
                    cu_seqlens_q=cu_seqlens_for_params,
                    cu_seqlens_kv=cu_seqlens_for_params,
                    cu_seqlens_q_padded=cu_seqlens_padded,
                    cu_seqlens_kv_padded=cu_seqlens_padded,
                    max_seqlen_q=int(max_seqlen.item()),
                    max_seqlen_kv=int(max_seqlen.item()),
                    local_cp_size=int(local_cp_size.item()) if local_cp_size is not None else None,
                    cp_group=dynamic_cp_group,
                    tokens_per_sample=get_dataset_input_length(cfg.data.dataset),
                )

        args = get_args()
        extra_block_kwargs = None
        if (
            getattr(cfg.model.transformer, "moe_remoe_enabled", False)
            and cfg.model.transformer.moe_remoe_mask_doc_boundaries
        ):
            # ReMoE: the routers mask pairs across documents; publish this micro-batch's ids.
            from megatron.core.transformer.moe.remoe import set_microbatch_tokens
            from megatron.training.global_vars import get_tokenizer

            set_microbatch_tokens(tokens, get_tokenizer().eod)
        if args.chunk_marker_interval > 0 and tokens is not None:
            tokens, labels, loss_mask, position_ids, extra_block_kwargs = _insert_chunk_markers(
                args, get_attr_wrapped_model(model, "vocab_size"),
                tokens, labels, loss_mask, position_ids, attention_mask,
                packed_seq_params, padding_mask,
            )

        from megatron.training.distillation.utils import prepare_cached_logits_batch

        prepare_cached_logits_batch(
            batch if isinstance(batch, ContextParallelBatch) else None,
            pg_collection=get_attr_wrapped_model(model, "pg_collection"),
            packed_seq_params=packed_seq_params,
        )

    timers('batch-generator').stop()

    with stimer:
        if return_schedule_plan:
            assert (
                cfg.model.transformer.overlap_moe_expert_parallel_comm
            ), "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
            assert extra_block_kwargs is None, "the marker hide bias needs the plain forward"
            schedule_plan = model.build_schedule_plan(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
            )
            return schedule_plan, partial(loss_func, loss_mask, model=model)
        else:
            output_tensor = model(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
                packed_seq_params=packed_seq_params,
                padding_mask=padding_mask,
                **({"extra_block_kwargs": extra_block_kwargs} if extra_block_kwargs else {}),
            )

    return output_tensor, partial(loss_func, loss_mask, model=model)


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """Build the train, validation and test datasets from the run config's ``cfg.data``.

    The provider body is ``megatron.training.datasets.providers.build_gpt_datasets``, shared with
    ``pretrain_hybrid.py`` and ``pretrain_hybrid_flex.py``, called with the shared rank
    predicate.
    """
    return build_gpt_datasets(
        train_val_test_num_samples, vp_stage, built_on_rank=is_dataset_built_on_rank
    )


if __name__ == "__main__":
    # Timestamp right after entering __main__ block (after all imports/library setup)
    _MAIN_ENTRY_TIME = time.time()

    print_rank_0(f'> PyTorch version ................ {get_torch_version()}')
    print_rank_0(f'> Megatron-Core version .......... {mcore_version}')
    print_rank_0(f'> Transformer Engine version ... {get_te_version()}')

    # Register startup timestamps for timing report in pretrain()
    set_startup_timestamps(program_start=_PROGRAM_START_TIME, main_entry=_MAIN_ENTRY_TIME)

    # Temporary for transition to core datasets
    setattr(train_valid_test_datasets_provider, "is_distributed", True)

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = parse_and_validate_args(
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
    )
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(
        args, model_cfg, data_cfg=gpt_data_config_from_args(args)
    )
    if has_nvidia_modelopt and should_use_modelopt_config(args):
        apply_modelopt_model_config(full_config.model, args)
        full_config.distillation = distillation_config_from_args(args, full_config.model)
    set_run_config(full_config)
    pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=build_loss_func(full_config)),
        store=store,
    )
