{/*
   Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Engram n-gram memory

<Note>
Engram is experimental. Its flags, checkpoint layout and defaults may change.
</Note>

Engram is a trainable n-gram memory module for a decoder layer. Use it in your own model
through the [standalone module API](engram-module.md), or use the integration in
`pretrain_hybrid.py` and `HybridModel`. At each selected layer, the token IDs of the preceding
n-grams are hashed into large embedding tables. The rows that are looked up are gated against
the hidden state and added to the residual stream before the layer runs. The numerics follow
the official DeepSeek Engram implementation (commit `fb7f84a21f91223715394a33a1dc24bbfb7f788e`)
and the Engram paper v2 (arXiv 2601.07372). The `qwen` variant follows the Qwen per-layer
embedding (PLE) layout.

The tables dominate the memory: one table set can hold hundreds of millions of rows. They are
always sharded by rows, in the EP layout: rows are sharded over the expert-parallel (EP) group
and replicated over expert-data-parallel. Lookups use NCCL all-to-alls.

## Quick start

EP layout (a MoE model with EP 8; Engram on layers 2 and 10):

```bash
python pretrain_hybrid.py ... \
    --expert-model-parallel-size 8 \
    --engram-vocab-sizes 129280 129280 --engram-layer-ids 2 10 \
    --engram-variant qwen --engram-eos-token-id 151643 --engram-unigram-vocab-size 151936
```

For a decoder integration, including a single-GPU forward and backward example and the
released Qwen checkpoint settings, see [Use the Qwen PLE module](qwen-ple.md).

## Variants

`--engram-variant` selects the hashing conventions and how the memory enters the hidden states.
All variants share the tables and every distributed mechanism.

| | `deepseek` (default) | `qwen` |
|---|---|---|
| Token preprocessing | Offline tokenizer compression artifact (`--engram-tokenizer-map`) | Raw token IDs, no artifact |
| Hash multipliers | PCG64, stored in the artifact | splitmix64, computed in process |
| Table sizes | Next unused prime above each order's budget | Per-head n-th prime after the shared budget |
| n-gram boundary | Left padding with the compressed pad token (`--engram-pad-token-id`) | Windows reset at every EOS (`--engram-eos-token-id`) |
| Projections | Biased key and value projections | Bias-free key and value projections |
| Gate | Group RMSNorm of key and hidden state | As `deepseek`, with zero-centered gamma |

The `qwen` variant also needs `--engram-unigram-vocab-size`, the Hugging Face `vocab_size` that
bounds the multipliers. The padded vocabulary must not exceed it, and every
`--engram-vocab-sizes` entry must be equal.

`tools/engram/generate_tokenizer_map.py` builds the `deepseek` artifact. It is the only
component that loads a Hugging Face tokenizer. `tools/engram/convert_qwen_ple.py` converts
Hugging Face PLE weights into one PyTorch bundle per selected layer.
It reads whole tables or row shards, including Qwen3.8-Flash-Next's 128
`ngram_embedding.shard_N.weight` tensors, in numerical shard order. Only the tail rows
used for divisibility padding are dropped. Conversion holds the output for one layer in
host memory (about 95.4 GiB of BF16 table weights for Qwen3.8-Flash-Next) and reads
one source shard at a time. Load a bundle into an initialized module with
`load_bundle_into_engram`.

## Configuration

Engram is enabled by `--engram-vocab-sizes`.

| Flag | Default | Meaning |
|---|---|---|
| `--engram-vocab-sizes` | – | Table budget for each n-gram order, from 2 through the maximum order |
| `--engram-layer-ids` | – | 1-based global layer IDs that get a memory |
| `--engram-max-ngram-order` | 3 | Largest n-gram order hashed |
| `--engram-num-hash-heads` | 8 | Hash heads (tables) per order |
| `--engram-memory-dim` | 512 | Memory width per order, split evenly over its heads |
| `--engram-kernel-size` | 4 | Kernel size of the causal short convolution, dilated by the maximum order |
| `--engram-hash-seed` | 0 | Seed of the hash multipliers |
| `--engram-embedding-lr-multiplier` | 5.0 | Multiplier on the tables' maximum and minimum learning rates |
| `--engram-embedding-weight-decay` | 0.0 | Weight decay of the tables |
| `--engram-freeze-embedding` | off | Keep the tables fixed; the dense part still trains |
| `--engram-offload-optimizer-state` | off | Keep the tables' optimizer state and update on the CPU |
| `--engram-host-tables` | off | Keep the tables, their gradient and optimizer state in host memory |
| `--no-engram-host-tables-deferred-update` | (deferred) | Run the host tables' AdamW at the step instead of during the next step |
| `--no-engram-host-tables-async-accumulate` | (async) | Add the host tables' row gradients in the backward instead of on a worker thread |
| `--engram-host-tables-wait-timeout` | 600 | Seconds a wait for the host-table workers may take before it raises |

Layer IDs follow `--hybrid-layer-pattern` with the pipeline separators (`|`) removed, so the
same IDs work for any pipeline split. A selected layer must be a transformer layer (attention,
MLA, MLP, MoE and similar); a Mamba layer cannot carry the memory. MTP layers never get one.
The memory is added to the residual stream before the layer runs. With the hybrid
hyper-connection wrapper (`--enable-mhc-connections`), it is added to every residual stream
before the wrapper's read gate.

The training adapter builds `EngramConfig` from CLI or YAML arguments and validates the
HybridModel, dataset and parallel settings before allocating the tables.

## Table layouts

Each table is split into contiguous, possibly uneven row ranges. With `R` rows over `N` owners,
owner `r` holds `R // N` rows, plus one for `r < R % N`. The full table is never allocated, and
no padding enters the logical shape.

### EP layout

The tables are expert parameters (`allreduce=False`). DDP reduces their gradients over
expert-data-parallel, and the distributed optimizer shards their state with the experts'. EP
works without MoE layers when Engram is enabled. When MoE and Engram coexist, they share the
EP group. Engram issues its own all-to-alls over the EP group, separately from the MoE token
dispatcher, so it works with any dispatcher. `--moe-expert-rank-capacity-factor` is rejected
(see the limitations).

## Lookup

The owner of each row is computed in closed form. Requests are exchanged with
`all_to_all_single`, the owners gather their rows, and the rows return through a differentiable
all-to-all. Backward sends gradients back to the owners, which accumulate them. In
deterministic mode, the owner sums repeated rows with a segmented reduction instead of atomics.

## Known issue: cross-node all-to-all with the SPCX network plugin

The lookup sends all-to-alls with uneven splits across nodes. The SPCX network plugin
(`NCCL_NET_PLUGIN=spcx`) can drop part of such grouped sends. The receiver then reads stale data
or hangs. This is reported for SPCX 1.4, as shipped in NGC PyTorch 26.07-era images. No fix has
been confirmed for later versions. See
[NVIDIA-NeMo/Megatron-Bridge#5462](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/5462)
and the Megatron Core 0.19 known issues. Engram is affected when the ranks that shard a
table span NVLink domains. NCCL logs `Using network SPCX` when the plugin is active.

Each of these workarounds avoids it:

- `NCCL_NET_SHARED_COMMS=0`;
- `NCCL_PXN_DISABLE=1`;
- `NCCL_NET_PLUGIN=none NCCL_NET=IB`.

Under Slurm with Pyxis, variables that the image or enroot already sets keep their image values
unless they are passed with `srun --container-env=NAME,...`. Check the NCCL INFO lines
(`... set by environment to ...`) to confirm that a workaround applied.

## Optimizer

Only the table weights carry `is_engram_embedding=True`. A parameter override multiplies their
maximum and minimum learning rate by `--engram-embedding-lr-multiplier` and sets their weight
decay. The projections, gates, norms and convolution follow the model's ordinary settings. With
Muon, the tables are embedding parameters and go to Adam.

`--engram-freeze-embedding` keeps the tables fixed. They still serve lookups but take no
gradient, so they get no gradient buffer and no optimizer state.

`--engram-offload-optimizer-state` keeps the tables' FP32 main weights and Adam moments on the
CPU and runs their update there, through the hybrid device optimizer. It requires
`--optimizer-cpu-offload --use-precision-aware-optimizer`. Only the tables are offloaded: every
other parameter keeps its optimizer on the GPU, and `--optimizer-offload-fraction` is ignored.
The tables themselves (BF16) and their FP32 gradient buffer stay on the GPU. With the default
precision, a table parameter is expected to take about 6 bytes of GPU memory instead of
6 + 12/D, where D is the expert data-parallel size that the distributed optimizer shards the
12 bytes of main weight and moments over (18 bytes at D = 1). Host memory takes about 16 bytes
per locally owned table parameter (main weight, two moments and a pinned gradient copy). The
update is dense, as on the GPU. The flag works with Adam only, because the hybrid device
optimizer needs `--use-precision-aware-optimizer`, which requires `--optimizer adam`; with Muon
it is rejected. With the distributed optimizer, a checkpoint can be resumed with the flag
switched on or off; the tables' optimizer state is then loaded on the CPU or the GPU. The other
parameters keep their precision-aware optimizer settings (moment and main weight dtypes) when
the distributed optimizer and TransformerEngine's FusedAdam are used without FP8 training.
The same selection is available without this flag as
`--optimizer-cpu-offload-param-attrs is_engram_embedding`.

### Host tables

`--engram-host-tables` moves the tables themselves to host memory: each rank keeps its row
shard (BF16), the FP32 main copy, the FP32 gradient and both Adam moments in pageable host
memory, about 18 bytes per locally owned table parameter. The tables take no GPU memory. In
the forward pass the owning rank copies only the requested rows to the GPU. In the backward
pass it sums repeated rows on the GPU, in a deterministic order, and adds them to the host
gradient. DDP scales, checks and zeroes the host gradient with its own buffers, and a CPU AdamW
member of the chained optimizer clips it with the global norm and updates the tables.
The updates are those of `--engram-offload-optimizer-state`: bit-identical without clipping
until the first moment flush (below); the clipping norm is summed in a different order.

The flag requires expert parallelism over every rank (EP equal to the world size): an expert
data-parallel size of 1 and TP = PP = CP = 1, `--optimizer adam`, FP32 gradient accumulation (no `--grad-reduce-in-bf16`),
no FSDP, no CUDA graphs, no `--dsa-indexer-clip-grad`, and dist-ckpt with
`--dist-ckpt-optim-fully-reshardable` and without `--async-save`. It replaces
`--engram-offload-optimizer-state`. A checkpoint of GPU tables saved fully reshardable resumes
with host tables; the reverse direction is not supported.

By default two worker threads take host work off the step's critical path; the results are
bit-identical to running it inline:

- **Deferred update.** At the optimizer step every row is marked pending and a worker runs the
  AdamW in row chunks while the next step computes. A forward that reads a pending row updates
  it first, on the main thread with the shard's threads, so no row is read stale. The next
  step's optimizer step, a checkpoint save or load, the parameter norm and a weight reload wait
  for the update. It needs `head_dim` to be a multiple of 16 (the row-subset AdamW is then
  bit-identical to the dense one); other widths run the update at the step and log a warning.
- **Background accumulation.** The backward copies each micro-batch's unique rows and their
  gradient sums into one of two pinned buffers per table and returns; a worker adds them to
  the host gradient in submission order. Reads of the gradient (scaling, NaN check, norm,
  zeroing, the update) wait for the table's additions.

A worker error is raised by every later wait, at the latest at the next step or checkpoint
save; a wait that takes longer than `--engram-host-tables-wait-timeout` seconds raises with the
rank, the step and what it waited for. The multi-table lookup copies the row IDs of all tables
to the host in one transfer per micro-batch.

Without the workers the row copies, the gradient accumulation and the AdamW update run on the
critical path. The update is dense over the whole table: per locally owned table parameter it reads the FP32
gradient and reads and writes the main copy and both moments (28 bytes), then rounds the main
copy into the weight (6 more bytes). It therefore adds about 34 bytes / (host memory bandwidth)
per locally owned parameter to every step; measure it on the target host. The update and the
host-side row passes (gather, gradient accumulation, scaling, norm, zeroing) run with
`--optimizer-cpu-num-threads` threads, by default the cores divided by the local ranks. The
moments are allocated at startup, so host memory for about 18 bytes per locally owned
parameter must be free before the first step, plus about 4 bytes per parameter while a
checkpoint is loaded (a separate target for the FP32 main copy; the moments load in place),
plus a reused buffer for the gradient rows touched in a step (its capacity grows by doubling,
so it can reach twice their size, and briefly three times while it grows).

The host tables and moments sit in mappings that forked processes do not inherit
(`MADV_DONTFORK`). Otherwise the DataLoader workers, which fork after the model is built, would
keep the pages that every step rewrites and the node would hold them twice. A forked process
must not touch them, so asynchronous checkpoint saving, which forks, is not supported. Every 100
steps, moments that decayed into subnormal numbers are set to zero; at the default eps this is
below the FP32 resolution of the update. Subnormals slow the CPU AdamW several times over.

When `--use-cpu-initialization` is not set, each table's local rows are initialized on the
GPU, with the draws of a GPU table, and then moved to the host, one table at a time. Use
`--use-cpu-initialization` when a single table's rows do not fit in free GPU memory.

## Checkpointing

Each table is saved as an irregular `ShardedTensor` whose global shape is the full table and
whose local shard is the owned row range. Replicas are marked as such. The model weights
therefore load under a different EP size.

The tables' optimizer state follows the checkpoint format:

- In the default format, it loads at another data- or context-parallel size with the same EP size.
- To change the EP size, save it fully reshardable
  (`--dist-ckpt-optim-fully-reshardable`). It then loads when the table optimizer sits at the same
  position in the chained optimizer of both runs. Otherwise, resume with `--no-load-optim`.

## Pipelines, recomputation and CUDA graphs

- Pipeline and virtual pipeline parallelism: before each schedule, the first stage prefetches
  the microbatch token IDs and broadcasts them to every stage. Every model chunk then reads its
  memory's tokens without a forward-time collective.
- Sequence parallelism: hashing runs on the full sequence before the sequence-parallel split,
  and the short convolution fetches its left context from the previous tensor-parallel rank.
- Context parallelism: the memory follows the zigzag layout, which all layers must run in
  (`--attention-cp-layout`, `--linear-cp-layout`). It restores the token
  row from the shards of the context-parallel ranks, hashes it, and keeps the rows of its own
  positions. The short convolution takes its left context from the neighboring ranks, so the
  rows of a memory layer must be long enough to hold that context: in one zigzag chunk of an
  unpacked row.
- Packed sequences (THD) are supported through the `--sft` path. Under context parallelism a
  packed row is split per document. With pipeline parallelism packed rows require
  `--pad-packed-seq-alignment max` and `--max-seqlen-per-dp-cp-rank` equal to the packed row
  width (`--max-seq-length-per-sample` when it is set, `--seq-length` otherwise).
  `--dataloader-inter-document-masking` with context parallelism requires `--sft`.
- Activation recomputation replays the memory from the token IDs, on every rank of the EP group
  together.
- CUDA graphs: only Transformer Engine per-layer capture restricted to the MoE scopes
  (`--cuda-graph-modules moe`, `moe_router` or `moe_preprocess`) is supported, and the memory
  must then sit on a non-MoE layer. The lookup has data-dependent shapes and always runs eagerly.

## Limitations

Rejected at startup, unless noted:

- GPT models (Engram is integrated into hybrid models only; `GPTModel` rejects it) and
  `hybrid_layer_config_list`;
- inference and generation (`--transformer-impl inference_optimized` is rejected at startup;
  any other inference or generation call raises in the model's forward);
- FP16 parameters and FP4 training (BF16 and FP32 parameters work, and FP8 or MXFP8 recipes run
  the rest of the model);
- Megatron-FSDP and FSDP2;
- ModelOpt model building, including ModelOpt distillation (rejected when the hybrid model is
  built). Offline logits distillation (`--logits-save-dir`, `--logits-load-dir`) is not
  rejected and has not been validated with Engram;
- whole-layer and full-iteration CUDA graphs;
- sequence-packing schedulers (including the one `--use-varlen-dataset` selects) and dynamic
  context parallelism;
- `--overlap-moe-expert-parallel-comm`, `--moe-shortcut-connection`,
  `--moe-expert-rank-capacity-factor`, wide residuals and muP;
- hash-routed MoE layers together with sequence parallelism.

Engram tables are plain PyTorch parameters in the model's parameter dtype (host tensors with
`--engram-host-tables`). Request deduplication across microbatches, prefetching the rows of a
later microbatch and FP8 table storage are not supported.

## Credits

The package comes from the Engram support in
[NVIDIA/Megatron-LM#7231](https://github.com/NVIDIA/Megatron-LM/pull/7231) and
[NVIDIA/Megatron-LM#7553](https://github.com/NVIDIA/Megatron-LM/pull/7553) by Li Tao.
