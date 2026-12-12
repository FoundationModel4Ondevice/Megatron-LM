## How to use ?

Add these flags to enable optimizer cpu offload in MCore.

```bash
--optimizer-cpu-offload
--optimizer-offload-fraction 1.0
--use-precision-aware-optimizer
```

## Configuration Recommendations

Gradient copy from GPU to CPU, CPU optimizer step, and subsequent parameter copy from CPU to GPU can be time-consuming operations, and it is recommended to use the flag `--overlap-cpu-optimizer-d2h-h2d` to execute them concurrently. It is always on when parameters are selected for offload (below).

torchrun sets `OMP_NUM_THREADS=1` unless it is set, which would leave the CPU optimizer a single
core. In that case the CPU optimizer step uses the cores the process may run on divided by
`LOCAL_WORLD_SIZE`; `--optimizer-cpu-num-threads` sets the number explicitly. The thread count
does not change the results.

BF16 gradients move to the CPU in BF16 and are widened to FP32 there. With round-to-nearest
main parameters (the default), the updated FP32 values are rounded to BF16 on the CPU before the
copy, so the copy back to the GPU moves half the bytes; the result is the same as a GPU cast.

## Offloading only selected parameters

By default the parameters to offload are chosen by size, in parameter order, until
`--optimizer-offload-fraction` of them is reached. To offload specific parameters instead, for
example a large embedding table while the rest of the model keeps its optimizer on the GPU,
select them by name pattern or by parameter attribute:

```bash
--optimizer-cpu-offload
--use-precision-aware-optimizer
--optimizer-cpu-offload-param-attrs is_engram_embedding
```

- `--optimizer-cpu-offload-param-names` takes one or more name patterns in unix filesystem path
  syntax (for example `"*.word_embeddings.weight"`).
- `--optimizer-cpu-offload-param-attrs` takes one or more attribute names; a parameter is
  selected if one of them is set on it and truthy.

When either flag is given, only the selected parameters are offloaded and
`--optimizer-offload-fraction` is ignored. A parameter matching any name pattern or any
attribute is selected.

The selected parameters form their own optimizer parameter groups. A checkpoint saved with the
distributed optimizer can be resumed with another selection: the optimizer state is placed where
the new selection says.

With the distributed optimizer and TransformerEngine's FusedAdam, the parameters that stay on
the GPU are updated by FusedAdam with the same precision-aware settings as without CPU offload
(`--exp-avg-dtype`, `--exp-avg-sq-dtype`, `--main-params-dtype`, `--store-param-remainders`),
and only the offloaded parameters get an FP32 copy, on the CPU. This does not apply with FP8
training or `--main-params-rounding stochastic`: there every parameter keeps an FP32 copy and
FP32 moments.

In code, the same selection is the `cpu_offload` key of a `ParamGroupOverride`: `True` always
offloads the matching parameters and `False` never does. Parameters without the key follow
`optimizer_offload_fraction`, unless some override selects parameters with `cpu_offload=True`,
in which case they stay on the GPU.
