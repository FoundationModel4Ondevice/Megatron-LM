## How to use ?

Add these flags to enable optimizer cpu offload in MCore.

```bash
--optimizer-cpu-offload
--optimizer-offload-fraction 1.0
--use-precision-aware-optimizer
```

## Configuration Recommendations

Gradient copy from GPU to CPU, CPU optimizer step, and subsequent parameter copy from CPU to GPU can be time-consuming operations, and it is recommended to use the flag `--overlap-cpu-optimizer-d2h-h2d` to execute them concurrently.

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

The selected parameters form their own optimizer parameter groups, so a checkpoint has to be
resumed with the same selection it was saved with.

In code, the same selection is the `cpu_offload` key of a `ParamGroupOverride`: `True` always
offloads the matching parameters and `False` never does. Parameters without the key follow
`optimizer_offload_fraction`, unless some override selects parameters with `cpu_offload=True`,
in which case they stay on the GPU.
