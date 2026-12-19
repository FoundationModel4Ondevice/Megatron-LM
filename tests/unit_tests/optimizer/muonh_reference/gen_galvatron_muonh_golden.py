"""Generate MuonH goldens from the *original* Galvatron-LM implementation.

Not a test: run once, inside the ngc-pytorch-26.11 container (CPU is enough), with Galvatron-LM
and emerging_optimizers 0.3.0 (the version Galvatron's route_prev_01 used) first on sys.path and
neither this repository nor research/runs/pylibs (``-I`` drops PYTHONPATH):

    cd /tmp && python -I -c "import sys; \
      sys.path[:0] = ['/groups/AI-LMM/users/taehwak.kwon/workspace/Galvatron-LM', \
                      '/groups/AI-LMM/users/taehwak.kwon/research/runs/ref_pylibs/eo030']; \
      sys.argv = ['gen', '<repo>/tests/unit_tests/optimizer/muonh_reference/galvatron_muonh_golden.pt']; \
      exec(open('<repo>/tests/unit_tests/optimizer/muonh_reference/gen_galvatron_muonh_golden.py').read())"

(eo030 = ``pip install --no-deps --target research/runs/ref_pylibs/eo030
"emerging_optimizers @ git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.3.0"``.)
Generated 2026-12-19 from Galvatron-LM a44ac0367 (torch 2.15.0a0 nv26.11).

The optimizer is built exactly the way Galvatron's factory builds it
(``_muonh_config_to_cls`` / ``_muonh_config_to_kwargs`` from an OptimizerConfig with the
route_prev_01 recipe: lr 5e-3, ``--muon-coefficient-type simple --muon-num-ns-steps 8``,
weight decay 0.1, defaults otherwise). The parameters mimic the matrix kinds of the model: a
fused GQA linear_qkv tagged for the per-head hyperball, an attention output projection, an MLP
matrix, and an fp32 router gate. test_muonh.py replays the same inputs through the port.
"""

import sys
from types import SimpleNamespace

import torch

from megatron.core.optimizer import emerging_optimizers as eo
from megatron.core.optimizer.optimizer_config import OptimizerConfig

import emerging_optimizers

# Small GQA attention: 4 query heads, 2 KV groups, head_dim 8, hidden 32.
NP, NG, HD, H = 4, 2, 8, 32
SHAPES = {
    "linear_qkv": ((NP + 2 * NG) * HD, H),
    "linear_proj": (H, NP * HD),
    "linear_fc1": (96, H),
    "router": (8, H),
}
STEPS = 3


def make_inputs(seed: int = 1234):
    g = torch.Generator().manual_seed(seed)
    weights, grads = {}, {}
    for name, (rows, cols) in SHAPES.items():
        dtype = torch.float32
        weights[name] = torch.randn(rows, cols, generator=g, dtype=dtype) / cols**0.5
        grads[name] = [torch.randn(rows, cols, generator=g, dtype=dtype) * 1e-2 for _ in range(STEPS)]
    return weights, grads


def build_params(weights):
    params = {}
    for name, w in weights.items():
        p = torch.nn.Parameter(w.clone())
        if name == "linear_qkv":
            # What the factory stamps on linear_qkv for muonh (split heads, and is_qkv for Muon).
            p.hyperball_head_split = (0, HD)
            p.is_qkv = True
        params[name] = p
    return params


def run(optimizer_factory, weights, grads):
    params = build_params(weights)
    opt = optimizer_factory(list(params.values()))
    traj = {name: [] for name in params}
    for step in range(STEPS):
        for name, p in params.items():
            p.grad = grads[name][step].clone()
        opt.step()
        for name, p in params.items():
            traj[name].append(p.detach().clone())
    return traj


def main(out_path: str):
    model_cfg = SimpleNamespace(
        num_attention_heads=NP, num_query_groups=NG, kv_channels=HD, attention_output_gate=False
    )
    chunks = [SimpleNamespace(config=model_cfg)]
    weights, grads = make_inputs()
    results = {}
    for prec in ("highest", "medium"):
        cfg = OptimizerConfig(
            optimizer="muonh",
            lr=5e-3,
            min_lr=5e-4,
            weight_decay=0.1,
            muon_coefficient_type="simple",
            muon_num_ns_steps=8,
            muon_fp32_matmul_prec=prec,
        )
        cls = eo._muonh_config_to_cls(cfg)
        kwargs = eo._muonh_config_to_kwargs(cfg, chunks, None)

        def factory(ps, cls=cls, kwargs=kwargs, cfg=cfg):
            return cls([{"params": ps, "lr": cfg.lr, "weight_decay": cfg.weight_decay}], **kwargs)

        results[prec] = run(factory, weights, grads)
        printable = {k: v for k, v in kwargs.items() if not callable(v)}
        print(prec, cls.__module__, printable)
    torch.save(
        {
            "meta": {
                "source": "Galvatron-LM megatron/core/optimizer/muonh.py @ a44ac0367",
                "emerging_optimizers": emerging_optimizers.__version__
                if hasattr(emerging_optimizers, "__version__")
                else "?",
                "torch": torch.__version__,
                "shapes": SHAPES,
                "steps": STEPS,
                "np_ng_hd_h": (NP, NG, HD, H),
            },
            "weights": weights,
            "grads": grads,
            "results": results,
        },
        out_path,
    )
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1])
