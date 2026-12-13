"""DGX H100 simulation: Qwen4-35B-A3B + Engram host tables, 2M tokens/step, 8k sequences.

DGX H100 (NVIDIA user guide): 8x H100 SXM 80GB, 2x Xeon 8480C (56 cores each), 2 TB DDR5 (32 DIMMs).
Memory bandwidth: theoretical 307 GB/s per socket (8 ch x DDR5-4800, own calculation); effective 70-80%.
x8 = whole node (2 sockets); x4 = half node (GPUs of one socket, 56 cores, 1 TB, one socket's bandwidth).
Per-rank host-path costs are the ones measured on this PC (4 threads; see bench_*.jsonl).
"""
import json

exec(open("/home/taehwak/workspace/engram-sim/sim.py").read().split("def scenario")[0])  # model + measurements

HBM, RESERVED = 80, 4          # GB per GPU; CUDA context, NCCL, fragmentation (assumption)

def run(gpus, sockets, eff, mfu):
    bw = 307 * sockets * eff                    # effective node (or half-node) bandwidth
    ram = 1024 * sockets
    micro = TOKENS // SEQ // gpus
    t_gpu = TOKENS * (6 * ACTIVE_FLOP_PARAMS + ATTN_FLOP_PER_TOKEN) / (gpus * 989e12 * mfu)
    per_micro = (U["fwd_ms_per_micro_16tables"] + U["bwd_ms_per_micro_16tables"]) / 1e3 * micro
    book = sum(U["per_step_ms_16tables"].values()) / 1e3 * (8 / gpus)
    tab_update = 34 * P_TAB / 1e9 / bw          # all ranks of the node at once
    book_fused = 2 * 4 * P_TAB / 1e9 / bw
    p_exp = P_EXP / gpus
    return dict(gpus=gpus, bw=bw, ram=ram, mfu=mfu, t_gpu=t_gpu, micro=micro, per_micro=per_micro,
                book=book, book_fused=book_fused, tab_update=tab_update, p_exp=p_exp,
                exp_update_full=34 * P_EXP / 1e9 / bw)

def gpu_left(gpus, grad_bytes, exp_opt_on_gpu, dense_opt_on_gpu=True):
    p_exp = P_EXP / gpus
    exp = p_exp * (2 + grad_bytes) + exp_opt_on_gpu * p_exp * 8      # FP32 master + BF16 m, v
    dense = P_DENSE * (2 + grad_bytes) + (P_DENSE * 12 / gpus if dense_opt_on_gpu else 0)
    used = (exp + dense) / 1e9
    return used, HBM - RESERVED - used

out = []
# Exposed host seconds per step. Corrections after the 2026-12-12 reviews:
# - the expert optimizer update on the CPU (HybridDeviceOptimizer.step) is synchronous and is
#   added to every stage; no planned slice overlaps it;
# - DDP scales the host gradient once per step (the expert factor; with per-token loss the
#   factor is 1 and the token-count scale applies instead), plus once when clipping triggers
#   (not counted here);
# - the CPU expert optimizer share also moves its grads down and params up over PCIe;
# - "fused passes" takes the cheaper of two dense passes and the touched-row passes;
# - background accumulation hides the backward accumulation of all but the last micro-batch;
#   the forward gather stays exposed (lookahead prefetch over the EP all-to-all is not planned).
EXP_CPU_FRACTION = {8: 0.7, 4: 1.0}
PCIE_GBPS = 25.0  # per GPU, effective (assumption)


def passes(r):
    u = U["per_step_ms_16tables"]
    current = (u["nan_check"] + u["scale"] + u["norm"] + u["zero"]) / 1e3 * (8 / r["gpus"])
    touched = (u["norm"] + u["scale"]) / 1e3 * (8 / r["gpus"])
    return current, min(r["book_fused"], touched)


def pr2_baseline(r):
    """PR #2 (GPU tables, CPU table optimizer) with the whole expert optimizer on the CPU."""
    p_tab, p_exp = P_TAB / r["gpus"], P_EXP / r["gpus"]
    _, left_no_exp_opt = gpu_left(r["gpus"], 4, 0.0)
    left = left_no_exp_opt - p_tab * (2 + 4) / 1e9  # BF16 table + FP32 main_grad on the GPU
    pcie = (p_tab + p_exp) * (4 + 2) / 1e9 / PCIE_GBPS  # grads down, params up
    return left, r["tab_update"] + pcie + r["exp_update_full"]


def host_fraction_for(gpus, hbm_left):
    """Expert optimizer CPU share that leaves host tables ``hbm_left`` GB per GPU."""
    _, left_all_gpu = gpu_left(gpus, 4, 1.0)
    return min(1.0, max(0.0, (hbm_left - left_all_gpu) / (8 * P_EXP / gpus / 1e9)))


def host_stages(r, frac):
    pcie = frac * P_EXP / r["gpus"] * (4 + 2) / 1e9 / PCIE_GBPS  # CPU expert share: grads, params
    exp = frac * r["exp_update_full"] + pcie
    fwd = U["fwd_ms_per_micro_16tables"] / 1e3 * r["micro"]
    bwd = U["bwd_ms_per_micro_16tables"] / 1e3
    book, book_fused = passes(r)
    return {
        "slice1": r["per_micro"] + book + r["tab_update"] + exp,
        "fused": r["per_micro"] + book_fused + r["tab_update"] + exp,
        "bg": fwd + bwd + book_fused + r["tab_update"] + exp,
        "deferred": fwd + bwd + book_fused + 0.05 + exp,
    }


print("== exposed host seconds per step (% of GPU step), expert optimizer CPU update included")
print("host tables, expert opt 70% CPU at x8 / 100% at x4:")
print("setup                 t_gpu | slice1 | fused passes | +bg accumulation | +deferred update")
for gpus, sockets in ((8, 2), (4, 1)):
    for eff in (0.7, 0.8):
        for mfu in (0.2, 0.35):
            r = run(gpus, sockets, eff, mfu)
            frac = EXP_CPU_FRACTION[gpus]
            stages = host_stages(r, frac)
            pr2_left, pr2 = pr2_baseline(r)
            frac_eq = host_fraction_for(gpus, pr2_left)
            r.update(stages=stages, expert_cpu_fraction=frac, hbm_left=gpu_left(gpus, 4, 1 - frac)[1],
                     pr2_hbm_left=pr2_left, pr2=pr2, host_fraction_at_pr2_hbm=frac_eq,
                     stages_at_pr2_hbm=host_stages(r, frac_eq))
            out.append(r)
            cells = " | ".join(f"{v:5.2f}s {v / r['t_gpu']:4.0%}" for v in stages.values())
            print(f"x{gpus} bw{r['bw']:.0f} mfu{mfu:.2f} {r['t_gpu']:6.1f} | {cells}")
print("\nPR #2 (GPU tables, expert opt 100% CPU) vs host tables with the same HBM left:")
for r in out:
    if r["mfu"] != 0.2:
        continue
    st = r["stages_at_pr2_hbm"]
    if r["pr2_hbm_left"] < 0:
        print(f"x{r['gpus']} bw{r['bw']:.0f}: PR #2 does not fit ({r['pr2_hbm_left']:.1f} GB left with the "
              f"whole expert optimizer on the CPU)")
        continue
    print(f"x{r['gpus']} bw{r['bw']:.0f}: HBM left {r['pr2_hbm_left']:5.1f} GB | PR #2 {r['pr2']:5.2f}s | "
          f"host tables (expert opt {r['host_fraction_at_pr2_hbm']:.0%} CPU): slice1 {st['slice1']:.2f}s, "
          f"fused {st['fused']:.2f}s, +bg {st['bg']:.2f}s, +deferred {st['deferred']:.2f}s")

print("\n== GPU memory per GPU: states / left for activations (80 GB, 4 GB reserved)")
for gpus in (8, 4):
    for label, gb, frac, dense_gpu in (
        ("FP32 grads, expert opt 100% GPU", 4, 1.0, True),
        ("FP32 grads, expert opt 30% GPU ", 4, 0.3, True),
        ("FP32 grads, expert opt on CPU  ", 4, 0.0, True),
        ("BF16 grads, expert opt on CPU  ", 2, 0.0, True),
        ("BF16 grads, all opt on CPU     ", 2, 0.0, False),
    ):
        used, left = gpu_left(gpus, gb, frac, dense_gpu)
        print(f"x{gpus} {label}: {used:5.1f} / {left:5.1f}")

print("\n== host RAM (GB): steady / while loading a checkpoint")
for gpus, ram in ((8, 2048), (4, 1024)):
    for frac in (0.7, 1.0):
        # tables: weight 2 + main 4 + grad 4 + moments 8; scratch up to 2x the touched rows (4 each);
        # load: a separate FP32 main-copy target (4), the moments load in place
        steady = (18 + 8 * U["touched_fraction_per_step"]) * P_TAB / 1e9 + frac * 16 * P_EXP / 1e9
        load = steady + 4 * P_TAB / 1e9
        print(f"x{gpus} (RAM {ram}) expert opt {frac:.0%} on CPU: {steady:.0f} / {load:.0f}")
json.dump(out, open("/home/taehwak/workspace/engram-sim/sim_dgx_out.json", "w"), indent=1)
