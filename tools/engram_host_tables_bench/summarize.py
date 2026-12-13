"""Print a short Markdown summary of one run_on_h100.sh results folder (paste-friendly)."""

import json
import pathlib
import re
import statistics
import sys

out = pathlib.Path(sys.argv[1])
print(f"# {out.name}\n")
print("## status\n```")
print((out / "status.txt").read_text().strip())
print("```\n")
env = (out / "env.txt").read_text(errors="replace") if (out / "env.txt").exists() else ""
for key in ("Model name", "Socket(s)", "NUMA node(s)", "THP", "numa_balancing"):
    line = next((l for l in env.splitlines() if l.strip().startswith(key)), None)
    if line:
        print(f"- {line.strip()}")
print()


def ranks(tag):
    rows = []
    for path in sorted(out.glob(f"{tag}.r*.json")):
        try:
            rows.append(json.loads(path.read_text().strip().splitlines()[-1]))
        except (IndexError, json.JSONDecodeError):
            pass
    return rows


tags = sorted({re.sub(r"\.r\d+\.json$", "", p.name) for p in out.glob("*.r*.json")})
cpu = [t for t in tags if t.startswith("cpu_")]
if cpu:
    print("## CPU (s/Gparam, median over ranks of each rank's median; max rank in brackets)\n")
    phases = None
    for tag in cpu:
        rows = ranks(tag)
        if not rows:
            print(f"- {tag}: no output")
            continue
        phases = phases or list(rows[0]["phases"])
        cells = []
        for phase in phases:
            values = [r["phases"][phase]["s_per_Gparam_median"] for r in rows if phase in r["phases"]]
            cells.append(f"{phase} {statistics.median(values):.2f} [{max(values):.2f}]")
        starts = [r.get("start", 0) for r in rows]
        print(f"- {tag} ({len(rows)} ranks, start spread {max(starts) - min(starts):.1f} s): " + ", ".join(cells))
    print()
host = [t for t in tags if t.startswith("host_")]
if host:
    print("## host path (ms per micro-batch or per step, 16 tables; median over ranks [max])\n")
    for tag in host:
        rows = ranks(tag)
        if not rows:
            print(f"- {tag}: no output")
            continue
        def cell(name, get):
            values = [get(r) for r in rows]
            return f"{name} {statistics.median(values):.1f} [{max(values):.1f}]"
        cells = [
            cell("fwd", lambda r: r["fwd_ms_per_micro_16tables_median"]),
            cell("bwd", lambda r: r["bwd_ms_per_micro_16tables_median"]),
        ] + [
            cell(name, lambda r, n=name: r["per_step_ms_16tables_median"][n])
            for name in rows[0]["per_step_ms_16tables_median"]
        ]
        touched = statistics.median(r["touched_fraction_per_step"] for r in rows)
        print(f"- {tag} ({len(rows)} ranks, touched {touched:.3f}): " + ", ".join(cells))
    print()
overlap = [t for t in tags if t.startswith("overlap_")]
if overlap:
    print("## overlap (median over ranks [worst rank])\n")
    for tag in overlap:
        rows = ranks(tag)
        if not rows:
            print(f"- {tag}: no output")
            continue
        def med(get, worst=max):
            values = [get(r) for r in rows]
            return statistics.median(values), worst(values)
        hidden = med(lambda r: r["hidden_fraction"] or 0.0, min)
        slowdown = med(lambda r: r["gpu_slowdown"])
        after = med(lambda r: r["exposed_update_s"]["after"])
        over = med(lambda r: r["exposed_update_s"]["deferred"])
        wait = med(lambda r: r["modes"]["deferred"]["accept_wait_s"])
        forced = med(lambda r: r["modes"]["deferred"]["forced_rows_per_table"])
        update = med(lambda r: r["modes"]["after"]["update_s"])
        step = med(lambda r: r["modes"]["none"]["wall_s"])
        tables = min(r["tables_run"] for r in rows), rows[0]["tables"]
        print(f"- {tag} ({len(rows)} ranks, tables {tables[0]}/{tables[1]}): step without update "
              f"{step[0]:.2f} s [{step[1]:.2f}], AdamW {update[0]:.2f} s [{update[1]:.2f}], exposed "
              f"after-step {after[0]:.2f} s [{after[1]:.2f}], exposed deferred {over[0]:.2f} s "
              f"[{over[1]:.2f}] (accept wait {wait[0]:.2f} s, forced rows/table {forced[0]:.0f}), hidden {hidden[0]:.0%} [{hidden[1]:.0%}], GPU slowdown "
              f"{slowdown[0]:.1%} [{slowdown[1]:.1%}]")
        if "overlapped_vs_none_s" in rows[0]:
            both = med(lambda r: r["overlapped_vs_none_s"])
            saved = med(lambda r: r["bwd_ms_saved_per_micro"], min)
            print(f"  - deferred update + background accumulation vs no update: {both[0]:+.2f} s "
                  f"[{both[1]:+.2f}] per step; backward host time saved {saved[0]:.1f} ms/micro "
                  f"[{saved[1]:.1f}]")
        verdict = "go" if hidden[1] >= 0.5 and slowdown[1] < 0.05 else "stop"
        print(f"  - Gate G1 ({tag}): {verdict} (needs hidden >= 50% and GPU slowdown < 5% on the worst rank)")
    print()
memory_log = out / "host_memory_x4.log"
if memory_log.exists():
    print("## x4 host memory (full size)\n")
    lines = [json.loads(l[l.index("{"):]) for l in memory_log.read_text(errors="replace").splitlines() if '{"rank"' in l]
    if not lines:
        print("- no output (see host_memory_x4.log)")
    for line in sorted(lines, key=lambda d: d["rank"]):
        if "skipped" in line:
            print(f"- rank {line['rank']}: skipped: {line['skipped']}")
            continue
        cells = ", ".join(f"{name} rss {p['rss_gib']:.0f} GiB / node avail {p['min_mem_available_gib']:.0f} GiB"
                          for name, p in line["phases"].items())
        print(f"- rank {line['rank']} (node {line['mem_total_gib']:.0f} GiB): {cells}")
    print()
errs = [p for p in sorted(out.glob("*.err")) if p.stat().st_size]
if errs:
    print("## first stderr lines\n```")
    for path in errs[:8]:
        print(f"{path.name}: {path.read_text(errors='replace').strip().splitlines()[-1][:200]}")
    print("```")
