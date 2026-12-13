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
errs = [p for p in sorted(out.glob("*.err")) if p.stat().st_size]
if errs:
    print("## first stderr lines\n```")
    for path in errs[:8]:
        print(f"{path.name}: {path.read_text(errors='replace').strip().splitlines()[-1][:200]}")
    print("```")
