"""Print the CPUs of slot K of N on a NUMA node: a disjoint share of its physical cores with
their hyperthread siblings, as production gives each rank (socket CPUs / local ranks).

usage: cpu_slots.py NODE SLOT SLOTS
"""
import os
import sys


def cpus_of(path):
    cpus = []
    for part in open(path).read().strip().split(","):
        low, _, high = part.partition("-")
        cpus.extend(range(int(low), int(high or low) + 1))
    return cpus


node, slot, slots = (int(v) for v in sys.argv[1:4])
cores = {}
allowed = os.sched_getaffinity(0)  # a container's cpuset may exclude part of the node
for cpu in (c for c in cpus_of(f"/sys/devices/system/node/node{node}/cpulist") if c in allowed):
    siblings = cpus_of(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    cores.setdefault(min(siblings), sorted(c for c in siblings if c in allowed))
per_slot = len(cores) // slots
if per_slot == 0:
    sys.exit(f"node {node} has {len(cores)} cores for {slots} slots")
mine = [cores[c] for c in sorted(cores)[slot * per_slot : (slot + 1) * per_slot]]
ordered = [s[0] for s in mine] + [cpu for s in mine for cpu in s[1:]]
print(",".join(str(c) for c in ordered))
