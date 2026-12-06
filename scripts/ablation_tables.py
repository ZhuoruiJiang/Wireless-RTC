"""Markdown tables for simulated ablations (isr.sim_run runs).

Usage: python scripts/ablation_tables.py RUN_GLOB [RUN_GLOB ...]
Pools every episodes.csv matched by the globs. Per condition (trace column):
  table 1: success % per method (pooled over tasks), stall %, mean executed age;
  table 2: paired differences (percentage points) with exact McNemar p for the
           comparisons in PAIRS whose methods are both present.
Pairs are matched on (task, episode); episodes share seed and trace offset.
"""
import csv
import glob
import json
import math
import sys
from collections import defaultdict

PAIRS = [("SEQ", "RTC", "delay predictor"), ("OR", "SEQ", "pipelining"),
         ("FIS_compat", "FIS", "compatible adoption"), ("FIS_sp", "FIS_compat", "server-held prefix"),
         ("FIS_sp", "OR_sp", "independent streams"), ("OR_sp", "OR", "prefix (shared stream)"),
         ("FIS_sp", "SEQ", "whole method"), ("FIS_sp", "FIS_sp_W1", "window vs W=1"),
         ("FIS_sp", "FIS_sp_W8", "window vs W=8")]


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main():
    rows = []
    for pattern in sys.argv[1:]:
        for d in glob.glob(pattern):
            try:
                rows += list(csv.DictReader(open(d + "/episodes.csv", newline="", encoding="utf-8")))
            except FileNotFoundError:
                pass
    by = defaultdict(dict)                      # (trace, method) -> {(task, episode): row}
    for r in rows:
        by[(r["trace"], r["method"])][(r["task"], r["episode"])] = r
    traces = list(dict.fromkeys(r["trace"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    print("| Condition | " + " | ".join(methods) + " |")
    print("|---|" + "---|" * len(methods))
    for t in traces:
        cells = []
        for m in methods:
            eps = list(by.get((t, m), {}).values())
            if not eps:
                cells.append("")
                continue
            succ = 100 * sum(e["success"] == "True" for e in eps) / len(eps)
            stall = 100 * sum(int(e["stall_ticks"]) for e in eps) / max(1, sum(int(e["steps"]) for e in eps))
            h = [0] * 9
            for e in eps:
                for i, v in enumerate(json.loads(e["age_hist"])):
                    h[i] += v
            age = sum(i * v for i, v in enumerate(h[:-1])) / max(1, sum(h[:-1]))
            cells.append(f"{succ:.1f} ({stall:.1f} / {age:.2f})")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("\nCells: success % (stall % / mean executed observation age in ticks); n = episodes per method.\n")
    pairs = [(a, b, why) for a, b, why in PAIRS if a in methods and b in methods]
    print("| Condition | " + " | ".join(f"{a} − {b} ({why})" for a, b, why in pairs) + " |")
    print("|---|" + "---|" * len(pairs))
    for t in traces:
        cells = []
        for a, b, _ in pairs:
            A, B = by.get((t, a), {}), by.get((t, b), {})
            keys = A.keys() & B.keys()
            if not keys:
                cells.append("")
                continue
            only_a = sum(A[k]["success"] == "True" and B[k]["success"] != "True" for k in keys)
            only_b = sum(B[k]["success"] == "True" and A[k]["success"] != "True" for k in keys)
            cells.append(f"{100 * (only_a - only_b) / len(keys):+.1f} (p={mcnemar(only_a, only_b):.3g}, n={len(keys)})")
        print(f"| {t} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
