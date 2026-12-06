"""Markdown tables of the live runs (runs/final/live-rtc), recomputed from episodes.csv.

Usage: python scripts/live_results_tables.py
Pairs are (task, seed) within one run; seeds of runs split into parts are merged.
p: exact two-sided McNemar test on discordant pairs.
"""
import csv
import json
import math
import os
from collections import defaultdict

R = "runs/final/live-rtc"
ALIAS = {"seq_s1": "SEQ", "fis_sp": "FIS_sp"}
MAIN = [  # condition, label, code, run folders (merged)
    ("Strong (dorm)", "teammate, server 1", "bcb4c07, old upload rule", ["strong/test/fis-dorm-20261206-004755-000330Z"]),
    ("Strong (dorm)", "L2, server 2", "6a06bb4 + 4e6cdb6", ["strong/test/terry-dorm-clear-20261206-030118-507579Z",
                                                           "strong/test/terry-dorm-clear-walkerfill-20261206-035607-397597Z"]),
    ("Strong (dorm)", "regression check", "4e6cdb6", ["strong/test/terry-L0-clear-regression-20261206-033320-395305Z"]),
    ("Strong (dorm)", "teammate ablation", "before 4e6cdb6, old upload rule", ["strong/test/ablation-dorm-20261206-023620-254459Z",
                                                             "strong/test/ablation-dorm-resume-walker-20261206-025438-404007Z",
                                                             "strong/test/ablation-dorm-resume-25to29-20261206-030156-231195Z"]),
    ("Strong (dorm)", "L4", "22d9033", ["strong/test/terry-L4-strong-20261206-042036-660957Z"]),
    ("+15 ms each way", "L1", "6a06bb4", ["strong/test/terry-dorm-delay15-20261206-031350-364111Z"]),
    ("+30 ms each way", "teammate", "bcb4c07", ["strong/test/fis-netem-delay30-20261206-005457-008403Z"]),
    ("+30 ms each way", "reproduction (eduroam)", "6a06bb4", ["strong/test/terry-netem-delay30-20261206-022655-268073Z"]),
    ("+30 ms each way", "L1", "4e6cdb6", ["strong/test/terry-dorm-delay30-new-20261206-033736-687474Z"]),
    ("+45 ms each way", "L1", "4e6cdb6", ["strong/test/terry-dorm-delay45-new-20261206-034607-519687Z"]),
    ("3 % loss, old upload rule", "teammate", "bcb4c07", ["strong/test/fis-netem-loss3-20261206-010312-310424Z"]),
    ("3 % loss, old upload rule", "reproduction (eduroam)", "6a06bb4", ["strong/test/terry-netem-loss3-20261206-023543-180136Z"]),
    ("3 % loss, backpressure", "L0", "4e6cdb6", ["strong/test/terry-L0-loss3-20261206-032505-672845Z"]),
    ("3 % loss, backpressure", "L4", "22d9033", ["strong/test/terry-L4-loss3-20261206-044106-435896Z"]),
    ("Weak site (campus, stationary)", "teammate ablation", "f811ef5", ["weak/test/ablation-weak-20261206-040609-426214Z"]),
    ("Hallway trace replayed (emulated)", "teammate", "bcb4c07, old upload rule", ["walking/test/fis-hallway-replay-20261206-011603-064558Z"]),
]
ABLATIONS = [
    ("Strong, teammate (before 4e6cdb6: FIS and FIS_sp with the old upload rule)", MAIN[3][3]),
    ("Weak site, teammate (f811ef5)", MAIN[14][3]),
    ("Strong, L4 (22d9033)", MAIN[4][3]),
    ("3 % loss, L4 (22d9033)", MAIN[13][3]),
]
ORDER = ["RTC", "SEQ", "OR", "OR_sp", "FIS", "FIS_compat", "FIS_sp"]
PAIRS = [("SEQ", "RTC"), ("OR", "SEQ"), ("OR_sp", "OR"), ("FIS_sp", "FIS"), ("FIS_sp", "FIS_compat"),
         ("FIS_sp", "OR_sp"), ("FIS_sp", "SEQ")]


def load(folders):
    eps = {}
    for f in folders:
        p = os.path.join(R, f, "episodes.csv")
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            m = ALIAS.get(r["method"], r["method"])
            eps[(m, r["task"], r["seed"])] = r
    return eps


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def paired(eps, a, b):
    ka = {k[1:] for k in eps if k[0] == a}
    kb = {k[1:] for k in eps if k[0] == b}
    keys = ka & kb
    oa = sum(eps[(a,) + k]["success"] == "True" and eps[(b,) + k]["success"] != "True" for k in keys)
    ob = sum(eps[(b,) + k]["success"] == "True" and eps[(a,) + k]["success"] != "True" for k in keys)
    return keys, oa, ob


def rate(eps, m, keys):
    xs = [eps[(m,) + k] for k in keys]
    s = 100 * sum(x["success"] == "True" for x in xs) / max(1, len(xs))
    st = 100 * sum(int(x["stall_ticks"]) for x in xs) / max(1, sum(int(x["steps"]) for x in xs))
    per = {t: sum(eps[(m,) + k]["success"] == "True" for k in keys if k[0] == t) for t in ("catcher_v3", "hard_lunar_lander", "mjc_walker")}
    nt = {t: sum(1 for k in keys if k[0] == t) for t in per}
    return s, st, per, nt


def fmt_p(p):
    return f"{p:.2g}" if p < 0.01 else f"{p:.2f}"


print("### Table 1. Serial (SEQ) vs FIS_sp, every live run\n")
print("| Condition | Run | Code | Pairs | SEQ success | FIS_sp success | Only FIS_sp / only SEQ | p | Stall SEQ / FIS_sp | Per task SEQ → FIS_sp (catcher, lunar, walker) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for cond, label, code, folders in MAIN:
    eps = load(folders)
    keys, a, b = paired(eps, "FIS_sp", "SEQ")
    if not keys:
        continue
    s1, st1, p1, nt = rate(eps, "SEQ", keys)
    s2, st2, p2, _ = rate(eps, "FIS_sp", keys)
    tasks = ", ".join(f"{p1[t]}→{p2[t]}/{nt[t]}" for t in p1)
    print(f"| {cond} | {label} | {code} | {len(keys)} | {s1:.1f}% | {s2:.1f}% | {a} / {b} | {fmt_p(mcnemar(a, b))} | {st1:.1f}% / {st2:.1f}% | {tasks} |")

print("\n### Table 2. Live ablations: success % (stall %)\n")
print("| Run | Pairs | " + " | ".join(ORDER) + " |")
print("|---|---|" + "---|" * len(ORDER))
for title, folders in ABLATIONS:
    eps = load(folders)
    methods = {k[0] for k in eps}
    common = None
    for m in methods:
        km = {k[1:] for k in eps if k[0] == m}
        common = km if common is None else common & km
    cells = []
    for m in ORDER:
        if m in methods:
            s, st, _, _ = rate(eps, m, common)
            cells.append(f"{s:.1f} ({st:.1f})")
        else:
            cells.append("—")
    print(f"| {title} | {len(common)} | " + " | ".join(cells) + " |")

print("\n### Table 3. Live ablations: paired differences, percentage points (only A / only B, p)\n")
print("| Run | " + " | ".join(f"{a} − {b}" for a, b in PAIRS) + " |")
print("|---|" + "---|" * len(PAIRS))
for title, folders in ABLATIONS:
    eps = load(folders)
    cells = []
    for a, b in PAIRS:
        keys, oa, ob = paired(eps, a, b)
        cells.append(f"{100 * (oa - ob) / len(keys):+.1f} ({oa}/{ob}, p={fmt_p(mcnemar(oa, ob))})" if keys else "—")
    print(f"| {title} | " + " | ".join(cells) + " |")

print("\n### Table 4. Stale-prefix switches (% of chunk switches whose guidance prefix continued a chunk no longer executing)\n")
print("| Run | " + " | ".join(ORDER) + " |")
print("|---|" + "---|" * len(ORDER))
for title, folders in ABLATIONS:
    eps = load(folders)
    cells = []
    for m in ORDER:
        xs = [r for k, r in eps.items() if k[0] == m]
        if not xs:
            cells.append("—")
            continue
        sw = sum(int(float(r.get("switches") or 0)) for r in xs)
        sp = sum(int(float(r.get("stale_prefix") or 0)) for r in xs)
        cells.append(f"{100 * sp / max(1, sw):.0f}")
    print(f"| {title} | " + " | ".join(cells) + " |")
