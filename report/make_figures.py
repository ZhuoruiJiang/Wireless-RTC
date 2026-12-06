"""Figures and numbers for the report, recomputed from the runs in the repository.

Run from the repository root:  python report/make_figures.py
Writes report/figures/*.pdf and report/figures/numbers.json.
"""
import csv
import glob
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = "report/figures"
os.makedirs(OUT, exist_ok=True)
LIVE = "runs/final/live-rtc"
SIM = "runs/final/isr-sim/ablation-kstress"
ALIAS = {"seq_s1": "SEQ", "fis_sp": "FIS_sp"}

# palette (reference instance, light): fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                      "#ee7fac", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 2})
COL_W = 3.45   # IEEE column width, inches


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def q(v, p):
    v = sorted(v)
    return v[int(p * (len(v) - 1))] if v else float("nan")


def load_live(folders):
    eps, reqs = {}, []
    for f in folders:
        d = os.path.join(LIVE, f)
        for r in csv.DictReader(open(os.path.join(d, "episodes.csv"), newline="", encoding="utf-8")):
            eps[(ALIAS.get(r["method"], r["method"]), r["task"], r["seed"])] = r
        for r in csv.DictReader(open(os.path.join(d, "requests.csv"), newline="", encoding="utf-8")):
            r["method"] = ALIAS.get(r["method"], r["method"])
            reqs.append(r)
    return eps, reqs


def load_sim(cond):
    eps, reps = {}, []
    for d in glob.glob(f"{SIM}/kstress-*-{cond}-*"):
        for r in csv.DictReader(open(d + "/episodes.csv", newline="", encoding="utf-8")):
            eps[(r["method"], r["task"], r["episode"])] = r
        for r in csv.DictReader(open(d + "/replies.csv", newline="", encoding="utf-8")):
            reps.append(r)
    return eps, reps


def paired(eps, a, b):
    ka = {k[1:] for k in eps if k[0] == a}
    kb = {k[1:] for k in eps if k[0] == b}
    keys = ka & kb
    oa = sum(eps[(a,) + k]["success"] == "True" and eps[(b,) + k]["success"] != "True" for k in keys)
    ob = sum(eps[(b,) + k]["success"] == "True" and eps[(a,) + k]["success"] != "True" for k in keys)
    n = len(keys)
    d = (oa - ob) / n if n else float("nan")
    se = math.sqrt(max(0.0, (oa + ob) - (oa - ob) ** 2 / n)) / n if n else float("nan")
    return dict(n=n, only_a=oa, only_b=ob, diff=100 * d, lo=100 * (d - 1.96 * se), hi=100 * (d + 1.96 * se),
                p=mcnemar(oa, ob))


def success(eps, m, keys=None):
    xs = [r for k, r in eps.items() if k[0] == m and (keys is None or k[1:] in keys)]
    return 100 * sum(r["success"] == "True" for r in xs) / max(1, len(xs)), len(xs)


def stall(eps, m):
    xs = [r for k, r in eps.items() if k[0] == m]
    return 100 * sum(int(r["stall_ticks"]) for r in xs) / max(1, sum(int(r["steps"]) for r in xs))


RUNS = {
    "strong_tm": ["strong/test/fis-dorm-20261206-004755-000330Z"],
    "strong_L2": ["strong/test/terry-dorm-clear-20261206-030118-507579Z",
                  "strong/test/terry-dorm-clear-walkerfill-20261206-035607-397597Z"],
    "strong_reg": ["strong/test/terry-L0-clear-regression-20261206-033320-395305Z"],
    "strong_abl": ["strong/test/ablation-dorm-20261206-023620-254459Z",
                   "strong/test/ablation-dorm-resume-walker-20261206-025438-404007Z",
                   "strong/test/ablation-dorm-resume-25to29-20261206-030156-231195Z"],
    "strong_L4": ["strong/test/terry-L4-strong-20261206-042036-660957Z"],
    "d15": ["strong/test/terry-dorm-delay15-20261206-031350-364111Z"],
    "d30_tm": ["strong/test/fis-netem-delay30-20261206-005457-008403Z"],
    "d30_rep": ["strong/test/terry-netem-delay30-20261206-022655-268073Z"],
    "d30_L1": ["strong/test/terry-dorm-delay30-new-20261206-033736-687474Z"],
    "d45": ["strong/test/terry-dorm-delay45-new-20261206-034607-519687Z"],
    "loss_old_tm": ["strong/test/fis-netem-loss3-20261206-010312-310424Z"],
    "loss_old_rep": ["strong/test/terry-netem-loss3-20261206-023543-180136Z"],
    "loss_L0": ["strong/test/terry-L0-loss3-20261206-032505-672845Z"],
    "loss_L4": ["strong/test/terry-L4-loss3-20261206-044106-435896Z"],
    "weak": ["weak/test/ablation-weak-20261206-040609-426214Z"],
}
numbers = {}
live = {k: load_live(v) for k, v in RUNS.items()}

# ---------------------------------------------------------------- Figure 2: success vs response time
pts = {"live": [], "sim": []}
for k in ("strong_tm", "strong_L2", "strong_reg", "strong_abl", "strong_L4", "d15", "d30_tm", "d30_rep", "d30_L1",
          "d45"):
    eps, reqs = live[k]
    lat = [float(r["latency_ms"]) for r in reqs if r["method"] == "SEQ" and r["latency_ms"]
           and r["outcome"] not in ("busy",)]
    keys = {kk[1:] for kk in eps if kk[0] == "SEQ"} & {kk[1:] for kk in eps if kk[0] == "FIS_sp"}
    pts["live"].append(dict(run=k, latency=q(lat, .5), seq=success(eps, "SEQ", keys)[0],
                            fis=success(eps, "FIS_sp", keys)[0], n=len(keys)))
sim = {c: load_sim(c) for c in ("strong", "live_dorm", "delay15", "delay30", "delay45")}
for c, (eps, reps) in sim.items():
    lat = [float(r["latency_ms"]) for r in reps if r["method"] == "SEQ" and r["latency_ms"]]
    pts["sim"].append(dict(run=c, latency=q(lat, .5), seq=success(eps, "SEQ")[0], fis=success(eps, "FIS_sp")[0],
                           n=success(eps, "SEQ")[1]))
numbers["response_time_points"] = pts

fig, ax = plt.subplots(figsize=(COL_W, 2.35))
for x, lab in ((80, r"$H\Delta t/2$"), (160, r"$H\Delta t$")):
    ax.axvline(x, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(x + 2, 48, lab, color=INK2, fontsize=7, va="center")
for src, mk, fill in (("live", "o", True), ("sim", "s", False)):
    P = sorted(pts[src], key=lambda p: p["latency"])
    for key, col, name in (("seq", ORANGE, "Serial (SEQ)"), ("fis", BLUE, "FIS_sp (ours)")):
        ax.scatter([p["latency"] for p in P], [p[key] for p in P], s=22, marker=mk,
                   facecolors=col if fill else "white", edgecolors=col, linewidths=1.3, zorder=3,
                   label=f"{name}, {src}")
ax.set_xlabel("Median response time of a request (ms)")
ax.set_ylabel("Task success (%)")
ax.set_xlim(35, 175)
ax.set_ylim(-4, 102)
ax.legend(fontsize=6.5, ncol=1, loc="upper right", handletextpad=0.3, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/success_vs_response.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: ablation forest plot
COMPONENTS = [("Pipelining", "OR", "SEQ"), ("Server-held prefix", "FIS_sp", "FIS_compat"),
              ("Server-held prefix", "FIS_sp", "FIS"), ("Compatible adoption", "FIS_compat", "FIS"),
              ("Independent streams", "FIS_sp", "OR_sp")]
CONDS = [("Live, strong (run E)", "live", "strong_L4"), ("Live, strong (run D)", "live", "strong_abl"),
         ("Live, weak spot", "live", "weak"), ("Live, 3% loss (L4)", "live", "loss_L4"),
         ("Sim, strong", "sim", "strong"), ("Sim, ~81 ms", "sim", "delay15"), ("Sim, ~111 ms", "sim", "delay30")]
forest = []
for comp, a, b in COMPONENTS:
    for name, src, key in CONDS:
        eps = live[key][0] if src == "live" else sim[key][0]
        r = paired(eps, a, b)
        if r["n"]:
            forest.append(dict(component=comp, a=a, b=b, condition=name, **r))
numbers["forest"] = forest
panels = [("Pipelining\n(OR $-$ SEQ)", "OR", "SEQ"),
          ("Server-held prefix\n(FIS_sp $-$ FIS_compat or FIS)", "FIS_sp", None),
          ("Compatible adoption alone\n(FIS_compat $-$ FIS)", "FIS_compat", "FIS"),
          ("Independent streams\n(FIS_sp $-$ OR_sp)", "FIS_sp", "OR_sp")]
fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.3), sharey=True)
names = [c[0] for c in CONDS]
for ax, (title, a, b) in zip(axes, panels):
    rows = [f for f in forest if f["a"] == a and (f["b"] == b if b else f["b"] in ("FIS_compat", "FIS"))]
    if b is None:   # prefer the clean FIS_compat contrast where available
        best = {}
        for f in rows:
            if f["condition"] not in best or f["b"] == "FIS_compat":
                best[f["condition"]] = f
        rows = list(best.values())
    ax.axvline(0, color=INK2, lw=0.8)
    for f in rows:
        y = names.index(f["condition"])
        col = BLUE if f["condition"].startswith("Live") else AQUA
        ax.plot([f["lo"], f["hi"]], [y, y], color=col, lw=1.6, solid_capstyle="round")
        ax.scatter([f["diff"]], [y], s=20, color=col, zorder=3,
                   marker="o" if f["condition"].startswith("Live") else "s")
        if f["p"] < 0.05:
            ax.text(f["hi"] + 2, y, "*", va="center", fontsize=8, color=INK)
        if b is None and f["b"] == "FIS":
            ax.scatter([f["diff"]], [y], s=20, facecolors="white", edgecolors=col, linewidths=1.2, zorder=4)
    ax.set_title(title, fontsize=7, color=INK)
    ax.set_xlim(-45, 75)
    ax.set_xlabel("Paired difference (pp)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(names)))
axes[0].set_yticklabels(names)
axes[0].invert_yaxis()
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(f"{OUT}/ablation_forest.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4: mechanism (stale prefix, age)
eps_l4 = live["strong_L4"][0]
order = ["SEQ", "OR", "OR_sp", "FIS_compat", "FIS_sp"]
stale = {}
for m in order:
    xs = [r for k, r in eps_l4.items() if k[0] == m]
    sw = sum(int(float(r.get("switches") or 0)) for r in xs)
    stale[m] = 100 * sum(int(float(r.get("stale_prefix") or 0)) for r in xs) / max(1, sw)
ages = {}
for m in ("SEQ", "FIS_sp"):
    h = [0] * 9
    for k, r in live["strong_L2"][0].items():
        if k[0] == m:
            for i, v in enumerate(json.loads(r["age_hist"])):
                h[i] += v
    tot = sum(h[:-1])
    ages[m] = [100 * v / tot for v in h[:-1]]
numbers["stale_prefix_L4_strong"] = stale
numbers["age_hist_L2"] = ages
fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.9), gridspec_kw=dict(width_ratios=[1.1, 1]))
a1.bar(range(len(order)), [stale[m] for m in order], color=BLUE, width=0.6)
for i, m in enumerate(order):
    a1.text(i, stale[m] + 2, f"{stale[m]:.0f}", ha="center", fontsize=6.5, color=INK)
a1.set_xticks(range(len(order)))
a1.set_xticklabels(["SEQ", "OR", "OR_sp", "FIS_compat", "FIS_sp"], fontsize=6, rotation=30, ha="right")
a1.set_ylabel("Stale-prefix switches (%)")
a1.set_ylim(0, 112)
a1.grid(axis="x", visible=False)
a1.set_title("(a) Strong Wi-Fi, run E", fontsize=7)
w = 0.38
xs = range(1, 8)
a2.bar([x - w / 2 for x in xs], [ages["SEQ"][x] for x in xs], width=w, color=ORANGE, label="SEQ")
a2.bar([x + w / 2 for x in xs], [ages["FIS_sp"][x] for x in xs], width=w, color=BLUE, label="FIS_sp")
a2.set_xlabel("Obs. age (ticks)")
a2.set_ylabel("Share of actions (%)")
a2.set_xticks(list(xs))
a2.grid(axis="x", visible=False)
a2.legend(fontsize=6.5, loc="upper right")
a2.set_title("(b) Strong Wi-Fi, run B", fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(f"{OUT}/mechanism.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 5: loss, old rule vs backpressure
loss_rows = []
for key, label in (("loss_old_tm", "Old\nrule A"), ("loss_old_rep", "Old\nrule B"),
                   ("loss_L0", "Back-\npress. L0"), ("loss_L4", "Back-\npress. L4")):
    eps, reqs = live[key]
    fis_reqs = [r for r in reqs if r["method"] == "FIS_sp"]
    cancel = 100 * sum(r["outcome"].startswith("cancelled:upload") for r in fis_reqs) / max(1, len(fis_reqs))
    pr = paired(eps, "FIS_sp", "SEQ")
    loss_rows.append(dict(run=key, label=label, seq=success(eps, "SEQ")[0], fis=success(eps, "FIS_sp")[0],
                          stall_seq=stall(eps, "SEQ"), stall_fis=stall(eps, "FIS_sp"), cancel=cancel, **pr))
numbers["loss"] = loss_rows
fig, (b1, b2) = plt.subplots(1, 2, figsize=(COL_W, 2.0))
x = range(len(loss_rows))
for ax, ks, ylab in ((b1, ("seq", "fis"), "Task success (%)"), (b2, ("stall_seq", "stall_fis"), "Stall ticks (%)")):
    ax.bar([i - w / 2 for i in x], [r[ks[0]] for r in loss_rows], width=w, color=ORANGE, label="SEQ")
    ax.bar([i + w / 2 for i in x], [r[ks[1]] for r in loss_rows], width=w, color=BLUE, label="FIS_sp")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["A", "B", "L0", "L4"], fontsize=6.5)
    ax.set_ylabel(ylab)
    ax.grid(axis="x", visible=False)
    for (x0, x1), lab in (((-0.4, 1.4), "old rule"), ((1.6, 3.4), "backpressure")):
        ax.annotate("", xy=(x0, -0.2), xytext=(x1, -0.2), xycoords=ax.get_xaxis_transform(),
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
        ax.text((x0 + x1) / 2, -0.3, lab, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6, color=INK)
b1.legend(fontsize=6.5, loc="upper left")
b1.set_ylim(0, 85)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(f"{OUT}/loss.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 1: timeline schematic
fig, ax = plt.subplots(figsize=(7.1, 2.0))
ax.axis("off")
ax.set_xlim(-3.3, 19.6)
ax.set_ylim(-0.6, 3.4)
rows = [("Serial RTC", 2.55), ("Naive pipelining", 1.45), ("FIS_sp (ours)", 0.35)]
for name, y in rows:
    ax.text(-3.2, y + 0.25, name, fontsize=7.5, va="center", color=INK, fontweight="bold")
    ax.plot([0, 16], [y, y], color=GRID, lw=0.8)
for t in range(0, 17, 2):
    ax.text(t, -0.55, str(t), ha="center", fontsize=6, color=INK2)
ax.text(16.3, -0.55, "tick", fontsize=6, color=INK2)


def chunk(x0, y, length, label, color, alpha=1.0, hatch=None):
    ax.add_patch(FancyBboxPatch((x0, y + 0.05), length, 0.4, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=color, edgecolor="white", lw=1.2, alpha=alpha, hatch=hatch))
    ax.text(x0 + 0.15, y + 0.25, label, fontsize=6, va="center", color="white" if alpha > 0.7 else INK)


def request(x_send, x_back, y, color, text=None):
    ax.annotate("", xy=(x_back, y + 0.62), xytext=(x_send, y + 0.62),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x_send + x_back) / 2, y + 0.75, text, fontsize=5.5, ha="center", color=INK2)


# serial: response time 5 ticks > H/2 = 4: buffer of 8 runs out every cycle
y = rows[0][1]
chunk(0, y, 8, "chunk A (8 actions)", ORANGE)
request(0.2, 5.2, y, INK2, "request 1: response 5 ticks")
chunk(8, y, 2, "stall", "#bdbdbd", alpha=1.0)
chunk(10, y, 6, "chunk B", ORANGE)
request(5.4, 10.0, y, INK2, "request 2 waits for reply 1")
ax.text(16.3, y + 0.25, "response > H/2:\nbuffer runs out\nevery cycle", fontsize=5.8, va="center", color=INK)
# naive pipelining and FIS_sp: a request every tick, several in flight, a reply adopted at every switch
for row, ok in ((1, False), (2, True)):
    y = rows[row][1]
    for i, x0 in enumerate(range(0, 16, 2)):
        chunk(x0, y, 2, f"c{i}", BLUE if i % 2 == 0 else "#5a9be6")
    for j, x0 in enumerate(range(0, 11, 2)):     # staggered lanes: about three requests in flight
        lane = y + 0.56 + 0.13 * (j % 3)
        ax.annotate("", xy=(x0 + 5, lane), xytext=(x0 + 0.1, lane),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
    if not ok:
        for x0 in range(2, 16, 2):               # every switch continues a replaced chunk: a jump
            ax.plot([x0 - 0.18, x0 + 0.18], [y - 0.02, y + 0.52], color=ORANGE, lw=1.6)
            ax.plot([x0 - 0.18, x0 + 0.18], [y + 0.52, y - 0.02], color=ORANGE, lw=1.6)
ax.text(16.3, rows[1][1] + 0.25, "prefix continues a\nchunk replaced in\nflight: jump (x)", fontsize=5.8,
        va="center", color=INK)
ax.text(16.3, rows[2][1] + 0.25, "server guides on its\nnewest chunk, the one\nexecuting: no jump", fontsize=5.8,
        va="center", color=INK)
fig.tight_layout(pad=0.2)
fig.savefig(f"{OUT}/timeline.pdf")
plt.close(fig)

# ---------------------------------------------------------------- main table numbers
main = []
for k in ("strong_tm", "strong_L2", "strong_reg", "strong_abl", "strong_L4", "d15", "d30_tm", "d30_rep", "d30_L1",
          "d45", "loss_L0", "loss_L4", "weak"):
    eps, reqs = live[k]
    pr = paired(eps, "FIS_sp", "SEQ")
    keys = {kk[1:] for kk in eps if kk[0] == "SEQ"} & {kk[1:] for kk in eps if kk[0] == "FIS_sp"}
    lat = [float(r["latency_ms"]) for r in reqs if r["method"] == "SEQ" and r["latency_ms"] and r["outcome"] != "busy"]
    main.append(dict(run=k, seq=success(eps, "SEQ", keys)[0], fis=success(eps, "FIS_sp", keys)[0],
                     stall_seq=stall(eps, "SEQ"), stall_fis=stall(eps, "FIS_sp"), latency=q(lat, .5), **pr))
numbers["main"] = main
ladder = {}
for name, src, key in [("Live strong (L4)", "live", "strong_L4"), ("Live 3% loss (L4)", "live", "loss_L4"),
                       ("Live weak site", "live", "weak"), ("Live strong (abl.)", "live", "strong_abl"),
                       ("Sim strong", "sim", "strong"), ("Sim ~81 ms", "sim", "delay15"),
                       ("Sim ~111 ms", "sim", "delay30")]:
    eps = live[key][0] if src == "live" else sim[key][0]
    ladder[name] = {m: success(eps, m)[0] for m in ("RTC", "SEQ", "OR", "OR_sp", "FIS", "FIS_compat", "FIS_sp")
                    if success(eps, m)[1]}
numbers["ladder"] = ladder
json.dump(numbers, open(f"{OUT}/numbers.json", "w"), indent=1, default=float)
print("ok", sorted(os.listdir(OUT)))
