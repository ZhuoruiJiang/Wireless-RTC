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

# ---------------------------------------------------------------- shared: per-method mechanism metrics
GREY, LIGHTBLUE = "#8a8a8a", "#7fb3ee"
METHOD_COLOR = {"SEQ": ORANGE, "RTC": ORANGE, "OR": GREY, "FIS": GREY, "FIS_compat": GREY,
                "OR_sp": LIGHTBLUE, "FIS_sp": BLUE}
w = 0.38


def mechanism(eps, m, simulated):
    """Inconsistent-switch share, mean executed observation age, success, for one method.

    A switch is inconsistent when the adopted chunk's frozen prefix continues a chunk other than the executing one:
    adopted-newest switches counted as stale_prefix, plus every backup switch (a backup is by definition a reply
    whose prefix did not continue the executing chunk). Live 'switches' already include backup switches; simulated
    ones do not.
    """
    xs = [r for k, r in eps.items() if k[0] == m]
    if not xs:
        return None
    i = lambda r, f: int(float(r.get(f) or 0))  # noqa: E731
    sw, bk, st = (sum(i(r, f) for r in xs) for f in ("switches", "backup_switches", "stale_prefix"))
    total = sw + bk if simulated else sw
    hist = [0] * 9
    for r in xs:
        for j, v in enumerate(json.loads(r["age_hist"])):
            hist[j] += v
    executed = sum(hist[:-1])
    return dict(n=len(xs), inconsistent=100 * (st + bk) / max(1, total), switches_per_ep=total / len(xs),
                backup_share=100 * bk / max(1, total),
                age=sum(j * v for j, v in enumerate(hist[:-1])) / executed,
                success=100 * sum(r["success"] == "True" for r in xs) / len(xs))


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


# ---------------------------------------------------------------- Figure 3: mechanism -> outcome
MECH_ROWS = [("SEQ", "serial"), ("OR", "client prefix"), ("FIS", "client prefix"), ("FIS_compat", "client prefix"),
             ("OR_sp", "server prefix"), ("FIS_sp", "server prefix")]
mech = {"sim": {m: mechanism(sim["strong"][0], m, True) for m, _ in MECH_ROWS},
        "live": {m: mechanism(live["strong_abl"][0], m, False) for m, _ in MECH_ROWS}}
numbers["mechanism"] = mech
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2), sharey=True, gridspec_kw=dict(wspace=0.12))
ys = list(range(len(MECH_ROWS)))
panels = [("inconsistent", "(a) Inconsistent switches (%):\nprefix continues a replaced chunk",
           (-5, 105), "lower is better"),
          ("age", "(b) Freshness: observation age\nof executed actions (ticks)", (1.8, 4.3),
           "lower is better"),
          ("success", "(c) Outcome: task success (%)\n", (40, 100), "higher is better")]
for ax, (key, title, lim, better) in zip(axes, panels):
    for y in (0.5, 3.5):
        ax.axhline(y, color=INK2, lw=0.6)
    for y, (m, _) in zip(ys, MECH_ROWS):
        col = METHOD_COLOR[m]
        s, lv = mech["sim"][m], mech["live"][m]
        ax.scatter([s[key]], [y], s=34, color=col, zorder=3, edgecolors="white", linewidths=0.8)
        if lv:
            ax.scatter([lv[key]], [y], s=30, facecolors="white", edgecolors=col, linewidths=1.3, zorder=4,
                       marker="D")
    ax.set_xlim(*lim)
    ax.set_title(title, fontsize=7, color=INK, loc="left")
    ax.set_xlabel(better, fontsize=6, color=INK2, style="italic", labelpad=1)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys)
axes[0].set_yticklabels([m for m, _ in MECH_ROWS], fontfamily="sans-serif", fontsize=7)
axes[0].invert_yaxis()
for y0, y1, lab in ((-0.5, 0.5, "serial"), (0.5, 3.5, "pipelined,\nclient-held\nprefix"),
                    (3.5, 5.5, "pipelined,\nserver-held\nprefix")):
    axes[2].annotate("", xy=(1.03, y0 + 0.08), xytext=(1.03, y1 - 0.08), xycoords=("axes fraction", "data"),
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    axes[2].text(1.06, (y0 + y1) / 2, lab, transform=axes[2].get_yaxis_transform(), fontsize=6, va="center",
                 color=INK)
handles = [plt.Line2D([], [], ls="", marker="o", ms=5, color=INK2, label="simulated, strong trace (180 episodes)"),
           plt.Line2D([], [], ls="", marker="D", ms=4.5, mfc="white", mec=INK2, mew=1.2,
                      label="live, strong Wi-Fi run D (90 episodes)")]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(left=0.1, right=0.885, top=0.8, bottom=0.27)
fig.savefig(f"{OUT}/mechanism.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4: cumulative ablation ladder
LADDER = [("SEQ", "SEQ"), ("OR", "+ pipelining"), ("OR_sp", "+ server-held prefix"), ("FIS_sp", "+ indep. streams")]
LADDER_CONDS = [("live", "strong_abl", "Strong Wi-Fi, run D"), ("live", "strong_L4", "Strong Wi-Fi, run E"),
                ("live", "weak", "Weak-signal spot"), ("live", "loss_L4", "3% random loss"),
                ("sim", "strong", "Strong trace"), ("sim", "delay15", "+15 ms each way"),
                ("sim", "delay30", "+30 ms each way")]
ladder_fig = []
for src, key, title in LADDER_CONDS:
    eps = live[key][0] if src == "live" else sim[key][0]
    bars = []
    for i, (m, _) in enumerate(LADDER):
        xs = [r for k, r in eps.items() if k[0] == m]
        k_ok = sum(r["success"] == "True" for r in xs)
        lo, hi = wilson(k_ok, len(xs))
        step = paired(eps, m, LADDER[i - 1][0]) if i else None
        bars.append(dict(method=m, success=100 * k_ok / len(xs), lo=lo, hi=hi, n=len(xs), step=step))
    ladder_fig.append(dict(src=src, key=key, title=title, bars=bars))
numbers["ladder_fig"] = ladder_fig
resp = {}
for src, key, _ in LADDER_CONDS:   # median response time of serial requests, as in Fig. 2 and Table II
    rows = live[key][1] if src == "live" else sim[key][1]
    resp[key] = q([float(r["latency_ms"]) for r in rows if r["method"] == "SEQ" and r["latency_ms"]
                   and r.get("outcome") != "busy"], .5)
fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.55), sharey=True)
for ax, cond in zip([a for row in axes for a in row], ladder_fig):
    for i, b in enumerate(cond["bars"]):
        ax.bar(i, b["success"], width=0.68, color=METHOD_COLOR[b["method"]], zorder=2)
        ax.plot([i, i], [b["lo"], b["hi"]], color=INK, lw=0.8, zorder=3)
        if b["success"] < 3:
            ax.text(i, 2, f"{b['success']:.0f}", ha="center", va="bottom", fontsize=6, color=INK)
        if b["step"]:
            s = b["step"]
            star = "*" if s["p"] < 0.05 else ""
            ax.text(i - 0.5, 104, f"{s['diff']:+.0f}{star}", ha="center", va="bottom", fontsize=6.3,
                    color=INK, fontweight="bold" if star else "normal")
    ax.set_xticks(range(len(LADDER)))
    ax.set_xticklabels([m for m, _ in LADDER], fontsize=5.8, fontfamily="sans-serif", rotation=0)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", visible=False)
    sub = f"response {resp[cond['key']]:.0f} ms, $\\rho$ = {resp[cond['key']] / 160:.2f}"
    ax.set_title(f"{cond['title']}\n{sub}", fontsize=6.8, color=INK)
for row, lab in ((0, "Live, 90 episodes per bar\nTask success (%)"), (1, "Simulated, 180 per bar\nTask success (%)")):
    axes[row][0].set_ylabel(lab, fontsize=7)
leg = axes[1][3]
leg.axis("off")
leg.text(0.0, 1.0, "Each bar adds one component:", fontsize=6.5, va="top", transform=leg.transAxes, color=INK,
         fontweight="bold")
lines = [("SEQ", "serial RTC (baseline)"), ("OR", "+ pipelining (client prefix)"),
         ("OR_sp", "+ server-held prefix"), ("FIS_sp", "+ independent streams (ours)")]
for j, (m, text) in enumerate(lines):
    yy = 0.8 - j * 0.15
    leg.add_patch(plt.Rectangle((0.0, yy - 0.045), 0.08, 0.09, color=METHOD_COLOR[m], transform=leg.transAxes))
    leg.text(0.11, yy, m, fontsize=6.3, fontfamily="sans-serif", va="center", transform=leg.transAxes,
             fontweight="bold")
    leg.text(0.42, yy, text, fontsize=6, va="center", transform=leg.transAxes, color=INK)
leg.text(0.0, 0.16, "Numbers above: paired change from the\nprevious bar (pp); bold *: McNemar p < 0.05.\n"
                    "Whiskers: 95% Wilson interval.", fontsize=6, va="top", transform=leg.transAxes, color=INK2)
fig.tight_layout(pad=0.3, h_pad=0.9, w_pad=0.5)
fig.savefig(f"{OUT}/ablation_ladder.pdf")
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

# ---------------------------------------------------------------- Figure 1: schematic (sequence diagrams)
LIGHTORANGE, STALL = "#f9b08a", "#e6e6e6"
CELL_H, SERVER_Y = 0.34, 1.25        # executed-action strip height; server line above the robot line


def lane_axes(ax, y0, x_max, label_x):
    """Robot and server lines of one sequence diagram; the robot line is the top of the action strip."""
    robot = y0 + CELL_H
    ax.plot([0, x_max], [robot + SERVER_Y - CELL_H, robot + SERVER_Y - CELL_H], color=INK2, lw=0.8)
    ax.text(label_x, robot + SERVER_Y - CELL_H, "server", ha="right", va="center", fontsize=6.5, color=INK)
    ax.text(label_x, y0 + CELL_H / 2, "robot\nexecutes", ha="right", va="center", fontsize=6.5, color=INK,
            linespacing=0.9)
    return robot, robot + SERVER_Y - CELL_H


def request(ax, t, r, robot, server, color, lw=0.8, alpha=1.0, z=2):
    """Upload (thin, grey) from the robot at tick t to the server, reply (coloured, arrow) back at t + r."""
    ax.plot([t, t + r / 2], [robot, server], color=INK2, lw=lw * 0.8, alpha=alpha, zorder=z)
    ax.annotate("", xy=(t + r, robot), xytext=(t + r / 2, server), zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha, shrinkA=0, shrinkB=0,
                                mutation_scale=6))


def cells(ax, y0, spec):
    """spec: list of (tick, fill, label); one cell per tick."""
    for t, fill, lab in spec:
        ax.add_patch(plt.Rectangle((t, y0), 1, CELL_H, facecolor=fill, edgecolor="white", lw=1.0,
                                   hatch="////" if fill == STALL else None))
        if lab:
            ax.text(t + 0.5, y0 + CELL_H / 2, lab, ha="center", va="center", fontsize=5.8,
                    color="white" if fill in (ORANGE, BLUE) else INK, fontfamily="sans-serif")


fig = plt.figure(figsize=(7.1, 2.55))
gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.06)
ax = fig.add_subplot(gs[0])
ax.axis("off")
ax.set_xlim(-2.4, 16.3)
ax.set_ylim(-0.95, 4.35)
R1, T1 = 5, 16
# serial: one request at a time, response 5 ticks > H/2 = 4
y0 = 2.35
robot, server = lane_axes(ax, y0, T1, -0.25)
for t in (0, 5, 10):
    request(ax, t, R1, robot, server, ORANGE, lw=1.1)
spec = [(t, LIGHTORANGE, "A" if t == 0 else "") for t in range(5)]
spec += [(t, ORANGE, "B" if t == 5 else "") for t in range(5, 8)] + [(8, STALL, ""), (9, STALL, "")]
spec += [(t, LIGHTORANGE, "C" if t == 10 else "") for t in range(10, 13)] + [(13, STALL, ""), (14, STALL, "")]
spec += [(15, ORANGE, "D")]
cells(ax, y0, spec)
for t0 in (8, 13):
    ax.text(t0 + 1, y0 - 0.1, "stall", ha="center", va="top", fontsize=5.8, color=INK)
ax.text(-2.4, server + 0.42, "Serial RTC: the next request leaves only when the reply arrives",
        fontsize=7, fontweight="bold", color=INK, va="bottom")
ax.text(-2.4, server + 0.14, r"response $R$ = 5 ticks $>$ $H/2$ = 4: each chunk runs out before the next arrives",
        fontsize=6.3, color=INK, va="bottom")
# pipelined: a request every tick, same response time
y0 = 0
robot, server = lane_axes(ax, y0, T1, -0.25)
for t in range(0, T1 - R1 + 1):
    request(ax, t, R1, robot, server, BLUE, lw=0.8)
spec = [(t, "#cfe2f8", "A" if t == 0 else "") for t in range(5)]
spec += [(t, BLUE if t % 2 else "#5a9be6", "BCDEFGHIJKL"[t - 5]) for t in range(5, T1)]
cells(ax, y0, spec)
ax.text(-2.4, server + 0.42, "Pipelined: a request every tick, same $R$",
        fontsize=7, fontweight="bold", color=INK, va="bottom")
ax.text(-2.4, server + 0.14, "about 5 requests in flight; a fresher chunk arrives every tick, no stall",
        fontsize=6.3, color=INK, va="bottom")
for t in range(0, T1 + 1, 5):
    ax.text(t + 0.5, y0 - 0.12, str(t), ha="center", va="top", fontsize=5.8, color=INK2)
ax.text(T1 + 0.1, y0 - 0.12, "tick", ha="left", va="top", fontsize=5.8, color=INK2)
ax.text(-2.4, -0.62, "(a) Supply: does the robot run out of actions?", fontsize=6.5, color=INK, va="top")

# (b) which chunk does a reply's prefix continue?  pipelined, R = 3 ticks
bx = fig.add_subplot(gs[1])
bx.axis("off")
bx.set_xlim(-1.5, 9.3)
bx.set_ylim(-0.95, 4.35)
R2, y0 = 3, 1.45
robot, server = lane_axes(bx, y0, 9, -0.2)
for t in range(0, 6):
    hot = t == 4
    request(bx, t, R2, robot, server, BLUE if hot else "#b8d3f3", lw=1.5 if hot else 0.7, z=4 if hot else 2)
spec = [(t, "#cfe2f8", "A" if t == 0 else "") for t in range(3)]
spec += [(t, "#e3eefb", f"c{t - 3}") for t in range(3, 9)]
cells(bx, y0, spec)
for t, col, ls in ((4, ORANGE, "--"), (6, BLUE, "-")):          # c1 (executing at send) and c3 (at arrival)
    bx.add_patch(plt.Rectangle((t + 0.04, y0 + 0.03), 0.92, CELL_H - 0.06, fill=False, edgecolor=col, lw=1.4,
                               ls=ls, zorder=5))
for t in range(0, 9, 2):
    bx.text(t + 0.5, y0 - 0.1, str(t), ha="center", va="top", fontsize=5.8, color=INK2)
bx.text(-1.5, server + 1.12, "Pipelined, $R$ = 3 ticks: reply c4 (sent at tick 4,", fontsize=7, fontweight="bold",
        color=INK, va="bottom")
bx.text(-1.5, server + 0.84, "arrives at tick 7) must continue the chunk that is",
        fontsize=7, fontweight="bold", color=INK, va="bottom")
bx.text(-1.5, server + 0.56, "running when it arrives", fontsize=7, fontweight="bold", color=INK, va="bottom")
bx.text(5.5, server + 0.1, "server's newest output: c3", fontsize=6, color=INK, ha="center", va="bottom")
bx.text(-1.5, y0 - 0.5, "When c4 is sent the robot runs c1; when it arrives, c3.", fontsize=6.3, color=INK,
        va="top")
for j, (col, ls, text) in enumerate(((ORANGE, "--", "client-held prefix (OR, FIS): continues c1, not c3"),
                                     (BLUE, "-", "server-held prefix (FIS_sp): continues c3"))):
    yy = y0 - 1.05 - 0.32 * j
    bx.add_patch(plt.Rectangle((-1.5, yy - 0.1), 0.45, 0.2, fill=False, edgecolor=col, lw=1.4, ls=ls))
    bx.text(-0.9, yy, text, fontsize=6.3, color=INK, va="center")
bx.text(-1.5, -0.62, "(b) Consistency: which chunk does a reply continue?", fontsize=6.5, color=INK, va="top")
fig.subplots_adjust(left=0.01, right=0.995, top=0.99, bottom=0.01)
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
