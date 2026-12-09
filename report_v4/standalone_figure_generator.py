"""Standalone script to generate figures_v3.pdf for the Wireless-RTC report.

All numbers are embedded directly from report/figures/numbers.json (recomputed
from runs/final/ by report/make_figures.py).
Run from report_v2/:
    python standalone_figure_generator.py
Output:
    figures_v3.pdf (5 pages, corresponding to Figs. 1--5 in main.tex)
"""

import os
import sys

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
except ImportError as exc:
    sys.stderr.write(f"Error: matplotlib is required ({exc}). Install with: pip install matplotlib\n")
    sys.exit(1)

# Exact values recomputed from runs/final/ into report/figures/numbers.json
DATA = {
    "response_time_points": {
        "live": [
            {"run": "strong_tm", "latency": 43.6929, "seq": 66.6666667, "fis": 84.0, "n": 75},
            {"run": "strong_abl", "latency": 46.8414, "seq": 67.7777778, "fis": 81.1111111, "n": 90},
            {"run": "strong_abl7", "latency": 43.4471, "seq": 67.7777778, "fis": 80.0, "n": 90},
            {"run": "strong_L2", "latency": 45.0071, "seq": 72.6666667, "fis": 90.0, "n": 150},
            {"run": "strong_reg", "latency": 40.0693, "seq": 83.3333333, "fis": 93.3333333, "n": 30},
            {"run": "strong_L4", "latency": 39.6826, "seq": 85.5555556, "fis": 78.8888889, "n": 90},
            {"run": "d15", "latency": 70.3604, "seq": 60.0, "fis": 66.6666667, "n": 75},
            {"run": "d30_tm", "latency": 104.1289, "seq": 0.0, "fis": 24.0, "n": 75},
            {"run": "d30_abl7", "latency": 103.5774, "seq": 0.0, "fis": 25.5555556, "n": 90},
            {"run": "d30_rep", "latency": 105.5546, "seq": 0.0, "fis": 37.3333333, "n": 75},
            {"run": "d30_L1", "latency": 104.6813, "seq": 0.0, "fis": 34.6666667, "n": 75},
            {"run": "d45", "latency": 132.3546, "seq": 2.6666667, "fis": 8.0, "n": 75},
        ],
        "sim": [
            {"run": "strong", "latency": 51.0171, "seq": 72.7777778, "fis": 86.6666667, "n": 180},
            {"run": "live_dorm", "latency": 44.3004, "seq": 71.875, "fis": 86.71875, "n": 128},
            {"run": "delay15", "latency": 81.0250, "seq": 0.0, "fis": 58.3333333, "n": 180},
            {"run": "delay30", "latency": 111.0004, "seq": 0.5555556, "fis": 27.2222222, "n": 180},
            {"run": "delay45", "latency": 140.9798, "seq": 2.7777778, "fis": 2.2222223, "n": 180},
        ],
    },
    "mechanism": {
        "sim": {
            "SEQ": {"inconsistent": 0.0, "age": 3.9096547, "success": 72.7777778},
            "OR": {"inconsistent": 99.0495300, "age": 2.9807455, "success": 60.0},
            "FIS": {"inconsistent": 99.0495300, "age": 2.9807455, "success": 60.0},
            "FIS_compat": {"inconsistent": 98.1562100, "age": 2.9812095, "success": 58.8888889},
            "OR_sp": {"inconsistent": 0.0, "age": 2.9761717, "success": 86.6666667},
            "FIS_sp": {"inconsistent": 0.0, "age": 2.9761717, "success": 86.6666667},
        },
        "live": {
            "SEQ": {"inconsistent": 0.0, "age": 3.9087360, "success": 67.7777778},
            "OR": {"inconsistent": 98.9107243, "age": 2.9791797, "success": 61.1111111},
            "FIS": {"inconsistent": 98.9352360, "age": 2.9853105, "success": 58.8888889},
            "FIS_compat": {"inconsistent": 98.8183503, "age": 2.9870653, "success": 54.4444444},
            "OR_sp": {"inconsistent": 0.0116713, "age": 2.9979526, "success": 82.2222222},
            "FIS_sp": {"inconsistent": 0.0, "age": 2.9811156, "success": 80.0},
        },
    },
    "ablation_3panel": [
        {
            "title": r"(a) Good link (live, 43 ms, $\rho=0.27$)",
            "subtitle": "Server prefix restores continuity",
            "bars": [
                {"method": "SEQ", "success": 67.7777778, "lo": 57.5666441, "hi": 76.5333713, "diff": None, "sig": False},
                {"method": "OR", "success": 61.1111111, "lo": 50.7822685, "hi": 70.5302411, "diff": -6.6666667, "sig": False},
                {"method": "OR_sp", "success": 82.2222222, "lo": 73.0559193, "hi": 88.7503585, "diff": 21.1111111, "sig": True},
                {"method": "FIS_sp", "success": 80.0, "lo": 70.5860729, "hi": 86.9577030, "diff": -2.2222222, "sig": False},
            ],
        },
        {
            "title": r"(b) Past cliff (live, 104 ms, $\rho=0.65$)",
            "subtitle": "Pipelining rescues; prefix nearly doubles gain",
            "bars": [
                {"method": "SEQ", "success": 0.0, "lo": 0.0, "hi": 4.0937068, "diff": None, "sig": False},
                {"method": "OR", "success": 13.3333333, "lo": 7.7946052, "hi": 21.8741131, "diff": 13.3333333, "sig": True},
                {"method": "OR_sp", "success": 23.3333333, "lo": 15.7980784, "hi": 33.0518986, "diff": 10.0, "sig": False},
                {"method": "FIS_sp", "success": 25.5555556, "lo": 17.6746361, "hi": 35.4378428, "diff": 2.2222222, "sig": False},
            ],
        },
        {
            "title": r"(c) 3% loss (live, 50 ms, $\rho=0.32$)",
            "subtitle": "Independent streams remove HoL blocking",
            "bars": [
                {"method": "SEQ", "success": 50.0, "lo": 39.8835445, "hi": 60.1164555, "diff": None, "sig": False},
                {"method": "OR", "success": 25.5555556, "lo": 17.6746361, "hi": 35.4378428, "diff": -24.4444444, "sig": True},
                {"method": "OR_sp", "success": 16.6666667, "lo": 10.3683975, "hi": 25.6940737, "diff": -8.8888889, "sig": False},
                {"method": "FIS_sp", "success": 50.0, "lo": 39.8835445, "hi": 60.1164555, "diff": 33.3333333, "sig": True},
            ],
        },
    ],
    "loss": [
        {"label": "R1", "seq": 44.0, "fis": 22.6666667, "stall_seq": 9.5307739, "stall_fis": 51.0225066},
        {"label": "R2", "seq": 60.0, "fis": 21.3333333, "stall_seq": 4.3914517, "stall_fis": 45.4580299},
        {"label": "R1", "seq": 50.0, "fis": 50.0, "stall_seq": 7.4349442, "stall_fis": 4.5238336},
        {"label": "R2", "seq": 38.6666667, "fis": 70.6666667, "stall_seq": 10.0152711, "stall_fis": 2.9267680},
        {"label": "R3", "seq": 48.8888889, "fis": 58.8888889, "stall_seq": 5.4067219, "stall_fis": 2.6474497},
    ],
}

BLUE = "#1f6feb"
LIGHTBLUE = "#79b8ff"
ORANGE = "#e85d04"
LIGHTORANGE = "#f9b08a"
GREY = "#8c959f"
INK = "#1b1f23"
INK2 = "#57606a"
GRID = "#e6eaef"
STALL = "#e1e4e8"

METHOD_COLOR = {
    "SEQ": ORANGE,
    "RTC": ORANGE,
    "OR": GREY,
    "FIS": GREY,
    "FIS_compat": GREY,
    "OR_sp": LIGHTBLUE,
    "FIS_sp": BLUE,
}

DISPLAY_NAME = {
    "RTC": "Original RTC",
    "SEQ": "Serial-RTT",
    "OR": "Naive Pipeline",
    "OR_sp": "w/o Multi-Stream",
    "FIS": "w/o Server & Match",
    "FIS_compat": "w/o Server Prefix",
    "FIS_sp": "FreshRTC",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "lines.linewidth": 1.8,
})

COL_W = 3.48
FULL_W = 7.16


def build_fig1():
    fig = plt.figure(figsize=(FULL_W, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.14)
    cell_h, server_y = 0.36, 1.25

    def lane_axes(ax, y0, x_max, label_x):
        robot = y0 + cell_h
        server = robot + server_y - cell_h
        ax.plot([0, x_max], [server, server], color=INK2, lw=0.9)
        ax.text(label_x, server, "server", ha="right", va="center", fontsize=6.5, color=INK)
        ax.text(label_x, y0 + cell_h / 2, "robot\nexecutes", ha="right", va="center",
                fontsize=6.5, color=INK, linespacing=0.95)
        return robot, server

    def req_arrow(ax, t, r, robot, server, color, lw=0.85, alpha=1.0, z=2):
        ax.plot([t, t + r / 2], [robot, server], color=INK2, lw=lw * 0.8, alpha=alpha, zorder=z)
        ax.annotate(
            "", xy=(t + r, robot), xytext=(t + r / 2, server), zorder=z,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha,
                            shrinkA=0, shrinkB=0, mutation_scale=6.5),
        )

    def draw_cells(ax, y0, spec):
        for t, fill, lab in spec:
            ax.add_patch(Rectangle(
                (t, y0), 1, cell_h, facecolor=fill, edgecolor="white", lw=0.9,
                hatch="////" if fill == STALL else None,
            ))
            if lab:
                ax.text(
                    t + 0.5, y0 + cell_h / 2, lab, ha="center", va="center", fontsize=5.8,
                    color="white" if fill in (ORANGE, BLUE) else INK,
                    fontfamily="sans-serif",
                    fontweight="bold" if fill in (ORANGE, BLUE) else "normal",
                )

    ax = fig.add_subplot(gs[0])
    ax.axis("off")
    ax.set_xlim(-2.6, 16.6)
    ax.set_ylim(-1.05, 4.65)
    r1, t1 = 5, 16

    y0 = 2.45
    robot, server = lane_axes(ax, y0, t1, -0.3)
    for t in (0, 5, 10):
        req_arrow(ax, t, r1, robot, server, ORANGE, lw=1.15)
    spec = [(t, LIGHTORANGE, "A" if t == 0 else "") for t in range(5)]
    spec += [(t, ORANGE, "B" if t == 5 else "") for t in range(5, 8)] + [(8, STALL, ""), (9, STALL, "")]
    spec += [(t, LIGHTORANGE, "C" if t == 10 else "") for t in range(10, 13)] + [(13, STALL, ""), (14, STALL, "")]
    spec += [(15, ORANGE, "D")]
    draw_cells(ax, y0, spec)
    for t0 in (8, 13):
        ax.text(t0 + 1, y0 - 0.08, "stall", ha="center", va="top", fontsize=5.8, color=ORANGE, fontweight="bold")
    ax.text(-2.5, server + 0.44, "Serial-RTT: sends next request only after reply arrives",
            fontsize=7.0, fontweight="bold", color=INK, va="bottom")
    ax.text(-2.5, server + 0.14, r"Response $R=5$ ticks $> H/2=4$: buffer empties every cycle",
            fontsize=6.3, color=INK2, va="bottom")

    y0 = 0.05
    robot, server = lane_axes(ax, y0, t1, -0.3)
    for t in range(0, t1 - r1 + 1):
        req_arrow(ax, t, r1, robot, server, BLUE, lw=0.8)
    spec = [(t, "#d8e9fc", "A" if t == 0 else "") for t in range(5)]
    spec += [(t, BLUE if t % 2 else "#5c9ce6", "BCDEFGHIJKL"[t - 5]) for t in range(5, t1)]
    draw_cells(ax, y0, spec)
    ax.text(-2.5, server + 0.44, "Pipelined: sends a request every tick (same $R$)",
            fontsize=7.0, fontweight="bold", color=INK, va="bottom")
    ax.text(-2.5, server + 0.14, "Five requests in flight deliver a fresher chunk every tick with zero stalls",
            fontsize=6.3, color=INK2, va="bottom")
    for t in range(0, t1 + 1, 5):
        ax.text(t + 0.5, y0 - 0.12, str(t), ha="center", va="top", fontsize=5.8, color=INK2)
    ax.text(t1 + 0.15, y0 - 0.12, "tick", ha="left", va="top", fontsize=5.8, color=INK2)
    ax.text(-2.5, -0.68, "(a) Action supply across the half-chunk threshold",
            fontsize=6.8, fontweight="bold", color=INK, va="top")

    bx = fig.add_subplot(gs[1])
    bx.axis("off")
    bx.set_xlim(-2.0, 9.5)
    bx.set_ylim(-1.05, 4.65)
    r2, y0 = 3, 1.55
    robot, server = lane_axes(bx, y0, 9, -0.25)
    for t in range(0, 6):
        hot = (t == 4)
        req_arrow(bx, t, r2, robot, server, BLUE if hot else "#bcd6f5", lw=1.6 if hot else 0.7, z=4 if hot else 2)
    spec = [(t, "#d8e9fc", "A" if t == 0 else "") for t in range(3)]
    spec += [(t, "#e8f1fc", f"c{t - 3}") for t in range(3, 9)]
    draw_cells(bx, y0, spec)
    for t, col, ls in ((4, ORANGE, "--"), (6, BLUE, "-")):
        bx.add_patch(Rectangle((t + 0.04, y0 + 0.03), 0.92, cell_h - 0.06,
                               fill=False, edgecolor=col, lw=1.5, ls=ls, zorder=5))
    for t in range(0, 9, 2):
        bx.text(t + 0.5, y0 - 0.1, str(t), ha="center", va="top", fontsize=5.8, color=INK2)
    bx.text(-1.9, server + 0.95, r"Pipelined continuity ($R=3$ ticks)",
            fontsize=7.0, fontweight="bold", color=INK, va="bottom")
    bx.text(-1.9, server + 0.62, "Reply c4 leaves at tick 4 (on c1) and arrives at tick 7 (on c3)",
            fontsize=6.2, color=INK2, va="bottom")
    bx.text(5.5, server + 0.12, "server's newest chunk: c3", fontsize=6.1, color=BLUE,
            fontweight="bold", ha="center", va="bottom")

    for j, (col, ls, text) in enumerate((
        (ORANGE, "--", "Client-held prefix (Naive Pipeline): continues c1 (stale)"),
        (BLUE, "-", "Server-held prefix (FreshRTC): continues c3 (consistent)"),
    )):
        yy = y0 - 0.72 - 0.36 * j
        bx.add_patch(Rectangle((-1.9, yy - 0.1), 0.5, 0.2, fill=False, edgecolor=col, lw=1.5, ls=ls))
        bx.text(-1.25, yy, text, fontsize=6.1, color=INK, va="center")
    bx.text(-1.9, -0.68, "(b) Prefix continuity under pipelining",
            fontsize=6.8, fontweight="bold", color=INK, va="top")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    return fig


def build_fig2():
    pts = DATA["response_time_points"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))

    ax.axvspan(35, 80, color="#f4f8f4", alpha=0.75, zorder=0)
    ax.axvspan(80, 160, color="#eef5ff", alpha=0.85, zorder=0)
    ax.axvspan(160, 175, color="#f3f4f6", alpha=0.9, zorder=0)

    for x, lab in ((80, r"$H\Delta t/2$"), (160, r"$H\Delta t$")):
        ax.axvline(x, color=INK2, lw=0.85, ls=(0, (3, 2)), zorder=1)
        ax.text(x - 2, 95, lab, color=INK2, fontsize=6.5, ha="right", va="top")

    ax.text(55.5, 102.5, r"$\rho < 0.5$ (serial works)", fontsize=6.2, color="#2b6cb0", ha="center", va="bottom")
    ax.text(120, 102.5, r"$0.5 < \rho < 1$ (pipelining survives)", fontsize=6.2, color=BLUE, fontweight="bold", ha="center", va="bottom")

    p_sim = sorted(pts["sim"], key=lambda p: p["latency"])
    ax.plot([p["latency"] for p in p_sim], [p["seq"] for p in p_sim], color=ORANGE, ls="--", lw=1.1, alpha=0.75, zorder=2)
    ax.plot([p["latency"] for p in p_sim], [p["fis"] for p in p_sim], color=BLUE, ls="--", lw=1.1, alpha=0.75, zorder=2)

    for src, mk, fill, sz in (("live", "o", True, 25), ("sim", "s", False, 23)):
        ordered = sorted(pts[src], key=lambda p: p["latency"])
        for key, col, name in (("seq", ORANGE, "Serial-RTT"), ("fis", BLUE, "FreshRTC")):
            ax.scatter(
                [p["latency"] for p in ordered], [p[key] for p in ordered],
                s=sz, marker=mk, facecolors=col if fill else "white",
                edgecolors=col, linewidths=1.25, zorder=3, label=f"{name}, {src}",
            )

    ax.annotate(
        "Half-chunk cliff", xy=(80.5, 24), xytext=(84.5, 10),
        fontsize=6.2, color=ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
    )

    ax.set_xlabel("Median request response time (ms)")
    ax.set_ylabel("Task success (%)")
    ax.set_xlim(35, 172)
    ax.set_ylim(-5, 101)
    ax.legend(fontsize=6.2, ncol=1, loc="upper right", bbox_to_anchor=(0.98, 0.88), handletextpad=0.3)
    fig.tight_layout(pad=0.35)
    return fig


def build_fig3():
    mech_rows = ["SEQ", "OR", "FIS", "FIS_compat", "OR_sp", "FIS_sp"]
    mech = DATA["mechanism"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.35), sharey=True, gridspec_kw=dict(wspace=0.16))
    ys = list(range(len(mech_rows)))
    panels = [
        ("inconsistent", "(a) Inconsistent switches (%)\nprefix on replaced chunk", (-6, 106), "lower is better"),
        ("age", "(b) Observation age (ticks)\nfreshness of executed actions", (2.2, 4.25), "lower is better"),
        ("success", "(c) Task success (%)\nfollows consistency, not age", (48, 95), "higher is better"),
    ]
    for ax, (key, title, lim, better) in zip(axes, panels):
        ax.axhspan(0.5, 3.5, color="#f6f8fa", zorder=0)
        for y in (0.5, 3.5):
            ax.axhline(y, color=INK2, lw=0.6, alpha=0.7)
        for y, m in zip(ys, mech_rows):
            col = METHOD_COLOR[m]
            s, lv = mech["sim"][m], mech["live"][m]
            dy = -0.10 if lv is not None else 0.0
            ax.scatter([s[key]], [y + dy], s=32, color=col, zorder=3, edgecolors="white", linewidths=0.7)
            if lv is not None:
                ax.scatter([lv[key]], [y + 0.11], s=28, facecolors="white", edgecolors=col,
                           linewidths=1.35, zorder=4, marker="D")
        ax.set_xlim(*lim)
        ax.set_title(title, fontsize=7.0, color=INK, loc="left", pad=5)
        ax.set_xlabel(better, fontsize=6.2, color=INK2, style="italic", labelpad=2)
        ax.grid(axis="y", visible=False)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([DISPLAY_NAME[m] for m in mech_rows], fontfamily="sans-serif", fontsize=6.8)
    axes[0].invert_yaxis()

    for y0, y1, lab in (
        (-0.45, 0.45, "serial"),
        (0.55, 3.45, "pipelined,\nclient prefix"),
        (3.55, 5.45, "pipelined,\nserver prefix"),
    ):
        axes[2].annotate(
            "", xy=(1.03, y0), xytext=(1.03, y1), xycoords=("axes fraction", "data"),
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8),
        )
        axes[2].text(1.06, (y0 + y1) / 2, lab, transform=axes[2].get_yaxis_transform(),
                     fontsize=6.2, va="center", color=INK)

    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=5.2, color=INK2, label="Simulated strong trace (180 episodes)"),
        plt.Line2D([], [], ls="", marker="D", ms=4.6, mfc="white", mec=INK2, mew=1.25, label="Live strong Wi-Fi (90 episodes)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.52, -0.01))
    fig.subplots_adjust(left=0.20, right=0.885, top=0.79, bottom=0.26)
    return fig


def build_fig4():
    panels = DATA["ablation_3panel"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.25), sharey=True, gridspec_kw=dict(wspace=0.14))
    labels = ["Serial-\nRTT", "Naive\nPipeline", "w/o Multi-\nStream", "FreshRTC"]

    for ax, p in zip(axes, panels):
        for i, b in enumerate(p["bars"]):
            col = METHOD_COLOR[b["method"]]
            ax.bar(i, b["success"], width=0.62, color=col, zorder=2)
            ax.plot([i, i], [b["lo"], b["hi"]], color=INK, lw=0.9, zorder=3)
            y_val = b["hi"] + 2.5 if b["success"] < 12 else b["hi"] + 2.0
            ax.text(i, y_val, f"{b['success']:.1f}%", ha="center", va="bottom", fontsize=5.8, color=INK)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=6.0, fontfamily="sans-serif")
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{p['title']}\n{p['subtitle']}", fontsize=6.6, color=INK, pad=5)

    axes[0].set_ylabel("Task success (%)")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.82, bottom=0.18)
    return fig


def build_fig5():
    rows = DATA["loss"]
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(COL_W, 2.25))
    x = range(len(rows))
    w = 0.34

    for ax, ks, ylab, ylim in (
        (b1, ("seq", "fis"), "Task success (%)", (0, 86)),
        (b2, ("stall_seq", "stall_fis"), "Stall ticks (%)", (0, 62)),
    ):
        ax.bar([i - w / 2 for i in x], [r[ks[0]] for r in rows], width=w, color=ORANGE, label="Serial-RTT", zorder=2)
        ax.bar([i + w / 2 for i in x], [r[ks[1]] for r in rows], width=w, color=BLUE, label="FreshRTC", zorder=2)
        ax.set_xticks(list(x))
        ax.set_xticklabels([r["label"] for r in rows], fontsize=6.3)
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)
        ax.axvline(1.5, color=INK2, ls=":", lw=0.7)
        for (x0, x1), lab in (((-0.4, 1.4), "Cancel slow\nuploads"), ((1.6, 4.4), "Sender\nbackpressure")):
            ax.text((x0 + x1) / 2, -0.18, lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=5.8, color=INK)

    b1.legend(fontsize=6.2, loc="upper left", handletextpad=0.3)
    for i, r in enumerate(rows):
        val = r["stall_fis"]
        lbl = f"{val:.0f}%" if val >= 10 else f"{val:.1f}%"
        if val >= 10:
            b2.text(i + w / 2, val + 1.5, lbl, ha="center", va="bottom",
                    fontsize=5.2, color=BLUE, fontweight="bold")
        else:
            b2.text(i + 0.02, val + 1.5, lbl, ha="left", va="bottom",
                    fontsize=5.0, color=BLUE, fontweight="bold")

    fig.subplots_adjust(left=0.14, right=0.98, top=0.95, bottom=0.25, wspace=0.38)
    return fig


def main():
    out_path = "figures_v3.pdf"
    with PdfPages(out_path) as pdf:
        for builder in (build_fig1, build_fig2, build_fig3, build_fig4, build_fig5):
            fig = builder()
            pdf.savefig(fig, bbox_inches="tight", pad_inches=0.04)
            plt.close(fig)
    print(f"Successfully generated {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
