"""Compare simulated replays of live sessions with the live sessions themselves.

Usage: python scripts/sim_alignment.py CONFIG_GLOB RUN_DIR_GLOB [TASK ...]
For every config (isr.sim_run, conditions with live_run) and condition, per method:
success, stall %, mean executed observation age, network round trip (reply latency
minus the server's own time) p50 / p90, live vs simulated, on the episodes present in
both. Prints one row per (config, condition, method) and a mismatch score per config.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict


def q(v, p):
    v = sorted(v)
    return v[int(p * (len(v) - 1))] if v else float("nan")


def age(rows):
    h = [0] * 9
    for r in rows:
        for i, v in enumerate(json.loads(r["age_hist"])):
            h[i] += v
    ex = sum(h[:-1])
    return sum(i * v for i, v in enumerate(h[:-1])) / max(1, ex)


def stall(rows):
    return 100 * sum(int(r["stall_ticks"]) for r in rows) / max(1, sum(int(r["steps"]) for r in rows))


def main():
    configs, run_glob = sorted(glob.glob(sys.argv[1])), sys.argv[2]
    tasks = set(sys.argv[3:]) or None
    score = defaultdict(float)
    for cfg_path in configs:
        cfg = json.load(open(cfg_path))
        base = os.path.normpath(os.path.join(os.path.dirname(cfg_path), cfg.get("base_dir", ".")))
        name = os.path.splitext(os.path.basename(cfg_path))[0]
        for cname, c in cfg["conditions"].items():
            live_dir = os.path.join(base, c["live_run"])
            live_eps = list(csv.DictReader(open(os.path.join(live_dir, "episodes.csv"))))
            live_req = list(csv.DictReader(open(os.path.join(live_dir, "requests.csv"))))
            sim_eps, sim_rep = [], []
            for d in glob.glob(run_glob):
                if f"-{cname}-" in d and os.path.basename(d).startswith(name + "-") and os.path.exists(d + "/episodes.csv"):
                    sim_eps += list(csv.DictReader(open(d + "/episodes.csv")))
                    sim_rep += list(csv.DictReader(open(d + "/replies.csv")))
            for m in c["methods"]:
                lm = cfg["methods"][m].get("live_method", m)
                se = [r for r in sim_eps if r["method"] == m and (tasks is None or r["task"] in tasks)]
                keys = {(r["task"], r["episode"]) for r in se}
                le = [r for r in live_eps if r["method"] == lm and (r["task"], r["episode"]) in keys]
                keys &= {(r["task"], r["episode"]) for r in le}
                se = [r for r in se if (r["task"], r["episode"]) in keys]
                if not se:
                    continue
                lnet = [float(r["latency_ms"]) - (int(r["server_reply_ns"]) - int(r["server_recv_ns"])) / 1e6
                        for r in live_req if r["method"] == lm and (r["task"], r["episode"]) in keys
                        and r["latency_ms"] and r["server_reply_ns"] and r["server_recv_ns"]]
                snet = [float(r["latency_ms"]) - float(r["server_wait_ms"] or 0) - float(r["inference_ms"])
                        for r in sim_rep if r["method"] == m and (r["task"], r["episode"]) in keys
                        and r["latency_ms"] and r["inference_ms"] not in ("", None)]
                ls_, ss_ = sum(r["success"] == "True" for r in le), sum(r["success"] == "True" for r in se)
                row = (ls_, ss_, len(le), stall(le), stall(se), age(le), age(se),
                       q(lnet, .5), q(snet, .5), q(lnet, .9), q(snet, .9))
                score[name] += (abs(row[0] - row[1]) / max(1, row[2]) * 100 / 10 + abs(row[3] - row[4]) / 3
                                + abs(row[5] - row[6]) / 0.3 + abs(row[7] - row[8]) / 3 + abs(row[9] - row[10]) / 6)
                print(f"{name:18} {cname:9} {m:14} succ {row[0]:3d}/{row[1]:3d} of {row[2]:3d} | stall {row[3]:5.1f}/{row[4]:5.1f}"
                      f" | age {row[5]:4.2f}/{row[6]:4.2f} | net p50 {row[7]:5.1f}/{row[8]:5.1f} p90 {row[9]:5.1f}/{row[10]:5.1f}")
    print("\nmismatch score (lower is better; 10 pp success, 3 pp stall, 0.3 tick age, 3 / 6 ms latency = 1 each):")
    for k, v in sorted(score.items(), key=lambda kv: kv[1]):
        print(f"  {k:18} {v:6.1f}")


if __name__ == "__main__":
    main()
