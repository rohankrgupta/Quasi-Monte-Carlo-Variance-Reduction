"""Phase 2 audit, continuous states: BPS + ROS on the ROS repository's CartPole benchmarks.

Phase 2 tested BPS + ROS only in tabular domains. Here ROS tracks the BPS target network (core/cartpole_ros.py) on
the two CartPole tasks of Phase 2.5 (discrete actions: CartPole_1000; continuous actions: CartPoleContinuous_3000),
each without and with 3 N force noise. The target is Phase 2.5's: learned beforehand by BPG with the iterate chosen
on pi_e's episodes (given, not counted), the same target coordinated BPS uses.

Methods (n = 64 / 512 / 4096, 1000 seeds; streams and seeds of Phase 2.5, so shared rows reproduce its tables):
  OS-MC; ROS-MC at the rates Phase 2.5 tuned at each n on the same tuning seeds;
  BPS i.i.d. with OIS and PDIS ([1]);
  BPS + ROS with OIS and PDIS, weights from q (B) or from the drawn probabilities (A); rate tuned at each n, per
    estimator, on 300 tuning seeds (Phase 2.5's tuning stream; fewer seeds than its 500, to fit the run time);
  BPS + Array-RQMC with OIS and PDIS (Phase 2.5's coordinated BPS).

Run:    python -m phase2_bps_plus_ros.experiments.audit_cartpole discrete      (about 40 min)
        python -m phase2_bps_plus_ros.experiments.audit_cartpole continuous    (about 40 min)
Output: results/audit_cartpole_discrete.md, results/audit_cartpole_continuous.md
"""
import sys
import time
from pathlib import Path

import numpy as np

from phase1_reproduction.core import stats
from phase2_5_qmc.core import cartpole as cp
from phase2_5_qmc.experiments.array_rqmc import ci_stats
from phase2_5_qmc.experiments.gridworld import mark, md
from phase2_bps_plus_ros.core import cartpole_ros

OUT = Path(__file__).resolve().parents[1] / "results"
NS = (64, 512, 4096)
N_EVAL, N_TUNE = 1000, 300
NOISES = (0.0, 3.0)
TASKS = {   # ros_mc: the rates Phase 2.5 chose at n = 64 / 512 / 4096 (results/continuous/cartpole*.md)
    "discrete": dict(policy="CartPole_1000", title="CartPole, discrete actions", bpg_step=0.05,
                     ros_mc={0.0: (10.0, 30.0, 100.0), 3.0: (10.0, 30.0, 60.0)}, lrs=(1.0, 3.0, 10.0, 30.0, 60.0, 100.0)),
    "continuous": dict(policy="CartPoleContinuous_3000", title="CartPole, continuous actions", bpg_step=0.002,
                       ros_mc={0.0: (0.03, 0.1, 0.6), 3.0: (0.03, 0.1, 0.6)}, lrs=(0.003, 0.01, 0.03, 0.1, 0.3, 0.6)),
}
LABEL = {"OIS_B": "OIS (B)", "OIS_A": "OIS (A)", "PDIS_B": "PDIS (B)", "PDIS_A": "PDIS (A)"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run_domain(task, noise):
    pi_e = cp.load_pi_e(task["policy"])
    truth = cp.iid(pi_e, None, 1_000_000, 30, "truth", noise)
    v = truth["MC"].mean()
    var = truth["G2"].mean() - v * v
    L_e = truth["length"].mean()
    vw = cp.fit_value(pi_e, noise)
    th_q = cp.bpg_target(pi_e, noise, step=task["bpg_step"])
    log(f"{task['policy']}, {noise:g} N: v = {v:.4f}, Var(g) = {var:.1f}")
    mse = lambda x: np.nan_to_num(((x - v) ** 2).mean(0), nan=np.inf, posinf=np.inf)
    M = {}

    def fixed(label, est, length, chosen=None, us=None):
        M[label] = {"est": est, "len": np.asarray(length, float), "chosen": chosen, "us": us}

    t0 = time.perf_counter()
    os_ = [cp.iid(pi_e, None, n, N_EVAL, "eval", noise) for n in NS]
    fixed("OS-MC", np.stack([r["MC"] for r in os_], 1), [r["length"].mean() for r in os_])
    rates = task["ros_mc"][noise]
    ros_mc = {lr: cartpole_ros.run(pi_e, None, lr, NS, N_EVAL, "eval", noise) for lr in set(rates)}
    fixed("ROS-MC", np.stack([ros_mc[lr]["MC"][:, j] for j, lr in enumerate(rates)], 1),
          [ros_mc[lr]["length"][:, j].mean() for j, lr in enumerate(rates)], rates)
    iid = [cp.iid(pi_e, th_q, n, N_EVAL, "eval", noise) for n in NS]
    for k, lab in (("OIS", "OIS (B)"), ("PDIS", "PDIS (B)")):
        fixed(f"BPS i.i.d., {lab}", np.stack([r[k] for r in iid], 1), [r["length"].mean() for r in iid])
    log("  baselines done")
    tu = {lr: cartpole_ros.run(pi_e, th_q, lr, NS, N_TUNE, "tune", noise) for lr in task["lrs"]}
    chosen = {key: [min(task["lrs"], key=lambda lr: mse(tu[lr][key])[j]) for j in range(len(NS))] for key in LABEL}
    log(f"  BPS + ROS tuned: {chosen}")
    t = time.perf_counter()
    needed = sorted({lr for c in chosen.values() for lr in c})
    ev = {lr: cartpole_ros.run(pi_e, th_q, lr, NS, N_EVAL, "eval", noise) for lr in needed}
    us_ros = 1e6 * (time.perf_counter() - t) / (len(needed) * N_EVAL * NS[-1])
    for key, lab in LABEL.items():
        c = chosen[key]
        fixed(f"BPS + ROS, {lab}", np.stack([ev[lr][key][:, j] for j, lr in enumerate(c)], 1),
              [ev[lr]["length"][:, j].mean() for j, lr in enumerate(c)], c, us_ros)
        M[f"BPS + ROS, {lab}"]["tune"] = mse(tu[c[-1]][key])[-1]
    t = time.perf_counter()
    arr = [cp.array(pi_e, th_q, vw, n, N_EVAL, "eval", noise) for n in NS]
    us_arr = 1e6 * (time.perf_counter() - t) / (N_EVAL * sum(NS))
    for k, lab in (("OIS", "OIS (B)"), ("PDIS", "PDIS (B)")):
        fixed(f"BPS + Array-RQMC, {lab}", np.stack([r[k] for r in arr], 1), [r["length"].mean() for r in arr],
              None, us_arr)
    log(f"  done in {time.perf_counter() - t0:.0f} s")
    return {"noise": noise, "v": v, "var": var, "L_e": L_e, "M": M}


def nmse(D, label):
    m = D["M"][label]
    return np.array(NS) * ((m["est"] - D["v"]) ** 2).mean(0) / D["var"]


def best_ros(D, family):
    return min((f"BPS + ROS, {family} (B)", f"BPS + ROS, {family} (A)"), key=lambda l: D["M"][l]["tune"])


def report(task, results):
    J = len(NS) - 1
    text = [f"# Phase 2 audit, continuous states: BPS + ROS on {task['title']}\n",
            "n·MSE/Var(g): on-policy Monte Carlo = 1, lower is better; 1000 seeds. BPS target: Phase 2.5's, given. "
            "(A) = weights from the probabilities actions were drawn with, (B) = from the target's. 'Equal steps' "
            "rescales by the mean episode length. Coverage: 95% t-intervals from groups of 10 runs; width relative to "
            "OS-MC's.\n"]
    contrasts = []
    for D in results:
        width = ci_stats(D["M"]["OS-MC"]["est"][:, J], D["v"], 1.0)[1]
        rows = []
        for label, m in D["M"].items():
            y = nmse(D, label)
            e = m["est"][:, J]
            ok = np.isfinite(e).all()
            bias = (e.mean() - D["v"]) / (e.std(ddof=1) / np.sqrt(len(e))) if ok else np.nan
            cov, w = ci_stats(e, D["v"], width) if ok else (np.nan, np.nan)
            chosen = "–" if m["chosen"] is None else ", ".join(f"{c:g}" for c in m["chosen"])
            rows.append([label, *(f"{x:.3g}" for x in y), f"{y[J] * m['len'][J] / D['L_e']:.3g}", f"{bias:+.1f}",
                         f"{cov:.0%}", f"{w:.2f}", chosen])
        text.append(f"## Force noise {D['noise']:g} N\n\nv = {D['v']:.4f}, Var(g) = {D['var']:.1f}, mean length "
                    f"{D['L_e']:.1f}.\n\n" + md(["method", *(f"n = {n}" for n in NS), "equal steps, n = 4096",
                                                 "bias/SE", "coverage", "width", "lr (per n)"], rows) + "\n")
        for fam in ("OIS", "PDIS"):
            x = best_ros(D, fam)
            for y in ("ROS-MC", f"BPS i.i.d., {fam} (B)", "BPS + Array-RQMC, OIS (B)"):
                cells = []
                for j in range(len(NS)):
                    r, lo, hi = stats.paired_mse_ratio(D["M"][x]["est"][:, j], D["M"][y]["est"][:, j], D["v"])
                    cells.append(f"{r:.3g} {mark(lo, hi)}")
                f = D["M"][x]["len"][J] / D["M"][y]["len"][J]
                r, lo, hi = stats.paired_mse_ratio(D["M"][x]["est"][:, J], D["M"][y]["est"][:, J], D["v"])
                contrasts.append([f"{D['noise']:g} N", f"{x} vs {y}", *cells, f"{r * f:.3g} {mark(lo * f, hi * f)}"])
        cells = []
        for j in range(len(NS)):
            r, lo, hi = stats.paired_mse_ratio(D["M"]["BPS + Array-RQMC, OIS (B)"]["est"][:, j],
                                               D["M"]["ROS-MC"]["est"][:, j], D["v"])
            cells.append(f"{r:.3g} {mark(lo, hi)}")
        contrasts.append([f"{D['noise']:g} N", "BPS + Array-RQMC, OIS (B) vs ROS-MC", *cells, ""])
    text.append("## Paired MSE ratios, per episode (last column: at equal steps, n = 4096)\n\n✓ the first method is "
                "better, ✗ worse, ~ inconclusive (95% CI). BPS + ROS uses A or B, whichever tuned better.\n\n"
                + md(["force noise", "comparison", *(f"n = {n}" for n in NS), "equal steps"], contrasts) + "\n")
    return "\n".join(text)


def main(name="discrete"):
    task = TASKS[name]
    OUT.mkdir(exist_ok=True)
    results = []
    for noise in NOISES:
        results.append(run_domain(task, noise))
        (OUT / f"audit_cartpole_{name}.md").write_text(report(task, results))
    print(report(task, results))


if __name__ == "__main__":
    main(*sys.argv[1:])
