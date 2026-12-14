#!/usr/bin/env python3
"""Tables, figures and LaTeX macros of the revised manuscript R10 (answers to the reviewers of
COMCOM-D-26-04587).

Data: results_v4/ (R9 runs) and results_v5/ (R10 runs: retraining for the power model, further training on
GEANT with a longer horizon, ensemble size). Experiments that were not rerun are read from results_v3/ (R8 runs, same
code path; the decisions of every method except the per-request ILP are identical, which was checked by
rerunning the main benchmark). Every row is keyed by (topology, method, load, seed, reserve); a v4 row
replaces the v3 row with the same key.

Statistics
  * Units of replication: the ten training seeds for single policies (the value of a seed is its mean
    over the offered loads), the (load, seed) test traces for a fixed policy (a seed ensemble, a
    heuristic).
  * Paired comparisons: two-sided Wilcoxon signed-rank test on the non-zero differences, with the exact
    null distribution for n <= 50 and the normal approximation above; Holm correction within each family
    of tests. Every test is written to pvalues.csv with its n, and the script stops if a reported p-value
    is below the smallest value that n pairs can produce (2 / 2**n).
  * Frontier: lower convex envelope (time-sharing benchmark) of the eleven-rule heuristic family
    (Greedy-Energy, Greedy-Latency, Greedy-Mix with nine weights), per (topology, load, seed) trace.

    python scripts/make_tables_r10.py --out ../paper_r10/gen_r10
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from frontier import gaps as pareto_gaps  # noqa: E402  (R8 definition, kept for the response letter)
from frontier_lce import lce, lce_gaps  # noqa: E402

R4, R3 = ROOT / "results_v4", ROOT / "results_v3"
R5 = ROOT / "results_v5"
TOPO = {"fog-12e6f-s1": "IoT fog", "real-nobel_germany": "Nobel-Germany", "real-geant2012": "GÉANT"}
TOPO_KEY = {"fog-12e6f-s1": "Fog", "real-nobel_germany": "Nobel", "real-geant2012": "Geant"}
TOPO_DIR = {"fog-12e6f-s1": "fog", "real-nobel_germany": "real_nobel_germany", "real-geant2012": "real_geant2012"}
RENAME = {"GNN-PPO": "GNN-MAPPO", "MLP-PPO": "MLP-MAPPO", "DQN": "DQN-Lagrangian"}
ALPHA = 0.98
HBAR = 300.0                                    # mean holding time (s)
W_MAIN = ["0.1", "0.3", "1", "3"]
W_ALL = ["0.03", "0.1", "0.2", "0.3", "0.5", "1", "2", "3", "10"]
MIX = [f"Greedy-Mix:{w}" for w in W_MAIN]
MIX_ALL = [f"Greedy-Mix:{w}" for w in W_ALL]
FAMILY = ["Greedy-Energy", "Greedy-Latency"] + MIX_ALL
FAMILY_R8 = ["Greedy-Energy", "Greedy-Latency"] + MIX
HEUR = ["Greedy-Latency", "Greedy-Energy", "Least-Loaded", "Best-Fit"]
LEARNED = ["GNN-MAPPO-E", "GNN-MAPPO", "GNN-MAPPO-P-E", "GNN-MAPPO-P", "GNN-MAPPO-PF-E", "GNN-MAPPO-PF",
           "MLP-MAPPO-E", "MLP-MAPPO",
           "DQN-Lagrangian-E", "DQN-Lagrangian"]
SHORT = {"GNN-MAPPO": "GNN", "MLP-MAPPO": "MLP", "DQN-Lagrangian": "DQN", "GNN-MAPPO-E": "GNNE",
         "MLP-MAPPO-E": "MLPE", "DQN-Lagrangian-E": "DQNE", "GNN-MAPPO-P": "GNNP", "GNN-MAPPO-P-E": "GNNPE",
         "GNN-MAPPO-I": "GNNI", "GNN-MAPPO-I-E": "GNNIE", "GNN-MAPPO-PF": "GNNPF", "GNN-MAPPO-PF-E": "GNNPFE",
         "GNN-MAPPO-C": "GNNC", "GNN-MAPPO-C-E": "GNNCE", "GNN-MAPPO-H": "GNNH", "GNN-MAPPO-H-E": "GNNHE",
         "GNN-MAPPO-RT": "GNNRT", "GNN-MAPPO-RT-E": "GNNRTE"}
ORDER = LEARNED + HEUR + MIX + ["ILP-PerRequest"]
LABEL = {m: m for m in ORDER + MIX_ALL}
LABEL.update({"GNN-MAPPO-E": "GNN-MAPPO, 10-seed ensemble", "MLP-MAPPO-E": "MLP-MAPPO, 10-seed ensemble",
              "GNN-MAPPO": "GNN-MAPPO, single seed", "MLP-MAPPO": "MLP-MAPPO, single seed",
              "GNN-MAPPO-P-E": "GNN-MAPPO-P, 10-seed ensemble", "GNN-MAPPO-P": "GNN-MAPPO-P, single seed",
              "GNN-MAPPO-PF-E": "GNN-MAPPO-PF, 10-seed ensemble", "GNN-MAPPO-PF": "GNN-MAPPO-PF, single seed",
              "GNN-MAPPO-I-E": "GNN-MAPPO-I, 10-seed ensemble", "GNN-MAPPO-I": "GNN-MAPPO-I, single seed",
              "DQN-Lagrangian-E": "DQN-Lagrangian, 10-seed ensemble", "DQN-Lagrangian": "DQN-Lagrangian, single seed",
              "ILP-PerRequest": "Per-request CP-SAT", "Random": "Random (feasible node)", "First-Fit": "First-Fit"})
LABEL.update({f"Greedy-Mix:{w}": f"Greedy-Mix ($w={w}$)" for w in W_ALL})
MACROS: dict = {}
PTESTS: list = []
DIGITS = dict(zip("0123456789.", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", ""]))


def mac(name: str, value):
    """LaTeX macro names may contain letters only: digits are spelled out, other characters dropped."""
    name = "".join(DIGITS.get(c, c) for c in name if c.isalnum() or c == ".")
    MACROS[name] = str(value)


def mkey(m: str) -> str:
    return m.replace("-", "").replace(":", "").replace(".", "").replace("_", "")


# ----------------------------------------------------------------------------- loading
def _load_root(root: Path, pattern: str) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(root / pattern))):
        d = pd.read_csv(f)
        ba = Path(f).parent / "bench_args.json"
        args = json.loads(ba.read_text()) if ba.exists() else {}
        d["reserve"] = args.get("reserve", 0.0)
        d["trace_base"] = args.get("trace_base", 9_000_000)
        d["src"] = str(Path(f).parent.relative_to(ROOT))
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["method"] = df["method"].replace(RENAME)
    return df


def load(pattern: str, pattern_v3: str | None = None, v3: bool = True) -> pd.DataFrame:
    """Rows of results_v4 matching ``pattern``; rows of results_v3 fill keys that v4 does not have yet."""
    key = ["topology", "method", "load", "seed", "reserve"]
    d4 = _load_root(R4, pattern)
    d3 = _load_root(R3, pattern_v3 or pattern) if v3 else pd.DataFrame()
    if d4.empty:
        return d3
    if d3.empty:
        return d4
    k4 = set(map(tuple, d4[key].astype(str).to_numpy()))
    keep = [tuple(r) not in k4 for r in d3[key].astype(str).to_numpy()]
    return pd.concat([d4, d3[keep]], ignore_index=True)


# ----------------------------------------------------------------------------- statistics
def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        v = float(x[0]) if len(x) else np.nan
        return v, v, v
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def wil(d, tag: str = "") -> float:
    """Two-sided Wilcoxon signed-rank test, exact for n <= 50 non-zero differences."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n < 5:
        PTESTS.append(dict(test=tag, n=n, p=np.nan, method="--"))
        return np.nan
    method = "exact" if n <= 50 else "approx"
    p = float(wilcoxon(d, method=method).pvalue)
    PTESTS.append(dict(test=tag, n=n, p=p, method=method))
    return p


def npairs(d) -> int:
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    return int((np.abs(d) > 1e-12).sum())


def holm(ps):
    ps = np.asarray(ps, float)
    adj = np.full_like(ps, np.nan)
    ok = np.flatnonzero(~np.isnan(ps))
    if not len(ok):
        return adj
    order = ok[np.argsort(ps[ok])]
    m, run = len(ok), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def fmt(v, d=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    t = f"{v:,.{d}f}"
    if t.lstrip("-").strip("0.,") == "":
        t = t.lstrip("-")
    return "$-$" + t[1:] if t.startswith("-") else t


def fmtp(p):
    if p is None or np.isnan(p):
        return "--"
    return f"{p:.3f}" if p >= 0.001 else "$<$0.001"


def pm(m, lo, hi, d=1):
    return f"{fmt(m, d)} {{\\scriptsize [{fmt(lo, d)}, {fmt(hi, d)}]}}"


def seed_means(df: pd.DataFrame, metric: str) -> pd.Series:
    return df.groupby("seed")[metric].mean()


def unit_of(m: str):
    """Fixed policies (ensembles, heuristics) are replicated over traces; single seeds over seeds."""
    single = m in ("GNN-MAPPO", "MLP-MAPPO", "DQN-Lagrangian", "GNN-MAPPO-P", "GNN-MAPPO-PF", "GNN-MAPPO-I",
                   "GNN-MAPPO-C", "GNN-MAPPO-H", "GNN-MAPPO-RT") or \
        re.fullmatch(r"PPO-w\d+", m) is not None
    return ["seed"] if single else ["load", "seed"]


def lgaps(df: pd.DataFrame, methods, family=FAMILY) -> pd.DataFrame:
    fam = [f for f in family if f in set(df.method)]
    out = lce_gaps(df, [m for m in methods if m in set(df.method)], fam)
    return out if not out.empty else pd.DataFrame(columns=["topology", "load", "seed", "method", "gap", "region"])


def table(path: Path, body: str):
    """Write a table; shrink it to the column or page width if needed (adjustbox only scales down)."""
    if "adjustbox" not in body:
        body = body.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}")
        body = body.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    path.write_text(body)


# ----------------------------------------------------------------------------- main table
def tab_main(e1: pd.DataFrame, out: Path):
    cols = [("acceptance", 100, 2, "Acc. (\\%)", "Acc"), ("avg_power_w", 1, 0, "Power (W)", "Pow"),
            ("energy_per_accepted_j", 1e-3, 2, "$E/A$ (kJ)", "Epa"), ("latency_p95_ms", 1, 1, "p95 lat. (ms)", "Lat"),
            ("avg_active_nodes", 1, 1, "Active nodes", "Act"), ("decision_ms_mean", 1, 1, "Dec. (ms)", "Dec")]
    ms = ["GNN-MAPPO-E", "GNN-MAPPO", "MLP-MAPPO-E", "MLP-MAPPO", "DQN-Lagrangian-E", "DQN-Lagrangian"] + HEUR + MIX
    lines = []
    for topo in TOPO:
        d = e1[e1.topology == topo]
        if d.empty:
            continue
        lines.append(f"\\midrule\\multicolumn{{7}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        for m in [x for x in ms if x in set(d.method)]:
            cells = []
            for c, sc, dg, _, short in cols:
                sm = seed_means(d[d.method == m], c) * sc
                mu, lo, hi = boot_ci(sm)
                mac(f"res{TOPO_KEY[topo]}{m}{short}", fmt(mu, dg))
                cells.append(f"{fmt(mu, dg)}" + (f"{{\\scriptsize$\\pm${fmt((hi - lo) / 2, dg)}}}"
                                                if c in ("acceptance", "avg_power_w") else ""))
            lines.append(f"{LABEL[m]} & " + " & ".join(cells) + "\\\\")
    head = " & ".join(h for *_, h, _ in cols)
    table(out / "tab_main.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Main benchmark with protection of running services and the "
          "completion shield for every method. Mean over the ten seeds of the per-seed average over the five "
          "offered loads; $\\pm$ is the half-width of the 95\\% bootstrap confidence interval over seeds. Dec.: mean "
          "decision time per request during the benchmark runs, which shared the machine; idle single-core times "
          "are given in Section~\\ref{subsec:runtime}. Greedy-Mix is shown for four of its nine weights; all nine "
          "enter the frontier.}\n\\label{tab:main}\n\\small\n\\begin{tabular}{lrrrrrr}\n\\toprule\nMethod & "
          + head + "\\\\\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ----------------------------------------------------------------------------- frontier
def tab_frontier(e1: pd.DataFrame, out: Path):
    learned = [m for m in LEARNED if m in set(e1.method)]
    gp = lgaps(e1, learned + ["ILP-PerRequest"])
    gp.to_csv(out / "frontier_blocks.csv", index=False)
    # R8 definition (Pareto front of six rules, linear interpolation), for the response letter only
    old = pareto_gaps(e1[e1.method.isin(learned + FAMILY_R8)], learned, family_prefix="Greedy-Mix:")
    old = old[old.method.isin(learned)]
    # lower convex envelope of the six rules of R8: separates the effect of the envelope from that of the
    # five additional weights
    six = lgaps(e1, learned, family=FAMILY_R8)
    for topo in TOPO:
        for m in learned:
            g6 = six[(six.topology == topo) & (six.method == m)]
            if not g6.empty:
                mac(f"resSix{TOPO_KEY[topo]}{SHORT[m]}Gap", fmt(100 * g6.groupby(unit_of(m)).gap.mean().mean(), 1))
    rows = []
    for topo in TOPO:
        for m in learned:
            g = gp[(gp.topology == topo) & (gp.method == m)]
            if g.empty:
                continue
            unit = unit_of(m)
            ps = g.groupby(unit).gap.mean() * 100
            mu, lo, hi = boot_ci(ps)
            tk, mk = TOPO_KEY[topo], SHORT[m]
            rec = dict(topo=topo, m=m, gap=(mu, lo, hi), p_gap=wil(ps.values, f"gap {tk} {m}"), n=npairs(ps.values),
                       better=100 * (g.gap < 0).mean(), inside=100 * (g.region == "inside").mean(),
                       above=100 * (g.region == "above").mean(), below=100 * (g.region == "below").mean())
            go = old[(old.topology == topo) & (old.method == m)]
            if not go.empty:
                mac(f"resOld{tk}{mk}Gap", fmt(100 * go.groupby(unit).gap.mean().mean(), 1))
            for ref, tag in (("Greedy-Latency", "GL"), ("Greedy-Energy", "GE")):
                d = e1[(e1.topology == topo) & (e1.method.isin([m, ref]))]
                a = d.groupby(unit + ["method"]).acceptance.mean().unstack().dropna()
                p = d.groupby(unit + ["method"]).avg_power_w.mean().unstack().dropna()
                if m not in a or ref not in a:
                    continue
                da = 100 * (a[m] - a[ref])
                dp = 100 * (p[m] - p[ref]) / p[ref]
                rec[f"dacc_{tag}"] = boot_ci(da)
                rec[f"dpow_{tag}"] = boot_ci(dp)
                rec[f"p_acc_{tag}"] = wil(da.values, f"acc {tk} {m} vs {ref}")
                rec[f"p_pow_{tag}"] = wil(dp.values, f"pow {tk} {m} vs {ref}")
            rows.append(rec)
    for fam in (["p_gap"], ["p_acc_GL", "p_pow_GL"], ["p_acc_GE", "p_pow_GE"]):
        flat = [r.get(k, np.nan) for r in rows for k in fam]
        adj = holm(flat)
        for i, r in enumerate(rows):
            for j, k in enumerate(fam):
                r[k + "_h"] = adj[i * len(fam) + j]
    lines, last = [], None
    nan3 = (np.nan, np.nan, np.nan)
    for r in rows:
        if r["topo"] != last:
            lines.append(f"\\midrule\\multicolumn{{10}}{{l}}{{\\textit{{{TOPO[r['topo']]}}}}}\\\\")
            last = r["topo"]
        g = r["gap"]
        lines.append(f"{LABEL[r['m']]} & {pm(*g, 1)} & {fmtp(r['p_gap_h'])} & {r['n']} & {r['better']:.0f} & "
                     f"{100 - r['inside']:.0f} & "
                     f"{fmt(r.get('dacc_GL', nan3)[0], 2)} & {fmt(r.get('dpow_GL', nan3)[0], 1)} & "
                     f"{fmt(r.get('dacc_GE', nan3)[0], 2)} & {fmt(r.get('dpow_GE', nan3)[0], 1)}\\\\")
        tk, mk = TOPO_KEY[r["topo"]], SHORT[r["m"]]
        mac(f"res{tk}{mk}Gap", fmt(g[0], 1))
        mac(f"res{tk}{mk}GapAbs", fmt(abs(g[0]), 1))
        mac(f"res{tk}{mk}GapLo", fmt(g[1], 1))
        mac(f"res{tk}{mk}GapHi", fmt(g[2], 1))
        mac(f"res{tk}{mk}GapLoTwo", fmt(g[1], 2))
        mac(f"res{tk}{mk}GapHiTwo", fmt(g[2], 2))
        mac(f"res{tk}{mk}GapP", fmtp(r["p_gap_h"]))
        mac(f"res{tk}{mk}GapBetter", f"{r['better']:.0f}")
        mac(f"res{tk}{mk}GapN", str(r["n"]))
        mac(f"res{tk}{mk}Inside", f"{r['inside']:.0f}")
        mac(f"res{tk}{mk}Above", f"{r['above']:.0f}")
        mac(f"res{tk}{mk}Below", f"{r['below']:.0f}")
        mac(f"res{tk}{mk}Outside", f"{100 - r['inside']:.0f}")
        for tag in ("GL", "GE"):
            if f"dacc_{tag}" not in r:
                continue
            mac(f"res{tk}{mk}Acc{tag}", fmt(r[f"dacc_{tag}"][0], 2))
            mac(f"res{tk}{mk}AccAbs{tag}", fmt(abs(r[f"dacc_{tag}"][0]), 2))
            mac(f"res{tk}{mk}Acc{tag}Lo", fmt(r[f"dacc_{tag}"][1], 2))
            mac(f"res{tk}{mk}Acc{tag}Hi", fmt(r[f"dacc_{tag}"][2], 2))
            mac(f"res{tk}{mk}Pow{tag}", fmt(r[f"dpow_{tag}"][0], 1))
            mac(f"res{tk}{mk}PowAbs{tag}", fmt(abs(r[f"dpow_{tag}"][0]), 1))
            mac(f"res{tk}{mk}Pow{tag}Lo", fmt(r[f"dpow_{tag}"][1], 1))
            mac(f"res{tk}{mk}Pow{tag}Hi", fmt(r[f"dpow_{tag}"][2], 1))
            mac(f"res{tk}{mk}Acc{tag}P", fmtp(r[f"p_acc_{tag}_h"]))
            mac(f"res{tk}{mk}Pow{tag}P", fmtp(r[f"p_pow_{tag}_h"]))
    table(out / "tab_frontier.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Learned policies against the tuned heuristic frontier and "
          "against the two greedy rules. \\emph{Gap}: power relative to the lower convex envelope of the eleven "
          "rules of the Greedy-Mix family (time-sharing benchmark, per trace) at the same acceptance, mean with "
          "95\\% bootstrap CI over the units of replication: the ten training seeds for single policies and the "
          "50 (load, seed) test traces for ensembles; $n$: number of paired units entering the two-sided "
          "Wilcoxon signed-rank test (exact null distribution), Holm-corrected over the column. \\emph{Better}: "
          "share of traces with a negative gap. \\emph{Out}: share of traces on which the policy's acceptance lies "
          "outside the acceptance range of the family, where the gap is computed against the nearest end point. "
          "$\\Delta$Acc in percentage points and $\\Delta P$ in percent, learned method minus reference.}\n"
          "\\label{tab:frontier}\n\\small\n\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
          " & \\multicolumn{5}{c}{Tuned frontier (lower convex envelope)} & \\multicolumn{2}{c}{vs Greedy-Latency} & "
          "\\multicolumn{2}{c}{vs Greedy-Energy}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
          "Method & Gap (\\%) & $p$ & $n$ & Better & Out & $\\Delta$Acc & $\\Delta P$ & $\\Delta$Acc & $\\Delta P$\\\\\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    # paired comparisons between ensembles on the same test traces (block level), Holm within this family
    fam = []
    for a, b, tag in (("GNN-MAPPO-E", "MLP-MAPPO-E", "GNNEvsMLPE"), ("GNN-MAPPO-E", "DQN-Lagrangian-E", "GNNEvsDQNE"),
                      ("GNN-MAPPO-P-E", "GNN-MAPPO-E", "GNNPEvsGNNE"), ("GNN-MAPPO-PF-E", "GNN-MAPPO-E", "GNNPFEvsGNNE")):
        for topo in TOPO:
            x = gp[(gp.topology == topo) & (gp.method == a)].set_index(["load", "seed"])
            y = gp[(gp.topology == topo) & (gp.method == b)].set_index(["load", "seed"])
            d = (100 * (x.gap - y.gap)).dropna()
            if len(d) >= 5:
                k = f"res{TOPO_KEY[topo]}{tag}"
                mac(k, fmt(d.mean(), 1))
                mac(k + "Abs", fmt(abs(d.mean()), 1))
                mac(k + "Better", f"{100 * (d < 0).mean():.0f}")
                mac(k + "N", str(npairs(d.values)))
                da = (100 * (x.acceptance - y.acceptance)).dropna()
                mac(k + "Acc", fmt(da.mean(), 2))
                fam.append((k + "P", wil(d.values, k)))
    for (k, _), q in zip(fam, holm([v for _, v in fam])):
        mac(k, fmtp(q))
    return gp


def fig_frontier(e1: pd.DataFrame, figdir: Path, load: float = 1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True, exist_ok=True)
    topos = [t for t in TOPO if t in set(e1.topology)]
    fig, axes = plt.subplots(1, len(topos), figsize=(4.2 * len(topos), 3.4))
    axes = np.atleast_1d(axes)
    style = {"GNN-MAPPO-E": ("o", "C3"), "GNN-MAPPO": ("o", "C5"), "GNN-MAPPO-P-E": ("P", "C6"),
             "GNN-MAPPO-PF-E": ("X", "C9"),
             "MLP-MAPPO-E": ("s", "C1"), "DQN-Lagrangian-E": ("D", "C4"), "Greedy-Latency": ("^", "C0"),
             "Greedy-Energy": ("v", "C2"), "Least-Loaded": ("<", "C7"), "Best-Fit": (">", "C8")}
    for ax, topo in zip(axes, topos):
        d = e1[(e1.topology == topo) & (e1.load == load)]
        g = d.groupby("method")[["acceptance", "avg_power_w"]].mean()
        fam = [m for m in FAMILY if m in g.index]
        pts = np.c_[100 * g.loc[fam, "acceptance"].to_numpy(), g.loc[fam, "avg_power_w"].to_numpy()]
        h = lce(pts)
        ax.plot(h[:, 0], h[:, 1], "-", color="0.55", lw=1.3, label="Greedy-Mix family, convex envelope", zorder=1)
        for m in fam:
            ax.plot(100 * g.loc[m, "acceptance"], g.loc[m, "avg_power_w"], ".", color="0.35", zorder=2)
            if m.startswith("Greedy-Mix:"):
                ax.annotate(m.split(":")[1], (100 * g.loc[m, "acceptance"], g.loc[m, "avg_power_w"]),
                            fontsize=6.5, color="0.35", xytext=(3, -8), textcoords="offset points")
        for m, (mk, c) in style.items():
            if m not in g.index:
                continue
            sd = d[d.method == m]
            ax.errorbar(100 * g.loc[m, "acceptance"], g.loc[m, "avg_power_w"],
                        xerr=100 * 1.96 * sd.acceptance.std() / np.sqrt(len(sd)),
                        yerr=1.96 * sd.avg_power_w.std() / np.sqrt(len(sd)), fmt=mk, color=c, ms=6,
                        label=LABEL.get(m, m).replace("$", ""), zorder=3, capsize=2)
        ax.set_title(f"{TOPO[topo]}, $\\rho={load:g}$")
        ax.set_xlabel("Acceptance (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Average power (W)")
    axes[-1].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(figdir / "fig_frontier.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- time-sharing validation
def tab_timeshare(e1: pd.DataFrame, out: Path):
    """Realised randomised mixtures TS[A;B;0.5] against the interpolation the frontier assumes."""
    ts = sorted(m for m in set(e1.method) if m.startswith("TS["))
    if not ts:
        return
    rows = []
    for (topo, load, seed), g in e1.groupby(["topology", "load", "seed"]):
        gi = g.set_index("method")
        fam = [f for f in FAMILY if f in gi.index]
        if len(fam) < 3:
            continue
        h = lce(gi.loc[fam, ["acceptance", "avg_power_w"]].to_numpy(float))
        for m in ts:
            if m not in gi.index:
                continue
            a, b, th = m[3:-1].split(";")
            if a not in gi.index or b not in gi.index:
                continue
            th = float(th)
            ai = (1 - th) * gi.loc[a, "acceptance"] + th * gi.loc[b, "acceptance"]
            pi = (1 - th) * gi.loc[a, "avg_power_w"] + th * gi.loc[b, "avg_power_w"]
            ar, pr = gi.loc[m, "acceptance"], gi.loc[m, "avg_power_w"]
            env = np.interp(ar, h[:, 0], h[:, 1]) if h[0, 0] <= ar <= h[-1, 0] else np.nan
            rows.append(dict(topology=topo, load=load, seed=seed, mix=m, a=a, b=b, dacc=100 * (ar - ai),
                             dpow=100 * (pr - pi) / pi, denv=100 * (pr - env) / env))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "timeshare_blocks.csv", index=False)
    lines = []
    for topo in TOPO:
        d = df[df.topology == topo]
        if d.empty:
            continue
        lines.append(f"\\midrule\\multicolumn{{6}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        for m in ts:
            x = d[d.mix == m]
            if x.empty:
                continue
            a, b, th = m[3:-1].split(";")
            lab = f"{LABEL.get(a, a)} / {LABEL.get(b, b)}"
            lines.append(f"{lab} & {len(x)} & {fmt(x.dacc.mean(), 2)} & {fmt(x.dacc.abs().mean(), 2)} & "
                         f"{fmt(x.dpow.mean(), 2)} & {fmt(x.dpow.abs().mean(), 2)} & {fmt(x.denv.mean(), 2)}\\\\")
        tk = TOPO_KEY[topo]
        mac(f"resTs{tk}AccMAE", fmt(d.dacc.abs().mean(), 2))
        mac(f"resTs{tk}PowMAE", fmt(d.dpow.abs().mean(), 2))
        mac(f"resTs{tk}PowBias", fmt(d.dpow.mean(), 2))
        mac(f"resTs{tk}EnvBias", fmt(d.denv.mean(), 2))
        mac(f"resTs{tk}EnvBelow", f"{100 * (d.denv < 0).mean():.0f}")
    mac("resTsAccMAE", fmt(df.dacc.abs().mean(), 2))
    mac("resTsAccMax", fmt(df.dacc.abs().max(), 2))
    mac("resTsPowMAE", fmt(df.dpow.abs().mean(), 2))
    mac("resTsPowMax", fmt(df.dpow.abs().max(), 2))
    mac("resTsPowBias", fmt(df.dpow.mean(), 2))
    mac("resTsEnvBias", fmt(df.denv.mean(), 2))
    mac("resTsN", str(len(df)))
    table(out / "tab_timeshare.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Validation of the time-sharing interpretation of the frontier. "
          "Each mixture places every request with rule A or rule B with probability $1/2$ in the same stateful "
          "simulation; it is compared with the midpoint of the two rules' operating points measured on the same "
          "trace. $\\Delta$Acc: realised minus interpolated acceptance (pp); $\\Delta P$: realised minus "
          "interpolated power (\\%), mean and mean absolute value over the traces; Env.: realised power relative "
          "to the lower convex envelope at the realised acceptance (\\%).}\n\\label{tab:timeshare}\n\\small\n"
          "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrrr}\n\\toprule\n"
          " & & \\multicolumn{2}{c}{$\\Delta$Acc (pp)} & \\multicolumn{2}{c}{$\\Delta P$ (\\%)} & \\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nRules A / B & Traces & mean & $|\\cdot|$ & mean & $|\\cdot|$ & Env.\\\\\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def aug_frontier(e1all: pd.DataFrame):
    """Robustness of the gap: envelope of the family together with the realised mixtures TS[A;B;0.5]."""
    ts = sorted(m for m in set(e1all.method) if m.startswith("TS["))
    if not ts:
        return
    blocks = e1all[e1all.method.isin(ts)][["topology", "load", "seed"]].drop_duplicates()
    d = e1all.merge(blocks, on=["topology", "load", "seed"])
    for topo in TOPO:
        x = d[d.topology == topo]
        if x.empty:
            continue
        g0 = lgaps(x, ["GNN-MAPPO-E"], FAMILY)
        g1 = lgaps(x, ["GNN-MAPPO-E"], FAMILY + ts)
        if g0.empty or g1.empty:
            continue
        tk = TOPO_KEY[topo]
        mac(f"resAug{tk}GNNEGap", fmt(100 * g1.gap.mean(), 1))
        mac(f"resAug{tk}GNNEGapBase", fmt(100 * g0.gap.mean(), 1))
        mac(f"resAug{tk}N", str(len(g1)))
        mac(f"resAug{tk}Better", f"{100 * (g1.gap < 0).mean():.0f}")


# ----------------------------------------------------------------------------- per-load and target
def tab_loads(e1: pd.DataFrame, out: Path):
    ms = [m for m in ["GNN-MAPPO-E", "GNN-MAPPO-P-E", "GNN-MAPPO", "DQN-Lagrangian-E", "Greedy-Latency",
                      "Greedy-Energy", "Greedy-Mix:0.3", "Greedy-Mix:1"] if m in set(e1.method)]
    loads = sorted(e1.load.unique())
    lines = []
    for topo in TOPO:
        d = e1[e1.topology == topo]
        if d.empty:
            continue
        lines.append(f"\\midrule\\multicolumn{{{1 + 2 * len(loads)}}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        for m in ms:
            if d[d.method == m].empty:
                continue
            g = d[d.method == m].groupby("load")[["acceptance", "avg_power_w"]].mean()
            cells = [f"{100 * g.acceptance.get(l, np.nan):.1f}" for l in loads] + \
                    [f"{g.avg_power_w.get(l, np.nan):,.0f}" for l in loads]
            lines.append(f"{LABEL[m]} & " + " & ".join(cells) + "\\\\")
    hl = " & ".join(f"$\\rho={l:g}$" for l in loads)
    table(out / "tab_loads.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Acceptance (\\%) and average power (W) per offered load "
          "(mean over ten seeds).}\n\\label{tab:loads}\n\\small\n\\begin{tabular}{l" + "r" * (2 * len(loads))
          + "}\n\\toprule\n & \\multicolumn{" + str(len(loads)) + "}{c}{Acceptance (\\%)} & \\multicolumn{"
          + str(len(loads)) + "}{c}{Power (W)}\\\\\n\\cmidrule(lr){2-" + str(1 + len(loads)) + "}\\cmidrule(lr){"
          + str(2 + len(loads)) + "-" + str(1 + 2 * len(loads)) + "}\nMethod & " + hl + " & " + hl + "\\\\\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def _seed_points(df: pd.DataFrame) -> pd.DataFrame:
    """Load-averaged operating point of every (method, reserve, seed): the constraint of Eq. (9) for loads
    drawn uniformly from [0.5, 1.5], approximated by the five equally spaced test loads."""
    return df.groupby(["method", "reserve", "seed"])[["acceptance", "avg_power_w"]].mean().reset_index()


def _power_at(points: np.ndarray, target: float) -> float:
    """Least power at load-averaged acceptance >= target by time-sharing the given points (NaN if out of reach)."""
    if len(points) == 0 or points[:, 0].max() < target - 1e-12:
        return np.nan
    h = lce(points)
    return float(h[0, 1]) if target <= h[0, 0] else float(np.interp(target, h[:, 0], h[:, 1]))


def _gl_share(points_l: np.ndarray, gl: np.ndarray, target: float) -> float:
    """Share of requests that the learned policy must hand to Greedy-Latency to reach the target."""
    a = points_l[:, 0].max()
    if a >= target:
        return 0.0
    return float(np.clip((target - a) / max(1e-9, gl[0] - a), 0, 1))


def tab_target(e1: pd.DataFrame, e1r: pd.DataFrame, out: Path, figdir: Path):
    """Attainment of the training target per load, the attainable target, and power at the attainable target."""
    loads = sorted(e1.load.unique())
    lines, rows = [], []
    for topo in TOPO:
        d = e1[(e1.topology == topo) & (e1.reserve == 0)]
        if d.empty or "GNN-MAPPO-E" not in set(d.method):
            continue
        tk = TOPO_KEY[topo]
        allm = [m for m in set(d.method) if not m.startswith("TS[")]
        e = d[d.method == "GNN-MAPPO-E"].groupby("load").acceptance.mean() * 100
        best = d[d.method.isin(allm)].groupby(["load", "method"]).acceptance.mean().unstack() * 100
        bmax, barg = best.max(axis=1), best.idxmax(axis=1)
        short = (ALPHA * 100 - e).clip(lower=0)
        em = d[d.method == "GNN-MAPPO-E"].groupby("seed").acceptance.mean().mean() * 100
        gm = d[d.method == "Greedy-Latency"].groupby("seed").acceptance.mean().mean() * 100
        bm = best.mean().max()
        met = 100 * (d[d.method == "GNN-MAPPO-E"].acceptance >= ALPHA).mean()
        lines.append(f"\\midrule\\multicolumn{{{len(loads) + 2}}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        lines.append("GNN-MAPPO, ensemble & " + " & ".join(f"{e.get(l, np.nan):.1f}" for l in loads) + f" & {em:.1f}\\\\")
        lines.append("Shortfall from $\\alpha$ (pp) & " + " & ".join(f"{short.get(l, np.nan):.1f}" for l in loads)
                     + f" & {max(0.0, ALPHA * 100 - em):.1f}\\\\")
        lines.append("Highest acceptance of any method & " + " & ".join(f"{bmax.get(l, np.nan):.1f}" for l in loads)
                     + f" & {bm:.1f}\\\\")
        lines.append("Unattainable part of the shortfall (pp) & "
                     + " & ".join(f"{max(0.0, ALPHA * 100 - bmax.get(l, np.nan)):.1f}" for l in loads)
                     + f" & {max(0.0, ALPHA * 100 - bm):.1f}\\\\")
        mac(f"resTgt{tk}EAcc", f"{em:.1f}")
        mac(f"resTgt{tk}GLAcc", f"{gm:.1f}")
        mac(f"resTgt{tk}BestAcc", f"{bm:.1f}")
        mac(f"resTgt{tk}Short", f"{max(0.0, ALPHA * 100 - em):.1f}")
        mac(f"resTgt{tk}ShortUnatt", f"{max(0.0, ALPHA * 100 - bm):.1f}")
        mac(f"resTgt{tk}Met", f"{met:.0f}")
        for l in loads:
            mac(f"resTgt{tk}EAcc{l:g}", f"{e.get(l, np.nan):.1f}")
            mac(f"resTgt{tk}Best{l:g}", f"{bmax.get(l, np.nan):.1f}")
            mac(f"resTgt{tk}BestBy{l:g}", LABEL.get(barg.get(l, ""), barg.get(l, "")))
            mac(f"resTgt{tk}Short{l:g}", f"{short.get(l, np.nan):.1f}")
        # --- power at the attainable target (load-averaged), per seed
        pts = _seed_points(pd.concat([d, e1r[e1r.topology == topo]], ignore_index=True)
                           if not e1r.empty else d)
        heur = [m for m in FAMILY]
        # attainable target: methods as deployed, without the reservation share (an operating parameter that is
        # studied separately on GÉANT and only available to the learned mixture through the ensemble)
        att = []
        for s, g in pts[pts.reserve == 0].groupby("seed"):
            att.append(g[g.method.isin(allm)].groupby("method").acceptance.max().max())
        a_hat = min(ALPHA, float(np.min(att)))
        a_hat = np.floor(a_hat * 1000) / 1000          # rounded down to 0.1 pp
        mac(f"resTgt{tk}Hat", f"{100 * a_hat:.1f}")
        grid = np.round(np.arange(0.85, a_hat + 1e-9, 0.0025), 4)
        curve = []
        for s, g in pts.groupby("seed"):
            H = g[g.method.isin(heur)][["acceptance", "avg_power_w"]].to_numpy(float)
            # the learned policy is time-shared with Greedy-Latency or Greedy-Energy; on a seed where Greedy-Latency
            # does not reach the target, with the most accepting rule of that seed instead
            partners = ["Greedy-Latency", "Greedy-Energy"]
            g0 = g[(g.reserve == 0) & g.method.isin(allm) & (g.method != "GNN-MAPPO-E")]
            glacc = g0[g0.method == "Greedy-Latency"].acceptance.max()
            if not (glacc >= a_hat - 1e-12) and not g0.empty:
                partners.append(g0.loc[g0.acceptance.idxmax(), "method"])
            Lp = g[g.method.isin(["GNN-MAPPO-E"] + partners) &
                   ((g.method == "GNN-MAPPO-E") | (g.reserve == 0))][["acceptance", "avg_power_w"]].to_numpy(float)
            E0 = g[(g.method == "GNN-MAPPO-E") & (g.reserve == 0)][["acceptance", "avg_power_w"]].to_numpy(float)
            Eall = g[g.method == "GNN-MAPPO-E"][["acceptance", "avg_power_w"]].to_numpy(float)
            gl = g[(g.method == "Greedy-Latency") & (g.reserve == 0)][["acceptance", "avg_power_w"]].to_numpy(float)
            if len(H) < 2 or len(E0) == 0 or len(gl) == 0:
                continue
            for t in grid:
                curve.append(dict(seed=s, target=t, heur=_power_at(H, t), learned=_power_at(Lp, t)))
            ph, pl = _power_at(H, a_hat), _power_at(Lp, a_hat)
            rows.append(dict(topo=topo, seed=s, ph=ph, pl=pl, pgl=float(gl[0, 1]), agl=float(gl[0, 0]),
                             theta=_gl_share(Eall, gl[0], a_hat), theta0=_gl_share(E0, gl[0], a_hat),
                             nR=int(g[g.method == "GNN-MAPPO-E"].reserve.nunique())))
        c = pd.DataFrame(curve)
        if not c.empty:
            c["topology"] = topo
            c.to_csv(out / f"target_curve_{tk}.csv", index=False)
    if not rows:
        return
    R = pd.DataFrame(rows)
    R.to_csv(out / "target_seeds.csv", index=False)
    tl, ps, keys = [], [], []
    for topo in TOPO:
        x = R[R.topo == topo].dropna(subset=["ph", "pl"])
        if x.empty:
            continue
        tk = TOPO_KEY[topo]
        dp = 100 * (x.pl - x.ph) / x.ph
        dg = 100 * (x.pl - x.pgl) / x.pgl
        mu, lo, hi = boot_ci(dp)
        ps += [wil(dp.values, f"target {tk} learned vs family"), wil(dg.values, f"target {tk} learned vs GL")]
        keys += [f"resTgt{tk}SaveP", f"resTgt{tk}SaveGLP"]
        tl.append((topo, x, dp, dg, (mu, lo, hi)))
        mac(f"resTgt{tk}PowHeur", fmt(x.ph.mean(), 0))
        mac(f"resTgt{tk}PowLearned", fmt(x.pl.mean(), 0))
        mac(f"resTgt{tk}PowGL", fmt(x.pgl.mean(), 0))
        mac(f"resTgt{tk}Save", fmt(mu, 1))
        mac(f"resTgt{tk}SaveAbs", fmt(abs(mu), 1))
        mac(f"resTgt{tk}SaveLo", fmt(lo, 1))
        mac(f"resTgt{tk}SaveHi", fmt(hi, 1))
        mac(f"resTgt{tk}SaveGL", fmt(dg.mean(), 1))
        mac(f"resTgt{tk}SaveGLAbs", fmt(abs(dg.mean()), 1))
        mac(f"resTgt{tk}Theta", f"{100 * x.theta.mean():.0f}")
        mac(f"resTgt{tk}ThetaZero", f"{100 * x.theta0.mean():.0f}")
        mac(f"resTgt{tk}N", str(npairs(dp.values)))
    for k, q in zip(keys, holm(ps)):
        mac(k, fmtp(q))
    body = []
    for topo, x, dp, dg, ci in tl:
        tk = TOPO_KEY[topo]
        body.append(f"{TOPO[topo]} & {MACROS[f'resTgt{tk}Hat']} & {x.ph.mean():,.0f} & {x.pgl.mean():,.0f} & "
                    f"{x.pl.mean():,.0f} & {100 * x.theta.mean():.0f} & {pm(*ci, 1)} & "
                    f"{MACROS[f'resTgt{tk}SaveP']} & {fmt(dg.mean(), 1)} & {MACROS[f'resTgt{tk}SaveGLP']}\\\\")
    nl = len(loads)
    table(out / "tab_target.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Acceptance target. Top: acceptance (\\%) of the deployed "
          "ensemble per offered load and averaged over the loads (the quantity constrained in training), its "
          "shortfall from $\\alpha=98\\%$, the highest acceptance reached by any method of the benchmark under the "
          "same feasibility rules, and the part of the shortfall that no method attains (mean over ten seeds). "
          "Bottom: power (W) needed to meet the attainable target $\\hat\\alpha$, the highest load-averaged "
          "acceptance that some method reaches on every seed (rounded down to 0.1~pp, at most $\\alpha$). "
          "\\emph{Family}: lower convex envelope of the eleven Greedy-Mix rules; \\emph{Learned}: the ensemble "
          "time-shared with Greedy-Latency and Greedy-Energy (and, on GÉANT, with its reservation variants); "
          "$\\theta$: share of requests that the ensemble must hand to Greedy-Latency. $\\Delta$: learned minus "
          "family (95\\% CI over seeds) and learned minus Greedy-Latency, in \\%, with Holm-corrected exact "
          "Wilcoxon $p$ over the ten seeds.}\n\\label{tab:target}\n\\small\n"
          "\\begin{tabular}{l" + "r" * (nl + 1) + "}\n\\toprule\n & " + " & ".join(f"$\\rho={l:g}$" for l in loads)
          + " & Mean\\\\\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{2mm}\n"
          "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{Power at $\\hat\\alpha$ (W)} & & "
          "\\multicolumn{2}{c}{$\\Delta$ vs family} & \\multicolumn{2}{c}{$\\Delta$ vs Greedy-Latency}\\\\\n"
          "\\cmidrule(lr){3-5}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
          "Network & $\\hat\\alpha$ (\\%) & Family & Greedy-Lat. & Learned & $\\theta$ (\\%) & \\% & $p$ & \\% & $p$\\\\\n"
          "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    fig_target(out, figdir)


def fig_target(out: Path, figdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs = [(t, out / f"target_curve_{TOPO_KEY[t]}.csv") for t in TOPO if (out / f"target_curve_{TOPO_KEY[t]}.csv").exists()]
    if not fs:
        return
    fig, axes = plt.subplots(1, len(fs), figsize=(4.0 * len(fs), 2.9))
    axes = np.atleast_1d(axes)
    for ax, (topo, f) in zip(axes, fs):
        c = pd.read_csv(f).dropna()
        g = c.groupby("target")[["heur", "learned"]].mean()
        ax.plot(100 * g.index, g.heur, "-", color="0.45", lw=1.4, label="Tuned family (convex envelope)")
        ax.plot(100 * g.index, g.learned, "-", color="C3", lw=1.6, label="GNN-MAPPO ensemble + greedy rules")
        ax.axvline(100 * ALPHA, color="0.7", ls=":", lw=1)
        ax.set_title(TOPO[topo])
        ax.set_xlabel("Target acceptance $\\hat\\alpha$ (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Power to meet the target (W)")
    axes[0].legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "fig_target.pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- tiers, SLA
def tab_tier(e1: pd.DataFrame, out: Path):
    ms = [m for m in ["GNN-MAPPO-E", "GNN-MAPPO", "MLP-MAPPO-E", "DQN-Lagrangian-E", "Greedy-Latency",
                      "Greedy-Energy", "Greedy-Mix:0.3", "Greedy-Mix:1"] if m in set(e1.method)]
    lines = []
    for topo in TOPO:
        d = e1[(e1.topology == topo) & (e1.load == 1.0)]
        if d.empty:
            continue
        lines.append(f"\\midrule\\multicolumn{{9}}{{l}}{{\\textit{{{TOPO[topo]}}}, $\\rho=1$}}\\\\")
        for m in ms:
            g = d[d.method == m]
            if g.empty:
                continue
            T = g.window_s.mean()
            pe, pf, pc = (g[f"energy_{t}_j"].mean() / T for t in ("edge", "fog", "cloud"))
            pl = g.link_energy_j.mean() / T
            st = (g.static_energy_j / g.window_s).mean() if "static_energy_j" in g else np.nan
            nv = g[["vnf_edge", "vnf_fog", "vnf_cloud"]].mean()
            sh = 100 * nv / nv.sum()
            tk = TOPO_KEY[topo]
            mac(f"res{tk}Tier{m}EdgePow", fmt(pe, 0))
            mac(f"res{tk}Tier{m}FogPow", fmt(pf, 0))
            mac(f"res{tk}Tier{m}CloudPow", fmt(pc, 0))
            mac(f"res{tk}Tier{m}StaticPow", fmt(st, 0))
            mac(f"res{tk}Tier{m}EdgeShare", f"{sh.vnf_edge:.0f}")
            mac(f"res{tk}Tier{m}FogShare", f"{sh.vnf_fog:.0f}")
            mac(f"res{tk}Tier{m}CloudShare", f"{sh.vnf_cloud:.0f}")
            lines.append(f"{LABEL[m]} & {pe:,.0f} & {pf:,.0f} & {pc:,.0f} & {pl:,.0f} & {fmt(st, 0)} & "
                         f"{sh.vnf_edge:.0f} & {sh.vnf_fog:.0f} & {sh.vnf_cloud:.0f}\\\\")
    table(out / "tab_tier.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Where the power goes at $\\rho=1$: average power per tier and "
          "links (W), the idle (static) part of the node power (W), and share of placed VNFs per tier (\\%), mean "
          "over ten seeds.}\n\\label{tab:tier}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrrrrr}\n"
          "\\toprule\n & \\multicolumn{5}{c}{Power (W)} & \\multicolumn{3}{c}{VNFs (\\%)}\\\\\n"
          "\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\nMethod & Edge & Fog & Cloud & Links & Idle & Edge & Fog & Cloud\\\\\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def tab_sla(e0: pd.DataFrame, e1: pd.DataFrame, out: Path):
    ms = [m for m in ["GNN-MAPPO", "MLP-MAPPO", "Greedy-Latency", "Greedy-Energy", "Least-Loaded", "Best-Fit",
                      "Greedy-Mix:0.3", "Greedy-Mix:1"] if m in set(e0.method)]
    lines = []
    for topo in TOPO:
        d0 = e0[e0.topology == topo]
        if d0.empty:
            continue
        keys = d0[["load", "seed"]].drop_duplicates()
        d1 = e1[e1.topology == topo].merge(keys, on=["load", "seed"])
        lines.append(f"\\midrule\\multicolumn{{6}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        for m in ms:
            a = d0[d0.method == m]
            b = d1[d1.method == m]
            acc_n = (a.acceptance * a.requests).sum()
            viol = 100 * a.sla_violated.sum() / max(1.0, acc_n)
            lines.append(f"{LABEL[m]} & {viol:.1f} & {100 * a.acceptance.mean():.1f} & {a.avg_power_w.mean():,.0f}"
                         f" & {100 * b.acceptance.mean():.1f} & {b.avg_power_w.mean():,.0f}\\\\")
            k = mkey(m)
            mac(f"res{TOPO_KEY[topo]}Viol{k}", f"{viol:.1f}")
            mac(f"res{TOPO_KEY[topo]}Sla{k}AccOff", f"{100 * a.acceptance.mean():.1f}")
            mac(f"res{TOPO_KEY[topo]}Sla{k}AccOn", f"{100 * b.acceptance.mean():.1f}")
            mac(f"res{TOPO_KEY[topo]}Sla{k}PowOff", f"{a.avg_power_w.mean():,.0f}")
            mac(f"res{TOPO_KEY[topo]}Sla{k}PowOn", f"{b.avg_power_w.mean():,.0f}")
    table(out / "tab_sla.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Effect of admissions on running services ($\\rho\\in\\{0.75,1,"
          "1.25\\}$, seeds 0--4). \\emph{Viol.}: admitted services that exceed their latency budget (in the latency "
          "model \\eqref{eq:latency}) at least once during their lifetime when protection is off, per 100 admitted "
          "services. Acceptance (\\%) and power (W) without and with protection.}\n"
          "\\label{tab:sla}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrrr}\n\\toprule\n"
          " & & \\multicolumn{2}{c}{No protection} & \\multicolumn{2}{c}{Protection}\\\\\n"
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nMethod & Viol. & Acc. & Power & Acc. & Power\\\\\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ----------------------------------------------------------------------------- seeds and ensembles
def tab_seeds(sel: pd.DataFrame, gp_test: pd.DataFrame, out: Path):
    rl = [m for m in sel.method.unique() if m.startswith("GNN")]
    fam = [f for f in FAMILY if f in set(sel.method)]
    gs = lgaps(sel, rl, fam)
    gs["gap"] *= 100
    lines = []
    for topo in TOPO:
        a = gs[gs.topology == topo]
        if a.empty:
            continue
        per = a[a.method.str.match(r"GNN-s\d")].groupby("method").gap.mean()
        ens = a[a.method.str.startswith("GNN-ens")].groupby("method").gap.mean()
        t = gp_test[(gp_test.topology == topo)]
        ts = t[t.method == "GNN-MAPPO"].groupby("seed").gap.mean() * 100
        te = t[t.method == "GNN-MAPPO-E"].gap.mean() * 100 if "GNN-MAPPO-E" in set(t.method) else np.nan
        best = per.idxmin().split("-s")[1]
        lines.append(f"{TOPO[topo]} & {fmt(per.median(), 1)} & [{fmt(per.min(), 1)}, {fmt(per.max(), 1)}] & "
                     f"{fmt(ens.get('GNN-ens5a', np.nan), 1)} & {fmt(ens.get('GNN-ens5b', np.nan), 1)} & "
                     f"{fmt(ens.get('GNN-ens10', np.nan), 1)} & {fmt(ts.median(), 1)} & "
                     f"[{fmt(ts.min(), 1)}, {fmt(ts.max(), 1)}] & {fmt(te, 1)}\\\\")
        tk = TOPO_KEY[topo]
        mac(f"resSel{tk}SeedMed", fmt(per.median(), 1))
        mac(f"resSel{tk}SeedMin", fmt(per.min(), 1))
        mac(f"resSel{tk}SeedMax", fmt(per.max(), 1))
        mac(f"resSel{tk}BestSeed", best)
        mac(f"resSel{tk}EnsTen", fmt(ens.get("GNN-ens10", np.nan), 1))
        mac(f"resSel{tk}EnsA", fmt(ens.get("GNN-ens5a", np.nan), 1))
        mac(f"resSel{tk}EnsB", fmt(ens.get("GNN-ens5b", np.nan), 1))
        mac(f"resSel{tk}EnsBetter", str(int((per > ens.get("GNN-ens10", np.nan)).sum())))
        sidx = pd.Series(per.values, index=[int(m.split("-s")[1]) for m in per.index]).sort_index()
        common = sidx.index.intersection(ts.index)
        rho = spearmanr(sidx[common], ts[common]).correlation
        mac(f"resSel{tk}Spearman", f"{rho:.2f}")
        mac(f"resTest{tk}BestSelSeed", fmt(ts.get(int(best), np.nan), 1))
        mac(f"resTest{tk}SeedMed", fmt(ts.median(), 1))
        mac(f"resTest{tk}SeedMin", fmt(ts.min(), 1))
        mac(f"resTest{tk}SeedMax", fmt(ts.max(), 1))
    table(out / "tab_seeds.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Frontier gap (\\%) of single training seeds and of seed "
          "ensembles of GNN-MAPPO. \\emph{Selection}: selection traces (two traces, $\\rho\\in\\{0.5,1,1.5\\}$, the "
          "same traces for every policy; envelope of the six rules run there), on which the deployment rule was "
          "chosen. \\emph{Test}: test traces of Table~\\ref{tab:frontier}. Ensembles average the action "
          "distributions of seeds 0--4 (a), 5--9 (b) or all ten seeds.}\n\\label{tab:seeds}\n\\small\n"
          "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & \\multicolumn{5}{c}{Selection traces} & \\multicolumn{3}{c}"
          "{Test traces}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\n & \\multicolumn{2}{c}{Single seeds} & "
          "\\multicolumn{3}{c}{Ensembles} & \\multicolumn{2}{c}{Single seeds} & Ensemble\\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\n"
          "Network & median & range & 5 (a) & 5 (b) & 10 & median & range & 10\\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ----------------------------------------------------------------------------- shield
def tab_interventions(e1: pd.DataFrame, e1p: pd.DataFrame, out: Path):
    """How often the shield refuses a proposal and how often it chooses the node itself (main benchmark)."""
    d = pd.concat([e1, e1p], ignore_index=True)
    need = {"req_shield_refused", "req_shield_repaired", "shield_repairs", "decisions"}
    if not need <= set(d.columns):
        return
    d = d.dropna(subset=list(need))
    ms = ["GNN-MAPPO-E", "GNN-MAPPO", "GNN-MAPPO-P-E", "GNN-MAPPO-P", "GNN-MAPPO-PF-E", "GNN-MAPPO-PF",
          "MLP-MAPPO", "DQN-Lagrangian-E",
          "Greedy-Latency", "Greedy-Energy", "Least-Loaded", "Best-Fit", "Greedy-Mix:1"]
    lines, OWN = [], {}
    for topo in TOPO:
        x = d[d.topology == topo]
        if x.empty:
            continue
        lines.append(f"\\midrule\\multicolumn{{6}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        for m in [m for m in ms if m in set(x.method)]:
            g = x[x.method == m]
            ref = 100 * g.req_shield_refused.sum() / g.requests.sum()
            rep = 100 * g.req_shield_repaired.sum() / g.requests.sum()
            drep = 100 * g.shield_repairs.sum() / g.decisions.sum()
            own = 100 - drep
            acc_ref = 100 * g.acc_shield_refused.sum() / max(1, (g.acceptance * g.requests).sum())
            lines.append(f"{LABEL[m]} & {ref:.1f} & {acc_ref:.1f} & {rep:.2f} & {drep:.2f} & {own:.2f}\\\\")
            k = f"resInt{TOPO_KEY[topo]}{mkey(m)}"
            mac(k + "Ref", f"{ref:.1f}")
            mac(k + "AccRef", f"{acc_ref:.1f}")
            mac(k + "Rep", f"{rep:.2f}")
            mac(k + "RepDec", f"{drep:.2f}")
            mac(k + "Own", f"{own:.1f}")
            OWN.setdefault(m, []).append(own)
    for m, v in OWN.items():
        mac(f"resInt{mkey(m)}OwnMin", f"{np.floor(10 * min(v)) / 10:.1f}")
    table(out / "tab_interventions.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Shield interventions in the main benchmark (five loads, ten "
          "seeds). \\emph{Refused}: requests in which the shield refused at least one proposal of the method "
          "(\\% of requests); \\emph{Acc.\\ ref.}: accepted requests in which a proposal had been refused (\\% of "
          "accepted requests); \\emph{Shield-chosen}: requests in which the shield chose at least one node itself "
          "(\\% of requests) and placement decisions taken by the shield (\\% of decisions); \\emph{Method}: "
          "decisions taken by the method (\\%).}\n\\label{tab:interventions}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"
          "\\begin{tabular}{lrrrrr}\n\\toprule\n & & & \\multicolumn{2}{c}{Shield-chosen} & \\\\\n"
          "\\cmidrule(lr){4-5}\nMethod & Refused & Acc.\\ ref. & req. & dec. & Method\\\\\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def tab_shield(off: pd.DataFrame, on: pd.DataFrame, out: Path):
    """Acceptance, dead ends and power without and with the shield (protection on, IoT fog, three loads)."""
    keys = off[["load", "seed"]].drop_duplicates()
    on = on[on.topology == "fog-12e6f-s1"].merge(keys, on=["load", "seed"])
    ms = ["GNN-MAPPO-E", "GNN-MAPPO", "GNN-MAPPO-P-E", "GNN-MAPPO-P", "MLP-MAPPO", "Greedy-Latency",
          "Greedy-Energy", "Least-Loaded", "Best-Fit", "Greedy-Mix:1", "Random"]
    lines = []
    present = [x for x in ms if x in set(off.method) and x in set(on.method)]
    # frontier gap with the shield on, over the same three loads (family taken from the main benchmark)
    gon = lgaps(on, present)
    for m in present:
        a, b = off[off.method == m], on[on.method == m]
        ka = a.set_index(["load", "seed"]).index.intersection(b.set_index(["load", "seed"]).index)
        a = a.set_index(["load", "seed"]).loc[ka].reset_index()
        b = b.set_index(["load", "seed"]).loc[ka].reset_index()
        dea = 100 * a.rej_dead_end.fillna(0).mean()
        deb = 100 * b.rej_dead_end.fillna(0).mean()
        da = 100 * (b.acceptance.mean() - a.acceptance.mean())
        gm = gon[gon.method == m]
        gv = 100 * gm.groupby(unit_of(m)).gap.mean().mean() if len(gm) else np.nan
        lines.append(f"{LABEL[m]} & {100 * a.acceptance.mean():.1f} & {100 * b.acceptance.mean():.1f} & "
                     f"{fmt(da, 1)} & {dea:.1f} & {deb:.1f} & {a.avg_power_w.mean():,.0f} & "
                     f"{b.avg_power_w.mean():,.0f} & {fmt(gv, 1)}\\\\")
        k = mkey(m)
        mac(f"resShield{k}GapOn", fmt(gv, 1))
        mac(f"resShield{k}DeadOff", f"{dea:.1f}")
        mac(f"resShield{k}DeadOn", f"{deb:.1f}")
        mac(f"resShield{k}Gain", fmt(da, 1))
        mac(f"resShield{k}AccOff", f"{100 * a.acceptance.mean():.1f}")
        mac(f"resShield{k}AccOn", f"{100 * b.acceptance.mean():.1f}")
        mac(f"resShield{k}PowOff", f"{a.avg_power_w.mean():,.0f}")
        mac(f"resShield{k}PowOn", f"{b.avg_power_w.mean():,.0f}")
    table(out / "tab_shield.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Completion shield on the IoT fog network ($\\rho\\in\\{0.75,1,"
          "1.25\\}$, ten seeds, protection on): acceptance (\\%), share of requests rejected after a partial "
          "placement (dead ends, \\%) and average power (W) without and with the shield. The learned policies are "
          "the same checkpoints in both columns; GNN-MAPPO-P is trained with protection and shield "
          "(Section~\\ref{subsec:consistent}); Random picks a node of the sound mask uniformly. Gap: frontier gap "
          "with the shield (\\%, to the lower convex envelope of the family on the same traces).}\n"
          "\\label{tab:shield}\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n"
          "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Acceptance} & \\multicolumn{2}{c}"
          "{Dead ends} & \\multicolumn{2}{c}{Power} & Gap\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
          "Method & off & on & $\\Delta$ & off & on & off & on & on\\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ----------------------------------------------------------------------------- reward surrogate
def tab_surrogate(e1: pd.DataFrame, out: Path):
    """Little's-law check of Proposition 4: dynamic + link power predicted by the marginal reward, and the
    idle power that the reward does not charge."""
    need = {"surrogate_w_sum", "wake_w_sum", "static_energy_j"}
    if not need <= set(e1.columns):
        return
    d = e1.dropna(subset=list(need)).copy()
    if d.empty:
        return
    T = d.window_s
    d["P"] = d.avg_power_w
    d["stat"] = d.static_energy_j / T
    d["dyn"] = d.P - d.stat
    d["pred_dyn"] = HBAR * (d.surrogate_w_sum - d.wake_w_sum) / T
    d["wake"] = HBAR * d.wake_w_sum / T
    d["bias"] = d.P - HBAR * d.surrogate_w_sum / T
    ms = ["GNN-MAPPO-E", "GNN-MAPPO", "Greedy-Latency", "Greedy-Energy", "Best-Fit", "Least-Loaded"]
    lines = []
    allrows = []
    for topo in TOPO:
        x = d[d.topology == topo]
        if x.empty:
            continue
        lines.append(f"\\midrule\\multicolumn{{7}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        for m in [m for m in ms if m in set(x.method)]:
            g = x[x.method == m]
            P, st, dyn, pdyn, wk, bias = (g[c].mean() for c in ("P", "stat", "dyn", "pred_dyn", "wake", "bias"))
            err = 100 * (pdyn - dyn) / dyn
            allrows.append(dict(topo=topo, m=m, err=err, bias=100 * bias / P, stat=100 * st / P,
                                charged=100 * wk / st if st > 0 else np.nan))
            lines.append(f"{LABEL[m]} & {P:,.0f} & {100 * st / P:.1f} & {fmt(err, 1)} & "
                         f"{100 * wk / max(st, 1e-9):.1f} & {100 * bias / P:.1f} & {g.activations.sum() / max(1, (g.acceptance * g.requests).sum()) * 1000:.1f}\\\\")
            k = f"resSur{TOPO_KEY[topo]}{mkey(m)}"
            mac(k + "Static", f"{100 * st / P:.1f}")
            mac(k + "Err", fmt(err, 1))
            mac(k + "Charged", f"{100 * wk / max(st, 1e-9):.1f}")
            mac(k + "Bias", f"{100 * bias / P:.1f}")
            mac(k + "BiasW", fmt(bias, 0))
        xb = x[x.method.isin(ms)].groupby("method").bias.mean()
        xP = x[x.method.isin(ms)].groupby("method").P.mean()
        if len(xP) > 1:
            mac(f"resSur{TOPO_KEY[topo]}PowSpreadW", fmt(xP.max() - xP.min(), 0))
        if len(xb) > 1:
            mac(f"resSur{TOPO_KEY[topo]}BiasSpreadW", fmt(xb.max() - xb.min(), 0))
            mac(f"resSur{TOPO_KEY[topo]}BiasMinW", fmt(xb.min(), 0))
            mac(f"resSur{TOPO_KEY[topo]}BiasMaxW", fmt(xb.max(), 0))
    if not allrows:
        return
    A = pd.DataFrame(allrows)
    mac("resSurErrMax", fmt(A.err.abs().max(), 1))
    mac("resSurStaticMin", fmt(A.stat.min(), 0))
    mac("resSurStaticMax", fmt(A.stat.max(), 0))
    mac("resSurChargedMax", fmt(A.charged.max(), 0))
    table(out / "tab_surrogate.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{The marginal-power reward against the measured power "
          "(Proposition~\\ref{prop:surrogate}; five loads, ten seeds). $\\bar P$: average power (W); \\emph{Idle}: "
          "idle power of the active nodes (\\% of $\\bar P$); \\emph{Err.}: dynamic and link power predicted from "
          "the rewards by Little's law, $\\bar h$ times the rate of their non-idle part, relative to the measured "
          "dynamic and link power (\\%); \\emph{Charged}: idle power charged by the reward at node activations, "
          "\\% of the idle power; \\emph{Bias}: measured power not charged by the reward, $\\bar P-\\bar h\\,\\lambda"
          "\\,\\E[S]$ (\\% of $\\bar P$); \\emph{Act.}: node activations per 1000 accepted requests.}\n"
          "\\label{tab:surrogate}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrrrr}\n\\toprule\n"
          "Method & $\\bar P$ & Idle & Err. & Charged & Bias & Act.\\\\\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def tab_reward(e1: pd.DataFrame, e1i: pd.DataFrame, out: Path):
    """Marginal (Eq. 10) versus event-integrated energy reward on the IoT fog network."""
    if e1i.empty:
        return
    fog = e1[e1.topology == "fog-12e6f-s1"]
    d = pd.concat([fog, e1i], ignore_index=True)
    variants = [("GNN-MAPPO-E", "Marginal (Eq.~\\ref{eq:reward}), ensemble"),
                ("GNN-MAPPO-I-E", "Event-integrated, ensemble"),
                ("GNN-MAPPO", "Marginal, single seeds"), ("GNN-MAPPO-I", "Event-integrated, single seeds")]
    variants = [(v, l) for v, l in variants if v in set(d.method)]
    gp = lgaps(d, [v for v, _ in variants])
    lines = []
    for v, lab in variants:
        x = d[d.method == v]
        unit = unit_of(v)
        g = gp[gp.method == v].groupby(unit).gap.mean() * 100
        mu, lo, hi = boot_ci(g)
        # idle power as in Table surrogate: time-averaged idle power over the average power (ratio of means)
        idle_w = (x.static_energy_j / x.window_s).mean() if "static_energy_j" in x else np.nan
        st = 100 * idle_w / x.avg_power_w.mean()
        acts = 1000 * x.activations.sum() / max(1, (x.acceptance * x.requests).sum()) if "activations" in x else np.nan
        lines.append(f"{lab} & {len(g)} & {100 * x.acceptance.mean():.2f} & {x.avg_power_w.mean():,.0f} & "
                     f"{pm(mu, lo, hi, 1)} & {fmt(st, 1)} & {fmt(acts, 1)}\\\\")
        k = f"resRew{mkey(v)}"
        mac(k + "Acc", f"{100 * x.acceptance.mean():.2f}")
        mac(k + "Pow", f"{x.avg_power_w.mean():,.0f}")
        mac(k + "Gap", fmt(mu, 1))
        mac(k + "GapLo", fmt(lo, 1))
        mac(k + "GapHi", fmt(hi, 1))
        mac(k + "Static", fmt(st, 1))
        if "static_energy_j" in x:
            mac(k + "IdleW", f"{idle_w:,.0f}")
            mac(k + "ActiveW", f"{x.avg_power_w.mean() - idle_w:,.0f}")
        mac(k + "Act", fmt(acts, 1))
    ps, keys = [], []
    for a, b, unit, tag in (("GNN-MAPPO-I-E", "GNN-MAPPO-E", ["load", "seed"], "Ens"),
                            ("GNN-MAPPO-I", "GNN-MAPPO", ["seed"], "Single")):
        if a not in set(d.method) or b not in set(d.method):
            continue
        x = gp[gp.method == a].groupby(unit).gap.mean() * 100
        y = gp[gp.method == b].groupby(unit).gap.mean() * 100
        dd = (x - y).dropna()
        xa = d[d.method == a].groupby(unit).acceptance.mean() * 100
        ya = d[d.method == b].groupby(unit).acceptance.mean() * 100
        xp = d[d.method == a].groupby(unit).avg_power_w.mean()
        yp = d[d.method == b].groupby(unit).avg_power_w.mean()
        da = (xa - ya).dropna()
        dp = (100 * (xp - yp) / yp).dropna()
        mac(f"resRew{tag}dGap", fmt(dd.mean(), 1))
        mac(f"resRew{tag}dAcc", fmt(da.mean(), 2))
        mac(f"resRew{tag}dPow", fmt(dp.mean(), 1))
        mac(f"resRew{tag}N", str(npairs(dd.values)))
        ps += [wil(dd.values, f"reward {tag} gap"), wil(da.values, f"reward {tag} acc"), wil(dp.values, f"reward {tag} pow")]
        keys += [f"resRew{tag}dGapP", f"resRew{tag}dAccP", f"resRew{tag}dPowP"]
    for k, q in zip(keys, holm(ps)):
        mac(k, fmtp(q))
    table(out / "tab_reward.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Marginal-power reward against an event-integrated energy "
          "reward on the IoT fog network (both PPO-Lagrangian with the same seeds, encoder, mask and training "
          "protocol; five loads; protection and shield at test time). $n$: units (traces for the ensembles, "
          "seeds for single seeds); gap: to the lower convex envelope of the tuned family (\\%, 95\\% CI); Idle: "
          "idle power of the nodes (\\% of the average power, as in Table~\\ref{tab:surrogate}); Act.: node activations per 1000 accepted requests.}\n"
          "\\label{tab:reward}\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lrrrrrr}\n\\toprule\n"
          "Energy reward & $n$ & Acc. (\\%) & Power (W) & Gap (\\%) & Idle & Act.\\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ----------------------------------------------------------------------------- consistent training
def tab_consistent(e1: pd.DataFrame, e1p: pd.DataFrame, out: Path):
    if e1p.empty:
        return
    d = pd.concat([e1, e1p], ignore_index=True)
    variants = [("GNN-MAPPO-E", "Submitted protocol, ensemble"), ("GNN-MAPPO-P-E", "Protection + shield, ensemble"),
                ("GNN-MAPPO-PF-E", "Fine-tuned with protection + shield, ensemble"),
                ("GNN-MAPPO", "Submitted protocol, single seeds"), ("GNN-MAPPO-P", "Protection + shield, single seeds"),
                ("GNN-MAPPO-PF", "Fine-tuned with protection + shield, single seeds")]
    gp = lgaps(d, [v for v, _ in variants])
    lines, ps, keys = [], [], []
    for topo in TOPO:
        x = d[d.topology == topo]
        if x.empty or not ({"GNN-MAPPO-P-E", "GNN-MAPPO-P", "GNN-MAPPO-PF-E", "GNN-MAPPO-PF"} & set(x.method)):
            continue
        tk = TOPO_KEY[topo]
        lines.append(f"\\midrule\\multicolumn{{7}}{{l}}{{\\textit{{{TOPO[topo]}}}}}\\\\")
        # power at the attainable target of this network (Section target): every ensemble time-shared with
        # Greedy-Latency and Greedy-Energy, relative to the convex envelope of the family, per seed
        ahat = float(MACROS.get(f"resTgt{tk}Hat", "nan")) / 100
        pts = _seed_points(x[x.reserve == 0])
        tgt = {}
        for v in ("GNN-MAPPO-E", "GNN-MAPPO-P-E", "GNN-MAPPO-PF-E"):
            r = []
            for sd, g in pts.groupby("seed"):
                H = g[g.method.isin(FAMILY)][["acceptance", "avg_power_w"]].to_numpy(float)
                partners = ["Greedy-Latency", "Greedy-Energy"]   # as in tab_target
                gh = g[~g.method.str.startswith("GNN-MAPPO") & ~g.method.str.startswith("TS[")]
                if not (gh[gh.method == "Greedy-Latency"].acceptance.max() >= ahat - 1e-12) and not gh.empty:
                    partners.append(gh.loc[gh.acceptance.idxmax(), "method"])
                L = g[g.method.isin([v] + partners)][["acceptance", "avg_power_w"]].to_numpy(float)
                if v in set(g.method) and len(H) >= 2:
                    r.append((sd, _power_at(H, ahat), _power_at(L, ahat)))
            if r:
                tgt[v] = pd.DataFrame(r, columns=["seed", "ph", "pl"]).set_index("seed")
        for v, t in tgt.items():
            dpt = (100 * (t.pl - t.ph) / t.ph).dropna()
            k = f"resCon{tk}{SHORT[v]}"
            mac(k + "TgtPow", fmt(t.pl.mean(), 0))
            mac(k + "TgtSave", fmt(dpt.mean(), 1))
            ps.append(wil(dpt.values, f"consistent {tk} {v} at target vs family"))
            keys.append(k + "TgtSaveP")
            if v != "GNN-MAPPO-E" and "GNN-MAPPO-E" in tgt:
                dv = (100 * (t.pl - tgt["GNN-MAPPO-E"].pl) / tgt["GNN-MAPPO-E"].pl).dropna()
                mac(k + "TgtVsE", fmt(dv.mean(), 1))
                mac(k + "TgtVsEN", str(npairs(dv.values)))
                mac(k + "TgtVsEPos", str(int((dv > 0).sum())))
                ps.append(wil(dv.values, f"consistent {tk} {v} at target vs submitted"))
                keys.append(k + "TgtVsEP")
        for v, lab in variants:
            g = x[x.method == v]
            if g.empty:
                continue
            unit = unit_of(v)
            gg = gp[(gp.topology == topo) & (gp.method == v)].groupby(unit).gap.mean() * 100
            mu, lo, hi = boot_ci(gg)
            gi = g.dropna(subset=["req_shield_refused"]) if "req_shield_refused" in g else g.iloc[:0]
            ref = 100 * gi.req_shield_refused.sum() / gi.requests.sum() if len(gi) else np.nan
            rep = 100 * gi.req_shield_repaired.sum() / gi.requests.sum() if len(gi) else np.nan
            if v in tgt:
                t = tgt[v]
                tcell = f"{fmt(t.pl.mean(), 0)} ({fmt((100 * (t.pl - t.ph) / t.ph).mean(), 1)})"
            else:
                tcell = "--"
            lines.append(f"{lab} & {100 * g.acceptance.mean():.2f} & {g.avg_power_w.mean():,.0f} & {pm(mu, lo, hi, 1)} "
                         f"& {tcell} & {fmt(ref, 1)} & {fmt(rep, 2)}\\\\")
            k = f"resCon{tk}{SHORT[v]}"
            mac(k + "Acc", f"{100 * g.acceptance.mean():.2f}")
            mac(k + "Pow", f"{g.avg_power_w.mean():,.0f}")
            mac(k + "Gap", fmt(mu, 1))
            mac(k + "Ref", fmt(ref, 1))
            mac(k + "Rep", fmt(rep, 2))
        for a, b, unit, tag in (("GNN-MAPPO-P-E", "GNN-MAPPO-E", ["load", "seed"], "Ens"),
                                ("GNN-MAPPO-P", "GNN-MAPPO", ["seed"], "Single"),
                                ("GNN-MAPPO-PF-E", "GNN-MAPPO-E", ["load", "seed"], "FEns"),
                                ("GNN-MAPPO-PF", "GNN-MAPPO", ["seed"], "FSingle")):
            if a not in set(x.method) or b not in set(x.method):
                continue
            ga = gp[(gp.topology == topo) & (gp.method == a)].groupby(unit).gap.mean() * 100
            gb = gp[(gp.topology == topo) & (gp.method == b)].groupby(unit).gap.mean() * 100
            dd = (ga - gb).dropna()
            da = (x[x.method == a].groupby(unit).acceptance.mean() - x[x.method == b].groupby(unit).acceptance.mean()).dropna() * 100
            pa, pb = x[x.method == a].groupby(unit).avg_power_w.mean(), x[x.method == b].groupby(unit).avg_power_w.mean()
            dp = (100 * (pa - pb) / pb).dropna()
            k = f"resCon{tk}{tag}"
            mac(k + "dGap", fmt(dd.mean(), 1))
            mac(k + "dAcc", fmt(da.mean(), 2))
            mac(k + "dPow", fmt(dp.mean(), 1))
            mac(k + "N", str(npairs(dd.values)))
            ps += [wil(dd.values, f"consistent {tk} {tag} gap"), wil(da.values, f"consistent {tk} {tag} acc"),
                   wil(dp.values, f"consistent {tk} {tag} pow")]
            keys += [k + "dGapP", k + "dAccP", k + "dPowP"]
    # Holm correction within each network (the networks are separate questions)
    for tk in set(TOPO_KEY.values()):
        idx = [i for i, k in enumerate(keys) if k.startswith(f"resCon{tk}")]
        for i, q in zip(idx, holm([ps[i] for i in idx])):
            mac(keys[i], fmtp(q))
    table(out / "tab_consistent.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Training consistent with deployment. \\emph{Submitted protocol}: "
          "episodes of 400 requests from an empty substrate, without protection or shield in training. "
          "\\emph{Protection + shield}: the protection rule and the completion shield active in every training "
          "rollout, one continuing episode (no resets), validation after a two-holding-time warm-up, trained from "
          "scratch; \\emph{Fine-tuned}: every submitted checkpoint trained for a further $1.5\\times10^5$ steps in "
          "this setting, from its own final multiplier. All are "
          "deployed with protection and shield on the same test traces (five loads, ten seeds). Gap: to the lower "
          "convex envelope of the tuned family (\\%, 95\\% CI over traces for ensembles and over seeds for single "
          "seeds); $P(\\hat\\alpha)$: power (W) at the attainable target of Table~\\ref{tab:target} when the "
          "ensemble is time-shared with Greedy-Latency and Greedy-Energy, and in parentheses its difference from "
          "the envelope of the family (\\%, mean over seeds); Ref.: requests with a refused proposal (\\%); "
          "Rep.: requests in which the shield chose a node (\\%). Tests: exact Wilcoxon, Holm-corrected within "
          "each network.}\n\\label{tab:consistent}\n\\small\n"
          "\\setlength{\\tabcolsep}{3.5pt}\n"
          "\\begin{tabular}{lrrrrrr}\n\\toprule\nTraining & Acc. (\\%) & Power (W) & Gap (\\%) & "
          "$P(\\hat\\alpha)$ & Ref. & Rep.\\\\\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ----------------------------------------------------------------------------- learner and objective
def tab_learner(e1: pd.DataFrame, wtd: pd.DataFrame, out: Path):
    fog = e1[e1.topology == "fog-12e6f-s1"]
    allm = pd.concat([fog, wtd], ignore_index=True) if not wtd.empty else fog
    variants = [("GNN-MAPPO-E", "PPO, Lagrangian ($\\alpha=0.98$), ensemble"),
                ("DQN-Lagrangian-E", "DQN, Lagrangian ($\\alpha=0.98$), ensemble")]
    variants += [(f"PPO-w{w}-E", f"PPO, weighted ($r_{{\\mathrm{{acc}}}}=r_{{\\mathrm{{rej}}}}={w}$), ensemble")
                 for w in (2, 7, 20)]
    variants += [("GNN-MAPPO", "PPO, Lagrangian ($\\alpha=0.98$), single seeds"),
                 ("DQN-Lagrangian", "DQN, Lagrangian ($\\alpha=0.98$), single seeds")]
    variants += [(f"PPO-w{w}", f"PPO, weighted ($r_{{\\mathrm{{acc}}}}=r_{{\\mathrm{{rej}}}}={w}$), single seeds")
                 for w in (2, 7, 20)]
    variants = [(v, l) for v, l in variants if v in set(allm.method)]
    gp = lgaps(allm, [v for v, _ in variants])
    loads = sorted(allm.load.unique())
    lines, ps, keys = [], [], []
    for v, lab in variants:
        d = allm[allm.method == v]
        unit = unit_of(v)
        acc_l = d.groupby("load").acceptance.mean() * 100
        g = gp[gp.method == v].groupby(unit).gap.mean() * 100
        mu, lo, hi = boot_ci(g)
        if v.endswith("-E"):
            nseed = {"GNN-MAPPO-E": len(glob.glob(str(ROOT / "runs" / "fog" / "GNN-PPO_s*"))),
                     "DQN-Lagrangian-E": len(glob.glob(str(ROOT / "runs_v3" / "fog" / "DQN_s*" / "last.pt")))}.get(v)
            if nseed is None:
                w = re.findall(r"w(\d+)", v)[0]
                nseed = len(glob.glob(str(ROOT / "runs_v3" / "fog" / f"PPO-w{w}_s*" / "last.pt")))
        else:
            nseed = d.seed.nunique()
        cells = " & ".join(f"{acc_l.get(l, np.nan):.1f}" for l in (loads[0], 1.0, loads[-1]))
        lines.append(f"{lab} & {nseed} & {len(g)} & {cells} & {100 * d.acceptance.mean():.2f} & "
                     f"{d.avg_power_w.mean():,.0f} & {pm(mu, lo, hi, 1)}\\\\")
        k = f"resLrn{mkey(v)}"
        mac(k + "Acc", f"{100 * d.acceptance.mean():.2f}")
        mac(k + "AccLo", f"{acc_l.get(loads[0], np.nan):.1f}")
        mac(k + "AccHi", f"{acc_l.get(loads[-1], np.nan):.1f}")
        mac(k + "Pow", f"{d.avg_power_w.mean():,.0f}")
        mac(k + "Gap", fmt(mu, 1))
        mac(k + "GapLo", fmt(lo, 1))
        mac(k + "GapHi", fmt(hi, 1))
        mac(k + "Seeds", str(nseed))
        if v not in ("GNN-MAPPO", "GNN-MAPPO-E"):
            ref = "GNN-MAPPO-E" if v.endswith("-E") else "GNN-MAPPO"
            r = gp[gp.method == ref].groupby(unit).gap.mean() * 100
            dd = (g - r).dropna()
            mac(k + "dGap", fmt(dd.mean(), 1))
            mac(k + "dGapN", str(npairs(dd.values)))
            ps.append(wil(dd.values, f"learner {v} vs {ref}"))
            keys.append(k + "dGapP")
    for k, q in zip(keys, holm(ps)):
        mac(k, fmtp(q))
    table(out / "tab_learner.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Learner and objective on the IoT fog network, all with the "
          "same encoder, mask, protection rule and shield, on the same test traces, ten training seeds per variant. "
          "Acceptance (\\%) at the lowest, middle and highest offered load and averaged over the five loads, "
          "average power (W) and frontier gap (\\%, mean with 95\\% bootstrap CI over the $n$ units: 50 traces "
          "for ensembles, ten seeds for single seeds). Seeds: training seeds (ensemble members).}\n"
          "\\label{tab:learner}\n\\small\n\\begin{tabular}{lrrrrrrrr}\n\\toprule\nLearner and objective & Seeds & "
          "$n$ & " + " & ".join(f"Acc.\\ $\\rho={l:g}$" for l in (loads[0], 1.0, loads[-1]))
          + " & Acc. & Power & Frontier gap\\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def sel_learners(sel: pd.DataFrame):
    sel = sel.replace({"method": {"DQN-Lagrangian": "DQN"}})
    rl = [m for m in ["GNNv2", "EPprot", "CONT", "CONTprot", "DQN"] if m in set(sel.method)]
    gp = lgaps(sel, rl, [f for f in FAMILY if f in set(sel.method)])
    for m in rl:
        d = sel[sel.method == m]
        mac(f"resSel{m}Acc", f"{100 * d.acceptance.mean():.2f}")
        mac(f"resSel{m}Pow", f"{d.avg_power_w.mean():,.0f}")
        mac(f"resSel{m}Gap", fmt(100 * gp[gp.method == m].gap.mean(), 1))


# ----------------------------------------------------------------------------- ablation
def tab_ablation(abl: pd.DataFrame, abl_ens: pd.DataFrame, e1: pd.DataFrame, out: Path, variants: dict):
    """Single seeds (seed level, n=10) and ten-seed ensembles (trace level, 30 traces) on the IoT fog network."""
    keys = abl[["load", "seed"]].drop_duplicates()
    base = e1[(e1.topology == "fog-12e6f-s1")].merge(keys[["load"]].drop_duplicates(), on="load")
    single = pd.concat([abl, base[base.method.isin(["GNN-MAPPO", "MLP-MAPPO"]) & base.seed.isin(keys.seed)]],
                       ignore_index=True)
    ens = base[base.method.isin(["GNN-MAPPO-E", "MLP-MAPPO-E"])]
    if not abl_ens.empty:
        ens = pd.concat([ens, abl_ens[abl_ens.load.isin(keys.load)]], ignore_index=True)
    heur = base[base.method.isin(FAMILY)]
    gs = lgaps(pd.concat([single, heur], ignore_index=True), list(variants))
    ge = lgaps(pd.concat([ens, heur], ignore_index=True), [v + "-E" for v in variants])
    rows = []
    for v, lab in variants.items():
        d = single[single.method == v]
        if d.empty:
            continue
        g1 = boot_ci(gs[gs.method == v].groupby("seed").gap.mean() * 100)
        de = ens[ens.method == v + "-E"]
        if not de.empty:
            gb = ge[ge.method == v + "-E"].set_index(["load", "seed"]).gap * 100
            g2 = boot_ci(gb)
            ref = ge[ge.method == "GNN-MAPPO-E"].set_index(["load", "seed"]).gap * 100
            dd = (gb - ref).dropna()
            if v == "GNN-MAPPO":
                rows.append((v, lab, d, g1, de, g2, np.nan, np.nan, len(gb)))
            else:
                rows.append((v, lab, d, g1, de, g2, dd.mean(), wil(dd.values, f"ablation {v}"), npairs(dd.values)))
        else:
            rows.append((v, lab, d, g1, de, (np.nan,) * 3, np.nan, np.nan, 0))
    adj = holm([r[7] for r in rows])
    lines = []
    for i, (v, lab, d, g1, de, g2, dg, _, n) in enumerate(rows):
        if de.empty:
            ce = "-- & -- & -- & -- & --"
        elif v == "GNN-MAPPO":
            ce = f"{100 * de.acceptance.mean():.2f} & {de.avg_power_w.mean():,.0f} & {pm(*g2, 1)} & {n} & --"
        else:
            ce = (f"{100 * de.acceptance.mean():.2f} & {de.avg_power_w.mean():,.0f} & {pm(*g2, 1)} & {n} & "
                  f"{fmt(dg, 1)} ({fmtp(adj[i])})")
        lines.append(f"{lab} & {100 * d.acceptance.mean():.2f} & {d.avg_power_w.mean():,.0f} & {pm(*g1, 1)} & " + ce + "\\\\")
        k = mkey(v)
        mac(f"resAbl{k}Gap", fmt(g1[0], 1))
        mac(f"resAbl{k}EGap", fmt(g2[0], 1))
        mac(f"resAbl{k}EdGap", fmt(dg, 1))
        mac(f"resAbl{k}EdGapP", fmtp(adj[i]))
        mac(f"resAbl{k}EN", str(n))
        mac(f"resAbl{k}Acc", f"{100 * d.acceptance.mean():.2f}")
        if not de.empty:
            mac(f"resAbl{k}EAcc", f"{100 * de.acceptance.mean():.2f}")
    ntr = len(ens[ens.method == "GNN-MAPPO-E"][["load", "seed"]].drop_duplicates())
    mac("resAblTraces", str(ntr))
    table(out / "tab_ablation.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Ablations on the IoT fog network ($\\rho\\in\\{0.75,1,1.25\\}$, "
          "protection and shield on). Acceptance (\\%), average power (W) and frontier gap (\\%, 95\\% bootstrap CI) "
          "of single training seeds (CI over the ten seeds) and of the ten-seed ensemble of each variant (CI over "
          f"the {ntr} test traces, three loads and ten seeds). $n$: number of paired traces (non-zero differences) in "
          "the test of the ensemble against the GNN-MAPPO ensemble; $\\Delta$gap: ensemble gap minus that of the "
          "GNN-MAPPO ensemble on the same traces, with the Holm-corrected exact Wilcoxon $p$.}\n"
          "\\label{tab:ablation}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
          " & \\multicolumn{3}{c}{Single seeds ($n=10$)} & \\multicolumn{5}{c}{Ten-seed ensemble}\\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-9}\n"
          "Variant & Acc. & Power & Gap & Acc. & Power & Gap & $n$ & $\\Delta$gap ($p$)\\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ----------------------------------------------------------------------------- zero-shot
ZS_LABEL = {"fog-40e12f-s1": "IoT fog, 40 edge + 12 fog", "real-janos_us": "Janos-US",
            "real-germany50": "Germany50", "real-uninett2011": "Uninett2011",
            "real-geant2012": "GÉANT", "real-nobel_germany": "Nobel-Germany"}


def tab_zeroshot(e4: pd.DataFrame, e1: pd.DataFrame, out: Path):
    lines = []
    ms = ["GNN-MAPPO-E-zs", "GNN-MAPPO-zs", "MLP-MAPPO-zs", "Greedy-Latency", "Greedy-Energy", "Greedy-Mix:0.3",
          "Greedy-Mix:1"]
    lab = {"GNN-MAPPO-E-zs": "GNN-MAPPO (ensemble), zero-shot", "GNN-MAPPO-zs": "GNN-MAPPO, single seed, zero-shot",
           "MLP-MAPPO-zs": "MLP-MAPPO, single seed, zero-shot", "GNN-MAPPO-E": "GNN-MAPPO (ensemble), trained here"}
    zfam = ["Greedy-Latency", "Greedy-Energy", "Greedy-Mix:0.3", "Greedy-Mix:1"]
    for topo in ZS_LABEL:
        d = e4[e4.topology == topo]
        if d.empty:
            continue
        keys = d[["load", "seed"]].drop_duplicates()
        here = e1[(e1.topology == topo) & (e1.method == "GNN-MAPPO-E")].merge(keys, on=["load", "seed"])
        dd = pd.concat([d, here], ignore_index=True)
        learned = [m for m in ["GNN-MAPPO-E-zs", "GNN-MAPPO-zs", "MLP-MAPPO-zs", "GNN-MAPPO-E"] if m in set(dd.method)]
        gp = lgaps(dd, learned, zfam)
        nn = ""
        sub = sorted(glob.glob(str(R3 / "E4" / topo.replace("real-", "real_").replace("fog-40e12f-s1", "fog_40x12")
                                   / "s*" / "infrastructure.json")))
        if sub:
            nn = f", $|\\mathcal{{V}}|={json.loads(Path(sub[0]).read_text()).get('nodes', '')}$"
        lines.append(f"\\midrule\\multicolumn{{5}}{{l}}{{\\textit{{{ZS_LABEL[topo]}}}{nn}}}\\\\")
        for m in ([x for x in ms if x in set(dd.method)] + (["GNN-MAPPO-E"] if "GNN-MAPPO-E" in set(dd.method) else [])):
            g = dd[dd.method == m]
            gm = gp[gp.method == m].gap.mean() * 100 if m in learned else np.nan
            lines.append(f"{lab.get(m, LABEL.get(m, m))} & {100 * g.acceptance.mean():.1f} & "
                         f"{g.avg_power_w.mean():,.0f} & {fmt(gm, 1)} & {g.decision_ms_mean.mean():.1f}\\\\")
            k = ZS_LABEL[topo].split(",")[0].replace(" ", "").replace("-", "").replace("É", "E")
            if m in learned:
                mac(f"resZs{k}{mkey(m)}Gap", fmt(gm, 1))
                mac(f"resZs{k}{mkey(m)}Acc", f"{100 * g.acceptance.mean():.1f}")
            if m == "Greedy-Latency":
                mac(f"resZs{k}GLAcc", f"{100 * g.acceptance.mean():.1f}")
    table(out / "tab_zeroshot.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Zero-shot transfer of the policies trained only on the 19-node "
          "IoT fog network ($\\rho\\in\\{0.75,1,1.25\\}$, seeds 0--" + str(int(e4.seed.max())) + ", protection and "
          "shield on); GNN-MAPPO (ensemble) averages the ten fog-trained policies. Gap: power relative to the lower "
          "convex envelope of the four heuristics shown, at the same acceptance. For Nobel-Germany and GÉANT the "
          "policy trained on that topology is shown for comparison.}\n\\label{tab:zeroshot}\n\\small\n"
          "\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nMethod & Acc. (\\%) & Power (W) & "
          "Gap (\\%) & Dec. (ms)\\\\\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ----------------------------------------------------------------------------- per-request CP-SAT
def tab_ilp(ilp: pd.DataFrame, e1: pd.DataFrame, out: Path):
    lines = []
    has_st = "ilp_optimal" in ilp.columns
    for topo in TOPO:
        d = ilp[ilp.topology == topo]
        if d.empty:
            continue
        keys = d[["load", "seed"]].drop_duplicates()
        b = e1[e1.topology == topo].merge(keys, on=["load", "seed"])
        tk = TOPO_KEY[topo]
        cand = ["ILP-PerRequest", "GNN-MAPPO-E", "GNN-MAPPO"]
        gpi = lgaps(pd.concat([d, b], ignore_index=True), cand)
        gmap = {m: 100 * g.gap.mean() for m, g in gpi.groupby("method")}
        lines.append(f"\\midrule\\multicolumn{{9}}{{l}}{{\\textit{{{TOPO[topo]}}}, {len(keys.seed.unique())} "
                     f"seeds}}\\\\")
        mac(f"resIlp{tk}Seeds", str(len(keys.seed.unique())))
        for m in ["ILP-PerRequest", "GNN-MAPPO-E", "GNN-MAPPO", "Greedy-Latency", "Greedy-Energy", "Greedy-Mix:1"]:
            g = d if m == "ILP-PerRequest" else b[b.method == m]
            if g.empty:
                continue
            if m == "ILP-PerRequest" and has_st and g.ilp_optimal.notna().any():
                w = g.requests
                opt, fea = 100 * np.average(g.ilp_optimal, weights=w), 100 * np.average(g.ilp_feasible, weights=w)
                inf = 100 * np.average(g.get("ilp_infeasible", g.ilp_none), weights=w)
                unk = 100 * np.average(g.get("ilp_unknown", 0 * w), weights=w)
                rep = 100 * g.req_shield_repaired.sum() / w.sum()
                st = f"{opt:.2f} & {fea:.2f} & {inf + unk:.2f} & {rep:.2f}"
                mac(f"resIlp{tk}Opt", f"{opt:.2f}")
                mac(f"resIlp{tk}Feas", f"{fea:.2f}")
                mac(f"resIlp{tk}Infeas", f"{inf:.2f}")
                mac(f"resIlp{tk}Unknown", f"{unk:.2f}")
                mac(f"resIlp{tk}NoPlan", f"{inf + unk:.2f}")
                mac(f"resIlp{tk}ShieldRep", f"{rep:.2f}")
                mac(f"resIlp{tk}Dev", f"{100 * np.average(g.ilp_deviated, weights=w):.2f}")
                mac(f"resIlp{tk}Solves", f"{np.average(g.ilp_solves_mean, weights=w):.2f}")
            else:
                st = "-- & -- & -- & --"
            lines.append(f"{LABEL.get(m, m)} & {100 * g.acceptance.mean():.1f} & {g.avg_power_w.mean():,.0f} & "
                         f"{fmt(gmap.get(m, np.nan), 1)} & {g.decision_ms_mean.mean():.1f} & {st}\\\\")
            k = mkey(m)
            mac(f"resIlp{tk}{k}Acc", f"{100 * g.acceptance.mean():.1f}")
            mac(f"resIlp{tk}{k}Pow", f"{g.avg_power_w.mean():,.0f}")
            mac(f"resIlp{tk}{k}Dec", f"{g.decision_ms_mean.mean():.0f}")
            for ld, gl in g.groupby("load"):
                mac(f"resIlp{tk}{k}Acc{ld:g}", f"{100 * gl.acceptance.mean():.1f}")
                mac(f"resIlp{tk}{k}Dec{ld:g}", f"{gl.decision_ms_mean.mean():.0f}")
        for m, v in gmap.items():
            mac(f"resIlp{tk}{mkey(m)}Gap", fmt(v, 1))
            mac(f"resIlp{tk}{mkey(m)}GapAbs", fmt(abs(v), 1))
    table(out / "tab_ilp.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Per-request CP-SAT optimum (minimum marginal power for each "
          "request given the current state, with the protection constraint) against the online methods on the same "
          "traces ($\\rho\\in\\{0.75,1,1.25\\}$). Gap: power relative to the lower convex envelope of the tuned "
          "family at the same acceptance (\\%); Dec.: decision time per request (ms). Solver outcome per measured "
          "request (\\%): \\emph{Cert.}: placement with a certified optimum (status OPTIMAL, verified in the exact "
          "model); \\emph{Inc.}: verified incumbent without optimality certificate (status FEASIBLE at the time "
          "limit); \\emph{None}: no plan (proved infeasible or no candidate); \\emph{Shield}: requests in which the "
          "shield supplied a node.}\n\\label{tab:ilp}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"
          "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & & & & & \\multicolumn{4}{c}{CP-SAT outcome (\\% of requests)}\\\\\n"
          "\\cmidrule(lr){6-9}\nMethod & Acc. (\\%) & Power (W) & Gap & Dec. & Cert. & Inc. & None & Shield\\\\\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ----------------------------------------------------------------------------- sensitivity
SENS_LABEL = {"base": "Default (Table~\\ref{tab:nodes})", "cloud6": "Cloud 6 W/vCPU", "cloud4.5": "Cloud 4.5 W/vCPU",
              "cloud3": "Cloud 3 W/vCPU", "cloudspeed2": "Cloud speed 2.0", "sleep0.1": "Sleep at 10\\% of idle",
              "sleep0.3": "Sleep at 30\\% of idle"}


def tab_sens(sens: dict, e1: pd.DataFrame, out: Path, sensrt: dict | None = None):
    """Sensitivity of the IoT fog comparison to cloud power, cloud speed and sleep power (seeds 0-4, three loads).

    Unmarked rows: the submitted ensemble, trained under the default parameters (not retrained). Rows marked
    "retrained" (R10): a ten-seed ensemble trained under that setting with the submitted protocol and budget."""
    if not sens:
        return
    sensrt = sensrt or {}
    # the frontier of every setting uses the whole tuned family when all of its rules were run there
    full = all(set(FAMILY) <= set(d.method) for d in sens.values())
    fam6 = FAMILY if full else ["Greedy-Energy", "Greedy-Latency"] + MIX
    nrules = {11: "eleven", 6: "six"}.get(len(fam6), str(len(fam6)))
    base = e1[(e1.topology == "fog-12e6f-s1") & e1.load.isin([0.75, 1.0, 1.25]) & e1.seed.isin(range(5))]
    lines, ps, keys, cmp = [], [], [], []
    rng = {"noRTcloud": [], "RTacc": [], "RTcloud": [], "RTgapAbs": []}
    for k, d in [("base", base)] + list(sens.items()):
        gp = lgaps(d, ["GNN-MAPPO-E", "Greedy-Latency"], fam6)
        e, gl = d[d.method == "GNN-MAPPO-E"], d[d.method == "Greedy-Latency"]
        if e.empty or gl.empty:
            continue
        gb = gp[gp.method == "GNN-MAPPO-E"].set_index(["load", "seed"]).gap * 100
        mu, lo, hi = boot_ci(gb)
        x, y = e.set_index(["load", "seed"]), gl.set_index(["load", "seed"])
        dp = (100 * (x.avg_power_w - y.avg_power_w) / y.avg_power_w).dropna()
        da = (100 * (x.acceptance - y.acceptance)).dropna()
        cs_e = 100 * e.vnf_cloud.sum() / e[["vnf_edge", "vnf_fog", "vnf_cloud"]].sum().sum()
        cs_g = 100 * gl.vnf_cloud.sum() / gl[["vnf_edge", "vnf_fog", "vnf_cloud"]].sum().sum()
        ps.append(wil(gb.values, f"sens {k} gap"))
        keys.append(f"resSens{mkey(k)}GapP")
        lines.append([SENS_LABEL[k], f"{100 * e.acceptance.mean():.2f}", f"{e.avg_power_w.mean():,.0f}",
                      f"{100 * gl.acceptance.mean():.2f}", f"{gl.avg_power_w.mean():,.0f}", fmt(da.mean(), 2),
                      fmt(dp.mean(), 1), pm(mu, lo, hi, 1), None, f"{cs_e:.0f} / {cs_g:.0f}"])
        kk = f"resSens{mkey(k)}"
        mac(kk + "Gap", fmt(mu, 1))
        mac(kk + "GapAbs", fmt(abs(mu), 1))
        mac(kk + "GapLo", fmt(lo, 1))
        mac(kk + "GapHi", fmt(hi, 1))
        mac(kk + "Acc", f"{100 * e.acceptance.mean():.2f}")
        mac(kk + "Pow", f"{e.avg_power_w.mean():,.0f}")
        mac(kk + "dPowGL", fmt(dp.mean(), 1))
        mac(kk + "dPowGLAbs", fmt(abs(dp.mean()), 1))
        mac(kk + "dAccGL", fmt(da.mean(), 2))
        mac(kk + "dAccGLAbs", fmt(abs(da.mean()), 2))
        mac(kk + "CloudE", f"{cs_e:.0f}")
        mac(kk + "CloudGL", f"{cs_g:.0f}")
        mac(kk + "N", str(npairs(gb.values)))
        mac(kk + "Active", f"{e.avg_active_nodes.mean():.1f}")
        mac(kk + "GLActive", f"{gl.avg_active_nodes.mean():.1f}")
        ge_ = d[d.method == "Greedy-Energy"]
        if not ge_.empty:
            mac(kk + "GEActive", f"{ge_.avg_active_nodes.mean():.1f}")
        if k.startswith("cloud") and k != "cloudspeed2":
            rng["noRTcloud"].append(cs_e)
        r = sensrt.get(k)
        if r is None or r.empty:
            continue
        # retrained for this setting: same traces, same family
        dr = pd.concat([d[d.method.isin(fam6 + ["Greedy-Latency"])], r], ignore_index=True)
        gpr = lgaps(dr, ["GNN-MAPPO-RT-E", "GNN-MAPPO-RT"], fam6)
        kr = kk + "RT"
        er = r[r.method == "GNN-MAPPO-RT-E"]
        if not er.empty:
            gr = gpr[gpr.method == "GNN-MAPPO-RT-E"].set_index(["load", "seed"]).gap * 100
            m2, l2, h2 = boot_ci(gr)
            xr = er.set_index(["load", "seed"])
            dp2 = (100 * (xr.avg_power_w - y.avg_power_w) / y.avg_power_w).dropna()
            da2 = (100 * (xr.acceptance - y.acceptance)).dropna()
            cs_r = 100 * er.vnf_cloud.sum() / er[["vnf_edge", "vnf_fog", "vnf_cloud"]].sum().sum()
            ps.append(wil(gr.values, f"sens {k} retrained gap"))
            keys.append(kr + "GapP")
            lines.append(["\\quad retrained for this setting", f"{100 * er.acceptance.mean():.2f}",
                          f"{er.avg_power_w.mean():,.0f}", "", "", fmt(da2.mean(), 2), fmt(dp2.mean(), 1),
                          pm(m2, l2, h2, 1), None, f"{cs_r:.0f} / {cs_g:.0f}"])
            mac(kr + "Gap", fmt(m2, 1))
            mac(kr + "GapAbs", fmt(abs(m2), 1))
            mac(kr + "GapLo", fmt(l2, 1))
            mac(kr + "GapHi", fmt(h2, 1))
            mac(kr + "Acc", f"{100 * er.acceptance.mean():.2f}")
            mac(kr + "Pow", f"{er.avg_power_w.mean():,.0f}")
            mac(kr + "dPowGL", fmt(dp2.mean(), 1))
            mac(kr + "dPowGLAbs", fmt(abs(dp2.mean()), 1))
            mac(kr + "dAccGL", fmt(da2.mean(), 2))
            mac(kr + "dAccGLAbs", fmt(abs(da2.mean()), 2))
            mac(kr + "CloudE", f"{cs_r:.0f}")
            mac(kr + "N", str(npairs(gr.values)))
            mac(kr + "Active", f"{er.avg_active_nodes.mean():.1f}")
            rng["RTacc"].append(100 * er.acceptance.mean())
            rng["RTcloud"].append(cs_r)
            rng["RTgapAbs"].append(abs(m2))
            # retrained against the submitted ensemble on the same traces
            dg = (gr - gb).dropna()
            dpe = (100 * (xr.avg_power_w - x.avg_power_w) / x.avg_power_w).dropna()
            dae = (100 * (xr.acceptance - x.acceptance)).dropna()
            mac(kr + "vsE", fmt(dg.mean(), 1))
            mac(kr + "vsEAbs", fmt(abs(dg.mean()), 1))
            mac(kr + "vsEPow", fmt(dpe.mean(), 1))
            mac(kr + "vsEPowAbs", fmt(abs(dpe.mean()), 1))
            mac(kr + "vsEAcc", fmt(dae.mean(), 2))
            mac(kr + "vsEN", str(npairs(dg.values)))
            mac(kr + "vsEBetter", str(int((dg < 0).sum())))
            cmp.append((kr + "vsEP", wil(dg.values, f"sens {k} retrained vs submitted gap")))
        sr = r[r.method == "GNN-MAPPO-RT"]
        if not sr.empty:
            gs = gpr[gpr.method == "GNN-MAPPO-RT"].groupby("seed").gap.mean() * 100
            mac(kr + "SingleGap", fmt(gs.mean(), 1))
            mac(kr + "SingleMin", fmt(gs.min(), 1))
            mac(kr + "SingleMax", fmt(gs.max(), 1))
            mac(kr + "SingleN", str(len(gs)))
            mac(kr + "SingleNeg", str(int((gs < 0).sum())))
    adj = holm(ps)
    for i, (k, q) in enumerate(zip(keys, adj)):
        mac(k, fmtp(q))
        lines[i][8] = fmtp(q)
    for (k, _), q in zip(cmp, holm([v for _, v in cmp])):
        mac(k, fmtp(q))
    for name, v in rng.items():
        if v:
            d_ = {"RTacc": 2, "RTgapAbs": 1}.get(name, 0)
            mac(f"resSens{name}Min", f"{min(v):.{d_}f}")
            mac(f"resSens{name}Max", f"{max(v):.{d_}f}")
    rt_note = (" Rows marked \\emph{retrained} use a ten-seed ensemble trained under that setting with the same "
               "protocol and budget (GNN-MAPPO-RT); Greedy-Latency is the same as in the row above."
               if sensrt else "")
    table(out / "tab_sens.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Sensitivity of the IoT fog results to the cloud power per vCPU "
          "(default 9~W), the cloud core speed (default 1.3) and the sleep power of idle edge and fog nodes "
          "(default 0), five seeds and $\\rho\\in\\{0.75,1,1.25\\}$ (15 traces). Unmarked rows: the ensemble trained "
          "under the default parameters, without retraining." + rt_note + " The frontier is recomputed for every "
          f"setting from the {nrules} rules of the family run there. $\\Delta$: ensemble minus Greedy-Latency (pp, \\%). "
          "Cloud: share of VNFs placed in the cloud by the ensemble / Greedy-Latency (\\%). Tests: exact Wilcoxon "
          "over the 15 traces, Holm-corrected over the column.}\n\\label{tab:sens}\n\\small\n"
          "\\setlength{\\tabcolsep}{4pt}\n"
          "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{GNN-MAPPO ens.} & \\multicolumn{2}{c}"
          "{Greedy-Latency} & \\multicolumn{2}{c}{$\\Delta$} & \\multicolumn{2}{c}{Frontier gap} & \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
          "Setting & Acc. & Power & Acc. & Power & Acc. & Power & \\% & $p$ & Cloud\\\\\n\\midrule\n"
          + "\n".join(" & ".join(r) + "\\\\" for r in lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ----------------------------------------------------------------------------- R10: horizon on GÉANT
def _target_power(x: pd.DataFrame, ahat: float, variants) -> dict:
    """Per seed: power at the attainable target of the family's envelope and of each ensemble time-shared with
    Greedy-Latency and Greedy-Energy (and the most accepting rule where Greedy-Latency misses the target), as in
    tab_consistent."""
    pts = _seed_points(x[x.reserve == 0])
    tgt = {}
    for v in variants:
        r = []
        for sd, g in pts.groupby("seed"):
            H = g[g.method.isin(FAMILY)][["acceptance", "avg_power_w"]].to_numpy(float)
            partners = ["Greedy-Latency", "Greedy-Energy"]
            gh = g[~g.method.str.startswith("GNN-MAPPO") & ~g.method.str.startswith("TS[")]
            if not (gh[gh.method == "Greedy-Latency"].acceptance.max() >= ahat - 1e-12) and not gh.empty:
                partners.append(gh.loc[gh.acceptance.idxmax(), "method"])
            L = g[g.method.isin([v] + partners)][["acceptance", "avg_power_w"]].to_numpy(float)
            if v in set(g.method) and len(H) >= 2:
                r.append((sd, _power_at(H, ahat), _power_at(L, ahat)))
        if r:
            tgt[v] = pd.DataFrame(r, columns=["seed", "ph", "pl"]).set_index("seed")
    return tgt


def tab_horizon(e1: pd.DataFrame, eh: pd.DataFrame, out: Path):
    """GÉANT (R10): further training of the submitted seeds with the submitted protocol, with the submitted
    discount (control for the extra training) and with a ten times longer horizon."""
    topo = "real-geant2012"
    if eh.empty:
        return
    d = pd.concat([e1[(e1.topology == topo) & (e1.reserve == 0)], eh[eh.topology == topo]], ignore_index=True)
    variants = [("GNN-MAPPO-E", "Submitted, ensemble"),
                ("GNN-MAPPO-C-E", "Further training, $\\gamma=0.99$, ensemble"),
                ("GNN-MAPPO-H-E", "Further training, $\\gamma=0.999$, ensemble"),
                ("GNN-MAPPO", "Submitted, single seeds"),
                ("GNN-MAPPO-C", "Further training, $\\gamma=0.99$, single seeds"),
                ("GNN-MAPPO-H", "Further training, $\\gamma=0.999$, single seeds")]
    variants = [(v, lab) for v, lab in variants if v in set(d.method)]
    gp = lgaps(d, [v for v, _ in variants])
    ahat = float(MACROS.get("resTgtGeantHat", "nan")) / 100
    tgt = _target_power(d, ahat, [v for v, _ in variants if v.endswith("-E")])
    lines, ps, keys = [], [], []
    for v, lab in variants:
        g = d[d.method == v]
        unit = unit_of(v)
        gg = gp[gp.method == v].groupby(unit).gap.mean() * 100
        mu, lo, hi = boot_ci(gg)
        al = g.groupby("load").acceptance.mean() * 100
        k = f"resHor{SHORT[v]}"
        if v in tgt:
            t = tgt[v]
            sv = (100 * (t.pl - t.ph) / t.ph).dropna()
            tcell = f"{fmt(t.pl.mean(), 0)} ({fmt(sv.mean(), 1)})"
            mac(k + "TgtPow", fmt(t.pl.mean(), 0))
            mac(k + "TgtSave", fmt(sv.mean(), 1))
            ps.append(wil(sv.values, f"horizon {v} at target vs family"))
            keys.append(k + "TgtSaveP")
        else:
            tcell = "--"
        lines.append(f"{lab} & {100 * g.acceptance.mean():.2f} & {al.get(1.5, np.nan):.1f} & "
                     f"{g.avg_power_w.mean():,.0f} & {pm(mu, lo, hi, 1)} & {tcell}\\\\")
        mac(k + "Acc", f"{100 * g.acceptance.mean():.2f}")
        mac(k + "AccOneFive", f"{al.get(1.5, np.nan):.1f}")
        mac(k + "Pow", f"{g.avg_power_w.mean():,.0f}")
        mac(k + "Gap", fmt(mu, 1))
        mac(k + "GapAbs", fmt(abs(mu), 1))
        mac(k + "GapLo", fmt(lo, 1))
        mac(k + "GapHi", fmt(hi, 1))
    for a, b, unit, tag in (("GNN-MAPPO-C-E", "GNN-MAPPO-E", ["load", "seed"], "CEvsE"),
                            ("GNN-MAPPO-H-E", "GNN-MAPPO-E", ["load", "seed"], "HEvsE"),
                            ("GNN-MAPPO-H-E", "GNN-MAPPO-C-E", ["load", "seed"], "HEvsCE"),
                            ("GNN-MAPPO-C", "GNN-MAPPO", ["seed"], "CvsS"),
                            ("GNN-MAPPO-H", "GNN-MAPPO", ["seed"], "HvsS"),
                            ("GNN-MAPPO-H", "GNN-MAPPO-C", ["seed"], "HvsC")):
        if a not in set(d.method) or b not in set(d.method):
            continue
        ga = gp[gp.method == a].groupby(unit).gap.mean() * 100
        gb = gp[gp.method == b].groupby(unit).gap.mean() * 100
        dd = (ga - gb).dropna()
        da = (d[d.method == a].groupby(unit).acceptance.mean() - d[d.method == b].groupby(unit).acceptance.mean()).dropna() * 100
        pa, pb = d[d.method == a].groupby(unit).avg_power_w.mean(), d[d.method == b].groupby(unit).avg_power_w.mean()
        dp = (100 * (pa - pb) / pb).dropna()
        k = f"resHor{tag}"
        mac(k + "dGap", fmt(dd.mean(), 1))
        mac(k + "dAcc", fmt(da.mean(), 2))
        mac(k + "dAccAbs", fmt(abs(da.mean()), 2))
        mac(k + "dPow", fmt(dp.mean(), 1))
        mac(k + "dPowAbs", fmt(abs(dp.mean()), 1))
        mac(k + "N", str(npairs(dd.values)))
        ps += [wil(dd.values, f"horizon {tag} gap"), wil(da.values, f"horizon {tag} acc"),
               wil(dp.values, f"horizon {tag} pow")]
        keys += [k + "dGapP", k + "dAccP", k + "dPowP"]
        if a in tgt and b in tgt:
            dv = (100 * (tgt[a].pl - tgt[b].pl) / tgt[b].pl).dropna()
            mac(k + "Tgt", fmt(dv.mean(), 1))
            mac(k + "TgtAbs", fmt(abs(dv.mean()), 1))
            mac(k + "TgtN", str(npairs(dv.values)))
            ps.append(wil(dv.values, f"horizon {tag} at target"))
            keys.append(k + "TgtP")
    for k, q in zip(keys, holm(ps)):
        mac(k, fmtp(q))
    table(out / "tab_horizon.tex",
          "\\begin{table}[t]\n\\centering\n\\caption{Further training on GÉANT. Every submitted seed is trained for "
          "a further $1.5\\times10^5$ steps with the submitted protocol and half the learning rate, from its selected "
          "checkpoint and its own final multiplier, with the submitted discount $\\gamma=0.99$ (control for the additional training) and "
          "with $\\gamma=0.999$ (a horizon of about 1000 decisions instead of 100). Test traces of "
          "Table~\\ref{tab:frontier} (five loads, ten seeds). Acc.: mean over the loads and at $\\rho=1.5$ (\\%); "
          "Gap: to the lower convex envelope of the tuned family (\\%, 95\\% CI); $P(\\hat\\alpha)$: power (W) at "
          "the attainable target of Table~\\ref{tab:target} when the ensemble is time-shared with the greedy rules, "
          "and in parentheses its difference from the envelope (\\%, mean over seeds).}\n\\label{tab:horizon}\n"
          "\\small\n\\setlength{\\tabcolsep}{3.5pt}\n"
          "\\begin{tabular}{lrrrrr}\n\\toprule\nTraining & Acc. & Acc. $\\rho{=}1.5$ & Power (W) & Gap (\\%) & "
          "$P(\\hat\\alpha)$\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def horizon_macros():
    """Placement decisions per mean holding time at rho = 1 (arrivals per holding time times VNFs per request),
    which the effective horizon 1 / (1 - gamma) of the discounted objective is compared with."""
    from vnfplace.topology import build_infrastructure
    from vnfplace.traffic import arrival_rate, generate_trace
    for key, spec, seed in (("Fog", "fog", 1), ("Geant", "real:geant2012", 0)):
        infra = build_infrastructure(spec, seed=seed)
        arr = arrival_rate(infra, 1.0, 300.0) * 300.0
        vnfs = float(np.mean([r.length for r in generate_trace(infra, 20000, 1.0, 123, 300.0)]))
        mac(f"resHorArrHold{key}", f"{arr:.0f}")
        mac(f"resHorDecHold{key}", f"{arr * vnfs:.0f}")
        mac(f"resHorVnfs{key}", f"{vnfs:.1f}")


# ----------------------------------------------------------------------------- R10: ensemble size
def ensk_macros(e1: pd.DataFrame, ek: pd.DataFrame):
    """IoT fog test traces: ensembles of disjoint subsets of the ten seeds (K = 3: seeds 0-2, 3-5, 6-8;
    K = 5: seeds 0-4, 5-9), against single seeds (K = 1) and the ten-seed ensemble."""
    topo = "fog-12e6f-s1"
    if ek.empty:
        return
    d = pd.concat([e1[(e1.topology == topo) & (e1.reserve == 0)], ek[ek.topology == topo]], ignore_index=True)
    subs = sorted(m for m in set(ek.method) if re.fullmatch(r"GNN-MAPPO-K\d[a-z]-E", m))
    gp = lgaps(d, subs + ["GNN-MAPPO-E"])
    ge = gp[gp.method == "GNN-MAPPO-E"].set_index(["load", "seed"]).gap * 100
    fam, val = [], {}
    for m in subs:
        tag = m.split("-")[2]                          # K3a
        gg = gp[gp.method == m].set_index(["load", "seed"]).gap * 100
        mu, lo, hi = boot_ci(gg)
        val[tag] = mu
        g = d[d.method == m]
        k = f"resEns{tag}"
        mac(k + "Gap", fmt(mu, 1))
        mac(k + "GapLo", fmt(lo, 1))
        mac(k + "GapHi", fmt(hi, 1))
        mac(k + "N", str(npairs(gg.values)))
        mac(k + "Better", f"{100 * (gg < 0).mean():.0f}")
        mac(k + "Acc", f"{100 * g.acceptance.mean():.2f}")
        mac(k + "Pow", f"{g.avg_power_w.mean():,.0f}")
        fam.append((k + "GapP", wil(gg.values, f"ensemble size {tag} gap")))
        dd = (gg - ge).dropna()
        mac(k + "vsTen", fmt(dd.mean(), 1))
        fam.append((k + "vsTenP", wil(dd.values, f"ensemble size {tag} vs ten seeds")))
    for k, q in zip([k for k, _ in fam], holm([v for _, v in fam])):
        mac(k, fmtp(q))
    for kk, tags in (("Three", ("K3a", "K3b", "K3c")), ("Five", ("K5a", "K5b"))):
        v = [val[t] for t in tags if t in val]
        if v:
            mac(f"resEnsK{kk}Mean", fmt(np.mean(v), 1))
            mac(f"resEnsK{kk}Min", fmt(min(v), 1))
            mac(f"resEnsK{kk}Max", fmt(max(v), 1))
            mac(f"resEnsK{kk}Subsets", str(len(v)))


def training_macros_r10():
    """Multiplier and acceptance at the end of the R10 training runs."""
    for c in ("4.5", "3", "6"):
        lam, acc, rising, tmin = [], [], 0, []
        for f in sorted(glob.glob(str(ROOT / f"runs_v5/fog_c{c}/GNN_s*" / "train_log.csv"))):
            t = pd.read_csv(f)
            if t.steps.iloc[-1] < 0.99 * 3e5:
                continue
            l = t["lambda"].to_numpy(float)
            lam.append(l[-1])
            acc.append(t["train_acceptance"].tail(10).mean())
            tmin.append(t["time_s"].iloc[-1] / 60)
            rising += int(l[-1] > 1.05 * l[int(0.8 * (len(l) - 1))])
        if lam:
            k = f"resTrainRT{mkey('c' + c)}"
            mac(k + "LamMin", f"{min(lam):.1f}")
            mac(k + "LamMax", f"{max(lam):.1f}")
            mac(k + "Acc", f"{100 * np.mean(acc):.1f}")
            mac(k + "Rising", str(rising))
            mac(k + "Runs", str(len(lam)))
            mac(k + "Minutes", f"{np.mean(tmin):.0f}")
    for tag in ("C", "H"):
        lam0, lam1, acc0, acc1, va1, best, rising = [], [], [], [], [], [], 0
        for f in sorted(glob.glob(str(ROOT / f"runs_v5/real_geant2012/GNN-{tag}_s*" / "train_log.csv"))):
            t = pd.read_csv(f)
            if t.steps.iloc[-1] < 0.95 * 1.5e5:
                continue
            l = t["lambda"].to_numpy(float)
            lam0.append(l[0])
            lam1.append(l[-1])
            rising += int(l[-1] > 1.05 * l[int(0.8 * (len(l) - 1))])
            acc0.append(t["train_acceptance"].head(5).mean())
            acc1.append(t["train_acceptance"].tail(5).mean())
            v = t.dropna(subset=["val_acceptance"])
            va1.append(v.val_acceptance.iloc[-1])
            b = t[t.best.astype(str) == "True"] if "best" in t else t.iloc[:0]
            best.append(b.steps.iloc[-1] if len(b) else np.nan)
        if lam1:
            k = f"resTrainGeant{tag}"
            mac(k + "Runs", str(len(lam1)))
            mac(k + "LamStart", f"{np.mean(lam0):.1f}")
            mac(k + "LamEnd", f"{np.mean(lam1):.1f}")
            mac(k + "LamEndMin", f"{min(lam1):.1f}")
            mac(k + "LamEndMax", f"{max(lam1):.1f}")
            mac(k + "Rising", str(rising))
            mac(k + "AtMax", str(int(np.sum(np.asarray(lam1) >= 19.99))))
            mac(k + "AccStart", f"{100 * np.mean(acc0):.1f}")
            mac(k + "AccEnd", f"{100 * np.mean(acc1):.1f}")
            mac(k + "ValAccEnd", f"{100 * np.mean(va1):.1f}")
            mac(k + "BestK", f"{np.nanmedian(best) / 1e3:.0f}")


# ----------------------------------------------------------------------------- reservation on GÉANT
def tab_reserve(sel: pd.DataFrame, sel_ens: pd.DataFrame, test: pd.DataFrame, e1: pd.DataFrame, out: Path):
    sel = pd.concat([sel, sel_ens], ignore_index=True) if not sel_ens.empty else sel.copy()
    sel["R"] = sel["reserve"]
    pol = "GNN-MAPPO-E"
    seeds = sorted(sel[sel.method == pol].seed.unique())
    sel = sel[sel.seed.isin(seeds)]
    ms = [m for m in [pol, "GNN-MAPPO", "Greedy-Latency", "Greedy-Mix:3", "Greedy-Mix:1", "Greedy-Mix:0.3",
                      "Greedy-Energy"] if m in set(sel.method)]
    Rs = sorted(sel.R.unique())
    lines = []
    for m in ms:
        g = sel[sel.method == m].groupby("R")
        a, p = g.acceptance.mean() * 100, g.avg_power_w.mean()
        lines.append(f"{LABEL[m]} & " + " & ".join(
            (f"{a.get(r, np.nan):.1f} / {p.get(r, np.nan):,.0f}" if r in a.index else "--") for r in Rs) + "\\\\")
    a = sel.groupby(["R", "method"]).acceptance.mean().unstack()
    ic = sel.groupby(["R", "method"]).acc_industrial_control.mean().unstack()
    pw = sel.groupby(["R", "method"]).avg_power_w.mean().unstack()
    mac("resResSelSeeds", str(len(seeds)))
    for r in Rs:
        k = f"{int(round(100 * r))}"
        for m, mk in ((pol, "GNN"), ("Greedy-Latency", "GL"), ("Greedy-Energy", "GE")):
            if m in a.columns and not np.isnan(a.loc[r, m]):
                mac(f"resResSel{mk}Acc{k}", f"{100 * a.loc[r, m]:.1f}")
                mac(f"resResSel{mk}IC{k}", f"{100 * ic.loc[r, m]:.1f}")
                mac(f"resResSel{mk}Pow{k}", f"{pw.loc[r, m]:,.0f}")
        if pol in a.columns and not np.isnan(a.loc[r, pol]):
            mac(f"resResSelGap{k}", fmt(100 * (a.loc[r, pol] - a.loc[r, "Greedy-Latency"]), 2))
    # share chosen on the selection traces: smallest R whose ensemble acceptance reaches Greedy-Latency's (R=0)
    if pol in a.columns:
        gl0 = a.loc[0.0, "Greedy-Latency"] if 0.0 in a.index else a["Greedy-Latency"].max()
        ok = [r for r in Rs if not np.isnan(a.loc[r, pol]) and a.loc[r, pol] >= gl0 - 1e-9]
        mac("resResSelReach", f"{min(ok):g}" if ok else "--")
    table(out / "tab_reserve_sel.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{Reservation share $R$ on GÉANT, on the selection traces (never "
          f"the test traces; $\\rho\\in\\{{0.75,1,1.25\\}}$, {len(seeds)} traces per load). Acceptance (\\%) / "
          "average power (W). GNN-MAPPO without fine-tuning for the reservation.}\n\\label{tab:reserve_sel}\n\\small\n"
          "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l" + "r" * len(Rs) + "}\n\\toprule\nMethod & "
          + " & ".join(f"$R={r:g}$" for r in Rs) + "\\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    if test.empty:
        return
    # test traces: every reservation share that was run on all ten seeds
    test = test.copy()
    test["R"] = test.reserve
    base = e1[(e1.topology == "real-geant2012")].copy()
    base["R"] = 0.0
    allr = pd.concat([base[base.method.isin([pol, "GNN-MAPPO-R-E"] + FAMILY)], test], ignore_index=True)
    Rt = sorted(r for r in allr.R.unique() if allr[(allr.R == r) & (allr.method == pol)].seed.nunique() >= 10)
    allr = allr[allr.R.isin(Rt)]
    lines = []
    for m in [pol, "GNN-MAPPO-R-E", "Greedy-Latency", "Greedy-Mix:3", "Greedy-Mix:1", "Greedy-Mix:0.3", "Greedy-Energy"]:
        g = allr[allr.method == m].groupby("R")
        if allr[allr.method == m].empty:
            continue
        a_, p_, i_ = g.acceptance.mean() * 100, g.avg_power_w.mean(), g.acc_industrial_control.mean() * 100
        LABEL.setdefault("GNN-MAPPO-R-E", "GNN-MAPPO, fine-tuned with $R=0.3$, ensemble")
        lines.append(f"{LABEL.get(m, m)} & " + " & ".join(
            (f"{a_[r]:.1f} / {p_[r]:,.0f} / {i_[r]:.1f}" if r in a_.index else "--") for r in Rt) + "\\\\")
        for r in Rt:
            if r in a_.index:
                kk = f"resResT{mkey(m)}{int(round(100 * r))}"
                mac(kk + "Acc", f"{a_[r]:.2f}")
                mac(kk + "Pow", f"{p_[r]:,.0f}")
                mac(kk + "IC", f"{i_[r]:.1f}")
    # paired block-level comparisons with Greedy-Latency (R=0), Holm within this family
    ps, keys = [], []
    gl = base[base.method == "Greedy-Latency"].set_index(["load", "seed"])
    e0 = base[base.method == pol].set_index(["load", "seed"])

    def _pair(x, y, kk, tag):
        xa, ya = x.acceptance.align(y.acceptance, join="inner")
        xp, yp = x.avg_power_w.align(y.avg_power_w, join="inner")
        if len(xa) == 0:
            return
        da, dp = 100 * (xa - ya), 100 * (xp - yp) / yp
        mac(kk + "dAcc", fmt(da.mean(), 2))
        mac(kk + "dAccAbs", fmt(abs(da.mean()), 2))
        mac(kk + "dPow", fmt(dp.mean(), 1))
        mac(kk + "dPowAbs", fmt(abs(dp.mean()), 1))
        mac(kk + "N", str(npairs(da.values)))
        ps.extend([wil(da.values, f"{tag} acc"), wil(dp.values, f"{tag} pow")])
        keys.extend([kk + "dAccP", kk + "dPowP"])

    for r in Rt:
        x = allr[(allr.method == pol) & (allr.R == r)].set_index(["load", "seed"])
        if x.empty:
            continue
        # ensemble with reservation R against Greedy-Latency without reservation (keys kept from the first version)
        _pair(x, gl, f"resResT{int(round(100 * r))}GL", f"reserve R={r} vs GL")
        if r > 0:
            _pair(x, e0, f"resResT{int(round(100 * r))}EvsZero", f"reserve R={r} vs R=0 (ensemble)")
            glr = allr[(allr.method == "Greedy-Latency") & (allr.R == r)].set_index(["load", "seed"])
            _pair(x, glr, f"resResT{int(round(100 * r))}GLsame", f"reserve R={r} vs GL at same R")
            xr = allr[(allr.method == "GNN-MAPPO-R-E") & (allr.R == r)].set_index(["load", "seed"])
            if not xr.empty:
                _pair(xr, x, f"resResT{int(round(100 * r))}Tune", f"fine-tuned vs not at R={r}")
                _pair(xr, glr, f"resResT{int(round(100 * r))}TuneGL", f"fine-tuned vs GL at R={r}")
    for k, q in zip(keys, holm(ps)):
        mac(k, fmtp(q))
    table(out / "tab_reserve.tex",
          "\\begin{table*}[t]\n\\centering\n\\caption{GÉANT with capacity reservation on the test traces (five loads, "
          "ten seeds, protection and shield on). Acceptance (\\%) / average power (W) / acceptance of the "
          "industrial-control class (\\%) for every reservation share $R$ that was run on all test traces; $R$ is "
          "applied to every method, including the heuristics.}\n\\label{tab:reserve}\n\\small\n"
          "\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{l" + "r" * len(Rt) + "}\n\\toprule\nMethod & "
          + " & ".join(f"$R={r:g}$" for r in Rt) + "\\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ----------------------------------------------------------------------------- decision time
def decision_macros(tm: pd.DataFrame):
    for topo in TOPO:
        d = tm[tm.topology == topo]
        for m, g in d.groupby("method"):
            k = mkey(m)
            mac(f"resDec{TOPO_KEY[topo]}{k}", f"{g.decision_ms_mean.mean():.1f}")
            mac(f"resDec{TOPO_KEY[topo]}{k}Pn", f"{g.decision_ms_p95.mean():.1f}")
        e, s1 = d[d.method == "GNN-MAPPO-E"], d[d.method == "GNN-MAPPO"]
        if not e.empty and not s1.empty:
            mac(f"resDec{TOPO_KEY[topo]}EnsRatio", f"{e.decision_ms_mean.mean() / s1.decision_ms_mean.mean():.1f}")


# ----------------------------------------------------------------------------- figures
FIG_METHODS = ["GNN-MAPPO-E", "DQN-Lagrangian-E", "Greedy-Latency", "Greedy-Energy", "Best-Fit", "Greedy-Mix:0.3",
               "Greedy-Mix:1"]
FIG_STYLE = {"GNN-MAPPO-E": ("o", "C3", "-"), "GNN-MAPPO": ("o", "C5", "-"), "MLP-MAPPO": ("s", "C1", "-"),
             "DQN-Lagrangian-E": ("D", "C4", "-"), "DQN-Lagrangian": ("D", "C4", "-"),
             "Greedy-Latency": ("^", "C0", "--"), "Greedy-Energy": ("v", "C2", "--"), "Least-Loaded": ("<", "C7", "--"),
             "Best-Fit": (">", "C8", "--"), "Greedy-Mix:0.3": ("x", "0.45", ":"), "Greedy-Mix:1": ("+", "0.2", ":")}


def figures(e1: pd.DataFrame, req: pd.DataFrame, figdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir.mkdir(parents=True, exist_ok=True)
    topos = [t for t in TOPO if t in set(e1.topology)]
    metrics = [("acceptance", 100, "Acceptance (%)"), ("avg_power_w", 1, "Average power (W)"),
               ("energy_per_accepted_j", 1e-3, "Energy / accepted req. (kJ)")]
    fig, axes = plt.subplots(len(metrics), len(topos), figsize=(3.3 * len(topos), 2.4 * len(metrics)), squeeze=False)
    for j, t in enumerate(topos):
        dt = e1[e1.topology == t]
        for i, (mt, sc, lab) in enumerate(metrics):
            ax = axes[i][j]
            for m in [x for x in FIG_METHODS if x in set(dt.method)]:
                sm = dt[dt.method == m].groupby(["load", "seed"])[mt].mean().reset_index()
                g = sm.groupby("load")[mt]
                mu, se = g.mean() * sc, 1.96 * g.std() / np.sqrt(g.count()) * sc
                mk, c, ls = FIG_STYLE[m]
                ax.errorbar(mu.index, mu.values, yerr=se.values, color=c, marker=mk, ms=4, lw=1.2, ls=ls,
                            capsize=2, label=LABEL[m].replace("$", ""))
            if i == 0:
                ax.set_title(TOPO[t])
                if mt == "acceptance":
                    pass
            if mt == "acceptance":
                ax.axhline(100 * ALPHA, color="0.6", ls=":", lw=1)
            if i == len(metrics) - 1:
                ax.set_xlabel(r"Offered load $\rho$")
            if j == 0:
                ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "fig_vs_load.pdf", bbox_inches="tight")
    plt.close(fig)
    if req.empty:
        return
    d = req[(req.topology == "fog-12e6f-s1") & np.isclose(req.load, 1.0) & req.accepted.astype(bool)]
    tight = {"industrial_control", "ar_offload"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, (title, cls) in zip(axes, [("Tight budgets (industrial control, AR)", True),
                                         ("Loose budgets (e-health, video, metering)", False)]):
        dd = d[d.cls.isin(tight) == cls]
        for m in [x for x in FIG_METHODS if x in set(dd.method)]:
            v = np.sort((dd[dd.method == m].latency_ms / dd[dd.method == m].max_latency_ms).values)
            if len(v) == 0:
                continue
            mk, c, ls = FIG_STYLE[m]
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls, marker=mk, markevery=max(1, len(v) // 6),
                    ms=4, lw=1.2, label=LABEL[m].replace("$", ""))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"Latency / budget $D(\mathbf{x}_r)/D_r$")
        ax.set_xlim(0, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("CDF")
    axes[1].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(figdir / "fig_latency_cdf.pdf", bbox_inches="tight")
    plt.close(fig)
    for t in tight | {"ehealth"}:
        for m in ["GNN-MAPPO-E", "GNN-MAPPO", "Greedy-Latency", "Greedy-Mix:1", "Greedy-Energy"]:
            x = d[(d.cls == t) & (d.method == m)]
            if len(x):
                mac(f"resSlack{t.replace('_', '')}{mkey(m)}",
                    f"{100 * (1 - (x.latency_ms / x.max_latency_ms).median()):.0f}")
    d = req[(req.topology == "fog-12e6f-s1") & np.isclose(req.load, 1.25)]
    tab = d.groupby(["method", "cls"]).accepted.mean().unstack()
    tab = tab.loc[[m for m in FIG_METHODS if m in tab.index]]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    w = 0.8 / len(tab)
    for i, m in enumerate(tab.index):
        mk, c, ls = FIG_STYLE[m]
        ax.bar(np.arange(tab.shape[1]) + i * w, 100 * tab.loc[m].values, width=w, color=c,
               label=LABEL[m].replace("$", ""), hatch="//" if ls == ":" else None, edgecolor="white", lw=0.3)
    ax.set_xticks(np.arange(tab.shape[1]) + 0.4 - w / 2)
    ax.set_xticklabels([c.replace("_", " ") for c in tab.columns])
    ax.set_ylim(50, 101)
    ax.set_ylabel("Acceptance (%)")
    ax.legend(frameon=False, ncol=4, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(figdir / "fig_class_acceptance.pdf", bbox_inches="tight")
    plt.close(fig)


def load_requests(pattern: str) -> pd.DataFrame:
    rows = []
    for root in (R4,):
        for f in sorted(glob.glob(str(root / pattern))):
            inf = json.loads((Path(f).parent / "infrastructure.json").read_text())
            d = pd.read_csv(f)
            d["topology"] = inf.get("name")
            rows.append(d)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    df["method"] = df["method"].replace(RENAME)
    return df


def fig_training(figdir: Path):
    """Validation acceptance, power and multiplier during training (IoT fog network, ten seeds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [("GNN-MAPPO (submitted protocol)", "runs/fog/GNN-PPO_s*", "C3"),
              ("GNN-MAPPO-P (protection + shield)", "runs_v4/fog/GNN-P_s*", "C6"),
              ("GNN-MAPPO-I (integrated reward)", "runs_v4/fog/GNN-I_s*", "C2"),
              ("CPU/RAM-only mask in training", "runs/fog/GNN-resmask_s*", "C7")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.8))
    for lab, pat, c in groups:
        logs = []
        for f in sorted(glob.glob(str(ROOT / pat / "train_log.csv"))):
            t = pd.read_csv(f)
            if "val_acceptance" in t:
                logs.append(t)
        if not logs:
            continue
        for ax, col, sc in ((axes[0], "val_acceptance", 100), (axes[1], "val_power_w", 1), (axes[2], "lambda", 1)):
            m = pd.concat([x[["steps", col]].dropna().set_index("steps")[col] for x in logs], axis=1)
            mu, sd = m.mean(axis=1) * sc, m.std(axis=1) * sc
            ax.plot(mu.index, mu.values, color=c, lw=1.3, label=lab)
            ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=c, alpha=0.15)
    axes[0].axhline(100 * ALPHA, color="0.5", ls="--", lw=1)
    for ax, t in zip(axes, ("Validation acceptance (%)", "Validation power (W)", "Lagrange multiplier")):
        ax.set_xlabel("Environment steps")
        ax.set_title(t, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "fig_training.pdf", bbox_inches="tight")
    plt.close(fig)


def training_macros():
    """End-of-training multiplier and training acceptance (submitted protocol and the R9 variants)."""
    for topo in TOPO:
        tk, td = TOPO_KEY[topo], TOPO_DIR[topo]
        for tag, pat in (("", f"runs/{td}/GNN-PPO_s*"), ("P", f"runs_v4/{td}/GNN-P_s*"), ("I", f"runs_v4/{td}/GNN-I_s*"),
                         ("Mask", f"runs/{td}/GNN-resmask_s*"), ("DQN", f"runs_v3/{td}/DQN_s*")):
            lam, acc, rising, tmin = [], [], 0, []
            for f in sorted(glob.glob(str(ROOT / pat / "train_log.csv"))):
                t = pd.read_csv(f)
                if t.steps.iloc[-1] < 0.99 * 3e5:          # run still in progress
                    continue
                l = t["lambda"].to_numpy(float)
                lam.append(l[-1])
                acc.append(t["train_acceptance"].tail(10).mean())
                tmin.append(t["time_s"].iloc[-1] / 60)
                # still rising: the multiplier grew by more than 5% over the last fifth of training
                rising += int(l[-1] > 1.05 * l[int(0.8 * (len(l) - 1))])
            if lam:
                mac(f"resTrain{tk}{tag}LamMin", f"{min(lam):.1f}")
                mac(f"resTrain{tk}{tag}LamMax", f"{max(lam):.1f}")
                mac(f"resTrain{tk}{tag}Acc", f"{100 * np.mean(acc):.1f}")
                mac(f"resTrain{tk}{tag}Rising", str(rising))
                mac(f"resTrain{tk}{tag}AtMax", str(int(np.sum(np.asarray(lam) >= 19.99))))
                mac(f"resTrain{tk}{tag}Runs", str(len(lam)))
                mac(f"resTrain{tk}{tag}Minutes", f"{np.mean(tmin):.0f}")
                mac(f"resTrain{tk}{tag}MinutesMin", f"{min(tmin):.0f}")
                mac(f"resTrain{tk}{tag}MinutesMax", f"{max(tmin):.0f}")
        # fine-tuning in the deployment setting (GNN-MAPPO-PF): multiplier, training and validation
        # acceptance at the start and the end, and the step of the retained (best-validation) checkpoint
        lam0, lam1, acc0, acc1, best, va0, va1, tmin = [], [], [], [], [], [], [], []
        for f in sorted(glob.glob(str(ROOT / f"runs_v4/{td}/GNN-PF_s*" / "train_log.csv"))):
            t = pd.read_csv(f)
            if t.steps.iloc[-1] < 0.95 * 1.5e5:
                continue
            lam0.append(t["lambda"].iloc[0])
            lam1.append(t["lambda"].iloc[-1])
            acc0.append(t["train_acceptance"].head(5).mean())
            acc1.append(t["train_acceptance"].tail(5).mean())
            v = t.dropna(subset=["val_acceptance"])
            va0.append(v.val_acceptance.iloc[0])
            va1.append(v.val_acceptance.iloc[-1])
            b = t[t.best.astype(str) == "True"]
            best.append(b.steps.iloc[-1] if len(b) else np.nan)
            tmin.append(t["time_s"].iloc[-1] / 60)
        if lam1:
            mac(f"resTrain{tk}PFRuns", str(len(lam1)))
            mac(f"resTrain{tk}PFLamStart", f"{np.mean(lam0):.1f}")
            mac(f"resTrain{tk}PFLamEnd", f"{np.mean(lam1):.1f}")
            mac(f"resTrain{tk}PFAccStart", f"{100 * np.mean(acc0):.1f}")
            mac(f"resTrain{tk}PFAccEnd", f"{100 * np.mean(acc1):.1f}")
            mac(f"resTrain{tk}PFValAccStart", f"{100 * np.mean(va0):.1f}")
            mac(f"resTrain{tk}PFValAccEnd", f"{100 * np.mean(va1):.1f}")
            mac(f"resTrain{tk}PFBestK", f"{np.nanmedian(best) / 1e3:.0f}")
            mac(f"resTrain{tk}PFBestEarly", str(int(np.sum(np.asarray(best) <= 0.5 * 1.5e5))))
            mac(f"resTrain{tk}PFMinutes", f"{np.mean(tmin):.0f}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "paper_r10" / "gen_r10"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figs"
    e1all = load("E1/*/*_s*/summary.csv")
    e1all = e1all[e1all.reserve == 0]
    e1 = e1all[~e1all.method.str.startswith("TS[")]
    e1.to_csv(out / "E1_merged_summary.csv", index=False)
    mac("resNumSeeds", str(e1.seed.nunique()))
    per_method = e1.groupby("method").requests.sum()
    mac("resNumEvalRequests", f"{int(per_method.get('Greedy-Latency', per_method.max())):,}")
    mac("resNumEvalRequestsNet", f"{int(per_method.get('Greedy-Latency', per_method.max()) / max(1, e1.topology.nunique())):,}")
    mac("resNumFamily", str(len([f for f in FAMILY if f in set(e1.method)])))
    tab_main(e1, out)
    gp_test = tab_frontier(e1, out)
    fig_frontier(e1, figdir)
    tab_timeshare(e1all, out)
    aug_frontier(e1all)
    gf = gp_test[gp_test.topology == "fog-12e6f-s1"].groupby(["method", "seed"]).gap.mean().unstack(0)
    if {"DQN-Lagrangian", "GNN-MAPPO"} <= set(gf.columns):
        dd = (100 * (gf["DQN-Lagrangian"] - gf["GNN-MAPPO"])).dropna()
        mac("resLrnDQNvsPPO", fmt(dd.mean(), 1))
        mac("resLrnDQNvsPPON", str(npairs(dd.values)))
        mac("resLrnDQNvsPPOP", fmtp(wil(dd.values, "DQN vs PPO single seeds")))
    sels = load("SELSEED/*/j*_*/summary.csv")
    if not sels.empty:
        tab_seeds(sels, gp_test, out)
    tab_loads(e1, out)
    e1r = pd.concat([load("E1R/r*_s*/summary.csv", v3=False), _load_root(R3, "E1R/*_s*/summary.csv")],
                    ignore_index=True)
    e1r = e1r[e1r.reserve > 0] if not e1r.empty else e1r
    tab_target(e1, e1r, out, figdir)
    tab_tier(e1, out)
    e0 = load("E0/*/s*/summary.csv")
    if not e0.empty:
        tab_sla(e0, e1, out)
    e1p = load("E1P/*/*_s*/summary.csv", v3=False)
    e1pf = load("E1PF/*/*_s*/summary.csv", v3=False)
    if not e1pf.empty:
        e1p = pd.concat([e1p, e1pf], ignore_index=True)
    tab_interventions(e1, e1p, out)
    tab_consistent(e1, e1p, out)
    off = pd.concat([_load_root(R3, "E5_noshield/s*/summary.csv"), _load_root(R4, "E5_noshield_P/s*/summary.csv")],
                    ignore_index=True)
    on = pd.concat([e1, e1p, _load_root(R4, "E5_random_shield/s*/summary.csv")], ignore_index=True)
    if not off.empty:
        tab_shield(off, on, out)
    tab_surrogate(e1, out)
    e1i = load("E1I/*/*_s*/summary.csv", v3=False)
    tab_reward(e1, e1i, out)
    abl = load("E5_ablation/s*/summary.csv")
    if not abl.empty:
        tab_ablation(abl, load("E5_ablation_ens/*/summary.csv"), e1, out,
                     {"GNN-MAPPO": "GNN-MAPPO (GINE, path features, shared actor)", "GCN-PPO": "GCN encoder",
                      "GATv2-PPO": "GATv2 encoder", "MLP-MAPPO": "Node-wise MLP (no message passing)",
                      "GNN-basicfeat": "Without path features",
                      "GCN-basicfeat-sep": "GCN, basic features, one head per position",
                      "GNN-resmask": "Trained with CPU/RAM-only mask"})
    wtd = load("E5_weighted/*/summary.csv")
    tab_learner(e1, wtd, out)
    sel = _load_root(R3, "SEL_fog_learners/summary.csv")
    if not sel.empty:
        sel_learners(sel)
    e4 = load("E4/*/s*/summary.csv")
    if not e4.empty:
        tab_zeroshot(e4, e1, out)
    ilp = load("E1_ilp/*/s*/summary.csv")
    if not ilp.empty:
        tab_ilp(ilp, e1, out)
    sens, sensrt = {}, {}
    for k in SENS_LABEL:
        if k == "base":
            continue
        x = _load_root(R4, f"SENS/{k}/*/summary.csv")
        if not x.empty:
            sens[k] = x
        xr = _load_root(R5, f"SENSRT/{k}/*/summary.csv")
        if not xr.empty:
            sensrt[k] = xr
    tab_sens(sens, e1, out, sensrt)
    eh = pd.concat([_load_root(R5, "E1C/*/*_s*/summary.csv"), _load_root(R5, "E1H/*/*_s*/summary.csv")],
                   ignore_index=True)
    tab_horizon(e1, eh, out)
    horizon_macros()
    ensk_macros(e1, _load_root(R5, "ENSK/*/*_s*/summary.csv"))
    selr = _load_root(R3, "SEL_reserve/*/summary.csv")
    if not selr.empty:
        selr_ens = pd.concat([_load_root(R3, "SEL_reserve_ens/*/summary.csv"),
                              _load_root(R4, "SEL_reserve_ens/*/summary.csv")], ignore_index=True)
        tab_reserve(selr, selr_ens, e1r, e1, out)
    tm = _load_root(R3, "TIMING/*/summary.csv")
    decision_macros(tm if not tm.empty else e1)
    training_macros()
    training_macros_r10()
    fig_training(figdir)
    req = load_requests("E1/*/*_s*/requests.csv.gz")
    figures(e1, req, figdir)
    # ranges over the three networks for the abstract (relative to Greedy-Latency)
    for what, key in (("Pow", "PowAbsGL"), ("Acc", "AccAbsGL")):
        vals = [MACROS.get(f"res{t}GNNE{key}") for t in ("Fog", "Nobel", "Geant")]
        if all(v is not None for v in vals):
            num = sorted(vals, key=float)
            mac(f"resAbsGL{what}Min", num[0])
            mac(f"resAbsGL{what}Max", num[-1])
    # p-value registry and sanity check: no exact p below 2 / 2**n
    pt = pd.DataFrame(PTESTS)
    pt.to_csv(out / "pvalues.csv", index=False)
    bad = pt[(pt.method == "exact") & (pt.p < 2.0 / 2.0 ** pt.n - 1e-15)]
    if not bad.empty:
        raise SystemExit(f"p-values below the exact minimum:\n{bad}")
    for k, v in list(MACROS.items()):
        if k.endswith("P") and (v == "$<$0.001" or re.fullmatch(r"[01]\.\d{3}", v) or v == "--"):
            MACROS[k + "t"] = "<0.001" if v == "$<$0.001" else ("=" + v if v != "--" else "=\\text{--}")
    (out / "macros_r10.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(MACROS.items())))
    (out / "macros_r10.json").write_text(json.dumps(MACROS, indent=1, ensure_ascii=False))
    print(f"{len(MACROS)} macros, {len(pt)} tests, tables in {out}")


if __name__ == "__main__":
    main()
