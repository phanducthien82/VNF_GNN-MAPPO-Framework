#!/usr/bin/env python3
"""Job lists of the R9 revision (answers to the reviewers of COMCOM-D-26-04587).

    python scripts/make_jobs_r9.py        # writes jobs_r9_train.txt and jobs_r9_eval.txt
    python scripts/jobq.py jobs_r9_train.txt --workers 3 --claimdir logs/claims_r9
    python scripts/jobq.py jobs_r9_eval.txt  --workers 1 --claimdir logs/claims_r9

Line format: name <TAB> done-marker <TAB> command [<TAB> file the job waits for].
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOPOS = {"fog": "--topo fog --topo-seed 1", "real_nobel_germany": "--topo real:nobel_germany",
         "real_geant2012": "--topo real:geant2012"}
BASE = "--lagrangian 0.98 --beta 10 --eta 0"
PROT = "--shield --protect-sla --sla-impact --warmup-holdings 2"
LOADS5 = "--loads 0.5 0.75 1.0 1.25 1.5"
LOADS3 = "--loads 0.75 1.0 1.25"
S = range(10)


def train_jobs():
    J = []
    # (1) Training consistent with deployment: protection and shield in the rollouts, continuing task
    #     (stationary occupancy, as at deployment), validation after a two-holding-time warm-up.
    for topo in ["fog", "real_geant2012", "real_nobel_germany"]:
        for s in S:
            out = f"runs_v4/{topo}/GNN-P_s{s}"
            J.append((f"T_P_{topo}_s{s}", f"{out}/last.pt",
                      f"python3 scripts/run.py train {TOPOS[topo]} --encoder gine {BASE} --seed {s} "
                      f"--shield --protect-sla --continuing --val-warmup-holdings 2 --out {out}"))
    # (2) Event-integrated energy reward (otherwise identical to the submitted training protocol).
    for s in S:
        out = f"runs_v4/fog/GNN-I_s{s}"
        J.append((f"T_I_fog_s{s}", f"{out}/last.pt",
                  f"python3 scripts/run.py train {TOPOS['fog']} --encoder gine {BASE} --seed {s} "
                  f"--energy-reward integrated --out {out}"))
    # (3) Ten seeds for DQN-Lagrangian and for PPO with fixed weights (equal ensemble sizes).
    for s in [7, 8, 9]:
        out = f"runs_v3/fog/DQN_s{s}"
        J.append((f"T_dqn_fog_s{s}", f"{out}/last.pt",
                  f"python3 scripts/run.py train {TOPOS['fog']} --learner dqn {BASE} --lr 1e-4 --seed {s} --out {out}"))
    for s in range(3, 10):
        for w in [2, 7, 20]:
            out = f"runs_v3/fog/PPO-w{w}_s{s}"
            J.append((f"T_w{w}_fog_s{s}", f"{out}/last.pt",
                      f"python3 scripts/run.py train {TOPOS['fog']} --r-acc {w} --r-rej {w} --beta 10 --eta 0 "
                      f"--seed {s} --out {out}"))
    return J


def bench(topo, loads, seeds, heur, rl, out, extra=""):
    h = " ".join(f"'{x}'" for x in heur) if heur else "none"
    r = (" --rl " + " ".join(f"'{x}'" for x in rl)) if rl else ""
    return (f"python3 scripts/run.py bench {TOPOS[topo]} {PROT} {extra} {loads} --seeds {seeds} "
            f"--heuristics {h}{r} --out {out}").replace("  ", " ")


def sentinel(group):
    """File written by scripts/sentinels_r9.sh once every seed of a training group has finished."""
    return f"runs_v4/DONE_{group}"


HEUR = ["Greedy-Latency", "Greedy-Energy", "Least-Loaded", "Best-Fit"]
MIX = ["Greedy-Mix:0.1", "Greedy-Mix:0.3", "Greedy-Mix:1", "Greedy-Mix:3"]
MIXD = ["Greedy-Mix:0.03", "Greedy-Mix:0.2", "Greedy-Mix:0.5", "Greedy-Mix:2", "Greedy-Mix:10"]
TS = ["TS[Greedy-Energy;Greedy-Latency;0.5]", "TS[Greedy-Energy;Greedy-Mix:0.3;0.5]",
      "TS[Greedy-Mix:0.3;Greedy-Mix:1;0.5]", "TS[Greedy-Mix:1;Greedy-Latency;0.5]",
      "TS[Greedy-Mix:0.1;Greedy-Mix:3;0.5]"]
SENS = {"cloud6": "--cloud-w-per-vcpu 6", "cloud4.5": "--cloud-w-per-vcpu 4.5", "cloud3": "--cloud-w-per-vcpu 3",
        "cloudspeed2": "--cloud-speed 2.0", "sleep0.1": "--sleep-frac 0.1", "sleep0.3": "--sleep-frac 0.3"}


def eval_jobs():
    J = []
    rlpath = {t: f"runs/{t}" for t in TOPOS}
    # (A) Main benchmark again, with the shield and ILP instrumentation (identical decisions).
    for s in S:
        for topo in TOPOS:
            o = f"results_v4/E1/{topo}"
            J.append((f"E1_{topo}_heur_s{s}", f"{o}/heur_s{s}/summary.csv", bench(topo, LOADS5, s, HEUR, None, f"{o}/heur_s{s}")))
            J.append((f"E1_{topo}_mix_s{s}", f"{o}/mix_s{s}/summary.csv", bench(topo, LOADS5, s, MIX, None, f"{o}/mix_s{s}")))
            # (B) denser heuristic family and realised time-sharing mixtures
            J.append((f"E1D_{topo}_s{s}", f"{o}/mixd_s{s}/summary.csv", bench(topo, LOADS5, s, MIXD, None, f"{o}/mixd_s{s}")))
            J.append((f"E1TS_{topo}_s{s}", f"{o}/ts_s{s}/summary.csv", bench(topo, LOADS5, s, TS, None, f"{o}/ts_s{s}")))
            J.append((f"E1_{topo}_rl_s{s}", f"{o}/rl_s{s}/summary.csv",
                      bench(topo, LOADS5, s, None, [f"GNN-MAPPO={rlpath[topo]}/GNN-PPO_s{{seed}}",
                                                    f"MLP-MAPPO={rlpath[topo]}/MLP-PPO_s{{seed}}"], f"{o}/rl_s{s}")))
    for s in S:
        for topo in TOPOS:
            o = f"results_v4/E1/{topo}"
            J.append((f"E1_{topo}_ensgnn_s{s}", f"{o}/ensgnn_s{s}/summary.csv",
                      bench(topo, LOADS5, s, None, [f"GNN-MAPPO-E=ens:{rlpath[topo]}/GNN-PPO_s*"], f"{o}/ensgnn_s{s}")))
        o = "results_v4/E1/fog"
        J.append((f"E1_fog_ensmlp_s{s}", f"{o}/ensmlp_s{s}/summary.csv",
                  bench("fog", LOADS5, s, None, ["MLP-MAPPO-E=ens:runs/fog/MLP-PPO_s*"], f"{o}/ensmlp_s{s}")))
    # (D) per-request CP-SAT with solver-status accounting
    for topo, seeds in [("fog", S), ("real_nobel_germany", S)]:
        for s in seeds:
            o = f"results_v4/E1_ilp/{topo}/s{s}"
            J.append((f"ILP_{topo}_s{s}", f"{o}/summary.csv", bench(topo, LOADS3, s, None, None, o, "--ilp")))
    # (C) ablation ensembles on all thirty traces
    for v in ["GCN-PPO", "GATv2-PPO", "GNN-basicfeat", "GCN-basicfeat-sep", "GNN-resmask"]:
        for s in S:
            o = f"results_v4/E5_ablation_ens/{v}_s{s}"
            J.append((f"ABL_{v}_s{s}", f"{o}/summary.csv", bench("fog", LOADS3, s, None, [f"{v}-E=ens:runs/fog/{v}_s*"], o)))
    # (E) sensitivity of the IoT fog results to the power and speed parameters
    for k, extra in SENS.items():
        for s in range(5):
            o = f"results_v4/SENS/{k}/s{s}"
            J.append((f"SENS_{k}_s{s}", f"{o}/summary.csv",
                      bench("fog", LOADS3, s, HEUR + MIX, ["GNN-MAPPO-E=ens:runs/fog/GNN-PPO_s*"], o, extra)))
    # (F, G, H) new policies, once their training group has finished
    for topo in TOPOS:
        for s in S:
            o = f"results_v4/E1P/{topo}"
            J.append((f"E1P_{topo}_rl_s{s}", f"{o}/rl_s{s}/summary.csv",
                      bench(topo, LOADS5, s, None, [f"GNN-MAPPO-P=runs_v4/{topo}/GNN-P_s{{seed}}"], f"{o}/rl_s{s}"),
                      sentinel(f"P_{topo}")))
            J.append((f"E1P_{topo}_ens_s{s}", f"{o}/ens_s{s}/summary.csv",
                      bench(topo, LOADS5, s, None, [f"GNN-MAPPO-P-E=ens:runs_v4/{topo}/GNN-P_s*"], f"{o}/ens_s{s}"),
                      sentinel(f"P_{topo}")))
    for s in S:
        o = "results_v4/E1I/fog"
        J.append((f"E1I_rl_s{s}", f"{o}/rl_s{s}/summary.csv",
                  bench("fog", LOADS5, s, None, ["GNN-MAPPO-I=runs_v4/fog/GNN-I_s{seed}"], f"{o}/rl_s{s}"), sentinel("I_fog")))
        J.append((f"E1I_ens_s{s}", f"{o}/ens_s{s}/summary.csv",
                  bench("fog", LOADS5, s, None, ["GNN-MAPPO-I-E=ens:runs_v4/fog/GNN-I_s*"], f"{o}/ens_s{s}"), sentinel("I_fog")))
        o = "results_v4/E1/fog"
        J.append((f"E1_fog_dqn_s{s}", f"{o}/dqn_s{s}/summary.csv",
                  bench("fog", LOADS5, s, None, ["DQN-Lagrangian=runs_v3/fog/DQN_s{seed}"], f"{o}/dqn_s{s}"), sentinel("DQN")))
        J.append((f"E1_fog_ensdqn_s{s}", f"{o}/ensdqn_s{s}/summary.csv",
                  bench("fog", LOADS5, s, None, ["DQN-Lagrangian-E=ens:runs_v3/fog/DQN_s*"], f"{o}/ensdqn_s{s}"), sentinel("DQN")))
        for w in [2, 7, 20]:
            o = "results_v4/E5_weighted"
            J.append((f"W{w}_s{s}", f"{o}/w{w}_s{s}/summary.csv",
                      bench("fog", LOADS5, s, None, [f"PPO-w{w}=runs_v3/fog/PPO-w{w}_s{{seed}}"], f"{o}/w{w}_s{s}"), sentinel(f"W{w}")))
            J.append((f"W{w}E_s{s}", f"{o}/w{w}e_s{s}/summary.csv",
                      bench("fog", LOADS5, s, None, [f"PPO-w{w}-E=ens:runs_v3/fog/PPO-w{w}_s*"], f"{o}/w{w}e_s{s}"), sentinel(f"W{w}")))
    # (I) GEANT: reservation share as the operator's acceptance knob (selection sweep, then test curve)
    fam = ["Greedy-Latency", "Greedy-Energy"] + MIX
    for r in [0.5, 0.6, 0.7]:
        for s in range(3):
            o = f"results_v4/SEL_reserve_ens/r{r}_s{s}"
            J.append((f"SELR_{r}_s{s}", f"{o}/summary.csv",
                      bench("real_geant2012", LOADS3, s, fam, ["GNN-MAPPO-E=ens:runs/real_geant2012/GNN-PPO_s*"], o,
                            f"--reserve {r} --trace-base 7500000")))
    for r in [0.5, 0.6]:
        for s in S:
            o = f"results_v4/E1R/r{r}_s{s}"
            J.append((f"E1R_{r}_s{s}", f"{o}/summary.csv",
                      bench("real_geant2012", LOADS5, s, fam, ["GNN-MAPPO-E=ens:runs/real_geant2012/GNN-PPO_s*"], o,
                            f"--reserve {r}")))
    # (D') GEANT per-request CP-SAT (slowest jobs last)
    for s in [0, 1]:
        o = f"results_v4/E1_ilp/real_geant2012/s{s}"
        J.append((f"ILP_real_geant2012_s{s}", f"{o}/summary.csv", bench("real_geant2012", LOADS3, s, None, None, o, "--ilp")))
    # (J) what the shield does on its own: policies without the shield (protection on), and a random rule with it
    noshield = "--protect-sla --sla-impact --warmup-holdings 2"
    for s in S:
        o = f"results_v4/E5_noshield_P/s{s}"
        J.append((f"NS_fog_s{s}", f"{o}/summary.csv",
                  f"python3 scripts/run.py bench {TOPOS['fog']} {noshield} {LOADS3} --seeds {s} --heuristics 'Random' "
                  f"--rl 'GNN-MAPPO-E=ens:runs/fog/GNN-PPO_s*' 'GNN-MAPPO-P=runs_v4/fog/GNN-P_s{{seed}}' "
                  f"'GNN-MAPPO-P-E=ens:runs_v4/fog/GNN-P_s*' --out {o}", sentinel("P_fog")))
    for s in S:
        o = f"results_v4/E5_random_shield/s{s}"
        J.append((f"RND_fog_s{s}", f"{o}/summary.csv",
                  f"python3 scripts/run.py bench {TOPOS['fog']} --shield {noshield} {LOADS3} --seeds {s} "
                  f"--heuristics 'Random' 'First-Fit' --out {o}"))
    return J


def main():
    tr = train_jobs()
    (ROOT / "jobs_r9_train.txt").write_text("\n".join("\t".join(j) for j in tr) + "\n")
    ev = eval_jobs()
    (ROOT / "jobs_r9_eval.txt").write_text("\n".join("\t".join(j) for j in ev) + "\n")
    print(len(tr), "training jobs,", len(ev), "evaluation jobs")


if __name__ == "__main__":
    main()
