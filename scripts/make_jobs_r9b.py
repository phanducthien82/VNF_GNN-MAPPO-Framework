#!/usr/bin/env python3
"""R9, second batch: fine-tuning of the submitted checkpoints in the deployment setting (GNN-MAPPO-PF).

Each submitted seed (runs/<topo>/GNN-PPO_s<k>/best.pt) is trained for a further 1.5e5 steps with protection
and shield in every rollout, as one continuing task, with validation after a two-holding-time warm-up -- the
protocol of GNN-MAPPO-P -- starting from its own weights and from its own final Lagrange multiplier.
Writes jobs_r9b_train.txt and jobs_r9b_eval.txt.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOPOS = {"fog": "--topo fog --topo-seed 1", "real_nobel_germany": "--topo real:nobel_germany",
         "real_geant2012": "--topo real:geant2012"}
LOADS5 = "0.5 0.75 1.0 1.25 1.5"
EVAL = "--shield --protect-sla --sla-impact --warmup-holdings 2"

train, ev = [], []
for topo, targ in TOPOS.items():
    for s in range(10):
        src = ROOT / f"runs/{topo}/GNN-PPO_s{s}"
        lam = float(pd.read_csv(src / "train_log.csv")["lambda"].iloc[-1])
        out = f"runs_v4/{topo}/GNN-PF_s{s}"
        train.append((f"T_PF_{topo}_s{s}", f"{out}/last.pt",
                      f"python3 scripts/run.py train {targ} --encoder gine --lagrangian 0.98 --beta 10 --eta 0 "
                      f"--seed {s} --shield --protect-sla --continuing --val-warmup-holdings 2 "
                      f"--init-from runs/{topo}/GNN-PPO_s{s}/best.pt --lambda-init {lam:.3f} --lr 1.5e-4 "
                      f"--steps 150000 --out {out}"))
    done = f"runs_v4/DONE_PF_{topo}"
    for s in range(10):
        o = f"results_v4/E1PF/{topo}"
        ev.append((f"E1PF_{topo}_rl_s{s}", f"{o}/rl_s{s}/summary.csv",
                   f"python3 scripts/run.py bench {targ} {EVAL} --loads {LOADS5} --seeds {s} --heuristics none "
                   f"--rl 'GNN-MAPPO-PF=runs_v4/{topo}/GNN-PF_s{{seed}}' --out {o}/rl_s{s}", done))
        ev.append((f"E1PF_{topo}_ens_s{s}", f"{o}/ens_s{s}/summary.csv",
                   f"python3 scripts/run.py bench {targ} {EVAL} --loads {LOADS5} --seeds {s} --heuristics none "
                   f"--rl 'GNN-MAPPO-PF-E=ens:runs_v4/{topo}/GNN-PF_s*' --out {o}/ens_s{s}", done))

(ROOT / "jobs_r9b_train.txt").write_text("\n".join("\t".join(j) for j in train) + "\n")
(ROOT / "jobs_r9b_eval.txt").write_text("\n".join("\t".join(j) for j in ev) + "\n")
print(len(train), "train jobs,", len(ev), "eval jobs")
