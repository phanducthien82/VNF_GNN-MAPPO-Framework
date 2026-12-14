#!/usr/bin/env python3
"""R10 experiments. Writes jobs_r10_train.txt and jobs_r10_eval.txt (run with scripts/jobq.py).

E-A  Retraining for the power model (IoT fog network). The submitted protocol and budget, ten seeds, with the
     cloud power per vCPU set to 4.5, 3 and 6 W instead of 9 W (GNN-MAPPO-RT). Evaluated on the traces of the
     sensitivity study (results_v4/SENS: trace seeds 0-4, loads 0.75, 1, 1.25), where the eleven rules of the
     family were already run under the same settings.
E-B  Horizon on GEANT. Every submitted GEANT seed is trained for a further 1.5e5 steps with the submitted
     protocol, from its selected checkpoint and its own final multiplier, with gamma = 0.99 (GNN-MAPPO-C, the
     control for the extra training) and gamma = 0.999 (GNN-MAPPO-H, a horizon of about 1000 decisions instead
     of 100). Evaluated on the GEANT test traces (ten seeds, five loads) as single seeds and as ensembles.
E-D  Ensemble size (IoT fog network): disjoint subsets of the ten submitted seeds, K = 3 (three subsets) and
     K = 5 (two subsets), on the test traces of the main benchmark.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = "--shield --protect-sla --sla-impact --warmup-holdings 2"
LOADS5 = "0.5 0.75 1.0 1.25 1.5"
LOADS3 = "0.75 1.0 1.25"
FOG = "--topo fog --topo-seed 1"
GEANT = "--topo real:geant2012"
BASE = "--encoder gine --lagrangian 0.98 --beta 10 --eta 0"

train, ev = [], []

# ---- E-A: retraining for the cloud power (order: 4.5 W, 3 W first; 6 W last) ----
CLOUD = ["4.5", "3", "6"]
for c in CLOUD[:2]:
    for s in range(10):
        out = f"runs_v5/fog_c{c}/GNN_s{s}"
        train.append((f"T_RT_c{c}_s{s}", f"{out}/last.pt",
                      f"python3 scripts/run.py train {FOG} {BASE} --seed {s} --cloud-w-per-vcpu {c} --out {out}"))

# ---- E-B: horizon on GEANT (H first, then the control C) ----
for tag, gamma in (("H", "0.999"), ("C", "0.99")):
    for s in range(10):
        src = ROOT / f"runs/real_geant2012/GNN-PPO_s{s}"
        lam = float(pd.read_csv(src / "train_log.csv")["lambda"].iloc[-1])
        out = f"runs_v5/real_geant2012/GNN-{tag}_s{s}"
        train.append((f"T_{tag}_geant_s{s}", f"{out}/last.pt",
                      f"python3 scripts/run.py train {GEANT} {BASE} --seed {s} --gamma {gamma} "
                      f"--init-from runs/real_geant2012/GNN-PPO_s{s}/best.pt --lambda-init {lam:.3f} "
                      f"--lr 1.5e-4 --steps 150000 --out {out}"))

for c in CLOUD[2:]:
    for s in range(10):
        out = f"runs_v5/fog_c{c}/GNN_s{s}"
        train.append((f"T_RT_c{c}_s{s}", f"{out}/last.pt",
                      f"python3 scripts/run.py train {FOG} {BASE} --seed {s} --cloud-w-per-vcpu {c} --out {out}"))

# ---- evaluation of E-A ----
for c in CLOUD:
    done = f"runs_v5/DONE_RT_c{c}"
    for s in range(5):
        o = f"results_v5/SENSRT/cloud{c}"
        ev.append((f"SENSRT_c{c}_rl_s{s}", f"{o}/rl_s{s}/summary.csv",
                   f"python3 scripts/run.py bench {FOG} {EVAL} --cloud-w-per-vcpu {c} --loads {LOADS3} --seeds {s} "
                   f"--heuristics none --rl 'GNN-MAPPO-RT=runs_v5/fog_c{c}/GNN_s{{seed}}' --out {o}/rl_s{s}",
                   f"runs_v5/fog_c{c}/GNN_s{s}/last.pt"))
        ev.append((f"SENSRT_c{c}_ens_s{s}", f"{o}/ens_s{s}/summary.csv",
                   f"python3 scripts/run.py bench {FOG} {EVAL} --cloud-w-per-vcpu {c} --loads {LOADS3} --seeds {s} "
                   f"--heuristics none --rl 'GNN-MAPPO-RT-E=ens:runs_v5/fog_c{c}/GNN_s*' --out {o}/ens_s{s}", done))

# ---- evaluation of E-B ----
for tag in ("H", "C"):
    done = f"runs_v5/DONE_{tag}_geant"
    o = f"results_v5/E1{tag}/real_geant2012"
    for s in range(10):
        ev.append((f"E1{tag}_geant_rl_s{s}", f"{o}/rl_s{s}/summary.csv",
                   f"python3 scripts/run.py bench {GEANT} {EVAL} --loads {LOADS5} --seeds {s} --heuristics none "
                   f"--rl 'GNN-MAPPO-{tag}=runs_v5/real_geant2012/GNN-{tag}_s{{seed}}' --out {o}/rl_s{s}",
                   f"runs_v5/real_geant2012/GNN-{tag}_s{s}/last.pt"))
        ev.append((f"E1{tag}_geant_ens_s{s}", f"{o}/ens_s{s}/summary.csv",
                   f"python3 scripts/run.py bench {GEANT} {EVAL} --loads {LOADS5} --seeds {s} --heuristics none "
                   f"--rl 'GNN-MAPPO-{tag}-E=ens:runs_v5/real_geant2012/GNN-{tag}_s*' --out {o}/ens_s{s}", done))

# ---- E-D: ensemble size (no training needed; last in the evaluation queue, so that
# the evaluations of new checkpoints start as soon as these are written) ----
SUBSETS = {"K3a": "[0-2]", "K3b": "[3-5]", "K3c": "[6-8]", "K5a": "[0-4]", "K5b": "[5-9]"}
for s in range(10):
    for tag, pat in SUBSETS.items():
        o = f"results_v5/ENSK/fog/{tag}_s{s}"
        ev.append((f"ENSK_{tag}_s{s}", f"{o}/summary.csv",
                   f"python3 scripts/run.py bench {FOG} {EVAL} --loads {LOADS5} --seeds {s} --heuristics none "
                   f"--rl 'GNN-MAPPO-{tag}-E=ens:runs/fog/GNN-PPO_s{pat}' --out {o}"))

(ROOT / "jobs_r10_train.txt").write_text("\n".join("\t".join(j) for j in train) + "\n")
(ROOT / "jobs_r10_eval.txt").write_text("\n".join("\t".join(j) for j in ev) + "\n")
print(len(train), "train jobs,", len(ev), "eval jobs")
