# vnfplace: energy-aware online VNF placement for IoT service chains

Code and data of the paper

> Duc-Thien Phan, Kenli Li and Hoang-Tu Nguyen, "Energy-Aware Online VNF Placement for IoT Service
> Chains in Edge-Fog-Cloud Networks via Shielded Constrained Deep Reinforcement Learning",
> revised manuscript COMCOM-D-26-04587, submitted to *Computer Communications*, December 2026.

This repository holds the simulator, the training and benchmark code, the job list of every
experiment and the script that generates every table, figure and number of the paper. The trained
policies with their training logs and the benchmark results are attached to the release `r10`
(see [Data](#data)). The physical model, the feasibility layer and the evaluation protocol are
identical for every method.

The earlier R6 experiment (`r6_unified_experiment_full.py`), which this repository held before the
revision, is kept under the tag `r6`.

## What is modelled

| Aspect | Model |
|---|---|
| Substrate | Synthetic IoT edge/fog/cloud continuum (`fog`, `fog:<edge>x<fog>`) or real backbones from SNDlib / Internet Topology Zoo with geographic link lengths (`real:abilene`, `real:nobel_germany`, `real:janos_us`, `real:geant2012`, `real:germany50`, `real:uninett2011`) |
| Hardware | Heterogeneous node classes (Raspberry Pi 4, Jetson, NUC, 1U fog server, cloud DC) with vCPU, RAM, relative speed, idle/max power (`vnfplace/catalog.py`) |
| Services | Five IoT service classes (industrial control, video analytics, e-health, smart metering, AR offload) with SFC templates of length 3-5 over ten VNF types, per-class bandwidth and latency SLA |
| Traffic | Poisson arrivals, exponential holding times, offered load defined on edge+fog CPU |
| Latency | Shortest-delay routing (propagation 5 us/km + switching + serialisation) + load-dependent processing delay `proc / speed / (1 - u)` |
| Energy | Linear server power with sleep for idle nodes, always-on cloud, per-bit link energy; exact time integral between events |
| Feasibility | Chain-order placement; sound mask (CPU <= u_max, RAM, path bandwidth, latency lower bound, exact last step); optional completion oracle (`lookahead`) |

## Methods

* Heuristics: Random, First-Fit, Best-Fit, Least-Loaded, Greedy-Latency, Greedy-Energy and the
  weighted family Greedy-Mix:w (`baselines.py`)
* Per-request optimum: CP-SAT model with exact verification and no-good cuts (`ilp.py`)
* Learned: PPO with a graph encoder (`mlp`, `gcn`, `gine`, `gatv2`), shared or per-position actor heads,
  centralised critic, optional PPO-Lagrangian acceptance constraint (`policy.py`, `ppo.py`);
  DQN-Lagrangian with the same network, mask, shield and constraint (`--learner dqn`)
* Deployment rule: `ens:<glob>` averages the action distributions of several trained
  seeds over the feasible set (seed ensemble)
* Feasibility for every method: sound mask, lazy completion shield (`--shield`),
  protection of running services (`--protect-sla`) and optional capacity reservation
  for latency-critical classes (`--reserve R`)

## Data

The release `r10` on the [Releases](../../releases) page holds 15 independent archives (about
270 MB). Unzip all of them in the repository root:

| Archive | Content |
|---|---|
| `results_R10_summaries.zip` | `summary.csv`, `bench_args.json` and `infrastructure.json` of every benchmark run (`results_v3/`, `results_v4/`, `results_v5/`) and the queue logs of the R10 experiments (`logs/`) |
| `results_R10_requests_part1.zip` ... `part4.zip` | per-request logs of the main benchmark on the IoT fog network (`results_v4/E1/fog/*/requests.csv.gz`) |
| `checkpoints_R10_part1.zip` ... `part10.zip` | every trained policy that the paper evaluates, with its `config.json` and its training log `train_log.csv` (`runs/`, `runs_v21/`, `runs_v3/`, `runs_v4/`, `runs_v5/`); `best.pt` is the checkpoint selected on validation traces and the one every benchmark loads |

```bash
for z in /path/to/downloads/*.zip; do unzip -o -q "$z"; done                      # Linux, macOS
```

```powershell
Get-ChildItem C:\path\to\downloads\*.zip | ForEach-Object { Expand-Archive $_ -DestinationPath . -Force }   # Windows
```

## Reproducing the paper

```bash
pip install -r requirements.txt
python -m pytest -q tests                          # 20 tests
python scripts/make_tables_r10.py --out gen_r10    # after unzipping the release
```

`make_tables_r10.py` reads only the unzipped results and training logs and runs in about half a
minute. It writes the LaTeX tables, the figures and `gen_r10/macros_r10.tex`. Every number in the
text of the revised manuscript and of the response letter is one of these macros, so text, tables
and data cannot drift apart.

## Rerunning the experiments

Every experiment of the paper is a line in one of the `jobs_*.txt` files
(`name <TAB> done-marker <TAB> command`). They run with a resumable queue that skips a job when its
done-marker exists; after unzipping the release every job is therefore marked as done, and a job
runs again once its result or run folder is deleted.

```bash
# submitted version (R8)
python scripts/jobq.py jobs_r8_train.txt --workers 8    # extra training (DQN, fixed weights)
python scripts/jobq.py jobs_r8_eval.txt  --workers 8    # selection traces and test benchmarks
python scripts/jobq.py jobs_e1r.txt      --workers 8    # GEANT with capacity reservation
python scripts/jobq.py jobs_timing.txt   --workers 1    # decision time on an idle core
# revisions: training files first, then evaluation files
python scripts/jobq.py jobs_r10_train.txt --workers 8
python scripts/jobq.py jobs_r10_eval.txt  --workers 8
```

The experiments added in the revisions are listed in `jobs_r9*.txt` (written by
`scripts/make_jobs_r9.py` and `scripts/make_jobs_r9b.py`) and in `jobs_r10_train.txt` and
`jobs_r10_eval.txt` (written by `scripts/make_jobs_r10.py`): ten seeds for every learned
baseline, training consistent with deployment (GNN-MAPPO-P, GNN-MAPPO-PF), the event-integrated
energy reward (GNN-MAPPO-I), the sensitivity to the power model, retraining for other cloud
powers (GNN-MAPPO-RT), further training on GEANT with gamma = 0.99 and 0.999 (GNN-MAPPO-C,
GNN-MAPPO-H) and ensembles of three and five seeds. `bash scripts/sentinels_r10.sh` lets the R10
ensemble evaluations start as soon as all ten seeds of a group are trained. Results are written to
`results_v3/`, `results_v4/` and `results_v5/`, checkpoints to `runs/`, `runs_v3/`, `runs_v4/` and
`runs_v5/`.

All evaluations use the protected protocol
`--shield --protect-sla --sla-impact --warmup-holdings 2`. Selection traces use
`--trace-base 7500000` and never overlap the test traces. The ensemble of ten seeds is
evaluated with `--rl 'GNN-MAPPO-E=ens:runs/<topo>/GNN-PPO_s*'`. The reservation-aware
policies on GEANT (`runs_v21/`) are fine-tuned from the base checkpoints:

```bash
python scripts/run.py train --topo real:geant2012 --reserve 0.3 --encoder gine --seed 0 \
    --steps 300000 --lr 1.5e-4 --lambda-init 12 --lagrangian 0.98 --beta 10 --eta 0 \
    --init-from runs/real_geant2012/GNN-PPO_s0/last.pt --out runs_v21/real_geant2012/GNN-C30_s0
```

`scripts/make_tables_r8.py` and `scripts/make_tables_r9.py` are the table scripts of the earlier
versions and are kept for reference.

## Quick start with your own experiments

```bash
# train (one seed)
python scripts/run.py train --topo fog --topo-seed 1 --encoder gine --beta 10 --eta 0 \
    --lagrangian 0.98 --steps 300000 --seed 0 --out runs/fog/gnn_s0

# benchmark everything on identical traces (matched seeds via {seed})
python scripts/run.py bench --topo fog --topo-seed 1 --loads 0.5 0.75 1.0 1.25 1.5 \
    --seeds 0 1 2 3 4 5 6 7 8 9 --ilp --rl "GNN-PPO=runs/fog/gnn_s{seed}" --out results/fog

python scripts/run.py stats --results results/fog --reference GNN-PPO
python scripts/run.py plots --results results/fog
```

## Reproducibility

* Training traces use seeds `1e6*(seed+1)+episode`, validation `5e6+1000*seed+i`,
  test `9e6+1000*seed+100*load`; the three sets never overlap and every method
  sees the same test trace.
* All parameters are written to `config.json` / `bench_args.json` next to the results.
* Topology data: SNDlib (Orlowski et al., Networks 2010) and Internet Topology Zoo
  (Knight et al., IEEE JSAC 2011), exported with `topohub` (MIT licence); the files in
  `vnfplace/data/topologies/` keep the licences of their sources.
