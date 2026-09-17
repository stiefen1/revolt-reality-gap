# CLAUDE.md — revolt-reality-gap

Read this first. It is the map of the project for anyone (human or Claude session) picking it up. Kept current by
whoever changes the setup; last updated 2026-09-15.

## What this is

Oliver Hole Ekelund's specialization project (NTNU TTK4550, 15 ECTS, autumn 2026; supervisors Tor Arne Johansen
and Stephen Monnet; partners DNV and Kongsberg Maritime). Goal: train a reinforcement-learning policy (SAC) for
trajectory tracking of DNV's model-scale autonomous vessel *ReVolt* and make it robust to the reality gap with
**domain randomization** (DR). Two fellow students do domain adaptation (Syvert, branch `syvertkt`) and robust
adversarial RL; the three methods are compared on a shared evaluation arena. Deployment on the real vessel is the
master's thesis, not this project. Report deadline 16 Dec 2026, code freeze 22 Nov; milestones in Obsidian.

Language: talk to Oliver in Norwegian; code, commits and docs in English. Never write `$...$` math in chat (it
does not render); LaTeX only inside Obsidian notes.

## Repository layout

```
configs/            train_local.yaml (laptop), train_cluster*.yaml (IDUN), base.yaml, eval/ (scenario suites)
src/rl/             env.py (Gymnasium env TrajTrackingEnv), train.py, wrapper.py (observation/action mapping), configs.py
src/vessel/         navigation.py (EKF wrapper), state_estimator.py, nmpc.py (NMPC baseline), guidance.py
src/eval/           forces.py (force decomposition), recorder.py (one .npz per episode)
src/utils/          configs.py (yaml merge/overrides), node.py (min/max sampling), provenance.py (git/SLURM info)
scripts/            evaluate.py, registry.py, view_episode.py (pygame), watch_policy.py, launch_slurm.py, find_model.py
tests/              pytest regression tests (run before every push: python -m pytest tests -q)
docs/EVALUATION.md  how evaluation, sweeps, manifests, recordings and the viewer fit together
submodules/         PythonVehicleSimulator (Fossen's simulator, ReVolt model in vehicles/revolt3.py), stable-baselines3-mpc
models/ checkpoints/ runs/ sweeps/ tb_logs/   generated, git-ignored
```

Conda env `revolt-reality-gap` (`env.yml`; local python at
`/opt/homebrew/Caskroom/miniforge/base/envs/revolt-reality-gap/bin/python`). Submodules are installed editable.
The repo lives at `~/Code/revolt-reality-gap` (moved out of iCloud on 14.09 — never put it back under `~/Documents`).

## How the environment works (the facts you need)

- 3-DOF vessel model (surge, sway, yaw), 18-element state: `[N, E, D, roll, pitch, yaw, u, v, w, p, q, r,
  alpha1..3, n1..3]`; alphas are azimuth angles, n propeller speeds. `dp_mode: false` → only the two stern
  thrusters are active (4 actions in [-1, 1]: 2 angles, 2 speeds). Propellers cannot reverse (f_min = 0).
- One env step = `action_repeat` (5) × `dt` (0.2 s) = 1 s; episode = 500 steps, never terminates early.
- Observation (15, alphabetical): azimuth_angles, rel_current_uv, rel_target(2), rel_yaw(2), speed_error(2),
  thruster_speeds, uvr. Built from the **EKF estimate**, not the true state. The two "waypoints" are the
  projection of the vessel on the path and a point 3·V_des m ahead — moving targets, never reached.
- Reward per step = mu_path·exp(-λ_path·d)·(1 + mu_speed·exp(-λ_speed·e_v)·(1 + mu_power·exp(-λ_power·p))),
  max 15 (7500/episode). λ_path = 0.2 is soft: 1 m offset costs 18 %. Target speed is drawn per path segment in
  0.1–1.0 m/s; ~0.85 m/s is the physical max, so 1.0 is unreachable (open question to Stephen).
- Per episode one seed (from `np_random`, or `reset(seed=X)`) drives scenario, path, initial state, sensor
  noise, wind and current. Wind/current: one main direction/strength per episode + Ornstein-Uhlenbeck drift.
- DR: optional `odm.vessel.{hull, HydrodynamicParameters, actuators}` ranges are sampled per episode into the
  vessel; `build_vessel_params` rejects a non-dissipative damping matrix and unknown keys.
  `odm.vessel.propeller_effectiveness` ({min, max}, scalar or per thruster) scales theta[3:6] per episode. **The EKF and the NMPC
  always keep the nominal model** — that mismatch is the point. Actuator faults/effectiveness come through
  `theta` (`fault_params`, indices 3:6). Lateral centre of mass is not representable in this model.
- `odm.vessel.initial_state: random | rest` (default random: random heading and velocity ±1 m/s).

## Tools and commands

```bash
python -m src.rl.train -c configs/train_local.yaml            # local training (writes manifest.json next to the model)
python -m scripts.launch_slurm -c configs/<cluster>.yaml --dry-run | --submit     # IDUN; one sweeps/<job>_<ts>/ per submission
python -m scripts.evaluate --model <zip> --suite selection [--config ...] [--start rest]   # fixed scenario suites -> runs/eval/
python -m scripts.evaluate --controller nmpc --config configs/train_local.yaml --suite propeller_fault
python -m scripts.registry [--root <mounted idun copy>] --suite selection             # one table over all runs
python -m scripts.view_episode a.npz [b.npz] [--save x.gif]   # pygame replay of recordings; the only place pygame is imported
python -m scripts.watch_policy [--model ..] [--config ..] [--seed 0]   # live matplotlib view of a policy
python -m pytest tests -q
```

Suites (`configs/eval/`): nominal, damping_sweep, mass_sweep, propeller_fault, weather, actuator_lag,
**selection** (use to choose), **holdout** (other values + a combined fault; report once at the end, never select on
it). Seeds ≥ 900000, paired across scenarios (`base_seed + episode`). **Protocol since 17.09:** start at rest
(`--start rest` default), tracking metrics after a 30 s settling window (`--settle`), 10 episodes per scenario,
std with ddof = 1. `recovery_cte_max` and `*_full` keep the transient. Earlier numbers are not comparable.
Metrics: cte_rms/max/p95, speed_err_rms, energy, progress_m, lost_path (>5 m), est_err_rms_m, return.
`evaluate.py` and `watch_policy.py` load the yaml saved next to the model by default — that freezes the
*training* config (e.g. old weather amplitudes); pass `--config` to evaluate in the current environment.
The evaluator strips the vessel DR ranges from that config, so DR models are evaluated on the nominal vessel
unless a scenario overrides a parameter (fixed 16.09; earlier `nominal`/`selection` numbers for DR models are not).

## Experiments and results discipline

- One note per experiment in Obsidian `Prosjektoppgave/Eksperimenter/E<nn> - <title>.md` (template `_mal.md`),
  index in `Eksperimentlogg.md`: hypothesis → change and why → result (mean ± std over seeds vs baseline) →
  conclusion/next step. Create it **before** submitting; put `experiment: {id, hypothesis, obsidian}` in the
  training config (lands in manifest.json and the registry; the launcher warns on --submit without it).
- ≥ 3 seeds per variant, 5 for the baseline. Two runs of the same config differed as much as a real effect
  (models A/B, 14.09). Never call something better from one seed.
- Keep hyperparameters fixed while varying DR ranges; one change per experiment.
- Reward changes invalidate `ep_rew_mean` comparisons and all earlier models; compare task metrics only.
- Models trained before 14.09 are incompatible (observation indices changed).

## IDUN (NTNU HPC)

`ssh idun` (config in ~/.ssh; use `ssh -A` for GitHub access from the cluster). Repo at `~/revolt-reality-gap`
on IDUN, same branch, conda env built there. Use account `share-ie-idi`, QOS `high` (20 GPUs/user; `normal`
allows 1). **No computation on login nodes** — tests via `srun -p short --cpus-per-task=4 --time=00:10:00 ...`.
Nothing on IDUN is backed up: rsync `models/`, `runs/eval/`, `sweeps/` home. Rules note: Obsidian
`IDUN - regler og praksis`. The PythonVehicleSimulator submodule commits live on Oliver's fork
(`olli1324/PythonVehicleSimulator`, remote `fork`) until Stephen grants push access to `stiefen1`.

## Git rules

- Work on `oliver/domain-randomization` (main repo and submodule). Never commit to master. Never push without
  being asked. **No `Co-Authored-By: Claude` or other Claude attribution in commits or PRs.**
- `src/rl/load_and_test.py` carries a local model path — do not commit it.
- Never delete paths chosen by a heuristic (newest folder, glob); on 14.09 that deleted a trained model.

## Known issues and open questions

Full list with evidence: Obsidian `Backlog.md`. Highlights: the NMPC baseline stalls (zero thrust) from
random initial states and at low target speeds — compare with `--start rest`, and tune before any RL-vs-NMPC
claim; target speed exceeds the physical max; the policy steers like a tank (azimuths ≈ 0, differential thrust)
because the energy term penalises azimuth changes; `nmpc_tracking.py` crashes on its last two plots (no diagnosis
module); `vessel.py` eta/nu setters are no-ops.

## Obsidian vault (`~/Documents/Obsidian Vault/Prosjektoppgave/`)

Backlog, Plan - Domain randomization, Plan - Evalueringsplattform, Plan - 2D-simulator og visualisering,
Guide - Trening og testing, Eksperimentlogg + Eksperimenter/, Nattrapport 14.09, Resultater 15.09,
IDUN - regler og praksis, Begreper/ (Fossen notation), Papers/ (Batista 2025), Kilder/Fossen 2021 (slides).

## State on 2026-09-16 (evening)

E02 baseline (5 seeds × 3e6, no DR): nominal RMS 0.30 ± 0.01 m, selection 0.58 ± 0.03 m, seed spread ±0.03 m —
effects above ~0.1 m on selection are real. **N_r range sweep done** (E03b ±25 %, E03 ±50 %, E03c 0.4–1.2×,
E03d ±75 %; 3 seeds each): robustness is gained only inside the training range (±25 % does nothing at N_r ×0.5;
only ±75 % survives ×0.25), and the nominal cost follows the lower bound (+0.06 / +0.10 / +0.24 / +0.35 m,
nominal vessel in evaluation after the 16.09 evaluator fix). ±50 % also beats the baseline on `selection` (0.52 vs 0.58).
**Working point for N_r: ±50 %** (`configs/train_cluster_dr_Nr50.yaml`). N_r is finished — do not refine
further. Inertia is not a problem: E02 on `mass_sweep` (0.7–1.5× mass, Iz follows) is flat at 0.26–0.43 m, 0 % lost,
so inertia DR is low priority (added mass alone untested; note `N_v_dot` in the model is really N_r_dot). Figure: Obsidian `Vedlegg/E03_Nr_range_sweep.png`; sweep conclusion at the end of `Eksperimenter/E03`.
Results synced to `~/Code/idun_sync/` (`registry --root ~/Code/idun_sync`). A 3e6 run takes ~2 h 20 min on
IDUN plus ~1 h post-eval; nine tasks ran in parallel on `share-ie-idi`/`high`.
One-parameter DR done 16.09 (3 seeds each, figure `Vedlegg/E05-E07_one_parameter_DR.png`): E05 T_n 0.5–3 s is
identical to E02 everywhere (baseline insensitive to actuator lag; DR on an insensitive parameter is free and
useless). E06 propeller effectiveness 0.5–1.0: eff_50 0.71 → 0.39 m, eff_30 no lost paths, but nominal 0.43 m and
speed error doubled. E07 wind ≤ 10 m/s / current ≤ 0.3: RMS halved at 8–12 m/s for 0.04 m nominal, still 33–44 %
lost at 10–12 m/s (likely physical limit). `lost_path` counts the initial transient (Backlog).
Next: E10 combined DR (N_r ±50 %, eff, weather), E06b eff 0.6–1.0, E04 (λ_path) on baseline and DR. Ask Stephen/DNV how
uncertain N_r really is (Backlog). Reference local model: `models/SAC/2026_09_14_09_08_52/fixed_env_1e6.zip`.
