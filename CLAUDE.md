# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

RL (PPO/SAC via Stable-Baselines3) trajectory tracking for DNV's ReVolt model-scale vessel, studying the sim-to-real "reality gap". The current focus is Robust Adversarial RL (RARL): a protagonist controller trained against an adversary that applies body-frame disturbance forces. The problem formulation is in `Reinforcement_Learning_for_Trajectory_Tracking_of_a_Model_Vessel.pdf`.

## Environment and commands

Conda env `revolt-reality-gap` (`env.yml`). Two git submodules (branch `kristosn`, see `.gitmodules`) are installed editable and are part of the codebase:
- `submodules/PythonVehicleSimulator`: the `python_vehicle_simulator` package (ReVolt3 dynamics, thrusters, wind/current, paths).
- `submodules/stable-baselines3-mpc`: a fork of SB3 that adds `stable_baselines3.rarl.RARL`.

**Branches:** only work on branch `kristosn`, in this repo and in both submodules. Never commit to, check out or push any other branch (`master`, `revolt-reality-gap`, ...). Check `git branch --show-current` in a submodule before changing it.

Run everything from the repo root. `src` modules are run with `python -m`; `scripts/*.py` add the repo root to `sys.path` themselves and can be run directly.

```bash
python -m scripts.nmpc_tracking                                  # smoke test of the install
python -m src.rl.train -c configs/train_ppo_local.yaml           # PPO/SAC (also train_sac_local.yaml)
python -m src.rl.rarl.train_rarl -c configs/rarl/train_ppo_local.yaml
python scripts/evaluate_runs.py --out results/<exp>/nominal --job-ids <id>   # evaluate all runs (see pipeline below)
python scripts/watch_episode.py models/PPO/<run> --episode 3 --save ep.gif   # replay one test episode
python scripts/launch_slurm.py -c configs/train_cluster.yaml --dry-run   # or --submit, on IDUN
```

`scripts/watch_episode.py` replays one episode of `evaluate_runs.py` (same seed and deterministic adversary) as an animation or GIF/MP4. `src/rl/load_and_test.py` and `src/rl/rarl/test_rarl.py` are older single-model checks (useful with `evaluation.render: true`). No results come from them: their adversary acts stochastically, unlike `evaluate_runs.py --adversaries`. `configs/test.yaml` is still the test config for the whole pipeline; only its `model_path`, `adversary_model_path` and `hpc` sections belong to `load_and_test.py`.

There is no test suite, linter or build step.

## Configs

All runs are driven by YAML. A config can name a base with `config.base` (resolved relative to the config, then the cwd), and `src/utils/configs.py:load_config` deep-merges the config over that base. `apply_overrides` applies dot-path overrides such as `env.odm.current.speed.max=0.3`. `scripts/evaluate_runs.py --set` uses these overrides, and so do SLURM array tasks.

`env.odm` (Operational Domain Model) describes the scenario distribution. Any dict with `min`/`max` keys is a distribution node. `src/utils/node.py:sample_node` replaces it with `{"value": ...}` on every reset, so env code reads the `["value"]` key. `env.observation_space` keys are names of `get_<key>` methods on `RLWrapper` (`src/rl/wrapper.py`). The flattened observation is in alphabetical key order, not config order, because gymnasium's `Dict` space sorts its keys (`controller.py` concatenates in sorted order to match). `map_action_to_command` scales actions with the `azimuth_angles` and `thruster_speeds` observation ranges, so those two keys are required.

## Architecture

- `src/rl/env.py:TrajTrackingEnv`: the single-agent gym env (ReVolt3 + NavigationRevolt noise + wind/current + a random piecewise-linear path). The policy commands thruster azimuths and speeds. Used by `src/rl/train.py`.
- `src/rl/rarl/dynamics.py:TrajTrackingDynamics`: a near-copy of that env that also takes an adversary action, scaled by `force_limits` `[surge N, sway N, yaw Nm]`. `src/rl/rarl/rarl_env.py` wraps it in two gym envs, `ProtagonistEnv` and `AdversaryEnv`. Each one embeds the other player as an `OpponentPolicy`. Reward/obs changes usually need to be made in both `env.py` and `dynamics.py`.
- All evaluation, including of plain PPO models, goes through `TrajTrackingDynamics` + `ProtagonistEnv` wrapped in `FlattenObservation` (`scripts/evaluate_runs.py`). Without an adversary `force_limits=[0,0,0]`; with `--adversaries` the limits come from the test config's `force_limits`.
- Sensor noise (`src/vessel/navigation.py`): `measure_states` always draws from the fixed `R_REVOLT`. The sampled `env.odm.navigation.states.noise_covariance` only sets the EKF's assumed `R`, so it does not change the actual noise.
- `src/rl/controller.py`: turns a trained policy into a GNC controller for the simulator. `src/vessel/`: guidance, navigation noise and NMPC baseline. `src/test/arena.py`: a stub.

## Run outputs

Training writes `models/<method>/<run>/` and `checkpoints/<method>/<run>/`. `<method>` is `PPO`, `SAC` or `RARL_PPO`, and `<run>` is `<timestamp>[_task<N>]_seed<N>`. Each run folder holds a saved config and a `run_info.json` with the SLURM array job ID, seed and overrides (RARL runs also record force limits). Evaluation scripts find runs by those `run_info.json` files and filter them with `--job-ids` or `--experiments` (`project.experiment_name`). `load_model_config` locates a model's training config: RARL runs save `train_config.yaml`, while PPO/SAC runs save `<experiment_name>.yaml` next to the model (and in the checkpoint folder, matched to `<name>_<steps>_steps.zip`). RARL saves `round_NNN/{protagonist,adversary}.zip` after every round. `models/`, `checkpoints/`, `tb_logs/`, `results/`, `plots/` and `archive/` are git-ignored.

`launch_slurm.py` generates an sbatch script from the config's `hpc` section. `hpc.array` sweeps `params` (`cartesian` or `one_at_a_time`) × `seeds` and writes `combinations.json`, and each task applies its combination as overrides. `${section.key}` placeholders in `hpc.launcher.command` are filled in from the config.

## Evaluation and plotting pipeline

1. `scripts/evaluate_runs.py --out results/<exp>/<cond>`: fixed-seed test episodes from `configs/test.yaml`, run in parallel, with resumable per-run step CSVs. It writes `episodes.csv`, `summary_models.csv` and `summary_groups.csv` (expected return, IQM, CVaR).
2. `scripts/run_robustness.py`: runs the current, wind, mass, damping and thrust sweeps through `evaluate_runs.py`. `configs/eval_cluster.yaml` runs it on IDUN.
3. `scripts/train_attackers.py` (one fresh adversary per frozen controller), then `evaluate_runs.py --adversaries`: the attack test.
4. `scripts/evaluate_checkpoints.py`: learning curve from the checkpoints.
5. `bash scripts/make_plots.sh <exp>`: all plots into `plots/<exp>/`. Every plot script uses `scripts/plot_style.py` (`apply_style`, group colours and ordering: PPO orange, RARL a blue ramp by force).
