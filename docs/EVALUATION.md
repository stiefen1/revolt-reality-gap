# Evaluation, sweeps and recordings

Tooling for comparing many training runs (local or IDUN arrays) on the same fixed scenarios, and for
looking at what acts on the vessel in a given episode. Everything except the viewer is headless and
identical on IDUN and locally.

```
train ──▶ models/<alg>/<run_id>/{model.zip, config.yaml, manifest.json}
           │
           ▼
evaluate ─▶ runs/eval/<run>/<suite>/{results.csv, summary.json, episodes/*.npz}
           │                                                   │
           ▼                                                   ▼
registry ─▶ runs/registry.csv                       view_episode (pygame) / your own plots
```

## 1. Train (unchanged commands)

```bash
python -m src.rl.train -c configs/train_local.yaml                        # local
python -m scripts.launch_slurm -c configs/train_cluster.yaml --submit     # IDUN
```

Every run now writes `manifest.json` next to the model: run id, experiment name, config path, sweep
folder, array task id and its parameter combination, seed, git commit of the repo and submodules,
SLURM job ids, start/finish time and status (`running` / `completed` / `failed`).

`launch_slurm.py` creates one folder per submission, `sweeps/<job_name>_<timestamp>/`, holding the
SLURM script, `combinations.json`, the resolved config, `sweep.json` (with the sbatch job id) and the
logs. Array tasks read `combinations.json` from *their own* sweep folder, so submitting a new sweep
never changes the parameters of tasks still queued.

TensorBoard run names keep the full parameter path (`wind.speed.max=5`, not `max=5`).

`env.history_length: k` (default 1) gives the policy the last k observations instead of only the current one
(`src/rl/history.py`). Training, the evaluator and `watch_policy` all build the environment through
`make_flat_env`; the evaluator reads k from the trained model's input size, so a model is always fed the stack
it was trained on, whatever config is passed.

## 2. Evaluate on a suite

```bash
python -m scripts.evaluate --model models/SAC/<run>/<name>.zip --suite nominal
python -m scripts.evaluate --model ... --suite damping_sweep --episodes 3
python -m scripts.evaluate --controller nmpc --config configs/train_local.yaml --suite propeller_fault
```

Both `evaluate.py` and `watch_policy.py` load the env config saved next to the model by default, i.e. the exact
environment it was trained in. Pass `--config` to run it in another one (e.g. after a config fix).

The evaluator removes the vessel's domain-randomization ranges (`odm.vessel.{hull, HydrodynamicParameters,
actuators, propeller_effectiveness}`) before applying a scenario, so a DR-trained model is evaluated on the
nominal vessel unless the scenario overrides a parameter. Weather, target speed and sensor-noise ranges stay:
they are part of the task. (Evaluations before 16.09 ran DR models on a randomized vessel in `nominal`/`selection`.)

Suites live in `configs/eval/*.yaml` (see the README there). Each scenario fixes the operational
domain — no randomization — and uses seeds far from anything used in training. Available:

| suite | what varies |
|---|---|
| `nominal` | calm and mild weather, nominal vessel |
| `damping_sweep` | yaw damping N_r from 0.25× to 2× nominal |
| `mass_sweep` | hull mass 0.7× to 1.5× |
| `propeller_fault` | port aft propeller effectiveness 100 % → 30 % (theta) |
| `weather` | wind and current beyond the training ranges |
| `actuator_lag` | propeller time constant T_n 0.5–4 s |
| `selection` | mixed set used to **choose** between runs |
| `holdout` | other parameter values plus one combined fault, **reported once** at the end |

**Protocol (since 17.09).** Episodes start at rest on the path (`--start rest`, default); `--start random` reproduces
the training start (heading and velocity up to ±1 m/s). Tracking metrics are computed after a settling window
(`--settle`, default 30 s) so the initial transient does not dominate them; `recovery_cte_max` is the largest
cross-track error inside the window, `recovery_time_s` the time until the vessel is within 1 m of the path and
stays there for 10 s (run with `--start random` to measure recovery as its own property), and `cte_rms_full`, `cte_max_full`, `lost_path_full` keep whole-episode values.
Seeds are paired: `seed = base_seed + episode` for every scenario in a suite, so sweep values are compared on the
same path, weather draw and start. Ten episodes per scenario; `summary.json` std is over episodes with ddof = 1.
Numbers produced before 17.09 (random start, unpaired seeds, 3 episodes, no settling window) are not comparable.

Per-episode metrics in `results.csv`: `cte_mean/rms/p95/max` (cross-track error), `speed_err_rms`,
`energy`, `progress_m`, `lost_path` (cross-track > 5 m at any time), `time_to_lose_s`,
`est_err_rms_m` (EKF position error), `return`. `summary.json` has mean/std per scenario.

The NMPC runs through the same Gymnasium environment as the policy, re-solved every 0.2 s by default
(`--control-period`), the same rate as `scripts/nmpc_tracking.py`; the episode keeps the same duration in
seconds. `control_period_s` is stored in the results. Holding the NMPC command for 1 s instead makes it
lose the path in most scenarios, so do not compare NMPC and policy at different control periods without
saying so.

Selecting on `selection` and reporting on `holdout` keeps the reported numbers honest.

## 3. Registry: all runs in one table

```bash
python -m scripts.registry                        # writes runs/registry.csv, prints the top rows
python -m scripts.registry --suite selection --sort cte_rms --top 15
python -m scripts.registry --root /path/to/mounted/idun
```

One row per (run, suite): identity, sweep parameters (`p.<key>`), status and mean metrics (`m.<metric>`).
Runs without an evaluation appear with empty metrics. Rank on at least 3 seeds per configuration
before calling anything better.

## 4. Recordings and the viewer

`scripts/evaluate.py` records every episode (`--no-record` to skip) as one `.npz` produced by
`src/eval/recorder.py`: true state, EKF estimate and covariance, raw measurements, wind and current
(nominal and actual), per-thruster thrust, wind, current, damping and Coriolis forces (body frame;
`src/eval/forces.py`, tested against the simulator's own dynamics), action, actuator command, fault
vector, target waypoints, reward terms and metrics. About 300 kB per 500-step episode.

```bash
python -m scripts.view_episode                                   # run browser: pick run / suite / scenario / episode, C = compare
python -m scripts.view_episode runs/eval/<run>/<suite>/episodes/<episode>.npz
python -m scripts.view_episode nmpc.npz policy.npz              # side by side, same scenario
python -m scripts.view_episode episode.npz --save out.gif       # headless (also on IDUN)
```

Without arguments the viewer opens a browser over every run that has recordings (`runs/eval` and `~/Code/idun_sync/runs/eval`;
add more with `--root`, print the list with `--list`). Arrow keys or mouse choose run, suite, scenario and episode (each episode
shows its RMS and whether the path was lost); Enter plays it; `C` lists every other run that recorded the *same* episode
(same suite, scenario and seed) with its RMS, and plays the two side by side. `B` in the player returns to the browser.

Left: follow-cam map with reference path, trail, target waypoints, hull, EKF ghost hull with 2σ
ellipse, thrust arrow per thruster (faded when the fault vector reduces it), force arrows at the
centre of mass, and the wind/current fields. Right: force budget per degree of freedom (stacked
contributions, net force as a black tick), distance to path, speed vs target, reward terms, EKF error
and policy actions. Keys: space pause · ←/→ step · ↑/↓ speed · F follow/overview · 1–6 toggle layers ·
R restart · S screenshot.

`pygame` is only imported by the viewer; training and evaluation never load it.

## 5. Tests

```bash
python -m pytest tests -q
```

Covers: nominal parameters unchanged by the refactor, damping positive definite, per-instance vessel
parameters, DR guards, seeding (same seed → same episode; consecutive episodes and parallel workers
differ), OU amplitude keys, sensor-noise plumbing, observation indices, force decomposition against
the simulator, recorder round-trip and suite overrides.
