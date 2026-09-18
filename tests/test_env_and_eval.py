"""
Regression tests for the environment, the DR plumbing and the evaluation tooling.
Run with:  python -m pytest tests -q        (headless; works on IDUN and locally)
"""

import copy

import numpy as np
import pytest

from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3, RevoltParameters3DOF, RevoltThrusterParameters
from src.eval.forces import decompose_forces
from src.eval.recorder import EpisodeRecorder
from src.rl.configs import TrainCfg
from src.rl.env import TrajTrackingEnv, build_vessel_params


@pytest.fixture(scope="module")
def cfg():
    return TrainCfg.from_yaml("configs/train_local.yaml").env


def _rollout(cfg, seed, n=30):
    env = TrajTrackingEnv(cfg)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(n):
        obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
        rows.append(np.r_[np.concatenate([obs[k].ravel() for k in sorted(obs)]), r, info["cross_track_error"]])
    return np.array(rows)


# ----------------------------------------------------------------------------- nominal model
def test_nominal_parameters_unchanged():
    """Refactoring the parameter classes must not move the nominal model."""
    p = RevoltParameters3DOF()
    assert p.m_tot == 257.0
    np.testing.assert_allclose(p.D, [[50.66, 0, 0], [0, 601.45, 83.05], [0, 83.10, 268.17]])
    np.testing.assert_allclose([p.Xudot, p.Yvdot], [-0.268 * 1025 * 0.0253, -0.268 * 1025 * 0.1802], rtol=1e-9)


def test_damping_positive_definite_nominal():
    p = RevoltParameters3DOF()
    assert np.linalg.eigvalsh(0.5 * (p.D + p.D.T)).min() > 0


def test_added_mass_follows_volume_unless_overridden():
    a, b = RevoltParameters3DOF(volume=0.268), RevoltParameters3DOF(volume=0.30)
    assert b.Xudot < a.Xudot < 0
    c = RevoltParameters3DOF(volume=0.30, Xudot=-5.0)
    assert c.Xudot == -5.0


def test_vessels_do_not_share_parameters():
    v1 = ReVolt3(0.2, vessel_params=RevoltParameters3DOF(m=120.0))
    v2 = ReVolt3(0.2, vessel_params=RevoltParameters3DOF(m=220.0))
    assert v1.vessel_params is not v2.vessel_params
    assert v1.dynamics.vessel_params is v1.vessel_params
    assert v1.dynamics.vessel_params.m == 120.0 and v2.dynamics.vessel_params.m == 220.0


# ----------------------------------------------------------------------------- DR plumbing
def test_build_vessel_params_rejects_non_dissipative_damping():
    with pytest.raises(ValueError, match="positive definite"):
        build_vessel_params({"HydrodynamicParameters": {"X_u": -90.0, "Y_v": -4.5, "Y_r": -83.0, "N_v": -85.0, "N_r": -90.0}})


def test_build_vessel_params_rejects_unknown_keys():
    with pytest.raises(ValueError):
        build_vessel_params({"hull": {"mass": 150.0}})
    with pytest.raises(ValueError):
        build_vessel_params({"actuators": {"k_pos": 0.001}})


def test_randomized_params_reach_dynamics_but_not_ekf(cfg):
    c = copy.deepcopy(cfg)
    c["odm"]["vessel"]["hull"] = {"m": {"min": 140.0, "max": 175.0}}
    c["odm"]["vessel"]["HydrodynamicParameters"] = {"N_r": {"min": -295.0, "max": -241.0}}
    env = TrajTrackingEnv(c)
    masses = set()
    for k in range(4):
        env.reset(seed=100 + k)
        vp = env.own_vessel.vessel_params
        masses.add(vp.m)
        assert env.own_vessel.dynamics.vessel_params is vp
        assert env.own_vessel.navigation.state_estimator.vessel_params.m == 157.0
        assert env.own_vessel.navigation.state_estimator.vessel_params.Nr == -268.17
    assert len(masses) == 4


# ----------------------------------------------------------------------------- seeding
def test_same_seed_same_episode(cfg):
    np.testing.assert_array_equal(_rollout(cfg, 11), _rollout(cfg, 11))


def test_different_seed_different_episode(cfg):
    assert not np.array_equal(_rollout(cfg, 11), _rollout(cfg, 12))


def test_consecutive_episodes_differ(cfg):
    env = TrajTrackingEnv(cfg)
    env.reset(seed=7)
    fps = []
    for _ in range(4):
        env.reset()
        w = np.asarray(env.straight_path.waypoints)[:, :2]
        seg = tuple(np.round(np.linalg.norm(np.diff(w, axis=0), axis=1)[:5], 3))
        fps.append((round(env.wind._norm_0, 4), round(env.current._beta_0, 4), seg, tuple(np.round(env.own_vessel.states[:2], 3))))
    assert len({f[0] for f in fps}) == 4, "wind must change between episodes"
    assert len({f[2] for f in fps}) == 4, "path shape must change between episodes"
    assert len({f[3] for f in fps}) == 4, "initial position must change between episodes"


def test_parallel_workers_differ(cfg):
    import gymnasium as gym
    from stable_baselines3.common.env_util import make_vec_env
    venv = make_vec_env(TrajTrackingEnv, n_envs=3, seed=42, env_kwargs={"cfg": cfg}, wrapper_class=gym.wrappers.FlattenObservation)
    venv.reset()
    seeds = {venv.envs[i].unwrapped.episode_seed for i in range(3)}
    winds = {round(venv.envs[i].unwrapped.wind._norm_0, 4) for i in range(3)}
    assert len(seeds) == 3 and len(winds) == 3


def test_ou_amplitude_from_speed_node(cfg):
    env = TrajTrackingEnv(cfg)
    env.reset(seed=1)
    assert env.wind.amplitude_norm == cfg["odm"]["wind"]["speed"]["ornstein_uhlenbeck"]["amplitude"]
    assert env.current.amplitude_norm == cfg["odm"]["current"]["speed"]["ornstein_uhlenbeck"]["amplitude"]


def test_sensor_noise_is_sampled_but_ekf_assumes_nominal(cfg):
    env = TrajTrackingEnv(cfg)
    r_meas = set()
    for k in range(3):
        env.reset(seed=50 + k)
        r_meas.add(round(float(env.own_vessel.navigation.R_meas[0, 0]), 6))
        assert env.own_vessel.navigation.state_estimator_params["R"][0, 0] == 1e-2
    assert len(r_meas) == 3


# ----------------------------------------------------------------------------- observation
def test_thruster_speed_observation_indices():
    from src.rl.wrapper import RLWrapper
    s = np.zeros(18); s[12:15] = [0.11, 0.22, 0.33]; s[15:18] = [40.0, 50.0, 60.0]
    np.testing.assert_array_equal(RLWrapper().get_thruster_speeds(s, n_active_thrusters=2), [40.0, 50.0])
    np.testing.assert_array_equal(RLWrapper().get_azimuth_angles(s, n_active_thrusters=2), [0.11, 0.22])


# ----------------------------------------------------------------------------- evaluation tooling
def test_force_decomposition_matches_dynamics(cfg):
    env = TrajTrackingEnv(cfg, fault_params=(1, 1, 1, 0.6, 1, 1))
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(10):
        env.step(rng.uniform(-1, 1, 4))
    v = env.own_vessel
    F = decompose_forces(v.states, env.wind, env.current, v.vessel_params, v.actuator_params, theta=env.fault_params, dp_mode=env.dp_mode)
    f_ct = v.dynamics._get_continuous_time_dynamics()
    xdot = np.array(f_ct(v.states, np.zeros(6), env.fault_params, F["wind"] + F["current"])).ravel()
    np.testing.assert_allclose(F["nu_dot"], xdot[[6, 7, 11]], atol=1e-10)
    np.testing.assert_array_equal(F["thrust_2"], 0.0)  # bow thruster off when dp_mode is False


def test_recorder_roundtrip(cfg, tmp_path):
    import gymnasium as gym
    env = gym.wrappers.FlattenObservation(TrajTrackingEnv(cfg))
    rec = EpisodeRecorder(env, meta={"model": "test"})
    obs, _ = env.reset(seed=8); rec.start()
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.uniform(-1, 1, 4)
        obs, r, term, trunc, info = env.step(a); rec.step(a, r, info)
    d = EpisodeRecorder.load(rec.save(tmp_path / "ep.npz"))
    assert d["states"].shape == (21, 18) and d["force_wind"].shape == (21, 3)
    assert d["meta"]["episode_seed"] == 8
    np.testing.assert_allclose(d["reward"][1:], d["reward_path"][1:] * (1 + d["reward_speed"][1:] * (1 + d["reward_power"][1:])))


def test_evaluator_scenario_override_fixes_distribution_nodes(cfg):
    from scripts.evaluate import scenario_env_cfg
    c = scenario_env_cfg(cfg, {"overrides": {"env.odm.wind.speed": 4.0, "env.odm.vessel.hull.m": 170.0}})
    assert c["odm"]["wind"]["speed"]["min"] == c["odm"]["wind"]["speed"]["max"] == 4.0
    assert "ornstein_uhlenbeck" in c["odm"]["wind"]["speed"]
    assert c["odm"]["vessel"]["hull"]["m"] == 170.0
    env = TrajTrackingEnv(c); env.reset(seed=1)
    assert env.wind._norm_0 == 4.0 and env.own_vessel.vessel_params.m == 170.0


# ----------------------------------------------------------------------------- launcher and suites
def test_random_sweep_mode_is_deterministic_and_in_range():
    from scripts.launch_slurm import compute_combinations
    params = {"rl.alg.hyperparams.learning_rate": {"min": 1e-4, "max": 1e-3, "log": True},
              "env.odm.wind.speed.max": {"min": 2.0, "max": 8.0}, "rl.policy.kwargs.net_arch.pi": [[64, 32], [128, 64]]}
    a = compute_combinations(params, "random", 6, seed=3)
    b = compute_combinations(params, "random", 6, seed=3)
    assert a == b and len(a) == 6
    for c in a:
        assert 1e-4 <= c["rl.alg.hyperparams.learning_rate"] <= 1e-3
        assert 2.0 <= c["env.odm.wind.speed.max"] <= 8.0
        assert c["rl.policy.kwargs.net_arch.pi"] in ([64, 32], [128, 64])
    assert len(compute_combinations({"a": [1, 2], "b": [3, 4, 5]})) == 6


def test_all_eval_suites_build_valid_envs(cfg):
    from pathlib import Path
    from scripts.evaluate import load_suite, scenario_env_cfg
    suites = sorted(Path("configs/eval").glob("*.yaml"))
    assert len(suites) >= 8
    seen_seeds = set()
    for sf in suites:
        suite = load_suite(str(sf))
        assert suite["base_seed"] not in seen_seeds; seen_seeds.add(suite["base_seed"])
        for scen in suite["scenarios"]:
            env = TrajTrackingEnv(scenario_env_cfg(cfg, scen), fault_params=tuple(scen.get("theta", (1.0,) * 6)))
            env.reset(seed=suite["base_seed"])
            env.step(np.zeros(4))


# ----------------------------------------------------------------------------- weather model
def test_current_direction_does_not_flip_when_magnitude_noise_crosses_zero():
    """Magnitude noise crossing zero used to rotate the field by pi; the direction must stay near its mean."""
    c = Current(-0.5, 0.05, attraction_beta=0.03, amplitude_beta=0.01, attraction_norm=0.01, amplitude_norm=0.1, dt=0.2, seed=0)
    dev = []
    for _ in range(2500):
        c.step(); dev.append(np.degrees(np.angle(np.exp(1j * (c.beta + 0.5))))); assert c.norm >= 0.0
    assert np.abs(dev).max() < 15.0, f"current direction wandered {np.abs(dev).max():.0f} deg from its mean"


def test_initial_state_rest_starts_on_path_at_rest(cfg):
    c = copy.deepcopy(cfg); c["odm"]["vessel"]["initial_state"] = "rest"
    env = TrajTrackingEnv(c); env.reset(seed=4)
    s = env.own_vessel.states
    assert np.all(s[6:18] == 0.0)
    tg = np.asarray(env.get_target_wpts()); tangent = np.arctan2(tg[1, 1] - tg[0, 1], tg[1, 0] - tg[0, 0])
    assert abs(np.angle(np.exp(1j * (s[5] - tangent)))) < 1e-9
    env_r = TrajTrackingEnv(cfg); env_r.reset(seed=4)
    assert np.any(env_r.own_vessel.states[6:8] != 0.0)   # default stays random


def test_evaluator_removes_vessel_dr_ranges_but_keeps_overrides(cfg):
    from scripts.evaluate import scenario_env_cfg
    c = copy.deepcopy(cfg)
    c["odm"]["vessel"]["HydrodynamicParameters"] = {"N_r": {"min": -400.0, "max": -130.0}}
    c["odm"]["vessel"]["actuators"] = {"T_n": {"min": 0.5, "max": 3.0}}
    c["odm"]["vessel"]["propeller_effectiveness"] = {"min": 0.5, "max": 1.0}
    nominal = scenario_env_cfg(c, {"overrides": {"env.odm.wind.speed": 0.0}})
    for g in ("HydrodynamicParameters", "actuators", "propeller_effectiveness"):
        assert g not in nominal["odm"]["vessel"]
    assert nominal["odm"]["vessel"]["target_speed"] == c["odm"]["vessel"]["target_speed"]
    sweep = scenario_env_cfg(c, {"overrides": {"env.odm.vessel.HydrodynamicParameters.N_r": -134.0}})
    assert sweep["odm"]["vessel"]["HydrodynamicParameters"]["N_r"] == -134.0
    env = TrajTrackingEnv(nominal); env.reset(seed=1)
    assert env.vessel_params.Nr == RevoltParameters3DOF().Nr


def test_propeller_effectiveness_sampled_per_episode(cfg):
    c = copy.deepcopy(cfg)
    c["odm"]["vessel"]["propeller_effectiveness"] = {"min": [0.5, 0.5, 0.5], "max": [1.0, 1.0, 1.0]}
    env = TrajTrackingEnv(c, fault_params=(1, 1, 1, 1, 1, 1))
    thetas = []
    for s in range(6):
        env.reset(seed=s); thetas.append(env.fault_params.copy())
    thetas = np.array(thetas)
    assert np.all(thetas[:, :3] == 1.0)
    assert np.all((thetas[:, 3:] >= 0.5) & (thetas[:, 3:] <= 1.0))
    assert len({tuple(np.round(t, 6)) for t in thetas}) > 1          # differs between episodes
    assert np.std(thetas[:, 3:], axis=1).max() > 0                    # thrusters drawn independently
    env.reset(seed=3); again = env.fault_params.copy()
    assert np.allclose(again, thetas[3])                               # reproducible from the seed
    plain = TrajTrackingEnv(cfg, fault_params=(1, 1, 1, 0.6, 1, 1)); plain.reset(seed=0)
    assert np.allclose(plain.fault_params, [1, 1, 1, 0.6, 1, 1])      # fixed theta untouched without the key


def test_episode_metrics_use_settling_window_and_keep_full_values():
    from scripts.evaluate import episode_metrics
    n = 100
    t = np.arange(n + 1, dtype=float)
    cte = np.full(n + 1, 0.2); cte[1:21] = 6.0            # a 20 s transient far off the path, then 0.2 m
    rec = {"t": t, "info_cross_track_error": cte, "info_speed_error": np.zeros(n + 1), "info_power": np.ones(n + 1),
           "info_progress": np.linspace(0, 1, n + 1), "info_progress_m": np.linspace(0, 50, n + 1),
           "reward": np.ones(n + 1), "states": np.zeros((n + 1, 18)), "x_hat": np.zeros((n + 1, 18))}
    m = episode_metrics(rec, settle_s=30.0)
    assert abs(m["cte_rms"] - 0.2) < 1e-9 and m["lost_path"] is False
    assert m["lost_path_full"] is True and m["cte_max_full"] == 6.0 and m["recovery_cte_max"] == 6.0
    assert m["settle_s"] == 30.0 and m["energy"] == 100.0
    m0 = episode_metrics(rec, settle_s=0.0)
    assert m0["lost_path"] is True and m0["cte_max"] == 6.0


def test_suite_episodes_are_paired_across_scenarios():
    from scripts.evaluate import episode_seed
    assert episode_seed(900000, 3) == 900003
    assert [episode_seed(900000, e) for e in range(10)] == list(range(900000, 900010))   # independent of scenario


def test_holdout_differs_from_selection_in_values():
    from scripts.evaluate import load_suite
    def values(suite):
        out = set()
        for s in suite["scenarios"]:
            out |= {(k, v) for k, v in (s.get("overrides") or {}).items() if "vessel" in k}
            if "theta" in s: out.add(("theta", tuple(s["theta"])))
        return out
    sel, hold = load_suite("selection"), load_suite("holdout")
    assert not (values(sel) & values(hold)), "holdout must not reuse selection's parameter values"
    assert any("combo" in s["name"] for s in hold["scenarios"])


def test_recovery_time_requires_staying_inside():
    from scripts.evaluate import recovery_time
    t1 = np.arange(1, 61, dtype=float)
    cte = np.full(60, 3.0); cte[5:8] = 0.5            # brief dip below 1 m at t = 6..8 s: does not count
    cte[20:] = 0.4                                     # inside from t = 21 s and stays
    assert recovery_time(t1, cte) == 21.0
    assert np.isnan(recovery_time(t1, np.full(60, 3.0)))
    assert recovery_time(t1, np.full(60, 0.2)) == 1.0


# ----------------------------------------------------------------------------- observation history
def test_history_observation_stacks_last_k_and_fills_at_reset(cfg):
    from src.rl.history import make_flat_env
    plain = make_flat_env(cfg); n = plain.observation_space.shape[0]
    c = copy.deepcopy(cfg); c["history_length"] = 4
    env = make_flat_env(c)
    assert env.observation_space.shape == (4 * n,)
    o0, _ = env.reset(seed=5); p0, _ = plain.reset(seed=5)
    assert np.allclose(o0, np.tile(p0, 4))                       # history filled with the first observation
    a = np.array([0.1, -0.1, 0.5, 0.4])
    o1, *_ = env.step(a); p1, *_ = plain.step(a)
    assert np.allclose(o1[-n:], p1) and np.allclose(o1[:n], p0)  # newest last, oldest first, same dynamics as the plain env
    o2, *_ = env.step(a); p2, *_ = plain.step(a)
    assert np.allclose(o2[-n:], p2) and np.allclose(o2[-2 * n:-n], p1)
    assert make_flat_env(c, history_length=1).observation_space.shape == (n,)   # explicit override wins


def test_evaluator_feeds_a_history_model_the_stack_it_was_trained_on(cfg, tmp_path):
    from stable_baselines3 import SAC
    from src.rl.history import make_flat_env
    from scripts.evaluate import PolicyController, run_suite
    c = copy.deepcopy(cfg); c["history_length"] = 3
    env = make_flat_env(c)
    model = SAC("MlpPolicy", env, policy_kwargs={"net_arch": [8]}, buffer_size=100, learning_starts=10, device="cpu")
    path = str(tmp_path / "hist_model.zip"); model.save(path)
    suite = {"name": "t", "base_seed": 990000, "scenarios": [{"name": "calm", "overrides": {"env.odm.wind.speed": 0.0}}]}
    plain_cfg = copy.deepcopy(cfg)                               # the evaluator must not rely on the config for k
    rows = run_suite(PolicyController(path), plain_cfg, suite, tmp_path / "out", episodes=1, max_steps=5, record=False, meta={})
    assert len(rows) == 1 and rows[0]["steps"] == 5


# ----------------------------------------------------------------------------- viewer run browser (no pygame needed)
def test_scan_runs_lists_recordings_and_skips_stale_ones(tmp_path):
    import json
    from scripts.view_episode import scan_runs, Browser
    def make(run, exp_name, exp_id, seed, files, rows):
        d = tmp_path / run / "damping_sweep"; (d / "episodes").mkdir(parents=True)
        for f in files: (d / "episodes" / f).write_bytes(b"")
        with open(d / "results.csv", "w") as f:
            f.write("suite,scenario,episode,seed,cte_rms,lost_path,start\n")
            for r in rows: f.write(",".join(str(v) for v in r) + "\n")
        man = {"experiment_name": exp_name, "seed": seed, **({"experiment": {"id": exp_id}} if exp_id else {})}
        json.dump({"meta": {"train_manifest": man}, "scenarios": {}}, open(d / "summary.json", "w"))
    make("runA_baseline_3e6", "baseline_3e6", None, 42, ["Nr_x0.5_ep0_seed910000.npz", "Nr_x0.5_ep0_seed911000.npz"],
         [("damping_sweep", "Nr_x0.5", 0, 910000, 1.07, False, "rest")])
    make("runB_dr", "dr_Nr75_hist5_3e6", "E11b", 42, ["Nr_x0.5_ep0_seed910000.npz"], [("damping_sweep", "Nr_x0.5", 0, 910000, 0.28, False, "rest")])
    runs = scan_runs([tmp_path])
    assert [r["exp"] for r in runs] == ["E02", "E11b"]                     # old manifests get their id from the name
    eps_a = runs[0]["suites"]["damping_sweep"]["Nr_x0.5"]
    assert len(eps_a) == 1 and eps_a[0]["seed"] == 910000 and abs(eps_a[0]["cte_rms"] - 1.07) < 1e-9   # stale seed skipped
    b = Browser(runs); b.col = 3; b.start_compare()
    partners = b.partners()
    assert len(partners) == 1 and partners[0]["run"]["exp"] == "E11b"      # same suite, scenario and seed
    assert [p.split("/")[-4] for p in b.enter()] == ["runA_baseline_3e6", "runB_dr"]
