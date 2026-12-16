# Writing plan: Theory, Method, Results

The outline (outline.md) says *what* each chapter covers. This file says *what to write in each paragraph*.

Every paragraph below has:
- **First sentence:** a draft topic sentence. Use it as it is or reword it. Read only the first sentences of a section: if they tell the story, the section is right.
- **Then:** what the next 2–4 sentences do (specify, justify, point to a table or figure, contrast).
- **Source:** where the facts come from, so you don't have to remember them.

A paragraph is done when the first sentence states its point, every number is correct and has units, every choice has a reason or a citation, and no sentence can be deleted without losing information. Stop there. Don't polish further until the whole draft exists.

Numbers marked [CHECK] are from grid20 (10 seeds, `results/grid20/*/summary_groups.csv`) and must be checked before they go in.

---

## Start here (order of work)

1. **Method 3.1–3.3** (simulation, training conditions, RL formulation). All the facts are in the configs and the code, and none of it depends on results. Start with the first paragraph of 3.1.
2. **Method 3.4–3.6** (RARL setup, screen, confirmation, evaluation).
3. **Theory 2.1–2.5**. Write it after Method, so you only explain what Method actually uses.
4. **Results 4.1–4.2** (grid20 learning curve and screen). The data is in.
5. **Results 4.3–4.5** once the confirmation runs and evals are in (training takes about 5 days from 2026-12-01, then about 1 day of evals).
6. Summary and limitations, Conclusion, Abstract.

Each day, aim for one subsection: its first sentences in the morning, the paragraphs after that.

---

## 2 Theory (~2–2.5 pages)

Full points and example drafts: theory.md. No DR section (DR is only related work in the Introduction).

Opening line of the chapter (optional, one sentence): "This chapter introduces the vessel model, the reinforcement learning methods and the metrics used in the rest of the report."

### 2.1 Vessel model
- **P1. First sentence:** "The vessel is modelled with the 3-DOF manoeuvring equations of Fossen [cite: Fossen 2021], which describe motion in surge, sway and yaw."
  Then: give η = [x, y, ψ] and ν = [u, v, r], then the two equations η̇ = R(ψ)ν and Mν̇ + C(ν)ν + D(ν)ν = τ + τ_env. Name each term in one line. Don't derive anything.
  Source: `submodules/PythonVehicleSimulator` (ReVolt3 class).
- **P2. First sentence:** "ReVolt is actuated by {two stern azimuth thrusters and a bow thruster [CHECK]}, whose angles and speeds together determine the force vector τ."
  Then: say that the thrust allocation maps azimuths and speeds to τ; give scale and size (length, mass) as one table row or sentence; say that wind and current add to τ_env.
  Source: the ReVolt3 class and the Monnet et al. working paper.

### 2.2 Reinforcement learning and PPO
- **P1. First sentence:** "Trajectory tracking is formulated as a Markov decision process (MDP), in which an agent observes a state, takes an action and receives a reward."
  Then: define the tuple (S, A, P, r, γ), the policy π, and the objective of maximizing expected discounted return (one equation). Cite Sutton & Barto.
- **P2. First sentence:** "Proximal Policy Optimization (PPO) [cite: Schulman et al. 2017] is an on-policy actor-critic method that limits how far each update can move the policy."
  Then: give the clipped objective (one equation), one sentence on GAE and the value function, and one on why PPO is used (stable, standard, used in the working paper). Implementation: Stable-Baselines3 [cite: Raffin et al. 2021].

### 2.3 Robust adversarial reinforcement learning
- **P1. First sentence:** "RARL [cite: Pinto 2017] models the reality gap as a disturbance chosen by an adversary, and trains the controller (the protagonist) against it in a two-player zero-sum game."
  Then: the protagonist's reward is r and the adversary's is −r; the adversary's action is a bounded force added to the dynamics; give the max–min objective (one equation).
- **P2. First sentence:** "The two players are trained in alternation: in each round, the protagonist is updated against the frozen adversary, and then the adversary is updated against the frozen protagonist (Pinto Alg. 1)."
  Then: say that both are ordinary PPO learners, each seeing the other as part of the environment. No convergence guarantee in general; in practice, the number of rounds is fixed.
- **P3. First sentence:** "The intuition is that a policy that performs well against the worst bounded push should also tolerate model errors whose effect resembles such a push."
  Then: this is also the limitation. Errors that do not act like an external force (for example inertia) are not covered directly. This is the hypothesis Results 4.4 tests.

### 2.4 Evaluation statistics
- **P1. First sentence:** "Each model is evaluated on a fixed set of test episodes, and three statistics summarize the distribution of episode returns."
  Then: mean (expected return); IQM, the mean of the middle 50% of returns, which is robust to outliers [cite: Agarwal et al. 2021]; CVaR10, the mean of the worst 10% of episodes, which measures how bad the bad cases are. One sentence on why CVaR matters here: a robust controller should first of all improve the worst cases.
- **P2. First sentence:** "Each group statistic is reported with a 95% bootstrap confidence interval over seeds."
  Then: resampling is over seeds, not episodes, because seeds are the independent unit; each group is resampled separately (not paired). IQM is over the seeds' mean returns (Agarwal et al. 2021).
  Source: `scripts/evaluate_runs.py` and the plot scripts (check the number of bootstrap samples).

---

## 3 Method (~3 pages)

### 3.1 Simulation setup
- **P1. First sentence:** "All training and testing is done in simulation with a ReVolt3 model in the Python Vehicle Simulator [cite: Fossen PVS], extended with sensor noise, an EKF, wind and current."
  Then: the controller sees the EKF estimate, not the true state; the noise is drawn from the fixed covariance R_REVOLT.
  Source: `src/rl/rarl/dynamics.py`, `src/vessel/navigation.py`.
- **P2. First sentence:** "Each episode follows a new random piecewise-linear path, with a target speed drawn between 0.1 and 1.0 m/s."
  Then: how the path is generated (number of segments, lengths, turn angles), the time step (dt 0.2 s with action repeat 5 [CHECK what this means in seconds per action]), 500 steps per episode, and the start conditions.
  Source: `env.odm` in `configs/rarl/train_confirm.yaml`, path generation in `python_vehicle_simulator`.

### 3.2 Training conditions
- **P1. First sentence:** "The PPO baseline and all RARL models are trained without domain randomization: there is no wind or current, the vessel is nominal, and the EKF noise is fixed."
  Then: only the path and the target speed vary.
- **P2. First sentence:** "This isolates the adversary as the only disturbance RARL meets during training, so any robustness on the tests can be attributed to RARL rather than to randomization."
  Source: `configs/train_ppo_confirm.yaml`.

### 3.3 RL formulation
- **P1. First sentence:** "The observation contains {N} quantities describing the tracking error, the vessel state and the thrusters, listed in Table 2."
  Then: the observations are normalized with their ranges; the order is alphabetical (only if relevant).
  Source: `env.observation_space` in the config, and the `get_<key>` methods in `src/rl/wrapper.py`.
- **P2. First sentence:** "The action commands the azimuth angle and speed of each thruster, scaled from [−1, 1] to the thruster limits."
  Source: `map_action_to_command`.
- **P3. First sentence:** "The reward follows the working paper [cite: Monnet] and penalizes {position error, heading error, speed error and control effort [CHECK]}."
  Then: the equation, with the weights in the appendix. An episode ends after 500 steps or {when the cross-track error exceeds X [CHECK]}.
  Source: `reward_params` in the config and the reward function in `dynamics.py`.
- **Table 2:** observations (name, meaning, range).

### 3.4 RARL setup
- **P1. First sentence:** "The adversary applies a body-frame force [F_u, F_v, M_r] to the vessel, with each component limited by a force limit in N or N·m."
  Then: its action in [−1, 1]³ is scaled by `force_limits`; it observes the same as the protagonist [CHECK]; its reward is the negative of the protagonist's.
- **P2. First sentence:** "Training alternates in rounds of 20,480 protagonist steps followed by 20,480 adversary steps, with one environment per player and the same PPO hyperparameters for both."
  Then: in round 1 the protagonist trains against the untrained (random) adversary, as in Pinto Alg. 1; 200 rounds = 4,096,000 steps per player; PPO baselines get the same number of steps and one environment, so they differ only in the adversary. Hyperparameters go in the appendix.
  Source: `rl.rarl` in `configs/rarl/train_confirm.yaml`.

### 3.5 Experiments
- **P1. First sentence:** "The experiments have two steps: a screen of force limits on 10 seeds, followed by a confirmation of the chosen settings on 50 new seeds."
- **P2 (screen). First sentence:** "In the screen, the surge, sway and yaw limits each take the values 0, 10 and 20, which gives 27 settings, each trained on seeds 100–109 for 200 rounds."
  Then: [0, 0, 0] runs the RARL loop without a disturbance, so it separates the effect of the loop from that of the adversary; PPO is trained on the same seeds and steps.
- **P3 (selection). First sentence:** "The setting for the confirmation was chosen by a rule fixed before the screen results were read: the highest mean return on the combined DR test, with CVaR10 as the second criterion."
  Then: this gave 10/10/0. Say openly that 20/10/10 was added after the results were read, because it had the largest CVaR10 gain (+36% [CHECK]), so its confirmation is exploratory.
- **P4 (confirmation). First sentence:** "Both settings and the PPO baseline were then trained on 50 new seeds (200–249) for 200 rounds, because the best of 27 settings on 10 seeds is biased upwards."
  Then: the same code as the screen.

### 3.6 Evaluation protocol
- **P1. First sentence:** "All models are tested on the same fixed test episodes with deterministic policies and without an adversary."
  Then: 1000 episodes per model (episode seeds 1,000,000–1,000,999); group CIs from a bootstrap over seeds (not paired).
- **P2. First sentence:** "Four test conditions measure nominal performance and performance under mismatch the models have not seen."
  Then: calm (= training conditions); DR-env (current 0.05–0.15 m/s, wind 2.5–7.5 m/s); DR-vessel (mass, damping and thrust scale 0.5–1.5); DR-both. A table is fine here (Table 3).
  Source: `configs/test_no_dr.yaml` and the `domain_random*` test configs.
- **P3. First sentence:** "Robustness sweeps change one condition at a time on the calm base, to show where each model starts to fail."
  Then: current 0.1–0.5 m/s, wind 5–15 m/s, mass, damping and thrust scales, one stern thruster weakened (port, starboard); 200 episodes per model per condition.
  Source: `configs/eval_confirm_cluster.yaml`.
- **P4. First sentence:** "In the attack test, a fresh adversary is trained against each frozen controller, with the same force limits for all models." {Limits and episode count: to be decided.}
- **P5. First sentence:** "Learning curves are computed from the round checkpoints on the calm test, every 10th round, 100 episodes per checkpoint."

---

## 4 Results (~4.5–5 pages)

Pattern for every subsection: one sentence saying what the figure shows → the main observation, with a number → interpretation (why) → what it means for the research question. Don't repeat numbers the figure already shows clearly; interpret them.

### 4.1 Learning curves (grid20)
- **P1. First sentence:** "Figure 1 shows the calm-test return during training for PPO and the RARL settings over 200 rounds."
  Then: is it flat after round X? That decides whether 200 rounds was needed. Report the spread between seeds: some seeds settle in a weak mode.
  Source: `plots/grid20` learning curve.

### 4.2 Force-limit screen (grid20)
- **P1. First sentence:** "RARL costs nominal performance: on the calm test, every setting scores below PPO, from {−14% for 10/10/0 to −26% for 20/10/10 [CHECK]}."
  Then: this is expected, because the policy gives up some calm-water performance to stay safe against pushes. Note that even [0, 0, 0] scores below PPO (5095 vs 5727 [CHECK]), so part of the cost comes from the alternating loop itself and not from the adversary. [CHECK why: different rollout or update pattern?]
- **P2. First sentence:** "On the combined DR test the picture changes: {10/10/0 has the highest mean (+4% over PPO) and 20/10/10 the highest CVaR10 (+36%) [CHECK]}."
  Then: the heatmap (Figure 2) shows which axes help. Read the per-axis effects: is yaw force harmful, and do surge and sway help?
- **P3. First sentence:** "The gains are larger in the worst episodes than on average, which is what a robust controller should give."
  Then: CVaR vs mean on DR-env and DR-vessel, with numbers; the CIs on 10 seeds are wide, which is why the confirmation is needed.
- **P4. First sentence:** "The adversary uses {most of its force budget}, so in practice the protagonist trains against a nearly constant push."
  Source: `force_usage.csv`. Leave this out if it isn't clear-cut.

### 4.3 Confirmation (50 seeds), main table
- **P1. First sentence:** "Table 4 compares PPO and the two RARL settings on the calm and DR tests over 50 seeds."
  Then: does the screen result hold? Give the mean and CVaR10 differences to PPO with CIs.
- **P2. First sentence:** "{Answer to the research question in one sentence: RARL does / does not reduce the gap, on which tests, at what calm cost.}"

### 4.4 Robustness sweeps
- **P1. First sentence:** "Figure 3 shows how the return falls as each condition moves away from the training conditions."
- **P2. First sentence:** "RARL helps most against errors that act like an external force, such as {weaker thrust or higher damping}, and least against {mass} [fill in from the figure]."
  Then: the mechanism: the adversary applies forces, so it covers force-like errors; it does not cover inertia directly.
- **P3. First sentence:** "The adversary's force budget is small compared with the forces of the stronger currents."
  Then: compare 10–20 N with the sway force from current (recompute it for the test ranges); this explains where RARL stops helping.

### 4.5 Attack test
- **P1. First sentence:** "Figure 4 shows each model's return under a freshly trained adversary, relative to its nominal return."
  Then: does RARL resist only its own co-trained adversary, or a new one as well?

### 4.6 Summary and limitations (~0.5 page)
Take this from the outline almost word for word: one paragraph on the practical view, one paragraph listing the limitations.
