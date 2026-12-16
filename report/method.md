# 3 Method

<!-- DRAFT. Every [cite: ...] and [CHECK] must be verified before submission.
How to use this file: each subsection starts with "Points to cover". Write one or two
sentences of your own for each point. The "Example draft" below the points shows one way to
write it. Compare yours with it, or borrow from it, but the final text is yours.
The order of the points is the order of the paragraphs. -->

Opening (one sentence): what the chapter covers.

> Example: This chapter describes the simulation, the training conditions, the RL formulation and the RARL setup, followed by the experiments and how the models are evaluated.

---

## 3.1 Simulation setup

**Points to cover**

Paragraph 1: the simulator
- Simulator: custom simulation environment with the ReVolt3 model (parameters adapted from Alfheim and Muggerud's MSc thesis), extended with sensor noise, an EKF, wind and current.
- The controller sees the EKF estimate, not the true state.
- Measurement noise comes from a fixed covariance $\mathbf{R}_{\text{ReVolt}}$ (values in the appendix).
- Thrusters: two stern azimuths plus a bow thruster. The bow thruster is unused, so only the two stern thrusters are controlled.
- Timing: dt = 0.2 s, action repeat 5, so one action per second; 500 actions per episode (500 s).

Paragraph 2: paths and target speeds
- A new random path every episode: 500 m, piecewise linear, segments of 10–15 m, turns ≤ 80°, corners rounded with a 10 m radius, paths that cross themselves are discarded.
- Target speed: a mean $\bar U$ drawn per episode from U(0.1, 1.0) m/s; each segment gets its own speed from N($\bar U$, 0.15²), clipped to 0.1–1.0.
- Two target points ahead on the path, 3 s × the target speed apart.
- Why: the policy should learn to track paths in general, not one route.

**Example draft**

All training and testing is done in a custom simulation environment built around a 3-DOF model of the model-scale ReVolt, with model parameters adapted from \textcite{alfheim2017msc}. The model is extended with sensor noise, an extended Kalman filter (EKF), wind and current. The controller never sees the true state. It sees the EKF estimate, computed from measurements with noise drawn from a fixed covariance $\mathbf{R}_{\text{ReVolt}}$ (values in Appendix A). The simulation runs with a time step of 0.2 s. Each action is held for 5 steps, so the controller acts once per second. An episode lasts 500 actions (500 s).

Each episode follows a new random path of 500 m. The path is piecewise linear, with segments of 10–15 m, turns of at most 80° and corners rounded with a 10 m radius. Paths that cross themselves are discarded. The target speed also changes along the path. A mean speed $\bar{U}$ is drawn uniformly from 0.1–1.0 m/s for each episode. Each segment then gets its own target speed, drawn from a normal distribution around $\bar{U}$ with standard deviation 0.15 m/s and clipped to 0.1–1.0 m/s. The vessel tracks two target points ahead of it on the path, spaced by the distance it would cover in three seconds at the target speed. Varying the path and the speed means the policy must learn to track trajectories in general, not one particular route.

---

## 3.2 Training conditions

**Points to cover**

- PPO and RARL are trained without domain randomization.
- No wind or current; nominal mass, damping and thrust; the EKF uses the true covariance.
- Only the path and the target speeds vary.
- Why: the adversary is the only disturbance RARL sees, so any robustness in the tests comes from RARL and not from randomization.

**Example draft**

The PPO baseline and all RARL models are trained without domain randomization. There is no wind or current, the vessel has its nominal mass, damping and thrust, and the EKF uses the true noise covariance $\mathbf{R}_{\text{ReVolt}}$. Only the path and the target speeds change from one episode to the next. The adversary is therefore the only disturbance RARL meets during training, so any robustness seen in the tests comes from RARL and not from randomization.

---

## 3.3 RL formulation

**Points to cover**

Paragraph 1: observation
- 15 elements (Table 1): velocities, distance and bearing to the two target points, speed error, thruster states, current relative to the vessel.
- Each element is scaled to [−1, 1] with the ranges in the table.
- All computed from the EKF estimate.

Paragraph 2: action and thrusters
- The action is in [−1, 1]⁴: two azimuth angles and two thruster speeds, scaled linearly to ±π rad and 0–96.2 [unit].
- Forward thrust only, at most 25 N per thruster, 50 N in total. (Keep this number: Results compares it with the adversary's force.)
- First-order lag on the commands: 1 s for speed, 3 s for angle.

Paragraph 3: reward and episode end
- The reward follows the working paper (cite), as the equation below.
- Define $d$ (distance to the closest point on the path), $e_U$ (speed error) and $P$ (azimuth change and thruster speed, squared and normalized).
- The weights.
- What the nesting means: speed only pays near the path, effort only when the speed is right.
- At most 15 per step, so at most 7,500 per episode. (Needed to read the returns in Results.)
- No early termination: always 500 steps.

**Example draft**

The observation has 15 elements, listed in Table 1. It contains the vessel's velocities, the distance and bearing to the two target points, the speed error, the thruster states and the current relative to the vessel. Each element is scaled to [−1, 1] with the ranges in Table 1. The raw elements have different units and very different magnitudes (metres, radians, m/s and thruster speeds up to 96.2), and the large ones would dominate the input to the policy network. Scaling puts every element on the same range, which makes training more stable. All values are computed from the EKF estimate, not from the true state.

**Table 1.** Observation.

| Name | Dim. | Meaning | Range |
|---|---|---|---|
| $u, v, r$ | 3 | surge and sway velocity, yaw rate | ±10 |
| $d_1, d_2$ | 2 | distance to the two target points | 0–10 m |
| $\psi_1, \psi_2$ | 2 | bearing of each target point relative to the heading | ±π |
| $e_{U,1}, e_{U,2}$ | 2 | speed minus the target speed at each target point | ±3 m/s |
| $\alpha_1, \alpha_2$ | 2 | azimuth angles | ±π |
| $n_1, n_2$ | 2 | thruster speeds | 0–96.2 |
| $u_c, v_c$ | 2 | current velocity minus vessel velocity, body frame | ±5 m/s |

The action $\mathbf{a} \in [-1, 1]^4$ sets the two azimuth angles and the two thruster speeds. It is scaled linearly to ±π rad and 0–96.2 [unit], the same ranges as the observation. The thrusters only push forward. Each one gives at most 25 N at full speed, so the vessel has at most 50 N of thrust in total. Each thruster responds to its commands with a first-order lag, with time constants of 1 s for speed and 3 s for angle.

The reward follows the working paper [cite: Monnet et al.]:

$$
r = \mu_d e^{-\lambda_d d}\left(1 + \mu_U e^{-\lambda_U |e_U|}\left(1 + \mu_P e^{-\lambda_P P}\right)\right),
$$

where $d$ is the distance from the vessel to the closest point on the path, $e_U$ is the error between the vessel's speed and the target speed, and $P$ is a weighted control effort. $P$ penalizes the change in azimuth angle over the last action and the thruster speed, both squared and normalized by their ranges. The weights are $\mu_d = 1$, $\mu_U = 2$, $\mu_P = 6$, $\lambda_d = 0.2$, $\lambda_U = 2$ and $\lambda_P = 5$. The nesting sets priorities: the speed term only pays when the vessel is near the path, and the effort term only when the speed is right. The reward per step lies between 0 and 15, so the return of a 500-step episode is at most 7,500. Episodes are never terminated early. Each one runs for the full 500 steps.

---

## 3.4 RARL setup

**Points to cover**

Paragraph 1: the adversary
- The adversary applies a body-frame force $[F_u, F_v, M_r]$ (surge N, sway N, yaw N·m), added to the vessel dynamics.
- Its action in [−1, 1]³ is multiplied by the force limits.
- It sees the same observation as the protagonist.
- Its reward is the negative of the protagonist's (zero-sum).
- It changes its force once per action (every 1 s), like the protagonist.

Paragraph 2: the training loop
- Rounds: 20,480 protagonist steps against the frozen adversary, then 20,480 adversary steps against the frozen protagonist.
- 200 rounds = 4,096,000 steps per player.
- Round 1 is played against the untrained (random) adversary, as in Pinto Alg. 1.
- One environment per player; PPO with the same hyperparameters for both (Table A.x in the appendix): lr 3e-4, n_steps 2048, batch 256, 10 epochs, γ 0.99, networks 64×64.
- Why equal budgets: with fewer adversary steps (8,192 per round) in earlier runs, the adversary did not learn.
- The PPO baseline gets the same number of steps and one environment, so the only difference is the adversary.

**Example draft**

The adversary applies a force $\boldsymbol{\tau}_{\text{adv}} = [F_u, F_v, M_r]^\top$ in the body frame, which is added to the forces acting on the vessel. Its action $\mathbf{a}_{\text{adv}} \in [-1, 1]^3$ is multiplied element-wise by the force limits $\bar{\mathbf{F}} = [\bar F_u, \bar F_v, \bar M_r]$, in N, N and N·m. The adversary sees the same observation as the protagonist and receives the negative of its reward, so the game is zero-sum. Both players act once per second.

Training alternates between the players in rounds. In each round the protagonist trains for 20,480 steps against the frozen adversary, and then the adversary trains for 20,480 steps against the frozen protagonist. In the first round the protagonist meets the untrained adversary, whose randomly initialized policy acts as random pushes, as in Algorithm 1 of [cite: Pinto 2017]. Both players use PPO with the same hyperparameters (Appendix A) and one environment each. The two players get the same number of steps, because in earlier runs an adversary with 8,192 steps per round did not learn. After 200 rounds each player has trained for 4,096,000 steps. The PPO baseline trains for the same number of steps, also with one environment, so it differs from RARL only in the adversary.

---

## 3.5 Experiments

**Points to cover**

Paragraph 1: overview
- Two steps: a screen of force limits on 10 seeds, then a confirmation on 50 new seeds.

Paragraph 2: the screen (grid20)
- Surge, sway and yaw limits each in {0, 10, 20}: 27 settings.
- Why these values: they span no force to 20 N (40% of the 50 N total thrust); a 5 N grid would be 125 settings, about 5× the compute.
- Seeds 100–109, 200 rounds each.
- [0, 0, 0] runs the RARL loop with no force, which separates the effect of the alternating loop from that of the adversary.
- PPO baseline on the same seeds and steps.

Paragraph 3: selection
- The rule was fixed before the results were read: highest mean return on the DR-combined test, CVaR10 to decide between settings with similar mean.
- The rule gave 10/10/0.
- 20/10/10 was added after reading the results, for its CVaR10 gain (+36% over PPO [CHECK]). Say openly that this second pick is exploratory.

Paragraph 4: the confirmation
- Both settings plus no-DR PPO on 50 new seeds (200–249), 200 rounds, same code.
- Why new seeds: the best of 27 settings on 10 seeds is biased upwards (winner's curse).

**Example draft**

The experiments have two steps: a screen of force limits on 10 seeds, followed by a confirmation of the chosen settings on 50 new seeds.

In the screen, each of the adversary's three force limits $\bar{\mathbf{F}} = [\bar F_u, \bar F_v, \bar M_r]$ (Section 3.x) takes one of the values 0, 10 and 20 (N for surge and sway, N·m for yaw). Every combination of the three is trained, which gives $3 \times 3 \times 3 = 27$ force-limit settings. A setting is written as $[\bar F_u, \bar F_v, \bar M_r]$; for example, [10, 10, 0] means at most 10 N in surge, 10 N in sway and no yaw moment. The values span from no force to 20 N, 40% of the vessel's 50 N total thrust; a grid in steps of 5 N would have needed $5^3 = 125$ settings, about five times the compute. Each setting is trained on seeds 100–109 for 200 rounds. The setting [0, 0, 0] runs the RARL training loop without any force, so it separates the effect of the alternating loop from that of the adversary. A PPO baseline is trained on the same seeds for the same number of steps.

The setting to confirm was chosen by a rule fixed before the screen results were read: the highest mean return on the DR-combined test (Section 3.6), with CVaR10 to decide between settings with similar mean. This gave [10, 10, 0]. A second setting, [20, 10, 10], was added after the results were read, because it gave the largest CVaR10 gain over PPO on the same test (+36%). Since it was picked after the fact, its confirmation is exploratory.

Both settings and the PPO baseline were then trained on 50 new seeds (200–249) for 200 rounds, with the same code as the screen. New seeds are needed because the best of 27 settings on 10 seeds is biased upwards: some of its advantage is luck.

---

## 3.6 Evaluation protocol

**Points to cover**

Paragraph 1: common rules
- All models are tested on the same fixed episodes (episode seeds 1,000,000 onwards), with deterministic policies and no adversary.
- 1000 episodes per model in the calm and DR tests.
- Mean and CVaR10 per model over its episodes; per group, averaged over seeds, and IQM over the seeds' mean returns. 95% bootstrap CIs over seeds (10,000 resamples), each group resampled separately (not paired).

Paragraph 2: calm and DR tests (Table 2)
- Calm = the training conditions: it measures the nominal cost.
- DR-env: current 0.05–0.15 m/s, wind 2.5–7.5 m/s, nominal vessel. Unseen in training.
- DR-vessel: mass, damping and thrust scales each in 0.5–1.5, no wind or current. Unseen for all models.
- DR-combined: both at once. This is the selection test.
- None of the models met wind, current or changed vessel parameters in training, so all three DR tests are unseen conditions.

Paragraph 3: robustness sweeps
- One condition changed at a time on the calm base, to see where each model breaks down.
- Current max 0.1–0.5 m/s; wind max 5–15 m/s; mass and damping scale 0.5–1.5; thrust 0.5–1.0; one stern thruster at 0.5–1.0 (port, starboard).
- Current and wind: drawn between zero and the given maximum each episode, random direction. Vessel parameters: set to exactly the given value.
- 200 episodes per model per condition.

Paragraph 4: attack test
- A fresh adversary trained from scratch against each frozen controller: 409,600 steps, same hyperparameters as the RARL adversary, same seed for all.
- Two attacks: [10, 10, 0] on PPO and RARL 10/10/0; [20, 10, 10] on PPO and RARL 20/10/10 (each RARL setting attacked with its own limits).
- 200 episodes per model with and without the attacker, the same episodes, so the drop is per model.
- Why: tests whether RARL resists a new adversary, not only the one it co-trained with (Pinto et al. 2017).

Paragraph 5: learning curves
- Calm test, every 10th round checkpoint, 100 episodes per checkpoint.

**Example draft**

All models are tested on the same fixed episodes with deterministic policies and, except in the attack test, without an adversary. Episode $i$ uses the seed $10^6 + i$, so every model meets the same paths, target speeds and disturbances in each episode. Each model is tested on 1000 episodes in the calm and DR tests. For each model, the mean return and CVaR10 are computed over its episodes. For each group, these are averaged over seeds, and the IQM is taken over the seeds' mean returns. All group statistics are reported with 95\% bootstrap confidence intervals over seeds (10,000 resamples).

There are four main tests (Table 2). The calm test uses the training conditions and measures what robustness costs in nominal performance. The DR-env test draws current from 0.05–0.15 m/s and wind from 2.5–7.5 m/s, with the nominal vessel. The DR-vessel test draws the mass, damping and thrust scales each from 0.5–1.5, without wind or current. The DR-combined test uses both at once and is the test used to select settings. None of the models met wind, current or changed vessel parameters during training, so all three DR tests measure performance under conditions they have not seen.

**Table 2.** Test conditions (all drawn per episode).

| Test | Current (m/s) | Wind (m/s) | Mass, damping, thrust scale |
|---|---|---|---|
| Calm | 0 | 0 | 1 |
| DR-env | 0.05–0.15 | 2.5–7.5 | 1 |
| DR-vessel | 0 | 0 | 0.5–1.5 |
| DR-combined | 0.05–0.15 | 2.5–7.5 | 0.5–1.5 |

The robustness sweeps change one condition at a time from the calm base, to show where each model starts to fail. They cover maximum current from 0.1 to 0.5 m/s, maximum wind from 5 to 15 m/s, mass and damping scales from 0.5 to 1.5, thrust scales from 0.5 to 1.0, and one stern thruster weakened to 0.5–1.0 while the other stays at full strength. For current and wind, the speed in each episode is drawn between zero and the given maximum, in a random direction. The vessel parameters are set to the given value in every episode. Each model is tested on 200 episodes per condition.

The attack test follows [cite: Pinto 2017]. A fresh adversary is trained from scratch against each frozen controller for 409,600 steps, with the same hyperparameters and seed for every controller. Each RARL setting is attacked with its own force limits, and PPO with both: [10, 10, 0] for PPO and RARL [10, 10, 0], and [20, 10, 10] for PPO and RARL [20, 10, 10]. Each model is tested on the same 200 episodes with and without its attacker, so the drop in return can be compared model by model. The test shows whether RARL resists a new adversary, not only the one it was trained with.

Learning curves are computed on the calm test from every 10th round checkpoint, with 100 episodes per checkpoint.
