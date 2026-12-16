# 2 Theory

<!-- DRAFT. Every [cite: ...] and [CHECK] must be verified before submission.
How to use this file: each subsection starts with "Points to cover". Write one or two
sentences of your own for each point. The "Example draft" below the points shows one way to
write it. The order of the points is the order of the paragraphs.
Target length: about 2 pages. Cite textbooks instead of deriving anything.
Domain randomization has no section of its own: it is only related work (Introduction). -->

Opening (one sentence): what the chapter covers.

> Example: This chapter introduces the vessel model, reinforcement learning with PPO, robust adversarial reinforcement learning, and the statistics used to compare the controllers.

---

## 2.1 Vessel model

**Points to cover**

Paragraph 1: the equations of motion
- The 3-DOF manoeuvring model (surge, sway, yaw) of Fossen (cite).
- State: position and heading $\boldsymbol\eta = [N, E, \psi]^\top$, body-frame velocities $\boldsymbol\nu = [u, v, r]^\top$.
- Two equations: kinematics $\dot{\boldsymbol\eta} = \mathbf R(\psi)\boldsymbol\nu$ and kinetics $\mathbf M\dot{\boldsymbol\nu} + \mathbf C(\boldsymbol\nu)\boldsymbol\nu + \mathbf D\boldsymbol\nu = \boldsymbol\tau + \boldsymbol\tau_{\text{ext}}$.
- One line per term: $\mathbf M$ inertia incl. added mass, $\mathbf C$ Coriolis and centripetal, $\mathbf D$ linear damping, $\boldsymbol\tau$ thruster forces, $\boldsymbol\tau_{\text{ext}}$ external forces.
- No derivation; the matrices are given in the appendix or by citation.

Paragraph 2: ReVolt and its thrusters
- ReVolt model: 3 m long, 0.72 m wide (cite the working paper / NTNU thesis for the parameters).
- Two stern azimuth thrusters (and a bow thruster, unused here).
- Each thruster force is $f_i = k\, n_i |n_i|$ in the direction of its azimuth angle $\alpha_i$; together they give $\boldsymbol\tau(\boldsymbol\alpha, \mathbf n)$.
- Angles and speeds follow their commands with a first-order lag (time constants 3 s and 1 s).

Paragraph 3: external forces
- $\boldsymbol\tau_{\text{ext}}$ is the sum of wind, current and (in RARL) the adversary's force.
- Wind: quadratic in the relative wind speed, with drag coefficients and projected areas.
- Current: enters through the velocity relative to the water; with linear damping it gives a force $\mathbf D \boldsymbol\nu_c$, about 600 N per m/s in sway.
- Why this matters: it sets the scale. A 0.15 m/s cross current pushes with about 90 N in sway, while the adversary's limits are 10–20 N. (Results 4.4 uses this.)
- The adversary's force enters exactly like these forces: as an extra term in $\boldsymbol\tau_{\text{ext}}$.

**Example draft**

The vessel is modelled with the three-degree-of-freedom manoeuvring model of Fossen [cite: Fossen 2021], which describes the motion in surge, sway and yaw. The position and heading are $\boldsymbol\eta = [N, E, \psi]^\top$ in the north-east frame, and the velocities $\boldsymbol\nu = [u, v, r]^\top$ are given in the body frame. The motion is described by

$$
\dot{\boldsymbol\eta} = \mathbf R(\psi)\,\boldsymbol\nu, \qquad
\mathbf M\dot{\boldsymbol\nu} + \mathbf C(\boldsymbol\nu)\,\boldsymbol\nu + \mathbf D\,\boldsymbol\nu = \boldsymbol\tau + \boldsymbol\tau_{\text{ext}},
$$

where $\mathbf R(\psi)$ rotates body-frame velocities into the north-east frame, $\mathbf M$ is the inertia matrix including added mass, $\mathbf C(\boldsymbol\nu)$ contains the Coriolis and centripetal terms, and $\mathbf D$ is a linear damping matrix. $\boldsymbol\tau$ is the force from the thrusters and $\boldsymbol\tau_{\text{ext}}$ the sum of all external forces. The parameters of the model are given in Appendix A.

The ReVolt model vessel is 3 m long and 0.72 m wide [cite: Monnet et al.; CHECK source of parameters]. It has two azimuth thrusters at the stern and a bow thruster, which is not used in this work. Thruster $i$ produces a force $f_i = k\,n_i|n_i|$, where $n_i$ is the propeller speed, in the direction set by its azimuth angle $\alpha_i$. Together, the two thrusters give the force vector $\boldsymbol\tau(\boldsymbol\alpha, \mathbf n)$. The angles and speeds do not change instantly but follow their commands with first-order lags, with time constants of 3 s and 1 s.

The external force $\boldsymbol\tau_{\text{ext}}$ is the sum of the forces from wind, current and, in RARL, the adversary. The wind force grows with the square of the wind speed relative to the vessel, scaled by drag coefficients and the vessel's projected areas [cite: Fossen 2021]. Current acts through the vessel's velocity relative to the water, so with linear damping it adds a force $\mathbf D\boldsymbol\nu_c$, where $\boldsymbol\nu_c$ is the current velocity in the body frame. Since the sway damping is about 600 N per m/s, a cross current of 0.15 m/s pushes the vessel sideways with about 90 N. For comparison, the vessel's two thrusters give at most 50 N together, and the adversary's force limits are 10–20 N. The adversary's force enters the model in the same way, as an extra term in $\boldsymbol\tau_{\text{ext}}$.

---

## 2.2 Reinforcement learning and PPO

**Points to cover**

Paragraph 1: the RL problem
- The control task is a Markov decision process (MDP): state $s_t$, action $a_t$, reward $r_t$, transition to $s_{t+1}$, discount factor $\gamma$ (cite Sutton & Barto).
- A policy $\pi_\theta(a \mid s)$, here a neural network with parameters $\theta$, chooses the action.
- The goal: maximize the expected discounted return (one equation).
- The controller sees an estimate of the state, not the state itself. Mention in one clause; no POMDP theory.

Paragraph 2: PPO
- PPO (cite Schulman 2017): on-policy, actor-critic; a policy network (actor) and a value network (critic).
- Collects a batch of experience with the current policy, then updates for a few epochs.
- The clipped objective (one equation) keeps each update close to the old policy, which makes training stable.
- Advantages from GAE (cite), using the critic.
- Why PPO: stable, widely used for continuous control, used in the earlier work on this vessel; implementation from Stable-Baselines3 (cite Raffin 2021).

**Example draft**

Reinforcement learning (RL) treats the control task as a Markov decision process (MDP) [cite: Sutton & Barto 2018]. At each time step $t$ the agent observes the state $s_t$, takes an action $a_t$ and receives a reward $r_t$, and the environment moves to a new state $s_{t+1}$. The actions are chosen by a policy $\pi_\theta(a \mid s)$, here a neural network with parameters $\theta$. The goal is to find the parameters that maximize the expected discounted return,

$$
J(\theta) = \mathbb E_{\pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right],
$$

where $\gamma \in [0, 1)$ is the discount factor. In this work, the controller observes an estimate of the vessel's state rather than the state itself (Section 3.1).

Proximal Policy Optimization (PPO) [cite: Schulman et al. 2017] is an on-policy actor-critic method. It trains a policy network (the actor) together with a value network (the critic), which estimates the expected return from each state. PPO alternates between collecting a batch of experience with the current policy and updating the networks on that batch for a few epochs. To keep each update from moving the policy too far, it maximizes the clipped objective

$$
L^{\text{CLIP}}(\theta) = \mathbb E_t\left[\min\left(\rho_t(\theta)\hat A_t,\ \operatorname{clip}\left(\rho_t(\theta), 1-\epsilon, 1+\epsilon\right)\hat A_t\right)\right],
\qquad \rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)},
$$

where $\hat A_t$ is the advantage, estimated with generalized advantage estimation [cite: Schulman et al. 2016], and $\epsilon$ is the clip range. PPO is used here because it is stable, widely used for continuous control, and was used in earlier work on this vessel [cite: Monnet et al.]. The implementation is from Stable-Baselines3 [cite: Raffin et al. 2021].

---

## 2.3 Robust adversarial reinforcement learning

**Points to cover**

Paragraph 1: the idea and the game
- RARL (cite Pinto 2017): the mismatch between simulator and reality is modelled as a disturbance applied by a second agent, the adversary.
- Two players: protagonist policy $\mu$ (the controller) and adversary policy $\nu$ (the disturbance).
- Zero-sum: the protagonist gets $r_t$, the adversary $-r_t$.
- The adversary's action is a bounded force added to the dynamics; the bound limits how strong the disturbance can be.
- The max–min objective (one equation).

Paragraph 2: the training loop
- Alternating training (Pinto Alg. 1): in each round, the protagonist trains against the frozen adversary, then the adversary trains against the frozen protagonist.
- Each player is an ordinary RL learner (here PPO) and sees the other as part of the environment.
- No guarantee of reaching an equilibrium; in practice, a fixed number of rounds.
- Round 1: the adversary is untrained, so it acts as random pushes.

Paragraph 3: why it should give robustness, and the limit
- A controller that copes with the worst bounded push should also cope with real model errors whose effect resembles such a push.
- Only needs a force bound, not knowledge of which parameters differ (contrast with DR in one clause, refer to the Introduction).
- Limit: errors that do not act like an external force, such as a wrong mass (inertia), are not covered directly. Results 4.4 tests this.

**Example draft**

Robust adversarial reinforcement learning (RARL) [cite: Pinto et al. 2017] models the mismatch between simulator and reality as a disturbance applied by a second agent, the adversary. The controller, called the protagonist, has the policy $\mu$, and the adversary has the policy $\nu$. Both act at every step: the protagonist's action controls the vessel, and the adversary's action is a force added to the dynamics, bounded by fixed limits. The game is zero-sum: the protagonist receives the reward $r_t$ and the adversary receives $-r_t$. The protagonist thus seeks the policy that does best against the worst adversary within the bounds,

$$
\mu^\ast = \arg\max_{\mu}\ \min_{\nu}\ \mathbb E_{\mu, \nu}\left[\sum_{t=0}^{T} \gamma^t r_t\right].
$$

The two players are trained in alternation (Algorithm 1 in [cite: Pinto et al. 2017]). In each round, the protagonist is trained for a number of steps while the adversary is frozen, and then the adversary is trained while the protagonist is frozen. Each player is an ordinary RL learner, here PPO, and sees the other player as part of the environment. There is no guarantee that this reaches an equilibrium, so training runs for a fixed number of rounds. In the first round the adversary is untrained, so its randomly initialized policy acts as random pushes.

The idea behind RARL is that a controller that copes with the worst bounded push should also cope with model errors whose effect resembles such a push. Unlike domain randomization, RARL does not need to know which parameters differ between simulator and reality, only how large a force the disturbance may have (Section 1). The adversary can only apply forces, however. Errors that act differently, such as a wrong mass, which changes how the vessel responds to every force, are not covered directly. Section 4.4 tests this.

---

## 2.4 Evaluation statistics

**Points to cover**

Paragraph 1: the three statistics
- The return of one episode is the sum of its rewards; each model is tested on many episodes, each training seed gives one model.
- Mean return: the expected performance.
- CVaR10 (cite Rockafellar & Uryasev 2000, or Pinto 2017 who use it): the mean of the worst 10% of episodes; measures how bad the bad cases are. Why: a robust controller should first of all improve the worst cases.
- IQM (cite Agarwal 2021): the mean of the middle 50% of the seeds' mean returns; robust to a few unusually good or bad seeds.

Paragraph 2: confidence intervals
- 95% bootstrap confidence intervals over seeds (cite Efron, or Agarwal 2021).
- Resample seeds, not episodes, because the training seeds are the independent unit.
- Each group resampled separately (not paired).

**Example draft**

The return of an episode is the sum of its rewards. Each trained model is tested on many episodes, and each training seed gives one model, so the results have two levels: episodes within a model, and models within a group. Three statistics summarize them. The mean return measures expected performance. The conditional value at risk CVaR$_{10}$ is the mean return of the worst 10\% of a model's episodes [cite: Rockafellar & Uryasev 2000], as used to measure robustness in [cite: Pinto et al. 2017]. It shows how bad the bad cases are, which is what a robust controller should improve first. The interquartile mean (IQM) is the mean of the middle 50\% of the seeds' mean returns [cite: Agarwal et al. 2021]. Unlike the mean, it is not dominated by a few unusually good or bad seeds.

Each group statistic is reported with a 95\% confidence interval from a bootstrap over seeds [cite: Efron & Tibshirani 1993; Agarwal et al. 2021]. The seeds are resampled with replacement and the statistic is recomputed many times, and the interval spans the middle 95\% of the results. Seeds, not episodes, are resampled because the training seeds are the independent unit: episodes from the same model share its strengths and weaknesses. Each group is resampled separately.

---

## References used above (verify each)

- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. NeurIPS.
- Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Fossen, T. I. (2021). Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd ed. Wiley.
- Monnet, S., ..., Johansen, T. A. Reinforcement Learning for Trajectory Tracking of a Model Vessel (working paper; ask Stephen how to cite).
- Pinto, L., Davidson, J., Sukthankar, R., Gupta, A. (2017). Robust adversarial reinforcement learning. ICML.
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. JMLR 22(268).
- Rockafellar, R. T., Uryasev, S. (2000). Optimization of conditional value-at-risk. Journal of Risk 2(3).
- Schulman, J., Moritz, P., Levine, S., Jordan, M., Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. ICLR.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Sutton, R. S., Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed. MIT Press.
