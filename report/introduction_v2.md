# 1 Introduction (draft v2)

<!-- Inspiration draft. Keys match the .bib entries below. Entries marked TODO or "verify" must be checked before submission. Placeholders in {braces}. Target: ~1–1.25 pages. -->

## Outline

| # | Purpose (supervisor's question) | Key message | Sources |
|---|---|---|---|
| P1 | What problem, why important? | Autonomous vessels must track trajectories accurately; model-based control needs an accurate model; RL is an alternative and has been used on vessels | dnv2014revolt, fossen2021handbook (+ NMPC source TODO), martinsen2018straight, woo2019drl, wang2023naturalwaters, monnet_revolt_rl, alfheim2018dp |
| P2 | Why important? | Simulation-trained policies meet the reality gap, also observed on ReVolt; training at sea is slow and risky | aljalbout2025realitygap, overeng2021dp |
| P3 | How do others solve it? | Common approaches (not an exhaustive list): system identification, domain randomization (also on vessels), robust/adversarial RL; domain adaptation in half a sentence | aljalbout2025realitygap, martinsen2020varying, yu2017preparing, tobin2017dr, peng2018simtoreal, slawik2024dr, batista2024simtoreal, batista2025fieldtests, kumar2021rma, pinto2017rarl |
| P4 | What is missing, why RARL? | RARL needs only a force budget, not known parameter ranges; adversarial training used for an AUV and maritime motion planning, but not (to the author's knowledge) surface-vessel trajectory tracking; unclear which errors a push covers and how to choose the limits | wang2024auvadversarial, muller2025falsification |
| P5 | What do we do? | Research question: RARL without DR vs PPO, tested on unseen wind, current and vessel errors | — |
| P6 | Contributions + layout | Force-limit study; 50-seed comparison; chapter overview | — |

---

## Text

```latex
Autonomous surface vessels could make short-sea shipping cheaper, cleaner and safer. One example is DNV's ReVolt, a concept for an unmanned, battery-powered vessel for short-sea cargo transport \parencite{dnv2014revolt}. To operate without a crew, such a vessel must follow a planned trajectory accurately in wind and current, even though its dynamics are only partly known. Model-based controllers such as nonlinear model predictive control (NMPC) do this well when the vessel's dynamics are accurately known \parencite{fossen2021handbook}, but identifying the parameters of such a model is costly, and the result is never exact. Deep reinforcement learning (RL) offers an alternative to model-based control: a control policy is learned by interacting with a simulator, without hand-designing the control law. RL has been used for path following and trajectory tracking of surface vessels \parencite{martinsen2018straight, woo2019drl, wang2023naturalwaters}. This report builds on the RL formulation of trajectory tracking for the model-scale ReVolt \parencite{monnet_revolt_rl}, a 1:20 model of the vessel with azimuth thrusters \parencite{alfheim2018dp}.

A problem with training a policy in simulation is that the real vessel differs from the model: its mass, damping and thrust are not exactly as simulated, and neither are the wind and current it meets. This mismatch is known as the reality gap \parencite{aljalbout2025realitygap}. A policy can rely on details of the simulator that do not hold on the real vessel, and then perform poorly or fail after deployment. This has been seen on ReVolt: an RL controller for dynamic positioning, trained in simulation, still reached its setpoints in model-scale sea trials, but a bow thruster that behaved differently from the simulated one caused oscillations, especially in heading, and a larger tracking error and energy use than a classical controller \parencite{overeng2021dp}. Since an RL policy learns by trial and error over millions of steps, training it on the real vessel would be slow and would risk collisions and wear on the thrusters, so the policy should be made robust in simulation before it is tested on the water.

Common approaches to the reality gap include system identification, domain randomization and robust reinforcement learning \parencite{aljalbout2025realitygap}. The first is to make the simulator more similar to the real vessel through system identification \parencite{martinsen2020varying, yu2017preparing}. This reduces the gap but never removes it, and each new vessel or operating condition needs new identification. The second is domain randomization (DR): the simulator's parameters are drawn from a range in every training episode, so that the real system looks like one more sample from that range \parencite{tobin2017dr, peng2018simtoreal}. DR has also been used to transfer RL controllers for surface vessels from simulation to field tests \parencite{slawik2024dr, batista2024simtoreal, batista2025fieldtests}. It works well when the designer knows which parameters differ and by how much, but it gives no protection outside the chosen ranges, and very wide ranges can make the policy overly cautious. A related family, domain adaptation, adapts the policy to the real system during deployment \parencite{kumar2021rma}. The third approach is robust RL, which trains the policy for the worst case within a set of disturbances. In Robust Adversarial Reinforcement Learning (RARL) \parencite{pinto2017rarl}, the controller, called the protagonist, is trained together with an adversary that applies bounded forces to the system, as a two-player zero-sum game. On simulated locomotion tasks, this made the protagonist more robust to changes in mass and friction that it never saw in training.

RARL is attractive for vessels because it needs less prior knowledge than DR. DR requires the designer to choose which parameters vary and over which ranges. RARL only requires a bound on the force the adversary may apply, so it may help when the mismatch between simulator and vessel is not known in advance. Adversarial training has been applied to depth control of an underwater vehicle \parencite{wang2024auvadversarial} and, in a related form that searches for hard scenarios, to maritime motion planning \parencite{muller2025falsification}, but, to the author's knowledge, not to trajectory tracking of a surface vessel. {CHECK with a Google Scholar search before keeping this claim.} It is also not clear which model errors an adversary that only pushes the vessel covers: an error in mass, for example, does not act like an external force. Nor is it clear how the force limits should be chosen.

This report asks whether RARL can reduce the reality gap for vessel trajectory tracking. A controller is trained with RARL in calm water on the nominal vessel model, without DR, so the adversary is the only disturbance it meets during training. It is then tested on wind, current and vessel parameters it has never seen, which stand in for the reality gap in simulation. The questions are whether it is more robust than a PPO controller trained under the same conditions, and how much nominal performance it gives up in return.

The contributions are:
\begin{itemize}
  \item A study of the adversary's force limits for RARL on a vessel: surge, sway and yaw limits each in $\{0, 10, 20\}$ (N, N, Nm), 27 settings with 10 seeds each, compared with PPO.
  \item A 50-seed comparison of two selected settings with PPO on calm water, randomized wind, current and vessel parameters, one-at-a-time robustness sweeps and an attack by a freshly trained adversary. {Add the main finding in one clause once the results are in.}
\end{itemize}

Section~2 presents the vessel model and the RL background, Section~3 the training and evaluation setup, Section~4 the results and discussion, and Section~5 the conclusion and further work.
```

### Still open in the text

- **NMPC citation:** `fossen2021handbook` may not cover NMPC. Check its index, or take an NMPC vessel-tracking source from the reference list of `wang2023naturalwaters` (which compares RL with NMPC), or ask Stephen what the repo's NMPC baseline is based on.
- **`overeng2021dp` sentence:** checked against Section 4.2 (sea trial) of the paper. Mixed result: setpoints reached in about the same time as in simulation, but bow-thruster friction and asymmetry (not in the digital twin) gave oscillations in sway and yaw, a larger IAE than the classical IPI baseline, and much higher energy use. The authors write that the DRL method "was less robust to changes in the dynamics between simulation and real life".
- **P4 claim:** verify that no RARL/adversarial work on surface-vessel trajectory tracking exists.
- **"very wide ranges can make the policy overly cautious":** no citation yet; cite one if you find it, or drop the clause.
- **1:20 scale and azimuth thrusters:** check in `alfheim2018dp`.

---

## .bib entries

All entries are in `report/references.bib` (one copy of each key, same keys as the text above). Upload that file to Overleaf as `references.bib`.


Not used in the introduction any more (dropped or moved): meyer2020taming, jakobi1995noise, morimoto2005robust, tessler2019action, vinitsky2020populations, pan2019riskaverse, moos2022review, muratore2022review. zhao2020simtoreal is kept in the .bib only in case it is used elsewhere. Sutton & Barto and Agarwal et al. belong in Theory/Method.
