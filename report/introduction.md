# 1 Introduction

<!-- DRAFT. Every [cite: ...] and [CHECK] must be verified before submission. Placeholders in {braces}. -->

Autonomous surface vessels are being developed for tasks such as short-sea cargo transport. DNV's ReVolt, for example, is a concept for an unmanned, battery-powered short-sea vessel [cite: DNV 2014]. Such a vessel must follow a planned trajectory accurately while wind, current and its own uncertain dynamics push it off course. Model-based controllers such as nonlinear model predictive control (NMPC) can do this well when an accurate vessel model is available [cite: Fossen 2021], but the model is uncertain and costly to identify. Deep reinforcement learning (RL) offers an alternative: a control policy is learned from interaction with a simulator, without hand-designing the control law. RL has been used for path following and trajectory tracking of surface vessels [cite: Martinsen & Lekkas 2018; Meyer et al. 2020]. This report builds on a trajectory-tracking formulation for the model-scale ReVolt [cite: Monnet et al., working paper], a {1:20 [CHECK]} model of the concept vessel with azimuth thrusters.

A policy trained in simulation is only as good as the simulator. The real vessel's mass, damping and thruster performance differ from the model, and so do the wind and current it meets. This mismatch is known as the reality gap [cite: Jakobi et al. 1995]. A policy can learn to rely on details of the simulator that do not hold on the real vessel, and then perform worse, or fail, after deployment. Training directly on the real ReVolt is slow and puts the vessel at risk, so the policy should be made robust in simulation before it is tested on the water.

Several approaches to the reality gap exist [cite: Zhao et al. 2020]. One is to make the simulator more accurate through system identification, which is costly and never complete. A second is domain randomization (DR): the simulator's parameters are drawn from a range during training, so that the real system looks like one more sample from that range [cite: Tobin et al. 2017; Peng et al. 2018]. DR works well when the designer knows which parameters differ between simulation and reality and by how much, but it gives no guarantee outside the chosen ranges. A third approach is robust and adversarial RL, which treats the mismatch as a disturbance and trains against the worst case [cite: Morimoto & Doya 2005]. In Robust Adversarial Reinforcement Learning (RARL) [cite: Pinto et al. 2017], a protagonist policy is trained together with an adversary that applies bounded destabilizing forces, as a two-player zero-sum game. Later work extends the idea with adversaries that perturb the actions [cite: Tessler et al. 2019] or with a population of adversaries [cite: Vinitsky et al. 2020]. Outside RL, classical robust control and NMPC remain the standard ways of handling model uncertainty for vessels [cite: Fossen 2021].

RARL is attractive for the reality gap because it needs less prior knowledge than DR. DR needs the designer to choose which parameters vary and by how much. RARL only needs a bound on the force the adversary may apply. It may therefore help when the mismatch between simulator and vessel is not known in advance. The adversary can only apply forces, however, so it is not clear which model errors it covers. {Literature search pending: whether RARL has been applied to vessel trajectory tracking before. [CHECK]}

This report asks whether RARL can reduce the reality gap for vessel trajectory tracking. A controller is trained with RARL in calm water on the nominal vessel, without domain randomization, so the adversary is the only disturbance it meets in training. It is then tested on wind, current and vessel parameters it never saw, which stand in for the reality gap in simulation. The questions are whether it is more robust than PPO trained under the same conditions, and what it costs in nominal performance.

The contributions are:

- A study of the adversary's force limits for RARL on a vessel trained without DR: surge, sway and yaw limits each in {0, 10, 20}, 27 settings over 10 seeds.
- A 50-seed comparison of the chosen settings with PPO trained under the same conditions, on calm water, randomized wind, current and vessel parameters, robustness sweeps and an attack by a freshly trained adversary. {PENDING: confirmation run.}

Section 2 gives the vessel model and the RL background, Section 3 the training and evaluation setup, Section 4 the results with discussion, and Section 5 the conclusion and further work.

---

## References used above (verify each: authors, year, venue)

- DNV GL (2014). ReVolt – next generation short sea shipping. https://www.dnv.com/news/2014/revolt-next-generation-short-sea-shipping-7279/
- Fossen, T. I. (2021). Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd ed. Wiley.
- Jakobi, N., Husbands, P., Harvey, I. (1995). Noise and the reality gap: The use of simulation in evolutionary robotics. ECAL.
- Martinsen, A. B., Lekkas, A. M. (2018). Curved path following with deep reinforcement learning: Results from three vessel models. OCEANS.
- Meyer, E., Robinson, H., Rasheed, A., San, O. (2020). Taming an autonomous surface vehicle for path following and collision avoidance using deep reinforcement learning. IEEE Access.
- Monnet, S., ..., Johansen, T. A. Reinforcement Learning for Trajectory Tracking of a Model Vessel (working paper; ask the supervisor how to cite it).
- Morimoto, J., Doya, K. (2005). Robust reinforcement learning. Neural Computation.
- Peng, X. B., Andrychowicz, M., Zaremba, W., Abbeel, P. (2018). Sim-to-real transfer of robotic control with dynamics randomization. ICRA.
- Pinto, L., Davidson, J., Sukthankar, R., Gupta, A. (2017). Robust adversarial reinforcement learning. ICML.
- Tessler, C., Efroni, Y., Mannor, S. (2019). Action robust reinforcement learning and applications in continuous control. ICML.
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., Abbeel, P. (2017). Domain randomization for transferring deep neural networks from simulation to the real world. IROS.
- Vinitsky, E., Du, Y., Parvate, K., Jang, K., Abbeel, P., Bayen, A. (2020). Robust reinforcement learning using adversarial populations. arXiv.
- Zhao, W., Peña Queralta, J., Westerlund, T. (2020). Sim-to-real transfer in deep reinforcement learning for robotics: a survey. IEEE SSCI.
