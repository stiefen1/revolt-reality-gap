# Abstract and Conclusion drafts (2026-12-12)

No colons or semicolons in the prose, \% for percent. Citations use biblatex (\parencite/\textcite); switch to \citep/\citet for natbib.

## Abstract

```latex
\begin{abstract}
Deep reinforcement learning (RL) controllers for autonomous vessels are trained in simulation, but the real vessel and its environment differ from the simulator, and this reality gap can make a policy fail after deployment. This report studies whether Robust Adversarial Reinforcement Learning (RARL), in which the controller is trained against an adversary that pushes the vessel with bounded forces, can reduce this gap for trajectory tracking of the model-scale vessel ReVolt. Controllers are trained with RARL and with standard Proximal Policy Optimization (PPO) in calm water on the nominal vessel model. A screen of 27 force limits on 10 seeds selects two settings, which are then compared with PPO on 50 new seeds under randomized wind, current and vessel parameters, in one-at-a-time robustness sweeps and against a freshly trained adversary. The pre-selected setting raises the mean return of the worst 10\% of episodes by 21\% when wind, current and vessel parameters are randomized together, and by 11--15\% when the thrust is reduced, the damping increased or one thruster weakened. It does not raise the mean return under any tested mismatch, gives no gain for a changed mass, current or wind, and loses 15\% of the return in calm water. A new adversary finds weaknesses in RARL as easily as in PPO. RARL thus improves the worst cases for model errors that act like a loss of force, but does not give robustness in general.
\end{abstract}
```

## Conclusion

```latex
\section{Conclusion}

This report asked whether RARL can reduce the reality gap for trajectory tracking of a model vessel. Controllers trained with RARL and with PPO in calm water, without domain randomization, were compared under wind, current and vessel parameters they had never seen.

RARL improved the worst cases but not the average. The pre-selected setting $[10, 10, 0]$ raised $\mathrm{CVaR}_{10}$ by 21\% under combined randomization and by 11--15\% under reduced thrust, higher damping or a weakened thruster, while its mean return was never significantly higher than that of PPO. It gave no gain for a changed mass, current or wind, and it lost 15\% of the return in calm water. A freshly trained adversary found weaknesses in RARL as easily as in PPO, so the controller had learned to counter its own adversary rather than bounded forces in general. RARL is therefore worth its cost only when the worst cases matter more than the average performance, and when the expected model errors act like a loss of force on the vessel. The force limits had a large effect, and a larger force budget only added to the calm-water cost.

The results suggest several ways to improve performance.
\begin{itemize}
  \item \textbf{Several adversaries.} The co-trained adversary settled on a narrow strategy close to its limits. Training against a population of adversaries \parencite{vinitsky2020rap} would expose the controller to more varied disturbances and could help it resist new ones.
  \item \textbf{An adversary that changes the model.} An added force cannot change how the vessel responds to every force, which is why RARL gave no gain for mass errors. An adversary that perturbs the mass and damping within bounds would cover these errors directly.
  \item \textbf{Larger forces, added gradually.} Current and wind exert forces far larger than the adversary limits. A force limit that grows during training could cover them without paying the calm-water cost of a large limit from the start.
  \item \textbf{Richer observations.} The controller observes only the initial current and no wind. Observing estimates of both would let it compensate for them instead of reacting only to the tracking error.
  \item \textbf{Reward.} The reward rewards speed magnitude rather than progress along the path. Fixing this is left for the master thesis.
\end{itemize}

The final test of any method for the reality gap is the real vessel. The next step is therefore to run the PPO and RARL controllers on the model-scale ReVolt and see whether the gains in the worst cases found in simulation carry over to the water.
```

## New reference (verify on arXiv 2008.01825 before submitting)

Also add one sentence on it to the Introduction, so the Conclusion doesn't bring in a new method.

```bibtex
@misc{vinitsky2020rap,
  author = {Vinitsky, Eugene and Du, Yuqing and Parvate, Kanaad and Jang, Kathy and Abbeel, Pieter and Bayen, Alexandre},
  title  = {Robust Reinforcement Learning using Adversarial Populations},
  year   = {2020},
  eprint = {2008.01825},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

## Remaining to-do (deadline 2026-12-16 23:59, Inspera)

1. SDG sustainability paragraph (required by TTK4550), e.g. in the Introduction.
2. Cut Section 4.6 down to "Limitations" (the answer now sits in the Conclusion).
3. Short reasons for implementation details (supervisor comment 3): 1 Hz control / 5-step action hold, two target points 3 s apart, path generation rules, reward from the true state, 50x angle weight, no early termination, one env per player and 20,480 steps per phase, minibatch 256.
4. One sentence in 2.3 on why training against pushes should give robustness.
5. Earlier fixes: empty half-pages (floats), consistent figure labels ([10, 10, 0] vs 10/10/0, round vs iteration), remove in-figure titles/footnotes, Fig. 6 y-label "return", Table 4 label N_v -> N_rdot, "-0" -> "0", "fifteen times" clarify which limit, IQM used or removed, title page details.
6. Resolve the supervisor's Overleaf comments.
