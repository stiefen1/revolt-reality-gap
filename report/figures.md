# Figures and tables

Which plot goes where in the report. Every Results figure is made by `make_plots.sh`. Run these from the repo root
with the conda environment active:

```bash
bash scripts/make_plots.sh grid20                   # Fig. 1, 2, 3 and the 27-setting table
bash scripts/make_plots.sh confirm                  # Fig. 4, 5 and the appendix sweep plots
bash scripts/make_plots.sh attack_confirm_10_10_0   # Fig. 6a
bash scripts/make_plots.sh attack_confirm_20_10_10  # Fig. 6b
```

In `results.md`, a line `> **[Figure N here]**` marks where each figure goes in the example drafts (after the paragraph
that first refers to it). The caption drafts below follow the report rule of no colons or semicolons.

Numbering assumes Method has Tables 1 to 3. Change it if Theory or Method get figures.

## Results chapter

| # | Section | File | Shows |
|---|---|---|---|
| Fig. 1 | 4.1 Learning curves | `plots/grid20/learning_curve.png` | calm-test return over 200 rounds, PPO, [0, 0, 0], [10, 10, 0], [20, 10, 10] |
| Fig. 2 | 4.2 Force-limit screen | `plots/grid20/grid_distribution.png` | episode returns of all 27 settings and PPO, DR-combined on top, calm below |
| Fig. 3 | 4.2 Force-limit screen | (a) `plots/grid20/grid_effects_mean_reward.png`, (b) `plots/grid20/grid_effects_cvar10.png` | effect of each force axis on the mean and CVaR10 |
| Table 4 | 4.3 Confirmation | LaTeX in `results.md` (section 4.3) | mean and CVaR10 vs PPO with 95% CIs, four tests |
| Fig. 4 | 4.3 Confirmation | `plots/confirm/episode_strip.png` | single-episode returns, four tests x three models (supervisor's suggestion) |
| Fig. 5 | 4.4 Robustness sweeps | `plots/confirm/robustness_panel.png` | mean and CVaR10 against thrust, damping, port thruster, mass, current, wind |
| Fig. 6 | 4.5 Attack test | (a) `plots/attack_confirm_10_10_0/attack/nominal_vs_attack.png`, (b) `plots/attack_confirm_20_10_10/attack/nominal_vs_attack.png` | return without and with a fresh adversary |

### Caption drafts

**Fig. 1.** Calm-test return during training for PPO and three RARL settings of the screen. Each point is the mean over 10 seeds of the mean return over 100 test episodes per checkpoint, and the band shows one standard deviation over seeds. RARL 0 N is the RARL loop without adversary force, [0, 0, 0].
- Note. The legend says "RARL 0 N". Either keep this caption sentence or relabel the group in the plot.

**Fig. 2.** Episode returns of PPO and the 27 RARL settings of the screen, with 10 seeds and 1000 test episodes per setting. The top panel shows the DR-combined test, which chose the settings for the confirmation, and the bottom panel the calm test, which shows the cost in the training conditions. Dots mark the mean and triangles the CVaR$_{10}$, and the dashed and dotted lines mark PPO's values. The shaded settings were taken to the confirmation.

**Fig. 3.** Effect of each force limit in the screen, as the difference to PPO averaged over the nine settings that share the limit. (a) Mean return. (b) CVaR$_{10}$. Bands show 95% bootstrap confidence intervals over these settings' models, without PPO's own uncertainty.

**Table 4.** Caption already in the LaTeX table in `results.md`.

**Fig. 4.** Returns of single test episodes for PPO and the two RARL settings on 50 new seeds. Each dot is one episode, and every seed contributes the same six randomly drawn test episodes. Bars mark the mean and triangles the CVaR$_{10}$, both over all 1000 episodes per seed.

**Fig. 5.** Mean return (upper panels) and CVaR$_{10}$ (lower panels) as one condition at a time moves away from the calm training conditions, with 50 seeds and 200 episodes per condition. Bands show 95% bootstrap confidence intervals over seeds. The calm test is the point at scale 1 or at 0 m/s. The starboard sweep is left out, since it matches the port sweep.

**Fig. 6.** Return without and with a freshly trained adversary, on the same 200 calm test episodes. (a) Attacker limits [10, 10, 0], PPO against RARL [10, 10, 0]. (b) Attacker limits [20, 10, 10], PPO against RARL [20, 10, 10]. Labels give the change from the return without an adversary.

### LaTeX template

```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figures/grid_distribution.png}
  \caption{...}
  \label{fig:grid-distribution}
\end{figure}

% Two subfigures (Fig. 3 and Fig. 6), needs \usepackage{subcaption}
\begin{figure}[htbp]
  \centering
  \begin{subfigure}{0.49\textwidth}
    \includegraphics[width=\textwidth]{figures/attack_10_10_0.png}
    \caption{Attacker limits [10, 10, 0]}
  \end{subfigure}
  \hfill
  \begin{subfigure}{0.49\textwidth}
    \includegraphics[width=\textwidth]{figures/attack_20_10_10.png}
    \caption{Attacker limits [20, 10, 10]}
  \end{subfigure}
  \caption{...}
  \label{fig:attack}
\end{figure}
```

Fig. 3 is three panels wide per plot, so stack (a) above (b) at full width instead of side by side.

## Appendix

| What | File |
|---|---|
| All 27 screen settings, mean, IQM, CVaR10 with CIs, per test | `plots/grid20/table.md` |
| Table 5, sweep numbers at the strongest level of each sweep | `results.md`, section 4.4 |
| Each sweep with mean, IQM, CVaR20 and CVaR10 (incl. starboard) | `plots/confirm/robustness_{thrust,damping,port,starboard,mass,current,wind}.png` |
| Confirmation learning curve (50 seeds) | `plots/confirm/learning_curve.png` |

## Not used

- `plots/grid20/grid_heatmap_*.png`, replaced by Fig. 2.
- `plots/confirm/improvement_*.png`, their x-axis is the surge limit, which doesn't suit a comparison of two settings.
- `plots/grid20/grid_tradeoff_*.png`, `grid_single_axis.png`, the per-test `percentile.png` and `reward_distribution.png`.
