# 4 Results

<!-- DRAFT. How to use this file: as in theory.md and method.md. Each subsection starts with
"Points to cover"; the "Example draft" below shows one way to write it.
Pattern for every subsection: what the figure shows -> the main observation, with a number ->
why -> what it means for the research question. Don't repeat every number the figure shows.
Target length: about 5-6 pages (length is not a hard limit), 7 figures/tables, all made by make_plots.sh:
Fig. 1 learning curve, plots/grid20/learning_curve.png (4.1)
Fig. 2 episode returns of all 27 settings, DR-combined on top, calm below, plots/grid20/grid_distribution.png (4.2)
Fig. 3 per-axis effects, plots/grid20/grid_effects_cvar10.png and grid_effects_mean_reward.png (4.2)
Table 4 confirmation (4.3)
Fig. 4 episode returns as dots, four tests x three models, plots/confirm/episode_strip.png (4.3, supervisor's suggestion,
  style of Monnet et al. 2026 Fig. 14)
Fig. 5 all robustness sweeps, mean and CVaR10, plots/confirm/robustness_panel.png (4.4)
Fig. 6 attack test, plots/attack_confirm_{10_10_0,20_10_10}/attack/nominal_vs_attack.png side by side (4.5)
Full list, captions and placement: figures.md. In the example drafts, "> **[Figure N here]**" marks where each one goes.
Appendix: table of the 27 settings (plots/grid20/table.md), Table 5 sweep numbers, plots/confirm/robustness_*.png,
plots/confirm/learning_curve.png. Not used: the grid heatmaps (replaced by Fig. 2), improvement_overview*.png.

Storyline (revised 2026-12-11 after the confirmation): 4.1-4.2 how the settings were chosen (kept short,
screen-only claims that the 50 seeds did not confirm are left out), 4.3 what the confirmation shows on the
DR tests, 4.4 which errors the gain covers, 4.5 why it covers only those, 4.6 the answer to the research
question, the practical view and the limitations. The research question is answered once, in 4.6.

Status (2026-12-11): all sections have points and example drafts. Numbers: grid20 from
results/grid20/*/summary_groups.csv, plots/grid20/grid_summary_*.csv and results/grid20/learning_curve/checkpoints.csv,
confirmation from results/confirm and results/attack_confirm_*.
All figures exist (make_plots.sh grid20 and confirm).
Percentages are the difference to PPO in the same test: (RARL - PPO) / PPO. -->

Opening (one sentence): what the chapter shows, in order.

> Example: This chapter first shows the training curves and the force-limit screen, which chose the settings for the confirmation, and then compares the chosen settings with PPO on 50 new seeds in the calm and DR tests, the robustness sweeps and the attack test.

---

## 4.1 Learning curves

**Figure:** calm-test return against training steps for PPO, RARL [0, 0, 0], [10, 10, 0] and [20, 10, 10], mean over seeds with a ± one standard deviation band: `plots/grid20/learning_curve.png` (made by `bash scripts/make_plots.sh grid20`; "RARL 0 N" in the legend is [0, 0, 0]). Keep this one as the figure (only it has the [0, 0, 0] control); the confirmation's curve (`plots/confirm/learning_curve.png`, 50 seeds, no [0, 0, 0]) looks the same and needs one sentence.

**Points to cover**

Paragraph 1: are 200 rounds enough?
- What the figure shows.
- Most of the learning happens in the first 100 rounds (2,048,000 steps). From round 100 to 200 the calm return changes little: PPO +2.9%, [0, 0, 0] −1.4%, [10, 10, 0] +1.9%, [20, 10, 10] −1.1%; over all 27 RARL settings the median change is +0.4%.
- So 200 rounds is enough: the curves are flat, and longer training would not change the comparison.
- Both grid20 and the confirmation use 100 calm-test episodes per checkpoint (grid20 rerun 2026-12-09; the old 20-episode curve is in results/grid20/learning_curve_20eps on Idun).

Paragraph 2: spread between seeds
- The seeds differ a lot: at round 200, the PPO seeds range from 4782 to 6353 on the calm checkpoints, [20, 10, 10] from 3622 to 4988.
- This spread is why the comparison uses many seeds and confidence intervals over seeds.

**Example draft**

Figure 1 shows the calm-test return during training for PPO and three RARL settings. Most of the learning happens in the first 100 rounds. Between round 100 and round 200 the return changes by only +2.9% for PPO, +1.9% for [10, 10, 0] and −1.1% for [20, 10, 10], and the median change over all 27 RARL settings is +0.4%. Training for 200 rounds is therefore enough for the comparison. The curves have flattened, and the differences between the methods are not caused by one of them still learning. Each point is the mean over 100 test episodes per checkpoint.

> **[Figure 1 here]** `plots/grid20/learning_curve.png` (caption draft in figures.md)

The training seeds differ considerably. At round 200, the PPO seeds range from 4782 to 6353, and the [20, 10, 10] seeds from 3622 to 4988. A single seed can thus be far from its group's mean, which is why all comparisons below are made over seeds, with confidence intervals.

---

## 4.2 Force-limit screen

<!-- Kept short (about 2/3 page). The screen only explains how the two settings were chosen. Claims the
confirmation did not support are left out: the +36% CVaR10 of [20, 10, 10] is mentioned once as the reason it
was added, and "RARL removes the bad seeds" moved to 4.3, where the 50 seeds qualify it. -->

**Figures:** Figure 2, `plots/grid20/grid_distribution.png` (made by `scripts/plot_grid_distribution.py`). One violin per setting with every episode of every seed, mean and CVaR10 marked, PPO's as reference lines. The DR-combined test is the top panel, since it chose the settings, and the calm test below shows the cost. The violins answer the supervisor's comment and show the distribution shift (on the calm test, any surge force removes PPO's high mode). Figure 3, the per-axis effect plot (`plots/grid20/grid_effects_mean_reward.png`, `grid_effects_cvar10.png`). The heatmaps are no longer used. The full table of all 27 settings goes in the appendix (`plots/grid20/table.md`).
Since Figure 2 shows DR-combined first, consider describing the DR-combined test before the calm cost in the text too (swap paragraphs 1 and 2).

**Points to cover**

Paragraph 1: the nominal cost
- On the calm test, 26 of 27 settings score below PPO (5727). The cost grows with the surge force: on average −11% at surge 0 N, −18% at 10 N and −29% at 20 N. [10, 10, 0] costs −14%, [20, 10, 10] −26%.
- Only [0, 20, 0] scores above PPO (+3.8%), within the CIs.
- Expected: the policy gives up calm-water performance to stay safe against pushes it never meets in the calm test.
- Even [0, 0, 0], the RARL loop without force, scores −11% (5095 vs 5727), but its CI overlaps PPO's ([4603, 5642] vs [5295, 6130]). Part of the cost may come from the loop itself rather than from the adversary. [CHECK a possible cause before writing one: the protagonist's environment is reset at the start of every round, which cuts an episode short every 20,480 steps.] Otherwise just say the difference is within seed noise.

Paragraph 2: the DR tests
- On the DR-combined test, 5 of 27 settings beat PPO on the mean and 9 on CVaR10.
- [10, 10, 0] has the highest mean: 3080 vs 2960 (+4.1%), and CVaR10 +17.9%. It was chosen by the rule. Not significant: the 95% CI of the mean difference is −6.8% to +17.0% (Welch p = 0.54), and of the CVaR10 difference −10% to +46% (p = 0.25).
- [20, 10, 10]'s CVaR10 gain is the only one near significance (CI of the difference +11% to +61%, p = 0.015), but it was picked as the best of 27 after looking, so on its own it is a lead, not a finding (Bonferroni over 27 would need p < 0.002).
- [20, 10, 10] has the highest CVaR10: 1106 [980, 1221] vs 811 [647, 972] (+36%). It was added after reading the results (see Method). One sentence is enough, 4.3 shows that it does not hold.

- On DR-vessel, the worst cases improve most: CVaR10 +18.6% for [10, 10, 0], while its mean is −4.5%.

Paragraph 3: which axes help
- Yaw force hurts: on DR-combined, CVaR10 is on average −2% at yaw 0, −11% at yaw 10 and −27% at yaw 20 N·m.
- Surge force helps the worst cases but costs calm performance (DR-combined CVaR10: −32% at surge 0, −11% at 10, +2% at 20 N; calm mean: −11%, −18%, −29%).
- Sway force costs little on the calm test and helps slightly on all DR tests.
- Interpretation: surge and sway pushes resemble the loss of force from weaker thrust or more damping (not current and wind, see 4.4); a yaw moment of 20 N·m is large for a 3 m vessel and makes the protagonist too cautious. [Keep the interpretation short; you can't prove the mechanism from the grid.]
- End the section with why the confirmation is needed: 10 seeds, wide CIs, best of 27 biased upwards.

(The seed-consistency paragraph moved to 4.3, the force usage to 4.5.)

**Example draft**

RARL costs nominal performance. On the calm test, 26 of the 27 settings score below PPO, and the cost grows with the surge force. It is on average −11% without surge force, −18% at 10 N and −29% at 20 N (Figure 2). The two settings carried forward cost −14% ([10, 10, 0]) and −26% ([20, 10, 10]). This is expected, since the protagonist gives up some calm-water performance to stay safe against pushes that the calm test never applies. Even [0, 0, 0], which runs the RARL loop without force, scores 11% below PPO, but its confidence interval overlaps PPO's, so this difference is within the seed noise.

> **[Figure 2 here]** `plots/grid20/grid_distribution.png` (caption draft in figures.md)

On the DR-combined test the picture changes. Five settings beat PPO on the mean, and nine on CVaR$_{10}$. [10, 10, 0] has the highest mean, 3080 against 2960 for PPO (+4%), and was chosen by the selection rule. [20, 10, 10] has the highest CVaR$_{10}$, 1106 against 811 (+36%), and was added for that reason after the results were read.

The three force axes act differently (Figure 3). A yaw moment hurts. On the DR-combined test, CVaR$_{10}$ falls from −2% relative to PPO without yaw moment to −27% at 20 N\,m. Surge force improves the worst cases, from −32% without surge force to +2% at 20 N, but it is also the axis that costs most on the calm test. Sway force costs little on the calm test and helps slightly in all DR tests. Pushes in surge and sway resemble the loss of force from weaker thrust or higher damping, whereas a large yaw moment appears to make the protagonist too cautious. With ten seeds, however, most confidence intervals overlap, and picking the best of 27 settings biases the result upwards. The confirmation in Section 4.3 therefore repeats the comparison on 50 new seeds.

> **[Figure 3 here]** `(a) plots/grid20/grid_effects_mean_reward.png, (b) plots/grid20/grid_effects_cvar10.png` (caption draft in figures.md)


---

## 4.3 Confirmation on 50 seeds

<!-- Filled in 2026-12-10 from results/confirm/{nominal,domain_random_env,domain_random_vessel,domain_random}
(50 seeds, 200-249, 1000 episodes per model). Absolute values: plots/confirm/table.md.
Differences to PPO with 95% CIs: scripts/plot_force_sweep.py on the four folders (bootstrap over
seeds, groups resampled separately, not paired). Bold = CI of the difference excludes 0. -->

**Figure 4:** `plots/confirm/episode_strip.png` (made by `scripts/plot_episode_strip.py`), next to Table 4. One dot per episode (the same 6 random episodes per seed for every model, 300 dots per model and test), bars for the mean and triangles for CVaR10 over all episodes. It shows PPO's high mode on the calm and DR-vessel tests (dots around 6300), which no RARL model has, and PPO's larger cluster of failed episodes on DR-combined. Refer to it in paragraph 3 (the high mode) and paragraph 2 (the tail).

**Table 4:** difference to PPO in % with 95% CI, 50 seeds per group, 1000 episodes per model. Put the absolute values (mean and CVaR10 of PPO) in the first column or in the appendix table.

| Test | PPO mean | [10, 10, 0] mean | [20, 10, 10] mean | PPO CVaR10 | [10, 10, 0] CVaR10 | [20, 10, 10] CVaR10 |
|---|---|---|---|---|---|---|
| Calm | 5585 | **−15% [−19, −11]** | **−25% [−29, −21]** | 4328 | −6% [−16, +5] | **−25% [−34, −13]** |
| DR-env | 3460 | −0% [−8, +9] | −7% [−15, +2] | 2014 | +12% [−4, +33] | −5% [−20, +15] |
| DR-vessel | 4359 | **−6% [−9, −2]** | **−14% [−17, −10]** | 1812 | **+14% [+5, +24]** | +3% [−9, +16] |
| DR-combined | 2738 | +3% [−4, +12] | −3% [−10, +6] | 752 | **+21% [+4, +43]** | +11% [−8, +33] |

LaTeX version:

```latex
\begin{table}[htbp]
  \centering
  \caption{RARL compared with PPO on 50 new seeds (200--249), 1000 test episodes per model. PPO columns: absolute return. RARL columns: difference to PPO in \%, with 95\% bootstrap confidence interval over seeds. Bold: the interval excludes zero.}
  \label{tab:confirmation}
  \begin{tabular}{lrrrrrr}
    \toprule
     & \multicolumn{3}{c}{Mean return} & \multicolumn{3}{c}{CVaR$_{10}$} \\
    \cmidrule(lr){2-4} \cmidrule(lr){5-7}
    Test & PPO & [10, 10, 0] & [20, 10, 10] & PPO & [10, 10, 0] & [20, 10, 10] \\
    \midrule
    Calm        & 5585 & $\mathbf{-15}$ [$-19$, $-11$] & $\mathbf{-25}$ [$-29$, $-21$] & 4328 & $-6$ [$-16$, $+5$]  & $\mathbf{-25}$ [$-34$, $-13$] \\
    DR-env      & 3460 & $-0$ [$-8$, $+9$]             & $-7$ [$-15$, $+2$]            & 2014 & $+12$ [$-4$, $+33$] & $-5$ [$-20$, $+15$] \\
    DR-vessel   & 4359 & $\mathbf{-6}$ [$-9$, $-2$]    & $\mathbf{-14}$ [$-17$, $-10$] & 1812 & $\mathbf{+14}$ [$+5$, $+24$] & $+3$ [$-9$, $+16$] \\
    DR-combined & 2738 & $+3$ [$-4$, $+12$]            & $-3$ [$-10$, $+6$]            & 752  & $\mathbf{+21}$ [$+4$, $+43$] & $+11$ [$-8$, $+33$] \\
    \bottomrule
  \end{tabular}
\end{table}
```

Other numbers for the text:
- IQM tells the same story as the mean (calm −17% / −26%, DR-combined +5% / −2%), so it can stay in the appendix table.
- High mode on the calm test (seed mean > 5800): PPO 27/50 seeds, [10, 10, 0] 0/50, [20, 10, 10] 0/50 (grid20: PPO 6/10).
- Std. between seeds (calm / DR-env / DR-vessel / DR-combined): PPO 772 / 929 / 436 / 674; [10, 10, 0] 495 / 531 / 345 / 418; [20, 10, 10] 623 / 579 / 453 / 485.
- Worst seed (same order): PPO 4005 / 1166 / 3278 / 1092; [10, 10, 0] 3124 / 1605 / 3027 / 1445; [20, 10, 10] 2372 / 1351 / 2571 / 1315.
- Screen vs confirmation, [10, 10, 0]: calm −14% → −15%; DR-combined mean +4% → +3%; DR-combined CVaR10 +18% → +21%; DR-vessel CVaR10 +19% → +14%. [20, 10, 10]: calm −26% → −25%; DR-combined CVaR10 +36% → +11%.

**Points to cover**

Paragraph 1: does the screen hold?
- The calm cost is the same as in the screen (−15% and −25%).
- The pre-set rule (DR-combined mean) is not confirmed for [10, 10, 0]: +3%, CI includes zero.
- Its gain in the worst episodes is confirmed: DR-combined CVaR10 +21%, CI excludes zero, close to the screen's +18%.
- [20, 10, 10]'s +36% shrinks to +11% with a CI that includes zero: the selection bias the confirmation was meant to catch. It was added after the screen, so it is exploratory; say so again.

Paragraph 2: DR-env vs DR-vessel
- The tail gain comes from the vessel errors: DR-vessel CVaR10 +14% [+5, +24], while DR-env is +12% with a CI that includes zero.
- On DR-vessel, the mean drops (−6%) while the CVaR10 rises (+14%): RARL gives up average return for better worst episodes. This is the trade-off RARL is designed for, but the average cost is larger than the gain on most tests.

Paragraph 3: seed consistency and the high mode
- 27 of 50 PPO seeds reach a high mode on the calm test (above 5800); no RARL seed does. This explains most of the calm cost.
- RARL seeds are more alike on every test (std 418 vs 674 on DR-combined), and the worst seed is better on DR-env and DR-combined, but not on the calm test (3124 vs 4005).
- The screen suggested that RARL mainly removes the bad seeds (grid20 DR-combined std 564 vs 210, worst seed 1753 vs 2670, Levene p = 0.23). The 50 seeds show that this only holds under perturbation.

Paragraph 4: what the table shows, in two sentences, and a pointer to 4.4 and 4.5. Not the answer to the research question, which comes in 4.6 after the sweeps and the attack test have qualified it.

**Example draft**

Table 4 compares PPO with the two RARL settings on 50 new seeds, and Figure 4 shows the returns of single episodes. On the calm test, [10, 10, 0] scores 15% below PPO and [20, 10, 10] 25% below, the same cost as in the screen. On the DR-combined test, the mean return of [10, 10, 0] is 3% above PPO, but the confidence interval includes zero, so the pre-set selection criterion is not confirmed. Its gain in the worst episodes is confirmed, however. Its CVaR$_{10}$ is 21% above PPO's [+4, +43], close to the 18% in the screen. [20, 10, 10], which was added after the screen for its CVaR$_{10}$ of +36%, keeps only +11% on the new seeds, with an interval that includes zero. This is the selection bias the confirmation was set up to catch. The best of 27 settings on ten seeds looked better than it is.

> **[Table 4 and Figure 4 here]** `Table 4 LaTeX above, plots/confirm/episode_strip.png` (caption draft in figures.md)

The gain in the worst episodes comes mainly from the vessel errors. On the DR-vessel test, [10, 10, 0] raises the CVaR$_{10}$ by 14% [+5, +24] while its mean falls by 6% [−9, −2]. On the DR-env test, neither difference is clear. RARL thus trades average return for better worst episodes, which is what it is designed to do, but the trade is only favourable in the tail.

The calm cost has a clear cause, visible in Figure 4. On the calm test, 27 of the 50 PPO seeds converge to a high mode with a mean return above 5800, while none of the 100 RARL seeds does. RARL seeds are more alike instead. On the DR-combined test, the standard deviation between seeds is 418 for [10, 10, 0] against 674 for PPO, and the worst seed scores 1445 against 1092. The screen suggested that RARL mainly removes the bad seeds. On the calm test, however, the worst RARL seed is below the worst PPO seed (3124 against 4005), so RARL removes bad seeds only under perturbation, not in general.

On the DR tests, RARL thus does not improve the average return, while the pre-selected setting [10, 10, 0] improves the worst 10% of episodes, mainly when the vessel parameters are wrong. The next two sections show which errors this gain covers, and why it does not extend to others.

---

## 4.4 Robustness sweeps

<!-- Filled in 2026-12-11 from results/confirm/<sweep>_<value> (50 seeds per group, 200 episodes per
model per condition, calm base). Differences to PPO with 95% CIs: plots/confirm/robustness_*_improvement.csv
(bootstrap over seeds, groups resampled separately). Absolute values: results/confirm/*/summary_groups.csv. -->

**Figure 5:** `plots/confirm/robustness_panel.png` (made by `scripts/plot_sweeps_panel.py`). Six sweeps (thrust, damping, port thruster, mass, current, wind), each with the mean on top and CVaR10 below, three lines with 95% CI bands. Starboard is left out because it looks the same as port. Say so in the caption. The four-panel `plots/confirm/robustness_<sweep>.png` go in the appendix if wanted.

**Table 5 (appendix, the figure carries it in the text):** difference to PPO in % with 95% CI at the strongest level of each sweep. Bold = CI excludes 0.

| Condition | PPO mean | [10, 10, 0] mean | [20, 10, 10] mean | PPO CVaR10 | [10, 10, 0] CVaR10 | [20, 10, 10] CVaR10 |
|---|---|---|---|---|---|---|
| Calm | 5585 | **−15 [−19, −11]** | **−25 [−29, −21]** | 4328 | −6 [−16, +5] | **−25 [−34, −13]** |
| Thrust 0.5 | 3803 | −1 [−5, +4] | +2 [−3, +7] | 2104 | **+14 [+2, +28]** | **+13 [+2, +28]** |
| Damping 1.5 | 4444 | −3 [−7, +1] | −4 [−8, +1] | 2763 | **+14 [+3, +28]** | +11 [−0, +26] |
| Damping 0.5 | 3456 | −0 [−5, +4] | **−17 [−23, −11]** | 1835 | +5 [−7, +19] | −11 [−24, +4] |
| Port thruster 0.5 | 4648 | −4 [−8, +1] | **−7 [−12, −3]** | 3020 | **+14 [+1, +29]** | +9 [−3, +24] |
| Starboard thruster 0.5 | 4633 | −3 [−8, +1] | **−9 [−13, −5]** | 3065 | **+13 [+2, +26]** | +2 [−10, +15] |
| Mass 0.5 | 5445 | **−15 [−20, −10]** | **−24 [−29, −19]** | 4411 | −10 [−20, +1] | **−26 [−36, −15]** |
| Mass 1.5 | 5187 | **−9 [−13, −5]** | **−21 [−25, −17]** | 3841 | −1 [−11, +11] | **−20 [−29, −9]** |
| Current 0.5 m/s | 3989 | −8 [−15, +1] | **−16 [−23, −8]** | 1957 | −4 [−23, +23] | −19 [−37, +6] |
| Wind 15 m/s | 4570 | **−12 [−17, −6]** | **−18 [−23, −13]** | 2111 | +5 [−10, +24] | +2 [−13, +22] |

Other numbers for the text:
- Drop of the mean from calm to the strongest level, PPO vs [10, 10, 0]: thrust 0.5 −32% vs −20%, damping 0.5 −38% vs −27%, damping 1.5 −20% vs −9%, port 0.5 −17% vs −6%, current 0.5 −29% vs −23%, wind 15 −18% vs −15%, mass 1.5 −7% vs −0%.
- [10, 10, 0] CVaR10 is significantly above PPO at thrust 0.5, 0.625 and 0.75 (+14, +15, +14%), damping 1.25 and 1.5 (+12, +14%), port 0.5 (+14%) and starboard 0.5 and 0.625 (+13, +11%). [20, 10, 10] only at thrust 0.5 (+13%).
- No condition in any sweep has a mean significantly above PPO, for either setting.
- Mild current and wind make RARL's worst episodes worse, not better. [10, 10, 0] CVaR10 at current 0.1 m/s −13% [−22, −2], wind 5 m/s −11% [−20, −0], wind 7.5 m/s −12% [−21, −2]. The gap closes only at the strongest levels.
- Force scale. ReVolt's linear damping is 601 N per m/s in sway and 51 N per m/s in surge (`revolt3.py`). A 0.5 m/s current across the vessel therefore corresponds to about 300 N in sway, and along the vessel to about 25 N in surge. The adversary's limits are 10–20 N.

**Points to cover**

Paragraph 1: what the figure shows
- RARL starts lower on the calm test but loses less as the conditions get worse, so the lines move towards each other in every sweep.
- In the force-like sweeps (thrust, more damping, one weakened thruster), the means meet at the strongest level and the CVaR10 of [10, 10, 0] ends about 14% above PPO, significantly.
- In the mass, current and wind sweeps the lines do not meet in the tested range. RARL stays below PPO on the mean.

Paragraph 2: which errors RARL covers (the hypothesis from Theory 2.3)
- Confirmed for the force-like errors. Lower thrust, more damping and a weaker thruster all leave the vessel with less net force than it expects, which is what the adversary's push does in training.
- Mass changes the response to every force rather than adding a force. No tail gain, and the mean cost stays (−9 to −16%). As expected.
- Less damping (0.5) is the odd case. All models lose the most here (PPO −38%), and RARL only matches PPO. Less damping means the vessel coasts and overshoots, which a push does not resemble. [Keep this to one sentence, or leave it out if space is short.]

Paragraph 3: current and wind, and the force budget
- Current and wind are external forces too, but RARL does not help with them. Mild levels even make its worst episodes worse.
- The force scale explains part of this. A cross current of 0.5 m/s corresponds to about 300 N in sway, fifteen times the largest adversary limit. The adversary never trains the protagonist against forces of that size.
- The other part is the observation. The current observation holds only the episode's initial current (Method 3.3) and wind is not observed at all, so the policy sees the drift only through its tracking error.
- [20, 10, 10] (twice the surge budget plus a yaw moment) is not better than [10, 10, 0] in any sweep. A larger budget does not widen what RARL covers, it only adds to the calm cost.

Note on significance (one sentence, in paragraph 1 or 2)
- The sweeps make many comparisons (35 conditions x 2 settings x 2 metrics), so a few CIs that exclude zero could be chance. The argument rests on the pattern. The CVaR10 gains of [10, 10, 0] appear in neighbouring conditions of the same sweeps (thrust 0.5-0.75, damping 1.25-1.5, port and starboard 0.5) and in the sweeps the theory predicts, and not in mass, current or wind.

**Example draft**

Figure 5 shows how the return changes as one condition at a time moves away from the training conditions. RARL starts below PPO on the calm test, but it loses less as the conditions get worse, so the lines approach each other in every sweep. When the thrust is halved, for example, PPO loses 32% of its calm return and [10, 10, 0] loses 20%. At the strongest level of the thrust, damping and single-thruster sweeps the mean returns are equal within the confidence intervals, and the CVaR$_{10}$ of [10, 10, 0] is 13% to 14% above PPO's, with intervals that exclude zero (Table 5 in the appendix). With this many comparisons a single significant interval could be chance, but these gains appear in neighbouring conditions of the same sweeps, and only in the sweeps where they were expected. No condition in any sweep gives RARL a mean return significantly above PPO's.

> **[Figure 5 here]** `plots/confirm/robustness_panel.png` (caption draft in figures.md)

These are the errors the adversary resembles. Lower thrust, higher damping and a weakened thruster all leave the vessel with less net force than the controller expects, which is also the effect of the adversary's push during training. A changed mass is different, since it alters the response to every force instead of adding one. In the mass sweep RARL gains nothing in the worst episodes and stays 9% to 16% below PPO on the mean. This matches the limitation stated in Section 2.3. The adversary applies forces, so it covers the errors that act like forces and not those that change the inertia.

Current and wind are external forces as well, yet RARL does not help against them. At mild levels its worst episodes are even worse than PPO's, with a CVaR$_{10}$ 13% lower at a current of 0.1 m/s, and the gap closes only at the strongest levels. Part of the reason is the size of the forces. With ReVolt's sway damping of about 600 N per m/s, a cross current of 0.5 m/s corresponds to about 300 N, fifteen times the largest adversary limit, so the protagonist never trains against a disturbance of this size. The policy also observes only the initial current and no wind at all, so it sees a changing drift only through its tracking error. Doubling the surge limit and adding a yaw moment does not help either. [20, 10, 10] is not better than [10, 10, 0] in any sweep, so a larger force budget only adds to the calm-water cost.

---

## 4.5 Attack test

<!-- Filled in 2026-12-11 from results/attack_confirm_{10_10_0,20_10_10}/{nominal,attack} (50 seeds per group,
200 calm episodes per model, the same episodes with and without the attacker). One fresh attacker per frozen
controller, 409,600 steps, limits as the RARL setting it is paired with. Drop CIs: bootstrap over seeds of
mean(attack)/mean(nominal) - 1, per group (paired episodes, groups resampled separately).
Figures: plots/attack_confirm_{10_10_0,20_10_10}/attack/nominal_vs_attack.png. -->

**Figure 6:** the two `nominal_vs_attack.png` plots side by side as subfigures (one per attack). They already show the drop in % for each model.

**Numbers** (mean return over seeds, 200 episodes per model):

| Attack limits | Model | No attacker | Fresh attacker | Drop | CVaR10 under attack |
|---|---|---|---|---|---|
| [10, 10, 0] | PPO | 5598 | 4058 | −27.5% [−28.5, −26.5] | 3118 |
| [10, 10, 0] | RARL [10, 10, 0] | 4746 | 3293 | −30.6% [−32.3, −29.0] | 2484 |
| [20, 10, 10] | PPO | 5598 | 2446 | −56.3% [−58.2, −54.4] | 1637 |
| [20, 10, 10] | RARL [20, 10, 10] | 4175 | 2270 | −45.6% [−48.9, −42.3] | 1374 |

- Difference in drop, RARL minus PPO: [10, 10, 0] −3.1 percentage points [−5.1, −1.2], [20, 10, 10] +10.7 [+7.1, +14.4].
- Under attack, RARL vs PPO: [10, 10, 0] −19% [−23, −15], [20, 10, 10] −7% [−15, +0].
- Absolute drop: [10, 10, 0] attack PPO 1540 vs RARL 1453, [20, 10, 10] attack PPO 3151 vs RARL 1905.

**Points to cover**
- What the figure shows. Each model's return under a freshly trained adversary, with the same force limits as the RARL setting, on the same 200 episodes as without one.
- [10, 10, 0]. RARL was trained against exactly this budget for 200 rounds, yet a fresh attacker with only 409,600 steps lowers its return by 31%, slightly more than PPO's 28%. Under attack it scores 19% below PPO. So RARL did not learn to resist bounded forces in general.
- [20, 10, 10]. Here RARL loses less (46% against 56%, a significant difference), but it started 25% lower and still ends 7% below PPO. The smaller drop mostly means it had less to lose.
- Interpretation. The protagonist learns to counter the adversary it was trained with, not every push within the same limits. A likely reason is that the co-trained adversary settles on one strategy, pushing at or close to its limits, so the protagonist only meets a narrow set of disturbances. Force use at round 200 (mean |F| per axis as % of the limit, `force_usage.csv` on Idun, all 50 seeds 200–249, mean (min–max over seeds)): [10, 10, 0] surge 89% (54–100%), sway 73% (22–100%); [20, 10, 10] surge 89% (68–100%), sway 68% (25–98%), yaw 81% (47–100%). This shows the adversary saturates, mostly in surge. It does not show that the push keeps one direction (mean |F| can't tell), so write "close to its limits", not "constant". A population of adversaries (RAP) addresses this (Conclusion, future work).
- Together with 4.3 and 4.4: the tail gains under vessel errors do not come from a general resistance to forces.

**Example draft**

Figure 6 shows each model's return under a freshly trained adversary, together with its return on the same episodes without one. Each attacker is trained for 409,600 steps against one frozen controller, with the same limits as the RARL setting it is compared with. Under the [10, 10, 0] attack, PPO loses 28% of its return and RARL [10, 10, 0] loses 31%, although RARL was trained against an adversary with exactly these limits for 200 rounds. Under attack, RARL scores 19% below PPO [−23, −15]. Under the stronger [20, 10, 10] attack, RARL [20, 10, 10] loses less than PPO, 46% against 56%. It started 25% lower, however, and still ends 7% below PPO, so the smaller drop mainly reflects that it had less to lose.

> **[Figure 6 here]** `(a) plots/attack_confirm_10_10_0/attack/nominal_vs_attack.png, (b) plots/attack_confirm_20_10_10/attack/nominal_vs_attack.png` (caption draft in figures.md)

RARL has therefore not learned to resist bounded forces in general. It has learned to counter the adversary it was trained with, and a new adversary with the same budget finds weaknesses as easily as in PPO. A likely reason is that the co-trained adversary settles on a single strategy. At the end of training it pushes close to its limits, on average with 89% of the surge limit in both settings (50 seeds each), so the protagonist meets only a narrow set of disturbances. The gains in the worst episodes under vessel errors (Sections 4.3 and 4.4) therefore likely come from this narrow training signal, which happens to resemble lost thrust and added damping, and not from a general resistance to disturbances.

---

## 4.6 Summary and limitations

**Points to cover** (about half a page)

Paragraph 1: the answer to the research question (the only place in the chapter where it is given in full)
- On the DR tests, RARL without DR does not raise the average return. [10, 10, 0] raises the worst 10% of episodes by 21% on DR-combined and by 11-15% under force-like vessel errors (less thrust, more damping, one weakened thruster).
- It gives no gain against mass, current or wind, and it does not resist a fresh adversary better than PPO. The gain comes from a narrow training signal that resembles a loss of force.
- The calm-water cost is 15%, mostly because no RARL seed reaches PPO's high mode.

Paragraph 2: the practical view
- RARL needs only a force bound, while DR needs to know which parameters differ and by how much.
- So RARL in this form is worth its cost only when the worst cases matter more than the average, and when the expected errors act like a loss of force.

Paragraph 3: the limitations
- Simulation only. The DR tests and sweeps stand in for the real reality gap.
- The reward has known flaws. The speed term uses the speed magnitude, and there is no progress term (kept fixed in this work).
- The sensor noise is drawn from a fixed covariance.
- The current observation holds only the episode's initial current, and wind is not observed.
- The adversary applies forces only, not model errors such as mass.
- The confirmation has no [0, 0, 0] control, so on 50 seeds the cost of the RARL loop itself can't be separated from the cost of the adversary (in the screen, [0, 0, 0] was already 11% below PPO on the calm test).
- [20, 10, 10] was chosen after reading the screen, so its results are exploratory.
- No comparison with a DR-trained controller in this report.
- (At most one sentence on the earlier RARL + DR experiments, if at all.)

**Example draft**

RARL trained without domain randomization did not raise the average return under any of the tested mismatches. The pre-selected setting [10, 10, 0] did raise the mean of the worst 10% of episodes, by 21% when wind, current and vessel parameters were all randomized, and by 11% to 15% when the thrust was reduced, the damping increased or one thruster weakened. It gave no gain against a changed mass, current or wind, and it did not resist a freshly trained adversary better than PPO, so the gain comes from a narrow training signal that happens to resemble a loss of force. The price was a 15% lower return in calm water, mainly because no RARL seed reached the high mode that half of the PPO seeds converged to.

RARL needs only a bound on the disturbance force, whereas domain randomization needs to know which parameters differ between simulation and reality, and by how much. In the form tested here, RARL is therefore worth its cost only when the worst cases matter more than the average performance, and when the expected model errors act like a loss of force on the vessel.

The results have several limitations. All tests are done in simulation, where the DR tests and robustness sweeps only stand in for the real reality gap. The reward has known flaws. Its speed term uses the speed magnitude, and it has no term for progress along the path. It was kept fixed in this work. The sensor noise is drawn from a fixed covariance, the current observation holds only the episode's initial current, and wind is not observed. The adversary can only apply forces, so model errors such as a wrong mass are not covered directly. The confirmation did not include the RARL loop without an adversary, so on 50 seeds the cost of the training loop itself cannot be separated from the cost of the adversary. The setting [20, 10, 10] was added after the screen results were read, so its results are exploratory. Finally, the report does not compare RARL with a controller trained with domain randomization.

---

## Numbers used above (grid20, 10 seeds, 1000 episodes per model) [CHECK before use]

| Test | Group | Mean | CVaR10 | Std. between seeds | Worst seed |
|---|---|---|---|---|---|
| Calm | PPO | 5727 [5295, 6130] | 4755 [4005, 5431] | 702 | 4781 |
| Calm | RARL 0/0/0 | 5095 [4603, 5642] | 3460 [2377, 4543] | 868 | 3950 |
| Calm | RARL 10/10/0 | 4922 [4761, 5077] | 4350 [4131, 4541] | 272 | 4466 |
| Calm | RARL 20/10/10 | 4216 [3939, 4519] | 3221 [2958, 3539] | 488 | 3628 |
| DR-env | PPO | 3731 [3229, 4143] | 2498 [1990, 2912] | 775 | 2060 |
| DR-env | RARL 10/10/0 | 3786 [3630, 3921] | 2546 [2161, 2859] | 247 | 3289 |
| DR-env | RARL 20/10/10 | 3499 [3379, 3636] | 2404 [2112, 2667] | 221 | 3197 |
| DR-vessel | PPO | 4494 [4279, 4703] | 1934 [1801, 2056] | 359 | 4042 |
| DR-vessel | RARL 10/10/0 | 4291 [4183, 4387] | 2294 [2107, 2483] | 176 | 3981 |
| DR-vessel | RARL 20/10/10 | 3907 [3745, 4078] | 2102 [1870, 2335] | 279 | 3516 |
| DR-combined | PPO | 2960 [2591, 3268] | 811 [647, 972] | 564 | 1753 |
| DR-combined | RARL 10/10/0 | 3080 [2948, 3193] | 956 [798, 1109] | 210 | 2670 |
| DR-combined | RARL 20/10/10 | 2991 [2913, 3072] | 1106 [980, 1221] | 136 | 2803 |

Per-axis averages over the 9 settings with that value, difference to PPO (from `plots/grid20/grid_summary_*.csv`):

| Axis value | Calm mean | DR-combined mean | DR-combined CVaR10 |
|---|---|---|---|
| Surge 0 / 10 / 20 N | −11 / −18 / −29% | −14 / −5 / −11% | −32 / −11 / +2% |
| Sway 0 / 10 / 20 N | −20 / −20 / −18% | −13 / −10 / −9% | −19 / −12 / −10% |
| Yaw 0 / 10 / 20 N·m | −18 / −17 / −22% | −9 / −8 / −13% | −2 / −11 / −27% |

Learning curve (calm, 100 episodes per checkpoint, mean over seeds): PPO 5564 → 5724 from round 100 to 200 (+2.9%); [0, 0, 0] 5182 → 5108 (−1.4%); [10, 10, 0] 4820 → 4910 (+1.9%); [20, 10, 10] 4269 → 4221 (−1.1%); median over the 27 RARL settings +0.4%.
