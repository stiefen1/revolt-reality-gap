#!/bin/bash
# Make the figures of the report into plots/report, with the file names used in the LaTeX source,
# so the folder can be copied into Overleaf (Figures/Results/) as it is.
# Run from the repository root with the conda environment active:
#   bash scripts/make_report_plots.sh
set -e
P=plots/report
mkdir -p $P

# Fig. 1: learning curve of the screen.
python scripts/plot_learning_curve.py results/grid20/learning_curve --out $P/learning_curve.png \
    --groups PPO "RARL 0 N" "RARL 10/10/0" "RARL 20/10/10"
# Fig. 2: episode returns of all 27 settings, DR-combined test on top and calm test below.
python scripts/plot_grid_distribution.py results/grid20 --out $P/grid_distribution.png \
    --highlight "RARL 10/10/0" "RARL 20/10/10"
# Fig. 3: effect of each force limit on CVaR 10% (plot_grid.py writes several files, keep only this one).
TMP=$(mktemp -d)
python scripts/plot_grid.py results/grid20 --metric cvar10 --out $TMP
cp $TMP/grid_effects_cvar10.png $P/
rm -r $TMP
# Fig. 4: single-episode returns of the confirmation on the calm and the three DR tests.
R=results/confirm
python scripts/plot_episode_strip.py $R/nominal=Calm $R/domain_random_env=DR-env \
    $R/domain_random_vessel=DR-vessel $R/domain_random=DR-combined --out $P/episode_strip.png
# Fig. 5: all robustness sweeps of the confirmation.
python scripts/plot_sweeps_panel.py $R --out $P/robustness_panel.png
# Fig. 6: attack test, (a) [10, 10, 0] and (b) [20, 10, 10] attacker limits.
for A in 10_10_0 20_10_10; do
    python scripts/plot_attack.py results/attack_confirm_$A/nominal results/attack_confirm_$A/attack \
        --half-width --out $P/nominal_vs_attack_$A.png
done

echo "All report figures in $P"
