#!/bin/bash
# Make all plots of one experiment from its result folders and training logs.
# Run from the repository root with the conda environment active:
#   bash scripts/make_plots.sh                  # long_02
#   bash scripts/make_plots.sh long_02
set -e
NAME=${1:-long_02}
R=results/$NAME
P=plots/$NAME

# Nominal test: expected return, IQM, CVaR per group; episode distribution.
python scripts/plot_eval.py $R/nominal --out $P/nominal
# Percentile plot without disturbance (RARL paper, Fig. 3).
python scripts/plot_percentile.py $R/nominal --title "Without disturbance" --out $P/nominal/percentile.png

# Attack test, if it has been evaluated: per-group plots, and nominal vs attack.
if [ -d $R/attack ]; then
    python scripts/plot_eval.py $R/attack --out $P/attack
    python scripts/plot_attack.py $R/nominal $R/attack --out $P/attack/nominal_vs_attack.png
    # Percentile plot with a learned adversarial disturbance (RARL paper, Fig. 4).
    python scripts/plot_percentile.py $R/attack --title "With learned adversarial disturbance" \
        --out $P/attack/percentile.png
fi

# Learning curve (RARL paper, Fig. 2): test performance of the training checkpoints, if evaluated.
if [ -d $R/learning_curve ]; then
    python scripts/plot_learning_curve.py $R/learning_curve --out $P/learning_curve.png
fi

# Robustness: performance against current, wind, mass, damping and thruster efficiency.
python scripts/plot_robustness.py $R/nominal=0.1 $R/current_0.2=0.2 $R/current_0.3=0.3 \
    $R/current_0.4=0.4 $R/current_0.5=0.5 \
    --xlabel "Maximum current speed (m/s)" --out $P/robustness_current
python scripts/plot_robustness.py $R/nominal=5 $R/wind_7.5=7.5 $R/wind_10=10 \
    $R/wind_12.5=12.5 $R/wind_15=15 \
    --xlabel "Maximum wind speed (m/s)" --out $P/robustness_wind

python scripts/plot_robustness.py $R/mass_0.5=0.5 $R/mass_0.75=0.75 $R/nominal=1 \
    $R/mass_1.25=1.25 $R/mass_1.5=1.5 \
    --xlabel "Mass scale" --out $P/robustness_mass
python scripts/plot_robustness.py $R/damping_0.5=0.5 $R/damping_0.75=0.75 $R/nominal=1 \
    $R/damping_1.25=1.25 $R/damping_1.5=1.5 \
    --xlabel "Damping scale" --out $P/robustness_damping
python scripts/plot_robustness.py $R/thrust_0.5=0.5 $R/thrust_0.625=0.625 $R/thrust_0.75=0.75 \
    $R/thrust_0.875=0.875 $R/nominal=1 \
    --xlabel "Thruster efficiency" --out $P/robustness_thrust

# Training curves, if the TensorBoard logs are here (RARL logs: rarl_ppo_<exp> or rarl_<exp>).
RARL_TB=tb_logs/rarl_ppo_$NAME
[ -d $RARL_TB ] || RARL_TB=tb_logs/rarl_$NAME
if [ -d tb_logs/ppo_$NAME ] && [ -d $RARL_TB ]; then
    python scripts/plot_tensorboard.py tb_logs/ppo_$NAME $RARL_TB \
        --tags rollout/ep_rew_mean train/value_loss train/approx_kl train/std --out $P/training
fi

echo "All plots in $P"
