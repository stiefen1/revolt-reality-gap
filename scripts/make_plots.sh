#!/bin/bash
# Make all plots of one experiment from its result folders and training logs.
# Run from the repository root with the conda environment active:
#   bash scripts/make_plots.sh                  # long_02
#   bash scripts/make_plots.sh long_02
set -e
NAME=${1:-long_02}
R=results/$NAME
P=plots/$NAME
[ -d $R ] || { echo "$R not found: run the evaluation and copy its results here first"; exit 1; }

# Table of every test condition and group: mean, IQM, CVaR 20%/10% with 95% CIs, P(RARL > PPO).
python scripts/make_table.py $R --out $P/table

# Force-limit grid (many "RARL <surge>/<sway>/<yaw>" groups): heatmaps, the effect of each
# limit and cost vs benefit, for the expected return and CVaR 10%. The per-group plots below
# would be unreadable with 27 groups, so they are skipped (the nominal heatmap replaces them).
if [ "$(grep -c '^RARL [0-9.]*/' $R/nominal/summary_groups.csv)" -ge 9 ]; then
    python scripts/plot_grid.py $R --out $P
    python scripts/plot_grid.py $R --metric cvar10 --out $P
    # Episode returns of every setting (violins), DR-combined test on top and calm test below.
    python scripts/plot_grid_distribution.py $R --out $P/grid_distribution.png \
        --highlight "RARL 10/10/0" "RARL 20/10/10"
    # Learning curve of PPO, the loop without force and the two settings taken to the confirmation.
    if [ -d $R/learning_curve ]; then
        python scripts/plot_learning_curve.py $R/learning_curve --out $P/learning_curve.png \
            --groups PPO "RARL 0 N" "RARL 10/10/0" "RARL 20/10/10"
    fi
    echo "All plots in $P"
    exit 0
fi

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

# Domain randomization test: all off-nominal parameters drawn together (not swept
# one at a time), if evaluated.
if [ -d $R/domain_random ]; then
    python scripts/plot_eval.py $R/domain_random --out $P/domain_random
    python scripts/plot_attack.py $R/nominal $R/domain_random --title "Domain randomization test" \
        --labels Nominal Randomized --out $P/domain_random/nominal_vs_domain_random.png
    python scripts/plot_percentile.py $R/domain_random --title "With randomized disturbance" \
        --out $P/domain_random/percentile.png
fi

# Learning curve (RARL paper, Fig. 2): test performance of the training checkpoints, if evaluated.
if [ -d $R/learning_curve ]; then
    python scripts/plot_learning_curve.py $R/learning_curve --out $P/learning_curve.png
fi

# Robustness: performance against current, wind, mass, damping and thruster efficiency
# (robustness_<sweep>), and each RARL group's improvement over PPO with its 95% CI
# (robustness_<sweep>_improvement). Arguments: <sweep> <x-axis label> <folder>=<value>...
robustness() {
    NAME_=$1; XLABEL=$2; shift 2
    # Not every experiment runs every sweep (no_dr_calm has no current or wind).
    for ARG in "$@"; do
        [ -d "${ARG%%=*}" ] || { echo "Skipping robustness_$NAME_: ${ARG%%=*} not found"; return 0; }
    done
    python scripts/plot_robustness.py "$@" --xlabel "$XLABEL" --out $P/robustness_$NAME_
    python scripts/plot_improvement.py "$@" --xlabel "$XLABEL" --out $P/robustness_${NAME_}_improvement
}
# Wind and current of the nominal test: none on the calm test (configs/test_no_dr.yaml,
# which has a current_0.1 folder), otherwise 0.1 m/s current and 5 m/s wind.
CURRENT0=0.1; WIND0=5
[ -d $R/current_0.1 ] && { CURRENT0=0; WIND0=0; }
CURRENT_EXTRA=""; WIND_EXTRA=""
[ -d $R/current_0.1 ] && CURRENT_EXTRA="$R/current_0.1=0.1"
[ -d $R/wind_5 ] && WIND_EXTRA="$R/wind_5=5"
robustness current "Maximum current speed (m/s)" $R/nominal=$CURRENT0 $CURRENT_EXTRA $R/current_0.2=0.2 $R/current_0.3=0.3 \
    $R/current_0.4=0.4 $R/current_0.5=0.5
robustness wind "Maximum wind speed (m/s)" $R/nominal=$WIND0 $WIND_EXTRA $R/wind_7.5=7.5 $R/wind_10=10 \
    $R/wind_12.5=12.5 $R/wind_15=15
robustness mass "Mass scale" $R/mass_0.5=0.5 $R/mass_0.75=0.75 $R/nominal=1 \
    $R/mass_1.25=1.25 $R/mass_1.5=1.5
robustness damping "Damping scale" $R/damping_0.5=0.5 $R/damping_0.75=0.75 $R/nominal=1 \
    $R/damping_1.25=1.25 $R/damping_1.5=1.5
robustness thrust "Thruster efficiency" $R/thrust_0.5=0.5 $R/thrust_0.625=0.625 $R/thrust_0.75=0.75 \
    $R/thrust_0.875=0.875 $R/nominal=1
# One stern thruster weakened, the other at full efficiency, if evaluated.
for SIDE in port starboard; do
    if [ -d $R/${SIDE}_0.5 ]; then
        robustness $SIDE "${SIDE^} thruster efficiency" $R/${SIDE}_0.5=0.5 $R/${SIDE}_0.625=0.625 \
            $R/${SIDE}_0.75=0.75 $R/${SIDE}_0.875=0.875 $R/nominal=1
    fi
done

# All sweeps in one figure (mean and CVaR 10% per sweep), if the calm-base sweeps were run.
[ -d $R/current_0.1 ] && python scripts/plot_sweeps_panel.py $R --out $P/robustness_panel.png

# Episode returns as dots on the calm test and the three domain randomization tests, if evaluated.
if [ -d $R/domain_random_env ] && [ -d $R/domain_random_vessel ] && [ -d $R/domain_random ]; then
    python scripts/plot_episode_strip.py $R/nominal=Calm $R/domain_random_env=DR-env \
        $R/domain_random_vessel=DR-vessel $R/domain_random=DR-combined --out $P/episode_strip.png
fi

# Improvement over PPO against the adversary limit, if there are several RARL groups:
# surge on the x-axis for the force sweep ("RARL 10 N") and the surge sweep ("RARL 10/5/0"),
# yaw for the yaw sweep ("RARL 10/10/5", one surge limit).
# One plot per test sweep (one line per strength) and one overview of the hardest conditions.
if [ "$(grep -c '^RARL' $R/nominal/summary_groups.csv)" -ge 2 ]; then
    AXIS=surge
    [ "$(grep -o '^RARL [0-9.]*/' $R/nominal/summary_groups.csv | sort -u | wc -l)" -eq 1 ] && AXIS=yaw
    IMPROVE="python scripts/plot_force_sweep.py --axis $AXIS"
    $IMPROVE "$R/nominal=Nominal" "$R/thrust_0.875=Thrust 0.875" "$R/thrust_0.75=Thrust 0.75" \
        "$R/thrust_0.625=Thrust 0.625" "$R/thrust_0.5=Thrust 0.5" --out $P/improvement_thrust
    $IMPROVE "$R/damping_0.5=Damping 0.5" "$R/damping_0.75=Damping 0.75" "$R/nominal=Nominal" \
        "$R/damping_1.25=Damping 1.25" "$R/damping_1.5=Damping 1.5" --out $P/improvement_damping
    $IMPROVE "$R/mass_0.5=Mass 0.5" "$R/mass_0.75=Mass 0.75" "$R/nominal=Nominal" \
        "$R/mass_1.25=Mass 1.25" "$R/mass_1.5=Mass 1.5" --out $P/improvement_mass
    $IMPROVE "$R/nominal=Nominal" "$R/current_0.2=Current 0.2 m/s" "$R/current_0.3=Current 0.3 m/s" \
        "$R/current_0.4=Current 0.4 m/s" "$R/current_0.5=Current 0.5 m/s" --out $P/improvement_current
    $IMPROVE "$R/nominal=Nominal" "$R/wind_7.5=Wind 7.5 m/s" "$R/wind_10=Wind 10 m/s" \
        "$R/wind_12.5=Wind 12.5 m/s" "$R/wind_15=Wind 15 m/s" --out $P/improvement_wind
    $IMPROVE "$R/nominal=Nominal" "$R/thrust_0.5=Thrust 0.5" "$R/damping_1.5=Damping 1.5" \
        "$R/mass_1.5=Mass 1.5" "$R/current_0.5=Current 0.5 m/s" "$R/wind_15=Wind 15 m/s" \
        --out $P/improvement_overview
    $IMPROVE "$R/nominal=Nominal" "$R/thrust_0.5=Thrust 0.5" "$R/damping_1.5=Damping 1.5" \
        "$R/mass_1.5=Mass 1.5" "$R/current_0.5=Current 0.5 m/s" "$R/wind_15=Wind 15 m/s" \
        --metric cvar10 --out $P/improvement_overview_cvar10
    # Nominal test vs domain randomization test, expected return and CVaR 10%, if evaluated.
    if [ -d $R/domain_random ]; then
        for M in mean_reward cvar10; do
            $IMPROVE "$R/nominal=Nominal test" "$R/domain_random=Domain randomization test" \
                --metric $M --out $P/improvement_nominal_dr_$M
        done
    fi
    # Worst-case (CVaR 20% and 10%) improvement against the adversary limit, without disturbance.
    python scripts/plot_force_sweep_cvar.py $R/nominal --axis $AXIS --out $P/improvement_cvar_nominal.png
fi

# Training curves, if the TensorBoard logs are here (RARL logs: rarl_ppo_<exp> or rarl_<exp>).
RARL_TB=tb_logs/rarl_ppo_$NAME
[ -d $RARL_TB ] || RARL_TB=tb_logs/rarl_$NAME
if [ -d tb_logs/ppo_$NAME ] && [ -d $RARL_TB ]; then
    python scripts/plot_tensorboard.py tb_logs/ppo_$NAME $RARL_TB \
        --tags rollout/ep_rew_mean train/value_loss train/approx_kl train/std --out $P/training
fi

echo "All plots in $P"
