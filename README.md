# Filling in the *reality gap* for the ReVolt
This repo is a framework for training reinforcement learning algorithms on a trajectory tracking task for DNV's autonomous vessel *ReVolt* (model scale). It consists of the following modules:
- **rl:** Main code for training and evaluating reinforcement learning algorithms (primarily SAC & PPO), although implementation of additional algorithms should be straight-forward.
- **vessel:** GNC architecture for the ReVolt vessel. Note that simulations are handled by the `PythonVehicleSimulator` submodule.
- **utils:** A collection of functions that might be useful across different parts of the code
- **test:** To be implemented; a sandbox for testing and comparing trajectory tracking performance across different configurations

This repository is still in early development. If you catch any bug / issue, please report it in the *Issues* tab. 

# TODO
- Build arena for systematic testing of each method

# Main features
All tests are run through configuration files (.yaml). 
Training locally or through NTNU's high performance computing (HPC) unit.

# Installation (To be done on both your local machine and on the HPC)
```
git clone --recurse-submodules git@github.com:stiefen1/revolt-reality-gap.git
```

Make sure each submodule is set to branch ```revolt-reality-gap``` and then create your conda environment based on the provided ```env.yml```:

```
conda env create -f env.yml
```
Then activate it:
```
conda activate revolt-reality-gap
```

Install PyTorch 

- On the cluster: ```pip install torch --index-url https://download.pytorch.org/whl/cu124```
- On your local machine (CPU-only): ```pip install torch==2.12.0```

Then install the submodules with

```
pip install -e submodules/PythonVehicleSimulator
```
```
pip install -e submodules/stable-baselines3-mpc
```

<!-- # Missing package after installation
casadi, tqdm, shapely, scipy, pyYAML -->

# Verify local installation
```python -m scripts.nmpc_tracking```

# Training an agent
Runs are grouped by method: `models/<method>/<run>/` and
`checkpoints/<method>/<run>/`, where `<method>` is e.g. `PPO`, `SAC` or `RARL_PPO`
and `<run>` is `<timestamp>[_task<N>]_seed<N>`.
RARL saves `protagonist.zip` and `adversary.zip` after every round in
`checkpoints/RARL_PPO/<run>/round_001/`, `round_002/`, etc., and saves the final pair in
`models/RARL_PPO/<run>/`. It saves only the models, without replay buffers or recovery state.
Set the test config's `model_path` to the protagonist ZIP from any round.
The saved `train_config.yaml` identifies the algorithm. Evaluation environment
settings come from the test YAML's `env` section, not the saved training settings.

## On your computer
```python -m src.rl.train -c configs/train_local.yaml```

### Tracking performance along learning (Tensorboard)
Open another terminal and launch
```tensorboard --logdir <path_to_your_log_dir>```
make sure you replace ```<path_to_your_log_dir>``` by a valid logging directory (e.g. .\tb_logs\demo\).

## On NTNU's HPC unit
To get access to the [HPC unit](https://www.hpc.ntnu.no/idun/how-to-get-access-to-idun/), send an e-mail to support@itk.ntnu.no mentioning who you are and why you need access to it and put your main supervisor and I as CC.
Once access was granted to you, open a terminal and run
```
ssh <username>@idun-login1.hpc.ntnu.no
```
Where `<username>` should be replaced by the one provided by IDUN (typically a combination of your names). Then install the repository following the instructions provided before.

To train your agent on the HPC, simply run:

```python -m scripts.launch_slurm.py -c configs/train_cluster.yaml --submit```

You can check the status of your launched jobs using `squeue --me` or cancel it with `scancel <jobid>`.

To ease your work, we highly recommend you to mount your personal folder from the hpc to easily access it from your local machine. Among other things, this will allow you to load weights trained on the cluster directly from your personal computer. To do so, please follow the instructions of **Method 2** [here](https://www.hpc.ntnu.no/idun/documentation/transferring-data/#ib-toc-anchor-4).

### Tracking performance along learning (Tensorboard)
Open another terminal on the cluster and run
```
tensorboard --logdir <path_to_your_log_dir> --port 6006
```
Make sure you replace ```<path_to_your_log_dir>``` by a valid logging directory (e.g. `.\tb_logs\demo\`). On your laptop, open an ssh tunnel that forwards port 6006 to your local machine:
```
ssh -L 6006:localhost:6006 username@idun-login1.hpc.ntnu.no
```
And then open ```http://localhost:6006```

# Testing your agent
Evaluate all trained runs (PPO and RARL) on the same fixed-seed test episodes:

```
python scripts/evaluate_runs.py --out results/<exp>/nominal --job-ids <id> ...
```

Test conditions come from `configs/test.yaml`: its `env` section (wind, current,
target speed, rewards, `max_steps`, ...) replaces the saved training environment,
and `evaluation.n_episodes` / `evaluation.seed_offset` set the episodes. Keep the
observation/action definitions compatible with the trained policy. Change test
conditions with `--set`, e.g. `--set env.odm.current.speed.max=0.3`. See the
docstring of `scripts/evaluate_runs.py` for its outputs and the attack test
(`--adversaries`), and `scripts/run_robustness.py` and `scripts/make_plots.sh`
for the robustness sweeps and plots.

To watch one test episode of a model, the same episode (env, seed, deterministic
adversary) as in `episodes.csv`, use `scripts/watch_episode.py`:

```
python scripts/watch_episode.py models/PPO/<run> --episode 3
python scripts/watch_episode.py models/PPO/<run> --adversary results/attack/adversaries/<run>.zip --save ep.gif
```

It takes the same `--test-config` and `--set` as `evaluate_runs.py`; see its docstring.

The older single-model scripts read `model_path` from their test YAML (set
`evaluation.render: true` to watch the vessel):

```
python -m src.rl.load_and_test -c configs/test.yaml
python -m src.rl.rarl.test_rarl -c configs/rarl/test_rarl.yaml
```

`test_rarl` also reads `adversary_model_path` (`null` for no adversary) and
`force_limits` (`[surge N, sway N, yaw Nm]`) from its YAML. These scripts are not
used for reported results: their adversary acts stochastically, whereas
`evaluate_runs.py --adversaries` and `watch_episode.py` use its most likely action,
so their numbers are not comparable. They save the step rewards next to the model
as `test_<timestamp>.csv`.


# Testing your agent - The Arena (TODO)
Depending on the scope of the projects, we will build the code required to compare quantitatively the performance of your RL agents.

# Contributing to the repository
To add your own contributions to this repository, create your own branch based on the `origin/master` branch:
```
git fetch origin
git checkout -b <new-branch-name> origin/master
```
When applicable, the feature can be merged via a pull request. 

If you need to modify one of the submodules, do it the same way, by creating a new branch with your name, but this time based on the `origin/revolt-reality-gap`, e.g.

```
cd submodules/PythonVehicleSimulator
git fetch origin
git checkout -b <new-branch-name> origin/revolt-reality-gap
```
After creating a new branch for one of the submodules, you need to update the main repo (this one, i.e. revolt-reality-gap) to point to the correct branch, e.g.
```
cd ../.. # change directory to /revolt-reality-gap
git submodule set-branch --branch <new-branch-name> submodules/PythonVehicleSimulator
git submodule sync
git submodule update --init --remote
git add .gitmodules submodules/PythonVehicleSimulator
git commit -m "Update submodule to branch <new-branch-name>
```

# Ressources
See [this document](Reinforcement_Learning_for_Trajectory_Tracking_of_a_Model_Vessel.pdf) for details about how we formulate the trajectory tracking problem in the current RL implementation.
## Websites
- OpenAI's introduction to RL: 
    - [Part 1: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
    - [Part 2: Kinds of RL Algorithms](https://spinningup.openai.com/en/latest/spinningup/rl_intro2.html)
    - [Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)
- [Gymnasium documentation](https://gymnasium.farama.org/) (Python library for creating RL environments used in this repo)
- [stable-baselines3 documentation](https://stable-baselines3.readthedocs.io/en/master/) (Python library implementing many SOTA RL algorithms used in this repo)

## Books & Papers
The book [*Reinforcement Learning: An Introduction*](https://www.akademika.no/teknologi/kunstig-intelligens/reinforcement-learning/9780262039246?srsltid=AfmBOorJo0TLUGkhOprYJVgdTiTFJhbqMt21W5JbXrordO_19_Ypur0I) is generally considered as the holy bible of RL. It's maybe too much of a read for this project, but if you're curious about specific RL-related topics, you should start here.

Papers related to reality gap / sim-to-real transfer:
- [*Evaluating Robustness of Deep Reinforcement Learning for Autonomous Surface Vehicle Control in Field Tests*](https://arxiv.org/abs/2505.10033) (2025)
- [*A Deep Reinforcement Learning Framework and Methodology for Reducing the Sim-to-Real Gap in ASV Navigation*](https://ieeexplore.ieee.org/abstract/document/10802067) (2024)
- [*Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey*](https://arxiv.org/abs/2009.13303) (2021, **Note**: According to them, the main methods used at that time were *domain randomization*, *domain adaptation*, *imitation learning*, *meta-learning* and *knowledge distillation*)

Papers related to autonomous vessels:
- [*Deep Reinforcement Learning Based Tracking Control of an Autonomous Surface Vessel in Natural Waters*
](https://arxiv.org/abs/2302.08100) (2023)
- [*Dynamic Positioning using Deep Reinforcement Learning*](https://www.sciencedirect.com/science/article/pii/S0029801821008398) (2021, **Note:** this one demonstrates why we care about reality gap; training ReVolt is done in simulation without addressing it, resulting in great performance in simulations, but poor in the real-world)
- [*Path Following Optimization for an Underactuated USV Using Smoothly-Convergent Deep Reinforcement Learning*](https://ieeexplore.ieee.org/document/9086759) (2020)
- [*USV Path-Following Control Based On Deep Reinforcement Learning and Adaptive Control*](https://ieeexplore.ieee.org/document/9389360) (2020)
- [*Deep reinforcement learning-based controller for path following of an unmanned surface vehicle*](https://www.sciencedirect.com/science/article/pii/S0029801819302203) (2019)
- [*Straight-Path Following for Underactuated Marine Vessels using Deep Reinforcement Learning*](https://www.sciencedirect.com/science/article/pii/S2405896318321918) (2018)

Domain Randomization (DR):
- [*Evaluating Robustness of Deep Reinforcement Learning for Autonomous Surface Vehicle Control in Field Tests*](https://arxiv.org/abs/2505.10033) (2025)
- [*A Deep Reinforcement Learning Framework and Methodology for Reducing the Sim-to-Real Gap in ASV Navigation*](https://ieeexplore.ieee.org/abstract/document/10802067) (2024)
- [*Deep Reinforcement Learning for Path-Following Control of an Autonomous Surface Vehicle using Domain Randomization*](https://www.sciencedirect.com/science/article/pii/S2405896324017816) (2024, **Note**: Interestingly, path tracking is represented in a very similar way to our implementation)
- [*Domain randomization for transferring deep neural networks from simulation to the real world*](https://arxiv.org/abs/1703.06907) (2017, **Note:** first paper introducing DR)


Domain Adaptation (DA):
- [*RMA: Rapid Motor Adaptation for Legged Robots*](https://arxiv.org/abs/2107.04034) (2021)
- [*Domain Adaptation In Reinforcement Learning Via Latent Unified State Representation*](https://arxiv.org/abs/2102.05714) (2021)
- [*DARLA: Improving Zero-Shot Transfer in Reinforcement Learning*](https://arxiv.org/abs/1707.08475) (2018)

Robust Adversarial RL:
- [*Robust Adversarial Reinforcement Learning*](https://arxiv.org/abs/1703.02702) (2017, **Note**: It could somewhat be interpreted as domain randomization, but domain is controlled by an adversarial agent)
- [*Adversarial deep reinforcement learning based robust depth tracking control for underactuated autonomous underwater vehicle*](https://www.sciencedirect.com/science/article/pii/S0952197623019127) (2024)
- [*Falsification-driven reinforcement learning for maritime motion planning*](https://www.sciencedirect.com/science/article/pii/S0029801826014137)(2026, **Note**: This one explores a very similar concept to RARL; Falsification-driven RL, where the goal is to find hard scenarios for training the agent. In fact, I believe some people would argue RARL and this approach boil down to the same thing at the end of the day.)

Offline RL (learn a policy from pre-recorded dataset):
- [*Robust Offline Reinforcement Learning for Autonomous Vessel Navigation*](https://iopscience.iop.org/article/10.1088/1742-6596/3123/1/012006) (2025, **Note:** The Conservative Q-Learning (CQL) method is especially relevant)

System Identification:
- [*Reinforcement Learning-Based Tracking Control of USVs in Varying Operational Conditions*](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.00032/full) (2020, **Note:** the system is learning both the model's parameters and part of the control law online)
- [*Preparing for the Unknown: Learning a Universal Policy with Online System Identification*](https://arxiv.org/abs/1702.02453) (2017)

## Videos
- Intro to RL by the great youtube channel Arxiv Insights: [An Introduction to Reinforcement Learning](https://www.youtube.com/watch?v=JgvyzIkgxF0&pp=ygULaW50cm8gdG8gcmw%3D)
- High-level course on RL by Steve Brunton (his channel is amazing): [Reinforcement Learning](https://www.youtube.com/watch?v=0MNVhXEX9to&list=PLMrJAkhIeNNQe1JXNvaFvURxGY4gE9k74)
- Serie of very detailed videos on RL by the Mutual Information youtube channels. These ones are more advanced and go much more into the technical details. You can start here: [Reinforcement Learning, by the book](https://www.youtube.com/watch?v=NFo9v_yKQXA)
