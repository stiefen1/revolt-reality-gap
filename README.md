# Filling in the *reality gap* for the ReVolt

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
- On your local machine (CPU-only): ```pip install torch=2.12.0```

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
## On your computer
```python -m src.rl.train -c configs/train_local.yaml```

### Tracking performance along learning (Tensorboard)
Open another terminal and launch
```tensorboard --logdir <path_to_your_log_dir>```
make sure you replace ```<path_to_your_log_dir>``` by a valid logging directory (e.g. .\tb_logs\demo\).

## On NTNU's HPC unit
To get access to the [HPC unit](https://www.hpc.ntnu.no/idun/how-to-get-access-to-idun/), send an e-mail to support@itk.ntnu.no mentioning who you are and why you need access to it and put your main supervisor and I as CC. To train your agent on the HPC, you first need to clone the repo in there, follow the same installation instruction as for your personal computer, and run:

```python -m scripts.launch_slurm.py -c configs/train_cluster.yaml --submit```

You can check the status of your launched jobs using ```squeue --me```

To ease your work, we highly recommend you to mount your personal folder from the hpc to easily access it from your local machine. Among other things, this will allow you to load weights trained on the cluster directly from your personal computer. To do so, please follow the instructions of **Method 2** [here](https://www.hpc.ntnu.no/idun/documentation/transferring-data/#ib-toc-anchor-4).

### Tracking performance along learning (Tensorboard)
Open another terminal on the cluster and run
```
tensorboard --logdir <path_to_your_log_dir> --port 6006
```
Make sure you replace ```<path_to_your_log_dir>``` by a valid logging directory (e.g. .\tb_logs\demo\). On your laptop, open an ssh tunnel that forwards port 6006 to your local machine:
```
ssh -L 6006:localhost:6006 username@idun-login1.hpc.ntnu.no
```
And then open ```http://localhost:6006```

# Testing your agent - load_and_test.py
The simplest way to qualitatively check the performance of your agent is to use ```src/rl/load_and_test.py```. Everytime you train an agent, both the weights of the model and the corresponding configuration file (.yaml) are saved at the same place. To use load_and_test.py, you must specify the path to each of them using the variables path_to_cfg and path_to_weights. Then simply run

```
python -m src.rl.load_and_test.py
```

An interactive window should open and display the vessel trying to track a trajectory.

# Testing your agent - The Arena (TODO)
Depending on the scope of the projects, we will build the code required to compare quantitatively the performance of your RL agents.

# Ressources
See [this document](Reinforcement_Learning_for_Trajectory_Tracking_of_a_Model_Vessel.pdf) for details about how we formulate the trajectory tracking problem in the current RL implementation.
## Theory of Reinforcement Learning
- OpenAI's introduction to RL: 
    - [Part 1: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
    - [Part 2: Kinds of RL Algorithms](https://spinningup.openai.com/en/latest/spinningup/rl_intro2.html)
    - [Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

## Books & Papers
The book [*Reinforcement Learning: An Introduction*](https://www.akademika.no/teknologi/kunstig-intelligens/reinforcement-learning/9780262039246?srsltid=AfmBOorJo0TLUGkhOprYJVgdTiTFJhbqMt21W5JbXrordO_19_Ypur0I) is generally considered as the holy bible of RL. It's maybe too much of a read for this project, but if you're curious about specific RL-related topics, you should start here.

Papers related to reality gap / sim-to-real transfer:
- [*Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey*](https://arxiv.org/abs/2009.13303) (2021, **Note**: According to them, the main methods used at that time were *domain randomization*, *domain adaptation*, *imitation learning*, *meta-learning* and *knowledge distillation*)

Papers related to autonomous vessels:
- [*Deep Reinforcement Learning Based Tracking Control of an Autonomous Surface Vessel in Natural Waters*
](https://arxiv.org/abs/2302.08100) (2023)
- [*Path Following Optimization for an Underactuated USV Using Smoothly-Convergent Deep Reinforcement Learning*](https://ieeexplore.ieee.org/document/9086759) (2020)
- [*USV Path-Following Control Based On Deep Reinforcement Learning and Adaptive Control*](https://ieeexplore.ieee.org/document/9389360) (2020)
- [*Deep reinforcement learning-based controller for path following of an unmanned surface vehicle*](https://www.sciencedirect.com/science/article/pii/S0029801819302203) (2019)
- [*Straight-Path Following for Underactuated Marine Vessels using Deep Reinforcement Learning*](https://www.sciencedirect.com/science/article/pii/S2405896318321918) (2018)

Domain Randomization:
- [*Deep Reinforcement Learning for Path-Following Control of an Autonomous Surface Vehicle using Domain Randomization*](https://www.sciencedirect.com/science/article/pii/S2405896324017816) (2024, **Note**: Interestingly, path tracking is represented in a very similar way to our implementation)

Domain Adaptation:
- [*RMA: Rapid Motor Adaptation for Legged Robots*](https://arxiv.org/abs/2107.04034) (2021)
- [*Domain Adaptation In Reinforcement Learning Via Latent Unified State Representation*](https://arxiv.org/abs/2102.05714) (2021)
- [*DARLA: Improving Zero-Shot Transfer in Reinforcement Learning*](https://arxiv.org/abs/1707.08475) (2018)

Robust RL:
- [*Robust Adversarial Reinforcement Learning*](https://arxiv.org/abs/1703.02702) (2017, **Note**: It could somewhat be interpreted as domain randomization, but domain is controlled by an adversarial agent)

## Videos
- Intro to RL by the great youtube channel Arxiv Insights: [An Introduction to Reinforcement Learning](https://www.youtube.com/watch?v=JgvyzIkgxF0&pp=ygULaW50cm8gdG8gcmw%3D)
- High-level course on RL by Steve Brunton (his channel is amazing): [Reinforcement Learning](https://www.youtube.com/watch?v=0MNVhXEX9to&list=PLMrJAkhIeNNQe1JXNvaFvURxGY4gE9k74)
- Serie of very detailed videos on RL by the Mutual Information youtube channels. These ones are more advanced and go much more into the technical details. You can start here: [Reinforcement Learning, by the book](https://www.youtube.com/watch?v=NFo9v_yKQXA)



