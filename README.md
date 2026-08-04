# Filling in the reality gap for the ReVolt

# TODO
Make the observation space of env and controller automatically the same to avoid redundancy -> maybe we can rely on the candidate obs and select the desired observations in the .yaml file to centralize information -> probably have to provide the shape of each observation as well ?

# Main features
All tests are run through configuration files (.yaml). 

# Installation
```
git clone --recurse-submodules https://github.com/stiefen1/revolt-reality-gap
```

Make sure each submodule is set to branch ```revolt-reality-gap``` and then run

```
pip install -e submodules/PythonVehicleSimulator
```
```
pip install -e submodules/stable-baselines3-mpc
```

# Missing package after installation
casadi, tqdm, shapely, scipy, pyYAML

# Verify installation
```python scripts/nmpc_tracking.py```

# Training an agent
## On your computer
```python -m src.rl.train -c configs/train.yaml```

## On NTNU's high performance computing (HPC) unit
To get access to the [HPC unit](https://www.hpc.ntnu.no/idun/how-to-get-access-to-idun/), send an e-mail to support@itk.ntnu.no mentioning who you are and why you need access to it and put your main supervisor and I as CC. To train your agent on the HPC, you first need to clone the repo in there and run:

```python scripts/launch_slurm.py -c configs/train.yaml```

## Tracking performance along learning (Tensorboard)
Open another terminal and launch
```tensorboard --logdir <path_to_your_log_dir>```
make sure you replace ```<path_to_your_log_dir>``` by a valid logging directory (e.g. .\tb_logs\demo\).

# Testing your agent - The Arena (TODO)
