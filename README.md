# Filling in the reality gap for the ReVolt

# TODO
Make the observation space of env and controller automatically the same to avoid redundancy -> maybe we can rely on the candidate obs and select the desired observations in the .yaml file to centralize information -> probably have to provide the shape of each observation as well ?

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

And install PyTorch 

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
```python scripts/nmpc_tracking.py```

# Training an agent
## On your computer
```python -m src.rl.train -c configs/train.yaml```

### Tracking performance along learning (Tensorboard)
Open another terminal and launch
```tensorboard --logdir <path_to_your_log_dir>```
make sure you replace ```<path_to_your_log_dir>``` by a valid logging directory (e.g. .\tb_logs\demo\).

## On NTNU's HPC unit
To get access to the [HPC unit](https://www.hpc.ntnu.no/idun/how-to-get-access-to-idun/), send an e-mail to support@itk.ntnu.no mentioning who you are and why you need access to it and put your main supervisor and I as CC. To train your agent on the HPC, you first need to clone the repo in there, follow the same installation instruction as for your personal computed, and run:

```python scripts/launch_slurm.py -c configs/train.yaml```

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
