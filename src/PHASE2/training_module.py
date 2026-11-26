import numpy as np
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3, RevoltThrusterParameters, RevoltParameters3DOF
from python_vehicle_simulator.lib.weather import Wind, Current
from src.PHASE2.adaptation_module import Nett
import torch as th
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
from torch.utils.data import Dataset, DataLoader
from src.PHASE2.custom_dataset import CustomDataset
from src.PHASE2.scale import scale3, calculate_input_data_1, calculate_input_data_hw_5
import matplotlib.pyplot as plt
from stable_baselines3.sac import SAC
from pathlib import Path


def window_labels(b, n_steps, history_length):
    """Label for each window a[i:i+history_length]: the privileged info at the window's newest step.

    Accepts per-step labels, (n_steps, 1, d) or (n_steps, d), and the older
    one-label-per-episode format, (1, d). Returns (n_steps - history_length, d).
    """
    b = np.asarray(b)
    b = b.reshape(-1, b.shape[-1])
    n_windows = max(n_steps - history_length, 0)
    if b.shape[0] == n_steps:
        return b[history_length - 1:history_length - 1 + n_windows]
    if b.shape[0] == 1:
        return np.repeat(b, n_windows, axis=0)
    raise ValueError(f"Got {b.shape[0]} labels for an episode of {n_steps} steps, expected 1 or {n_steps}")


class TrainingModule:
    def __init__(self,
                path_to_extractor,
                mhistory_length = 50,
                history_width = 7,
                lr = 0.001,
                momentum = 0.9,
                kernel_size = [(7, 5)],   #CNN structure
                stride_size = [(7, 5)],
                cnn_channel_size = [32],
                mlp_net_size = [64, 64],    #MLP structure
                cnn_inn_channel = 1,
                input_type = -1,
                input_shape = -1,
                adaptation_model_path = ""):             #For 2d is this always 1
        assert input_type != -1
        assert input_shape != -1
        self.input_type = input_type
        self.device = th.device(th.accelerator.current_accelerator().type if th.accelerator.is_available() else 'cpu')
        self.mhistory_length = mhistory_length
        model = SAC.load(os.path.join(Path.cwd(), path_to_extractor), device=self.device)
        self.extractor = model.actor.features_extractor

        
        dummy = self.extractor.ann(th.zeros((1, input_shape), dtype=th.float32).to(self.device)).detach()
        latent_space_dim = int(dummy.shape[1])
        print("INITIALIZING WITH LATENT SPACE", latent_space_dim)
        # # NN Initialization
        self.adaptation_net1 = Nett(
                cnn_kernel_size = kernel_size,
                cnn_stride_size = stride_size,
                cnn_inn_channel = cnn_inn_channel,
                mlp_net_size=mlp_net_size,
                cnn_channel_size=cnn_channel_size,
                latent_space_dim = latent_space_dim, #latent_space_dim,
                history_length = self.mhistory_length, # how many state and action sequences to use
                history_width = history_width
        )
        if(adaptation_model_path != ""):
            print("Loading prev. Model")
            self.adaptation_net1.load_state_dict(th.load(adaptation_model_path))
            
        self.adaptation_net1.to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.adaptation_net1.parameters(), lr=lr)



    def run(self, training_paths, validation_paths, j, num_epochs = 20, batch_size=1000):
        
        #Load data from files. 
    
    
        loaded_training = []
        loaded_test = []
        for p in training_paths:
            loaded_training += pickle.load(open(p, 'rb'))
        for p in validation_paths:
            loaded_test += pickle.load(open(p, 'rb'))

        training_data = []
        training_labels = []
        test_data = []
        test_labels = []
        # print(loaded_training)
        print("loading data")
        max_ = np.array([2.37515754,  1.94355429,  1.36492537,  2.37515754,  1.94355429,  1.36492537, 96.22498976, 96.22493067,  1.57079633,  1.57079633,  0.42234111,  0.23623232, 1., 1., 1., 1.])
        min_ = np.array([-1.72400878e+00, -1.89889861e+00,-1.33589213e+00, -1.72400878e+00, -1.89889861e+00,-1.33589213e+00,  0.0,  0.0, -1.57079633e+00, -1.57079633e+00, -1.02688303e+00, -2.36685901e-01, -1., -1., -1., -1.])
        
        for l in loaded_training:
            a,b = l
            for i in range(a.shape[0]-self.mhistory_length): #going through the history => add it to training data.
                if(self.input_type == 1):
                    training_data.append(np.stack([calculate_input_data_1(scale3(a[i:i+self.mhistory_length, :], min_, max_)).T]))
                if(self.input_type == 2):
                    training_data.append(np.stack([scale3(a[i:i+self.mhistory_length, :], min_, max_)[:, 3:].T]))  
                if(self.input_type == 3):
                    training_data.append(np.stack([calculate_input_data_hw_5(scale3(a[i:i+self.mhistory_length, :], min_, max_))[:, 3:].T]))  

            training_labels.extend(window_labels(b, a.shape[0], self.mhistory_length))
        for l in loaded_test:
            a,b = l
            for i in range(a.shape[0]-self.mhistory_length): #going through the history => add it to training data.
                if(self.input_type == 1):
                    test_data.append(np.stack([calculate_input_data_1(scale3(a[i:i+self.mhistory_length, :], min_, max_)).T]))
                if(self.input_type == 2):
                    test_data.append(np.stack([scale3(a[i:i+self.mhistory_length, :], min_, max_)[:, 3:].T]))           

            test_labels.extend(window_labels(b, a.shape[0], self.mhistory_length))

            
        # print("done loading data")
        training_data = np.array(training_data)
        training_labels = np.array(training_labels)
        
        print("Shape of training data", training_data.shape)
        test_data = np.array(test_data)
        test_labels = np.array(test_labels)
        
        
        
        
        
        
        
        
        
        
        
        
        




        #Load dataset

        training_dataset = CustomDataset(training_data, training_labels)
        training_dataloader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        test_dataset = CustomDataset(test_data, test_labels)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, num_workers=0)









        #Start training

        
        training_loss = []
        test_loss = []
        print("start trainig")
        # if j>2000: alpha=0
        # else:      alpha = 1 - j*5e-4
        alpha = 0
        print("alpha this time ", alpha)
        for epoch in range(num_epochs):
            true_training = []
            pred_training = []
            true_test = []
            pred_test = []
            for batch_data_training, batch_labels_training in training_dataloader:
                # batch_data_training, batch_labels_training = batch_data_training.to(self.device), batch_labels_training.to(self.device)
                j += 1
                # if j>2000: alpha=0
                # else:      alpha = 1 - j*5e-4
                
                
                #Gradually going to the noisy measurements instead!
                # u = alpha*batch_data_training[:, :, 0, :] + (1-alpha)*batch_data_training[:, :, 3, :]
                # v = alpha*batch_data_training[:, :, 1, :] + (1-alpha)*batch_data_training[:, :, 4, :]
                # r = alpha*batch_data_training[:, :, 2, :] + (1-alpha)*batch_data_training[:, :, 5, :]
                # u = u.reshape(-1, 1, 1, self.mhistory_length) #Shape back to the original 
                # v = v.reshape(-1, 1, 1, self.mhistory_length)
                # r = r.reshape(-1, 1, 1, self.mhistory_length)
                
    
                # m = th.cat([u, v, r], dim=2)
                # batch_data_training = th.cat([m, batch_data_training[:, :, 6:, :]], dim=2)
                

                # print("training shape", batch_data_training.shape)
                batch_data_training = batch_data_training.detach().to(th.float32).to(self.device)
                batch_labels_training = batch_labels_training.detach().to(th.float32).to(self.device)
                
                # print("input ", batch_labels_training[0:10])
                # Forward pass
                self.optimizer.zero_grad()
                self.adaptation_net1.train() #Training mode
                outputs_training = self.adaptation_net1(batch_data_training)
                y_true = self.extractor.ann(batch_labels_training).detach()
                # print(outputs_training[0:10])
                # print("output ", y_true[0:10])
                assert outputs_training.shape == y_true.shape, f"prediction {tuple(outputs_training.shape)} vs target {tuple(y_true.shape)}"
                loss = self.criterion(outputs_training, y_true)
                pred_training.append(outputs_training)
                true_training.append(y_true)
                
                # Backward pass and optimization
                loss.backward()
                self.optimizer.step()
                
                training_loss.append(loss.item())
            
            assert round(loss.item(), 3) != 0.000
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
            
            #Test loss
            s = []
            for batch_data, batch_labels in test_dataloader:
                # batch_data, batch_labels = batch_data.to(self.device), batch_labels.to(self.device)
                #Gradually going to the noisy measurements instead!
                # u = alpha*batch_data[:, :, 0, :] + (1-alpha)*batch_data[:, :, 3, :]
                # v = alpha*batch_data[:, :, 1, :] + (1-alpha)*batch_data[:, :, 4, :]
                # r = alpha*batch_data[:, :, 2, :] + (1-alpha)*batch_data[:, :, 5, :]
                # u = u.reshape(-1, 1, 1, self.mhistory_length) #Shape back to the original 
                # v = v.reshape(-1, 1, 1, self.mhistory_length)
                # r = r.reshape(-1, 1, 1, self.mhistory_length)
                # m = th.cat([u, v, r], dim=2)
                # batch_data = th.cat([m, batch_data[:, :, 6:, :]], dim=2)
                batch_data = batch_data.detach().to(th.float32).to(self.device)
                batch_labels = batch_labels.detach().to(th.float32).to(self.device)
                # print("shape of test data", batch_data.shape)
                #Evaluation mode
                self.adaptation_net1.eval()
                outputs = self.adaptation_net1(batch_data)
                y_true = self.extractor.ann(batch_labels).detach()
                pred_test.append(outputs)
                true_test.append(y_true)
                assert outputs.shape == y_true.shape, f"prediction {tuple(outputs.shape)} vs target {tuple(y_true.shape)}"
                loss = self.criterion(outputs, y_true)
                test_loss.append(loss.item())
                s.append(loss.item())
            print("Test loss", np.mean(np.array(s)))
            
        return (training_loss, test_loss, j)
        






