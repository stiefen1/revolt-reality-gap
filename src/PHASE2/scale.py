import torch as th
import numpy as np


def scale(data, min=None, max=None):
    if(min==None or max==None):
        print("Creating a new scaler for you")
        print("shape of data", data.shape)
        
        # max_surge = max(max(d[0][0, :]) for d in data)
        max_surge = np.max(data[:, 0, 0, :])
        max_sway = np.max(data[:, 0, 1, :])
        max_yaw_rate = np.max(data[:, 0, 2, :])
        max_thrust1 = np.max(data[:, 0, 3, :])
        max_thrust2 = np.max(data[:, 0, 4, :])
        min_surge = np.min(data[:, 0, 0, :])
        min_sway = np.min(data[:, 0, 1, :])
        min_yaw_rate = np.min(data[:, 0, 2, :])
        min_thrust1 = np.min(data[:, 0, 3, :])
        min_thrust2 = np.min(data[:, 0, 4, :])
    else:
        # print("Using your min/maxes")
        (min_surge, min_sway, min_yaw_rate, min_thrust1, min_thrust2), (max_surge, max_sway, max_yaw_rate, max_thrust1, max_thrust2) = min, max
    data[:, 0, 0, :] = (data[:, 0, 0, :] - min_surge) / (max_surge - min_surge)
    data[:, 0, 1, :] = (data[:, 0, 1, :] - min_sway) / (max_sway - min_sway)
    data[:, 0, 2, :] = (data[:, 0, 2, :] - min_yaw_rate) / (max_yaw_rate - min_yaw_rate)
    data[:, 0, 3, :] = (data[:, 0, 3, :] - min_thrust1) / (max_thrust1 - min_thrust1)
    data[:, 0, 4, :] = (data[:, 0, 4, :] - min_thrust2) / (max_thrust2 - min_thrust2)
    return data, (min_surge, min_sway, min_yaw_rate, min_thrust1, min_thrust2), (max_surge, max_sway, max_yaw_rate, max_thrust1, max_thrust2)