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
        max_surge_noisy = np.max(data[:, 0, 3, :])
        max_sway_noisy = np.max(data[:, 0, 4, :])
        max_yaw_rate_noisy = np.max(data[:, 0, 5, :])
        max_thrust1 = np.max(data[:, 0, 6, :])
        max_thrust2 = np.max(data[:, 0, 7, :])
        max_current1 = np.max(data[:, 0, 8, :])
        max_current2 = np.max(data[:, 0, 9, :])
        min_surge = np.min(data[:, 0, 0, :])
        min_sway = np.min(data[:, 0, 1, :])
        min_yaw_rate = np.min(data[:, 0, 2, :])
        min_surge_noisy = np.min(data[:, 0, 3, :])
        min_sway_noisy = np.min(data[:, 0, 4, :])
        min_yaw_rate_noisy = np.min(data[:, 0, 5, :])
        min_thrust1 = np.min(data[:, 0, 6, :])
        min_thrust2 = np.min(data[:, 0, 7, :])
        min_current1 = np.min(data[:, 0, 8, :])
        min_current2 = np.min(data[:, 0, 9, :])
    else:
        # print("Using your min/maxes")
        (min_surge, min_sway, min_yaw_rate, min_surge_noisy, min_sway_noisy, min_yaw_rate_noisy, min_thrust1, min_thrust2, min_current1, min_current2), (max_surge, max_sway, max_yaw_rate,max_surge_noisy, max_sway_noisy, max_yaw_rate_noisy, max_thrust1, max_thrust2, max_current1, max_current2) = min, max
    data[:, 0, 0, :] = (data[:, 0, 0, :] - min_surge_noisy) / (max_surge_noisy - min_surge_noisy)
    data[:, 0, 1, :] = (data[:, 0, 1, :] - min_sway_noisy) / (max_sway_noisy - min_sway_noisy)
    data[:, 0, 2, :] = (data[:, 0, 2, :] - min_yaw_rate_noisy) / (max_yaw_rate_noisy - min_yaw_rate_noisy) #This is not a bug, normalize the true states together with the noisy ones.
    data[:, 0, 3, :] = (data[:, 0, 3, :] - min_surge_noisy) / (max_surge_noisy - min_surge_noisy)
    data[:, 0, 4, :] = (data[:, 0, 4, :] - min_sway_noisy) / (max_sway_noisy - min_sway_noisy)
    data[:, 0, 5, :] = (data[:, 0, 5, :] - min_yaw_rate_noisy) / (max_yaw_rate_noisy - min_yaw_rate_noisy)
    data[:, 0, 6, :] = (data[:, 0, 6, :] - min_thrust1) / (max_thrust1 - min_thrust1)
    data[:, 0, 7, :] = (data[:, 0, 7, :] - min_thrust2) / (max_thrust2 - min_thrust2)
    data[:, 0, 8, :] = (data[:, 0, 8, :] - min_current1) / (max_current1 - min_current1)
    data[:, 0, 9, :] = (data[:, 0, 9, :] - min_current2) / (max_current2 - min_current2)
    return data, (min_surge, min_sway, min_yaw_rate, min_surge_noisy, min_sway_noisy, min_yaw_rate_noisy, min_thrust1, min_thrust2, min_current1, min_current2), (max_surge, max_sway, max_yaw_rate,max_surge_noisy, max_sway_noisy, max_yaw_rate_noisy, max_thrust1, max_thrust2, max_current1, max_current2)