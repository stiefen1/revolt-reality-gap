import torch as th
import numpy as np


def scale2(data, min=None, max=None):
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

def scale(data, min=None, max=None):
    data[:, 0, 0, :] = (data[:, 0, 0, :] - min[0]) / (max[0] - min[0])
    data[:, 0, 1, :] = (data[:, 0, 1, :] - min[1]) / (max[1] - min[1])
    data[:, 0, 2, :] = (data[:, 0, 2, :] - min[2]) / (max[2] - min[2])
    data[:, 0, 3, :] = (data[:, 0, 3, :] - min[3]) / (max[3] - min[3])
    data[:, 0, 4, :] = (data[:, 0, 4, :] - min[4]) / (max[4] - min[4])
    data[:, 0, 5, :] = (data[:, 0, 5, :] - min[5]) / (max[5] - min[5])
    data[:, 0, 6, :] = (data[:, 0, 6, :] - min[6]) / (max[6] - min[6])
    data[:, 0, 7, :] = (data[:, 0, 7, :] - min[7]) / (max[7] - min[7])
    data[:, 0, 8, :] = (data[:, 0, 8, :] - min[8]) / (max[8] - min[8])
    data[:, 0, 9, :] = (data[:, 0, 9, :] - min[9]) / (max[9] - min[9])
    data[:, 0, 10, :] = (data[:, 0, 10, :] - min[10]) / (max[10] - min[10])
    data[:, 0, 11, :] = (data[:, 0, 11, :] - min[11]) / (max[11] - min[11])
    data[:, 0, 12, :] = (data[:, 0, 12, :] - min[12]) / (max[12] - min[12])
    data[:, 0, 13, :] = (data[:, 0, 13, :] - min[13]) / (max[13] - min[13])
    data[:, 0, 14, :] = (data[:, 0, 14, :] - min[14]) / (max[14] - min[14])
    data[:, 0, 15, :] = (data[:, 0, 15, :] - min[15]) / (max[15] - min[15])
    return data

def scale3(data, min=None, max=None):
    return (data - min)/(max - min)

def relative_current(current_ne, yaw, uv):
    """Current relative to the vessel in the body frame, same as Current.uv0(yaw) - uv.

    current_ne: (n, 2) current north/east, yaw: (n,) heading in rad, uv: (n, 2) vessel surge/sway.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c*current_ne[:, 0] + s*current_ne[:, 1], c*current_ne[:, 1] - s*current_ne[:, 0]], axis=1) - uv

def calculate_input_data(a, input_type, use_true_states=True):
    """Unscaled inputs of one episode sampled by sample_data.py, (n_steps, 22) -> (n_steps, history_width).

    input_type 1: uvr, allocated thrust, relative current
               2: uvr, thruster speeds, angles, relative current, action
               3: uvr, allocated thrust
    use_true_states picks the true uvr and yaw, otherwise the measured uvr and the estimated yaw and uv.
    """
    assert a.shape[1] == 22, f"expected the 22 columns of sample_data.py, got {a.shape[1]}"
    uvr, yaw, uv = (a[:, 0:3], a[:, 16], a[:, 0:2]) if use_true_states else (a[:, 3:6], a[:, 17], a[:, 19:21])
    thrust, angles = a[:, 6:8], a[:, 8:10]
    allocated = 0.5 * np.stack([(thrust*np.cos(angles)).sum(axis=1), (thrust*np.sin(angles)).sum(axis=1)], axis=1)
    rel_current = relative_current(a[:, 10:12], yaw, uv)
    if input_type == 1:
        return np.hstack([uvr, allocated, rel_current])
    if input_type == 2:
        return np.hstack([uvr, thrust, angles, rel_current, a[:, 12:16]])
    if input_type == 3:
        return np.hstack([uvr, allocated])
    raise ValueError(f"Unknown input_type {input_type}")

# np.dot(thruster_speeds, np.cos(angles))
def calculate_input_data_1(data):
    raw_meas = data[:, 3:6]
    
    thrust1 = data[:, 6:8] * np.cos(3.1415*data[:, 8:10]-1.570796327)
    thrust1 = thrust1.sum(axis=1).reshape(-1, 1) * 0.5
    
    thrust2 = data[:, 6:8] * np.sin(3.1415*data[:, 8:10]-1.570796327)
    thrust2 = thrust2.sum(axis=1).reshape(-1, 1) * 0.5

    curr = data[:, 10:12]
    return np.concatenate([raw_meas, thrust1, thrust2, curr], axis=1)


def calculate_input_data_2(data):
    raw_meas = data[3:6]
    
    thrust1 = data[6:8] * np.cos(3.1415*data[8:10]-1.570796327)
    thrust1 = thrust1.sum(axis=0) * 0.5
    
    thrust2 = data[6:8] * np.sin(3.1415*data[8:10]-1.570796327)
    thrust2 = thrust2.sum(axis=0) * 0.5

    curr = data[10:12]
    return np.array([*raw_meas, thrust1, thrust2, *curr], dtype=np.float32)

def calculate_input_data_hw_5(data):
    raw_meas = data[3:6]
    
    thrust1 = data[6:8] * np.cos(3.1415*data[8:10]-1.570796327)
    thrust1 = thrust1.sum(axis=0) * 0.5
    
    thrust2 = data[6:8] * np.sin(3.1415*data[8:10]-1.570796327)
    thrust2 = thrust2.sum(axis=0) * 0.5

    # curr = data[10:12]
    return np.array([*raw_meas, thrust1, thrust2], dtype=np.float32)
    