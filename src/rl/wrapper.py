from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.utils.math_fn import ssa
import numpy as np, numpy.typing as npt
from typing import List

class RLWrapper:
    """
    Shared protocol for retrieving observation and mapping actions to commands for TrajTrackingEnv and RLTrajTrackingController.
    """

    def get_uvr(self, states: npt.NDArray, **kwargs) -> npt.NDArray:
        return np.take(states, (6, 7, 11))

    def get_rel_target(self, states: npt.NDArray, targets: list, **kwargs) -> npt.NDArray:
        return np.array([float(np.linalg.norm(t[0:2] - states[0:2])) for t in targets])

    def get_rel_yaw(self, states: npt.NDArray, targets: list, **kwargs) -> npt.NDArray:
        rel_yaws = []
        for t in targets:
            delta = t[0:2] - states[0:2]
            rel_yaws.append(ssa(states[5] + np.atan2(-delta[1], delta[0])))
        return np.array(rel_yaws)

    def get_speed_error(self, states: npt.NDArray, V_des: List[float], **kwargs) -> npt.NDArray:
        return np.linalg.norm(states[6:8]) - np.array(V_des)

    def get_azimuth_angles(self, states: npt.NDArray, n_active_thrusters: int, **kwargs) -> npt.NDArray:
        return states[12:12+n_active_thrusters]

    def get_thruster_speeds(self, states: npt.NDArray, n_active_thrusters: int, **kwargs) -> npt.NDArray:
        return states[12+n_active_thrusters:12+2*n_active_thrusters]

    
    ########################################################
    #               THIS DOES NOT PRODUCE RELATIVE CURRENT!
    # THIS PROVIDES ABSOlUTE CURRENT SPEED, IN BODY FRAME
    def get_rel_current_uv(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        u_current_0, v_current_0 = current.uv0(states[5])
        return np.array([u_current_0, v_current_0]) - states[6:8]

    def get_rel_current_u(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, current, **kwargs)[0]

    def get_rel_current_v(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, current, **kwargs)[1]
    
    
    
    #########################################################
    #               RELATIVE WIND SPEED
    #   

    def get_rel_wind_uv(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
        u_wind_0, v_current_0 = wind.uv0(states[5])
        return np.array([u_wind_0, v_current_0]) - states[6:8]

    def get_rel_wind_u(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, wind, **kwargs)[0]

    def get_rel_wind_v(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, wind, **kwargs)[1]
    
    
    
    
    
    
    def map_action_to_command(self, action: npt.NDArray, n_active_thrusters: int) -> npt.NDArray:
        """
        Map normalized action [-1,1] to actuator command range.
        
        action:     Normalized action                   (6,)
        
        Returns:
            Command for vessel actuators [azimuth, speeds]
        """
        command = np.zeros((6,))
        azimuth_angles_range = getattr(self, "azimuth_angles_range")
        thruster_speeds_range = getattr(self, "thruster_speeds_range")
        alpha_min, alpha_max = azimuth_angles_range["min"], azimuth_angles_range["max"]
        thruster_speed_min, thruster_speed_max = thruster_speeds_range["min"], thruster_speeds_range["max"]
        command[0:n_active_thrusters] = action[0:n_active_thrusters] * (alpha_max - alpha_min) / 2 + (alpha_min + alpha_max) / 2
        command[3:3+n_active_thrusters] = action[n_active_thrusters:2*n_active_thrusters] * (thruster_speed_max - thruster_speed_min) / 2 + (thruster_speed_min + thruster_speed_max) / 2
        return command
