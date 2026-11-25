from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.utils.math_fn import ssa
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3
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

    ##################################################################
    #                       Speed error, but not r - error?
    #
    def get_speed_error(self, states: npt.NDArray, V_des: List[float], **kwargs) -> npt.NDArray:
        return np.linalg.norm(states[6:8]) - np.array(V_des)

    def get_azimuth_angles(self, states: npt.NDArray, n_active_thrusters: int, **kwargs) -> npt.NDArray:
        return states[12:12+n_active_thrusters]

    def get_thruster_speeds(self, states: npt.NDArray, n_active_thrusters: int, **kwargs) -> npt.NDArray:
        return states[15:15+n_active_thrusters]

    
    ########################################################
    #                           Rel Current Speed and not rel Ship speed? OK
    #                           
    def get_rel_current_uv(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        u_current_0, v_current_0 = current.uv0(states[5])
        return np.array([u_current_0, v_current_0]) - states[6:8]

    def get_rel_current_u(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, current, **kwargs)[0]

    def get_rel_current_v(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, current, **kwargs)[1]
    
    
    
    #Assuming that the OCEAN IS IRROTATIONAL => JUST PICK r
    #####################################################3
    #           Also since u_rel = u - u_current
    #           This is just -rel_current_uv
    def get_rel_u_times_v(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        return self.get_rel_current_u(states, current, **kwargs) * self.get_rel_current_v(states, current, **kwargs)
    
    def get_rel_u_times_r(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        return -self.get_rel_current_u(states, current, **kwargs) * self.get_uvr(states)[2]
    
    def get_rel_v_times_r(self, states: npt.NDArray, current: Current, **kwargs) -> npt.NDArray:
        return -self.get_rel_current_v(states, current, **kwargs) * self.get_uvr(states)[2]
    
    # This is not truly "relative" since the ocean is irrotational, but, but
    def get_rel_r_times_r(self, states: npt.NDArray, **kwargs) -> npt.NDArray:
            return self.get_uvr(states)[2] * self.get_uvr(states)[2]
    
    
    
    
    #########################################################
    #               RELATIVE WIND SPEED
    #   

    def get_rel_wind_uv(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
        u_wind_0, v_current_0 = wind.uv0(states[5])
        return np.array([u_wind_0, v_current_0]) - states[6:8]
    
    def get_rel_wind_V_squared_and_gamma(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
        gamma = wind.gamma_w(states[5])
        v = self.get_rel_wind_uv(states, wind, **kwargs)
        V_squared = np.inner(v, v)
        return np.array([V_squared, gamma])
    
    def get_rel_wind_V_squared_and_cos_sin_gamma(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
            gamma = wind.gamma_w(states[5])
            v = self.get_rel_wind_uv(states, wind, **kwargs)
            V_squared = np.inner(v, v)
            cos_gamma = np.cos(gamma)
            sin_gamma = np.sin(gamma)
            sin_2gamma = np.sin(2 * gamma)
            return np.array([V_squared, cos_gamma, sin_gamma, sin_2gamma])

    def get_rel_wind_u(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, wind, **kwargs)[0]

    def get_rel_wind_v(self, states: npt.NDArray, wind: Wind, **kwargs) -> npt.NDArray:
        return self.get_rel_current_uv(states, wind, **kwargs)[1]
    
    
    
    #########################################################<33
    #               Priveledged information
    #    

    
    def get_time_constants(self, vessel: ReVolt3, **kwargs) -> npt.NDArray:
        if(vessel.dp_mode):
            return np.hstack((vessel.actuator_params.T_n, vessel.actuator_params.T_a))
        else:
            return np.hstack((vessel.actuator_params.T_n[0:2], vessel.actuator_params.T_a[0:2]))
    
    def get_wind_coef(self, vessel: ReVolt3, **kwargs) -> npt.NDArray:
        return np.hstack((vessel.vessel_params.cx, vessel.vessel_params.cy, vessel.vessel_params.cn, vessel.vessel_params.proj_area_f, vessel.vessel_params.proj_area_l))
    
    def get_mass_matrix(self, vessel: ReVolt3, **kwargs) -> npt.NDArray:
        #mass-X_u_dot, mass-Y_v_dot, mass*xg-Y_r_dot, Iz - N_v_dot
        if(not np.array_equal(vessel.vessel_params.MASS_MATRIX_ENTRIES, np.array([-1.0, -1.0, -1.0, -1.0]))):
            # print("RETURNING THE GOOD STUFF ", vessel.vessel_params.MASS_MATRIX_ENTRIES)
            array = vessel.vessel_params.MASS_MATRIX_ENTRIES
        else:
            array = np.hstack((vessel.vessel_params.m_tot-vessel.vessel_params.Xudot, 
                           vessel.vessel_params.m_tot-vessel.vessel_params.Yvdot,
                           vessel.vessel_params.m_tot*vessel.vessel_params.rg[0]-vessel.vessel_params.Yrdot,
                           vessel.vessel_params.Iz - vessel.vessel_params.Nvdot))
        return array
    
    def get_coriolis_matrix_no_munk_moment(self, vessel: ReVolt3, **kwargs) -> npt.NDArray:
        #Return this: (m - X_u_dot), (mxg - Y_v_dot)
        vp = vessel.vessel_params
        array = np.hstack((vp.m_tot - vp.Xudot,
                           vp.m_tot*vp.rg[0] - vp.Yvdot))
        return array
         
    def get_munk_moment(self,vessel: ReVolt3, **kwargs) -> npt.NDArray:
        vp = vessel.vessel_params
        array = np.array([vp.Xudot - vp.Yvdot]) 
        return array
    
    
    def get_damping_matrix(self, vessel: ReVolt3, **kwargs) -> npt.NDArray:
        vp = vessel.vessel_params
        return np.hstack((vp.Xu, vp.Yv, vp.Nv, vp.Yr, vp.Nr))
    
    def get_thrust_power_coef(self, vessel: ReVolt3, **kwargs) -> npt.NDArray:
        if(vessel.dp_mode):
            return np.hstack((vessel.actuator_params.k_pos, vessel.actuator_params.k_pos))
        else:
            return np.hstack((vessel.actuator_params.k_pos[0:2], vessel.actuator_params.k_pos[0:2]))
    
        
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
