from python_vehicle_simulator.lib.simulator import Simulator
from python_vehicle_simulator.lib.env import NavEnv
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3

from python_vehicle_simulator.lib.weather import Wind, Current
from python_vehicle_simulator.utils.unit_conversion import DEG2RAD
from python_vehicle_simulator.lib.path import PWLPath

from src.vessel.guidance import TrajectoryTrackingGuidance
from src.vessel.navigation import NavigationRevolt
from src.rl.sac_controller import SACTrajTrackingController
from src.rl.cbf import HigherOrderControlBarrierFunction

import numpy as np, matplotlib.pyplot as plt

dt = 0.2
horizon = 30
dp_mode = False

# path_to_params = "Z:/dev/revolt-reality-gap/models/SAC/2026_08_04_16_03_33_task0"
# path_to_params = "C:/dev/revolt-reality-gap/models/SAC/2026_10_15_10_58_26_task8"
# path_to_params = "Z:/dev/revolt-reality-gap/checkpoints/SAC/2026_10_15_13_07_49"
path_to_params = "Z:/dev/revolt-reality-gap/models/SAC/2026_10_15_13_10_19"


vessel = ReVolt3(
        dt,
        eta=(0.1, 0, 0),
        nu=(0.5, 0, 0),
        dp_mode=dp_mode,
        control=SACTrajTrackingController(
           path_to_params=path_to_params,
           psf=HigherOrderControlBarrierFunction(e_max=0.5, speed_error_max=0.15, gamma=1) 
           ),
        guidance=TrajectoryTrackingGuidance(
            PWLPath.sample(d_tot=500, max_turn_deg=80, seg_len_range=(10, 15), seed=42).smooth(3),
            0.5,
            dt,
            horizon            
        ),
        navigation=NavigationRevolt(np.array([0.1, 0, 0, 0.5, 0, 0] + 12*[0]), dt, dp_mode=dp_mode, seed=42),
    )

env = NavEnv(
    own_vessel=vessel,
    target_vessels=[],
    obstacles=[],
    dt=dt,
    current=Current(beta=-30.0*DEG2RAD, v=0.1),
    wind=Wind(beta=60.0*DEG2RAD, v=3.0)
)

sim = Simulator(
        env,
        dt=dt,
        render_mode="human",
        verbose=2,
        skip_frames=1,
        window_size=(6, 6)
    )

sim.run(tf=500, render=True, store_data=True, theta=np.array([1, 1, 1, 1, 1, 1]))

# After calling plot_gnc_data_multi, add:
nav_data = sim.simulation_data['gnc_data']['navigation']
vessel_data = sim.simulation_data['own_vessel_states']

fig1 = sim.plot_gnc_data_multi([
    'navigation.eta[0]',
    'vessel.eta[0]'
    ], x_path=['navigation.eta[1]', 'vessel.eta[1]'])
vessel.guidance.path.plot(ax=fig1.axes[0])
fig1.axes[0].set_aspect('equal')

fig5 = sim.plot_gnc_data_multi([
    'vessel.nu[0]', 'vessel.nu[1]'
])

fig6 = sim.plot_gnc_data_multi([
    'navigation.actual_states[15]',
    'navigation.actual_states[16]',
    'navigation.actual_states[17]'
])

# fig7 = sim.plot_gnc_data_multi([
#     'diagnosis.diagnosis.diagnosis_theta[0]',
#     'diagnosis.diagnosis.diagnosis_theta[1]',
#     'diagnosis.diagnosis.diagnosis_theta[3]',
#     'diagnosis.diagnosis.diagnosis_theta[4]',
# ])

# fig8 = sim.plot_gnc_data_multi([
#     'diagnosis.diagnosis.diagnosis_theta_cov[0]',
#     'diagnosis.diagnosis.diagnosis_theta_cov[1]',
#     'diagnosis.diagnosis.diagnosis_theta_cov[3]',
#     'diagnosis.diagnosis.diagnosis_theta_cov[4]',
# ])

plt.show(block=True)