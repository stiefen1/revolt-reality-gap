from python_vehicle_simulator.vehicles.revolt3 import RevoltSternThrusterParams, RevoltBowThrusterParams, RevoltParameters3DOF

from typing import Dict, Tuple, Any

def get_randomized_revolt_params(cfg: Dict) -> Tuple[RevoltParameters3DOF, Tuple[RevoltSternThrusterParams, RevoltSternThrusterParams, RevoltBowThrusterParams]]:
    # Nominal parameters
    nominal_hull_params = RevoltParameters3DOF()
    nominal_stern_params = RevoltSternThrusterParams()
    nominal_bow_params = RevoltBowThrusterParams()

    # Get configuration for each thruter + hull
    hull_cfg = cfg.get("hull", {})
    thrusters_cfg = cfg.get("thrusters", {})
    port_cfg = thrusters_cfg.get("port", {})
    starboard_cfg = thrusters_cfg.get("starboard", {})
    bow_cfg = thrusters_cfg.get("bow", {})

    port_params = RevoltSternThrusterParams(
        **{
            key: nominal_stern_params.__getattribute__(key) * (1.0 + float(param['value']) / 100.0)
            if param['percent'] else param['value']
            for key, param in port_cfg.items()
        }
    )
    starboard_params = RevoltSternThrusterParams(
        **{
            key: nominal_stern_params.__getattribute__(key) * (1.0 + float(param['value']) / 100.0)
            if param['percent'] else param['value']
            for key, param in starboard_cfg.items()
        }
    )
    bow_params = RevoltBowThrusterParams(
        **{
            key: nominal_bow_params.__getattribute__(key) * (1.0 + float(param['value']) / 100.0)
            if param['percent'] else param['value']
            for key, param in bow_cfg.items()
        }
    )
    hull_params = RevoltParameters3DOF(
        **{
            key: nominal_hull_params.__getattribute__(key) * (1.0 + float(param['value']) / 100.0)
            if param['percent'] else param['value']
            for key, param in hull_cfg.items()
        }
    )

    return hull_params, (port_params, starboard_params, bow_params)