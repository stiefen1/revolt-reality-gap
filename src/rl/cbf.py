from src.rl.safety import ISafetyFilter, vessel_disturbance
from python_vehicle_simulator.lib.path import PWLPath
from python_vehicle_simulator.lib.weather import Current, Wind

from python_vehicle_simulator.vehicles.revolt3 import ReVolt3Dynamics, RevoltParameters3DOF, RevoltThrusterParameters


from typing import Optional, Tuple, Dict

import numpy as np, casadi as cs

class DiscreteControlBarrierFunction(ISafetyFilter):
    """
    One-step CBF minimizing the normalized change to the RL command:

        V = Q[0] * distance_to_path**2 + Q[1] * (surge - V_des)**2
        h = V_max - V
        h(f_dt(x, u)) >= exp(-gamma * dt) * h(x)

    This is the sampled decay bound implied by h_dot >= -gamma*h, not
    a continuous-time guarantee. Uses nominal actuator dynamics and frozen
    disturbances/target speed over one decision period. Distance is to the
    complete path polyline, including its endpoints (global nearest branch).
    The optimization is nonlinear/nonconvex, not a QP. Infeasibility or solver
    failure raises RuntimeError; no uncertified fallback command is returned.
    """
    thrusters = RevoltThrusterParameters()
    vessel = RevoltParameters3DOF()

    def __init__(
        self,
        V_max: float = 1.0,
        Q: Tuple[float, float] = (1.0, 1.0),
        gamma: float = 1.0,
        tol: float = 1e-2,
        solver_opts: Optional[Dict] = None,
    ):
        self.Q = np.asarray(Q, dtype=float)
        if self.Q.shape != (2,) or not np.all(np.isfinite(self.Q)) or np.any(self.Q <= 0):
            raise ValueError("Q must contain two positive finite weights (path, surge speed).")
        if not np.isfinite(V_max) or V_max <= 0 or not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("V_max and gamma must be positive and finite.")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be nonnegative and finite.")
        self.V_max, self.gamma, self.tol = V_max, gamma, tol
        self.solver_opts = {
            "error_on_fail": False, "print_time": False,
            "ipopt.print_level": 0, "ipopt.sb": "yes",
            "ipopt.max_iter": 100, "ipopt.bound_relax_factor": 0.0,
            "ipopt.constr_viol_tol": 1e-8,
        } | (solver_opts or {})
        self.dt: Optional[float] = None
        self.solver: Optional[cs.Function] = None
        self._coords: Optional[np.ndarray] = None

    def setup(self, dt: float, dp_mode: bool) -> None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite.")
        self.dt = dt
        self.f = ReVolt3Dynamics(dt, dp_mode=dp_mode)._fd
        self.u_lb = np.concatenate([self.thrusters.alpha_min, self.thrusters.speed_min])
        self.u_ub = np.concatenate([self.thrusters.alpha_max, self.thrusters.speed_max])
        if not dp_mode:
            self.u_lb[[2, 5]] = self.u_ub[[2, 5]] = 0.0
        span = self.u_ub - self.u_lb
        self.w = np.divide(1.0, span, out=np.zeros(6), where=span > 0)
        self.reset()

    def reset(self) -> None:
        self.solver, self._coords = None, None

    def _build_solver(self, coords: np.ndarray) -> None:
        assert self.dt is not None
        starts, segments = coords[:-1], np.diff(coords, axis=0)
        lengths_sq = np.sum(segments**2, axis=1)
        valid = lengths_sq > 0
        if not np.any(valid):
            raise ValueError("The path must contain at least one nonzero-length segment.")
        a, t = cs.DM(starts[valid].T), cs.DM(segments[valid].T)
        lengths = cs.DM(lengths_sq[valid].reshape(1, -1))
        x, u = cs.MX.sym("x", 18), cs.MX.sym("u", 6)  # type: ignore
        u_rl, d, speed = cs.MX.sym("u_rl", 6), cs.MX.sym("d", 3), cs.MX.sym("speed")  # type: ignore

        def lyapunov(state):
            offset = cs.repmat(state[:2], 1, a.size2()) - a
            fraction = cs.fmin(1, cs.fmax(0, cs.sum1(offset * t) / lengths))
            residual = offset - t * cs.repmat(fraction, 2, 1)
            distance_sq = cs.mmin(cs.sum1(residual**2))
            return self.Q[0] * distance_sq + self.Q[1] * (state[6] - speed)**2

        x_next = self.f(x, u, np.ones(6), d)
        h, h_next = self.V_max - lyapunov(x), self.V_max - lyapunov(x_next)
        decay = np.exp(-self.gamma * self.dt)
        residual = h_next - decay * h
        params = cs.vertcat(x, u_rl, d, speed)
        self.barrier = cs.Function("cbf_barrier", [u, params], [h, h_next, residual, x_next])
        self.solver = cs.nlpsol("cbf", "ipopt", {
            "x": u, "p": params,
            "f": cs.sumsqr(cs.DM(self.w) * (u - u_rl)), "g": residual,
        }, self.solver_opts)
        self._coords = coords.copy()

    def __call__(
            self,
            u_rl: np.ndarray,
            states: np.ndarray,
            path: PWLPath,
            V_des: float,
            current: Optional[Current] = None,
            wind: Optional[Wind] = None
        ) -> Tuple[np.ndarray, Dict]:
        if self.dt is None:
            raise RuntimeError("Call setup(dt, dp_mode) before using the filter.")
        x = np.asarray(states, dtype=float)
        command = np.asarray(u_rl, dtype=float)
        if x.shape != (18,) or command.shape != (6,):
            raise ValueError("Expected states of shape (18,) and u_rl of shape (6,).")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(command)) or not np.isfinite(V_des):
            raise ValueError("States, commands and desired speed must be finite.")
        coords = np.asarray(path.as_linestring().coords, dtype=float)[:, :2]
        if not np.all(np.isfinite(coords)):
            raise ValueError("Path coordinates must be finite.")
        if self.solver is None or self._coords is None or not np.array_equal(coords, self._coords):
            self._build_solver(coords)
        assert self.solver is not None
        disturbance = vessel_disturbance(x, current, wind, self.vessel)
        if not np.all(np.isfinite(disturbance)):
            raise ValueError("Environmental forces must be finite.")
        params = np.concatenate([x, command, disturbance, [V_des]])
        candidate = np.clip(command, self.u_lb, self.u_ub)
        h, h_next, residual, x_next = self.barrier.call([candidate, params])
        status = "RL command feasible"
        if float(residual) < 0:
            result = self.solver.call({
                "x0": candidate, "p": params, "lbx": self.u_lb, "ubx": self.u_ub,
                "lbg": 0, "ubg": np.inf,
            })
            stats = self.solver.stats()
            status = stats["return_status"]
            if not stats["success"]:
                raise RuntimeError(f"CBF could not certify a command: {status}.")
            candidate = np.clip(np.asarray(result["x"]).reshape(-1), self.u_lb, self.u_ub)
            h, h_next, residual, x_next = self.barrier.call([candidate, params])
        if not np.isfinite(float(residual)) or float(residual) < -1e-8:
            raise RuntimeError(f"CBF decay constraint violated: residual={float(residual):.3g}.")
        return candidate, {
            "u_rl": command.copy(),
            "intervened": bool(np.linalg.norm(self.w * (candidate - command)) > self.tol
                               or np.any(candidate[self.w == 0] != command[self.w == 0])),
            "success": True, "status": status,
            "h": float(h), "h_next": float(h_next), "residual": float(residual),
            "x_pred": np.asarray(x_next).reshape(1, -1),
        }


class HigherOrderControlBarrierFunction(ISafetyFilter):
    """
    Third-order path and second-order surge-speed barriers with actuator lag.

    h = [e_max +/- cross_track, speed_error_max +/- (surge - V_des)]
    psi_0 = h, psi_{i+1} = dot(psi_i) + gamma * psi_i.
    Enforces psi_3 >= 0 for path and psi_2 >= 0 for speed, minimizing the
    normalized command correction. All preceding psi_i must also be nonnegative.

    The nearest path segment defines a local infinite tangent line, frozen
    during differentiation along with V_des and body-frame disturbances.
    Segment switches/corners, endpoints and between-call motion are not certified.
    Solver failure or an inadmissible state raises RuntimeError (no slack/fallback).
    """
    thrusters = RevoltThrusterParameters()
    vessel = RevoltParameters3DOF()

    def __init__(
        self,
        e_max: float = 1.0,
        speed_error_max: float = 0.2,
        gamma: float = 1.0,
        tol: float = 1e-2,
        solver_opts: Optional[Dict] = None,
    ):
        if any(not np.isfinite(v) or v <= 0 for v in (e_max, speed_error_max, gamma)):
            raise ValueError("e_max, speed_error_max and gamma must be positive and finite.")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be nonnegative and finite.")
        self.e_max, self.speed_error_max = e_max, speed_error_max
        self.gamma, self.tol = gamma, tol
        self.solver_opts = {
            "error_on_fail": False, "print_time": False,
            "ipopt.print_level": 0, "ipopt.sb": "yes",
            "ipopt.max_iter": 100, "ipopt.bound_relax_factor": 0.0,
            "ipopt.constr_viol_tol": 1e-8,
        } | (solver_opts or {})
        self.solver: Optional[cs.Function] = None

    def setup(self, dt: float, dp_mode: bool) -> None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite.")
        self.u_lb = np.concatenate([self.thrusters.alpha_min, self.thrusters.speed_min])
        self.u_ub = np.concatenate([self.thrusters.alpha_max, self.thrusters.speed_max])
        if not dp_mode:
            self.u_lb[[2, 5]] = self.u_ub[[2, 5]] = 0.
        span = self.u_ub - self.u_lb
        self.w = np.divide(1., span, out=np.zeros(6), where=span > 0)
        self.f = ReVolt3Dynamics(dt, dp_mode=dp_mode)._f
        x, u = cs.SX.sym("x", 18), cs.SX.sym("u", 6)  # type: ignore
        command, d = cs.SX.sym("command", 6), cs.SX.sym("d", 3)  # type: ignore
        ref, normal, speed = cs.SX.sym("ref", 2), cs.SX.sym("normal", 2), cs.SX.sym("speed")  # type: ignore
        x_dot = self.f(x, u, np.ones(6), d)
        cross_track = cs.dot(normal, x[:2] - ref)
        speed_error = x[6] - speed
        h = cs.vertcat(self.e_max + cross_track, self.e_max - cross_track,
                       self.speed_error_max + speed_error, self.speed_error_max - speed_error)
        psi1 = cs.jacobian(h, x) @ x_dot + self.gamma * h
        psi2_path = cs.jacobian(psi1[:2], x) @ x_dot + self.gamma * psi1[:2]
        residual = cs.vertcat(
            cs.jacobian(psi2_path, x) @ x_dot + self.gamma * psi2_path,
            cs.jacobian(psi1[2:], x) @ x_dot + self.gamma * psi1[2:],
        )
        params = cs.vertcat(x, command, d, ref, normal, speed)
        self.barrier = cs.Function("hocbf_barrier", [u, params], [h, psi1, psi2_path, residual])
        self.solver = cs.nlpsol("hocbf", "ipopt", {
            "x": u, "p": params, "f": cs.sumsqr(cs.DM(self.w) * (u - command)),
            "g": residual,
        }, self.solver_opts)

    def __call__(
        self, u_rl: np.ndarray, states: np.ndarray, path: PWLPath, V_des: float,
        current: Optional[Current] = None, wind: Optional[Wind] = None,
    ) -> Tuple[np.ndarray, Dict]:
        if self.solver is None:
            raise RuntimeError("Call setup(dt, dp_mode) before using the filter.")
        x, command = np.asarray(states, dtype=float), np.asarray(u_rl, dtype=float)
        if x.shape != (18,) or command.shape != (6,):
            raise ValueError("Expected states of shape (18,) and u_rl of shape (6,).")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(command)) or not np.isfinite(V_des):
            raise ValueError("States, commands and desired speed must be finite.")
        coords = np.asarray(path.as_linestring().coords, dtype=float)[:, :2]
        if not np.all(np.isfinite(coords)):
            raise ValueError("Path coordinates must be finite.")
        segments = np.diff(coords, axis=0)
        lengths_sq = np.sum(segments**2, axis=1)
        valid = lengths_sq > 0
        if not np.any(valid):
            raise ValueError("The path must contain at least one nonzero-length segment.")
        starts, segments, lengths_sq = coords[:-1][valid], segments[valid], lengths_sq[valid]
        fractions = np.clip(np.sum((x[:2] - starts) * segments, axis=1) / lengths_sq, 0., 1.)
        projections = starts + fractions[:, None] * segments
        index = int(np.argmin(np.sum((x[:2] - projections)**2, axis=1)))
        tangent = segments[index] / np.sqrt(lengths_sq[index])
        normal = np.array([-tangent[1], tangent[0]])
        disturbance = vessel_disturbance(x, current, wind, self.vessel)
        if not np.all(np.isfinite(disturbance)):
            raise ValueError("Environmental forces must be finite.")
        params = np.concatenate([x, command, disturbance, projections[index], normal, [V_des]])
        candidate = np.clip(command, self.u_lb, self.u_ub)

        def evaluate(u: np.ndarray):
            return [np.asarray(value).reshape(-1) for value in self.barrier.call([u, params])]

        h, psi1, psi2_path, residual = evaluate(candidate)
        intermediate = np.concatenate([h, psi1, psi2_path])
        if not np.all(np.isfinite(intermediate)) or np.min(intermediate) < -1e-8:
            print("candidate: ", candidate, ", intermediate: ", h, psi1, psi2_path)
            raise RuntimeError("HOCBF state outside the admissible set: h, psi1 and path psi2 must be nonnegative.")
        status = "RL command feasible"
        if not np.all(np.isfinite(residual)):
            raise RuntimeError("HOCBF evaluation produced nonfinite constraints.")
        if np.min(residual) < 0:
            result = self.solver.call({
                "x0": candidate, "p": params, "lbx": self.u_lb, "ubx": self.u_ub,
                "lbg": 0, "ubg": np.inf,
            })
            stats = self.solver.stats()
            status = stats["return_status"]
            if not stats["success"]:
                print("u_rl: ", u_rl)
                raise RuntimeError(f"HOCBF could not certify a command: {status}.")
            candidate = np.clip(np.asarray(result["x"]).reshape(-1), self.u_lb, self.u_ub)
            h, psi1, psi2_path, residual = evaluate(candidate)
        if not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(residual)) or np.min(residual) < -1e-8:
            raise RuntimeError(f"HOCBF constraint violated: residual={residual}.")
        return candidate, {
            "u_rl": command.copy(),
            "intervened": bool(np.linalg.norm(self.w * (candidate - command)) > self.tol
                               or np.any(candidate[self.w == 0] != command[self.w == 0])),
            "success": True, "status": status, "h": h,
            "psi1": psi1, "psi2_path": psi2_path, "residual": residual,
            "reference": projections[index], "normal": normal,
        }