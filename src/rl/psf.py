from python_vehicle_simulator.lib.path import PWLPath
from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3Dynamics, RevoltParameters3DOF, RevoltThrusterParameters

from typing import Dict, Optional, Tuple
import numpy as np, casadi as cs, shapely, shapely.ops

from src.rl.safety import ISafetyFilter

class PredictiveSafetyFilter(ISafetyFilter):
    """
    Predictive safety filter keeping the distance to the path below e_max:

        min   ||u_0 - u_rl||^2 + w_du * sum_k ||u_k - u_{k-1}||^2 + rho * sum_k s_k^2
        s.t.  x_0 = x,  x_{k+1} = f(x_k, u_k, d),  u_lb <= u_k <= u_ub
              |n_k^T (p_k - r_k)| <= e_max - k * tightening + s_k,  s_k >= 0     k = 1..N
               o_k^T (p_k - r_k)  <= e_max - k * tightening + s_k

    (r_k, n_k) is a point and normal of the path, obtained by projecting the predicted position p_k of the
    initial guess onto the path, i.e. the corridor is a set of half-planes (linear in p_k). o_k is the outward
    tangent if r_k is an end point of the path (0 otherwise), which bounds the distance before the start/after the end.
    The projection is local (around the progress along the path at the previous call), so paths that loop back are handled.
    The slack penalty is quadratic: small violations that cannot be avoided (e.g. due to state estimation noise
    or actuator lag) yield small corrections instead of full-authority (bang-bang) commands.
    Inputs are normalized by their range in the cost. If the solver fails, the previous safe sequence is applied.
    Assumes each episode starts at the beginning of the path.
    """
    NX, NU, ND = 18, 6, 3
    thrusters = RevoltThrusterParameters()
    vessel = RevoltParameters3DOF()

    def __init__(
            self,
            horizon: int = 10,
            e_max: float = 2.0,
            tightening: float = 0.05,
            slack_weight: float = 1e3,
            smoothness_weight: float = 1e-2,
            tol: float = 1e-2,  # intervention threshold on ||u_safe - u_rl|| (normalized by input range)
            solver_opts: Optional[Dict] = None,
    ):
        self.N = int(horizon)
        self.e_max = e_max
        self.tightening = tightening
        self.slack_weight = slack_weight
        self.smoothness_weight = smoothness_weight
        self.tol = tol
        self.slack_tol = 1e-2  # [m] constraint violation considered as satisfied (engagement criterion)
        # The dynamics saturate u with fmin/fmax (zero gradient beyond the bounds), so IPOPT must not relax the bounds
        self.solver_opts = {"error_on_fail": False, "expand": True, "print_time": False,
                            "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.max_iter": 100,
                            "ipopt.bound_relax_factor": 0.0} | (solver_opts or {})
        self.solver = None
        self.prev: Optional[Dict[str, np.ndarray]] = None
        self.s: Optional[float] = None  # progress along the path at the previous call
        self.engaged = False            # becomes True once a constraint-satisfying plan exists

    def setup(self, dt: float, dp_mode: bool) -> None:
        self.dt, self.dp_mode = dt, dp_mode
        N, nx, nu = self.N, self.NX, self.NU

        u_lb = np.concatenate([self.thrusters.alpha_min, self.thrusters.speed_min])
        u_ub = np.concatenate([self.thrusters.alpha_max, self.thrusters.speed_max])
        if not dp_mode: # bow thruster disabled
            u_lb[[2, 5]] = u_ub[[2, 5]] = 0.0
        self.u_lb, self.u_ub = u_lb, u_ub
        rng = u_ub - u_lb
        self.w = np.divide(1.0, rng, out=np.zeros(nu), where=rng > 0)

        self.f = ReVolt3Dynamics(dt, dp_mode=dp_mode)._fd
        self.theta = np.ones(6) # nominal (no fault)

        X = cs.SX.sym("X", nx, N + 1)       # type: ignore
        U = cs.SX.sym("U", nu, N)           # type: ignore
        S = cs.SX.sym("S", N)               # type: ignore
        x0, u_rl, d = cs.SX.sym("x0", nx), cs.SX.sym("u_rl", nu), cs.SX.sym("d", self.ND)   # type: ignore
        ref, nrm, out = cs.SX.sym("ref", 2, N), cs.SX.sym("nrm", 2, N), cs.SX.sym("out", 2, N)  # type: ignore
        W = cs.DM(self.w)

        g, ubg = [X[:, 0] - x0], [np.zeros(nx)]
        for k in range(N):
            g.append(X[:, k + 1] - self.f(X[:, k], U[:, k], self.theta, d))
            ubg.append(np.zeros(nx))
        n_eq = nx * (N + 1)
        for k in range(N):
            dp = X[0:2, k + 1] - ref[:, k]
            e = cs.dot(nrm[:, k], dp)
            g += [e - S[k], -e - S[k], cs.dot(out[:, k], dp) - S[k]]
            ubg.append(np.full(3, self.e_max - (k + 1) * self.tightening))

        cost = cs.sumsqr(W * (U[:, 0] - u_rl)) + self.slack_weight * cs.sumsqr(S)
        for k in range(1, N):
            cost += self.smoothness_weight * cs.sumsqr(W * (U[:, k] - U[:, k - 1]))

        self.ubg = np.concatenate(ubg)
        self.lbg = np.concatenate([np.zeros(n_eq), np.full(len(self.ubg) - n_eq, -np.inf)])
        self.lbx = np.concatenate([np.full(nx * (N + 1), -np.inf), np.tile(u_lb, N), np.zeros(N)])
        self.ubx = np.concatenate([np.full(nx * (N + 1), np.inf), np.tile(u_ub, N), np.full(N, np.inf)])

        nlp = {
            "x": cs.vertcat(cs.vec(X), cs.vec(U), S),
            "p": cs.vertcat(x0, u_rl, cs.vec(ref), cs.vec(nrm), cs.vec(out), d),
            "f": cost,
            "g": cs.vertcat(*g),
        }
        self.solver = cs.nlpsol("psf", "ipopt", nlp, self.solver_opts)

    def reset(self) -> None:
        self.prev, self.s, self.engaged = None, None, False

    def __call__(self, u_rl, states, path, V_des, current=None, wind=None) -> Tuple[np.ndarray, Dict]:
        assert self.solver is not None, "Call setup(dt, dp_mode) before using the filter."
        N, nx, nu = self.N, self.NX, self.NU
        x0 = np.asarray(states, dtype=float).reshape(-1)
        u_rl = np.clip(np.asarray(u_rl, dtype=float).reshape(-1), self.u_lb, self.u_ub)
        d = self.disturbance(x0, current, wind)

        # Initial guess: shifted previous safe solution, or rollout of the RL command
        if self.prev is not None:
            X0 = np.vstack([x0, self.prev["x"][2:], self.prev["x"][-1:]])
            U0 = np.vstack([self.prev["u"][1:], self.prev["u"][-1:]])
        else:
            X0, U0 = [x0], np.tile(u_rl, (N, 1))
            for k in range(N):
                X0.append(np.array(self.f(X0[-1], U0[k], self.theta, d)).reshape(-1))
            X0 = np.array(X0)

        self.s, ref, nrm, out = self.corridor(path, X0[:, 0:2], self.s, self.e_max)
        res = self.solver(
            x0=np.concatenate([X0.reshape(-1), U0.reshape(-1), np.zeros(N)]),
            p=np.concatenate([x0, u_rl, ref.reshape(-1), nrm.reshape(-1), out.reshape(-1), d]),
            lbx=self.lbx, ubx=self.ubx, lbg=self.lbg, ubg=self.ubg,
        )
        success = bool(self.solver.stats()["success"])

        if success:
            sol = np.array(res["x"]).reshape(-1)
            x_opt = sol[:nx * (N + 1)].reshape(N + 1, nx)
            u_opt = sol[nx * (N + 1):nx * (N + 1) + nu * N].reshape(N, nu)
            slack = float(np.max(sol[-N:]))
            self.prev = {"x": x_opt, "u": u_opt}
        elif self.prev is not None: # fallback: next input of the last safe sequence
            self.prev = {"x": np.vstack([self.prev["x"][1:], self.prev["x"][-1:]]),
                         "u": np.vstack([self.prev["u"][1:], self.prev["u"][-1:]])}
            slack = np.nan
        else: # nothing safe to fall back on
            slack = np.nan

        # The filter only certifies commands from states where the constraints can be satisfied (as assumed by
        # predictive safety filters). Until then (e.g. initial transient), the RL policy recovers on its own.
        self.engaged = self.engaged or (success and slack <= self.slack_tol)
        if not self.engaged:
            self.prev = None

        u_safe = self.prev["u"][0].copy() if self.prev is not None else u_rl
        return u_safe, {
            "u_rl": u_rl,
            "intervened": bool(np.linalg.norm(self.w * (u_safe - u_rl)) > self.tol),
            "success": success,
            "engaged": self.engaged,
            "slack": slack,
            "x_pred": self.prev["x"] if self.prev is not None else None,
        }

    @staticmethod
    def corridor(path: PWLPath, positions: np.ndarray, s_prev: Optional[float], margin: float,
                 ds: float = 1e-2) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """
        positions: (N+1, 2) current and predicted positions (north, east).
        Each position is projected onto the part of the path reachable from the previous projection
        (window of +/- (travelled distance + margin)), starting from s_prev (0 if None).
        Returns the progress of the current position and, for each predicted position, the closest path point r_k,
        the left normal n_k and the outward tangent o_k (0 if r_k is not an end point) as (N, 2) arrays.
        """
        line = path.as_linestring()
        L = line.length
        s, p_prev = 0.0, np.array(line.coords[0])
        if s_prev is not None:
            s, p_prev = s_prev, positions[0]
        progress, ref, nrm, out = [], [], [], []
        for p in positions:
            w = margin + float(np.linalg.norm(p - p_prev))
            a, b = max(0.0, s - w), min(L, s + w)
            s_raw = a + shapely.ops.substring(line, a, b).project(shapely.Point(*p))
            s = min(s_raw, L - ds)
            pa, pb = line.interpolate(s), line.interpolate(s + ds)
            t = np.array([pb.x - pa.x, pb.y - pa.y])
            t /= np.linalg.norm(t)
            progress.append(s)
            ref.append([pa.x, pa.y])
            nrm.append([-t[1], t[0]])
            out.append(-t if s_raw <= 1e-9 else t if s_raw >= L - 1e-9 else np.zeros(2))
            p_prev = p
        return progress[0], np.array(ref[1:]), np.array(nrm[1:]), np.array(out[1:])

    def disturbance(self, x: np.ndarray, current: Optional[Current], wind: Optional[Wind]) -> np.ndarray:
        """Generalized wind + current forces in body frame (same model as NMPCBase)."""
        tau = np.zeros(self.ND)
        psi, vp = x[5], self.vessel
        if wind is not None:
            u_rw, v_rw = wind.u(psi) - x[6], wind.v(psi) - x[7]
            gamma_w = wind.gamma_w(psi)
            q = 0.5 * wind.get_air_density() * (u_rw**2 + v_rw**2)
            tau += q * np.array([
                -vp.cx * np.cos(gamma_w) * vp.proj_area_f,
                vp.cy * np.sin(gamma_w) * vp.proj_area_l,
                vp.cn * np.sin(2 * gamma_w) * vp.proj_area_l * vp.loa,
            ])
        if current is not None:
            nu = np.take(x, [6, 7, 11])
            nu_r = nu - np.array([current.u(psi), current.v(psi), 0.0])
            tau += vp.CA(nu) @ nu - vp.CA(nu_r) @ nu_r + vp.D @ (nu - nu_r)
        return np.asarray(tau, dtype=float).reshape(-1)
