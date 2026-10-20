import unittest

import casadi as cs
import numpy as np
import shapely
from python_vehicle_simulator.lib.path import PWLPath
from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3Dynamics

from src.rl.cbf import DiscreteControlBarrierFunction, HigherOrderControlBarrierFunction
from src.rl.psf import PredictiveSafetyFilter
from src.rl.safety import ISafetyFilter, vessel_disturbance


class TestControlBarrierFunction(unittest.TestCase):
    def setUp(self):
        self.path = PWLPath([(0, 0), (100, 0)])
        self.x = np.zeros(18)
        self.x[0], self.x[6] = 5.0, 0.5
        self.x[15:17] = 50.0
        self.filter = DiscreteControlBarrierFunction(V_max=0.001)
        self.filter.setup(1.0, False)

    def test_feasible_command_is_unchanged(self):
        command = np.array([0., 0., 0., 96., 96., 0.])
        safe, info = self.filter(command, self.x, self.path, 0.5)
        np.testing.assert_array_equal(safe, command)
        self.assertFalse(info["intervened"])
        self.assertGreaterEqual(info["residual"], 0)
        self.assertIsInstance(self.filter, ISafetyFilter)

    def test_corrects_command_and_satisfies_decay_bound(self):
        command = np.array([0., 0., 0., 30., 30., 0.])
        safe, info = self.filter(command, self.x, self.path, 0.5)
        self.assertTrue(info["intervened"])
        self.assertTrue(info["success"])
        self.assertGreater(np.linalg.norm(safe - command), 1)
        self.assertTrue(np.all(safe >= self.filter.u_lb))
        self.assertTrue(np.all(safe <= self.filter.u_ub))
        self.assertEqual(safe[2], 0)
        self.assertEqual(safe[5], 0)
        predicted = np.asarray(self.filter.f(self.x, safe, np.ones(6), np.zeros(3))).reshape(-1)
        distance = self.path.as_linestring().distance(shapely.Point(*predicted[:2]))
        h_next = 0.001 - distance**2 - (predicted[6] - 0.5)**2
        self.assertGreaterEqual(h_next - np.exp(-1) * info["h"], -1e-8)
        self.assertAlmostEqual(h_next, info["h_next"])

    def test_barrier_uses_full_polyline_and_both_weights(self):
        path = PWLPath([(0, 0), (10, 0), (10, 10)])
        self.filter = DiscreteControlBarrierFunction(V_max=100., Q=(2., 3.))
        self.filter.setup(1.0, True)
        command = np.array([0., 0., 0., 50., 50., 0.])
        for position in ((5., 0.2), (10.2, 5.), (10., 11.)):
            self.x[:2] = position
            self.x[6] = 0.6
            _, info = self.filter(command, self.x, path, 0.5)
            for state, key in ((self.x, "h"), (info["x_pred"][0], "h_next")):
                distance = path.as_linestring().distance(shapely.Point(*state[:2]))
                expected = 100. - 2. * distance**2 - 3. * (state[6] - 0.5)**2
                self.assertAlmostEqual(info[key], expected)

    def test_disabled_bow_is_removed_and_reported(self):
        command = np.array([0., 0., 1., 96., 96., 20.])
        safe, info = self.filter(command, self.x, self.path, 0.5)
        np.testing.assert_array_equal(safe[[2, 5]], 0.)
        self.assertTrue(info["intervened"])
        np.testing.assert_array_equal(info["u_rl"], command)

    def test_infeasible_constraint_raises(self):
        self.x[1] = 10.
        with self.assertRaisesRegex(RuntimeError, "could not certify"):
            self.filter(np.zeros(6), self.x, self.path, 0.5)

    def test_reset_and_changed_path_rebuild_geometry(self):
        command = np.array([0., 0., 0., 96., 96., 0.])
        self.filter(command, self.x, self.path, 0.5)
        self.filter.reset()
        self.assertIsNone(self.filter.solver)
        _, info = self.filter(command, self.x, self.path, 0.5)
        self.assertAlmostEqual(info["h"], 0.001)
        other_path = PWLPath([(0, 0.01), (100, 0.01)])
        _, info = self.filter(command, self.x, other_path, 0.5)
        self.assertAlmostEqual(info["h"], 0.001 - 0.01**2)

    def test_invalid_inputs_and_missing_setup_raise(self):
        with self.assertRaises(ValueError):
            DiscreteControlBarrierFunction(Q=(1., 0.))
        with self.assertRaises(ValueError):
            self.filter.setup(0., False)
        with self.assertRaises(RuntimeError):
            DiscreteControlBarrierFunction()(np.zeros(6), self.x, self.path, 0.5)
        with self.assertRaises(ValueError):
            self.filter(np.zeros(6), self.x, self.path, np.nan)

    def test_first_derivative_cannot_correct_commands(self):
        dynamics = ReVolt3Dynamics(1.0, dp_mode=False)
        x, u = cs.MX.sym("x", 18), cs.MX.sym("u", 6)  # type: ignore
        h = 1 - x[1]**2 - (x[6] - 0.5)**2
        h_dot = cs.jacobian(h, x) @ dynamics._f(x, u, np.ones(6), np.zeros(3))
        derivative = cs.Function("command_derivative", [x, u], [cs.jacobian(h_dot, u)])
        np.testing.assert_array_equal(np.asarray(derivative(self.x, np.zeros(6))), 0.)

    def test_shared_disturbance_matches_psf(self):
        current, wind = Current(beta=0.3, v=0.1), Wind(beta=-0.2, v=1.)
        psf = PredictiveSafetyFilter()
        np.testing.assert_allclose(
            psf.disturbance(self.x, current, wind),
            vessel_disturbance(self.x, current, wind, self.filter.vessel),
        )
        safe, info = self.filter(
            np.array([0., 0., 0., 96., 96., 0.]), self.x, self.path, 0.5, current, wind,
        )
        self.assertTrue(np.all(np.isfinite(safe)))
        self.assertGreaterEqual(info["residual"], -1e-8)


class TestHigherOrderControlBarrierFunction(unittest.TestCase):
    def setUp(self):
        self.path = PWLPath([(0, 0), (100, 0)])
        self.x = np.zeros(18)
        self.x[0], self.x[6] = 5., 0.5
        self.x[15:17] = 50.
        self.command = np.array([0., 0., 0., 50., 50., 0.])
        self.filter = HigherOrderControlBarrierFunction()
        self.filter.setup(0.2, False)

    def test_feasible_command_and_reset(self):
        self.assertIsInstance(self.filter, ISafetyFilter)
        for _ in range(2):
            safe, info = self.filter(self.command, self.x, self.path, 0.5)
            np.testing.assert_array_equal(safe, self.command)
            self.assertFalse(info["intervened"])
            self.assertTrue(np.all(info["residual"] >= 0))
            self.filter.reset()

    def test_path_and_speed_corrections(self):
        for mode in ("path", "speed"):
            with self.subTest(mode=mode):
                if mode == "path":
                    self.x[1] = 0.99
                    command = np.array([1., 1., 0., 50., 50., 0.])
                else:
                    self.x[1] = 0.
                    command = np.zeros(6)
                    self.filter = HigherOrderControlBarrierFunction(speed_error_max=0.1)
                    self.filter.setup(0.2, False)
                safe, info = self.filter(command, self.x, self.path, 0.5)
                self.assertTrue(info["intervened"])
                self.assertTrue(info["success"])
                self.assertTrue(np.all(safe >= self.filter.u_lb))
                self.assertTrue(np.all(safe <= self.filter.u_ub))
                for key in ("h", "psi1", "psi2_path", "residual"):
                    self.assertTrue(np.all(info[key] >= -1e-8), key)
                params = np.concatenate([
                    self.x, command, np.zeros(3), info["reference"], info["normal"], [0.5],
                ])
                original = np.asarray(self.filter.barrier.call([command, params])[-1]).reshape(-1)
                self.assertLess(np.min(original), 0)

    def test_lie_derivatives_against_finite_differences(self):
        self.x[1], self.x[5], self.x[7], self.x[11] = 0.1, 0.1, 0.02, 0.015
        self.x[12:14] = [0.1, -0.15]
        self.filter = HigherOrderControlBarrierFunction(gamma=0.7)
        self.filter.setup(0.2, False)
        command = np.array([0.2, -0.1, 0., 60., 55., 0.])
        d = np.array([0.1, 0.2, 0.01])

        def evaluate(x, u):
            params = np.concatenate([x, command, d, [5., 0., 0., 1., 0.5]])
            return [np.asarray(v).reshape(-1) for v in self.filter.barrier.call([u, params])]

        values = evaluate(self.x, command)
        x_dot = np.asarray(self.filter.f(self.x, command, np.ones(6), d)).reshape(-1)
        eps = 1e-5
        plus, minus = evaluate(self.x + eps*x_dot, command), evaluate(self.x - eps*x_dot, command)
        derivatives = [(a - b) / (2*eps) for a, b in zip(plus, minus)]
        np.testing.assert_allclose(values[1], derivatives[0] + 0.7*values[0], atol=1e-8)
        np.testing.assert_allclose(values[2], derivatives[1][:2] + 0.7*values[1][:2], atol=1e-8)
        np.testing.assert_allclose(values[3][:2], derivatives[2] + 0.7*values[2], atol=1e-8)
        np.testing.assert_allclose(values[3][2:], derivatives[1][2:] + 0.7*values[1][2:], atol=1e-8)
        other = evaluate(self.x, np.zeros(6))
        for i in range(3):
            np.testing.assert_allclose(values[i], other[i])
        self.assertGreater(np.linalg.norm(values[3] - other[3]), 1e-4)

    def test_outward_velocity_rejected_inside_position_limits(self):
        self.x[1], self.x[7] = 0.99, 0.1
        with self.assertRaisesRegex(RuntimeError, "outside the admissible set"):
            self.filter(self.command, self.x, self.path, 0.5)

    def test_acceleration_rejected_even_when_h_and_psi1_are_positive(self):
        self.x[1] = 0.999
        self.x[12:14] = 0.5
        with self.assertRaisesRegex(RuntimeError, "outside the admissible set"):
            self.filter(self.command, self.x, self.path, 0.5)

    def test_solver_failure_has_no_fallback(self):
        self.filter = HigherOrderControlBarrierFunction(
            speed_error_max=0.1, solver_opts={"ipopt.max_iter": 0},
        )
        self.filter.setup(0.2, False)
        with self.assertRaisesRegex(RuntimeError, "could not certify"):
            self.filter(np.zeros(6), self.x, self.path, 0.5)

    def test_speed_envelope_during_held_command_rollout(self):
        self.filter = HigherOrderControlBarrierFunction(speed_error_max=0.1)
        self.filter.setup(0.2, False)
        dynamics = ReVolt3Dynamics(0.02, dp_mode=False)._fd
        for _ in range(50):
            safe, info = self.filter(np.zeros(6), self.x, self.path, 0.5)
            self.assertTrue(info["intervened"])
            for _ in range(10):
                self.x = np.asarray(dynamics(self.x, safe, np.ones(6), np.zeros(3))).reshape(-1)
                self.assertLessEqual(abs(self.x[6] - 0.5), 0.1)
                self.assertLessEqual(abs(self.x[1]), 1.)

    def test_local_normal_and_dp_bounds(self):
        self.filter.setup(0.2, True)
        path = PWLPath([(0, 0), (0, 0), (0, 10)])
        self.x[0], self.x[1], self.x[5] = 0.1, 5., np.pi/2
        _, info = self.filter(self.command, self.x, path, 0.5)
        np.testing.assert_allclose(info["reference"], [0., 5.])
        np.testing.assert_allclose(info["normal"], [-1., 0.])
        np.testing.assert_allclose(info["h"][:2], [0.9, 1.1])
        self.assertGreater(self.filter.u_ub[5], 0)

    def test_invalid_inputs_and_missing_setup(self):
        with self.assertRaises(ValueError):
            HigherOrderControlBarrierFunction(gamma=0.)
        with self.assertRaises(ValueError):
            self.filter.setup(-1., False)
        with self.assertRaises(ValueError):
            self.filter(self.command, self.x, self.path, np.nan)
        with self.assertRaises(RuntimeError):
            HigherOrderControlBarrierFunction()(self.command, self.x, self.path, 0.5)


if __name__ == "__main__":
    unittest.main()
