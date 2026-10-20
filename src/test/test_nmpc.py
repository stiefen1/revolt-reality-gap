import unittest
from unittest.mock import patch

import numpy as np
from python_vehicle_simulator.lib.weather import Current, Wind
from python_vehicle_simulator.nmpc.tracker import NMPCTracker
from python_vehicle_simulator.vehicles.revolt3 import ReVolt3Dynamics

from src.vessel.nmpc import NMPCTrajectoryTrackerRevolt


class TestNMPCActionRepeat(unittest.TestCase):
    def make_controller(self, **kwargs):
        with patch.object(NMPCTracker, "init_nlp"):
            return NMPCTrajectoryTrackerRevolt(2, 0.6, **kwargs)

    def test_holds_command_and_resolves_with_latest_inputs(self):
        controller = self.make_controller(action_repeat=3)
        first_info = {"cost": 1.0}
        with patch.object(NMPCTracker, "__get__", side_effect=[
            (np.ones(6), first_info),
            (np.full(6, 2.0), {"cost": 2.0}),
            (np.full(6, 3.0), {"cost": 3.0}),
        ]) as solve:
            for step in range(7):
                states = np.full(18, step)
                command, info = controller(states, states, Current(0, 0), Wind(0, 0), [], [])
                np.testing.assert_array_equal(command, np.full(6, step // 3 + 1))
                self.assertEqual(solve.call_count, step // 3 + 1)
                self.assertEqual(info["reused"], step % 3 != 0)
                self.assertEqual(info["cost"], step // 3 + 1)
                if step % 3 == 0:
                    self.assertIs(solve.call_args.args[1], states)
        self.assertNotIn("reused", first_info)

    def test_default_solves_every_call(self):
        controller = self.make_controller()
        with patch.object(NMPCTracker, "__get__", return_value=(np.ones(6), {})) as solve:
            for _ in range(3):
                _, info = controller(np.zeros(18), np.zeros(18), Current(0, 0), Wind(0, 0), [], [])
                self.assertFalse(info["reused"])
            self.assertEqual(solve.call_count, 3)

    def test_reset_solves_immediately_and_clears_warm_start(self):
        controller = self.make_controller(action_repeat=3)
        with patch.object(NMPCTracker, "__get__", return_value=(np.ones(6), {})) as solve:
            controller(np.zeros(18), np.zeros(18), Current(0, 0), Wind(0, 0), [], [])
            controller.prev_sol = {"x": np.zeros((3, 18))}
            controller.reset(np.zeros(6))
            self.assertIsNone(controller.prev_sol)
            _, info = controller(np.zeros(18), np.zeros(18), Current(0, 0), Wind(0, 0), [], [])
            self.assertEqual(solve.call_count, 2)
            self.assertFalse(info["reused"])

    def test_invalid_repeat_is_rejected(self):
        for repeat in (0, -1, 1.5, True, "3", None):
            with self.subTest(repeat=repeat):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    self.make_controller(action_repeat=repeat)

    def test_prediction_dt_is_not_multiplied(self):
        controller = self.make_controller(action_repeat=3)
        states = np.zeros(18)
        states[6] = 0.5
        args = (states, np.zeros(6), np.ones(6), np.zeros(3))
        expected = ReVolt3Dynamics(0.6)._fd(*args)
        np.testing.assert_allclose(np.asarray(controller.dynamics(*args)), np.asarray(expected))

    def test_real_solver_matches_unthrottled_controller(self):
        controller = NMPCTrajectoryTrackerRevolt(2, 0.6, action_repeat=3, dp_mode=False)
        baseline = NMPCTrajectoryTrackerRevolt(2, 0.6, dp_mode=False)
        states = np.zeros(18)
        states_des = states.copy()
        states_des[0], states_des[6] = 1.0, 0.5
        args = (states_des, states, Current(0, 0), Wind(0, 0), [], [])
        command, info = controller(*args)
        expected_command, expected_info = baseline(*args)
        np.testing.assert_allclose(command, expected_command)
        self.assertTrue(np.all(np.isfinite(command)))
        self.assertEqual(info["stats"]["return_status"], expected_info["stats"]["return_status"])
        self.assertEqual(command.shape, (6,))
        self.assertEqual(info["x_pred"].shape, (3, 18))
        self.assertFalse(info["reused"])
        for _ in range(2):
            held_command, held_info = controller(*args)
            np.testing.assert_array_equal(held_command, command)
            self.assertTrue(held_info["reused"])
        command, info = controller(*args)
        expected_command, expected_info = baseline(*args)
        np.testing.assert_allclose(command, expected_command)
        self.assertEqual(info["stats"]["return_status"], expected_info["stats"]["return_status"])
        self.assertFalse(info["reused"])


if __name__ == "__main__":
    unittest.main()
