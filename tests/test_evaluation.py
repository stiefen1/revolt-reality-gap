"""Check evaluation output and cleanup without running a vessel simulation."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from src.rl.evaluation import evaluate


class EvaluationTests(unittest.TestCase):
    def test_rewards_for_terminated_and_truncated_episodes(self):
        model = Mock()
        model.predict.return_value = (0, None)
        env = Mock()
        env.reset.return_value = (0, {})
        env.step.side_effect = [
            (1, 1.5, False, False, {}),
            (2, -0.5, True, False, {}),
            (3, 2.0, False, True, {}),
        ]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "rewards.csv"
            evaluate(model, env, path, 2, render=True)
            with path.open(newline="") as f:
                self.assertEqual(list(csv.reader(f)), [
                    ["episode", "seed", "step", "reward"],
                    ["1", "1000001", "1", "1.5"],
                    ["1", "1000001", "2", "-0.5"],
                    ["2", "1000002", "1", "2.0"],
                ])
        self.assertEqual([call.kwargs["seed"] for call in env.reset.call_args_list],
                         [1_000_001, 1_000_002])
        self.assertEqual(env.render.call_count, 3)
        self.assertTrue(all(call.kwargs == {"deterministic": True}
                            for call in model.predict.call_args_list))
        env.close.assert_called_once()

    def test_prediction_failure_closes_environment(self):
        model = Mock()
        model.predict.side_effect = RuntimeError("prediction failed")
        env = Mock()
        env.reset.return_value = (0, {})
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                evaluate(model, env, Path(temp) / "rewards.csv", 1)
        env.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
