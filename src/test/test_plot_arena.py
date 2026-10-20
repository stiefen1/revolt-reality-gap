import contextlib
import io
import pathlib
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.test import plot_arena


class TestExcludeAgents(unittest.TestCase):
    def setUp(self):
        self.data = {
            "agent_names": np.array(["NMPC-02", "NMPC-04", "SAC"]),
            "agent_ids": np.array([10, 20, 30]),
            "failed": np.zeros((3, 3), dtype=bool),
            "seeds": np.array([42, 43, 44]),
        }
        for i, metric in enumerate((*plot_arena.METRICS, "duration", "psf_intervention")):
            self.data[metric] = np.arange(9).reshape(3, 3) * 0.01 + i + 1
        for condition in plot_arena.CONDITIONS:
            self.data[condition] = np.array([0.1, 0.2, 0.3])

    def test_excludes_names_and_ids_from_all_agent_arrays(self):
        filtered = plot_arena.exclude_agents(self.data, ["NMPC-02", "30"])
        for key, values in self.data.items():
            if key in ("seeds", *plot_arena.CONDITIONS):
                np.testing.assert_array_equal(filtered[key], values)
            else:
                np.testing.assert_array_equal(filtered[key], values[1:2])
        self.assertEqual(len(self.data["agent_names"]), 3)

    def test_empty_exclusion_preserves_results(self):
        filtered = plot_arena.exclude_agents(self.data, [])
        for key, values in self.data.items():
            np.testing.assert_array_equal(filtered[key], values)

    def test_repeated_exclusions_are_harmless(self):
        filtered = plot_arena.exclude_agents(self.data, ["NMPC-02", "10", "NMPC-02"])
        np.testing.assert_array_equal(filtered["agent_ids"], [20, 30])

    def test_unknown_agent_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown agent.*Available agents"):
            plot_arena.exclude_agents(self.data, ["typo"])

    def test_excluding_all_agents_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Cannot exclude all agents"):
            plot_arena.exclude_agents(self.data, ["10", "20", "30"])

    def test_main_saves_all_plots_with_only_selected_agent(self):
        output = io.StringIO()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "results.npz"
                np.savez(path, **self.data)
                with contextlib.redirect_stdout(output):
                    plot_arena.main(str(path), save=True, show=False, exclude=["NMPC-02", "20"])
                self.assertEqual(len(list(path.parent.glob("*.png"))), 5)
                for figure_number in plt.get_fignums():
                    figure = plt.figure(figure_number)
                    labels = [
                        label
                        for ax in figure.axes
                        for label in ax.get_legend_handles_labels()[1]
                    ]
                    self.assertNotIn("NMPC-02", labels)
                    self.assertNotIn("NMPC-04", labels)
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["agent_ids"], [10, 20, 30])
            self.assertNotIn("NMPC-02", output.getvalue())
            self.assertNotIn("NMPC-04", output.getvalue())
            self.assertIn("SAC", output.getvalue())
        finally:
            plt.close("all")


if __name__ == "__main__":
    unittest.main()
