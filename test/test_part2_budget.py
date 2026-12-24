import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experiments import part2_parameter_budget as budget
from experiments.part2_train import run_experiment
from src.tracker import make_tracker


class BudgetTests(unittest.TestCase):
    def test_tracker(self):
        x = np.arange(7)[None, :]
        sizes = []

        def loss(w, data, labels):
            sizes.append(data.shape[1])
            return w[1]

        options = dict(loss_func=loss, accuracy_func=lambda w, x, y: w[0],
                       sample=2, patience=2, rng=np.random.default_rng(1))
        callback, history = make_tracker(x, x, x, x, **options, min_epochs=3,
                                         full_validation=True, track_best=True)
        w = np.zeros(2)
        for i, pair in enumerate([(0.8, 2), (0.7, 1), (0.7, 1), (0.7, 1),
                                  (0.8, 1), (0.7, 0), (0.7, 0)]):
            w[:] = pair
            self.assertEqual(callback(i, w), i == 6)
        self.assertEqual(sizes, [2, 7] * 7)
        self.assertEqual(history["best_epoch"], 5)
        np.testing.assert_array_equal(history["best_theta"], [0.8, 1])

        callback, history = make_tracker(x, x, x, x, **options)
        self.assertEqual([callback(i, [1, 3-i]) for i in range(3)], [False, False, True])
        self.assertNotIn("best_theta", history)
        callback, _ = make_tracker(x, x, x, x, **(options | dict(min_epochs=200, patience=100)))
        self.assertEqual(next(i+1 for i in range(301) if callback(i, w)), 300)

    def test_evaluation(self):
        x = np.zeros((2, 4))
        y = np.eye(2)[:, [0, 0, 0, 1]]

        def optimizer(W, callback, **kwargs):
            W.fill(0)
            W[-2] = 2
            callback(0, W)
            W[-2] = -2
            callback(1, W)
            return W, [1., 2.]

        with patch("experiments.part2_train.load_dataset", return_value=(x, y, x, y)), \
                patch("experiments.part2_train.stochastic_grad_descent", optimizer):
            for enabled in (True, False):
                r = run_experiment(epochs=2, sample=1, full_validation=True, track_best=enabled)
                self.assertEqual(r["final_val_acc"], 0.25)
                self.assertEqual(r["val_acc"], 0.75 if enabled else 0.25)
                self.assertEqual(r["theta"][-2], 2 if enabled else -2)

    def test_budget_and_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            for dataset, n in (("SwissRollData", 2), ("GMMData", 5)):
                standard = budget.generate_standard_configs(n, n)
                residual = budget.generate_residual_configs(n, n, range(2, 9), [5, 8, 10])
                self.assertEqual(len(standard + residual), 29)
                budget.verify_configs(n, n, standard + residual)
                configs = [standard[2], residual[7]]
                args = dict(epochs=2, output_name="pilot", min_epochs=1, root=root)
                runs = budget.run_budget_experiments(dataset, configs, **args)
                self.assertEqual(len(runs), 4)
                for result in runs:
                    self.assertFalse(result["full_validation"])
                    self.assertEqual(result["sample"], 1000)
                summary, = Path(root).rglob(f"{dataset}/*/summary.csv")
                with summary.open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 4)
                plots = list(Path(root).rglob(f"{dataset}/*/*.png"))
                self.assertEqual(len(plots), 8)
                self.assertTrue(all(p.read_bytes().startswith(b"\x89PNG") for p in plots))
                self.assertEqual(float(rows[0]["lr_decay"]), 1.0)
                original = summary.read_bytes()
                budget.run_budget_experiments(dataset, configs[:1], **args)
                self.assertEqual(summary.read_bytes(), original)
                self.assertTrue((summary.parent.parent / "run_2/summary.csv").exists())

    def test_decay(self):
        x = np.ones((2, 8))
        y = np.eye(2)[:, [0] * 8]
        with patch("experiments.part2_train.load_dataset", return_value=(x, y, x, y)):
            for optimizer in ("sgd", "adam"):
                first = run_experiment(epochs=1, optimizer=optimizer)
                normal = run_experiment(epochs=2, optimizer=optimizer)
                decayed = run_experiment(epochs=2, optimizer=optimizer,
                                         lr_decay=0.5, decay_every=1)
                # Both runs start epoch two at the same point.
                expected = (first["theta"] + normal["theta"]) / 2
                np.testing.assert_allclose(decayed["theta"], expected)
                self.assertFalse(np.allclose(normal["theta"], first["theta"]))


if __name__ == "__main__":
    unittest.main()
