from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import CmapssRegressor, SEQ_LEN, USEFUL_SENSORS
from fed_norm import compute_local_stats
from service_bay_fl import (ServiceBayCoordinator, VehicleEdgeCheckpoint,
                            personalize_at_service_bay, staleness_weight)


class ServiceBayPrimitiveTests(unittest.TestCase):
    def test_checkpoint_round_trip_has_only_local_sufficient_stats(self):
        model = CmapssRegressor().state_dict()
        stats = compute_local_stats(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
        checkpoint = VehicleEdgeCheckpoint("car-17", 5, model,
                                           {k: torch.zeros_like(v) for k, v in model.items()}, stats, 400)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vehicle.pt"
            checkpoint.save(path)
            loaded = VehicleEdgeCheckpoint.load(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(loaded.vehicle_id, "car-17")
        self.assertEqual(loaded.last_synced_round, 5)
        self.assertEqual(loaded.local_training_budget, 400)
        self.assertEqual(payload["raw_sensor_arrays"], 0)
        self.assertNotIn("sensor_rows", payload)
        self.assertTrue(torch.equal(loaded.model_weights["fc2.weight"], model["fc2.weight"]))
        np.testing.assert_array_equal(loaded.local_stats.mean, stats.mean)
        self.assertIsNone(loaded.personal_weights)
        payload.pop("personal_weights")
        self.assertIsNone(VehicleEdgeCheckpoint.from_state_dict(payload).personal_weights)
        checkpoint.personal_weights = {k: v.clone() + 1 for k, v in model.items()}
        restored = VehicleEdgeCheckpoint.from_state_dict(checkpoint.state_dict())
        self.assertTrue(torch.equal(restored.personal_weights["fc2.weight"], checkpoint.personal_weights["fc2.weight"]))
        self.assertTrue(torch.equal(restored.model_weights["fc2.weight"], model["fc2.weight"]))

    def test_staleness_weight_monotonicity(self):
        weights = [staleness_weight(100, tau) for tau in (0, 1, 3)]
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])

    def test_fedavgm_and_scaffold_updates(self):
        start = {"w": torch.tensor([1.0])}
        cp = VehicleEdgeCheckpoint("v", 0, {"w": torch.tensor([-5.0])}, {"w": torch.zeros(1)})
        coordinator = ServiceBayCoordinator(start, beta=0.9)
        coordinator.round = 3
        coordinator.aggregate([(cp, {"w": torch.tensor([3.0])}, 1)])
        self.assertAlmostEqual(coordinator.global_weights["w"].item(), 1.2, places=6)
        coordinator.aggregate([(cp, {"w": torch.tensor([3.2])}, 1)])
        self.assertAlmostEqual(coordinator.global_weights["w"].item(), 1.58, places=6)
        stale = ServiceBayCoordinator(start, beta=0.9, async_stale_base=True)
        stale.aggregate([(cp, {"w": torch.tensor([-3.0])}, 1)])
        self.assertAlmostEqual(stale.global_weights["w"].item(), 1.2, places=6)
        scaled = ServiceBayCoordinator(start, beta=0.9, server_lr=0.5)
        scaled.aggregate([(cp, {"w": torch.tensor([3.0])}, 1)])
        self.assertAlmostEqual(scaled.global_weights["w"].item(), 1.1, places=6)
        coordinator.update_scaffold(cp, {"w": torch.tensor([2.0])})
        other = VehicleEdgeCheckpoint("other", 0, start, {"w": torch.zeros(1)})
        coordinator.refresh_global_control([cp, other])
        self.assertAlmostEqual(coordinator.global_c["w"].item(), 1.0)

    def test_scaffold_control_is_mean_gradient_at_sync_point(self):
        from experiments.service_bay_benchmark import _scaffold_gradient
        torch.set_num_threads(1)
        state = CmapssRegressor().state_dict()
        rng = np.random.RandomState(3)
        x = rng.uniform(0, 1, (5, SEQ_LEN, len(USEFUL_SENSORS))).astype(np.float32)
        y = np.arange(5, dtype=np.float32)
        batched = _scaffold_gradient(state, x, y, batch_size=2)
        full = _scaffold_gradient(state, x, y, batch_size=5)
        for name in full:
            self.assertTrue(torch.allclose(batched[name], full[name], atol=1e-5, rtol=1e-4), name)
            self.assertTrue(torch.isfinite(batched[name]).all(), name)

    def test_scaffold_multiround_reduces_loss(self):
        from experiments.service_bay_benchmark import _metric, _predict, _run_federated, _train
        torch.set_num_threads(1)
        torch.manual_seed(7)
        initial = CmapssRegressor().state_dict()
        rng = np.random.RandomState(7)
        clients = []
        for i in range(3):
            x = rng.uniform(0, 1, (24, SEQ_LEN, len(USEFUL_SENSORS))).astype(np.float32)
            y = np.full(24, 28 + 2 * i, dtype=np.float32)
            clients.append({"id": i, "train_x": x, "train_y": y, "val_x": x,
                            "val_y": y, "n": len(y)})
        test_x = np.concatenate([c["val_x"] for c in clients])
        test_y = np.concatenate([c["val_y"] for c in clients])
        schedule = [[cycle % len(clients)] for cycle in range(20)]
        local_preds = []
        for c in clients:
            visits = schedule.count([c["id"]])
            local = _train(initial, c["train_x"], c["train_y"], seed=7 + c["id"],
                           epochs=3 * visits, lr=1e-3, batch_size=24, cosine=True)
            local_preds.append(_predict(local, test_x))
        local_rmse = _metric(test_y, np.mean(local_preds, axis=0))["rmse"]
        result = _run_federated(clients, test_x, test_y, seed=7, cycles=20, participation=1 / 3,
                                method="scaffold_service_bay", initial=initial,
                                local_epochs=3, batch_size=24, personalization_epochs=1,
                                schedule=schedule)
        self.assertLess(result["global"]["rmse"], local_rmse)
        self.assertLess(result["global"]["rmse"], result["round_history"][0]["rmse"] * 0.75)

    def test_personalization_changes_private_head_only(self):
        state = CmapssRegressor().state_dict()
        original = {k: v.clone() for k, v in state.items()}
        x = np.random.RandomState(1).normal(size=(6, SEQ_LEN, len(USEFUL_SENSORS))).astype(np.float32)
        y = np.linspace(10, 100, 6, dtype=np.float32)
        reference = CmapssRegressor(); reference.load_state_dict(state); reference.eval()
        with torch.no_grad():
            before_loss = torch.nn.functional.mse_loss(reference(torch.as_tensor(x)), torch.as_tensor(y)).item()
        checkpoint = VehicleEdgeCheckpoint("v", 1, {k: v.clone() for k, v in state.items()},
                                           {k: torch.zeros_like(v) for k, v in state.items()})
        checkpoint.personal_weights = personalize_at_service_bay(checkpoint.model_weights, x, y, seed=2, epochs=2,
                                                  learning_rate=0.01, batch_size=6)
        personalized = checkpoint.personal_weights
        reference.load_state_dict(personalized)
        with torch.no_grad():
            after_loss = torch.nn.functional.mse_loss(reference(torch.as_tensor(x)), torch.as_tensor(y)).item()
        self.assertFalse(torch.equal(personalized["fc2.weight"], original["fc2.weight"]))
        self.assertLess(after_loss, before_loss)
        for key in original:
            self.assertTrue(torch.equal(state[key], original[key]), key)
            self.assertTrue(torch.equal(checkpoint.model_weights[key], original[key]), key)
            if key.startswith("conv"):
                self.assertTrue(torch.equal(personalized[key], original[key]), key)

    def test_training_flattens_column_targets_to_match_model_output(self):
        from experiments.service_bay_benchmark import _train
        state = CmapssRegressor().state_dict()
        x = np.random.RandomState(3).normal(
            size=(4, SEQ_LEN, len(USEFUL_SENSORS))).astype(np.float32)
        y = np.asarray([[10.0], [20.0], [30.0], [40.0]], dtype=np.float32)
        updated = _train(state, x, y, seed=3, epochs=1, lr=1e-3, batch_size=4)
        self.assertTrue(all(torch.isfinite(value).all() for value in updated.values()))

    def test_visit_keeps_private_weights_out_of_aggregation_and_sync(self):
        from experiments.service_bay_benchmark import _metric, _predict, _run_federated
        torch.manual_seed(7)
        initial = CmapssRegressor().state_dict()
        x = np.random.RandomState(7).uniform(
            0, 1, (8, SEQ_LEN, len(USEFUL_SENSORS))).astype(np.float32)
        y = np.linspace(20, 40, len(x), dtype=np.float32)
        clients = [{"id": i, "train_x": x, "train_y": y, "val_x": x, "val_y": y,
                    "n": len(y)} for i in range(2)]
        args = dict(seed=7, cycles=2, participation=0.5, initial=initial, local_epochs=3,
                    batch_size=8, personalization_epochs=2, schedule=[[0], [0]])
        baseline = _run_federated(clients, x, y, method="fedavgm_staleness", **args)
        saved = {}

        def capture(*args, **kwargs):
            checkpoint = VehicleEdgeCheckpoint(*args, **kwargs)
            saved[checkpoint.vehicle_id] = checkpoint
            return checkpoint

        with patch("experiments.service_bay_benchmark.VehicleEdgeCheckpoint", side_effect=capture):
            personalized = _run_federated(clients, x, y, method="fedavgm_personalized", **args)
        self.assertEqual(personalized["round_history"], baseline["round_history"])
        visited, unvisited = saved[0], saved[1]
        self.assertFalse(torch.equal(visited.model_weights["fc2.weight"], visited.personal_weights["fc2.weight"]))
        self.assertEqual(_metric(y, _predict(visited.model_weights, x))["rmse"], baseline["global"]["rmse"])
        self.assertIsNone(unvisited.personal_weights)
        scores = personalized["personalized_customer_validation"]["per_customer"]
        self.assertEqual(scores[0], _metric(y, _predict(visited.personal_weights, x)))
        self.assertEqual(scores[1], _metric(y, _predict(unvisited.model_weights, x)))


class ServiceBayScheduleTests(unittest.TestCase):
    def test_training_and_validation_vehicles_are_disjoint_and_eligible(self):
        from experiments.service_bay_benchmark import _split_client_units
        splits = _split_client_units({0: [1, 2, 3], 1: [4, 5, 6]}, {1, 2, 4, 5, 6}, seed=7)
        for (train, validation), expected in zip(splits.values(), ({1, 2}, {4, 5, 6})):
            self.assertTrue(train and validation)
            self.assertFalse(set(train) & set(validation))
            self.assertEqual(set(train) | set(validation), expected)
        with self.assertRaisesRegex(ValueError, "at least two vehicles"):
            _split_client_units({0: [1, 2]}, {1}, seed=7)

    def test_vehicle_disjointness_and_partial_visits(self):
        from experiments.vehicle_swarm_benchmark import (VehicleProfile, assert_disjoint_partitions,
                                                         partition_vehicles)
        profiles = {i: VehicleProfile(100 + i, i % 3, i % 2) for i in range(1, 31)}
        partition = partition_vehicles(list(profiles), 5, "iid_swarm", profiles=profiles, seed=9)
        assert_disjoint_partitions(partition, profiles)
        from experiments.service_bay_benchmark import (_schedule_staleness,
                                                       _training_window_budgets,
                                                       _visit_schedule)
        schedule = _visit_schedule(10, 0.3, 7, 20)
        self.assertTrue(all(len(visit) == 3 for visit in schedule))
        self.assertTrue(all(len(visit) < 10 for visit in schedule))
        trace = _schedule_staleness(schedule)
        self.assertTrue(all(row["tau"] == row["cycle"] - row["last_synced_round"] for row in trace))
        self.assertGreater(max(row["tau"] for row in trace), 1)
        counts, budgets = _training_window_budgets(
            [{"id": 0, "n": 10}, {"id": 1, "n": 20}], [[0, 1], [0]], 3)
        self.assertEqual(counts, {0: 2, 1: 1})
        self.assertEqual(budgets, {0: 60, 1: 60})

    @unittest.skipUnless(os.environ.get("CMAPSS_ZIP"), "CMAPSS_ZIP is not configured")
    def test_fd002_one_seed_smoke_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "smoke.json"
            command = [sys.executable, str(ROOT / "experiments/service_bay_benchmark.py"),
                       "--output", str(output), "--seeds", "7", "--cycles", "1",
                       "--local-epochs", "1", "--personalization-epochs", "1",
                       "--configs", "FD002-K10", "--schemes", "iid_swarm", "--batch-size", "256"]
            completed = subprocess.run(command, cwd=ROOT, env=os.environ.copy(),
                                       capture_output=True, text=True, timeout=900)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertTrue(output.is_file())
            import json
            result = json.loads(output.read_text())
            self.assertEqual(result["seeds"], [7])
            config = result["configurations"][0]
            run = config["per_seed"][0]
            self.assertEqual(run["methods"]["fedavgm_staleness"]["visits"][0]["raw_sensor_rows_uploaded"], 0)
            self.assertEqual(result["training"]["batch_size"], 256)
            self.assertEqual(run["normalization"]["fit_on"], "training_vehicles_only")
            budget = run["training_budget"]
            self.assertEqual(budget["federated_total_training_windows"],
                             budget["matched_local_only_total_training_windows"])
            self.assertEqual(budget["federated_total_training_windows"],
                             budget["matched_centralized_total_training_windows"])
            self.assertEqual(run["methods"]["fedavg_intermittent"]["training_windows_processed"],
                             budget["federated_total_training_windows"])
            self.assertEqual(run["methods"]["fedavgm_personalized"]["training_windows_processed"],
                             budget["personalized_federated_total_training_windows"])


if __name__ == "__main__":
    unittest.main()
