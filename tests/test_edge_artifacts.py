"""Validate the public evidence from the live Tailscale cluster run."""

import json
import math
from pathlib import Path
import unittest


EDGE = Path(__file__).resolve().parents[1] / "results" / "edge"
FEDERATED = "tailscale_mtls_fd002_seed42.json"
PROFILES = ("rpi4_node1_fd002.json", "rpi4_node2_fd002.json")
DIAGNOSTICS = "rpi4_diagnostics_latency.json"
ROUND_METRICS = {
    "metrics_centralized": ("model_rmse", "baseline_rmse", "nasa_score"),
    "metrics_distributed_fit": ("train_time_s", "peak_rss_mb", "tls_enabled", "mtls_enabled",
                                "dp_clip", "dp_noise_mult"),
    "metrics_distributed": ("val_rmse",),
}


def reject_constant(token):
    raise ValueError(f"{token} is not valid JSON")


class EdgeArtifactTests(unittest.TestCase):
    def load_artifact(self, name):
        path = EDGE / name
        self.assertTrue(path.is_file())
        self.assertFalse(path.is_symlink())
        record = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
        self.assertIsInstance(record, dict)
        return record

    def assert_metric(self, value, minimum=0):
        self.assertIn(type(value), (int, float))
        self.assertTrue(math.isfinite(value))
        self.assertGreaterEqual(value, minimum)

    def test_artifacts_exclude_raw_arrays_and_credentials(self):
        allowed_arrays = {name: {} for name in (FEDERATED, *PROFILES, DIAGNOSTICS)}
        for name in PROFILES:
            allowed_arrays[name][("train_seconds_per_round",)] = 5
        federated_arrays = allowed_arrays[FEDERATED]
        federated_arrays[("client_security",)] = 10
        for key in ("round_wall_time_s", "client1_fit", "client2_fit"):
            federated_arrays[("run", key)] = 5
        for group, metrics in ROUND_METRICS.items():
            rounds = 6 if group == "metrics_centralized" else 5
            for metric in metrics:
                federated_arrays[(group, metric)] = rounds
                federated_arrays[(group, metric, "[]")] = 2

        def inspect(value, path, arrays):
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertNotRegex(
                        key.lower(),
                        r"^(?:raw.*|sensor(?:_.*|s)?|telemetry|windows|features|"
                        r"private[_-]?key|.*_(?:pem|key|crt)|s\d+|setting\d+)$",
                    )
                    inspect(child, (*path, key), arrays)
            elif isinstance(value, list):
                self.assertIn(path, arrays, f"Unexpected array at {path}")
                self.assertEqual(len(value), arrays[path])
                for child in value:
                    inspect(child, (*path, "[]"), arrays)
            elif isinstance(value, str):
                self.assertNotRegex(value, r"(?i)-----BEGIN [^-]+-----|PuTTY-User-Key-File")
                self.assertNotRegex(value, r"\[\s*\[?\s*-?\d+(?:\.\d+)?\s*,")

        for name, arrays in allowed_arrays.items():
            with self.subTest(artifact=name):
                inspect(self.load_artifact(name), (), arrays)

    def test_live_federation_completed_five_rounds_with_two_mtls_clients(self):
        record = self.load_artifact(FEDERATED)
        config = record["config"]
        self.assertEqual(config["seed"], 42)
        self.assertEqual(config["rounds"], 5)
        self.assertEqual(config["local_epochs"], 2)
        self.assertIs(config["tls_enabled"], True)
        self.assertIs(config["mtls_enabled"], True)
        self.assertEqual(config["dp_clip"], 5.0)
        self.assertEqual(config["dp_noise_mult"], 0.0)
        run = record["run"]
        self.assertEqual(run["dataset"], "FD002")
        self.assertEqual(run["loss_fn"], "asymmetric")
        self.assertEqual(run["negative_mtls"]["result"], "rejected")
        self.assertEqual(run["negative_mtls"]["server_reason"], "PEER_DID_NOT_RETURN_A_CERTIFICATE")
        topology = run["topology"]
        self.assertEqual(topology["network"], "Tailscale")
        for role, architecture in (("coordinator", "x86_64"), ("client1", "aarch64"),
                                   ("client2", "aarch64")):
            self.assertEqual(topology[role]["os"], "Linux")
            self.assertEqual(topology[role]["architecture"], architecture)

        for group, metrics in ROUND_METRICS.items():
            first_round = 0 if group == "metrics_centralized" else 1
            self.assertEqual(set(record[group]), set(metrics))
            for metric in metrics:
                series = record[group][metric]
                with self.subTest(group=group, metric=metric):
                    self.assertEqual([number for number, _ in series], list(range(first_round, 6)))
                    for _, value in series:
                        if metric in ("tls_enabled", "mtls_enabled"):
                            self.assertIs(value, True)
                        else:
                            self.assert_metric(value)
                            if metric in ("dp_clip", "dp_noise_mult"):
                                self.assertEqual(value, config[metric])

        participants = {entry["client_id"] for entry in record["client_security"]}
        self.assertEqual(len(participants), 2)
        self.assertCountEqual(
            [(entry["round"], entry["client_id"]) for entry in record["client_security"]],
            [(number, client) for number in range(1, 6) for client in participants],
        )
        for entry in record["client_security"]:
            self.assertIs(entry["tls_enabled"], True)
            self.assertIs(entry["mtls_enabled"], True)
            self.assertEqual(entry["dp_clip"], 5.0)
            self.assertEqual(entry["dp_noise_mult"], 0.0)
            self.assert_metric(entry["num_examples"], minimum=1)
        for seconds in run["round_wall_time_s"]:
            self.assert_metric(seconds, minimum=0.001)
        for key in ("client1_fit", "client2_fit"):
            self.assertEqual([item["round"] for item in run[key]], list(range(1, 6)))
            for item in run[key]:
                self.assert_metric(item["train_time_s"], minimum=0.001)
                self.assert_metric(item["peak_rss_mb"], minimum=0.001)

    def test_pi_profiles_measure_two_fd002_regime_partitions(self):
        devices = set()
        for client, name in enumerate(PROFILES):
            with self.subTest(artifact=name):
                record = self.load_artifact(name)
                self.assertTrue(record["system"].startswith("Linux-"))
                self.assertIn("aarch64", record["system"])
                self.assertEqual(record["dataset"], "FD002")
                self.assertEqual(record["partition"], "regime")
                self.assertEqual(record["client"], client)
                self.assertEqual(record["rounds"], 5)
                self.assertEqual(record["local_epochs"], 2)
                self.assertIs(record["mTLS"], False)
                for seconds in record["train_seconds_per_round"]:
                    self.assert_metric(seconds, minimum=0.001)
                self.assertAlmostEqual(
                    record["train_seconds_mean"], sum(record["train_seconds_per_round"]) / 5,
                )
                for metric in ("training_windows", "client_engines", "peak_process_rss_bytes",
                               "model_tensor_bytes"):
                    self.assert_metric(record[metric], minimum=1)
                self.assertEqual(record["communication_tensor_payload_bytes_per_round"],
                                 2 * record["model_tensor_bytes"])
                devices.add(record["device"])
        self.assertEqual(len(devices), 2)

    def test_pi_diagnostics_have_sub_10ms_latency_and_zero_socket_io(self):
        record = self.load_artifact(DIAGNOSTICS)
        self.assertEqual(record["system"], "Linux")
        self.assertEqual(record["architecture"], "aarch64")
        self.assertEqual(record["hardware_model"], "Raspberry Pi 4 Model B Rev 1.1")
        self.assertEqual(record["device"], self.load_artifact(PROFILES[0])["device"])
        self.assertEqual(record["epochs"], 2)
        self.assertEqual(set(record["subsets"]), {"FD001", "FD002", "FD003", "FD004"})
        for subset, timing in record["subsets"].items():
            with self.subTest(subset=subset):
                self.assertEqual(timing["threads"], 1)
                self.assertEqual(timing["network_socket_calls"], 0)
                self.assertEqual(timing["network_bytes_sent"], 0)
                self.assert_metric(timing["windows_timed"], minimum=1)
                self.assert_metric(timing["autograd_saved_tensor_bytes_per_window"], minimum=1)
                for operation in ("inference_only", "inference_attribution_summary",
                                  "inference_attribution_drift_summary"):
                    value = timing[f"{operation}_ms_per_window"]
                    self.assert_metric(value, minimum=0.0001)
                    self.assertLess(value, 10)


if __name__ == "__main__":
    unittest.main()
