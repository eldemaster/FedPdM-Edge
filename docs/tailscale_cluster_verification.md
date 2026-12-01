# Tailscale cluster verification

On 2026-12-01, `pcubuntu` coordinated an FD002 FedAvg run with two physical Raspberry Pi 4 clients over Tailscale. The code under test was `6bfa222ec03fb1d3d34108c656b58ad2176beb8a`. All three nodes used the same C-MAPSS archive (SHA-256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`).

| Node | Role | Hardware and OS | Python | PyTorch | Flower | scikit-learn |
| --- | --- | --- | --- | --- | --- | --- |
| `pcubuntu` | Coordinator | Ubuntu Linux `x86_64`, Intel Core Ultra 5 235U, 14 logical CPUs, 32,297,576 KiB reported RAM | 3.12.3 | 2.14.0+cu130 | 1.37.0 | 1.9.0 |
| `rpi` | Federated client 1, profile shard 0, diagnostics | Linux `aarch64`, Raspberry Pi 4 Model B Rev 1.1, board revision `c03111`, 4 Cortex-A72 cores at up to 1.5 GHz, 3,886,904 KiB reported RAM | 3.13.5 | 2.14.0+cpu | 1.37.0 | 1.9.1 |
| `rpi2` | Federated client 2, profile shard 1 | Linux `aarch64`, Raspberry Pi 4 Model B Rev 1.1, board revision `c03111`, 4 Cortex-A72 cores at up to 1.5 GHz, 3,886,904 KiB reported RAM | 3.13.5 | 2.14.0+cpu | 1.37.0 | 1.9.1 |

The coordinator workspace and both client workspaces were synced with `rsync -rtvz`. The coordinator's existing results directory was excluded. All 37 targeted coordinator tests passed with `CMAPSS_ZIP` set, including the FD002 normalization parity test.

## Live FD002 federation over mTLS

The coordinator bound to its Tailscale address on port 8081. The run used seed 42, five FedAvg rounds, two local epochs per round and `AsymmetricRULLoss` on both clients with the default late and early weights (2.5 and 0.5). Both clients clipped the full model update at L2 norm 5.0 with noise multiplier 0.0. Client 1 trained on 16,666 windows from 117 engines and client 2 on 25,025 windows from 117 engines. Each client had 13 held-out engines.

OpenSSL issued a one-day CA, a server certificate with an IP subject alternative name matching the coordinator's Tailscale address, and distinct client certificates for `rpi1` and `rpi2`. Each node received the public CA and its own certificate and key with mode `600`. The CA private key stayed in the local temporary directory and was deleted after staging. A coordinator-side TLS 1.2 probe that trusted the CA and supplied no client certificate failed. The Flower listener recorded `PEER_DID_NOT_RETURN_A_CERTIFICATE`.

The server and both clients exited successfully. Flower aggregated two fits and two client evaluations with zero failures in every round. The server config and all ten client fit records report `tls_enabled=true` and `mtls_enabled=true`. The coordinator output and all three temporary TLS directories were removed after capture. No `server.py` or `client.py` processes remained on the three nodes.

| Round | Coordinator test RMSE (cycles) | NASA score | Weighted client validation RMSE (cycles) | Weighted client train time (s) | Weighted client peak RSS (1,000 KiB) | Round wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 85.29 | 1,139,425.52 |  |  |  |  |
| 1 | 68.50 | 237,381.42 | 72.19 | 16.37 | 561.37 | 18.024 |
| 2 | 43.58 | 15,216.59 | 44.75 | 16.12 | 599.80 | 17.988 |
| 3 | 33.15 | 8,790.54 | 32.16 | 16.11 | 600.53 | 17.949 |
| 4 | 24.01 | 3,330.97 | 24.60 | 16.06 | 600.93 | 17.949 |
| 5 | 28.59 | 4,200.41 | 29.78 | 16.21 | 600.93 | 17.975 |

Round 0 evaluated the initial model. The constant predictor scored 43.51 RMSE. Round 4 had the lowest test RMSE and NASA score. Flower reported 108.59 seconds for the five rounds including the initial client wait. Individual round times use the elapsed time between receipt of Flower's fit configuration and distributed evaluation aggregation log events over SSH. The server weights fit metrics by training windows and validation metrics by held-out windows. The JSON retains the server field names `train_time_s` and `peak_rss_mb`. On Linux, the federation code divides the kernel RSS in KiB by 1,000.

| Round | `rpi` train time (s) | `rpi` peak RSS (1,000 KiB) | `rpi2` train time (s) | `rpi2` peak RSS (1,000 KiB) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 14.43 | 538.8 | 17.65 | 575.9 |
| 2 | 13.85 | 569.6 | 17.64 | 619.9 |
| 3 | 13.88 | 570.3 | 17.59 | 620.7 |
| 4 | 13.75 | 570.8 | 17.60 | 621.0 |
| 5 | 14.11 | 570.8 | 17.61 | 621.0 |

Per-node values use the precision of the client logs. The full server history and added run metadata are in the [live federation artifact](../results/edge/tailscale_mtls_fd002_seed42.json).

## Raspberry Pi 4 FD002 training profiles

Each Pi ran `experiments/profile_edge.py` on its FD002 operating-regime shard with one PyTorch CPU thread, five measurements and two epochs per measurement. The script starts from a fresh CNN each time, so these rows describe local training independently of the federated run. It records whole-process peak RSS. The model tensors total 89,092 bytes, with a combined parameter downlink and update uplink of 178,184 bytes per round before gRPC or TLS framing.

The historical [macOS smoke profile](../results/edge/local-smoke-macos.json) used Apple Silicon, Python 3.13.2, PyTorch 2.15.0, shard 0 and one measurement of one epoch. The training budgets and runtime versions differ across runs, so the timings are descriptive.

| System | Regime shard | Engines | Windows | Training times (s) | Mean ± sample SD (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| rpi | 0 | 260 | 20,840 | 25.92, 22.23, 22.62, 23.32, 22.19 | 23.26 ± 1.56 | 436.89 |
| rpi2 | 1 | 260 | 25,379 | 30.05, 29.21, 26.79, 28.25, 26.85 | 28.23 ± 1.44 | 454.99 |
| Mac smoke | 0 | 260 | 20,840 | 3.65 | 3.65 ± 0.00 | 406.45 |

The raw measurements and exact RSS in bytes are in the [Pi 1 profile](../results/edge/rpi4_node1_fd002.json) and [Pi 2 profile](../results/edge/rpi4_node2_fd002.json).

## Raspberry Pi 4 diagnostics latency

On `rpi`, `/proc/device-tree/model` identified a Raspberry Pi 4 Model B Rev 1.1. For each C-MAPSS subset, two epochs of MSE training produced a separate `CmapssRegressor`. The seed-42 split held out 20% of training engines. Scaling and the healthy baseline were fitted on the remaining engines. The `latency()` helper in `experiments/validate_diagnostics.py` timed up to 300 windows from the longest held-out engine using one PyTorch CPU thread. Each reported latency is the median of three per-window averages after warm-up. `SocketAudit` covered the latency helper, including its warm-up.

| Subset | Windows timed | Inference (ms/window) | Inference + attribution + summary (ms/window) | Inference + attribution + drift + summary (ms/window) | Autograd saved bytes/window | Socket calls / bytes sent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FD001 | 240 | 1.3655 | 4.9103 | 9.3930 | 117,368 | 0 / 0 |
| FD002 | 300 | 1.4418 | 5.0988 | 9.6428 | 117,368 | 0 / 0 |
| FD003 | 300 | 1.4460 | 5.1997 | 9.7957 | 117,368 | 0 / 0 |
| FD004 | 300 | 1.4632 | 5.2262 | 9.8745 | 117,368 | 0 / 0 |

The full diagnostics path stayed below 10 ms per window in all four subsets, adding 8.0275–8.4113 ms over inference alone (6.69–6.88× the inference latency). Each input window occupied 2,040 bytes. The socket audit observed zero calls and zero bytes sent in every measurement. The temporary profiling and diagnostics JSON files were removed from the Pis after capture. [Full diagnostics artifact](../results/edge/rpi4_diagnostics_latency.json)

## Repository checks

`tests/test_edge_artifacts.py` validates the four JSON files, including both clients' mTLS participation, both aarch64 Linux profiles, sub-10 ms diagnostics, zero audited socket I/O, and the absence of raw sensor arrays and credential material. The preflight check also verifies zero repository symlinks and the hashes of protected files.

```bash
python3 -m unittest tests/test_edge_artifacts.py -v
python3 scripts/preflight_check.py --skip-unittest
```

PR #30 merged during the measurement window. Its changes affected the deployment scripts and their tests. The federation and profiling used the same Python sources before and after the fast-forward.
