# Experiment record

## Reproducible suite

The current runner is `experiments/reproduce.py`. It uses the official C-MAPSS files and holds a fixed preprocessing path (training-set global min/max, 30-cycle windows, left-padding short test sequences with their first row, 125-cycle target cap) across centralized, local-only and federated methods. FedAvg, FedProx, FedAdam, asymmetric loss, and a compact CNN-LSTM are evaluated on the same seed-specific initialization and client partition. Raw runs include global and per-client RMSE and NASA score. The summary reports mean, sample standard deviation, and paired exact sign-flip p-values.

Paired tests compare seed-matched means under sign-exchangeability of the differences under the null. With five seeds, the minimum two-sided exact p-value is 0.0625. Tests are exploratory; no multiple-comparison adjustment is applied.

Coverage is deliberate: the three required baselines run on IID splits of all four datasets; FedProx and FedAdam run on FD002/FD004 regime and engine-count-imbalanced splits; score-aware loss and CNN-LSTM are evaluated on FD002/FD004 regime splits. Missing method/partition combinations are not imputed.

Run command:

```bash
python experiments/reproduce.py --data /path/to/CMAPSSData.zip \
  --out results/reproducible --threads 1
```

The default matrix is FD001–FD004, seeds `42 100 2024 7 777`, and partitions IID, regime, and engine-count imbalance. Regime partitions apply only to FD002 and FD004. They assign each window to a client using the endpoint operating condition, derived from six k-means clusters over cycle-level settings. An engine can therefore contribute windows to both clients; this partition tests operating-regime shift and does not model disjoint plant fleets. FD003 and FD004 are run over their complete datasets, which contain both fault modes.

To recompute `summary.csv` from all completed top-level raw JSON files (for example, after parallel dataset runs), use `python experiments/reproduce.py --summarize-only`.

## Runs and status

- The first one-seed smoke output used a 32/48-channel CNN and was superseded when the runner was aligned with the repository's 32/64-channel model. It is quarantined under `results/reproducible/interrupted/pre_32-64-cnn-alignment/` and excluded from summaries. `--quick` now writes into a separate `smoke/` subdirectory so it cannot overwrite the full result matrix.
- An initial partial run exposed a false regime partition for single-regime FD001; inspecting FD002 showed that per-engine medians would also yield an extreme 17/243 engine split. Those first outputs are quarantined under `results/reproducible/interrupted/seed42_pre_regime-fix/`. A second partial run was stopped when the final method-by-partition coverage was narrowed; its outputs are under `results/reproducible/interrupted/pre_variant-filtering/`. Both directories are excluded from summaries.
- A later audit found the loader omitted short official test sequences. All pre-padding runs and their summary are quarantined under `results/reproducible/interrupted/pre_short-test-padding/` and excluded from study tables. The current run left-pads those test sequences so every official test engine is scored.
- The corrected matrix completed: 40 raw JSON files cover five seeds for every planned dataset/partition condition. The top-level summary excludes all quarantined and smoke outputs, and every run scores the complete official test population (FD001 100, FD002 259, FD003 100, FD004 248 engines).
- IID centralized / local-only / FedAvg global RMSE means are respectively 14.85 / 19.80 / 19.27 on FD001, 22.12 / 23.35 / 23.33 on FD002, 18.00 / 21.98 / 21.60 on FD003, and 23.91 / 28.43 / 27.07 on FD004. Full mean ± sample standard deviation values are in `summary.csv` and README.
- On regime partitions, FedProx was close to FedAvg. Tested FedAdam had much larger error (RMSE 78.23 on FD002, 56.62 on FD004) under the fixed server learning rate. The asymmetric objective reduced mean NASA score relative to FedAvg on both datasets while increasing RMSE. The five-seed exact paired tests had minimum attainable two-sided p=0.0625 and no comparison was below 0.05.
- The edge profiler passed a one-round, one-epoch smoke run on an Apple Silicon Mac (FD002 regime, client 0): 3.646 s training time, 426,196,992-byte peak process RSS, and 178,184 model-tensor payload bytes for downlink plus uplink. Its raw output is `results/edge/local-smoke-macos.json`; it is not a Raspberry Pi measurement and is excluded from edge claims.

## Edge diagnostics validation (sensor/subsystem attribution)

`experiments/validate_diagnostics.py` validates `diagnostics.py`. It is separate from the reproducible suite and does not change `reproduce.py` or `summary.csv`.

Setup:
- Seeds 7, 42, 100, 777, 2024, on FD001–FD004.
- One isolated `CmapssRegressor` per seed, trained with `AsymmetricRULLoss` for 8 epochs on 80% of training units.
- Raw output: `results/diagnostics_validation.json`. Method and full tables: `docs/diagnostics.md`.

C-MAPSS has no per-unit component labels, so no supervised component accuracy is reported.

- **FD001/FD002, windows with true RUL < 30:**
  - Attribution puts the core subsystem first in 99.4 ± 0.8% / 100.0% of windows. Core = HPC ∪ combustor/turbine; chance by sensor count is 71.4%.
  - HPC is first in 26.6 ± 5.5% / 59.6 ± 5.0% of windows, against 35.7% chance.
  - Model-free drift ranks HPC first in 51.4% / 76.2% of windows.
- **FD003/FD004, k=2 clustering of end-of-life drift profiles:**
  - Silhouette 0.51 / 0.49. Cross-seed ARI 1.00 / 0.99.
  - The HPC-like cluster matches the FD001/FD002 HPC drift signature (cosine 0.98 / 1.00).
  - The other cluster reverses the P30/phi/bleed drift direction and lowers BPR (fan-mode candidate, not ground truth).
  - Attribution-only clusters are stable on FD003 (ARI 1.00) but not on FD004 (0.70 ± 0.31).
- **Edge overhead:**
  - Measured on the Apple Silicon host, single thread, not on a Raspberry Pi.
  - Inference alone is 0.05–0.07 ms per window. Inference + attribution + drift + summary is 0.49–0.93 ms per window. Autograd buffers are 117 KB per window.
  - Socket instrumentation recorded 0 calls and 0 bytes during the diagnostics path.

## Edge measurement

`experiments/profile_edge.py` records one-client training time per round, peak process RSS, and the tensor payload for one model download plus one update upload. Payload excludes gRPC framing and is not a wire capture. This code path does not enable TLS.

The remote helpers were attempted. The PC helper returned a Tailscale authentication check and did not run a workload. Both Pi helpers remained unreachable and exited with SSH status 255. No Raspberry Pi timing or memory measurement is claimed until JSON files from those devices exist under `results/edge/`.

The algorithm comparison uses a deterministic local PyTorch simulation of client updates; it does not launch a Flower server or measure actual network traffic. The tensor payload is calculated from the model parameter shapes and dtypes.

## Environment

The local run used Python 3.13.2, PyTorch 2.15.0, pandas 3.1.1, and NumPy 2.5.4 in a temporary environment outside the repository. The dataset archive was read from a local path and is not copied into this repository.

## Privacy

The Flower demo does not configure TLS/mTLS. The experiment runner simulates client updates locally; it does not implement encrypted transport, secure aggregation, or differential privacy. Only the data-flow statement that raw training windows are not serialized as client updates is supported.

---

## Earlier FD002 physical and local runs (2026-11-12, official `test_FD002`, all 259 engines, RUL cap 125)

Seeds: 42, 100, 2024, 7, 777. Data: CMAPSSData.zip (not committed).

## Real, on physical nodes (2026-11-12)
Server: Ubuntu PC (`eldemaster-ubuntu`, flwr 1.37). Clients: RPi `edgedataspace` (client 1), `edgedataspace2` (client 2), Cortex-A72, 3.7 GiB, torch 2.14 cpu.
`PROXIMAL_MU=0 ROUNDS=5 ./run_fd002_federated.sh` -> `results/fd002/results_physical_seed*.json`, logs `server_mu0_*.log`.
Result FedAvg: RMSE 22.27 ± 0.44, NASA 6037 ± 1030. Train time/round: RPi1 12.8 s, RPi2 17.3 s (seed 42 client logs); peak RSS 570-620 MB.

## Local (Mac, in-process, `fed_sim.py` / `final_benchmark.py --epochs 10`)
- `results/fd002/benchmark_e10.{json,csv}`: baseline 43.51; local 25.01 ± 0.54; centralized 20.39 ± 1.11.
- `sim_fedavg_r5_e2.json` 22.20 ± 0.42 (matches physical run); `sim_fedprox0.01_r5_e2.json` 22.20 ± 0.58; `sim_fedprox0.1_r5_e2.json` 22.86 ± 0.93; `sim_fedavg_r15_e2.json` 19.27 ± 1.30 NASA 2742.
- Commands: `python fed_sim.py --mu M --rounds R --out ...`, `python final_benchmark.py --epochs 10`.

## Started / NOT finished (no numbers claimed)
- Physical 15-round run (`ROUNDS=15 RESULTS_DIR=results/fd002_r15`) was launched on the PC; results not collected.
- `final_benchmark.py --epochs 30` and `fed_sim.py --rounds 30` were running locally; not collected.
- FD001 not re-run. FedProx not run on physical nodes. Early stopping by client val RMSE: no gain in sim (19.05 vs 19.27, from r15 history).
- Old pre-fix results kept in `results/fd002/legacy_pre_fix/` (evaluated 253 of 259 engines).

## N-CMAPSS seven-client benchmark

Completed on **pcubuntu, 2026-12-04**. Selection and method:
[dataset_selection.md](../docs/dataset_selection.md). N-CMAPSS is the primary
research recommendation; XJTU-SY is the fallback. **The measured flight-mean CNN
protocol does not establish a better replacement for C-MAPSS: a constant
training-label-mean predictor beats every trained method on global RMSE.**

The dataset choice, preprocessing and model code were committed in `c54a0e9`
before model results were available. All five seeds (`42 100 2024 7 777`) and
all five methods completed, without tuning or selecting seeds. Raw results are
[`results/ncmapss/seed*.json`](ncmapss/seed42.json), with global and per-client
mean/sample SD in [`summary.csv`](ncmapss/summary.csv). Source IDs, scaler values,
file SHA-256s, method timings and every seed's environment are retained.

| Method | Global RMSE, mean ± sample SD | NASA sum, mean ± sample SD |
|---|---:|---:|
| Training-label mean control (26.4933 cycles; no fitting) | **16.3390** | **5,332.9** |
| Centralized | 16.4532 ± 0.1203 | 5,673.2 ± 375.5 |
| Local-only | 18.1013 ± 1.3779 | 8,776.7 ± 3,275.1 |
| FedAvg | 17.0024 ± 0.1432 | 6,494.8 ± 752.3 |
| FedProx, mu=.01 | 17.0005 ± 0.1428 | 6,494.4 ± 752.3 |
| FedAvg with asymmetric loss | 16.6838 ± 0.2701 | 5,525.7 ± 202.7 |

The control is deterministic, so it has no seed SD. It uses only development
window labels. Raw files also include separate per-client training-mean controls;
these are distinct from applying the single global constant to every client.
NASA score is the existing asymmetric exponential **sum over 1,477 test
windows**; its raw magnitude is not comparable to a sum over 259 or 248 C-MAPSS
endpoints. RMSE is in flight cycles.

Per-client RMSE means over all five seeds (sample SDs and NASA scores are in CSV):

| Client / source | Dev/test units | Train/test windows | Centralized | Local-only | FedAvg | FedProx | Asymmetric FL |
|---|---:|---:|---:|---:|---:|---:|---:|
| DS01 | 6 / 4 | 379 / 225 | 16.658 | 19.325 | 17.305 | 17.303 | 17.182 |
| DS02 | 6 / 3 | 272 / 115 | 14.101 | 18.610 | 14.430 | 14.431 | 12.834 |
| DS03 | 9 / 6 | 402 / 264 | 15.206 | 14.953 | 15.677 | 15.676 | 14.833 |
| DS04 | 6 / 4 | 338 / 228 | 18.022 | 19.539 | 18.248 | 18.245 | 18.785 |
| DS05 | 6 / 4 | 317 / 211 | 16.135 | 18.067 | 16.677 | 16.675 | 16.247 |
| DS06 | 6 / 4 | 301 / 206 | 15.769 | 17.279 | 16.361 | 16.359 | 15.798 |
| DS07 | 6 / 4 | 294 / 228 | 17.917 | 18.930 | 18.804 | 18.802 | 18.727 |

**Interpretation and comparison.** FedAvg reduces local-only mean RMSE by
1.0989 cycles (6.07%), but DS03 suffers negative transfer and DS07 barely gains.
FedProx is effectively tied with FedAvg. The asymmetric variant lowers the
FedAvg NASA score and RMSE here, while remaining worse than the global constant
on both metrics. Five seeds measure initialization/training variation; they do
not establish statistical significance or independent-machine uncertainty.

Archived IID C-MAPSS centralized / local-only / FedAvg means are
22.12 / 23.35 / 23.33 on FD002 and 23.91 / 28.43 / 27.07 on FD004. Their model,
optimizer, training budgets, RUL cap and seeds are retained, but this is **not a
controlled dataset-only improvement**: N-CMAPSS uses seven source clients,
disjoint official units, post-flight means and all held-out flight windows,
whereas those C-MAPSS rows use two IID clients and one truncated endpoint per
test engine. A post-run [source-label audit](ncmapss/label_audit.json) confirms
that 30-flight windowing leaves targets only **0–70 on development and 0–69 on
test**; the cap of 125 never activates. This narrower horizon and different
physical unit explain why smaller absolute RMSE alone is misleading. The audit
also finds labels constant within every flight, validating mean-label reduction.

The trained models' failure to beat the constant means this preprocessing/model
combination has not demonstrated useful incremental prognostic signal. Whole
flight means discard transients and only 2,303 training windows from 45 units
remain; either information loss, operating-condition confounding or insufficient
optimization may contribute. These are hypotheses, not causes established by an
ablation. No post-result tuning was performed. Keep the C-MAPSS baseline and
retain this negative result; N-CMAPSS remains a candidate for a separately fixed
within-flight/condition-aware study, not a validated accuracy upgrade.

### Protocol, host and reproducibility

This is the existing deterministic **PyTorch client-update simulation on the
Ubuntu PC**, with 45 development and 29 disjoint test units. It is not a physical
seven-node Flower/Pi run and does not measure mTLS, network traffic or service-bay
scheduling. One subset is one client; all clients participate each round, and
FedAvg weights by training window count. The official source split is preserved.
The existing flexible Conv32/64–FC32 CNN consumes W + measured X_s (18 channels),
30 complete flights per window. Virtual sensors, health parameters and metadata
are excluded from inputs. Training-only min/max, clipping to [-5,5], inherited
per-window sanitation, cap 125, Adam .001, batch 128, ten centralized/local-only
epochs or five rounds × two local epochs are fixed for every method. All methods
process the same total number of training-window presentations, with the
archived optimizer-reset behavior. The hash-locked C-MAPSS runner is unchanged.

[Host manifest](ncmapss/host.json): Intel Core Ultra 5 235U, 14 logical CPUs,
32,297,576 KiB RAM; Linux x86_64 kernel 7.0.0-34-generic / glibc 2.39. Training
uses **one PyTorch CPU thread**. Python 3.12.3, torch 2.14.0+cpu, NumPy 2.5.3,
pandas 3.0.6, h5py 3.16.0, scikit-learn 1.9.0; complete package freeze retained.

N-CMAPSS data are CC0 1.0 per the descriptor. NASA's listed S3 URL returned 403;
the public mirror linked by the reference loader was used. Archive size
15,840,929,269 bytes, SHA-256
`2ecd6acae2cba46f0453eabd6906aed48197ecb2798c26221fb6c30cf3686257`.
Every selected HDF5 member passed ZIP CRC verification. These checks identify
our mirror copy; no authoritative original SHA-256 was available. Only small
metrics/manifests are committed, with no raw data or weights.

Exact setup/launch commands (run from an isolated checkout on pcubuntu):

```bash
# Host: eldemaster@100.90.243.105, reached over Tailscale.
# Code was synced with rsync -rtvz --no-links, excluding .git,
# .agent-office, .agents, .codex, .aws, results, venv, .venv,
# __pycache__, *.pem, *.key and *.crt to ~/fedpdm-dataset-study/.
cd ~/fedpdm-dataset-study
python3 -m venv --system-site-packages .venv
.venv/bin/pip install h5py pytest gdown
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.14.0 numpy==2.5.3 pandas==3.0.6 scikit-learn==1.9.0
mkdir -p data
nohup .venv/bin/gdown 1X9pHm2E3U0bZZbXIhJubVGSL3rtzqFkn \
  -O data/ncmapss.zip > download.log 2>&1 < /dev/null &
nohup bash experiments/run_ncmapss_study.sh > study.log 2>&1 < /dev/null &
# Wrapper waits for completed download, hashes/extracts DS01..DS07, then runs:
.venv/bin/python -u experiments/ncmapss_benchmark.py \
  --data data/ncmapss --out results/ncmapss
# Post-run, read-only label audit, with no retraining:
.venv/bin/python experiments/ncmapss_label_audit.py --data data/ncmapss
```

The benchmark command above describes the wrapper's execution; do not launch a
second copy while that wrapper is running. The pinned analysis dependencies are
also in `experiments/requirements-ncmapss.txt`; this run's venv inherited distro
packages through `--system-site-packages`, as recorded in the freeze.

Download took about 15 min 13 s. Archive hashing/extraction took **89.93 s**.
The complete benchmark took **140 s wall time**, including **117.04 s** of
HDF5 loading, file hashing and window preparation. Cumulative method seconds
across five seeds: centralized **4.53**, local-only **3.68**, FedAvg **3.91**,
FedProx **4.20**, asymmetric FL **4.01**. Individual timings and federated round
times are in raw JSON; [timing.json](ncmapss/timing.json) records wrapper wall time.

Verification used a temporary local Python 3.12.15 environment (torch 2.15.0,
NumPy 2.5.5, pandas 3.1.2, h5py 3.16.0, pytest 9.2.0). The complete suite passed
**165 tests, 8 skipped**, with the available C-MAPSS archive; the final focused
adapter/model tests passed, and the synthetic local smoke completed all methods.
The remote focused adapter suite passed **16 tests, 1 skipped** without C-MAPSS.
Preflight preserved canonical runner/summary/paper hashes and reported PASS.

```bash
CMAPSS_ZIP=/Users/eldemaster/orchestrator/CMAPSSData.zip OMP_NUM_THREADS=1 \
  /private/tmp/byte-dataset-env/bin/python -m pytest -q
/private/tmp/byte-dataset-env/bin/python experiments/ncmapss_benchmark.py \
  --quick --out /private/tmp/byte-ncmapss-smoke-final2
/private/tmp/byte-dataset-env/bin/python scripts/preflight_check.py --skip-unittest
```
