# Service-Bay Intermittent-Connectivity Federated Learning

## Architecture

At check-in, each visiting client starts from the current constructor model and trains on its full local training history. The coordinator computes each delta from that shared starting point, then syncs the updated global model to the visiting clients. The visit interval is still `tau = cycle - last_synced_round`. In the optional `async_stale_base` coordinator mode, the caller trains from the saved sync checkpoint and the coordinator subtracts that checkpoint when computing the delta.

FedAvgM weights deltas by `n_i * (1 + tau_i)^(-0.5)` and applies normalized momentum `m = 0.3 * m + 0.7 * delta` with a server learning rate of 1.0. SCAFFOLD uses age weighting and applies the mean update directly. At the visit’s starting model, it computes each client control variate using [Karimireddy et al. (2020), Option I](https://proceedings.mlr.press/v119/karimireddy20a.html). It takes a sample-weighted mean of the raw MSE gradients and applies `0.001 * (c - c_i)` before local Adam steps. The extra gradient pass is separate from the reported optimizer training-window budget.

After synchronization, personalization adapts the private fully connected head while keeping the convolutional backbone frozen. The checkpoint stores it as `personal_weights`, separately from synced `model_weights`. Validation uses the private model from the last visit or the synced checkpoint for a client with no private model. Checkpoints also store the last sync cycle, client control variate, training-window count and optional `LocalStats`.

Each customer reserves whole vehicles for validation before calculating local normalization statistics. The coordinator receives `LocalStats`, combines the training minima and maxima, and uses the resulting min-max scaler with clipping to `[0, 1]` on training, validation and official test data. The benchmark records zero raw sensor rows uploaded.

## Benchmark protocol and results

The benchmark used the Ubuntu PC’s Intel Core Ultra 5 235U with the PyTorch CPU backend, seeds 7, 42, 100, 777, 2024, 20 cycles, batch size 64, three local epochs and two personalization epochs per visit. Participation was 30% for FD002 and FD004 at K=10 and 20% for FD004 at K=20. Each setting uses three vehicle-disjoint partition schemes. Local-only references match the client’s realized training-window budget. Budget-matched centralized references use the total realized training-window budget, and the centralized oracle trains on the pooled history every cycle.

The benchmark uses a FedAvgM momentum beta of 0.3, selected from the FD002 IID seed 7 customer validation pilot. The normalized momentum rule and server learning rate of 1.0 are the same in the pilot and full sweep.

```sh
CMAPSS_ZIP=/path/to/CMAPSSData.zip python3 experiments/service_bay_benchmark.py --device cpu --batch-size 64
```

Tables report population mean ± standard deviation across seeds and are rounded to two decimals. The official-test result for each personalized method is an ensemble of the private customer models. Per-seed metrics, visit schedules and training-window budgets are in the [benchmark JSON](../results/service_bay_benchmark.json).

### Official test results

| Dataset | K | Partition scheme | Method | RMSE | NASA score / sample | Late rate | Mean staleness |
|---|---:|---|---|---:|---:|---:|---:|
| FD002 | 10 | iid_swarm | centralized_oracle | 16.49 ± 0.36 | 6.65 ± 1.50 | 0.46 ± 0.02 | 0.00 ± 0.00 |
| FD002 | 10 | iid_swarm | centralized_budget_matched | 19.64 ± 0.21 | 14.13 ± 1.92 | 0.49 ± 0.05 | 0.00 ± 0.00 |
| FD002 | 10 | iid_swarm | centralized_personalized_budget_matched | 17.30 ± 0.29 | 6.88 ± 0.74 | 0.43 ± 0.03 | 0.00 ± 0.00 |
| FD002 | 10 | iid_swarm | local_only | 43.20 ± 0.27 | 235.18 ± 10.19 | 0.50 ± 0.00 | 0.00 ± 0.00 |
| FD002 | 10 | iid_swarm | local_only_personalized_budget_matched | 35.15 ± 2.10 | 74.68 ± 24.01 | 0.52 ± 0.01 | 0.00 ± 0.00 |
| FD002 | 10 | iid_swarm | fedavg_intermittent | 24.26 ± 0.53 | 19.54 ± 4.73 | 0.46 ± 0.04 | 2.89 ± 0.12 |
| FD002 | 10 | iid_swarm | fedavgm_staleness | 24.53 ± 0.54 | 19.85 ± 2.80 | 0.47 ± 0.02 | 2.89 ± 0.12 |
| FD002 | 10 | iid_swarm | scaffold_service_bay | 24.32 ± 0.34 | 17.77 ± 2.64 | 0.47 ± 0.04 | 2.89 ± 0.12 |
| FD002 | 10 | iid_swarm | fedavgm_personalized | 26.38 ± 1.66 | 26.50 ± 6.05 | 0.52 ± 0.02 | 2.89 ± 0.12 |
| FD002 | 10 | iid_swarm | fedavgm_asym_personalized | 28.36 ± 0.95 | 16.24 ± 1.50 | 0.33 ± 0.02 | 2.89 ± 0.12 |
| FD002 | 10 | lifespan_quantity_skew | centralized_oracle | 16.83 ± 0.19 | 7.47 ± 2.08 | 0.43 ± 0.04 | 0.00 ± 0.00 |
| FD002 | 10 | lifespan_quantity_skew | centralized_budget_matched | 19.43 ± 0.65 | 11.76 ± 2.60 | 0.46 ± 0.04 | 0.00 ± 0.00 |
| FD002 | 10 | lifespan_quantity_skew | centralized_personalized_budget_matched | 17.66 ± 0.72 | 8.74 ± 2.18 | 0.46 ± 0.05 | 0.00 ± 0.00 |
| FD002 | 10 | lifespan_quantity_skew | local_only | 38.81 ± 1.29 | 65.85 ± 17.97 | 0.45 ± 0.02 | 0.00 ± 0.00 |
| FD002 | 10 | lifespan_quantity_skew | local_only_personalized_budget_matched | 35.33 ± 1.76 | 51.81 ± 6.88 | 0.48 ± 0.02 | 0.00 ± 0.00 |
| FD002 | 10 | lifespan_quantity_skew | fedavg_intermittent | 23.52 ± 1.14 | 30.15 ± 10.17 | 0.50 ± 0.06 | 2.89 ± 0.12 |
| FD002 | 10 | lifespan_quantity_skew | fedavgm_staleness | 23.72 ± 1.63 | 27.11 ± 17.31 | 0.47 ± 0.09 | 2.89 ± 0.12 |
| FD002 | 10 | lifespan_quantity_skew | scaffold_service_bay | 23.48 ± 1.32 | 26.93 ± 5.61 | 0.51 ± 0.05 | 2.89 ± 0.12 |
| FD002 | 10 | lifespan_quantity_skew | fedavgm_personalized | 24.07 ± 1.18 | 16.40 ± 3.52 | 0.40 ± 0.05 | 2.89 ± 0.12 |
| FD002 | 10 | lifespan_quantity_skew | fedavgm_asym_personalized | 27.15 ± 1.64 | 14.90 ± 2.87 | 0.26 ± 0.05 | 2.89 ± 0.12 |
| FD002 | 10 | regime_fault_skew | centralized_oracle | 16.88 ± 0.25 | 6.56 ± 1.30 | 0.43 ± 0.04 | 0.00 ± 0.00 |
| FD002 | 10 | regime_fault_skew | centralized_budget_matched | 19.74 ± 0.49 | 13.16 ± 3.00 | 0.45 ± 0.03 | 0.00 ± 0.00 |
| FD002 | 10 | regime_fault_skew | centralized_personalized_budget_matched | 17.34 ± 0.48 | 7.62 ± 1.16 | 0.45 ± 0.02 | 0.00 ± 0.00 |
| FD002 | 10 | regime_fault_skew | local_only | 39.15 ± 0.79 | 68.85 ± 25.99 | 0.46 ± 0.05 | 0.00 ± 0.00 |
| FD002 | 10 | regime_fault_skew | local_only_personalized_budget_matched | 35.56 ± 1.98 | 55.41 ± 23.47 | 0.49 ± 0.03 | 0.00 ± 0.00 |
| FD002 | 10 | regime_fault_skew | fedavg_intermittent | 21.87 ± 0.68 | 13.91 ± 3.25 | 0.42 ± 0.04 | 2.89 ± 0.12 |
| FD002 | 10 | regime_fault_skew | fedavgm_staleness | 22.11 ± 0.81 | 14.73 ± 2.85 | 0.44 ± 0.03 | 2.89 ± 0.12 |
| FD002 | 10 | regime_fault_skew | scaffold_service_bay | 22.09 ± 0.73 | 13.88 ± 3.57 | 0.44 ± 0.05 | 2.89 ± 0.12 |
| FD002 | 10 | regime_fault_skew | fedavgm_personalized | 22.54 ± 0.85 | 14.00 ± 1.30 | 0.45 ± 0.04 | 2.89 ± 0.12 |
| FD002 | 10 | regime_fault_skew | fedavgm_asym_personalized | 27.43 ± 1.68 | 15.29 ± 3.16 | 0.25 ± 0.04 | 2.89 ± 0.12 |
| FD004 | 10 | iid_swarm | centralized_oracle | 19.28 ± 0.21 | 9.04 ± 0.34 | 0.52 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 10 | iid_swarm | centralized_budget_matched | 21.95 ± 0.64 | 15.85 ± 5.28 | 0.52 ± 0.03 | 0.00 ± 0.00 |
| FD004 | 10 | iid_swarm | centralized_personalized_budget_matched | 20.02 ± 0.34 | 9.75 ± 0.58 | 0.51 ± 0.01 | 0.00 ± 0.00 |
| FD004 | 10 | iid_swarm | local_only | 42.56 ± 0.72 | 338.56 ± 29.30 | 0.52 ± 0.00 | 0.00 ± 0.00 |
| FD004 | 10 | iid_swarm | local_only_personalized_budget_matched | 34.45 ± 0.94 | 121.09 ± 24.44 | 0.52 ± 0.01 | 0.00 ± 0.00 |
| FD004 | 10 | iid_swarm | fedavg_intermittent | 28.08 ± 0.71 | 39.55 ± 15.37 | 0.49 ± 0.02 | 2.89 ± 0.12 |
| FD004 | 10 | iid_swarm | fedavgm_staleness | 28.38 ± 1.00 | 44.00 ± 26.17 | 0.48 ± 0.02 | 2.89 ± 0.12 |
| FD004 | 10 | iid_swarm | scaffold_service_bay | 28.33 ± 0.79 | 38.86 ± 16.10 | 0.49 ± 0.02 | 2.89 ± 0.12 |
| FD004 | 10 | iid_swarm | fedavgm_personalized | 29.42 ± 1.24 | 52.11 ± 18.88 | 0.50 ± 0.01 | 2.89 ± 0.12 |
| FD004 | 10 | iid_swarm | fedavgm_asym_personalized | 31.02 ± 1.06 | 22.03 ± 2.48 | 0.35 ± 0.01 | 2.89 ± 0.12 |
| FD004 | 10 | lifespan_quantity_skew | centralized_oracle | 19.36 ± 0.26 | 10.80 ± 0.81 | 0.53 ± 0.01 | 0.00 ± 0.00 |
| FD004 | 10 | lifespan_quantity_skew | centralized_budget_matched | 22.01 ± 0.40 | 15.93 ± 3.26 | 0.52 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 10 | lifespan_quantity_skew | centralized_personalized_budget_matched | 20.20 ± 0.47 | 11.12 ± 1.74 | 0.53 ± 0.03 | 0.00 ± 0.00 |
| FD004 | 10 | lifespan_quantity_skew | local_only | 39.61 ± 1.14 | 94.11 ± 33.67 | 0.44 ± 0.03 | 0.00 ± 0.00 |
| FD004 | 10 | lifespan_quantity_skew | local_only_personalized_budget_matched | 37.46 ± 1.19 | 104.18 ± 20.43 | 0.47 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 10 | lifespan_quantity_skew | fedavg_intermittent | 27.64 ± 1.05 | 95.67 ± 49.93 | 0.51 ± 0.03 | 2.89 ± 0.12 |
| FD004 | 10 | lifespan_quantity_skew | fedavgm_staleness | 27.10 ± 1.01 | 62.40 ± 18.92 | 0.48 ± 0.03 | 2.89 ± 0.12 |
| FD004 | 10 | lifespan_quantity_skew | scaffold_service_bay | 27.75 ± 1.48 | 78.09 ± 27.01 | 0.51 ± 0.03 | 2.89 ± 0.12 |
| FD004 | 10 | lifespan_quantity_skew | fedavgm_personalized | 27.54 ± 1.01 | 54.28 ± 11.40 | 0.46 ± 0.03 | 2.89 ± 0.12 |
| FD004 | 10 | lifespan_quantity_skew | fedavgm_asym_personalized | 29.77 ± 0.82 | 19.88 ± 1.61 | 0.31 ± 0.03 | 2.89 ± 0.12 |
| FD004 | 10 | regime_fault_skew | centralized_oracle | 19.08 ± 0.33 | 9.46 ± 1.53 | 0.50 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 10 | regime_fault_skew | centralized_budget_matched | 21.62 ± 0.50 | 13.21 ± 0.63 | 0.51 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 10 | regime_fault_skew | centralized_personalized_budget_matched | 19.87 ± 0.50 | 9.77 ± 1.05 | 0.51 ± 0.01 | 0.00 ± 0.00 |
| FD004 | 10 | regime_fault_skew | local_only | 38.86 ± 0.73 | 142.75 ± 54.58 | 0.49 ± 0.05 | 0.00 ± 0.00 |
| FD004 | 10 | regime_fault_skew | local_only_personalized_budget_matched | 36.84 ± 1.37 | 146.54 ± 42.44 | 0.54 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 10 | regime_fault_skew | fedavg_intermittent | 26.06 ± 0.85 | 25.81 ± 8.59 | 0.50 ± 0.05 | 2.89 ± 0.12 |
| FD004 | 10 | regime_fault_skew | fedavgm_staleness | 26.29 ± 0.83 | 23.72 ± 7.48 | 0.48 ± 0.04 | 2.89 ± 0.12 |
| FD004 | 10 | regime_fault_skew | scaffold_service_bay | 26.82 ± 0.84 | 26.31 ± 9.06 | 0.52 ± 0.04 | 2.89 ± 0.12 |
| FD004 | 10 | regime_fault_skew | fedavgm_personalized | 26.93 ± 0.54 | 28.72 ± 2.41 | 0.50 ± 0.02 | 2.89 ± 0.12 |
| FD004 | 10 | regime_fault_skew | fedavgm_asym_personalized | 28.68 ± 0.64 | 18.20 ± 1.36 | 0.37 ± 0.03 | 2.89 ± 0.12 |
| FD004 | 20 | iid_swarm | centralized_oracle | 19.26 ± 0.77 | 9.00 ± 0.76 | 0.50 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | iid_swarm | centralized_budget_matched | 23.44 ± 0.77 | 21.70 ± 6.12 | 0.51 ± 0.03 | 0.00 ± 0.00 |
| FD004 | 20 | iid_swarm | centralized_personalized_budget_matched | 21.12 ± 0.60 | 13.49 ± 3.11 | 0.51 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | iid_swarm | local_only | 44.17 ± 0.34 | 358.41 ± 67.33 | 0.49 ± 0.01 | 0.00 ± 0.00 |
| FD004 | 20 | iid_swarm | local_only_personalized_budget_matched | 43.77 ± 0.33 | 325.03 ± 58.23 | 0.49 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | iid_swarm | fedavg_intermittent | 36.49 ± 2.69 | 210.75 ± 93.98 | 0.51 ± 0.01 | 3.94 ± 0.09 |
| FD004 | 20 | iid_swarm | fedavgm_staleness | 40.47 ± 1.72 | 306.44 ± 73.56 | 0.52 ± 0.01 | 3.94 ± 0.09 |
| FD004 | 20 | iid_swarm | scaffold_service_bay | 36.58 ± 2.49 | 217.71 ± 86.82 | 0.52 ± 0.02 | 3.94 ± 0.09 |
| FD004 | 20 | iid_swarm | fedavgm_personalized | 41.70 ± 0.91 | 263.23 ± 50.61 | 0.50 ± 0.02 | 3.94 ± 0.09 |
| FD004 | 20 | iid_swarm | fedavgm_asym_personalized | 41.99 ± 2.73 | 56.71 ± 11.42 | 0.34 ± 0.01 | 3.94 ± 0.09 |
| FD004 | 20 | lifespan_quantity_skew | centralized_oracle | 19.15 ± 0.24 | 10.37 ± 1.33 | 0.51 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | lifespan_quantity_skew | centralized_budget_matched | 23.45 ± 0.84 | 18.09 ± 4.04 | 0.50 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | lifespan_quantity_skew | centralized_personalized_budget_matched | 21.02 ± 0.54 | 11.40 ± 2.33 | 0.51 ± 0.01 | 0.00 ± 0.00 |
| FD004 | 20 | lifespan_quantity_skew | local_only | 45.42 ± 2.01 | 83.93 ± 10.08 | 0.37 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | lifespan_quantity_skew | local_only_personalized_budget_matched | 42.14 ± 0.34 | 113.74 ± 41.08 | 0.43 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | lifespan_quantity_skew | fedavg_intermittent | 30.35 ± 1.18 | 113.84 ± 73.47 | 0.45 ± 0.05 | 3.94 ± 0.09 |
| FD004 | 20 | lifespan_quantity_skew | fedavgm_staleness | 31.19 ± 2.36 | 126.03 ± 122.81 | 0.45 ± 0.07 | 3.94 ± 0.09 |
| FD004 | 20 | lifespan_quantity_skew | scaffold_service_bay | 30.51 ± 1.07 | 84.84 ± 52.45 | 0.44 ± 0.05 | 3.94 ± 0.09 |
| FD004 | 20 | lifespan_quantity_skew | fedavgm_personalized | 32.47 ± 2.27 | 93.55 ± 32.95 | 0.46 ± 0.03 | 3.94 ± 0.09 |
| FD004 | 20 | lifespan_quantity_skew | fedavgm_asym_personalized | 35.53 ± 2.14 | 34.94 ± 6.53 | 0.30 ± 0.02 | 3.94 ± 0.09 |
| FD004 | 20 | regime_fault_skew | centralized_oracle | 19.35 ± 0.63 | 10.69 ± 2.68 | 0.52 ± 0.03 | 0.00 ± 0.00 |
| FD004 | 20 | regime_fault_skew | centralized_budget_matched | 24.06 ± 1.24 | 27.71 ± 10.04 | 0.53 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | regime_fault_skew | centralized_personalized_budget_matched | 21.42 ± 0.93 | 13.89 ± 3.15 | 0.50 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | regime_fault_skew | local_only | 43.89 ± 0.89 | 84.87 ± 11.00 | 0.39 ± 0.02 | 0.00 ± 0.00 |
| FD004 | 20 | regime_fault_skew | local_only_personalized_budget_matched | 41.59 ± 0.80 | 136.32 ± 11.71 | 0.45 ± 0.01 | 0.00 ± 0.00 |
| FD004 | 20 | regime_fault_skew | fedavg_intermittent | 28.62 ± 1.44 | 51.79 ± 23.82 | 0.50 ± 0.03 | 3.94 ± 0.09 |
| FD004 | 20 | regime_fault_skew | fedavgm_staleness | 29.32 ± 1.84 | 56.48 ± 26.96 | 0.50 ± 0.03 | 3.94 ± 0.09 |
| FD004 | 20 | regime_fault_skew | scaffold_service_bay | 28.84 ± 1.55 | 52.88 ± 24.73 | 0.51 ± 0.03 | 3.94 ± 0.09 |
| FD004 | 20 | regime_fault_skew | fedavgm_personalized | 31.65 ± 3.20 | 74.43 ± 39.09 | 0.49 ± 0.02 | 3.94 ± 0.09 |
| FD004 | 20 | regime_fault_skew | fedavgm_asym_personalized | 33.30 ± 1.18 | 26.60 ± 3.23 | 0.33 ± 0.01 | 3.94 ± 0.09 |

### Convergence

Cycle 1 and cycle 20 values are mean official-test RMSE. The win count compares each seed against its budget-matched `local_only` ensemble.

| Dataset | K | Partition scheme | Method | Cycle 1 | Cycle 20 | Seeds below local-only |
|---|---:|---|---|---:|---:|---:|
| FD002 | 10 | iid_swarm | fedavgm_staleness | 63.15 | 24.53 | 5/5 |
| FD002 | 10 | iid_swarm | scaffold_service_bay | 44.11 | 24.32 | 5/5 |
| FD002 | 10 | lifespan_quantity_skew | fedavgm_staleness | 68.77 | 23.72 | 5/5 |
| FD002 | 10 | lifespan_quantity_skew | scaffold_service_bay | 52.27 | 23.48 | 5/5 |
| FD002 | 10 | regime_fault_skew | fedavgm_staleness | 65.46 | 22.11 | 5/5 |
| FD002 | 10 | regime_fault_skew | scaffold_service_bay | 44.78 | 22.09 | 5/5 |
| FD004 | 10 | iid_swarm | fedavgm_staleness | 64.56 | 28.38 | 5/5 |
| FD004 | 10 | iid_swarm | scaffold_service_bay | 44.33 | 28.33 | 5/5 |
| FD004 | 10 | lifespan_quantity_skew | fedavgm_staleness | 67.57 | 27.10 | 5/5 |
| FD004 | 10 | lifespan_quantity_skew | scaffold_service_bay | 46.33 | 27.75 | 5/5 |
| FD004 | 10 | regime_fault_skew | fedavgm_staleness | 67.93 | 26.29 | 5/5 |
| FD004 | 10 | regime_fault_skew | scaffold_service_bay | 44.94 | 26.82 | 5/5 |
| FD004 | 20 | iid_swarm | fedavgm_staleness | 64.41 | 40.47 | 5/5 |
| FD004 | 20 | iid_swarm | scaffold_service_bay | 44.62 | 36.58 | 5/5 |
| FD004 | 20 | lifespan_quantity_skew | fedavgm_staleness | 76.75 | 31.19 | 5/5 |
| FD004 | 20 | lifespan_quantity_skew | scaffold_service_bay | 60.56 | 30.51 | 5/5 |
| FD004 | 20 | regime_fault_skew | fedavgm_staleness | 70.17 | 29.32 | 5/5 |
| FD004 | 20 | regime_fault_skew | scaffold_service_bay | 47.67 | 28.84 | 5/5 |

### Centralized gap closure

Gap closure is `(local reference RMSE - federated RMSE) / (local reference RMSE - centralized oracle RMSE)` for each seed. The personalized methods use the local reference that includes the personalization window budget. Negative values indicate performance below the local reference where the oracle outperforms that reference.

| Dataset | K | Partition scheme | FedAvg | FedAvgM | SCAFFOLD | Personalized | Asymmetric personalized |
|---|---:|---|---:|---:|---:|---:|---:|
| FD002 | 10 | iid_swarm | 70.93% ± 2.24% | 69.90% ± 1.39% | 70.70% ± 1.00% | 47.03% ± 4.33% | 36.03% ± 4.35% |
| FD002 | 10 | lifespan_quantity_skew | 69.59% ± 4.31% | 68.77% ± 5.39% | 69.85% ± 4.20% | 60.95% ± 3.00% | 44.43% ± 4.87% |
| FD002 | 10 | regime_fault_skew | 77.61% ± 2.30% | 76.48% ± 2.87% | 76.58% ± 2.38% | 69.24% ± 5.30% | 43.03% ± 8.98% |
| FD004 | 10 | iid_swarm | 62.24% ± 2.61% | 61.02% ± 3.54% | 61.19% ± 2.78% | 33.29% ± 7.18% | 22.61% ± 6.96% |
| FD004 | 10 | lifespan_quantity_skew | 59.11% ± 4.26% | 61.74% ± 5.20% | 58.66% ± 6.47% | 54.43% ± 6.87% | 42.36% ± 4.74% |
| FD004 | 10 | regime_fault_skew | 64.92% ± 4.00% | 63.71% ± 4.17% | 61.03% ± 4.37% | 55.55% ± 5.43% | 45.49% ± 6.25% |
| FD004 | 20 | iid_swarm | 31.07% ± 11.63% | 15.01% ± 7.59% | 30.70% ± 10.82% | 8.54% ± 3.64% | 7.54% ± 11.45% |
| FD004 | 20 | lifespan_quantity_skew | 57.07% ± 5.78% | 54.15% ± 8.29% | 56.48% ± 5.38% | 42.10% ± 9.54% | 28.73% ± 9.69% |
| FD004 | 20 | regime_fault_skew | 62.46% ± 5.15% | 59.64% ± 6.45% | 61.53% ± 5.51% | 45.23% ± 12.59% | 37.46% ± 4.67% |

### Customer-held-out validation

Customer-held-out RMSE averages the per-customer RMSE within each seed. Personalized methods use the persisted customer models.

| Dataset | K | Partition scheme | Centralized oracle | Local-only | FedAvg | FedAvgM | SCAFFOLD | Personalized | Asymmetric personalized |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| FD002 | 10 | iid_swarm | 17.61 ± 0.55 | 41.37 ± 0.44 | 24.12 ± 0.94 | 24.30 ± 0.77 | 24.18 ± 0.82 | 27.49 ± 1.46 | 29.49 ± 1.01 |
| FD002 | 10 | lifespan_quantity_skew | 19.15 ± 0.83 | 37.33 ± 1.61 | 25.61 ± 3.32 | 25.60 ± 4.14 | 25.48 ± 3.46 | 22.97 ± 2.78 | 25.48 ± 2.36 |
| FD002 | 10 | regime_fault_skew | 17.60 ± 0.56 | 44.26 ± 3.19 | 23.05 ± 1.82 | 23.03 ± 1.89 | 23.17 ± 1.87 | 23.72 ± 2.19 | 29.05 ± 2.71 |
| FD004 | 10 | iid_swarm | 18.12 ± 0.64 | 39.65 ± 0.87 | 25.14 ± 0.59 | 25.47 ± 0.27 | 25.36 ± 0.51 | 27.55 ± 1.24 | 31.71 ± 1.94 |
| FD004 | 10 | lifespan_quantity_skew | 19.48 ± 1.23 | 38.83 ± 2.27 | 26.77 ± 2.64 | 25.96 ± 1.51 | 26.95 ± 2.29 | 25.09 ± 1.37 | 26.96 ± 0.83 |
| FD004 | 10 | regime_fault_skew | 18.30 ± 1.03 | 40.32 ± 3.08 | 24.26 ± 0.72 | 24.49 ± 1.04 | 24.82 ± 0.71 | 24.95 ± 1.32 | 28.73 ± 3.07 |
| FD004 | 20 | iid_swarm | 17.45 ± 0.79 | 44.10 ± 1.71 | 32.39 ± 2.78 | 36.80 ± 1.89 | 32.34 ± 2.70 | 40.90 ± 2.15 | 44.22 ± 3.15 |
| FD004 | 20 | lifespan_quantity_skew | 18.71 ± 0.78 | 49.66 ± 3.12 | 27.84 ± 1.32 | 28.86 ± 2.30 | 28.26 ± 1.07 | 32.49 ± 3.61 | 35.16 ± 3.23 |
| FD004 | 20 | regime_fault_skew | 17.56 ± 0.29 | 52.35 ± 2.33 | 24.02 ± 1.53 | 24.96 ± 1.99 | 24.43 ± 1.38 | 31.16 ± 4.14 | 33.72 ± 2.70 |

## Caveats

C-MAPSS provides a controlled proxy for service visits. The benchmark does not model geographic arrival patterns, vehicle hardware constraints or communication failures during visits. The protocol exchanges model tensors and compact statistics. It does not claim secure aggregation or differential privacy. For personalization, the held-out customer scores provide the primary comparison. The official-test ensemble is a diagnostic.
