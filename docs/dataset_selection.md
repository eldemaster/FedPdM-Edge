# Dataset selection for the next federated RUL benchmark

Reviewed 2026-12-04. **Primary: N-CMAPSS, DS01–DS07. Fallback: XJTU-SY
bearings.** This is a choice of a more informative experimental substrate, not
a promise of better prediction or a claim that changing datasets improves an
algorithm. Measured results and the exact protocol are in
[the experiment record](../results/EXPERIMENTS.md#n-cmapss-seven-client-benchmark).

**Measured follow-up:** the fixed flight-mean CNN does not beat a constant
training-label-mean control (FedAvg 17.00 RMSE versus constant 16.34). N-CMAPSS
has not been validated as an accuracy upgrade. Retain the C-MAPSS baseline;
see the linked experiment record for every seed and the narrower RUL horizon.

## What was already merged

This work starts from master `8ecde9c`, including the vehicle dataset evaluation
and adapters, the service-bay experiments, and the Tailscale/mTLS verification.
[The earlier evaluation](DATASET_EVALUATION.md) recommends Scania Component X
for automotive relevance and N-CMAPSS for physical health truth. It explicitly
says external datasets were not benchmarked. `vehicle_datasets.py` already
contains N-CMAPSS and Scania adapters and a flexible version of the existing
CNN. Those are reused here. No second HDF5 schema or training implementation is
introduced. [The literature review](literature_review.md) identifies matched
budgets, disjoint units, per-client evaluation and uncertainty as outstanding
needs. [Archived results](../results/EXPERIMENTS.md) already cover all four
C-MAPSS subsets, FedProx and asymmetric objectives; these runs are preserved.

## Shortlist and scoring

Scores are engineering judgments on a 1–5 scale, higher is more suitable.
Signal considers observable degradation and enough independent failure
trajectories, not merely a monotonically constructed label. FL considers
at least five natural clients; edge considers inexpensive deployable features;
compatibility considers the current windowed regression and evaluation path.
Scores do not constitute measured accuracy. No candidate guarantees monotonic
sensor readings, nor does more realistic data guarantee a collaboration gain.

| Candidate | Signal /5 | Natural FL /5 | Edge /5 | Pipeline /5 | Total /20 | Main reason / limitation |
|---|---:|---:|---:|---:|---:|---|
| **N-CMAPSS DS01–DS07** | 4 | 5 | 4 | 5 | **18** | Measured sensor channels accompany simulated progressive damage; seven source subsets have distinct fault/usage distributions and official disjoint units. Flight means keep processing small; still simulated, with operating-condition confounding. |
| **XJTU-SY** | 4 | 4 | 4 | 4 | **16** | Real vibration run-to-failure, 15 bearings / three conditions. At least five bearing clients, but few independent units for testing; amplitude can change abruptly rather than smoothly. |
| NASA randomized battery usage | 4 | 5 | 4 | 2 | 15 | Physical capacity loss and seven cycling groups, with cell ownership. Reference checks are sparse; define a capacity EOL and handle cells not crossing it rather than calling last observation failure. |
| CALCE CS2 | 4 | 4 | 4 | 2 | 14 | Cell/protocol partitions and capacity fade; mixed partial/full cycles require a new EOL and cycle-feature contract. Redistribution terms need clarification. |
| Scania Component X | 3 | 5 | 4 | 2 | 14 | Real truck histories and specifications, but censoring and repair proxies; official validation/test outcomes are classes, not exact RUL. Survival/cost evaluation is a better next task. |
| MetroPT-3 | 2 | 1 | 5 | 2 | 10 | Excellent real compressor signals, but one train/APU is not five independent client machines. Splitting months into clients would create artificial ownership. |

### Evidence, licensing, size and download access

Source pages were checked directly. Remote HTTP HEAD checks are retained in
[`dataset_access.json`](../results/ncmapss/dataset_access.json). HEAD success
establishes reachability, not archive integrity or permission beyond published
terms. Only the primary data were fully downloaded and CRC-checked. Raw data
stay outside git under `~/fedpdm-dataset-study/data` on pcubuntu.

| Dataset | Verified public source / download | Terms | Storage and pcubuntu access |
|---|---|---|---|
| N-CMAPSS | [NASA item 17](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/); [listed ZIP](https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip); [reference-loader mirror](https://github.com/mohyunho/N-CMAPSS_DL) | Dataset **CC0 1.0**, explicitly stated in the [authors' descriptor](https://www.mdpi.com/2306-5729/6/1/5); article license is separate. Cite Arias Chao et al. (2021). | Listed S3 ZIP returns **403**. Reference README links a public [Drive folder](https://drive.google.com/drive/folders/1HtnDBGhMoAe53hl3t1XeCO9Z8IKd3-Q-), containing `17. Turbofan Engine Degradation Simulation Data Set-2/data_set.zip`, file ID `1X9pHm2E3U0bZZbXIhJubVGSL3rtzqFkn`. **15,840,929,269 bytes** downloaded; the seven selected HDF5 files occupy **20,632,754,376 bytes**. SHA-256 and individual file sizes are in `host.json` and raw runs. This mirror is third party; no authoritative original SHA-256 was available for comparison. |
| XJTU-SY | [Provider description and original download links](https://biaowang.tech/xjtu-sy-bearing-datasets/); [maintained reader documenting its mirror](https://github.com/tilman151/rul-datasets/blob/master/rul_datasets/reader/xjtu_sy.py); [mirror ZIP](https://kr0k0tsch.de/rul-datasets/XJTU-SY.zip) | Provider explicitly permits prognostic validation and requests Wang et al. (2020) citation. No standardized CC/SPDX license is stated there; do not infer one from a reader's software license. | Mirror HEAD **200**, **5,448,862,369 bytes**. Original links include Drive, Dropbox, MediaFire, MEGA and Baidu; the reader's mirror is convenient for unattended fetching but not a provider checksum. |
| NASA randomized batteries | [NASA item 11](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/); NASA-authored [Zenodo release, DOI 10.5281/zenodo.15277374](https://zenodo.org/records/15277374) | **CC BY 4.0** on this release. Cite Bole, Kulkarni and Daigle (2014), retain version attribution. | Seven ZIPs, catalogue total **1.1 GB**. Representative [part 4 ZIP](https://zenodo.org/records/15277374/files/4.%20RW_Skewed_High_40C_DataSet_2Post.zip?download=1): **59,243,451 bytes**, HEAD **200** from pcubuntu. Other files are listed with sizes and MD5s on the record. |
| CALCE CS2 | [Provider, CS2 experiment descriptions and 15 per-cell archives](https://calce.umd.edu/battery-data); e.g. [CS2_8.zip](https://web.calce.umd.edu/batteries/data/CS2_8.zip) | Provider offers open research access and requests the corresponding CALCE citations; no standardized redistribution license is stated on the page. | CS2_8 is **4,350,594 bytes**, HEAD **200**. All 15 listed CS2 archives returned HEAD **200**, totaling **1,327,516,646 bytes**; per-cell sizes are recorded. XLS/TXT parsing and heterogeneous cycle semantics remain work. |
| Scania Component X | [Version 3 catalogue, DOI 10.5878/bnh5-ka77](https://researchdata.se/en/catalogue/dataset/2024-34); [training readouts](https://api.researchdata.se/dataset/2024-34/3/file/data/train_operational_readouts.csv) | **CC BY 4.0**; cite Lindgren et al. dataset and Kharazian et al. descriptor. | Catalogue **1.54 GiB**, 11 files including documentation. Training readouts **1,219,209,878 bytes**, redirect then HEAD **200**. Existing adapter handles CSV schema and preserves censoring. |
| MetroPT-3 | [UCI, DOI 10.24432/C5VW3R](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset); [ZIP](https://archive.ics.uci.edu/static/public/791/metropt%2B3%2Bdataset.zip) | **CC BY 4.0**, cite Davari et al. | Catalogue **208.3 MB** including documentation, CSV **208.2 MB**. ZIP HEAD **200**; server omits Content-Length. |

NASA's classic four-cell B0005/6/7/18 example does not by itself meet the
requested client count, so the larger randomized-usage release is shortlisted.
Its seven groups / 28 cells and nonuniform aging protocols are documented in
[Bockrath et al. (2023), section 2](https://zenodo.org/record/8135793).
CALCE's linked CS2 protocols include 0.5C, 1C, varying current and partial
cycling; aggregation across these requires care.

The shortlist deliberately includes the existing Scania recommendation rather
than repeating its adapter implementation. NASA's PHM2008 entry says test RUL
is unrevealed and direct access unavailable; PHM2010 uses cutter-wear data and
would need a different target definition. Neither is used as an interchangeable
RUL baseline. See the [NASA repository descriptions](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

## Primary experiment contract (fixed before inspecting model results)

- Use **all of DS01–DS07**, one source subset per simulated client. This is
  non-IID by source damage/operating distributions, not seven actual airlines.
  Preserve official development versus test source units and record exact IDs.
  DS08a–e are a separate multifile extension outside this fixed seven-client
  study; no DS08 model result was inspected to make that decision.
- Extend the existing N-CMAPSS adapter with `cycle_mean=True`: sum every
  high-rate reading and divide by counts per unit/flight across chunk boundaries.
  No row stride, endpoint loss, or within-flight labels as features. The four W
  conditions and fourteen measured X_s channels enter the existing flexible CNN;
  virtual sensors, health parameters, unit/cycle IDs and health-state flags do not.
  This is 22,369 parameters / 89,476 float32 weight bytes and a 2,160-byte
  input window; these calculated sizes are not Raspberry Pi RAM/latency measurements.
- Post-flight prediction uses the last **30 complete flights**. Fit global
  min/max on development telemetry only, clip transformed values to [-5,5],
  then use the existing fleet window/sanitizer path. Constant channels inherit
  that path's zero fallback. Mean aggregation may discard useful transients;
  this is a deliberate edge/storage tradeoff, not validated optimal processing.
- Predict provided RUL in flight cycles capped at **125**. Evaluate **all** test
  windows, including failure, rather than only the final zero-RUL endpoint.
  This differs from archived C-MAPSS's one truncated endpoint per engine.
  Overlapping windows are correlated; seed SD is training variation, not a
  confidence interval over independent machines.
- Reuse `experiments/reproduce.py` training, FedAvg sample weighting, FedProx
  (`mu=.01`), asymmetric objective, RMSE and NASA score verbatim. The runner is
  hash-locked by repository audits, so the new entry point scopes a model-factory
  substitution to the already merged flexible CNN; it does not edit the runner.
  Window 30, Conv32/64–FC32 model, Adam .001, batch 128; centralized/local-only
  10 epochs; federation 5 rounds × 2 local epochs; all seven clients every round.
  Thus methods see the same total window presentations; Adam reset behavior
  remains that of the archived runner. No hyperparameter search on either dataset.
- Five paired seeds **42, 100, 2024, 7, 777**, same initialization per seed and
  method. Report pooled window RMSE/NASA sum and each subset client's metrics,
  means and sample SDs. Include a training-label-mean constant predictor to expose
  task difficulty. All five seeds are retained regardless of outcome.
- Run a deterministic PyTorch simulation **on pcubuntu**, as in the reproducible
  C-MAPSS suite. This measures algorithms, not Pi training, Flower transport,
  TLS cost or service-bay scheduling. The data representation is compatible with
  the fleet model/window contract, but neither a service-bay benefit nor a
  physical seven-device federation is claimed.

XJTU-SY is the fallback if N-CMAPSS cannot be acquired or validated, with
horizontal/vertical accelerometer features computed causally per recording.
The provider specifies 25.6 kHz, 32,768 samples every minute, five bearings for
each of three speed/load settings. A fallback study must predeclare held-out
bearings before windows, use minute RUL, and report burst-feature extraction
cost. It cannot inherit flight-cycle error magnitudes or create artificial
independent clients from overlapping vibration windows.
