#!/usr/bin/env python3
"""N-CMAPSS DS01..DS07 adapter bridge to reproduce.py's unchanged optimizers.

Data remain external. Each source subset is one natural, disjoint client;
its official test units evaluate that client's local model. All post-flight
windows are evaluated, not only the zero-RUL failure endpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vehicle_datasets import NCMAPSSAdapter, VehicleFleetDataset, build_flexible_cnn
from experiments import reproduce as core

SUBSETS = tuple(f'DS{i:02d}' for i in range(1, 8))
METHODS = ('centralized', 'local_only', 'fedavg', 'fedprox', 'federated_asymmetric')


def load_fleets(directory, subsets=SUBSETS, chunk_rows=100_000):
    """Use the merged adapter; subset clients own complete source units."""
    fleets, manifest, features = [], {}, None
    for split in ('dev', 'test'):
        vehicles, metadata = {}, {}
        for subset in subsets:
            paths = [p for p in Path(directory).glob('*.h5')
                     if p.stem == f'N-CMAPSS_{subset}' or p.stem.startswith(f'N-CMAPSS_{subset}-')]
            if len(paths) != 1:
                raise ValueError(f'{subset}: expected exactly one HDF5 file, found {paths}')
            path = paths[0]
            fleet = NCMAPSSAdapter(path).load(split=split, cycle_mean=True, chunk_rows=chunk_rows)
            if features is not None and fleet.feature_cols != features:
                raise ValueError('all clients must have identical ordered sensor schemas')
            features = fleet.feature_cols
            for unit, info in fleet.metadata.items():
                info['subset'] = subset
                # Split-independent identity prevents source-unit leakage.
                info['identity'] = f'{subset}-U{info["source_unit"]:03d}'
            vehicles.update(fleet.vehicles)
            metadata.update(fleet.metadata)
            if split == 'dev':
                with path.open('rb') as source:
                    digest = hashlib.file_digest(source, 'sha256').hexdigest()
                manifest[subset] = {'filename': path.name, 'bytes': path.stat().st_size, 'sha256': digest}
        fleets.append(VehicleFleetDataset('N-CMAPSS', vehicles, features, [], metadata))
    train, test = fleets
    if {m['identity'] for m in train.metadata.values()} & {m['identity'] for m in test.metadata.values()}:
        raise ValueError('development/test source units overlap')
    return train, test, manifest


def prepare(train, test, quick=False):
    """Training-only min/max; disjoint unit windows; source flight-cycle RUL."""
    if train.feature_cols != test.feature_cols:
        raise ValueError('development/test feature schemas differ')
    columns = train.feature_cols
    joined = pd.concat([f[columns] for f in train.vehicles.values()], ignore_index=True)
    lo, span = joined.min(), joined.max() - joined.min()
    data, groups, details = [], [], []
    for fleet in (train, test):
        scaled = {u: f.copy() for u, f in fleet.vehicles.items()}
        for f in scaled.values():
            f[columns] = ((f[columns] - lo) / (span + 1e-7)).clip(-5, 5)
        normalized = VehicleFleetDataset(fleet.name, scaled, columns, [], fleet.metadata)
        arrays = {}
        for unit in sorted(scaled):
            x, y = normalized.windows([unit], seq_len=core.WINDOW, max_rul=core.CAP)
            if not len(y):
                raise ValueError(f'{unit}: fewer than {core.WINDOW} flights')
            if quick:
                indices = np.linspace(0, len(y) - 1, min(16, len(y)), dtype=int)
                x, y = x[indices], y[indices]
            arrays[unit] = (x, y)
        partition = normalized.partition_by('subset')
        if list(partition) != list(SUBSETS):
            raise ValueError('benchmark requires all seven DS01..DS07 clients')
        data.append(arrays)
        groups.append(list(partition.values()))
        details.append({s: {'units': ids,
                            'flight_classes': sorted({fleet.metadata[u]['Fc'] for u in ids}),
                            'windows': sum(len(arrays[u][1]) for u in ids)}
                        for s, ids in partition.items()})
    return *data, *groups, {'clients': details, 'scaler_min': lo.to_dict(), 'scaler_span': span.to_dict()}


def synthetic_files(directory):
    """Explicitly synthetic official-schema fixtures, used only by --quick."""
    import h5py
    for sid, subset in enumerate(SUBSETS):
        with h5py.File(Path(directory) / f'N-CMAPSS_{subset}.h5', 'w') as h:
            h['W_var'] = np.array(['alt', 'Mach', 'TRA', 'T2'], dtype='S')
            h['X_s_var'] = np.array([f's{i}' for i in range(14)], dtype='S')
            h['X_v_var'] = np.array(['virtual'], dtype='S')
            h['T_var'] = np.array(['health_truth'], dtype='S')
            h['A_var'] = np.array(['unit', 'cycle', 'Fc', 'hs'], dtype='S')
            for split, units in (('dev', [1, 2]), ('test', [3])):
                a = np.array([[u, c, sid % 3 + 1, int(c < 20)]
                              for u in units for c in range(1, 46) for _ in range(2)])
                c = a[:, 1:2]
                h[f'A_{split}'] = a
                h[f'Y_{split}'] = 45 - c
                h[f'W_{split}'] = np.tile(c * .01, (1, 4))
                h[f'X_s_{split}'] = np.tile(c * .02 + sid, (1, 14))
                h[f'X_v_{split}'] = c * 999
                h[f'T_{split}'] = 45 - c


def summarize(out):
    runs = [json.loads(p.read_text()) for p in sorted(out.glob('seed*.json'))]
    rows = []
    for method in METHODS:
        for scope in ('global', *SUBSETS):
            for metric in ('rmse', 'nasa'):
                values = [(r[method]['global'] if scope == 'global' else
                           r[method]['clients'][SUBSETS.index(scope)])[metric] for r in runs]
                rows.append(dict(method=method, scope=scope, metric=metric, n=len(values),
                                 mean=float(np.mean(values)),
                                 std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.))
    pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)


def constant_metrics(train_data, test_data, split, test_split):
    """Training-label-only controls expose task difficulty without test tuning."""
    def score(train_units, test_units):
        value = float(np.concatenate([train_data[u][1] for u in train_units]).mean())
        y = np.concatenate([test_data[u][1] for u in test_units])
        return {'prediction': value, 'rmse': float(np.sqrt(np.mean((y-value)**2))),
                'nasa': core.nasa(y, np.full_like(y, value)), 'n': len(y)}
    return {'global': score(sorted(train_data), sorted(test_data)),
            'clients': [score(a, b) for a, b in zip(split, test_split)]}


def run(directory, out, quick, synthetic=False):
    started = time.perf_counter()
    train, test, sources = load_fleets(directory)
    tr, te, split, test_split, preparation = prepare(train, test, quick)
    loading_seconds = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    seeds = (42,) if quick else core.SEEDS
    protocol = dict(window=core.WINDOW, rul_cap=core.CAP, rul_unit='flight cycles',
                    aggregation='all-reading post-flight mean; no striding',
                    evaluation='all 30-flight windows of official held-out units',
                    clients='DS01..DS07 subsets; complete disjoint source units',
                    rounds=5, local_epochs=2, central_epochs=10, local_only_epochs=10,
                    batch_size=128, lr=.001, proximal_mu=.01, threads=1,
                    tuning='none; unchanged reproduce.py hyperparameters',
                    simulation=True, mtls=False, synthetic=synthetic)
    for seed in seeds:
        result = dict(dataset='N-CMAPSS DS01..DS07', seed=seed, quick=quick,
                      synthetic=synthetic,
                      protocol=protocol, sources=sources, preparation=preparation,
                      constant_baseline=constant_metrics(tr, te, split, test_split),
                      loading_seconds=loading_seconds,
                      environment=dict(host=platform.node(), platform=platform.platform(),
                                       python=platform.python_version(), torch=torch.__version__,
                                       numpy=np.__version__, pandas=pd.__version__))
        for name in METHODS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            start = time.perf_counter()
            # Scoped model-factory substitution keeps the archived, hash-locked
            # C-MAPSS runner byte-identical. Training and scoring are reused.
            factory = partial(build_flexible_cnn, len(train.feature_cols), core.WINDOW)
            with patch.object(core, 'CNN', factory):
                result[name] = core.run_variant(name, tr, te, split, test_split, seed)
            result[name]['elapsed_seconds'] = time.perf_counter() - start
            print(seed, name, result[name]['global'], flush=True)
        (out / f'seed{seed}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        summarize(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='external directory with DS01..DS07 HDF5 files')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/ncmapss')
    parser.add_argument('--quick', action='store_true', help='one seed, bounded windows; synthetic if no data')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.data and not args.quick:
        parser.error('--data is required except for the synthetic --quick smoke')
    out = args.out / 'smoke' if args.quick else args.out
    if args.data:
        run(args.data, out, args.quick)
    else:
        with tempfile.TemporaryDirectory() as directory:
            synthetic_files(directory)
            run(directory, out, True, synthetic=True)


if __name__ == '__main__':
    main()
