#!/usr/bin/env python3
"""Audit source RUL labels after flight windowing; never train or tune models."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit_labels(directory):
    import h5py
    result = {}
    for path in sorted(Path(directory).glob('*.h5')):
        info = {}
        with h5py.File(path) as handle:
            for split in ('dev', 'test'):
                flights = {}
                for start in range(0, len(handle[f'Y_{split}']), 100_000):
                    keys = handle[f'A_{split}'][start:start + 100_000, :2]
                    labels = handle[f'Y_{split}'][start:start + 100_000, 0]
                    changes = np.r_[0, np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1,
                                    len(labels)]
                    for left, right in zip(changes[:-1], changes[1:]):
                        key = tuple(map(int, keys[left]))
                        low, high = float(labels[left:right].min()), float(labels[left:right].max())
                        if key in flights:
                            low, high = min(low, flights[key][0]), max(high, flights[key][1])
                        flights[key] = low, high
                units = sorted({u for u, _ in flights})
                # One target per complete 30-flight window, as in the benchmark.
                targets = np.array([flights[(unit, cycle)][0] for unit in units
                                    for cycle in sorted(c for u, c in flights if u == unit)[29:]])
                info[split] = dict(
                    source_readings=len(handle[f'Y_{split}']), flights=len(flights), units=len(units),
                    windows=len(targets), target_min=float(targets.min()), target_max=float(targets.max()),
                    target_mean=float(targets.mean()), targets_above_cap=int((targets > 125).sum()),
                    flights_with_nonconstant_labels=sum(lo != hi for lo, hi in flights.values()))
        result[path.name] = info
    if not result:
        raise ValueError('no HDF5 files found')
    return dict(scope='Post-run source-label audit only; no retraining or tuning', subsets=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results/ncmapss/label_audit.json'))
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit_labels(args.data), indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
