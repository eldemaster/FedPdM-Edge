"""Synthetic HDF5 tests; no real dataset or network required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import h5py
except ImportError:
    h5py = None
import numpy as np
import torch

from experiments.ncmapss_benchmark import SUBSETS, load_fleets, prepare, synthetic_files
from experiments.reproduce import CNN
from vehicle_datasets import NCMAPSSAdapter, build_flexible_cnn


class NCMAPSSBenchmarkTests(unittest.TestCase):
    @unittest.skipIf(h5py is None, 'optional h5py is required for HDF5 fixtures')
    def test_exact_chunk_reduction_and_natural_partitions(self):
        with TemporaryDirectory() as directory:
            synthetic_files(directory)
            path = Path(directory) / 'N-CMAPSS_DS01.h5'
            # Unequal chunk fragments of a flight must be weighted by row count.
            with h5py.File(path, 'r+') as h:
                h['X_s_dev'][0, 0] = 4.
                h['X_s_dev'][1, 0] = 8.
            a = NCMAPSSAdapter(path).load(cycle_mean=True, chunk_rows=3)
            b = NCMAPSSAdapter(path).load(cycle_mean=True, chunk_rows=17)
            for u in a.vehicles:
                np.testing.assert_allclose(a.vehicles[u], b.vehicles[u])
                self.assertEqual(len(a.vehicles[u]), 45)
            self.assertEqual(a.vehicles[sorted(a.vehicles)[0]]['X_s:s0'].iloc[0], 6.)
            train, test, _ = load_fleets(directory, chunk_rows=3)
            tr, te, split, test_split, details = prepare(train, test)
            self.assertEqual(len(split), 7)
            self.assertEqual(len({u for group in split for u in group}), len(tr))
            self.assertEqual(len({u for group in test_split for u in group}), len(te))
            self.assertFalse(set(tr) & set(te))
            self.assertEqual(list(details['clients'][0]), list(SUBSETS))
            for x, y in [*tr.values(), *te.values()]:
                self.assertEqual(x.shape[1:], (30, 18))
                np.testing.assert_array_equal(y, np.arange(15, -1, -1))
            self.assertFalse(any(c.startswith(('T:', 'X_v:')) for c in train.feature_cols))
            # Test telemetry cannot change the training-fitted scaler or arrays.
            for f in test.vehicles.values():
                f[test.feature_cols] = 1e9
            tr2, _, _, _, details2 = prepare(train, test)
            self.assertEqual(details['scaler_min'], details2['scaler_min'])
            for u in tr:
                np.testing.assert_array_equal(tr[u][0], tr2[u][0])
            with self.assertRaisesRegex(ValueError, 'row_stride'):
                NCMAPSSAdapter(path).load(cycle_mean=True, row_stride=2)
            # Same source unit in dev/test must fail even though IDs include split.
            with h5py.File(path, 'r+') as h:
                a = h['A_test'][:]
                a[:, 0] = 1
                h['A_test'][:] = a
            with self.assertRaisesRegex(ValueError, 'overlap'):
                load_fleets(directory)

    def test_default_cnn_remains_identical_and_18_channels_train(self):
        torch.manual_seed(7)
        default = CNN()
        torch.manual_seed(7)
        explicit = build_flexible_cnn(17, 30)
        for a, b in zip(default.parameters(), explicit.parameters()):
            torch.testing.assert_close(a, b)
        sample = torch.randn(2, 30, 17)
        torch.testing.assert_close(default(sample), explicit(sample))
        model = build_flexible_cnn(18, 30)
        output = model(torch.zeros(2, 30, 18))
        self.assertEqual(output.shape, (2,))
        output.square().mean().backward()
        self.assertIsNotNone(model.conv1.weight.grad)


if __name__ == '__main__':
    unittest.main()
