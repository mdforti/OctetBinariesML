"""Regression checks for complete, finite HDF5 ensemble verification."""
from pathlib import Path
import importlib.util
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd

_source = Path(__file__).with_name('h5store.py')
if Path(__file__).with_name('h5store_fixed.py').exists():
    _source = Path(__file__).with_name('h5store_fixed.py')
_spec = importlib.util.spec_from_file_location('h5store_under_test', _source)
store = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = store
_spec.loader.exec_module(store)


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='octet_h5store_test_')
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'level_00.h5'
        self.X = pd.DataFrame({'x': [np.nan]}, index=['NaCl'])

    def fixture(self, splits=150, members=0, vector_weights=False):
        with store.Level(self.path, 'w') as level:
            level.h5.attrs['schema'] = store.SCHEMA
            level.write_bytes('results/level_00/record.txt', b'original bytes\n')
            for sp in range(splits):
                g = level.h5.create_group(f'splits/split_{sp:03d}')
                pg = g.create_group('predictions')
                pg.attrs['columns'] = ['compound', 'partition', 'reference_eV', 'prediction_eV']
                for k, v in [('compound', 'NaCl'), ('partition', 'test')]:
                    pg.create_dataset(k, data=[v], dtype=store.STR)
                pg['reference_eV'] = [0.25]
                pg['prediction_eV'] = [0.0]
                d = g.create_group('details')
                d['components'] = np.zeros((1, 20))
                d['weights'] = np.full(20 if vector_weights else (1, 20), 0.05)
                for j in range(members):
                    mg = g.create_group(f'members/member_{j:02d}')
                    mg.create_dataset('features', data=['x'], dtype=store.STR)
                    mg['X_fit'] = [[1.0]]
                    mg['dual_coef'] = [0.0]
                    mg['imputer_statistics'] = [2.0]
                    mg.attrs.update(kernel='linear', alpha=1.0, gamma='none', degree=3.0, coef0=1.0)

    def verify(self, **kwargs):
        return store.verify_level(self.path, Path(self.tmp.name), 'D1', self.X, **kwargs)

    def edit(self, key, value):
        with h5py.File(self.path, 'a') as h:
            h[key][...] = value

    def test_complete_results_only_and_vector_weights(self):
        self.fixture(vector_weights=True)
        result = self.verify()
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['components_only_splits'], 150)

    def test_incomplete_campaign_is_rejected(self):
        self.fixture(splits=1)
        self.assertFalse(self.verify()['ok'])

    def test_nonfinite_components_are_rejected(self):
        self.fixture()
        self.edit('splits/split_000/details/components', np.nan)
        self.assertFalse(self.verify()['ok'])

    def test_nonfinite_saved_prediction_is_rejected(self):
        self.fixture()
        self.edit('splits/split_000/predictions/prediction_eV', np.nan)
        self.assertFalse(self.verify()['ok'])

    def test_nonfinite_weights_are_rejected(self):
        self.fixture()
        self.edit('splits/split_000/details/weights', np.inf)
        self.assertFalse(self.verify()['ok'])

    def test_partial_model_group_is_rejected(self):
        self.fixture(splits=1, members=1)
        self.assertFalse(self.verify(expected_splits=1)['ok'])

    def test_missing_weights_are_rejected(self):
        self.fixture(splits=1)
        with h5py.File(self.path, 'a') as h:
            del h['splits/split_000/details/weights']
        self.assertFalse(self.verify(expected_splits=1)['ok'])

    def test_prediction_mismatch_is_rejected(self):
        self.fixture(splits=1)
        self.edit('splits/split_000/predictions/prediction_eV', 1.0)
        self.assertFalse(self.verify(expected_splits=1)['ok'])

    def test_original_byte_corruption_is_rejected(self):
        self.fixture(splits=1)
        self.edit('files/results/level_00/record.txt', 0)
        self.assertFalse(self.verify(expected_splits=1)['ok'])

    def test_complete_models_replay_and_original_bytes_restore(self):
        self.fixture(splits=1, members=20)
        with h5py.File(self.path, 'a') as h:
            for j in range(20):
                h[f'splits/split_000/members/member_{j:02d}/dual_coef'][...] = (j + 1) / 100
            components = np.arange(1, 21, dtype=float)[None, :] / 50
            h['splits/split_000/details/components'][...] = components
            h['splits/split_000/predictions/prediction_eV'][...] = (components * 0.05).sum(1)
        result = self.verify(expected_splits=1)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['members'], 20)
        with store.Level(self.path) as level:
            target = Path(self.tmp.name) / 'restored'
            self.assertEqual(level.unpack(target), 1)
        self.assertEqual((target / 'results/level_00/record.txt').read_bytes(), b'original bytes\n')


if __name__ == '__main__':
    unittest.main()
