"""Replay test: recompute reported per-split test metrics from the fitted models, without refitting.

For a fixed sample of outer splits, predicts the test compounds of each split with the saved
20-member ensemble (KRR, SISSO 2D and 3D; D1 and D2) and compares MAE, RMSE, R2 and MaxAE with the
reported per-split tables. Needs the fitted models: run fetch_models.py first, otherwise the test
is skipped.
Usage: python3 tests/test_replay.py            (from the repository root)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / 'leakage_free_ensemble_models/rerun_cuag_d_corrected'
LEVELS = (0, 4, 8)            # AtomF, Rec4 (the detailed level), Rec8
SPLITS = (0, 1, 75, 149)      # fixed in advance, not chosen by their errors
TOLERANCE = 1e-9              # eV/atom; the recorded replays differ by at most 1e-12

sys.path.insert(0, str(CAMPAIGN / 'code'))


def metrics(y, prediction):
    error = prediction - y
    return dict(MAE=np.mean(np.abs(error)), RMSE=np.sqrt(np.mean(error ** 2)),
                R2=1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2), MaxAE=np.max(np.abs(error)))


def cases():
    for dataset in ('D1', 'D2'):
        for level in LEVELS:
            yield dataset, 'KRR', None, CAMPAIGN / dataset / 'models/main' / f'level_{level:02d}.h5', level
            for dimension in (2, 3):
                yield dataset, 'SISSO', dimension, CAMPAIGN / dataset / 'models/SISSO' / f'level_{level:02d}.h5', level


def main():
    missing = [str(p.relative_to(ROOT)) for *_, p, _ in cases() if not p.is_file()]
    if missing:
        print(f'SKIP replay: {len(missing)} model files missing (first: {missing[0]}); run fetch_models.py first')
        return
    import rpi_common as c
    import rpi_models as models
    partitions = c.protocol()['partitions']
    reported = {('KRR', d): pd.read_csv(CAMPAIGN / d / 'results/KRR_MAIN_PER_SPLIT_METRICS.csv') for d in ('D1', 'D2')}
    reported.update({('SISSO', d): pd.read_csv(CAMPAIGN / d / 'results/SISSO_PER_SPLIT_METRICS.csv') for d in ('D1', 'D2')})
    failures, checked = [], 0
    for dataset, method, dimension, package, level in cases():
        X, y = c.data(dataset, 'main', level)
        table = reported[method, dataset]
        for split in SPLITS:
            test = partitions[dataset][split]['test_compounds']
            query = X.loc[test]
            if method == 'KRR':
                prediction = models.predict_krr(package, split, query)[0]
            else:
                prediction = models.predict_sisso(package, dimension, split, query)[0]
            got = metrics(y.loc[test].to_numpy(), np.asarray(prediction))
            row = table.query('level == @level and split == @split and partition == "test"')
            if dimension is not None:
                row = row.query('dimension == @dimension')
            if len(row) != 1:
                failures.append(f'{dataset} {method} level {level} split {split}: {len(row)} reported rows')
                continue
            for name, value in got.items():
                if abs(value - row[name].iloc[0]) > TOLERANCE:
                    failures.append(f'{dataset} {method}{dimension or ""} level {level} split {split} {name}: '
                                    f'{value:.12g} vs reported {row[name].iloc[0]:.12g}')
            checked += 1
    if failures:
        sys.exit('FAIL replay:\n' + '\n'.join(failures))
    print(f'PASS replay: {checked} ensembles reproduce the reported test metrics within {TOLERANCE} eV/atom')


if __name__ == '__main__':
    main()
