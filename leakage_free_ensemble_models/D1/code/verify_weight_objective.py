"""Check the saved weights against the declared diagonal-risk objective."""
from pathlib import Path
import argparse
import json
import numpy as np
import hdf5_ensemble as storage

ROOT = Path(__file__).resolve().parent.parent
DATASET = 'D1'


def verify():
    rng = np.random.default_rng(42561)
    competitors = rng.dirichlet(np.ones(20), size=5)
    queries = 0
    maximum = 0.
    key = 'calibrated_variance' if DATASET == 'D1' else 'calibrated_risk'
    for level in range(9):
        for split in range(150):
            path = ROOT/f'results/level_{level:02d}/split_{split:03d}/DETAILS.npz'
            with storage.load_npz(path) as data:
                risk, weights = data[key], data['weights']
            assert (risk > 0).all() and (weights > 0).all()
            np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=1e-12, atol=1e-12)
            objective = np.sum(risk*weights**2, axis=1)
            minimum = 1/np.sum(1/risk, axis=1)
            np.testing.assert_allclose(objective, minimum, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(2*risk*weights, np.repeat((2*minimum)[:, None], 20, axis=1), rtol=1e-12, atol=1e-12)
            assert np.all(objective <= np.sum(risk, axis=1)/400 + 1e-12)
            for competitor in competitors:
                assert np.all(objective <= np.sum(risk*competitor[None, :]**2, axis=1)+1e-12)
            maximum = max(maximum, float(np.max(abs(objective-minimum))))
            queries += len(risk)
    return dict(passed=True, dataset=DATASET, ensembles=1350, queries=queries,
                maximum_objective_roundoff=maximum,
                objective='min sum_j r_j(x)*w_j^2 subject to sum_j w_j=1,w_j>=0',
                limitation='The diagonal surrogate ignores cross-model error covariance and is not claimed to minimize true ensemble MSE.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('Use a new output path')
    result = verify()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
