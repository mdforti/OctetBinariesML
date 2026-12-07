"""Read the repository's original raw D1/D2 tables; no learned preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATASET = 'D2'
LEGACY_D2_EXCLUSIONS = ('BN', 'C2', 'LiBr', 'LiCl')


def load_dataset(dataset=DATASET, repo=REPO):
    repo = Path(repo)
    atomic = pd.read_csv(repo/'data/all_atomic_features.csv', index_col=0)
    recursion = pd.read_csv(repo/'data/Diff_&_ratio_rec_coeff_wo.csv', index_col=0)
    if not atomic.index.is_unique or not recursion.index.is_unique:
        raise ValueError('Compound IDs must be unique')
    if set(atomic.index) != set(recursion.index) or set(atomic.columns) & set(recursion.columns):
        raise ValueError('Raw descriptor tables do not align')
    frame = atomic.join(recursion)
    if dataset == 'D2':
        frame = frame.drop(index=list(LEGACY_D2_EXCLUSIONS))
    elif dataset != 'D1':
        raise ValueError('Expected D1 or D2')
    y = frame.pop('energy_diff').astype(float)
    X = frame.astype(float).replace([np.inf, -np.inf], np.nan)
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError('Nonfinite reference target')
    return X, y
