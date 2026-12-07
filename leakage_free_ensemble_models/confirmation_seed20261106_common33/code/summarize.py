"""Summarize the common33 confirmation run: test metrics per dataset, level and weighting over the 150 new splits."""
import glob, numpy as np, pandas as pd, sys
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
W = {'C': 'final (compound-dependent)', 'F': 'fixed 70/30', 'equal': 'equal (bagging)',
     'inv_val_mse': '1/val MSE', 'inv_val_rmse': '1/val RMSE', 'inv_val_mae': '1/val MAE'}
rows = []


def prediction_tables():
    """(dataset, level, split, table) for every split: loose files if present, else the HDF5 archives
    D?/archive/level_XX.h5 that hold them since 5cc476b536 (read in place, nothing is unpacked)."""
    import io, re
    loose = sorted(glob.glob(str(root / 'D?/results/level_*/split_*/predictions.csv')))
    if loose:
        for f in loose:
            yield f.split('/')[-5], int(f.split('/')[-3][6:]), int(f.split('/')[-2][6:]), pd.read_csv(f)
        return
    import h5py
    for package in sorted(glob.glob(str(root / 'D?/archive/level_*.h5'))):
        ds = Path(package).parts[-3]
        with h5py.File(package, 'r') as h5:
            names = []
            h5['files'].visit(lambda n: names.append(n) if n.endswith('/predictions.csv') else None)
            for name in sorted(names):
                m = re.search(r'level_(\d+)/split_(\d+)/predictions.csv$', name)
                yield ds, int(m.group(1)), int(m.group(2)), pd.read_csv(io.BytesIO(h5['files'][name][()].tobytes()))


for ds, lev, sp, p in prediction_tables():
    for part in ['train', 'test']:
        t = p[p.partition == part]; y = t.reference_eV.to_numpy()
        for k, name in W.items():
            e = t[f'prediction_{k}_eV'].to_numpy() - y
            rows.append(dict(dataset=ds, level=lev, split=sp, partition=part, weighting=name,
                             RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(np.abs(e)), MaxAE=np.max(np.abs(e)),
                             R2=1 - np.sum(e**2) / np.sum((y - y.mean())**2)))
per = pd.DataFrame(rows); per.to_csv(root / 'PER_SPLIT_METRICS_common33.csv', index=False)
g = per.groupby(['dataset', 'level', 'partition', 'weighting'])
s = g.agg(splits=('RMSE', 'size'), RMSE_mean=('RMSE', 'mean'), RMSE_std=('RMSE', lambda v: np.std(v)),
          MAE_mean=('MAE', 'mean'), R2_mean=('R2', 'mean'), maximum_split_MAE=('MAE', 'max'),
          negative_R2_splits=('R2', lambda v: int((v < 0).sum()))).reset_index()
s.to_csv(root / 'SUMMARY_common33.csv', index=False)
pd.set_option('display.width', 220)
for ds in ['D1', 'D2']:
    t = s[(s.dataset == ds) & (s.partition == 'test')]
    tab = t.pivot(index='weighting', columns='level', values='RMSE_mean').round(3)
    tab['failed'] = t.groupby('weighting').negative_R2_splits.sum()
    print(ds, '(test RMSE, eV/atom; failed = negative-R2 splits out of 1,350)'); print(tab.to_string()); print()
