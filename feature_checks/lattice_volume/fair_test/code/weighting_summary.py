import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path(sys.argv[1]); rows = []
W = ['C', 'F', 'equal', 'inv_val_mse', 'inv_val_rmse', 'inv_val_mae']
for ds in ('D1', 'D2'):
    for lev in range(9):
        acc = {w: [] for w in W}
        for f in sorted((R / ds / 'results' / f'level_{lev:02d}').glob('split_*/predictions.csv')):
            d = pd.read_csv(f); t = d[d.partition == 'test']; y = t.reference_eV; ss = ((y - y.mean()) ** 2).sum()
            for w in W:
                e = t[f'prediction_{w}_eV'] - y; acc[w].append((np.sqrt((e ** 2).mean()), 1 - (e ** 2).sum() / ss))
        for w in W:
            a = np.array(acc[w]); rows.append(dict(ds=ds, level=lev, weighting=w, n=len(a), rmse=a[:, 0].mean(), failed=int((a[:, 1] < 0).sum())))
T = pd.DataFrame(rows); T.to_csv(sys.argv[2], index=False)
for k in ('rmse', 'failed'):
    print(k); print(T.pivot_table(index=['ds', 'level'], columns='weighting', values=k)[W].round(4).to_string())
print('n', T.n.min())
