import sys, numpy as np, pandas as pd
from pathlib import Path
R = Path(sys.argv[1]); rows = []
for v in ('base', 'C', 'V', 'VC', 'G', 'Gn'):
    for ds in ('D1', 'D2'):
        for lev in range(9):
            r = []
            for f in sorted((R / v / ds / 'results' / f'level_{lev:02d}').glob('split_*/predictions.csv')):
                d = pd.read_csv(f); t = d[d.partition == 'test']; e = t.prediction_C_eV - t.reference_eV
                ss = ((t.reference_eV - t.reference_eV.mean()) ** 2).sum()
                r.append((np.sqrt((e ** 2).mean()), np.abs(e).mean(), 1 - (e ** 2).sum() / ss))
            if r:
                a = np.array(r); rows.append(dict(variant=v, ds=ds, level=lev, n=len(a), rmse=a[:, 0].mean(), rmse_med=np.median(a[:, 0]),
                                                  mae=a[:, 1].mean(), failed=int((a[:, 2] < 0).sum())))
T = pd.DataFrame(rows); T.to_csv(R.parent / 'FAIR_SUMMARY.csv', index=False)
for k in ('n', 'rmse', 'rmse_med', 'failed'):
    print(k); print(T.pivot_table(index=['ds', 'level'], columns='variant', values=k)[[c for c in ('base', 'C', 'V', 'VC', 'G', 'Gn') if c in T.variant.unique()]].round(4).to_string())
