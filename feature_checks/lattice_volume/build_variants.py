"""Build variant recursion-feature tables (same columns/rows as data/Diff_&_ratio_rec_coeff_wo.csv):
V  = ZB at equal nearest-neighbour distance; C = Cu/Ag d onsite fixed; VC = both.
Also feature shifts for the +-5 % lattice-constant sensitivity (R1.5)."""
import json, sys, os, numpy as np, pandas as pd
S, repo = sys.argv[1], sys.argv[2]
F = pd.read_csv(os.path.join(repo, 'data/Diff_&_ratio_rec_coeff_wo.csv'), index_col=0); cols = F.columns
vol = json.load(open(f'{S}/cuag/vol_results.json')); cu = json.load(open(f'{S}/cuag/cuag_results.json'))
cueq = json.load(open(f'{S}/cuag/cuag_eqnn.json'))
def feats(rs, zb):
    out = {}
    for i, name in enumerate('ab'):
        r_, z_ = np.asarray(rs[i]), np.asarray(zb[i])
        for stat, f in (('ave', np.mean), ('max', np.max), ('min', np.min)):
            r, z = f(r_, axis=0), f(z_, axis=0)
            for n in range(r.size):
                out[f'Diff_RS_ZB_{name}_{n}_{stat}'] = r[n] - z[n]
                out[f'Ratio_RS_ZB_{name}_{n}_{stat}'] = r[n] / z[n] if z[n] != 0 else np.nan
    return pd.Series(out)[cols]
cuag = [c for c in F.index if c.startswith(('Cu', 'Ag'))]
V = pd.DataFrame({c: feats(vol[c]['RS_orig'], vol[c]['ZB_eqNN']) for c in F.index}).T[cols]
C = F.copy()
for c in cuag:
    R, Z = cu[f'{c}_Rocksalts'], cu[f'{c}_Zincblends']
    C.loc[c] = feats((R['an_fix'], R['bn_fix']), (Z['an_fix'], Z['bn_fix'])).values
VC = V.copy()
for c in cuag:
    R = cu[f'{c}_Rocksalts']; VC.loc[c] = feats((R['an_fix'], R['bn_fix']), cueq[c]).values
O = pd.DataFrame({c: feats(vol[c]['RS_orig'], vol[c]['ZB_orig']) for c in F.index}).T[cols]
print('reproduction of original table, max |d|:', float((O - F).abs().max().max()))
sd = F.std(ddof=0)
def summ(X, name):
    z = (X - F).abs() / sd
    print(f'{name}: median shift {z.stack().median():.2f} SD, 90th pct {z.stack().quantile(.9):.2f}, max {z.max().max():.1f}; '
          f'features with median shift >0.5 SD: {(z.median() > .5).sum()}/{len(cols)}')
for name, X in (('V', V), ('C', C), ('VC', VC)):
    summ(X, name)
    d = os.path.join(S, 'volproxy', f'repo_{name}', 'data'); os.makedirs(d, exist_ok=True)
    X.to_csv(os.path.join(d, 'Diff_&_ratio_rec_coeff_wo.csv'))
    a = os.path.join(d, 'all_atomic_features.csv')
    if not os.path.exists(a): os.symlink(os.path.join(repo, 'data/all_atomic_features.csv'), a)
for tag in ('m5', 'p5'):
    X = pd.DataFrame({c: feats(vol[c][f'RS_{tag}'], vol[c][f'ZB_{tag}']) for c in F.index}).T[cols]
    summ(X, f'lattice {tag} (both structures)')
    # rank stability across compounds per feature
    rho = pd.Series({k: pd.Series(X[k]).corr(pd.Series(O[k]), method='spearman') for k in cols})
    print(f'   Spearman rank corr with original over 82 compounds: median {rho.median():.3f}, min {rho.min():.3f}')
