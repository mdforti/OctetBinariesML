import json, sys, numpy as np, pandas as pd
res = json.load(open(sys.argv[1])); F = pd.read_csv(sys.argv[2], index_col=0)
def feats(an_rs, bn_rs, an_zb, bn_zb):
    out = {}
    for name, rs, zb in (('a', an_rs, an_zb), ('b', bn_rs, bn_zb)):
        rs, zb = np.asarray(rs), np.asarray(zb)
        for stat, f in (('ave', np.mean), ('max', np.max), ('min', np.min)):
            r, z = f(rs, axis=0), f(zb, axis=0)
            for n in range(r.size):
                out[f'Diff_RS_ZB_{name}_{n}_{stat}'] = r[n] - z[n]
                out[f'Ratio_RS_ZB_{name}_{n}_{stat}'] = r[n] / z[n] if z[n] != 0 else np.nan
    return pd.Series(out)
cols = F.columns; sd = F.std(ddof=0); rows = []
for c in sorted({k.rsplit('_', 1)[0] for k in res}):
    R, Z = res[f'{c}_Rocksalts'], res[f'{c}_Zincblends']
    o = feats(R['an_orig'], R['bn_orig'], Z['an_orig'], Z['bn_orig'])[cols]
    x = feats(R['an_fix'], R['bn_fix'], Z['an_fix'], Z['bn_fix'])[cols]
    rep = (o - F.loc[c]).abs().max()
    z = ((x - o).abs() / sd)
    rows.append(dict(compound=c, reproduce_max_abs=rep,
                     median_shift_sd=z.median(), max_shift_sd=z.max(), n_shift_gt_0p5sd=int((z > .5).sum()),
                     n_shift_gt_1sd=int((z > 1).sum()), worst=z.idxmax()))
    for lvl in (1,2,3,4,6,8):
        k=[cc for cc in cols if int(cc.split('_')[4])<lvl]
        rows[-1][f'max_sd_Rec{lvl}']=z[k].max()
T = pd.DataFrame(rows).set_index('compound'); pd.set_option('display.width', 250)
print(T.round(3)); T.to_csv(sys.argv[3])
