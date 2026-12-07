"""Full rerun of the FINAL protocol (SFS + common33 tuning + validation-calibrated weighting), optionally with the
corrected r_pi = |r_p(A)-r_s(A)| + |r_p(B)-r_s(B)| (Zunger; the data column has +r_s(B)). Derived from
../confirmation_seed20261106_common33/code/refit_common33.py; SFS exactly as D?/code/refit_ensemble.py --redo-sfs.

Original docstring of the parent driver:
Fresh-split confirmation with the FINAL method: common33 grid + validation-calibrated weighting.

Re-tunes and refits every member of the seed-20261106 confirmation run with the final protocol
of RK's package (paper_revision 39d72f39a3 and later), reusing each member's saved fitting-only
SFS feature list (SFS does not depend on the KRR grid: it uses a fixed polynomial scorer).
Per member, exactly as D?/code/refit_ensemble.py:
  GridSearchCV(KernelRidge(), KRR_GRID.json param_grid, neg MSE, ShuffleSplit(10, 0.2, rs=42))
  -> Pipeline(median SimpleImputer, passthrough, KernelRidge(best)) fitted on the member fitting set
  -> final_krr_weighting.prepare_member / calibrate_member on the member validation set.
Ensemble: C = final_krr_weighting.combine with risks = calibration_scale * kernel score;
          F = original fixed rule w_j ~ 1/(0.7*bestCV_MSE_j + 0.3*val_MSE_j + 1e-6);
          simple references: equal weights (bagging) and 1/val MSE, 1/val RMSE, 1/val MAE
          from each member's own validation errors (one weight per member).
No outer-test target enters selection, tuning, fitting, calibration or weighting.

Source formats (--source):
  confirmation  <SRC>/D?/results/level_XX/split_NNN/ENSEMBLE_SUMMARY.json  (seed 20261106)
  rk            <PKG>/D?/models/level_XX/split_NNN/ENSEMBLE.json           (seed 42; used as the gate:
                must reproduce RK's saved predictions.csv)

Usage: python refit_common33.py --pkg <leakage_free_ensemble_models> --source confirmation|rk
          --src <confirmation root> --out <campaign root> --jobs JOBLIST --lines A-B
       job-list line: "<dataset> <level> <split>"
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_n] = '1'
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, ShuffleSplit, KFold
from mlxtend.feature_selection import SequentialFeatureSelector
import re
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

CORE_SHA256 = '3c0f0ef17f59202d6d41d636bfbe0d6385feae43c0fc0e6d61feea2c2802be66'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_core(pkg, ds):
    sys.path.insert(0, str(pkg / ds / 'code'))
    import final_krr_weighting as core, data_loader
    assert sha(core.__file__) == CORE_SHA256, 'final weighting core changed'
    grid = json.loads((pkg / ds / 'code/KRR_GRID.json').read_text())
    assert grid['candidate_count'] == 33
    return core, data_loader, grid


def read_source(a, ds, lev, sp):
    if a.source == 'rk':
        e = json.loads((a.pkg / ds / f'models/level_{lev:02d}/split_{sp:03d}/ENSEMBLE.json').read_text())
        return e['training_compounds'], e['test_compounds'], e['members']
    e = json.loads((a.src / ds / f'results/level_{lev:02d}/split_{sp:03d}/ENSEMBLE_SUMMARY.json').read_text())
    return e['train_compounds'], e['test_compounds'], e['members']


def run_task(a, ds, lev, sp, core, X, y, grid):
    out = a.out / ds / f'results/level_{lev:02d}/split_{sp:03d}'
    if (out / 'DONE.json').exists():
        return 'skip'
    t0 = time.time()
    train, test, saved = read_source(a, ds, lev, sp)
    assert set(train).isdisjoint(test) and len(saved) == 20
    members, records = [], []
    with threadpool_limits(1):
        for j, (fi, vi) in enumerate(ShuffleSplit(20, test_size=.1, random_state=42).split(train)):
            fit = [train[i] for i in fi]; val = [train[i] for i in vi]; m = saved[j]
            assert fit == m['fit_compounds'] and val == m['own_validation_compounds'], 'member partition mismatch'
            if a.redo_sfs:
                elig = [f for f in X if (mm := re.fullmatch(r'(?:Ratio|Diff)_RS_ZB_[ab]_(\d+)_(ave|min|max)', f)) is None or 1 <= int(mm.group(1)) <= lev]
                sel = SequentialFeatureSelector(KernelRidge(kernel='poly'), k_features='best', forward=True, floating=True,
                                                scoring='neg_mean_squared_error', cv=KFold(10, shuffle=True, random_state=42), n_jobs=1)
                sel.fit(X.loc[fit, elig], y.loc[fit]); names = list(sel.k_feature_names_)
            else:
                names = m['features']
            T = X.loc[fit, names]
            assert np.isfinite(T.to_numpy()).all()
            gs = GridSearchCV(KernelRidge(), grid['param_grid'], scoring='neg_mean_squared_error',
                              cv=ShuffleSplit(10, test_size=.2, random_state=42), n_jobs=1, error_score='raise')
            gs.fit(T.to_numpy(), y.loc[fit].to_numpy())
            model = Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                              ('scale', 'passthrough'), ('krr', KernelRidge(**gs.best_params_))]).fit(T, y.loc[fit])
            member = core.prepare_member(model, names)
            cal = core.calibrate_member(member, X.loc[val], y.loc[val], fit)
            members.append((member, cal['calibration_scale']))
            records.append(dict(member=j, features=names, source_features=m['features'], params=gs.best_params_, best_cv_mse=float(-gs.best_score_),
                                calibration_scale=cal['calibration_scale'],
                                own_val_mse=float(np.mean(cal['own_squared_errors'])),
                                own_val_sq=cal['own_squared_errors'],
                                fit_compounds=fit, own_validation_compounds=val))
    comp = train + test
    Q = X.loc[comp]
    P = np.empty((len(comp), 20)); R = np.empty((len(comp), 20))
    for j, (member, scale) in enumerate(members):
        p, s = core.member_prediction_and_score(member, Q)
        P[:, j] = p; R[:, j] = scale * s
    predC, wC = core.combine(P, R)
    wF = 1.0 / (0.7 * np.array([r['best_cv_mse'] for r in records]) + 0.3 * np.array([r['own_val_mse'] for r in records]) + 1e-6)
    wF /= wF.sum()
    predF = P @ wF
    # simple per-member (query-independent) references: bagging and inverse validation error
    sq = [np.asarray(r_['own_val_sq'], dtype=float) for r_ in records]
    vmse = np.array([q.mean() for q in sq]); vmae = np.array([np.sqrt(q).mean() for q in sq])
    simple = {'equal': np.ones(20), 'inv_val_mse': 1 / (vmse + 1e-6),
              'inv_val_rmse': 1 / np.sqrt(vmse + 1e-6), 'inv_val_mae': 1 / (vmae + 1e-6)}
    simple = {k: v / v.sum() for k, v in simple.items()}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(compound=comp, partition=['train'] * len(train) + ['test'] * len(test),
                      reference_eV=y.loc[comp].to_numpy(), prediction_C_eV=predC, prediction_F_eV=predF,
                      **{f'prediction_{k}_eV': P @ w for k, w in simple.items()})
                 ).to_csv(out / 'predictions.csv', index=False)
    np.savez_compressed(out / 'DETAILS.npz', components=P, risks=R, weights_C=wC, weights_F=wF, **{f'weights_{k}': w for k, w in simple.items()})
    (out / 'MEMBERS.json').write_text(json.dumps(dict(dataset=ds, level=lev, split=sp, source=a.source,
                                                       train_compounds=train, test_compounds=test,
                                                       grid_version='common33', core_sha256=CORE_SHA256,
                                                       redo_sfs=a.redo_sfs, fix_rpi=a.fix_rpi,
                                                       members=records), indent=1))
    (out / 'DONE.json').write_text(json.dumps(dict(seconds=time.time() - t0,
                                                    sha256={n: sha(out / n) for n in ('predictions.csv', 'DETAILS.npz', 'MEMBERS.json')})))
    return f'{time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pkg', type=Path, required=True)
    ap.add_argument('--source', choices=['confirmation', 'rk'], required=True)
    ap.add_argument('--src', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--jobs', type=Path, required=True)
    ap.add_argument('--lines', required=True)
    ap.add_argument('--redo-sfs', action='store_true', help='repeat the member SFS (mlxtend, as refit_ensemble.py --redo-sfs)')
    ap.add_argument('--fix-rpi', action='store_true', help='use the corrected r_pi = |rpA-rsA|+|rpB-rsB|')
    a = ap.parse_args()
    a.pkg = a.pkg.resolve(); a.out = a.out.resolve()
    if a.src: a.src = a.src.resolve()
    a1, a2 = map(int, a.lines.split('-'))
    lines = [l.split() for l in a.jobs.read_text().splitlines() if l.strip() and not l.startswith('#')][a1 - 1:a2]
    cache = {}
    for ds, lev, sp in lines:
        if ds not in cache:
            core, dl, grid = load_core(a.pkg, ds)
            X, y = dl.load_dataset(ds, a.pkg.parent)
            if a.fix_rpi:
                X = X.copy(); X['r_pi'] = (X.r_p_A - X.r_s_A).abs() + (X.r_p_B - X.r_s_B).abs()
            cache[ds] = (core, X, y, grid)
        core, X, y, grid = cache[ds]
        print(ds, lev, sp, run_task(a, ds, int(lev), int(sp), core, X, y, grid), flush=True)


if __name__ == '__main__':
    main()
