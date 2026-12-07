"""One HDF5 file per dataset and feature level for the KRR ensemble packages.

Discussion: https://github.com/mdforti/2025_OctetBinariesML/issues/3

Layout of ``level_XX.h5``
-------------------------
attrs                    schema, dataset, level, source_root, created, packer_commit
/files/<relative path>   exact bytes of every original file of this level (uint8),
                         attrs sha256 and size; ``unpack`` restores the tree byte for byte
/splits/split_NNN/
    predictions/         compound, partition, reference_eV, prediction_eV
    details/             arrays of DETAILS.npz (components, weights, calibrated_*)
    members/member_JJ/   X_fit, dual_coef, imputer_statistics, features, [fit_compounds]
                         attrs kernel, alpha, gamma, degree, coef0, source

A member prediction is ``kernel(impute(X[features]), X_fit) @ dual_coef``. It needs only
numpy, not the scikit-learn version the member was pickled with.

Command line
------------
    python -I h5store.py pack   ROOT [--out DIR] [--levels 0-8]   # pack and verify
    python -I h5store.py verify ROOT [--out DIR] [--levels 0-8]   # verify existing files
    python -I h5store.py unpack FILE.h5 OUTDIR                     # restore original files

ROOT is a dataset folder: ``leakage_free_ensemble_models/D1`` (Rohan's package) or
``.../confirmation_seed20261106/D1``. Default ``--out`` is ``ROOT/levels``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SCHEMA = 'octet-krr-ensemble-level/1'
REPO = next((p for p in Path(__file__).resolve().parents if (p / 'data/all_atomic_features.csv').exists()),
            Path(__file__).resolve().parents[2])
LEVEL_RE = re.compile(r'(^|/)level_(\d\d)(/|$)')
STR = h5py.string_dtype()
# prediction column of predictions.csv -> its weights in DETAILS.npz
# Saved archives may contain compound-dependent C and fixed-weight F comparisons.
PREDICTION_WEIGHTS = [('prediction_eV', 'weights'), ('prediction_C_eV', 'weights_C'), ('prediction_F_eV', 'weights_F')]


# ----------------------------------------------------------------------------- reading

@dataclass
class Member:
    """A fitted KRR member, rebuilt from arrays."""
    features: list
    X_fit: np.ndarray
    dual_coef: np.ndarray
    imputer_statistics: np.ndarray
    kernel: str
    gamma: float | None
    degree: float
    coef0: float
    alpha: float
    fit_compounds: list | None = None

    def kernel_matrix(self, A, B):
        # same order of operations as sklearn.metrics.pairwise, so results agree to ~1e-14
        g = 1.0 / A.shape[1] if self.gamma is None else self.gamma
        if self.kernel == 'poly':
            K = A @ B.T
            K *= g
            K += self.coef0
            K **= self.degree
            return K
        if self.kernel == 'rbf':
            K = -2 * (A @ B.T)
            K += np.einsum('ij,ij->i', A, A)[:, None]
            K += np.einsum('ij,ij->i', B, B)[None, :]
            np.maximum(K, 0, out=K)
            K *= -g
            np.exp(K, out=K)
            return K
        if self.kernel == 'linear':
            return A @ B.T
        raise ValueError(f'unsupported kernel {self.kernel}')

    def transform(self, X):
        """Select the member's features (DataFrame) and impute missing values."""
        A = X[self.features].to_numpy(float) if isinstance(X, pd.DataFrame) else np.asarray(X, float)
        return np.where(np.isnan(A), self.imputer_statistics[None, :], A)

    def predict(self, X):
        return self.kernel_matrix(self.transform(X), self.X_fit) @ self.dual_coef


def _strs(ds):
    return [s.decode() if isinstance(s, bytes) else s for s in ds[()]]


class Level:
    """Open one ``level_XX.h5``. Mode 'r' reads, 'a' also writes."""

    def __init__(self, path, mode='r'):
        self.path = Path(path)
        self.h5 = h5py.File(self.path, mode)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.h5.close()

    @property
    def attrs(self):
        return dict(self.h5.attrs)

    def splits(self):
        return sorted(int(k[6:]) for k in self.h5.get('splits', {}))

    def predictions(self, split):
        g = self.h5[f'splits/split_{split:03d}/predictions']
        cols = list(g.attrs.get('columns', ['compound', 'reference_eV', 'prediction_eV', 'partition']))
        return pd.DataFrame({c: (_strs(g[c]) if g[c].dtype.kind in 'OS' else g[c][()]) for c in cols})

    def details(self, split):
        g = self.h5[f'splits/split_{split:03d}/details']
        return {k: g[k][()] for k in g}

    def n_members(self, split):
        return len(self.h5.get(f'splits/split_{split:03d}/members', {}))

    def member(self, split, j):
        g = self.h5[f'splits/split_{split:03d}/members/member_{j:02d}']
        a = g.attrs
        return Member(features=_strs(g['features']), X_fit=g['X_fit'][()], dual_coef=g['dual_coef'][()],
                      imputer_statistics=g['imputer_statistics'][()], kernel=a['kernel'],
                      gamma=None if a['gamma'] == 'none' else float(a['gamma']), degree=float(a['degree']),
                      coef0=float(a['coef0']), alpha=float(a['alpha']),
                      fit_compounds=_strs(g['fit_compounds']) if 'fit_compounds' in g else None)

    def members(self, split):
        return [self.member(split, j) for j in range(self.n_members(split))]

    # --- the byte store
    def files(self):
        out = []
        if 'files' in self.h5:
            self.h5['files'].visititems(lambda n, o: out.append(n) if isinstance(o, h5py.Dataset) else None)
        return sorted(out)

    def read_bytes(self, rel):
        return self.h5[f'files/{rel}'][()].tobytes()

    def read_json(self, rel):
        b = self.read_bytes(rel)
        return json.loads(gzip.decompress(b) if rel.endswith('.gz') else b)

    def write_bytes(self, rel, data: bytes):
        key = f'files/{rel}'
        if key in self.h5:
            del self.h5[key]
        arr = np.frombuffer(data, dtype=np.uint8)
        kw = dict(compression='gzip', compression_opts=4) if arr.size else {}
        d = self.h5.create_dataset(key, data=arr, **kw)
        d.attrs['sha256'] = hashlib.sha256(data).hexdigest()
        d.attrs['size'] = len(data)

    def unpack(self, outdir, prefix=''):
        outdir = Path(outdir)
        n = 0
        for rel in self.files():
            if rel.startswith(prefix):
                p = outdir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(self.read_bytes(rel))
                n += 1
        return n


# ----------------------------------------------------------------------------- packing

def load_X(dataset):
    """Descriptors and target, as in the leakage-free packages (D2 drops BN, C2, LiBr, LiCl)."""
    a = pd.read_csv(REPO / 'data/all_atomic_features.csv', index_col=0)
    r = pd.read_csv(REPO / 'data/Diff_&_ratio_rec_coeff_wo.csv', index_col=0)
    f = a.join(r)
    if dataset == 'D2':
        f = f.drop(index=['BN', 'C2', 'LiBr', 'LiCl'])
    y = f.pop('energy_diff').astype(float)
    return f.astype(float).replace([np.inf, -np.inf], np.nan), y


def _load_model(data: bytes):
    import joblib
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        o = joblib.load(io.BytesIO(data))
    return o['model'] if isinstance(o, dict) else o


def member_arrays(model):
    """Arrays of an imputer -> passthrough -> KernelRidge pipeline; refuses anything else."""
    from sklearn.impute import SimpleImputer
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.pipeline import Pipeline
    if not isinstance(model, Pipeline) or len(model.steps) != 3:
        raise ValueError(f'unexpected model {type(model)}')
    imp, sc, krr = (s for _, s in model.steps)
    if not (isinstance(imp, SimpleImputer) and imp.strategy == 'median'):
        raise ValueError(f'unexpected imputer {imp}')
    if sc not in ('passthrough', None):
        raise ValueError(f'unexpected scaling step {sc}')
    if not isinstance(krr, KernelRidge) or krr.kernel not in ('poly', 'rbf', 'linear') or krr.kernel_params:
        raise ValueError(f'unexpected KRR {krr}')
    feats = [str(c) for c in imp.feature_names_in_]
    if np.isnan(imp.statistics_).any():
        raise ValueError('imputer has empty features')
    p = krr.get_params()
    return dict(features=feats, X_fit=np.asarray(krr.X_fit_, float), dual_coef=np.asarray(krr.dual_coef_, float),
                imputer_statistics=np.asarray(imp.statistics_, float), kernel=p['kernel'],
                gamma='none' if p['gamma'] is None else float(p['gamma']), degree=float(p['degree']),
                coef0=float(p['coef0']), alpha=float(p['alpha']))


def _level_of(rel):
    m = LEVEL_RE.search(rel)
    return int(m.group(2)) if m else None


def _member_sources(root: Path, level: int, split: int):
    """(index, relative model path, fit compounds) per member, in component column order."""
    ens = root / f'models/level_{level:02d}/split_{split:03d}/ENSEMBLE.json'
    if ens.exists():   # Rohan's package
        e = json.loads(ens.read_text())
        return [(m['member'], os.path.relpath(os.path.normpath(ens.parent / m['checkpoint_path']), root),
                 m.get('fit_compounds')) for m in e['members']]
    md = root / f'members/level_{level:02d}/split_{split:03d}'
    if not md.exists():
        return []
    summ = root / f'results/level_{level:02d}/split_{split:03d}/ENSEMBLE_SUMMARY.json'
    fit = {}
    if summ.exists():
        for m in json.loads(summ.read_text()).get('members', []):
            fit[m.get('member')] = m.get('fit_compounds')
    out = []
    for p in sorted(md.iterdir()):
        j = int(re.search(r'member_(\d+)', p.name).group(1))
        f = p / 'model.joblib' if p.is_dir() else p
        out.append((j, str(f.relative_to(root)), fit.get(j)))
    return sorted(out)


def pack_level(root: Path, level: int, out: Path, dataset: str):
    """Write ``out/level_XX.h5`` (via a temporary file) and return its file list."""
    root = Path(root)
    rels = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()
                  and _level_of(str(p.relative_to(root))) == level)
    split_dirs = sorted({int(m.group(1)) for r in rels if r.startswith(f'results/level_{level:02d}/')
                         for m in [re.search(r'split_(\d{3})', r)] if m})
    tmp = out / f'.level_{level:02d}.h5.tmp'
    if tmp.exists():
        tmp.unlink()
    stored = set()
    with Level(tmp, 'w') as L:
        h = L.h5
        h.attrs.update(schema=SCHEMA, dataset=dataset, level=level, source_root=str(root),
                       created=_dt.datetime.now().isoformat(timespec='seconds'), packer_commit=_commit())
        for sp in split_dirs:
            rd = root / f'results/level_{level:02d}/split_{sp:03d}'
            g = h.create_group(f'splits/split_{sp:03d}')
            p = pd.read_csv(rd / 'predictions.csv')
            pg = g.create_group('predictions')
            pg.attrs['columns'] = list(p.columns)
            for c in p.columns:      # every column of predictions.csv, in its order
                pg[c] = (np.array(p[c], dtype=object).astype(STR) if p[c].dtype == object
                         else p[c].to_numpy(float))
            with np.load(rd / 'DETAILS.npz', allow_pickle=False) as d:
                dg = g.create_group('details')
                for k in d.files:
                    dg.create_dataset(k, data=d[k], compression='gzip', compression_opts=4)
            for j, rel, fitc in _member_sources(root, level, sp):
                b = (root / rel).read_bytes()
                if rel not in stored:          # checkpoints live outside level_XX in Rohan's package
                    L.write_bytes(rel, b)
                    stored.add(rel)
                a = member_arrays(_load_model(b))
                mg = g.create_group(f'members/member_{j:02d}')
                mg['features'] = np.array(a.pop('features'), dtype=object).astype(STR)
                for k in ('X_fit', 'dual_coef', 'imputer_statistics'):
                    mg.create_dataset(k, data=a.pop(k), compression='gzip', compression_opts=4)
                if fitc:
                    mg['fit_compounds'] = np.array(fitc, dtype=object).astype(STR)
                mg.attrs.update(a, source=rel)
        for rel in rels:
            if rel not in stored:
                L.write_bytes(rel, (root / rel).read_bytes())
                stored.add(rel)
    return tmp, stored


def verify_level(path: Path, root: Path, dataset: str, X=None, atol=1e-6,
                 expected_splits=150, expected_members=20):
    """Verify original bytes, complete coverage, finite arrays and member replay.

    Results-only confirmation trees are supported and reported explicitly.
    A partial model group never counts as a complete ensemble.
    """
    rep = dict(file=str(path), files=0, bytes_mismatch=[], splits=0, members=0,
               max_component_err=0.0, max_prediction_err=0.0,
               validation_errors=[], components_only_splits=0,
               expected_splits=expected_splits, expected_members=expected_members)
    with Level(path) as L:
        for rel in L.files():
            b = L.read_bytes(rel)
            d = L.h5[f'files/{rel}']
            src = root / rel
            ok = hashlib.sha256(b).hexdigest() == d.attrs['sha256']
            if src.exists():
                ok &= hashlib.sha256(src.read_bytes()).hexdigest() == d.attrs['sha256']
            if not ok:
                rep['bytes_mismatch'].append(rel)
            rep['files'] += 1
        split_ids = L.splits()
        if split_ids != list(range(expected_splits)):
            rep['validation_errors'].append('Split IDs do not match the expected complete campaign')
        for sp in split_ids:
            rep['splits'] += 1
            p = L.predictions(sp)
            det = L.details(sp)
            saved = np.asarray(det.get('components'))
            if saved.ndim != 2 or saved.shape != (len(p), expected_members):
                rep['validation_errors'].append(f'split {sp}: invalid component matrix shape')
                continue
            if not np.isfinite(saved).all():
                rep['validation_errors'].append(f'split {sp}: nonfinite components')
                continue
            if 'reference_eV' not in p or not np.isfinite(p.reference_eV.to_numpy(float)).all():
                rep['validation_errors'].append(f'split {sp}: missing or nonfinite reference values')
                continue
            invalid_details = [k for k, a in det.items()
                               if np.asarray(a).dtype.kind in 'biufc' and not np.isfinite(a).all()]
            if invalid_details:
                rep['validation_errors'].append(f'split {sp}: nonfinite detail arrays {invalid_details}')
                continue
            ms = L.members(sp)
            if ms:
                if len(ms) != expected_members:
                    rep['validation_errors'].append(f'split {sp}: incomplete member group ({len(ms)})')
                    continue
                C = np.column_stack([m.predict(X.loc[p.compound]) for m in ms])
                rep['members'] += len(ms)
                if C.shape != saved.shape or not np.isfinite(C).all():
                    rep['validation_errors'].append(f'split {sp}: invalid rebuilt components')
                    continue
                rep['max_component_err'] = max(rep['max_component_err'], float(np.abs(C - saved).max()))
            else:
                C = saved
                rep['components_only_splits'] += 1
            checked = 0
            for col, wk in PREDICTION_WEIGHTS:
                if col not in p:
                    continue
                if wk not in det:
                    rep['validation_errors'].append(f'split {sp}: missing {wk} for {col}')
                    continue
                w = np.asarray(det[wk])
                if w.shape not in ((expected_members,), saved.shape) or not np.isfinite(w).all():
                    rep['validation_errors'].append(f'split {sp}: invalid {wk}')
                    continue
                expected = p[col].to_numpy(float)
                if not np.isfinite(expected).all():
                    rep['validation_errors'].append(f'split {sp}: nonfinite {col}')
                    continue
                yp = (w * C).sum(1) if w.ndim == 2 else C @ w
                if not np.isfinite(yp).all():
                    rep['validation_errors'].append(f'split {sp}: nonfinite rebuilt {col}')
                    continue
                rep['max_prediction_err'] = max(rep['max_prediction_err'], float(np.abs(yp - expected).max()))
                checked += 1
            if not checked:
                rep['validation_errors'].append(f'split {sp}: no prediction/weight pair verified')
    rep['ok'] = (not rep['bytes_mismatch'] and not rep['validation_errors']
                 and rep['splits'] == expected_splits
                 and rep['max_component_err'] <= atol and rep['max_prediction_err'] <= atol)
    return rep


def _commit():
    try:
        return subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ''


def _levels(s):
    a, _, b = s.partition('-')
    return list(range(int(a), int(b or a) + 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('pack', 'verify'):
        s = sub.add_parser(c)
        s.add_argument('root', type=Path)
        s.add_argument('--out', type=Path)
        s.add_argument('--levels', type=_levels, default=list(range(9)))
        s.add_argument('--expected-splits', type=int, default=150)
        s.add_argument('--expected-members', type=int, default=20)
    s = sub.add_parser('unpack')
    s.add_argument('file', type=Path)
    s.add_argument('outdir', type=Path)
    a = ap.parse_args(argv)

    if a.cmd == 'unpack':
        with Level(a.file) as L:
            print(L.unpack(a.outdir), 'files restored')
        return 0

    if a.expected_splits < 1 or a.expected_members < 1:
        ap.error('Expected split and member counts must be positive')

    root = a.root.resolve()
    dataset = root.name
    out = (a.out or root / 'levels').resolve()
    out.mkdir(parents=True, exist_ok=True)
    X, _ = load_X(dataset)
    reports, covered = [], set()
    for lev in a.levels:
        final = out / f'level_{lev:02d}.h5'
        if a.cmd == 'pack':
            tmp, stored = pack_level(root, lev, out, dataset)
            rep = verify_level(tmp, root, dataset, X, expected_splits=a.expected_splits, expected_members=a.expected_members)
            if not rep['ok']:
                print(json.dumps(rep, indent=1))
                print(f'level {lev}: verification FAILED, kept {tmp}', file=sys.stderr)
                return 1
            tmp.replace(final)
            rep['file'] = str(final)
            covered |= stored
        else:
            rep = verify_level(final, root, dataset, X, expected_splits=a.expected_splits, expected_members=a.expected_members)
            with Level(final) as L:
                covered |= set(L.files())
        rep['sha256'] = hashlib.sha256(final.read_bytes()).hexdigest()
        reports.append(rep)
        print(f"level {lev}: {rep['splits']} splits, {rep['members']} members, {rep['files']} files, "
              f"max component err {rep['max_component_err']:.1e}, ok={rep['ok']}", flush=True)

    # coverage: which files of ROOT are not in any level file (they stay as plain files)
    all_files = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and out not in p.parents}
    if a.levels == list(range(9)):
        level_files = {r for r in all_files if _level_of(r) is not None or r.startswith('checkpoints/')}
        missing = sorted(level_files - covered)
        kept = sorted(all_files - level_files)
    else:
        missing, kept = [], []
    summary = dict(schema=SCHEMA, root=str(root), dataset=dataset, levels=a.levels, packer_commit=_commit(),
                   created=_dt.datetime.now().isoformat(timespec='seconds'), reports=reports,
                   files_in_levels=len(covered), level_files_missing=missing, kept_as_plain_files=kept,
                   ok=all(r['ok'] for r in reports) and not missing)
    (out / 'PACK_REPORT.json').write_text(json.dumps(summary, indent=1))
    print(f"files in level files: {len(covered)}; kept as plain files: {len(kept)}; missing: {len(missing)}; "
          f"ok={summary['ok']}")
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
