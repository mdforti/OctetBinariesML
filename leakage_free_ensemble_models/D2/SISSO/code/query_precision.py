"""KRR calibration/pooling with SISSO conditional linear predictive geometry."""
from pathlib import Path
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
import zipfile

import numpy as np
import pandas as pd

DATASET = 'D2'
CORE_SHA256 = '3c0f0ef17f59202d6d41d636bfbe0d6385feae43c0fc0e6d61feea2c2802be66'
METHOD = 'validation_calibrated_query_precision'
SCORE = 'conditional_OLS_observation_leverage_v1'


def repository_root():
    candidate = os.environ.get('OCTET_REPO_ROOT')
    if candidate:
        return Path(candidate).resolve()
    return next(p for p in Path(__file__).resolve().parents if (p / 'data/all_atomic_features.csv').is_file())


@lru_cache(maxsize=1)
def krr_core():
    path = repository_root() / 'leakage_free_ensemble_models' / DATASET / 'code/final_krr_weighting.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != CORE_SHA256:
        raise ValueError('The agreed KRR weighting core has changed')
    spec = importlib.util.spec_from_file_location('shared_krr_weighting_' + DATASET, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_root():
    return repository_root() / 'leakage_free_ensemble_models' / DATASET / 'SISSO'


@lru_cache(maxsize=2)
def archive(path):
    return zipfile.ZipFile(path, 'r')


def close_archives():
    archive.cache_clear()


def read_model(level, split, member, dimension):
    source = source_root() / f'level_{level:02d}'
    relative = f'split_{split:03d}/member_{member:02d}/MODEL_{dimension}D.json'
    packed = source / 'checkpoints.zip'
    raw = archive(str(packed)).read(relative) if packed.exists() else (source / 'checkpoints' / relative).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def evaluate_basis(expressions, raw):
    raw = np.asarray(raw, dtype=float)
    unary = {'inv': lambda x: 1 / x, 'abs': np.abs, 'exp': np.exp,
             'neg_exp': lambda x: np.exp(-x), 'nexp': lambda x: np.exp(-x),
             'log': np.log, 'sq': np.square, 'cb': lambda x: x**3,
             'sqrt': np.sqrt, 'cbrt': np.cbrt}
    binary = {'add': np.add, 'sub': np.subtract,
              'abs_diff': lambda a, b: np.abs(a-b), 'abd': lambda a, b: np.abs(a-b),
              'mult': np.multiply, 'div': np.divide}
    columns = []
    with np.errstate(over='raise', divide='raise', invalid='raise', under='ignore'):
        for expression in expressions:
            stack = []
            for token in expression.split('|'):
                if token.isdigit():
                    stack.append(raw[:, int(token)])
                elif token in unary:
                    stack.append(unary[token](stack.pop()))
                elif token in binary:
                    right = stack.pop()
                    left = stack.pop()
                    stack.append(binary[token](left, right))
                else:
                    raise ValueError('Unsupported symbolic token: ' + token)
            if len(stack) != 1:
                raise ValueError('Invalid symbolic expression')
            columns.append(stack[0])
    basis = np.column_stack(columns)
    if not np.isfinite(basis).all():
        raise ArithmeticError('Nonfinite symbolic descriptor')
    return basis


def model_values(model, query):
    if not isinstance(query, pd.DataFrame) or not query.index.is_unique or not len(query):
        raise ValueError('Nonempty descriptor DataFrame with unique IDs required')
    if {'energy_diff', 'reference_eV', 'target', 'y'} & set(query.columns):
        raise ValueError('Descriptor-only queries required')
    raw = query.loc[:, model['features']].to_numpy(float)
    if not np.isfinite(raw).all():
        raise ValueError('SISSO requires finite primary descriptors')
    for j, domain in enumerate(model['primary_domains']):
        if not ((raw[:, j] >= domain['minimum']) & (raw[:, j] <= domain['maximum'])).all():
            raise ValueError('Primary descriptor outside declared domain: ' + domain['feature'])
    basis = evaluate_basis(model['postfix'], raw)
    coefficients = np.asarray(model['coefficients'], dtype=float)
    prediction = basis @ coefficients[:-1] + coefficients[-1]
    if not np.isfinite(prediction).all():
        raise ArithmeticError('Nonfinite unchanged SISSO prediction')
    return prediction, basis


def prepare_geometry(fitting_basis):
    basis = np.asarray(fitting_basis, dtype=float)
    if basis.ndim != 2 or len(basis) <= basis.shape[1] or not np.isfinite(basis).all():
        raise ValueError('Finite fitting-only symbolic basis required')
    center = basis.mean(axis=0)
    scale = basis.std(axis=0, ddof=0)
    if not (scale > 0).all():
        raise ArithmeticError('Constant fitting descriptor; score not identifiable')
    design = np.column_stack([np.ones(len(basis)), (basis-center)/scale])
    _, singular, vt = np.linalg.svd(design, full_matrices=False)
    tolerance = max(design.shape) * np.finfo(float).eps * singular[0]
    if singular[-1] <= tolerance:
        raise ArithmeticError('Rank-deficient symbolic regression; no weight fallback')
    return dict(center=center.tolist(), scale=scale.tolist(), projection=(vt.T/singular).tolist(),
                singular_values=singular.tolist(), rank=design.shape[1], fitting_rows=len(basis),
                condition_number=float(singular[0]/singular[-1]))


def predictive_score(geometry, basis):
    basis = np.asarray(basis, dtype=float)
    design = np.column_stack([np.ones(len(basis)),
                              (basis-np.asarray(geometry['center']))/np.asarray(geometry['scale'])])
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        u = 1 + np.sum((design @ np.asarray(geometry['projection']))**2, axis=1)
    if not np.isfinite(u).all() or not (u >= 1).all():
        raise ArithmeticError('Invalid conditional SISSO predictive score')
    return u


def calibrate(model, fitting_X, validation_X, validation_y):
    if fitting_X.index.tolist() != model['fit_compounds']:
        raise ValueError('Fitting IDs differ from the unchanged SISSO member')
    if validation_X.index.tolist() != model['validation_compounds']:
        raise ValueError('Own validation IDs differ from the unchanged SISSO member')
    if not validation_y.index.equals(validation_X.index):
        raise ValueError('Own validation targets are not aligned')
    if set(fitting_X.index) & set(validation_X.index):
        raise ValueError('Fitting and own validation overlap')
    _, fitting_basis = model_values(model, fitting_X)
    geometry = prepare_geometry(fitting_basis)
    recalculated, basis = model_values(model, validation_X)
    native_prediction = np.asarray(model['validation_predictions'])
    np.testing.assert_allclose(recalculated, native_prediction, rtol=1e-9, atol=1e-8)
    u = predictive_score(geometry, basis)
    core = krr_core()
    c = core.scale_from_validation(validation_y.to_numpy(float), native_prediction, u)
    return dict(score_geometry=geometry, calibration_scale=c,
                own_validation_scores=u.tolist(), own_validation_predictions=native_prediction.tolist(),
                own_validation_squared_errors=((native_prediction-validation_y.to_numpy(float))**2).tolist())


def combine(components, scores, calibration_scales):
    risks = np.asarray(scores, dtype=float) * np.asarray(calibration_scales, dtype=float)[None, :]
    prediction, weights = krr_core().combine(components, risks)
    return prediction, weights, risks


def predict(package, dimension, split, query):
    import h5py
    with h5py.File(package, 'r') as h:
        if h.attrs['format'] != 'sisso_query_precision_v1' or not h.attrs['calibration_complete']:
            raise ValueError('Incomplete SISSO calibration package')
        metadata = json.loads(h[f'{dimension}D/split_{split:03d}/calibration_json'][()].tobytes())
    if metadata['dataset'] != DATASET or metadata['core_sha256'] != CORE_SHA256:
        raise ValueError('Dataset or weighting core mismatch')
    components = []
    scores = []
    scales = []
    for j, record in enumerate(metadata['members']):
        if record['member'] != j:
            raise ValueError('Member order differs from calibration')
        model, digest = read_model(metadata['level'], split, j, dimension)
        if digest != record['source_model_sha256']:
            raise ValueError('Native fitted SISSO model changed')
        prediction, basis = model_values(model, query)
        components.append(prediction)
        scores.append(predictive_score(record['score_geometry'], basis))
        scales.append(record['calibration_scale'])
    C = np.asarray(components).T
    U = np.asarray(scores).T
    mean, weights, risks = combine(C, U, scales)
    return mean, C, weights, risks
