import numpy as np
import pandas as pd
import precision_core
METHOD='validation_calibrated_query_precision'
SCORE='conditional_OLS_observation_leverage_v1'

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
    core = precision_core
    c = core.scale_from_validation(validation_y.to_numpy(float), native_prediction, u)
    return dict(score_geometry=geometry, calibration_scale=c,
                own_validation_scores=u.tolist(), own_validation_predictions=native_prediction.tolist(),
                own_validation_squared_errors=((native_prediction-validation_y.to_numpy(float))**2).tolist())

def combine(components, scores, calibration_scales):
    risks = np.asarray(scores, dtype=float) * np.asarray(calibration_scales, dtype=float)[None, :]
    prediction, weights = precision_core.combine(components, risks)
    return prediction, weights, risks

