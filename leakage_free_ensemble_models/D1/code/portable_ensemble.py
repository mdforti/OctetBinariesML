"""Relative-path loading for the unchanged, audited final KRR weighting core."""
from functools import lru_cache
from pathlib import Path
import json

import joblib
import numpy as np

import final_krr_weighting as core
import hdf5_ensemble as storage

HERE = Path(__file__).resolve().parent
KIND = 'portable_final_validation_weighting_v1'
DATASET = 'D1'


@lru_cache(maxsize=256)
def _checkpoint(path, expected_sha256, model_format):
    path = Path(path)
    if core.sha256(path) != expected_sha256:
        raise ValueError('Saved KRR checksum differs: ' + str(path))
    payload = joblib.load(path)
    if model_format == 'pipeline':
        return payload
    if model_format == 'member_checkpoint':
        return payload['model']
    raise ValueError('Unsupported saved KRR format')


def runtime_from_spec(model_path, split=None):
    """Load native checkpoints and saved calibration without fitting anything."""
    packed = storage.package_for_model(model_path, split)
    if packed is not None:
        return storage.runtime_from_hdf5(*packed, core=core, dataset=DATASET)
    path = Path(model_path).resolve()
    spec = json.loads(path.read_text())
    if spec.get('kind') != KIND or spec.get('method') != core.METHOD:
        raise ValueError('Unsupported portable ensemble')
    if spec.get('dataset') != DATASET:
        raise ValueError('Use the prediction code for this dataset')
    if spec.get('version') != 1 or spec.get('fixed70_30_used') is not False:
        raise ValueError('Unexpected ensemble specification')
    if spec.get('EPS_eV_squared') != core.ERROR_FLOOR_EV2:
        raise ValueError('Error floor differs from the finalized method')
    if spec.get('core_sha256') != core.sha256(Path(core.__file__)):
        raise ValueError('Scientific weighting core differs from the saved specification')
    if len(spec['members']) != 20:
        raise ValueError('Expected 20 native KRR members')
    runtime = []
    models_root = path.parents[3]
    training = set(spec['training_compounds'])
    tests = set(spec['test_compounds'])
    if training & tests:
        raise ValueError('Outer training/test overlap')
    for number, record in enumerate(spec['members']):
        if record['member'] != number:
            raise ValueError('Unexpected member order')
        relative = Path(record['checkpoint_path'])
        checkpoint = (path.parent / relative).resolve()
        if relative.is_absolute() or not checkpoint.is_relative_to(models_root):
            raise ValueError('Checkpoint must be inside this model package')
        fitting = set(record['fit_compounds'])
        calibration = set(record['own_validation_compounds'])
        if fitting & calibration or fitting | calibration != training or (fitting | calibration) & tests:
            raise ValueError('Invalid fitting/calibration/test separation')
        model = _checkpoint(str(checkpoint), record['model_sha256'], record['model_format'])
        member = core.prepare_member(model, record['features'])
        scale = float(record['calibration_scale'])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid validation calibration scale')
        member.update(member=number, calibration_scale=scale)
        runtime.append(member)
    return spec, runtime


def predict(model_path, query):
    _, runtime = runtime_from_spec(model_path)
    return core.predict_runtime(runtime, query)
