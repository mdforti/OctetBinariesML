"""Lossless level archives and sklearn-independent fitted KRR inference.

The fitted scientific core is unchanged. ArrayPipeline implements its small
prediction interface using NumPy; it never fits, selects features or calibrates.
"""
from pathlib import Path, PurePosixPath
from functools import lru_cache
import gzip, hashlib, io, json, os
import h5py
import numpy as np

FORMAT = 'octet_level_archive_arrays_v1'
INDEX = 'HDF5_INDEX.json.gz'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_relative(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError('Unsafe archive path: ' + name)
    return p.as_posix()


def put_bytes(group, name, raw):
    compressed = len(raw) > 1024 and not name.endswith(('.joblib','.npz','.gz','.zip','.pdf','.png'))
    options = dict(compression='gzip', compression_opts=4, fletcher32=True) if compressed else {}
    node = group.create_dataset(safe_relative(name), data=np.frombuffer(raw, dtype='u1'), **options)
    node.attrs['sha256'] = digest(raw)
    return node


def get_bytes(node):
    raw = node[...].tobytes()
    if digest(raw) != node.attrs['sha256']:
        raise ValueError('Archive content checksum differs: ' + node.name)
    return raw


def put_array(group, name, values, dtype=np.float64, compression_level=3, chunk_elements=None):
    a = np.asarray(values, dtype=dtype)
    options = dict(compression='gzip', compression_opts=compression_level, shuffle=True, fletcher32=True) if a.nbytes > 1024 else {}
    if options and chunk_elements is not None and a.ndim == 1:
        options['chunks'] = (min(a.size, chunk_elements),)
    node = group.create_dataset(name, data=a, **options)
    node.attrs['sha256'] = digest(a.tobytes(order='C'))
    node.attrs['order'] = 'F' if a.flags.f_contiguous and not a.flags.c_contiguous else 'C'
    return node


def get_array(node):
    a = node[...]
    if digest(a.tobytes(order='C')) != node.attrs['sha256']:
        raise ValueError('Numerical array checksum differs: ' + node.name)
    return np.array(a, dtype=a.dtype, order=node.attrs['order'], copy=True)


class ArrayImputer:
    def __init__(self, statistics):
        self.statistics_ = np.asarray(statistics, dtype=np.float64)

    def transform(self, values):
        a = np.array(values, dtype=np.float64, copy=True, order='K')
        if a.ndim != 2 or a.shape[1] != len(self.statistics_) or np.isinf(a).any():
            raise ValueError('Imputer requires an aligned matrix without infinities')
        rows, columns = np.where(np.isnan(a))
        a[rows, columns] = self.statistics_[columns]
        return a


class ArrayKRR:
    def __init__(self, X_fit, dual, parameters):
        self.X_fit_, self.dual_coef_ = X_fit, dual
        self.kernel = parameters['kernel']
        self.alpha = float(parameters['alpha'])
        self.gamma = parameters.get('gamma')
        self.degree = parameters.get('degree', 3)
        self.coef0 = parameters.get('coef0', 1)
        if self.kernel not in ('rbf','poly') or self.alpha <= 0:
            raise ValueError('Unsupported fitted kernel')
        if X_fit.ndim != 2 or dual.shape != (len(X_fit),) or not np.isfinite(X_fit).all() or not np.isfinite(dual).all():
            raise ValueError('Invalid fitted numerical state')

    def _get_kernel(self, X, Y=None):
        X = np.asarray(X, dtype=np.float64)
        Y = X if Y is None else np.asarray(Y, dtype=np.float64)
        gamma = 1. / X.shape[1] if self.gamma is None else float(self.gamma)
        if self.kernel == 'poly':
            K = X @ Y.T
            K *= gamma
            K += float(self.coef0)
            K **= self.degree
            return K
        XX = np.einsum('ij,ij->i', X, X)[:, None]
        YY = XX.T if X is Y else np.einsum('ij,ij->i', Y, Y)[None, :]
        K = -2 * (X @ Y.T)
        K += XX
        K += YY
        np.maximum(K, 0., out=K)
        if X is Y:
            np.fill_diagonal(K, 0.)
        K *= -gamma
        np.exp(K, out=K)
        return K


class ArrayPipeline:
    def __init__(self, X_fit, dual, statistics, parameters):
        self.imputer = ArrayImputer(statistics)
        self.krr = ArrayKRR(X_fit, dual, parameters)
        self.named_steps = dict(imputer=self.imputer, scale='passthrough', krr=self.krr)

    def __getitem__(self, key):
        if isinstance(key, slice) and key.start is None and key.stop == -1 and key.step is None:
            return self.imputer
        raise TypeError('Only the saved preprocessing slice is supported')

    def predict(self, values):
        a = self.imputer.transform(values)
        return self.krr._get_kernel(a, self.krr.X_fit_) @ self.krr.dual_coef_


def export_model(group, model, record):
    """Called only by the packer in the original sklearn environment."""
    if type(model).__module__ != 'sklearn.pipeline' or type(model).__name__ != 'Pipeline':
        raise ValueError('Expected the original sklearn Pipeline')
    if [n for n, _ in model.steps] != ['imputer','scale','krr'] or model.steps[1][1] != 'passthrough':
        raise ValueError('Unsupported preprocessing pipeline')
    imputer, krr = model.steps[0][1], model.steps[2][1]
    if type(imputer).__name__ != 'SimpleImputer' or type(imputer).__module__ != 'sklearn.impute._base':
        raise ValueError('Unsupported imputer')
    if (imputer.strategy != 'median' or imputer.add_indicator or not imputer.keep_empty_features
            or not imputer.copy or not isinstance(imputer.missing_values, float) or not np.isnan(imputer.missing_values)):
        raise ValueError('Unsupported imputer configuration')
    if type(krr).__name__ != 'KernelRidge' or type(krr).__module__ != 'sklearn.kernel_ridge':
        raise ValueError('Unsupported estimator')
    parameters = dict(kernel=krr.kernel, alpha=float(krr.alpha), gamma=krr.gamma, degree=krr.degree, coef0=krr.coef0)
    if krr.kernel not in ('poly','rbf') or krr.kernel_params is not None:
        raise ValueError('Unsupported kernel configuration')
    names = list(record['features'])
    statistics = np.asarray(imputer.statistics_, dtype=np.float64)
    if len(names) != krr.X_fit_.shape[1] or statistics.shape != (len(names),) or not np.isfinite(statistics).all():
        raise ValueError('Inconsistent feature/imputer state')
    if hasattr(imputer, 'feature_names_in_') and list(imputer.feature_names_in_) != names:
        raise ValueError('Feature order differs from fitted imputer')
    for key, value in record['params'].items():
        if parameters[key] != value:
            raise ValueError('Kernel parameters differ from ensemble metadata')
    meta = dict(parameters=parameters, features=names, fit_compounds=record['fit_compounds'],
                own_validation_compounds=record['own_validation_compounds'],
                calibration_scale=record['calibration_scale'], model_sha256=record['model_sha256'],
                preprocessing='median_imputer_keep_empty_then_passthrough')
    raw = json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    group.attrs.update(metadata_json=raw.decode(), metadata_sha256=digest(raw))
    put_array(group, 'X_fit', krr.X_fit_)
    put_array(group, 'dual_coef', krr.dual_coef_)
    put_array(group, 'imputer_statistics', statistics)


def import_model(group, record):
    raw = group.attrs['metadata_json'].encode()
    if digest(raw) != group.attrs['metadata_sha256']:
        raise ValueError('Model metadata checksum differs')
    meta = json.loads(raw)
    for name in ('features','fit_compounds','own_validation_compounds','calibration_scale','model_sha256'):
        if meta[name] != record[name]:
            raise ValueError('Array/member metadata differs: ' + name)
    model = ArrayPipeline(get_array(group['X_fit']), get_array(group['dual_coef']),
                          get_array(group['imputer_statistics']), meta['parameters'])
    if len(model.krr.X_fit_) != len(record['fit_compounds']):
        raise ValueError('Fitting row count differs')
    return model


def packed_model_states(group):
    metadata = json.loads(get_bytes(group['metadata_json']))
    index = get_array(group['state_index'])
    fitting = get_array(group['X_fit'])
    dual = get_array(group['dual_coef'])
    statistics = get_array(group['imputer_statistics'])
    if index.shape != (20, 6) or index.dtype.kind not in 'iu' or len(metadata) != 20:
        raise ValueError('Invalid packed model index')
    models = []
    fitting_end = dual_end = statistics_end = 0
    for row, meta in zip(index, metadata):
        offset, n, p, dual_offset, stats_offset, fortran = map(int, row)
        if (offset != fitting_end or dual_offset != dual_end or stats_offset != statistics_end
                or n <= 0 or p <= 0 or fortran not in (0,1)):
            raise ValueError('Invalid model state offsets')
        fitting_end += n*p; dual_end += n; statistics_end += p
        a = np.array(fitting[offset:fitting_end].reshape(n,p), order='F' if fortran else 'C', copy=True)
        model = ArrayPipeline(a, dual[dual_offset:dual_end].copy(), statistics[stats_offset:statistics_end].copy(), meta['parameters'])
        models.append((meta, model))
    if (fitting_end, dual_end, statistics_end) != (len(fitting), len(dual), len(statistics)):
        raise ValueError('Packed state contains missing or extra data')
    return models


def runtime_from_hdf5(package, split, core, dataset=None):
    split = int(split)
    if split not in range(150):
        raise ValueError('Expected one of the original 150 outer splits')
    runtime = []
    with h5py.File(package, 'r') as h5:
        if h5.attrs['format'] != FORMAT or not h5.attrs['packing_complete']:
            raise ValueError('Incomplete or unsupported level archive')
        path = h5[f'splits/split_{split:03d}'].attrs['specification_path']
        spec = json.loads(get_bytes(h5['files'][path]))
        if (spec['kind'] != 'portable_final_validation_weighting_v1' or spec['version'] != 1
                or spec['method'] != core.METHOD or spec['fixed70_30_used'] is not False
                or spec['EPS_eV_squared'] != core.ERROR_FLOOR_EV2
                or spec['core_sha256'] != digest(Path(core.__file__).read_bytes())
                or (dataset is not None and spec['dataset'] != dataset)
                or spec['dataset'] != h5.attrs['dataset'] or len(spec['members']) != 20
                or spec['split'] != split):
            raise ValueError('Ensemble protocol differs from the fitted model')
        train, test = set(spec['training_compounds']), set(spec['test_compounds'])
        if train & test:
            raise ValueError('Outer training/test overlap')
        groups = h5[f'splits/split_{split:03d}/members']
        packed = packed_model_states(groups) if groups.attrs.get('encoding') == 'packed_member_arrays_v1' else None
        for j, record in enumerate(spec['members']):
            fit, validation = set(record['fit_compounds']), set(record['own_validation_compounds'])
            if record['member'] != j or fit & validation or fit | validation != train:
                raise ValueError('Member fitting/validation separation differs')
            if packed is None:
                model = import_model(groups[f'member_{j:02d}'], record)
            else:
                meta, model = packed[j]
                for key in ('features','fit_compounds','own_validation_compounds','calibration_scale','model_sha256'):
                    if meta[key] != record[key]:
                        raise ValueError('Packed model/member metadata differs: ' + key)
                if len(model.krr.X_fit_) != len(record['fit_compounds']):
                    raise ValueError('Packed fitting row count differs')
            member = core.prepare_member(model, record['features'])
            scale = float(record['calibration_scale'])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('Invalid saved validation calibration')
            member.update(member=j, calibration_scale=scale)
            runtime.append(member)
    return spec, runtime


def dataset_root(path):
    p = Path(os.path.abspath(os.path.normpath(str(path))))
    for candidate in (p, *p.parents):
        if candidate.name in ('D1','D2') and (candidate/'code/MODEL_SPECIFICATION.json').is_file():
            return candidate
    raise FileNotFoundError('Not inside a D1/D2 ensemble package: ' + str(path))


def package_for_model(path, split=None):
    path = Path(os.path.abspath(os.path.normpath(str(path))))
    if path.suffix == '.h5':
        if split is None:
            raise ValueError('An HDF5 level model requires a split number')
        return path, int(split)
    try:
        root = dataset_root(path)
    except FileNotFoundError:
        return None
    relative = path.relative_to(root).parts
    if len(relative) == 4 and relative[0] == 'models' and relative[-1] == 'ENSEMBLE.json':
        package = root/(relative[1]+'.h5')
        number = int(relative[2].removeprefix('split_'))
    elif len(relative) == 5 and relative[:3] == ('reference_fixed_three_features','models','published_squared'):
        package = root/'reference_fixed_three_features/reference.h5'
        number = int(relative[3].removeprefix('split_'))
    else:
        return None
    return (package, number) if package.is_file() else None


@lru_cache(maxsize=8)
def _index(path, mtime, size):
    with gzip.open(path, 'rt') as stream:
        value = json.load(stream)
    if value['format'] != FORMAT:
        raise ValueError('Unsupported archive index')
    return value


def read_bytes(path, prefer_archive=False):
    path = Path(os.path.abspath(os.path.normpath(str(path))))
    if path.is_file() and not prefer_archive:
        return path.read_bytes()
    root = dataset_root(path)
    p = root/INDEX
    if not p.exists():
        return path.read_bytes()
    stat = p.stat(); index = _index(str(p), stat.st_mtime_ns, stat.st_size)
    relative = safe_relative(path.relative_to(root).as_posix())
    record = index['files'].get(relative)
    if record is None:
        return path.read_bytes()
    with h5py.File(root/safe_relative(record['package']), 'r') as h5:
        raw = get_bytes(h5['files'][relative])
    if digest(raw) != record['sha256']:
        raise ValueError('Archived file differs from the coverage index')
    return raw


def read_json(path):
    return json.loads(read_bytes(path))


def read_csv(path, *args, **kwargs):
    import pandas as pd
    return pd.read_csv(io.BytesIO(read_bytes(path)), *args, **kwargs)


def load_npz(path):
    return np.load(io.BytesIO(read_bytes(path)), allow_pickle=False)


def sha256(path):
    return digest(read_bytes(path))


def original_sha256(path):
    """Return the original file's recorded checksum, without reading its bytes."""
    root = dataset_root(path); p = root/INDEX; stat = p.stat()
    index = _index(str(p), stat.st_mtime_ns, stat.st_size)
    relative = Path(os.path.abspath(os.path.normpath(str(path)))).relative_to(root).as_posix()
    return index['files'][relative]['sha256']


def exists(path):
    if Path(path).is_file():
        return True
    try:
        root = dataset_root(path); p = root/INDEX; stat = p.stat()
        value = _index(str(p), stat.st_mtime_ns, stat.st_size)
        return Path(os.path.abspath(os.path.normpath(str(path)))).relative_to(root).as_posix() in value['files']
    except (FileNotFoundError, ValueError):
        return False


def ensemble_paths(folder):
    folder = Path(folder)
    loose = sorted(folder.rglob('ENSEMBLE.json')) if folder.exists() else []
    if loose:
        return loose
    root = dataset_root(folder); p = root/INDEX; stat = p.stat()
    value = _index(str(p), stat.st_mtime_ns, stat.st_size)
    prefix = folder.relative_to(root).as_posix().rstrip('/')+'/'
    return [root/name for name in sorted(value['files']) if name.startswith(prefix) and name.endswith('/ENSEMBLE.json')]


def unpack(package, output, expected=None, allow_existing=False):
    """Restore archived original bytes to a new tree, verifying every SHA256."""
    output = Path(output)
    if output.exists() and not allow_existing:
        raise FileExistsError('Unpack requires a new destination')
    output.mkdir(parents=True, exist_ok=allow_existing)
    restored = {}
    with h5py.File(package, 'r') as h5:
        for row in json.loads(get_bytes(h5['archive_manifest_json'])):
            name = safe_relative(row['path']); raw = get_bytes(h5['files'][name])
            if digest(raw) != row['sha256']:
                raise ValueError('Archive manifest differs')
            target = output/name; target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
            if digest(target.read_bytes()) != row['sha256']:
                raise ValueError('Restored file checksum differs')
            restored[name] = row['sha256']
    if expected is not None and restored != expected:
        raise ValueError('Unpacked file coverage differs')
    return restored


def unpack_dataset(root, output):
    """Restore all archived raw files once; retained plain files stay in root."""
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError('Unpack requires a new destination')
    p = root/INDEX; stat = p.stat()
    index = _index(str(p), stat.st_mtime_ns, stat.st_size)
    expected = {name:record['sha256'] for name,record in index['files'].items()}
    restored = {}
    for package in sorted({record['package'] for record in index['files'].values()}):
        current = unpack(root/safe_relative(package), output, allow_existing=True)
        if set(restored) & set(current):
            raise ValueError('Original file assigned to more than one level package')
        restored.update(current)
    if restored != expected:
        raise ValueError('Dataset unpack coverage differs from the index')
    return restored
