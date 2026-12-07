"""Active SISSO query-precision inference, including legacy logical JSON paths."""
from pathlib import Path
import argparse
import re
import importlib.util

import pandas as pd
_backend_path = Path(__file__).with_name('query_precision.py')
_backend_spec = importlib.util.spec_from_file_location('sisso_query_backend_' + str(_backend_path.parent.parent), _backend_path)
query_precision = importlib.util.module_from_spec(_backend_spec)
_backend_spec.loader.exec_module(query_precision)


def resolve_model(path, dimension=None, split=None):
    path = Path(path).absolute()
    if path.suffix == '.h5':
        if dimension not in [2, 3] or split is None:
            raise ValueError('An HDF5 model requires --dimension and --split')
        return path, int(dimension), int(split)
    relative = path.relative_to(query_precision.source_root())
    match = re.fullmatch(r'level_(\d{2})/models/([23])D/split_(\d{3})/ENSEMBLE.json', relative.as_posix())
    if match is None:
        raise ValueError('Unsupported SISSO ensemble path')
    level, native_dimension, native_split = map(int, match.groups())
    return query_precision.source_root()/f'level_{level:02d}.h5', native_dimension, native_split


def predict(path, query, dimension=None, split=None):
    package, dimension, split = resolve_model(path, dimension, split)
    return query_precision.predict(package, dimension, split, query)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dimension', type=int, choices=[2, 3], default=3)
    parser.add_argument('--split', type=int)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights-output', type=Path)
    args = parser.parse_args()
    for output in [args.output, args.weights_output]:
        if output is not None and output.exists():
            parser.error('Choose a new output filename: ' + str(output))
    query = pd.read_csv(args.input, index_col=0)
    mean, _, weights, _ = predict(args.model, query, args.dimension, args.split)
    pd.DataFrame({'prediction_eV_per_atom': mean}, index=query.index).to_csv(args.output, index_label='compound')
    if args.weights_output:
        pd.DataFrame(weights, index=query.index, columns=[f'member_{j:02d}' for j in range(20)]).to_csv(args.weights_output, index_label='compound')
