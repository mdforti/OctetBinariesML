"""Predict with SISSO fits and KRR-style validation-calibrated query weights."""
import argparse
from pathlib import Path
import pandas as pd
import importlib.util
_reader_path = Path(__file__).with_name('predict_portable_ensemble.py')
_reader_spec = importlib.util.spec_from_file_location('sisso_portable_reader_' + str(_reader_path.parent.parent), _reader_path)
_reader = importlib.util.module_from_spec(_reader_spec)
_reader_spec.loader.exec_module(_reader)
query_precision = _reader.query_precision
predict_model = _reader.predict

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--split', type=int, required=True)
    parser.add_argument('--dimension', type=int, choices=[2, 3], default=3)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights-output', type=Path)
    args = parser.parse_args()
    for path in [args.output, args.weights_output]:
        if path is not None and path.exists():
            parser.error('Output exists; choose a new filename: ' + str(path))
    query = pd.read_csv(args.input, index_col=0)
    mean, _, weights, _ = query_precision.predict(args.package, args.dimension, args.split, query)
    pd.DataFrame({'prediction_eV_per_atom': mean}, index=query.index).to_csv(args.output, index_label='compound')
    if args.weights_output:
        pd.DataFrame(weights, index=query.index,
                     columns=[f'member_{j:02d}' for j in range(20)]).to_csv(args.weights_output, index_label='compound')
