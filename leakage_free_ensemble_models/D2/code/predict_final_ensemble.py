"""Predict descriptor rows with the finalized, validation-calibrated KRR ensemble."""
from pathlib import Path
import argparse
import json
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(name, '1')

import pandas as pd
import final_krr_weighting as core
import portable_ensemble
import hdf5_ensemble as storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--split', type=int, choices=range(150), help='Outer split, required for a level HDF5 file')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights-output', type=Path)
    args = parser.parse_args()
    outputs = [path for path in (args.output, args.weights_output) if path is not None]
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error('Output paths must differ')
    if any(path.exists() for path in outputs):
        parser.error('Use new output paths; existing files are not overwritten')
    lock = core.read_json(Path(__file__).resolve().parent/'MODEL_SPECIFICATION.json')
    if core.sha256(Path(core.__file__)) != lock['core_sha256']:
        parser.error('Scientific core differs from the finalized specification')
    if args.model.suffix == '.h5':
        if args.split is None:
            parser.error('--split is required for an HDF5 level file')
        spec, runtime = portable_ensemble.runtime_from_spec(args.model, args.split)
    else:
        header = storage.read_json(args.model)
        loader = portable_ensemble.runtime_from_spec if header.get('kind') == portable_ensemble.KIND else core.runtime_from_spec
        spec, runtime = loader(args.model)
    query = pd.read_csv(args.input, index_col=0)
    prediction, _, weights, _ = core.predict_runtime(runtime, query)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(predicted_energy_diff_eV=prediction,
                      in_training_dataset=[str(name) in spec['training_compounds'] for name in query.index]),
                 index=query.index).to_csv(args.output, index_label='compound')
    if args.weights_output:
        pd.DataFrame(weights, index=query.index, columns=[f'member_{j:02d}' for j in range(20)]).to_csv(args.weights_output, index_label='compound')
    print(f'Predicted {len(query)} compounds using 20 unchanged KRR members.')


if __name__ == '__main__':
    main()
