"""Recompute the declared query weighting in a new directory, reusing native fits."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import zipfile

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    source = here.parent
    if args.output.exists():
        parser.error('Use a new output directory')
    output = args.output.resolve()
    (output/'code').mkdir(parents=True)
    for name in ['query_precision.py','run_reweighting.py','test_query_precision.py']:
        shutil.copyfile(here/name, output/'code'/name)
    shutil.copyfile(source/'RUN_SPECIFICATION.json', output/'RUN_SPECIFICATION.json')
    sys.path.insert(0,str(output/'code'))
    import query_precision
    os.environ['OCTET_REPO_ROOT'] = str(next(p for p in source.parents if (p/'data/all_atomic_features.csv').is_file()))
    spec = importlib.util.spec_from_file_location('reweighting_reproduction', output/'code/run_reweighting.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    old_read, old_sha = runner.read, runner.sha
    with zipfile.ZipFile(source/'provenance/validation_mse_baseline_20261109.zip') as archived:
        def logical_bytes(path):
            path = Path(path)
            # Current ensemble JSON files are HDF5 pointers; reconstruct the
            # original source metadata from its verified baseline archive.
            if 'models' in path.parts and path.is_relative_to(source):
                return archived.read(path.relative_to(source).as_posix())
            if path.is_file():
                return path.read_bytes()
            return archived.read(path.relative_to(source).as_posix())
        runner.read = lambda path: json.loads(logical_bytes(path))
        runner.sha = lambda path: hashlib.sha256(logical_bytes(path)).hexdigest()
        runner.calibrate(pilot=args.pilot)
        if args.pilot:
            raise SystemExit(0)
        # Comparison uses the archived validation-MSE baseline, even though the
        # current canonical source tables use query precision.
        ordinary_csv = runner.pd.read_csv
        def baseline_csv(path,*a,**kw):
            if Path(path) == source/'results/SUMMARY_ALL_METRICS.csv':
                import io
                return ordinary_csv(io.BytesIO(archived.read('results/SUMMARY_ALL_METRICS.csv')),*a,**kw)
            return ordinary_csv(path,*a,**kw)
        runner.pd.read_csv = baseline_csv
        try:
            runner.assess()
        finally:
            runner.pd.read_csv = ordinary_csv
