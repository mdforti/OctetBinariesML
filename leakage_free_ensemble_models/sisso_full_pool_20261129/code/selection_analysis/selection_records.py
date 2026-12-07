"""Export compact selection records from saved SISSO HDF5 archives, without fitting."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

UNARY = {'inv', 'abs', 'exp', 'neg_exp', 'nexp', 'log', 'sq', 'cb', 'sqrt', 'cbrt'}
BINARY = {'add', 'sub', 'mult', 'div', 'abs_diff', 'abd'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def normalize_tree(node):
    op = node[0]
    if op == 'feature':
        return ('feature', node[1])
    op = {'abs_diff': 'abd', 'neg_exp': 'nexp'}.get(op, op)
    children = [normalize_tree(child) for child in node[1:]]
    if op in {'add', 'mult', 'abd'}:
        children.sort(key=repr)
    return tuple([op] + children)


def tree(postfix, names):
    stack = []
    for token in postfix.split('|'):
        if token.isdigit():
            stack.append(('feature', names[int(token)]))
        elif token in UNARY:
            stack.append((token, stack.pop()))
        elif token in BINARY:
            right, left = stack.pop(), stack.pop()
            stack.append((token, left, right))
        else:
            raise ValueError('Unknown symbolic token: ' + token)
    assert len(stack) == 1
    return normalize_tree(stack[0])


def leaves(node):
    if node[0] == 'feature':
        return {node[1]}
    return set().union(*(leaves(child) for child in node[1:]))


def unit_name(unit):
    return 'unitless' if unit.lower() == 'unitless' else unit


def array_sha(array):
    return hashlib.sha256(np.asarray(array, dtype='<f8', order='C').tobytes()).hexdigest()


def protocol_json(handle):
    raw = handle['protocol_json'][()]
    if isinstance(raw, np.ndarray):
        raw = raw.tobytes()
    return json.loads(raw)


def extract(root, arm, specification, destination, only=None):
    spec = json.loads(Path(specification).read_text())
    expected = spec['archives'][arm]
    source_records = []
    count = 0
    temporary = destination.with_suffix(destination.suffix + '.writing')
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with gzip.open(temporary, 'wt', compresslevel=6) as stream:
        for dataset in ['D1', 'D2']:
            for level in range(9):
                if only and (dataset, level) != only:
                    continue
                name = f'{dataset}_L{level:02d}'
                item = expected[name]
                path = root / item['path']
                actual_sha = file_sha(path)
                assert actual_sha == item['sha256'], (str(path), actual_sha)
                with h5py.File(path, 'r') as handle:
                    assert handle.attrs['packing_complete']
                    assert not handle.attrs['fixed70_30_used']
                    assert handle.attrs['target_units'] == 'eV/atom'
                    assert handle.attrs['weighting_method'] == 'validation_calibrated_query_precision'
                    assert handle.attrs['predictive_score'] == 'conditional_OLS_observation_leverage_v1'
                    assert handle.attrs['r_pi_formula'] == spec['r_pi_formula']
                    if arm == 'without_sfs':
                        assert not handle.attrs['SFS_used'] and not handle.attrs['KRR_fit_used']
                        assert handle.attrs['corrected_CuAg_d_levels']
                    assert handle.attrs['protocol_sha256'] == spec['protocol_sha256'][arm]
                    ids = handle['compound_ids'].asstr()[:].tolist()
                    columns = handle['feature_names'].asstr()[:].tolist()
                    names = sorted(columns)
                    name_index = {name: j for j, name in enumerate(names)}
                    row_order = np.argsort(ids)
                    column_order = [columns.index(name) for name in names]
                    values = handle['raw_descriptors'][:][row_order][:, column_order]
                    target = handle['reference_targets_eV_per_atom'][:][row_order]
                    assert np.isfinite(values).all() and np.isfinite(target).all()
                    assert len(ids) == (82 if dataset == 'D1' else 78)
                    assert len(names) == 24 + 12 * level
                    protocol = protocol_json(handle)
                    sisso = protocol['sisso'] if arm == 'with_sfs' else protocol
                    native = dict(version=sisso.get('version', sisso.get('native_version')),
                                  build=sisso.get('build', sisso.get('native_build')),
                                  binary_sha256=sisso['native_binary_sha256'],
                                  CPU_library_sha256=sisso['native_CPU_library_sha256'])
                    header = dict(type='archive', arm=arm, dataset=dataset, level=level,
                                  archive=path.name, archive_sha256=actual_sha,
                                  protocol_sha256=str(handle.attrs['protocol_sha256']),
                                  compound_ids=sorted(ids), feature_names=names,
                                  raw_values_sha256=array_sha(values), targets_sha256=array_sha(target),
                                  native=native, records=6000)
                    stream.write(canonical(header) + '\n')
                    units = {}
                    counts = {}
                    outer_sets = {}
                    for dimension in [2, 3]:
                        group = handle[f'{dimension}D']
                        offsets = group['model_offsets'][:]
                        raw = group['model_bytes'][:].tobytes()
                        assert len(offsets) == 3001 and offsets[0] == 0 and offsets[-1] == len(raw)
                        assert (np.diff(offsets) > 0).all()
                        for index in range(3000):
                            split, member = divmod(index, 20)
                            saved = json.loads(raw[int(offsets[index]):int(offsets[index + 1])])
                            model = saved['model']
                            assert model['dimension'] == dimension
                            assert model['target_units'] == 'eV/atom' and not model['fixed70_30_used']
                            assert model['weighting'] == 'validation_calibrated_query_precision'
                            assert model['query_dependent_weights']
                            available = model['features']
                            assert len(available) == len(set(available))
                            assert set(available) <= set(names)
                            if arm == 'without_sfs':
                                assert available == columns
                            fit, val = model['fit_compounds'], model['validation_compounds']
                            assert len(fit) == len(set(fit)) == (65 if dataset == 'D1' else 63)
                            assert len(val) == len(set(val)) == (8 if dataset == 'D1' else 7)
                            assert not set(fit) & set(val)
                            assert set(fit) | set(val) <= set(ids)
                            tests = sorted(set(ids) - set(fit) - set(val))
                            assert len(tests) == (9 if dataset == 'D1' else 8)
                            if split in outer_sets:
                                assert outer_sets[split] == tests
                            outer_sets[split] = tests
                            if arm == 'without_sfs':
                                assert fit == [ids[int(i)] for i in handle['fit_index'][split, member]]
                                assert val == [ids[int(i)] for i in handle['validation_index'][split, member]]
                            assert len(model['mapping']) == len(available)
                            for definition in model['mapping']:
                                feature = definition['feature']
                                unit = unit_name(definition['unit'])
                                assert feature in available
                                assert feature not in units or units[feature] == unit
                                units[feature] = unit
                            terms = [tree(expression, available) for expression in model['postfix']]
                            assert len(terms) == dimension and len(set(terms)) == dimension
                            selected = set().union(*(leaves(term) for term in terms))
                            assert selected and selected <= set(available)
                            mask = sum(1 << name_index[name] for name in available)
                            row = dict(type='model', dataset=dataset, level=level, dimension=dimension,
                                       split=split, member=member, fit=digest(fit), validation=digest(val),
                                       test=digest(tests), available=hex(mask), terms=terms)
                            stream.write(canonical(row) + '\n')
                            count += 1
                        del raw
                        counts[str(dimension)] = 3000
                    footer = dict(type='audit', arm=arm, dataset=dataset, level=level,
                                  units=units, models_per_dimension=counts,
                                  outer_tests_sha256=digest(outer_sets))
                    stream.write(canonical(footer) + '\n')
                    source_records.append(header)
                print(f'{arm} {dataset} level {level}: 6000 selected models exported', flush=True)
    assert count == (6000 if only else 108000), count
    os.replace(temporary, destination)
    report = dict(passed=True, arm=arm, models=count, archives=len(source_records),
                  records_sha256=file_sha(destination), specification_sha256=file_sha(specification),
                  extractor_sha256=file_sha(__file__), elapsed_seconds=time.monotonic() - started,
                  sources=source_records, new_native_searches=0, outer_test_targets_used_for_selection=False,
                  existing_HDF5_modified=False, canonicalization='Actual feature names; sort add/mult/absolute-difference operands only; normalize equivalent operator spellings')
    destination.with_suffix('.audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'sources'}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--arm', choices=['with_sfs', 'without_sfs'], required=True)
    parser.add_argument('--specification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', help='For a measured export check, e.g. D1:0')
    args = parser.parse_args()
    only = None if not args.only else (args.only.split(':')[0], int(args.only.split(':')[1]))
    extract(args.root, args.arm, args.specification, args.output, only)
