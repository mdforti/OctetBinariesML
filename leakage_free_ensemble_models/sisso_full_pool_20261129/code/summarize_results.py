"""Check saved full-pool SISSO metrics and reproduce the screened-input comparison.

Uses the standard library only. Does not fit models or open HDF5 packages.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    ('MAE', 'mean_MAE', 'MAE_mean', -1),
    ('RMSE', 'mean_RMSE', 'RMSE_mean', -1),
    ('R2', 'mean_R2', 'R2_mean', 1),
    ('mean_MaxAE', 'mean_MaxAE', 'MaxAE_mean', -1),
    ('negative_R2', 'negative_R2', 'negative_R2_splits', -1),
    ('worst_AE', 'worst_AE', 'maximum_individual_error', -1),
]


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row['dataset'], int(row['level']), int(row['dimension']), row['partition']


def close(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-13), (actual, expected)


def verify_results():
    analysis = ROOT / 'analysis'
    final = json.loads((analysis / 'FINAL_VERIFIED.json').read_text())
    protocol = json.loads((ROOT / 'code/PROTOCOL.json').read_text())
    execution_path = ROOT / 'code/EXECUTION_MANIFEST.json'
    execution = json.loads(execution_path.read_text())
    assert final['passed'] and final['all_150_outcomes_retained']
    assert final['native_searches'] == 54000 and final['dimensional_member_models'] == 108000
    assert final['archives'] == 18 and not final['new_SFS'] and not final['fixed70_30_used']
    assert final['protocol_sha256'] == protocol['scientific_protocol_sha256']
    assert final['execution_manifest_sha256'] == sha(execution_path)
    for name, digest in execution['code_sha256'].items():
        assert sha(ROOT / 'code' / name) == digest, name
    assert sha(ROOT / 'inputs/FEATURE_UNITS.json') == execution['feature_units_sha256']
    for dataset in ['D1', 'D2']:
        info = protocol['inputs'][dataset]
        assert sha(ROOT / info['file']) == info['sha256'], dataset
        for level in range(9):
            receipt = json.loads((analysis / 'verification' / f'{dataset}_L{level:02d}.json').read_text())
            assert receipt['passed'] and receipt['all_finite_outcomes_retained']
            assert receipt['own_validation_only'] and receipt['standalone_archive_inference_checked']
            assert not receipt['new_SFS'] and receipt['new_native_searches_during_verification'] == 0
            assert receipt['native_searches'] == 3000 and receipt['dimensional_member_models'] == 6000
            assert len(receipt['source_checkpoint_sha256']) == 150
            assert receipt['archive_sha256'] == final['archives_sha256'][receipt['archive']]
            assert receipt['protocol_sha256'] == final['protocol_sha256']
            assert receipt['maximum_prediction_difference'] <= 1e-8
            assert receipt['maximum_score_difference'] <= 1e-8
            assert receipt['maximum_calibration_relative_difference'] <= 1e-8
    groups = defaultdict(list)
    seen = set()
    per_split = read_csv(analysis / 'SISSO_PER_SPLIT_METRICS.csv')
    assert len(per_split) == 10800
    for row in per_split:
        compound_key = key(row) + (int(row['split']),)
        assert compound_key not in seen
        seen.add(compound_key)
        for name in ['MAE', 'RMSE', 'R2', 'MaxAE']:
            assert math.isfinite(float(row[name]))
        groups[key(row)].append(row)
    summaries = read_csv(analysis / 'SISSO_ALL_METRICS.csv')
    assert len(summaries) == len(groups) == 72
    for row in summaries:
        group = groups[key(row)]
        assert len(group) == int(row['n']) == 150
        assert {int(x['split']) for x in group} == set(range(150))
        for name in ['MAE', 'RMSE', 'R2', 'MaxAE']:
            values = [float(x[name]) for x in group]
            close(row['mean_' + name], statistics.mean(values))
            close(row['std_' + name], statistics.pstdev(values))
        close(row['max_MAE'], max(float(x['MAE']) for x in group))
        close(row['max_RMSE'], max(float(x['RMSE']) for x in group))
        close(row['worst_AE'], max(float(x['MaxAE']) for x in group))
        assert int(row['negative_R2']) == sum(float(x['R2']) < 0 for x in group)
    return summaries


def compare(summaries, write=False):
    analysis = ROOT / 'analysis'
    provenance = json.loads((analysis / 'SFS_SCREENED_VS_FULL_POOL_COMPARISON.json').read_text())
    for name, digest in provenance['sources'].items():
        assert sha(ROOT.parent / name) == digest, name
    old = {}
    for dataset in ['D1', 'D2']:
        path = ROOT.parent / 'rerun_cuag_d_corrected' / dataset / 'results/SISSO_ALL_METRICS.csv'
        for row in read_csv(path):
            assert key(row) not in old
            old[key(row)] = row
    rows = []
    wins = {dataset: {name: 0 for name, _, _, _ in METRICS} for dataset in ['D1', 'D2']}
    for row in summaries:
        before = old[key(row)]
        assert int(row['n']) == int(before['outer_splits']) == 150
        result = dict(dataset=row['dataset'], level=int(row['level']), dimension=int(row['dimension']),
                      partition=row['partition'], outer_splits=150)
        for name, new_field, old_field, direction in METRICS:
            original = float(before[old_field])
            current = float(row[new_field])
            result[name + '_SFS_screened'] = original
            result[name + '_full_pool'] = current
            result[name + '_change'] = current - original
            if row['partition'] == 'test' and (current - original) * direction > 1e-12:
                wins[row['dataset']][name] += 1
        rows.append(result)
    path = analysis / 'SFS_SCREENED_VS_FULL_POOL_ALL_METRICS.csv'
    if write:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    saved = read_csv(path)
    assert len(saved) == len(rows) == 72
    for actual, expected in zip(saved, rows):
        for name, value in expected.items():
            if name in ['dataset', 'partition']:
                assert actual[name] == value
            else:
                close(actual[name], value)
    assert wins == provenance['test_pairs_better']
    return dict(passed=True, per_split_rows=10800, summary_groups=72,
                compared_groups=72, pairs_per_dataset=18, better_full_pool_test_pairs=wins,
                native_searches_performed=0, HDF5_packages_opened=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-comparison', action='store_true')
    args = parser.parse_args()
    print(json.dumps(compare(verify_results(), args.write_comparison), indent=2))
