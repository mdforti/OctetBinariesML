"""Verify the published KRR scaling tables using Python's standard library.

This does not fit models, open HDF5 packages or require exported model arrays.
"""
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-13), (a, b)


def main():
    protocol = json.loads((ROOT / 'code/PROTOCOL.json').read_text())
    unsigned = {k:v for k,v in protocol.items() if k != 'scientific_protocol_sha256'}
    raw = json.dumps(unsigned, sort_keys=True, allow_nan=False).encode()
    assert hashlib.sha256(raw).hexdigest() == protocol['scientific_protocol_sha256']
    assert protocol['dataset'] == 'D1' and protocol['levels'] == [0, 4]
    assert protocol['outer_splits'] == 150 and protocol['members'] == 20
    assert not protocol['fixed70_30_used'] and not protocol['targets_scaled']
    assert sha(ROOT / protocol['input_file']) == protocol['input_sha256']
    for manifest_name in ['EXECUTION_MANIFEST.json', 'INFRASTRUCTURE_MANIFEST.json']:
        manifest = json.loads((ROOT / 'code' / manifest_name).read_text())
        for name, digest in manifest['code_sha256'].items():
            assert sha(ROOT / 'code' / name) == digest, name
    final = json.loads((ROOT / 'analysis/FINAL_VERIFIED.json').read_text())
    assert final['passed'] and final['all_outcomes_retained']
    assert final['final_scaled_members'] == 6000 and final['outer_splits'] == 150
    assert final['scientific_protocol_sha256'] == protocol['scientific_protocol_sha256']
    gate = json.loads((ROOT / 'gate/GATE_PASSED.json').read_text())
    assert gate['passed'] and gate['native_processes_exited'] and gate['outer_targets_rejected']
    assert gate['scientific_protocol_sha256'] == protocol['scientific_protocol_sha256']
    for level in [0, 4]:
        receipt = json.loads((ROOT / 'analysis/verification' / f'level_{level:02d}.json').read_text())
        assert receipt['passed'] and receipt['final_scaled_members'] == 3000
        assert receipt['all600_scaled_and_raw_metric_groups_replayed']
        assert receipt['all_SFS_and_tuning_scaler_boundaries_verified']
        assert receipt['native_member_predictions_scores_calibrations_replayed']
        assert receipt['chosen_CV_scores_independently_recomputed'] == 30000
        assert receipt['archive_sha256'] == final['archives_sha256'][receipt['archive']]
        assert len(receipt['source_checkpoint_sha256']) == 150
    metrics = ['MAE', 'RMSE', 'R2', 'MaxAE']
    per = read_csv(ROOT / 'analysis/PER_SPLIT_METRICS.csv')
    assert len(per) == 1200
    indexed = {}
    groups = defaultdict(list)
    for row in per:
        key = (row['dataset'], int(row['level']), row['scaled'], row['partition'], int(row['split']))
        assert key not in indexed
        assert key[0] == 'D1' and key[1] in [0, 4] and key[2] in ['True', 'False']
        assert key[3] in ['train', 'test'] and key[4] in range(150)
        assert all(math.isfinite(float(row[name])) for name in metrics)
        indexed[key] = row
        groups[key[:4]].append(row)
    summary = read_csv(ROOT / 'analysis/TRAIN_TEST_METRICS.csv')
    assert len(summary) == len(groups) == 8
    for row in summary:
        key = (row['dataset'], int(row['level']), row['scaled'], row['partition'])
        values = groups[key]
        assert len(values) == int(row['n']) == 150
        assert {int(x['split']) for x in values} == set(range(150))
        for name in metrics:
            close(row['mean_' + name], statistics.mean(float(x[name]) for x in values))
            close(row['std_' + name], statistics.pstdev(float(x[name]) for x in values))
        close(row['maximum_split_MAE'], max(float(x['MAE']) for x in values))
        close(row['maximum_split_RMSE'], max(float(x['RMSE']) for x in values))
        close(row['worst_individual_error'], max(float(x['MaxAE']) for x in values))
        assert int(row['negative_R2']) == sum(float(x['R2']) < 0 for x in values)
    pairs = read_csv(ROOT / 'analysis/PAIRED_SCALING_DIFFERENCES.csv')
    assert len(pairs) == 600
    seen = set()
    for row in pairs:
        key = (row['dataset'], int(row['level']), row['partition'], int(row['split']))
        assert key not in seen
        seen.add(key)
        scaled = indexed[(key[0], key[1], 'True', key[2], key[3])]
        baseline = indexed[(key[0], key[1], 'False', key[2], key[3])]
        for name in metrics:
            close(row[name + '_scaled'], scaled[name])
            close(row[name + '_raw'], baseline[name])
            close(row['difference_' + name], float(scaled[name]) - float(baseline[name]))
    report = dict(passed=True, dataset='D1', levels=[0, 4], scaled_member_fits=6000,
                  per_split_rows=1200, summary_groups=8, paired_comparisons=600,
                  all_means_SDs_extrema_and_negative_R2_counts_reproduced=True,
                  all_four_paired_metric_differences_reproduced=True,
                  frozen_learning_and_infrastructure_hashes_verified=True,
                  gate_and_full_saved_model_replay_receipts_verified=True,
                  native_fits_performed_by_this_check=0, HDF5_packages_opened=0)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
