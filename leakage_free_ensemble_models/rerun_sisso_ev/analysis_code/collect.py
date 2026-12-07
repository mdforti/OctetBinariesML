"""Replay completed SISSO members, package them and aggregate all 150 outcomes."""
from pathlib import Path
from collections import Counter
import ast, concurrent.futures as cf, datetime, hashlib, json, multiprocessing as mp
import os, sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'code'))
import campaign as c
sys.path.insert(0, str(c.REPO / 'leakage_free_ensemble_models/D1/code'))
# Pin the reviewed archive helpers here; cluster copies may be older drafts.
sys.path.insert(0, str(HERE))
import analyze_rpi as audit

def initialize(root):
    spec, _, current = c.load()
    verification = json.loads((HERE / 'SPECIFICATION.json').read_text())
    assert verification['native_protocol_sha256'] == spec['protocol_sha256']
    for name, digest in verification['source_sha256'].items():
        assert c.sha(c.REPO / name) == digest, name
    audit.initialize(root)
    audit.P = current

def main():
    spec, _, _ = c.load()
    out = Path(spec['output'])
    progress = [json.loads(p.read_text()) for p in (out / 'progress').glob('*.json')]
    assert len(progress) == 20 and all(p['state'] == 'complete' and p['completed_members'] == 2700 for p in progress)
    assert not list((out / 'errors').glob('*.json'))
    assert len(list((out / 'sisso_members').glob('*.json.gz'))) == 2700
    c.require_gate(spec)
    for dataset in ('D1', 'D2'):
        root = out / 'models' / dataset
        root.mkdir(parents=True, exist_ok=True)
        target = Path(spec['source_output']) / 'models' / dataset / 'main'
        assert all((target / f'level_{level:02d}.h5').is_file() for level in range(9))
        link = root / 'main'
        if link.is_symlink():
            assert link.resolve() == target.resolve()
        else:
            assert not link.exists()
            link.symlink_to(target, target_is_directory=True)
    initialize(out)
    receipts = []
    tasks = [(dataset, level) for dataset in ('D1', 'D2') for level in range(9)]
    workers = min(12, int(os.environ.get('SLURM_CPUS_PER_TASK', '12')))
    c.write(out / 'analysis/STATUS.json', dict(stage='replay_and_pack', UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                initializer=initialize, initargs=(str(out),)) as pool:
        for future in cf.as_completed([pool.submit(audit.sisso_task, task) for task in tasks]):
            result = future.result()
            receipts.append(result)
            print('ARCHIVE_VERIFIED', result['dataset'], result['level'], len(receipts), '/18', flush=True)
            c.write(out / 'analysis/STATUS.json', dict(stage='replay_and_pack', verified_archives=len(receipts), expected_archives=18,
                                                     UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    assert sum(r['native_searches'] for r in receipts) == 54000
    assert sum(r['dimensional_models'] for r in receipts) == 108000
    import analyze_saved_results as diag
    pd = audit.pd
    for dataset in ('D1', 'D2'):
        current = [r for r in receipts if r['dataset'] == dataset]
        destination = out / 'analysis' / dataset
        frame = pd.DataFrame([row for receipt in current for row in receipt['records']])
        assert len(frame) == 5400 and len(frame.query('partition=="test"')) == 2700
        frame.to_csv(destination / 'SISSO_PER_SPLIT_METRICS.csv', index=False)
        summary = audit.summarize(frame, ['dataset', 'dimension', 'level', 'partition'])
        summary.to_csv(destination / 'SISSO_ALL_METRICS.csv', index=False)
        # The canonical CSVs live on the analysis host. Read the same frozen
        # baseline metrics directly from the original cluster archives.
        previous_rows = []
        for previous_level in range(9):
            path = Path(spec['source_output']) / 'models' / dataset / 'SISSO' / f'level_{previous_level:02d}.h5'
            with audit.h5py.File(path, 'r') as handle:
                assert handle.attrs['protocol_sha256'] == spec['base_protocol_sha256']
                for dim in (2, 3):
                    metrics = handle[f'{dim}D/metrics'][:]
                    assert metrics.shape == (150, 2, 4)
                    for split in range(150):
                        for pi, part in enumerate(('train', 'test')):
                            row = dict(dataset=dataset, dimension=dim, level=previous_level, split=split, partition=part)
                            row.update(zip(audit.METRICS, metrics[split, pi]))
                            previous_rows.append(row)
        previous = pd.DataFrame(previous_rows)
        paired = frame.merge(previous, on=['dataset', 'dimension', 'level', 'split', 'partition'], suffixes=('_eV', '_HamE'), validate='one_to_one')
        assert len(paired) == 5400
        differences = []
        for (dim, level, part), group in paired.groupby(['dimension', 'level', 'partition']):
            for metric in audit.METRICS:
                delta = group[metric + '_eV'] - group[metric + '_HamE']
                differences.append(dict(dataset=dataset, dimension=int(dim), level=int(level), partition=part, metric=metric,
                                        n_pairs=150, previous_mean=float(group[metric + '_HamE'].mean()),
                                        new_mean=float(group[metric + '_eV'].mean()), new_minus_previous=float(delta.mean()),
                                        paired_difference_SD=float(delta.std(ddof=0)),
                                        new_better_splits=int((delta > 0).sum() if metric == 'R2' else (delta < 0).sum())))
        pd.DataFrame(differences).to_csv(destination / 'PAIRED_EV_MINUS_HAME.csv', index=False)
        primary = []
        for dim in (2, 3):
            pooled = Counter()
            for r in current:
                pooled.update(r['term_counts'][str(dim)])
                for feature, count in r['primary_counts'][str(dim)].items():
                    primary.append(dict(dataset=dataset, dimension=dim, level=r['level'], feature=feature,
                                        count=count, total=3000 * dim, fraction=count / (3000 * dim)))
            assert sum(pooled.values()) == 27000 * dim
            pd.DataFrame([dict(expression_tree=tree, latex=diag.latex(ast.literal_eval(tree)), count=count,
                               fraction=count / (27000 * dim)) for tree, count in pooled.most_common()]).to_csv(
                destination / f'SISSO_{dim}D_TERM_FREQUENCIES.csv', index=False)
        pd.DataFrame(primary).to_csv(destination / 'SISSO_PRIMARY_SELECTION_FREQUENCIES.csv', index=False)
        level = 4 if dataset == 'D1' else 6
        print('PRIMARY_CASE', dataset, summary.query('level==@level and partition=="test"').to_json(orient='records'), flush=True)
    final = dict(passed=True, stage='analysis_complete', native_protocol_sha256=spec['protocol_sha256'],
                 UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), native_searches=54000,
                 dimensional_models=108000, archives=18, metric_rows=10800, all_150_outcomes_retained=True,
                 new_KRR_fits=0, new_SFS_searches=0, new_SISSO_fits=0, fixed70_30_used=False,
                 maximum_prediction_replay_difference_eV=max(r['maximum_prediction_replay_difference_eV'] for r in receipts),
                 maximum_score_replay_difference=max(r['maximum_score_replay_difference'] for r in receipts),
                 maximum_relative_calibration_replay_difference=max(r['maximum_relative_calibration_replay_difference'] for r in receipts))
    c.write(out / 'analysis/FINAL_VERIFIED.json', final)
    c.write(out / 'analysis/STATUS.json', final)
    print('ALL_VERIFIED', json.dumps(final), flush=True)

if __name__ == '__main__':
    main()
