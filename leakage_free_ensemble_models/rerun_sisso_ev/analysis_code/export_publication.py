"""Export reporting inputs from verified archives without any model fitting."""
from pathlib import Path
import gzip, hashlib, io, json, sys
import numpy as np
import pandas as pd
import h5py

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'code'))
import campaign as c

EQUALITY_ATOL = 1e-12

def paired_reporting(ds, destination, spec):
    """Preserve raw comparisons; add explicit numerical ties and controls."""
    path = destination / 'PAIRED_EV_MINUS_HAME.csv'
    paired = pd.read_csv(path, float_precision='round_trip')
    if 'strict_new_better_splits' not in paired:
        paired = paired.rename(columns={'new_better_splits':'strict_new_better_splits'})
    counts = {}; controls = []
    names = ('MAE','RMSE','R2','MaxAE')
    for level in range(9):
        new = ROOT / ds / 'models/SISSO' / f'level_{level:02d}.h5'
        old = c.BASE_CODE.parent / ds / 'models/SISSO' / f'level_{level:02d}.h5'
        with h5py.File(new,'r') as a, h5py.File(old,'r') as b:
            assert a.attrs['protocol_sha256'] == spec['protocol_sha256']
            assert b.attrs['protocol_sha256'] == spec['base_protocol_sha256']
            for dim in (2,3):
                current = a[f'{dim}D/metrics'][:]; previous = b[f'{dim}D/metrics'][:]
                assert current.shape == previous.shape == (150,2,4)
                for pi, part in enumerate(('train','test')):
                    delta = current[:,pi,:] - previous[:,pi,:]
                    for mi, metric in enumerate(names):
                        values = delta[:,mi]
                        equal = abs(values) <= EQUALITY_ATOL
                        better = values > EQUALITY_ATOL if metric=='R2' else values < -EQUALITY_ATOL
                        worse = values < -EQUALITY_ATOL if metric=='R2' else values > EQUALITY_ATOL
                        strict = int((values>0).sum() if metric=='R2' else (values<0).sum())
                        counts[dim,level,part,metric] = (int(better.sum()),int(equal.sum()),int(worse.sum()),strict)
                        assert int(better.sum()+equal.sum()+worse.sum()) == 150
                    if level == 0:
                        for split in np.flatnonzero((abs(delta)>EQUALITY_ATOL).any(axis=1)):
                            row = dict(dataset=ds,dimension=dim,level=0,split=int(split),partition=part,
                                       numerical_equality_atol=EQUALITY_ATOL)
                            for mi, metric in enumerate(names):
                                row[metric+'_previous'] = float(previous[split,pi,mi])
                                row[metric+'_new'] = float(current[split,pi,mi])
                                row[metric+'_difference'] = float(delta[split,mi])
                            controls.append(row)
    for i,row in paired.iterrows():
        better,equal,worse,strict = counts[int(row.dimension),int(row.level),row.partition,row.metric]
        assert int(row.strict_new_better_splits) == strict
        paired.loc[i,'new_better_splits'] = better
        paired.loc[i,'numerically_equal_splits'] = equal
        paired.loc[i,'new_worse_splits'] = worse
        paired.loc[i,'numerical_equality_atol'] = EQUALITY_ATOL
    for name in ('new_better_splits','numerically_equal_splits','new_worse_splits'):
        paired[name] = paired[name].astype(int)
    paired.to_csv(path,index=False)
    pd.DataFrame(controls).to_csv(destination/'ATOMIC_CONTROL_VARIATION.csv',index=False)
    return len(controls)

def main():
    spec, original, current = c.load()
    final = json.loads((ROOT / 'analysis/FINAL_VERIFIED.json').read_text())
    assert final['passed'] and final['dimensional_models'] == 108000
    example_models = []
    publication = dict(native_protocol_sha256=spec['protocol_sha256'], datasets={}, new_fits=0,
                       generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       paired_numerical_equality_atol=EQUALITY_ATOL)
    for ds in ('D1', 'D2'):
        dest = ROOT / ds / 'results'
        control_rows = paired_reporting(ds,dest,spec)
        metrics = pd.read_csv(dest / 'SISSO_PER_SPLIT_METRICS.csv')
        test = metrics.query('partition == "test"')
        summary = pd.read_csv(dest / 'SISSO_ALL_METRICS.csv')
        negative = summary.query('partition == "test"')[['dataset','dimension','level','outer_splits','negative_R2_splits']]
        negative.to_csv(dest / 'SISSO_NEGATIVE_R2_COUNTS.csv', index=False)
        sensitivity = []
        for (dim, level), g in test.groupby(['dimension','level']):
            positive = g[g.R2 > 0]
            row = dict(dataset=ds, dimension=int(dim), level=int(level), all_splits=150,
                       positive_R2_splits=len(positive), negative_R2_splits=int((g.R2 < 0).sum()))
            for metric in ('MAE','RMSE','R2','MaxAE'):
                row[metric+'_all_mean'] = float(g[metric].mean())
                row[metric+'_positive_mean'] = float(positive[metric].mean())
            sensitivity.append(row)
        pd.DataFrame(sensitivity).to_csv(dest / 'SISSO_POSITIVE_R2_SENSITIVITY.csv', index=False)
        rows, selected_count = [], 0
        with (dest / 'MEMBER_INPUTS.jsonl.gz').open('wb') as handle:
            with gzip.GzipFile(filename='', fileobj=handle, mode='wb', mtime=0) as exports:
                for level in range(9):
                    path = ROOT / ds / 'models/SISSO' / f'level_{level:02d}.h5'
                    with h5py.File(path, 'r') as h:
                        assert h.attrs['protocol_sha256'] == spec['protocol_sha256']
                        ids = h['compound_ids'].asstr()[:].tolist()
                        targets = h['reference_targets_eV_per_atom'][:]
                        for dim in (2,3):
                            pred = h[f'{dim}D/ensemble'][:]
                            assert pred.shape == (150, len(ids))
                            for split in range(150):
                                held = original['partitions'][ds][split]['test_compounds']
                                indices = [ids.index(name) for name in held]
                                y, p = targets[indices], pred[split, indices]
                                error = p-y
                                observed = np.array([abs(error).mean(), np.sqrt(np.mean(error**2)),
                                                     1-np.sum(error**2)/np.sum((y-y.mean())**2), abs(error).max()])
                                recorded = test.query('dimension==@dim and level==@level and split==@split')
                                assert len(recorded) == 1
                                np.testing.assert_allclose(observed, recorded[['MAE','RMSE','R2','MaxAE']].iloc[0].to_numpy(float), rtol=1e-11, atol=1e-12)
                                for name, ref, prediction in zip(held, y, p):
                                    rows.append(dict(dataset=ds,dimension=dim,level=level,split=split,
                                                     compound=name,reference_eV_per_atom=float(ref),
                                                     prediction_eV_per_atom=float(prediction),absolute_error=float(abs(prediction-ref))))
                            if level in (4,6,8):
                                group = h[f'{dim}D'];start,end = group['model_offsets'][0:2]
                                item = json.loads(group['model_bytes'][int(start):int(end)].tobytes())['model']
                                example_models.append(dict(dataset=ds,level=level,split=0,member=0,dimension=dim,
                                    expressions=item['expressions'],expression_units=item['expression_units'],
                                    postfix=item['postfix'],coefficients=item['coefficients'],
                                    coefficient_order=item['coefficient_order'],features=item['features'],mapping=item['mapping'],
                                    target_units=item['target_units'],selection='Fixed indices, not selected by test performance'))
                        group = h['3D'];offsets = group['model_offsets'][:];raw = group['model_bytes'][:].tobytes()
                        for index in range(3000):
                            item = json.loads(raw[int(offsets[index]):int(offsets[index+1])])['model']
                            split, member = divmod(index,20)
                            part = original['partitions'][ds][split]['members'][member]
                            assert item['fit_compounds'] == part['fit_compounds'] and item['validation_compounds'] == part['own_validation_compounds']
                            assert all(m['unit'] == current['sisso']['feature_units'][m['feature']]['unit'] for m in item['mapping'])
                            record = dict(dataset=ds,level=level,split=split,member=member,features=item['features'],
                                          mapping=item['mapping'],fit_compounds=item['fit_compounds'],
                                         validation_compounds=item['validation_compounds'],input_signature=item['input_signature'])
                            exports.write((json.dumps(record, separators=(',',':'), sort_keys=True)+'\n').encode())
                            selected_count += 1
        frame = pd.DataFrame(rows)
        assert len(frame) == 2*9*150*(9 if ds=='D1' else 8)
        frame.to_csv(dest / 'OUTER_TEST_PREDICTIONS.csv.gz', index=False, compression={'method':'gzip','mtime':0})
        worst = frame.loc[frame.groupby(['dataset','dimension','level']).absolute_error.idxmax()].sort_values(['dimension','level'])
        worst.to_csv(dest / 'SISSO_WORST_INDIVIDUAL_ERRORS.csv', index=False)
        assert selected_count == 27000
        publication['datasets'][ds] = dict(member_input_records=selected_count,heldout_predictions=len(frame),
            verified_test_metric_groups=2700,atomic_control_changed_partition_rows=control_rows,
            negative_R2_totals={str(int(k)):int(v) for k,v in negative.groupby('dimension').negative_R2_splits.sum().items()})
        print('EXPORTED',ds,publication['datasets'][ds],flush=True)
    (ROOT / 'analysis/REPRESENTATIVE_SYMBOLIC_MODELS.json').write_text(json.dumps(example_models,indent=2)+'\n')
    publication['outputs']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                            for ds in ('D1','D2') for p in (ROOT/ds/'results').iterdir() if p.suffix in ('.csv','.gz')}
    (ROOT / 'analysis/PUBLICATION_VERIFIED.json').write_text(json.dumps(publication,indent=2)+'\n')

if __name__ == '__main__':
    main()
