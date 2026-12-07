"""Training-only correlation audit of the saved corrected KRR ensembles; no fits."""
from pathlib import Path
import argparse, gzip, hashlib, json, warnings, zipfile, io
import numpy as np
import pandas as pd
import h5py
from scipy.stats import rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
SOURCE = REPO / 'leakage_free_ensemble_models/rerun_cuag_d_corrected'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def correlations(x):
    """Pearson and rank correlations; constant columns stay undefined."""
    a = x - x.mean(axis=0)
    spread = np.linalg.norm(a, axis=0)
    exact = np.ptp(x, axis=0) == 0
    near = spread <= 1e-12 * np.maximum(1, np.max(abs(x), axis=0))
    good = ~(exact | near)
    p = np.full((x.shape[1], x.shape[1]), np.nan)
    s = p.copy()
    if good.any():
        z = a[:, good] / spread[good]
        ranks = rankdata(x[:, good], axis=0, method='average')
        ranks -= ranks.mean(axis=0)
        ranks /= np.linalg.norm(ranks, axis=0)
        ix = np.ix_(good, good)
        p[ix] = np.clip(z.T @ z, -1, 1)
        s[ix] = np.clip(ranks.T @ ranks, -1, 1)
    return p, s, exact, near, good


def groups_from_training(spearman, active, names, threshold):
    """Complete linkage avoids chains of weakly correlated endpoints."""
    selected = np.flatnonzero(active)
    valid = selected[np.isfinite(np.diag(spearman)[selected])]
    groups = [[int(i)] for i in selected if i not in set(valid)]
    if len(valid) > 1:
        distance = np.clip(1-abs(spearman[np.ix_(valid, valid)]), 0, 1)
        distance = (distance + distance.T)/2
        np.fill_diagonal(distance, 0)
        labels = fcluster(linkage(squareform(distance, checks=True), method='complete'),
                          t=1-threshold, criterion='distance')
        groups += [valid[labels == k].tolist() for k in sorted(set(labels))]
    elif len(valid):
        groups.append(valid.tolist())
    records = []
    for group in sorted(groups, key=lambda g: min(g)):
        features = sorted(names[i] for i in group)
        payload = json.dumps(features, separators=(',', ':')).encode()
        records.append(dict(group_id=hashlib.sha256(payload).hexdigest()[:20], features=features))
        if len(group) > 1:
            values = abs(spearman[np.ix_(group, group)])
            assert values.min() >= threshold-1e-12
    assert sorted(f for g in records for f in g['features']) == sorted(names[i] for i in selected)
    return records


def summaries(matrix, prefix):
    good = np.isfinite(matrix)
    n = good.sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        values = np.nanquantile(matrix, [.1, .5, .9], axis=0)
        absolute = np.nanmedian(abs(matrix), axis=0)
    answer = {prefix+'_valid': n, prefix+'_q10': values[0], prefix+'_median': values[1],
              prefix+'_q90': values[2], prefix+'_median_abs': absolute}
    for threshold, tag in [(0.9, '90'), (0.8, '80')]:
        count = ((abs(matrix) >= threshold) & good).sum(axis=0)
        answer[prefix+'_count_'+tag] = count
        answer[prefix+'_fraction_'+tag] = np.divide(count, n, out=np.full(len(n), np.nan), where=n>0)
    return answer


def family(name):
    if name.startswith(('Diff_RS_ZB_', 'Ratio_RS_ZB_')):
        operation, _, _, coefficient, order, aggregate = name.split('_')
        return dict(family='recursion', operation=operation, coefficient=coefficient,
                    order=int(order), aggregate=aggregate)
    return dict(family='atomic_or_derived', operation='', coefficient='', order=0, aggregate='')


def audit_level(dataset, level, path, expected, out, group_stream):
    assert sha(path) == expected['archive_sha256'], str(path)
    with h5py.File(path, 'r') as h:
        assert h.attrs['packing_complete'] and not h.attrs['fixed70_30_used']
        assert h.attrs['protocol_sha256'] == expected['protocol_sha256']
        assert h.attrs['weighting_method'] == 'validation_calibrated_query_precision'
        x = h['raw_descriptors'][:]
        names = h['feature_names'].asstr()[:].tolist()
        ids = h['compound_ids'].asstr()[:].tolist()
        mask = h['selected_mask'][:]
        fit = h['fit_index'][:]
        val = h['calibration_index'][:]
        train = h['outer_train_index'][:]
        test = h['outer_test_index'][:]
        assert h['complete'][:].all() and h['ensemble_complete'][:].all()
    n, p = x.shape
    assert p == 24+12*level and n == (82 if dataset=='D1' else 78)
    assert mask.shape == (150, 20, p) and fit.shape[:2] == (150, 20)
    assert len(set(names)) == p and len(set(ids)) == n and np.isfinite(x).all()
    if level:
        assert sum(name.startswith(('Diff_RS_ZB_', 'Ratio_RS_ZB_')) for name in names) == 12*level
    by_name = {name:i for i, name in enumerate(names)}
    np.testing.assert_allclose(x[:, by_name['r_pi']], abs(x[:, by_name['r_p_A']]-x[:, by_name['r_s_A']])+abs(x[:, by_name['r_p_B']]-x[:, by_name['r_s_B']]), rtol=0, atol=1e-15)
    rows, cols = np.triu_indices(p, 1)
    count = len(rows)
    member_p = np.full((3000, count), np.nan)
    member_s = np.full_like(member_p, np.nan)
    outer_p = np.full((150, count), np.nan)
    outer_s = np.full_like(outer_p, np.nan)
    co = np.zeros(count, dtype=int)
    ensemble_co = np.zeros(count, dtype=int)
    flags = {tag:np.zeros(p, dtype=int) for tag in ['90', '80']}
    ensemble_flags = {tag:np.zeros(p, dtype=int) for tag in ['90', '80']}
    constants = np.zeros(p, dtype=int)
    members, ensembles = [], []
    for split in range(150):
        assert len(set(train[split]) & set(test[split])) == 0
        assert sorted(np.r_[train[split], test[split]]) == list(range(n))
        for member in range(20):
            fitting, validation = fit[split, member], val[split, member]
            assert len(set(fitting)) == len(fitting) and len(set(validation)) == len(validation)
            assert not (set(fitting) & set(validation))
            assert set(fitting) | set(validation) == set(train[split])
            selected = np.flatnonzero(mask[split, member])
            a = x[np.ix_(fitting, selected)]
            pr, sp, exact, near, good = correlations(a)
            rr, cc = np.triu_indices(len(selected), 1)
            full = selected[rr]*p - selected[rr]*(selected[rr]+1)//2 + selected[cc]-selected[rr]-1
            np.testing.assert_array_equal(rows[full], selected[rr])
            np.testing.assert_array_equal(cols[full], selected[cc])
            member_p[split*20+member, full] = pr[rr, cc]
            member_s[split*20+member, full] = sp[rr, cc]
            co[full] += 1
            constants[selected[~good]] += 1
            record = dict(dataset=dataset, level=level, split=split, member=member,
                          selected=len(selected), valid_nonconstant=int(good.sum()),
                          exact_constants=int(exact.sum()), near_constants=int((near & ~exact).sum()),
                          undefined_pairs=int((~np.isfinite(pr[rr, cc])).sum()),
                          selected_features=json.dumps([names[i] for i in selected]))
            for threshold, tag in [(0.9, '90'), (0.8, '80')]:
                strong = (abs(pr)>=threshold) | (abs(sp)>=threshold)
                np.fill_diagonal(strong, False)
                affected = strong.any(axis=1)
                flags[tag][selected[affected]] += 1
                record['strong_pairs_'+tag] = int(np.triu(strong, 1).sum())
                record['affected_features_'+tag] = int(affected.sum())
            if good.any():
                z = a[:, good]-a[:, good].mean(axis=0)
                z /= z.std(axis=0)
                sv = np.linalg.svd(z, compute_uv=False)
                tolerance = max(z.shape)*np.finfo(float).eps*sv[0]
                rank = int((sv>tolerance).sum())
                energy = sv**2 / (sv**2).sum()
                record.update(numerical_rank=rank, effective_rank=float(np.exp(-np.sum(energy[energy>0]*np.log(energy[energy>0])))),
                              condition_number=float(sv[0]/sv[-1]) if rank == z.shape[1] else np.nan)
            else:
                record.update(numerical_rank=0, effective_rank=0., condition_number=np.nan)
            members.append(record)
        active = mask[split].any(axis=0)
        # Entire outer-training pool is legitimate for ensemble-level grouping.
        pr, sp, exact, near, good = correlations(x[train[split]])
        both = active[rows] & active[cols]
        ensemble_co += both
        outer_p[split, both] = pr[rows[both], cols[both]]
        outer_s[split, both] = sp[rows[both], cols[both]]
        groups = groups_from_training(sp, active, names, .9)
        group_stream.write(json.dumps(dict(dataset=dataset, level=level, split=split, groups=groups))+'\n')
        record = dict(dataset=dataset, level=level, split=split, active_features=int(active.sum()),
                      non_singleton_groups=sum(len(g['features'])>1 for g in groups),
                      features_in_groups=sum(len(g['features']) for g in groups if len(g['features'])>1))
        for threshold, tag in [(0.9, '90'), (0.8, '80')]:
            strong = ((abs(pr)>=threshold) | (abs(sp)>=threshold)) & active[:, None] & active[None, :]
            np.fill_diagonal(strong, False)
            affected = strong.any(axis=1)
            ensemble_flags[tag] += affected
            record['strong_pairs_'+tag] = int(np.triu(strong, 1).sum())
            record['affected_features_'+tag] = int(affected.sum())
        ensembles.append(record)
    pairs = pd.DataFrame(dict(dataset=dataset, level=level, feature_a=[names[i] for i in rows],
                              feature_b=[names[i] for i in cols], eligible_members=3000,
                              co_selected_members=co, co_selection_fraction=co/3000,
                              ensemble_co_used_splits=ensemble_co))
    for matrix, prefix in [(member_p,'member_Pearson'), (member_s,'member_Spearman'),
                           (outer_p,'ensemble_Pearson'), (outer_s,'ensemble_Spearman')]:
        for key, value in summaries(matrix, prefix).items(): pairs[key] = value
    # Replay cached PFI means and join correlation diagnostics without new targets.
    losses = np.zeros((150, p, 20))
    cache = SOURCE/dataset/'results/PFI_CACHE.zip'
    with zipfile.ZipFile(cache) as z:
        for split in range(150):
            with np.load(io.BytesIO(z.read(f'level_{level:02d}/split_{split:03d}.npz')), allow_pickle=False) as saved:
                features = saved['features'].tolist()
                assert set(features) == {names[i] for i in np.flatnonzero(mask[split].any(axis=0))}
                indices = [by_name[f] for f in features]
                assert saved['loss'].shape == (len(features),20) and np.isfinite(saved['loss']).all()
                assert saved['test_compounds'].tolist() == [ids[i] for i in test[split]]
                losses[split,indices] = saved['loss']
    published = pd.read_csv(SOURCE/dataset/'results'/f'PFI_{dataset}_ALL_LEVELS.csv').query('level == @level').set_index('feature')
    frequency = pd.read_csv(SOURCE/dataset/'results/MEMBER_FEATURE_SELECTION_FREQUENCY.csv').query('level == @level').set_index('feature')
    feature_rows = []
    for i, name in enumerate(names):
        selections = int(mask[:,:,i].sum())
        np.testing.assert_allclose(losses[:,i].mean(),published.loc[name,'mean_MAE_increase'],rtol=1e-12,atol=1e-14)
        assert selections == int(frequency.loc[name,'selected_members'])
        row = dict(dataset=dataset, level=level, feature=name, **family(name), selected_members=selections,
                   eligible_members=3000, selection_fraction=selections/3000,
                   ensemble_presence=int(mask[:,:,i].any(axis=1).sum()), constant_when_selected=int(constants[i]),
                   mean_PFI=float(losses[:,i].mean()), PFI_split_SD=float(losses[:,i].mean(axis=1).std(ddof=0)))
        for tag in ['90','80']:
            row['member_affected_'+tag] = int(flags[tag][i])
            row['member_affected_fraction_'+tag] = flags[tag][i]/selections if selections else np.nan
            row['ensemble_affected_splits_'+tag] = int(ensemble_flags[tag][i])
        feature_rows.append(row)
    member_frame = pd.DataFrame(members)
    ensemble_frame = pd.DataFrame(ensembles)
    summary = dict(dataset=dataset, level=level, eligible_features=p, members=3000, ensembles=150,
                   mean_selected_features=float(member_frame.selected.mean()),
                   mean_effective_rank=float(member_frame.effective_rank.mean()),
                   mean_nonconstant_features=float(member_frame.valid_nonconstant.mean()),
                   rank_deficient_members=int((member_frame.numerical_rank < member_frame.valid_nonconstant).sum()),
                   members_with_constants=int((member_frame.exact_constants+member_frame.near_constants>0).sum()),
                   undefined_selected_pairs=int(member_frame.undefined_pairs.sum()),
                   all_PFI_means_and_selection_counts_reproduced=True,
                   mean_features_in_correlation_groups=float(ensemble_frame.features_in_groups.mean()))
    for tag in ['90','80']:
        summary['members_any_strong_pair_'+tag] = int((member_frame['strong_pairs_'+tag]>0).sum())
        summary['member_fraction_any_strong_pair_'+tag] = float((member_frame['strong_pairs_'+tag]>0).mean())
        summary['mean_member_strong_pairs_'+tag] = float(member_frame['strong_pairs_'+tag].mean())
        summary['mean_member_affected_features_'+tag] = float(member_frame['affected_features_'+tag].mean())
        summary['ensemble_fraction_any_strong_pair_'+tag] = float((ensemble_frame['strong_pairs_'+tag]>0).mean())
    return member_frame, ensemble_frame, pairs, pd.DataFrame(feature_rows), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, default=Path('/home/storage/kumarrn7/octet_binaries_ml/cuag_d_corrected_20261117'))
    args = parser.parse_args()
    out = ROOT/'analysis';out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ROOT/'code/SPECIFICATION.json').read_text())
    catalog_path = SOURCE/'analysis/MODEL_ARCHIVE_CATALOG.json'
    catalog = json.loads(catalog_path.read_text())
    sources = [a for a in catalog['archives'] if a['kind']=='KRR']
    assert len(sources)==18 and catalog['protocol_sha256']==spec['source_protocol_sha256']
    all_features, summaries_out, all_ensembles = [], [], []
    sources_verified = []
    with threadpool_limits(1), gzip.open(out/'MEMBER_DIAGNOSTICS.csv.gz','wt',newline='') as member_file, gzip.open(out/'SELECTED_PAIR_CORRELATIONS.csv.gz','wt',newline='') as pair_file, gzip.open(out/'GROUP_DEFINITIONS.jsonl.gz','wt') as group_file:
        for i, item in enumerate(sources):
            item=dict(item, protocol_sha256=catalog['protocol_sha256'])
            path=args.archive_root/item['archive']
            members, ensembles, pairs, features, summary = audit_level(item['dataset'], item['level'], path, item, out, group_file)
            members.to_csv(member_file,index=False,header=i==0)
            pairs.to_csv(pair_file,index=False,header=i==0)
            all_features.append(features);summaries_out.append(summary);all_ensembles.append(ensembles)
            sources_verified.append(dict(path=str(path),sha256=item['archive_sha256'],dataset=item['dataset'],level=item['level']))
            print(json.dumps(summary),flush=True)
    pd.concat(all_features,ignore_index=True).to_csv(out/'FEATURE_CORRELATION_PFI.csv',index=False)
    pd.concat(all_ensembles,ignore_index=True).to_csv(out/'ENSEMBLE_DIAGNOSTICS.csv',index=False)
    pd.DataFrame(summaries_out).to_csv(out/'LEVEL_SUMMARY.csv',index=False)
    dump(out/'AUDIT_VERIFIED.json',dict(passed=True,datasets=['D1','D2'],levels=list(range(9)),members=54000,ensembles=2700,
         source_protocol_sha256=catalog['protocol_sha256'],catalog_sha256=sha(catalog_path),source_archives=sources_verified,
         audit_source_sha256=sha(Path(__file__)),specification_sha256=sha(ROOT/'code/SPECIFICATION.json'),
         fitting_validation_and_outer_boundaries_checked=54000,all_cached_PFI_means_reproduced=True,
         all_selected_feature_counts_reproduced=True,raw_target_arrays_read=0,new_fits=0,new_SFS_searches=0,new_permutations=0,
         correlations_use_fitting_or_outer_training_only=True,grouping='complete linkage, absolute training Spearman >=0.9',
         overlapping_splits_are_not_independent=True))


if __name__=='__main__':
    main()
