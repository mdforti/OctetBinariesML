"""Independently check audit counts, correlation arithmetic and group summaries."""
from pathlib import Path
import ast, gzip, hashlib, json, subprocess, os
import numpy as np
import pandas as pd
import h5py
from scipy.linalg import svdvals
import audit

ROOT=audit.ROOT


def main():
    out=ROOT/'analysis'
    summary=pd.read_csv(out/'LEVEL_SUMMARY.csv')
    features=pd.read_csv(out/'FEATURE_CORRELATION_PFI.csv')
    members=pd.read_csv(out/'MEMBER_DIAGNOSTICS.csv.gz')
    ensembles=pd.read_csv(out/'ENSEMBLE_DIAGNOSTICS.csv')
    pairs=pd.read_csv(out/'SELECTED_PAIR_CORRELATIONS.csv.gz')
    assert len(summary)==18 and len(members)==54000 and len(ensembles)==2700 and len(features)==1296
    assert not members.duplicated(['dataset','level','split','member']).any()
    a=json.loads((out/'AUDIT_VERIFIED.json').read_text())
    assert a['passed'] and audit.sha(ROOT/'code/audit.py')==a['audit_source_sha256']
    identities=[];checked=0;boundary_checks=0
    for item in a['source_archives']:
        ds,l=item['dataset'],item['level']
        assert audit.sha(item['path'])==item['sha256']
        with h5py.File(item['path'],'r') as h:
            names=h['feature_names'].asstr()[:].tolist();x=h['raw_descriptors'][:]
            mask=h['selected_mask'][:];fit=h['fit_index'][:];val=h['calibration_index'][:]
            train=h['outer_train_index'][:];test=h['outer_test_index'][:]
        m=members.query('dataset==@ds and level==@l').sort_values(['split','member'])
        s=summary.query('dataset==@ds and level==@l').iloc[0]
        p=pairs.query('dataset==@ds and level==@l');f=features.query('dataset==@ds and level==@l').set_index('feature')
        selected=mask.reshape(3000,len(names)).astype(np.int64)
        np.testing.assert_array_equal(selected.sum(axis=1),m.selected)
        assert len(p)==len(names)*(len(names)-1)//2
        co=selected.T@selected
        for row in p.itertuples():
            i,j=names.index(row.feature_a),names.index(row.feature_b)
            assert row.co_selected_members==co[i,j]
        assert int(p.co_selected_members.sum())==int((m.selected*(m.selected-1)//2).sum())
        for prefix,denominator in [('member_Pearson','co_selected_members'),('member_Spearman','co_selected_members'),('ensemble_Pearson','ensemble_co_used_splits'),('ensemble_Spearman','ensemble_co_used_splits')]:
            assert ((p[prefix+'_valid']>=0)&(p[prefix+'_valid']<=p[denominator])).all()
            for tag in ['90','80']:
                valid=p[prefix+'_valid'];count=p[prefix+'_count_'+tag]
                assert ((count>=0)&(count<=valid)).all()
                np.testing.assert_allclose(p[prefix+'_fraction_'+tag],count/valid,rtol=1e-12,atol=1e-14,equal_nan=True)
        for split in range(150):
            assert not (set(train[split])&set(test[split]))
            for member in range(20):
                assert set(fit[split,member])|set(val[split,member])==set(train[split])
                assert not (set(fit[split,member])&set(val[split,member]));boundary_checks+=1
                row=m.iloc[split*20+member]
                assert json.loads(row.selected_features)==[name for name,chosen in zip(names,mask[split,member]) if chosen]
        for split,member in [(0,0),(73,7),(149,19)]:
            cols=np.flatnonzero(mask[split,member]);data=pd.DataFrame(x[np.ix_(fit[split,member],cols)])
            pc=data.corr(method='pearson').to_numpy();sc=data.corr(method='spearman').to_numpy()
            ar,br,_,_,_=audit.correlations(data.to_numpy())
            np.testing.assert_allclose(pc,ar,rtol=1e-11,atol=1e-12,equal_nan=True)
            np.testing.assert_allclose(sc,br,rtol=1e-11,atol=1e-12,equal_nan=True)
            row=m.iloc[split*20+member]
            for threshold,tag in [(.9,'90'),(.8,'80')]:
                strong=(abs(pc)>=threshold)|(abs(sc)>=threshold);np.fill_diagonal(strong,False)
                assert row['strong_pairs_'+tag]==int(np.triu(strong,1).sum())
                assert row['affected_features_'+tag]==int(strong.any(axis=1).sum())
            z=(data-data.mean())/data.std(ddof=0);sv=svdvals(z.to_numpy())
            assert row.numerical_rank==int((sv>max(z.shape)*np.finfo(float).eps*sv[0]).sum())
            checked+=1
        for tag in ['90','80']:
            assert s['members_any_strong_pair_'+tag]==int((m['strong_pairs_'+tag]>0).sum())
            assert int(f['member_affected_'+tag].sum())==int(m['affected_features_'+tag].sum())
        if l==8:
            def col(name):return x[:,names.index(name)]
            residual=float(np.max(abs(col('Val_elec_A')+col('Val_elec_B')-8)))
            identities.append(dict(dataset=ds,equation='Val_elec_A + Val_elec_B = 8',max_abs_residual=residual,verified_to_1e_12=residual<=1e-12))
            for op in ['Diff','Ratio']:
                for coefficient in ['a','b']:
                    for order in range(1,9):
                        base=f'{op}_RS_ZB_{coefficient}_{order}_'
                        residual=float(np.max(abs(col(base+'ave')-.5*(col(base+'min')+col(base+'max')))))
                        identities.append(dict(dataset=ds,equation=f'{base}ave = ({base}min + {base}max)/2',max_abs_residual=residual,verified_to_1e_12=residual<=1e-12))
    pd.DataFrame(identities).to_csv(out/'DATA_IDENTITY_CHECKS.csv',index=False)
    # Independently reproduce every group mean and exact-membership denominator.
    gp=pd.read_csv(out/'GROUP_PFI_PER_SPLIT.csv.gz');gs=pd.read_csv(out/'GROUP_PFI_EXACT_MEMBERSHIP_SUMMARY.csv')
    with gzip.open(out/'GROUP_DEFINITIONS.jsonl.gz','rt') as stream:
        definitions=[json.loads(line) for line in stream]
    expected={(r['dataset'],r['level'],r['split'],g['group_id']):json.dumps(g['features'])
              for r in definitions for g in r['groups'] if len(g['features'])>1}
    assert len(gp)==len(expected) and not gp.duplicated(['dataset','level','split','group_id']).any()
    for row in gp.itertuples():
        values=np.asarray(json.loads(row.permutation_losses));individual=np.asarray(json.loads(row.sum_individual_permutation_losses))
        assert values.shape==individual.shape==(20,) and np.isfinite(values).all() and np.isfinite(individual).all()
        np.testing.assert_allclose([values.mean(),individual.mean(),values.mean()-individual.mean()],
             [row.group_PFI,row.sum_individual_PFI,row.group_minus_individual_sum],rtol=1e-11,atol=1e-13)
        names=json.loads(row.features)
        assert row.features==expected[(row.dataset,row.level,row.split,row.group_id)]
        assert len(names)==row.n_features and len(set(names))==row.n_features
        assert hashlib.sha256(json.dumps(sorted(names),separators=(',',':')).encode()).hexdigest()[:20]==row.group_id
    grouped={key:g for key,g in gp.groupby(['dataset','level','group_id'])}
    assert len(grouped)==len(gs)
    for row in gs.itertuples():
        g=grouped[(row.dataset,row.level,row.group_id)]
        assert len(g)==row.splits_present and g.features.nunique()==1
        np.testing.assert_allclose([g.group_PFI.mean(),g.group_PFI.std(ddof=0),g.sum_individual_PFI.mean(),len(g)/150],
              [row.mean_group_PFI,row.group_PFI_split_SD,row.mean_sum_individual_PFI,row.fraction_of_150],rtol=1e-11,atol=1e-13)
    verification=pd.read_csv(out/'GROUP_PFI_CASE_VERIFICATION.csv')
    assert len(verification)==2700 and int(verification.groups.sum())==len(gp)
    assert verification.baseline_max_difference.max()<1e-7
    # Report remaining cross-group exact constraints; grouped PFI is not a full conditional sampler.
    lookup={}
    with gzip.open(out/'GROUP_DEFINITIONS.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line);lookup[(r['dataset'],r['level'],r['split'])]=r['groups']
    cross=[]
    for ds in ['D1','D2']:
        identity=pd.DataFrame(identities).query('dataset==@ds and verified_to_1e_12')
        for level in range(9):
            for split in range(150):
                groups=lookup[(ds,level,split)];where={f:g['group_id'] for g in groups for f in g['features']}
                for row in identity.itertuples():
                    if row.equation.startswith('Val_'):fields=['Val_elec_A','Val_elec_B']
                    else:
                        base=row.equation.split('ave =')[0];fields=[base+kind for kind in ['ave','min','max']]
                    if all(f in where for f in fields):
                        cross.append(dict(dataset=ds,level=level,split=split,equation=row.equation,
                                          groups_spanned=len({where[f] for f in fields}),kept_together=len({where[f] for f in fields})==1))
    pd.DataFrame(cross).to_csv(out/'EXACT_CONSTRAINT_GROUP_COVERAGE.csv.gz',index=False)
    for p in (ROOT/'code').glob('*.py'):ast.parse(p.read_text())
    # Only this task's completed worker processes are checked; unrelated jobs are untouched.
    proc=subprocess.run(['ps','-u',str(os.getuid()),'-o','pid=,args='],stdout=subprocess.PIPE,universal_newlines=True,check=True)
    alive=[]
    for line in proc.stdout.splitlines():
        parts=line.split()
        if len(parts)>2 and 'python' in Path(parts[1]).name and any('feature_correlation_audit/code/'+name in part for part in parts[2:] for name in ['audit.py','grouped_pfi.py']):alive.append(line)
    assert not alive,alive
    audit.dump(out/'INDEPENDENT_VERIFICATION.json',dict(passed=True,all54000_selected_lists_and_boundaries_checked=True,
        independent_pandas_Pearson_Spearman_and_scipy_SVD_members=checked,all_pair_coselection_counts_checked=True,
        group_permutation_means_checked=len(gp),all_exact_group_summaries_checked=True,
        source_archive_hashes_rechecked=18,raw_targets_read_by_this_verifier=0,model_fits=0,
        data_identity_checks=len(identities),remaining_cross_group_constraints_explicit=True,
        completed_audit_workers_still_running=len(alive),verification_source_sha256=audit.sha(Path(__file__))))
    print(json.dumps(dict(passed=True,members=len(members),pairs=len(pairs),group_cases=len(gp),independent_members=checked,
          exact_identity_checks=len(identities),workers_running=len(alive)),indent=2))


if __name__=='__main__':main()
