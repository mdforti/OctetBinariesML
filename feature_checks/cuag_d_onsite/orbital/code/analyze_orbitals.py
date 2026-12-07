"""Audit and render completed paired orbital-resolution calculations.

All 150 outcomes are mandatory. Existing atomic-only controls are replayed
from their finalized packages; only the paired study avg/sp levels are new.
The original orbital-study plotting functions supply the palette and axes.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import h5py
import numpy as np
import pandas as pd
import run_orbital_cuag as run   # corrected Cu/Ag d level run

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parent/"analysis"   # outputs; HDF5 packages stay in results/
METRICS=('MAE','RMSE','R2','MaxAE')


def atomic_control(dataset,p):
    """Shared AtomF control with the corrected r_pi, as in the paper: the fair_test `base` variant
    (feature_checks/lattice_volume/fair_test, --fix-rpi), which reproduces RK's r_pi rerun."""
    atomic,y=run.data(dataset,'avg',0)
    main,main_y=run.load_dataset(dataset,run.REPO)
    main['r_pi']=(main.r_p_A-main.r_s_A).abs()+(main.r_p_B-main.r_s_B).abs()
    pd.testing.assert_frame_equal(atomic,main.loc[:,atomic.columns])
    pd.testing.assert_series_equal(y,main_y)
    pd.testing.assert_frame_equal(atomic,run.data(dataset,'sp',0)[0])
    base=run.REPO/f'feature_checks/lattice_volume/fair_test/results/base/{dataset}/results/level_00'
    out=[]
    for split,part in enumerate(p['partitions'][dataset]):
        stored=pd.read_csv(base/f'split_{split:03d}/predictions.csv').set_index('compound')
        for partition,key in [('train','training_compounds'),('test','test_compounds')]:
            sel=stored[stored.partition==partition]
            assert sorted(sel.index)==sorted(part[key])
            sel=sel.loc[part[key]]
            np.testing.assert_allclose(sel.reference_eV.to_numpy(),y.loc[part[key]].to_numpy(),rtol=0,atol=1e-12)
            out.append(dict(dataset=dataset,level=0,feature_set='AtomF',split=split,partition=partition,
                method=run.core.METHOD,**dict(zip(METRICS,run.metrics(sel.reference_eV.to_numpy(),sel.prediction_C_eV.to_numpy())))))   # C = compound-dependent weighting
    rows=pd.DataFrame(out)
    test=rows[rows.partition=='test']
    paper={'D1':(0.0955073844922729,2),'D2':(0.09172512441908003,2)}[dataset]   # WEIGHTING_BASE_RPI.csv, column C
    np.testing.assert_allclose(test.RMSE.mean(),paper[0],rtol=1e-9); assert int((test.R2<0).sum())==paper[1]
    copies=[]
    for variant in ('avg','sp'):
        copy=rows.copy();copy['variant']=variant;copy['new_fit']=False;copies.append(copy)
    return pd.concat(copies,ignore_index=True),dict(source=str(base.relative_to(run.REPO)),
        r_pi_corrected=True,paper_AtomF_test_RMSE_and_failed_splits_reproduced=True)


def audit_package(path,dataset,variant,level,p):
    output=[];channels=[]
    with h5py.File(path,'r') as h:
        assert h.attrs['protocol_sha256']==p['protocol_sha256']
        assert h['complete'][:].all() and h['ensemble_complete'][:].all()
        assert h.attrs['fixed70_30_used']==False and h.attrs['weighting_method']==run.core.METHOD
        X,y=run.data(dataset,variant,level)
        assert h['compound_ids'].asstr()[:].tolist()==X.index.tolist()
        assert h['feature_names'].asstr()[:].tolist()==X.columns.tolist()
        np.testing.assert_array_equal(h['raw_descriptors'][:],X.to_numpy())
        np.testing.assert_array_equal(h['reference_targets_eV_per_atom'][:],y.to_numpy())
        for split,part in enumerate(p['partitions'][dataset]):
            prediction=h['prediction'][split];score=h['score'][split]
            scales=h['calibration_scale'][split]
            assert np.isfinite(prediction).all() and np.isfinite(score).all() and (score>0).all()
            mask=h['selected_mask'][split]
            assert mask.any(axis=1).all()
            cv=h['cv_mse'][split]
            assert np.isfinite(cv).all()
            np.testing.assert_array_equal(np.argmin(cv.mean(axis=2),axis=1),h['candidate'][split])
            for j,member in enumerate(part['members']):
                fi=h['fit_index'][split,j];vi=h['calibration_index'][split,j]
                assert X.index[fi].tolist()==member['fit_compounds']
                assert X.index[vi].tolist()==member['own_validation_compounds']
                assert set(X.index[fi]).isdisjoint(X.index[vi])
                assert (set(X.index[fi])|set(X.index[vi])).isdisjoint(part['test_compounds'])
                # Audit the same own-validation batch used during calibration.
                # Full-query batching can change a kernel product's last bits.
                selected=np.flatnonzero(mask[j])
                params=list(run.ParameterGrid(p['tuning']['grid']))[int(h['candidate'][split,j])]
                model=run.final_storage.ArrayPipeline(X.to_numpy()[fi][:,selected],h['dual'][split,j],
                    h['statistics'][split,j][selected],params)
                runtime=run.core.prepare_member(model,X.columns[selected].tolist())
                own_prediction,own_score=run.core.member_prediction_and_score(runtime,X.iloc[vi])
                np.testing.assert_allclose(run.core.scale_from_validation(y.to_numpy()[vi],own_prediction,own_score),
                    scales[j],rtol=1e-6,atol=1e-10,
                    err_msg=f'Cross-platform calibration replay: {dataset}/{variant}/Rec{level}/split{split}/member{j}')
                assert h['training_data_sha256'][split,j].decode()==run.table_hash(X.iloc[fi],y.iloc[fi])
                path_scores=h['sfs_cv_mse'][split,j]
                assert np.isfinite(path_scores).all()
                assert int(np.argmin(path_scores))+1==int(mask[j].sum())
                names=X.columns[mask[j]].tolist()
                channels.append(dict(dataset=dataset,variant=variant,level=level,split=split,member=j,
                    selected_total=len(names),selected_s=sum('_s_' in n and n.startswith(('Diff_','Ratio_')) for n in names),
                    selected_p=sum('_p_' in n and n.startswith(('Diff_','Ratio_')) for n in names),
                    selected_atomic=sum(not n.startswith(('Diff_','Ratio_')) for n in names)))
            combined,weights=run.core.combine(prediction.T,(score*scales[:,None]).T)
            np.testing.assert_allclose(combined,h['ensemble_prediction'][split],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(weights,h['ensemble_weights'][split],rtol=1e-12,atol=1e-12)
            for number,(partition,key) in enumerate([('train','training_compounds'),('test','test_compounds')]):
                ix=X.index.get_indexer(part[key])
                values=run.metrics(y.to_numpy()[ix],combined[ix])
                np.testing.assert_allclose(values,h['metrics'][split,number],rtol=1e-12,atol=1e-12)
                output.append(dict(dataset=dataset,variant=variant,level=level,
                    feature_set=f'AtomF+Rec{level}',split=split,partition=partition,
                    method=run.core.METHOD,new_fit=True,**dict(zip(METRICS,values))))
    return output,channels


def plotting_functions():
    notebook=run.read(run.REPO/'sp_orbital_study/sp_vs_averaged_results.ipynb')
    functions={}
    for cell in notebook['cells']:
        if cell.get('cell_type')!='code':continue
        source=''.join(cell.get('source',[]))
        try:tree=ast.parse(source)
        except SyntaxError:continue
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in ('style_axis','draw_metric'):
                functions[node.name]=node
    assert set(functions)=={'style_axis','draw_metric'}
    return functions


def render(dataset,rows,destination):
    os.environ['MPLCONFIGDIR']=str(run.OUT/'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    canon=['none']+[f'ab{i}' for i in range(1,9)]
    models=['AtomF']+[f'AtomF+Rec{sub}' for sub in '₁₂₃₄₅₆₇₈']
    curves=dict(avg=dict(label='Paired averaged',color='#000080',ls='-',mk='s'),
        sp=dict(label=r'Paired $s/p$ resolved',color='#ff7f0e',ls='--',mk='o'))
    current_partition=['test']
    def stats(ds,variant,level,metric):
        lv=0 if level=='none' else int(level[2:])
        values=rows.loc[(rows.variant==variant)&(rows.level==lv)&(rows.partition==current_partition[0]),metric].to_numpy()
        assert len(values)==150
        return dict(mean=values.mean(),std=values.std(ddof=0))
    namespace=dict(np=np,CANON=canon,MODELS=models,CURVES=curves,stats=stats)
    for node in plotting_functions().values():
        exec(compile(ast.Module(body=[node],type_ignores=[]),'original_orbital_plot_functions','exec'),namespace)
    destination.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,4,figsize=(13.5,7.2),sharex=True)
    labels=('MAE (eV/atom)','RMSE (eV/atom)',r'$R^2$','MaxAE (eV/atom)')
    for row,partition in enumerate(('train','test')):
        current_partition[0]=partition
        for col,(metric,label) in enumerate(zip(METRICS,labels)):
            namespace['draw_metric'](axes[row,col],dataset,metric,label,xlabels=(row==1))
            axes[row,col].set_title(f'{dataset}: outer {partition}',fontsize=11)
    axes[0,0].legend(frameon=False,fontsize=9)
    # R2 axes include every finite outcome's mean/SD; no zero-floor clipping.
    fig.suptitle('Matched averaged and orbital-resolved inputs; mean ± split SD, 150 outer splits',fontsize=12)
    fig.tight_layout()
    fig.savefig(destination/'orbital_resolution_train_test_all_metrics.pdf',bbox_inches='tight')
    plt.close(fig)


def analyze(dataset):
    p=run.protocol()
    frames=[];channels=[]
    controls,control_audit=atomic_control(dataset,p);frames.append(controls)
    for level in range(1,9):
        for variant in ('avg','sp'):
            records,selected=audit_package(run.package_path(dataset,variant,level),dataset,variant,level,p)
            frames.append(pd.DataFrame(records));channels.extend(selected)
            print(dataset,variant,level,'all150 ensembles / 3000 members verified',flush=True)
    rows=pd.concat(frames,ignore_index=True)
    assert len(rows)==5400 and np.isfinite(rows[list(METRICS)].to_numpy()).all()
    destination=RESULTS/dataset/'results';destination.mkdir(parents=True,exist_ok=True)
    rows.to_csv(destination/'PER_SPLIT_METRICS.csv',index=False)
    summaries=[];differences=[]
    for (variant,level,partition),group in rows.groupby(['variant','level','partition'],sort=True):
        record=dict(dataset=dataset,variant=variant,level=int(level),partition=partition,n_splits=len(group),
            negative_R2_splits=int((group.R2<0).sum()))
        assert len(group)==150
        for metric in METRICS:
            values=group[metric].to_numpy()
            record.update({metric+'_mean':float(values.mean()),metric+'_std':float(values.std(ddof=0)),
                metric+'_median':float(np.median(values)),metric+'_min':float(values.min()),metric+'_max':float(values.max())})
        summaries.append(record)
    for (level,partition),group in rows.groupby(['level','partition'],sort=True):
        avg=group[group.variant=='avg'].set_index('split').sort_index()
        sp=group[group.variant=='sp'].set_index('split').sort_index()
        for metric in METRICS:
            delta=(sp[metric]-avg[metric]).to_numpy()
            differences.append(dict(dataset=dataset,level=int(level),partition=partition,metric=metric,
                n_pairs=150,sp_minus_avg_mean=float(delta.mean()),sp_minus_avg_split_SD=float(delta.std(ddof=0)),
                sp_better_split_count=int((delta>0).sum() if metric=='R2' else (delta<0).sum()),
                equal_split_count=int((delta==0).sum())))
    pd.DataFrame(summaries).to_csv(destination/'ALL_METRICS.csv',index=False)
    pd.DataFrame(differences).to_csv(destination/'PAIRED_SP_MINUS_AVG.csv',index=False)
    pd.DataFrame(channels).to_csv(destination/'SELECTED_CHANNEL_COUNTS.csv',index=False)
    render(dataset,rows,RESULTS/dataset/'plots')
    run.write(destination/'FINAL_AUDIT.json',dict(dataset=dataset,UTC=run.now(),protocol_sha256=p['protocol_sha256'],
        completed_new_members=48000,completed_new_ensembles=2400,new_AtomF_fits=0,
        analysis_source_sha256=run.core.sha256(Path(__file__)),
        plotting_functions_source_sha256=run.core.sha256(run.REPO/'sp_orbital_study/sp_vs_averaged_results.ipynb'),
        every_member_calibration_and_parameter_choice_replayed=True,
        cross_platform_calibration_replay_tolerance=dict(rtol=1e-6,atol=1e-10,stored_scales_predictions_and_weights_unchanged=True),
        all_outer_compound_and_member_partitions_checked=True,
        all150_ensemble_metrics_and_weights_replayed_per_arm_level=True,
        uncertainty_display='Population SD across existing150 development splits; not a confidence interval for independent repetitions.',
        AtomicF_control=control_audit,manuscript_updated=False,
        interpretation='Paired avg/sp share saved orbital BOP runs. The main-paper averaged descriptors differ and remain unchanged.'))
    print(dataset,'AUDIT AND PLOTS COMPLETE',destination,flush=True)


def ready_for_analysis(state):
    if state.get('completed_members')!=48000 or state.get('stopping') or state.get('failures_this_run',0):
        return False
    if 'plan_sha256' in state:
        return state.get('state')=='complete' and state.get('all_packages_closed') is True
    return True


def watch(dataset):
    status=run.OUT/dataset/'STATUS.json'
    while True:
        if status.exists():
            state=run.read(status)
            parallel_plan=RESULTS/'PARALLEL_PLAN.json'
            if parallel_plan.exists() and state.get('plan_sha256')!=run.read(parallel_plan)['plan_sha256']:
                # During migration the legacy parent is deliberately draining.
                # Wait for the reviewed parallel coordinator to take ownership.
                time.sleep(10)
                continue
            if ready_for_analysis(state):
                # The final status may precede package closure by a few seconds.
                with (run.OUT/dataset/'coordinator.lock').open('a+') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if ready_for_analysis(run.read(status)):
                        analyze(dataset)
                        return
            if state.get('stopping') or state.get('failures_this_run',0):
                raise RuntimeError('Campaign reports a failure/stopping state; review before analysis.')
        time.sleep(30)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['analyze','watch','start'])
    parser.add_argument('--dataset',choices=['D1','D2'],required=True)
    a=parser.parse_args()
    if a.action=='start':
        destination=run.OUT/a.dataset;destination.mkdir(parents=True,exist_ok=True)
        with (destination/'analysis.log').open('ab',buffering=0) as output:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'watch','--dataset',a.dataset],
                stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        run.write(destination/'ANALYSIS_LAUNCH.json',dict(pid=process.pid,UTC=run.now()))
        print(a.dataset,'postprocessing watcher started',process.pid)
    elif a.action=='watch':watch(a.dataset)
    else:analyze(a.dataset)


if __name__=='__main__':main()
