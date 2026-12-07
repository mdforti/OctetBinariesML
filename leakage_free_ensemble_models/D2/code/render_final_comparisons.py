"""Plot saved paper/final metrics and horizontal three-descriptor KRR benchmarks.

This script performs no feature selection, model fitting, calibration or scoring.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'octet_final_plots'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASET='D2'
ROOT=Path(__file__).resolve().parent.parent
REPO=ROOT.parent.parent
PANELS=[('MAE_mean','Mean MAE (eV/atom)'),('RMSE_mean','Mean RMSE (eV/atom)'),
    ('R2_mean','Mean R²'),('MaxAE_mean','Mean split MaxAE (eV/atom)'),
    ('maximum_split_MAE','Maximum split MAE (eV/atom)'),('maximum_split_RMSE','Maximum split RMSE (eV/atom)'),
    ('maximum_individual_error','Worst individual error (eV/atom)'),('negative_R2_splits','Splits with negative R²')]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_metrics(dataset,choice):
    records=[];sources={}
    if choice in ('fixed-three','both'):
        folder=ROOT/'reference_fixed_three_features'
        path=folder/'SUMMARY_ALL_METRICS.csv'
        audit=json.loads((folder/'INDEPENDENT_AUDIT.json').read_text())
        matched=json.loads((folder/'FEATURES_AND_SPLITS_VERIFIED.json').read_text())
        assert audit['passed'] and matched['passed']
        assert matched['all150_outer_splits_match_final_ensemble_compound_IDs']
        assert matched['fixed_three_features_in_every_no_SFS_member'] and matched['no70_30']
        frame=pd.read_csv(path)
        frame=frame[frame.feature_set=='published_squared'].copy()
        assert len(frame)==2 and set(frame.partition)=={'train','test'} and (frame.outer_splits==150).all()
        frame['reference_version']='corrected_three_descriptors_no_SFS'
        frame['reference_label']='Reference KRR: 3 corrected descriptors, no SFS'
        frame['source_csv']=str(path.relative_to(REPO))
        for key,_ in PANELS:assert np.isfinite(frame[key]).all()
        records.append(frame)
        for f in (path,folder/'INDEPENDENT_AUDIT.json',folder/'FEATURES_AND_SPLITS_VERIFIED.json'):
            sources[str(f.relative_to(REPO))]=sha(f)
    if choice in ('paper','both'):
        n=82 if dataset=='D1' else 78
        path=REPO/f'KRR_ensamble_ML_model/krr_with_{n}_datapoints_ensemble/features_from_luca/ensemble_metrics_luca.csv'
        frame=pd.read_csv(path).rename(columns={'Set':'partition','Max_MAE':'maximum_split_MAE','Max_RMSE':'maximum_split_RMSE'})
        frame['partition']=frame.partition.str.lower()
        assert len(frame)==2 and set(frame.partition)=={'train','test'}
        frame['dataset']=dataset;frame['outer_splits']=150
        frame['reference_version']='original_local_paper_three_descriptor_KRR'
        frame['reference_label']='Original paper 3-descriptor KRR reference'
        frame['source_csv']=str(path.relative_to(REPO))
        for key,_ in PANELS:
            if key not in frame:frame[key]=np.nan
        records.append(frame)
        sources[str(path.relative_to(REPO))]=sha(path)
    return (pd.concat(records,ignore_index=True) if records else pd.DataFrame()),sources


def render_dataset(data,dataset,output,reference_choice='both'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    methodcol='method' if 'method' in data.columns else 'protocol'
    if dataset=='D1':
        methods=['original_saved_global_SFS_70_30_REFERENCE','validation_calibrated_query_precision'];fit,cal=65,8
    elif dataset=='D2':
        methods=['paper_global_SFS_70_30_reference','validation_calibrated_query_precision'];fit,cal=63,7
    else:raise ValueError(dataset)
    references,sources=reference_metrics(dataset,reference_choice)
    if not references.empty:references.to_csv(output/'REFERENCE_HORIZONTAL_LINES.csv',index=False)
    provenance=dict(dataset=dataset,feature_level_methods=methods,feature_level_curves=2,
        reference_choice=reference_choice,reference_sources_sha256=sources,
        generator_sha256=sha(Path(__file__)),
        feature_level_source_csv='results/ALL_NINE_COMPARISON_ALL_METRICS.csv',
        feature_level_source_sha256=sha(ROOT/'results/ALL_NINE_COMPARISON_ALL_METRICS.csv'),
        new_fits=0,new_SFS_searches=0,metric_values_changed=False,panels={})
    for partition in ('train','test'):
        fig,axes=plt.subplots(2,4,figsize=(18,10))
        provenance['panels'][partition]={}
        for ax,(key,title) in zip(axes.flat,PANELS):
            values={}
            for method,label,color,marker in zip(methods,
                    ['Paper feature-level ensembles','Final corrected feature-level ensembles'],
                    ['#777777','#009E73'],['o','D']):
                group=data[(data.partition==partition)&(data[methodcol]==method)].sort_values('level')
                assert len(group)==9 and group.level.tolist()==list(range(9))
                line,=ax.plot(group.level,group[key],marker=marker,label=label,color=color,lw=1.6,ms=4)
                np.testing.assert_array_equal(line.get_xdata(),group.level)
                np.testing.assert_allclose(line.get_ydata(),group[key],rtol=0,atol=0,equal_nan=True)
                values[method]=[None if pd.isna(value) else float(value) for value in group[key]]
            if not references.empty:
                for _,row in references[references.partition==partition].iterrows():
                    value=row[key]
                    if pd.isna(value):
                        values[row.reference_version]=None
                        continue
                    corrected=row.reference_version=='corrected_three_descriptors_no_SFS'
                    line=ax.axhline(float(value),color='#E69F00' if corrected else '#6A3D9A',
                        linestyle='--' if corrected else ':',lw=1.8,label=row.reference_label)
                    np.testing.assert_array_equal(line.get_ydata(),[float(value),float(value)])
                    values[row.reference_version]=float(value)
            provenance['panels'][partition][key]=values
            ax.set_xticks(range(9),['AtomF']+[f'Rec{k}' for k in range(1,9)],rotation=40,fontsize=8)
            ax.set_title(title,fontsize=11);ax.grid(alpha=.2)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.902),ncol=2,fontsize=9,frameon=False)
        fig.suptitle(f'{dataset} — {partition}: all nine feature levels, 150 original outer splits each\n'
            f'SFS on {fit} fitting compounds before KRR tuning; weights calibrated on {cal} member-validation compounds.',fontsize=13,y=.99)
        suffix='D2 preserves the original 78-compound subset.' if dataset=='D2' else 'D1 includes all 82 compounds.'
        reference_note={'fixed-three':'Dashed horizontal lines: corrected three-descriptor KRR without SFS, using this partition’s metric.',
                        'paper':'Dotted horizontal lines: the original local three-descriptor KRR values used in the paper.',
                        'both':'Dashed lines: corrected fixed-three KRR. Dotted lines: original local paper reference.',
                        'none':'No horizontal reference benchmark.'}[reference_choice]
        fig.text(.5,.018,f'{reference_note}\n{suffix} All splits retained. SDs are in the CSV. Unavailable historical metrics are left blank. Reused development partitions.',ha='center',fontsize=8.5)
        fig.tight_layout(rect=(0,.067,1,.85))
        for ext in ('png','pdf'):fig.savefig(output/f'ALL_NINE_{partition.upper()}_COMPARISON.{ext}',dpi=170)
        plt.close(fig)
    provenance['rendered_files_sha256']={p.name:sha(p) for p in sorted(output.iterdir()) if p.suffix in ('.png','.pdf')}
    (output/'PLOT_PROVENANCE.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
    print(dataset,'train/test plots completed; reference=',reference_choice,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--reference-model',choices=('fixed-three','paper','both','none'),default='both',
        help='Horizontal benchmarks; default shows both the old paper and corrected three-descriptor KRR references.')
    args=parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):parser.error('Use a new or empty output directory')
    data=pd.read_csv(ROOT/'results/ALL_NINE_COMPARISON_ALL_METRICS.csv')
    render_dataset(data,DATASET,args.output_dir,args.reference_model)


if __name__=='__main__':main()
