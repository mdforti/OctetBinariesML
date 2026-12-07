"""Reviewer-scoped outer-training selection with the original KRR architecture.

Candidate order is assessed by an inner split of OUTER TRAINING data. SFS is
refitted inside each such training partition; the entire twenty-KRR recipe is
then constructed there. Internal member-CV/calibration scores are training
diagnostics, not an independent assessment of shared SFS.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
import fcntl
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from stacking import (SharedConfig,fit_shared_ensemble,check_fold_boundaries,
                      predict_ensemble,load_ensemble,fingerprint,reweight_bundle)
from shared_sfs import training_inputs,original_parameter_grid
from fast_sfs import select_features
from moment_weights import fit_moment_weights
from run_test import sha256,write_json


@dataclass(frozen=True)
class OrderConfig(SharedConfig):
    def __post_init__(self):
        if not 0<=self.recursion_order<=8:
            raise ValueError('The paper provides atomic features and Rec1..Rec8')
        reference=asdict(self); reference['recursion_order']=4
        SharedConfig(**reference)


def descriptor_hash(X):
    import hashlib
    digest=hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(X,index=True).to_numpy().tobytes())
    digest.update(json.dumps(X.columns.tolist()).encode())
    return digest.hexdigest()


def fit_candidate(level,fold,X,y,validation,config,folder,protocol_hash,grid=None):
    """No validation targets, outer-test inputs or outer-test targets enter fitting."""
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    candidates=training_inputs(X,y,config)
    signature={'protocol_sha256':protocol_hash,'training_data_sha256':fingerprint(candidates,y),
        'validation_descriptors_sha256':descriptor_hash(validation),'level':level,'fold':fold}
    with (folder/'fit.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=folder/'fit_complete.json'
        if marker.exists():
            previous=json.loads(marker.read_text())
            if previous['signature']!=signature: raise RuntimeError('Candidate checkpoint inputs/protocol changed')
            for name,expected in previous['artifact_sha256'].items():
                if sha256(folder/name)!=expected: raise RuntimeError('Candidate checkpoint artifact changed')
            return level,fold
        selection_path=folder/'selection.json'
        if selection_path.exists():
            stored=json.loads(selection_path.read_text())
            if stored['signature']!=signature: raise RuntimeError('Feature-search checkpoint changed')
            selection=stored['selection']
        else:
            write_json(folder/'status.json',{'stage':'training_only_SFS','level':level,'fold':fold,'n_train':len(X)})
            selection=select_features(candidates,y,config)
            write_json(selection_path,{'signature':signature,'selection':selection})
        write_json(folder/'status.json',{'stage':'original_twenty_KRR_fits','level':level,'fold':fold,
                                        'n_selected_features':len(selection['features'])})
        points=original_parameter_grid('D1')[level] if grid is None else grid
        bundle,audit=fit_shared_ensemble(candidates,y,config,grid=points,selection=selection)
        bundle['recursion_order']=level
        bundle['protocol'].update(design='reviewer_training_only_SFS_original_KRR_fitting',
            original_weight_rule_used_for_order_or_final_aggregation=False,
            internal_member_errors_are_training_diagnostics=True)
        # Preserve the original fits and parameter choices, discard its ad-hoc
        # aggregation. Uniform predictions are the order-selection reference.
        for member,record in zip(bundle['members'],audit['members']):
            record['discarded_original_weight']=record['weight']
            member['weight']=1/config.members; record['weight']=1/config.members
        check_fold_boundaries(bundle,audit,X.index.tolist(),validation.index.tolist())
        if len(validation): _,components=predict_ensemble(bundle,validation); matrix=components.to_numpy()
        else: matrix=np.empty((0,config.members))
        pd.DataFrame(matrix,index=validation.index,columns=[f'member_{i:02d}_eV' for i in range(config.members)]).to_csv(
            folder/'member_predictions.csv',index_label='compound')
        write_json(folder/'training_audit.json',audit)
        # Inner assessment models need not occupy storage after predictions and
        # complete parameter/partition provenance are recorded. Final models do.
        names=['selection.json','training_audit.json','member_predictions.csv']
        if fold=='final':
            joblib.dump(bundle,folder/'ensemble.joblib',compress=3); names.append('ensemble.joblib')
        write_json(marker,{'signature':signature,'all_supervised_boundaries_checked':True,
            'artifact_sha256':{name:sha256(folder/name) for name in names}})
        write_json(folder/'status.json',{'stage':'complete','level':level,'fold':fold})
    return level,fold


def choose_order(table):
    """Prespecified training-MAE selection; RMSE then lower order break ties."""
    if not len(table) or not np.isfinite(table[['MAE','RMSE','MaxAE','R2']].to_numpy()).all():
        raise ValueError('All candidate assessment scores must be finite')
    return int(table.sort_values(['MAE','RMSE','level']).iloc[0]['level'])


def freeze_weighted_candidate(base,matrix,y):
    weights,learning=fit_moment_weights(matrix,y)
    provenance={'training_compounds':base['training_compounds'],
        'training_data_sha256':'recorded_in_run_manifest','weight_learning':learning}
    bundle=reweight_bundle(base,weights,provenance)
    bundle['protocol'].update(design='reviewer_training_only_SFS_order_selection_learned_KRR_weights',
        original_weight_rule_used_for_order_or_final_aggregation=False,
        calibration_scope='Inner predictions are used as model-selection and weight-fitting data; outer tests assess the complete fitted procedure')
    return bundle,learning
