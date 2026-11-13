"""Original travel-type labels, independently joined to frozen H1 features.

No model inputs, weak supervision, rule-based congestion/stop labels or launch.
The original integer ontology is fixed from TRAIN, never from VAL/TEST.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import h1_sources
from .h1_probes import classification_split,integer_vector


def load_travel_type_labels(data_path,split):
    if split not in h1_sources.SPLITS:raise ValueError('Unknown split')
    data=h1_sources.workspace_path(data_path);evidence=h1_sources.Evidence()
    prepared=evidence.record(data/'run.json');city=prepared.get('city')
    if (prepared.get('status')!='completed' or city not in h1_sources.CITY_COUNTS
        or prepared.get('counts')!=h1_sources.CITY_COUNTS[city] or prepared.get('split_seed')!=20261113):
        raise ValueError('Requires the complete frozen prepared split')
    column='flag' if city=='chengdu' else 'call_type'
    raw_path=data/'traj.parquet';evidence.check(raw_path,prepared['source_sha256']['traj.parquet'])
    raw=pd.read_parquet(raw_path,columns=['traj_id','user_id',column])
    indices={}
    for s in h1_sources.SPLITS:
        path=data/f'{s}_index.npy';evidence.check(path,prepared['output_sha256'][path.name])
        indices[s]=np.load(path,allow_pickle=False)
    ids=h1_sources.split_ids(raw,indices,prepared['counts'])
    train_labels=integer_vector(raw.iloc[indices['train']][column].to_numpy(),'TRAIN labels')
    classes=np.unique(train_labels)
    if len(classes)!=(2 if city=='chengdu' else 3):raise ValueError('Unexpected original travel-type ontology; inspect source rather than remap/drop')
    selected=raw.iloc[indices[split]].set_index('traj_id').loc[ids[split],column]
    labels=integer_vector(selected.to_numpy(),'split labels')
    if not np.isin(labels,classes).all():raise ValueError('Evaluation contains a class absent from TRAIN ontology')
    evidence.recheck()
    return dict(traj_ids=ids[split],labels=labels,classes=classes,
        provenance=dict(kind='verified_full_native_class_labels',task='travel_type',view='full_native',city=city,
            split=split,samples=len(labels),data=str(data),source_column=column,class_ids=classes.tolist(),
            ontology_source='Sorted unique original TRAIN integers, identity mapping; never VAL/TEST-derived',
            train_class_counts=[int(np.sum(train_labels==c)) for c in classes],source_sha256=evidence.hashes,
            limitation='Original dataset labels only; no label quality claim. No GPS/time/duration inputs, no threshold fitting. E4 weak-label usage policy remains a separate preregistered decision.'))


def travel_type_split(feature_result,feature_name,label_result):
    """Enforce city/split/source identity before aligning labels by trip ID."""
    feature=feature_result['provenance'];labels=label_result['provenance']
    if labels.get('kind')!='verified_full_native_class_labels':raise ValueError('Labels require verified source provenance')
    for key in ['city','split','task','view','samples','data']:
        if feature.get(key)!=labels.get(key):raise ValueError('Feature/label provenance mismatch: '+key)
    if labels.get('task')!='travel_type':raise ValueError('Wrong task for original travel-type labels')
    required=[Path(labels['data'])/'run.json',Path(labels['data'])/'traj.parquet']
    required.extend(Path(labels['data'])/f'{s}_index.npy' for s in h1_sources.SPLITS)
    for path in required:
        name=str(path.resolve());digest=labels.get('source_sha256',{}).get(name)
        if not digest or feature.get('source_sha256',{}).get(name)!=digest:
            raise ValueError('Features and labels derive from different frozen artifacts')
    if label_result['classes'].tolist()!=labels['class_ids']:
        raise ValueError('Label ontology metadata changed')
    return classification_split(feature_result,feature_name,label_result['traj_ids'],label_result['labels'])
