"""Verified full-native H1 feature inputs; no launcher, probe or stage0 bypass.

This CPU component reads existing artifacts only. A future formal H1 runner
must first establish that both cities' stage0 pipelines and Table1 reviews are
complete. This loader verifies RQ/corpus provenance, not that research gate.
"""
import json
import math
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
import yaml

from .common import ROOT,sha256
from .h1_features import FULL_TRIP_TASKS,pool_full_trip_features


CITY_COUNTS={
    'chengdu':dict(train=516534,validation=26058,test=60288),
    'porto':dict(train=513770,validation=24223,test=59778),
}
SPLITS=('train','validation','test')
CODEBOOK_KEYS=tuple(f'rq_quant.codebooks.{j}.codebook.weight' for j in range(4))


def workspace_path(value):
    path=Path(value)
    return (path if path.is_absolute() else ROOT/path).resolve()


class Evidence:
    def __init__(self):self.hashes={}

    def check(self,path,expected=None):
        path=Path(path).resolve();actual=sha256(path)
        if expected is not None and actual!=expected:
            raise ValueError('Artifact fingerprint changed: '+str(path))
        self.hashes[str(path)]=actual
        return actual

    def record(self,path):
        # Hash the same bytes parsed, and detect later concurrent changes below.
        path=Path(path).resolve();self.check(path)
        return json.loads(path.read_text())

    def recheck(self):
        for name,expected in list(self.hashes.items()):self.check(name,expected)


def split_ids(raw,indices,counts):
    """Validate full positional partition, then return canonical trip-ID order."""
    ids=raw.traj_id.to_numpy()
    if ids.dtype.kind not in 'iu' or np.any(ids<0) or len(np.unique(ids))!=len(ids):
        raise ValueError('Raw trip IDs must be unique nonnegative integers')
    for split in SPLITS:
        index=np.asarray(indices[split])
        if (index.ndim!=1 or index.dtype.kind not in 'iu' or len(index)!=counts[split]
            or np.any(index<0) or np.any(index>=len(raw))):
            raise ValueError('Invalid frozen positional index: '+split)
    combined=np.concatenate([indices[s] for s in SPLITS])
    if len(combined)!=len(raw) or len(np.unique(combined))!=len(raw):
        raise ValueError('Frozen splits must form a disjoint complete partition')
    users=raw.user_id.to_numpy()
    if pd.isna(users).any():raise ValueError('Missing raw user IDs')
    if len(np.intersect1d(users[indices['train']],users[indices['validation']])):
        raise ValueError('TRAIN/VAL user leakage')
    return {s:np.sort(ids[indices[s]]) for s in SPLITS}


def verified_rq_source(corpus_path):
    """Authenticate the complete RQ/corpus/frozen-partition chain.

    Read trip/user metadata only, never cached codes, full routes or GPS views.
    Callers must recheck evidence after consuming all inputs and before returning
    any feature result. This source check is not the two-city stage0 gate.
    """
    evidence=Evidence();corpus=workspace_path(corpus_path);cr=evidence.record(corpus/'run.json')
    city=cr.get('city')
    if (cr.get('status')!='completed' or cr.get('kind')!='official_frozen_corpus'
        or cr.get('smoke_rows')!=0 or cr.get('seed')!=42 or city not in CITY_COUNTS):
        raise ValueError('Requires completed full seed42 official corpus')
    counts=CITY_COUNTS[city]
    if {s:cr.get('splits',{}).get(s,{}).get('samples') for s in SPLITS}!=counts:
        raise ValueError('Corpus is not the full frozen population')
    rq=workspace_path(cr['source_run']);training=evidence.record(rq/'run.json')
    config_path=rq/'stage1_config.yaml';evidence.check(config_path)
    cfg=yaml.safe_load(config_path.read_text())
    if cfg!=cr['config'] or cfg!=training.get('resolved_config') or cfg['city']!=city:
        raise ValueError('RQ/training/corpus configuration differs')
    if (training.get('status')!='completed' or training.get('city')!=city or training.get('seed')!=42
        or training.get('completed_epochs')!=100 or training.get('smoke_steps')!=0
        or training.get('world_size')!=4 or training.get('effective_batch')!=2048
        or training.get('training_dataset_rows')!=counts['train']
        or training.get('optimizer_steps')!=100*math.ceil(counts['train']/2048)
        or cfg.get('optimizer',{}).get('n_epochs')!=100):
        raise ValueError('Source RQ full-training budget differs')
    if training['git_revision']!=cr['source_training_revision']:
        raise ValueError('RQ/corpus training revision differs')
    checkpoint=rq/'rqvae/rqvae.pt';digest=evidence.check(checkpoint,training['checkpoint_sha256'])
    checked=evidence.record(rq/'checkpoint_check.json')
    if digest!=cr['checkpoint_sha256'] or checked.get('status')!='passed' or checked.get('checkpoint_sha256')!=digest:
        raise ValueError('RQ terminal artifact verification missing or inconsistent')
    data=workspace_path(cfg['data_dir'])/city;prepared=evidence.record(data/'run.json')
    if (prepared.get('status')!='completed' or prepared.get('city')!=city or prepared.get('counts')!=counts
        or prepared.get('split_seed')!=20261113 or cr.get('data_preparation')!=prepared):
        raise ValueError('Prepared partition differs from frozen corpus')
    indices={}
    for s in SPLITS:
        path=data/f'{s}_index.npy';digest=evidence.check(path,prepared['output_sha256'][path.name])
        if digest!=training['source_sha256'].get(str(path.resolve())):
            raise ValueError('RQ training index differs from current partition')
        indices[s]=np.load(path,allow_pickle=False)
    raw_path=data/'traj.parquet';evidence.check(raw_path,prepared['source_sha256']['traj.parquet'])
    raw=pd.read_parquet(raw_path,columns=['traj_id','user_id'])
    ids=split_ids(raw,indices,counts)
    return dict(evidence=evidence,corpus=corpus,cr=cr,city=city,counts=counts,rq=rq,
        training=training,cfg=cfg,checkpoint=checkpoint,data=data,prepared=prepared,
        indices=indices,raw_path=raw_path,raw=raw,ids=ids)


def load_full_trip_features(corpus_path,split,*,task,view='full_native'):
    """Pool authenticated artifacts for one complete split on CPU.

    Returns arrays plus exact source hashes. No artifact is written and no
    model is trained. TEST can share users/roads with TRAIN by official design;
    this does not certify causal prefix features or held-out-user generalization.
    """
    if split not in SPLITS:raise ValueError('Unknown split')
    if task not in FULL_TRIP_TASKS or view!='full_native':
        raise ValueError('Full caches cannot serve prefix, retrieval or TTE tasks')
    source=verified_rq_source(corpus_path)
    evidence=source['evidence'];corpus=source['corpus'];cr=source['cr'];city=source['city']
    rq=source['rq'];training=source['training'];checkpoint=source['checkpoint']
    data=source['data'];prepared=source['prepared'];indices=source['indices']
    raw=pd.read_parquet(source['raw_path'],columns=['traj_id','user_id','cpath'])
    if not raw[['traj_id','user_id']].equals(source['raw']):
        raise ValueError('Raw identity changed while reading native routes')
    expected=source['ids'][split]
    road_path=data/'road_emb_128d.pt';evidence.check(road_path,prepared['source_sha256']['road_emb_128d.pt'])
    roads=torch.load(road_path,weights_only=True,map_location='cpu')
    if not isinstance(roads,torch.Tensor) or not roads.is_floating_point():
        raise ValueError('Original Node2Vec must be a floating-point tensor')
    # Hash local trusted pickle before deserialization; never accept an external
    # unverified pickle as a corpus input.
    token_path=corpus/f'{split}_latent_token.pkl'
    evidence.check(token_path,cr['splits'][split]['token_pickle_sha256'])
    with token_path.open('rb') as f:records=pickle.load(f)
    if len(records)!=len(expected):raise ValueError('Token population differs')
    by_id=raw.set_index('traj_id').cpath
    for row in records:
        road_ids=np.asarray(row['road_seq'])
        if (road_ids.dtype.kind not in 'iu' or road_ids.ndim!=1 or row['traj_id'] not in by_id
            or not np.array_equal(road_ids,np.asarray(by_id.loc[row['traj_id']]))):
            raise ValueError('Token route differs from the original native trip')
    state=torch.load(checkpoint,weights_only=True,map_location='cpu')
    if any(key not in state or not isinstance(state[key],torch.Tensor) or not state[key].is_floating_point()
           for key in CODEBOOK_KEYS):
        raise ValueError('Missing official frozen RQ codebook tensors')
    books=[state[k].detach().float().numpy() for k in CODEBOOK_KEYS]
    result=pool_full_trip_features(records,roads.detach().float().numpy(),books,expected,task=task,view=view)
    evidence.recheck()
    users=raw.user_id.to_numpy()
    result['provenance']=dict(kind='verified_full_native_rq_features',city=city,split=split,task=task,view=view,
        seed=42,samples=len(expected),corpus=str(corpus),tokenizer_run=str(rq),data=str(data),
        source_training_revision=training['git_revision'],source_corpus_revision=cr['git_revision'],
        checkpoint_sha256=cr['checkpoint_sha256'],codebook_keys=list(CODEBOOK_KEYS),source_sha256=evidence.hashes,
        feature_dimensions={name:array.shape[1] for name,array in result['features'].items()},
        train_validation_user_overlap=0,train_test_user_overlap=int(len(np.intersect1d(users[indices['train']],users[indices['test']]))),
        limitation='Complete native trips only; no labels or probes, no decoder, no prefix/odd-even features. Loader does not establish completion of two-city stage0 or any H1 conclusion.')
    return result
