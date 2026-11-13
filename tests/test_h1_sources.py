import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from htp_reproduction import h1_sources as sources
from htp_reproduction.common import dump_json,sha256


@pytest.fixture
def bundle(tmp_path,monkeypatch):
    # Synthetic eight-trip disk fixture. Never a real training/result record.
    counts=dict(train=4,validation=2,test=2)
    monkeypatch.setattr(sources,'CITY_COUNTS',dict(chengdu=counts))
    data=tmp_path/'data/chengdu';data.mkdir(parents=True)
    corpus=tmp_path/'corpus';corpus.mkdir();rq=tmp_path/'rq';(rq/'rqvae').mkdir(parents=True)
    raw=pd.DataFrame(dict(traj_id=[70,2,61,3,51,5,31,7],user_id=[1,1,2,2,3,4,1,4],
        cpath=[[0,1,1],[2],[1,0],[2,2],[0],[1,1],[2,0],[1,2]]))
    raw.to_parquet(data/'traj.parquet',index=False)
    roads=torch.arange(384,dtype=torch.float32).reshape(3,128)/100
    torch.save(roads,data/'road_emb_128d.pt')
    indices=dict(train=np.array([2,0,3,1]),validation=np.array([4,5]),test=np.array([6,7]))
    for split,index in indices.items():np.save(data/f'{split}_index.npy',index)
    prepared=dict(status='completed',city='chengdu',counts=counts,split_seed=20261113,
        output_sha256={f'{s}_index.npy':sha256(data/f'{s}_index.npy') for s in indices},
        source_sha256={n:sha256(data/n) for n in ['traj.parquet','road_emb_128d.pt']})
    dump_json(data/'run.json',prepared)
    books=[torch.full((n,64),float(i+1)) for i,n in enumerate([32,64,128,256])]
    state=dict(zip(sources.CODEBOOK_KEYS,books,strict=True))
    state['road_emb.weight']=torch.full((4,128),9999.)
    torch.save(state,rq/'rqvae/rqvae.pt');digest=sha256(rq/'rqvae/rqvae.pt')
    cfg=dict(city='chengdu',data_dir=str(tmp_path/'data'),optimizer=dict(n_epochs=100))
    (rq/'stage1_config.yaml').write_text(yaml.safe_dump(cfg))
    training=dict(status='completed',city='chengdu',seed=42,completed_epochs=100,smoke_steps=0,
        world_size=4,effective_batch=2048,training_dataset_rows=4,optimizer_steps=100,
        git_revision='synthetic-rq',checkpoint_sha256=digest,resolved_config=cfg,
        source_sha256={str(data/f'{s}_index.npy'):sha256(data/f'{s}_index.npy') for s in indices})
    dump_json(rq/'run.json',training)
    dump_json(rq/'checkpoint_check.json',dict(status='passed',checkpoint_sha256=digest))
    cr=dict(status='completed',kind='official_frozen_corpus',smoke_rows=0,seed=42,city='chengdu',
        source_run=str(rq),checkpoint_sha256=digest,source_training_revision='synthetic-rq',
        git_revision='synthetic-corpus',config=cfg,data_preparation=prepared,splits={})
    for split,index in indices.items():
        records=[dict(traj_id=int(row.traj_id),road_seq=list(row.cpath),
            latent_token=[['<a_0>','<b_0>','<c_0>','<d_0>']],flag='excluded',len_type_token='<t_7>')
            for _,row in raw.iloc[index[::-1]].iterrows()]
        path=corpus/f'{split}_latent_token.pkl'
        with path.open('wb') as f:pickle.dump(records,f)
        cr['splits'][split]=dict(samples=len(index),token_pickle_sha256=sha256(path))
    dump_json(corpus/'run.json',cr)
    return dict(root=tmp_path,data=data,corpus=corpus,rq=rq,raw=raw,roads=roads,indices=indices)


def load(b,split='train',**kwargs):
    return sources.load_full_trip_features(b['corpus'],split,task='travel_type',**kwargs)


def edit(path,fn):
    r=json.loads(path.read_text());fn(r);dump_json(path,r)


@pytest.mark.parametrize('split',sources.SPLITS)
def test_verified_disk_inputs_preserve_full_identity_and_original_node2vec(bundle,split):
    b=bundle;before={str(p):sha256(p) for p in b['root'].rglob('*') if p.is_file()}
    r=load(b,split);expected=np.sort(b['raw'].iloc[b['indices'][split]].traj_id.to_numpy())
    np.testing.assert_array_equal(r['traj_ids'],expected)
    for i,tid in enumerate(expected):
        path=b['raw'].set_index('traj_id').loc[tid,'cpath']
        np.testing.assert_allclose(r['features']['R'][i],b['roads'][path].numpy().mean(0))
    np.testing.assert_array_equal(r['features']['P'],np.full((len(expected),64),10.))
    assert r['provenance']['train_test_user_overlap']==1
    assert r['provenance']['train_validation_user_overlap']==0
    assert str((b['data']/'road_emb_128d.pt').resolve()) in r['provenance']['source_sha256']
    after={str(p):sha256(p) for p in b['root'].rglob('*') if p.is_file()}
    assert before==after,'Read-only loader must not change sources or produce experiments'


@pytest.mark.parametrize('target',['checkpoint','tokens','node2vec','index','raw'])
def test_changed_bytes_fail_before_unverified_pickle_is_loaded(bundle,target,monkeypatch):
    b=bundle;path=dict(checkpoint=b['rq']/'rqvae/rqvae.pt',tokens=b['corpus']/'train_latent_token.pkl',
        node2vec=b['data']/'road_emb_128d.pt',index=b['data']/'train_index.npy',raw=b['data']/'traj.parquet')[target]
    with path.open('ab') as f:f.write(b'changed')
    monkeypatch.setattr(sources.pickle,'load',lambda *a,**k:pytest.fail('Must authenticate before unpickling'))
    with pytest.raises(ValueError,match='fingerprint'):load(b)


@pytest.mark.parametrize('target,change',[
    ('corpus',dict(smoke_rows=64)),('corpus',dict(kind='official_frozen_corpus_subset')),
    ('corpus',dict(source_training_revision='wrong')),
    ('rq',dict(completed_epochs=99)),('rq',dict(optimizer_steps=99)),('rq',dict(seed=43)),
    ('rq',dict(training_dataset_rows=3)),('rq',dict(status='running')),
])
def test_short_budget_wrong_origin_or_nonterminal_artifact_rejected(bundle,target,change):
    edit(bundle[target]/'run.json',lambda r:r.update(change))
    with pytest.raises(ValueError):load(bundle)


def test_terminal_checkpoint_verification_is_required(bundle):
    edit(bundle['rq']/'checkpoint_check.json',lambda r:r.update(status='failed'))
    with pytest.raises(ValueError,match='terminal artifact'):load(bundle)


@pytest.mark.parametrize('defect',['wrong_route','duplicate_id','wrong_split'])
def test_semantic_token_identity_checked_in_addition_to_hash(bundle,defect):
    b=bundle;path=b['corpus']/'train_latent_token.pkl'
    with path.open('rb') as f:records=pickle.load(f)
    if defect=='wrong_route':records[0]['road_seq']=[0,2,0]
    elif defect=='duplicate_id':records[0]=records[1]
    else:records[0]=dict(records[0],traj_id=51,road_seq=[0])
    with path.open('wb') as f:pickle.dump(records,f)
    edit(b['corpus']/'run.json',lambda r:r['splits']['train'].update(token_pickle_sha256=sha256(path)))
    with pytest.raises(ValueError):load(b)


def test_no_cross_split_duplicates_or_train_validation_user_overlap(bundle):
    b=bundle;indices={k:v.copy() for k,v in b['indices'].items()};counts={k:len(v) for k,v in indices.items()}
    indices['test'][0]=indices['train'][0]
    with pytest.raises(ValueError,match='disjoint'):sources.split_ids(b['raw'],indices,counts)
    raw=b['raw'].copy();raw.loc[4,'user_id']=1
    with pytest.raises(ValueError,match='user leakage'):sources.split_ids(raw,b['indices'],counts)


def test_change_during_read_is_detected_at_end(bundle,monkeypatch):
    original=sources.pool_full_trip_features
    def changed(*args,**kwargs):
        result=original(*args,**kwargs)
        with (bundle['data']/'traj.parquet').open('ab') as f:f.write(b'changed')
        return result
    monkeypatch.setattr(sources,'pool_full_trip_features',changed)
    with pytest.raises(ValueError,match='fingerprint'):load(bundle)


@pytest.mark.parametrize('task,view',[('destination','full_native'),('similarity','full_native'),
    ('travel_type','prefix80'),('travel_type','even_points'),('tte','full_native')])
def test_wrong_task_rejected_before_any_file_read(tmp_path,task,view):
    with pytest.raises(ValueError,match='cannot serve'):
        sources.load_full_trip_features(tmp_path/'missing','train',task=task,view=view)
