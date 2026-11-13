from copy import deepcopy
import json

import numpy as np
import pytest
import torch
import yaml

from htp_reproduction.common import UPSTREAM,load_upstream
from htp_reproduction.h1_views import make_gps_view
from htp_reproduction.stage2_prefix import (FAILURE_INPUT,checked_pair,encode_prefix_batch,
    prepare_prefix_batch,verified_prefix_batches)
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE

load_upstream()
from model.rqvae import RQVAE


def sample(length=23,trip_id=7):
    t=np.arange(length,dtype=np.float64)
    raw=np.column_stack((-8.66+t*.0001,41.15+t*.0001))
    v=make_gps_view(trip_id,raw,t*15,view='prefix80');n=len(v.lonlat)
    occ=[0]*min(3,n)+[2]*max(0,n-3)
    route=[0,1,2] if n>3 else [0]
    m=dict(traj_id=trip_id,view=v.name,selected_input_sha256=v.input_sha256,
        selected_points=n,native_length=length,native_indices=v.native_indices.tolist(),
        status='matched',cpath=route,opath=[route[i] for i in occ],occurrence=occ)
    return v,m


@pytest.fixture(scope='module')
def models():
    cfg=yaml.safe_load((UPSTREAM/'config/porto/stage1_config.yaml').read_text())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);base=RQVAE(cfg,torch.randn(3,128)).eval().requires_grad_(False)
    return base,Stage2BlockRQVAE(base).eval().requires_grad_(False),cfg['mbr']


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_real_encoder_selected_support_failure_marker_and_state_preserved(models,variant):
    base,block,mbr=models;model=base if variant=='E3-a' else block
    v,m=sample();single,sm=sample(2,9);failed,fm=sample(5,10)
    fm.update(status='unmatched_disconnected',cpath=[])
    hits=[b.codebook_hit.clone() for b in base.rq_quant.codebooks];rng=torch.get_rng_state().clone()
    out=encode_prefix_batch(model,[v,failed,single],[m,fm,sm],variant=variant,mbr=mbr,num_roads=3)
    assert [r['traj_id'] for r in out]==[7,10,9]
    assert out[1]['input_text']==FAILURE_INPUT and out[1]['codes'] is None
    assert len(out[2]['codes'])==1 and out[2]['selected_points']==1
    if variant!='E3-a':
        assert '<road_1><empty>' in out[0]['input_text']
        assert sum(out[0]['block_counts'])==len(v.lonlat)
    json.dumps(out)  # No numpy scalars hidden in the serialized contract.
    for b,h in zip(base.rq_quant.codebooks,hits,strict=True):assert torch.equal(b.codebook_hit,h)
    assert torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_suffix_label_mutations_do_not_enter_prefix_tensor_or_encoding(models,variant):
    base,block,mbr=models;model=base if variant=='E3-a' else block;v,m=sample()
    n=v.native_length;t=np.arange(n)*15.;raw=np.zeros((n,2));raw[:len(v.lonlat)]=v.lonlat
    raw[len(v.lonlat):]=[-8.6,41.1];t[len(v.lonlat):]+=100000
    changed=make_gps_view(v.traj_id,raw,t,view='prefix80')
    assert changed.input_sha256==v.input_sha256
    contaminated=deepcopy(m);contaminated['destination_label']=999;contaminated['full_route']=[999]
    first=encode_prefix_batch(model,[v],[m],variant=variant,mbr=mbr,num_roads=3)
    second=encode_prefix_batch(model,[changed],[contaminated],variant=variant,mbr=mbr,num_roads=3)
    assert first==second
    packed=prepare_prefix_batch([changed],[contaminated],variant=variant,mbr=mbr,num_roads=3)
    assert set(packed['model_inputs'])=={'x','lengths','block_ids'}


@pytest.mark.parametrize('bad',['hash','identity','indices','occurrence','route','status'])
def test_wrong_matching_identity_or_support_is_rejected(bad):
    v,m=sample()
    if bad=='hash':m['selected_input_sha256']='full-trip-cache'
    elif bad=='identity':m['traj_id']=90
    elif bad=='indices':m['native_indices'][0]=1
    elif bad=='occurrence':m['occurrence'][0]=2
    elif bad=='route':m['cpath'][2]=5
    else:m['status']='parser_crashed'
    with pytest.raises(ValueError):checked_pair(v,m,3)


def test_running_match_directory_is_refused_before_reading_full_data(tmp_path):
    (tmp_path/'run.json').write_text(json.dumps(dict(kind='stage2_matching_full-prefix',status='running')))
    with pytest.raises(ValueError,match='completed'):
        next(verified_prefix_batches('/nonexistent',tmp_path,'train'))


def test_all_failed_batch_keeps_every_identity_and_calls_no_encoder(models,monkeypatch):
    base,block,mbr=models;v,m=sample();m.update(status='unmatched_no_candidate',cpath=[],opath=[])
    def forbidden(*args,**kwargs):raise AssertionError('Failed input must not enter any encoder')
    monkeypatch.setattr(block,'encode',forbidden)
    out=encode_prefix_batch(block,[v],[m],variant='E3-c',mbr=mbr,num_roads=3)
    assert len(out)==1 and out[0]['input_text']==FAILURE_INPUT
