from copy import deepcopy
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.h1_sources import Evidence, SPLITS
from htp_reproduction.h1_views import make_gps_view
from htp_reproduction.stage2_prefix import encode_prefix_batch, FAILURE_INPUT
from htp_reproduction.stage2_segments import point_block_ids
from htp_reproduction.stage3_e5 import E5Rule
from htp_reproduction.stage3_e5_encoding import (layout, encode_e5_prefix_batch,
    export_e5_chunk, validate_encoded_row)
from htp_reproduction.stage3_e5_encode_run import export_split, pin_matching, SOURCES
from htp_reproduction.stage3_e5_encoded_source import E5EncodedSource
from test_stage2_prefix import sample, models
from test_stage2_native_data import fixture
from test_stage2_rqvae import model


@pytest.mark.parametrize('rule',[None,E5Rule(min_block_seconds=0),E5Rule(min_block_seconds=60)])
def test_prefix_real_codes_support_failures_and_frozen_buffers(models,rule):
    base,block,mbr=models
    v,m=sample();single,sm=sample(2,9);failed,fm=sample(5,10)
    fm.update(status='unmatched_disconnected',cpath=[])
    hits=[b.codebook_hit.clone() for b in base.rq_quant.codebooks]
    rng=torch.get_rng_state().clone()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        rows=encode_e5_prefix_batch(block,[v,failed,single],[m,fm,sm],rule=rule,mbr=mbr,num_roads=3)
    assert [r['traj_id'] for r in rows]==[7,10,9]
    assert rows[1]['input_text']==FAILURE_INPUT and rows[1]['block_duration_s'] is None
    assert rows[2]['selected_points']==1 and rows[2]['block_counts']==[1]
    assert '<road_1><empty>' in rows[0]['input_text']
    assert sum(rows[0]['block_duration_s'])==v.timestamps_s[-1]-v.timestamps_s[0]
    if rule is None:
        reference=encode_prefix_batch(block,[v,failed,single],[m,fm,sm],variant='E3-c',mbr=mbr,num_roads=3)
        for a,b in zip(rows,reference,strict=True):
            for key in ['codes','input_text','selected_points','route']:assert a[key]==b[key]
    for b,h in zip(base.rq_quant.codebooks,hits,strict=True):assert torch.equal(b.codebook_hit,h)
    assert torch.equal(torch.get_rng_state(),rng)


def test_prefix_forward_uses_only_new_selected_layout_and_open_last_block(models,monkeypatch):
    _,block,mbr=models;v,m=sample()
    rule=E5Rule(min_block_seconds=0)
    # Construct stop/start events entirely inside the observed road occurrence.
    raw=np.vstack([v.lonlat,np.repeat(v.lonlat[-1][None],v.native_length-len(v.lonlat),axis=0)])
    raw[5:8]=raw[4]
    t=np.arange(v.native_length)*15.
    v=make_gps_view(v.traj_id,raw,t,view='prefix80')
    m['selected_input_sha256']=v.input_sha256
    captured=[]
    original=block.encode
    def spy(x,lengths,block_ids):
        captured.append((x.detach().clone(),lengths.clone(),block_ids.clone()))
        return original(x,lengths,block_ids)
    monkeypatch.setattr(block,'encode',spy)
    a=encode_e5_prefix_batch(block,[v],[m],rule=rule,mbr=mbr,num_roads=3)
    blocks=layout(m['cpath'],m['occurrence'],v.timestamps_s,v.lonlat,rule)
    assert len(a[0]['codes'])>2
    assert captured[0][1].tolist()==[len(v.lonlat)]
    np.testing.assert_array_equal(captured[0][2][0].numpy(),point_block_ids(blocks,len(v.lonlat)))
    lower=torch.tensor([mbr['min_lon'],mbr['min_lat']])
    span=torch.tensor([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']])
    torch.testing.assert_close(captured[0][0][0],(torch.tensor(v.lonlat.copy(),dtype=torch.float32)-lower)/span,rtol=0,atol=0)
    raw[len(v.lonlat):]=[-8.0,42.];t[len(v.lonlat):]+=100000
    changed=make_gps_view(v.traj_id,raw,t,view='prefix80')
    polluted=dict(m,full_route=[999],destination_label=999,dxy=float('nan'))
    b=encode_e5_prefix_batch(block,[changed],[polluted],rule=rule,mbr=mbr,num_roads=3)
    assert a==b
    for x,y in zip(captured[0],captured[1],strict=True):torch.testing.assert_close(x,y,rtol=0,atol=0)


def test_failure_only_batch_no_forward_and_engineering_error_restores_hit(models,monkeypatch):
    base,block,mbr=models;v,m=sample();failed=dict(m,status='unmatched_no_candidate',cpath=[],opath=[])
    def boom(*args,**kwargs):
        base.rq_quant.codebooks[0].codebook_hit.add_(1)
        raise MemoryError('do not turn OOM into missing input')
    hits=[b.codebook_hit.clone() for b in base.rq_quant.codebooks]
    monkeypatch.setattr(block,'encode',boom)
    assert encode_e5_prefix_batch(block,[v],[failed],rule=E5Rule(),mbr=mbr,num_roads=3)[0]['codes'] is None
    with pytest.raises(MemoryError):
        encode_e5_prefix_batch(block,[v],[m],rule=E5Rule(),mbr=mbr,num_roads=3)
    for b,h in zip(base.rq_quant.codebooks,hits,strict=True):assert torch.equal(b.codebook_hit,h)


@pytest.mark.parametrize('defect',['identity','fingerprint','indices','occurrence','route','status','duplicate'])
def test_prefix_wrong_matching_or_identity_rejected(models,defect):
    _,block,mbr=models;v,m=sample();views=[v];matches=[m]
    if defect=='identity':m['traj_id']=999
    elif defect=='fingerprint':m['selected_input_sha256']='f'*64
    elif defect=='indices':m['native_indices'][0]=9
    elif defect=='occurrence':m['occurrence'][0]=2
    elif defect=='route':m['cpath']=[0,1,999]
    elif defect=='status':m['status']='engine_error'
    else:views*=2;matches*=2
    with pytest.raises(ValueError):
        encode_e5_prefix_batch(block,views,matches,rule=E5Rule(),mbr=mbr,num_roads=3)


@pytest.mark.parametrize('rule',[None,E5Rule(min_block_seconds=0)])
def test_native_export_keeps_ids_and_ignores_decoder_targets(model,rule):
    model.requires_grad_(False);rows,mbr,*_=fixture();cfg=dict(mbr=mbr,num_roads=3)
    a=export_e5_chunk(model,rows,view='full_native',rule=rule,cfg=cfg)
    changed=deepcopy(rows)
    for r in changed:r['record']['dxy'][:]=np.nan;r['record']['percent_dist'][:]=np.inf
    assert a==export_e5_chunk(model,changed,view='full_native',rule=rule,cfg=cfg)
    assert [r['traj_id'] for r in a]==[7,4]
    for r in a:validate_encoded_row(r,view='full_native',num_roads=3)


@pytest.mark.parametrize('defect',['route_bool','code_bool','count','duration','text','hash','failure_codes'])
def test_serialized_contract_cannot_hide_support_or_grammar_corruption(models,defect):
    _,block,mbr=models;v,m=sample()
    row=encode_e5_prefix_batch(block,[v],[m],rule=E5Rule(),mbr=mbr,num_roads=3)[0]
    if defect=='route_bool':row['route'][0]=False
    elif defect=='code_bool':row['codes'][0][0]=False
    elif defect=='count':row['block_counts'][0]+=1
    elif defect=='duration':row['block_duration_s'][0]=float('nan')
    elif defect=='text':row['input_text']+='<end>'
    elif defect=='hash':row['selected_input_sha256']=''
    else:row.update(status='missing_match_input',match_status='unmatched_disconnected',input_text=FAILURE_INPUT)
    with pytest.raises(ValueError):validate_encoded_row(row,view='prefix80',num_roads=3)


def export_fixture(tmp_path,model):
    model.requires_grad_(False);rows,mbr,*_=fixture()
    source=dict(city='chengdu',counts={s:2 for s in SPLITS},
        ids={s:np.array([4,7]) for s in SPLITS},cfg=dict(num_roads=3,mbr=mbr),evidence=Evidence())
    # Synthetic disjoint partition identifiers; no real full-data output.
    source['ids']={s:np.array([4+i*10,7+i*10]) for i,s in enumerate(SPLITS)}
    input_file=tmp_path/'synthetic_source.txt';input_file.write_text('engineering fixture')
    source['evidence'].check(input_file)
    root=tmp_path/'encoded';root.mkdir();states={}
    for i,s in enumerate(SPLITS):
        payload=deepcopy(rows)
        for r in payload:r['record']['traj_id']+=i*10
        states[s]=export_split(model,iter([payload]),source=source,split=s,view='full_native',
            rule=None,folder=root/s,progress=lambda state:None)
    provenance=dict(kind='authenticated_complete_e5_tokenizer',checkpoint_sha256='synthetic; not a production run')
    record=dict(kind='stage3_e5_full_encoded_corpus',status='completed',seed=42,city='chengdu',
        view='full_native',rule=None,counts=source['counts'],num_roads=3,full_unique_coverage=6,
        model_provenance=provenance,source_sha256=source['evidence'].hashes.copy(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},splits=states)
    (root/'run.json').write_text(json.dumps(record))
    return root,source,record,provenance


def test_export_and_consumer_replay_every_row_summary_and_final_sha(tmp_path,model):
    root,source,r,p=export_fixture(tmp_path,model)
    reader=E5EncodedSource(root,source,view='full_native',expected_rule=None,expected_model_provenance=p)
    for s in SPLITS:
        rows=[row for chunk in reader.chunks(s) for row in chunk]
        assert sorted(x['traj_id'] for x in rows)==source['ids'][s].tolist()
    shard=root/'train/chunk_000000.jsonl'
    shard.write_text(shard.read_text()+'\n')
    with pytest.raises(ValueError,match='fingerprint'):source['evidence'].recheck()


@pytest.mark.parametrize('defect',['summary','duplicate','changed_code','wrong_rule','wrong_model'])
def test_consumer_rejects_corrupt_export_even_when_output_sha_recomputed(tmp_path,model,defect):
    root,source,r,p=export_fixture(tmp_path,model)
    if defect=='summary':r['splits']['train']['summary']['codebook_hits'][0][0]+=1
    elif defect=='wrong_rule':r['rule']=asdict(E5Rule())
    elif defect=='wrong_model':r['model_provenance']=dict(p,checkpoint_sha256='other')
    else:
        path=root/'train/chunk_000000.jsonl';rows=[json.loads(x) for x in path.read_text().splitlines()]
        if defect=='duplicate':rows[1]['traj_id']=rows[0]['traj_id']
        else:rows[0]['codes'][0][0]=(rows[0]['codes'][0][0]+1)%32
        path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        r['splits']['train']['chunks'][0]['sha256']=sha256(path)
    (root/'run.json').write_text(json.dumps(r))
    with pytest.raises(ValueError):
        reader=E5EncodedSource(root,source,view='full_native',expected_rule=None,expected_model_provenance=p)
        list(reader.chunks('train'))


@pytest.mark.parametrize('payload_kind',['empty','duplicate','wrong_id','short','extra_chunk'])
def test_export_rejects_population_changes_before_claiming_complete(tmp_path,model,payload_kind):
    model.requires_grad_(False);rows,mbr,*_=fixture()
    source=dict(counts={'train':2},ids={'train':np.array([4,7])},cfg=dict(mbr=mbr,num_roads=3))
    if payload_kind=='empty':payload=[]
    elif payload_kind=='duplicate':payload=[[rows[0],rows[0]]]
    elif payload_kind=='wrong_id':
        rows[0]['record']['traj_id']=99;payload=[rows]
    elif payload_kind=='short':payload=[[rows[0]]]
    else:payload=[rows,rows]
    with pytest.raises(ValueError):
        export_split(model,iter(payload),source=source,split='train',view='full_native',
            rule=None,folder=tmp_path/'train',progress=lambda state:None)


def test_pin_matching_rechecks_input_network_and_outputs_after_consumption(tmp_path):
    source=dict(city='chengdu',counts={s:1 for s in SPLITS},evidence=Evidence())
    network=tmp_path/'network';network.mkdir();netfile=network/'roads.npy';netfile.write_bytes(b'fixture')
    (network/'run.json').write_text(json.dumps(dict(kind='stage2_static_matching_network',
        status='completed',source_sha256={},output_sha256={'roads.npy':sha256(netfile)})))
    root=tmp_path/'matching';root.mkdir()
    r=dict(kind='stage2_matching_full-prefix',status='completed',view='prefix80',seed=42,
        batch_size=2048,city='chengdu',counts=source['counts'],source_sha256={},source_code_sha256={},
        network_path=str(network),network_manifest_sha256=sha256(network/'run.json'),splits={})
    for s in SPLITS:
        d=root/s/'chunk_000000';d.mkdir(parents=True)
        (d/'input.csv').write_text('fixture');(d/'matches.jsonl').write_text('{}\n')
        c=dict(status='completed',rows=1,omp=False,input_sha256=sha256(d/'input.csv'),
            output_sha256={'matches.jsonl':sha256(d/'matches.jsonl')})
        (d/'run.json').write_text(json.dumps(c))
        r['splits'][s]=dict(status='completed',unique_full_coverage=True,samples=1,
            chunks=[dict(path=str(d),manifest_sha256=sha256(d/'run.json'))])
    (root/'run.json').write_text(json.dumps(r))
    pin_matching(root,source)
    assert len(source['evidence'].hashes)==12
    (root/'train/chunk_000000/input.csv').write_text('changed after its shard was consumed')
    with pytest.raises(ValueError,match='fingerprint'):source['evidence'].recheck()


def test_prefix_split_keeps_failed_denominator_and_rejects_status_mismatch(tmp_path,models):
    _,block,mbr=models;v,m=sample();failed,fm=sample(5,10)
    fm.update(status='unmatched_disconnected',cpath=[])
    source=dict(counts={'train':2},ids={'train':np.array([7,10])},cfg=dict(mbr=mbr,num_roads=3))
    kwargs=dict(source=source,split='train',view='prefix80',rule=E5Rule(),progress=lambda state:None)
    result=export_split(block,iter([([v,failed],[m,fm])]),folder=tmp_path/'ok',
        expected_statuses={'matched':1,'unmatched_disconnected':1},**kwargs)
    assert result['summary']['samples']==2 and result['summary']['missing_match_input']==1
    with pytest.raises(ValueError,match='failure population'):
        export_split(block,iter([([v,failed],[m,fm])]),folder=tmp_path/'bad',
            expected_statuses={'matched':2},**kwargs)


def test_oversized_trip_fails_capacity_instead_of_dropping_or_partial_encoding(model,monkeypatch):
    model.requires_grad_(False);rows,mbr,*_=fixture();r=rows[0]['record'];n=1500
    r['gps_seq']=np.repeat(r['gps_seq'][:1],n,axis=0);r['time_seq']=np.arange(n)*10
    r['path']=np.array([0]);rows[0]['occurrence']=np.zeros(n,dtype=np.int64)
    def forbidden(*args,**kwargs):raise AssertionError('Capacity should fail before model forward')
    monkeypatch.setattr(model,'encode',forbidden)
    with pytest.raises(ValueError,match='capacity'):
        export_e5_chunk(model,rows,view='full_native',rule=E5Rule(),cfg=dict(mbr=mbr,num_roads=3))
