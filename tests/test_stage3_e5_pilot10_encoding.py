"""Real CPU encoder tests; synthetic2049 population reuses one real code result.
Production100epoch authentication and city sizes are replaced in integration.
"""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from htp_reproduction.common import UPSTREAM, load_upstream, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.h1_views import make_gps_view
from htp_reproduction.stage234_pilot10 import POLICY
import htp_reproduction.stage3_e5_pilot10_encoding as enc
import htp_reproduction.stage3_e5_pilot10_encode_run as run
import htp_reproduction.stage3_e5_pilot10_encoded_source as consume
import htp_reproduction.stage3_e5_pilot10_cost as ms
load_upstream()


from test_stage2_pilot10_encoding import native, prefix, models
from dataclasses import asdict
from htp_reproduction.stage3_e5_pilot10_training import LAYOUTS, rule_for


@pytest.mark.parametrize('layout',LAYOUTS)
@pytest.mark.parametrize('view',['full_native','prefix80'])
def test_real_cpu_forward_without_decoder(models,monkeypatch,layout,view):
    models,cfg=models;model=models['E3-c'];base=model.backbone
    def forbidden(*a,**kw):raise AssertionError('Decoder must not execute')
    monkeypatch.setattr(base.decoder,'forward',forbidden)
    hits=[b.codebook_hit.clone() for b in base.rq_quant.codebooks];rng=torch.get_rng_state().clone()
    if view=='full_native':payload=[native(),native(11,9)]
    else:
        v,m=prefix();fv,fm=prefix(11,9,True);payload=([v,fv],[m,fm])
    out=enc.export_chunk(model,payload,view=view,layout=layout,cfg=cfg)
    items=payload if view=='full_native' else list(zip(*payload,strict=True))
    assert [r['traj_id'] for r in out]==[7,9]
    for row,item in zip(out,items,strict=True):
        contract=enc.input_contract(item,view=view,layout=layout,num_roads=3)
        assert all(row[k]==v for k,v in contract.items())
    if view=='prefix80':assert out[1]['status']=='missing_match_input' and out[1]['codes'] is None
    else:assert '<road_1><empty>' in out[0]['input_text']
    assert torch.equal(torch.get_rng_state(),rng)
    for b,h in zip(base.rq_quant.codebooks,hits,strict=True):assert torch.equal(b.codebook_hit,h)
    json.dumps(out,allow_nan=False)


@pytest.mark.parametrize('layout',LAYOUTS)
def test_future_mutation_cannot_affect_prefix(models,layout):
    models,cfg=models;v,m=prefix();r=native()['record'];n=len(v.lonlat)
    r['gps_seq'][n:]=[-8.5,41.2];r['time_seq'][n:]+=9999
    changed=make_gps_view(7,r['gps_seq'],r['time_seq'],view='prefix80')
    contaminated=deepcopy(m);contaminated.update(full_route=[999],destination_label=999)
    one=enc.export_chunk(models['E3-c'],([v],[m]),view='prefix80',layout=layout,cfg=cfg)
    two=enc.export_chunk(models['E3-c'],([changed],[contaminated]),view='prefix80',layout=layout,cfg=cfg)
    assert one==two


@pytest.mark.parametrize('layout',LAYOUTS)
def test_corrupt_grammar_support_codes(models,layout):
    models,cfg=models;r=enc.export_chunk(models['E3-c'],[native()],view='full_native',layout=layout,cfg=cfg)[0]
    for key,value in [('input_text','fake'),('selected_input_sha256','wrong'),('codes',[[True,0,0,0]]),('route',[999])]:
        bad=deepcopy(r);bad[key]=value
        with pytest.raises(ValueError):enc.validate_row(bad,view='full_native',layout=layout,num_roads=3)
    bad=deepcopy(r)
    bad['block_counts'][0]+=1
    with pytest.raises(ValueError):enc.validate_row(bad,view='full_native',layout=layout,num_roads=3)


def test_real_consumer_2049_tail_corruption(models,tmp_path,monkeypatch):
    models,cfg=models;root=tmp_path/'artifacts';root.mkdir();out=root/'pilot_export';out.mkdir()
    (tmp_path/'configs').mkdir()
    for name in [ms.CONFIG,'configs/stage3_e5_rules.json']:
        (tmp_path/name).write_bytes((ms.ROOT/name).read_bytes())
    monkeypatch.setattr(ms,'ROOT',tmp_path)
    proof=dict(kind='authenticated_e5_pilot10_tokenizer',city='porto',layout='road_only',test_only=True)
    cert=dict(path='synthetic CPU terminal',sha256='a'*64,git_revision='b'*40)
    source=dict(city='porto',ids={s:np.arange(n,dtype=np.int64) for s,n in [('train',2049),('validation',1)]},
        counts={'train':2049,'validation':1},cfg=cfg,population_manifest=root/'population',evidence=Evidence())
    real=enc.export_chunk(models['E3-c'],[native(11,0)],view='full_native',layout='road_only',cfg=cfg)[0]
    def inputs(source,split,**kw):
        for start in range(0,source['counts'][split],2048):
            yield [native(11,i) for i in range(start,min(start+2048,source['counts'][split]))]
    def encode(model,payload,**kw):
        result=[]
        for item in payload:
            row=deepcopy(real);row.update(enc.input_contract(item,view='full_native',layout='road_only',num_roads=3));result.append(row)
        return result
    monkeypatch.setattr(run,'export_chunk',encode);monkeypatch.setattr(consume,'input_batches',inputs)
    # Explicit fixture replacement: no real city population or100epoch/Git claim.
    monkeypatch.setattr(consume,'verify_code',lambda *a:None)
    r=dict(experiment_id=out.name,kind='stage3_e5_pilot10_encoded_corpus',status='completed',city='porto',
        view='full_native',layout='road_only',seed=42,population_policy=POLICY,data_fraction=.1,
        counts=source['counts'],num_roads=3,device='cpu',cpu_threads=1,encoder_batch_size=1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        population_manifest=str(source['population_manifest']),matching_path=None,
        selected_unique_coverage=2050,resolved_model_config=cfg,model_provenance=proof,model_terminal=cert,rule=None,source_sha256={},splits={})
    for split in source['counts']:
        r['splits'][split]=run.export_split(models['E3-c'],inputs(source,split),source=source,split=split,
            view='full_native',layout='road_only',folder=out/split,progress=lambda s:None)
    def check(record=r,expected_proof=proof):
        (out/'run.json').write_text(json.dumps(record));s=deepcopy(source);s['evidence']=Evidence()
        c=consume.E5Pilot10EncodedSource(out,s,view='full_native',layout='road_only',expected_model_provenance=expected_proof,expected_model_terminal=cert)
        return {split:sum(len(rows) for rows in c.chunks(split)) for split in s['counts']}
    assert check()==source['counts'] and r['splits']['train']['chunks'][-1]['rows']==1
    for key,value in [('counts',{'train':2050,'validation':1}),('test_dispatch_allowed',True),('population_manifest','old'),('device','cuda'),('actual_budget_matched',True),('stage2_winner_verified',True),('model_terminal',{}),('rule',asdict(rule_for('rule_gap15s'))),('model_provenance',{'kind':'authenticated_complete_e5_tokenizer'})]:
        bad=deepcopy(r);bad[key]=value
        with pytest.raises(ValueError):check(bad)
    with pytest.raises(ValueError):check(expected_proof={**proof,'layout':'rule_gap15s'})
    shard=Path(r['splits']['train']['chunks'][0]['path']);saved=shard.read_text();rows=[json.loads(x) for x in saved.splitlines()]
    for change in ['identity','input_hash','parity','text','support']:
        changed=deepcopy(rows)
        if change=='identity':changed[0]['traj_id']=99999
        elif change=='input_hash':changed[0]['selected_input_sha256']='f'*64
        elif change=='parity':changed[0]['length_bits']=[1]
        elif change=='text':changed[0]['input_text']='incorrect'
        else:changed[0]['selected_points']=12
        shard.write_text('\n'.join(json.dumps(x) for x in changed)+'\n')
        bad=deepcopy(r);bad['splits']['train']['chunks'][0]['sha256']=sha256(shard)
        with pytest.raises(ValueError):check(bad)
    shard.write_text(saved);bad=deepcopy(r);bad['splits']['train']['summary']['rq_tuples']+=1
    with pytest.raises(ValueError):check(bad)
    with pytest.raises(ValueError):run.export_split(None,[],source=source,split='test',view='full_native',layout='road_only',folder=out/'test',progress=lambda s:None)


def test_all_failed_calls_no_encoder(models,monkeypatch):
    models,cfg=models;v,m=prefix(failed=True)
    def forbidden(*a,**kw):raise AssertionError('No model for failed prefix')
    monkeypatch.setattr(models['E3-c'],'encode',forbidden)
    out=enc.export_chunk(models['E3-c'],([v],[m]),view='prefix80',layout='road_only',cfg=cfg)
    assert len(out)==1 and out[0]['status']=='missing_match_input'


@pytest.mark.parametrize('layout',LAYOUTS)
def test_actual_prefix_input_export_consume_without_test_files(models,tmp_path,monkeypatch,layout):
    from types import SimpleNamespace
    models,cfg=models;art=tmp_path/'artifacts';art.mkdir();data=art/'data';data.mkdir()
    match=art/'matching';match.mkdir();net=art/'network';net.mkdir();out=art/'export';out.mkdir()
    (tmp_path/'configs').mkdir()
    for name in [ms.CONFIG,'configs/stage3_e5_rules.json']:
        (tmp_path/name).write_bytes((ms.ROOT/name).read_bytes())
    monkeypatch.setattr(ms,'ROOT',tmp_path)
    def save(path,value):path.write_text(json.dumps(value));return sha256(path)
    netsha=save(net/'run.json',dict(kind='stage2_static_matching_network',status='completed',source_sha256={},output_sha256={}))
    raw=[native(11,9)['record'],dict(traj_id=8,gps_seq=None,time_seq=None),native(11,7)['record'],native(11,10)['record']]
    parquet=data/'traj.parquet'
    pq.write_table(pa.table(dict(traj_id=[r['traj_id'] for r in raw],
        geometry=[None if r['gps_seq'] is None else r['gps_seq'].tolist() for r in raw],
        time=[None if r['time_seq'] is None else r['time_seq'].tolist() for r in raw])),parquet)
    source=dict(city='porto',cfg=cfg,evidence=Evidence(),population_manifest=art/'population',data=data,
        prepared={'source_sha256':{'traj.parquet':sha256(parquet)}},counts={'train':2,'validation':1},
        parent_counts={'train':3,'validation':1,'test':1},ids={'train':np.array([7,9]),'validation':np.array([10])},
        indices={'train':np.array([2,0]),'validation':np.array([3])})
    record=dict(kind='stage2_matching_full-prefix',status='completed',city='porto',view='prefix80',seed=42,
        batch_size=2048,counts=source['parent_counts'],source_sha256={},source_code_sha256={},
        network_path=str(net),network_manifest_sha256=netsha,splits={})
    for split,trips in [('train',[9,8,7]),('validation',[10])]:
        d=match/split/'chunk_000000';d.mkdir(parents=True)
        rows=[prefix(11,trip,failed=trip==7)[1] for trip in trips]
        (d/'matches.jsonl').write_text('\n'.join(json.dumps(x) for x in rows)+'\n');(d/'input.csv').write_text('fixture\n')
        digest=save(d/'run.json',dict(status='completed',rows=len(rows),omp=False,
            input_sha256=sha256(d/'input.csv'),output_sha256={'matches.jsonl':sha256(d/'matches.jsonl')}))
        statuses={}
        for r in rows:statuses[r['status']]=statuses.get(r['status'],0)+1
        record['splits'][split]=dict(status='completed',unique_full_coverage=True,samples=len(rows),statuses=statuses,
            chunks=[dict(path=str(d),rows=len(rows),manifest_sha256=digest)])
    # Deliberately no TEST directory: it must never be opened.
    record['splits']['test']={'status':'completed','fixture':'metadata only'}
    save(match/'run.json',record)
    proof=dict(kind='authenticated_e5_pilot10_tokenizer',city='porto',layout=layout,test_only=True)
    cert=dict(path='synthetic CPU terminal',sha256='a'*64,git_revision='b'*40)
    def terminal(*a,**kw):return models['E3-c'],source,rule_for(layout),proof,cert
    monkeypatch.setattr(run,'load_model',terminal)
    args=SimpleNamespace(city='porto',layout=layout,tokenizer=art/'model',manifest=art/'population',matching=match,view='prefix80')
    r=dict(experiment_id=out.name,kind='stage3_e5_pilot10_encoded_corpus',status='running',city='porto',layout=layout,
        view='prefix80',seed=42,population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,
        encoder_batch_size=1,full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False)
    run.execute(args,out,r);r['status']='completed';save(out/'run.json',r)
    assert r['splits']['train']['summary']['missing_match_input']==1
    assert r['splits']['train']['summary']['encoded']==1
    # Only production model/city/Git authentication is synthetic; input SHA,
    # matching, code forwards, export and complete consumer execute for real.
    monkeypatch.setattr(consume,'verify_code',lambda *a:None)
    source['evidence']=Evidence()
    c=consume.E5Pilot10EncodedSource(out,source,view='prefix80',layout=layout,matching=match,expected_model_provenance=proof,expected_model_terminal=cert)
    assert [row['traj_id'] for rows in c.chunks('train') for row in rows]==[7,9]
    assert sum(len(rows) for rows in c.chunks('validation'))==1
    assert all('/test/' not in path for path in source['evidence'].hashes)
    failed=out/'train/chunk_000000.jsonl';rows=[json.loads(x) for x in failed.read_text().splitlines()]
    rows[0]['match_status']='unmatched_disconnected'
    failed.write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
    r['splits']['train']['chunks'][0]['sha256']=sha256(failed);save(out/'run.json',r)
    source['evidence']=Evidence()
    c=consume.E5Pilot10EncodedSource(out,source,view='prefix80',layout=layout,matching=match,expected_model_provenance=proof,expected_model_terminal=cert)
    with pytest.raises(ValueError,match='raw input'):list(c.chunks('train'))


def test_code_inventory_must_exist_and_match_producer_git(monkeypatch):
    assert all((run.ROOT/n).is_file() for n in run.SOURCES)
    path=run.ROOT/run.SOURCES[0];mapping={str(n):sha256(run.ROOT/n) for n in run.SOURCES}
    record={'git_revision':'a'*40,'source_code_sha256':mapping}
    monkeypatch.setattr(consume.subprocess,'check_output',lambda args,**kw:(run.ROOT/args[-1].split(':',1)[1]).read_bytes())
    consume.verify_code(record,Evidence())
    monkeypatch.setattr(consume.subprocess,'check_output',lambda *a,**kw:b'wrong producer bytes')
    with pytest.raises(ValueError,match='producer Git'):consume.verify_code(record,Evidence())


def test_rule_event_ids_and_zero_time_reach_real_encoder(models,monkeypatch):
    from htp_reproduction.stage2_segments import point_block_ids
    models,cfg=models;model=models['E3-c'];item=native()
    item['record']['gps_seq'][5:8]=item['record']['gps_seq'][4]
    item['record']['time_seq'][9]=item['record']['time_seq'][8]
    observed=[];original=model.encode
    def spy(x,lengths,block_ids):
        observed.append(block_ids.detach().clone());return original(x,lengths,block_ids)
    monkeypatch.setattr(model,'encode',spy)
    row=enc.export_chunk(model,[item],view='full_native',layout='rule_gap0s',cfg=cfg)[0]
    r=item['record'];blocks=enc.observed_layout(r['path'],item['occurrence'],r['time_seq'],r['gps_seq'],rule_for('rule_gap0s'))
    assert len(row['codes'])>2
    np.testing.assert_array_equal(observed[0][0].numpy(),point_block_ids(blocks,len(r['gps_seq'])))
    assert row['selected_points']==23 and sum(row['block_counts'])==23
    assert row['selected_input_sha256']==enc.input_contract(item,view='full_native',layout='rule_gap0s',num_roads=3)['selected_input_sha256']


def test_own_passed_cpu_terminal_git_and_source_binding(tmp_path,monkeypatch):
    """Actual temporary Git/files; heavy production-model authentication replaced."""
    from types import SimpleNamespace
    import subprocess
    import htp_reproduction.stage3_e5_pilot10_training as training
    art=tmp_path/'artifacts';art.mkdir();terminal=art/'model_pilot10_terminal';terminal.mkdir()
    code=tmp_path/'checker.py';code.write_text('certified = True\n')
    data=art/'source.txt';data.write_text('selected TRAIN fixture\n')
    def git(*args):return subprocess.check_output(['git',*args],cwd=tmp_path,stderr=subprocess.STDOUT).decode().strip()
    git('init','-q');git('add','checker.py');git('-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture')
    rev=git('rev-parse','HEAD');proof={'kind':'authenticated_e5_pilot10_tokenizer','fixture':True}
    def source(*a,**kw):
        e=Evidence();e.check(data)
        return object(),{'evidence':e},None,proof
    monkeypatch.setattr(ms,'ROOT',tmp_path);monkeypatch.setattr(enc,'ROOT',tmp_path);monkeypatch.setattr(training,'ROOT',tmp_path)
    monkeypatch.setattr(enc,'code_paths',lambda *a:['checker.py'])
    monkeypatch.setattr(enc,'load_terminal_e5_pilot10',source)
    r=dict(kind='stage3_e5_pilot10_tokenizer_terminal_verification',status='passed',
        experiment_id=terminal.name,city='porto',layout='road_only',seed=42,device='cpu',cpu_threads=1,
        formal_hypothesis_result=False,stage2_winner_verified=False,actual_budget_matched=False,
        full_dispatch_allowed=False,test_dispatch_allowed=False,git_revision=rev,provenance=proof,
        source_code_sha256={'checker.py':sha256(code)},source_sha256={str(data):sha256(data),str(code):sha256(code)})
    a=SimpleNamespace(model_terminal=terminal,city='porto',layout='road_only',tokenizer=art/'model',manifest=art/'population',cost_run=art/'cost',cost_terminal=art/'cost_terminal')
    def check(record):
        (terminal/'run.json').write_text(json.dumps(record));return enc.load_model(a)
    _,s,_,_,certificate=check(r)
    assert certificate['sha256']==sha256(terminal/'run.json') and str(terminal/'run.json') in s['evidence'].hashes
    for key,value in [('kind','old_full_terminal'),('status','running'),('city','chengdu'),('layout','rule_gap15s'),('actual_budget_matched',True),('provenance',{})]:
        bad=deepcopy(r);bad[key]=value
        with pytest.raises(ValueError):check(bad)
    bad=deepcopy(r);bad['source_sha256'].pop(str(data))
    with pytest.raises(ValueError,match='inventory'):check(bad)
    code.write_text('certified = False\n');bad=deepcopy(r)
    bad['source_code_sha256']['checker.py']=sha256(code);bad['source_sha256'][str(code)]=sha256(code)
    with pytest.raises(ValueError,match='producer Git'):check(bad)
