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
import yaml
from htp_reproduction.common import UPSTREAM, load_upstream, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.h1_views import make_gps_view
from htp_reproduction.stage234_pilot10 import POLICY
import htp_reproduction.stage2_pilot10_encoding as enc
import htp_reproduction.stage2_pilot10_encode_run as run
import htp_reproduction.stage2_pilot10_encoded_source as consume
import htp_reproduction.stage2_pilot10_model_source as ms
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE
from htp_reproduction.stage2_text import length_bits
load_upstream()
from model.rqvae import RQVAE


def native(n=23,trip=7):
    t=np.arange(n,dtype=np.float64)
    return dict(record=dict(traj_id=trip,gps_seq=np.column_stack((-8.66+t*.0001,41.15+t*.0001)),
        time_seq=t*15,path=np.array([0,1,2]),dxy='forbidden target',percent_dist='forbidden target'),
        occurrence=np.array([0]*min(3,n)+[2]*max(0,n-3)))


def prefix(n=23,trip=7,failed=False):
    r=native(n,trip)['record'];v=make_gps_view(trip,r['gps_seq'],r['time_seq'],view='prefix80')
    occ=[0]*min(3,len(v.lonlat))+[2]*max(0,len(v.lonlat)-3)
    m=dict(traj_id=trip,view='prefix80',selected_input_sha256=v.input_sha256,
        selected_points=len(v.lonlat),native_length=n,native_indices=v.native_indices.tolist(),
        status='matched',cpath=[0,1,2],opath=[0 if x==0 else 2 for x in occ],occurrence=occ)
    if failed:m.update(status='unmatched_no_candidate',cpath=[],opath=[])
    return v,m


@pytest.fixture(scope='module')
def models():
    cfg=yaml.safe_load((UPSTREAM/'config/porto/stage1_config.yaml').read_text());cfg['num_roads']=3
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42);base=RQVAE(cfg,torch.randn(3,128)).eval().requires_grad_(False)
    return {'E3-a':base,'E3-b':Stage2BlockRQVAE(base).eval().requires_grad_(False),
            'E3-c':Stage2BlockRQVAE(base).eval().requires_grad_(False)},cfg


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
@pytest.mark.parametrize('view',['full_native','prefix80'])
def test_real_cpu_forward_without_decoder(models,monkeypatch,variant,view):
    models,cfg=models;model=models[variant];base=model if variant=='E3-a' else model.backbone
    def forbidden(*a,**kw):raise AssertionError('Decoder must not execute')
    monkeypatch.setattr(base.decoder,'forward',forbidden)
    hits=[b.codebook_hit.clone() for b in base.rq_quant.codebooks];rng=torch.get_rng_state().clone()
    if view=='full_native':payload=[native(),native(11,9)]
    else:
        v,m=prefix();fv,fm=prefix(11,9,True);payload=([v,fv],[m,fm])
    out=enc.export_chunk(model,payload,view=view,variant=variant,cfg=cfg)
    items=payload if view=='full_native' else list(zip(*payload,strict=True))
    assert [r['traj_id'] for r in out]==[7,9]
    for row,item in zip(out,items,strict=True):
        contract=enc.input_contract(item,view=view,variant=variant,num_roads=3)
        assert all(row[k]==v for k,v in contract.items())
    if view=='prefix80':assert out[1]['status']=='missing_match_input' and out[1]['codes'] is None
    elif variant=='E3-a':assert len(out[0]['codes'])==3 and out[0]['length_bits']==length_bits(23)
    else:assert '<road_1><empty>' in out[0]['input_text']
    assert torch.equal(torch.get_rng_state(),rng)
    for b,h in zip(base.rq_quant.codebooks,hits,strict=True):assert torch.equal(b.codebook_hit,h)
    json.dumps(out,allow_nan=False)


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_future_mutation_cannot_affect_prefix(models,variant):
    models,cfg=models;v,m=prefix();r=native()['record'];n=len(v.lonlat)
    r['gps_seq'][n:]=[-8.5,41.2];r['time_seq'][n:]+=9999
    changed=make_gps_view(7,r['gps_seq'],r['time_seq'],view='prefix80')
    contaminated=deepcopy(m);contaminated.update(full_route=[999],destination_label=999)
    one=enc.export_chunk(models[variant],([v],[m]),view='prefix80',variant=variant,cfg=cfg)
    two=enc.export_chunk(models[variant],([changed],[contaminated]),view='prefix80',variant=variant,cfg=cfg)
    assert one==two


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_corrupt_grammar_support_codes(models,variant):
    models,cfg=models;r=enc.export_chunk(models[variant],[native()],view='full_native',variant=variant,cfg=cfg)[0]
    for key,value in [('input_text','fake'),('selected_input_sha256','wrong'),('codes',[[True,0,0,0]]),('route',[999])]:
        bad=deepcopy(r);bad[key]=value
        with pytest.raises(ValueError):enc.validate_row(bad,view='full_native',variant=variant,num_roads=3)
    bad=deepcopy(r)
    if variant=='E3-a':bad['length_bits'][0]=1-bad['length_bits'][0]
    else:bad['block_counts'][0]+=1
    with pytest.raises(ValueError):enc.validate_row(bad,view='full_native',variant=variant,num_roads=3)


def test_selected_parquet_order_and_unselected_invalid_gps(tmp_path):
    raw=[native(11,9)['record'],dict(traj_id=8,gps_seq=None,time_seq=None),native(11,7)['record']]
    path=tmp_path/'raw.parquet'
    pq.write_table(pa.table(dict(traj_id=[r['traj_id'] for r in raw],
        geometry=[None if r['gps_seq'] is None else r['gps_seq'].tolist() for r in raw],
        time=[None if r['time_seq'] is None else r['time_seq'].tolist() for r in raw])),path,row_group_size=1)
    views=list(enc.selected_views(path,np.array([7,9]),np.array([2,0])))
    assert [v.traj_id for v in views]==[7,9] and all(len(v.lonlat)==8 for v in views)
    for ids,pos in [([7,9],[0,2]),([7,7],[2,0]),([7,9],[2,3])]:
        with pytest.raises(ValueError):list(enc.selected_views(path,np.array(ids),np.array(pos)))


def test_real_consumer_2049_tail_corruption(models,tmp_path,monkeypatch):
    models,cfg=models;root=tmp_path/'artifacts';root.mkdir();out=root/'pilot_export';out.mkdir()
    monkeypatch.setattr(ms,'ROOT',tmp_path)
    proof=dict(kind='authenticated_pilot10_tokenizer',city='porto',variant='E3-a',test_only=True)
    source=dict(city='porto',ids={s:np.arange(n,dtype=np.int64) for s,n in [('train',2049),('validation',1)]},
        counts={'train':2049,'validation':1},cfg=cfg,population_manifest=root/'population',evidence=Evidence())
    real=enc.export_chunk(models['E3-a'],[native(11,0)],view='full_native',variant='E3-a',cfg=cfg)[0]
    def inputs(source,split,**kw):
        for start in range(0,source['counts'][split],2048):
            yield [native(11,i) for i in range(start,min(start+2048,source['counts'][split]))]
    def encode(model,payload,**kw):
        result=[]
        for item in payload:
            row=deepcopy(real);row.update(enc.input_contract(item,view='full_native',variant='E3-a',num_roads=3));result.append(row)
        return result
    monkeypatch.setattr(run,'export_chunk',encode);monkeypatch.setattr(consume,'input_batches',inputs)
    # Explicit fixture replacement: no real city population or100epoch/Git claim.
    monkeypatch.setattr(consume,'verify_code',lambda *a:None)
    r=dict(experiment_id=out.name,kind='stage2_pilot10_encoded_corpus',status='completed',city='porto',
        view='full_native',variant='E3-a',seed=42,population_policy=POLICY,data_fraction=.1,
        counts=source['counts'],num_roads=3,device='cpu',cpu_threads=1,encoder_batch_size=1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        population_manifest=str(source['population_manifest']),matching_path=None,
        selected_unique_coverage=2050,resolved_model_config=cfg,model_provenance=proof,source_sha256={},splits={})
    for split in source['counts']:
        r['splits'][split]=run.export_split(models['E3-a'],inputs(source,split),source=source,split=split,
            view='full_native',variant='E3-a',folder=out/split,progress=lambda s:None)
    def check(record=r,expected_proof=proof):
        (out/'run.json').write_text(json.dumps(record));s=deepcopy(source);s['evidence']=Evidence()
        c=consume.Pilot10EncodedSource(out,s,view='full_native',variant='E3-a',expected_model_provenance=expected_proof)
        return {split:sum(len(rows) for rows in c.chunks(split)) for split in s['counts']}
    assert check()==source['counts'] and r['splits']['train']['chunks'][-1]['rows']==1
    for key,value in [('counts',{'train':2050,'validation':1}),('test_dispatch_allowed',True),('population_manifest','old'),('device','cuda')]:
        bad=deepcopy(r);bad[key]=value
        with pytest.raises(ValueError):check(bad)
    with pytest.raises(ValueError):check(expected_proof={**proof,'variant':'E3-c'})
    shard=Path(r['splits']['train']['chunks'][0]['path']);saved=shard.read_text();rows=[json.loads(x) for x in saved.splitlines()]
    for change in ['identity','input_hash','parity','text','support']:
        changed=deepcopy(rows)
        if change=='identity':changed[0]['traj_id']=99999
        elif change=='input_hash':changed[0]['selected_input_sha256']='f'*64
        elif change=='parity':changed[0]['length_bits'][0]^=1
        elif change=='text':changed[0]['input_text']='incorrect'
        else:changed[0]['selected_points']=12
        shard.write_text('\n'.join(json.dumps(x) for x in changed)+'\n')
        bad=deepcopy(r);bad['splits']['train']['chunks'][0]['sha256']=sha256(shard)
        with pytest.raises(ValueError):check(bad)
    shard.write_text(saved);bad=deepcopy(r);bad['splits']['train']['summary']['rq_tuples']+=1
    with pytest.raises(ValueError):check(bad)
    with pytest.raises(ValueError):run.export_split(None,[],source=source,split='test',view='full_native',variant='E3-a',folder=out/'test',progress=lambda s:None)


def test_all_failed_calls_no_encoder(models,monkeypatch):
    models,cfg=models;v,m=prefix(failed=True)
    def forbidden(*a,**kw):raise AssertionError('No model for failed prefix')
    monkeypatch.setattr(models['E3-c'],'encode',forbidden)
    out=enc.export_chunk(models['E3-c'],([v],[m]),view='prefix80',variant='E3-c',cfg=cfg)
    assert len(out)==1 and out[0]['status']=='missing_match_input'


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_actual_prefix_input_export_consume_without_test_files(models,tmp_path,monkeypatch,variant):
    from types import SimpleNamespace
    models,cfg=models;art=tmp_path/'artifacts';art.mkdir();data=art/'data';data.mkdir()
    match=art/'matching';match.mkdir();net=art/'network';net.mkdir();out=art/'export';out.mkdir()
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
    proof=dict(kind='authenticated_pilot10_tokenizer',city='porto',variant=variant,test_only=True)
    def terminal(*a,**kw):return models[variant],source,proof
    monkeypatch.setattr(run,'load_terminal_pilot10',terminal)
    args=SimpleNamespace(city='porto',variant=variant,tokenizer=art/'model',manifest=art/'population',matching=match,view='prefix80')
    r=dict(experiment_id=out.name,kind='stage2_pilot10_encoded_corpus',status='running',city='porto',variant=variant,
        view='prefix80',seed=42,population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,
        encoder_batch_size=1,full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False)
    run.execute(args,out,r);r['status']='completed';save(out/'run.json',r)
    assert r['splits']['train']['summary']['missing_match_input']==1
    assert r['splits']['train']['summary']['encoded']==1
    # Only production model/city/Git authentication is synthetic; input SHA,
    # matching, code forwards, export and complete consumer execute for real.
    monkeypatch.setattr(consume,'verify_code',lambda *a:None)
    source['evidence']=Evidence()
    c=consume.Pilot10EncodedSource(out,source,view='prefix80',variant=variant,matching=match,expected_model_provenance=proof)
    assert [row['traj_id'] for rows in c.chunks('train') for row in rows]==[7,9]
    assert sum(len(rows) for rows in c.chunks('validation'))==1
    assert all('/test/' not in path for path in source['evidence'].hashes)
    failed=out/'train/chunk_000000.jsonl';rows=[json.loads(x) for x in failed.read_text().splitlines()]
    rows[0]['match_status']='unmatched_disconnected'
    failed.write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
    r['splits']['train']['chunks'][0]['sha256']=sha256(failed);save(out/'run.json',r)
    source['evidence']=Evidence()
    c=consume.Pilot10EncodedSource(out,source,view='prefix80',variant=variant,matching=match,expected_model_provenance=proof)
    with pytest.raises(ValueError,match='raw input'):list(c.chunks('train'))


def test_code_inventory_must_exist_and_match_producer_git(monkeypatch):
    assert all((run.ROOT/n).is_file() for n in run.SOURCES)
    path=run.ROOT/run.SOURCES[0];mapping={str(n):sha256(run.ROOT/n) for n in run.SOURCES}
    record={'git_revision':'a'*40,'source_code_sha256':mapping}
    monkeypatch.setattr(consume.subprocess,'check_output',lambda args,**kw:(run.ROOT/args[-1].split(':',1)[1]).read_bytes())
    consume.verify_code(record,Evidence())
    monkeypatch.setattr(consume.subprocess,'check_output',lambda *a,**kw:b'wrong producer bytes')
    with pytest.raises(ValueError,match='producer Git'):consume.verify_code(record,Evidence())
