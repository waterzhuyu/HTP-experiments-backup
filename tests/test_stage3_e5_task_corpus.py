from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.h1_sources import Evidence, SPLITS
from htp_reproduction.h1_views import make_gps_view
from htp_reproduction.stage2_destination import DestinationTargets
from htp_reproduction.stage2_encode_run import new_summary, add_summary, codebook_statistics, write_encoded_chunk
from htp_reproduction.stage2_task_corpus import tokenize_rows, sft_example
from htp_reproduction.stage2_text import (OFFICIAL_REQUEST, THINK, prepare_example,
    destination_prompt as old_destination_prompt)
from htp_reproduction.stage3_e5 import E5Rule
from htp_reproduction.stage3_e5_encode_run import SOURCES as ENCODE_SOURCES
from htp_reproduction.stage3_e5_encoding import export_e5_chunk
from htp_reproduction.stage3_e5_task_corpus import (given_route_rows, destination_rows,
    destination_prompt, answer_tokens, write_split)
from htp_reproduction.stage3_e5_task_source import E5TaskCorpus
import htp_reproduction.stage3_e5_task_corpus as producer
import htp_reproduction.verify_stage3_e5_task_corpus as verifier
from test_stage2_native_data import fixture
from test_stage2_rqvae import model
from test_stage2_task_corpus import tokenizer


def description():
    return ("Here is a summary of the user's travel information: The road sequence is "
        "<road_0><road_1><road_2>, mainly passing through A. The trip started at Monday "
        "morning 09:00, with an estimated travel time of 20 seconds. "+OFFICIAL_REQUEST)


def actual_rows(model,view,rule=E5Rule(min_block_seconds=0)):
    model.requires_grad_(False);rows,mbr,*_=fixture()
    for row in rows:
        row['record']['path']=np.array([0,1,2])
        row['occurrence']=np.array([0]*3+[2]*(len(row['record']['gps_seq'])-3))
    rows[0]['record']['gps_seq'][5:8]=rows[0]['record']['gps_seq'][4]
    cfg=dict(num_roads=3,mbr=mbr)
    if view=='full_native':return export_e5_chunk(model,rows,view=view,rule=rule,cfg=cfg),cfg
    views=[];matches=[]
    for row in rows:
        r=row['record'];v=make_gps_view(int(r['traj_id']),r['gps_seq'],r['time_seq'],view='prefix80');n=len(v.lonlat)
        occ=row['occurrence'][:n].tolist();route=r['path'].tolist()
        views.append(v);matches.append(dict(traj_id=v.traj_id,view='prefix80',
            selected_input_sha256=v.input_sha256,selected_points=n,native_length=v.native_length,
            native_indices=v.native_indices.tolist(),status='matched',cpath=route,
            opath=[route[i] for i in occ],occurrence=occ))
    # Failed rematching stays in all task denominators.
    matches[1].update(status='unmatched_disconnected',cpath=[])
    return export_e5_chunk(model,(views,matches),view=view,rule=rule,cfg=cfg),cfg


def test_actual_multituple_answer_uses_public_conditions_without_old_answer(model,tokenizer):
    encoded,_=actual_rows(model,'full_native')
    rows=given_route_rows([7,4],[description()]*2,encoded,num_roads=3)
    assert rows[0]['answer']==encoded[0]['input_text']
    assert len(encoded[0]['codes'])>2
    assert '<road_1><empty>' in rows[0]['answer']
    assert rows[0]['prompt'].startswith(description()[:-len(OFFICIAL_REQUEST)])
    packed=tokenize_rows(tokenizer,rows,max_context=2000)
    for r in packed:
        assert r['target_tokens']==answer_tokens(r['answer'],task='given_route',num_roads=3)
        assert sft_example(r)==prepare_example(tokenizer,r['prompt'],r['answer'],max_context=2000)


def test_destination_target_coordinates_and_future_fields_never_reach_prompt(model,tokenizer):
    encoded,_=actual_rows(model,'prefix80')
    class Labels:
        traj_ids=np.array([4,7]);road_ids=np.array([0,1])
        @property
        def lonlat(self):raise AssertionError('Task tokens must never read endpoint coordinates')
    first=tokenize_rows(tokenizer,destination_rows(encoded,Labels(),num_roads=3),max_context=2000)
    polluted=deepcopy(encoded)
    for r in polluted:r.update(full_route=[999],full_duration=10000,destination_label=999,suffix_gps=[999])
    changed=SimpleNamespace(traj_ids=np.array([4,7]),road_ids=np.array([2,0]))
    second=tokenize_rows(tokenizer,destination_rows(polluted,changed,num_roads=3),max_context=2000)
    for a,b in zip(first,second,strict=True):
        assert a['prompt']==b['prompt'] and a['answer']!=b['answer']
        assert a['prefix_tokens']==b['prefix_tokens']
        assert a['input_ids'][:a['prefix_tokens']]==b['input_ids'][:b['prefix_tokens']]
        assert a['target_tokens']==2
    assert first[1]['match_status']=='unmatched_disconnected' and '<match_failed>' in first[1]['prompt']
    assert 'Monday' not in first[0]['prompt'] and '20 seconds' not in first[0]['prompt']


def test_road_only_prompt_is_exact_stage2_and_all_user_think_markers_are_masked(model,tokenizer):
    encoded,_=actual_rows(model,'prefix80',None)
    for row in encoded:assert destination_prompt(row,num_roads=3)==old_destination_prompt(row,variant='E3-c',num_roads=3)
    rows=[dict(traj_id=1,prompt='User includes '+THINK+' in text',answer='<road_2>',match_status='matched')]
    row=tokenize_rows(tokenizer,rows,max_context=2000)[0];e=sft_example(row)
    assert e['labels'][:row['prefix_tokens']]==[-100]*row['prefix_tokens']
    assert e['labels'][-2:]==tokenizer.encode('<road_2><|im_end|>',add_special_tokens=False)


@pytest.mark.parametrize('defect',['wrong_id','wrong_route','prefix_view','code_disagrees'])
def test_generation_rejects_wrong_actual_code_join(model,defect):
    encoded,_=actual_rows(model,'full_native')
    if defect=='wrong_id':encoded[0]['traj_id']=1
    elif defect=='wrong_route':encoded[0]['route']=[0,2,1]
    elif defect=='prefix_view':encoded[0]['view']='prefix80'
    else:encoded[0]['codes'][0][0]=(encoded[0]['codes'][0][0]+1)%32
    with pytest.raises(ValueError):given_route_rows([7,4],[description()]*2,encoded,num_roads=3)


@pytest.mark.parametrize('ids,roads',[
    ([4],[0]),([7,4],[0,1]),([4,4],[0,1]),([4,7],[0,3]),([4,7],[False,True])])
def test_destination_target_identity_or_class_corruption_is_rejected(model,ids,roads):
    encoded,_=actual_rows(model,'prefix80')
    targets=SimpleNamespace(traj_ids=np.array(ids),road_ids=np.array(roads))
    with pytest.raises(ValueError):destination_rows(encoded,targets,num_roads=3)


def setup_artifacts(tmp_path,model,monkeypatch,task,rule_name='rule_gap0s'):
    """Synthetic three-split fixture, with real CPU RQ codes; not an experiment."""
    rule=None if rule_name=='road_only' else E5Rule(min_block_seconds=0)
    view='full_native' if task=='given_route' else 'prefix80'
    encoded,cfg=actual_rows(model,view,rule)
    original=tmp_path/'original';original.mkdir()
    (original/'run.json').write_text('{"synthetic":true}')
    model_run=tmp_path/'synthetic_model';model_run.mkdir();(model_run/'model.pt').write_bytes(b'fixture identity, not production weights')
    protocol=tmp_path/'paired.json';protocol.write_text('{"synthetic":true}')
    source=dict(city='chengdu',cfg=cfg,corpus=original,counts={s:2 for s in SPLITS},
        ids={s:np.array([4+i*10,7+i*10]) for i,s in enumerate(SPLITS)},cr={'splits':{}})
    e=Evidence()
    for p in [original/'run.json',model_run/'model.pt',protocol,ROOT/'configs/stage3_e5_rules.json']:e.check(p)
    base_hashes=e.hashes.copy()
    for split in SPLITS:
        p=original/f'llm_{split}_traj.parquet'
        pd.DataFrame(dict(traj_id=source['ids'][split],desc=[description()]*2,answer=['POISON OLD RQ ANSWER']*2)).to_parquet(p,index=False)
        source['cr']['splits'][split]={'parquet_sha256':sha256(p)}
    provenance=dict(kind='authenticated_complete_e5_tokenizer',checkpoint_sha256=sha256(model_run/'model.pt'),
        training_run=str(model_run),paired_protocol=str(protocol),rule=None if rule is None else asdict(rule))
    export=tmp_path/'encoded';export.mkdir();splits={}
    for i,split in enumerate(SPLITS):
        rows=deepcopy(encoded)
        for r in rows:r['traj_id']+=i*10
        p=export/split;p.mkdir();chunk=write_encoded_chunk(p/'chunk_000000.jsonl',rows,[r['traj_id'] for r in rows])
        summary=new_summary();add_summary(summary,rows);summary['codebook_statistics']=codebook_statistics(summary['codebook_hits'])
        splits[split]=dict(status='completed',full_unique_coverage=True,expected=2,summary=summary,chunks=[chunk])
    exp_record=dict(kind='stage3_e5_full_encoded_corpus',status='completed',seed=42,city='chengdu',view=view,
        rule=None if rule is None else asdict(rule),rule_name=rule_name,counts=source['counts'],num_roads=3,
        full_unique_coverage=6,model_provenance=provenance,source_sha256=base_hashes,
        source_code_sha256={n:sha256(ROOT/n) for n in ENCODE_SOURCES},splits=splits)
    (export/'run.json').write_text(json.dumps(exp_record))
    def fresh():
        s=dict(source);s['evidence']=Evidence();s['evidence'].hashes=base_hashes.copy();return s
    def authenticate(corpus,tokenizer,*,expected_rule,paired_protocol_path):
        assert Path(tokenizer)==model_run and Path(paired_protocol_path)==protocol and expected_rule==rule
        return model,fresh(),rule,provenance
    monkeypatch.setattr(producer,'load_terminal_e5',authenticate)
    labels=tmp_path/'custom_labels';labels.mkdir()
    for split in SPLITS:
        np.savez(labels/f'{split}_labels.npz',traj_ids=source['ids'][split],
            road_ids=np.array([0,2]),lonlat=np.array([[104.1,30.7],[104.2,30.8]]))
    label_record=dict(kind='stage2_full_destination_labels',status='completed',city='chengdu',seed=42,
        num_roads=3,counts=source['counts'],source_sha256=base_hashes,source_code_sha256={},
        output_sha256={p.name:sha256(p) for p in labels.glob('*.npz')})
    (labels/'run.json').write_text(json.dumps(label_record))
    def read_targets(path,split,*,corpus_path):
        assert Path(path)==labels and corpus_path==original
        with np.load(labels/f'{split}_labels.npz') as z:
            targets=DestinationTargets(split,z['traj_ids'],z['road_ids'],z['lonlat']).validate(3)
        return targets,None,json.loads((labels/'run.json').read_text())
    monkeypatch.setattr(producer,'load_destination_targets',read_targets)
    args=SimpleNamespace(city='chengdu',task=task,rule=rule_name,rules_config=ROOT/'configs/stage3_e5_rules.json',
        tokenizer=model_run,paired_protocol=protocol,encoded=export,labels=labels if task=='destination' else None,
        model='/workspace/guozuyu/htp_models/Qwen3-1.7B')
    return args,fresh,rule,provenance


def build_task(tmp_path,model,monkeypatch,task,rule_name='rule_gap0s'):
    args,fresh,rule,provenance=setup_artifacts(tmp_path,model,monkeypatch,task,rule_name)
    output=tmp_path/'task';output.mkdir()
    record=dict(experiment_id='synthetic-engineering-fixture',kind='stage3_e5_full_task_corpus',
        status='running',seed=42,city='chengdu',task=task,variant='E5',rule_name=rule_name,git_revision='test fixture',
        source_code_sha256={n:sha256(ROOT/n) for n in producer.SOURCES})
    producer.execute(args,output,record);record['status']='completed'
    (output/'run.json').write_text(json.dumps(record))
    check=SimpleNamespace(corpus=output,tokenizer=args.tokenizer,paired_protocol=args.paired_protocol,
        rule=args.rule,rules_config=args.rules_config,output=tmp_path/'terminal.json')
    return output,record,check,fresh,rule,provenance


@pytest.mark.parametrize('task',['given_route','destination'])
@pytest.mark.parametrize('rule_name',['road_only','rule_gap0s'])
def test_all_three_split_writer_and_independent_terminal_full_text_roundtrip(tmp_path,model,monkeypatch,task,rule_name):
    output,r,args,fresh,rule,p=build_task(tmp_path,model,monkeypatch,task,rule_name)
    check={};verifier.verify(args,check)
    assert check['full_unique_coverage']==6 and check['formal_hypothesis_result'] is False
    for split in SPLITS:
        assert check['splits'][split]['rows']==2 and check['splits'][split]['all_answer_boundaries_verified']
        rows=pq.read_table(output/split/'chunk_000000.parquet').to_pylist()
        # Export order is deliberately different from sorted source IDs.
        assert [row['traj_id'] for row in rows]==list(reversed(fresh()['ids'][split].tolist()))
        assert all('POISON' not in row['answer'] for row in rows)
        if task=='destination':
            assert r['splits'][split]['status_counts']=={'matched':1,'unmatched_disconnected':1}
            assert all(row['target_tokens']==2 for row in rows)
    if task=='destination':assert r['labels_artifact'].endswith('/custom_labels')


@pytest.mark.parametrize('defect',['prompt','input_token','duplicate','summary','vocabulary','model'])
def test_terminal_rejects_corruption_after_output_checksums_are_recomputed(tmp_path,model,monkeypatch,defect):
    output,r,args,*_=build_task(tmp_path,model,monkeypatch,'given_route')
    if defect in {'prompt','input_token','duplicate'}:
        path=output/'train/chunk_000000.parquet';rows=pq.read_table(path).to_pylist()
        if defect=='prompt':rows[0]['prompt']+=' forged condition'
        elif defect=='input_token':rows[0]['input_ids'][0]+=1
        else:rows[1]['traj_id']=rows[0]['traj_id']
        from htp_reproduction.stage2_task_corpus import SCHEMA
        import pyarrow as pa
        pq.write_table(pa.Table.from_pylist(rows,schema=SCHEMA),path)
        r['splits']['train']['shards'][0]['sha256']=sha256(path)
        r['output_sha256']['train/chunk_000000.parquet']=sha256(path)
    elif defect=='summary':r['splits']['train']['token_lengths']['target']['mean']+=1
    elif defect=='model':r['model_provenance']=dict(r['model_provenance'],checkpoint_sha256='other-model')
    else:
        path=output/'shared_vocabulary.json';v=json.loads(path.read_text());v['added_tokens'][0]='corrupt'
        path.write_text(json.dumps(v));r['output_sha256']['shared_vocabulary.json']=sha256(path)
    (output/'run.json').write_text(json.dumps(r))
    with pytest.raises(ValueError):verifier.verify(args,{})


def test_real_tokenizer_writer_keeps_2048_plus_tail_without_resampling(tmp_path,tokenizer):
    n=2051;source=dict(counts={'train':n},ids={'train':np.arange(n)},cfg={'num_roads':3})
    rows=[dict(traj_id=i,prompt='Observed prefix input',answer='<road_2>',match_status='matched') for i in range(n)]
    chunks=(rows[i:i+1024] for i in range(0,n,1024))
    state=write_split(chunks,source=source,split='train',task='destination',tokenizer=tokenizer,
        capacity=2000,folder=tmp_path/'train',progress=lambda state:None)
    assert [s['rows'] for s in state['shards']]==[1024,1024,3]
    assert state['samples']==n and state['token_lengths']['target']['mean']==2
    with pytest.raises(FileExistsError):
        write_split(iter([]),source=source,split='train',task='destination',tokenizer=tokenizer,
            capacity=2000,folder=tmp_path/'train',progress=lambda state:None)


@pytest.mark.parametrize('defect',['short','duplicate','wrong_id','context'])
def test_full_task_population_or_capacity_failure_cannot_drop_rows(tmp_path,tokenizer,defect):
    rows=[dict(traj_id=i,prompt='Observed prefix',answer='<road_2>',match_status='matched') for i in [1,2]]
    if defect=='short':rows.pop()
    elif defect=='duplicate':rows[1]['traj_id']=1
    elif defect=='wrong_id':rows[1]['traj_id']=3
    source=dict(counts={'train':2},ids={'train':np.array([1,2])},cfg={'num_roads':3})
    with pytest.raises(ValueError):
        write_split(iter([rows]),source=source,split='train',task='destination',tokenizer=tokenizer,
            capacity=1 if defect=='context' else 2000,folder=tmp_path/'train',progress=lambda state:None)
