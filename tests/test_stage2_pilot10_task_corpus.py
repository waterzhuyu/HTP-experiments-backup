"""Real CPU original RQ + Qwen tokenizer; synthetic3-row population/auth gates.
No production100epoch model, full city, SFT or LLM forward is claimed.
"""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from htp_reproduction.common import ROOT, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage234_pilot10 import POLICY, SPLITS
from htp_reproduction.stage2_encode_run import write_encoded_chunk, new_summary, add_summary, codebook_statistics
from htp_reproduction.stage2_task_corpus import SCHEMA, tokenize_rows, sft_example
from htp_reproduction.stage2_text import OFFICIAL_REQUEST, prepare_example
import htp_reproduction.stage2_pilot10_task_corpus as prod
import htp_reproduction.stage2_pilot10_task_source as src
import htp_reproduction.stage2_pilot10_encoded_source as encsrc
import htp_reproduction.stage2_pilot10_model_source as ms
import htp_reproduction.verify_stage2_pilot10_task_corpus as verify
from htp_reproduction.stage2_pilot10_encoding import export_chunk
from test_stage2_pilot10_encoding import models, native, prefix
from test_stage2_task_corpus import tokenizer


def desc():
    return ("Here is a summary of the user's travel information: The road sequence is "
        "<road_0><road_1><road_2>, mainly passing through A. The trip started at Monday "
        "morning 09:00, with an estimated travel time of 20 seconds. "+OFFICIAL_REQUEST)


def save(path,record):path.write_text(json.dumps(record));return sha256(path)


def fixture(tmp_path,models,monkeypatch,task,variant='E3-c'):
    model,cfg=models;view=prod.view_for(task)
    monkeypatch.setattr(ms,'ROOT',tmp_path)
    art=tmp_path/'artifacts';art.mkdir();parent=art/'parent';parent.mkdir();population=art/'population';population.mkdir()
    modelpath=art/'model';modelpath.mkdir();save(modelpath/'run.json',{'synthetic_model_auth':True})
    save(population/'run.json',{'synthetic_population_auth':True})
    source=dict(city='porto',cfg=cfg,parent_corpus=parent,population_manifest=population,
        counts={'train':2,'validation':1},parent_counts={'train':3,'validation':2,'test':1},
        ids={'train':np.array([7,9]),'validation':np.array([20])})
    parentrecord=dict(city='porto',status='completed',splits={})
    for s,ids in [('train',[7,8,9]),('validation',[20,21])]:
        p=parent/f'llm_{s}_traj.parquet'
        pq.write_table(pa.table(dict(traj_id=ids,desc=[desc()]*len(ids),answer=['POISON OLD FULL ANSWER']*len(ids))),p)
        parentrecord['splits'][s]={'parquet_sha256':sha256(p)}
    save(parent/'run.json',parentrecord)
    baseline={str(p):sha256(p) for p in [modelpath/'run.json',population/'run.json',parent/'run.json']}
    def fresh():
        s=dict(source);s['evidence']=Evidence();s['evidence'].hashes=baseline.copy();return s
    proof=dict(kind='authenticated_pilot10_tokenizer',city='porto',variant=variant,test_only=True,
        population_manifest=str(population))
    def authenticate(tokenizer,*,city,variant: str,manifest_path):
        assert Path(tokenizer)==modelpath and city=='porto' and variant==proof['variant'] and manifest_path==population
        return model[variant],fresh(),proof
    monkeypatch.setattr(prod,'load_terminal_pilot10',authenticate)
    export=art/'export';export.mkdir();match=art/'matching' if task=='destination' else None;splits={};payloads={}
    for s in SPLITS:
        ids=source['ids'][s].tolist()
        if view=='full_native':payload=[native(23,i) for i in ids]
        else:
            pairs=[prefix(23,i,failed=i==7) for i in ids];payload=([x[0] for x in pairs],[x[1] for x in pairs])
        payloads[s]=payload;rows=export_chunk(model[variant],payload,view=view,variant=variant,cfg=cfg)
        folder=export/s;folder.mkdir();chunk=write_encoded_chunk(folder/'chunk_000000.jsonl',rows,ids)
        summary=new_summary();add_summary(summary,rows);summary['codebook_statistics']=codebook_statistics(summary['codebook_hits'])
        splits[s]=dict(status='completed',expected=len(ids),selected_unique_coverage=True,summary=summary,chunks=[chunk])
    r=dict(experiment_id='export',kind='stage2_pilot10_encoded_corpus',status='completed',city='porto',variant=variant,
        view=view,seed=42,population_policy=POLICY,data_fraction=.1,device='cpu',cpu_threads=1,encoder_batch_size=1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        counts=source['counts'],num_roads=3,resolved_model_config=cfg,model_provenance=proof,source_sha256=baseline,
        population_manifest=str(population),matching_path=None if match is None else str(match),selected_unique_coverage=3,splits=splits)
    save(export/'run.json',r)
    # Production model/city/Git and native-cache/FMM authentication are replaced;
    # encoded reader still reconstructs input_contract from actual synthetic GPS.
    monkeypatch.setattr(encsrc,'verify_code',lambda *args:None)
    monkeypatch.setattr(encsrc,'input_batches',lambda source,split,**kw:iter([payloads[split]]))
    monkeypatch.setattr(prod,'verify_code',lambda *args:None);monkeypatch.setattr(src,'verify_code',lambda *args:None)
    labels=art/'labels';labels.mkdir();labelrecord=dict(kind='stage2_full_destination_labels',status='completed',seed=42,
        city='porto',counts=source['parent_counts'],num_roads=3,source_sha256=baseline,source_code_sha256={},output_sha256={},splits={})
    for s,ids in [('train',[7,8,9]),('validation',[20,21])]:
        p=labels/(s+'_labels.npz')
        # object coordinate array would fail with allow_pickle=False if accessed.
        np.savez(p,traj_ids=np.array(ids),road_ids=np.array([i%3 for i in ids]),lonlat=np.array([object()],dtype=object))
        h=sha256(p);labelrecord['output_sha256'][p.name]=h
        labelrecord['splits'][s]=dict(samples=len(ids),labels_sha256=h,unseen_train_road_labels='FORBIDDEN FULL SUPPORT')
    # No TEST files at all.
    save(labels/'run.json',labelrecord)
    args=SimpleNamespace(city='porto',variant=variant,task=task,tokenizer=modelpath,manifest=population,encoded=export,
        matching=match,labels=labels if task=='destination' else None,model=Path('/workspace/guozuyu/htp_models/Qwen3-1.7B'))
    return args,fresh,proof


def build(tmp_path,models,monkeypatch,task='given_route',variant='E3-c'):
    args,fresh,proof=fixture(tmp_path,models,monkeypatch,task,variant)
    out=tmp_path/'artifacts'/'task';out.mkdir();r=prod.initial_record(args,out,'a'*40)
    prod.execute(args,out,r);r['status']='completed';save(out/'run.json',r)
    args.corpus=out;args.output=tmp_path/'artifacts'/'terminal.json'
    return args,r,fresh,proof


@pytest.mark.parametrize('task',['given_route','destination'])
@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_actual_code_tokenizer_writer_reader_and_independent_rebuild(tmp_path,models,monkeypatch,task,variant):
    args,r,_,_=build(tmp_path,models,monkeypatch,task,variant);result={};verify.verify(args,result)
    assert result['selected_unique_coverage']==3 and result['counts']=={'train':2,'validation':1}
    assert result['formal_hypothesis_result'] is False
    for s in SPLITS:
        rows=pq.read_table(args.corpus/s/'chunk_000000.parquet').to_pylist()
        assert all('POISON' not in row['answer'] for row in rows)
        assert result['splits'][s]['all_text_and_tokens_rebuilt']
    assert not (args.corpus/'test').exists()
    if task=='destination':
        assert r['splits']['train']['status_counts']=={'unmatched_no_candidate':1,'matched':1}
        assert r['splits']['train']['token_lengths']['target']['mean']==2
        assert all('llm_' not in p for p in result['verified_artifact_sha256'])


def test_label_loading_happens_after_all_prompts_and_never_reads_coordinates(models,tokenizer,monkeypatch):
    model,cfg=models;v,m=prefix();rows=export_chunk(model['E3-c'],([v],[m]),view='prefix80',variant='E3-c',cfg=cfg)
    events=[];old=prod.destination_prompt
    def prompt(*a,**kw):events.append('prompt');return old(*a,**kw)
    monkeypatch.setattr(prod,'destination_prompt',prompt)
    def labels():
        assert events==['prompt'];events.append('labels');return SimpleNamespace(traj_ids=np.array([7]),road_ids=np.array([1]))
    first=prod.destination_rows(rows,labels,variant='E3-c',num_roads=3)
    polluted=deepcopy(rows);polluted[0].update(full_route=[999],destination=999,suffix_gps='FORBIDDEN')
    second=prod.destination_rows(polluted,SimpleNamespace(traj_ids=np.array([7]),road_ids=np.array([2])),variant='E3-c',num_roads=3)
    assert first[0]['prompt']==second[0]['prompt'] and first[0]['answer']!=second[0]['answer']
    packed=tokenize_rows(tokenizer,first,max_context=2000)[0]
    assert sft_example(packed)==prepare_example(tokenizer,first[0]['prompt'],first[0]['answer'],max_context=2000)


@pytest.mark.parametrize('defect',['prompt','answer','token','boundary','order','summary','vocabulary','model','test','expected_model','expected_labels'])
def test_corruption_rejected_even_with_updated_output_sha(tmp_path,models,monkeypatch,defect):
    args,r,_,_=build(tmp_path,models,monkeypatch,'destination')
    if defect in {'prompt','answer','token','boundary','order'}:
        p=args.corpus/'train/chunk_000000.parquet';rows=pq.read_table(p).to_pylist()
        if defect=='prompt':rows[0]['prompt']+=' fake condition'
        elif defect=='answer':rows[0]['answer']='<road_0>'
        elif defect=='token':rows[0]['input_ids'][0]+=1
        elif defect=='boundary':rows[0]['prefix_tokens']-=1;rows[0]['target_tokens']+=1
        else:rows.reverse()
        pq.write_table(pa.Table.from_pylist(rows,schema=SCHEMA),p)
        r['splits']['train']['shards'][0]['sha256']=sha256(p);r['output_sha256']['train/chunk_000000.parquet']=sha256(p)
    elif defect=='summary':r['splits']['train']['status_counts']['matched']+=1
    elif defect=='vocabulary':
        p=args.corpus/'shared_vocabulary.json';v=json.loads(p.read_text());v['added_tokens'][0]='bad';save(p,v);r['output_sha256']['shared_vocabulary.json']=sha256(p)
    elif defect=='model':r['model_provenance']=dict(r['model_provenance'],variant='E3-b')
    elif defect=='test':r['splits']['test']=r['splits']['validation']
    elif defect=='expected_model':args.model=Path('/wrong/explicit/base')
    else:args.labels=tmp_path/'artifacts'/'wrong_labels'
    save(args.corpus/'run.json',r)
    with pytest.raises(ValueError):verify.verify(args,{})


def test_selected_labels_reject_missing_id_and_test(tmp_path,models,monkeypatch):
    a,fresh,_=fixture(tmp_path,models,monkeypatch,'destination');s=fresh()
    got=prod.load_targets(a.labels,'train',s);assert got.traj_ids.tolist()==[7,9] and got.road_ids.tolist()==[1,0]
    s['ids']['train']=np.array([7,10])
    with pytest.raises(ValueError,match='Missing'):prod.load_targets(a.labels,'train',s)
    with pytest.raises(ValueError,match='TEST'):prod.load_targets(a.labels,'test',s)


def test_1024_plus_tail_and_no_overwrite(tmp_path,tokenizer):
    n=1025;s=dict(ids={'train':np.arange(n)},counts={'train':n})
    rows=[dict(traj_id=i,prompt='Observed prefix',answer='<road_2>',match_status='unmatched_disconnected') for i in range(n)]
    kwargs=dict(source=s,split='train',task='destination',tokenizer=tokenizer,capacity=2000,folder=tmp_path/'train',progress=lambda s:None)
    result=prod.write_split(iter([rows[:1024],rows[1024:]]),**kwargs)
    assert [x['rows'] for x in result['shards']]==[1024,1] and result['status_counts']=={'unmatched_disconnected':n}
    with pytest.raises(FileExistsError):prod.write_split(iter([]),**kwargs)


@pytest.mark.parametrize('defect',['short','wrong_id','overflow','test'])
def test_invalid_population_or_capacity_is_not_silently_truncated(tmp_path,tokenizer,defect):
    rows=[dict(traj_id=i,prompt='Observed prefix',answer='<road_2>',match_status='matched') for i in [1,2]]
    if defect=='short':rows.pop()
    if defect=='wrong_id':rows[1]['traj_id']=3
    s=dict(ids={'train':np.array([1,2])},counts={'train':2})
    with pytest.raises(ValueError):prod.write_split(iter([rows]),source=s,split='test' if defect=='test' else 'train',task='destination',
        tokenizer=tokenizer,capacity=1 if defect=='overflow' else 2000,folder=tmp_path/'train',progress=lambda s:None)


def test_source_inventory_and_producer_git_are_checked(monkeypatch):
    assert all((ROOT/n).is_file() for n in prod.SOURCES)
    r=dict(git_revision='a'*40,source_code_sha256={n:sha256(ROOT/n) for n in prod.SOURCES})
    monkeypatch.setattr(prod.subprocess,'check_output',lambda args,**kw:(ROOT/args[-1].split(':',1)[1]).read_bytes())
    prod.verify_code(r,Evidence())
    monkeypatch.setattr(prod.subprocess,'check_output',lambda *args,**kw:b'wrong Git bytes')
    with pytest.raises(ValueError,match='producer Git'):prod.verify_code(r,Evidence())
