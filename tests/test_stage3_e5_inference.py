from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from htp_reproduction.common import dump_json,sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_destination import DestinationTargets
from htp_reproduction.stage2_inference_core import InferencePopulation,GENERATION_SCHEMA,DESTINATION_SCHEMA
from htp_reproduction.stage3_e5_inference_source import validate_gate,common_generation_cap
from htp_reproduction.stage3_e5_inference_run import infer_population
from htp_reproduction.stage3_e5_prediction_source import E5PredictionSource,audit_batch_journal,validate_raw_row
from htp_reproduction.stage3_e5_destination_evaluate import execute as evaluate_destination
import htp_reproduction.stage3_e5_inference_source as controls
import htp_reproduction.stage3_e5_prediction_source as reader
import htp_reproduction.stage3_e5_destination_evaluate as scorer
from test_stage2_inference_core import TinyTokenizer,tiny_model


def gate_fixture(tmp_path):
    r=dict(experiment_id='full_e5_sft',git_revision='synthetic',city='porto',variant='E5',task='given_route',rule_name='road_only',rule=None,
        model_provenance={'model':'own'},tokenizer_run=str(tmp_path/'rq'),paired_protocol=str(tmp_path/'pair'),rules_config=str(tmp_path/'rules'),
        optimizer_steps=16056,full_train_rows=513770,vocabulary={'vocabulary_size':191664})
    v=dict(kind='stage3_e5_sft_terminal_verification',status='passed',seed=42,sft_run=str(tmp_path),source_experiment_id=r['experiment_id'],
        source_git_revision=r['git_revision'],source_run_sha256='run-sha',expected_tokenizer=r['tokenizer_run'],
        expected_paired_protocol=r['paired_protocol'],expected_rule='road_only',rules_config=r['rules_config'],
        **{k:r[k] for k in ['city','variant','task','rule_name','rule','model_provenance']},
        training_audit=dict(final_adapter_equals_epoch2=True,optimizer_layout_verified=True,
            all_step_and_epoch_traj_id_orders_verified=True,verified_updates=16056,full_unique_sample_visits=1027540),
        synthetic_probe=dict(finite_logits=True,no_real_trip_or_target_input=True,tokens=10,cache_sequence_length=10,vocabulary_size=191664))
    return r,v


@pytest.mark.parametrize('fault',['none','kind','status','model','rule','protocol','source','steps','layout','order','probe','cache','vocab'])
def test_only_exact_e5_full_terminal_releases_inference(tmp_path,fault):
    r,v=gate_fixture(tmp_path)
    if fault=='none':validate_gate(v,r,tmp_path,'run-sha');return
    if fault=='kind':v['kind']='stage2_sft_terminal_verification'
    elif fault=='status':v['status']='running'
    elif fault=='model':v['model_provenance']={'model':'other'}
    elif fault=='rule':v['expected_rule']='rule_gap30s'
    elif fault=='protocol':v['expected_paired_protocol']='other'
    elif fault=='source':v['source_run_sha256']='other'
    elif fault=='steps':v['training_audit']['verified_updates']=2
    elif fault=='layout':v['training_audit']['optimizer_layout_verified']=False
    elif fault=='order':v['training_audit']['all_step_and_epoch_traj_id_orders_verified']=False
    elif fault=='probe':v['synthetic_probe']['finite_logits']=False
    elif fault=='cache':v['synthetic_probe']['cache_sequence_length']=9
    else:v['synthetic_probe']['vocabulary_size']=10
    with pytest.raises(ValueError):validate_gate(v,r,tmp_path,'run-sha')


def test_train_only_cap_retains_1024_and_grows_only_from_complete_train(tmp_path,monkeypatch):
    # This unit isolates capacity derivation; actual cost revalidation is separately tested.
    monkeypatch.setattr(controls,'ROOT',tmp_path);monkeypatch.setattr(controls,'CITY_COUNTS',{c:{'train':3} for c in ['chengdu','porto']})
    monkeypatch.setattr(controls,'stage2_cap',lambda e:(1024,{'synthetic_e3_train':True}))
    config=tmp_path/'rules.json';dump_json(config,{'rules':'synthetic'})
    code=tmp_path/'src/htp_reproduction/verify_stage3_e5_cost.py';code.parent.mkdir(parents=True);code.write_text('# fixture\n')
    roots=[]
    for city,values in [('chengdu',[816,866,866,856,831]),('porto',[751,828,828,828,761])]:
        root=tmp_path/'artifacts/stage3_preparation'/f'stage3_{city}_e5_full_train_rule_cost_seed42_attempt1';root.mkdir(parents=True)
        (root/'counts.fixture').write_text('already audited fixture');rules=['road_only','rule_gap0s','rule_gap15s','rule_gap30s','rule_gap60s']
        r=dict(rule_config={'rules':'synthetic'},summary={k:{'target_tokens':{'max':v}} for k,v in zip(rules,values)})
        for key in ['source_sha256','cache_sha256','tokenizer_sha256','source_code_sha256']:r[key]={str(config):sha256(config)}
        r['output_sha256']={'counts.fixture':sha256(root/'counts.fixture')};dump_json(root/'run.json',r)
        check=tmp_path/'artifacts/checks'/f'stage3_{city}_e5_full_train_rule_cost_seed42_attempt1_terminal_verification_attempt1.json';check.parent.mkdir(exist_ok=True)
        v=dict(kind='stage3_e5_cost_terminal_verification',status='passed',city=city,source_run=str(root),producer_run_sha256=sha256(root/'run.json'),
            complete_unique_train_ids=3,code_sha256=sha256(code));dump_json(check,v);roots.append((root,check))
    calls=[]
    def recheck(path):calls.append(path);return {'producer_run_sha256':sha256(path/'run.json'),'complete_unique_train_ids':3}
    monkeypatch.setattr(controls,'verify_cost',recheck)
    cap,d=common_generation_cap(Evidence(),config)
    assert cap==1024 and len(d['e5_sources'])==10 and d['no_validation_or_test_lengths_used']
    assert len(calls)==2 and max(x['max_target_tokens'] for x in d['e5_sources'])==866
    root,check=roots[0];r=json.loads((root/'run.json').read_text());r['summary']['rule_gap0s']['target_tokens']['max']=2049;dump_json(root/'run.json',r)
    with pytest.raises(ValueError):common_generation_cap(Evidence(),config)
    v=json.loads(check.read_text());v['producer_run_sha256']=sha256(root/'run.json');dump_json(check,v)
    assert common_generation_cap(Evidence(),config)[0]==2304
    (root/'counts.fixture').write_text('changed')
    with pytest.raises(ValueError,match='fingerprint'):common_generation_cap(Evidence(),config)


class Codec(TinyTokenizer):
    def decode(self,ids,**kwargs):return ''.join(f'<token_{i}>' for i in ids)


def prediction_fixture(tmp_path,monkeypatch,task,n):
    """Real tiny-Qwen loop/Arrow; complete SFT authentication explicitly substituted."""
    artifacts=tmp_path/'artifacts';artifacts.mkdir();out=artifacts/'inference';out.mkdir();base=artifacts/'base';base.mkdir()
    corpus_path=artifacts/'corpus';corpus_path.mkdir();e=Evidence();rows=[]
    for i in range(n-1,-1,-1):
        prefix=[1,7,32] if i%2==0 else [1,33];target=[4,5,2] if i%3 else [8,2]
        rows.append(dict(traj_id=10+3*i,input_ids=prefix+target,prefix_tokens=len(prefix),target_tokens=len(target),
            match_status='full_native' if task=='given_route' else ('unmatched_disconnected' if i%7==0 else 'matched'),
            prompt="Here is a summary of the user's travel information: The road sequence is <road_1><road_2>, mainly passing through test"))
    shards=[]
    for j,start in enumerate(range(0,n,512)):
        p=corpus_path/f'chunk_{j:06d}.parquet';pq.write_table(pa.Table.from_pylist(rows[start:start+512]),p)
        shards.append(dict(path=str(p),rows=min(512,n-start),sha256=e.check(p)))
    corpus_record=dict(task=task,num_roads=6,context_capacity=64,splits={'validation':{'shards':shards}})
    dump_json(corpus_path/'run.json',corpus_record);e.check(corpus_path/'run.json');ids=np.arange(n,dtype=np.int64)*3+10
    original_source=dict(ids={'validation':ids},cfg={'num_roads':6})
    corpus=SimpleNamespace(path=corpus_path,record=corpus_record,evidence=e,source=original_source)
    population=InferencePopulation(corpus,'validation');tokenizer=Codec();model=tiny_model();model.generation_config.save_pretrained(base)
    e.check(base/'generation_config.json');sft=artifacts/'sft';sft.mkdir();sft_record=dict(experiment_id='fixture_sft',git_revision='fixture',
        city='porto',variant='E5',task=task,base_model=str(base),rule_name='road_only',rule=None,model_provenance={'fixture':True})
    dump_json(sft/'run.json',sft_record);e.check(sft/'run.json');verification=artifacts/'terminal.json';dump_json(verification,{'fixture':True});e.check(verification)
    rules=artifacts/'rules.json';protocol=artifacts/'paired.json'
    for p in [rules,protocol]:dump_json(p,{'fixture':True});e.check(p)
    code=tmp_path/'fixture.py';code.write_text('# synthetic upstream authentication\n');e.check(code)
    baseline=e.hashes.copy();cap=8 if task=='given_route' else 1;derivation={'synthetic_train_cap':8} if task=='given_route' else None
    r=dict(experiment_id='synthetic_inference',kind='stage3_e5_full_task_inference',status='running',git_revision='fixture',seed=42,
        city='porto',variant='E5',task=task,split='validation',rule_name='road_only',rule=None,model_provenance={'fixture':True},
        requested_unique_samples=n,batch_size=16,test_dispatch_allowed=False,sft_run=str(sft),verification=str(verification),
        tokenizer_run=str(artifacts/'rq'),paired_protocol=str(protocol),rules_config=str(rules),source_sft_run_sha256=sha256(sft/'run.json'),
        source_sft_git_revision='fixture',source_corpus=str(corpus_path),source_task_run_sha256=sha256(corpus_path/'run.json'),
        terminal_verification_sha256=sha256(verification),max_new_tokens=cap,cap_derivation=derivation,context_capacity=64,
        source_code_sha256={'fixture.py':sha256(code)},source_sha256=baseline.copy())
    infer_population(model,population,tokenizer,capacity=cap,context_capacity=64,road_ids=list(range(32,38)),device='cpu',output=out,record=r)
    r['status']='completed';dump_json(out/'run.json',r)
    def source_stub(path,**kwargs):
        assert Path(path)==sft and kwargs['city']=='porto' and kwargs['task']==task and kwargs['rule_name']=='road_only'
        evidence=Evidence()
        for k,v in baseline.items():evidence.check(k,v)
        newcorpus=SimpleNamespace(path=corpus_path,record=corpus_record,evidence=evidence,source=original_source)
        return SimpleNamespace(path=sft,record=sft_record,corpus=newcorpus,source=original_source,tokenizer=tokenizer,evidence=evidence)
    monkeypatch.setattr(reader,'ROOT',tmp_path);monkeypatch.setattr(reader,'CITY_COUNTS',{'porto':{'validation':n}})
    monkeypatch.setattr(reader,'INFERENCE_SOURCES',['fixture.py']);monkeypatch.setattr(reader,'E5SftSource',source_stub)
    monkeypatch.setattr(reader,'require_gate',lambda source,path:source.evidence.check(path))
    monkeypatch.setattr(reader,'common_generation_cap',lambda evidence,path:(8,{'synthetic_train_cap':8}))
    kwargs=dict(city='porto',task=task,tokenizer_run=artifacts/'rq',rule_name='road_only',rules_config=rules,paired_protocol=protocol)
    return out,r,kwargs,model,population,tokenizer


@pytest.mark.parametrize('task,n',[('given_route',17),('destination',1025)])
def test_real_tiny_predictions_keep_batch_and_shard_tails_and_full_reader(tmp_path,monkeypatch,task,n):
    out,r,kwargs,model,population,tokenizer=prediction_fixture(tmp_path,monkeypatch,task,n)
    source=E5PredictionSource(out,**kwargs);chunks=list(source.chunks());rows=[x for c in chunks for x in c]
    assert [x['traj_id'] for x in rows]==population.ids.tolist() and source.audit['rows']==n
    assert source.audit['batches']==(n+15)//16 and r['completed_samples']==n
    assert [len(c) for c in chunks]==([17] if n==17 else [1024,1])
    if task=='given_route':
        assert r['eos_stopped_samples']+r['generation_cap_samples']==n
        for row in rows:validate_raw_row(row,tokenizer,r)
        # Actual generation is invariant when all hidden answers/future lengths change.
        class Changed:
            task='given_route';ids=population.ids
            def __len__(self):return len(population)
            def batches(self):
                for batch in population.batches():
                    for row in batch:row.update(input_ids=row['input_ids'][:row['prefix_tokens']]+[22,23,24,2],target_tokens=4)
                    yield batch
        second=tmp_path/'second';second.mkdir();other={}
        infer_population(model,Changed(),tokenizer,capacity=8,context_capacity=64,road_ids=list(range(32,38)),device='cpu',output=second,record=other)
        assert [x for s in other['shards'] for x in pq.read_table(s['path']).to_pylist()]==rows
    else:
        assert sum(x['match_status']=='unmatched_disconnected' for x in rows)==147
        assert all(len(x['top_road_ids'])==5 for x in rows)
        # Real source reader is consumed by the independent destination scorer.
        labels=tmp_path/'labels';labels.mkdir();(labels/'fixture').write_text('synthetic labels')
        label_record={k:{str(labels/'fixture'):sha256(labels/'fixture')} for k in ['source_sha256','source_code_sha256']}
        label_record.update(output_sha256={'fixture':sha256(labels/'fixture')},splits={'validation':{'unseen_train_road_labels':12}})
        dump_json(labels/'run.json',label_record);reps=np.column_stack((np.arange(6)*.001,np.zeros(6)));truth=np.arange(n)%6
        target=DestinationTargets('validation',population.ids,truth,reps[truth])
        monkeypatch.setattr(scorer,'load_destination_targets',lambda path,split,corpus_path:(target,reps,label_record))
        report={};args=SimpleNamespace(inference_run=out,city='porto',tokenizer=kwargs['tokenizer_run'],rule='road_only',
            rules_config=kwargs['rules_config'],paired_protocol=kwargs['paired_protocol'],labels=labels)
        evaluate_destination(args,report)
        assert report['metrics']['all_trips']['samples']==1025 and report['metrics']['failed_prefix_diagnostic']['samples']==147
        assert report['train_unseen_target_rows']==12 and report['prediction_audit']['rows']==1025
        assert not report['formal_hypothesis_result']


def rewrite_prediction(out,r,rows):
    p=Path(r['shards'][0]['path']);pq.write_table(pa.Table.from_pylist(rows,schema=GENERATION_SCHEMA),p)
    r['shards'][0]['sha256']=sha256(p);r['output_sha256'][str(p.relative_to(out))]=sha256(p);dump_json(out/'run.json',r)


def test_prediction_reader_rejects_rehashed_route_text_ids_and_batch_costs(tmp_path,monkeypatch):
    out,r,kwargs,_,_,_=prediction_fixture(tmp_path,monkeypatch,'given_route',17)
    original=pq.read_table(r['shards'][0]['path']).to_pylist()
    for field,value in [('traj_id',999),('prefix_tokens',1),('match_status','matched'),('given_route',[4]),('answer_text','changed')]:
        rows=deepcopy(original);rows[0][field]=value;rewrite_prediction(out,r,rows)
        with pytest.raises(ValueError):list(E5PredictionSource(out,**kwargs).chunks())
    rewrite_prediction(out,r,original)
    p=out/'batches.jsonl';events=[json.loads(x) for x in p.read_text().splitlines()];events[-1]['padded_input_slots']+=1
    p.write_text(''.join(json.dumps(x)+'\n' for x in events));r['output_sha256']['batches.jsonl']=sha256(p);dump_json(out/'run.json',r)
    with pytest.raises(ValueError,match='journal'):list(E5PredictionSource(out,**kwargs).chunks())


@pytest.mark.parametrize('fault',['missing_tail','extra_batch','time','summary','total'])
def test_batch_audit_rejects_hidden_drops_or_cost_rewriting(tmp_path,fault):
    metadata=[dict(traj_id=i,prefix_tokens=2,generated_tokens=3,stopped_on_eos=True,hit_generation_cap=False) for i in range(17)]
    from htp_reproduction.stage2_sft_run import index_digest
    events=[dict(batch=j+1,samples=len(rows),completed_samples=min((j+1)*16,17),ids_sha256=index_digest([x['traj_id'] for x in rows]),
        prefix_tokens=2*len(rows),padded_input_slots=2*len(rows),generated_tokens=3*len(rows),inference_seconds=1.)
        for j,rows in enumerate([metadata[:16],metadata[16:]])]
    m=dict(task='given_route',generated_tokens=51,eos_stopped_samples=17,generation_cap_samples=0,inference_seconds=2.,
        mean_inference_seconds_per_trip=2/17,mean_prefix_tokens=2.,mean_generated_tokens=3.)
    if fault=='missing_tail':events.pop()
    elif fault=='extra_batch':events.append(events[-1])
    elif fault=='time':events[0]['inference_seconds']=float('nan')
    elif fault=='summary':m['mean_generated_tokens']=4
    else:m['generated_tokens']=50
    p=tmp_path/'batches.jsonl';p.write_text(''.join(json.dumps(x)+'\n' for x in events))
    with pytest.raises(ValueError):audit_batch_journal(p,m,metadata)
