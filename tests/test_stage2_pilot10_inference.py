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
from htp_reproduction.stage2_pilot10_inference_source import common_generation_cap,POLICY
from htp_reproduction.stage2_pilot10_inference_run import infer_population
from htp_reproduction.stage2_pilot10_prediction_source import Pilot10PredictionSource,audit_batch_journal,validate_raw_row
from htp_reproduction.stage2_pilot10_destination_evaluate import execute as evaluate_destination
import htp_reproduction.stage2_pilot10_inference_source as controls
import htp_reproduction.stage2_pilot10_prediction_source as reader
import htp_reproduction.stage2_pilot10_destination_evaluate as scorer
from test_stage2_inference_core import TinyTokenizer,tiny_model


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
        city='porto',variant='E3-c',task=task,base_model=str(base),model_provenance={'fixture':True})
    dump_json(sft/'run.json',sft_record);e.check(sft/'run.json');verification=artifacts/'terminal.json';dump_json(verification,{'fixture':True});e.check(verification)
    rules=artifacts/'population.json';protocol=artifacts/'task_terminal.json'
    for p in [rules,protocol]:dump_json(p,{'fixture':True});e.check(p)
    code=tmp_path/'fixture.py';code.write_text('# synthetic upstream authentication\n');e.check(code)
    baseline=e.hashes.copy();cap=8 if task=='given_route' else 1;derivation={'synthetic_train_cap':8} if task=='given_route' else None
    r=dict(experiment_id=out.name,kind='stage2_pilot10_task_inference',status='running',git_revision='fixture',seed=42,
        city='porto',variant='E3-c',task=task,split='validation',model_provenance={'fixture':True},
        requested_unique_samples=n,batch_size=16,test_dispatch_allowed=False,full_dispatch_allowed=False,actual_budget_matched=False,formal_hypothesis_result=False,
        population_policy=POLICY,data_fraction=.1,sft_run=str(sft),verification=str(verification),
        source_sft_run_sha256=sha256(sft/'run.json'),
        source_sft_git_revision='fixture',source_corpus=str(corpus_path),source_task_run_sha256=sha256(corpus_path/'run.json'),
        terminal_verification_sha256=sha256(verification),max_new_tokens=cap,cap_derivation=derivation,context_capacity=64,
        source_code_sha256={'fixture.py':sha256(code)},source_sha256=baseline.copy())
    inputs=dict(city='porto',variant='E3-c',task=task,tokenizer_run=str(artifacts/'rq'),population_manifest=str(rules),
        encoded=str(artifacts/'encoded'),corpus=str(corpus_path),verification=str(protocol),
        matching=str(artifacts/'matching') if task=='destination' else None,labels=str(artifacts/'labels') if task=='destination' else None)
    populations={'chengdu':str(artifacts/'chengdu_population'),'porto':str(rules)}
    r.update(expected_inputs=inputs,cap_populations=populations)
    infer_population(model,population,tokenizer,capacity=cap,context_capacity=64,road_ids=list(range(32,38)),device='cpu',output=out,record=r)
    r['status']='completed';dump_json(out/'run.json',r)
    def source_stub(path,**kwargs):
        assert Path(path)==sft and kwargs['city']=='porto' and kwargs['task']==task and kwargs==inputs
        evidence=Evidence()
        for k,v in baseline.items():evidence.check(k,v)
        newcorpus=SimpleNamespace(path=corpus_path,record=corpus_record,evidence=evidence,source=original_source)
        return SimpleNamespace(path=sft,record=sft_record,corpus=newcorpus,source=original_source,tokenizer=tokenizer,evidence=evidence,expected_inputs=inputs)
    monkeypatch.setattr(reader,'ROOT',tmp_path);monkeypatch.setattr(reader,'PILOT_COUNTS',{'porto':{'validation':n}})
    monkeypatch.setattr(reader,'INFERENCE_SOURCES',['fixture.py']);monkeypatch.setattr(reader,'Pilot10SftSource',source_stub)
    monkeypatch.setattr(reader,'require_terminal_verification',lambda source,path:source.evidence.check(path))
    monkeypatch.setattr(reader,'common_generation_cap',lambda evidence,manifests,source:(8,{'synthetic_train_cap':8}))
    monkeypatch.setattr(reader,'verify_code',lambda record,e,sources:[e.check(tmp_path/k,h) for k,h in record['source_code_sha256'].items()])
    kwargs=dict(sft_run=sft,sft_verification=verification,inputs=inputs,cap_populations=populations)
    return out,r,kwargs,model,population,tokenizer


@pytest.mark.parametrize('task,n',[('given_route',17),('destination',1025)])
def test_real_tiny_predictions_keep_batch_and_shard_tails_and_full_reader(tmp_path,monkeypatch,task,n):
    out,r,kwargs,model,population,tokenizer=prediction_fixture(tmp_path,monkeypatch,task,n)
    source=Pilot10PredictionSource(out,**kwargs);chunks=list(source.chunks());rows=[x for c in chunks for x in c]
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
        monkeypatch.setattr(scorer,'selected_evaluation_labels',lambda path,source:(target,reps,12))
        report={};args=SimpleNamespace(inference_run=out,city='porto',variant='E3-c',task=task,
            sft_run=kwargs['sft_run'],verification=kwargs['sft_verification'],labels=labels)
        monkeypatch.setattr(scorer,'expected_inputs',lambda a:kwargs['inputs'])
        monkeypatch.setattr(scorer,'cap_manifests',lambda a:kwargs['cap_populations'])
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
        with pytest.raises(ValueError):list(Pilot10PredictionSource(out,**kwargs).chunks())
    rewrite_prediction(out,r,original)
    p=out/'batches.jsonl';events=[json.loads(x) for x in p.read_text().splitlines()];events[-1]['padded_input_slots']+=1
    p.write_text(''.join(json.dumps(x)+'\n' for x in events));r['output_sha256']['batches.jsonl']=sha256(p);dump_json(out/'run.json',r)
    with pytest.raises(ValueError,match='journal'):list(Pilot10PredictionSource(out,**kwargs).chunks())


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

@pytest.mark.parametrize('fault',['split','kind','fraction','population','full','count','variant','sft','terminal','inputs','cap','sampling','outputs'])
def test_pilot_reader_rejects_wrong_population_source_and_config(tmp_path,monkeypatch,fault):
    out,r,kwargs,_,_,_=prediction_fixture(tmp_path,monkeypatch,'given_route',17)
    if fault=='split':r['split']='test'
    elif fault=='kind':r['kind']='stage2_full_task_inference'
    elif fault=='fraction':r['data_fraction']=1.
    elif fault=='population':r['population_policy']='other'
    elif fault=='full':r['full_dispatch_allowed']=True
    elif fault=='count':r['completed_samples']+=1
    elif fault=='variant':r['variant']='E3-a'
    elif fault=='sft':r['sft_run']=str(out)
    elif fault=='terminal':r['verification']=str(out)
    elif fault=='inputs':r['expected_inputs']={}
    elif fault=='cap':r['max_new_tokens']+=1
    elif fault=='sampling':r['generation_config']['temperature']=.9
    else:r['output_sha256']['extra']='0'*64
    dump_json(out/'run.json',r)
    with pytest.raises(ValueError):Pilot10PredictionSource(out,**kwargs)


def test_selected_train_cap_uses_actual_tokenizer_and_exact_own_train_targets(tmp_path,monkeypatch):
    from test_stage2_pilot10_encoding import native
    from htp_reproduction.stage2_text import build_shared_tokenizer
    tokenizer,_=build_shared_tokenizer('/workspace/guozuyu/htp_models/Qwen3-1.7B',3)
    data=[native(n=n,trip=trip) for n,trip in [(9,7),(23,10),(39,11)]]
    class Dataset:
        source={'cfg':{'num_roads':3},'evidence':Evidence()}
        records=[x['record'] for x in data]
        def __len__(self):return len(data)
        def __getitem__(self,i):return data[i]
    dataset=Dataset();ids,lengths=controls.selected_train_lengths(dataset,tokenizer)
    assert ids.tolist()==[7,10,11] and all(len(v)==3 for v in lengths.values())
    root=tmp_path/'cap';root.mkdir();base=root/'base';base.mkdir();manifests={};cache_files=[]
    for name in ['config.json','tokenizer.json','tokenizer_config.json','generation_config.json']:(base/name).write_text('{}')
    for city in ['chengdu','porto']:
        manifest=root/city;manifest.mkdir();manifests[city]=str(manifest)
        cache=root/f'artifacts/stage2_native/{city}_20261114_attempt1';cache.mkdir(parents=True)
        (cache/'data').write_text('synthetic cache pin');dump_json(cache/'run.json',dict(output_sha256={'data':sha256(cache/'data')}));cache_files.append(cache/'data')
    calls=[]
    def factory(city,path,split):
        assert split=='train' and path==manifests[city];calls.append((city,split));return dataset
    monkeypatch.setattr(controls,'PilotNativeDataset',factory);monkeypatch.setattr(controls,'ROOT',root)
    monkeypatch.setattr(controls,'PILOT_COUNTS',{c:{'train':3,'validation':1} for c in manifests})
    monkeypatch.setattr(controls,'BASE_MODEL',base)
    monkeypatch.setattr(controls,'build_shared_tokenizer',lambda base,roads:(tokenizer,{'all_symbols_atomic':True}))
    source=SimpleNamespace(record={'city':'porto','variant':'E3-c'},expected_inputs={'population_manifest':manifests['porto']},
        dataset=SimpleNamespace(canonical_ids=ids,target_tokens=lengths['E3-c']))
    e=Evidence();cap,proof=common_generation_cap(e,manifests,source)
    assert cap==256 and len(proof['sources'])==6 and calls==[('chengdu','train'),('porto','train')]
    assert all(str(p) in e.hashes for p in cache_files) and proof['own_actual_sft_target_lengths_verified']
    source.dataset.target_tokens=lengths['E3-c']+1
    with pytest.raises(ValueError,match='targets differ'):common_generation_cap(Evidence(),manifests,source)
    with pytest.raises(ValueError,match='Both explicit'):common_generation_cap(Evidence(),{'porto':manifests['porto']},source)
    source.expected_inputs['population_manifest']=str(root/'other')
    with pytest.raises(ValueError,match='Cap population'):common_generation_cap(Evidence(),manifests,source)


def test_selected_destination_support_ignores_full_train_support_and_test(tmp_path,monkeypatch):
    path=tmp_path/'labels';path.mkdir();e=Evidence()
    ids=np.array([10,20,30,40]);roads=np.array([0,1,2,3]);reps=np.column_stack((np.arange(6)*.001,np.zeros(6)))
    np.savez(path/'validation_labels.npz',traj_ids=ids,road_ids=roads,lonlat=reps[roads]);np.save(path/'road_midpoints_lonlat.npy',reps)
    record=dict(output_sha256={p.name:sha256(p) for p in path.iterdir()},splits={'validation':{'unseen_train_road_labels':0}})
    dump_json(path/'run.json',record);calls=[]
    def labels(p,split,source):
        calls.append(split)
        if split=='train':return SimpleNamespace(traj_ids=np.array([1,2]),road_ids=np.array([0,1]))
        assert split=='validation';return SimpleNamespace(traj_ids=np.array([10,30]),road_ids=np.array([0,2]))
    monkeypatch.setattr(scorer,'load_targets',labels)
    source=dict(evidence=e,parent_counts={'validation':4},ids={'validation':np.array([10,30])},cfg={'num_roads':6})
    targets,actual,unseen=scorer.selected_evaluation_labels(path,source)
    assert unseen==1 and targets.traj_ids.tolist()==[10,30] and np.array_equal(actual,reps)
    assert calls==['train','validation'] and not (path/'test_labels.npz').exists()


def test_missing_cpu_terminal_prevents_any_inference_cuda_path(tmp_path,monkeypatch):
    import htp_reproduction.stage2_pilot10_inference_run as runner
    called=[];monkeypatch.setattr(runner,'idle',lambda gpu:called.append('idle') or {})
    def missing(a):raise ValueError('own CPU terminal missing')
    monkeypatch.setattr(runner,'authenticate',missing)
    monkeypatch.setattr(runner.torch.cuda,'set_device',lambda device:pytest.fail('CUDA must remain untouched'))
    with pytest.raises(ValueError,match='terminal'):runner.execute(SimpleNamespace(split='validation',gpu=0),{})
    assert called==['idle']
