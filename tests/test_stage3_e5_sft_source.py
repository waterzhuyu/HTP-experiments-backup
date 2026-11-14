from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from htp_reproduction.common import dump_json,sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_sft_core import CONFIG,adapter_state,attach_adapters,make_optimizer
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
from htp_reproduction.stage2_text import TaskCollator,shared_special_tokens
from htp_reproduction.stage3_e5_sft_run import CONTRACT_KEYS,fit_full,index_digest,update_budget
from htp_reproduction.stage3_e5_sft_source import (E5SftSource,terminal_record,verify_e5_step_stream,
    pin_owned_files,validate_adapter_config,validate_optimizer_layout)
import htp_reproduction.stage3_e5_sft_source as source_module
from htp_reproduction.verify_stage3_e5_sft import verify
from test_stage2_sft_source import stream_fixture


def stream():
    targets,steps,epochs=stream_fixture();ids=3*np.arange(len(targets))+20;offset=0
    for epoch in range(2):
        order=[]
        for indices in full_epoch_update_indices(len(ids),epoch=epoch):
            steps[offset]['traj_ids_sha256']=index_digest(ids[indices]);offset+=1;order.extend(indices)
        epochs[epoch]['traj_id_order_sha256']=index_digest(ids[order])
    return ids,targets,steps,epochs


def test_actual_trip_order_and_shared_denominators_are_both_verified():
    ids,targets,steps,epochs=stream();a=verify_e5_step_stream(iter(steps),ids,targets,epochs)
    assert a['verified_updates']==6 and a['full_sample_visits']==262
    assert a['all_step_and_epoch_traj_id_orders_verified']
    assert a['canonical_traj_ids_sha256']==index_digest(ids)


@pytest.mark.parametrize('fault',['reversed_ids','duplicate_id','step_trip','epoch_trip','lost_tail','extra_step',
    'wrong_denominator','wrong_lr','wrong_index','wrong_epoch_loss'])
def test_corrupt_trip_order_or_accounting_cannot_pass(fault):
    ids,targets,steps,epochs=stream()
    if fault=='reversed_ids':ids=ids[::-1]
    elif fault=='duplicate_id':ids[2]=ids[1]
    elif fault=='step_trip':steps[1]['traj_ids_sha256']=steps[0]['traj_ids_sha256']
    elif fault=='epoch_trip':epochs[1]['traj_id_order_sha256']=epochs[0]['traj_id_order_sha256']
    elif fault=='lost_tail':steps.pop()
    elif fault=='extra_step':steps.append(steps[-1])
    elif fault=='wrong_denominator':steps[1]['supervised_tokens']+=1
    elif fault=='wrong_lr':steps[2]['learning_rate']=.1
    elif fault=='wrong_index':steps[0]['index_sha256']='changed'
    else:epochs[0]['mean_target_token_loss']+=1
    with pytest.raises(ValueError):verify_e5_step_stream(steps,ids,targets,epochs)


def valid_record():
    return dict(kind='stage3_e5_full_sft',status='completed',mode='full',seed=42,variant='E5',city='porto',task='given_route',
        full_training_completed=True,engineering_only=False,completed_epochs=2,full_train_rows=513770,
        optimizer_steps=16056,config=deepcopy(CONFIG),budget=update_budget(513770),git_revision='fixture',engineering_gate={'passed':True})


@pytest.mark.parametrize('key,value',[('kind','stage2_full_task_sft'),('variant','E3-c'),('mode','engineering'),
    ('status','running'),('city','chengdu'),('seed',1),('full_training_completed',False),('engineering_only',True),
    ('completed_epochs',1),('full_train_rows',100),('optimizer_steps',16055),('config',{}),('engineering_gate',{})])
def test_partial_other_task_or_engineering_is_not_complete_e5(key,value):
    r=valid_record();terminal_record(r,city='porto',task='given_route',train_rows=513770);r[key]=value
    with pytest.raises(ValueError):terminal_record(r,city='porto',task='given_route',train_rows=513770)


def test_owned_output_hashes_do_not_allow_symlink_or_extra_file(tmp_path):
    root=tmp_path/'owned';root.mkdir();p=root/'a';p.write_text('data');e=Evidence()
    pin_owned_files(e,root,{'a':sha256(p)},required=['a'])
    (root/'extra').write_text('untracked')
    with pytest.raises(ValueError):pin_owned_files(e,root,{'a':sha256(p)})
    (root/'extra').unlink();outside=tmp_path/'outside';outside.write_text('elsewhere');p.unlink();p.symlink_to(outside)
    with pytest.raises(ValueError,match='outside'):pin_owned_files(e,root,{'a':sha256(p)})


def synthetic_build(base,vocabulary,device):
    """Tiny CPU substitute only; production build_model is not changed."""
    torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=vocabulary['vocabulary_size'],hidden_size=16,intermediate_size=24,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,tie_word_embeddings=True,
        max_position_embeddings=128,attention_dropout=0.)
    cfg._attn_implementation='sdpa'
    model=attach_adapters(Qwen3ForCausalLM(cfg),vocabulary['added_ids'],checkpointing=True).to(device)
    details=dict(original_model_vocabulary=vocabulary['base_size'],actual_vocabulary=cfg.vocab_size,
        trainable_parameters={n:dict(shape=list(p.shape),dtype=str(p.dtype),numel=p.numel())
            for n,p in model.named_parameters() if p.requires_grad})
    return model,details


def completed_fixture(tmp_path,monkeypatch):
    """Real tiny training/export; full E5 RQ/task authentication is a named fixture."""
    root=tmp_path;artifacts=root/'artifacts';artifacts.mkdir();path=artifacts/'full_sft';path.mkdir()
    corpus_path=artifacts/'corpus';corpus_path.mkdir();dump_json(corpus_path/'run.json',{'synthetic':True})
    verification=artifacts/'task_terminal.json';dump_json(verification,{'synthetic':True})
    protocol=artifacts/'paired.json';dump_json(protocol,{'synthetic':True});rules=artifacts/'rules.json';dump_json(rules,{'synthetic':True})
    cost=artifacts/'cost.json';dump_json(cost,{'synthetic':True});base=artifacts/'base';base.mkdir();dump_json(base/'config.json',{'synthetic':True})
    source=root/'source.py';source.write_text('# synthetic source, not a production run\n')
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'<unk>':0,'x':1,'<pad>':2,'<eos>':3,
        'a':4,'b':5,'c':6,'d':7},unk_token='<unk>')),unk_token='<unk>',pad_token='<pad>',eos_token='<eos>')
    names=shared_special_tokens(1);tokenizer.add_special_tokens({'additional_special_tokens':names})
    vocabulary=dict(base_size=8,vocabulary_size=len(tokenizer),added_tokens=names,added_ids=tokenizer.convert_tokens_to_ids(names))
    tokenizer.save_pretrained(corpus_path/'tokenizer');dump_json(corpus_path/'shared_vocabulary.json',vocabulary)
    class Dataset:
        canonical_ids=np.arange(65,dtype=np.int64)*3
        target_tokens=np.array([2+i%2 for i in range(65)])
        def __len__(self):return 65
        def __getitem__(self,i):
            target=[32+i%7]*(int(self.target_tokens[i])-1)+[3];ids=[1,6,7]+target
            return dict(input_ids=ids,attention_mask=[1]*len(ids),labels=[-100]*3+target)
    dataset=Dataset();eng=artifacts/'engineering';(eng/'adapter').mkdir(parents=True);(eng/'adapter/fixture').write_text('synthetic')
    dump_json(eng/'run.json',dict(adapter=str(eng/'adapter'),adapter_sha256={'fixture':sha256(eng/'adapter/fixture')}))
    evidence=Evidence()
    for p in [corpus_path/'run.json',verification,protocol,rules,cost,base/'config.json',source,eng/'run.json',eng/'adapter/fixture']:
        evidence.check(p)
    derived=dict(city='porto',task='given_route',variant='E5',seed=42,rule_name='road_only',rule=None,
        model_provenance={'kind':'synthetic_complete_e5_tokenizer'},data_order={'canonical_ids':index_digest(dataset.canonical_ids)},
        config=deepcopy(CONFIG),budget=update_budget(len(dataset)),source_task_run_sha256=sha256(corpus_path/'run.json'),
        terminal_verification_sha256=sha256(verification),cost_crosscheck={'verification':str(cost),'synthetic':True},
        base_model=str(base),base_model_files_sha256={'config.json':sha256(base/'config.json')},
        source_code_sha256={'source.py':sha256(source)},source_sha256=evidence.hashes.copy(),
        full_train_rows=len(dataset),task_counts=dict(train=65,validation=3,test=5),
        vocabulary={k:v for k,v in vocabulary.items() if k not in ['added_tokens','added_ids']},
        engineering_gate=dict(path=str(eng),run_sha256=sha256(eng/'run.json'),passed=True,
            initialization='Synthetic authentication fixture only'))
    source_info=dict(cfg={'num_roads':1},counts=derived['task_counts'])
    corpus=SimpleNamespace(path=corpus_path,evidence=evidence,source=source_info)
    def fake_authenticate(args,record):
        assert args.mode=='full' and args.rule=='road_only' and args.city=='porto' and args.tokenizer==artifacts/'rq'
        corpus.evidence=Evidence()
        for k,v in derived['source_sha256'].items():corpus.evidence.check(k,v)
        record.update(deepcopy(derived))
        return corpus,dataset,tokenizer,vocabulary,base,{k:derived[k] for k in CONTRACT_KEYS}
    monkeypatch.setattr(source_module,'ROOT',root);monkeypatch.setattr(source_module,'TRAIN_SOURCES',['source.py'])
    monkeypatch.setattr(source_module,'CITY_COUNTS',{'porto':derived['task_counts']})
    monkeypatch.setattr(source_module,'authenticate',fake_authenticate);monkeypatch.setattr(source_module,'build_model',synthetic_build)
    model,details=synthetic_build(base,vocabulary,'cpu');optimizer,scheduler=make_optimizer(model,4)
    r=dict(**deepcopy(derived),experiment_id='synthetic_e5_sft',kind='stage3_e5_full_sft',mode='full',git_revision='fixture',
        tokenizer_run=str(artifacts/'rq'),paired_protocol=str(protocol),rules_config=str(rules),corpus=str(corpus_path),
        verification=str(verification),model=details)
    fit_full(model,optimizer,scheduler,dataset,TaskCollator(2),'cpu',path,{k:r[k] for k in CONTRACT_KEYS},r)
    # Synthetic CUDA byte-field fixture, explicitly not a GPU RNG/resume proof.
    checkpoint=path/'checkpoints/epoch_002';state=torch.load(checkpoint/'state.pt',weights_only=False)
    state['cuda_rng']=[torch.ones(16,dtype=torch.uint8)];torch.save(state,checkpoint/'state.pt')
    meta=json.loads((checkpoint/'checkpoint.json').read_text());meta['state_sha256']=sha256(checkpoint/'state.pt');dump_json(checkpoint/'checkpoint.json',meta)
    r['epochs'][1]['checkpoint_sha256']=meta['state_sha256'];adapter=path/'adapter'
    model.save_pretrained(adapter,safe_serialization=True,save_embedding_layers=False);tokenizer.save_pretrained(adapter)
    dump_json(adapter/'shared_vocabulary.json',vocabulary);r.update(status='completed',adapter=str(adapter),
        adapter_sha256={str(p.relative_to(adapter)):sha256(p) for p in adapter.rglob('*') if p.is_file()})
    dump_json(path/'run.json',r)
    kwargs=dict(city='porto',task='given_route',tokenizer_run=artifacts/'rq',rule_name='road_only',rules_config=rules,paired_protocol=protocol)
    return path,kwargs,r,model,state,vocabulary


def test_real_tiny_complete_artifact_source_and_cpu_terminal_probe(tmp_path,monkeypatch):
    path,kwargs,r,model,state,vocab=completed_fixture(tmp_path,monkeypatch)
    src=E5SftSource(path,**kwargs);assert src.audit['verified_updates']==4 and src.audit['full_unique_sample_visits']==130
    assert src.audit['checkpoints_verified']==2 and not src.audit['optimizer_layout_verified']
    actual=src.load_cpu_model();assert src.audit['optimizer_layout_verified']
    for k,v in adapter_state(actual).items():torch.testing.assert_close(v,adapter_state(model)[k],rtol=0,atol=0)
    args=SimpleNamespace(sft_run=path,city='porto',task='given_route',tokenizer=kwargs['tokenizer_run'],
        rule='road_only',rules_config=kwargs['rules_config'],paired_protocol=kwargs['paired_protocol'])
    report={};verify(args,report)
    assert report['synthetic_probe']['finite_logits'] and report['training_audit']['optimizer_layout_verified']
    assert report['training_audit']['full_sample_visits']==130 and report['gpu_hours']==0
    assert report['synthetic_probe']['no_real_trip_or_target_input'] and not report['formal_hypothesis_result']
    for key,value in [('rule_name','rule_gap30s'),('tokenizer_run',tmp_path/'other'),('paired_protocol',tmp_path/'other')]:
        bad=dict(kwargs);bad[key]=value
        with pytest.raises(ValueError):E5SftSource(path,**bad)
    # Changing final export and its SHA cannot make it equal the real last checkpoint.
    values=adapter_state(model);values[next(iter(values))]+=1
    save_file(values,path/'adapter/adapter_model.safetensors');r['adapter_sha256']['adapter_model.safetensors']=sha256(path/'adapter/adapter_model.safetensors')
    dump_json(path/'run.json',r)
    with pytest.raises(ValueError,match='exported'):E5SftSource(path,**kwargs)


def test_final_optimizer_shapes_options_scheduler_and_adapter_config_checked(tmp_path,monkeypatch):
    path,kwargs,r,model,state,vocab=completed_fixture(tmp_path,monkeypatch)
    fresh,_=synthetic_build('',vocab,'cpu');validate_optimizer_layout(state,fresh,total_steps=4)
    validate_adapter_config(fresh,path/'adapter')
    for fault in ['moment_shape','group_options','scheduler','extra_state','step']:
        wrong=deepcopy(state);i=next(iter(wrong['optimizer']['state']))
        if fault=='moment_shape':wrong['optimizer']['state'][i]['exp_avg']=wrong['optimizer']['state'][i]['exp_avg'].flatten()
        elif fault=='group_options':wrong['optimizer']['param_groups'][0]['weight_decay']=.5
        elif fault=='scheduler':wrong['scheduler']['_step_count']-=1
        elif fault=='extra_state':wrong['optimizer']['state'][i]['extra']=1
        else:wrong['optimizer']['state'][i]['step']=torch.tensor(3.)
        with pytest.raises(ValueError):validate_optimizer_layout(wrong,fresh,total_steps=4)
    config=path/'adapter/adapter_config.json';cfg=json.loads(config.read_text());cfg['lora_alpha']=99;dump_json(config,cfg)
    with pytest.raises(ValueError,match='configuration'):validate_adapter_config(fresh,path/'adapter')


@pytest.mark.parametrize('tokenizer_change',['backend','chat_template'])
def test_tokenizer_semantics_and_checkpoint_contract_are_checked_after_rehash(tmp_path,monkeypatch,tokenizer_change):
    path,kwargs,r,model,state,vocab=completed_fixture(tmp_path,monkeypatch)
    cp=path/'checkpoints/epoch_001/checkpoint.json';original=cp.read_bytes();meta=json.loads(original)
    meta['contract']['rule_name']='rule_gap30s';dump_json(cp,meta)
    with pytest.raises(ValueError,match='contract'):E5SftSource(path,**kwargs)
    cp.write_bytes(original)
    name='tokenizer.json' if tokenizer_change=='backend' else 'tokenizer_config.json';p=path/'adapter'/name
    cfg=json.loads(p.read_text())
    if tokenizer_change=='backend':cfg['normalizer']={'type':'Lowercase'}
    else:cfg['chat_template']='changed template'
    dump_json(p,cfg);r['adapter_sha256'][name]=sha256(p);dump_json(path/'run.json',r)
    with pytest.raises(ValueError,match='tokenizer/vocabulary'):E5SftSource(path,**kwargs)
