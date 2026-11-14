"""Authenticate own complete fixed10% SFT before downstream inference."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from peft import LoraConfig
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

from .common import ROOT, sha256
from .h1_sources import CITY_COUNTS
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code, pin
from .stage2_sft_core import CONFIG, build_model, make_optimizer
from .stage2_sft_data import full_epoch_update_indices
from .stage2_sft_source import finite_adapter, load_adapter_exact, training_payload, verify_step_stream
from .stage2_text import shared_special_tokens
from .stage2_pilot10_sft_run import (CONTRACT_KEYS, SOURCES as TRAIN_SOURCES, authenticate,
    index_digest, update_budget)


PILOT_COUNTS={city:{s:v[s]//10 for s in ['train','validation']} for city,v in CITY_COUNTS.items()}
TERMINAL_SOURCES=sorted(set(TRAIN_SOURCES+['src/htp_reproduction/'+n+'.py' for n in [
    'stage2_sft_source','stage2_pilot10_sft_source','verify_stage2_pilot10_sft']]))


def terminal_record(record,*,city,variant,task,train_rows):
    expected=dict(kind='stage2_pilot10_sft',status='completed',mode='full',seed=42,
        variant=variant,city=city,task=task,population_policy=POLICY,data_fraction=.1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        actual_budget_matched=False,all_selected_training_completed=True,engineering_only=False,
        completed_epochs=2,selected_train_rows=train_rows,optimizer_steps=update_budget(train_rows)['total_updates'])
    if (city not in PILOT_COUNTS or variant not in ['E3-a','E3-b','E3-c'] or task not in ['given_route','destination']
            or any(type(record.get(k)) is not type(v) or record[k]!=v for k,v in expected.items())
            or record.get('config')!=CONFIG or record.get('budget')!=update_budget(train_rows)
            or record.get('task_counts')!=PILOT_COUNTS[city] or train_rows!=PILOT_COUNTS[city]['train']
            or record.get('engineering_gate',{}).get('passed') is not True):
        raise ValueError('Own completed two-selected-epoch seed42 pilot10 SFT required')


def verify_pilot10_step_stream(steps,ids,targets,epochs):
    """Shared count/loss/LR checks plus actual canonical traj_id schedules."""
    ids=np.asarray(ids);targets=np.asarray(targets)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or np.any(ids<0)
            or np.any(ids[1:]<=ids[:-1]) or targets.shape!=ids.shape or len(epochs)!=2):
        raise ValueError('Canonical unique ascending complete pilot10 IDs/targets required')
    def checked():
        stream=iter(steps)
        for epoch in range(2):
            order=[]
            for indices in full_epoch_update_indices(len(ids),epoch=epoch):
                row=next(stream,None)
                if row is None:return
                if row.get('traj_ids_sha256')!=index_digest(ids[indices]):
                    raise ValueError('Actual pilot10 per-update trip order differs')
                order.extend(indices);yield row
            if epochs[epoch].get('traj_id_order_sha256')!=index_digest(ids[order]):
                raise ValueError('Actual pilot10 complete epoch trip order differs')
        yield from stream
    result=verify_step_stream(checked(),targets,epochs)
    result.update(canonical_traj_ids_sha256=index_digest(ids),all_step_and_epoch_traj_id_orders_verified=True)
    return result


def pin_owned_files(evidence,folder,hashes,*,required=()):
    folder=Path(folder).resolve()
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    if not hashes or set(hashes)!=actual or not set(required).issubset(actual):
        raise ValueError('Missing or unrecorded pilot10 owned output files')
    for name,digest in hashes.items():
        path=(folder/name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(folder):
            raise ValueError('pilot10 output fingerprint points outside own directory')
        evidence.check(path,digest)


def audit_checkpoints(path,record,audit,evidence,adapter):
    path=Path(path).resolve();expected=set(audit['checkpoint_progress']);root=path/'checkpoints'
    if expected!={p.name for p in root.iterdir()}:
        raise ValueError('pilot10 expected full checkpoint schedule differs')
    contract={k:record[k] for k in CONTRACT_KEYS}
    for name,progress in audit['checkpoint_progress'].items():
        folder=root/name;meta=evidence.record(folder/'checkpoint.json')
        if (folder.resolve()!=folder or meta.get('kind')!='stage2_sft_training_checkpoint'
                or meta.get('contract')!=contract or meta.get('progress')!=progress or meta.get('saved_base_weights') is not False):
            raise ValueError('pilot10 checkpoint contract/progress differs')
        pin_owned_files(evidence,folder,{'checkpoint.json':evidence.hashes[str(folder/'checkpoint.json')],
            'state.pt':meta['state_sha256']})
        if name.startswith('epoch_'):
            epoch=record['epochs'][int(name[-3:])-1]
            if Path(epoch['checkpoint']).resolve()!=folder or epoch['checkpoint_sha256']!=meta['state_sha256']:
                raise ValueError('pilot10 epoch checkpoint fingerprint differs')
    periodic=[k for k in expected if k.startswith('update_')]
    if periodic:
        latest=root/max(periodic);saved=record.get('latest_checkpoint',{})
        if (Path(saved.get('path','')).resolve()!=latest
                or saved.get('state_sha256')!=evidence.hashes[str(latest/'state.pt')]):
            raise ValueError('pilot10 latest periodic checkpoint differs')
    # Only own SHA-authenticated final payload is unpickled, never arbitrary paths.
    state=torch.load(root/'epoch_002/state.pt',map_location='cpu',weights_only=False)
    training_payload(state,progress=audit['checkpoint_progress']['epoch_002'],adapter=adapter,
        trainable_tensors=len(record['model']['trainable_parameters']))
    return len(expected)


def validate_optimizer_layout(state,model,*,total_steps):
    """Check actual parameter order, moment shapes and all fixed optimizer options."""
    fresh,scheduler=make_optimizer(model,total_steps);expected=fresh.state_dict();actual=state['optimizer']
    if len(actual['param_groups'])!=len(expected['param_groups']):raise ValueError('pilot10 optimizer groups differ')
    mapping={}
    for saved,group,live in zip(actual['param_groups'],expected['param_groups'],fresh.param_groups,strict=True):
        # Full linear schedule ends at zero, just as its initial warmup position.
        if saved!=group:raise ValueError('pilot10 optimizer ordering/options differ')
        mapping.update(zip(group['params'],live['params'],strict=True))
    if set(actual['state'])!=set(mapping):raise ValueError('pilot10 optimizer coverage differs')
    for i,p in mapping.items():
        item=actual['state'][i]
        if set(item)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('pilot10 Adam state fields differ')
        if (not isinstance(item['step'],torch.Tensor) or item['step'].numel()!=1
                or float(item['step'])!=total_steps):raise ValueError('pilot10 Adam step differs')
        for key in ['exp_avg','exp_avg_sq']:
            moment=item[key]
            if moment.shape!=p.shape or moment.dtype!=torch.float32 or not bool(torch.isfinite(moment).all()):
                raise ValueError('pilot10 optimizer moment layout differs')
            if key=='exp_avg_sq' and bool((moment<0).any()):raise ValueError('pilot10 negative second moment')
    sched=scheduler.state_dict();sched.update(last_epoch=total_steps,_step_count=total_steps+1,_last_lr=[0.]*len(expected['param_groups']))
    if state['scheduler']!=sched:raise ValueError('pilot10 full scheduler state differs')


def validate_adapter_config(model,path):
    expected=model.peft_config['default'].to_dict();expected['inference_mode']=True
    if LoraConfig.from_pretrained(path).to_dict()!=expected:
        raise ValueError('pilot10 saved adapter configuration differs from fixed constructed model')


class Pilot10SftSource:
    def __init__(self,path,*,city,variant,task,tokenizer_run,population_manifest,encoded,corpus,verification,
            matching=None,labels=None):
        self.path=owned(path);initial=json.loads((self.path/'run.json').read_text())
        if city not in PILOT_COUNTS:raise ValueError('Known pilot10 city required')
        terminal_record(initial,city=city,variant=variant,task=task,train_rows=PILOT_COUNTS[city]['train'])
        if (initial.get('experiment_id')!=self.path.name or initial.get('output')!=str(self.path)
                or set(initial.get('source_code_sha256',{}))!=set(TRAIN_SOURCES)):
            raise ValueError('Own pilot10 run path/implementation inventory required')
        expected=dict(tokenizer_run=str(owned(tokenizer_run)),population_manifest=str(owned(population_manifest)),
            corpus=str(owned(corpus)),verification=str(owned(verification)))
        if any(initial.get(k)!=v for k,v in expected.items()):raise ValueError('Explicit pilot10 model/population/task differs')
        if (task=='destination')!=(matching is not None) or (task=='destination')!=(labels is not None):
            raise ValueError('Explicit matching/labels required exactly for destination')
        self.expected_inputs=dict(city=city,variant=variant,task=task,**expected,encoded=str(owned(encoded)),
            matching=None if matching is None else str(owned(matching)),labels=None if labels is None else str(owned(labels)))
        engpath=owned(initial['engineering_gate']['path'])
        args=SimpleNamespace(city=city,variant=variant,task=task,mode='full',tokenizer=owned(tokenizer_run),
            manifest=owned(population_manifest),encoded=owned(encoded),corpus=owned(corpus),verification=owned(verification),
            matching=None if matching is None else owned(matching),labels=None if labels is None else owned(labels),
            engineering_run=engpath)
        derived=dict(city=city,variant=variant,task=task,seed=42,population_policy=POLICY,data_fraction=.1,
            full_dispatch_allowed=False,test_dispatch_allowed=False,
            source_code_sha256={n:sha256(ROOT/n) for n in TRAIN_SOURCES})
        corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,derived)
        for key in CONTRACT_KEYS+['selected_train_rows','task_counts','source_sha256','vocabulary','engineering_gate']:
            if initial.get(key)!=derived.get(key):raise ValueError('Trained vs independently derived pilot10 source differs: '+key)
        self.evidence=corpus.evidence;e=self.evidence;self.record=e.record(self.path/'run.json');r=self.record
        if r!=initial:raise ValueError('pilot10 SFT manifest changed during authentication')
        verify_code(r,e,TRAIN_SOURCES)
        for name,digest in r['base_model_files_sha256'].items():e.check(base/name,digest)
        eng=e.record(engpath/'run.json')
        if Path(eng['adapter']).resolve()!=engpath/'adapter':raise ValueError('Engineering output ownership differs')
        pin_owned_files(e,engpath/'adapter',eng['adapter_sha256'])
        self.corpus=corpus;self.source=corpus.source;self.adapter_path=Path(r['adapter']).resolve()
        if self.adapter_path!=self.path/'adapter':raise ValueError('pilot10 final adapter belongs to another run')
        pin_owned_files(e,self.adapter_path,r['adapter_sha256'],required=[
            'adapter_model.safetensors','adapter_config.json','shared_vocabulary.json','tokenizer.json','tokenizer_config.json'])
        self.vocabulary=json.loads((self.adapter_path/'shared_vocabulary.json').read_text())
        self.tokenizer=AutoTokenizer.from_pretrained(self.adapter_path,local_files_only=True,trust_remote_code=False)
        if (self.vocabulary!=vocabulary or vocabulary['added_tokens']!=shared_special_tokens(self.source['cfg']['num_roads'])
                or self.tokenizer.convert_tokens_to_ids(vocabulary['added_tokens'])!=vocabulary['added_ids']
                or len(self.tokenizer)!=vocabulary['vocabulary_size']
                or self.tokenizer.get_vocab()!=tokenizer.get_vocab()
                or self.tokenizer.special_tokens_map!=tokenizer.special_tokens_map
                or any(getattr(self.tokenizer,k)!=getattr(tokenizer,k) for k in
                    ['chat_template','padding_side','truncation_side','model_max_length'])
                or self.tokenizer.backend_tokenizer.to_str()!=tokenizer.backend_tokenizer.to_str()):
            raise ValueError('pilot10 exported tokenizer/vocabulary differs from verified task tokenizer')
        e.check(self.path/'steps.jsonl')
        with (self.path/'steps.jsonl').open() as f:
            audit=verify_pilot10_step_stream((json.loads(line) for line in f),dataset.canonical_ids,dataset.target_tokens,r['epochs'])
        if r['last_step']!=audit['last_step']:raise ValueError('pilot10 final progress differs from actual step journal')
        ledger=r['training_token_accounting']
        if (audit['supervised_tokens_per_epoch']!=ledger['per_epoch_supervised_tokens']
                or 2*audit['supervised_tokens_per_epoch']!=ledger['two_epoch_supervised_tokens']):
            raise ValueError('Actual pilot10 supervision differs from selected TRAIN ledger')
        self.adapter=load_file(str(self.adapter_path/'adapter_model.safetensors'),device='cpu');finite_adapter(self.adapter)
        count=audit_checkpoints(self.path,r,audit,e,self.adapter)
        audit['selected_sample_visits']=audit.pop('full_sample_visits')
        self.audit={k:v for k,v in audit.items() if k!='checkpoint_progress'}
        self.audit.update(checkpoints_verified=count,adapter_tensors=len(self.adapter),final_adapter_equals_epoch2=True,
            selected_unique_sample_visits=2*len(dataset),model_provenance=r['model_provenance'],
            population_policy=POLICY,selected_counts=r['task_counts'],training_token_accounting=r['training_token_accounting'],
            optimizer_layout_verified=False,limitation='Earlier checkpoint payloads SHA/metadata only; final state checked. CUDA RNG byte format only, not GPU resume.')
        self.dataset=dataset
        e.recheck()

    def load_cpu_model(self):
        model,details=build_model(self.record['base_model'],self.vocabulary,torch.device('cpu'))
        if details!=self.record['model']:raise ValueError('pilot10 actual model layout differs from trained model')
        validate_adapter_config(model,self.adapter_path)
        path=self.path/'checkpoints/epoch_002/state.pt';self.evidence.check(path,self.evidence.hashes[str(path)])
        state=torch.load(path,map_location='cpu',weights_only=False)
        validate_optimizer_layout(state,model,total_steps=self.record['budget']['total_updates']);del state
        model=load_adapter_exact(model,self.adapter);self.evidence.recheck()
        self.audit['optimizer_layout_verified']=True
        return model


def require_terminal_verification(source,path):
    """A source audit alone cannot authorize inference without passed CPU loading."""
    path=owned(path);e=source.evidence;before=e.hashes.copy();r=source.record;v=e.record(path)
    required=dict(kind='stage2_pilot10_sft_terminal_verification',status='passed',seed=42,device='cpu',cpu_threads=1,
        sft_run=str(source.path),expected_inputs=source.expected_inputs,source_experiment_id=r['experiment_id'],
        source_git_revision=r['git_revision'],source_run_sha256=sha256(source.path/'run.json'),
        city=r['city'],variant=r['variant'],task=r['task'],model_provenance=r['model_provenance'],
        population_policy=POLICY,data_fraction=.1,full_dispatch_allowed=False,test_dispatch_allowed=False,
        synthetic_probe_only=True,actual_budget_matched=False,formal_hypothesis_result=False)
    if any(type(v.get(k)) is not type(x) or v[k]!=x for k,x in required.items()):
        raise ValueError('Own passed complete pilot10 SFT CPU terminal required')
    audit=dict(source.audit,optimizer_layout_verified=True)
    if v.get('training_audit')!=audit:raise ValueError('CPU terminal training/optimizer audit differs')
    probe=v.get('synthetic_probe',{})
    if (probe.get('finite_logits') is not True or probe.get('no_real_trip_or_target_input') is not True
            or type(probe.get('tokens')) is not int or probe['tokens']<1
            or probe.get('cache_sequence_length')!=probe['tokens'] or probe.get('vocabulary_size')!=len(source.tokenizer)):
        raise ValueError('Passed frozen CPU synthetic forward/cache probe required')
    before.pop(str(path),None)
    known=dict(v.get('verified_artifact_sha256',{}))
    known.update({str(ROOT/n):h for n,h in v.get('source_code_sha256',{}).items()})
    if any(known.get(k)!=x for k,x in before.items()):
        raise ValueError('Pilot10 CPU terminal source/output fingerprints differ')
    verify_code(v,e,TERMINAL_SOURCES);pin(e,v['verified_artifact_sha256']);e.recheck();return v
