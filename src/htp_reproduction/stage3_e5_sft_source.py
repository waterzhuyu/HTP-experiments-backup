"""Authenticate complete E5 SFT without relabelling it as a Stage2 run."""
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
from .stage2_sft_core import CONFIG, build_model, make_optimizer
from .stage2_sft_data import full_epoch_update_indices
from .stage2_sft_source import finite_adapter, load_adapter_exact, training_payload, verify_step_stream
from .stage2_text import shared_special_tokens
from .stage3_e5_sft_run import (CONTRACT_KEYS, SOURCES as TRAIN_SOURCES, authenticate,
    index_digest, update_budget)


def terminal_record(record,*,city,task,train_rows):
    expected=dict(kind='stage3_e5_full_sft',status='completed',mode='full',seed=42,variant='E5',city=city,task=task,
        full_training_completed=True,engineering_only=False,completed_epochs=2,full_train_rows=train_rows,
        optimizer_steps=update_budget(train_rows)['total_updates'])
    if (city not in CITY_COUNTS or task not in ['given_route','destination']
            or any(record.get(k)!=v for k,v in expected.items()) or record.get('config')!=CONFIG
            or record.get('budget')!=update_budget(train_rows) or not record.get('git_revision')
            or record.get('engineering_gate',{}).get('passed') is not True):
        raise ValueError('Own completed full-data two-epoch seed42 E5 SFT required')


def verify_e5_step_stream(steps,ids,targets,epochs):
    """Shared count/loss/LR checks plus actual canonical traj_id schedules."""
    ids=np.asarray(ids);targets=np.asarray(targets)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or np.any(ids<0)
            or np.any(ids[1:]<=ids[:-1]) or targets.shape!=ids.shape or len(epochs)!=2):
        raise ValueError('Canonical unique ascending complete E5 IDs/targets required')
    def checked():
        stream=iter(steps)
        for epoch in range(2):
            order=[]
            for indices in full_epoch_update_indices(len(ids),epoch=epoch):
                row=next(stream,None)
                if row is None:return
                if row.get('traj_ids_sha256')!=index_digest(ids[indices]):
                    raise ValueError('Actual E5 per-update trip order differs')
                order.extend(indices);yield row
            if epochs[epoch].get('traj_id_order_sha256')!=index_digest(ids[order]):
                raise ValueError('Actual E5 complete epoch trip order differs')
        yield from stream
    result=verify_step_stream(checked(),targets,epochs)
    result.update(canonical_traj_ids_sha256=index_digest(ids),all_step_and_epoch_traj_id_orders_verified=True)
    return result


def pin_owned_files(evidence,folder,hashes,*,required=()):
    folder=Path(folder).resolve()
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    if not hashes or set(hashes)!=actual or not set(required).issubset(actual):
        raise ValueError('Missing or unrecorded E5 owned output files')
    for name,digest in hashes.items():
        path=(folder/name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(folder):
            raise ValueError('E5 output fingerprint points outside own directory')
        evidence.check(path,digest)


def audit_checkpoints(path,record,audit,evidence,adapter):
    path=Path(path).resolve();expected=set(audit['checkpoint_progress']);root=path/'checkpoints'
    if expected!={p.name for p in root.iterdir() if p.is_dir()}:
        raise ValueError('E5 expected full checkpoint schedule differs')
    contract={k:record[k] for k in CONTRACT_KEYS}
    for name,progress in audit['checkpoint_progress'].items():
        folder=root/name;meta=evidence.record(folder/'checkpoint.json')
        if (folder.resolve()!=folder or meta.get('kind')!='stage2_sft_training_checkpoint'
                or meta.get('contract')!=contract or meta.get('progress')!=progress or meta.get('saved_base_weights') is not False):
            raise ValueError('E5 checkpoint contract/progress differs')
        pin_owned_files(evidence,folder,{'checkpoint.json':evidence.hashes[str(folder/'checkpoint.json')],
            'state.pt':meta['state_sha256']})
        if name.startswith('epoch_'):
            epoch=record['epochs'][int(name[-3:])-1]
            if Path(epoch['checkpoint']).resolve()!=folder or epoch['checkpoint_sha256']!=meta['state_sha256']:
                raise ValueError('E5 epoch checkpoint fingerprint differs')
    periodic=[k for k in expected if k.startswith('update_')]
    if periodic:
        latest=root/max(periodic);saved=record.get('latest_checkpoint',{})
        if (Path(saved.get('path','')).resolve()!=latest
                or saved.get('state_sha256')!=evidence.hashes[str(latest/'state.pt')]):
            raise ValueError('E5 latest periodic checkpoint differs')
    # Only own SHA-authenticated final payload is unpickled, never arbitrary paths.
    state=torch.load(root/'epoch_002/state.pt',map_location='cpu',weights_only=False)
    training_payload(state,progress=audit['checkpoint_progress']['epoch_002'],adapter=adapter,
        trainable_tensors=len(record['model']['trainable_parameters']))
    return len(expected)


def validate_optimizer_layout(state,model,*,total_steps):
    """Check actual parameter order, moment shapes and all fixed optimizer options."""
    fresh,scheduler=make_optimizer(model,total_steps);expected=fresh.state_dict();actual=state['optimizer']
    if len(actual['param_groups'])!=len(expected['param_groups']):raise ValueError('E5 optimizer groups differ')
    mapping={}
    for saved,group,live in zip(actual['param_groups'],expected['param_groups'],fresh.param_groups,strict=True):
        # Full linear schedule ends at zero, just as its initial warmup position.
        if saved!=group:raise ValueError('E5 optimizer ordering/options differ')
        mapping.update(zip(group['params'],live['params'],strict=True))
    if set(actual['state'])!=set(mapping):raise ValueError('E5 optimizer coverage differs')
    for i,p in mapping.items():
        item=actual['state'][i]
        if set(item)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('E5 Adam state fields differ')
        if (not isinstance(item['step'],torch.Tensor) or item['step'].numel()!=1
                or float(item['step'])!=total_steps):raise ValueError('E5 Adam step differs')
        for key in ['exp_avg','exp_avg_sq']:
            moment=item[key]
            if moment.shape!=p.shape or moment.dtype!=torch.float32 or not bool(torch.isfinite(moment).all()):
                raise ValueError('E5 optimizer moment layout differs')
            if key=='exp_avg_sq' and bool((moment<0).any()):raise ValueError('E5 negative second moment')
    sched=scheduler.state_dict();sched.update(last_epoch=total_steps,_step_count=total_steps+1,_last_lr=[0.]*len(expected['param_groups']))
    if state['scheduler']!=sched:raise ValueError('E5 full scheduler state differs')


def validate_adapter_config(model,path):
    expected=model.peft_config['default'].to_dict();expected['inference_mode']=True
    if LoraConfig.from_pretrained(path).to_dict()!=expected:
        raise ValueError('E5 saved adapter configuration differs from fixed constructed model')


class E5SftSource:
    def __init__(self,path,*,city,task,tokenizer_run,rule_name,rules_config,paired_protocol):
        self.path=Path(path).resolve()
        if not self.path.is_relative_to(ROOT/'artifacts'):
            raise ValueError('E5 SFT must be an owned authoritative remote artifact')
        initial=json.loads((self.path/'run.json').read_text())
        if city not in CITY_COUNTS:raise ValueError('Unknown E5 city')
        terminal_record(initial,city=city,task=task,train_rows=CITY_COUNTS[city]['train'])
        if (initial.get('rule_name')!=rule_name or Path(initial['tokenizer_run']).resolve()!=Path(tokenizer_run).resolve()
                or Path(initial['paired_protocol']).resolve()!=Path(paired_protocol).resolve()
                or Path(initial['rules_config']).resolve()!=Path(rules_config).resolve()
                or set(initial.get('source_code_sha256',{}))!=set(TRAIN_SOURCES)):
            raise ValueError('Explicit E5 model/rule/protocol or training source differs')
        engpath=Path(initial['engineering_gate']['path']).resolve()
        if not engpath.is_relative_to(ROOT/'artifacts'):raise ValueError('Own E5 engineering artifact required')
        args=SimpleNamespace(city=city,task=task,mode='full',rule=rule_name,tokenizer=Path(tokenizer_run),
            paired_protocol=Path(paired_protocol),rules_config=Path(rules_config),corpus=Path(initial['corpus']),
            verification=Path(initial['verification']),engineering_run=engpath,
            cost_verification=Path(initial['cost_crosscheck']['verification']) if task=='given_route' else None)
        derived=dict(city=city,task=task,variant='E5',seed=42,source_code_sha256={n:sha256(ROOT/n) for n in TRAIN_SOURCES})
        corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,derived)
        for key in CONTRACT_KEYS+['full_train_rows','task_counts','source_sha256','vocabulary','engineering_gate']:
            if initial.get(key)!=derived.get(key):raise ValueError('E5 trained vs independently derived source differs: '+key)
        self.evidence=corpus.evidence;e=self.evidence;self.record=e.record(self.path/'run.json');r=self.record
        if r!=initial:raise ValueError('E5 SFT manifest changed during authentication')
        for name,digest in r['source_code_sha256'].items():e.check(ROOT/name,digest)
        for name,digest in r['base_model_files_sha256'].items():e.check(base/name,digest)
        eng=e.record(engpath/'run.json')
        if Path(eng['adapter']).resolve()!=engpath/'adapter':raise ValueError('Engineering output ownership differs')
        pin_owned_files(e,engpath/'adapter',eng['adapter_sha256'])
        self.corpus=corpus;self.source=corpus.source;self.adapter_path=Path(r['adapter']).resolve()
        if self.adapter_path!=self.path/'adapter':raise ValueError('E5 final adapter belongs to another run')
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
            raise ValueError('E5 exported tokenizer/vocabulary differs from verified task tokenizer')
        e.check(self.path/'steps.jsonl')
        with (self.path/'steps.jsonl').open() as f:
            audit=verify_e5_step_stream((json.loads(line) for line in f),dataset.canonical_ids,dataset.target_tokens,r['epochs'])
        if r['last_step']!=audit['last_step']:raise ValueError('E5 final progress differs from actual step journal')
        self.adapter=load_file(str(self.adapter_path/'adapter_model.safetensors'),device='cpu');finite_adapter(self.adapter)
        count=audit_checkpoints(self.path,r,audit,e,self.adapter)
        self.audit={k:v for k,v in audit.items() if k!='checkpoint_progress'}
        self.audit.update(checkpoints_verified=count,adapter_tensors=len(self.adapter),final_adapter_equals_epoch2=True,
            full_unique_sample_visits=2*len(dataset),model_provenance=r['model_provenance'],rule=r['rule'],
            optimizer_layout_verified=False,limitation='Earlier checkpoint payloads SHA/metadata only; final state checked. CUDA RNG byte format only, not GPU resume.')
        e.recheck()

    def load_cpu_model(self):
        model,details=build_model(self.record['base_model'],self.vocabulary,torch.device('cpu'))
        if details!=self.record['model']:raise ValueError('E5 actual model layout differs from trained model')
        validate_adapter_config(model,self.adapter_path)
        path=self.path/'checkpoints/epoch_002/state.pt';self.evidence.check(path,self.evidence.hashes[str(path)])
        state=torch.load(path,map_location='cpu',weights_only=False)
        validate_optimizer_layout(state,model,total_steps=self.record['budget']['total_updates']);del state
        model=load_adapter_exact(model,self.adapter);self.evidence.recheck()
        self.audit['optimizer_layout_verified']=True
        return model
