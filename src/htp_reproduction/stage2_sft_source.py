"""Authenticate complete new-task SFT before any downstream model inference."""
import json
import math
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_file
import torch
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from transformers import AutoTokenizer

from .common import ROOT,sha256
from .h1_sources import CITY_COUNTS,verified_rq_source
from .stage2_sft_core import CONFIG,build_model
from .stage2_sft_data import full_epoch_update_indices,require_terminal_verification
from .stage2_sft_run import check_engineering_record,index_digest,update_budget
from .stage2_task_source import TaskCorpus
from .stage2_text import shared_special_tokens


CONTRACT_KEYS=['city','variant','task','config','budget','source_task_run_sha256',
    'terminal_verification_sha256','base_model','base_model_files_sha256','source_code_sha256']


def terminal_sft_record(record,*,train_rows):
    expected=dict(kind='stage2_full_task_sft',status='completed',mode='full',seed=42,
        full_training_completed=True,engineering_only=False,completed_epochs=2,
        full_train_rows=train_rows,optimizer_steps=update_budget(train_rows)['total_updates'])
    if (any(record.get(k)!=v for k,v in expected.items()) or record.get('config')!=CONFIG
            or record.get('budget')!=update_budget(train_rows) or not record.get('git_revision')
            or record.get('variant') not in ['E3-a','E3-b','E3-c']
            or record.get('task') not in ['given_route','destination']):
        raise ValueError('Complete two-epoch full-data seed42 new-task SFT required')
    if record.get('engineering_gate',{}).get('passed') is not True:
        raise ValueError('Real 1.7B engineering gate missing')


def expected_lr(zero_based_update,total_steps):
    warmup=math.ceil(.05*total_steps)
    scale=zero_based_update/max(1,warmup) if zero_based_update<warmup else max(0.,(total_steps-zero_based_update)/max(1,total_steps-warmup))
    return 5e-4*scale


def verify_step_stream(steps,targets,epochs):
    """Independently replay both complete index schedules and token denominators."""
    targets=np.asarray(targets,dtype=np.int64);n=len(targets)
    if targets.ndim!=1 or n<1 or np.any(targets<1) or len(epochs)!=2:raise ValueError('Full real targets and two epochs required')
    total=update_budget(n)['total_updates'];stream=iter(steps);step=0;last=None;checkpoint_progress={}
    for epoch in range(2):
        order=[];weighted_loss=0.;token_count=0
        for indices in full_epoch_update_indices(n,epoch=epoch):
            row=next(stream,None)
            if row is None:raise ValueError('SFT log ends before the full update budget')
            step+=1;order.extend(indices);count=int(targets[indices].sum())
            fields=dict(global_step=step,epoch=epoch+1,epoch_samples=len(order),samples=len(indices),
                microbatches=math.ceil(len(indices)/2),supervised_tokens=count,index_sha256=index_digest(indices))
            if any(row.get(k)!=v for k,v in fields.items()):raise ValueError('SFT update coverage/target denominator differs')
            if any(not isinstance(row.get(k),(int,float)) or not math.isfinite(row[k]) or row[k]<0
                    for k in ['loss','seconds','gradient_norm','learning_rate']):raise ValueError('Nonfinite/negative update metric')
            if not math.isclose(row['learning_rate'],expected_lr(step-1,total),rel_tol=1e-12,abs_tol=1e-15):
                raise ValueError('Full SFT learning-rate schedule differs')
            weighted_loss+=row['loss']*count;token_count+=count;last=row
            if step%500==0:checkpoint_progress[f'update_{step:06d}']=dict(global_step=step,epoch=epoch,
                epoch_samples=len(order),epoch_order_sha256=index_digest(order))
        item=epochs[epoch]
        if (item.get('epoch')!=epoch+1 or item.get('samples')!=n or item.get('unique_rows')!=n
                or item.get('supervised_tokens')!=token_count or token_count!=int(targets.sum())
                or item.get('index_order_sha256')!=index_digest(order)
                or not isinstance(item.get('seconds'),(int,float)) or not math.isfinite(item['seconds']) or item['seconds']<0
                or not math.isclose(item.get('mean_target_token_loss',float('nan')),weighted_loss/token_count,rel_tol=1e-12,abs_tol=1e-12)):
            raise ValueError('Epoch unique coverage/loss/target counts differ')
        checkpoint_progress[f'epoch_{epoch+1:03d}']=dict(global_step=step,epoch=epoch+1,epoch_samples=0,
            epoch_order_sha256=index_digest(order))
    if next(stream,None) is not None or step!=total:raise ValueError('Unexpected additional SFT updates')
    return dict(last_step=last,checkpoint_progress=checkpoint_progress,verified_updates=step,
        full_sample_visits=2*n,supervised_tokens_per_epoch=int(targets.sum()))


def finite_adapter(state):
    if (not isinstance(state,dict) or not state or not any('trainable_tokens_delta' in k for k in state)
            or any(('lora_' not in k and 'trainable_tokens_delta' not in k) or not isinstance(v,torch.Tensor)
                or v.dtype!=torch.float32 or not bool(torch.isfinite(v).all()) for k,v in state.items())):
        raise ValueError('Finite FP32 LoRA/added-token state required')


def training_payload(state,*,progress,adapter,trainable_tensors):
    if state.get('progress')!=progress:raise ValueError('Final checkpoint progress differs')
    finite_adapter(state.get('adapter'))
    if set(state['adapter'])!=set(adapter) or any(not torch.equal(v,state['adapter'][k]) for k,v in adapter.items()):
        raise ValueError('Final exported adapter differs from epoch2 training state')
    optimizer=state['optimizer'];ids=[i for group in optimizer['param_groups'] for i in group['params']]
    if len(ids)!=trainable_tensors or len(set(ids))!=len(ids) or set(optimizer['state'])!=set(ids):
        raise ValueError('Final optimizer parameter coverage differs')
    for item in optimizer['state'].values():
        if float(item['step'])!=progress['global_step']:raise ValueError('Optimizer update count differs')
        for key in ['exp_avg','exp_avg_sq']:
            value=item[key]
            if not isinstance(value,torch.Tensor) or value.dtype!=torch.float32 or not bool(torch.isfinite(value).all()):
                raise ValueError('Invalid final optimizer moment')
            if key=='exp_avg_sq' and bool((value<0).any()):raise ValueError('Negative second optimizer moment')
    scheduler=state['scheduler']
    if scheduler['last_epoch']!=progress['global_step'] or any(group['lr']!=0 for group in optimizer['param_groups']):
        raise ValueError('Final optimizer/scheduler position differs')
    if (scheduler['_last_lr']!=[group['lr'] for group in optimizer['param_groups']]
            or not isinstance(state.get('torch_rng'),torch.Tensor) or not state.get('cuda_rng')
            or 'python_rng' not in state or 'numpy_rng' not in state):raise ValueError('Final scheduler/RNG state missing')
    random.Random().setstate(state['python_rng']);np.random.RandomState().set_state(state['numpy_rng'])
    torch.Generator(device='cpu').set_state(state['torch_rng'])
    if any(not isinstance(v,torch.Tensor) or v.dtype!=torch.uint8 or v.ndim!=1 or not v.numel() for v in state['cuda_rng']):
        raise ValueError('Invalid saved CUDA RNG bytes')


def load_adapter_exact(model,state):
    """Load into FP32 adapter parameters before freezing, without BF16 merge."""
    finite_adapter(state);expected=get_peft_model_state_dict(model,save_embedding_layers=False)
    if set(expected)!=set(state) or any(expected[k].shape!=v.shape or expected[k].dtype!=torch.float32 for k,v in state.items()):
        raise ValueError('Adapter keys/shapes/precision differ from constructed model')
    # PEFT rewrites TrainableTokens keys in its input mapping. Keep the
    # authenticated export unchanged for the exact post-load comparison.
    result=set_peft_model_state_dict(model,dict(state))
    if result.unexpected_keys:raise ValueError('Unexpected adapter checkpoint keys')
    actual=get_peft_model_state_dict(model,save_embedding_layers=False)
    if any(not torch.equal(v.cpu(),actual[k].detach().cpu()) for k,v in state.items()):
        raise ValueError('Adapter values changed during precision-preserving load')
    model.gradient_checkpointing_disable();model.eval().requires_grad_(False);model.config.use_cache=True
    return model


class SftSource:
    def __init__(self,path):
        self.path=Path(path).resolve();initial=json.loads((self.path/'run.json').read_text())
        if initial.get('city') not in CITY_COUNTS:raise ValueError('Unknown complete SFT city')
        terminal_sft_record(initial,train_rows=CITY_COUNTS[initial['city']]['train'])
        source=verified_rq_source(ROOT/f'artifacts/corpus/htp_{initial["city"]}_full_corpus_seed42')
        corpus=TaskCorpus(initial['corpus'],source,variant=initial['variant'],task=initial['task'])
        require_terminal_verification(corpus,Path(initial['verification']));self.evidence=source['evidence'];e=self.evidence
        if any(initial['source_sha256'].get(k)!=v for k,v in e.hashes.items()):raise ValueError('SFT source chain differs')
        self.record=e.record(self.path/'run.json');r=self.record
        if r!=initial:raise ValueError('Terminal SFT manifest changed while authenticating')
        if (r['task_counts']!=source['counts'] or r['source_task_run_sha256']!=e.hashes[str(corpus.path/'run.json')]
                or r['terminal_verification_sha256']!=e.hashes[str(Path(r['verification']).resolve())]):
            raise ValueError('SFT full task population/manifest identity differs')
        for name,digest in r['source_sha256'].items():e.check(name,digest)
        for name,digest in r['source_code_sha256'].items():e.check(ROOT/name,digest)
        for name,digest in r['base_model_files_sha256'].items():e.check(Path(r['base_model'])/name,digest)
        engpath=Path(r['engineering_gate']['path']);eng=e.record(engpath/'run.json');check_engineering_record(eng,r)
        if e.hashes[str((engpath/'run.json').resolve())]!=r['engineering_gate']['run_sha256']:raise ValueError('Real engineering record changed')
        for name,digest in eng['adapter_sha256'].items():e.check(Path(eng['adapter'])/name,digest)
        self.corpus=corpus;self.source=source;self.adapter_path=Path(r['adapter']).resolve()
        if self.adapter_path!=self.path/'adapter':raise ValueError('Final adapter must belong to completed run')
        actual={str(p.relative_to(self.adapter_path)) for p in self.adapter_path.rglob('*') if p.is_file()}
        required={'adapter_model.safetensors','adapter_config.json','shared_vocabulary.json','tokenizer.json','tokenizer_config.json'}
        if actual!=set(r['adapter_sha256']) or not required.issubset(actual):raise ValueError('Final adapter files missing/unrecorded')
        for name,digest in r['adapter_sha256'].items():e.check(self.adapter_path/name,digest)
        self.vocabulary=json.loads((self.adapter_path/'shared_vocabulary.json').read_text())
        if self.vocabulary!=json.loads((corpus.path/'shared_vocabulary.json').read_text()):raise ValueError('Final adapter vocabulary changed')
        self.tokenizer=AutoTokenizer.from_pretrained(self.adapter_path,local_files_only=True,trust_remote_code=False)
        if (self.vocabulary['added_tokens']!=shared_special_tokens(source['cfg']['num_roads'])
                or self.tokenizer.convert_tokens_to_ids(self.vocabulary['added_tokens'])!=self.vocabulary['added_ids']
                or len(self.tokenizer)!=self.vocabulary['vocabulary_size']):raise ValueError('Actual final tokenizer IDs differ')
        values=[]
        for shard in corpus.record['splits']['train']['shards']:
            e.check(shard['path'],shard['sha256']);values.extend(pq.read_table(shard['path'],columns=['target_tokens'])['target_tokens'].to_pylist())
        e.check(self.path/'steps.jsonl')
        with (self.path/'steps.jsonl').open() as f:
            audit=verify_step_stream((json.loads(line) for line in f),values,r['epochs'])
        if audit['last_step']!=r['last_step']:raise ValueError('Final progress differs from complete step journal')
        expected_dirs=set(audit['checkpoint_progress'])
        actual_dirs={p.name for p in (self.path/'checkpoints').iterdir() if p.is_dir()}
        if expected_dirs!=actual_dirs:raise ValueError('Expected checkpoint schedule incomplete or has unexpected output')
        contract={k:r[k] for k in CONTRACT_KEYS}
        for name,progress in audit['checkpoint_progress'].items():
            folder=self.path/'checkpoints'/name;meta=e.record(folder/'checkpoint.json')
            if (meta.get('kind')!='stage2_sft_training_checkpoint' or meta.get('contract')!=contract
                    or meta.get('progress')!=progress or meta.get('saved_base_weights') is not False):
                raise ValueError('Checkpoint contract/progress differs')
            e.check(folder/'state.pt',meta['state_sha256'])
            if name.startswith('epoch_'):
                epoch=r['epochs'][int(name[-3:])-1]
                if Path(epoch['checkpoint']).resolve()!=folder or epoch['checkpoint_sha256']!=meta['state_sha256']:
                    raise ValueError('Epoch final checkpoint fingerprint differs')
        periodic=[k for k in expected_dirs if k.startswith('update_')]
        if periodic:
            last=self.path/'checkpoints'/max(periodic)
            if (Path(r['latest_checkpoint']['path']).resolve()!=last
                    or r['latest_checkpoint']['state_sha256']!=e.hashes[str(last/'state.pt')]):
                raise ValueError('Latest periodic checkpoint differs')
        self.adapter=load_file(str(self.adapter_path/'adapter_model.safetensors'),device='cpu');finite_adapter(self.adapter)
        # Only local, owned and SHA-authenticated optimizer/RNG payload is unpickled.
        state=torch.load(self.path/'checkpoints/epoch_002/state.pt',map_location='cpu',weights_only=False)
        training_payload(state,progress=audit['checkpoint_progress']['epoch_002'],adapter=self.adapter,
            trainable_tensors=len(r['model']['trainable_parameters']));del state
        self.audit={k:v for k,v in audit.items() if k!='checkpoint_progress'}
        self.audit.update(checkpoints_verified=len(expected_dirs),adapter_tensors=len(self.adapter),
            final_adapter_equals_epoch2=True,full_unique_sample_visits=2*len(values))
        e.recheck()

    def load_cpu_model(self):
        model,details=build_model(self.record['base_model'],self.vocabulary,torch.device('cpu'))
        if details!=self.record['model']:raise ValueError('Inference model layout differs from trained model')
        return load_adapter_exact(model,self.adapter)
