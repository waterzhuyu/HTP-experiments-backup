"""Train the three E4 student arms on one exact E3-c language schedule."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_run import BASE_MODEL
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_core import CONFIG, attach_adapters, build_model, make_optimizer, save_checkpoint, adapter_state
from .stage2_text import TaskCollator, shared_special_tokens
from .stage3_e2_pilot10_route_sft import bind_base
from .stage3_e4_pilot10_semantic_loss import Denominators, SemanticHeads, Supervision, objectives
from . import stage3_e4_pilot10_student_inputs as aligned
from . import stage3_e4_pilot10_train_packet as packet
from . import stage3_e4_start_pilot10_features as teacher
from .stage3_e4_start_pilot10_data import SEED
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_train_stream import PackedTask

KIND = 'stage3_e4_pilot10_student_sft'


class TrainData:
    def __init__(self,a,e):
        r = aligned.checked(a.packet/'run.json',a.packet_sha256,e)
        aligned.require(r,dict(kind=packet.KIND,status='completed',variant='E3-c',seed=SEED,policy=POLICY,
                               data_fraction=.1,only_train=True,arms=list(aligned.ARMS),shared_tasks=list(aligned.TASKS),
                               test_dispatch_allowed=False,opened_weak_values=False))
        verify_code(r,e,sources=code_paths(packet.__file__))
        for name,digest in r['output_sha256'].items():
            p = a.packet/name
            if p.resolve()!=p or not p.is_relative_to(a.packet):
                raise ValueError('Train packet path escapes its artifact')
            e.check(p,digest)
        self.record = r
        self.tok = AutoTokenizer.from_pretrained(a.packet/'tokenizer',local_files_only=True,trust_remote_code=False)
        self.vocab = e.record(a.packet/'shared_vocabulary.json')
        if (self.vocab['added_tokens']!=shared_special_tokens(r['num_roads'])
                or self.tok.convert_tokens_to_ids(self.vocab['added_tokens'])!=self.vocab['added_ids']
                or len(self.tok)!=r['vocabulary_size'] or self.tok.eos_token_id!=r['eos_token_id']
                or self.tok.pad_token_id!=r['pad_token_id']):
            raise ValueError('Student tokenizer differs from the original shared E3-c inventory')
        p = owned(Path(r['aligned']))
        cleaned = aligned.checked(p/'run.json',r['aligned_sha256'],e)
        aligned.require(cleaned,dict(kind=aligned.KIND,status='completed',city=r['city'],variant='E3-c',
                                     seed=SEED,test_dispatch_allowed=False,population_manifest=r['population_manifest']))
        verify_code(cleaned,e,sources=code_paths(aligned.__file__))
        e.check(p/'alignment.npz',cleaned['output_sha256']['alignment.npz'])
        with np.load(p/'alignment.npz',allow_pickle=False) as z:
            self.aligned = {k:z[k] for k in z.files}
        self.tasks = [PackedTask(a.packet/task,r['training_packets'][task],r['vocabulary_size'],
                                 r['context_capacity'],r['eos_token_id']) for task in aligned.TASKS]
        self.g,self.u = self.tasks
        self.n = len(self.g.ids)
        self.n_total = self.n+len(self.u.ids)
        if (not np.array_equal(self.aligned['traj_ids'],self.g.ids)
                or not np.array_equal(self.aligned['prefix_lengths'],self.g.prefix_tokens)
                or not np.array_equal(self.aligned['target_lengths'],self.g.target_tokens)):
            raise ValueError('Student teacher positions and packed language boundaries differ')
        self.road_counts = np.diff(self.aligned['offsets'])
        self.classes = len(cleaned['weak']['class_ids'])
        self.weak = None
        if a.arm=='distill_weak' and a.mode!='preflight':
            e.check(p/'weak_train.npz',cleaned['output_sha256']['weak_train.npz'])
            with np.load(p/'weak_train.npz',allow_pickle=False) as z:
                if (not np.array_equal(z['traj_ids'],self.g.ids)
                        or z['class_ids'].tolist()!=cleaned['weak']['class_ids']
                        or np.bincount(z['label_indices']).tolist()!=cleaned['weak']['train_counts']):
                    raise ValueError('Weak labels must be the verified TRAIN-only vector')
                self.weak = z['label_indices']
        self.features,self.feature_rows,self.feature_offsets = None,None,None
        if a.features is not None:
            self.bind_features(a,cleaned,e)
        self.schedule = np.load(a.packet/'schedule.npy',allow_pickle=False,mmap_mode='r')
        self.ledger = np.load(a.packet/'steps.npy',allow_pickle=False,mmap_mode='r')
        self.check_plan()
        self.weak_field = cleaned['weak']['field']

    def bind_features(self,a,alignment,e):
        f = aligned.checked(a.features/'run.json',a.features_sha256,e)
        released = a.mode=='full'
        aligned.require(f,dict(kind=teacher.KIND,status='completed',mode=a.mode,city=self.record['city'],seed=SEED,
                               split='train',release_for_distillation=released,labels_read=False,test_dispatch_allowed=False,
                               inputs_sha256=alignment['teacher_inputs_sha256'],
                               population_manifest=alignment['population_manifest'],output_dtype='float16'))
        verify_code(f,e,sources=code_paths(teacher.__file__))
        for name in ('identity.npz','road_states.npy'):
            e.check(a.features/name,f['output_sha256'][name])
        with np.load(a.features/'identity.npz',allow_pickle=False) as z:
            indices = np.searchsorted(self.g.ids,z['traj_ids'])
            offsets = z['offsets']
            if (np.any(indices>=self.n) or not np.array_equal(self.g.ids[indices],z['traj_ids'])
                    or len(indices)!=f['rows'] or not np.all(np.diff(indices)>0) or offsets[0]!=0
                    or len(offsets)!=len(indices)+1 or not np.array_equal(np.diff(offsets),self.road_counts[indices])):
                raise ValueError('Unexpected teacher-to-student TRAIN road positions')
            if released:
                if not np.array_equal(indices,np.arange(self.n)) or not np.array_equal(z['road_ids'],self.aligned['road_ids']):
                    raise ValueError('Full distillation must retain the complete frozen teacher road tensor')
            else:
                for i,j in enumerate(indices):
                    span = slice(*self.aligned['offsets'][j:j+2])
                    if not np.array_equal(z['road_ids'][slice(*offsets[i:i+2])],self.aligned['road_ids'][span]):
                        raise ValueError('Engineering teacher vectors use a different roadway order')
        self.features = np.load(a.features/'road_states.npy',allow_pickle=False,mmap_mode='r')
        if self.features.shape!=(int(offsets[-1]),teacher.WIDTH) or self.features.dtype!=np.float16:
            raise ValueError('Unexpected frozen START vector shape or precision')
        self.feature_rows,self.feature_offsets = indices,offsets

    def check_plan(self):
        n,batch = self.n_total,CONFIG['effective_batch']
        if (self.schedule.shape!=(CONFIG['epochs'],n) or self.schedule.dtype!=np.int64
                or self.ledger.shape!=(self.record['planned_updates'],6) or self.ledger.dtype!=np.int64):
            raise ValueError('Malformed equal-budget calendar')
        targets = np.r_[self.g.target_tokens,self.u.target_tokens]
        contexts = np.r_[self.g.context_tokens,self.u.context_tokens]
        roads = np.r_[self.road_counts,np.zeros(len(self.u.ids),dtype=np.int64)]
        step = 0
        for epoch,ordered in enumerate(self.schedule):
            exact = torch.randperm(n,generator=torch.Generator().manual_seed(SEED+epoch)).numpy()
            if not np.array_equal(ordered,exact):
                raise ValueError('Task row order differs from the shared seed')
            for start in range(0,n,batch):
                sub = ordered[start:start+batch]
                expected = [epoch+1,len(sub),targets[sub].sum(),contexts[sub].sum(),
                            (sub<self.n).sum(),roads[sub].sum()]
                if not np.array_equal(self.ledger[step],expected):
                    raise ValueError('Physical batch counts differ from the shared ledger')
                step += 1

    def rows(self, physical):
        for i in physical:
            g = i<self.n
            task,j = (self.g,i) if g else (self.u,i-self.n)
            ids = task.tokens(j).tolist()
            prefix = int(task.prefix_tokens[j])
            example = dict(input_ids=ids,attention_mask=[1]*len(ids),labels=[-100]*prefix+ids[prefix:])
            positions = self.aligned['prefix_road_positions'][slice(*self.aligned['offsets'][j:j+2])] if g else ()
            vectors = weak = None
            if g and self.features is not None:
                loc = int(np.searchsorted(self.feature_rows,j))
                if loc>=len(self.feature_rows) or self.feature_rows[loc]!=j:
                    raise ValueError('No released teacher for this generation row')
                vectors = self.features[slice(*self.feature_offsets[loc:loc+2])]
            if g and self.weak is not None:
                weak = int(self.weak[j])
            yield dict(example=example,prefix=prefix,positions=positions,teacher=vectors,weak=weak)

    def engineering_indices(self):
        g = np.sort(np.argsort(-self.road_counts,kind='stable')[:2])
        if self.features is not None and not np.array_equal(g,self.feature_rows):
            raise ValueError('Engineering must reuse the same two actual long-route identities')
        u = np.argsort(-self.u.context_tokens,kind='stable')[:2]+self.n
        return np.column_stack((g,u)).reshape(-1)


def materialize(rows, collator, device):
    examples = [r['example'] for r in rows]
    batch = {k:v.to(device) for k,v in collator(examples).items()}
    slots,teacher_rows,wi,wy = [],[],[],[]
    for i,r in enumerate(rows):
        slots += [(i,int(j)) for j in r['positions']]
        if r['teacher'] is not None:
            teacher_rows.append(r['teacher'])
        if r['weak'] is not None:
            wi.append(i); wy.append(r['weak'])
    supervision = Supervision(torch.tensor([r['prefix'] for r in rows],dtype=torch.long,device=device),
        torch.tensor(slots,dtype=torch.long,device=device).reshape(-1,2),
        torch.from_numpy(np.concatenate(teacher_rows)).to(device) if teacher_rows else None,
        torch.tensor(wi,dtype=torch.long,device=device) if wi else None,
        torch.tensor(wy,dtype=torch.long,device=device) if wy else None)
    return batch,supervision


def update(model,heads,params,optimizer,scheduler,collator,device,rows):
    language = sum(len(r['example']['input_ids'])-r['prefix'] for r in rows)
    roads = sum(len(r['positions']) for r in rows)
    weak = sum(r['weak'] is not None for r in rows)
    d = Denominators(language,roads,weak)
    model.train()
    heads.train()
    optimizer.zero_grad(set_to_none=True)
    loss_total = 0.
    totals = dict(answer=0.,distill=0.,weak=0.)
    base = model.get_base_model()
    for offset in range(0,len(rows),CONFIG['microbatch']):
        batch,spec = materialize(rows[offset:offset+CONFIG['microbatch']],collator,device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            hidden = base.model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
                                use_cache=False,return_dict=True).last_hidden_state
            loss,parts = objectives(hidden,base.lm_head,batch['labels'],heads,spec,d)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite E4 loss')
        loss.backward()
        loss_total += float(loss.detach())
        for name,value in parts.items():
            totals[name] += float(value.detach())
    norm = torch.nn.utils.clip_grad_norm_(params,CONFIG['max_grad_norm'],error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return dict(loss=loss_total,parts=totals,samples=len(rows),answer_tokens=language,road_occurrences=roads,
                weak_trips=weak,gradient_norm=float(norm))


def cpu_smoke_model(data,rows):
    orig = np.unique([data.tok.pad_token_id]+[i for r in rows for i in r['example']['input_ids']])
    table = {int(v):i for i,v in enumerate(orig)}
    for r in rows:
        ex = r['example']
        ex['input_ids'] = [table[i] for i in ex['input_ids']]
        ex['labels'] = [table[i] if i!=-100 else i for i in ex['labels']]
    torch.manual_seed(SEED)
    pad = table[data.tok.pad_token_id]
    config = Qwen3Config(vocab_size=len(orig),hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                         num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=4096,
                         tie_word_embeddings=True,pad_token_id=pad,use_cache=False)
    added = sorted(table[k] for k in data.vocab['added_ids'] if k in table)
    return attach_adapters(Qwen3ForCausalLM(config),added),TaskCollator(pad)


def checkpoint(r,path,model,heads,opt,sch,contract,progress):
    base = save_checkpoint(path,model,opt,sch,contract=contract,progress=progress)
    h = path/'auxiliary.pt'
    tmp = path/'auxiliary.pt.tmp'
    torch.save(heads.state_dict(),tmp)
    tmp.replace(h)
    r['latest_checkpoint'] = dict(path=str(path),state_sha256=base['state_sha256'],auxiliary_sha256=sha256(h))


def fit(a,r,data,device):
    full = a.mode=='full'
    smoke = list(data.rows(data.engineering_indices())) if not full else None
    if full:
        model,r['model'] = build_model(BASE_MODEL,data.vocab,device)
        collator = TaskCollator(data.tok.pad_token_id)
    else:
        model,collator = cpu_smoke_model(data,smoke)
    heads = SemanticHeads(a.arm,model.get_base_model().config.hidden_size,data.classes).to(device)
    both = nn.ModuleDict({'language_model':model,'semantic_heads':heads})
    params = [p for p in both.parameters() if p.requires_grad]
    budget = data.record['planned_updates']
    opt,sch = make_optimizer(both,budget)
    contract = dict(packet_sha256=a.packet_sha256,arm=a.arm,features_sha256=a.features_sha256,
                    loss_weights=heads.weights,config=CONFIG,planned_updates=budget)
    if not full:
        before = {k:v.detach().clone() for k,v in heads.named_parameters()}
        # The common warmup starts at LR zero, so exercise the first nonzero update too.
        smoke_updates = [update(model,heads,params,opt,sch,collator,device,smoke) for _ in range(2)]
        changed = {k:not torch.equal(before[k],v.detach()) for k,v in heads.named_parameters()}
        project_changed = any(value for k,value in changed.items() if k.startswith('project.'))
        weak_changed = any(value for k,value in changed.items() if k.startswith('weak.'))
        if (project_changed != (heads.weights['distill']>0) or weak_changed != (heads.weights['weak']>0)):
            raise ValueError('Engineering update changed the wrong auxiliary trainable surface')
        r.update(optimizer_steps=len(smoke_updates),engineering_only=True,tiny_backbone=True,
                 metrics=smoke_updates,auxiliary_updated=changed,engineering_physical_rows=data.engineering_indices().tolist())
        return
    batch_size = CONFIG['effective_batch']
    index = 0
    r.update(epochs=[],optimizer_steps=0)
    with (a.output/'steps.jsonl').open('x') as journal:
        for epoch, order in enumerate(data.schedule,start=1):
            total_answer = 0
            for offset in range(0,len(order),batch_size):
                selected = order[offset:offset+batch_size]
                rows = list(data.rows(selected))
                result = update(model,heads,params,opt,sch,collator,device,rows)
                event = data.ledger[index]
                g = int((selected<data.n).sum())
                if (result['samples']!=event[1] or result['answer_tokens']!=event[2]
                        or result['road_occurrences']!=event[5] or result['weak_trips']!=(g if a.arm=='distill_weak' else 0)):
                    raise ValueError('Actual normalized E4 update differs from the attested physical batch')
                index += 1
                total_answer += result['answer_tokens']
                log = dict(step=index,epoch=epoch,offset=offset,rows_sha256=hashlib.sha256(
                    selected.astype('<i8').tobytes()).hexdigest(),**result)
                journal.write(json.dumps(log,allow_nan=False)+'\n')
                journal.flush()
                r.update(optimizer_steps=index,last_step=log)
                boundary = offset+len(selected)==len(order)
                if boundary or index%500==0:
                    name = f'epoch_{epoch:03d}' if boundary else f'update_{index:06d}'
                    checkpoint(r,a.output/'checkpoints'/name,model,heads,opt,sch,contract,
                               dict(global_step=index,epoch=epoch,epoch_examples=offset+len(selected)))
                    if boundary:
                        if total_answer!=data.record['epoch_target_tokens']:
                            raise ValueError('Epoch language budget differs')
                        r['epochs'].append(dict(epoch=epoch,steps=index,answer_tokens=total_answer,
                                               checkpoint=r['latest_checkpoint']))
                    dump_json(a.output/'run.json',r)
                if index==1 or index%10==0:
                    print(json.dumps(log),flush=True)
    if index!=budget:
        raise ValueError('Complete E4 optimizer budget differs')
    final = a.output/'adapter'
    model.save_pretrained(final,safe_serialization=True,save_embedding_layers=False)
    data.tok.save_pretrained(final)
    dump_json(final/'shared_vocabulary.json',data.vocab)
    r.update(adapter=str(final),adapter_sha256={str(p.relative_to(final)):sha256(p)
              for p in final.rglob('*') if p.is_file()},steps_sha256=sha256(a.output/'steps.jsonl'),
             counts_for_formal_comparison=True,actual_adapter_tensors=len(adapter_state(model)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('preflight','engineering','full'),required=True)
    p.add_argument('--arm',choices=aligned.ARMS,required=True)
    p.add_argument('--gpu',type=int)
    p.add_argument('--packet',type=Path,required=True)
    p.add_argument('--packet-sha256',required=True)
    p.add_argument('--features',type=Path)
    p.add_argument('--features-sha256')
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    gpu = a.mode=='full'
    expected_teacher = a.arm!='baseline' and a.mode!='preflight'
    if (gpu!=(a.gpu is not None) or (gpu and a.gpu<0)
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=(str(a.gpu) if gpu else '')
            or expected_teacher!=(a.features is not None) or expected_teacher!=bool(a.features_sha256)):
        p.error('Preflight/engineering require CPU, full requires one GPU, and only active distillation accepts features')
    for k in ('packet','features','output'):
        if getattr(a,k) is not None:
            setattr(a,k,owned(getattr(a,k)))
    git = revision()
    torch.set_num_threads(2 if gpu else 1)
    hashes = {k:sha256(ROOT/k) for k in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    e = Evidence()
    r = dict(kind=KIND,status='running',mode=a.mode,arm=a.arm,seed=SEED,policy=POLICY,variant='E3-c',
             data_fraction=.1,packet=str(a.packet),packet_sha256=a.packet_sha256,features_sha256=a.features_sha256,
             git_revision=git,source_code_sha256=hashes,device='cpu',gpu=a.gpu,test_dispatch_allowed=False,
             output=str(a.output),features=str(a.features) if a.features else None,
             training_config=CONFIG,loss_weights=aligned.LOSS_WEIGHTS[a.arm],counts_for_formal_comparison=False,
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json',r)
    clock = None
    try:
        data = TrainData(a,e)
        r.update(city=data.record['city'],planned_updates=data.record['planned_updates'],
                 planned_epochs=data.record['schedule_shape'][0],vocabulary_size=len(data.tok),
                 shared_task_budget={k:data.record[k] for k in ('epoch_generation_rows','epoch_next_road_rows',
                   'epoch_target_tokens','epoch_context_tokens','epoch_aligned_road_occurrences')},
                 validated_schedule_sha256=data.record['output_sha256']['schedule.npy'],
                 weak_labels_opened=data.weak is not None,
                 type_evaluation_allowed=False,teacher_features_opened=data.features is not None)
        if gpu:
            r['base_model_files_sha256'] = bind_base(e)
            with claim_gpus([a.gpu]),sdpa_kernel(SDPBackend.MATH):
                r['launch_idle_recheck']=idle_unreserved(a.gpu)
                torch.cuda.set_device(0)
                r['device']=torch.cuda.get_device_name(0)
                clock=time.monotonic()
                fit(a,r,data,torch.device('cuda:0'))
                torch.cuda.synchronize()
        elif a.mode=='engineering':
            fit(a,r,data,torch.device('cpu'))
        e.recheck()
        if any(sha256(ROOT/k)!=h for k,h in hashes.items()):
            raise ValueError('E4 student source changed')
        r.update(status='completed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
                 gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
