"""Standalone reader for verified H4 (task, trajectory) training batches."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import ROOT
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_schedule import ALL_TASKS, ARMS, SCHEDULE_DTYPE

PACKET_FIELDS=('ids','offsets','prefix_tokens','input_ids')


class PackedTask:
    def __init__(self,folder,metadata,vocab,capacity,eos):
        for field in PACKET_FIELDS:
            setattr(self,field,np.load(folder/(field+'.npy'),allow_pickle=False,mmap_mode='r'))
        n=len(self.ids)
        if (self.ids.dtype!=np.dtype('<i8') or self.ids.ndim!=1 or n!=metadata['packaged'] or not n
                or np.any(self.ids<0) or np.any(np.diff(self.ids)<=0)
                or self.offsets.dtype!=np.dtype('<i8') or self.offsets.shape!=(n+1,)
                or self.offsets[0]!=0 or self.offsets[-1]!=len(self.input_ids)
                or self.prefix_tokens.dtype!=np.dtype('<i8') or self.prefix_tokens.shape!=(n,)
                or self.input_ids.dtype!=np.dtype('<i4') or self.input_ids.ndim!=1
                or int(self.input_ids.min())<0 or int(self.input_ids.max())>=vocab):
            raise ValueError('Invalid per-task packed array layout')
        self.context_tokens=np.diff(self.offsets)
        self.target_tokens=self.context_tokens-self.prefix_tokens
        if (np.any(self.prefix_tokens<1) or np.any(self.target_tokens<1)
                or np.any(self.context_tokens>capacity) or np.any(self.input_ids[self.offsets[1:]-1]!=eos)
                or int(self.target_tokens.sum())!=metadata['target_tokens']
                or int(self.context_tokens.sum())!=metadata['context_tokens']):
            raise ValueError('Incorrect packed assistant bounds, EOS, or token totals')

    def locate(self,traj):
        found=int(np.searchsorted(self.ids,traj))
        if found>=len(self.ids) or int(self.ids[found])!=traj:
            raise ValueError('Schedule requested an absent (task, trip) identifier')
        return found

    def tokens(self,i):
        return self.input_ids[self.offsets[i]:self.offsets[i+1]]


@dataclass
class ScheduledBatch:
    schedule: np.ndarray
    examples: list
    task_counts: dict
    target_tokens: int
    context_tokens: int
    token_boundary_sha256: str


class JointTrainPacket:
    def __init__(self,path,digest,*,evidence=None):
        self.root=owned(path)
        self.evidence=evidence if evidence is not None else Evidence()
        e=self.evidence
        e.check(self.root/'run.json',digest)
        r=json.loads((self.root/'run.json').read_text())
        if (r.get('kind')!='stage4_pilot10_train_packet' or r.get('status')!='completed'
                or r.get('only_train') is not True or r.get('test_dispatch_allowed') is not False
                or tuple(r['task_order'])!=ALL_TASKS or set(r['arms'])!=set(ARMS)
                or set(r['training_packets'])!=set(ALL_TASKS) or r['seed']!=42):
            raise ValueError('Own completed seven-task TRAIN packet required')
        module=ROOT/'src/htp_reproduction/stage4_pilot10_train_packet.py'
        verify_code(r,e,paths=code_paths(module))
        self.record,self.digest=r,digest
        task_files={f'{t}/{field}.npy' for t in ALL_TASKS for field in PACKET_FIELDS}
        schedules={f'schedule/{a}.npy' for a in ARMS}
        tokenizer={str(p.relative_to(self.root)) for p in (self.root/'tokenizer').iterdir() if p.is_file()}
        inventory=task_files|schedules|tokenizer|{'shared_vocabulary.json'}
        observed={str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file() and p!=self.root/'run.json'}
        if not tokenizer or observed!=inventory or set(r['output_sha256'])!=inventory:
            raise ValueError('Packet inventory includes missing/unapproved bytes')
        for name,d in r['output_sha256'].items():
            path=self.root/name
            if path.resolve()!=path:
                raise ValueError('Packet members must be regular located files')
            e.check(path,d)
        self.tasks=[PackedTask(self.root/t,r['training_packets'][t],r['vocabulary_size'],
                               r['context_capacity'],r['eos_token_id']) for t in ALL_TASKS]
        self.schedules={}
        for arm in ARMS:
            seq=np.load(self.root/'schedule'/(arm+'.npy'),allow_pickle=False,mmap_mode='r')
            meta=r['arms'][arm]
            if (seq.dtype!=SCHEDULE_DTYPE or seq.shape!=(meta['epochs'],meta['examples_per_epoch'])
                    or np.any(seq['task_index']>=len(ALL_TASKS)) or np.any(seq['traj_id']<0)
                    or not 0<meta['effective_batch']):
                raise ValueError('Scheduled packet row count or identifier changed')
            self.schedules[arm]=seq

    def batch(self,arm,epoch,start,*,materialize=True):
        seq=self.schedules[arm]
        meta=self.record['arms'][arm]
        size=meta['effective_batch']
        if type(epoch) is not int or not 0<=epoch<len(seq) or start%size or not 0<=start<seq.shape[1]:
            raise ValueError('Invalid physical optimizer update position')
        selected=seq[epoch,start:start+size]
        digest=hashlib.sha256(selected.tobytes())
        examples=[]
        target=context=0
        counters={t:0 for t in ALL_TASKS}
        for slot,trip in selected.tolist():
            task=self.tasks[slot]
            i=task.locate(trip)
            value=task.tokens(i)
            boundary=int(task.prefix_tokens[i])
            counters[ALL_TASKS[slot]]+=1
            context+=len(value)
            target+=len(value)-boundary
            digest.update(np.asarray([len(value),boundary],dtype='<i8').tobytes())
            digest.update(value.tobytes())
            if materialize:
                ids=value.tolist()
                examples.append(dict(input_ids=ids,attention_mask=[1]*len(ids),
                                     labels=[-100]*boundary+ids[boundary:]))
        return ScheduledBatch(selected,examples,counters,target,context,digest.hexdigest())

    def batches(self,arm,epoch,*,materialize=True):
        seq=self.schedules[arm]
        size=self.record['arms'][arm]['effective_batch']
        for offset in range(0,seq.shape[1],size):
            yield self.batch(arm,epoch,offset,materialize=materialize)
