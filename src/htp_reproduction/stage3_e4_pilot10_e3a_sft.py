"""Run matched E3-a E4 SFT using the shared semantic objectives and optimizer."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_core import CONFIG
from .stage2_text import shared_special_tokens
from .stage3_e2_pilot10_route_sft import bind_base
from . import stage3_e4_pilot10_e3a_packet as packet
from .stage3_e4_pilot10_student_inputs import ARMS, LOSS_WEIGHTS, checked, require
from .stage3_e4_pilot10_student_sft import TrainData, fit
from .stage3_e4_start_pilot10_data import SEED
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_train_stream import PackedTask

KIND = 'stage3_e4_pilot10_e3a_student_sft'


class UnderstandingRows:
    """Flatten distinct supervised U tasks without merging repeated trip IDs."""

    def __init__(self, tasks):
        self.tasks = tasks
        self.ends = np.cumsum([len(task.ids) for task in tasks])
        self.starts = np.r_[0,self.ends[:-1]]
        for field in ('ids','prefix_tokens','context_tokens','target_tokens'):
            setattr(self, field, np.concatenate([getattr(task,field) for task in tasks]))

    def tokens(self, index):
        slot = int(np.searchsorted(self.ends,index,side='right'))
        return self.tasks[slot].tokens(index-self.starts[slot])


class E3aTrainData(TrainData):
    def __init__(self, a, e):
        r = checked(a.packet/'run.json', a.packet_sha256, e)
        require(r, dict(kind=packet.KIND,status='completed',variant=packet.VARIANT,seed=SEED,policy=POLICY,
                        data_fraction=.1,only_train=True,test_dispatch_allowed=False,arms=list(ARMS),
                        shared_tasks=list(packet.TASKS),excluded_evaluation_tasks=list(packet.EVAL_EXCLUDED)))
        verify_code(r, e, sources=code_paths(packet.__file__))
        known = set(r['output_sha256'])
        visible = {str(p.relative_to(a.packet)) for p in a.packet.rglob('*')
                   if p.is_file() and p != a.packet/'run.json'}
        if visible != known:
            raise ValueError('Missing or additional E4 packet files')
        for name,digest in r['output_sha256'].items():
            p = a.packet/name
            if p.resolve() != p or not p.is_relative_to(a.packet):
                raise ValueError('Packet path escaped artifact')
            if name != 'weak_train.npz':
                e.check(p,digest)
        self.record = r
        self.tok = AutoTokenizer.from_pretrained(a.packet/'tokenizer',local_files_only=True,trust_remote_code=False)
        self.vocab = e.record(a.packet/'shared_vocabulary.json')
        if (self.vocab['added_tokens'] != shared_special_tokens(r['num_roads'])
                or self.tok.convert_tokens_to_ids(self.vocab['added_tokens']) != self.vocab['added_ids']
                or len(self.tok) != r['vocabulary_size'] or self.tok.eos_token_id != r['eos_token_id']
                or self.tok.pad_token_id != r['pad_token_id']):
            raise ValueError('Student tokenizer differs from the verified E3-a vocabulary')
        with np.load(a.packet/'alignment.npz',allow_pickle=False) as z:
            self.aligned = {k:z[k] for k in z.files}
        self.tasks = [PackedTask(a.packet/name,r['training_packets'][name],r['vocabulary_size'],
                                 r['context_capacity'],r['eos_token_id']) for name in packet.TASKS]
        self.g = self.tasks[0]
        self.u = UnderstandingRows(self.tasks[1:])
        self.n, self.n_total = len(self.g.ids), len(self.g.ids)+len(self.u.ids)
        if (not np.array_equal(self.aligned['traj_ids'],self.g.ids)
                or not np.array_equal(self.aligned['prefix_lengths'],self.g.prefix_tokens)
                or not np.array_equal(self.aligned['target_lengths'],self.g.target_tokens)
                or not np.all(self.u.target_tokens == 2)):
            raise ValueError('Teacher, generation, or understanding token boundaries differ')
        self.road_counts = np.diff(self.aligned['offsets'])
        self.classes = len(r['weak']['class_ids'])
        self.weak_field = r['weak']['field']
        self.weak = None
        if a.arm == 'distill_weak' and a.mode != 'preflight':
            e.check(a.packet/'weak_train.npz',r['output_sha256']['weak_train.npz'])
            with np.load(a.packet/'weak_train.npz',allow_pickle=False) as z:
                if (not np.array_equal(z['traj_ids'],self.g.ids)
                        or z['class_ids'].tolist() != r['weak']['class_ids']
                        or np.bincount(z['label_indices']).tolist() != r['weak']['train_counts']):
                    raise ValueError('Weak source differs from verified TRAIN labels')
                self.weak = z['label_indices']
        self.features,self.feature_rows,self.feature_offsets = None,None,None
        if a.features is not None:
            self.bind_features(a,r,e)
        self.schedule = np.load(a.packet/'schedule.npy',allow_pickle=False,mmap_mode='r')
        self.ledger = np.load(a.packet/'steps.npy',allow_pickle=False,mmap_mode='r')
        self.check_plan()

    def engineering_indices(self):
        g = np.sort(np.argsort(-self.road_counts,kind='stable')[:2])
        if self.features is not None and not np.array_equal(g,self.feature_rows):
            raise ValueError('Engineering must reuse both actual long-route teacher identities')
        understanding = [self.n+start+int(np.argmax(task.context_tokens))
                         for start, task in zip(self.u.starts,self.u.tasks,strict=True)]
        return np.r_[g,understanding]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('preflight','engineering','full'),required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--gpu',type=int)
    p.add_argument('--features',type=Path)
    p.add_argument('--features-sha256')
    p.add_argument('--packet',type=Path,required=True)
    p.add_argument('--packet-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    gpu = a.mode == 'full'
    teach = a.arm != 'baseline' and a.mode != 'preflight'
    if ((a.gpu is None) == gpu or (gpu and a.gpu < 0)
            or os.environ.get('CUDA_VISIBLE_DEVICES') != (str(a.gpu) if gpu else '')
            or teach != (a.features is not None) or teach != bool(a.features_sha256)):
        p.error('Use empty CUDA for CPU, one physical GPU for full, and frozen teacher for active distillation')
    a.packet,a.output = owned(a.packet),owned(a.output)
    if a.features is not None:
        a.features = owned(a.features)
    torch.set_num_threads(2 if gpu else 1)
    git = revision()
    hashes = {name:sha256(ROOT/name) for name in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    began = time.monotonic()
    e = Evidence()
    r = dict(kind=KIND,status='running',variant=packet.VARIANT,seed=SEED,policy=POLICY,data_fraction=.1,
             mode=a.mode,arm=a.arm,gpu=a.gpu,git_revision=git,source_code_sha256=hashes,device='cpu',
             packet=str(a.packet),packet_sha256=a.packet_sha256,output=str(a.output),
             features=str(a.features) if a.features else None,features_sha256=a.features_sha256,
             training_config=CONFIG,loss_weights=LOSS_WEIGHTS[a.arm],test_dispatch_allowed=False,
             type_evaluation_allowed=False,counts_for_formal_comparison=False,
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json',r)
    clock = None
    try:
        data = E3aTrainData(a,e)
        r.update(city=data.record['city'],planned_updates=data.record['planned_updates'],
                 planned_epochs=len(data.schedule),vocabulary_size=len(data.tok),
                 shared_task_budget=data.record['training_packets'],
                 validated_schedule_sha256=data.record['output_sha256']['schedule.npy'],
                 weak_labels_opened=data.weak is not None,teacher_features_opened=data.features is not None)
        if gpu:
            r['base_model_files_sha256'] = bind_base(e)
            with claim_gpus([a.gpu]),sdpa_kernel(SDPBackend.MATH):
                r['launch_idle_recheck'] = idle_unreserved(a.gpu)
                torch.cuda.set_device(0)
                r['device'] = torch.cuda.get_device_name(0)
                clock = time.monotonic()
                fit(a,r,data,torch.device('cuda:0'))
                torch.cuda.synchronize()
        elif a.mode == 'engineering':
            fit(a,r,data,torch.device('cpu'))
        e.recheck()
        if any(sha256(ROOT/name) != h for name,h in hashes.items()):
            raise ValueError('E4 student source changed')
        r.update(status='completed',source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                 elapsed_seconds=time.monotonic()-began,
                 gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json',r)


if __name__ == '__main__':
    main()
