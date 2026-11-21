"""Train fixed-10% E3 SFT from verified task artifacts on the GPU host."""
import argparse
from collections import OrderedDict
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_corpus_snapshot import CITIES, VARIANTS, KINDS, inspect_task
from .stage2_pilot10_sft_data import VerifiedPilot10TaskDataset, engineering_groups, training_token_accounting
from .stage2_pilot10_sft_run import BASE_MODEL, CONTRACT_KEYS, SOURCES as TRAIN_SOURCES
from .stage2_pilot10_sft_run import check_engineering_record, engineering, fit_full
from .stage2_pilot10_task_corpus import TASKS, verify_code
from .stage2_sft_core import CONFIG, adapter_state, build_model, make_optimizer, restore_checkpoint, train_update
from .stage2_sft_data import full_epoch_update_indices
from .stage2_sft_run import index_digest, update_budget
from .stage2_text import TaskCollator, shared_special_tokens

HERE = Path(__file__).resolve()
SOURCES = sorted(set(TRAIN_SOURCES + [
    str(HERE.relative_to(ROOT)),
    'src/htp_reproduction/stage2_pilot10_corpus_snapshot.py',
    'src/htp_reproduction/diagnose_pilot10_sft_replay.py',
]))
REFERENCE = ROOT/'artifacts/diagnostics/stage2_chengdu_e3c_activation_inputs_3090s_seed42_attempt1/inputs.json'
REFERENCE_SHA = '8d389dbf4bb74f282c79f5a3ac3ca15baeedc81c83d97532c0f130a815469c27'
LIMIT = ROOT/'artifacts'


def utc():
    return datetime.now(timezone.utc).isoformat()


def owned(path):
    path = path.resolve()
    if not path.is_relative_to(LIMIT) or path == LIMIT:
        raise ValueError('A dedicated artifact path is required')
    return path


class PortableTrainDataset(VerifiedPilot10TaskDataset):
    """Bind the inherited shard reader to newly SHA-checked local token files."""
    def __init__(self, corpus, ids):
        self.corpus = corpus
        self.split = 'train'
        self.shards = corpus.record['splits']['train']['shards']
        self.ends = np.cumsum([s['rows'] for s in self.shards]).tolist()
        self.cache = OrderedDict()
        self.cache_shards = len(self.shards)
        fields = ('traj_id', 'prefix_tokens', 'target_tokens')
        columns = {field: [] for field in fields}
        for shard in self.shards:
            corpus.evidence.check(shard['path'], shard['sha256'])
            table = pq.read_table(shard['path'], columns=list(fields))
            if table.num_rows != shard['rows']:
                raise ValueError('Shard boundary changed during dataset open')
            for field in fields:
                columns[field].append(table[field].to_numpy())
        self.canonical_ids, self.prefix_tokens, self.target_tokens = (
            np.concatenate(columns[field]).astype(np.int64, copy=False) for field in fields
        )
        self.physical_ids = self.canonical_ids.copy()
        self.canonical_to_physical = np.arange(len(ids), dtype=np.int64)
        if not np.array_equal(self.canonical_ids, ids) or self.ends[-1] != len(ids):
            raise ValueError('TRAIN canonical identity/order differs')
        self.order_evidence = dict(policy='Fixed pilot manifest sorted traj_id before seed42+epoch permutation',
            rows=len(self), canonical_traj_ids_sha256=index_digest(self.canonical_ids),
            canonical_to_physical_sha256=index_digest(self.canonical_to_physical),
            prefix_tokens_sha256=index_digest(self.prefix_tokens), target_tokens_sha256=index_digest(self.target_tokens))


def contract_for(record):
    return {k: record[k] for k in CONTRACT_KEYS+['sdpa_backend','transfer_manifest_sha256']}


def certified_train_inputs(args, record):
    evidence = Evidence()
    manifest = owned(args.snapshot)
    evidence.check(manifest, args.snapshot_sha256)
    transfer = json.loads(manifest.read_bytes())
    if transfer['kind'] != KINDS:
        raise ValueError('A certified two-city task inventory is required')
    if not re.fullmatch(r'[0-9a-f]{40}', transfer['git_revision']):
        raise ValueError('Invalid inventory producer Git')
    files = {}
    task = inspect_task(files, evidence, args.city, args.variant, args.task)
    key = (args.city,args.variant,args.task)
    expected = [x for x in transfer['tasks'] if (x['city'],x['variant'],x['task']) == key]
    if expected != [task] or any(transfer['files'].get(n) != h for n,h in files.items()):
        raise ValueError('Local task evidence differs from transferred manifest')
    for n,h in files.items():
        path=ROOT/n
        if str(path) not in evidence.hashes:
            evidence.hashes[str(path)] = h  # inspect_task has freshly streamed each file SHA
        elif evidence.hashes[str(path)] != h:
            raise ValueError('Task identity changed while checking provenance')
    path = ROOT/task['corpus']
    source = evidence.record(path/'run.json')
    verification = ROOT/task['terminal']
    if sha256(path/'run.json') != files[str(path.relative_to(ROOT)/'run.json')]:
        raise ValueError('Task producer changed after SHA check')
    population = Path(source['population_manifest'])
    corpus = SimpleNamespace(path=path, record=source, evidence=evidence, source=dict(
        cfg=dict(num_roads=source['num_roads']),
        ids={split:np.load(population/f'{split}_traj_ids.npy',allow_pickle=False)
             for split in ('train','validation')}))
    dataset = PortableTrainDataset(corpus, corpus.source['ids']['train'])
    tokenizer = AutoTokenizer.from_pretrained(path/'tokenizer',local_files_only=True,trust_remote_code=False)
    vocabulary = json.loads((path/'shared_vocabulary.json').read_text())
    if (vocabulary['added_tokens'] != shared_special_tokens(source['num_roads'])
            or len(tokenizer) != vocabulary['vocabulary_size']
            or tokenizer.convert_tokens_to_ids(vocabulary['added_tokens']) != vocabulary['added_ids']
            or tokenizer.pad_token_id is None):
        raise ValueError('Shared task tokenizer layout differs')
    evidence.check(REFERENCE,REFERENCE_SHA)
    reference = json.loads(REFERENCE.read_bytes())['checkpoint_contract']
    if str(BASE_MODEL.resolve()) != source['tokenizer_base'] or str(BASE_MODEL) != reference['base_model']:
        raise ValueError('Fixed Qwen3 base path required')
    base_files = reference['base_model_files_sha256']
    actual = {p.name for p in BASE_MODEL.iterdir()
              if p.is_file() and p.suffix in {'.json','.safetensors','.txt','.model'}}
    if actual != set(base_files):
        raise ValueError('Original fixed Qwen3 file inventory required')
    for name,digest in base_files.items():
        evidence.check(BASE_MODEL/name,digest)
    ledger = training_token_accounting(dataset,args.task)
    train = task['split_totals']['train']
    if (ledger['per_epoch_supervised_tokens'] != train['supervised_tokens']
            or ledger['per_epoch_unpadded_context_tokens'] != train['context_tokens']):
        raise ValueError('TRAIN budget does not match verified shard totals')
    record.update(corpus=str(path),verification=str(verification),tokenizer_run=source['tokenizer_run'],
        population_manifest=str(population),encoded=source['encoded_artifact'],
        matching=source['matching_path'],labels=source['labels_artifact'],
        model_provenance=source['model_provenance'],config=CONFIG.copy(),budget=update_budget(len(dataset)),
        data_order=dataset.order_evidence,training_token_accounting=ledger,
        source_task_run_sha256=files[str(path.relative_to(ROOT)/'run.json')],source_task_git=task['corpus_git'],
        terminal_verification_sha256=files[task['terminal']],base_model=str(BASE_MODEL),base_model_files_sha256=base_files,
        selected_train_rows=len(dataset),task_counts=source['counts'],transfer_manifest=str(manifest),
        transfer_manifest_sha256=args.snapshot_sha256,
        task_transfer=dict(producer_git=transfer['git_revision'],task=task),
        vocabulary={k:v for k,v in vocabulary.items() if k not in {'added_tokens','added_ids'}},
        source_sha256=evidence.hashes.copy(),
        initialization='Fresh seed42 BF16 Qwen3 with FP32 LoRA and added tokens',
        source_authentication='Historical independent task certificate plus freshly SHA checked task files and canonical IDs')
    return corpus,dataset,tokenizer,vocabulary


def preflight(args, record, corpus, dataset, tokenizer):
    collator = TaskCollator(tokenizer.pad_token_id)
    boundaries = sorted({max(0,end-1) for end in dataset.ends} |
                        {end for end in dataset.ends if end<len(dataset)} | {0})
    for index in boundaries:
        row=dataset[index]
        if (collator([row])['input_ids'].shape[1] != len(row['input_ids'])
                or dataset.trip_id(index) != int(dataset.canonical_ids[index])):
            raise ValueError('Task shard boundary failed to collate exactly')
    epochs=[]
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(dataset),epoch=epoch))
        order=np.array([i for group in groups for i in group])
        if not np.array_equal(np.sort(order), np.arange(len(dataset))):
            raise ValueError('Epoch does not cover all TRAIN exactly once')
        epochs.append(dict(epoch=epoch+1,rows=len(order),updates=len(groups),tail=len(groups[-1]),
            index_sha256=index_digest(order),traj_ids_sha256=index_digest(dataset.canonical_ids[order])))
    record.update(reader_boundary_positions=len(boundaries),complete_epoch_samplers=epochs,
        engineering_shapes=[dict(samples=len(group),
            max_context=int((dataset.prefix_tokens+dataset.target_tokens)[group].max()),
            max_target=int(dataset.target_tokens[group].max())) for group in engineering_groups(dataset)])


def bind_engineering(path,record,evidence):
    path=owned(path)
    previous=evidence.record(path/'run.json')
    check_engineering_record(previous,record)
    if (contract_for(previous)!=contract_for(record)
            or previous['experiment_id']!=path.name or previous['output']!=str(path)):
        raise ValueError('Backend or task input differs from passed engineering')
    verify_code(previous,evidence,SOURCES)
    if Path(previous['adapter']).resolve()!=path/'adapter':
        raise ValueError('Engineering adapter path differs')
    for name,digest in previous['adapter_sha256'].items():
        file=(path/'adapter'/name).resolve()
        if not file.is_relative_to(path/'adapter'):
            raise ValueError('Unexpected engineering adapter artifact')
        evidence.check(file,digest)
    record['engineering_gate']=dict(path=str(path),passed=True,run_sha256=evidence.hashes[str(path/'run.json')],
        initialization='Fresh seed42 full run, independent of engineering weights')


def fit(args, record, corpus, dataset, tokenizer, vocabulary):
    if args.mode=='full':
        bind_engineering(args.engineering_run,record,corpus.evidence)
    contract=contract_for(record)
    record['launch_idle_recheck']=idle_unreserved(args.gpu)
    device=torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    record['gpu_started_utc']=utc()
    record['_gpu_clock']=time.monotonic()
    record['numerical_environment']=dict(torch=torch.__version__,cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device),capability=list(torch.cuda.get_device_capability(device)),
        flash=torch.backends.cuda.flash_sdp_enabled(),math=torch.backends.cuda.math_sdp_enabled(),
        efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),cudnn=torch.backends.cuda.cudnn_sdp_enabled())
    model,record['model']=build_model(BASE_MODEL,vocabulary,device)
    optimizer,scheduler=make_optimizer(model,record['budget']['total_updates'])
    collator=TaskCollator(tokenizer.pad_token_id)
    dump_json(args.output/'run.json',record)
    if args.mode=='engineering':
        checkpoint,rows,second,expected=engineering(model,optimizer,scheduler,dataset,collator,device,args.output,contract,record)
        dump_json(args.output/'run.json',record)
        del model,optimizer,scheduler
        gc.collect()
        torch.cuda.empty_cache()
        model,_=build_model(BASE_MODEL,vocabulary,device)
        optimizer,scheduler=make_optimizer(model,record['budget']['total_updates'])
        progress=restore_checkpoint(checkpoint,model,optimizer,scheduler,contract=contract)
        if progress!=dict(global_step=1,mode='engineering'):
            raise ValueError('Wrong engineering checkpoint progress')
        replay=train_update(model,optimizer,scheduler,rows,collator,device)
        actual=adapter_state(model)
        if set(actual)!=set(expected):
            raise ValueError('Replay differs in adapter keys')
        max_diff=max(float((actual[k]-expected[k]).abs().max()) for k in expected)
        mismatch=sum(not torch.allclose(actual[k],expected[k],rtol=2e-4,atol=2e-6) for k in expected)
        loss_ok=math.isclose(replay['loss'],second['loss'],rel_tol=2e-4,abs_tol=2e-4)
        passed=mismatch==0 and loss_ok
        record['checkpoint_replay']=dict(passed=passed, metrics=replay,
            max_parameter_difference=max_diff, checked_adapter_tensors=len(expected),
            violating_tensors=mismatch,rtol=2e-4,atol=2e-6,optimizer_scheduler_rng_restored=True)
        record.update(optimizer_steps=2,physical_optimizer_updates=3,engineering_only=True,
            all_selected_training_completed=False)
        if not passed:
            raise ValueError('Pilot10 engineering checkpoint replay exceeded original tolerance')
    else:
        fit_full(model,optimizer,scheduler,dataset,collator,device,args.output,contract,record)
    final=args.output/'adapter'
    model.save_pretrained(final,safe_serialization=True,save_embedding_layers=False)
    tokenizer.save_pretrained(final)
    dump_json(final/'shared_vocabulary.json',vocabulary)
    record['adapter_sha256']={str(f.relative_to(final)):sha256(f) for f in final.rglob('*') if f.is_file()}
    record.update(adapter=str(final),peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city',choices=CITIES,required=True)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--mode',choices=('preflight','engineering','full'),required=True)
    parser.add_argument('--sdpa-backend',choices=('default','math'),required=True)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--snapshot-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--engineering-run',type=Path)
    args=parser.parse_args()
    if not re.fullmatch(r'[0-9a-f]{64}',args.snapshot_sha256):
        parser.error('Expected a lowercase SHA256')
    cpu=args.mode=='preflight'
    if (cpu and (args.gpu is not None or os.environ.get('CUDA_VISIBLE_DEVICES')!='')
            or not cpu and (args.gpu is None or args.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu))):
        parser.error('Explicit matching CUDA visibility required')
    if (args.mode=='full')!=(args.engineering_run is not None):
        parser.error('Full mode requires its own matching engineering receipt')
    torch.set_num_threads(1 if cpu else 2)
    args.output=owned(args.output)
    git=revision()
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    record=dict(kind={'preflight':'stage2_pilot10_portable_sft_preflight',
        'engineering':'stage2_pilot10_sft_engineering','full':'stage2_pilot10_sft'}[args.mode],
        execution_variant='portable_certified_task_corpus',status='running',experiment_id=args.output.name,
        host=socket.gethostname(),mode=args.mode,city=args.city,variant=args.variant,task=args.task,
        output=str(args.output),gpu=args.gpu,seed=42,population_policy=POLICY,data_fraction=.1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        actual_budget_matched=False,sdpa_backend=args.sdpa_backend,git_revision=git,
        source_code_sha256={name:sha256(ROOT/name) for name in SOURCES},started_utc=utc(),
        command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(args.output/'run.json',record)
    try:
        corpus,dataset,tokenizer,vocabulary=certified_train_inputs(args,record)
        if cpu:
            preflight(args,record,corpus,dataset,tokenizer)
        else:
            backend=sdpa_kernel(SDPBackend.MATH) if args.sdpa_backend=='math' else nullcontext()
            with claim_gpus([args.gpu]),backend:
                fit(args,record,corpus,dataset,tokenizer,vocabulary)
        corpus.evidence.recheck()
        if any(sha256(ROOT/n)!=h for n,h in record['source_code_sha256'].items()):
            raise ValueError('Training code changed while running')
        record['status']='completed'
    except BaseException:
        record.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        gpu_clock=record.pop('_gpu_clock',None)
        record.update(finished_utc=utc(),elapsed_seconds=time.monotonic()-started,
            gpu_hours=0 if gpu_clock is None else (time.monotonic()-gpu_clock)/3600)
        dump_json(args.output/'run.json',record)


if __name__=='__main__':
    main()
