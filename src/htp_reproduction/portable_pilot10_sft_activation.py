"""Move the reviewed pilot10 activation inputs, then replay on an idle GPU."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import sha256 as sha256_bytes
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_activation import SOURCES, trace_probe, validate_review, verify_predecessors
from .diagnose_pilot10_sft_replay import idle_unreserved, verify_stop
from .gpu_guard import claim_gpus
from .stage2_pilot10_sft_data import engineering_groups
from .stage2_pilot10_sft_run import BASE_MODEL, authenticate
from .stage2_sft_core import answer_loss, build_model, make_optimizer
from .stage2_sft_run import index_digest
from .stage2_text import TaskCollator
from .stage3_e5_pilot10_cost import cpu_slot

ENTRY = str(Path(__file__).resolve().relative_to(ROOT))
SOURCE_PATHS = sorted(set(SOURCES + [ENTRY]))
KIND = 'pilot10_sft_portable_activation_inputs'


def now():
    return datetime.now(timezone.utc).isoformat()


def path_in_artifacts(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT/'artifacts/diagnostics'):
        raise ValueError('A dedicated diagnostics output is required')
    return path


def fingerprints():
    return {name: sha256(ROOT/name) for name in SOURCE_PATHS}


def export_inputs(args, record):
    review = json.loads(args.review.read_text())
    failed = Path(review['failed_run'])
    historical_output = Path(review['output'])
    hashes = fingerprints()
    validate_review(review, historical_output, failed, {n: hashes[n] for n in SOURCES})
    predecessor = verify_predecessors(review, failed, historical_output)
    source = json.loads((failed/'run.json').read_text())
    if (source.get('status') != 'failed'
            or 'checkpoint replay changed adapter/token parameters' not in source.get('error', '')):
        raise ValueError('Expected original pilot10 replay failure')
    stop = json.loads(Path(review['stopped_queue_audit']).read_text())
    verify_stop(stop, source, review)
    argv = source['command']
    kwargs = {}
    for name in ('city','variant','task','tokenizer','manifest','encoded','corpus','verification','matching','labels'):
        flag = '--'+name
        value = argv[argv.index(flag)+1] if flag in argv else None
        kwargs[name] = Path(value) if value is not None and name not in ('city','variant','task') else value
    current = source.copy()
    corpus,dataset,tokenizer,vocabulary,_,contract = authenticate(
        SimpleNamespace(**kwargs, mode='engineering', engineering_run=None),current)
    old = json.loads((failed/'checkpoints/update_000001/checkpoint.json').read_text())
    if old['contract'] != contract or old['state_sha256'] != review['failed_state_sha256']:
        raise ValueError('Original step1 checkpoint contract differs')
    groups = engineering_groups(dataset)
    ids = [[int(dataset.canonical_ids[i]) for i in group] for group in groups]
    observed = [dict(samples=len(g), index_sha256=index_digest(g), traj_ids_sha256=index_digest(t))
        for g,t in zip(groups,ids,strict=True)]
    if observed != source['engineering_selection']['groups']:
        raise ValueError('Selected ordered training examples differ')
    rows = [[dataset[i] for i in group] for group in groups]
    corpus.evidence.recheck()
    verify_stop(stop, source, review)
    if hashes != fingerprints() or sha256(failed/'run.json') != review['failed_run_sha256']:
        raise ValueError('Source changed during export')
    inputs = args.output/'inputs.json'
    dump_json(inputs,dict(kind=KIND, source_code_sha256=hashes, producer_git=record['git_revision'],
        review_sha256=sha256(args.review), source_gpu_host='4090s', failed_run_sha256=review['failed_run_sha256'],
        failed_state_sha256=review['failed_state_sha256'], predecessor_binding=predecessor,
        checkpoint_contract=contract, sample_ids=ids, indices=groups, rows=rows, selection=observed,
        model=source['model'], vocabulary=vocabulary, pad_token_id=tokenizer.pad_token_id))
    record.update(input_sha256=sha256(inputs), selection=observed, seed=42, device='cpu',
        source_review_sha256=sha256(args.review), test_dispatch_allowed=False)


def verify_producer(payload, consumer_hashes):
    producer_git = payload['producer_git']
    producer_hashes = payload['source_code_sha256']
    if (payload['kind'] != KIND or not re.fullmatch(r'[0-9a-f]{40}', producer_git)
            or set(producer_hashes) != set(consumer_hashes)):
        raise ValueError('Unexpected bundle provenance')
    subprocess.run(['git', 'merge-base', '--is-ancestor', producer_git, 'HEAD'], cwd=ROOT, check=True)
    producer_entry = subprocess.check_output(['git', 'show', f'{producer_git}:{ENTRY}'], cwd=ROOT)
    if sha256_bytes(producer_entry).hexdigest() != producer_hashes[ENTRY]:
        raise ValueError('Bundled exporter source does not match its Git revision')
    if any(consumer_hashes[name] != producer_hashes[name] for name in SOURCES):
        raise ValueError('Shared producer and consumer code differ')


def run_probe(args, record):
    if sha256(args.inputs) != args.inputs_sha256:
        raise ValueError('Transferred inputs do not match the producer SHA')
    payload = json.loads(args.inputs.read_text())
    hashes = fingerprints()
    verify_producer(payload, hashes)
    contract = payload['checkpoint_contract']
    rows,ids,groups = (payload[k] for k in ('rows','sample_ids','indices'))
    selection = [dict(samples=len(g), index_sha256=index_digest(g), traj_ids_sha256=index_digest(t))
        for g,t in zip(groups,ids,strict=True)]
    if selection != payload['selection'] or [len(g) for g in rows] != [64,64]:
        raise ValueError('Original complete ordered update groups required')
    files = {p.name:sha256(p) for p in BASE_MODEL.iterdir()
        if p.is_file() and p.suffix in {'.json','.safetensors','.txt','.model'}}
    if files != contract['base_model_files_sha256']:
        raise ValueError('Qwen base model bytes do not match the original experiment')
    record.update(input_sha256=args.inputs_sha256, producer_git=payload['producer_git'],
        source_code_sha256=hashes, sdpa_backend=args.sdpa_backend,
        predecessor_binding=payload['predecessor_binding'], source_failed_run_sha256=payload['failed_run_sha256'],
        original_framework_configuration=contract['config'], sample_selection=selection,
        train_population=contract['budget'].get('samples',51653), original_optimizer_budget=contract['budget'],
        limitation='New GPU host. Historical train/model/receipt chain authenticated by CPU export on 4090s. '
                   '3090s verifies bundle/code/model and independently performs the same two-update replay.',
        original_failure_root_cause_established=False, sft_release_allowed=False, test_dispatch_allowed=False)
    record['cuda_before_allocation_idle'] = idle_unreserved(args.gpu)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    record['gpu_started_utc'] = now()
    started = time.monotonic()
    record['numerical_environment'] = dict(torch=torch.__version__,cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),gpu_name=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        sdpa_flash=torch.backends.cuda.flash_sdp_enabled(),sdpa_math=torch.backends.cuda.math_sdp_enabled(),
        sdpa_mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
        sdpa_cudnn=torch.backends.cuda.cudnn_sdp_enabled(),
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),cpu_threads=torch.get_num_threads())

    def factory():
        model, details = build_model(BASE_MODEL,payload['vocabulary'],device)
        if details != payload['model']:
            raise ValueError('Model parameter layout differs')
        optimizer,scheduler = make_optimizer(model,contract['budget']['total_updates'])
        return model,optimizer,scheduler

    collator = TaskCollator(payload['pad_token_id'])

    def eval_check(model):
        model.eval()
        batch = {k:v.to(device) for k,v in collator(rows[0][:2]).items()}
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            dense = float(model(**batch,use_cache=False).loss)
            sparse = float(answer_loss(model,batch,update_target_tokens=int((batch['labels']!=-100).sum())))
        match = math.isclose(dense,sparse,rel_tol=2e-4,abs_tol=2e-4)
        if not match:
            raise ValueError('Dense and answer-only losses differ')
        return dict(dense=dense,answer_only=sparse,within_original_tolerance=match)

    try:
        trace_probe(factory,rows,collator,device,args.output,contract,record,sample_ids=ids,eval_check=eval_check)
        if hashes != fingerprints() or sha256(args.inputs) != args.inputs_sha256:
            raise ValueError('Inputs or code changed during replay')
    finally:
        record['gpu_seconds'] = time.monotonic()-started
        record['gpu_hours'] = record['gpu_seconds']/3600


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('export','replay'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--review',type=Path)
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--inputs-sha256')
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--sdpa-backend', choices=('default', 'math'), default='default')
    args = parser.parse_args()
    args.output = path_in_artifacts(args.output)
    threads = 1 if args.mode == 'export' else 2
    expected_cuda = '' if args.mode == 'export' else str(args.gpu)
    if any(os.environ.get(n) != str(threads) for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        parser.error('Explicit matching CPU thread limits required')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != expected_cuda:
        parser.error('Explicit CUDA_VISIBLE_DEVICES required')
    if args.mode == 'export' and (not args.review or args.sdpa_backend != 'default'):
        parser.error('Export requires the existing review and does not run SDPA')
    if args.mode == 'replay' and (args.gpu is None or args.gpu < 0 or not args.inputs or not args.inputs_sha256):
        parser.error('Replay requires a GPU, the exported inputs, and their SHA')
    torch.set_num_threads(threads)
    rev = revision()
    gpus = [] if args.mode == 'export' else [args.gpu]
    with claim_gpus(gpus), cpu_slot():
        if gpus:
            idle_unreserved(args.gpu)
        args.output.mkdir(parents=True,exist_ok=False)
        start = time.monotonic()
        record = dict(kind=KIND+'_'+args.mode,status='running',host=socket.gethostname(),git_revision=rev,
            command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]],started_utc=now(),
            seed=42,gpu=args.gpu,gpu_hours=0,formal_hypothesis_result=False,
            test_dispatch_allowed=False,sft_release_allowed=False)
        dump_json(args.output/'run.json',record)
        try:
            if args.mode == 'export':
                export_inputs(args, record)
            else:
                backend = sdpa_kernel(SDPBackend.MATH) if args.sdpa_backend == 'math' else nullcontext()
                with backend:
                    run_probe(args, record)
            record['status'] = 'completed'
        except BaseException:
            record.update(status='failed',error=traceback.format_exc())
            raise
        finally:
            record.update(finished_utc=now(),elapsed_seconds=time.monotonic()-start)
            dump_json(args.output/'run.json',record)


if __name__ == '__main__':
    main()
