"""Own E5 pilot10 engineering replay and CPU validation of two selected epochs.

Production two-epoch dispatch is deliberately unavailable while the original
SFT numerical gate is unresolved. No retry, resume, VAL or TEST dispatch.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import torch
from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY
from .gpu_guard import claim_gpus
from .stage3_e5_pilot10_cost import owned, cpu_slot
from .stage3_e5_pilot10_training import LAYOUTS, code_paths, no_live_output
from .stage3_e5_pilot10_task_corpus import verify_code
from .stage3_e5_pilot10_sft_preflight import authenticate as authenticate_sources, SOURCES as PREFLIGHT_SOURCES
from .stage3_e5_pilot10_sft_data import engineering_groups
from .stage2_sft_core import CONFIG, answer_loss, build_model, make_optimizer
from .stage2_sft_run import index_digest, update_budget
from .stage2_sft_data import full_epoch_update_indices
from .stage2_pilot10_sft_run import fit_full as fit_epoch_kernel
from .stage2_text import TaskCollator
from .diagnose_pilot10_sft_replay import replay_probe, idle_unreserved

SOURCES=code_paths(__file__)
INPUTS=('tokenizer','manifest','cost_run','cost_terminal','model_terminal','encoded','encoded_terminal','corpus','verification')
DATA_KEYS=('city','layout','task','seed','population_policy','data_fraction','model_provenance',
    'population_manifest','data_order','config','budget','source_task_run_sha256','terminal_verification_sha256',
    'training_token_accounting','base_model','base_model_files_sha256','selected_train_rows','task_counts',
    'vocabulary','model_terminal','encoding_terminal','selected_train_cost','full_dispatch_allowed',
    'test_dispatch_allowed','actual_budget_matched','stage2_winner_verified')
CONTRACT_KEYS=DATA_KEYS+('rule','source_code_sha256','source_sha256','preflight_gate','review')
BLOCK_REASON='Original SFT numerical gate unresolved: production two-epoch dispatch is unavailable'


def enforce_dispatch(mode):
    if mode!='engineering':raise ValueError(BLOCK_REASON)


def check_preflight(pre,current,dataset):
    if (pre.get('kind')!='stage3_e5_pilot10_sft_cpu_preflight' or pre.get('status')!='completed'
            or pre.get('device')!='cpu' or pre.get('cpu_threads')!=1
            or pre.get('training_dispatch_allowed') is not False or pre.get('sft_release_allowed') is not False):
        raise ValueError('Own completed CPU preflight required; it does not release SFT')
    for key in DATA_KEYS:
        if key not in current or pre.get(key)!=current[key]:raise ValueError('E5 preflight control differs: '+key)
    expected=[]
    for epoch in range(2):
        groups=list(full_epoch_update_indices(len(dataset),epoch=epoch));order=[i for g in groups for i in g]
        expected.append(dict(epoch=epoch+1,rows=len(order),updates=len(groups),tail=len(groups[-1]),
            index_sha256=index_digest(order),traj_id_order_sha256=index_digest(dataset.canonical_ids[order])))
    if pre.get('complete_epoch_samplers')!=expected:raise ValueError('Preflight canonical two-epoch samplers differ')


def validate_review(review,output,args,source_hashes,preflight_sha):
    bindings={k:str(owned(getattr(args,k))) for k in INPUTS}
    bindings.update({k:str(owned(getattr(args,k))) if getattr(args,k) is not None else None for k in ['matching','labels']})
    required=dict(kind='explicit_e5_pilot10_sft_engineering_review',reviewed=True,
        new_engineering_id=output.name,output=str(output),city=args.city,layout=args.layout,task=args.task,
        source_code_sha256=source_hashes,source_paths=bindings,preflight_run=str(owned(args.preflight_run)),
        preflight_run_sha256=preflight_sha,automatic_retry_allowed=False,sft_release_allowed=False,
        original_numerical_gate_resolved=False)
    if any(type(review.get(k)) is not type(v) or review.get(k)!=v for k,v in required.items()) or not review.get('review_note'):
        raise ValueError('Explicit committed own-source engineering review required; no SFT release')


def authenticate(args,record):
    corpus,dataset,tokenizer,vocabulary,base=authenticate_sources(args,record)
    evidence=corpus.evidence;root=owned(args.preflight_run);no_live_output(root)
    pre=evidence.record(root/'run.json');check_preflight(pre,record,dataset)
    if pre.get('experiment_id')!=root.name or pre.get('output')!=str(root):raise ValueError('Preflight path identity differs')
    verify_code(pre,evidence,PREFLIGHT_SOURCES)
    # The completed preflight must include all currently authenticated source evidence.
    for path,digest in record['source_sha256'].items():
        if pre.get('source_sha256',{}).get(path)!=digest:raise ValueError('Preflight source inventory differs')
    review_path=Path(args.review).resolve()
    if not review_path.is_relative_to(ROOT/'configs'):raise ValueError('Review must be committed under configs')
    review=evidence.record(review_path);pre_sha=sha256(root/'run.json')
    validate_review(review,args.output,args,record['source_code_sha256'],pre_sha)
    historical=subprocess.check_output(['git','show',record['git_revision']+':'+str(review_path.relative_to(ROOT))],cwd=ROOT)
    if hashlib.sha256(historical).hexdigest()!=sha256(review_path):raise ValueError('Review differs from committed Git')
    record.update(rule=corpus.record['rule'],preflight_gate=dict(path=str(root),run_sha256=pre_sha,passed=True),
        review=dict(path=str(review_path),sha256=sha256(review_path)),source_sha256=evidence.hashes.copy(),
        initialization='Fresh seed42 Qwen3-1.7B base/LoRA/added rows; own step1 replay only, no old weights',
        numerical_gate=BLOCK_REASON)
    contract={k:record[k] for k in CONTRACT_KEYS}
    return corpus,dataset,tokenizer,vocabulary,base,contract


def engineering(factory,dataset,collator,device,output,contract,record,*,autocast_bf16=True):
    """Persist exact-restore and replay evidence before deciding pass/fail."""
    groups=engineering_groups(dataset);rows=[[dataset[i] for i in g] for g in groups]
    record.update(engineering_only=True,all_selected_training_completed=False,
        sft_release_allowed=False,training_dispatch_allowed=False,original_failure_root_cause_established=False,
        engineering_selection=dict(rule='64 longest TRAIN contexts then64 longest TRAIN targets; canonical index ties',
            groups=[dict(samples=len(g),index_sha256=index_digest(g),traj_ids_sha256=index_digest(dataset.canonical_ids[g])) for g in groups],
            unique_trips=len(set(groups[0])|set(groups[1])),repeated_rows_between_groups=len(set(groups[0])&set(groups[1]))))
    def eval_check(model):
        batch={k:v.to(device) for k,v in collator(rows[0][:2]).items()};model.eval()
        with torch.no_grad(),torch.autocast(torch.device(device).type,dtype=torch.bfloat16,enabled=autocast_bf16):
            dense=float(model(**batch,use_cache=False).loss)
            sparse=float(answer_loss(model,batch,update_target_tokens=int((batch['labels']!=-100).sum())))
        result=dict(dense=dense,answer_only=sparse,rtol=2e-4,atol=2e-4,
            passed=math.isfinite(dense) and math.isfinite(sparse) and math.isclose(dense,sparse,rel_tol=2e-4,abs_tol=2e-4),
            all_gradient_equivalence=False)
        record['real_loss_equivalence']=result;dump_json(output/'run.json',record)
        if not result['passed']:raise ValueError('Dense/answer-only eval loss differs')
        return result
    try:
        replay_probe(factory,rows,collator,device,output,contract,record,
            autocast_bf16=autocast_bf16,eval_check=eval_check)
    finally:
        returned=[u for u in record.get('updates',[]) if u['status']=='returned']
        record['physical_optimizer_updates']=len(returned)
        record['optimizer_steps']=sum(u['label'] in ['continuous_step1','continuous_step2'] for u in returned)
        record['comparison_files_sha256']={p.name:sha256(p) for p in sorted(output.glob('*comparison.json'))}
        dump_json(output/'run.json',record)
    # Existing comparison evidence includes original tolerance, tensor IDs, shapes,
    # dtypes, byte SHA, finite checks, maximum error and violating element counts.
    passed=(record.get('immediate_restore_all_exact') is True
        and record.get('replay_adapter_within_original_tolerance') is True
        and record.get('replay_loss_within_original_tolerance') is True
        and record['physical_optimizer_updates']==3)
    record['checkpoint_replay']=dict(passed=passed,rtol=2e-4,atol=2e-6,loss_rtol=2e-4,loss_atol=2e-4)
    # Verify added rows really changed, using already saved initial/final snapshots.
    def saved_adapter(name):
        entry=record['state_files'][name];path=output/(name+'.pt')
        if entry['path']!=str(path) or sha256(path)!=entry['sha256']:raise ValueError('Saved engineering state SHA differs')
        return torch.load(path,map_location='cpu',weights_only=False)['adapter']
    initial=saved_adapter('initial')
    final=saved_adapter('after_continuous_step2')
    changes={k:float((final[k]-initial[k]).abs().max()) for k in initial if k in final}
    record['new_parameter_max_updates']=changes
    changed=bool(changes) and all(math.isfinite(v) for v in changes.values()) and any(v>0 for k,v in changes.items() if 'trainable_tokens_delta' in k)
    record['added_token_update_verified']=changed
    dump_json(output/'run.json',record)
    if not passed or not changed:raise ValueError('E5 engineering replay/update gate failed; evidence preserved')


def fit_selected_epochs_cpu(factory,dataset,collator,output,contract,record):
    """CPU component validation only; never a public production fitting entry."""
    if record.get('config')!=CONFIG or record.get('budget')!=update_budget(len(dataset)):
        raise ValueError('Fixed two selected-TRAIN epochs and original SFT configuration required')
    if (contract.get('layout') not in LAYOUTS or contract.get('data_fraction')!=.1
            or contract.get('population_policy')!=POLICY or contract.get('seed')!=42
            or contract.get('full_dispatch_allowed') is not False or contract.get('test_dispatch_allowed') is not False):
        raise ValueError('Explicit own E5 pilot10 CPU validation contract required')
    model,opt,sched=factory()  # A new construction, never the engineering object.
    if any(p.device.type!='cpu' for p in model.parameters()):raise ValueError('CPU component kernel only; '+BLOCK_REASON)
    fit_epoch_kernel(model,opt,sched,dataset,collator,'cpu',output,contract,record)
    record.update(component_cpu_validation_only=True,training_dispatch_allowed=False,sft_release_allowed=False)
    return model


def execute(args,record):
    enforce_dispatch(args.mode)
    record['initial_idle']=idle_unreserved(args.gpu)
    with cpu_slot():
        torch.set_num_threads(1)
        corpus,dataset,tokenizer,vocabulary,base,contract=authenticate(args,record)
        verify_code(record,corpus.evidence,SOURCES)
    record['launch_idle_recheck']=idle_unreserved(args.gpu)
    torch.set_num_threads(2);device=torch.device('cuda:0');torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device);record['_gpu_clock']=time.monotonic()
    def factory():
        model,details=build_model(base,vocabulary,device);record['model']=details
        opt,sched=make_optimizer(model,record['budget']['total_updates']);return model,opt,sched
    engineering(factory,dataset,TaskCollator(tokenizer.pad_token_id),device,args.output,contract,record)
    corpus.evidence.recheck()
    for name,h in record['base_model_files_sha256'].items():
        if sha256(base/name)!=h:raise ValueError('Base bytes changed during E5 engineering')
    verify_code(record,corpus.evidence,SOURCES)
    torch.cuda.synchronize(device)
    record.update(status='completed',peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,
        limitation='Engineering evidence only; snapshots/hash/I/O alter timing. No production SFT, root-cause, resume or quality conclusion.')


def arguments():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--layout',choices=LAYOUTS,required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    p.add_argument('--mode',choices=['engineering','full'],required=True)
    for name in (*[n.replace('_','-') for n in INPUTS],'preflight-run','review','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--matching',type=Path);p.add_argument('--labels',type=Path)
    p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
    enforce_dispatch(a.mode)
    if a.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):p.error('Exactly the declared physical GPU must be visible')
    if any(os.environ.get(n)!='1' for n in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']):
        p.error('Explicit single-thread source authentication environment required')
    if (a.task=='destination')!=(a.matching is not None) or (a.task=='destination')!=(a.labels is not None):
        p.error('Matching/labels required exactly for destination')
    return a


def run_once(args):
    enforce_dispatch(args.mode)
    if Path.cwd().resolve()!=ROOT:raise ValueError('Authoritative ROOT cwd required')
    if args.gpu<0 or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):raise ValueError('Explicit GPU visibility required')
    git=revision();args.output=owned(args.output)
    if 'pilot10' not in args.output.name:raise ValueError('Independent pilot10 ID required')
    if (ROOT/'artifacts/queues'/args.output.name).exists():raise FileExistsError('Any prior launch/history forbids retry')
    args.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    record=dict(experiment_id=args.output.name,output=str(args.output),kind='stage3_e5_pilot10_sft_engineering',
        mode=args.mode,status='running',city=args.city,layout=args.layout,task=args.task,seed=42,gpu=args.gpu,
        population_policy=POLICY,data_fraction=.1,full_dispatch_allowed=False,test_dispatch_allowed=False,
        training_dispatch_allowed=False,sft_release_allowed=False,formal_hypothesis_result=False,
        actual_budget_matched=False,stage2_winner_verified=False,git_revision=git,
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},started_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage3_e5_pilot10_sft_engineering',*sys.argv[1:]])
    dump_json(args.output/'run.json',record)
    try:
        with claim_gpus([args.gpu]):execute(args,record)
    except BaseException:record.update(status='failed',error=traceback.format_exc());raise
    finally:
        if '_gpu_clock' in record:record['gpu_seconds']=time.monotonic()-record.pop('_gpu_clock')
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,
            gpu_hours=record.get('gpu_seconds',0.)/3600)
        dump_json(args.output/'run.json',record)


if __name__=='__main__':run_once(arguments())
