"""Own fixed10% engineering -> SFT -> CPU terminal -> selected VAL -> scoring.

This controller uses its owned runtime directory as cwd; every real worker uses
ROOT and is visible to both schedulers. CPU stages share the existing slot flock.
GPU stages use a pipe gate so workers cannot race the launcher's GPU lock release.
No retries, arbitrary jobs, TEST or original full-data dispatch are provided.
"""
import argparse
import ast
from contextlib import contextmanager
from datetime import datetime,timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from .common import ROOT,dump_json,revision,sha256
from .gpu_guard import claim_gpus
from . import queue_stage2_pilot10_cpu_recovery as upstream

MODULE='htp_reproduction.queue_stage2_pilot10_downstream'
MODULES={k:'htp_reproduction.'+v for k,v in dict(
    engineering='stage2_pilot10_sft_run',sft='stage2_pilot10_sft_run',
    terminal='verify_stage2_pilot10_sft',inference='stage2_pilot10_inference_run',
    decode='stage2_pilot10_generation_decode_run',generation_eval='stage2_pilot10_generation_evaluate',
    destination_eval='stage2_pilot10_destination_evaluate').items()}
KINDS=dict(engineering='stage2_pilot10_sft_engineering',sft='stage2_pilot10_sft',
    terminal='stage2_pilot10_sft_terminal_verification',inference='stage2_pilot10_task_inference',
    decode='stage2_pilot10_generated_gps_decode',generation_eval='stage2_pilot10_generation_evaluation',
    destination_eval='stage2_pilot10_destination_evaluation')
GPU_STAGES={'engineering','sft','inference'}
POLICY=upstream.POLICY
COUNTS=upstream.COUNTS
ENV=upstream.ENV
SFT_CONTRACT=['city','variant','task','seed','population_policy','data_fraction','model_provenance',
    'population_manifest','data_order','config','budget','source_task_run_sha256','terminal_verification_sha256',
    'training_token_accounting','base_model','base_model_files_sha256','source_code_sha256',
    'full_dispatch_allowed','test_dispatch_allowed']
GATE='IFS= read -r permit; test "$permit" = GO || exit 73; exec "$@"'


def jobs(root=ROOT):
    result=[]
    for pre in [j for j in upstream.jobs(root) if j['stage']=='preflight']:
        base={k:pre[k] for k in ['city','variant','task','tokenizer','manifest','encoded','corpus','verification','matching','labels']}
        stem=f"stage2_{pre['city']}_{pre['variant'].lower().replace('-','')}_pilot10_{pre['task']}"
        base.update(preflight=pre,engineering=str(root/'artifacts/checks'/f'{stem}_sft_engineering_seed42_attempt1'),
            sft_run=str(root/'artifacts/stage2_sft'/f'{stem}_sft_seed42_attempt1'),
            sft_verification=str(root/'artifacts/checks'/f'{stem}_sft_terminal_seed42_attempt1.json'),
            inference_run=str(root/'artifacts/stage2_inference'/f'{stem}_validation_raw_seed42_attempt1'),
            decode_run=str(root/'artifacts/stage2_generated'/f'{stem}_validation_gps_seed42_attempt1'),
            cap_populations={c:str(root/'artifacts/pilot10'/f'stage234_{c}_pilot10_population_seed42_attempt1') for c in COUNTS})
        prior=[]
        def add(stage,path):
            p=Path(path);eid=p.stem if p.suffix=='.json' else p.name
            j=dict(**base,stage=stage,experiment_id=eid,output=str(p),queue=str(root/'artifacts/queues'/eid),
                dependencies=prior[-1:],resource='gpu' if stage in GPU_STAGES else 'cpu')
            result.append(j);prior.append(eid)
        add('engineering',base['engineering']);add('sft',base['sft_run'])
        add('terminal',base['sft_verification']);add('inference',base['inference_run'])
        if pre['task']=='given_route':
            add('decode',base['decode_run'])
            add('generation_eval',root/'artifacts/stage2_evaluation'/f'{stem}_validation_quality_seed42_attempt1')
        else:add('destination_eval',root/'artifacts/stage2_evaluation'/f'{stem}_validation_quality_seed42_attempt1')
    return result


def expected_inputs(j):
    return dict(city=j['city'],variant=j['variant'],task=j['task'],tokenizer_run=j['tokenizer'],
        population_manifest=j['manifest'],encoded=j['encoded'],corpus=j['corpus'],verification=j['verification'],
        matching=j['matching'],labels=j['labels'])


def command(j,gpu=None):
    if (j['resource']=='gpu')!=(type(gpu) is int and gpu>=0):
        raise ValueError('Exactly one physical GPU for GPU jobs, none for CPU')
    stage=j['stage'];c=['uv','run','--frozen','python','-m',MODULES[stage]]
    for k in ['city','variant','task','tokenizer','manifest','encoded','corpus']:c+=['--'+k,j[k]]
    if stage in ['engineering','sft','terminal']:
        c+=['--verification',j['verification']]
        if stage in ['engineering','sft']:c+=['--mode','engineering' if stage=='engineering' else 'full']
        else:c+=['--sft-run',j['sft_run']]
        if stage=='sft':c+=['--engineering-run',j['engineering']]
    else:
        c+=['--sft-run',j['sft_run'],'--verification',j['sft_verification'],'--task-verification',j['verification']]
        for city,path in j['cap_populations'].items():c+=['--'+city+'-manifest',path]
        if stage=='inference':c+=['--split','validation']
        else:c+=['--inference-run',j['inference_run']]
        if stage=='generation_eval':c+=['--decode-run',j['decode_run']]
    if j['matching']:c+=['--matching',j['matching'],'--labels',j['labels']]
    if gpu is not None:c+=['--gpu',str(gpu)]
    return c+['--output',j['output']]


def source_paths(root=ROOT):
    pending=[MODULE,upstream.MODULE,*MODULES.values()];seen=set();paths=set()
    while pending:
        module=pending.pop()
        if module in seen:continue
        seen.add(module);path=root/'src'/Path(*module.split('.')).with_suffix('.py')
        if not path.is_file():raise ValueError('Missing dependency '+str(path))
        paths.add(str(path.relative_to(root)))
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom) and node.level==1:
                pending.extend(['htp_reproduction.'+node.module] if node.module else
                    ['htp_reproduction.'+a.name for a in node.names])
            elif isinstance(node,ast.Constant) and isinstance(node.value,str):
                n=node.value
                if n.startswith('src/htp_reproduction/') and n.endswith('.py'):pending.append(n[4:-3].replace('/','.'))
                elif n.isidentifier() and (root/'src/htp_reproduction'/f'{n}.py').is_file():pending.append('htp_reproduction.'+n)
    paths.update(str(p.relative_to(root)) for p in (root/'third_party/htp').rglob('*.py'))
    paths.update(['uv.lock','pyproject.toml',upstream.REVIEW])
    return sorted(paths)


def processes(root=ROOT,proc=Path('/proc')):
    # Include owned controller cwd as well as ROOT; never disguise a worker as a controller.
    found=upstream.processes(root,proc)
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:
            cwd=(p/'cwd').resolve()
            if not cwd.is_relative_to(root/'artifacts/queues'):continue
            stat=(p/'stat').read_text().rsplit(')',1)[1].split()
            if stat[0]=='Z':continue
            argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if '-m' not in argv or argv[argv.index('-m')+1]!=MODULE:continue
            output=str((cwd/argv[argv.index('--output')+1]).resolve())
            found.append(dict(pid=int(p.name),ppid=int(stat[1]),start_ticks=int(stat[19]),cwd=str(cwd),
                argv=argv,module=MODULE,output=output,state=stat[0]))
        except (OSError,ValueError,IndexError,UnicodeError):continue
    return found


def cpu_blockers(live):
    return upstream.cpu_blockers([p for p in live if not
        (p.get('module')==MODULE and p.get('output') and p.get('cwd') in
         [p['output'],str(Path(p['output']).parent)])])


def reserved_gpus(live):
    result=set()
    for p in live:
        a=p.get('argv',[])
        for i,v in enumerate(a):
            if v not in ['--gpu','--gpus']:continue
            if i+1==len(a):raise ValueError('Unparseable actual GPU reservation')
            try:ids=[int(x) for x in a[i+1].split(',')]
            except ValueError:raise ValueError('Unparseable actual GPU reservation') from None
            if any(x<0 for x in ids):raise ValueError('Negative GPU reservation')
            result.update(ids)
    return result


def gpu_snapshot():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True)
    rows=[tuple(int(v.strip()) for v in line.split(',')) for line in raw.splitlines() if line.strip()]
    if not rows or any(len(r)!=3 or min(r)<0 for r in rows) or len({r[0] for r in rows})!=len(rows):
        raise ValueError('Unknown GPU state')
    return rows


def idle(gpu):
    rows=gpu_snapshot();selected=[r for r in rows if r[0]==gpu]
    if len(selected)!=1 or selected[0][1]>100 or selected[0][2]>1:raise RuntimeError('GPU not idle')
    return list(selected[0][1:])


def history(j):
    found=set()
    for k in ['output','queue']:
        p=Path(j[k]);pattern=re.sub(r'_attempt\d+(?=\.json$|$)','_attempt*',p.name)
        found.update(str(x) for x in p.parent.glob(pattern))
        if p.exists() or p.is_symlink():found.add(str(p))
    return sorted(found)


read=upstream.read
equals=upstream.equals
manifest_path=upstream.manifest_path


def upstream_ready(j,live):
    """Only our preflight's full external receipt chain; no completed-JSON promotion."""
    pre=j['preflight'];root=Path(pre['tokenizer']).parents[3]
    owner_state=root/'artifacts/queues/queue_stage2_pilot10_cpu_20261114_attempt2/runtime/state.json'
    if owner_state.exists() and read(owner_state).get('status')=='stopped_requires_review':
        raise ValueError('Upstream CPU queue stopped after a new failure')
    by_id={x['experiment_id']:x for x in upstream.jobs(root)}
    required=[by_id[k] for k in pre['dependencies']]+[pre]
    for dep in required:
        h=upstream.history(dep)
        if set(h)-{dep['output'],dep['queue']}:raise ValueError('Upstream historical attempt requires review')
        path=manifest_path(dep)
        record=read(path) if path.exists() else {}
        if record.get('status') in ['failed','cancelled']:raise ValueError('Upstream worker failed/cancelled')
        if any(p.get('output')==dep['output'] for p in live):return False,'waiting_upstream_actual_worker_exit'
        receipt=Path(dep['queue'])/'completion_receipt.json'
        if receipt.exists():upstream.receipt_valid(dep);continue
        if not h:return False,'waiting_upstream_dispatch'
        # A live owner may still be importing or collecting an exited child.
        owners=[p for p in live if p.get('module')==upstream.MODULE]
        for owner in owners:
            state=read(Path(owner['output'])/'state.json')
            if state.get('status')=='stopped_requires_review':raise ValueError('Upstream queue stopped')
            if any(x['output']==dep['output'] for x in state.get('launches',[])):
                return False,'waiting_upstream_owner_receipt'
        raise ValueError('Upstream orphan/partial attempt requires review')
    return True,'upstream_complete'


def result_contract(j,r,cmd):
    stage=j['stage'];n=COUNTS[j['city']]['train'];v=COUNTS[j['city']]['validation']
    equals(r,dict(kind=KINDS[stage],status='passed' if stage=='terminal' else 'completed',command=cmd,
        city=j['city'],variant=j['variant'],task=j['task'],seed=42,full_dispatch_allowed=False,
        test_dispatch_allowed=False,formal_hypothesis_result=False),'Exact own pilot10 terminal identity required')
    proof=r['model_provenance']
    equals(proof,dict(kind='authenticated_pilot10_tokenizer',city=j['city'],variant=j['variant'],
        training_run=j['tokenizer'],population_manifest=j['manifest'],policy=POLICY,counts=COUNTS[j['city']],
        epochs_verified=100,optimizer_steps=2600),'Own complete pilot tokenizer required')
    equals(r,dict(population_policy=POLICY,data_fraction=.1),'Pilot population differs')
    if stage in ['engineering','sft']:
        pre=read(manifest_path(j['preflight']))
        if any(r.get(k)!=pre[k] for k in SFT_CONTRACT):raise ValueError('SFT differs from own CPU preflight contract')
        equals(r,dict(experiment_id=j['experiment_id'],output=j['output'],corpus=j['corpus'],verification=j['verification'],
            tokenizer_run=j['tokenizer'],selected_train_rows=n,task_counts=COUNTS[j['city']]),'SFT source differs')
        if stage=='engineering':
            equals(r,dict(mode='engineering',optimizer_steps=2,physical_optimizer_updates=3,engineering_only=True,
                all_selected_training_completed=False),'Engineering is not complete')
            if r.get('checkpoint_replay',{}).get('passed') is not True:raise ValueError('Engineering replay missing')
            loss=r['real_gpu_loss_equivalence']
            if not all(type(loss[k]) in [int,float] and math.isfinite(loss[k]) and loss[k]>=0 for k in ['dense','answer_only']):
                raise ValueError('Invalid engineering loss')
            if not math.isclose(loss['dense'],loss['answer_only'],rel_tol=2e-4,abs_tol=2e-4):raise ValueError('Engineering loss differs')
            updates=r['new_parameter_max_updates']
            if (not updates or any(type(x) not in [int,float] or not math.isfinite(x) or x<0 for x in updates.values())
                    or not any(x>0 for k,x in updates.items() if 'trainable_tokens_delta' in k)):
                raise ValueError('Missing added-token updates')
        else:
            equals(r,dict(mode='full',optimizer_steps=2*math.ceil(n/64),completed_epochs=2,
                all_selected_training_completed=True,engineering_only=False,actual_budget_matched=False),'Two full selected epochs required')
            gate=r['engineering_gate']
            equals(gate,dict(path=j['engineering'],run_sha256=sha256(Path(j['engineering'])/'run.json'),passed=True),'Own engineering gate differs')
            if len(r['epochs'])!=2 or any(x.get('samples')!=n or x.get('unique_rows')!=n for x in r['epochs']):
                raise ValueError('Incomplete selected epoch coverage')
    else:
        equals(r,dict(expected_inputs=expected_inputs(j),actual_budget_matched=False),'Downstream source binding differs')
        if stage=='terminal':
            equals(r,dict(sft_run=j['sft_run'],source_run_sha256=sha256(Path(j['sft_run'])/'run.json'),
                device='cpu',cpu_threads=1,synthetic_probe_only=True),'Own CPU SFT terminal required')
            equals(r['training_audit'],dict(verified_updates=2*math.ceil(n/64),selected_unique_sample_visits=2*n,
                all_step_and_epoch_traj_id_orders_verified=True,final_adapter_equals_epoch2=True,
                optimizer_layout_verified=True),'Incomplete SFT log/tensor audit')
            if r['synthetic_probe'].get('finite_logits') is not True:raise ValueError('CPU model probe missing')
        else:
            equals(r,dict(split='validation',cap_populations=j['cap_populations']),'Selected VAL only')
            if stage=='inference':
                equals(r,dict(sft_run=j['sft_run'],verification=j['sft_verification'],source_sft_run_sha256=sha256(Path(j['sft_run'])/'run.json'),
                    terminal_verification_sha256=sha256(j['sft_verification']),requested_unique_samples=v,completed_samples=v,
                    selected_unique_coverage=True,batch_size=16),'Incomplete raw prediction source/population')
            else:
                equals(r,dict(inference_run=j['inference_run'],source_inference_run_sha256=sha256(Path(j['inference_run'])/'run.json'),
                    device='cpu',cpu_threads=1),'Raw prediction source differs')
                if stage=='decode':
                    equals(r,dict(sft_run=j['sft_run'],verification=j['sft_verification'],requested_unique_samples=v,completed_samples=v,
                        selected_unique_coverage=True,normalization_fit_scope='selected TRAIN only',decoder_batch_size=1),
                        'Complete own pilot GPS population required')
                    if not r.get('prediction_audit'):raise ValueError('Independent raw consumption missing')
                else:
                    equals(r,dict(selected_unique_coverage=v),'Scoring denominator differs')
                    if stage=='generation_eval':
                        equals(r,dict(decode_run=j['decode_run'],source_decode_run_sha256=sha256(Path(j['decode_run'])/'run.json')),
                            'Own decoded source differs')
                        if not r.get('decoded_audit',{}).get('emitted_support_and_accounting_verified'):raise ValueError('Decoded consumption missing')
                        if r['metrics'].get('requested_samples')!=v:raise ValueError('Generation scoring denominator differs')
                    elif not r.get('prediction_audit'):raise ValueError('Independent destination raw consumption missing')


def receipt_valid(j):
    p=Path(j['queue'])/'completion_receipt.json';r=read(p);cmd=command(j,r['gpu'])
    equals(r,dict(job=j,command=cmd,status='completed',exit_code=0,manifest_sha256=sha256(manifest_path(j)),
        no_matching_process_after_exit=True),'Receipt differs')
    record=read(manifest_path(j));result_contract(j,record,cmd)
    if r['worker_git_revision']!=record['git_revision']:raise ValueError('Receipt Git differs')
    return True


def ready(j,by_id,live):
    try:
        ok,reason=upstream_ready(j,live)
        if not ok:return ok,reason
        for eid in j['dependencies']:
            dep=by_id[eid]
            if any(p.get('output')==dep['output'] for p in live):return False,'waiting_actual_dependency_exit'
            if not (Path(dep['queue'])/'completion_receipt.json').exists():return False,'waiting_owned_dependency_receipt'
            receipt_valid(dep)
        return True,'ready_for_worker_deep_authentication'
    except (FileNotFoundError,ValueError,KeyError,TypeError) as error:
        raise RuntimeError('Invalid dependency requires review: '+str(error)) from error


def collect(children,live,state):
    for out,info in list(children.items()):
        code=info['child'].poll();j=info['job']
        if code is None:continue
        if code!=0:raise RuntimeError('worker_exit_'+str(code)+': '+j['experiment_id'])
        if any(p.get('output')==out for p in live):continue
        record=read(manifest_path(j));result_contract(j,record,info['launch']['command'])
        if record['git_revision']!=info['launch']['git_revision']:raise RuntimeError('Git changed during worker import')
        hashes=record['source_code_sha256']
        if not hashes or any(state['source_code_sha256'].get(f)!=h or sha256(ROOT/f)!=h for f,h in hashes.items()):
            raise RuntimeError('Worker source differs from queue pin')
        receipt=dict(job=j,command=info['launch']['command'],gpu=info['gpu'],status='completed',exit_code=0,
            manifest_sha256=sha256(manifest_path(j)),worker_git_revision=record['git_revision'],
            no_matching_process_after_exit=True,checked_utc=datetime.now(timezone.utc).isoformat(),
            limitation='Admission/lifecycle receipt, not independent numerical replay or a scientific result')
        p=Path(j['queue'])/'completion_receipt.json'
        if p.exists():raise RuntimeError('Never overwrite completion receipt')
        dump_json(p,receipt);state['completed'].append(receipt)
        if info.get('slot'):info['slot'].close()
        del children[out]


def spawn(j,gpu,slot,state,children,root):
    if history(j):raise RuntimeError('Any history forbids dispatch')
    git=revision();q=Path(j['queue']);q.mkdir(parents=True,exist_ok=False)
    cmd=command(j,gpu);launch_cmd=['/bin/sh','-c',GATE,'pilot10-gpu-gate',*cmd] if gpu is not None else cmd
    env=os.environ.copy();env.update(ENV)
    if gpu is not None:env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    entry=dict(experiment_id=j['experiment_id'],stage=j['stage'],job=j,command=cmd,launch_command=launch_cmd,
        output=j['output'],git_revision=git,queue_pid=os.getpid(),gpu=gpu,device=j['resource'],
        environment={k:env[k] for k in ENV},started_utc=datetime.now(timezone.utc).isoformat(),log=str(q/'worker.log'))
    dump_json(q/'launch.json',entry)
    with (q/'worker.log').open('x') as log:
        child=subprocess.Popen(launch_cmd,cwd=root,env=env,stdin=subprocess.PIPE if gpu is not None else subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    entry['pid']=child.pid;dump_json(q/'launch.json',entry)
    children[j['output']]=dict(child=child,job=j,gpu=gpu,launch=entry,slot=slot);state['launches'].append(entry)
    return child


def launch(j,gpu,by_id,state,children,root=ROOT):
    if gpu is not None:
        with claim_gpus([gpu],root/'artifacts/gpu_locks'):
            idle(gpu);live=processes(root)
            if gpu in reserved_gpus(live):raise RuntimeError('Actual argv reserves GPU')
            ok,reason=ready(j,by_id,live)
            if not ok:raise RuntimeError(reason)
            child=spawn(j,gpu,None,state,children,root)
        # The shell advertises the final --gpu/--output while waiting; release
        # launcher lock BEFORE permitting uv import and the worker's own claim.
        try:child.stdin.write(b'GO\n');child.stdin.close()
        except BaseException:
            child.stdin.close();raise
    else:
        p=root/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock';p.parent.mkdir(parents=True,exist_ok=True);slot=p.open('a')
        try:
            fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB);live=processes(root)
            if cpu_blockers(live):raise RuntimeError('Actual CPU worker or unknown process')
            ok,reason=ready(j,by_id,live)
            if not ok:raise RuntimeError(reason)
            spawn(j,None,slot,state,children,root)
        except BaseException:slot.close();raise


def cycle(todo,children,state,root=ROOT):
    live=processes(root);collect(children,live,state);by_id={j['experiment_id']:j for j in todo}
    pending=[];complete=[]
    for j in todo:
        if j['output'] in children:continue
        h=history(j)
        if h:
            if set(h)!={j['output'],j['queue']}:raise RuntimeError('Historical/partial attempt requires review: '+j['experiment_id'])
            if any(p.get('output')==j['output'] for p in live):raise RuntimeError('Unowned actual worker requires review')
            receipt_valid(j);complete.append(j['experiment_id']);continue
        ok,reason=ready(j,by_id,live);pending.append(dict(**j,ready=ok,reason=reason))
    state.update(status='waiting',checked_utc=datetime.now(timezone.utc).isoformat(),verified_processes=live,
        completed_job_ids=complete,pending=pending,active_outputs=list(children),cpu_blockers=cpu_blockers(live))
    if not pending and not children:state['status']='completed';return
    resources={x['job']['resource'] for x in children.values()}
    cpu=next((j for j in pending if j['ready'] and j['resource']=='cpu'),None)
    if cpu and 'cpu' not in resources and not state['cpu_blockers']:
        j=by_id[cpu['experiment_id']]
        try:launch(j,None,by_id,state,children,root)
        except (RuntimeError,BlockingIOError) as error:
            if history(j):raise
            state['last_wait_reason']=str(error)
    gpu=next((j for j in pending if j['ready'] and j['resource']=='gpu'),None)
    if gpu and 'gpu' not in resources:
        rows=gpu_snapshot();reserved=reserved_gpus(processes(root));state.update(gpu_snapshot=rows,reserved_gpus=sorted(reserved))
        for index,mem,util in rows:
            if mem>100 or util>1 or index in reserved:continue
            j=by_id[gpu['experiment_id']]
            try:launch(j,index,by_id,state,children,root)
            except (RuntimeError,BlockingIOError) as error:
                if history(j):raise
                state['last_wait_reason']=str(error)
            break


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('Controller requires empty CUDA visibility')
    git=revision();a.output=a.output.resolve()
    if not a.output.is_relative_to(ROOT/'artifacts/queues'):raise ValueError('Owned queue output required')
    if Path.cwd().resolve()!=a.output.parent:
        raise ValueError('Start uv from owned queue parent using --project ROOT; never leave the uv controller in worker cwd')
    lock=ROOT/'artifacts/gpu_locks/stage2_pilot10_downstream_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);a.output.mkdir(parents=True,exist_ok=False)
        # This is a lightweight controller, not a CPU worker. All worker cwd=ROOT.
        # The immutable existing CPU scheduler checks ROOT; its CPU slot remains
        # the shared atomic admission boundary, plus actual worker argv checks.
        os.chdir(a.output)
        hashes={f:sha256(ROOT/f) for f in source_paths()};todo=jobs();children={}
        state=dict(status='waiting',queue_pid=os.getpid(),controller_cwd=str(a.output),worker_cwd=str(ROOT),
            git_revision=git,source_code_sha256=hashes,jobs=todo,launches=[],completed=[],
            interval_seconds=30,max_concurrent_gpu_workers=1,max_concurrent_cpu_workers=1,
            population_policy=POLICY,data_fraction=.1,full_dispatch_allowed=False,test_dispatch_allowed=False,
            no_retries=True,formal_hypothesis_result=False,started_utc=datetime.now(timezone.utc).isoformat())
        while True:
            try:
                if any(sha256(ROOT/f)!=h for f,h in hashes.items()):raise RuntimeError('Pinned source changed')
                cycle(todo,children,state)
            except BaseException as error:
                state.update(status='stopped_requires_review',reason=repr(error),checked_utc=datetime.now(timezone.utc).isoformat())
                dump_json(a.output/'state.json',state);raise
            dump_json(a.output/'state.json',state)
            if state['status']=='completed':return
            time.sleep(30)


if __name__=='__main__':main()

