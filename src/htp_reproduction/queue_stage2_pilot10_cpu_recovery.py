"""Single CPU admission for own pilot tokenizer terminal -> codes -> tasks -> SFT preflight.

Only 66 immutable jobs on fixed10% TRAIN/VAL. No GPU/SFT-training/TEST/full-data
dispatch. Lightweight admission never replaces deep authentication in each worker.
"""
import argparse
import ast
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

from .common import ROOT,dump_json,revision,sha256

POLICY='stage234_pilot10_seed42_v1'
COUNTS={'chengdu':{'train':51653,'validation':2605},'porto':{'train':51377,'validation':2422}}
TOKENIZERS=[('chengdu','E3-c',2),('porto','E3-c',2),('chengdu','E3-b',1),('porto','E3-b',1),('chengdu','E3-a',1),('porto','E3-a',1)]
MODULE='htp_reproduction.queue_stage2_pilot10_cpu_recovery'
REVIEW='configs/stage2_pilot10_cpu_recovery_20261114.json'
MODULES={k:'htp_reproduction.'+v for k,v in dict(
    model='verify_stage2_pilot10_tokenizer',encode='stage2_pilot10_encode_run',
    encoding_check='stage2_pilot10_encoded_source',task='stage2_pilot10_task_corpus',
    task_check='verify_stage2_pilot10_task_corpus',preflight='stage2_pilot10_sft_run').items()}
KINDS=dict(model='stage2_pilot10_tokenizer_terminal_verification',encode='stage2_pilot10_encoded_corpus',
    encoding_check='stage2_pilot10_encoding_terminal_verification',task='stage2_pilot10_task_corpus',
    task_check='stage2_pilot10_task_terminal_verification',preflight='stage2_pilot10_sft_cpu_preflight')
ENV=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')


def jobs(root=ROOT):
    result=[]
    for city,variant,attempt in TOKENIZERS:
        short=variant.lower().replace('-','');stem=f'stage2_{city}_{short}_pilot10'
        base=dict(city=city,variant=variant,
            tokenizer=str(root/'artifacts/runs'/city/f'{stem}_tokenizer_seed42_attempt{attempt}'),
            manifest=str(root/'artifacts/pilot10'/f'stage234_{city}_pilot10_population_seed42_attempt1'))
        def add(stage,output,dependencies,**extra):
            name=output.stem if output.suffix=='.json' else output.name
            job=dict(**base,**extra,stage=stage,experiment_id=name,output=str(output),
                queue=str(root/'artifacts/queues'/name),dependencies=dependencies)
            result.append(job);return name
        terminal_attempt=2 if (city,variant)==('chengdu','E3-c') else 1
        model_id=add('model',root/'artifacts/checks'/f'{stem}_tokenizer_terminal_seed42_attempt{terminal_attempt}.json',[])
        for view,task in [('full_native','given_route'),('prefix80','destination')]:
            matching=(str(root/'artifacts/stage2_prefix'/f'stage2_{city}_prefix80_full_matching_seed42_attempt1') if task=='destination' else None)
            labels=(str(root/'artifacts/stage2_destination'/f'stage2_{city}_full_destination_labels_seed42_attempt1') if task=='destination' else None)
            encoded=root/'artifacts/stage2_encoded'/f'{stem}_{view}_encoding_seed42_attempt1'
            corpus=root/'artifacts/stage2_tasks'/f'{stem}_{task}_corpus_seed42_attempt1'
            check=root/'artifacts/checks'/f'{stem}_{task}_corpus_terminal_seed42_attempt1.json'
            common=dict(view=view,task=task,matching=matching,labels=labels,encoded=str(encoded),corpus=str(corpus),verification=str(check))
            eid=add('encode',encoded,[model_id],**common)
            cid=add('encoding_check',root/'artifacts/checks'/f'{stem}_{view}_encoding_terminal_seed42_attempt1.json',[model_id,eid],**common)
            tid=add('task',corpus,[model_id,eid,cid],**common)
            vid=add('task_check',check,[model_id,eid,cid,tid],**common)
            add('preflight',root/'artifacts/checks'/f'{stem}_{task}_sft_cpu_preflight_seed42_attempt1',[model_id,eid,cid,tid,vid],**common)
    return result


def command(j):
    c=['uv','run','--frozen','python','-m',MODULES[j['stage']]]
    for flag in ['city','variant','tokenizer','manifest']:c+=['--'+flag,j[flag]]
    if j['stage'] in ['encode','encoding_check']:c+=['--view',j['view']]
    if j['stage'] not in ['model','encode']:c+=['--encoded',j['encoded']]
    if j['stage'] in ['task','task_check','preflight']:c+=['--task',j['task']]
    if j['stage'] in ['task_check','preflight']:c+=['--corpus',j['corpus']]
    if j['stage']=='preflight':c+=['--mode','preflight','--verification',j['verification']]
    if j.get('matching'):c+=['--matching',j['matching']]
    if j['stage'] in ['task','task_check','preflight'] and j.get('labels'):c+=['--labels',j['labels']]
    return c+['--output',j['output']]


def source_paths(root=ROOT):
    """Read relative import closure without importing Torch in a waiting queue."""
    pending=[MODULE,*MODULES.values()];seen=set();paths=set()
    while pending:
        module=pending.pop()
        if module in seen:continue
        seen.add(module);path=root/'src'/Path(*module.split('.')).with_suffix('.py')
        if not path.is_file():raise ValueError('Missing queue dependency '+str(path))
        paths.add(str(path.relative_to(root)))
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom) and node.level==1 and node.module:
                pending.append('htp_reproduction.'+node.module)
            elif isinstance(node,ast.ImportFrom) and node.level==1 and node.module is None:
                pending.extend('htp_reproduction.'+a.name for a in node.names)
            elif isinstance(node,ast.Constant) and isinstance(node.value,str):
                # Worker source inventories also pin modules not directly imported.
                name=node.value
                if name.startswith('src/htp_reproduction/') and name.endswith('.py'):
                    pending.append(name[4:-3].replace('/','.'))
                elif name.isidentifier() and (root/'src/htp_reproduction'/f'{name}.py').is_file():
                    # SOURCES may be built from module-name lists and f-strings.
                    pending.append('htp_reproduction.'+name)
    paths.update(str(p.relative_to(root)) for p in (root/'third_party/htp').rglob('*.py'))
    paths.update(['uv.lock','pyproject.toml',REVIEW])
    return sorted(paths)


def history(j):
    paths=set()
    for key in ['output','queue']:
        p=Path(j[key]);pattern=re.sub(r'_attempt\d+(?=\.json$|$)','_attempt*',p.name)
        paths.update(str(x) for x in p.parent.glob(pattern))
        if p.exists() or p.is_symlink():paths.add(str(p))
    reviewed=reviewed_failure(ROOT)
    return sorted(paths-reviewed if j['experiment_id']=='stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt2' else paths)


def reviewed_failure(root):
    """One explicitly reviewed failure, immutable bytes; no generic retry permission."""
    r=read(root/REVIEW)
    if (r.get('kind')!='explicit_pilot10_cpu_failure_review'
            or r.get('failed_experiment_id')!='stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt1'
            or r.get('replacement_experiment_id')!='stage2_chengdu_e3c_pilot10_tokenizer_terminal_seed42_attempt2'):
        raise ValueError('Exact reviewed failed attempt required')
    for name,digest in r['files_sha256'].items():
        if sha256(root/name)!=digest:raise ValueError('Reviewed historical evidence changed: '+name)
    failed=read(root/r['failed_output'])
    if failed.get('status')!='failed' or 'Pilot selection missing from training provenance' not in failed.get('error',''):
        raise ValueError('Unexpected historical failure')
    stopped=read(root/r['stopped_queue_state'])
    if stopped.get('status')!='stopped_requires_review' or len(stopped.get('launches',[]))!=1:
        raise ValueError('Prior CPU queue is not the reviewed stopped queue')
    if any(p.get('output') in [str(root/r['failed_output']),str((root/r['stopped_queue_state']).parent)]
           for p in processes(root)):
        raise ValueError('Reviewed old queue/worker still has real argv')
    return {str(root/r['failed_output']),str(root/r['failed_worker_queue'])}


def processes(root=ROOT,proc=Path('/proc')):
    """Actual cwd/argv/parent/start ticks; PID/JSON/locks never prove liveness."""
    result=[]
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:
            if (p/'cwd').resolve()!=root.resolve():continue
            stat=(p/'stat').read_text().rsplit(')',1)[1].split()
            if stat[0]=='Z':continue
            argv=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
            if not argv:continue
            module=argv[argv.index('-m')+1] if '-m' in argv else None
            python=any(Path(x).name.startswith(('python','pytest')) or Path(x).name=='uv' for x in argv[:5])
            if not python and not (module and module.startswith('htp_reproduction.')):continue
            output=None
            if '--output' in argv:output=str((root/argv[argv.index('--output')+1]).resolve())
            result.append(dict(pid=int(p.name),ppid=int(stat[1]),start_ticks=int(stat[19]),
                cwd=str(root.resolve()),argv=argv,module=module,output=output,state=stat[0]))
        except (OSError,UnicodeError,ValueError,IndexError) as error:
            # Only an already identified project cwd is relevant; retain an uncertainty blocker.
            try:
                if (p/'cwd').resolve()==root.resolve():result.append(dict(pid=int(p.name),module=None,output=None,error=repr(error)))
            except OSError:pass
    return result


def cpu_blockers(live):
    result=[]
    for p in live:
        m=p['module'];a=p.get('argv',[])
        if m in [MODULE,'htp_reproduction.queue_stage2_pilot10']:continue
        gpu=False
        if m in ['htp_reproduction.stage2_pilot10_train','htp_reproduction.stage2_pilot10_inference_run']:
            gpu='--gpu' in a and a.index('--gpu')+1<len(a) and a[a.index('--gpu')+1].isdigit()
        if m=='htp_reproduction.stage2_pilot10_sft_run' and '--mode' in a:
            gpu=(a.index('--mode')+1<len(a) and a[a.index('--mode')+1] in ['engineering','full']
                and '--gpu' in a and a.index('--gpu')+1<len(a) and a[a.index('--gpu')+1].isdigit())
        if not gpu:result.append(p)
    return result


def manifest_path(j):
    p=Path(j['output']);return p if p.suffix=='.json' else p/'run.json'


def read(path):return json.loads(Path(path).read_text())


def equals(r,expected,message):
    if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in expected.items()):raise ValueError(message)


def result_contract(j,r):
    stage=j['stage'];counts=COUNTS[j['city']]
    equals(r,dict(kind=KINDS[stage],status='passed' if stage in ['model','encoding_check','task_check'] else 'completed',
        city=j['city'],variant=j['variant'],command=command(j),full_dispatch_allowed=False,test_dispatch_allowed=False),
        'Exact completed CPU worker/command/source identity required')
    proof=r['provenance'] if stage=='model' else r['model_provenance']
    equals(proof,dict(kind='authenticated_pilot10_tokenizer',city=j['city'],variant=j['variant'],
        training_run=j['tokenizer'],population_manifest=j['manifest'],policy=POLICY,counts=counts,epochs_verified=100,optimizer_steps=2600),
        'Own complete pilot tokenizer provenance required')
    if stage=='model':
        equals(r,dict(tokenizer=j['tokenizer'],population_manifest=j['manifest'],device='cpu',threads=1),'CPU tokenizer terminal differs')
    else:
        equals(r,dict(seed=42),'Seed differs')
        if stage!='encoding_check':equals(r,dict(population_policy=POLICY,data_fraction=.1),'Pilot policy differs')
        if stage in ['encode','task']:
            equals(r,dict(experiment_id=Path(j['output']).name,counts=counts,selected_unique_coverage=sum(counts.values()),
                population_manifest=j['manifest']), 'Complete selected producer population required')
            for split,n in counts.items():
                part=r['splits'][split]
                equals(part,dict(status='completed',selected_unique_coverage=True),'Incomplete selected split')
                actual=part['summary']['samples'] if stage=='encode' else part['samples']
                if type(actual) is not int or actual!=n:raise ValueError('Incomplete selected split count')
        if stage in ['encode','encoding_check']:equals(r,dict(view=j['view']),'Own encoding view differs')
        if stage=='encoding_check':
            equals(r,dict(encoded=j['encoded'],counts=counts,encoded_manifest_sha256=sha256(Path(j['encoded'])/'run.json')),'Encoding terminal source differs')
        if stage=='task':equals(r,dict(task=j['task'],encoded_artifact=j['encoded'],tokenizer_run=j['tokenizer']),'Task source differs')
        if stage=='task_check':
            corpus=read(Path(j['corpus'])/'run.json')
            equals(r,dict(task=j['task'],corpus=j['corpus'],counts=counts,selected_unique_coverage=sum(counts.values()),
                source_experiment_id=corpus['experiment_id'],source_git_revision=corpus['git_revision'],
                source_run_sha256=sha256(Path(j['corpus'])/'run.json')),'Task terminal source differs')
            for split,n in counts.items():equals(r['splits'][split],dict(rows=n,selected_unique_coverage=True,
                all_text_and_tokens_rebuilt=True,all_answer_boundaries_verified=True),'Incomplete independent task terminal')
        if stage=='preflight':
            equals(r,dict(task=j['task'],mode='preflight',selected_train_rows=counts['train'],task_counts=counts,
                corpus=j['corpus'],verification=j['verification'],tokenizer_run=j['tokenizer'],population_manifest=j['manifest'],
                source_task_run_sha256=sha256(Path(j['corpus'])/'run.json'),terminal_verification_sha256=sha256(j['verification'])),
                'Complete own selected TRAIN CPU preflight required')


def receipt_valid(j):
    p=Path(j['queue'])/'completion_receipt.json';r=read(p);artifact=manifest_path(j)
    equals(r,dict(job=j,command=command(j),status='completed',exit_code=0,manifest_sha256=sha256(artifact)),
        'Receipt mismatch; manual review required')
    if not r.get('no_matching_process_after_exit'):raise ValueError('Missing real process terminal evidence')
    record=read(artifact);result_contract(j,record)
    if r['worker_git_revision']!=record['git_revision']:raise ValueError('Worker Git differs from receipt')
    return True


def ready(j,by_id,live):
    try:
        for dep in j['dependencies']:receipt_valid(by_id[dep])
        path=Path(j['tokenizer'])/'run.json'
        r=read(path)
        if r.get('status') not in ['running','completed']:
            raise ValueError('Tokenizer failed/cancelled/unknown terminal: '+str(r.get('status')))
        if any(p['output']==j['tokenizer'] for p in live):return False,'waiting_actual_tokenizer_process_exit'
        if r['status']=='running':raise ValueError('Tokenizer record running but no real matching process; review orphan')
        equals(r,dict(kind='stage2_pilot10_tokenizer_training',experiment_id=Path(j['tokenizer']).name,output=j['tokenizer'],
            city=j['city'],variant=j['variant'],seed=42,population_policy=POLICY,data_fraction=.1,epochs=100,completed_epochs=100,
            training_dataset_rows=COUNTS[j['city']]['train'],pilot_train_population_verified=COUNTS[j['city']]['train'],
            optimizer_steps=2600,expected_optimizer_steps=2600,population_manifest=j['manifest'],
            population_manifest_sha256=sha256(Path(j['manifest'])/'run.json'),full_dispatch_allowed=False,test_dispatch_allowed=False),
            'Wrong completed tokenizer population/source identity')
        if not (Path(j['tokenizer'])/'model.pt').is_file():raise ValueError('Final model missing')
        if j.get('matching'):
            m=read(Path(j['matching'])/'run.json')
            equals(m,dict(kind='stage2_matching_full-prefix',status='completed',city=j['city'],seed=42),'Missing immutable prefix matching')
        if j.get('labels') and j['stage'] in ['task','task_check','preflight']:
            r=read(Path(j['labels'])/'run.json')
            equals(r,dict(kind='stage2_full_destination_labels',status='completed',city=j['city'],seed=42),'Missing independent labels')
        return True,'ready_for_deep_authentication_in_worker'
    except FileNotFoundError as error:return False,'waiting_dependency: '+str(error.filename)
    except (ValueError,KeyError,TypeError) as error:return False,'invalid_dependency_requires_review: '+str(error)


def collect(children,live,state):
    """Persist successful immutable receipts only after wait() and actual argv disappearance."""
    for out,info in list(children.items()):
        code=info['child'].poll();j=info['job']
        if code is None:continue
        if code!=0:raise RuntimeError('worker_exit_'+str(code)+': '+j['experiment_id'])
        if any(p['output']==out for p in live):continue
        r=read(manifest_path(j));result_contract(j,r)
        if r['git_revision']!=info['launch']['git_revision']:raise RuntimeError('Git changed during worker import window')
        receipt=dict(status='completed',exit_code=code,job=j,command=command(j),manifest_sha256=sha256(manifest_path(j)),
            worker_git_revision=r['git_revision'],no_matching_process_after_exit=True,checked_utc=datetime.now(timezone.utc).isoformat(),
            limitation='Queue terminal/identity receipt only; actual deep data/model checks are performed by the recorded worker')
        path=Path(j['queue'])/'completion_receipt.json'
        if path.exists():raise RuntimeError('Receipt already exists; cannot overwrite')
        dump_json(path,receipt);state['completed'].append(receipt)
        info['slot'].close();del children[out]


def launch(j,by_id,state,children,root=ROOT):
    slot_path=root/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock';slot_path.parent.mkdir(parents=True,exist_ok=True)
    slot=slot_path.open('a')
    try:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        git=revision();live=processes(root)
        if history(j) or cpu_blockers(live):raise RuntimeError('Existing attempt or real/unknown CPU worker appeared')
        ok,reason=ready(j,by_id,live)
        if not ok:raise RuntimeError(reason)
        q=Path(j['queue']);q.mkdir(parents=True,exist_ok=False);cmd=command(j)
        entry=dict(experiment_id=j['experiment_id'],stage=j['stage'],job=j,command=cmd,output=j['output'],
            git_revision=git,environment=ENV,queue_pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
            log=str(q/'worker.log'),device='cpu')
        dump_json(q/'launch.json',entry)  # durable intent before spawn; failure here is never retried
        env=os.environ.copy();env.update(ENV)
        with (q/'worker.log').open('x') as log:
            child=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        entry['pid']=child.pid;dump_json(q/'launch.json',entry)
        children[j['output']]=dict(child=child,job=j,launch=entry,slot=slot);state['launches'].append(entry)
        state['active_outputs']=list(children)
        print(json.dumps(entry),flush=True)
    except BaseException:
        slot.close();raise


def cycle(todo,children,state,root=ROOT):
    live=processes(root);state.update(checked_utc=datetime.now(timezone.utc).isoformat(),verified_processes=live)
    collect(children,live,state);by_id={j['experiment_id']:j for j in todo};pending=[];complete=[]
    for j in todo:
        h=history(j)
        if j['output'] in children:continue
        if h:
            if set(h)!={j['output'],j['queue']}:raise RuntimeError('Any historical/partial attempt requires review: '+j['experiment_id'])
            receipt_valid(j);complete.append(j['experiment_id']);continue
        ok,reason=ready(j,by_id,live);pending.append(dict(**j,ready=ok,reason=reason))
        if reason.startswith('invalid_dependency_requires_review'):raise RuntimeError(reason)
    blockers=cpu_blockers(live)
    state.update(status='waiting',pending=pending,completed_job_ids=complete,active_outputs=list(children),cpu_blockers=blockers)
    if not pending and not children and not blockers:state['status']='completed';return
    candidate=next((j for j in pending if j['ready']),None)
    if candidate and not children and not blockers:
        # Use the canonical job, not its transient readiness annotations.
        j=by_id[candidate['experiment_id']]
        try:launch(j,by_id,state,children,root)
        except (RuntimeError,BlockingIOError) as error:
            if history(j):raise  # immutable launch evidence prevents automatic retry
            state['last_wait_reason']=str(error)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':p.error('CPU queue requires explicit empty CUDA visibility')
    git=revision();reviewed_failure(ROOT);a.output=a.output.resolve()
    if not a.output.is_relative_to(ROOT/'artifacts/queues'):raise ValueError('Owned queue output required')
    lock=ROOT/'artifacts/gpu_locks/stage2_pilot10_cpu_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a.output.mkdir(parents=True,exist_ok=False);todo=jobs();children={};paths=source_paths();hashes={n:sha256(ROOT/n) for n in paths}
        state=dict(status='waiting',queue_pid=os.getpid(),git_revision=git,source_code_sha256=hashes,jobs=todo,
            launches=[],completed=[],interval_seconds=30,device='cpu',max_concurrent_workers=1,cpu_threads_per_worker=1,
            population_policy=POLICY,data_fraction=.1,test_dispatch_allowed=False,full_dispatch_allowed=False,
            gpu_dispatch_allowed=False,sft_training_dispatch_allowed=False,no_retries=True,
            started_utc=datetime.now(timezone.utc).isoformat())
        while True:
            try:
                if any(sha256(ROOT/n)!=h for n,h in hashes.items()):raise RuntimeError('Pinned source changed')
                cycle(todo,children,state)
            except BaseException as error:
                state.update(status='stopped_requires_review',reason=repr(error),checked_utc=datetime.now(timezone.utc).isoformat())
                dump_json(a.output/'state.json',state);raise
            dump_json(a.output/'state.json',state)
            if state['status']=='completed':return
            time.sleep(30)


if __name__=='__main__':main()
