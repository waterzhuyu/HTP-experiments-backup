"""88 CPU-only stages for the eight explicitly registered E5 pilot10 models.

No training/engineering/VAL/TEST dispatcher. Worker-owned shared CPU locks,
immutable attempts, all-producer health audit, and fail-closed terminal receipts.
Waiting imports neither Torch nor model/data loaders.
"""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .common import ROOT, dump_json, revision, sha256
from .queue_stage2_pilot10_cpu import COUNTS, ENV, POLICY, equals, history, processes, read

MODULE='htp_reproduction.queue_stage3_e5_pilot10_cpu'
TRAIN_MODULE='htp_reproduction.stage3_e5_pilot10_training'
LAYOUTS=('road_only','rule_gap0s','rule_gap15s','rule_gap30s')
REGISTRIES=tuple(f'configs/stage3_e5_pilot10_{x}_attempts_20261115.json' for x in LAYOUTS)
MODULES={k:'htp_reproduction.'+v for k,v in dict(model='verify_stage3_e5_pilot10_tokenizer',
    encode='stage3_e5_pilot10_encode_run',encoding_check='stage3_e5_pilot10_encoded_source',
    task='stage3_e5_pilot10_task_corpus',task_check='verify_stage3_e5_pilot10_task_corpus',
    preflight='stage3_e5_pilot10_sft_preflight').items()}
KINDS={k:'stage3_e5_pilot10_'+v for k,v in dict(model='tokenizer_terminal_verification',
    encode='encoded_corpus',encoding_check='encoding_terminal_verification',task='task_corpus',
    task_check='task_terminal_verification',preflight='sft_cpu_preflight').items()}
GIT_HASHES={}
PLAN='configs/stage3_e5_pilot10_cpu_pipeline_20261115.json'


def now():return datetime.now(timezone.utc).isoformat()


def jobs(root=ROOT):
    todo=[]
    for layout in LAYOUTS:
        for city in COUNTS:
            stem=f'stage3_{city}_e5_{layout}_pilot10'
            base=dict(city=city,layout=layout,tokenizer=str(root/'artifacts/runs'/city/f'{stem}_tokenizer_seed42_attempt1'),
                manifest=str(root/'artifacts/pilot10'/f'stage234_{city}_pilot10_population_seed42_attempt1'),
                cost_run=str(root/'artifacts/stage3_e5'/f'stage3_{city}_e5_pilot10_train_cost_seed42_attempt1'),
                cost_terminal=str(root/'artifacts/checks'/f'stage3_{city}_e5_pilot10_train_cost_terminal_seed42_attempt1'))
            terminal=root/'artifacts/checks'/f'{stem}_tokenizer_terminal_seed42_attempt1'
            base['model_terminal']=str(terminal)
            def add(stage,path,deps,**extra):
                j=dict(**base,**extra,stage=stage,experiment_id=path.name,output=str(path),
                    queue=str(root/'artifacts/queues'/path.name),dependencies=deps)
                todo.append(j);return path.name
            mid=add('model',terminal,[])
            for view,task in [('full_native','given_route'),('prefix80','destination')]:
                enc=root/'artifacts/stage3_e5_encoded'/f'{stem}_{view}_encoding_seed42_attempt1'
                ec=root/'artifacts/checks'/f'{stem}_{view}_encoding_terminal_seed42_attempt1'
                corpus=root/'artifacts/stage3_e5_tasks'/f'{stem}_{task}_corpus_seed42_attempt1'
                tc=root/'artifacts/checks'/f'{stem}_{task}_corpus_terminal_seed42_attempt1'
                extra=dict(view=view,task=task,encoded=str(enc),encoded_terminal=str(ec),corpus=str(corpus),verification=str(tc),
                    matching=str(root/'artifacts/stage2_prefix'/f'stage2_{city}_prefix80_full_matching_seed42_attempt1') if task=='destination' else None,
                    labels=str(root/'artifacts/stage2_destination'/f'stage2_{city}_full_destination_labels_seed42_attempt1') if task=='destination' else None)
                eid=add('encode',enc,[mid],**extra)
                cid=add('encoding_check',ec,[mid,eid],**extra)
                tid=add('task',corpus,[mid,eid,cid],**extra)
                vid=add('task_check',tc,[mid,eid,cid,tid],**extra)
                add('preflight',root/'artifacts/checks'/f'{stem}_{task}_sft_cpu_preflight_seed42_attempt1',[mid,eid,cid,tid,vid],**extra)
    return todo


def command(j):
    c=['uv','run','--frozen','python','-m',MODULES[j['stage']]]
    flags=['city','layout','tokenizer','manifest','cost_run','cost_terminal']
    if j['stage']!='model':flags+=['model_terminal']
    if j['stage'] in ['encode','encoding_check']:flags+=['view']
    if j['stage'] not in ['model','encode']:flags+=['encoded']
    if j['stage'] in ['task','task_check','preflight']:flags+=['task','encoded_terminal']
    if j['stage'] in ['task_check','preflight']:flags+=['corpus']
    if j['stage']=='preflight':flags+=['verification']
    if j.get('matching'):flags+=['matching']
    if j['stage'] in ['task','task_check','preflight'] and j.get('labels'):flags+=['labels']
    for k in flags:c+=['--'+k.replace('_','-'),j[k]]
    return c+['--output',j['output']]


def source_paths(root=ROOT):
    pending=[MODULE,TRAIN_MODULE,*MODULES.values()];seen=set();paths=set()
    while pending:
        mod=pending.pop()
        if mod in seen:continue
        seen.add(mod);p=root/'src'/Path(*mod.split('.')).with_suffix('.py')
        paths.add(str(p.relative_to(root)))
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n,ast.ImportFrom) and n.level==1:
                pending.extend(['htp_reproduction.'+n.module] if n.module else ['htp_reproduction.'+a.name for a in n.names])
            if isinstance(n,ast.Constant) and isinstance(n.value,str):
                s=n.value
                if s.startswith('src/htp_reproduction/') and s.endswith('.py'):pending.append(s[4:-3].replace('/','.'))
                elif s.isidentifier() and (root/'src/htp_reproduction'/f'{s}.py').is_file():pending.append('htp_reproduction.'+s)
    paths.update(str(p.relative_to(root)) for p in (root/'third_party/htp').rglob('*.py'))
    paths.update([PLAN,*REGISTRIES,'pyproject.toml','uv.lock','configs/stage3_e5_pilot10_cost.json',
        'configs/stage3_e5_pilot10_training.json','configs/stage3_e5_rules.json'])
    return sorted(paths)


def verify_sources(r,root=ROOT):
    hashes=r['source_code_sha256'];git=r['git_revision']
    if not hashes:raise ValueError('Empty producer source inventory')
    for name,digest in hashes.items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or sha256(p)!=digest:raise ValueError('Current producer source differs: '+name)
        key=(str(root),git,name)
        if key not in GIT_HASHES:
            GIT_HASHES[key]=hashlib.sha256(subprocess.check_output(['git','show',git+':'+name],cwd=root)).hexdigest()
        if GIT_HASHES[key]!=digest:raise ValueError('Producer Git source differs: '+name)


def manifest_path(j):return Path(j['output'])/'run.json'


def verify_worker_sources(j,r,root=ROOT):
    expected=read(root/PLAN)['worker_source_sha256'][j['stage']]
    if r.get('source_code_sha256')!=expected:raise ValueError('Incomplete worker source closure')
    verify_sources(r,root)


def training_health(todo,live,root=ROOT):
    """Audit every admitted producer, including those with no ready downstream job."""
    result={}
    for j in todo:
        out=j['tokenizer']
        if out in result:continue
        path=Path(out);q=root/'artifacts/queues'/path.name
        h=history(dict(output=out,queue=str(q)))
        if set(h)!={out,str(q)}:raise ValueError('Unknown tokenizer attempt/history: '+path.name)
        launch=read(q/'launch.json');r=read(path/'run.json')
        reg=root/f"configs/stage3_e5_pilot10_{j['layout']}_attempts_20261115.json"
        registry=read(reg)
        equals(registry,dict(kind='explicit_single_dispatch_e5_pilot10_tokenizer_registry',reviewed=True,
            automatic_retry_allowed=False),'Unreviewed training registry')
        registered=[v for v in registry['jobs'] if v['experiment_id']==path.name]
        if len(registered)!=1:raise ValueError('Missing unique registered tokenizer')
        expected=registered[0]
        equals(launch,dict(experiment_id=path.name,registry=str(reg),registry_sha256=sha256(reg),command=expected['command']),
            'Training launch/registry differs')
        equals(r,dict(kind='stage3_e5_pilot10_tokenizer_training',experiment_id=path.name,output=out,
            city=j['city'],layout=j['layout'],seed=42,population_policy=POLICY,data_fraction=.1,epochs=100,
            population_manifest=j['manifest'],population_manifest_sha256=sha256(Path(j['manifest'])/'run.json'),
            cost_run=j['cost_run'],cost_terminal=j['cost_terminal'],
            cost_run_sha256=sha256(Path(j['cost_run'])/'run.json'),cost_terminal_sha256=sha256(Path(j['cost_terminal'])/'run.json'),
            full_dispatch_allowed=False,test_dispatch_allowed=False,git_revision=launch['git_revision']), 'Wrong tokenizer identity')
        if r['source_code_sha256']!=registry['source_code_sha256']:raise ValueError('Tokenizer registry/source differs')
        verify_sources(r,root)
        matches=[p for p in live if p.get('output')==out]
        for p in matches:
            a=p.get('argv',[])
            if p.get('module')!=TRAIN_MODULE or a[a.index('-m'):]!=expected['command'][4:]:
                raise ValueError('Unexpected producer argv')
        exitpath=q/'exit.json';ex=read(exitpath) if exitpath.exists() else None
        if ex is not None and ex.get('exit_code')!=0:raise ValueError('Tokenizer failed exit')
        if r['status']=='running':
            if not matches or ex is not None:raise ValueError('Tokenizer orphan/unknown running terminal')
            result[out]=False
        elif r['status']=='completed':
            equals(r,dict(completed_epochs=100,optimizer_steps=2600,expected_optimizer_steps=2600,
                training_dataset_rows=COUNTS[j['city']]['train'],pilot_train_population_verified=COUNTS[j['city']]['train']),
                'Incomplete selected tokenizer')
            if matches:result[out]=False;continue
            if ex is None:raise ValueError('Missing tokenizer mechanical exit')
            if sha256(path/'model.pt')!=r['checkpoint_sha256']:raise ValueError('Final model SHA differs')
            result[out]=True
        else:raise ValueError('Tokenizer failed/cancelled/unknown status: '+str(r['status']))
    return result


def cpu_blockers(live,todo):
    producers={j['tokenizer'] for j in todo};result=[]
    for p in live:
        if p.get('pid')==os.getpid() or (p.get('module')==MODULE and p.get('pid')==os.getppid()):continue
        if p.get('module')==TRAIN_MODULE and p.get('output') in producers:continue
        result.append(p)
    return result


def result_contract(j,r):
    stage=j['stage'];counts=COUNTS[j['city']]
    equals(r,dict(experiment_id=j['experiment_id'],kind=KINDS[stage],status='passed' if stage in ['model','encoding_check','task_check'] else 'completed',
        city=j['city'],layout=j['layout'],seed=42,device='cpu',cpu_threads=1,command=command(j),
        full_dispatch_allowed=False,test_dispatch_allowed=False,formal_hypothesis_result=False,
        stage2_winner_verified=False,actual_budget_matched=False),'Exact E5 CPU terminal required')
    proof=r['provenance'] if stage=='model' else r['model_provenance']
    equals(proof,dict(kind='authenticated_e5_pilot10_tokenizer',city=j['city'],layout=j['layout'],architecture='E3-c',
        training_run=j['tokenizer'],population_manifest=j['manifest'],policy=POLICY,counts=counts,epochs_verified=100,
        optimizer_steps=2600,final_state_equals_epoch100=True,native_cache_pinned_at_training=True,
        cost_run_sha256=sha256(Path(j['cost_run'])/'run.json'),cost_terminal_sha256=sha256(Path(j['cost_terminal'])/'run.json')),
        'Own100epoch E5 pilot source required')
    if stage!='model':
        cert=r['model_terminal'];equals(cert,dict(path=j['model_terminal'],sha256=sha256(Path(j['model_terminal'])/'run.json')),'Own model terminal differs')
    if stage in ['encode','task']:
        equals(r,dict(counts=counts,selected_unique_coverage=sum(counts.values()),population_manifest=j['manifest'],
            population_policy=POLICY,data_fraction=.1),'Selected producer population differs')
        if set(r['splits'])!=set(counts):raise ValueError('TRAIN/VAL only')
        for s,n in counts.items():
            part=r['splits'][s];equals(part,dict(status='completed',selected_unique_coverage=True),'Incomplete split')
            if (part['summary']['samples'] if stage=='encode' else part['samples'])!=n:raise ValueError('Incomplete split count')
    if stage in ['encode','encoding_check']:equals(r,dict(view=j['view']),'View differs')
    if stage=='encoding_check':equals(r,dict(encoded=j['encoded'],counts=counts,encoded_manifest_sha256=sha256(Path(j['encoded'])/'run.json')),'Encoding terminal differs')
    if stage in ['task','task_check','preflight']:
        equals(r,dict(task=j['task']),'Task differs')
        equals(r['encoding_terminal'],dict(path=j['encoded_terminal'],sha256=sha256(Path(j['encoded_terminal'])/'run.json')),'Encoding certificate differs')
    if stage=='task':equals(r,dict(encoded_artifact=j['encoded'],tokenizer_run=j['tokenizer']),'Task source differs')
    if stage=='task_check':
        cr=read(Path(j['corpus'])/'run.json')
        equals(r,dict(corpus=j['corpus'],counts=counts,selected_unique_coverage=sum(counts.values()),source_experiment_id=cr['experiment_id'],
            source_git_revision=cr['git_revision'],source_run_sha256=sha256(Path(j['corpus'])/'run.json')),'Task terminal differs')
        if set(r['splits'])!=set(counts):raise ValueError('Terminal TRAIN/VAL only')
        for s,n in counts.items():equals(r['splits'][s],dict(rows=n,selected_unique_coverage=True,all_text_and_tokens_rebuilt=True,all_answer_boundaries_verified=True),'Partial terminal')
    if stage=='preflight':
        equals(r,dict(corpus=j['corpus'],verification=j['verification'],tokenizer_run=j['tokenizer'],population_manifest=j['manifest'],
            task_counts=counts,selected_train_rows=counts['train'],training_dispatch_allowed=False,sft_release_allowed=False,
            source_task_run_sha256=sha256(Path(j['corpus'])/'run.json'),terminal_verification_sha256=sha256(Path(j['verification'])/'run.json')),'Preflight source/release differs')
        samplers=r['complete_epoch_samplers'];n=counts['train']
        if len(samplers)!=2:raise ValueError('Two full selected epoch index proofs required')
        for i,s in enumerate(samplers):equals(s,dict(epoch=i+1,rows=n,updates=(n+63)//64,tail=n%64 or 64),'Sampler population differs')


def receipt_valid(j):
    r=read(Path(j['queue'])/'completion_receipt.json');record=read(manifest_path(j))
    equals(r,dict(job=j,command=command(j),status='completed',exit_code=0,manifest_sha256=sha256(manifest_path(j)),
        worker_git_revision=record['git_revision'],no_matching_process_after_exit=True),'Receipt mismatch')
    result_contract(j,record);return True


def ready(j,by_id,health,live):
    if not health[j['tokenizer']]:return False
    for dep in j['dependencies']:
        d=by_id[dep]
        if any(p.get('output')==d['output'] for p in live):return False
        if not history(d):return False
        receipt_valid(d)
    return True


def spawn_gated(cmd,root,env,log):
    """Expose real argv while blocked; parent must unlock before releasing pipe."""
    rd,wr=os.pipe()
    try:
        wrapper=['/bin/bash','-c',f'read -r gate <&{rd} || exit 90; [ "$gate" = go ] || exit 91; exec "$@"','--',*cmd]
        child=subprocess.Popen(wrapper,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            start_new_session=True,pass_fds=(rd,))
    except BaseException:os.close(wr);raise
    finally:os.close(rd)
    return child,wr,wrapper


def launch(j,todo,state,children,root=ROOT):
    lock=root/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        git=revision();live=processes(root);health=training_health(todo,live,root)
        if history(j) or cpu_blockers(live,todo):raise RuntimeError('Attempt/CPU reservation appeared')
        if not ready(j,{v['experiment_id']:v for v in todo},health,live):raise RuntimeError('Dependency changed')
        q=Path(j['queue']);q.mkdir(parents=True,exist_ok=False);cmd=command(j)
        entry=dict(job=j,command=cmd,git_revision=git,environment=ENV,started_utc=now(),output=j['output'],queue_pid=os.getpid())
        dump_json(q/'launch.json',entry)
        env=os.environ.copy();env.update(ENV)
        with (q/'worker.log').open('x') as log:child,pipe,wrapper=spawn_gated(cmd,root,env,log)
        try:
            entry.update(pid=child.pid,wrapper_argv=wrapper);dump_json(q/'launch.json',entry)
            children[j['output']]=dict(child=child,job=j,launch=entry);state['launches'].append(entry)
            fcntl.flock(slot,fcntl.LOCK_UN)
            os.write(pipe,b'go\n')
        finally:os.close(pipe)
    # The existing worker acquires its own CPU slot before creating output.
    # An independent race for that lock causes a retained failed attempt, never retry.


def collect(children,live,state,root=ROOT):
    for out,info in list(children.items()):
        child=info['child'];code=child.poll();j=info['job'];q=Path(j['queue'])
        matches=[p for p in live if p.get('output')==out]
        if code is None:
            if matches and manifest_path(j).exists() and not (q/'launch_observation.json').exists():
                r=read(manifest_path(j));equals(r,dict(experiment_id=j['experiment_id'],command=command(j),git_revision=info['launch']['git_revision']),'Worker import identity changed')
                dump_json(q/'launch_observation.json',dict(checked_utc=now(),processes=matches,run_sha256=sha256(manifest_path(j))))
            continue
        if not (q/'exit.json').exists():dump_json(q/'exit.json',dict(exit_code=code,finished_utc=now()))
        if code!=0:raise RuntimeError('worker_exit_'+str(code)+': '+j['experiment_id'])
        if matches:continue
        r=read(manifest_path(j));result_contract(j,r);verify_worker_sources(j,r,root)
        if r['git_revision']!=info['launch']['git_revision']:raise RuntimeError('Worker import Git changed')
        p=q/'completion_receipt.json'
        if p.exists():raise RuntimeError('Receipt exists; cannot overwrite')
        receipt=dict(job=j,command=command(j),status='completed',exit_code=0,manifest_sha256=sha256(manifest_path(j)),
            worker_git_revision=r['git_revision'],no_matching_process_after_exit=True,checked_utc=now(),
            limitation='Queue identity/source/exit receipt; worker owns deep model/data authentication, not independent numerical replay')
        dump_json(p,receipt);state['completed'].append(receipt);del children[out]


def cycle(todo,children,state,root=ROOT):
    live=processes(root);health=training_health(todo,live,root)
    collect(children,live,state,root);pending=[];complete=[];by_id={j['experiment_id']:j for j in todo}
    for j in todo:
        h=history(j)
        if j['output'] in children:continue
        if h:
            if set(h)!={j['output'],j['queue']}:raise RuntimeError('Historical/partial attempt requires review: '+j['experiment_id'])
            if any(p.get('output')==j['output'] for p in live):raise RuntimeError('Unowned live historical worker')
            receipt_valid(j);complete.append(j['experiment_id']);continue
        pending.append(dict(**j,ready=ready(j,by_id,health,live)))
    blockers=cpu_blockers(live,todo)
    state.update(checked_utc=now(),status='waiting',producer_completed_and_exited=health,verified_processes=live,
        active_outputs=list(children),pending=pending,completed_job_ids=complete,cpu_blockers=blockers)
    if not pending and not children:state['status']='completed';return
    candidate=next((j for j in pending if j['ready']),None)
    if candidate and not children and not blockers:
        j=by_id[candidate['experiment_id']]
        if subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True).strip():
            state['last_wait_reason']='waiting clean committed Git';return
        try:launch(j,todo,state,children,root)
        except BlockingIOError:state['last_wait_reason']='shared CPU slot occupied'
        state['active_outputs']=list(children)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if any(os.environ.get(k)!=v for k,v in ENV.items()):p.error('Explicit empty CUDA/single-thread environment required')
    git=revision();out=a.output.resolve()
    if out.parent!=ROOT/'artifacts/queues' or not out.name.startswith('queue_stage3_e5_pilot10_cpu_'):raise ValueError('Owned unique queue directory required')
    if history(dict(output=str(out),queue=str(out))):raise ValueError('Queue history forbids restart')
    lock=ROOT/'artifacts/gpu_locks/stage3_e5_pilot10_cpu_queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo=jobs();plan=read(ROOT/PLAN)
        equals(plan,dict(kind='explicit_e5_pilot10_cpu_pipeline_plan',reviewed=True,jobs=todo,gpu_dispatch_allowed=False,
            sft_training_dispatch_allowed=False,test_dispatch_allowed=False,full_dispatch_allowed=False,automatic_retry_allowed=False),
            'Exact reviewed CPU-only plan required')
        paths=source_paths();hashes={n:sha256(ROOT/n) for n in paths}
        training_health(todo,processes())
        for j in todo:
            if history(j):raise ValueError('Existing downstream attempt forbids new controller')
        out.mkdir(parents=True,exist_ok=False);children={}
        state=dict(status='waiting',queue_pid=os.getpid(),git_revision=git,source_code_sha256=hashes,jobs=todo,
            launches=[],completed=[],interval_seconds=30,max_concurrent_workers=1,device='cpu',cpu_threads_per_worker=1,
            population_policy=POLICY,data_fraction=.1,test_dispatch_allowed=False,full_dispatch_allowed=False,
            gpu_dispatch_allowed=False,sft_training_dispatch_allowed=False,sft_release_allowed=False,no_retries=True,started_utc=now())
        while True:
            try:
                if any(sha256(ROOT/n)!=h for n,h in hashes.items()):raise RuntimeError('Pinned source changed')
                cycle(todo,children,state)
            except BaseException as error:
                state.update(status='stopped_requires_review',reason=repr(error),checked_utc=now());dump_json(out/'state.json',state);raise
            dump_json(out/'state.json',state)
            if state['status']=='completed':return
            time.sleep(30)


if __name__=='__main__':main()
