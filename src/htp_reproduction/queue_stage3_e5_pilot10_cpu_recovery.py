"""One reviewed CPU88 handoff; adopt an existing passed worker, never rerun it.

The original queue, plan, receipts and workers remain immutable. The only new
acceptance is a separate adoption receipt. The other 85 IDs stay unchanged.
"""
import argparse
import ast
import fcntl
import os
from pathlib import Path
import subprocess
import time

from . import queue_stage3_e5_pilot10_cpu as original
from .common import ROOT, dump_json, revision, sha256

MODULE = 'htp_reproduction.queue_stage3_e5_pilot10_cpu_recovery'
REVIEW = 'configs/stage3_e5_pilot10_cpu_recovery_20261115.json'
OLD_ID = 'queue_stage3_e5_pilot10_cpu_20261115_attempt1'
NEW_ID = 'queue_stage3_e5_pilot10_cpu_20261115_attempt2'
EXTRA = 'src/htp_reproduction/stage3_e5_pilot10_encoded_source.py'
ADOPTION = 'reviewed_existing_worker_adoption.json'
read, equals, now = original.read, original.equals, original.now


def worker_paths(module, root=ROOT):
    """Reproduce each worker's code_paths(entry) without importing Torch.

    Always start at the executing entry. Imported SOURCES can describe a writer
    instead of its consumer and are deliberately not used as the entry inventory.
    """
    pending = [root/'src'/Path(*module.split('.')).with_suffix('.py')]
    found = set()
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for name in [node.module] if node.module else [a.name for a in node.names]:
                    dep = root/'src/htp_reproduction'/(name.replace('.', '/')+'.py')
                    if not dep.is_file():
                        raise ValueError('Missing worker source: '+name)
                    pending.append(dep)
    found.update(root/'third_party/htp'/n for n in (
        'utils.py', 'model/rqvae.py', 'model/rq_quant.py', 'model/unet.py'))
    found.update(root/n for n in ('configs/stage3_e5_pilot10_training.json',
        'configs/stage3_e5_pilot10_cost.json', 'configs/stage3_e5_rules.json', 'pyproject.toml', 'uv.lock'))
    return sorted(str(p.relative_to(root)) for p in found)


def worker_inventories(root=ROOT):
    return {stage: {n: sha256(root/n) for n in worker_paths(module, root)}
            for stage, module in original.MODULES.items()}


def source_paths(root=ROOT):
    return sorted(set(original.source_paths(root)) | {
        'src/htp_reproduction/queue_stage3_e5_pilot10_cpu_recovery.py'})


def verify_worker(j, record, review, root=ROOT):
    expected = review['worker_source_sha256'][j['stage']]
    if record.get('source_code_sha256') != expected:
        raise ValueError('Exact complete reviewed worker source closure required')
    original.verify_sources(record, root)


def check_hashes(inventory):
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError('Nonempty evidence inventory required')
    for name, digest in inventory.items():
        if sha256(Path(name)) != digest:
            raise ValueError('Frozen evidence changed: '+name)


def no_live(outputs, live):
    if any(p.get('output') in outputs for p in live):
        raise ValueError('Reviewed producer/controller is still alive')


def check_launch(j, record, live, root=ROOT):
    queue = Path(j['queue'])
    launch = read(queue/'launch.json')
    equals(launch, dict(job=j, command=original.command(j), git_revision=record['git_revision'],
                       environment=original.ENV, output=j['output']), 'Worker launch identity differs')
    equals(read(queue/'exit.json'), dict(exit_code=0), 'Actual worker exit0 required')
    observed = read(queue/'launch_observation.json')['processes']
    if not observed or launch['pid'] not in {p['pid'] for p in observed}:
        raise ValueError('Actual launch observation required')
    for p in observed:
        equals(p, dict(module=original.MODULES[j['stage']], output=j['output'], cwd=str(root)),
               'Observed worker identity differs')
        argv = p['argv']
        if argv[argv.index('-m'):] != original.command(j)[4:] or p['start_ticks'] <= 0 or p['ppid'] <= 0:
            raise ValueError('Observed argv/parent/start ticks differ')
        if any(v['pid'] == p['pid'] and v.get('start_ticks') == p['start_ticks'] for v in live):
            raise ValueError('Observed worker process remains alive')
    no_live({j['output']}, live)
    return launch


def review_contract(review, root=ROOT):
    todo = original.jobs(root)
    old = root/'artifacts/queues'/OLD_ID
    equals(review, dict(kind='explicit_e5_pilot10_cpu_receipt_recovery_review', reviewed=True,
        new_controller_id=NEW_ID, output=str(root/'artifacts/queues'/NEW_ID), old_queue=str(old),
        jobs=todo, adopted_job_id=todo[2]['experiment_id'],
        existing_successful_job_ids=[j['experiment_id'] for j in todo[:2]], remaining_job_ids=[j['experiment_id'] for j in todo[3:]],
        automatic_retry_allowed=False, old_queue_restart_allowed=False, rerun_passed_worker_allowed=False,
        gpu_dispatch_allowed=False, sft_training_dispatch_allowed=False, sft_release_allowed=False,
        full_dispatch_allowed=False, test_dispatch_allowed=False), 'Exact one-off recovery review required')
    if not isinstance(review.get('review_note'), str) or len(review['review_note']) < 40:
        raise ValueError('Concrete recovery review note required')
    expected = worker_inventories(root)
    if review['worker_source_sha256'] != expected:
        raise ValueError('Reviewed inventories differ from all six actual entry closures')
    plan = read(root/original.PLAN)
    expected_old = {k: dict(v) for k, v in expected.items()}
    expected_old['encoding_check'].pop(EXTRA)
    if plan['worker_source_sha256'] != expected_old or plan['jobs'] != todo:
        raise ValueError('Only the exact missing consumer-entry correction is authorized')
    code = {n: sha256(root/n) for n in source_paths(root)}
    if review['controller_source_sha256'] != code:
        raise ValueError('Exact controller source inventory required')
    return todo


def frozen_paths(todo, root=ROOT):
    old = root/'artifacts/queues'/OLD_ID
    result = {old/n for n in ('state.json', 'launch.json', 'launch_observation.json', 'controller.log',
                              'stopped_engineering_failure_20261115.json')}
    result.add(root/original.PLAN)
    for i, j in enumerate(todo[:3]):
        result.add(original.manifest_path(j))
        result.update(Path(j['queue'])/n for n in ('launch.json', 'launch_observation.json', 'worker.log', 'exit.json'))
        if i < 2:
            result.add(Path(j['queue'])/'completion_receipt.json')
    return {str(p) for p in result}


def authenticate_existing(review, live, root=ROOT):
    """Read-only metadata and byte-SHA authentication; no model/RQ/FMM rerun."""
    todo = review_contract(review, root)
    if set(review['frozen_files_sha256']) != frozen_paths(todo, root):
        raise ValueError('Complete exact frozen mechanical inventory required')
    check_hashes(review['frozen_files_sha256'])
    old = root/'artifacts/queues'/OLD_ID
    no_live({str(old), *[j['output'] for j in todo]}, live)
    audit = read(old/'stopped_engineering_failure_20261115.json')
    equals(audit, dict(kind='e5_pilot10_cpu_controller_receipt_failure_stop_audit', queue=str(old),
        queue_status='stopped_requires_review', reason="ValueError('Incomplete worker source closure')",
        launch_count=3, successful_receipt_count=2, worker=todo[2]['experiment_id'], worker_status='passed',
        worker_exit_code=0, worker_result_contract_passed=True, completion_receipt_exists=False,
        missing_sources=[], unequal_common_sources=[], plan_expected_count=45, actual_source_count=46,
        extra_source={EXTRA: review['worker_source_sha256']['encoding_check'][EXTRA]},
        automatic_retry_allowed=False, old_queue_restart_allowed=False, sft_release_allowed=False), 'Frozen stop differs')
    required_audit = {str(old/n) for n in ('state.json','launch.json','launch_observation.json','controller.log')}
    required_audit |= {str(Path(todo[2]['queue'])/n) for n in ('launch.json','launch_observation.json','worker.log','exit.json')}
    required_audit |= {str(original.manifest_path(todo[2])), str(root/original.PLAN)}
    if set(audit['source_sha256']) != required_audit:
        raise ValueError('Frozen stop inventory differs')
    check_hashes(audit['source_sha256'])
    stopped = read(old/'state.json')
    equals(stopped, dict(status='stopped_requires_review', reason=audit['reason'], jobs=todo), 'Old stopped queue differs')
    if len(stopped['launches']) != 3 or len(stopped['completed']) != 2:
        raise ValueError('Only three historical launches and two receipts authorized')
    expected_old_code = dict(review['controller_source_sha256'])
    expected_old_code.pop('src/htp_reproduction/queue_stage3_e5_pilot10_cpu_recovery.py', None)
    if stopped.get('source_code_sha256') != expected_old_code:
        raise ValueError('Exact original controller source inventory required')
    original.verify_sources(stopped, root)
    for i, j in enumerate(todo):
        found = original.history(j)
        if i < 3:
            if set(found) != {j['output'], j['queue']}:
                raise ValueError('Unexpected adopted history')
        elif found:
            raise ValueError('Remaining job already attempted: '+j['experiment_id'])
    verified = {}
    for i, j in enumerate(todo[:3]):
        r = read(original.manifest_path(j))
        original.result_contract(j, r)
        verify_worker(j, r, review, root)
        launch = check_launch(j, r, live, root)
        if stopped['launches'][i] != launch:
            raise ValueError('Frozen queue launch order/identity differs')
        if i < 2:
            original.receipt_valid(j)
            if stopped['completed'][i] != read(Path(j['queue'])/'completion_receipt.json'):
                raise ValueError('Frozen successful receipt differs')
        elif (Path(j['queue'])/'completion_receipt.json').exists():
            raise ValueError('Original missing receipt must remain absent')
        if not r.get('source_sha256'):
            raise ValueError('Complete existing worker source evidence required')
        for name, digest in r['source_sha256'].items():
            if name in verified and verified[name] != digest:
                raise ValueError('Existing sources disagree')
            verified[name] = digest
    if review['adopted_source_sha256'] != read(original.manifest_path(todo[2]))['source_sha256']:
        raise ValueError('Exact passed consumer source inventory required')
    check_hashes(verified)
    # Re-read small immutable evidence after the potentially long source hashing.
    check_hashes(review['frozen_files_sha256'])
    no_live({str(old), *[j['output'] for j in todo]}, original.processes(root))
    return todo, verified


def create_adoption(review, out, verified, root=ROOT):
    j = original.jobs(root)[2]
    r = read(original.manifest_path(j))
    receipt = dict(kind='reviewed_existing_worker_adoption', job=j, command=original.command(j),
        status='completed', exit_code=0, worker_git_revision=r['git_revision'],
        manifest_sha256=sha256(original.manifest_path(j)),
        exit_sha256=sha256(Path(j['queue'])/'exit.json'),
        review=str(root/REVIEW), review_sha256=sha256(root/REVIEW),
        frozen_files_sha256=review['frozen_files_sha256'], verified_source_sha256=verified,
        complete_worker_source_sha256=r['source_code_sha256'], no_matching_process_after_exit=True,
        original_completion_receipt_written=False, worker_reexecuted=False, sft_release_allowed=False,
        checked_utc=now(), limitation='Reaccept existing exit0 bytes; no encoder/RQ/FMM/LLM numerical replay or original receipt repair')
    p=out/ADOPTION
    with p.open('x') as handle:
        import json
        json.dump(receipt,handle,indent=2);handle.write('\n')
    return dict(path=str(p),sha256=sha256(p),receipt=receipt)


def receipt_valid(j, review, adoption, root=ROOT):
    if j['experiment_id'] == review['adopted_job_id']:
        if (Path(j['queue'])/'completion_receipt.json').exists():
            raise ValueError('Original missing receipt was changed')
        if sha256(Path(adoption['path'])) != adoption['sha256'] or read(adoption['path']) != adoption['receipt']:
            raise ValueError('Adoption receipt changed')
        equals(adoption['receipt'], dict(job=j,command=original.command(j),
            manifest_sha256=sha256(original.manifest_path(j)),exit_sha256=sha256(Path(j['queue'])/'exit.json'),
            review_sha256=sha256(root/REVIEW)), 'Adopted evidence differs')
        original.result_contract(j, read(original.manifest_path(j)))
    else:
        original.receipt_valid(j)
    return True


def blockers(live, todo, out):
    allowed = {os.getpid()}
    allowed.update(p['pid'] for p in live if p['pid']==os.getppid()
                   and p.get('module')==MODULE and p.get('output')==str(out))
    return original.cpu_blockers([p for p in live if p['pid'] not in allowed],todo)


def ready(j, by_id, health, live, review, adoption, root=ROOT):
    if not health[j['tokenizer']]:
        return False
    for name in j['dependencies']:
        dep=by_id[name]
        if any(p.get('output')==dep['output'] for p in live) or not original.history(dep):
            return False
        receipt_valid(dep,review,adoption,root)
    return True


def launch(j,todo,state,children,review,adoption,out,root=ROOT):
    lock=root/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
    with lock.open('a') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
        git=revision();live=original.processes(root);health=original.training_health(todo,live,root)
        if original.history(j) or blockers(live,todo,out):
            raise RuntimeError('Attempt/CPU reservation appeared')
        if not ready(j,{v['experiment_id']:v for v in todo},health,live,review,adoption,root):
            raise RuntimeError('Dependency changed')
        queue=Path(j['queue']);queue.mkdir(parents=True,exist_ok=False);cmd=original.command(j)
        entry=dict(job=j,command=cmd,git_revision=git,environment=original.ENV,
                   started_utc=now(),output=j['output'],queue_pid=os.getpid(),recovery_controller=str(out))
        dump_json(queue/'launch.json',entry)
        env=os.environ.copy();env.update(original.ENV)
        with (queue/'worker.log').open('x') as log:
            child,pipe,wrapper=original.spawn_gated(cmd,root,env,log)
        try:
            entry.update(pid=child.pid,wrapper_argv=wrapper);dump_json(queue/'launch.json',entry)
            children[j['output']]=dict(child=child,job=j,launch=entry);state['launches'].append(entry)
            fcntl.flock(slot,fcntl.LOCK_UN);os.write(pipe,b'go\n')
        finally:
            os.close(pipe)


def collect(children,live,state,review,root=ROOT):
    for output,info in list(children.items()):
        child=info['child'];code=child.poll();j=info['job'];queue=Path(j['queue'])
        matches=[p for p in live if p.get('output')==output]
        if code is None:
            if matches and original.manifest_path(j).exists() and not (queue/'launch_observation.json').exists():
                r=read(original.manifest_path(j));equals(r,dict(experiment_id=j['experiment_id'],
                    command=original.command(j),git_revision=info['launch']['git_revision']), 'Worker import identity changed')
                dump_json(queue/'launch_observation.json',dict(checked_utc=now(),processes=matches,
                    run_sha256=sha256(original.manifest_path(j))))
            continue
        if not (queue/'exit.json').exists():
            dump_json(queue/'exit.json',dict(exit_code=code,finished_utc=now()))
        if code != 0:
            raise RuntimeError('worker_exit_'+str(code)+': '+j['experiment_id'])
        if matches:
            continue
        r=read(original.manifest_path(j));original.result_contract(j,r);verify_worker(j,r,review,root)
        if r['git_revision'] != info['launch']['git_revision']:
            raise RuntimeError('Worker import Git changed')
        p=queue/'completion_receipt.json'
        if p.exists():
            raise RuntimeError('Receipt exists; cannot overwrite')
        receipt=dict(job=j,command=original.command(j),status='completed',exit_code=0,
            manifest_sha256=sha256(original.manifest_path(j)),worker_git_revision=r['git_revision'],
            no_matching_process_after_exit=True,checked_utc=now(),
            recovery_controller=state['output'],
            limitation='Exact queue identity/source/exit receipt; deep authentication remains in worker, no numerical replay')
        dump_json(p,receipt);state['completed'].append(receipt);del children[output]


def cycle(todo,children,state,review,adoption,out,root=ROOT):
    check_hashes(review['frozen_files_sha256'])
    live=original.processes(root);health=original.training_health(todo,live,root)
    collect(children,live,state,review,root)
    by_id={j['experiment_id']:j for j in todo};pending=[];complete=[]
    owned={v['job']['experiment_id'] for v in state['launches']}
    known=set(review['existing_successful_job_ids'])|{review['adopted_job_id']}
    for j in todo:
        if j['output'] in children:
            continue
        history=original.history(j)
        if history:
            if j['experiment_id'] not in owned|known or set(history)!={j['output'],j['queue']}:
                raise RuntimeError('Unreviewed historical/partial attempt')
            no_live({j['output']},live);receipt_valid(j,review,adoption,root)
            complete.append(j['experiment_id'])
        else:
            if j['experiment_id'] in owned|known:
                raise RuntimeError('Owned attempt disappeared')
            pending.append(dict(**j,ready=ready(j,by_id,health,live,review,adoption,root)))
    busy=blockers(live,todo,out)
    state.update(status='waiting',checked_utc=now(),verified_processes=live,
        producer_completed_and_exited=health,active_outputs=list(children),pending=pending,
        completed_job_ids=complete,cpu_blockers=busy)
    if not pending and not children:
        state['status']='completed';return
    candidate=next((j for j in pending if j['ready']),None)
    if candidate and not children and not busy:
        if subprocess.check_output(['git','status','--porcelain'],cwd=root,text=True).strip():
            state['last_wait_reason']='waiting clean committed Git';return
        try:
            launch(by_id[candidate['experiment_id']],todo,state,children,review,adoption,out,root)
        except BlockingIOError:
            state['last_wait_reason']='shared CPU slot occupied'
        state['active_outputs']=list(children)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--review',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if args.review.resolve()!=ROOT/REVIEW or out!=ROOT/'artifacts/queues'/NEW_ID:
        raise ValueError('Only the explicitly reviewed new controller ID is supported')
    if any(os.environ.get(k)!=v for k,v in original.ENV.items()):
        raise ValueError('Explicit empty CUDA/single-thread environment required')
    git=revision()
    old=ROOT/'artifacts/queues'/OLD_ID
    if set(original.history(dict(output=str(out),queue=str(out))))!={str(old)} or out.exists():
        raise ValueError('Controller history forbids restart or extra recovery')
    review=read(args.review);todo=review_contract(review)
    original.verify_sources(dict(git_revision=git,source_code_sha256={
        **review['controller_source_sha256'],REVIEW:sha256(args.review)}))
    lock=ROOT/'artifacts/gpu_locks/stage3_e5_pilot10_cpu_queue.lock'
    with lock.open('a') as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (ROOT/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock').open('a') as slot:
            fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
            live=original.processes();health=original.training_health(todo,live)
            if not all(health.values()) or blockers(live,todo,out):
                raise ValueError('All reviewed training complete and no other CPU reservation required')
            out.mkdir(parents=True,exist_ok=False)
            hashes={**review['controller_source_sha256'],REVIEW:sha256(args.review)}
            state=dict(output=str(out),status='authenticating_existing_evidence',queue_pid=os.getpid(),
                git_revision=git,source_code_sha256=hashes,review=str(args.review),review_sha256=sha256(args.review),
                jobs=todo,launches=[],completed=[],existing_successful_job_ids=review['existing_successful_job_ids'],
                interval_seconds=30,max_concurrent_workers=1,device='cpu',cpu_threads_per_worker=1,
                population_policy=original.POLICY,data_fraction=.1,gpu_dispatch_allowed=False,
                sft_training_dispatch_allowed=False,sft_release_allowed=False,test_dispatch_allowed=False,
                full_dispatch_allowed=False,no_retries=True,old_queue_restart_allowed=False,started_utc=now())
            dump_json(out/'state.json',state)
            try:
                todo,verified=authenticate_existing(review,live)
                adoption=create_adoption(review,out,verified)
                state.update(adopted_receipt=adoption,adopted_existing_count=3,
                             existing_source_files_rehashed=len(verified),status='waiting')
            except BaseException as error:
                state.update(status='stopped_requires_review',reason=repr(error),checked_utc=now())
                dump_json(out/'state.json',state);raise
            dump_json(out/'state.json',state)
        children={}
        while True:
            try:
                if any(sha256(ROOT/n)!=h for n,h in hashes.items()):
                    raise RuntimeError('Pinned source or review changed')
                cycle(todo,children,state,review,adoption,out)
            except BaseException as error:
                state.update(status='stopped_requires_review',reason=repr(error),checked_utc=now())
                dump_json(out/'state.json',state);raise
            dump_json(out/'state.json',state)
            if state['status']=='completed':return
            time.sleep(30)


if __name__=='__main__':main()
