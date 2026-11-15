import copy
import json
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from test_pilot10_sft_checkpoint_audit import tiny, rows
from test_pilot10_sft_microtrace import factory
from test_pilot10_sft_saved_boundaries import source_fixture
from htp_reproduction import diagnose_pilot10_sft_activation as d
from htp_reproduction.stage2_text import TaskCollator


def probe(path,make=factory,dtype=torch.float32,n=3):
    row=(rows()*((n+2)//3))[:n];ids=list(range(100,100+n))
    record=dict(release_gate=False,sft_release_allowed=False)
    d.trace_probe(make,[row,row[::-1]],TaskCollator(2),'cpu',path,{'synthetic':True},record,
        sample_ids=[ids,ids[::-1]],autocast_bf16=dtype==torch.bfloat16)
    return record


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_full_update_matches_uninstrumented_core_state_rng_and_metrics(tmp_path,dtype):
    batches=[rows(),rows()[::-1]];m,o,s=factory(dtype)
    expected=[d.train_update(m,o,s,b,TaskCollator(2),'cpu',autocast_bf16=dtype==torch.bfloat16) for b in batches]
    state=d.capture(m,o,s,'cpu');m,o,s=factory(dtype)
    actual=[d.traced_train_update(m,o,s,b,TaskCollator(2),'cpu',trace_dir=tmp_path/str(i),
        sample_ids=[101,102,103],autocast_bf16=dtype==torch.bfloat16) for i,b in enumerate(batches)]
    assert actual==expected and d.compare(state,d.capture(m,o,s,'cpu'),rtol=0,atol=0)['all_exact']
    t=d.read_trace_manifest(tmp_path/'1/first_micro')
    assert t['sample_ids']==[101,102] and t['update_target_tokens']==8
    assert t['status']=='returned' and t['kind']==d.KIND
    assert {e['site'] for e in t['events'] if e['kind']=='call_enter'}==set(t['sites'])
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in m.modules())


@pytest.mark.parametrize('dtype,n',[(torch.float32,3),(torch.bfloat16,3),(torch.bfloat16,64)])
def test_own_checkpoint_restore_three_updates_first_micro_only(tmp_path,dtype,n):
    r=probe(tmp_path,lambda:factory(dtype),dtype,n)
    assert r['immediate_restore_all_exact'] and r['replay_all_state_exact']
    assert len(r['updates'])==3 and all(u['status']=='returned' for u in r['updates'])
    c=r['activation_boundary_comparison'];assert c['all_recorded_tensors_and_events_exact']
    assert c['first_observed_event_difference'] is None and not c['release_gate']
    assert not r['original_failure_root_cause_established']
    t=json.loads((tmp_path/'continuous_step2/trace.json').read_text())
    assert len([e for e in t['events'] if e['stage']=='micro_backward'])==(n+1)//2
    first=json.loads((tmp_path/'continuous_step2/first_micro/trace.json').read_text())
    assert len(first['sample_ids'])==2
    assert first['update_target_tokens']==sum(sum(v!=-100 for v in x['labels'][1:]) for x in (rows()*((n+2)//3))[:n])
    assert (tmp_path/'continuous_step2/first_micro/tensors').is_dir()
    assert not (tmp_path/'continuous_step2/second_micro').exists()


@pytest.mark.parametrize('where',['forward','gradient'])
def test_boundary_difference_preserved_with_original_gate_closed(tmp_path,where):
    count=0
    def make():
        nonlocal count
        count+=1;m,o,s=factory()
        if count==2:
            layer=m.get_base_model().model.layers[0]
            if where=='forward':
                def change(_m,_a,result):
                    if isinstance(result,tuple):return (result[0]+.01,*result[1:])
                    return result+.01
                layer.register_forward_hook(change)
            else:
                def change(_m,_a,result):
                    value=result[0] if isinstance(result,tuple) else result
                    if value.requires_grad:value.register_hook(lambda g:g*1.1)
                layer.register_forward_hook(change)
        return m,o,s
    r=probe(tmp_path,make);c=r['activation_boundary_comparison']
    assert not c['all_recorded_tensors_and_events_exact'] and c['first_observed_event_difference'] is not None
    assert not c['original_failure_root_cause_established'] and not r['sft_release_allowed']


@pytest.mark.parametrize('stage',['forward','backward','nan','snapshot'])
def test_failure_keeps_partial_evidence_removes_hooks(tmp_path,monkeypatch,stage):
    m,o,s=factory();layer=m.get_base_model().model.layers[0]
    if stage=='forward':monkeypatch.setattr(layer,'forward',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('forward fixture')))
    elif stage in ['backward','nan']:
        next(p for p in m.parameters() if p.requires_grad).register_hook(
            (lambda g:g*float('nan')) if stage=='nan' else (lambda g:(_ for _ in ()).throw(RuntimeError('backward fixture'))))
    else:monkeypatch.setattr(d.DeviceBoundaryRecorder,'_tensor',lambda *a:(_ for _ in ()).throw(OSError('snapshot fixture')))
    with pytest.raises((RuntimeError,ValueError,OSError)):
        d.traced_train_update(m,o,s,rows(),TaskCollator(2),'cpu',trace_dir=tmp_path/'branch',sample_ids=[1,2,3],autocast_bf16=False)
    r=json.loads((tmp_path/'branch/first_micro/trace.json').read_text());assert r['status']=='failed'
    assert r['events'] and not any(x._forward_hooks or x._forward_pre_hooks for x in m.modules())
    assert not r['release_gate']


@pytest.mark.parametrize('what',['kind','status','event','phase','call','extra_file','sha','inventory','denominator','initial','dtype','path'])
def test_reader_rejects_corruption_and_pair_identity(tmp_path,what):
    probe(tmp_path);path=tmp_path/'restored_step2/first_micro';r=json.loads((path/'trace.json').read_text())
    if what=='kind':r['kind']=d.boundaries.KIND
    elif what=='status':r['status']='entered'
    elif what=='event':r['events'][0]['index']=5
    elif what=='phase':r['events'][0]['phase']='invalid'
    elif what=='call':next(e for e in r['events'] if e['kind']=='call_return')['call_id']='absent'
    elif what=='extra_file':(path/'tensors/extra.pt').write_text('unexpected')
    elif what=='sha':next(iter(r['tensor_files'].values()))['file_sha256']='0'*64
    elif what=='inventory':r['tensor_files'].pop(next(iter(r['tensor_files'])))
    elif what=='denominator':r['update_target_tokens']+=1
    elif what=='initial':r['initial_parameters']['synthetic']={}
    elif what=='dtype':next(iter(r['tensor_files'].values()))['dtype']='torch.float64'
    elif what=='path':next(iter(r['tensor_files'].values()))['file']='../outside.pt'
    d.dump_json(path/'trace.json',r)
    with pytest.raises((ValueError,KeyError)):
        d.compare_boundary_traces(tmp_path/'continuous_step2/first_micro',path,tmp_path/'new.json')


def chain(tmp_path,monkeypatch):
    root,source,receipt,binding=source_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(d,'ROOT',root);monkeypatch.setattr(d.micro,'SOURCES',list(binding['producer_source_sha256']))
    monkeypatch.setattr(d,'reject_live_producer',lambda p:None)
    output=root/'artifacts/diagnostics/new_pilot10_activation';pins=d.verify_microtrace_metadata(binding,output)
    path=root/'artifacts/diagnostics/synthetic_pilot10_analysis';path.mkdir()
    q=root/'artifacts/queues'/path.name;q.mkdir(parents=True)
    names=['analysis_source.py','analysis_common.py','pyproject.toml','uv.lock']
    for n in names:(root/n).write_text('# fixture source\n')
    subprocess.run(['git','add',*names],cwd=root,check=True)
    subprocess.run(['git','-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','analysis fixture'],cwd=root,check=True)
    git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    monkeypatch.setattr(d.saved,'SOURCES',names);producer={n:d.sha256(root/n) for n in names}
    results={}
    for n in ['continuous_step2_reference.json','restored_step2_reference.json','paired_gradient_reference.json']:
        d.dump_json(path/n,{'synthetic':True});results[n]=d.sha256(path/n)
    r=dict(kind='pilot10_saved_boundary_cpu_analysis',status='analysis_completed',experiment_id=path.name,output=str(path),
        device='cpu',cpu_threads=1,model_constructions=0,forward_calls=0,optimizer_step_calls=0,analyzed_boundary_files=8,
        source_inputs_sha256=pins,source_code_sha256=producer,git_revision=git,result_files_sha256=results,**d.FLAGS)
    d.dump_json(path/'run.json',r)
    rec=dict(kind='explicit_saved_boundary_analysis_completion_receipt',status='analysis_completed_engineering_only',
        experiment_id=path.name,exit_code=0,no_matching_process_after_exit=True,manifest_path=str(path/'run.json'),
        manifest_sha256=d.sha256(path/'run.json'),git_revision=git,source_input_count=len(pins),source_inputs_sha_all_equal=True,
        source_code_count=len(producer),current_and_producer_git_sha_all_equal=True,result_files_sha256=results,
        release_gate=False,sft_release_allowed=False,automatic_retry_allowed=False,original_failure_root_cause_established=False)
    for field,name in [('exit_sha256','exit.json'),('launch_sha256','launch.json'),('launch_observation_sha256','launch_observation.json'),('worker_log_sha256','worker.log')]:
        d.dump_json(q/name,dict(exit_code=0,synthetic=True));rec[field]=d.sha256(q/name)
    d.dump_json(q/'completion_receipt.json',rec)
    inputs=json.loads((source/'run.json').read_text())['source_inputs_sha256'];failed=next(Path(n).parent for n in inputs if Path(n).name=='run.json')
    stop=next(n for n in inputs if Path(n).name.startswith('stopped_'))
    review=dict(kind='explicit_pilot10_activation_diagnostic_review',reviewed=True,new_diagnostic_id=output.name,output=str(output),
        failed_run=str(failed),diagnostic_source_sha256={'fixture':'a'*64},review_note='fixture only',automatic_retry_allowed=False,
        sft_release_allowed=False,original_numerical_gate_resolved=False,failed_run_sha256=d.sha256(failed/'run.json'),
        failed_state_sha256=d.sha256(failed/'checkpoints/update_000001/state.pt'),stopped_queue_audit=stop,
        stopped_queue_audit_sha256=d.sha256(Path(stop)),microtrace_binding=binding,
        analysis_binding=dict(analysis=str(path),receipt=str(q/'completion_receipt.json'),run_sha256=d.sha256(path/'run.json'),
            receipt_sha256=d.sha256(q/'completion_receipt.json'),producer_source_sha256=producer))
    return root,failed,output,review


def test_complete_prior_chain_metadata_only_never_deserializes_old_pt(tmp_path,monkeypatch):
    root,failed,output,review=chain(tmp_path,monkeypatch)
    monkeypatch.setattr(torch,'load',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Old tensor loaded')))
    d.validate_review(review,output,failed,{'fixture':'a'*64})
    r=d.verify_predecessors(review,failed,output)
    assert r['prior_tensor_states_loaded'] is False and len(r['source_inputs_sha256'])==80


@pytest.mark.parametrize('change',['micro_sha','micro_source','micro_evidence','analysis_sha','analysis_source','analysis_result',
    'analysis_exit','mechanical','link','source_identity','producer_git','short_inputs','release'])
def test_complete_chain_rejects_changed_or_rehashed_contract(tmp_path,monkeypatch,change):
    root,failed,output,review=chain(tmp_path,monkeypatch);b=review['analysis_binding'];path=Path(b['analysis']);receipt=Path(b['receipt'])
    r=json.loads((path/'run.json').read_text());rec=json.loads(receipt.read_text())
    if change=='micro_sha':review['microtrace_binding']['microtrace_run_sha256']='0'*64
    elif change=='micro_source':(root/'producer_0.py').write_text('changed')
    elif change=='micro_evidence':(Path(review['microtrace_binding']['microtrace'])/'initial.pt').write_text('changed')
    elif change=='analysis_sha':b['run_sha256']='0'*64
    elif change=='analysis_source':(root/'analysis_source.py').write_text('changed')
    elif change=='analysis_result':(path/'continuous_step2_reference.json').write_text('changed')
    elif change=='analysis_exit':rec['exit_code']=1
    elif change=='mechanical':d.dump_json(receipt.parent/'exit.json',dict(exit_code=1));rec['exit_sha256']=d.sha256(receipt.parent/'exit.json')
    elif change=='link':r['source_inputs_sha256'][next(iter(r['source_inputs_sha256']))]='f'*64
    elif change=='source_identity':review['failed_run_sha256']='f'*64
    elif change=='producer_git':r['git_revision']='bad'
    elif change=='short_inputs':r['source_inputs_sha256'].pop(next(iter(r['source_inputs_sha256'])))
    elif change=='release':r['release_gate']=True
    if change in ['link','producer_git','short_inputs','release']:
        d.dump_json(path/'run.json',r);b['run_sha256']=d.sha256(path/'run.json');rec['manifest_sha256']=b['run_sha256'];rec['git_revision']=r['git_revision']
    if change in ['analysis_exit','mechanical','link','producer_git','short_inputs','release']:
        d.dump_json(receipt,rec);b['receipt_sha256']=d.sha256(receipt)
    with pytest.raises((ValueError,subprocess.CalledProcessError)):d.verify_predecessors(review,failed,output)


@pytest.mark.parametrize('field',['kind','reviewed','new_diagnostic_id','microtrace_binding','analysis_binding','automatic_retry_allowed',
    'sft_release_allowed','original_numerical_gate_resolved','diagnostic_source_sha256'])
def test_new_review_required(tmp_path,monkeypatch,field):
    root,failed,output,review=chain(tmp_path,monkeypatch);review[field]=None
    with pytest.raises(ValueError):d.validate_review(review,output,failed,{'fixture':'a'*64})


def test_production_cli_rejects_cpu_env_before_output(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');monkeypatch.setattr(sys,'argv',['diagnostic','--review',str(tmp_path/'none'),
        '--failed-run',str(tmp_path/'failed'),'--gpu','0','--output',str(tmp_path/'new_pilot10')])
    with pytest.raises(SystemExit):d.main()
    assert not (tmp_path/'new_pilot10').exists()


def main_fixture(tmp_path,monkeypatch):
    from contextlib import contextmanager
    root,failed,output,review=chain(tmp_path,monkeypatch);monkeypatch.chdir(root)
    names=['entry.py','pyproject.toml','uv.lock']
    for n in names:(root/n).write_text('# independent entry fixture\n')
    monkeypatch.setattr(d,'SOURCES',names)
    review['diagnostic_source_sha256']={n:d.sha256(root/n) for n in names}
    reviewpath=root/'configs/activation.json';d.dump_json(reviewpath,review)
    subprocess.run(['git','add','entry.py','pyproject.toml','uv.lock','configs/activation.json'],cwd=root,check=True)
    subprocess.run(['git','-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','entry fixture'],cwd=root,check=True)
    monkeypatch.setattr(d,'revision',lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip())
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    for n in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:monkeypatch.setenv(n,'2')
    @contextmanager
    def lock(*args):
        import fcntl
        with (root/'fixture.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
    monkeypatch.setattr(d,'claim_gpus',lock)
    # Separate real test flock, not real GPU or production CPU admission.
    @contextmanager
    def cpu_lock():
        import fcntl
        with (root/'fixture_cpu.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
    monkeypatch.setattr(d,'cpu_slot',cpu_lock);monkeypatch.setattr(d,'idle_unreserved',lambda g:(1,0))
    monkeypatch.setattr(sys,'argv',['activation','--review',str(reviewpath),'--failed-run',str(failed),'--gpu','0','--output',str(output)])
    return root,output,reviewpath


@pytest.mark.parametrize('failure',[False,True])
def test_entry_retains_failure_and_success_and_forbids_all_id_history(tmp_path,monkeypatch,failure):
    root,output,reviewpath=main_fixture(tmp_path,monkeypatch)
    def execute(a,r,review):
        r['synthetic_execution']=True
        (a.output/'evidence.json').write_text('{"fixture": true}')
        if failure:raise RuntimeError('Injected source rejection')
        r['diagnosis']='fixture_only'
    monkeypatch.setattr(d,'execute',execute)
    try:
        if failure:
            with pytest.raises(RuntimeError,match='Injected'):d.main()
        else:d.main()
        r=json.loads((output/'run.json').read_text())
        assert r['status']==('diagnostic_failed' if failure else 'diagnostic_completed')
        assert r['evidence_files_sha256']=={'evidence.json':d.sha256(output/'evidence.json')}
        assert all(r[k] is v for k,v in d.FLAGS.items())
        with pytest.raises(FileExistsError):d.main()
        assert json.loads((output/'run.json').read_text())==r
    finally:torch.set_num_threads(1)


def test_history_without_output_and_uncommitted_review_refused(tmp_path,monkeypatch):
    root,output,reviewpath=main_fixture(tmp_path,monkeypatch)
    q=root/'artifacts/queues'/output.name;q.mkdir(parents=True)
    with pytest.raises(FileExistsError):d.main()
    assert not output.exists()
    reviewpath.write_text(reviewpath.read_text()+'\n')
    with pytest.raises(ValueError,match='committed'):d.main()


def test_stream_reader_only_weights_only_cpu_tensor_files(tmp_path,monkeypatch):
    probe(tmp_path);original=torch.load;calls=[]
    def load(path,**kw):
        calls.append(path)
        assert kw.get('map_location')=='cpu' and kw.get('weights_only') is True
        assert 'tensors' in Path(path).parts
        return original(path,**kw)
    monkeypatch.setattr(torch,'load',load)
    r=d.compare_boundary_traces(tmp_path/'continuous_step2/first_micro',tmp_path/'restored_step2/first_micro',tmp_path/'second.json')
    assert calls and r['all_recorded_tensors_and_events_exact']


def test_actual_live_predecessor_output_detected(tmp_path):
    # Existing shared production helper inspects real /proc, excluding consumer references.
    worker=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)','--output',str(tmp_path)])
    try:
        with pytest.raises(ValueError):d.reject_live_producer(tmp_path.resolve())
    finally:worker.terminate();worker.wait()
