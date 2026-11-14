import copy
import hashlib
import json
from pathlib import Path
import subprocess
import pytest
import torch
from test_pilot10_sft_checkpoint_audit import tiny,rows
from htp_reproduction import diagnose_pilot10_sft_microtrace as d
from htp_reproduction.stage2_text import TaskCollator


def factory(dtype=torch.float32):
    m=tiny(dtype);m.eval();o,s=d.make_optimizer(m,1616);return m,o,s


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_trace_matches_pinned_core_math_state_rng_and_metrics(tmp_path,dtype):
    m,o,s=factory(dtype);expected=[]
    for batch in [rows(),rows()[::-1]]:
        expected.append(d.train_update(m,o,s,batch,TaskCollator(2),'cpu',autocast_bf16=dtype==torch.bfloat16))
    state=d.capture(m,o,s,'cpu');m,o,s=factory(dtype);actual=[]
    for i,batch in enumerate([rows(),rows()[::-1]]):
        actual.append(d.traced_train_update(m,o,s,batch,TaskCollator(2),'cpu',trace_dir=tmp_path/str(i),
            sample_ids=[42,43,44],autocast_bf16=dtype==torch.bfloat16))
    assert actual==expected and d.compare(state,d.capture(m,o,s,'cpu'),rtol=0,atol=0)['all_exact']
    trace=json.loads((tmp_path/'1/trace.json').read_text())
    assert trace['status']=='returned' and trace['supervised_tokens']==8
    micros=[e for e in trace['events'] if e['stage']=='micro_input']
    assert [x['sample_ids'] for x in micros]==[[42,43],[44]]
    assert set(micros[0]['batch'])=={'input_ids','attention_mask','labels'}
    assert len(trace['files'])==4
    before=torch.load(tmp_path/'1/before_optimizer.pt',weights_only=False)
    after=torch.load(tmp_path/'1/after_optimizer.pt',weights_only=False)
    assert before['scheduler']==after['scheduler']  # Saved before scheduler.step.
    mapping=trace['optimizer_name_map'];assert len(mapping)==len(before['parameters'])
    for row in mapping:
        assert before['parameters'][row['name']].shape==before['optimizer']['state'][row['slot']]['exp_avg'].shape
        assert int(after['optimizer']['state'][row['slot']]['step'])==2


def probe(tmp_path,make=factory,dtype=torch.float32):
    r={'release_gate':False,'sft_release_allowed':False}
    d.trace_probe(make,[rows(),rows()[::-1]],TaskCollator(2),'cpu',tmp_path,{'synthetic':True},r,
        sample_ids=[[11,12,13],[13,12,11]],autocast_bf16=dtype==torch.bfloat16)
    return r


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_tiny_restore_compares_two_micro_traces_and_boundary_values(tmp_path,dtype):
    r=probe(tmp_path,lambda:factory(dtype),dtype)
    assert r['immediate_restore_all_exact'] and r['replay_all_state_exact']
    assert len(r['updates'])==3 and r['raw_restore_modes_match'] is False
    c=r['microtrace_comparison'];assert c['first_observed_difference'] is None
    assert all(x['all_exact'] for x in c['boundaries'].values())
    assert len([e for e in c['events'] if e['stage']=='micro_backward'])==2
    assert not r['release_gate'] and not r['sft_release_allowed'] and not c['original_failure_root_cause_established']


def test_gradient_difference_is_localized_before_clip_and_optimizer(tmp_path):
    calls=0
    def make():
        nonlocal calls
        calls+=1;m,o,s=factory()
        if calls==2:
            next(p for p in m.parameters() if p.requires_grad).register_hook(lambda g:g*1.02)
        return m,o,s
    r=probe(tmp_path,make);c=r['microtrace_comparison']
    assert c['first_observed_difference']=={'stage':'micro_backward:0','field':'accumulated_gradients'}
    assert not c['boundaries']['preclip_gradients']['all_exact']
    assert c['events'][3]['nonexact_gradient_names']
    assert not r['original_failure_root_cause_established']


def test_clip_difference_is_distinct_from_raw_gradient_difference(tmp_path,monkeypatch):
    original=torch.nn.utils.clip_grad_norm_;calls=0
    def change(params,*args,**kwargs):
        nonlocal calls
        calls+=1;params=list(params);result=original(params,*args,**kwargs)
        if calls==3:
            for p in params:
                if p.grad is not None:p.grad.mul_(.99)
        return result
    monkeypatch.setattr(torch.nn.utils,'clip_grad_norm_',change)
    c=probe(tmp_path)['microtrace_comparison']
    assert c['boundaries']['preclip_gradients']['all_exact']
    assert c['first_observed_difference']=={'stage':'postclip','field':'postclip_gradients'}
    assert not c['boundaries']['postclip_gradients']['all_exact']


def test_optimizer_difference_is_distinct_from_gradient_and_clip(tmp_path):
    calls=0
    def make():
        nonlocal calls
        calls+=1;m,o,s=factory()
        if calls==2:
            old=o.step
            def step(*args,**kwargs):
                result=old(*args,**kwargs)
                with torch.no_grad():next(p for p in m.parameters() if p.requires_grad).add_(.01)
                return result
            o.step=step
        return m,o,s
    c=probe(tmp_path,make)['microtrace_comparison']
    assert c['boundaries']['preclip_gradients']['all_exact'] and c['boundaries']['postclip_gradients']['all_exact']
    assert c['boundaries']['before_optimizer']['all_exact']
    assert c['first_observed_difference']=={'stage':'after_optimizer','field':'after_optimizer'}


def test_nonfinite_gradients_retain_micro_evidence_without_invalid_json(tmp_path):
    m,o,s=factory();next(p for p in m.parameters() if p.requires_grad).register_hook(lambda g:g*float('nan'))
    with pytest.raises(RuntimeError):d.traced_train_update(m,o,s,rows(),TaskCollator(2),'cpu',
        trace_dir=tmp_path/'trace',sample_ids=[1,2,3],autocast_bf16=False)
    r=json.loads((tmp_path/'trace/trace.json').read_text());assert r['status']=='entered'
    bad=[g for e in r['events'] if e['stage']=='micro_backward' for g in e['accumulated_gradients'].values() if g.get('finite') is False]
    assert bad and all(g['l2_float64'] is None for g in bad)
    assert (tmp_path/'trace/preclip_gradients.pt').exists()


def test_mapping_uses_actual_optimizer_identity_not_shape_or_assumed_order():
    m,o,s=factory();o.param_groups[0]['params'].reverse()
    mapping=d.optimizer_name_map(m,o);names={id(p):n for n,p in m.named_parameters()}
    assert mapping[0]['name']==names[id(o.param_groups[0]['params'][0])]
    o.param_groups[0]['params'].append(o.param_groups[0]['params'][0])
    with pytest.raises(ValueError,match='bijective'):d.optimizer_name_map(m,o)


@pytest.mark.parametrize('what',['sha','path','status','event','identity','input'])
def test_trace_consumer_rejects_invalid_files_and_reports_changed_identity(tmp_path,what):
    probe(tmp_path);p=tmp_path/'restored_step2/trace.json';r=json.loads(p.read_text())
    if what=='sha':(tmp_path/'restored_step2/preclip_gradients.pt').write_bytes(b'changed')
    if what=='path':r['files']['preclip_gradients']['path']='/tmp/wrong.pt'
    if what=='status':r['status']='entered'
    if what=='event':r['events'][2]['stage']='wrong'
    if what=='identity':r['sample_ids'][0]+=1
    if what=='input':r['events'][1]['batch']['labels']['sha256']='f'*64
    d.dump_json(p,r)
    if what in ['identity','input']:
        c=d.compare_traces(tmp_path/'continuous_step2',tmp_path/'restored_step2',tmp_path/'new_compare.json')
        assert c['first_observed_difference']['stage']==('identity' if what=='identity' else 'micro_input:0')
    else:
        with pytest.raises(ValueError):d.compare_traces(tmp_path/'continuous_step2',tmp_path/'restored_step2',tmp_path/'bad.json')


def review(tmp_path):
    output=tmp_path/'new_pilot10';source=tmp_path/'failed'
    return dict(kind='explicit_pilot10_microtrace_diagnostic_review',reviewed=True,new_diagnostic_id=output.name,
        output=str(output),failed_run=str(source),diagnostic_source_sha256={'new.py':'d'*64},automatic_retry_allowed=False,
        sft_release_allowed=False,review_note='Independent new microtrace; unchanged numeric protocol',failed_run_sha256='a'*64,
        failed_state_sha256='b'*64,stopped_queue_audit_sha256='c'*64,prior_diagnostic=str(tmp_path/'prior'),
        prior_diagnostic_receipt=str(tmp_path/'receipt.json'),prior_diagnostic_run_sha256='e'*64,
        prior_diagnostic_receipt_sha256='f'*64)


@pytest.mark.parametrize('field',['kind','reviewed','new_diagnostic_id','diagnostic_source_sha256','prior_diagnostic',
    'prior_diagnostic_receipt','prior_diagnostic_run_sha256','prior_diagnostic_receipt_sha256','automatic_retry_allowed','sft_release_allowed'])
def test_new_explicit_review_cannot_reuse_old_registration_or_omit_predecessor(tmp_path,field):
    r=review(tmp_path);d.validate_review(r,tmp_path/'new_pilot10',tmp_path/'failed',{'new.py':'d'*64})
    r[field]=None
    with pytest.raises(ValueError):d.validate_review(r,tmp_path/'new_pilot10',tmp_path/'failed',{'new.py':'d'*64})


@pytest.mark.parametrize('bad',[None,'run','receipt','comparison','producer','source'])
def test_predecessor_binds_same_failure_exit_and_comparison_hashes(tmp_path,monkeypatch,bad):
    monkeypatch.setattr(d,'ROOT',tmp_path);monkeypatch.setattr(d,'reject_live_producer',lambda p:None)
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    source=tmp_path/'source.py';source.write_text('# source fixture\n')
    subprocess.run(['git','add','source.py'],cwd=tmp_path,check=True)
    subprocess.run(['git','-c','user.name=Fixture','-c','user.email=f@x','commit','-qm','fixture'],cwd=tmp_path,check=True)
    git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tmp_path,text=True).strip()
    old=tmp_path/'artifacts/diagnostics/old_pilot10';old.mkdir(parents=True)
    failed=tmp_path/'artifacts/checks/failed';receipt=tmp_path/'artifacts/queues/old/receipt.json'
    files={}
    for name in ['immediate_restore_comparison.json','replay_adapter_comparison.json','replay_all_state_comparison.json']:
        d.dump_json(old/name,{'fixture':True});files[name]=d.sha256(old/name)
    r=dict(kind='pilot10_sft_replay_diagnostic',status='diagnostic_completed',diagnosis='replay_difference',
        experiment_id=old.name,source_experiment_id=failed.name,source_inputs_sha256={str(failed/'run.json'):'a'*64},
        release_gate=False,sft_release_allowed=False,evidence_files_sha256=files,source_code_sha256={'source.py':d.sha256(source)},git_revision=git)
    d.dump_json(old/'run.json',r);runsha=d.sha256(old/'run.json')
    rec=dict(kind='explicit_diagnostic_completion_receipt',status='completed_with_replay_difference',experiment_id=old.name,
        exit_code=0,no_matching_process_after_exit=True,manifest_path=str(old/'run.json'),manifest_sha256=runsha,
        git_revision=git,release_gate=False,sft_release_allowed=False,automatic_retry_allowed=False)
    d.dump_json(receipt,rec)
    rev=dict(prior_diagnostic=str(old),prior_diagnostic_receipt=str(receipt),prior_diagnostic_run_sha256=runsha,
        prior_diagnostic_receipt_sha256=d.sha256(receipt),failed_run_sha256='a'*64)
    if bad=='run':(old/'run.json').write_text('{}')
    if bad=='receipt':
        rec['exit_code']=1;d.dump_json(receipt,rec);rev['prior_diagnostic_receipt_sha256']=d.sha256(receipt)
    if bad=='comparison':(old/'replay_adapter_comparison.json').write_text('{}')
    if bad=='producer':
        def alive(p):raise ValueError('producer alive')
        monkeypatch.setattr(d,'reject_live_producer',alive)
    if bad=='source':source.write_text('# changed\n')
    if bad is None:
        result=d.verify_predecessor(rev,failed);assert result['prior_tensor_states_loaded'] is False
    else:
        with pytest.raises(ValueError):d.verify_predecessor(rev,failed)


def test_immediate_restore_error_keeps_evidence_and_skips_third_update(tmp_path,monkeypatch):
    original=d.restore_checkpoint
    def corrupt(*args,**kwargs):
        result=original(*args,**kwargs)
        with torch.no_grad():next(p for p in args[1].parameters() if p.requires_grad).add_(.1)
        return result
    monkeypatch.setattr(d,'restore_checkpoint',corrupt)
    r=probe(tmp_path)
    assert r['diagnosis']=='immediate_restore_difference' and len(r['updates'])==2
    assert (tmp_path/'after_restore.pt').exists() and not (tmp_path/'restored_step2').exists()


def test_trace_exception_keeps_entered_physical_update_and_partial_evidence(tmp_path,monkeypatch):
    original=d.answer_loss;calls=0
    def fail(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('injected second micro failure')
        return original(*args,**kwargs)
    monkeypatch.setattr(d,'answer_loss',fail)
    with pytest.raises(RuntimeError,match='injected'):probe(tmp_path)
    run=json.loads((tmp_path/'run.json').read_text())
    assert [x['status'] for x in run['updates']]==['returned','entered']
    trace=json.loads((tmp_path/'continuous_step2/trace.json').read_text())
    assert trace['status']=='entered' and trace['events'][-1]['stage']=='micro_input' and trace['events'][-1]['offset']==2


def test_existing_trace_directory_is_never_reused(tmp_path):
    m,o,s=factory();path=tmp_path/'old';path.mkdir();(path/'kept.txt').write_text('original')
    with pytest.raises(FileExistsError):d.traced_train_update(m,o,s,rows(),TaskCollator(2),'cpu',trace_dir=path,
        sample_ids=[1,2,3],autocast_bf16=False)
    assert (path/'kept.txt').read_text()=='original' and not (path/'trace.json').exists()
