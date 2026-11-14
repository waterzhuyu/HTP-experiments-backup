import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pytest
import torch
from test_pilot10_sft_checkpoint_audit import tiny,rows
from htp_reproduction import diagnose_pilot10_sft_replay as d
from htp_reproduction.stage2_sft_core import make_optimizer
from htp_reproduction.stage2_text import TaskCollator


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_tiny_continuous_restore_persists_all_states(tmp_path,dtype):
    def factory():
        m=tiny(dtype);m.eval()  # Original train_update normalizes modes before use.
        o,s=make_optimizer(m,1616);return m,o,s
    record={'release_gate':False}
    d.replay_probe(factory,[rows(),rows()[::-1]],TaskCollator(2),'cpu',tmp_path,{'fixture':True},record,
        autocast_bf16=dtype==torch.bfloat16)
    assert record['diagnosis']=='no_adapter_loss_mismatch_observed'
    assert record['immediate_restore_all_exact'] and record['replay_all_state_exact']
    assert record['raw_restore_modes_match'] is False
    assert len(record['state_files'])==6 and len(record['updates'])==3
    for f in record['state_files'].values():assert d.sha256(f['path'])==f['sha256']
    actual=torch.load(tmp_path/'after_restored_step2.pt',weights_only=False)
    expected=torch.load(tmp_path/'after_continuous_step2.pt',weights_only=False)
    assert d.compare(expected,actual)['all_exact']
    assert actual['frozen_parameters'] and actual['buffers']
    assert record['release_gate'] is False


@pytest.mark.parametrize('bad',['adapter','optimizer','scheduler','rng','frozen','dtype'])
def test_restore_difference_saved_before_skip(tmp_path,monkeypatch,bad):
    original=d.restore_checkpoint
    def corrupt(path,m,o,s,**kwargs):
        result=original(path,m,o,s,**kwargs)
        p=next(p for p in m.parameters() if p.requires_grad)
        if bad=='adapter':
            with torch.no_grad():p.add_(.01)
        if bad=='optimizer':next(iter(o.state.values()))['exp_avg'].add_(1)
        if bad=='scheduler':s.last_epoch+=1
        if bad=='rng':torch.rand(1)
        if bad=='frozen':
            with torch.no_grad():next(p for p in m.parameters() if not p.requires_grad).add_(.1)
        if bad=='dtype':p.data=p.data.bfloat16()
        return result
    monkeypatch.setattr(d,'restore_checkpoint',corrupt)
    def factory():
        m=tiny(torch.float32);o,s=make_optimizer(m,1616);return m,o,s
    record={};d.replay_probe(factory,[rows(),rows()],TaskCollator(2),'cpu',tmp_path,{},record,autocast_bf16=False)
    assert record['diagnosis']=='immediate_restore_difference'
    assert len(record['updates'])==2
    report=json.loads((tmp_path/'immediate_restore_comparison.json').read_text())
    assert not report['all_exact'] and any(not x['exact'] for x in report['leaves'])
    assert (tmp_path/'after_restore.pt').exists()


def test_post_replay_mismatch_has_original_tolerance_and_actual_evidence(tmp_path,monkeypatch):
    original=d.train_update;calls=0
    def corrupt(m,o,s,*args,**kwargs):
        nonlocal calls
        calls+=1;result=original(m,o,s,*args,**kwargs)
        if calls==3:
            with torch.no_grad():next(p for p in m.parameters() if p.requires_grad).add_(.02)
        return result
    monkeypatch.setattr(d,'train_update',corrupt)
    def factory():
        m=tiny(torch.float32);o,s=make_optimizer(m,1616);return m,o,s
    r={};d.replay_probe(factory,[rows(),rows()],TaskCollator(2),'cpu',tmp_path,{},r,autocast_bf16=False)
    assert r['diagnosis']=='replay_difference' and len(r['updates'])==3
    report=json.loads((tmp_path/'replay_adapter_comparison.json').read_text())
    assert report['rtol']==2e-4 and report['atol']==2e-6
    bad=[x for x in report['leaves'] if not x['within_tolerance']]
    assert bad and bad[0]['violating_elements']>0 and bad[0]['max_abs']>.019
    assert (tmp_path/'after_restored_step2.pt').exists()


def test_entered_update_retained_on_exception(tmp_path,monkeypatch):
    def fail(*args,**kwargs):raise RuntimeError('synthetic failure after entering update')
    monkeypatch.setattr(d,'train_update',fail)
    def factory():
        m=tiny(torch.float32);o,s=make_optimizer(m,1616);return m,o,s
    with pytest.raises(RuntimeError):d.replay_probe(factory,[rows(),rows()],TaskCollator(2),'cpu',tmp_path,{}, {})
    r=json.loads((tmp_path/'run.json').read_text());assert r['updates']==[dict(label='continuous_step1',status='entered')]
    assert (tmp_path/'initial.pt').exists()


@pytest.mark.parametrize('case',['nan','shape','dtype','missing','extra','int','scalar_nan','numpy'])
def test_comparison_reports_invalid_state_without_nonfinite_json(case):
    e={'x':torch.ones(3)};a=copy.deepcopy(e)
    if case=='nan':a['x'][0]=float('nan')
    if case=='shape':a['x']=torch.ones(4)
    if case=='dtype':a['x']=torch.ones(3,dtype=torch.bfloat16)
    if case=='missing':a={}
    if case=='extra':a['y']=2
    if case=='int':e={'x':torch.tensor([1])};a={'x':torch.tensor([2])}
    if case=='scalar_nan':e={'x':float('nan')};a=e.copy()
    if case=='numpy':e={'x':np.array([1,2],dtype=np.uint32)};a={'x':np.array([1,3],dtype=np.uint32)}
    report=d.compare(e,a,rtol=0,atol=0)
    assert not report['all_exact'];json.dumps(report,allow_nan=False)


def test_near_tolerance_is_not_mislabeled_exact():
    report=d.compare(torch.ones(1),torch.tensor([1.0001]))
    assert report['all_within_tolerance'] and not report['all_exact']


@pytest.mark.parametrize('field',['reviewed','new_diagnostic_id','output','failed_run','diagnostic_source_sha256','automatic_retry_allowed','sft_release_allowed','review_note','failed_state_sha256'])
def test_explicit_new_id_review_rejects_changes(tmp_path,field):
    output=tmp_path/'new_pilot10';source=tmp_path/'old';hashes={'new.py':'a'*64}
    r=dict(kind='explicit_pilot10_replay_diagnostic_review',reviewed=True,new_diagnostic_id=output.name,
        output=str(output),failed_run=str(source),diagnostic_source_sha256=hashes,automatic_retry_allowed=False,
        sft_release_allowed=False,review_note='Reviewed independent diagnostic only',failed_run_sha256='a'*64,
        failed_state_sha256='b'*64,stopped_queue_audit_sha256='c'*64)
    d.validate_review(r,output,source,hashes)
    r[field]=None
    with pytest.raises(ValueError):d.validate_review(r,output,source,hashes)


def test_real_process_argv_reserves_gpu_without_cuda(tmp_path,monkeypatch):
    monkeypatch.setattr(d,'ROOT',tmp_path)
    monkeypatch.setattr(d,'idle',lambda gpu:[1,0])
    p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)','--gpu','4'],cwd=tmp_path)
    try:
        with pytest.raises(RuntimeError,match='reserves GPU'):d.idle_unreserved(4)
        assert d.idle_unreserved(3)==[1,0]
    finally:p.terminate();p.wait(timeout=5)


@pytest.mark.parametrize('bad',['source','runtime','freeze','state','restart'])
def test_stopped_controller_binding(tmp_path,monkeypatch,bad):
    monkeypatch.setattr(d,'ROOT',tmp_path)
    monkeypatch.setattr(d,'reject_live_producer',lambda path:None)
    q=tmp_path/'artifacts/queues/old';runtime=q/'runtime';runtime.mkdir(parents=True)
    d.dump_json(runtime/'state.json',{'status':'stopped_requires_review'})
    r=dict(stopped_queue_audit=str(q/'stopped.json'),stopped_queue_runtime=str(runtime),failed_run_sha256='a'*64)
    source={'experiment_id':'failed_pilot10'}
    stop=dict(status='stopped_requires_review',automatic_retry_allowed=False,restart_original_queue_allowed=False,
        failed_experiment_id='failed_pilot10',failed_run_sha256='a'*64,failure_files_sha256={},
        controller_files_sha256={str((runtime/'state.json').relative_to(tmp_path)):d.sha256(runtime/'state.json')})
    d.verify_stop(stop,source,r)
    if bad=='source':stop['failed_experiment_id']='different'
    if bad=='runtime':r['stopped_queue_runtime']=str(q/'wrong')
    if bad=='freeze':(runtime/'state.json').write_text('{}')
    if bad=='state':
        d.dump_json(runtime/'state.json',{'status':'running'})
        stop['controller_files_sha256']={str((runtime/'state.json').relative_to(tmp_path)):d.sha256(runtime/'state.json')}
    if bad=='restart':stop['restart_original_queue_allowed']=True
    with pytest.raises(ValueError):d.verify_stop(stop,source,r)
