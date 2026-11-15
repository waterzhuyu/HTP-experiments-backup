"""Own E5 contracts + real tiny-Qwen CPU replay; no production/CUDA claims."""
from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from htp_reproduction.common import sha256
from htp_reproduction.stage234_pilot10 import POLICY
from htp_reproduction.stage2_sft_core import CONFIG, adapter_state, make_optimizer, restore_checkpoint
from htp_reproduction.stage2_sft_run import update_budget, index_digest
from htp_reproduction.stage2_sft_data import full_epoch_update_indices
from htp_reproduction.stage2_text import TaskCollator
import htp_reproduction.stage3_e5_pilot10_sft_engineering as run
import htp_reproduction.diagnose_pilot10_sft_replay as probe
from htp_reproduction.stage3_e5_pilot10_sft_data import VerifiedE5Pilot10TaskDataset
from test_stage3_e5_pilot10_sft_preflight import fixture
from test_stage2_sft_core import tiny


def setup(tmp_path,monkeypatch):
    c,p,_=fixture(tmp_path,monkeypatch,65)
    d=VerifiedE5Pilot10TaskDataset(c,'train',p)
    out=tmp_path/'out';out.mkdir()
    contract=dict(layout='road_only',population_policy=POLICY,data_fraction=.1,seed=42,
        full_dispatch_allowed=False,test_dispatch_allowed=False)
    record=dict(config=CONFIG.copy(),budget=update_budget(len(d)))
    calls=[]
    def factory():
        model=tiny(dropout=.05,checkpointing=True);calls.append(adapter_state(model))
        opt,sch=make_optimizer(model,record['budget']['total_updates']);return model,opt,sch
    return c,d,out,contract,record,factory,calls


@pytest.mark.parametrize("bf16",[False,True])
def test_real_engineering_then_fresh_two_epoch_kernel_and_tail(tmp_path,monkeypatch,bf16):
    c,d,out,contract,r,factory,calls=setup(tmp_path,monkeypatch)
    original_factory=factory
    if bf16:
        def factory():
            model,opt,sch=original_factory()
            for p in model.parameters():
                if not p.requires_grad:p.data=p.data.bfloat16()
            return model,opt,sch
    run.engineering(factory,d,TaskCollator(2),'cpu',out,contract,r,autocast_bf16=bf16)
    assert r['checkpoint_replay']['passed'] and r['added_token_update_verified']
    assert r['physical_optimizer_updates']==3 and r['optimizer_steps']==2
    assert r['immediate_restore_all_exact'] and len(calls)==2
    assert r['real_loss_equivalence']['passed']
    assert all(x['status']=='returned' and x['metrics']['samples']==64 for x in r['updates'])
    assert len(r['state_files'])==6 and len(r['comparison_files_sha256'])==3
    assert all(sha256(Path(v['path']))==v['sha256'] for v in r['state_files'].values())
    assert r['training_dispatch_allowed'] is False and r['sft_release_allowed'] is False
    factory=original_factory
    full=tmp_path/'full_cpu';full.mkdir();rr=dict(config=CONFIG.copy(),budget=update_budget(len(d)))
    model=run.fit_selected_epochs_cpu(factory,d,TaskCollator(2),full,contract,rr)
    assert len(calls)==3
    for k in calls[0]:assert torch.equal(calls[0][k],calls[2][k])
    assert rr['completed_epochs']==2 and rr['optimizer_steps']==4 and rr['component_cpu_validation_only']
    steps=[json.loads(x) for x in (full/'steps.jsonl').read_text().splitlines()]
    assert [x['samples'] for x in steps]==[64,1,64,1]
    assert sum(x['supervised_tokens'] for x in steps)==int(d.target_tokens.sum())*2
    assert all(e['unique_rows']==65 for e in rr['epochs'])
    reloaded,opt,sch=factory()
    assert restore_checkpoint(full/'checkpoints/epoch_002',reloaded,opt,sch,contract=contract)['global_step']==4
    for k,v in adapter_state(model).items():assert torch.equal(v,adapter_state(reloaded)[k])


@pytest.mark.parametrize('fault',['adapter','immediate','third_update'])
def test_failure_keeps_real_partial_updates_and_comparison_evidence(tmp_path,monkeypatch,fault):
    c,d,out,contract,r,factory,calls=setup(tmp_path,monkeypatch)
    original=probe.train_update;count=0
    def altered(model,*a,**kw):
        nonlocal count
        count+=1
        if fault=='third_update' and count==3:raise RuntimeError('injected third update failure')
        metrics=original(model,*a,**kw)
        if fault=='adapter' and count==3:
            with torch.no_grad():
                next(p for n,p in model.named_parameters() if 'trainable_tokens_delta' in n).add_(.1)
        return metrics
    monkeypatch.setattr(probe,'train_update',altered)
    if fault=='immediate':
        restore=probe.restore_checkpoint
        def wrong(model_path,model,*a,**kw):
            result=restore(model_path,model,*a,**kw)
            with torch.no_grad():next(p for p in model.parameters() if p.requires_grad).add_(.1)
            return result
        monkeypatch.setattr(probe,'restore_checkpoint',wrong)
    with pytest.raises((ValueError,RuntimeError)):run.engineering(factory,d,TaskCollator(2),'cpu',out,contract,r,autocast_bf16=False)
    saved=json.loads((out/'run.json').read_text())
    assert saved['sft_release_allowed'] is False and saved['optimizer_steps']==2
    assert saved['physical_optimizer_updates']==(3 if fault=='adapter' else 2)
    assert (out/'checkpoints/update_000001/state.pt').exists()
    if fault=='adapter':
        diff=json.loads((out/'replay_adapter_comparison.json').read_text())
        assert not diff['all_within_tolerance'] and any(x.get('violating_elements',0)>0 for x in diff['leaves'])
        assert saved['checkpoint_replay']['passed'] is False
    elif fault=='immediate':assert saved['immediate_restore_all_exact'] is False
    else:assert saved['updates'][-1]['status']=='entered'


def preflight_pair():
    d=SimpleNamespace(canonical_ids=np.arange(65)*3)
    class Dataset:
        canonical_ids=d.canonical_ids
        def __len__(self):return 65
    d=Dataset();current={k:{'fixture':k} for k in run.DATA_KEYS}
    pre=dict(**deepcopy(current),kind='stage3_e5_pilot10_sft_cpu_preflight',status='completed',device='cpu',cpu_threads=1,
        training_dispatch_allowed=False,sft_release_allowed=False,complete_epoch_samplers=[])
    for epoch in range(2):
        groups=list(full_epoch_update_indices(65,epoch=epoch));order=[i for g in groups for i in g]
        pre['complete_epoch_samplers'].append(dict(epoch=epoch+1,rows=65,updates=2,tail=1,
            index_sha256=index_digest(order),traj_id_order_sha256=index_digest(d.canonical_ids[order])))
    return pre,current,d


@pytest.mark.parametrize('field',run.DATA_KEYS+('complete_epoch_samplers','status','kind','training_dispatch_allowed'))
def test_foreign_preflight_never_authorizes_engineering(field):
    pre,current,d=preflight_pair();run.check_preflight(pre,current,d);pre[field]='foreign'
    with pytest.raises(ValueError):run.check_preflight(pre,current,d)


def review_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'owned',lambda p:Path(p).resolve())
    a=SimpleNamespace(city='porto',layout='road_only',task='given_route',preflight_run=tmp_path/'preflight',matching=None,labels=None,
        **{k:tmp_path/k for k in run.INPUTS})
    out=tmp_path/'pilot10_engineering'
    v=dict(kind='explicit_e5_pilot10_sft_engineering_review',reviewed=True,new_engineering_id=out.name,output=str(out),
        city=a.city,layout=a.layout,task=a.task,source_code_sha256={'source':'a'*64},
        source_paths={**{k:str(getattr(a,k)) for k in run.INPUTS},'matching':None,'labels':None},
        preflight_run=str(a.preflight_run),preflight_run_sha256='b'*64,automatic_retry_allowed=False,
        sft_release_allowed=False,original_numerical_gate_resolved=False,review_note='Separate engineering only')
    return a,out,v


@pytest.mark.parametrize('field',['kind','reviewed','new_engineering_id','output','city','layout','task','source_code_sha256',
    'source_paths','preflight_run','preflight_run_sha256','automatic_retry_allowed','sft_release_allowed','original_numerical_gate_resolved','review_note'])
def test_explicit_review_bound_to_current_own_sources(tmp_path,monkeypatch,field):
    a,out,v=review_fixture(tmp_path,monkeypatch);run.validate_review(v,out,a,{'source':'a'*64},'b'*64)
    v[field]='' if field=='review_note' else 'bad'
    with pytest.raises(ValueError):run.validate_review(v,out,a,{'source':'a'*64},'b'*64)


def test_full_mode_rejected_before_sources_gpu_or_output(tmp_path,monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('No dependent work allowed')
    for name in ['authenticate','idle_unreserved','revision']:monkeypatch.setattr(run,name,forbidden)
    a=SimpleNamespace(mode='full',output=tmp_path/'new')
    with pytest.raises(ValueError,match='numerical gate'):run.run_once(a)
    with pytest.raises(ValueError,match='numerical gate'):run.execute(a,{})
    assert not a.output.exists()


def test_two_idle_checks_and_source_slot_before_any_cuda(tmp_path,monkeypatch):
    calls=[]
    @contextmanager
    def slot():calls.append('slot_enter');yield;calls.append('slot_exit')
    monkeypatch.setattr(run,'cpu_slot',slot)
    def idle(g):
        calls.append('idle')
        if calls.count('idle')==2:raise RuntimeError('now busy')
        return [1,0]
    monkeypatch.setattr(run,'idle_unreserved',idle)
    monkeypatch.setattr(run,'authenticate',lambda *a:(calls.append('authenticate') or SimpleNamespace(evidence=None),None,None,None,None,{}))
    monkeypatch.setattr(run,'verify_code',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'set_device',lambda *a:pytest.fail('CUDA forbidden'))
    with pytest.raises(RuntimeError,match='busy'):run.execute(SimpleNamespace(mode='engineering',gpu=0),{})
    assert calls==['idle','slot_enter','authenticate','slot_exit','idle']


def test_no_retry_existing_output_or_launch_history_and_failed_record_kept(tmp_path,monkeypatch):
    monkeypatch.setattr(run,'ROOT',tmp_path);monkeypatch.chdir(tmp_path);monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    monkeypatch.setattr(run,'revision',lambda:'a'*40);monkeypatch.setattr(run,'owned',lambda p:Path(p));monkeypatch.setattr(run,'SOURCES',[])
    a=SimpleNamespace(mode='engineering',gpu=0,output=tmp_path/'artifacts/pilot10_engineering',city='porto',layout='road_only',task='given_route')
    q=tmp_path/'artifacts/queues'/a.output.name;q.mkdir(parents=True)
    with pytest.raises(FileExistsError):run.run_once(a)
    assert not a.output.exists();q.rmdir()
    def fail(*a):raise RuntimeError('synthetic source failure')
    monkeypatch.setattr(run,'execute',fail)
    @contextmanager
    def claim(*a):yield
    monkeypatch.setattr(run,'claim_gpus',claim)
    with pytest.raises(RuntimeError):run.run_once(a)
    before=(a.output/'run.json').read_bytes();r=json.loads(before)
    assert r['status']=='failed' and 'synthetic source failure' in r['error']
    with pytest.raises(FileExistsError):run.run_once(a)
    assert (a.output/'run.json').read_bytes()==before


def test_cpu_kernel_rejects_short_budget_and_nonpilot_contract(tmp_path,monkeypatch):
    c,d,out,contract,r,factory,calls=setup(tmp_path,monkeypatch)
    with pytest.raises(ValueError):run.fit_selected_epochs_cpu(factory,d,TaskCollator(2),out,contract,{'config':CONFIG,'budget':{}})
    contract['data_fraction']=1.
    with pytest.raises(ValueError):run.fit_selected_epochs_cpu(factory,d,TaskCollator(2),out,contract,r)
    assert not calls
