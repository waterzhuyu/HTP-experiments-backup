import copy
import json
from pathlib import Path

import pytest
import torch

from htp_reproduction import pilot10_sft_activation_boundaries as mod
from htp_reproduction.audit_pilot10_sft_replay import equal_tree
from htp_reproduction.diagnose_pilot10_sft_microtrace import rng_fingerprint
from htp_reproduction.stage2_sft_core import (answer_loss,make_optimizer,restore_checkpoint,save_checkpoint,train_update)
from htp_reproduction.stage2_text import TaskCollator
from test_pilot10_sft_checkpoint_audit import tiny,rows


def batch():return TaskCollator(2)(rows()[:2])

def grad(model):return {n:p.grad.detach().clone() if p.grad is not None else None for n,p in model.named_parameters() if p.requires_grad}

def trace(model,path,dtype=torch.float32):
    return mod.trace_first_microbatch_cpu(model,batch(),path,sample_ids=[101,102],update_target_tokens=8,autocast_bf16=dtype==torch.bfloat16)


def setup(dtype,checkpointing):
    model=tiny(dtype)
    if not checkpointing:model.gradient_checkpointing_disable()
    return model


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[True,False])
def test_hooks_preserve_real_cpu_loss_grad_rng_values_and_modes(tmp_path,dtype,checkpointing):
    expected=setup(dtype,checkpointing);expected.train()
    before={n:p.detach().clone() for n,p in expected.named_parameters()}
    with torch.autocast('cpu',dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):
        loss=answer_loss(expected,batch(),update_target_tokens=8)
    loss.backward();g=grad(expected);rng=rng_fingerprint('cpu')
    actual=setup(dtype,checkpointing);r=trace(actual,tmp_path/'actual',dtype)
    assert r['loss']==float(loss.detach()) and equal_tree(g,grad(actual))
    assert rng==rng_fingerprint('cpu') and all(m.training for m in actual.modules())
    assert equal_tree(before,{n:p.detach() for n,p in actual.named_parameters()})
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in actual.modules())
    loaded,values=mod.read_trace(tmp_path/'actual')
    assert loaded['status']=='returned' and values
    assert any(e['kind']=='output_gradient' and e['site']=='answer_head' for e in r['events'])
    recompute=[e for e in r['events'] if e['kind']=='call_enter' and e['phase']=='backward']
    assert bool(recompute)==checkpointing
    if checkpointing:
        assert {e['site'] for e in recompute}=={'layer_000','layer_001'}
        assert any(e['kind']=='call_no_output' and e['phase']=='backward' for e in r['events'])
    assert r['unclosed_calls']=={} and r['optimizer_updates']==0


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_own_cpu_step1_restore_then_first_micro_has_exact_boundary_evidence(tmp_path,dtype):
    model=tiny(dtype);o,s=make_optimizer(model,1616)
    train_update(model,o,s,rows(),TaskCollator(2),'cpu',autocast_bf16=dtype==torch.bfloat16)
    save_checkpoint(tmp_path/'step1',model,o,s,contract={'fixture':'tiny'},progress={'global_step':1})
    opt_before=copy.deepcopy(o.state_dict());sched_before=copy.deepcopy(s.state_dict())
    trace(model,tmp_path/'continuous',dtype)
    assert equal_tree(opt_before,o.state_dict()) and equal_tree(sched_before,s.state_dict())
    restored=tiny(dtype);ro,rs=make_optimizer(restored,1616)
    restore_checkpoint(tmp_path/'step1',restored,ro,rs,contract={'fixture':'tiny'})
    trace(restored,tmp_path/'restored',dtype)
    comparison=mod.compare_boundary_traces(tmp_path/'continuous',tmp_path/'restored',tmp_path/'compare.json')
    assert comparison['all_recorded_tensors_and_events_exact']
    assert comparison['rng_after_backward_equal'] and comparison['rng_after_forward_equal']
    assert comparison['first_observed_event_difference'] is None
    assert comparison['release_gate'] is False
    with pytest.raises(FileExistsError):mod.compare_boundary_traces(tmp_path/'continuous',tmp_path/'restored',tmp_path/'compare.json')


@pytest.mark.parametrize('injection',['activation','gradient'])
def test_real_boundary_perturbation_saved_and_localized_without_rootcause_claim(tmp_path,injection):
    trace(tiny(torch.float32),tmp_path/'reference')
    model=tiny(torch.float32);site=mod.qwen_boundary_modules(model)['layer_001']
    def alter(m,args,output):
        value=output[0] if isinstance(output,tuple) else output
        if injection=='activation':
            result=value+0.01
            return (result,*output[1:]) if isinstance(output,tuple) else result
        if value.requires_grad:value.register_hook(lambda g:g*1.01)
    handle=site.register_forward_hook(alter)
    trace(model,tmp_path/'changed');handle.remove()
    c=mod.compare_boundary_traces(tmp_path/'reference',tmp_path/'changed',tmp_path/'c.json')
    first=c['events'][c['first_observed_event_difference']]['event']
    assert first['kind']==('output' if injection=='activation' else 'output_gradient')
    assert first['site']=='layer_001'
    assert c['descriptive_only'] and c['original_failure_root_cause_established'] is False


@pytest.mark.parametrize('failure',['forward','backward','snapshot','nan'])
def test_failure_keeps_entered_partial_files_and_removes_hooks(tmp_path,monkeypatch,failure):
    model=tiny(torch.float32);site=mod.qwen_boundary_modules(model)['layer_001']
    def explode(*a,**k):raise RuntimeError('injected')
    if failure=='forward':monkeypatch.setattr(site,'forward',explode)
    elif failure=='backward':next(p for p in model.parameters() if p.requires_grad).register_hook(explode)
    elif failure=='nan':next(p for p in model.parameters() if p.requires_grad).register_hook(lambda g:g*float('nan'))
    else:
        original=mod.BoundaryRecorder._tensor
        def partial(self,value):
            if len(self.record['tensor_files'])==5:raise OSError('injected disk failure')
            return original(self,value)
        monkeypatch.setattr(mod.BoundaryRecorder,'_tensor',partial)
    with pytest.raises((RuntimeError,OSError,ValueError)):trace(model,tmp_path/'failed')
    r=json.loads((tmp_path/'failed/trace.json').read_text())
    assert r['status']=='failed' and r['events'] and list((tmp_path/'failed/tensors').glob('*.pt'))
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    with pytest.raises(ValueError):mod.read_trace(tmp_path/'failed')
    with pytest.raises((FileExistsError,ValueError)):trace(model,tmp_path/'failed')


@pytest.mark.parametrize('bad',['empty_ids','duplicate_ids','str_id','denominator','batch_size','dtype','keys','gradient','gpu'])
def test_entry_rejections_before_output_creation(tmp_path,bad):
    model=tiny(torch.float32);b=batch();ids=[101,102];denom=8
    if bad=='empty_ids':ids=[]
    elif bad=='duplicate_ids':ids=[101,101]
    elif bad=='str_id':ids=['101',102]
    elif bad=='denominator':denom=1
    elif bad=='batch_size':b=TaskCollator(2)(rows());ids=[1,2,3]
    elif bad=='dtype':b['labels']=b['labels'].float()
    elif bad=='keys':b['extra']=b['labels']
    elif bad=='gradient':next(p for p in model.parameters() if p.requires_grad).grad=torch.zeros_like(next(p for p in model.parameters() if p.requires_grad))
    elif bad=='gpu':b['labels']=torch.empty(b['labels'].shape,device='meta',dtype=torch.long)
    with pytest.raises(ValueError):mod.trace_first_microbatch_cpu(model,b,tmp_path/'bad',sample_ids=ids,update_target_tokens=denom,autocast_bf16=False)
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('tamper',['bytes','path','metadata','inventory','event_metadata','index','status','release'])
def test_reader_rejects_inconsistent_artifact_before_comparison(tmp_path,tamper):
    trace(tiny(torch.float32),tmp_path/'trace');p=tmp_path/'trace/trace.json';r=json.loads(p.read_text())
    name=next(iter(r['tensor_files']))
    if tamper=='bytes':(tmp_path/'trace'/name).write_bytes(b'broken')
    elif tamper=='path':r['tensor_files'][name]['file']='../escape.pt'
    elif tamper=='metadata':r['tensor_files'][name]['dtype']='torch.float64'
    elif tamper=='inventory':del r['tensor_files'][name]
    elif tamper=='event_metadata':next(e for e in r['events'] if 'tensor' in e)['tensor']['finite']=False
    elif tamper=='index':r['events'][0]['index']=7
    elif tamper=='status':r['status']='failed'
    elif tamper=='release':r['release_gate']=True
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError):mod.read_trace(tmp_path/'trace')


def test_same_input_contract_required_and_topology_difference_retained(tmp_path):
    trace(tiny(torch.float32),tmp_path/'a')
    m=tiny(torch.float32);m.gradient_checkpointing_disable();trace(m,tmp_path/'b')
    c=mod.compare_boundary_traces(tmp_path/'a',tmp_path/'b',tmp_path/'c.json')
    assert not c['all_recorded_tensors_and_events_exact'] and any(e.get('reason')=='event_topology_or_presence_differs' for e in c['events'])
    p=tmp_path/'b/trace.json';r=json.loads(p.read_text());r['sample_ids'][0]=999;p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='contract'):mod.compare_boundary_traces(tmp_path/'a',tmp_path/'b',tmp_path/'new.json')

@pytest.mark.parametrize('change',['event_kind','phase','call_id','closure','extra_snapshot','initial_parameter'])
def test_additional_contract_corruption(tmp_path,change):
    trace(tiny(torch.float32),tmp_path/'a');trace(tiny(torch.float32),tmp_path/'b')
    p=tmp_path/'b/trace.json';r=json.loads(p.read_text())
    if change=='event_kind':r['events'][0]['kind']='operator_claim'
    elif change=='phase':r['events'][0]['phase']='invented'
    elif change=='call_id':next(e for e in r['events'] if e['kind']=='output')['call_id']='missing:99'
    elif change=='closure':next(e for e in r['events'] if e['kind']=='call_return')['kind']='call_enter'
    elif change=='extra_snapshot':torch.save(torch.tensor(1),tmp_path/'b/tensors/extra.pt')
    else:next(iter(r['initial_parameters'].values()))['sha256']='0'*64
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError):mod.compare_boundary_traces(tmp_path/'a',tmp_path/'b',tmp_path/'c.json')
    assert not (tmp_path/'c.json').exists()
