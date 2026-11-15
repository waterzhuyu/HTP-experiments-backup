"""CPU-only first-microbatch module-boundary evidence; no production dispatch CLI."""
from collections import defaultdict
import json
from pathlib import Path
import traceback

import torch

from .common import dump_json, sha256
from .diagnose_pilot10_sft_replay import compare, tensor_digest
from .diagnose_pilot10_sft_microtrace import rng_fingerprint, SOURCES as MICROTRACE_SOURCES
from .stage2_sft_core import answer_loss

SOURCES=sorted(set(MICROTRACE_SOURCES+['src/htp_reproduction/pilot10_sft_activation_boundaries.py']))
KIND='pilot10_sft_activation_boundaries_cpu_component'
RTOL=2e-4
ATOL=2e-6


def qwen_boundary_modules(model):
    """Explicit semantic sites, no fuzzy matching of arbitrary module names."""
    base=model.get_base_model() if hasattr(model,'get_base_model') else model
    if base.config.model_type!='qwen3':raise ValueError('Qwen3 boundaries required')
    body=base.model
    sites={'embedding':body.embed_tokens}
    sites.update({f'layer_{i:03d}':layer for i,layer in enumerate(body.layers)})
    sites.update(final_norm=body.norm,answer_head=base.lm_head)
    if len({id(m) for m in sites.values()})!=len(sites):raise ValueError('Aliased boundary modules')
    return sites


class BoundaryRecorder:
    """Observe CPU tensors without replacing forward outputs or tensor gradients.

    Module pre/post hooks observe invocations, including checkpoint recomputation.
    Tensor hooks observe aggregate gradients at those tensors, not per-operation
    Jacobians. Shared tensors can produce multiple observations of the same grad.
    """
    def __init__(self,path,sites,record):
        self.path=Path(path);self.sites=sites;self.record=record
        self.phase='inactive';self.handles=[];self.tensor_handles=[]
        self.stacks=defaultdict(list);self.ordinals=defaultdict(int)
        self.failure=None

    def flush(self):dump_json(self.path/'trace.json',self.record)

    def _tensor(self,value):
        if value.device.type!='cpu':raise ValueError('CPU component only; production wrapper is not implemented')
        if value.layout!=torch.strided or value.is_complex():raise ValueError('Dense real tensors required')
        copied=value.detach().cpu().contiguous().clone()
        name=f'tensors/{len(self.record["tensor_files"]):06d}.pt'
        target=self.path/name;target.parent.mkdir(exist_ok=True)
        torch.save(copied,target)
        meta=dict(file=name,file_sha256=sha256(target),**tensor_digest(copied),
            finite=bool(torch.isfinite(copied).all()),requires_grad=value.requires_grad)
        self.record['tensor_files'][name]=meta
        return meta

    def emit(self,kind,site,call_id,value=None,**metadata):
        event=dict(index=len(self.record['events']),kind=kind,site=site,call_id=call_id,
            phase=self.phase,**metadata)
        self.record['events'].append(event)
        # Save the event even if snapshotting fails; no silent loss of evidence.
        try:
            if value is not None:event['tensor']=self._tensor(value)
        except BaseException:
            event['snapshot_error']=traceback.format_exc();self.failure=event['snapshot_error'];raise
        finally:self.flush()
        return event

    def observe(self,kind,site,call_id,value):
        self.emit(kind,site,call_id,value)
        if value.requires_grad:
            def gradient(grad):
                self.emit(kind+'_gradient',site,call_id,grad)
                return None
            self.tensor_handles.append(value.register_hook(gradient))

    def pre(self,site,args,kwargs):
        call_id=f'{site}:{self.ordinals[site]}'
        self.ordinals[site]+=1;self.stacks[site].append(call_id)
        self.emit('call_enter',site,call_id)
        # Only the selected hidden/input-ID boundary, not mask/rotary/cache kwargs.
        value=args[0] if args else kwargs.get('hidden_states',kwargs.get('input_ids'))
        if not isinstance(value,torch.Tensor):raise ValueError('Expected one boundary tensor at '+site)
        self.observe('input',site,call_id,value)

    def post(self,site,output):
        if not self.stacks[site]:raise ValueError('Post hook without matching pre hook')
        call_id=self.stacks[site].pop()
        if output is None:
            # always_call also executes on exceptions and checkpoint early stop.
            # Do not call this a successful or numerically zero output.
            self.emit('call_no_output',site,call_id)
            return
        value=output[0] if isinstance(output,tuple) else output
        if not isinstance(value,torch.Tensor):raise ValueError('Expected tensor/tuple first tensor at '+site)
        self.observe('output',site,call_id,value)
        self.emit('call_return',site,call_id)

    def __enter__(self):
        try:
            for site,module in self.sites.items():
                self.handles.append(module.register_forward_pre_hook(
                    lambda m,a,k,s=site:self.pre(s,a,k),with_kwargs=True))
                self.handles.append(module.register_forward_hook(
                    lambda m,a,k,o,s=site:self.post(s,o),with_kwargs=True,always_call=True))
            return self
        except BaseException:self.close();raise

    def close(self):
        for handle in self.handles+self.tensor_handles:handle.remove()
        self.handles.clear();self.tensor_handles.clear()
        self.record['unclosed_calls']={k:list(v) for k,v in self.stacks.items() if v}
        self.flush()

    def __exit__(self,*exc):self.close()


def trace_first_microbatch_cpu(model,batch,path,*,sample_ids,update_target_tokens,autocast_bf16):
    """One forward/backward, no zero_grad/clip/step, no state restore or data loading.

    The caller supplies the same prepared model state and RNG as an uninstrumented
    first microbatch. Fresh empty gradients are required. Production GPU, source
    authentication, admission/review/locks and full three-update replay are absent.
    """
    path=Path(path)
    if (any(p.device.type!='cpu' for p in model.parameters())
            or any(b.device.type!='cpu' for b in model.buffers())
            or any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' for t in batch.values())):
        raise ValueError('CPU component only; no production CUDA entry')
    if any(p.grad is not None for p in model.parameters()):raise ValueError('First microbatch requires empty gradients')
    if set(batch)!={'input_ids','attention_mask','labels'}:raise ValueError('Explicit collated batch contract required')
    shape=batch['input_ids'].shape
    if (len(shape)!=2 or not 1<=shape[0]<=2 or any(t.shape!=shape or t.dtype!=torch.long for t in batch.values())
            or len(sample_ids)!=shape[0] or any(type(i) is not int for i in sample_ids) or len(set(sample_ids))!=len(sample_ids)
            or type(update_target_tokens) is not int or update_target_tokens<int((batch['labels'][:,1:]!=-100).sum())
            or update_target_tokens<1 or type(autocast_bf16) is not bool):
        raise ValueError('One actual microbatch with complete-update denominator required')
    sites=qwen_boundary_modules(model)
    path.mkdir(parents=True,exist_ok=False)
    record=dict(kind=KIND,status='entered',sample_ids=list(sample_ids),update_target_tokens=update_target_tokens,
        autocast_bf16=autocast_bf16,sites=list(sites),events=[],tensor_files={},
        rng_before=rng_fingerprint('cpu'),optimizer_updates=0,production_dispatch_allowed=False,
        release_gate=False,original_failure_root_cause_established=False,
        tolerance_note='Boundary differences are descriptive; original adapter/loss gate is not evaluated',
        scope='CPU first microbatch only; hidden/input-ID boundary, no attention/rotary/cache kwargs or operator internals',
        initial_parameters={n:tensor_digest(p) for n,p in model.named_parameters()},
        initial_buffers={n:tensor_digest(b) for n,b in model.named_buffers()},
        model_configuration=model.config.to_dict(),
        existing_module_hook_counts={n:dict(pre=len(m._forward_pre_hooks),post=len(m._forward_hooks))
            for n,m in model.named_modules() if m._forward_pre_hooks or m._forward_hooks},
        cpu_environment=dict(torch=torch.__version__,threads=torch.get_num_threads(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
    observer=BoundaryRecorder(path,sites,record);observer.flush()
    try:
        model.train()
        with observer:
            observer.phase='forward'
            for key,value in batch.items():observer.emit('batch',key,'batch',value)
            with torch.autocast('cpu',dtype=torch.bfloat16,enabled=autocast_bf16):
                loss=answer_loss(model,batch,update_target_tokens=update_target_tokens)
            observer.emit('loss','loss','loss',loss)
            record['loss']=float(loss.detach());record['rng_after_forward']=rng_fingerprint('cpu')
            if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite first-microbatch loss')
            observer.phase='backward';loss.backward()
            record['rng_after_backward']=rng_fingerprint('cpu')
            observer.phase='final_gradient'
            for name,param in model.named_parameters():
                if param.requires_grad:
                    observer.emit('parameter_gradient',name,name,param.grad,present=param.grad is not None)
            if observer.failure:raise ValueError('An observer callback failed: '+observer.failure)
            if any(not m['finite'] for m in record['tensor_files'].values()):raise ValueError('Nonfinite boundary evidence')
        if record['unclosed_calls']:raise ValueError('Unclosed selected module calls')
        record['status']='returned'
    except BaseException:
        record.update(status='failed',error=traceback.format_exc());raise
    finally:observer.flush()
    return record


def read_trace(path):
    """Authenticate all local component snapshots before weights_only CPU loading.

    This is artifact consistency, not producer Git/population or numerical replay.
    A future production worker must additionally bind external run/receipt hashes.
    """
    path=Path(path).resolve();trace_sha=sha256(path/'trace.json');r=json.loads((path/'trace.json').read_text())
    if (r.get('kind')!=KIND or r.get('status')!='returned' or r.get('release_gate') is not False
            or r.get('original_failure_root_cause_established') is not False
            or r.get('production_dispatch_allowed') is not False or r.get('unclosed_calls')!={}):
        raise ValueError('Completed CPU component evidence required')
    references=[];entered={};closed=set()
    valid_kinds={'batch','loss','call_enter','call_return','call_no_output','input','output','input_gradient','output_gradient','parameter_gradient'}
    for i,e in enumerate(r['events']):
        if e.get('index')!=i:raise ValueError('Event index differs')
        if e.get('kind') not in valid_kinds or e.get('phase') not in ['forward','backward','final_gradient']:
            raise ValueError('Unknown event kind/phase')
        kind=e['kind'];call=e['call_id']
        if kind=='call_enter':
            if call in entered or e['site'] not in r['sites']:raise ValueError('Call identity differs')
            entered[call]=e['site']
        elif kind in ['call_return','call_no_output','input','output','input_gradient','output_gradient']:
            if entered.get(call)!=e['site']:raise ValueError('Missing invocation identity')
            if kind in ['call_return','call_no_output']:
                if call in closed:raise ValueError('Duplicate call closure')
                closed.add(call)
        has_tensor=kind in ['batch','loss','input','output','input_gradient','output_gradient'] or (kind=='parameter_gradient' and e.get('present') is True)
        if ('tensor' in e)!=has_tensor:raise ValueError('Event tensor presence differs')
        if 'tensor' in e:references.append(e['tensor']['file'])
    if set(entered)!=closed:raise ValueError('Invocation closure differs')
    if {str(f.relative_to(path)) for f in (path/'tensors').rglob('*') if f.is_file()}!=set(r['tensor_files']):
        raise ValueError('Snapshot file inventory differs')
    if len(references)!=len(set(references)) or set(references)!=set(r['tensor_files']):raise ValueError('Complete unique tensor inventory required')
    values={}
    for name,meta in r['tensor_files'].items():
        f=path/name
        if (name!=meta['file'] or not name.startswith('tensors/') or f.suffix!='.pt'
                or f.is_symlink() or not f.resolve().is_relative_to(path/'tensors') or sha256(f)!=meta['file_sha256']):
            raise ValueError('Boundary tensor path/SHA differs')
        value=torch.load(f,map_location='cpu',weights_only=True)
        if (not isinstance(value,torch.Tensor) or tensor_digest(value)!={k:meta[k] for k in ['shape','dtype','sha256']}
                or not bool(torch.isfinite(value).all()) or meta.get('finite') is not True):
            raise ValueError('Boundary tensor metadata/finite differs')
        values[name]=value
    for e in r['events']:
        if 'tensor' in e and e['tensor']!=r['tensor_files'][e['tensor']['file']]:raise ValueError('Event tensor metadata differs')
    if sha256(path/'trace.json')!=trace_sha or any(sha256(path/n)!=m['file_sha256'] for n,m in r['tensor_files'].items()):
        raise ValueError('Evidence changed while reading')
    return r,values


def compare_boundary_traces(expected_path,actual_path,output):
    """Match invocation/phase event sequences then compare every persisted element."""
    output=Path(output)
    if output.exists():raise FileExistsError('Comparison output must be new')
    source_sha=[sha256(Path(p)/'trace.json') for p in [expected_path,actual_path]]
    e,ev=read_trace(expected_path);a,av=read_trace(actual_path)
    for key in ['sample_ids','update_target_tokens','autocast_bf16','sites','rng_before','initial_parameters','initial_buffers','model_configuration','cpu_environment']:
        if e[key]!=a[key]:raise ValueError('Paired trace input contract differs: '+key)
    def identity(event):return {k:v for k,v in event.items() if k not in ['index','tensor']}
    rows=[];first=None
    for i in range(max(len(e['events']),len(a['events']))):
        x=e['events'][i] if i<len(e['events']) else None
        y=a['events'][i] if i<len(a['events']) else None
        row=dict(index=i,event=identity(x) if x else None,actual_event=identity(y) if y else None)
        if x is None or y is None or identity(x)!=identity(y) or ('tensor' in x)!=('tensor' in y):
            row.update(exact=False,reason='event_topology_or_presence_differs')
        elif 'tensor' in x:
            row['comparison']=compare(ev[x['tensor']['file']],av[y['tensor']['file']],rtol=RTOL,atol=ATOL)
            row['exact']=row['comparison']['all_exact']
        else:row['exact']=True
        if not row['exact'] and first is None:first=i
        rows.append(row)
    result=dict(kind='cpu_activation_boundary_comparison',source_trace_sha256=source_sha,
        all_recorded_tensors_and_events_exact=first is None,first_observed_event_difference=first,events=rows,
        rng_after_forward_equal=e['rng_after_forward']==a['rng_after_forward'],
        rng_after_backward_equal=e['rng_after_backward']==a['rng_after_backward'],
        preexisting_module_hooks_equal=e['existing_module_hook_counts']==a['existing_module_hook_counts'],
        rtol=RTOL,atol=ATOL,descriptive_only=True,release_gate=False,original_failure_root_cause_established=False,
        limitations='Event order is observer order, not causal operator order. Hooks/copies/I/O perturb timing; tensor hooks may share aliases. No full unsupervised-position logits/attention internals or production provenance proof.')
    # Local post-read consistency; external signed/committed provenance is absent.
    for p,h in zip([expected_path,actual_path],result['source_trace_sha256']):
        if sha256(Path(p)/'trace.json')!=h:raise ValueError('Trace changed during comparison')
    for p,r in [(expected_path,e),(actual_path,a)]:
        if any(sha256(Path(p)/n)!=m['file_sha256'] for n,m in r['tensor_files'].items()):raise ValueError('Tensor changed during comparison')
    with output.open('x') as f:json.dump(result,f,indent=2)
    return result
