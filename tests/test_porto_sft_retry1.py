import json
from pathlib import Path

import pytest

from htp_reproduction import queue_porto_sft_retry1 as retry
from htp_reproduction.common import ROOT
from htp_reproduction.launch_downstream import build_command


def prerequisites():
    config=json.loads((ROOT/'configs/sft_porto_full_1gpu_seed42.json').read_text())
    old=dict(experiment_id=retry.OLD_ID,status='failed',city='porto',launcher_exit_code=1,
        error='torch.OutOfMemoryError: Process 169662 has14.86GiB inuse')
    launch=dict(status='failed',exit_code=1,config=config)
    audit=dict(kind='failure_evidence_audit',status='passed',checkpoint_directories=[],adapter_files=[])
    revised=dict(config,experiment_id=retry.RETRY_ID)
    return old,launch,audit,revised


def test_reviewed_failure_and_new_configs_keep_exact_full_budget():
    values=prerequisites();retry.validate_reviewed_failure(*values)
    sft=json.loads((ROOT/retry.SFT_CONFIG).read_text());assert sft==values[-1]
    cmd=build_command('sft',sft,[2],29696)
    assert '--resume' not in cmd and retry.RETRY_ID in cmd and cmd[cmd.index('--smoke-steps')+1]=='0'
    original=json.loads((ROOT/'configs/generate_porto_full_1gpu_seed42.json').read_text())
    gen=json.loads((ROOT/retry.GEN_CONFIG).read_text())
    assert {k:v for k,v in gen.items() if k not in ['experiment_id','model_run','output']}=={
        k:v for k,v in original.items() if k not in ['experiment_id','model_run','output']}
    assert gen['model_run'].endswith('_retry1') and gen['output'].endswith('_retry1') and gen['limit']==0
    build_command('generate',gen,[2],29697)
    assert all(p.name.endswith('_retry1') for p in retry.paths().values())


@pytest.mark.parametrize('defect',['running','zero_exit','wrong_failure','unknown_audit','checkpoint','adapter','budget','source','resume'])
def test_no_unknown_or_changed_failure_or_reduced_budget_auto_retry(defect):
    old,launch,audit,config=prerequisites()
    if defect=='running':old['status']='running'
    elif defect=='zero_exit':launch['exit_code']=0
    elif defect=='wrong_failure':old['error']='data assertion failed'
    elif defect=='unknown_audit':audit['status']='unknown'
    elif defect=='checkpoint':audit['checkpoint_directories']=['checkpoint-500']
    elif defect=='adapter':audit['adapter_files']=['adapter_model.safetensors']
    elif defect=='budget':config['smoke_steps']=2
    elif defect=='source':config['corpus']='64_rows'
    else:config['resume']='old_directory'
    with pytest.raises(ValueError):retry.validate_reviewed_failure(old,launch,audit,config)


@pytest.mark.parametrize('argv',[[retry.OLD_ID],['htp_reproduction.queue_porto_after_rq']])
def test_actual_live_old_argv_blocks_retry(tmp_path,monkeypatch,argv):
    root=tmp_path/'workspace';root.mkdir();proc=tmp_path/'proc';proc.mkdir();p=proc/'21';p.mkdir()
    (p/'cwd').symlink_to(root,target_is_directory=True);(p/'cmdline').write_bytes(('python\0-m\0'+'\0'.join(argv)+'\0').encode())
    monkeypatch.setattr(retry,'ROOT',root)
    with pytest.raises(RuntimeError,match='still live'):retry.reject_live_old_work(proc)
    (p/'cmdline').write_bytes(b'python\0-m\0htp_reproduction.train_stage2\0htp_chengdu_full_sft_1gpu_seed42\0')
    retry.reject_live_old_work(proc)


def test_dependency_chain_stops_before_merge_if_full_sft_gate_fails(monkeypatch):
    calls=[]
    monkeypatch.setattr(retry,'preflight',lambda:calls.append('preflight'))
    monkeypatch.setattr(retry,'gpu_stage',lambda *args:dict(status='failed'))
    class NoCPU:
        def cpu(self,*args,**kwargs):pytest.fail('Must not merge failed/incomplete SFT')
    with pytest.raises(ValueError):retry.run(NoCPU())
    assert calls==['preflight']


@pytest.mark.parametrize('relevant',[False,True])
def test_unrelated_system_cwd_does_not_block_but_inaccessible_own_target_does(tmp_path,monkeypatch,relevant):
    proc=tmp_path/'proc';proc.mkdir();p=proc/'1';p.mkdir()
    argv=retry.OLD_ID if relevant else '/usr/bin/unrelated_service'
    (p/'cmdline').write_bytes(('python\0'+argv+'\0').encode())
    resolve=Path.resolve
    def inaccessible(self,*args,**kwargs):
        if self==p/'cwd':raise PermissionError('mock /proc/cwd access restriction')
        return resolve(self,*args,**kwargs)
    monkeypatch.setattr(Path,'resolve',inaccessible)
    if relevant:
        with pytest.raises(RuntimeError,match='Cannot inspect'):retry.reject_live_old_work(proc)
    else:retry.reject_live_old_work(proc)


def test_reviewed_retry_connects_new_full_sft_to_only_new_downstream_outputs(monkeypatch):
    calls=[];monkeypatch.setattr(retry,'preflight',lambda:calls.append('preflight'))
    full=dict(status='completed',launcher_exit_code=0,kind='official_full_sft',city='porto',smoke_steps=0,
        seed=42,world_size=1,train_rows=513770,effective_batch=64,
        resolved_training_arguments=dict(num_train_epochs=2,max_steps=-1),global_step=16056,epoch=2,
        corpus_run=dict(smoke_rows=0),train_result=dict(train_loss=1.))
    def gpu(queue,key,config,port):
        calls.append((key,config,port));return full if key=='sft' else dict(launcher_exit_code=0)
    monkeypatch.setattr(retry,'gpu_stage',gpu)
    class Recorded:
        def cpu(self,name,module,args,result_path,**kw):
            calls.append((module,list(map(str,args))));assert name.endswith('_retry1')
            assert str(result_path.parent)==str(retry.paths()[module])
            assert kw==dict(success='completed',output=retry.paths()[module])
        def status(self,status,**kw):calls.append(status)
    retry.run(Recorded())
    assert [x[0] if isinstance(x,tuple) else x for x in calls]==['preflight','sft','merge','generate','decode','evaluate','completed']
    for module,args in [c for c in calls if isinstance(c,tuple) and len(c)==2]:
        assert retry.OLD_ID not in args
    assert ['--device','cpu','--batch-size','64']==calls[4][1][-4:]
