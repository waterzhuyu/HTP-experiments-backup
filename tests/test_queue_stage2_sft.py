import json

from htp_reproduction.common import sha256
from htp_reproduction.queue_stage2_sft import already_owned,job,process_jobs,readiness


def prepare(item):
    item['corpus'].mkdir(parents=True);(item['corpus']/'run.json').write_text('{}')
    item['verification'].parent.mkdir(parents=True)
    item['verification'].write_text(json.dumps({'status':'passed','source_run_sha256':sha256(item['corpus']/'run.json')}))


def test_only_verified_data_and_successful_real_check_enable_dispatch(tmp_path):
    engineering=job('chengdu','engineering',tmp_path);full=job('chengdu','full',tmp_path)
    assert not readiness(engineering,tmp_path)[0];prepare(engineering)
    assert readiness(engineering,tmp_path)[0] and not readiness(full,tmp_path)[0]
    engineering['output'].mkdir(parents=True)
    p=engineering['output']/'run.json';p.write_text(json.dumps({'status':'failed'}))
    assert not readiness(full,tmp_path)[0]
    p.write_text(json.dumps({'status':'completed','checkpoint_replay':{'passed':True}}))
    assert readiness(full,tmp_path)[0]
    (engineering['corpus']/'run.json').write_text('{"changed":true}')
    assert not readiness(engineering,tmp_path)[0]


def test_existing_artifact_or_true_argv_never_relaunched(tmp_path):
    item=job('porto','engineering',tmp_path);proc=tmp_path/'proc';proc.mkdir();p=proc/'123';p.mkdir()
    argv=['python','-m','htp_reproduction.stage2_sft_run','--output',str(item['output'])]
    (p/'cmdline').write_bytes(b'\0'.join(x.encode() for x in argv)+b'\0')
    live=process_jobs(proc);assert len(live)==1 and already_owned(item,live)
    (p/'cmdline').unlink();assert not process_jobs(proc) and not already_owned(item,[])
    item['queue'].mkdir(parents=True);assert already_owned(item,[])
