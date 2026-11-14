from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from htp_reproduction import stage3_e5_pilot10_training as t
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage3_e5_training import row_layout
from test_stage3_e5_pilot10_cost import fixture_io


def bound_inputs(tmp_path,monkeypatch):
    a,build,r=fixture_io(monkeypatch,tmp_path)
    # Same real synthetic cost writer/replayer; production city scale and
    # source authentication are fixtures, not a real selected city run.
    replay=t.cost.verify(a)
    ds,ids=t.cost.training_population(a.city,a.manifest)
    ds.indices=np.array([x['raw_row'] for x in ds]);ds.source['cfg'].update(batch_size=512,optimizer={'n_epochs':100})
    ds.source['evidence']=Evidence()
    terminal=tmp_path/'artifacts/cost_terminal_pilot10';terminal.mkdir()
    record=dict(kind=t.cost.KIND+'_verification',status='passed',city=a.city,seed=42,
        population_policy=t.POLICY,data_fraction=.1,device='cpu',cpu_threads=1,
        full_dispatch_allowed=False,test_dispatch_allowed=False,training_dispatch_allowed=False,
        actual_budget_matched=False,formal_hypothesis_result=False,experiment_id=terminal.name,
        git_revision='b'*40,source_code_sha256={},**replay)
    (terminal/'run.json').write_text(json.dumps(record))
    (tmp_path/'configs').mkdir();(tmp_path/t.CONFIG).write_text('{}')
    monkeypatch.setattr(t,'ROOT',tmp_path)
    monkeypatch.setattr(t,'CITY_COUNTS',{'chengdu':{'train':30}})
    monkeypatch.setattr(t,'protocol',lambda:{'fixture':True})
    monkeypatch.setattr(t,'verify_code',lambda *a:None)
    return a,build,terminal,record,ds


@pytest.mark.parametrize('layout',t.LAYOUTS)
def test_actual_cost_writer_replay_binds_exact_training_support(tmp_path,monkeypatch,layout):
    a,build,terminal,record,ds=bound_inputs(tmp_path,monkeypatch)
    got,rule,b=t.inputs(a.city,a.manifest,build,terminal,layout)
    assert got is ds and b['layout']==layout
    expected=sum(sum(x.count>0 for x in row_layout(row,rule)) for row in ds)
    assert b['quantized_supports_per_epoch']==expected
    assert b['observed_points_per_epoch']==27
    assert str(terminal/'run.json') in ds.source['evidence'].hashes
    assert str(build/'train_layout_costs.npz') in ds.source['evidence'].hashes


@pytest.mark.parametrize('defect',['running','wrong_source','wrong_digest','wrong_city','partial','gate','wrong_git','rehashed_cost'])
def test_cost_terminal_or_rehashed_arrays_cannot_release_training(tmp_path,monkeypatch,defect):
    a,build,terminal,r,ds=bound_inputs(tmp_path,monkeypatch)
    if defect=='running':r['status']='running'
    elif defect=='wrong_source':r['source_run']='/foreign'
    elif defect=='wrong_digest':r['producer_run_sha256']='0'*64
    elif defect=='wrong_city':r['city']='porto'
    elif defect=='partial':r['selected_train_rows']=2
    elif defect=='gate':r['actual_budget_matched']=True
    elif defect=='wrong_git':r['producer_git']='0'*40
    else:
        with np.load(build/'train_layout_costs.npz') as z:d={k:z[k] for k in z.files}
        d['rq_tuples'][0,2]+=1;np.savez_compressed(build/'train_layout_costs.npz',**d)
        br=json.loads((build/'run.json').read_text());br['output_sha256']['train_layout_costs.npz']=t.sha256(build/'train_layout_costs.npz')
        (build/'run.json').write_text(json.dumps(br));r['producer_run_sha256']=t.sha256(build/'run.json')
    (terminal/'run.json').write_text(json.dumps(r))
    with pytest.raises(ValueError):t.inputs(a.city,a.manifest,build,terminal,'rule_gap0s')


def test_source_inventory_requires_producer_git_even_if_current_sha_is_rehashed(tmp_path,monkeypatch):
    worker=tmp_path/'source.py';worker.write_text('original=1\n')
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    for cmd in (['git','add','source.py'],['git','-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture']):
        subprocess.run(cmd,cwd=tmp_path,check=True)
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tmp_path,text=True).strip()
    monkeypatch.setattr(t,'ROOT',tmp_path)
    r={'git_revision':revision,'source_code_sha256':{'source.py':t.sha256(worker)}}
    t.verify_code(r,Evidence(),['source.py'])
    worker.write_text('changed=2\n');r['source_code_sha256']['source.py']=t.sha256(worker)
    with pytest.raises(ValueError,match='producer Git'):t.verify_code(r,Evidence(),['source.py'])


def test_frozen_protocol_and_dependency_closure():
    cfg=t.protocol();names=t.code_paths()
    assert cfg['epochs']==100 and not cfg['actual_budget_matched']
    assert t.CONFIG in names and 'src/htp_reproduction/stage234_pilot10.py' in names
    assert 'src/htp_reproduction/stage3_e5_training.py' in names
    assert 'third_party/htp/model/rqvae.py' in names
    assert len(names)==len(set(names))
    assert t.rule_for('road_only') is None
    with pytest.raises(ValueError):t.rule_for('fixed8_road')


def test_gpu_guard_rejects_occupied_card_and_wrong_visibility_before_output(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    with pytest.raises(ValueError,match='GPU'):
        t.fit_pilot10_e5(city='chengdu',layout='road_only',manifest=tmp_path,cost_run=tmp_path,
            cost_terminal=tmp_path,gpu=0,output=tmp_path/'pilot10')
    assert not (tmp_path/'pilot10').exists()
    monkeypatch.setattr(t,'idle',lambda gpu:(_ for _ in ()).throw(RuntimeError('busy GPU')))
    with pytest.raises(RuntimeError):t.idle_unreserved(0)


def test_real_worker_argv_reserves_gpu_and_live_output(tmp_path,monkeypatch):
    import sys
    import time
    monkeypatch.setattr(t,'ROOT',tmp_path)
    target=tmp_path/'artifacts/producer_pilot10'
    code="import time; time.sleep(10) # htp_reproduction.fixture"
    child=subprocess.Popen([sys.executable,'-c',code,'--gpu','7','--output',str(target)],cwd=tmp_path)
    try:
        # Popen has returned after successful exec; argv/cwd are kernel evidence.
        with pytest.raises(RuntimeError,match='reserved'):
            t.idle_unreserved(7)
        with pytest.raises(RuntimeError,match='still alive'):
            t.no_live_output(target)
    finally:
        child.terminate();child.wait(timeout=5)
    t.no_live_output(target)
