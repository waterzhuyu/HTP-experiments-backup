from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from htp_reproduction import stage3_e5_pilot10_cost as c
from htp_reproduction.stage3_e5 import E5Rule, e5_segments, serialize_e5, rule_road_blocks
from htp_reproduction.stage2_segments import road_blocks
from htp_reproduction.stage2_text import build_shared_tokenizer
from test_stage234_pilot10 import fixture_rows


def rules():
    return {name:E5Rule(min_block_seconds=gap) for name,gap in zip(c.VARIANTS[2:],(0,15,30,60))}


def rows():
    result=fixture_rows()
    # Include an empty repeated road occurrence, duplicate timestamp, singleton,
    # zero distance, and irregular motion instead of only uniform trajectories.
    first=result[0]['record'];first['path']=np.array([0,1,0])
    result[0]['occurrence']=np.array([0,0,0,0,2,2,2,2,2])
    first['gps_seq'][3]=first['gps_seq'][2]
    first['time_seq'][2]=first['time_seq'][1]
    result[2]['record'].update(path=np.array([1]),gps_seq=np.array([[.2,.3]]),time_seq=np.array([0.]))
    result[2]['occurrence']=np.array([0])
    return result


def test_selected_scan_retains_all_points_zero_time_and_empty_roads():
    data=rows();original=deepcopy(data);a=c.scan(data,np.array([100,101,102]),rules())
    assert a['observed_points'].tolist()==[9,17,1]
    assert a['zero_dt'].tolist()==[1,0,0]
    assert a['empty_occurrences'].tolist()==[1,0,0]
    assert a['distance_m'][-1]==0
    np.testing.assert_array_equal(a['rq_tuples'][:,2:]-a['rq_tuples'][:,:1],a['accepted_events'])
    assert c.summarize(a)['total_observed_points']==27
    for row,old in zip(data,original):
        np.testing.assert_array_equal(row['record']['gps_seq'],old['record']['gps_seq'])
        np.testing.assert_array_equal(row['record']['time_seq'],old['record']['time_seq'])


@pytest.mark.parametrize('bad',['reordered','duplicate','partial','foreign','raw_repeat','negative_raw','rule_order','nan','backwards'])
def test_rejects_population_and_input_corruption(bad):
    data=rows();ids=np.array([100,101,102]);grid=rules()
    if bad=='reordered':ids=ids[::-1]
    elif bad=='duplicate':ids[1]=100
    elif bad=='partial':data=data[:-1]
    elif bad=='foreign':data[1]['record']['traj_id']=999
    elif bad=='raw_repeat':data[1]['raw_row']=data[0]['raw_row']
    elif bad=='negative_raw':data[0]['raw_row']=-1
    elif bad=='rule_order':grid=dict(reversed(list(grid.items())))
    elif bad=='nan':data[0]['record']['gps_seq'][0,0]=np.nan
    else:data[0]['record']['time_seq'][2]=-1
    with pytest.raises(ValueError):c.scan(data,ids,grid)


def test_real_qwen_grammar_lengths_equal_formula_for_all_six_layouts():
    model='/workspace/guozuyu/htp_models/Qwen3-1.7B'
    tokenizer,_=build_shared_tokenizer(model,2)
    proof=c.tokenizer_proof(model,2)
    assert proof['alphabet_adjacency_verified']>500
    data=rows();a=c.scan(data,np.array([100,101,102]),rules())
    for i,row in enumerate(data):
        r=row['record']; layouts=[road_blocks(r['path'],row['occurrence'],r['time_seq'],variant=v) for v in ('E3-c','E3-b')]
        layouts += [rule_road_blocks(r['path'],row['occurrence'],r['time_seq'],r['gps_seq'],rule=rule)['blocks'] for rule in rules().values()]
        for j,blocks in enumerate(layouts):
            text=serialize_e5(e5_segments(blocks,[(0,0,0,0)]*sum(b.count>0 for b in blocks),num_roads=2),num_roads=2)+'<|im_end|>'
            assert len(tokenizer.encode(text,add_special_tokens=False))==a['target_tokens'][i,j]


def fixture_io(monkeypatch,tmp_path):
    root=tmp_path; (root/'artifacts/population_pilot10').mkdir(parents=True)
    population=root/'artifacts/population_pilot10';(population/'run.json').write_text('{}')
    data=rows(); ds=type('Dataset',(list,),{})(data)
    ds.record={'normalization':{'mean_dx':42.}};ds.manifest=population
    ds.source={'cfg':{'num_roads':2},'evidence':SimpleNamespace(hashes={},recheck=lambda:None)}
    cfg={'rules':'fixture'};grid=rules(); pins={'source_sha256':{},'tokenizer_proof':{'fixture':True},'source_code_sha256':{}}
    monkeypatch.setattr(c,'ROOT',root)
    monkeypatch.setattr(c,'training_population',lambda city,manifest:(ds,np.array([100,101,102])))
    monkeypatch.setattr(c,'rules_config',lambda:(cfg,grid))
    monkeypatch.setattr(c,'provenance',lambda *args:deepcopy(pins))
    monkeypatch.setattr(c,'code_paths',lambda:[])
    monkeypatch.setattr(c,'check_pins',lambda *args,**kwargs:None)
    out=root/'artifacts/cost_pilot10';out.mkdir()
    a=SimpleNamespace(city='chengdu',manifest=population,model='/explicit/tokenizer',run=out)
    r=dict(kind=c.KIND,status='running',city='chengdu',seed=42,population_policy=c.POLICY,
        data_fraction=.1,device='cpu',cpu_threads=1,full_dispatch_allowed=False,test_dispatch_allowed=False,
        training_dispatch_allowed=False,actual_budget_matched=False,formal_hypothesis_result=False,
        experiment_id=out.name,git_revision='a'*40)
    c.build(a,out,r);r['status']='completed';c.dump_json(out/'run.json',r)
    return a,out,r


def test_real_writer_to_replay_with_synthetic_selected_input(monkeypatch,tmp_path):
    a,out,r=fixture_io(monkeypatch,tmp_path)
    v=c.verify(a)
    assert v['selected_train_rows']==3 and v['all_cost_arrays_replayed'] is True
    assert r['selected_train_normalization']=={'mean_dx':42.}
    assert 'full_train_population' not in r
    assert 'Same deterministic' in v['limitation']


@pytest.mark.parametrize('bad',['rehashed_cost','rehashed_id','extra_array','extra_test_file','mean','missing_row_count','full_kind','budget_claim','wrong_manifest','wrong_base'])
def test_replay_rejects_even_rehashed_or_relabelled_products(monkeypatch,tmp_path,bad):
    a,out,r=fixture_io(monkeypatch,tmp_path)
    if bad in ('rehashed_cost','rehashed_id','extra_array'):
        with np.load(out/'train_layout_costs.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        if bad=='rehashed_cost':arrays['target_tokens'][0,0]+=1
        elif bad=='rehashed_id':arrays['traj_ids'][0]=999
        else:arrays['test']=np.array([1])
        np.savez_compressed(out/'train_layout_costs.npz',**arrays)
        r['output_sha256']['train_layout_costs.npz']=c.sha256(out/'train_layout_costs.npz')
    elif bad=='extra_test_file':(out/'test.json').write_text('{}')
    elif bad=='mean':r['summary']['layouts']['road_only']['target_tokens']['mean']+=1
    elif bad=='missing_row_count':r['processed_rows']=2
    elif bad=='full_kind':r['kind']='stage3_e5_full_train_rule_cost_preparation'
    elif bad=='budget_claim':r['actual_budget_matched']=True
    elif bad=='wrong_manifest':r['population_manifest']='/other'
    else:r['tokenizer_base']='/other'
    c.dump_json(out/'run.json',r)
    with pytest.raises(ValueError):c.verify(a)


def test_actual_flock_blocks_another_process(monkeypatch,tmp_path):
    monkeypatch.setattr(c,'ROOT',tmp_path)
    with c.cpu_slot():
        p=tmp_path/'artifacts/gpu_locks/stage234_pilot10_cpu_slot.lock'
        code='import fcntl,sys\nf=open(sys.argv[1],"a")\ntry: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError: sys.exit(7)\n'
        result=subprocess.run([sys.executable,'-c',code,str(p)],check=False)
        assert result.returncode==7


def test_current_rule_grid_and_source_closure():
    cfg,grid=c.rules_config(); assert tuple(grid)==c.VARIANTS[2:]
    paths=c.code_paths()
    for name in ['stage3_e5_pilot10_cost','stage234_pilot10','stage2_native_data','h1_sources','stage2_text','stage3_e5']:
        assert 'src/htp_reproduction/'+name+'.py' in paths
    assert 'configs/stage3_e5_rules.json' in paths and 'uv.lock' in paths


def test_source_bytes_must_match_producer_git(monkeypatch,tmp_path):
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(c,'code_paths',lambda:['module.py'])
    (tmp_path/'module.py').write_text('value=1\n')
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    subprocess.run(['git','-C',str(tmp_path),'add','module.py'],check=True)
    subprocess.run(['git','-C',str(tmp_path),'-c','user.name=Test','-c','user.email=test@example.test','commit','-qm','fixture'],check=True)
    git=subprocess.check_output(['git','-C',str(tmp_path),'rev-parse','HEAD'],text=True).strip()
    r={'source_sha256':{},'source_code_sha256':{'module.py':c.sha256(tmp_path/'module.py')},'git_revision':git}
    c.check_pins(r,producer=True)
    (tmp_path/'module.py').write_text('value=2\n');r['source_code_sha256']['module.py']=c.sha256(tmp_path/'module.py')
    with pytest.raises(ValueError,match='Producer Git'):c.check_pins(r,producer=True)
