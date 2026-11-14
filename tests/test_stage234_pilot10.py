import math
import numpy as np
import pytest
import torch
import yaml
from htp_reproduction.stage234_pilot10 import select_positions, fit_normalization, CITY_COUNTS
from htp_reproduction.stage2_pilot10_train import TrainingCollator, MicrobatchPolicy, weighted_micro_loss, construct_model
from htp_reproduction.stage2_rqvae import Stage2BlockRQVAE
from htp_reproduction.common import UPSTREAM, load_upstream
load_upstream()
from model.rqvae import RQVAE


@pytest.mark.parametrize('city',list(CITY_COUNTS))
@pytest.mark.parametrize('split',['train','validation'])
def test_exact_count_order_invariant_pairing(city,split):
    ids=np.arange(CITY_COUNTS[city][split],dtype=np.int64)*13+71
    p=select_positions(ids,city,split);shuffled=ids[::-1]
    assert len(p)==len(ids)//10
    np.testing.assert_array_equal(ids[p],shuffled[select_positions(shuffled,city,split)])
    assert np.all(np.diff(ids[p])>0)
    assert len(np.unique(p))==len(p)


@pytest.mark.parametrize('ids,city,split',[(np.array([1]*20),'chengdu','train'),(np.arange(30),'chengdu','test'),
    (np.arange(30.),'porto','train'),(np.arange(-1,30),'chengdu','validation'),(np.arange(3),'porto','train')])
def test_bad_selection_fails(ids,city,split):
    with pytest.raises(ValueError):select_positions(ids,city,split)


def test_normalization_only_selected_training():
    rows=[dict(dxy=np.array([[1.,2.],[3.,7.]]),percent_dist=np.array([.1,.8])),
          dict(dxy=np.array([[5.,9.]]),percent_dist=np.array([.3]))]
    z=fit_normalization(rows)
    assert z['mean_dx']==3
    assert z['std_dx']==np.std([1.,3.,5.])
    assert z['mean_percent_dist']==np.mean([.1,.8,.3])
    with pytest.raises(ValueError):fit_normalization([dict(dxy=np.ones((2,2)),percent_dist=np.ones(2))])


def fixture_rows():
    rows=[]
    for i,n in enumerate([9,17,5]):
        t=np.arange(n,dtype=np.float64);occ=np.array([0]*(n//2)+[1]*(n-n//2))
        rows.append(dict(record=dict(traj_id=100+i,path=np.array([0,1]),gps_seq=np.stack([.1+.002*t,.2+.001*t],1),
            time_seq=t*10,dxy=np.stack([.002*t,.001*t],1),percent_dist=t*.01),occurrence=occ,
            ambiguous=False,raw_row=i))
    return rows


@pytest.mark.parametrize('variant',['E3-a','E3-b','E3-c'])
def test_real_original_model_cpu_update_and_loss_denominators(variant):
    torch.set_num_threads(1);torch.manual_seed(42)
    cfg=yaml.safe_load((UPSTREAM/'config/chengdu/stage1_config.yaml').read_text());cfg['dropout']=0.
    base,model=construct_model(cfg,torch.randn(2,128),variant)
    assert base.encoder.num_resolution == 3 and len(cfg['Unet']['ch_multi']) == 4
    rows=fixture_rows();z=fit_normalization([r['record'] for r in rows])
    bank=torch.tensor([[[.1,.2],[.2,.3]],[[.2,.3],[.4,.5]]]);lengths=torch.tensor([2,2])
    coll=TrainingCollator(variant,dict(min_lon=0,min_lat=0,max_lon=1,max_lat=1),z,bank,lengths,MicrobatchPolicy(max_trips=1))
    before=[r['record']['gps_seq'].copy() for r in rows];group=coll(rows)
    assert group['total_points']==31 and group['raw_rows']==[0,1,2]
    expected=sum((len(r['record']['gps_seq'])+7)//8 for r in rows) if variant=='E3-a' else (7 if variant=='E3-b' else 6)
    assert group['total_blocks']==expected
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4);initial=base.encoder.conv_in.weight.detach().clone()
    for m in group['microbatches']:
        out=model(**m['inputs']);loss=weighted_micro_loss(out,m['points'],m['blocks'],group['total_points'],group['total_blocks'],1)
        assert torch.isfinite(loss);loss.backward()
        codes=out['code'] if variant=='E3-a' else out['codes']
        assert int((codes[...,0]>=0).sum())==m['blocks']
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    opt.step();assert not torch.equal(initial,base.encoder.conv_in.weight)
    for r,prev in zip(rows,before):np.testing.assert_array_equal(r['record']['gps_seq'],prev)


def test_pilot_tail_budget():
    for n in [51653,51377]:
        ranks=math.ceil(n/512);represented=[min(512,n-i*512) for i in range(ranks)]
        assert sum(represented)==n and min(represented)>0
        assert math.ceil(ranks/4)*100==2600
    assert math.ceil(51653/64)*2==1616
    assert math.ceil(51377/64)*2==1606

@pytest.mark.parametrize('city',['chengdu','porto'])
def test_real_city_configuration_uses_actual_encoder_depth(city):
    cfg=yaml.safe_load((UPSTREAM/f'config/{city}/stage1_config.yaml').read_text())
    for variant in ['E3-a','E3-b','E3-c']:
        base,model=construct_model(cfg,torch.zeros(2,128),variant)
        assert base.encoder.num_resolution==3
    cfg['Unet']['ch_multi']=[1,2,4]
    with pytest.raises(ValueError):construct_model(cfg,torch.zeros(2,128),'E3-c')
