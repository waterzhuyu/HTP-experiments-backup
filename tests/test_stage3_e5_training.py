from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from htp_reproduction.stage2_train import MicrobatchPolicy, TrainingCollator
from htp_reproduction.stage3_e5 import E5Rule
from htp_reproduction.stage3_e5_training import (
    E5TrainingCollator, capacity_audit, train_epoch, production_dataset, fit_full_e5)
from test_stage2_native_data import fixture
from test_stage2_rqvae import model


def setup(rule=E5Rule(min_block_seconds=0), *, max_trips=64, count=9):
    original,mbr,z,geo,geo_n=fixture()
    original[0]['record']['gps_seq'][6:9]=original[0]['record']['gps_seq'][5]
    rows=[]
    for i in range(count):
        row=deepcopy(original[i%2]);row['raw_row']=3*i+2
        row['record']['traj_id']=100+i
        rows.append(row)
    collator=E5TrainingCollator(rule,mbr,z,geo,geo_n,
        MicrobatchPolicy(max_trips=max_trips),view='full_native')
    return rows,collator


def test_no_rule_matches_stage2_training_collator_exactly():
    rows,c=setup(None)
    old=TrainingCollator('E3-c',c.mbr,c.normalization,c.bank,c.bank_lengths,c.policy)(rows)
    new=c(rows)
    for key in ['raw_rows','total_points','total_blocks']:
        assert old[key]==new[key]
    for a,b in zip(old['microbatches'],new['microbatches'],strict=True):
        for key in ['points','blocks','trips']:assert a[key]==b[key]
        for key in a['inputs']:
            torch.testing.assert_close(a['inputs'][key],b['inputs'][key],rtol=0,atol=0)


def test_refinement_changes_block_denominator_but_never_point_or_trip_coverage():
    rows,c=setup(max_trips=1)
    before=deepcopy(rows)
    out=c(rows);old=setup(None)[1](rows)
    assert out['total_blocks']>old['total_blocks']
    assert out['total_points']==old['total_points']==75
    assert len(out['microbatches'])==9
    assert sum(x['blocks'] for x in out['microbatches'])==out['total_blocks']
    assert sum(x['trips'] for x in out['microbatches'])==len(rows)
    for a,b in zip(rows,before,strict=True):
        for k in ['gps_seq','time_seq','percent_dist','dxy']:
            np.testing.assert_array_equal(a['record'][k],b['record'][k])


@pytest.mark.parametrize('view',['prefix80','even','test',''])
def test_partial_view_is_rejected(view):
    _,c=setup()
    with pytest.raises(ValueError,match='complete native'):
        E5TrainingCollator(c.rule,c.mbr,c.normalization,c.bank,c.bank_lengths,c.policy,view=view)


def test_capacity_never_discards_an_oversized_trip():
    rows,c=setup()
    assert capacity_audit(rows,c.rule,c.policy)['rows']==9
    with pytest.raises(ValueError,match='exceeds'):
        capacity_audit(rows,c.rule,MicrobatchPolicy(max_padded_points=1))


class ScalarModel(torch.nn.Module):
    """Differentiable reference with independently calculable reductions."""
    def __init__(self):
        super().__init__()
        self.w=torch.nn.Parameter(torch.tensor(0.7))
    def forward(self,**batch):
        mask=torch.arange(batch['x'].shape[1])[None]<batch['lengths'][:,None]
        block_values=[]
        for i,n in enumerate(batch['lengths'].tolist()):
            for block in torch.unique(batch['block_ids'][i,:n]):
                block_values.append(batch['x'][i,:n][batch['block_ids'][i,:n]==block].mean())
        recon=(batch['x'][mask].square().mean()+.3)*self.w.square()
        quant=(torch.stack(block_values).square().mean()+.2)*(self.w-1).square()
        return dict(recon_loss=recon,quant_loss=quant,point_mask=mask,
                    codes=torch.zeros(len(block_values),4,dtype=torch.long))


def independent_reference(rows,collator,model):
    """Direct rank means + real tail, no production weight helper."""
    optim=torch.optim.SGD(model.parameters(),lr=.1)
    logical=[rows[i:i+2] for i in range(0,len(rows),2)]
    losses=[]
    for start in range(0,len(logical),4):
        ranks=logical[start:start+4];optim.zero_grad()
        loss=0
        for rank in ranks:
            micro=collator(rank)['microbatches']
            assert len(micro)==1
            out=model(**micro[0]['inputs'])
            loss=loss+(out['recon_loss']+out['quant_loss'])/len(ranks)
        losses.append(float(loss.detach()))
        loss.backward();optim.step()
    return losses


def test_weighted_microbatches_match_independent_rank_means_and_one_rank_tail():
    rows,full=setup()
    _,small=setup(max_trips=1)
    reference,actual=ScalarModel(),ScalarModel()
    losses=independent_reference(rows,full,reference)
    updates=[]
    result=train_epoch(actual,torch.optim.SGD(actual.parameters(),lr=.1),
        DataLoader(rows,batch_size=2,collate_fn=small),
        [r['raw_row'] for r in rows],device='cpu',step=6,on_update=updates.append)
    assert result['optimizer_steps']==8
    assert result['exact_unique_trips']==9 and result['microbatches']==9
    assert [u['trips'] for u in updates]==[8,1]
    assert [u['unique_trips_in_epoch'] for u in updates]==[8,9]
    assert [u['loss'] for u in updates]==pytest.approx(losses,abs=2e-7)
    torch.testing.assert_close(reference.w,actual.w,rtol=1e-6,atol=1e-7)


def test_actual_backbone_full_epoch_microbatch_updates_and_block_hits(model):
    rows,full=setup(count=3)
    _,small=setup(max_trips=1,count=3)
    left,right=deepcopy(model),deepcopy(model)
    original=deepcopy(model.backbone.encoder.conv_in.weight.detach())
    a=train_epoch(left,torch.optim.SGD(left.parameters(),lr=1e-4),
        DataLoader(rows,batch_size=2,collate_fn=full),
        [r['raw_row'] for r in rows],device='cpu')
    b=train_epoch(right,torch.optim.SGD(right.parameters(),lr=1e-4),
        DataLoader(rows,batch_size=2,collate_fn=small),
        [r['raw_row'] for r in rows],device='cpu')
    assert a['optimizer_steps']==b['optimizer_steps']==1
    assert a['exact_unique_trips']==b['exact_unique_trips']==3
    assert not torch.equal(original,right.backbone.encoder.conv_in.weight)
    for key,param in left.named_parameters():
        other=dict(right.named_parameters())[key]
        torch.testing.assert_close(param,other,rtol=3e-5,atol=3e-6)
    assert a['loss']==pytest.approx(b['loss'],rel=3e-5,abs=3e-6)
    # Every nonempty E5 block increments every codebook hit count exactly once.
    expected=full(rows)['total_blocks']
    for book in right.backbone.rq_quant.codebooks:
        assert int(book.codebook_hit.sum())==expected


@pytest.mark.parametrize('defect',['duplicate','unknown','missing','bad_points','bad_blocks','bad_actual_blocks'])
def test_corrupt_epoch_cannot_report_complete(defect):
    rows,c=setup(count=3)
    groups=[c(rows[:2]),c(rows[2:])]
    expected=[r['raw_row'] for r in rows]
    if defect=='duplicate':groups[1]['raw_rows']=[expected[0]]
    elif defect=='unknown':groups[1]['raw_rows']=[999]
    elif defect=='missing':groups=groups[:1]
    elif defect=='bad_points':groups[0]['total_points']+=1
    elif defect=='bad_blocks':groups[0]['total_blocks']+=1
    else:
        groups[0]['microbatches'][0]['blocks']+=1
        groups[0]['total_blocks']+=1
    m=ScalarModel()
    with pytest.raises(ValueError):
        train_epoch(m,torch.optim.SGD(m.parameters(),lr=.1),groups,expected,device='cpu')


@pytest.mark.parametrize('bad',[[],[1,1],[-1,2],[1.5,2.5]])
def test_bad_population_rejected_before_update(bad):
    m=ScalarModel()
    with pytest.raises(ValueError):
        train_epoch(m,torch.optim.SGD(m.parameters(),lr=.1),[],bad,device='cpu')


def test_nonfinite_loss_and_gradient_fail_before_optimizer_step():
    rows,c=setup(count=1)
    for mode in ['loss','gradient']:
        m=ScalarModel()
        if mode=='loss':
            with torch.no_grad():m.w.fill_(float('nan'))
        else:m.w.register_hook(lambda grad:grad*float('inf'))
        optim=torch.optim.SGD(m.parameters(),lr=.1)
        before=m.w.detach().clone()
        with pytest.raises(FloatingPointError):
            train_epoch(m,optim,[c(rows)],[rows[0]['raw_row']],device='cpu')
        torch.testing.assert_close(m.w,before,equal_nan=True)


def test_worker_has_no_cli_or_short_budget_and_refuses_implicit_gpu(tmp_path,monkeypatch):
    import inspect
    import htp_reproduction.stage3_e5_training as module
    assert 'epochs' not in inspect.signature(fit_full_e5).parameters
    assert 'dataset' not in inspect.signature(fit_full_e5).parameters
    assert not hasattr(module,'main')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    with pytest.raises(ValueError,match='GPU'):
        fit_full_e5(city='chengdu',rule=E5Rule(),gpu=0,output=tmp_path/'out',
                    paired_protocol_path=tmp_path/'missing')
    assert not (tmp_path/'out').exists()
    with pytest.raises(ValueError,match='Unsupported'):
        production_dataset('tiny')

