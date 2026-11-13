import types
import numpy as np
import pytest
import torch
from hierarchical_tokenizer.detail_flow import TemporalFlowHead,conditional_path,pack_sequences


def test_flow_path_endpoint_derivative_and_constant_velocity_solver():
    torch.set_num_threads(2);torch.manual_seed(2)
    y=torch.randn(2,3,2);noise=torch.randn_like(y);t=torch.tensor([.2,.7])
    x,v=conditional_path(y,noise,t)
    later,_=conditional_path(y,noise,t+1e-3)
    torch.testing.assert_close((later-x)/1e-3,v,rtol=2e-4,atol=2e-4)
    end,_=conditional_path(y,noise,torch.ones(2));torch.testing.assert_close(end,y+.01*noise)
    head=TemporalFlowHead(steps=32);mask=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.bool)
    head.velocity=types.MethodType(lambda self,h,x,t,m:torch.ones_like(x)*m[:,:,None]*.25,head)
    output=head.integrate(torch.zeros(2,3,64),noise,mask)
    torch.testing.assert_close(output,(noise+.25)*mask[:,:,None],rtol=1e-5,atol=1e-6)


def test_flow_masks_padding_and_never_mixes_blocks():
    torch.manual_seed(42);head=TemporalFlowHead();torch.nn.init.normal_(head.output.weight)
    x=torch.randn(2,7,64);noise=torch.randn(2,7,2);mask=torch.tensor([[1,1,1,0,0,0,0],[1,1,1,1,1,1,1]],dtype=torch.bool);t=torch.tensor([.3,.8])
    a=head.velocity(x,noise,t,mask)
    x[0,3:]=1e5;noise[0,3:]=-1e5;x[1]*=100
    b=head.velocity(x,noise,t,mask)
    torch.testing.assert_close(a[0],b[0],rtol=0,atol=0)
    solo=head.velocity(x[:1,:3],noise[:1,:3],t[:1],mask[:1,:3])
    torch.testing.assert_close(a[0,:3],solo[0],rtol=1e-5,atol=1e-5)
    assert torch.equal(a[0,3:],torch.zeros_like(a[0,3:]))


def test_flow_training_sampling_and_exact_save_reload(tmp_path):
    torch.manual_seed(42);head=TemporalFlowHead(width=16,steps=8);x=torch.zeros(16,5,64);target=torch.zeros(16,5,2)+.2;mask=torch.ones(16,5,dtype=torch.bool)
    initial=float(head.loss(x,target,mask,torch.Generator().manual_seed(123)).detach());opt=torch.optim.AdamW(head.parameters(),lr=.003)
    generator=torch.Generator().manual_seed(42043)
    for _ in range(100):
        opt.zero_grad();loss=head.loss(x,target,mask,generator);loss.backward();opt.step()
    final=float(head.loss(x,target,mask,torch.Generator().manual_seed(123)).detach())
    assert final<initial*.7
    expected=head.sample(x,mask,torch.Generator().manual_seed(42042));torch.save(head.state_dict(),tmp_path/'head.pt')
    restored=TemporalFlowHead(width=16,steps=8);restored.load_state_dict(torch.load(tmp_path/'head.pt',weights_only=True))
    torch.testing.assert_close(expected,restored.sample(x,mask,torch.Generator().manual_seed(42042)),rtol=0,atol=0)
    assert torch.isfinite(head.antithetic_mean(x,mask,torch.Generator().manual_seed(42044))).all()


def test_flow_pack_and_oracle_gps_evaluation_smoke():
    from hierarchical_tokenizer.detail_flow_train import evaluate
    from hierarchical_tokenizer.geometry import project,unproject
    n=5;fraction=np.linspace(.2,.8,n);line='LINESTRING (-8.621 41.16, -8.618 41.16)'
    gps=np.column_stack([-8.621+.003*fraction,np.full(n,41.16)]);offset=np.column_stack([np.zeros(n),np.arange(n)-2.])
    gps=unproject(project(gps,'porto')+offset,'porto')
    block=dict(hidden=np.ones((n,64),dtype=np.float32),target_local=(offset/30).astype(np.float32),basis_pred=np.tile(np.eye(2,dtype=np.float32),(n,1,1)),
        fraction_pred=fraction,baseline_offset_m=np.zeros((n,2)),reference_gps=gps,road=0,time=np.arange(n)*15.)
    rows=[dict(index=0,blocks=[block])];x,y,mask=pack_sequences(rows)
    assert mask.sum()==n and x.shape==(1,5,64)
    cfg=dict(sample_seed=42042,mean_seed=42044,mean_pairs=4)
    metrics,sampled=evaluate(TemporalFlowHead(steps=4),rows,[line]*128,'porto',['residential']*128,cfg)
    assert metrics['points']==5 and metrics['density_nll'] is None
    assert metrics['proposed']['road_class']['residential']['points']==5
    assert np.isfinite(metrics['mean8_gps_rmse_m']) and sampled[0]['gps'].shape==(5,2)
