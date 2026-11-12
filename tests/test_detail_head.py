import math
import numpy as np
import pytest
import torch
from hierarchical_tokenizer.detail_head import LocalDetailHead,tangent_basis


def test_road_tangent_frames_vertices_duplicates_and_roundtrip():
    basis=tangent_basis([[0,0],[1,0],[1,0],[1,1]],[-1,0,.25,.5,.75,1,2])
    np.testing.assert_allclose(basis[:3],np.tile(np.eye(2),(3,1,1)))
    np.testing.assert_allclose(basis[3:],np.tile([[0,-1],[1,0]],(4,1,1)))
    x=np.arange(14).reshape(7,2)/3
    local=np.einsum('ni,nij->nj',x,basis)
    np.testing.assert_allclose(np.einsum('nij,nj->ni',basis,local),x)
    with pytest.raises(ValueError):tangent_basis([[0,0],[0,0]],[0])


def test_ar1_likelihood_matches_dense_gaussian_with_irregular_gaps():
    torch.set_num_threads(2)
    head=LocalDetailHead('ar1').double();x=torch.randn(3,64,dtype=torch.float64)
    y=torch.tensor([[.1,-.2],[.3,.05],[-.1,.4]],dtype=torch.float64)
    gaps=torch.tensor([1.,1.,2.],dtype=torch.float64);reset=torch.tensor([True,False,False])
    loss=head.loss(x,y,gaps,reset)
    mu,sigma=head(x);rho=head.correlation();times=torch.tensor([0.,1.,3.],dtype=torch.float64)
    expected=0.
    for d in range(2):
        covariance=rho[d]**torch.abs(times[:,None]-times[None,:])*sigma[:,d,None]*sigma[None,:,d]
        expected-=torch.distributions.MultivariateNormal(mu[:,d],covariance_matrix=covariance).log_prob(y[:,d])
    torch.testing.assert_close(loss,expected/6,rtol=1e-10,atol=1e-10)
    loss.backward();assert torch.isfinite(head.raw_rho.grad).all()


def test_block_reset_and_independent_likelihood_preserve_marginals():
    independent=LocalDetailHead('gaussian');ar=LocalDetailHead('ar1')
    x=torch.randn(4,64);y=torch.randn(4,2);gaps=torch.ones(4);reset=torch.ones(4,dtype=torch.bool)
    torch.testing.assert_close(independent.loss(x,y,gaps,reset),ar.loss(x,y,gaps,reset))
    a=independent.sample(x,gaps,reset,torch.Generator().manual_seed(42042))
    b=ar.sample(x,gaps,reset,torch.Generator().manual_seed(42042))
    torch.testing.assert_close(a,b)
    mu,sigma=ar(x);torch.testing.assert_close(sigma,torch.full_like(sigma,5/30))
    with pytest.raises(ValueError):ar.coefficients(gaps,torch.zeros(4,dtype=torch.bool))


def test_detail_initialization_is_shared_and_rng_isolated():
    state=torch.random.get_rng_state().clone()
    heads=[LocalDetailHead(kind) for kind in ['regression','gaussian','ar1']]
    assert torch.equal(state,torch.random.get_rng_state())
    for head in heads[1:]:
        for key,value in heads[0].state_dict().items():torch.testing.assert_close(value,head.state_dict()[key])


def test_frozen_detail_features_preserve_codes_lengths_and_never_encode():
    import copy
    import re
    from test_contracts import record
    from hierarchical_tokenizer.model import BlockRQVAE
    from hierarchical_tokenizer.language_data import encode_records
    from hierarchical_tokenizer.detail_data import extract_detail
    torch.set_num_threads(2);torch.manual_seed(42)
    model=BlockRQVAE(torch.randn(3,128),dropout=0,block_position=False,feature_mode='local_motion').eval()
    records=[record()];records[0]['dxy_m'][:]=[1.,2.]
    cache=dict(city='porto',road_wkt=['LINESTRING (-8.621 41.16, -8.618 41.16)']*3)
    cfg=dict(mode='road',feature_mode='local_motion')
    rows=encode_records(model,records,cache,cfg,torch.device('cpu'))
    def forbidden(*args,**kwargs):raise AssertionError('Existing codes must be reused without encoder')
    model.encode=forbidden;model.latent=forbidden
    output=extract_detail(model,records,rows,cache,cfg)
    blocks=output[0]['blocks'];assert [b['road'] for b in blocks]==[0,2,0]
    assert [len(b['hidden']) for b in blocks]==[5,4,3]
    for b in blocks:
        assert b['hidden'].shape[1]==64
        np.testing.assert_allclose(b['target_local'],np.tile([1/30,2/30],(len(b['hidden']),1)),atol=1e-7)
        assert np.isfinite(b['baseline_offset_m']).all()
    bad=copy.deepcopy(rows);bad[0]['answer']=re.sub(r'<dur_(\d+)>',lambda m:f'<dur_{(int(m[1])+1)%16}>',bad[0]['answer'],count=1)
    with pytest.raises(ValueError,match='alignment'):extract_detail(model,records,bad,cache,cfg)


def test_detail_pack_does_not_cross_blocks_and_acf_pair_counts():
    from hierarchical_tokenizer.detail_train import pack,within_block_acf
    blocks=[]
    for n in [1,3,2]:
        blocks.append(dict(hidden=np.ones((n,64),dtype=np.float32),target_local=np.zeros((n,2),dtype=np.float32),gap_ratio=np.ones(n,dtype=np.float32)))
    x,y,gap,reset=pack([dict(blocks=blocks[:2]),dict(blocks=blocks[2:])])
    assert reset.tolist()==[True,True,False,False,True,False] and x.shape==(6,64)
    acf=within_block_acf([np.array([1.]),np.array([1.,2.,3.]),np.array([5.,6.])])
    assert acf['1']['pairs']==3 and acf['2']['pairs']==1 and acf['3']['pairs']==0
    assert acf['1']['correlation']==pytest.approx(1.) and acf['2']['correlation'] is None


def test_detail_lateral_metric_uses_signed_local_metres():
    from hierarchical_tokenizer.detail_train import lateral_offsets
    from hierarchical_tokenizer.geometry import road_line,project,unproject
    line=road_line('LINESTRING (-8.621 41.16, -8.618 41.16)','porto')
    base=project([[-8.62,41.16],[-8.6195,41.16]],'porto')
    gps=unproject(base+np.array([[0.,5.],[0.,-2.]]),'porto')
    np.testing.assert_allclose(lateral_offsets(gps,line,'porto'),[5.,-2.],atol=1e-7)


def test_detail_head_training_evaluation_and_checkpoint_smoke(tmp_path):
    from hierarchical_tokenizer.detail_train import pack,evaluate
    from hierarchical_tokenizer.geometry import project,unproject
    torch.set_num_threads(2)
    n=5;fraction=np.linspace(.2,.8,n);line='LINESTRING (-8.621 41.16, -8.618 41.16)'
    gps=np.column_stack([-8.621+.003*fraction,np.full(n,41.16)])
    offset=np.column_stack([np.zeros(n),np.arange(n)-2.])
    gps=unproject(project(gps,'porto')+offset,'porto')
    block=dict(hidden=np.ones((n,64),dtype=np.float32),target_local=(offset/30).astype(np.float32),
        gap_ratio=np.ones(n,dtype=np.float32),basis_pred=np.tile(np.eye(2,dtype=np.float32),(n,1,1)),
        fraction_pred=fraction,baseline_offset_m=np.zeros((n,2)),reference_gps=gps,road=0,time=np.arange(n)*15.)
    rows=[dict(index=0,blocks=[block])];head=LocalDetailHead('gaussian');optimizer=torch.optim.AdamW(head.parameters(),lr=.001)
    loss=head.loss(*pack(rows));loss.backward();optimizer.step()
    metrics,samples=evaluate(head,rows,[line]*128,'porto',['residential']*128,42042)
    assert metrics['points']==5 and metrics['trips']==1 and math.isfinite(metrics['sample_gps_rmse_m'])
    assert metrics['proposed']['within_block_acf_real']['1']['pairs']==4
    assert metrics['proposed']['road_class']['residential']['points']==5
    torch.save(head.state_dict(),tmp_path/'head.pt')
    restored=LocalDetailHead('gaussian');restored.load_state_dict(torch.load(tmp_path/'head.pt',weights_only=True))
    _,again=evaluate(restored,rows,[line]*128,'porto',['residential']*128,42042)
    np.testing.assert_array_equal(samples[0]['gps'],again[0]['gps'])
