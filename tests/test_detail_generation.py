import inspect
import numpy as np
import pytest
import torch
from hierarchical_tokenizer.detail_generation import decode_detail,lateral_summary,load_head_checkpoint
from hierarchical_tokenizer.detail_head import LocalDetailHead
from hierarchical_tokenizer.geometry import project
from hierarchical_tokenizer.model import BlockRQVAE
from hierarchical_tokenizer.segments import serialize_blocks,duration_bin
from hierarchical_tokenizer.token_decoder import decode_trajectory


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_detail_generation_no_reference_encoder_and_road_frame(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_num_threads(2);torch.manual_seed(42)
    model=BlockRQVAE(torch.randn(3,128),dropout=0,block_position=False,feature_mode='local_motion').to(device).eval()
    def forbidden(*args,**kwargs):raise AssertionError('Reference encoder called')
    model.encode=forbidden;model.latent=forbidden
    text=serialize_blocks([0,1,2],[[0]*4,None,[1]*4],[duration_bin(75),None,duration_bin(45)])
    roads=['LINESTRING (-8.621 41.16, -8.618 41.16)']*3
    head=LocalDetailHead('regression',model.dxy_head[0]);head.mean.bias.data[1]=1/30
    actual,baseline=decode_detail(text,model,roads,'porto',head,torch.Generator().manual_seed(42042))
    expected=decode_trajectory(text,model,roads,'porto')
    np.testing.assert_array_equal(baseline['gps'],expected['gps'])
    for key in ['point_counts','opath','relative_time','emitted_route']:
        np.testing.assert_array_equal(actual[key],expected[key])
    # East-facing roads: +1 metre local normal must become +1 metre north.
    assert project(actual['gps'],'porto')[:,1]==pytest.approx(np.ones(len(actual['gps'])),abs=1e-8)
    assert set(inspect.signature(decode_detail).parameters)=={'text','model','road_wkt','city','head','generator'}
    assert not model.decoder._forward_hooks and not model.percent_head._forward_hooks
    gaussian=LocalDetailHead('gaussian',model.dxy_head[0]);a,_=decode_detail(text,model,roads,'porto',gaussian,torch.Generator().manual_seed(42042))
    b,_=decode_detail(text,model,roads,'porto',gaussian,torch.Generator().manual_seed(42042))
    np.testing.assert_array_equal(a['gps'],b['gps'])
    assert not np.array_equal(a['gps'],actual['gps'])


def test_generation_acf_uses_separate_runs_and_preserves_sparse_groups():
    roads=['LINESTRING (-8.621 41.16, -8.618 41.16)']*2
    rows=[dict(opath=np.array([0,0,1,1,1,0]),gps=np.array([[-8.62,41.16001+i*.00001] for i in range(6)]))]
    values,summary=lateral_summary(rows,roads,'porto',['minor','major'])
    assert len(values)==6
    assert summary['within_road_run_acf']['1']['pairs']==3
    assert summary['within_road_run_acf']['2']['pairs']==1
    assert summary['within_road_run_acf']['3']['correlation'] is None
    assert summary['road_class']['minor']['points']==3
    assert summary['road_class']['major']['sparse']


def test_local_head_checkpoint_with_resolved_torch_version(tmp_path):
    head=LocalDetailHead('gaussian');path=tmp_path/'head.pt'
    torch.save(dict(model=head.state_dict(),config=dict(torch_version=torch.__version__)),path)
    data=load_head_checkpoint(path)
    assert str(data['config']['torch_version'])==str(torch.__version__)
    fresh=LocalDetailHead('gaussian');fresh.load_state_dict(data['model'])
    for key,value in head.state_dict().items():torch.testing.assert_close(value,fresh.state_dict()[key],rtol=0,atol=0)
