import math

import numpy as np
import pytest
import torch

from hierarchical_tokenizer.model import BlockRQVAE
from hierarchical_tokenizer.scalar_quantizer import FiniteScalarQuantizer
from hierarchical_tokenizer.segments import serialize_blocks, parse_blocks
from hierarchical_tokenizer.train import health, evaluate
from hierarchical_tokenizer.probe import extract
from hierarchical_tokenizer.geometry import road_line
from test_contracts import record


@pytest.mark.parametrize('levels', [(8,8,8),(3,5,4)])
def test_fsq_lattice_all_indices_and_reference_equations(levels):
    q=FiniteScalarQuantizer(levels=levels)
    ids=torch.arange(math.prod(levels))
    scalars=q.indices_to_scalars(ids)
    assert torch.equal(q.scalars_to_indices(scalars),ids)
    assert torch.unique(scalars,dim=0).shape[0]==len(ids)
    z=np.linspace(-8,8,153*len(levels)).reshape(153,len(levels))
    lv=np.asarray(levels);span=(lv-1)*.999/2;off=(lv%2==0)*.5
    expected=np.round(np.tanh(z+np.tan(off/span))*span-off)//1/(lv//2)
    actual=q.quantize_scalars(torch.tensor(z,dtype=torch.float64)).detach().numpy()
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    extremes=q.quantize_scalars(torch.tensor([[-1e6]*len(levels),[1e6]*len(levels)]))
    assert torch.equal(q.scalars_to_indices(extremes),torch.tensor([0,math.prod(levels)-1]))


@pytest.mark.parametrize('kind', ['vq','fsq'])
def test_single_code_serializer_length_and_malformed_inputs(kind):
    text=serialize_blocks([0,1,0],[[0],None,[511]],[0,None,15],[512],[kind])
    assert parse_blocks(text,[512],[kind])==[(0,[0],0),(1,None,None),(0,[511],15)]
    assert text.count('<')==2+4+3+4
    for bad in ['',text[:-5],text.replace(f'<{kind}_511>',f'<{kind}_512>'),text.replace('<dur_15>','')]:
        with pytest.raises(ValueError):parse_blocks(bad,[512],[kind])


def test_quantizer_replacement_preserves_common_initialization_and_rng():
    emb=torch.arange(384,dtype=torch.float32).reshape(3,128)/384
    models=[];next_draw=[]
    for kind in ['rq','vq','fsq']:
        torch.manual_seed(42)
        models.append(BlockRQVAE(emb,feature_mode='local_motion',motion_aux_weight=1.,quantizer_type=kind))
        next_draw.append(torch.rand(5))
    baseline=dict(models[0].named_parameters())
    for m in models[1:]:
        for name,value in m.named_parameters():
            if not name.startswith('quantizer.'):
                torch.testing.assert_close(value,baseline[name],rtol=0,atol=0)
    assert all(torch.equal(x,next_draw[0]) for x in next_draw)


@pytest.mark.parametrize('kind', ['vq','fsq'])
def test_new_quantizer_gradient_token_decode_and_evaluation_pipeline(kind):
    from hierarchical_tokenizer.data import collate
    from hierarchical_tokenizer.initialization import initialize_rq
    from functools import partial
    from torch.utils.data import DataLoader
    torch.set_num_threads(2);torch.manual_seed(42)
    r=record();geos=[np.array([[-8.621,41.16],[-8.618,41.16]])]*3
    emb=torch.randn(3,128)
    model=BlockRQVAE(emb,dropout=0,block_position=False,feature_mode='local_motion',motion_aux_weight=1.,quantizer_type=kind)
    b=collate([r],'road','porto',geos,feature_mode='local_motion')
    if kind=='vq':
        info=initialize_rq(model.quantizer,torch.randn(1024,64),42)
        assert info['after_mse']<info['before_mse']
    out=model(b);out['loss'].backward()
    assert torch.isfinite(out['loss']) and out['codes'].shape==(3,1)
    assert model.encoder.conv_in.weight.grad.abs().sum()>0
    if kind=='fsq':
        assert out['quant_loss']==0
        assert model.quantizer.project_in.weight.grad.abs().sum()>0
        assert model.quantizer.project_out.weight.grad.abs().sum()>0
    else:assert model.quantizer.codebooks[0].codebook.weight.grad.abs().sum()>0
    model.eval()
    with torch.no_grad():
        quant,codes,_,_,lens,parities=model.encode(b)
        torch.testing.assert_close(model.quantizer.encode(codes.T),quant)
        torch.testing.assert_close(sum(model.layer_vectors(codes)),quant)
    wkt='LINESTRING (-8.621 41.16, -8.618 41.16)'
    cache=dict(city='porto',road_wkt=[wkt]*3,road_emb=emb)
    loader=DataLoader([r],batch_size=1,collate_fn=partial(collate,mode='road',city='porto',road_geo=geos,feature_mode='local_motion'))
    metrics,tokens=evaluate(model,loader,'cpu',[road_line(wkt,'porto')]*3,'porto',True)
    assert metrics['pattern_tokens_per_block']==1 and metrics['pattern_capacity_bits_per_block']==9
    assert metrics['mean_tokens_per_trip']==17 # 3 live*4 + 1 empty*3 + envelope2
    assert parse_blocks(tokens[0]['text'],[512],[kind])
    features,labels=extract(model,[r],cache,dict(mode='road',feature_mode='local_motion'),'cpu')
    assert features['P'].shape==(1,64) and 'P_L2' not in features
    np.testing.assert_allclose(features['P'],features['P_L1'])
    assert len(health(codes.numpy(),[512]))==1
