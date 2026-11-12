import numpy as np
import pytest
import torch
from shapely.geometry import LineString
from hierarchical_tokenizer.geometry import project,unproject,locate,reconstruct
from hierarchical_tokenizer.segments import (assign_occurrences,boundaries,duration_bin,
    duration_seconds,serialize_blocks,parse_blocks,truncate_record)
from hierarchical_tokenizer.data import make_blocks,collate
from hierarchical_tokenizer.model import BlockRQVAE


def record():
    n=12
    gps=np.column_stack([np.linspace(-8.62,-8.619,n),np.full(n,41.16)])
    opath=np.array([0]*5+[2]*4+[0]*3)
    cpath=np.array([0,1,2,0])
    return dict(index=0,traj_id=3,user_id=1,label=0,gps=gps,
        time=np.arange(n)*15.,opath=opath,cpath=cpath,
        occurrence=assign_occurrences(opath,cpath),
        fraction=np.linspace(0.1,0.9,n),dxy_m=np.zeros((n,2)),
        speed=np.arange(n,dtype=float))


def test_repeat_and_empty_roads():
    r=record();assert r["occurrence"].tolist()==[0]*5+[2]*4+[3]*3
    b=boundaries(r,"road")
    assert [len(x[1]) for x in b]==[5,0,4,3]
    with pytest.raises(ValueError):assign_occurrences([0,2,0],[0,2])
    with pytest.raises(ValueError):assign_occurrences([0,0],[0,0])


def test_no_point_dropped_or_duplicated():
    r=record()
    for mode in ["road","road8","rule"]:
        idx=np.concatenate([i for _,i in boundaries(r,mode)])
        assert np.array_equal(idx,np.arange(12))
        assert all(len(np.unique(r["opath"][i]))<=1 for _,i in boundaries(r,mode))


def test_prefix_does_not_carry_future_roads():
    r=truncate_record(record(),6)
    assert len(r["gps"])==6 and r["cpath"].tolist()==[0,1,2]
    assert sum(len(i) for _,i in boundaries(r))==6


def test_codec_roundtrip_and_rejection():
    text=serialize_blocks([0,1,0],[[1,2,3,4],None,[31,63,127,255]],[2,None,15])
    assert parse_blocks(text)==[(0,[1,2,3,4],2),(1,None,None),(0,[31,63,127,255],15)]
    with pytest.raises(ValueError):parse_blocks(text.replace("<a_31>","<a_32>"))
    with pytest.raises(ValueError):parse_blocks(text+"trash")


def test_singleton_duration_and_monotonic_bins():
    bins=[duration_bin(x) for x in [1,10,15,60,600,3600]]
    assert bins==sorted(bins) and duration_seconds(15)>duration_seconds(0)
    r=truncate_record(record(),1)
    assert make_blocks(r,"road","porto")[0]["seconds"]==15


def test_projection_reconstruction_roundtrip():
    gps=np.array([[-8.6201,41.1601],[-8.6198,41.1602]])
    assert np.allclose(unproject(project(gps,"porto"),"porto"),gps,atol=1e-12)
    line=LineString(project([[-8.621,41.16],[-8.619,41.16]],"porto"))
    frac,off=locate(gps,[0,0],[line],"porto")
    assert np.max(abs(reconstruct(frac,off,0,[line],"porto")-gps))<1e-10


def batch():
    r=record()
    geos=[np.array([[-8.621,41.16],[-8.618,41.16]])]*3
    return collate([r],"road8","porto",geos)


def test_block_context_is_causal():
    torch.manual_seed(42);m=BlockRQVAE(torch.randn(3,128),dropout=0).eval()
    b=batch();z=torch.randn(len(b["owner"]),64)
    with torch.no_grad():
        a=m.contextualize(z,b)
        changed=z.clone();changed[-1]+=100
        c=m.contextualize(changed,b)
    torch.testing.assert_close(a[:-1],c[:-1],rtol=1e-5,atol=1e-6)


def test_full_model_gradient_and_code_decode():
    torch.set_num_threads(2);torch.manual_seed(42)
    b=batch();m=BlockRQVAE(torch.randn(3,128),dropout=0)
    out=m(b);assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.encoder.conv_in.weight.grad.abs().sum()>0
    assert m.quantizer.codebooks[0].codebook.weight.grad.abs().sum()>0
    m.eval()
    with torch.no_grad():
        q,c,_,_,lens,parities=m.encode(b)
        explicit=m.quantizer.encode(c.T)
        torch.testing.assert_close(q,explicit)
        p,d,mask=m.decode(explicit,b,lens,parities)
    assert mask.sum().item()==12 and p.shape[1]==5 and d.shape[-1]==2


def test_data_initialization_reduces_quantization_error():
    from hierarchical_tokenizer.initialization import initialize_rq
    torch.manual_seed(42)
    m=BlockRQVAE(torch.randn(3,128),dropout=0).eval()
    z=torch.randn(512,64)*0.4+3.0
    info=initialize_rq(m.quantizer,z,42)
    assert info["after_mse"] < info["before_mse"] * 0.1
    with torch.no_grad():
        _,c,_,_=m.quantizer(z)
    assert len(torch.unique(c[:,0]))>1


def test_duration_lengths_recover_original_parities():
    from hierarchical_tokenizer.diagnostics import length_state
    n=torch.arange(1,201)
    reduced,parities=length_state(n)
    restored=reduced.clone()
    for p in reversed(parities):
        restored=restored*2-p.long()
    assert torch.equal(restored,n)


def test_no_position_identical_block_inputs_have_identical_context():
    m=BlockRQVAE(torch.randn(3,128),dropout=0,block_position=False).eval()
    b={"segment_lengths":torch.tensor([3]),"segment_count":3,
       "owner":torch.tensor([0,0,0]),"slot":torch.tensor([0,1,2])}
    z=torch.randn(1,64).expand(3,-1)
    with torch.no_grad():out=m.contextualize(z,b)
    torch.testing.assert_close(out[0],out[2],rtol=1e-5,atol=1e-6)


def test_local_motion_units_and_prefix_invariance():
    from hierarchical_tokenizer.data import motion_features
    r=record();features=motion_features(r,"porto")
    xy=project(r["gps"],"porto")
    speed=np.linalg.norm(xy[1]-xy[0])/15
    np.testing.assert_allclose(features[1,3],np.log1p(speed)/np.log(31),rtol=1e-6)
    np.testing.assert_allclose(features[1,4],np.log(16)/np.log(31),rtol=1e-6)
    assert features[0,3:].tolist()==[0,0,0]
    np.testing.assert_array_equal(features[:6],motion_features(truncate_record(r,6),"porto"))


def test_motion_content_ablation_preserves_time_and_padding():
    from hierarchical_tokenizer.data import ablate_content
    r=record();geos=[np.array([[-8.621,41.16],[-8.618,41.16]])]*3
    b=collate([r],"road8","porto",geos,feature_mode="local_motion")
    a=ablate_content(b,"local_motion")
    torch.testing.assert_close(a["x"][:,:,4:],b["x"][:,:,4:])
    valid=torch.arange(b["x"].shape[1])[None]<b["lengths"][:,None]
    assert torch.all(a["x"][valid][:,0]==.5)
    assert torch.all(a["x"][~valid]==0)
    m=BlockRQVAE(torch.randn(3,128),dropout=0,block_position=False,feature_mode="local_motion")
    out=m(b);out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.encoder.conv_in.weight.grad[:,3].abs().sum()>0


def test_motion_input_replacement_preserves_common_initialization_and_rng():
    road=torch.randn(3,128)
    torch.manual_seed(42);a=BlockRQVAE(road,feature_mode="gps");state=torch.random.get_rng_state()
    torch.manual_seed(42);b=BlockRQVAE(road,feature_mode="local_motion")
    assert torch.equal(state,torch.random.get_rng_state())
    for key,value in a.state_dict().items():
        if not key.startswith("encoder.conv_in"):
            torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)


def test_rule_boundary_uses_valid_past_speed_and_covers_stop_switch():
    r=record();r["speed"]=np.array([0,2,2,0,0,2,2,2,2,2,2,2],dtype=float)
    first=[idx.tolist() for occurrence,idx in boundaries(r,"rule") if occurrence==0]
    assert first==[[0,1,2],[3,4]]


def test_probe_targets_are_time_weighted_and_scaler_uses_train_only():
    from hierarchical_tokenizer.probe import motion_targets,fit_probes
    r=record();r["time"]=np.r_[0,np.cumsum([1,9]+[1]*9)]
    r["speed"]=np.r_[0,0,10,np.zeros(9)]
    y=motion_targets([r])
    np.testing.assert_allclose(y["mean_speed_mps"],[90/19])
    np.testing.assert_allclose(y["stop_time_fraction"],[10/19])
    tx={"R":np.array([[0.,0.],[1.,1.],[2.,2.],[3.,3.]])};vx={"R":np.array([[100.,100.],[200.,200.]])}
    ty=dict(trip_type=np.array([0,0,1,1]),mean_speed_mps=np.array([0.,1.,2.,3.]),stop_time_fraction=np.array([0.,.1,.2,.3]))
    vy=dict(trip_type=np.array([0,1]),mean_speed_mps=np.array([1.,2.]),stop_time_fraction=np.array([.1,.2]))
    scores,estimators=fit_probes(tx,ty,vx,vy)
    np.testing.assert_allclose(estimators["R"]["mean_speed_mps"].steps[0][1].mean_,[1.5,1.5])
    assert set(scores)=={"R","constant"}


def test_motion_auxiliary_targets_partition_elapsed_time():
    from hierarchical_tokenizer.data import block_motion_target
    from hierarchical_tokenizer.probe import motion_targets
    r=record();r["time"]=np.r_[0,np.cumsum(np.arange(1,12))]
    target=motion_targets([r]);total=r["time"][-1]-r["time"][0]
    for mode in ["road","road8","rule"]:
        pieces=[block_motion_target(r,idx) for _,idx in boundaries(r,mode)]
        seconds=sum(w for _,w in pieces)
        assert seconds==total
        pooled=sum(v*w for v,w in pieces)/seconds
        np.testing.assert_allclose(pooled,[target["mean_speed_mps"][0]/15,target["stop_time_fraction"][0]],rtol=1e-6)
    first,weight=block_motion_target(r,np.array([0]));assert weight==0 and not first.any()


def test_motion_auxiliary_gradient_and_common_initialization():
    road=torch.randn(3,128)
    torch.manual_seed(42);base=BlockRQVAE(road,feature_mode="local_motion",dropout=0);state=torch.random.get_rng_state()
    torch.manual_seed(42);aux=BlockRQVAE(road,feature_mode="local_motion",dropout=0,motion_aux_weight=1.)
    assert torch.equal(state,torch.random.get_rng_state())
    for key,value in base.state_dict().items():torch.testing.assert_close(value,aux.state_dict()[key],rtol=0,atol=0)
    r=record();geos=[np.array([[-8.621,41.16],[-8.618,41.16]])]*3
    b=collate([r],"road","porto",geos,feature_mode="local_motion")
    out=aux(b);out["motion_aux_loss"].backward()
    assert aux.motion_head[0].weight.grad.abs().sum()>0
    assert aux.encoder.conv_in.weight.grad.abs().sum()>0
    assert out["motion_prediction"].shape==(3,2)
    torch.testing.assert_close(out["loss"],out["percent_loss"]+out["dxy_loss"]+out["quant_loss"]+out["motion_aux_loss"])


def test_weighted_road_probe_uses_same_observed_interval_support():
    from hierarchical_tokenizer.probe import road_time_features
    r=record();r["time"]=np.r_[0,np.cumsum(np.arange(1,12))]
    emb=np.eye(3,dtype=np.float32)
    rr,t=road_time_features([r],emb,"backward_seconds")
    expected=np.average(emb[r["opath"][1:]],axis=0,weights=np.diff(r["time"]))
    np.testing.assert_allclose(rr[0],expected)
    assert rr[0,1]==0 # Empty road cannot receive observed interval weight.


def test_prior_shrinkage_and_validation_lookup_is_observation_independent():
    from hierarchical_tokenizer.priors import fit_priors,point_priors,time_bins
    start=1407139200.
    train=[dict(index=i,traj_id=i,opath=np.array([i,i]),time=np.array([start,start+10]),speed=np.array([0.,v])) for i,v in enumerate([10.,30.])]
    p=fit_priors(train,["a","a","a"],"UTC",20.)
    slot=time_bins([start+10],"UTC")[0]
    np.testing.assert_allclose(p["typical_mps"][:,slot],[20-10/21,20+10/21,20],rtol=1e-6)
    val=dict(opath=np.array([2,9]),time=np.array([start,start+10]),speed=np.array([1000.,1000.]))
    before=point_priors(p,val);val["speed"]*=10
    np.testing.assert_array_equal(before,point_priors(p,val))
    np.testing.assert_allclose(before,[20,20]);assert p["training_row_indices"]==[0,1]


def test_half_hour_prior_bins_respect_porto_dst_and_shanghai_midnight():
    from datetime import datetime,timezone
    from hierarchical_tokenizer.priors import time_bins
    dates=[datetime(2014,10,26,h,30,tzinfo=timezone.utc).timestamp() for h in [0,1]]
    assert time_bins(dates,"Europe/Lisbon").tolist()==[51,51]
    t=datetime(2014,8,4,16,5,tzinfo=timezone.utc).timestamp()
    assert time_bins([t],"Asia/Shanghai").tolist()==[0]


def test_prior_pair_changes_only_speed_feature_and_shared_weights():
    from hierarchical_tokenizer.priors import prior_trip_features
    from hierarchical_tokenizer.probe import motion_targets
    r=record();geos=[np.array([[-8.621,41.16],[-8.618,41.16]])]*3
    prior=dict(typical_mps=np.full((3,96),10.,dtype=np.float32),global_mean_mps=10.,timezone="UTC")
    a=collate([r],"road","porto",geos,feature_mode="local_motion",prior=prior)
    b=collate([r],"road","porto",geos,feature_mode="local_motion_relative",prior=prior)
    torch.testing.assert_close(a["x"][:,:,[0,1,2,4,5]],b["x"][:,:,[0,1,2,4,5]])
    assert not torch.allclose(a["x"][:,:,3],b["x"][:,:,3])
    torch.testing.assert_close(a["speed_prior"],torch.full_like(a["speed_prior"],10/15))
    target=motion_targets([r],prior)
    np.testing.assert_allclose(target["relative_mean_speed"],[.6])
    np.testing.assert_allclose(target["congestion_fraction"],[4/11])
    np.testing.assert_allclose(prior_trip_features(prior,r)[:2],[10/15,0],rtol=1e-6)
    road=torch.randn(3,128)
    torch.manual_seed(42);absolute=BlockRQVAE(road,feature_mode="local_motion",motion_aux_weight=1.,prior_condition=True,dropout=0)
    torch.manual_seed(42);relative=BlockRQVAE(road,feature_mode="local_motion_relative",motion_aux_weight=1.,prior_condition=True,dropout=0)
    for key,value in absolute.state_dict().items():torch.testing.assert_close(value,relative.state_dict()[key],rtol=0,atol=0)
    out=relative(b);out["loss"].backward()
    assert relative.prior_emb.weight.grad.abs().sum()>0
    assert relative.motion_head[0].weight.grad[:,-1].abs().sum()>0


def test_prior_cache_hash_guard(tmp_path):
    import pickle
    from hierarchical_tokenizer.priors import load_priors
    from hierarchical_tokenizer.common import sha256
    cache=tmp_path/'cache';cache.write_text('first')
    prior=tmp_path/'prior.pkl'
    with open(prior,'wb') as f:pickle.dump({'cache_sha256':sha256(cache)},f)
    config={'cache':str(cache),'prior_path':str(prior)}
    assert load_priors(config)['cache_sha256']==sha256(cache)
    cache.write_text('changed')
    with pytest.raises(ValueError,match='hash mismatch'):load_priors(config)


def test_full_prior_selection_holds_out_all_trips_of_selected_users():
    from hierarchical_tokenizer.priors_full import allowed_rows
    users=np.repeat(np.arange(100),3);train_index=np.arange(290)
    selected,held=allowed_rows(train_index,users)
    assert not set(users[selected])&set(held)
    assert np.array_equal(selected,train_index[~np.isin(users[train_index],held)])
    assert len(held)==5

