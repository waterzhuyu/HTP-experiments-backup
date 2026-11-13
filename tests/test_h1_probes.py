from dataclasses import replace

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score,confusion_matrix

from htp_reproduction import h1_probes as p


def split(role,x,y,start=0):
    return p.ProbeSplit(role,'travel_type','full_native',np.arange(start,start+len(y)),
        np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.int64))


def pair():
    train=split('train',[[-3,8],[-2,8],[-1,8],[1,8],[2,8],[3,8],[4,8]],[0,0,0,1,1,1,1])
    val=split('validation',[[-2.5,8],[-.5,8],[.5,8],[2.5,8]],[0,0,1,1],start=100)
    return train,val


def test_exact_label_join_and_full_source_adapter():
    result=dict(traj_ids=np.array([9,3]),features={'P':np.zeros((2,64),np.float32)},
        provenance=dict(kind='verified_full_native_rq_features',split='train',task='travel_type',view='full_native',samples=2))
    s=p.classification_split(result,'P',[3,9],[1,0]);np.testing.assert_array_equal(s.y,[0,1])
    for ids,labels in [([3],[1]),([3,3],[1,0]),([9,4],[1,0])]:
        with pytest.raises(ValueError):p.classification_split(result,'P',ids,labels)
    result['provenance']['kind']='unverified'
    with pytest.raises(ValueError):p.classification_split(result,'P',[3,9],[1,0])


def test_linear_probe_learns_and_test_does_not_modify_fitted_state():
    train,val=pair();original=train.x.copy()
    fitted=p.fit_classifier(train,val,classes=[0,1],kind='linear',
        config=p.ProbeConfig(epochs=40,batch_size=3,learning_rate=.05))
    # All normalization statistics are analytically from TRAIN, including a
    # constant dimension; evaluation cannot refit them.
    np.testing.assert_allclose(fitted.mean,[4/7,8]);assert fitted.scale[1]==1
    np.testing.assert_array_equal(train.x,original)
    before={k:v.clone() for k,v in fitted.model.state_dict().items()}
    test=np.array([[-100,8],[100,8]],np.float32)
    scores=fitted.predict(test,batch_size=1)
    assert p.classification_metrics(scores,[0,1],[0,1])['accuracy']==1
    assert p.classification_metrics(fitted.predict(val.x),val.y,[0,1])['accuracy']==1
    # OOD changes to a TRAIN-constant feature need not preserve accuracy, but
    # must never trigger normalization refitting or weight updates.
    fitted.predict(np.array([[-100,999],[100,-999]],np.float32))
    assert all(torch.equal(v,before[k]) for k,v in fitted.model.state_dict().items())
    assert fitted.metadata['examples_seen']==280 and fitted.metadata['optimizer_steps']==120
    np.testing.assert_allclose(fitted.mean,[4/7,8])


def test_real_training_calls_consume_tail_and_every_example_each_epoch(monkeypatch):
    # Unique synthetic class per example makes the actual CE calls traceable.
    train=split('train',np.eye(7,dtype=np.float32),np.arange(7))
    val=split('validation',np.eye(7,dtype=np.float32),np.arange(7),100)
    original=p.nn.functional.cross_entropy;seen=[]
    def trace(logits,targets,*args,**kwargs):
        seen.append(targets.detach().tolist());return original(logits,targets,*args,**kwargs)
    monkeypatch.setattr(p.nn.functional,'cross_entropy',trace)
    fit=p.fit_classifier(train,val,classes=np.arange(7),kind='linear',config=p.ProbeConfig(epochs=2,batch_size=3))
    assert [len(x) for x in seen]==[3,3,1,3,3,1]
    for epoch in range(2):assert sorted(v for b in seen[epoch*3:(epoch+1)*3] for v in b)==list(range(7))
    assert fit.metadata['optimizer_steps']==len(seen)==6


def test_same_seed_is_repeatable_and_both_heads_share_shuffle_orders():
    train,val=pair();config=p.ProbeConfig(epochs=4,batch_size=3,hidden=5)
    rng=torch.random.get_rng_state().clone();deterministic=torch.are_deterministic_algorithms_enabled()
    a=p.fit_classifier(train,val,classes=[0,1],kind='linear',config=config)
    b=p.fit_classifier(train,val,classes=[0,1],kind='linear',config=config)
    c=p.fit_classifier(train,val,classes=[0,1],kind='mlp',config=config)
    np.testing.assert_array_equal(a.predict(val.x),b.predict(val.x))
    assert a.metadata==b.metadata
    assert [h['train_order_sha256'] for h in a.metadata['history']]==[h['train_order_sha256'] for h in c.metadata['history']]
    assert a.metadata['trainable_parameters']==6
    assert c.metadata['trainable_parameters']==27
    assert torch.equal(torch.random.get_rng_state(),rng)
    assert torch.are_deterministic_algorithms_enabled()==deterministic


def test_two_layer_mlp_can_fit_nonlinear_signal():
    x=np.tile(np.array([[-1,-1],[-1,1],[1,-1],[1,1]],np.float32),(8,1))
    y=np.tile(np.array([0,1,1,0]),8)
    train=split('train',x,y);val=split('validation',x[:8],y[:8],100)
    config=p.ProbeConfig(epochs=40,batch_size=8,learning_rate=.03,hidden=16)
    mlp=p.fit_classifier(train,val,classes=[0,1],kind='mlp',config=config)
    linear=p.fit_classifier(train,val,classes=[0,1],kind='linear',config=config)
    assert p.classification_metrics(mlp.predict(val.x),val.y,[0,1])['accuracy']==1
    assert p.classification_metrics(linear.predict(val.x),val.y,[0,1])['accuracy']<=.75


def test_fixed_class_macro_f1_matches_independent_sklearn_and_ties():
    classes=np.array([20,10,30]);scores=np.array([[1.,1,0],[0,4,0],[3,2,0],[0,0,2]])
    labels=np.array([20,20,10,30]);pred=np.array([20,10,20,30])
    metrics=p.classification_metrics(scores,labels,classes)
    assert metrics['macro_f1']==pytest.approx(f1_score(labels,pred,labels=classes,average='macro',zero_division=0))
    assert metrics['confusion_matrix']==confusion_matrix(labels,pred,labels=classes).tolist()
    assert metrics['accuracy']==.5 and metrics['accuracy_at_5']==1 and metrics['top5_k']==3
    absent=p.classification_metrics(np.array([[1.,0.,0.]]),[20],classes)
    assert absent['macro_f1']==pytest.approx(1/3) and absent['support']==[1,0,0]
    with pytest.raises(ValueError):p.classification_metrics(scores,[20,20,10,99],classes)


def test_earliest_epoch_wins_validation_tie():
    train=split('train',np.zeros((4,2),np.float32),[0,1,0,1])
    val=split('validation',np.zeros((2,2),np.float32),[0,1],100)
    result=p.fit_classifier(train,val,classes=[0,1],kind='linear',config=p.ProbeConfig(epochs=4))
    assert result.metadata['best_epoch']==1
    assert all(h['validation']['macro_f1']==pytest.approx(1/3) for h in result.metadata['history'])
    assert result.metadata['epochs_executed']==4


@pytest.mark.parametrize('defect',['test_as_val','same_ids','different_task','prefix','nan','wrong_dimension','unknown_label'])
def test_leakage_and_invalid_input_guards(defect):
    train,val=pair()
    if defect=='test_as_val':val.role='test'
    elif defect=='same_ids':val.ids[0]=train.ids[0]
    elif defect=='different_task':val.task='congestion'
    elif defect=='prefix':train.view='prefix80'
    elif defect=='nan':train.x[0,0]=np.nan
    elif defect=='wrong_dimension':val.x=val.x[:,:1]
    else:train.y[0]=2
    with pytest.raises(ValueError):p.fit_classifier(train,val,classes=[0,1],kind='linear',config=p.ProbeConfig(epochs=1))


@pytest.mark.parametrize('change',[dict(seed=43),dict(epochs=0),dict(batch_size=0),
    dict(learning_rate=float('nan')),dict(hidden=1.5),dict(weight_decay=-1)])
def test_invalid_or_multi_seed_configuration_rejected(change):
    train,val=pair()
    with pytest.raises(ValueError):p.fit_classifier(train,val,classes=[0,1],kind='linear',config=replace(p.ProbeConfig(),**change))
