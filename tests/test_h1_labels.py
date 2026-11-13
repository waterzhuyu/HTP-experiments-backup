import copy
import shutil

import numpy as np
import pytest

from htp_reproduction import h1_labels as labels,h1_sources as sources,h1_probes as probes
from htp_reproduction.common import sha256
from test_h1_sources import bundle,edit


def add_labels(b,values):
    raw=b['raw'].copy();raw['flag']=values;raw.to_parquet(b['data']/'traj.parquet',index=False)
    digest=sha256(b['data']/'traj.parquet')
    edit(b['data']/'run.json',lambda r:r['source_sha256'].update({'traj.parquet':digest}))
    edit(b['corpus']/'run.json',lambda r:r['data_preparation']['source_sha256'].update({'traj.parquet':digest}))


def test_real_file_chain_label_join_and_probe_without_positional_leakage(bundle):
    b=bundle;add_labels(b,[0,0,1,1,0,1,0,1])
    prepared={}
    for split in sources.SPLITS:
        features=sources.load_full_trip_features(b['corpus'],split,task='travel_type')
        target=labels.load_travel_type_labels(b['data'],split)
        # Reverse independent label order; join must use identities.
        target['traj_ids']=target['traj_ids'][::-1];target['labels']=target['labels'][::-1]
        prepared[split]=labels.travel_type_split(features,'R+P',target)
        assert target['classes'].tolist()==[0,1]
        assert target['provenance']['train_class_counts']==[2,2]
    np.testing.assert_array_equal(prepared['train'].ids,[2,3,61,70])
    np.testing.assert_array_equal(prepared['train'].y,[0,1,1,0])
    fit=probes.fit_classifier(prepared['train'],prepared['validation'],classes=[0,1],kind='linear',
        config=probes.ProbeConfig(epochs=2,batch_size=3))
    metrics=probes.classification_metrics(fit.predict(prepared['test'].x),prepared['test'].y,[0,1])
    assert metrics['samples']==2 and fit.metadata['examples_seen']==8


def test_test_labels_do_not_define_ontology_and_unknown_classes_are_not_dropped(bundle):
    b=bundle;add_labels(b,[0,0,1,1,0,1,9,1])
    target=labels.load_travel_type_labels(b['data'],'train')
    assert target['classes'].tolist()==[0,1]
    with pytest.raises(ValueError,match='absent from TRAIN'):
        labels.load_travel_type_labels(b['data'],'test')


@pytest.mark.parametrize('defect',['city','split','data','hash','ontology'])
def test_feature_label_cross_source_mix_rejected(bundle,defect):
    b=bundle;add_labels(b,[0,0,1,1,0,1,0,1])
    f=sources.load_full_trip_features(b['corpus'],'train',task='travel_type')
    target=labels.load_travel_type_labels(b['data'],'train');bad=copy.deepcopy(target)
    if defect in ['city','split','data']:bad['provenance'][defect]='different'
    elif defect=='hash':bad['provenance']['source_sha256'][str(b['data']/'traj.parquet')]='changed'
    else:bad['classes']=np.array([0,2])
    with pytest.raises(ValueError):labels.travel_type_split(f,'P',bad)


def test_float_labels_and_wrong_class_count_are_not_silently_coerced(bundle):
    b=bundle;add_labels(b,[0.,0.,1.,1.,0.,1.,0.,1.])
    with pytest.raises(ValueError,match='integer'):labels.load_travel_type_labels(b['data'],'train')
    add_labels(b,[0,0,0,0,0,0,0,0])
    with pytest.raises(ValueError,match='ontology'):labels.load_travel_type_labels(b['data'],'train')


def test_porto_uses_call_type_and_preserves_original_three_integer_classes(bundle,monkeypatch):
    b=bundle;porto=b['root']/'data/porto';shutil.copytree(b['data'],porto)
    monkeypatch.setitem(sources.CITY_COUNTS,'porto',dict(train=4,validation=2,test=2))
    raw=b['raw'].copy();raw['flag']=9;raw['call_type']=[1,2,3,1,2,3,1,2]
    raw.to_parquet(porto/'traj.parquet',index=False)
    def update(r):
        r['city']='porto';r['source_sha256']['traj.parquet']=sha256(porto/'traj.parquet')
    edit(porto/'run.json',update)
    target=labels.load_travel_type_labels(porto,'train')
    assert target['classes'].tolist()==[1,2,3]
    assert target['provenance']['source_column']=='call_type'
    assert target['provenance']['train_class_counts']==[2,1,1]
