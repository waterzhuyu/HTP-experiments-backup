from copy import deepcopy

import numpy as np
import pytest
import torch

from htp_reproduction.common import load_upstream
from htp_reproduction.stage2_native_data import (NativeStage2Dataset,collate_native,
    route_digest,validate_native_records)

load_upstream()
from dataloader_stage1 import batch_loader


def fixture():
    records=[]
    for trip,n in [(7,11),(4,5)]:
        records.append(dict(traj_id=trip,path=np.array([0,2]),time_seq=np.arange(n)*10,
            gps_seq=np.column_stack((104.1+np.arange(n)*.0001,30.7+np.arange(n)*.0002)),
            percent_dist=np.array([.123]+[.007]*(n-1)),
            dxy=np.column_stack((np.arange(n)*1e-5,-np.arange(n)*1e-6))))
    rows=[dict(record=r,occurrence=np.array([0]*3+[1]*(len(r['gps_seq'])-3)),ambiguous=False,raw_row=i)
          for i,r in enumerate(records)]
    mbr=dict(min_lon=103.92,max_lon=104.21,min_lat=30.56,max_lat=30.79)
    z=dict(mean_percent_dist=.01,std_percent_dist=.02,mean_dx=.0001,std_dx=.0002,mean_dy=.0003,std_dy=.0004)
    geo=torch.tensor([[[.1,.1],[.2,.2],[0.,0.]],[[.2,.2],[.3,.3],[0.,0.]],[[.4,.4],[.5,.5],[.6,.6]]])
    return rows,mbr,z,geo,torch.tensor([2,2,3])


@pytest.mark.parametrize('variant',['E3-b','E3-c'])
def test_exact_upstream_normalization_and_targets_no_block_reset_or_input_mutation(variant):
    rows,mbr,z,geo,geo_n=fixture();before=deepcopy(rows)
    ours=collate_native(rows,variant=variant,mbr=mbr,z_score=z,road_geo=geo,road_geo_lens=geo_n)
    reference=batch_loader([(r['record'],len(r['record']['gps_seq']),2) for r in rows],mbr,z,geo,geo_n)
    for key,old in [('x','x'),('lengths','traj_len'),('road_seq','road_seq'),('road_gps','road_gps'),
        ('road_gps_len','road_gps_len'),('target_percent','road_percent'),('target_dxy','dxy')]:
        torch.testing.assert_close(ours['model_inputs'][key],reference[old],rtol=0,atol=0)
    assert ours['model_inputs']['target_percent'][0,3] == pytest.approx((.007-.01)/.02)
    assert ours['model_inputs']['block_ids'][0,:11].tolist() == [0]*3+[1]*8
    for a,b in zip(rows,before,strict=True):
        for name in ['gps_seq','percent_dist','dxy','time_seq']:
            np.testing.assert_array_equal(a['record'][name],b['record'][name])


def test_native_cache_refuses_all_partial_views_before_reading_files():
    for view in ['prefix80','even_points','odd_points','prefix','anything']:
        with pytest.raises(ValueError,match='cannot serve'):
            NativeStage2Dataset('/does/not/exist','train',view=view)


def test_frozen_identity_route_and_point_support_are_enforced():
    rows,*_=fixture();records=[r['record'] for r in rows]
    ids=np.array([4,7]);indices=np.array([1,0]);offsets=np.array([0,5,16])
    hashes=np.array([route_digest([0,2]),route_digest([0,2])])
    validate_native_records(records,indices,ids,offsets,hashes)
    for defect in ['missing','reorder','route','time','increment']:
        broken=deepcopy(records)
        if defect=='missing':broken.pop()
        elif defect=='reorder':broken.reverse()
        elif defect=='route':broken[0]['path']=np.array([2,0])
        elif defect=='time':broken[0]['time_seq']=np.arange(10)
        else:broken[0]['percent_dist']=np.zeros(10)
        with pytest.raises(ValueError):validate_native_records(broken,indices,ids,offsets,hashes)
