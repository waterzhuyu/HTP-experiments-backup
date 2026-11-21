import numpy as np

from htp_reproduction.stage4_pilot10_joint_schedule import ALL_TASKS, ARMS, materialize, common_full_coverage_capacity


def pools():
    return {x:(np.arange(5+i,dtype=np.int64),np.tile(np.array([2,10],dtype=np.int64),(5+i,1)))
            for i,x in enumerate(ALL_TASKS)}


def test_exact_ratios_shared_steps_and_deterministic_cycles():
    small=pools()
    joint,meta=materialize(small,'joint_2_1',30,2,8)
    clone,_=materialize(small,'joint_2_1',30,2,8)
    np.testing.assert_array_equal(joint,clone)
    assert all(np.count_nonzero(e['task_index']<2)==20 for e in joint)
    assert meta['planned_optimizer_steps']==8 and meta['target_tokens']==120
    assert meta['tasks']['given_route']['unique']==5 and meta['tasks']['given_route']['repeated']==15
    gen,solo=materialize(small,'g_only',30,2,8)
    assert np.all(gen['task_index']<2) and solo['planned_optimizer_steps']==meta['planned_optimizer_steps']


def test_full_coverage_bound_includes_every_active_pool():
    data=pools()
    n=common_full_coverage_capacity(data)
    for arm in ARMS:
        _,stats=materialize(data,arm,n,1,64)
        assert all(v['unseen']==0 for v in stats['tasks'].values() if v['scheduled'])
