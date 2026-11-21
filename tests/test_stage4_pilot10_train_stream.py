import numpy as np
import pytest

from htp_reproduction.stage4_pilot10_joint_schedule import ALL_TASKS, SCHEDULE_DTYPE
from htp_reproduction.stage4_pilot10_train_stream import JointTrainPacket, PackedTask


def write_task(folder, eos):
    folder.mkdir()
    for k,v in [('ids',[4,21]),('offsets',[0,4,7]),('prefix_tokens',[2,1]),('input_ids',[10,11,12,eos,13,14,eos])]:
        dtype='<i4' if k=='input_ids' else '<i8'
        np.save(folder/(k+'.npy'),np.asarray(v,dtype=dtype),allow_pickle=False)
    return dict(packaged=2,context_tokens=7,target_tokens=4)


def test_task_and_trip_are_both_used_and_mask_matches_exact_boundary(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'
    na,nb=write_task(a,99),write_task(b,99)
    modified=np.load(b/'input_ids.npy')
    modified[1]=45
    np.save(b/'input_ids.npy',modified)
    tasks=[PackedTask(a,na,100,512,99),PackedTask(b,nb,100,512,99)]
    reader=JointTrainPacket.__new__(JointTrainPacket)
    reader.tasks=tasks
    reader.record={'arms':{'g_only':{'effective_batch':2}}}
    reader.schedules={'g_only':np.array([[(0,4),(1,4),(1,21)]],dtype=SCHEDULE_DTYPE)}
    first,tail=list(reader.batches('g_only',0))
    assert first.target_tokens==4 and first.context_tokens==8
    assert first.task_counts[ALL_TASKS[0]]==first.task_counts[ALL_TASKS[1]]==1
    assert first.examples[0]['input_ids']==[10,11,12,99]
    assert first.examples[1]['input_ids']==[10,45,12,99]
    assert first.examples[1]['labels']==[-100,-100,12,99]
    assert tail.examples[0]['labels']==[-100,14,99]
    assert reader.batch('g_only',0,0,materialize=False).token_boundary_sha256==first.token_boundary_sha256
    with pytest.raises(ValueError,match='absent'):
        tasks[0].locate(22)


def test_wrong_eos_fails_for_the_packed_task(tmp_path):
    meta=write_task(tmp_path/'stage',98)
    with pytest.raises(ValueError,match='EOS'):
        PackedTask(tmp_path/'stage',meta,100,512,99)
