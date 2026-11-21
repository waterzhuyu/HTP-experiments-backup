import numpy as np
import pytest

from htp_reproduction.stage2_sft_core import adapter_state, make_optimizer, restore_checkpoint, save_checkpoint
from htp_reproduction.stage2_text import TaskCollator
from htp_reproduction.stage4_pilot10_joint_sft_run import compare_adapters, update_from_event
from htp_reproduction.stage4_pilot10_joint_schedule import ALL_TASKS, SCHEDULE_DTYPE
from htp_reproduction.stage4_pilot10_train_stream import ScheduledBatch
from test_stage2_sft_core import examples,tiny


def test_scheduled_arm_uses_real_answer_training_and_replay(tmp_path):
    rows=examples()
    ids=np.array([(0,4),(1,4),(2,21)],dtype=SCHEDULE_DTYPE)
    counts={k:int(i<3) for i,k in enumerate(ALL_TASKS)}
    batch=ScheduledBatch(ids,rows,counts,8,18,'a'*64)
    event=dict(epoch=1,offset=0,samples=3,task_counts=counts,target_tokens=8,context_tokens=18,
               token_boundary_sha256='a'*64)
    class Packet:
        def batch(self,arm,epoch,start):
            assert (arm,epoch,start)==('joint_1_1',0,0)
            return batch
    p=Packet()
    m=tiny(dropout=.05,checkpointing=True)
    opt,sch=make_optimizer(m,12)
    collator=TaskCollator(2)
    assert update_from_event(p,'joint_1_1',event,m,opt,sch,collator,'cpu')['supervised_tokens']==8
    c=tmp_path/'cp'
    save_checkpoint(c,m,opt,sch,contract={'arm':'joint_1_1'},progress={'step':1})
    expected=update_from_event(p,'joint_1_1',event,m,opt,sch,collator,'cpu')
    state=adapter_state(m)
    b=tiny(dropout=.05,checkpointing=True)
    o,l=make_optimizer(b,12)
    restore_checkpoint(c,b,o,l,contract={'arm':'joint_1_1'})
    replay=update_from_event(p,'joint_1_1',event,b,o,l,collator,'cpu')
    assert compare_adapters(state,adapter_state(b),expected['loss'],replay['loss'])['max_abs_difference']==0.
    with pytest.raises(ValueError,match='attested'):
        update_from_event(p,'joint_1_1',dict(event,target_tokens=9),b,o,l,collator,'cpu')
