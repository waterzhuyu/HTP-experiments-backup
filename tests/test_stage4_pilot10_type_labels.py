import numpy as np
import pytest

from htp_reproduction.stage4_pilot10_type_labels import label_block


def test_original_integer_values_are_not_remapped_or_val_fitted():
    a,counts=label_block([dict(traj_id=9,flag=8),dict(traj_id=1,flag=3),dict(traj_id=3,flag=8)], 'chengdu')
    assert a['labels'].tolist()==[8,3,8] and counts==[1,2]
    assert a['class_ids'].tolist()==[3,8]
    b,counts=label_block([dict(traj_id=55,flag=8)],'chengdu',a['class_ids'])
    np.testing.assert_array_equal(b['class_ids'],[3,8])
    assert counts==[0,1]
    with pytest.raises(ValueError,match='unseen'):
        label_block([dict(traj_id=2,flag=5)],'chengdu',a['class_ids'])
