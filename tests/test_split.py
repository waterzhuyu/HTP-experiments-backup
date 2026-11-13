import numpy as np
from htp_reproduction.prepare import split_train_validation


def test_vehicle_group_split_cannot_leak_test_or_validation():
    users = np.repeat(np.arange(100), np.arange(1, 101))
    official = np.arange(len(users)-200)
    train, val, held = split_train_validation(official, users)
    assert not np.intersect1d(train, val).size
    assert not np.intersect1d(users[train], users[val]).size
    assert np.array_equal(np.sort(np.r_[train, val]), official)
    assert np.all(np.isin(users[val], held))
    assert len(held) == int(np.ceil(len(np.unique(users[official]))*.05))
    train2, val2, held2 = split_train_validation(official, users)
    assert np.array_equal(train, train2) and np.array_equal(val, val2)
    assert np.array_equal(held, held2)
