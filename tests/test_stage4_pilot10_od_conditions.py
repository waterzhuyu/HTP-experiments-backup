from types import SimpleNamespace

import numpy as np

from htp_reproduction.stage4_pilot10_od_conditions import OD_FIELDS, build_split, departure_clock


def test_od_fields_do_not_contain_subsequent_roads_times_or_duration():
    d = SimpleNamespace(records=[dict(traj_id=4,path=[3,1,2,0],time_seq=[1_600_000_000,1_600_100_000],
                                      flag=5,user_id=999, gps_seq=[[1,2],[3,4]] )])
    class Dataset:
        records = d.records
        def __len__(self):
            return len(self.records)
    values, stat = build_split(Dataset(), 'chengdu', [set(),{2},{0},{1}])
    assert tuple(values) == OD_FIELDS
    np.testing.assert_array_equal(values['origin_road'], [3])
    np.testing.assert_array_equal(values['destination_road'], [0])
    assert stat['nonadjacent_native_route_count']==0
    d.records[0]['time_seq'][1]+=1
    d.records[0]['path']=[3,2,1,0]
    other, _ = build_split(Dataset(), 'chengdu', [set(),{2},{0},{1}])
    assert all(np.array_equal(values[key], other[key]) for key in values)


def test_public_clock_changes_local_day_and_hides_calendar_day():
    sec, weekend=departure_clock([1578067199, 1578067200], 'chengdu')
    np.testing.assert_array_equal(sec,[86399,0])
    np.testing.assert_array_equal(weekend, [False,True])
