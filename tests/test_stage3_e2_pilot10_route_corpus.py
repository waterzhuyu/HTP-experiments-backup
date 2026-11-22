import pytest

from htp_reproduction.stage3_e2_pilot10_route_corpus import alphabet, route_answer, rows


@pytest.mark.parametrize('representation', ['raw', 'factors'])
def test_e2_route_uses_whole_cpath_and_public_endpoints(representation):
    factors = [(0, 0, 0, 0), (1, 2, 3, 4), (6, 8, 4, 3)]
    records = {8: [0, 1, 2], 4: [0, 2]}
    batch, = list(rows('porto', representation, records, factors))
    assert [r['traj_id'] for r in batch] == [4, 8]
    assert batch[0]['prompt'] == batch[1]['prompt']
    assert batch[0]['answer'] != batch[1]['answer']
    assert batch[1]['answer'] == route_answer(representation, [0, 1, 2], factors)
    assert len(alphabet(representation, 3)) == (5 if representation == 'raw' else 28)


def test_factor_order_and_multiplicity_are_exact():
    t = '<e2_length_1><e2_bearing_2><e2_incoming_3><e2_outgoing_4>'
    assert route_answer('factors', [0, 0], [(1, 2, 3, 4)]) == '<e2_route>' + t + t + '<e2_end>'
