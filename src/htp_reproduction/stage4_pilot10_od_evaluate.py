"""Connect generated OD answers to the existing frozen GPS decoder and quality scores."""
import time

import numpy as np

from .stage2_generation_decode import InvalidGeneration
from .stage2_generation_decode_run import decode_row
from .stage2_generation_metrics import interval_metres, score_generated_population
from .stage4_pilot10_od_contract import emitted_input, route_outcomes

PREDICTION_FIELDS = {'traj_id','answer_text','stopped_on_eos','hit_generation_cap','generated_tokens'}


def decode_od(row, decoder, *, city, variant, num_roads):
    if (set(row) != PREDICTION_FIELDS or type(row.get('generated_tokens')) is not int
            or row['generated_tokens'] < 1):
        raise ValueError('Only emitted answer, ID, generation flags and measured token count are accepted')
    started = time.monotonic()
    core = {k:v for k,v in row.items() if k != 'generated_tokens'}
    try:
        emitted = emitted_input(core, city=city, variant=variant, num_roads=num_roads)
    except InvalidGeneration as error:
        decoded = {k:row[k] for k in PREDICTION_FIELDS - {'answer_text'}}
        decoded.update(status='invalid_generation',failure_reason=str(error),gps_traj=None,road_traj=None,
                       timestamps_s=None,duplicate_time_intervals=None,segment_road_agreement=None)
        route = None
    else:
        decoded = decode_row(dict(emitted,generated_tokens=row['generated_tokens']),decoder)
        route = emitted['given_route']
    decoded.update(emitted_route=route,decode_seconds=time.monotonic()-started)
    return decoded


def endpoint_errors(references, predictions):
    by_id = {r['traj_id']:r for r in references}
    errors = []
    for row in predictions:
        if row['status'] == 'decoded':
            true, pred = by_id[row['traj_id']]['gps_traj'], row['gps_traj']
            errors.append([float(interval_metres(np.array([true[i],pred[i]]))[0]) for i in (0,-1)])
    if not errors:
        return dict(valid_pairs=0, requested_pairs=len(references), origin=None, destination=None)
    values = np.asarray(errors)
    def summarize(x):
        return dict(mean_m=float(x.mean()),p50_m=float(np.quantile(x,.50)),p95_m=float(np.quantile(x,.95)))
    return dict(valid_pairs=len(values), requested_pairs=len(references),
                origin=summarize(values[:,0]), destination=summarize(values[:,1]))


def score_od(references, decoded, raw, conditions, adjacency, roads, *, city, variant):
    ids = conditions['traj_ids']
    if len(references) != len(ids) or {r['traj_id'] for r in references} != set(ids.tolist()):
        raise ValueError('VAL GPS references must exactly cover the requested OD condition IDs')
    local, by_id = {}, {}
    for prediction in raw:
        if set(prediction) != PREDICTION_FIELDS:
            raise ValueError('Unexpected reference field in raw prediction data')
        trip = prediction['traj_id']
        if trip in by_id:
            raise ValueError('Repeated raw outcome')
        by_id[trip] = {k:v for k,v in prediction.items() if k != 'generated_tokens'}
    for row in decoded:
        trip = row['traj_id']
        if trip in local or trip not in by_id:
            raise ValueError('Missing/duplicate decoded outcome')
        try:
            emitted = emitted_input(by_id[trip],city=city,variant=variant,num_roads=len(adjacency))
        except InvalidGeneration:
            expected = None
            if row['status'] != 'invalid_generation':
                raise ValueError('Decoded GPS was provided for an invalid emitted trajectory')
        else:
            expected = emitted['given_route']
        if row['emitted_route'] != expected:
            raise ValueError('Route changed after emission')
        local[trip] = row
    if set(local) != set(by_id):
        raise ValueError('Every raw prediction requires a GPS decode status')
    topo = route_outcomes(by_id.values(),ids,conditions['origin_road'],conditions['destination_road'],
                          adjacency,city=city,variant=variant)
    gps = score_generated_population(references,decoded,roads,city)
    return dict(topology_and_road_conditions=topo,gps_quality=gps,
                endpoint_gps_errors=endpoint_errors(references,decoded))
