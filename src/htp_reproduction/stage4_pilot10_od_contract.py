"""Shared OD prompt, target grammar and generated-route condition checks."""
import re

import numpy as np

from .stage2_codec import parse_segments
from .stage2_generation_decode import InvalidGeneration, emitted_support
from .stage2_pilot10_encoding import validate_row
from .stage2_text import integer, road_sequence

CITY_VIEW = {'chengdu': ('Chengdu', 10.), 'porto': ('Porto', 15.)}
LEGACY_ROUTE = re.compile(r'<traj>((?:<road_(?:0|[1-9][0-9]*)>)+)<end>\n(.+)', re.DOTALL)


def prompt(city, origin, destination, local_second, weekend, num_roads):
    name, cadence = CITY_VIEW[city]
    if (not integer(local_second) or not 0 <= local_second < 86400 or not isinstance(weekend, (bool, np.bool_))):
        raise ValueError('Valid observed local departure clock and day type required')
    h, rest = divmod(int(local_second), 3600)
    m, s = divmod(rest, 60)
    day = 'weekend' if weekend else 'weekday'
    start = road_sequence((origin,), num_roads)
    end = road_sequence((destination,), num_roads)
    return (f'Generate the complete trajectory from its endpoints.\nCity: {name}\n'
            f'Origin road: {start}\nDestination road: {end}\n'
            f'Departure: {h:02d}:{m:02d}:{s:02d} local time, {day}\n'
            f'City sampling cadence: {int(cadence)} seconds.\n'
            'Output the ordered route and trajectory pattern tokens in the trained representation.')


def supervised_row(city, condition, encoded, *, variant, num_roads):
    (trip, origin, destination, local_second, weekend) = condition
    user = prompt(city, origin, destination, local_second, weekend, num_roads)
    validate_row(encoded, view='full_native', variant=variant, num_roads=num_roads)
    route = encoded['route']
    if trip != encoded['traj_id'] or route[0] != origin or route[-1] != destination:
        raise ValueError('Ground-truth answer and independently held public endpoint IDs differ')
    answer = encoded['input_text']
    if variant == 'E3-a':
        answer = '<traj>' + road_sequence(route, num_roads) + '<end>\n' + answer
    return dict(traj_id=int(trip), prompt=user, answer=answer, match_status='full_native')


def parse_output(text, *, variant, num_roads):
    if not isinstance(text, str) or len(text) > 1_000_000:
        raise InvalidGeneration('invalid_origin_destination_answer_text')
    if variant == 'E3-a':
        m = LEGACY_ROUTE.fullmatch(text)
        if m is None:
            raise InvalidGeneration('invalid_origin_destination_legacy_route_envelope')
        entries = re.findall(r'<road_([0-9]+)>', m[1])
        if not 1 <= len(entries) <= 512 or any(len(s) > len(str(num_roads)) for s in entries):
            raise InvalidGeneration('invalid_route_size_or_vocabulary')
        route = [int(s) for s in entries]
        if max(route) >= num_roads:
            raise InvalidGeneration('invalid_route_size_or_vocabulary')
        return route, m[2]
    if variant not in {'E3-b','E3-c'}:
        raise ValueError('Unknown E3 variant')
    try:
        segments = parse_segments(text, variant=variant, num_roads=num_roads)
    except ValueError as error:
        raise InvalidGeneration('invalid_origin_destination_interleaved_answer: ' + str(error)) from error
    return [road for s in segments for road in s.roads], text


def emitted_input(pred, *, city, variant, num_roads):
    """Build decoder inputs solely from the generated answer and recorded EOS."""
    if (set(pred) != {'traj_id', 'answer_text', 'stopped_on_eos', 'hit_generation_cap'}
            or type(pred['traj_id']) is not int or pred['traj_id'] < 0
            or type(pred['stopped_on_eos']) is not bool or type(pred['hit_generation_cap']) is not bool
            or pred['stopped_on_eos'] == pred['hit_generation_cap']):
        raise ValueError('Only emitted text, trip ID and exact generation termination are accepted')
    if pred['hit_generation_cap']:
        raise InvalidGeneration('generation_cap_without_eos')
    route, rhythm = parse_output(pred['answer_text'], variant=variant, num_roads=num_roads)
    decoded = dict(pred, answer_text=rhythm, given_route=route)
    emitted_support(decoded, variant=variant, num_roads=num_roads, cadence_seconds=CITY_VIEW[city][1])
    return decoded


def route_outcomes(predictions, requested_ids, origins, destinations, adjacency, *, city, variant):
    """Rate topology and requested endpoint conditions over the entire requested population."""
    ids = [int(i) for i in requested_ids]
    unique = set(ids)
    if (not ids or len(unique) != len(ids) or len(origins) != len(ids) or len(destinations) != len(ids)
            or any(r < 0 or r >= len(adjacency) for r in (*origins, *destinations))):
        raise ValueError('Exact requested origin/destination population required')
    requested = dict(zip(ids, zip(origins, destinations, strict=True), strict=True))
    seen, failed = set(), {}
    counts = dict(valid_answer=0, directed_legal_route=0, origin_road_matched=0,
                  destination_road_reached=0, both_endpoints_matched=0, legal_with_both_endpoints=0)
    for row in predictions:
        i = row['traj_id']
        if i in seen or i not in requested:
            raise ValueError('Repeated or unrequested generated outcome')
        seen.add(i)
        try:
            generated = emitted_input(row, city=city, variant=variant, num_roads=len(adjacency))
        except InvalidGeneration as exc:
            key = str(exc)
            failed[key] = failed.get(key, 0) + 1
            continue
        route = generated['given_route']
        a,b = requested[i]
        start, end = route[0] == a, route[-1] == b
        legal = all(y in adjacency[x] for x, y in zip(route[:-1], route[1:], strict=True))
        counts['valid_answer'] += 1
        counts['directed_legal_route'] += int(legal)
        counts['origin_road_matched'] += int(start)
        counts['destination_road_reached'] += int(end)
        counts['both_endpoints_matched'] += int(start and end)
        counts['legal_with_both_endpoints'] += int(legal and start and end)
    if seen != unique:
        raise ValueError('Missing generated outcomes; all requested IDs must be retained')
    return dict(total=len(ids), counts=counts, rates={k:v/len(ids) for k,v in counts.items()}, failures=failed,
                scope='Emitted-route topology and first/last road conditions; excludes coordinate-level success and physical metrics.')
