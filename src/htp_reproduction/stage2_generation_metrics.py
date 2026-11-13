"""Full requested-population generation metrics with explicit undefined outcomes."""
from collections import Counter

import numpy as np
from scipy.stats import wasserstein_distance

from .official_metrics import official
from .stage2_destination import coordinates


SPEED_EDGES = np.array([0, .1, .5, 1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90, np.inf])
STOP_EDGES = np.array([0, 1, 10, 30, 60, 120, 300, 600, 1800, 3600, np.inf])
COUNT_EDGES = np.array([0, 20, 40, 60, 80, 100, 120, 160, 200, 256, 512, np.inf])
HTP8_NAMES = ('T_Dist', 'S_Dist', 'Radius', 'G_Den', 'G_Pat', 'R_Den', 'R_Pat', 'PR_Dist')
BOUNDS = {'chengdu': (103.92, 30.56, 104.21, 30.79), 'porto': (-8.69, 41.13, -8.55, 41.19)}


def trajectory_arrays(row, num_roads):
    gps = coordinates(row['gps_traj'], 'Metric GPS')
    assigned = np.asarray(row['road_traj'])
    times = np.asarray(row['timestamps_s'], dtype=float)
    if (not len(gps) or assigned.shape != (len(gps),) or assigned.dtype.kind not in 'iu'
            or np.any(assigned < 0) or np.any(assigned >= num_roads)
            or times.shape != (len(gps),) or not np.isfinite(times).all()):
        raise ValueError('Nonempty aligned GPS/static-road/finite-time arrays required')
    return gps, assigned.astype(np.int64), times


def interval_metres(points):
    """Vectorized haversine with the upstream metric radius, 6371000 metres."""
    p = np.deg2rad(points)
    delta = np.diff(p, axis=0)
    h = np.sin(delta[:, 1]/2)**2 + np.cos(p[:-1, 1])*np.cos(p[1:, 1])*np.sin(delta[:, 0]/2)**2
    return 2*6371000*np.arcsin(np.sqrt(np.clip(h, 0, 1)))


class PhysicalPopulation:
    """Each trip contributes one unit to extended histograms, even on failure."""
    def __init__(self, city):
        if city not in BOUNDS:
            raise ValueError('Known city required')
        self.city = city
        # Speed/stop extras: invalid time, no interval, failed generation.
        self.speed = np.zeros(len(SPEED_EDGES)-1+3)
        self.stop = np.zeros(len(STOP_EDGES)-1+3)
        self.count = np.zeros(len(COUNT_EDGES)-1+1)
        self.positive_speed = np.zeros(len(SPEED_EDGES)-1, dtype=np.int64)
        self.samples = self.failed = self.points = self.outside = 0
        self.intervals = self.positive_intervals = self.zero_intervals = self.negative_intervals = 0
        self.no_interval_trips = self.invalid_time_trips = self.over_60 = 0
        self.valid_stop_trips = 0
        self.valid_stop_sum = 0.

    def add_failure(self):
        self.samples += 1
        self.failed += 1
        self.speed[-1] += 1
        self.stop[-1] += 1
        self.count[-1] += 1

    def add(self, gps, times):
        self.samples += 1
        self.points += len(gps)
        self.count[:-1] += np.histogram([len(gps)], COUNT_EDGES)[0]
        low_lon, low_lat, high_lon, high_lat = BOUNDS[self.city]
        self.outside += int(np.count_nonzero((gps[:, 0] <= low_lon) | (gps[:, 0] >= high_lon)
            | (gps[:, 1] <= low_lat) | (gps[:, 1] >= high_lat)))
        dt = np.diff(times)
        self.intervals += len(dt)
        if not len(dt):
            self.no_interval_trips += 1
            self.speed[-2] += 1
            self.stop[-2] += 1
            return
        good = dt > 0
        self.positive_intervals += int(good.sum())
        self.zero_intervals += int(np.count_nonzero(dt == 0))
        self.negative_intervals += int(np.count_nonzero(dt < 0))
        velocity = interval_metres(gps)[good]/dt[good]
        if not np.isfinite(velocity).all():
            raise ValueError('Nonfinite speed from finite metric inputs')
        hist = np.histogram(velocity, SPEED_EDGES)[0]
        self.positive_speed += hist
        self.over_60 += int(np.count_nonzero(velocity > 60))
        # Normalize by ALL intervals of this trip, including invalid timestamps.
        self.speed[:-3] += hist/len(dt)
        self.speed[-3] += int((~good).sum())/len(dt)
        if not good.all():
            self.invalid_time_trips += 1
            self.stop[-3] += 1
            return  # Whole-trip longest stop is undefined across invalid time.
        longest = current = 0.
        for speed, seconds in zip(velocity, dt, strict=True):
            current = current + seconds if speed <= .5 else 0.
            longest = max(longest, current)
        self.stop[:-3] += np.histogram([longest], STOP_EDGES)[0]
        self.valid_stop_sum += longest
        self.valid_stop_trips += 1

    def summary(self):
        if self.samples < 1:
            raise ValueError('Nonempty requested population required')
        for values in [self.speed, self.stop, self.count]:
            if not np.isclose(values.sum(), self.samples, rtol=1e-12, atol=1e-8):
                raise ValueError('Extended metric lost trip mass')
        return dict(samples=self.samples, failed_generation_trips=self.failed, points=self.points,
            intervals=self.intervals, positive_intervals=self.positive_intervals,
            zero_time_intervals=self.zero_intervals, negative_time_intervals=self.negative_intervals,
            no_interval_trips=self.no_interval_trips, invalid_time_trips=self.invalid_time_trips,
            valid_longest_stop_trips=self.valid_stop_trips,
            mean_valid_longest_stop_seconds=self.valid_stop_sum/self.valid_stop_trips if self.valid_stop_trips else None,
            positive_interval_speed_over_60mps_fraction=self.over_60/self.positive_intervals if self.positive_intervals else None,
            out_of_city_bounds_point_fraction=self.outside/self.points if self.points else None,
            speed_all_trip_mass=self.speed.tolist(), stop_all_trip_counts=self.stop.tolist(),
            point_count_all_trip_counts=self.count.tolist(), positive_interval_speed_counts=self.positive_speed.tolist())


def compare_physical(real, generated):
    rs, gs = real.summary(), generated.summary()
    if real.samples != generated.samples:
        raise ValueError('Both physical populations must retain all requested trips')
    positive = real.positive_intervals > 0 and generated.positive_intervals > 0
    edges = lambda x: [float(v) if np.isfinite(v) else '+inf' for v in x]
    return dict(speed_js_all_trips_extended=float(official.JS_divergence(real.speed, generated.speed)),
        longest_stop_js_all_trips_extended=float(official.JS_divergence(real.stop, generated.stop)),
        point_count_js_all_trips_extended=float(official.JS_divergence(real.count, generated.count)),
        speed_js_fixed_positive_intervals=float(official.JS_divergence(real.positive_speed, generated.positive_speed)) if positive else None,
        positive_interval_js_undefined_reason=None if positive else 'One population has no positive-time intervals',
        real=rs, generated=gs,
        histogram_edges=dict(speed_mps=edges(SPEED_EDGES), longest_stop_seconds=edges(STOP_EDGES), point_count=edges(COUNT_EDGES)),
        extended_categories=dict(speed=['nonpositive_time_interval', 'trip_without_interval', 'invalid_generation'],
            longest_stop=['trip_with_nonpositive_time', 'trip_without_interval', 'invalid_generation'], point_count=['invalid_generation']),
        convention='Unrounded GPS; emitted times untouched, no ground-truth time warp. Equal trip mass for extended speed; one trip for stop/count. Separate interval-weighted speed is conditional on positive time. Haversine R6371000m, stop<=0.5m/s, JS base2 +1e-10 smoothing as upstream.')


def spatial_scores(real, generated, roads, city):
    """Exact upstream metrics where defined; no invented scores for absent GPS."""
    additional = dict(real_samples=len(real), generated_samples=len(generated),
        real_points=sum(len(x[0]) for x in real), generated_points=sum(len(x[0]) for x in generated))
    if not generated:
        return dict(htp8={k: None for k in HTP8_NAMES},
            undefined={k: 'No valid generated GPS trajectories' for k in HTP8_NAMES},
            additional=dict(additional, pr_wasserstein_m=None, real_pr_mean_m=None, generated_pr_mean_m=None),
            convention='No valid generated coordinates: spatial distributions undefined, never replaced with zero/perfect scores')
    real_gps, real_roads = [x[0] for x in real], [x[1] for x in real]
    gen_gps, gen_roads = [np.round(x[0], 6) for x in generated], [x[1] for x in generated]
    rd = official.eval_road_density(real_roads, roads)
    gd = official.eval_road_density(gen_roads, roads)
    rp = official.eval_gps2road_distance(real_gps, real_roads, roads)
    gp = official.eval_gps2road_distance(gen_gps, gen_roads, roads)
    rt, rs = official.eval_travel_and_segment_distance(real_gps)
    gt, gs = official.eval_travel_and_segment_distance(gen_gps)
    rr, gr = official.eval_radius(real_gps), official.eval_radius(gen_gps)
    rg, gg = official.eval_grid_density(real_gps, city, 100), official.eval_grid_density(gen_gps, city, 100)
    undefined = {}
    def js(name, a, b):
        if not len(a) or not len(b):
            undefined[name] = 'One population has no contributing values'
            return None
        return float(official.calculate_jsd(a, b))
    values = dict(T_Dist=js('T_Dist', rt, gt), S_Dist=js('S_Dist', rs, gs), Radius=js('Radius', rr, gr),
        G_Den=float(official.cosine_similarity(rg, gg)), G_Pat=float(official.eval_pattern(rg, gg, 100)),
        R_Den=float(official.cosine_similarity(rd, gd)), R_Pat=float(official.eval_pattern(rd, gd, 100)),
        PR_Dist=js('PR_Dist', rp, gp))
    if any(v is not None and not np.isfinite(v) for v in values.values()):
        raise ValueError('Unexpected nonfinite upstream spatial metric')
    additional.update(pr_wasserstein_m=float(wasserstein_distance(np.asarray(rp)*1000, np.asarray(gp)*1000)),
        real_pr_mean_m=float(np.mean(rp)*1000), generated_pr_mean_m=float(np.mean(gp)*1000))
    return dict(htp8=values, undefined=undefined, additional=additional,
        convention='Exact vendor functions, GENERATED GPS rounded6 only; all reference trips vs valid generated trips. Source km for adaptive JSD, metres for PR Wasserstein. No matched-ID reference filtering or time/point warp.')


def score_generated_population(references, predictions, roads, city):
    if not references or city not in BOUNDS:
        raise ValueError('Nonempty complete reference population and known city required')
    ids = [r['traj_id'] for r in references]
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Unique integer reference trip IDs required')
    lookup = {r['traj_id']: r for r in references}
    seen = set()
    real, generated = [], []
    rp, gp = PhysicalPopulation(city), PhysicalPopulation(city)
    for row in references:
        arrays = trajectory_arrays(row, len(roads))
        real.append(arrays)
        rp.add(arrays[0], arrays[2])
    failures, statuses = Counter(), Counter()
    eos = capped = 0
    generated_tokens = 0
    decode_seconds = 0.
    for row in predictions:
        trip = row['traj_id']
        if type(trip) is not int or trip not in lookup or trip in seen:
            raise ValueError('Repeated/out-of-split prediction; no silent intersection')
        seen.add(trip)
        if (type(row['stopped_on_eos']) is not bool or type(row['hit_generation_cap']) is not bool
                or row['stopped_on_eos'] == row['hit_generation_cap']
                or type(row['generated_tokens']) is not int or row['generated_tokens'] < 1
                or not np.isfinite(row['decode_seconds']) or row['decode_seconds'] < 0):
            raise ValueError('Invalid prediction termination/cost diagnostics')
        eos += int(row['stopped_on_eos'])
        capped += int(row['hit_generation_cap'])
        generated_tokens += row['generated_tokens']
        decode_seconds += row['decode_seconds']
        statuses[row['status']] += 1
        if row['status'] == 'invalid_generation':
            if (not isinstance(row['failure_reason'], str) or not row['failure_reason']
                    or any(row[k] is not None for k in ['gps_traj', 'road_traj', 'timestamps_s',
                        'duplicate_time_intervals', 'segment_road_agreement'])):
                raise ValueError('Invalid generation must retain reason and null decoded arrays')
            failures[row['failure_reason']] += 1
            gp.add_failure()
        elif row['status'] == 'decoded':
            if row['failure_reason'] is not None or not row['stopped_on_eos']:
                raise ValueError('Decoded row must have complete EOS and no failure reason')
            arrays = trajectory_arrays(row, len(roads))
            if (np.any(np.diff(arrays[2]) < 0) or arrays[2][0] != 0
                    or row['duplicate_time_intervals'] != int(np.count_nonzero(np.diff(arrays[2]) == 0))):
                raise ValueError('Emitted times must start at zero and be nondecreasing, with exact duplicate count')
            agreement = row['segment_road_agreement']
            if agreement is not None and (not np.isfinite(agreement) or not 0 <= agreement <= 1):
                raise ValueError('Invalid generated segment-road agreement')
            generated.append(arrays)
            gp.add(arrays[0], arrays[2])
        else:
            raise ValueError('Unknown generation outcome')
    if seen != set(ids):
        raise ValueError('Missing predictions: every frozen reference ID must have a row')
    return dict(requested_samples=len(ids), predicted_rows=len(seen), decoded_samples=len(generated),
        valid_generation_coverage=len(generated)/len(ids), invalid_generation_samples=len(ids)-len(generated),
        statuses=dict(statuses), failure_reasons=dict(failures), eos_stopped_samples=eos, generation_cap_samples=capped,
        mean_generated_tokens=generated_tokens/len(ids), decode_seconds=decode_seconds,
        spatial=spatial_scores(real, generated, roads, city), physical=compare_physical(rp, gp),
        spatial_full_generated_coverage=len(generated) == len(ids), formal_hypothesis_result=False,
        population_convention='All frozen references and all requested prediction IDs; invalid GPS has no invented spatial location. Spatial scores conditional on available generated geometry, coverage explicit; extended physical histograms retain every trip.')
