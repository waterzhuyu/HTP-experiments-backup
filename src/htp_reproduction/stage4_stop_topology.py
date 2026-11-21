"""Build road-incident intersection masks and contiguous abnormal-stop labels."""
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ARM_SEPARATION_DEG = 20.
JUNCTION_RADIUS_M = 30.
STOP_SPEED_MPS = .5
STOP_DURATION_S = 60.


def intersection_endpoints(wkt, arcs, scale):
    """Verified directed joins and distinct outward arm bearings, preserving nonadjacent crossings."""
    arcs = np.asarray(arcs)
    scale = np.asarray(scale, dtype=np.float64)
    if (arcs.ndim != 2 or arcs.shape[1] != 2 or arcs.dtype.kind not in 'iu'
            or np.any(arcs < 0) or np.any(arcs >= len(wkt)) or scale.shape != (2,)
            or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError('Invalid dense directed road graph or metric projection')
    raw = shapely.from_wkt(wkt)
    endpoints = np.empty((len(wkt), 2, 2), dtype=np.float64)
    bearings = np.empty((len(wkt), 2), dtype=np.float64)
    for i, geometry in enumerate(raw):
        if geometry is None or geometry.geom_type != 'LineString':
            raise ValueError('Each edge must have its directed LineString')
        xy = np.asarray(geometry.coords, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError('Invalid directed road geometry')
        endpoints[i] = xy[[0, -1]]
        vectors = np.diff(xy, axis=0) * scale
        use = np.flatnonzero(np.linalg.norm(vectors, axis=1) > 1e-6)
        if not len(use):
            raise ValueError('Zero-length directed road')
        outgoing = np.stack((vectors[use[0]], -vectors[use[-1]]))
        bearings[i] = np.mod(np.degrees(np.arctan2(outgoing[:, 1], outgoing[:, 0])), 360.)
    f, t = arcs.T
    if not np.array_equal(endpoints[f, 1], endpoints[t, 0]):
        raise ValueError('Directed transitions do not join at their recorded endpoints')
    size = 2 * len(wkt)
    graph = coo_matrix((np.ones(len(arcs), dtype=np.bool_), (2 * f + 1, 2 * t)), shape=(size, size))
    components, groups = connected_components(graph, directed=False, return_labels=True)
    flat = bearings.ravel()
    order = np.lexsort((flat, groups))
    changes = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1, size]
    grouped = np.zeros(components, dtype=bool)
    for a, b in zip(changes[:-1], changes[1:], strict=True):
        if b - a < 3:
            continue
        bearings_here = flat[order[a:b]]
        gap = np.diff(np.r_[bearings_here, bearings_here[0] + 360.])
        grouped[groups[order[a]]] = np.count_nonzero(gap > ARM_SEPARATION_DEG) >= 3
    mask = grouped[groups].reshape(len(wkt), 2)
    return endpoints, mask, dict(directed_transitions=len(arcs), endpoint_components=components,
        junction_components=int(grouped.sum()), road_endpoints_at_junction=int(mask.sum()),
        distinct_coordinates_at_junction=len(np.unique(endpoints[mask], axis=0)))


def exclusion_mask(gps, roads, endpoints, mask, scale):
    distance_m = np.linalg.norm((gps[:, None, :] - endpoints[roads]) * scale, axis=2)
    return np.any(mask[roads] & (distance_m <= JUNCTION_RADIUS_M), axis=1)


def abnormal_stop_features(interval_seconds, speed, occurrence, near_junction, cadence):
    """Run length sums only supported, same-occurrence, slow nonjunction intervals."""
    dt, speed, occurrence, near = map(np.asarray, (interval_seconds, speed, occurrence, near_junction))
    if (not np.isfinite(dt).all() or np.any(dt < 0) or speed.shape != dt.shape
            or not np.isfinite(speed).all() or np.any(speed < 0)
            or occurrence.shape != (len(dt) + 1,) or near.shape != occurrence.shape
            or near.dtype != np.bool_ or cadence <= 0):
        raise ValueError('Observed point/interval support differs')
    observed = (dt > 0) & (dt <= 2 * cadence)
    junction = near[:-1] | near[1:]
    stationary = speed <= STOP_SPEED_MPS
    eligible = observed & stationary & (occurrence[:-1] == occurrence[1:]) & ~junction
    # Sentinel changes delimit every consecutive run, including the final interval.
    boundaries = np.flatnonzero(np.diff(np.r_[False, eligible, False]))
    starts, ends = boundaries[::2], boundaries[1::2]
    elapsed = np.r_[0., np.cumsum(dt)]
    longest = float(np.max(elapsed[ends] - elapsed[starts], initial=0.))
    supported = bool(np.any(observed))
    return dict(label=int(longest > STOP_DURATION_S) if supported else -1, longest_s=longest,
                observed_intervals=int(observed.sum()), near_junction_points=int(near.sum()),
                excluded_slow_junction_intervals=int(np.count_nonzero(observed & stationary & junction)),
                long_gap_intervals=int(np.count_nonzero(dt > 2 * cadence)),
                zero_time_intervals=int(np.count_nonzero(dt == 0)))
