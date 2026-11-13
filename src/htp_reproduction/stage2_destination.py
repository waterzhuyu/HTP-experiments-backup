"""Destination targets and all-row metrics; never an encoder input interface.

The answer is an original road ID (last observed point's original opath). Static
road arc midpoints map predicted road tokens to locations without using labels.
No fitted endpoint representative, TEST tuning, hidden filtering, or probe.
"""
from dataclasses import dataclass

import numpy as np

from .h1_probes import integer_vector
from .stage2_matching import LocalFrame


def coordinates(value, name):
    x = np.asarray(value)
    if (x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind not in 'fiu'
            or not np.isfinite(x).all() or np.any(np.abs(x) > [180,90])):
        raise ValueError(name+' must contain finite longitude/latitude degree pairs')
    return x.astype(np.float64, copy=True)


def road_midpoints(geometries, frame):
    """Half projected arclength, not a vertex average or destination fit."""
    if not isinstance(frame, LocalFrame) or not len(geometries):
        raise ValueError('Fixed city frame and complete static road geometry required')
    result = []
    for geometry in geometries:
        xy = frame.project(geometry)
        if len(xy) < 2: raise ValueError('Road needs at least two vertices')
        lengths = np.linalg.norm(np.diff(xy,axis=0),axis=1)
        total = lengths.sum()
        if total <= 0: raise ValueError('Zero-length static road')
        cumulative = np.cumsum(lengths)
        edge = int(np.searchsorted(cumulative,total/2,side='left'))
        previous = cumulative[edge-1] if edge else 0.
        fraction = (total/2-previous)/lengths[edge]
        result.append(xy[edge]+fraction*(xy[edge+1]-xy[edge]))
    return frame.inverse(result)


def destination_target(gps, opath, num_roads):
    """Label-only complete-trip input. Never pass this object to the encoder."""
    points = coordinates(gps,'Target trip GPS')
    roads = integer_vector(opath,'Original observed road labels')
    if len(points) < 2 or len(points) != len(roads) or np.any(roads >= num_roads):
        raise ValueError('Unaligned or out-of-vocabulary endpoint label')
    return int(roads[-1]), points[-1].copy()


def haversine_metres(a, b):
    a,b = coordinates(a,'Predicted location'),coordinates(b,'True destination')
    if a.shape != b.shape: raise ValueError('Location rows must align')
    a,b = np.deg2rad(a),np.deg2rad(b)
    delta = b-a
    h = np.sin(delta[:,1]/2)**2+np.cos(a[:,1])*np.cos(b[:,1])*np.sin(delta[:,0]/2)**2
    return 2*6371008.8*np.arcsin(np.sqrt(np.clip(h,0,1)))


def top5_road_ids(logits, num_roads):
    scores = np.asarray(logits)
    if (type(num_roads) is not int or num_roads < 5 or scores.ndim != 2
            or scores.shape[1] != num_roads or scores.dtype.kind != 'f' or not np.isfinite(scores).all()):
        raise ValueError('Finite logits over the entire fixed road vocabulary required')
    # Declared vocabulary is exactly original row-position IDs: stable ties use lower ID.
    return np.argsort(-scores,axis=1,kind='stable')[:,:5]


@dataclass
class DestinationTargets:
    split: str
    traj_ids: np.ndarray
    road_ids: np.ndarray
    lonlat: np.ndarray

    def validate(self, num_roads):
        if self.split not in ['train','validation','test']: raise ValueError('Unknown split')
        ids=integer_vector(self.traj_ids,'Target trip IDs');roads=integer_vector(self.road_ids,'Target roads')
        coords=coordinates(self.lonlat,'Target destination')
        if (len(ids)!=len(roads) or len(coords)!=len(ids) or len(np.unique(ids))!=len(ids)
                or np.any(ids[1:]<=ids[:-1]) or np.any(roads>=num_roads)):
            raise ValueError('Unique sorted target IDs and aligned fixed-vocabulary labels required')
        return DestinationTargets(self.split,ids,roads,coords)


class DestinationMetrics:
    """Streaming exact full-population join; failed matching stays in denominator."""
    def __init__(self, targets, representatives):
        self.representatives=coordinates(representatives,'Static road representatives')
        if len(self.representatives)<5: raise ValueError('Acc@5 needs at least five road classes')
        self.targets=targets.validate(len(self.representatives))
        n=len(self.targets.traj_ids)
        self.seen=np.zeros(n,dtype=bool)
        self.hit1=np.zeros(n,dtype=bool);self.hit5=np.zeros(n,dtype=bool)
        self.distance=np.zeros(n);self.matched=np.zeros(n,dtype=bool)

    def update(self, ids, ranked_roads, *, matched_input):
        ids=integer_vector(ids,'Prediction trip IDs');top=np.asarray(ranked_roads);matched=np.asarray(matched_input)
        if (top.shape!=(len(ids),5) or top.dtype.kind not in 'iu' or np.any(top<0)
                or np.any(top>=len(self.representatives)) or np.any(np.diff(np.sort(top,axis=1),axis=1)==0)
                or matched.shape!=(len(ids),) or matched.dtype!=np.bool_ or len(np.unique(ids))!=len(ids)):
            raise ValueError('Need unique top5 original roads and explicit per-trip match status')
        positions=np.searchsorted(self.targets.traj_ids,ids)
        if (np.any(positions>=len(self.seen)) or not np.array_equal(self.targets.traj_ids[positions],ids)
                or self.seen[positions].any()):
            raise ValueError('Repeated/out-of-split predictions; no silent intersection')
        self.seen[positions]=True;self.matched[positions]=matched
        self.hit1[positions]=top[:,0]==self.targets.road_ids[positions]
        self.hit5[positions]=np.any(top==self.targets.road_ids[positions,None],axis=1)
        self.distance[positions]=haversine_metres(self.representatives[top[:,0]],self.targets.lonlat[positions])

    def finalize(self):
        if not self.seen.all(): raise ValueError('Incomplete destination predictions; all frozen trips required')
        def group(mask):
            return dict(samples=int(mask.sum()),acc_at_1=float(self.hit1[mask].mean()),
                acc_at_5=float(self.hit5[mask].mean()),mean_distance_error_m=float(self.distance[mask].mean())) if mask.any() else None
        floor=haversine_metres(self.representatives[self.targets.road_ids],self.targets.lonlat)
        return dict(split=self.targets.split,all_trips=group(self.seen),
            matched_prefix_diagnostic=group(self.matched),failed_prefix_diagnostic=group(~self.matched),
            reference_true_road_midpoint_error_m=float(floor.mean()),
            primary_denominator='Every frozen trip, including failed prefix matching',
            distance_definition='Top1 predicted static road half-arclength midpoint to raw last GPS, haversine metres; no target-aware snap',
            target_limitation='Original opath endpoint label is dataset map-matching output, not independently checked ground truth')
