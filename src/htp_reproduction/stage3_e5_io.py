"""E5 frozen native encoding and token-only generated GPS; no reference repair.

This is an I/O component, not a provenance verifier or a trained-model claim.
Production callers must authenticate their own complete E5 tokenizer/SFT first.
Pinned Stage2 modules and the live E5 TRAIN audit remain unchanged.
"""
import math

import numpy as np
import shapely
import torch

from .stage2_codec import SIZES
from .stage2_generation_decode import EmittedDecoder, InvalidGeneration, MAX_POINTS, inverse_gps
from .stage2_rqvae import Stage2BlockRQVAE
from .stage2_segments import point_block_ids, duration_representative
from .stage3_e5 import E5Rule, rule_road_blocks, e5_segments, serialize_e5, parse_e5, validate_e5_segments


def frozen_model(model, num_roads, *, cpu_only=False):
    if not isinstance(model, Stage2BlockRQVAE):
        raise ValueError('E5 requires the original block RQVAE adapter')
    params = list(model.parameters())
    if (not params or any(m.training for m in model.modules())
            or any(p.requires_grad or p.dtype != torch.float32 for p in params)):
        raise ValueError('Frozen eval FP32 model required')
    device = params[0].device
    if (device.type not in {'cpu','cuda'} or any(p.device != device for p in params)
            or (cpu_only and device.type != 'cpu')
            or model.backbone.road_emb.num_embeddings != num_roads + 1):
        raise ValueError('Consistent device and static road vocabulary required')
    books = list(model.backbone.rq_quant.codebooks)
    if len(books) != 4 or any(tuple(b.codebook.weight.shape) != (n,64)
            for b,n in zip(books,SIZES,strict=True)):
        raise ValueError('Unchanged four RQ codebooks required')
    return device, books


@torch.no_grad()
def encode_e5_native_batch(model, rows, *, rule, mbr, num_roads, view):
    if view != 'full_native':
        raise ValueError('Native cache cannot serve cropped/resampled views; independently rematch first')
    if not rows or not isinstance(rule, E5Rule):
        raise ValueError('Nonempty rows and explicit frozen rule required')
    device, books = frozen_model(model, num_roads)
    records = [r['record'] for r in rows]
    ids = [r['traj_id'] for r in records]
    if (any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) or i < 0 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Unique nonnegative integer trip IDs required')
    lower = np.array([mbr['min_lon'],mbr['min_lat']],dtype=np.float32)
    span = np.array([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']],dtype=np.float32)
    if not np.isfinite(lower).all() or not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError('Finite original fixed MBR required')
    lengths = torch.tensor([len(r['gps_seq']) for r in records],dtype=torch.long)
    if torch.any(lengths < 1):
        raise ValueError('Nonempty original point support required')
    x = torch.zeros(len(rows),int(lengths.max()),2)
    block_ids = torch.full(x.shape[:2],-1,dtype=torch.long)
    layouts = []
    for i,(row,record,n) in enumerate(zip(rows,records,lengths.tolist(),strict=True)):
        route = np.asarray(record['path'])
        if (route.ndim != 1 or route.dtype.kind not in 'iu' or not 1 <= len(route) <= 512
                or np.any(route < 0) or np.any(route >= num_roads)):
            raise ValueError('Invalid observed route')
        blocks = rule_road_blocks(route,row['occurrence'],record['time_seq'],record['gps_seq'],rule=rule)['blocks']
        layouts.append(blocks)
        x[i,:n] = torch.from_numpy((np.asarray(record['gps_seq'],dtype=np.float32)-lower)/span)
        block_ids[i,:n] = torch.from_numpy(point_block_ids(blocks,n))
    hits = [b.codebook_hit.detach().clone() for b in books]
    try:
        with torch.autocast(device_type=device.type,enabled=False):
            out = model.encode(x.to(device),lengths.to(device),block_ids.to(device))
            if not torch.isfinite(out['quant']).all():
                raise ValueError('Nonfinite E5 quantized vector')
            codes = out['codes'].detach().cpu().numpy()
            owners = out['layout'].owners.detach().cpu().numpy()
        if len(codes) != sum(b.count > 0 for layout in layouts for b in layout):
            raise ValueError('Code count differs from E5 layout')
        result = []
        for i,(record,blocks) in enumerate(zip(records,layouts,strict=True)):
            selected = codes[owners == i]
            segments = e5_segments(blocks,selected,num_roads=num_roads)
            result.append(dict(traj_id=int(ids[i]),view='full_native',status='encoded',
                route=np.asarray(record['path']).tolist(),selected_points=int(lengths[i]),
                codes=selected.tolist(),block_counts=[b.count for b in blocks if b.count],
                block_duration_s=[b.duration_s for b in blocks if b.count],
                input_text=serialize_e5(segments,num_roads=num_roads)))
        return result
    finally:
        for book,saved in zip(books,hits,strict=True):
            book.codebook_hit.copy_(saved)


def generated_e5_support(segments, *, num_roads, cadence_seconds, start_time_s, max_points):
    """Same duration representatives/anchor semantics as E3-c, multiple units.

    No native point count, true timestamp, true endpoint, or reference GPS input.
    Caps fail rather than truncate. Empty occurrences have no point/time support.
    """
    validate_e5_segments(segments,num_roads)
    if (isinstance(cadence_seconds,(bool,np.bool_)) or not np.isscalar(cadence_seconds)
            or not np.isfinite(cadence_seconds) or cadence_seconds <= 0
            or isinstance(start_time_s,(bool,np.bool_)) or not np.isscalar(start_time_s)
            or not np.isfinite(start_time_s) or type(max_points) is not int or max_points < 1):
        raise ValueError('Finite public cadence/start and explicit positive integer cap required')
    cursor, total = float(start_time_s), 0
    counts, times, codes, occurrences = [], [], [], []
    for j,segment in enumerate(segments):
        for unit in segment.units:
            duration = duration_representative(unit.length)
            intervals = math.floor(duration / cadence_seconds + .5)
            if total == 0:
                n = max(2 if duration > 0 else 1,intervals+1)
            else:
                n = max(1,intervals)
            if total + n > max_points:
                raise ValueError('Generated point count exceeds cap; no truncation')
            if total == 0:
                anchors = cursor + np.linspace(0,duration,n)
            else:
                anchors = cursor + duration * np.arange(1,n+1)/n
            total += n; cursor += duration
            counts.append(n); times.append(anchors); codes.append(unit.code); occurrences.append(j)
    timestamps = np.concatenate(times).astype(np.float64)
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
        raise ValueError('Invalid generated time support')
    return dict(roads=np.array([s.roads[0] for s in segments],dtype=np.int64),
        codes=np.asarray(codes,dtype=np.int64),point_lengths=np.asarray(counts,dtype=np.int64),
        segment_indices=np.asarray(occurrences,dtype=np.int64),timestamps_s=timestamps,
        duplicate_time_intervals=int(np.count_nonzero(np.diff(timestamps)==0)),
        generated_point_count=total,reference_inputs='none')


def emitted_e5_support(row, *, num_roads, cadence_seconds):
    allowed = {'traj_id','answer_text','given_route','stopped_on_eos','hit_generation_cap'}
    if set(row) != allowed or type(row['traj_id']) is not int or row['traj_id'] < 0:
        raise ValueError('Only emitted text/termination, public route and trip ID allowed')
    if (type(row['stopped_on_eos']) is not bool or type(row['hit_generation_cap']) is not bool
            or row['stopped_on_eos'] == row['hit_generation_cap']):
        raise ValueError('Inconsistent recorded termination flags')
    route = row['given_route']
    if (not isinstance(route,list) or not 1 <= len(route) <= 512
            or any(type(r) is not int or not 0 <= r < num_roads for r in route)
            or not isinstance(row['answer_text'],str)):
        raise ValueError('Valid public route and recorded answer text required')
    if not row['stopped_on_eos']:
        raise InvalidGeneration('generation_cap_without_eos')
    try:
        segments = parse_e5(row['answer_text'],num_roads=num_roads,given_route=route)
        return generated_e5_support(segments,num_roads=num_roads,cadence_seconds=cadence_seconds,
                                    start_time_s=0.,max_points=MAX_POINTS)
    except ValueError as error:
        raise InvalidGeneration('invalid_e5_answer: '+str(error)) from error


class E5EmittedDecoder(EmittedDecoder):
    """Single-trip frozen FP32 CPU decode using only actual emitted support."""
    def __init__(self, model, roads, mbr, normalization, *, city):
        frozen_model(model,len(roads),cpu_only=True)
        # Reuse static geometry validation and original TRAIN normalization guards.
        super().__init__(model,roads,mbr,normalization,variant='E3-c',city=city)
        # E3-b/c decode_interleaved uses FP32 coords/MBR before normalization.
        # Match that exact order, rather than the legacy E3-a double-first bank.
        lower=np.array([mbr['min_lon'],mbr['min_lat']],dtype=np.float32)
        span=np.array([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']],dtype=np.float32)
        self.geometry=[torch.from_numpy((np.array(shapely.from_wkt(w).coords,dtype=np.float32)-lower)/span)
                       for w in roads.geometry]

    @torch.no_grad()
    def decode(self,row):
        frozen_model(self.model,len(self.roads),cpu_only=True)
        support=emitted_e5_support(row,num_roads=len(self.roads),cadence_seconds=self.cadence)
        route=torch.tensor([row['given_route']],dtype=torch.long)
        geos=[self.geometry[r] for r in row['given_route']]
        lengths=torch.from_numpy(support['point_lengths'])
        owners=torch.zeros(len(lengths),dtype=torch.long)
        with torch.autocast(device_type='cpu',enabled=False):
            quant=self.model.backbone.rq_quant.encode(torch.from_numpy(support['codes']).T)
            p,xy,mask=self.model.decode_blocks(quant,lengths,owners,route+1,
                torch.nn.utils.rnn.pad_sequence(geos,batch_first=True),torch.tensor([len(g) for g in geos]))
        if not torch.isfinite(p[mask]).all() or not torch.isfinite(xy[mask]).all():
            raise InvalidGeneration('nonfinite_token_conditioned_decoder')
        pred_p=torch.cat([p[i,:int(n)] for i,n in enumerate(lengths)])
        pred_xy=torch.cat([xy[i,:int(n)] for i,n in enumerate(lengths)])
        result=inverse_gps([dict(traj_id=row['traj_id'],pred_percent=pred_p.numpy(),
            pred_dxy=pred_xy.numpy(),gen_road_seq=route[0].numpy(),real_road_seq=[])],
            self.normalization,self.roads)[0]
        gps=np.asarray(result['gps_traj']);road=np.asarray(result['road_traj'])
        if gps.shape!=(support['generated_point_count'],2) or road.shape!=(len(gps),):
            raise ValueError('Decoder output differs from generated point support')
        if not np.isfinite(gps).all() or np.any(np.abs(gps[:,0])>180) or np.any(np.abs(gps[:,1])>90):
            raise InvalidGeneration('invalid_decoded_geographic_coordinate')
        expected=np.repeat(support['roads'][support['segment_indices']],support['point_lengths'])
        result.update(timestamps_s=support['timestamps_s'],
            duplicate_time_intervals=support['duplicate_time_intervals'],
            segment_road_agreement=float(np.mean(road==expected)),
            reference_inputs='none; emitted tuples/duration, public route/cadence and static network only')
        return result
