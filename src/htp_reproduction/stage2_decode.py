"""Interleaved emitted tokens -> original HTP heads -> official GPS inverse.

No reference trip data are passed. Generated times are explicit and independent
of the official eight spatial metrics; zero-time intervals remain observable.
"""
import numpy as np
import shapely
import torch

from .decode import reconstruct_official
from .stage2_codec import generated_support, parse_segments


@torch.no_grad()
def decode_interleaved(records, model, roads, mbr, normalization, *, variant,
                       cadence_seconds, max_points):
    if model.training or not records:
        raise ValueError('Generation requires an eval model and nonempty records')
    if model.backbone.road_emb.num_embeddings != len(roads) + 1:
        raise ValueError('Static network vocabulary differs from decoder')
    ids, support, segments = [], [], []
    for row in records:
        if (set(row) - {'traj_id', 'text', 'start_time_s', 'given_route'}
                or not {'traj_id','text','start_time_s'} <= set(row)
                or type(row['traj_id']) is not int or row['traj_id'] < 0):
            raise ValueError('Records accept only ID, generated text, public start and optional given route')
        ids.append(row['traj_id'])
        parsed = parse_segments(row['text'], variant=variant, num_roads=len(roads),
                                given_route=row.get('given_route'))
        segments.append(parsed)
        support.append(generated_support(parsed, variant=variant, num_roads=len(roads),
            cadence_seconds=cadence_seconds, start_time_s=row['start_time_s'], max_points=max_points))
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate generated trip IDs')
    for name in ['mean_percent_dist','std_percent_dist','mean_dx','std_dx','mean_dy','std_dy']:
        if (name not in normalization or not np.isfinite(normalization[name])
                or (name.startswith('std_') and normalization[name] <= 0)):
            raise ValueError('Invalid original TRAIN normalization')
    lower = np.array([mbr['min_lon'],mbr['min_lat']], dtype=np.float32)
    scale = np.array([mbr['max_lon']-mbr['min_lon'],mbr['max_lat']-mbr['min_lat']], dtype=np.float32)
    if not np.isfinite(lower).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid original MBR')
    device = next(model.parameters()).device
    road_seq, geos, geo_sizes, owners = [], [], [], []
    for owner, item in enumerate(support):
        road_seq.append(torch.from_numpy(item['roads'] + 1))
        owners.extend([owner] * len(item['codes']))
        for road in item['roads']:
            coords = np.array(shapely.from_wkt(roads.iloc[int(road)]['geometry']).coords, dtype=np.float32)
            if len(coords) < 2 or not np.isfinite(coords).all():
                raise ValueError('Invalid static road geometry')
            geos.append(torch.from_numpy((coords - lower) / scale)); geo_sizes.append(len(coords))
    road_seq = torch.nn.utils.rnn.pad_sequence(road_seq, batch_first=True).to(device)
    road_gps = torch.nn.utils.rnn.pad_sequence(geos, batch_first=True).to(device)
    road_gps_len = torch.tensor(geo_sizes, dtype=torch.long, device=device)
    lengths = torch.tensor(np.concatenate([x['point_lengths'] for x in support]), device=device)
    owner_tensor = torch.tensor(owners, dtype=torch.long, device=device)
    codes = torch.tensor(np.concatenate([x['codes'] for x in support]), device=device)
    quant = model.backbone.rq_quant.encode(codes.T)
    percent, dxy, mask = model.decode_blocks(quant, lengths, owner_tensor, road_seq, road_gps, road_gps_len)
    if not torch.isfinite(percent[mask]).all() or not torch.isfinite(dxy[mask]).all():
        raise FloatingPointError('Nonfinite token-conditioned decoder output')
    predictions, point_segment_roads = [], []
    offset = 0
    for row, item, parsed in zip(records, support, segments, strict=True):
        count = len(item['codes'])
        predicted_p = torch.cat([percent[offset+i, :int(n)] for i,n in enumerate(item['point_lengths'])])
        predicted_xy = torch.cat([dxy[offset+i, :int(n)] for i,n in enumerate(item['point_lengths'])])
        predictions.append(dict(traj_id=row['traj_id'], pred_percent=predicted_p.cpu().numpy(),
            pred_dxy=predicted_xy.cpu().numpy(), gen_road_seq=item['roads'], real_road_seq=[]))
        point_segment_roads.append([parsed[int(j)].roads for j,n in
            zip(item['segment_indices'], item['point_lengths'], strict=True) for _ in range(int(n))])
        offset += count
    result = reconstruct_official(predictions, normalization, roads)
    for row, item, expected_roads in zip(result, support, point_segment_roads, strict=True):
        if len(row['gps_traj']) != item['generated_point_count'] or not np.isfinite(row['gps_traj']).all():
            raise ValueError('Invalid generated GPS coverage')
        row['timestamps_s'] = item['timestamps_s']
        row['duplicate_time_intervals'] = item['duplicate_time_intervals']
        row['segment_road_agreement'] = float(np.mean([int(r) in expected for r,expected
            in zip(row['road_traj'], expected_roads, strict=True)]))
        row['reference_inputs'] = 'none; only emitted codes/lengths, public start/cadence and static network'
    if [x['traj_id'] for x in result] != ids:
        raise ValueError('Decoder changed generated identity/order')
    return result
