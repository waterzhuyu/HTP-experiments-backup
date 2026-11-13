"""Strict emitted-answer decoding, one trip at a time, with no reference inputs."""
import ast
from functools import lru_cache
import re

import numpy as np
import shapely
from shapely.geometry import LineString
import torch

from .common import UPSTREAM
from .stage2_codec import generated_support, parse_segments
from .stage2_decode import decode_interleaved


MAX_POINTS = 65536  # Operational safety bound, fixed independently of VAL/TEST.
LEGACY_UNIT = r'<\|p_begin\|><a_([0-9]+)><b_([0-9]+)><c_([0-9]+)><d_([0-9]+)><\|p_end\|>'
LEGACY_ANSWER = re.compile(r'<t_([0-7])>,\s*<\|t_begin\|>(' + LEGACY_UNIT
    + r'(?:,\s*' + LEGACY_UNIT + r')*)<\|t_end\|>')


class InvalidGeneration(ValueError):
    """Scientific output failure; resource/software failures must still propagate."""


def emitted_support(row, *, variant, num_roads, cadence_seconds):
    allowed = {'traj_id', 'answer_text', 'given_route', 'stopped_on_eos', 'hit_generation_cap'}
    if set(row) != allowed or type(row['traj_id']) is not int or row['traj_id'] < 0:
        raise ValueError('Decoder accepts only ID, emitted answer/stop flags and public given route')
    if (type(row['stopped_on_eos']) is not bool or type(row['hit_generation_cap']) is not bool
            or row['stopped_on_eos'] == row['hit_generation_cap']):
        raise ValueError('Inconsistent recorded generation termination')
    route = row['given_route']
    if (not isinstance(route, list) or not 1 <= len(route) <= 512
            or any(type(x) is not int or not 0 <= x < num_roads for x in route)):
        raise ValueError('Invalid public given-route condition')
    if not row['stopped_on_eos']:
        raise InvalidGeneration('generation_cap_without_eos')
    if not isinstance(row['answer_text'], str):
        raise ValueError('Recorded answer must be text')
    if variant == 'E3-a':
        match = LEGACY_ANSWER.fullmatch(row['answer_text'])
        if match is None:
            raise InvalidGeneration('invalid_legacy_answer_grammar')
        codes = np.asarray([[int(v) for v in m] for m in re.findall(LEGACY_UNIT, match[2])], dtype=np.int64)
        if np.any(codes >= np.array([32, 64, 128, 256])):
            raise InvalidGeneration('rq_code_out_of_range')
        bits = [(int(match[1]) >> j) & 1 for j in (2, 1, 0)]
        n = len(codes)
        for bit in reversed(bits):
            n = 2 * n - bit
        if not 1 <= n <= MAX_POINTS:
            raise InvalidGeneration('decoded_point_count_out_of_range')
        return dict(codes=codes, bits=bits, generated_point_count=n,
            timestamps_s=np.arange(n, dtype=float) * cadence_seconds, duplicate_time_intervals=0)
    if variant not in {'E3-b', 'E3-c'}:
        raise ValueError('Unknown E3 variant')
    try:
        segments = parse_segments(row['answer_text'], variant=variant, num_roads=num_roads, given_route=route)
        return generated_support(segments, variant=variant, num_roads=num_roads,
            cadence_seconds=cadence_seconds, start_time_s=0., max_points=MAX_POINTS)
    except ValueError as error:
        raise InvalidGeneration('invalid_interleaved_answer: ' + str(error)) from error


@lru_cache(maxsize=1)
def _inverse_code():
    """Same inspected vendor AST as decode.reconstruct_official; cache only code."""
    path = UPSTREAM / 'stage3_traj_generation.py'
    tree = ast.parse(path.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    start = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'generated_gps_traj' for t in n.targets))
    stop = next(i for i, n in enumerate(main.body[start + 1:], start + 1) if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == 'pdump')
    body = main.body[start:stop]
    if len(body) != 2 or not isinstance(body[1], ast.For):
        raise ValueError('Vendor reconstruction block changed')
    return compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec')


def inverse_gps(predictions, normalization, roads):
    scope = dict(save_data=predictions, z_score=normalization, rn_data=roads, np=np,
        shapely=shapely, LineString=LineString, tqdm=lambda values, **kwargs: values)
    exec(_inverse_code(), scope)
    return scope['generated_gps_traj']


class EmittedDecoder:
    """Frozen FP32 CPU decoder. A fixed batch of one avoids cross-trip padding."""
    def __init__(self, model, roads, mbr, normalization, *, variant, city):
        if variant not in {'E3-a', 'E3-b', 'E3-c'} or city not in {'chengdu', 'porto'}:
            raise ValueError('Known variant/city required')
        if model.training or any(p.requires_grad or p.device.type != 'cpu' for p in model.parameters()):
            raise ValueError('Frozen eval CPU model required')
        base = model if variant == 'E3-a' else model.backbone
        if base.road_emb.num_embeddings != len(roads) + 1:
            raise ValueError('Static road vocabulary differs')
        self.model, self.roads, self.mbr, self.normalization = model, roads, mbr, normalization
        self.variant, self.cadence = variant, 10. if city == 'chengdu' else 15.
        # Only static geometry, never per-trip GPS; original double-normalize then FP32.
        lower = np.array([mbr['min_lon'], mbr['min_lat']])
        span = np.array([mbr['max_lon'] - mbr['min_lon'], mbr['max_lat'] - mbr['min_lat']])
        if not np.isfinite(lower).all() or not np.isfinite(span).all() or np.any(span <= 0):
            raise ValueError('Invalid static MBR')
        for name in ['mean_percent_dist', 'std_percent_dist', 'mean_dx', 'std_dx', 'mean_dy', 'std_dy']:
            if not np.isfinite(normalization[name]) or (name.startswith('std_') and normalization[name] <= 0):
                raise ValueError('Invalid original TRAIN normalization')
        self.geometry = []
        for text in roads.geometry:
            geo = shapely.from_wkt(text)
            points = np.asarray(geo.coords)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                    or not np.isfinite(points).all() or not geo.length > 0):
                raise ValueError('Invalid static road geometry')
            self.geometry.append(torch.tensor((points - lower) / span, dtype=torch.float32))

    @torch.no_grad()
    def decode(self, row):
        support = emitted_support(row, variant=self.variant, num_roads=len(self.roads), cadence_seconds=self.cadence)
        if self.variant == 'E3-a':
            geo = [self.geometry[r] for r in row['given_route']]
            route = torch.tensor([row['given_route']], dtype=torch.long)
            percent, dxy, lengths = self.model.decode(torch.from_numpy(support['codes']),
                torch.tensor([len(support['codes'])]), torch.tensor([support['bits']]), route + 1,
                torch.nn.utils.rnn.pad_sequence(geo, batch_first=True), torch.tensor([len(g) for g in geo]))
            n = int(lengths[0])
            if n != support['generated_point_count']:
                raise ValueError('Decoder length differs from emitted tokens')
            if not torch.isfinite(percent[0, :n]).all() or not torch.isfinite(dxy[0, :n]).all():
                raise InvalidGeneration('nonfinite_token_conditioned_decoder')
            result = inverse_gps([dict(traj_id=row['traj_id'], pred_percent=percent[0, :n].numpy(),
                pred_dxy=dxy[0, :n].numpy(), gen_road_seq=route[0].numpy(), real_road_seq=[])],
                self.normalization, self.roads)[0]
            result.update(timestamps_s=support['timestamps_s'], duplicate_time_intervals=0,
                segment_road_agreement=None)
        else:
            # The existing b/c decoder preserves its trained block masks and heads.
            try:
                result = decode_interleaved([dict(traj_id=row['traj_id'], text=row['answer_text'],
                    given_route=row['given_route'], start_time_s=0.)], self.model, self.roads,
                    self.mbr, self.normalization, variant=self.variant, cadence_seconds=self.cadence,
                    max_points=MAX_POINTS)[0]
            except FloatingPointError as error:
                raise InvalidGeneration('nonfinite_token_conditioned_decoder') from error
        gps = np.asarray(result['gps_traj'])
        if (gps.shape != (support['generated_point_count'], 2)
                or np.asarray(result['timestamps_s']).shape != (len(gps),)
                or np.asarray(result['road_traj']).shape != (len(gps),)):
            raise ValueError('Decoder output shape differs from emitted support')
        if not np.isfinite(gps).all() or np.any(np.abs(gps[:, 0]) > 180) or np.any(np.abs(gps[:, 1]) > 90):
            raise InvalidGeneration('invalid_decoded_geographic_coordinate')
        return result
