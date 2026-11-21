"""Align E3-c content-token positions to START and prepare isolated TRAIN weak labels."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_codec import parse_segments
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import verify_code
from .stage2_task_corpus import original_route
from .stage2_text import shared_special_tokens
from . import stage3_e4_start_pilot10_data as start
from .stage3_e5_pilot10_training import code_paths
from . import stage4_pilot10_type_labels as types

KIND = 'stage3_e4_pilot10_student_inputs'
ARMS = ('baseline', 'distill', 'distill_weak')
TASKS = ('given_route', 'next_road')
LOSS_WEIGHTS = dict(baseline={'distill':0.,'weak':0.}, distill={'distill':.1,'weak':0.},
                    distill_weak={'distill':.1,'weak':.05})


def require(record, expected):
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError('Unexpected E4 source field '+key)


def checked(path, digest, e):
    result = e.record(path)
    if e.hashes[str(path)] != digest:
        raise ValueError('Unexpected E4 source manifest: '+str(path))
    return result


def bind_sources(a, e, fixed):
    t = checked(a.occurrences/'run.json', a.occurrences_sha256, e)
    require(t, dict(fixed, kind=start.KIND, status='completed', phase='completed', policy=POLICY))
    verify_code(t,e,sources=sorted(set(code_paths(start.__file__)) | {str(start.TEACHERS.relative_to(ROOT))}))
    manifest = t['population_manifest']
    g = checked(a.given_proof, a.given_proof_sha256, e)
    require(g, dict(fixed, kind='stage2_pilot10_task_terminal_verification', status='passed',
                    task='given_route', variant='E3-c', corpus=str(a.given), population_policy=POLICY))
    given = checked(a.given/'run.json', g['source_run_sha256'], e)
    require(given, dict(fixed, kind='stage2_pilot10_task_corpus', status='completed', task='given_route',
                        variant='E3-c', view='full_native', population_manifest=manifest, population_policy=POLICY))
    u = checked(a.understanding_proof, a.understanding_proof_sha256, e)
    require(u, dict(kind='stage4_pilot10_understanding_corpora_verification', status='passed',
                    city=a.city, seed=start.SEED, variant='E3-c', source_run=str(a.understanding)))
    u_source = checked(a.understanding/'run.json', u['source_run_sha256'], e)
    require(u_source, dict(fixed, kind='stage4_pilot10_understanding_corpora', status='completed',
                           variant='E3-c', population_manifest=manifest, population_policy=POLICY))
    return t, given, g, u_source, u


def approved_next_road(a, r, proof, e):
    out = {}
    for split in ('train', 'validation'):
        block = r['splits'][split]['next_road']
        fields = ('requested', 'eligible', 'unsupported', 'shards', 'unsupported_shards')
        out[split] = {key:block[key] for key in fields}
        for key in ('shards', 'unsupported_shards'):
            for ref in block[key]:
                path = owned(Path(ref['path']))
                relative = str(path.relative_to(a.understanding))
                if (not relative.startswith(f'next_road/{split}/') or ref['sha256'] != r['output_sha256'][relative]
                        or ref['sha256'] != proof['source_sha256'][str(path)]):
                    raise ValueError('Only independently verified next-road shards are eligible for E4')
                e.check(path, ref['sha256'])
        if block['eligible']+block['unsupported'] != block['requested']:
            raise ValueError('Wrong next-road support accounting')
    return out


def weak_train(a, e, fixed, manifest, ids):
    weak = checked(a.weak/'run.json', a.weak_sha256, e)
    field = types.SOURCE_FIELD[a.city]
    require(weak, dict(fixed, kind='stage4_pilot10_travel_type_labels', status='completed',
                       population_manifest=manifest, population_policy=POLICY, original_type_column=field))
    verify_code(weak,e,sources=code_paths(types.__file__))
    path = a.weak/'train_labels.npz'
    e.check(path,weak['output_sha256'][path.name])
    with np.load(path,allow_pickle=False) as payload:
        if not np.array_equal(payload['traj_ids'], ids):
            raise ValueError('Weak labels differ from canonical TRAIN positions')
        labels,classes = (payload[k] for k in ('labels','class_ids'))
    if (labels.shape != ids.shape or labels.dtype.kind not in 'iu' or
            not np.array_equal(classes,np.asarray(weak['class_ids'])) or np.any(np.diff(classes)<=0)
            or len(classes)!=types.CLASS_COUNTS[a.city] or not np.isin(labels,classes).all()):
        raise ValueError('Wrong frozen weak label ontology')
    encoded = np.searchsorted(classes,labels).astype(np.int16)
    counts = np.bincount(encoded,minlength=len(classes))
    if counts.tolist()!=weak['splits']['train']['original_type_counts']:
        raise ValueError('Weak label TRAIN count changed')
    return encoded, classes, counts, field


def align_row(row, roads, symbols):
    p,n = row['prefix_tokens'],row['target_tokens']
    seq = np.asarray(row['input_ids'],dtype=np.int64)
    if p<=0 or n<=0 or len(seq)!=p+n or row['match_status']!='full_native':
        raise ValueError('Expected complete full-native E3-c row')
    public = original_route(row['prompt'],len(symbols))
    if not np.array_equal(public,roads):
        raise ValueError('START road occurrences differ from the supplied E3-c route')
    parse_segments(row['answer'],variant='E3-c',num_roads=len(symbols),given_route=public)
    is_road = (seq>=symbols[0])&(seq<=symbols[-1])
    positions = np.flatnonzero(is_road[:p])
    expected = symbols[roads]
    if (not np.array_equal(seq[positions],expected) or
            not np.array_equal(seq[p:][is_road[p:]],expected) or seq[-1]!=151645):
        raise ValueError('Contents do not align to atomic road positions and original EOS')
    return positions.astype(np.int32),p,n


def given_alignment(a, e, given, proof, base, out):
    vocab_path = a.given/'shared_vocabulary.json'
    vocab = checked(vocab_path,given['output_sha256'][vocab_path.name],e)
    e.check(vocab_path,proof['verified_artifact_sha256'][str(vocab_path)])
    n_roads = given['num_roads']
    tokens = shared_special_tokens(n_roads)
    if vocab['added_tokens']!=tokens:
        raise ValueError('Different length or sequence in E3 vocabulary')
    start_id = tokens.index('<road_0>')
    symbols = np.asarray(vocab['added_ids'][start_id:start_id+n_roads],dtype=np.int64)
    if len(symbols)!=n_roads or not np.all(np.diff(symbols)==1):
        raise ValueError('Expected the atomic contiguous E3 road inventory')
    ids, offsets, roads = (base[k] for k in ('traj_ids','offsets','road_ids'))
    pos = np.empty(len(roads),dtype=np.int32)
    lengths = np.empty((len(ids),2),dtype=np.int32)
    cursor = 0
    digest = hashlib.sha256()
    for ref in given['splits']['train']['shards']:
        path = owned(Path(ref['path']))
        relative = str(path.relative_to(a.given))
        if given['output_sha256'][relative]!=ref['sha256'] or proof['verified_artifact_sha256'][str(path)]!=ref['sha256']:
            raise ValueError('Given-route TRAIN outside its receipt')
        e.check(path,ref['sha256'])
        rows = pq.read_table(path).to_pylist()
        if len(rows)!=ref['rows']:
            raise ValueError('Given-route TRAIN shard size differs')
        for row in rows:
            if row['traj_id']!=int(ids[cursor]):
                raise ValueError('Teacher and generation TRAIN order differ')
            lo,hi = offsets[cursor:cursor+2]
            slots,p,n = align_row(row,roads[lo:hi],symbols)
            pos[lo:hi] = slots
            lengths[cursor] = [p,n]
            digest.update(np.asarray([row['traj_id'],p,n],dtype='<i8').tobytes())
            digest.update(np.asarray(slots,dtype='<i4').tobytes())
            cursor += 1
    if cursor!=len(ids) or cursor!=given['counts']['train']:
        raise ValueError('Incomplete generation TRAIN coverage')
    with out.open('xb') as handle:
        np.savez(handle,traj_ids=ids,offsets=offsets,road_ids=roads,prefix_road_positions=pos,
                 prefix_lengths=lengths[:,0],target_lengths=lengths[:,1])
    return dict(rows=cursor,road_occurrences=len(pos),prefix_tokens=int(lengths[:,0].sum()),
                target_tokens=int(lengths[:,1].sum()),prefix_road_layout_sha256=digest.hexdigest())


def execute(a, e, r):
    fixed = dict(city=a.city, seed=start.SEED, data_fraction=.1, test_dispatch_allowed=False)
    t,g,pg,u,pu = bind_sources(a,e,fixed)
    src = a.occurrences/'train_occurrences.npz'
    e.check(src,t['output_sha256'][src.name])
    with np.load(src,allow_pickle=False) as z:
        base = {k:z[k] for k in ('traj_ids','offsets','road_ids')}
    next_road = approved_next_road(a,u,pu,e)
    gen = given_alignment(a,e,g,pg,base,a.output/'alignment.npz')
    labels,classes,counts,field = weak_train(a,e,fixed,t['population_manifest'],base['traj_ids'])
    with (a.output/'weak_train.npz').open('xb') as handle:
        np.savez(handle,traj_ids=base['traj_ids'],label_indices=labels,class_ids=classes)
    if any(path.endswith('/validation_labels.npz') for path in e.hashes):
        raise ValueError('Held-out weak travel-type labels are not an E4 input')
    e.recheck()
    r.update(population_manifest=t['population_manifest'],num_roads=g['num_roads'],
             given_route_train=gen,given_route_val_rows=g['counts']['validation'],next_road=next_road,
             teacher_inputs_sha256=a.occurrences_sha256,
             weak=dict(field=field,class_ids=classes.tolist(),train_counts=counts.tolist(),split='train',
                       training_arm='distill_weak',excluded_evaluation_tasks=['travel_type'],
                       permitted_evaluation_tasks=list(TASKS),labels_are_prompt_input=False),
             source_sha256=e.hashes.copy(),output_sha256={
                 p.name:sha256(p) for p in a.output.glob('*.npz')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city',choices=start.TZ,required=True)
    fields = ('occurrences','given','given-proof','understanding','understanding-proof','weak','output')
    for field in fields:
        p.add_argument('--'+field,type=Path,required=True)
        if field not in ('given','understanding','output'):
            p.add_argument('--'+field+'-sha256',required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        p.error('E4 alignment is CPU only')
    for field in fields:
        name = field.replace('-','_')
        setattr(a,name,owned(getattr(a,name)))
    git = revision()
    code = {p:sha256(ROOT/p) for p in code_paths(__file__)}
    a.output.mkdir(parents=True,exist_ok=False)
    began = time.monotonic()
    r = dict(kind=KIND,status='running',city=a.city,git_revision=git,seed=start.SEED,policy=POLICY,
             data_fraction=.1,device='cpu',gpu_hours=0,variant='E3-c',test_dispatch_allowed=False,
             common_answer_tasks=list(TASKS),arms=list(ARMS),loss_weights=LOSS_WEIGHTS,
             source_code_sha256=code,started_utc=datetime.now(timezone.utc).isoformat(),
             training_role='START slots from given-route TRAIN; next-road independently certified; weak classes only on TRAIN',
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output/'run.json',r)
    try:
        execute(a,Evidence(),r)
        if any(sha256(ROOT/name)!=h for name,h in code.items()):
            raise ValueError('Student alignment implementation changed')
        r['status']='completed'
    except BaseException:
        r.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-began)
        dump_json(a.output/'run.json',r)


if __name__=='__main__':
    main()
