"""Immutable label, native/prefix encoding and destination sources for H4 understanding."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT
from .stage234_pilot10 import POLICY, SPLITS
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_od_corpus import VARIANTS, artifact_for

U_TASKS = ('destination','next_road','travel_type','congestion','abnormal_stop')
NATIVE_TASKS = ('travel_type','congestion','abnormal_stop')


def load_type_labels(folder, digest, manifest, city, ev):
    folder, manifest = owned(folder), owned(manifest)
    ev.check(folder/'run.json',digest)
    r=json.loads((folder/'run.json').read_text())
    fields=dict(kind='stage4_pilot10_travel_type_labels',status='completed',city=city,seed=42,
                population_policy=POLICY,population_manifest=str(manifest),data_fraction=.1,test_dispatch_allowed=False)
    if any(r.get(k)!=v for k,v in fields.items()) or set(r.get('splits',{}))!=set(SPLITS):
        raise ValueError('Own completed exact type label population required')
    source=ROOT/'src/htp_reproduction/stage4_pilot10_type_labels.py'
    verify_code(r,ev,paths=code_paths(source))
    hashes=r['source_sha256']
    ev.check(manifest/'run.json',hashes[str(manifest/'run.json')])
    out={}
    classes=np.asarray(r['class_ids'])
    for split in SPLITS:
        ids_file=manifest/(split+'_traj_ids.npy')
        ev.check(ids_file,hashes[str(ids_file.resolve())])
        ids=np.load(ids_file,allow_pickle=False)
        label_file=folder/(split+'_labels.npz')
        ev.check(label_file,r['output_sha256'][label_file.name])
        with np.load(label_file,allow_pickle=False) as data:
            target=data['labels']
            if (set(data.files)!={'traj_ids','labels','class_ids'}
                    or not np.array_equal(ids,data['traj_ids']) or not np.array_equal(classes,data['class_ids'])
                    or target.shape!=ids.shape or target.dtype.kind not in 'iu'
                    or not np.isin(target,classes).all()):
                raise ValueError('Exact original canonical type labels required')
        stat=r['splits'][split]
        counts=[int((target==x).sum()) for x in classes]
        if stat['samples']!=len(ids) or counts!=stat['original_type_counts'] or (split=='train' and min(counts)<=0):
            raise ValueError('Original TRAIN ontology or split counts differ')
        out[split]=(ids,target)
    return classes.tolist(),out


def label_receipt(city, stem, kind, ev):
    name=f'stage4_{city}_pilot10_{stem}_seed42_20261122_attempt1'
    folder=artifact_for('diagnostics',name)
    receipt=artifact_for('checks',name+'_verified.json')
    t=ev.record(receipt)
    fields=dict(status='passed',verification_kind=kind,city=city,seed=42,source_run=str(folder))
    if any(t.get(k)!=v for k,v in fields.items()):
        raise ValueError('Passed understanding target verification required')
    ev.check(folder/'run.json',t['source_run_sha256'])
    prod=json.loads((folder/'run.json').read_text())
    return folder,t,prod


def read_label_split(folder, proof, producer, split, ids, ev):
    p=folder/(split+'_labels.npz')
    digest=proof['source_sha256'][str(p.resolve())]
    if digest!=producer['output_sha256'][p.name]:
        raise ValueError('Label shard digest differs from its terminal proof')
    ev.check(p,digest)
    with np.load(p,allow_pickle=False) as src:
        arrays={k:src[k] for k in src.files}
    if not np.array_equal(arrays['traj_ids'],ids):
        raise ValueError('Understanding label identity/order differs from the canonical split')
    return arrays


def next_road_and_rhythm(city, ids_by_split, manifest, ev):
    sources={}
    for stem,kind,k in [('next_road','next_road','population_manifest'),('rhythm_labels','rhythm','population')]:
        folder,proof,r=label_receipt(city,stem,kind,ev)
        if r[k]!=str(owned(manifest)) or r.get('test_dispatch_allowed') is not False:
            raise ValueError('Understanding target source has a different pilot population')
        sources[kind]={s:read_label_split(folder,proof,r,s,ids_by_split[s],ev) for s in SPLITS}
        if kind=='next_road':
            sources['num_roads']=r['num_roads']
    return sources


def audited_prefix(city,variant,counts,num_roads,ev):
    stem=f"stage2_{city}_{variant.lower().replace('-', '')}_pilot10_prefix80_encoding"
    folder=artifact_for('stage2_encoded',stem+'_seed42_attempt1')
    terminal=artifact_for('checks',stem+'_terminal_seed42_attempt1.json')
    t=ev.record(terminal)
    fields=dict(kind='stage2_pilot10_encoding_terminal_verification',status='passed',city=city,variant=variant,
                view='prefix80',counts=counts,seed=42,test_dispatch_allowed=False)
    if any(t.get(k)!=v for k,v in fields.items()) or Path(t['encoded']).resolve()!=folder:
        raise ValueError('Own independent prefix encoding terminal required')
    ev.check(folder/'run.json',t['encoded_manifest_sha256'])
    r=json.loads((folder/'run.json').read_text())
    if (r['status']!='completed' or r['counts']!=counts or r['num_roads']!=num_roads
            or r.get('no_future_inputs') is not True or r['selected_unique_coverage']!=sum(counts.values())
            or r['model_provenance']!=t['model_provenance']):
        raise ValueError('Independently encoded prefix identity or coverage differs')
    return folder,r,terminal


def encoded_chunks(folder, producer, split, ev):
    scope=producer['splits'][split]
    for i,shard in enumerate(scope['chunks']):
        p=folder/split/f'chunk_{i:06d}.jsonl'
        if Path(shard['path']).resolve()!=p:
            raise ValueError('Unexpected independent encoding shard')
        ev.check(p,shard['sha256'])
        with p.open() as lines:
            rows=[json.loads(x) for x in lines]
        if len(rows)!=shard['rows']:
            raise ValueError('Encoded shard count differs')
        for j in range(0,len(rows),1024):
            yield rows[j:j+1024]


def destination_reference(city,variant,ids_by_split,ev):
    stem=f"stage2_{city}_{variant.lower().replace('-', '')}_pilot10_destination_corpus"
    folder=artifact_for('stage2_tasks',stem+'_seed42_attempt1')
    receipt=artifact_for('checks',stem+'_terminal_seed42_attempt1.json')
    t=ev.record(receipt)
    counts={s:len(ids) for s,ids in ids_by_split.items()}
    fields=dict(kind='stage2_pilot10_task_terminal_verification',status='passed',city=city,variant=variant,
                seed=42,task='destination',counts=counts,test_dispatch_allowed=False)
    if any(t.get(k)!=v for k,v in fields.items()) or Path(t['corpus']).resolve()!=folder or variant not in VARIANTS:
        raise ValueError('Completed and verified destination reference required')
    ev.check(folder/'run.json',t['source_run_sha256'])
    r=json.loads((folder/'run.json').read_text())
    verify_files={}
    for split in SPLITS:
        ids=[]
        files=[]
        for i,item in enumerate(r['splits'][split]['shards']):
            path=folder/split/f'chunk_{i:06d}.parquet'
            if (Path(item['path']).resolve()!=path or t['verified_artifact_sha256'].get(str(path))!=item['sha256']
                    or r['output_sha256'][str(path.relative_to(folder))]!=item['sha256']):
                raise ValueError('Destination shard hash differs')
            ev.check(path,item['sha256'])
            subset=pq.read_table(path,columns=['traj_id'])['traj_id'].to_pylist()
            if len(subset)!=item['rows']:
                raise ValueError('Destination shard size differs')
            ids.extend(subset)
            files.append(dict(path=str(path),rows=item['rows'],sha256=item['sha256']))
        if ids!=ids_by_split[split].tolist() or r['splits'][split]['status']!='completed':
            raise ValueError('Destination virtual reference must cover every requested ID in order')
        verify_files[split]=dict(status='completed',requested=len(ids),eligible=len(ids),
                                 unsupported=0,shards=files,token_lengths=r['splits'][split]['token_lengths'])
    return dict(path=str(folder),terminal=str(receipt),source_run_sha256=t['source_run_sha256'],splits=verify_files)
