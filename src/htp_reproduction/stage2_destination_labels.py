"""Write independent full-split destination targets on the authoritative server."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely

from .common import ROOT,dump_json,revision,sha256
from .h1_sources import SPLITS,verified_rq_source
from .stage2_destination import DestinationTargets,destination_target,road_midpoints
from .stage2_matching import LocalFrame


SOURCES=['src/htp_reproduction/'+n+'.py' for n in ['stage2_destination_labels','stage2_destination','h1_sources','h1_probes','stage2_matching','common']]+['uv.lock']


def load_destination_targets(path, split, *, corpus_path):
    """Authenticate target files independently; never merge them into prefix rows."""
    if split not in SPLITS:raise ValueError('Unknown target split')
    path=Path(path);record=json.loads((path/'run.json').read_text())
    if record.get('kind')!='stage2_full_destination_labels' or record.get('status')!='completed' or record.get('seed')!=42:
        raise ValueError('Completed full seed42 destination target artifact required')
    source=verified_rq_source(corpus_path)
    if record['city']!=source['city'] or record['counts']!=source['counts']:
        raise ValueError('Destination target city/population mismatch')
    for name,digest in source['evidence'].hashes.items():
        if record['source_sha256'].get(name)!=digest:raise ValueError('Target source chain changed')
    for name,digest in record['source_sha256'].items():
        if sha256(name)!=digest:raise ValueError('Target input changed: '+name)
    for name,digest in record['source_code_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('Target implementation changed: '+name)
    for name,digest in record['output_sha256'].items():
        if sha256(path/name)!=digest:raise ValueError('Target output changed: '+name)
    with np.load(path/(split+'_labels.npz'),allow_pickle=False) as data:
        targets=DestinationTargets(split,data['traj_ids'],data['road_ids'],data['lonlat']).validate(record['num_roads'])
    if not np.array_equal(targets.traj_ids,source['ids'][split]):raise ValueError('Destination target full coverage differs')
    representatives=np.load(path/'road_midpoints_lonlat.npy',allow_pickle=False)
    if representatives.shape!=(record['num_roads'],2):raise ValueError('Destination static vocabulary differs')
    return targets,representatives,record


def build(city, output, record):
    source=verified_rq_source(ROOT/f'artifacts/corpus/htp_{city}_full_corpus_seed42')
    road_path=source['data']/'rn/edge_info.csv'
    source['evidence'].check(road_path,source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads=pd.read_csv(road_path)
    frame=LocalFrame.from_mbr(source['cfg']['mbr'])
    representatives=road_midpoints([np.asarray(shapely.from_wkt(g).coords) for g in roads.geometry],frame)
    np.save(output/'road_midpoints_lonlat.npy',representatives,allow_pickle=False)
    raw_ids=source['raw'].traj_id.to_numpy();labels=np.empty(len(raw_ids),dtype=np.int64);endpoints=np.empty((len(raw_ids),2))
    record.update(counts=source['counts'],num_roads=len(roads),source_sha256=source['evidence'].hashes,
        fixed_frame=vars(frame),source_target_fields=['traj_id','geometry','opath'],
        target='Original opath[-1] and raw geometry[-1]; complete-trip fields allowed ONLY in label artifact',
        representatives='Half projected arclength of static road; not fitted to any endpoint',
        output_access='Labels are separate from prefix matching/encoding; raw destination coordinates remain remote',
        limitation='Labels inherit original matching errors; no task/model quality result or formal H2 decision')
    dump_json(output/'run.json',record)
    offset=0
    for batch in pq.ParquetFile(source['raw_path']).iter_batches(batch_size=2048,columns=['traj_id','geometry','opath']):
        ids=batch.column('traj_id').to_numpy(zero_copy_only=False)
        if not np.array_equal(ids,raw_ids[offset:offset+len(ids)]):raise ValueError('Raw trip identity changed')
        for i in range(batch.num_rows):
            label,coordinate=destination_target(batch.column('geometry')[i].as_py(),batch.column('opath')[i].as_py(),len(roads))
            labels[offset+i]=label;endpoints[offset+i]=coordinate
        offset+=batch.num_rows
    if offset!=len(raw_ids):raise ValueError('Incomplete raw label population')
    record['splits']={}
    train_support=np.bincount(labels[source['indices']['train']],minlength=len(roads))
    for split in SPLITS:
        selected=source['indices'][split];order=np.argsort(raw_ids[selected],kind='stable');index=selected[order]
        if not np.array_equal(raw_ids[index],source['ids'][split]):raise ValueError('Label split differs from frozen IDs')
        name=split+'_labels.npz'
        np.savez(output/name,traj_ids=raw_ids[index],road_ids=labels[index],lonlat=endpoints[index])
        record['splits'][split]=dict(samples=len(index),labels_sha256=sha256(output/name),
            unique_endpoint_roads=len(np.unique(labels[index])),unseen_train_road_labels=int(np.sum(train_support[labels[index]]==0)))
    source['evidence'].recheck()
    record['output_sha256']={p.name:sha256(p) for p in output.iterdir() if p.suffix in ['.npy','.npz']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--city',choices=['chengdu','porto'],required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    git=revision();start=time.monotonic();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    r=dict(experiment_id=output.name,kind='stage2_full_destination_labels',status='running',city=args.city,
        git_revision=git,seed=42,device='cpu',gpu_hours=0,started_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256={n:sha256(ROOT/n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_destination_labels','--city',args.city,'--output',str(output)])
    dump_json(output/'run.json',r)
    try:
        build(args.city,output,r)
        for name,digest in r['source_code_sha256'].items():
            if sha256(ROOT/name)!=digest:raise ValueError('Label preparation code changed: '+name)
        r['status']='completed'
    except BaseException as error:
        r.update(status='failed',exception=repr(error),traceback=traceback.format_exc());raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-start,finished_utc=datetime.now(timezone.utc).isoformat())
        dump_json(output/'run.json',r)


if __name__=='__main__':main()
