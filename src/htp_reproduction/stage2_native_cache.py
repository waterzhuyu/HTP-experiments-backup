"""Materialize native occurrence metadata for ALL frozen trips, no GPS copies.

Both earliest and latest monotone occurrence assignments are stored. Native
source ambiguity is preserved as a flag, never silently repaired or dropped.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq

from .common import dump_json,revision,sha256
from .h1_sources import verified_rq_source
from .stage2_layout_audit import monotone_occurrences
from .stage2_native_data import route_digest


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--city',choices=['chengdu','porto'],required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();rev=revision();started=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=False)
    r=dict(kind='stage2_full_native_alignment_cache',status='running',city=args.city,
        seed=42,git_revision=rev,started_utc=datetime.now(timezone.utc).isoformat(),gpu_hours=0,
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        corpus=f'artifacts/corpus/htp_{args.city}_full_corpus_seed42',
        audit=str(args.audit),audit_sha256=sha256(args.audit),rows_written=0,
        implementation_sha256={p:sha256(p) for p in ['src/htp_reproduction/stage2_native_cache.py',
            'src/htp_reproduction/stage2_native_data.py','src/htp_reproduction/stage2_layout_audit.py','uv.lock']},
        ambiguity_policy='Store earliest AND latest, explicit flag; default native adapter earliest. No ground-truth uniqueness claim.',
        use_scope='full_native only; reject prefix/resampled tasks; no model training')
    dump_json(args.output/'run.json',r)
    try:
        source=verified_rq_source(r['corpus'])
        audit=json.loads(args.audit.read_text())
        if (audit.get('status')!='completed' or audit['city']!=args.city
                or any(v['invalid_reasons'] for v in audit['splits'].values())
                or {s:v['rows'] for s,v in audit['splits'].items()}!=source['counts']):
            raise ValueError('Complete zero-invalid native audit required')
        for path,digest in source['evidence'].hashes.items():
            if audit['source_sha256'].get(path)!=digest:
                raise ValueError('Native audit source provenance differs')
        ids=source['raw'].traj_id.to_numpy();n=len(ids)
        total=sum(v['totals']['points'] for v in audit['splits'].values())
        offsets=np.lib.format.open_memmap(args.output/'offsets.npy',mode='w+',dtype='<i8',shape=(n+1,))
        earliest=np.lib.format.open_memmap(args.output/'earliest_occurrence.npy',mode='w+',dtype='<i2',shape=(total,))
        latest=np.lib.format.open_memmap(args.output/'latest_occurrence.npy',mode='w+',dtype='<i2',shape=(total,))
        ambiguous=np.lib.format.open_memmap(args.output/'ambiguous.npy',mode='w+',dtype='?',shape=(n,))
        hashes=np.lib.format.open_memmap(args.output/'route_sha256.npy',mode='w+',dtype='S64',shape=(n,))
        rowpos=pointpos=ambiguities=0;offsets[0]=0
        for batch in pq.ParquetFile(source['raw_path']).iter_batches(batch_size=2048,
                columns=['traj_id','geometry','time','cpath','opath']):
            for row in batch.to_pylist():
                if row['traj_id']!=int(ids[rowpos]):
                    raise ValueError('Raw trip identity differs from frozen source')
                x=np.asarray(row['geometry'],dtype=np.float64);t=np.asarray(row['time'],dtype=np.float64)
                if (x.ndim!=2 or x.shape[1]!=2 or len(x)!=len(row['opath']) or len(t)!=len(x)
                        or not np.isfinite(x).all() or not np.isfinite(t).all() or np.any(np.diff(t)<0)
                        or len(row['cpath'])>512):
                    raise ValueError('Invalid aligned raw geometry/time/route')
                a,b=monotone_occurrences(row['opath'],row['cpath']);end=pointpos+len(a)
                earliest[pointpos:end]=a;latest[pointpos:end]=b
                ambiguous[rowpos]=np.any(a!=b);ambiguities+=int(ambiguous[rowpos])
                hashes[rowpos]=route_digest(row['cpath'])
                rowpos+=1;pointpos=end;offsets[rowpos]=pointpos
            r['rows_written']=rowpos;r['points_written']=pointpos
            if rowpos%(2048*25)==0:
                dump_json(args.output/'run.json',r)
                print(args.city,rowpos,'/',n,'native geometry/alignment rows verified',flush=True)
        if rowpos!=n or pointpos!=total or ambiguities!=sum(v['ambiguous_trips'] for v in audit['splits'].values()):
            raise ValueError('Incomplete population or ambiguity changed')
        for v in (offsets,earliest,latest,ambiguous,hashes):v.flush()
        source['evidence'].recheck()
        r.update(status='completed',counts=source['counts'],ambiguous_trips=ambiguities,
            source_sha256=source['evidence'].hashes,
            output_sha256={name:sha256(args.output/name) for name in
                ['offsets.npy','earliest_occurrence.npy','latest_occurrence.npy','ambiguous.npy','route_sha256.npy']})
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(args.output/'run.json',r)


if __name__=='__main__':main()
