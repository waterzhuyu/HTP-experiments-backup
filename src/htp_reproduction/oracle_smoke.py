"""CPU real-data codec replay: oracle tokens, explicitly no language generation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import shlex
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
import yaml

from .common import ROOT, UPSTREAM, dump_json, revision, sha256
from .decode import decode_records
from .generation_schema import parse_and_validate
from .official_metrics import score_population, physical_distributions


def run(args):
    rev=revision();started=time.monotonic();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(args.corpus).resolve()
    r=dict(experiment_id=args.experiment_id,kind='official_oracle_codec_smoke',status='running',
        git_revision=rev,corpus=str(source),output=str(out),device='cpu',gpu_hours=0,batch_size=4,
        seed=42,started_utc=datetime.now(timezone.utc).isoformat(),
        command=shlex.join(['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]]),
        scope='Four-row TEST oracle reconstruction engineering check from the two-update RQ smoke. No LLM, predicted length/type, full-reproduction or hypothesis claim.')
    dump_json(out/'run.json',r)
    try:
        torch.manual_seed(42)
        corpus=json.loads((source/'run.json').read_text())
        if corpus['status']!='completed' or corpus['smoke_rows']!=4:
            raise ValueError('This engineering check requires the completed four-row corpus')
        rq=Path(corpus['source_run']).resolve();r['tokenizer_run']=str(rq);r['city']=corpus['city']
        r['rq_checkpoint_sha256']=sha256(rq/'rqvae/rqvae.pt')
        if r['rq_checkpoint_sha256']!=corpus['checkpoint_sha256']:raise ValueError('RQ source changed')
        path=source/'llm_test_traj.parquet';r['oracle_corpus_sha256']=sha256(path)
        if r['oracle_corpus_sha256']!=corpus['splits']['test']['parquet_sha256']:raise ValueError('Corpus changed')
        cfg=yaml.safe_load((rq/'stage1_config.yaml').read_text());frame=pd.read_parquet(path)
        patterns=[dict(traj_id=int(row.traj_id),**parse_and_validate(row.desc+row.answer,cfg['num_roads']))
                  for row in frame.itertuples()]
        generated=decode_records(patterns,rq,device='cpu',batch_size=4)
        data=Path(cfg['data_dir'])/cfg['city']
        raw=pd.read_parquet(data/'traj.parquet',columns=['traj_id','geometry','opath','time'])
        real=raw.set_index('traj_id').loc[[x['traj_id'] for x in patterns]]
        real_gps=[np.vstack(x) for x in real.geometry];gen_gps=[x['gps_traj'] for x in generated]
        if len(generated)!=4:raise ValueError('Smoke must decode exactly four trips')
        for pattern,gps,reference in zip(patterns,gen_gps,real_gps,strict=True):
            if len(gps)!=len(reference) or len(gps)!=pattern['decoded_point_count']:
                raise ValueError('Oracle tuple/length-bit reconstruction failed')
        roads=pd.read_csv(data/'rn/edge_info.csv')
        r['metrics']=score_population(real_gps,real.opath.tolist(),gen_gps,
            [x['road_traj'] for x in generated],roads,cfg['city'])
        r['metrics']['physical']=physical_distributions(real_gps,real.time.tolist(),gen_gps,cfg['city'])
        with (out/'oracle_reconstructed_trajs.pkl').open('wb') as f:pickle.dump(generated,f)
        r.update(status='completed',samples=4,oracle_point_counts=[len(x) for x in gen_gps],
            all_lengths_match_reference=True,finite_gps=True,
            generated_artifact_sha256=sha256(out/'oracle_reconstructed_trajs.pkl'),
            source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
                [UPSTREAM/'stage3_traj_generation.py',UPSTREAM/'stage4_evaluation.py',
                 ROOT/'src/htp_reproduction/decode.py',ROOT/'src/htp_reproduction/official_metrics.py']},
            conclusion='Engineering pass only: real-data oracle tokens -> original decoder -> GPS -> metrics completed. Quality metrics are diagnostic values from an untrained smoke checkpoint, not HTP generation results.')
    except BaseException:
        r['status']='failed';r['error']=traceback.format_exc();raise
    finally:
        r['elapsed_seconds']=time.monotonic()-started;dump_json(out/'run.json',r)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True)
    p.add_argument('--output',required=True);p.add_argument('--experiment-id',required=True)
    run(p.parse_args())
