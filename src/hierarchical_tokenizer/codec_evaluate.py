"""Oracle-token, reference-count-free decoder diagnostic on the SFT split."""
import argparse
import json
from pathlib import Path
import pickle
import time
import torch
import numpy as np
from .common import dump_json,revision,sha256
from .generation_metrics import distribution_metrics
from .language_data import load_tokenizer_run
from .token_decoder import decode_trajectory


def run(args):
    rev=revision();started=time.monotonic();torch.set_num_threads(4);torch.manual_seed(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);source=Path(args.corpus)
    meta=json.loads((source/'run.json').read_text())
    with open(source/'corpus.pkl','rb') as f:rows=pickle.load(f)['validation'][:args.samples]
    decoder,cache,cfg=load_tokenizer_run(meta['tokenizer_run'],torch.device(args.device))
    if sha256(Path(meta['tokenizer_run'])/'best.pt')!=meta['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    resolved=dict(experiment_id=out.name,status='running',git_revision=rev,seed=42,device=args.device,
        corpus=args.corpus,corpus_metadata=meta,corpus_sha256=sha256(source/'corpus.pkl'),samples=len(rows),
        oracle_token_diagnostic=True,model_updates=0,reference_point_counts_or_timestamps_in_decoder=False,
        source='full-validation-GPS encoded oracle answer tokens; not LLM-generated tokens',
        command=f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.codec_evaluate --corpus {args.corpus} --output {args.output} --samples {args.samples} --device {args.device}")
    dump_json(out/'run.json',resolved)
    try:
        record_map={int(r['index']):r for r in cache['data']['validation']};decoded=[];real=[]
        for row in rows:
            decoded.append(decode_trajectory(row['answer'],decoder,cache['road_wkt'],cache['city'],meta['mode']))
            real.append(record_map[row['index']])
        with open(out/'decoded.pkl','wb') as f:pickle.dump(decoded,f)
        metrics=dict(distribution_metrics=distribution_metrics(real,decoded,cache['road_wkt'],cache['city']),
            mean_answer_tokens=float(np.mean([r['answer_tokens'] for r in rows])),
            point_count_clipped_blocks=sum(r['point_count_clipped_blocks'] for r in decoded),
            fraction_out_of_range_mean=float(np.mean([r['fraction_out_of_range'] for r in decoded])),
            elapsed_seconds=time.monotonic()-started)
        dump_json(out/'metrics.json',metrics);dump_json(out/'run.json',dict(resolved,status='completed',elapsed_seconds=metrics['elapsed_seconds']))
        print(json.dumps(metrics),flush=True)
    except BaseException as exc:
        dump_json(out/'run.json',dict(resolved,status='failed',error=repr(exc),elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--output',required=True)
    p.add_argument('--samples',type=int,default=64);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');run(p.parse_args())
