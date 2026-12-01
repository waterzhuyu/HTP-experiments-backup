from pathlib import Path
import hashlib,json
from htp_reproduction import stage3_equant_pilot10_generate as g
from htp_reproduction.common import ROOT,revision,sha256
from htp_reproduction.h1_sources import Evidence

prefix=ROOT/'artifacts/stage3_tasks'
own=prefix/'stage3_equant_chengdu_e3a_fsq512_pilot10_seed42_20261122_workflow_attempt1_given_route_corpus'
control=prefix/'stage3_equant_chengdu_e3a_rq_given_route_pilot10_seed42_20261122_attempt1'
bound=dict(corpus=str(own),corpus_sha256='c3b04e95e94e3cf2a60e8bc0dac906df8bec477aedfd72087686d7e75d8e1d35',
           control_corpus=str(control),control_corpus_sha256='f23f401ba6fca750d705bb56f766f86e8eb1118fbaf5b0f525a99b57571daa1c')
e=Evidence()
candidate,baseline,cap,pop,tokenizer=g.prepare_population(bound,e)
base=g.bind_base(e)
assert len(pop)==2605 and candidate['counts']==baseline['counts']=={'train':51653,'validation':2605}
assert candidate['quantizer']=='fsq512' and candidate['test_dispatch_allowed'] is False
e.recheck()
canonical=json.dumps(e.hashes,sort_keys=True,separators=(',',':')).encode()
code_names=set(g.code_paths(g.__file__))|set(g.EXTRAS)
code={p:sha256(ROOT/p) for p in sorted(code_names)}
print(json.dumps(dict(kind="chengdu_fsq512_frozen_val_input_check",status='passed',seed=42,
   git=revision(),scope=bound,cap=cap,requested=len(pop),base=base,files=len(e.hashes),
   sources_sha256=hashlib.sha256(canonical).hexdigest(),
   code_paths=len(code),code_sha256=hashlib.sha256(json.dumps(code,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
   generator_tokenizer_len=len(tokenizer),validation_model_calls=0,gpu_hours=0,test_dispatch_allowed=False)))
