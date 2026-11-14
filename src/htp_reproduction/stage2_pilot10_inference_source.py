"""Pilot-only SFT gate, explicit source bindings and selected-TRAIN capacity."""
from pathlib import Path
import numpy as np

from .common import ROOT,sha256
from .stage234_pilot10 import POLICY,PilotNativeDataset
from .stage2_pilot10_sft_source import Pilot10SftSource,TERMINAL_SOURCES,require_terminal_verification,PILOT_COUNTS
from .stage2_pilot10_sft_run import BASE_MODEL
from .stage2_pilot10_task_corpus import pin
from .stage2_sft_run import index_digest
from .stage2_text import build_shared_tokenizer,legacy_answer,length_bits
from .stage2_token_budget import placeholder_interleaving
from .stage2_inference_core import generation_capacity

VARIANTS=('E3-a','E3-b','E3-c')


def source_arguments(p):
    p.add_argument('--sft-run',type=Path,required=True)
    p.add_argument('--verification',type=Path,required=True,help='Passed own pilot10 SFT CPU terminal')
    p.add_argument('--city',choices=list(PILOT_COUNTS),required=True)
    p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--task',choices=['given_route','destination'],required=True)
    for name in ['tokenizer','manifest','encoded','corpus','task-verification']:
        p.add_argument('--'+name,type=Path,required=True)
    for name in ['matching','labels']:p.add_argument('--'+name,type=Path)
    for city in PILOT_COUNTS:
        p.add_argument('--'+city+'-manifest',type=Path,default=ROOT/'artifacts/pilot10'/f'stage234_{city}_pilot10_population_seed42_attempt1')


def expected_inputs(a):
    result={k:getattr(a,k) for k in ['city','variant','task']}
    for key,attr in [('tokenizer_run','tokenizer'),('population_manifest','manifest'),('encoded','encoded'),
                     ('corpus','corpus'),('verification','task_verification'),('matching','matching'),('labels','labels')]:
        value=getattr(a,attr,None);result[key]=str(Path(value).resolve()) if value is not None else None
    return result


def cap_manifests(a):
    return {city:str(Path(getattr(a,city+'_manifest')).resolve()) for city in PILOT_COUNTS}


def authenticate(a):
    if a.task=='destination' and (a.matching is None or a.labels is None):raise ValueError('Explicit own prefix matching/labels required')
    if a.task=='given_route' and (a.matching is not None or a.labels is not None):raise ValueError('Generation has no destination input')
    source=Pilot10SftSource(a.sft_run,**expected_inputs(a))
    require_terminal_verification(source,a.verification)
    return source


def selected_train_lengths(dataset,tokenizer):
    """Ephemeral code-zero strings count lengths; they are never model inputs."""
    n=len(dataset);ids=[];values={v:[] for v in VARIANTS};roads=dataset.source['cfg']['num_roads']
    for start in range(0,n,1024):
        payload=[dataset[i] for i in range(start,min(start+1024,n))]
        ids.extend(int(x['record']['traj_id']) for x in payload)
        for variant in VARIANTS:
            if variant=='E3-a':
                texts=[legacy_answer(np.zeros(((len(x['record']['gps_seq'])+7)//8,4),dtype=np.int64),
                                     length_bits(len(x['record']['gps_seq']))) for x in payload]
                symbols=None
            else:
                parts=[placeholder_interleaving(x['record'],x['occurrence'],variant,roads) for x in payload]
                texts=[x[0] for x in parts];symbols=[x[1] for x in parts]
            lengths=[len(x) for x in tokenizer([t+'<|im_end|>' for t in texts],padding=False,truncation=False,add_special_tokens=False)['input_ids']]
            if symbols is not None and lengths!=[s+1 for s in symbols]:raise ValueError('Pilot atomic length proof differs')
            values[variant].extend(lengths)
    if len(ids)!=n or any(b<=a for a,b in zip(ids,ids[1:])):raise ValueError('Canonical complete selected TRAIN IDs required')
    return np.asarray(ids,dtype=np.int64),{v:np.asarray(a,dtype=np.int64) for v,a in values.items()}


def common_generation_cap(evidence,manifests,own_source):
    if set(manifests)!=set(PILOT_COUNTS):raise ValueError('Both explicit pilot10 populations required for common capacity')
    city=own_source.record['city']
    if Path(manifests[city]).resolve()!=Path(own_source.expected_inputs['population_manifest']):
        raise ValueError('Cap population differs from own trained population')
    details=[];maxima=[]
    for name in ['config.json','tokenizer.json','tokenizer_config.json','generation_config.json']:
        evidence.check(Path(BASE_MODEL)/name)
    for city in PILOT_COUNTS:
        dataset=PilotNativeDataset(city,manifests[city],'train');n=PILOT_COUNTS[city]['train']
        if len(dataset)!=n:raise ValueError('Complete fixed pilot TRAIN required')
        pin(evidence,dataset.source['evidence'].hashes)
        cache=ROOT/f'artifacts/stage2_native/{city}_20261114_attempt1';cache_record=evidence.record(cache/'run.json')
        pin(evidence,cache_record['output_sha256'],root=cache)
        tokenizer,vocab=build_shared_tokenizer(BASE_MODEL,dataset.source['cfg']['num_roads'])
        if vocab['all_symbols_atomic'] is not True:raise ValueError('All RQ symbols must be atomic')
        ids,lengths=selected_train_lengths(dataset,tokenizer)
        if ids.tolist()!=[int(x['traj_id']) for x in dataset.records]:raise ValueError('Selected native ID order differs')
        if city==own_source.record['city']:
            if (not np.array_equal(ids,own_source.dataset.canonical_ids)
                    or not np.array_equal(lengths[own_source.record['variant']],own_source.dataset.target_tokens)):
                raise ValueError('Actual own SFT TRAIN targets differ from selected length proof')
        for variant in VARIANTS:
            values=lengths[variant];maximum=int(values.max());maxima.append(maximum)
            details.append(dict(city=city,variant=variant,selected_train_rows=n,max_target_tokens=maximum,
                traj_ids_sha256=index_digest(ids),target_lengths_sha256=index_digest(values),
                population_manifest=str(Path(manifests[city]).resolve())))
    evidence.recheck()
    return generation_capacity(maxima),dict(rule='256 * ceil(max of six selected TRAIN answer+EOS maxima / 256)',
        sources=details,population_policy=POLICY,data_fraction=.1,no_validation_or_test_lengths_used=True,
        cap_is_not_matched_inference_budget=True,own_actual_sft_target_lengths_verified=True,
        limitation='Atomic code-zero text length proof only; no old answers/codes/models, RQ forward or quality estimate. Same cap is not equal actual token/time budget.')
