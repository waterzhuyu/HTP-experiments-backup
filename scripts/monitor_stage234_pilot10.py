"""Read evidence before checking live processes. Writes only a /tmp snapshot."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

c=read(ROOT/'reports/current_execution.json')
prior_path=ROOT/c['latest_runtime_snapshot'];prior=read(prior_path) if prior_path.exists() else None
queues=[]
for q in sorted((ROOT/'artifacts/queues').glob('queue_stage2_pilot10_*')):
 s=read(q/'runtime/state.json') if (q/'runtime/state.json').exists() else {}
 launch=read(q/'launch.json') if (q/'launch.json').exists() else {}
 stop=q/'stopped_engineering_failure_20261114.json'
 queues.append(dict(queue=q.name,state=s,launch=launch,retired=read(stop) if stop.exists() else None))
runs=[]
for city in ['chengdu','porto']:
 for rp in sorted((ROOT/'artifacts/runs'/city).glob('stage2_*_pilot10_tokenizer_seed42_*/run.json')):
  r=read(rp);runs.append(dict(path=str(rp.parent),record=r))
processes=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  argv=[x.decode() for x in p.joinpath('cmdline').read_bytes().split(b'\0') if x]
  cwd=p.joinpath('cwd').resolve();stat=p.joinpath('stat').read_text().rsplit(')',1)[1].split()
  module=argv[argv.index('-m')+1] if '-m' in argv and argv.index('-m')+1<len(argv) else None
  controller=(module=='htp_reproduction.queue_stage2_pilot10_downstream' and cwd.is_relative_to(ROOT/'artifacts/queues'))
  if (cwd==ROOT or controller) and any('htp_reproduction.' in x for x in argv):
   processes.append(dict(pid=int(p.name),argv=argv,cwd=str(cwd),state=stat[0],ppid=int(stat[1]),start_ticks=int(stat[19]),module=module))
 except (OSError,UnicodeError):pass
for q in queues:
 target=q['launch'].get('output');matches=[p for p in processes if p['pid']==q['state'].get('queue_pid') and target in p['argv']]
 q['process_verified']=bool(matches and matches[0]['ppid']==q['launch'].get('pid'))
 q['source_sha_all_equal']=all(digest(ROOT/n)==h for n,h in q['state'].get('source_code_sha256',{}).items())
for x in runs:
 r=x['record'];matches=[p for p in processes if p.get('module')=='htp_reproduction.stage2_pilot10_train' and '--output' in p['argv'] and p['argv'][p['argv'].index('--output')+1]==x['path'] and p['state']!='Z']
 x['processes']=matches
 x['source_comparison_note']='Current files; expected to differ for failed historical revisions after committed repair'
 x['source_sha_all_equal']=all(digest(ROOT/n)==h for n,h in r.get('source_code_sha256',{}).items())
 if r.get('latest_checkpoint'):
  cp=Path(r['latest_checkpoint']);m=read(cp/'complete.json');actual=digest(cp/'training.pt')
  x['checkpoint_check']=dict(path=str(cp),actual_sha256=actual,expected_sha256=m['checkpoint_sha256'],passed=actual==m['checkpoint_sha256'],tensor_reload=False)
raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
gpu=[]
for line in raw.splitlines():
 i,u,m,v=[s.strip() for s in line.split(',')];gpu.append(dict(index=int(i),uuid=u,memory_mib=int(m),utilization_percent=int(v)))
reserved=set()
for p in processes:
 a=p['argv']
 if '--gpu' in a:reserved.add(int(a[a.index('--gpu')+1]))
s=dict(checked_utc=datetime.now(timezone.utc).isoformat(),policy='10pct_only',previous_tracked_snapshot=str(prior_path),
 git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
 git_clean=not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip(),
 queues=queues,runs=runs,processes=processes,gpu=gpu,reserved_gpus=sorted(reserved),
 idle=[g['index'] for g in gpu if g['memory_mib']<=100 and g['utilization_percent']<=1 and g['index'] not in reserved],
 gpu_compute_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True),
 old_full_queues_stop=[read(p) for p in sorted((ROOT/'artifacts/queues').glob('queue_stage2*/policy_change_10pct_20261114.json'))],
 old_full_training_cancel=read(ROOT/'artifacts/runs/chengdu/stage2_chengdu_e3c_full_tokenizer_seed42_attempt1/cancellation_10pct_policy.json'))
Path('/tmp/stage234_pilot10_runtime_snapshot.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
print(json.dumps(dict(checked_utc=s['checked_utc'],git_clean=s['git_clean'],idle=s['idle'],reserved_gpus=s['reserved_gpus'],
 queues=[dict(id=q['queue'],status=q['state'].get('status'),alive=q['process_verified'],launches=len(q['state'].get('launches',[]))) for q in queues],
 runs=[dict(id=x['record']['experiment_id'],status=x['record']['status'],rows=x['record'].get('training_dataset_rows'),epochs=x['record'].get('completed_epochs'),updates=x['record'].get('optimizer_steps'),pids=[p['pid'] for p in x['processes']],source_sha_equal=x['source_sha_all_equal']) for x in runs]),ensure_ascii=False))
