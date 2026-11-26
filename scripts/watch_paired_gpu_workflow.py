"""Dispatch matched GPU phases with host affinity and score completed groups."""

from concurrent.futures import ThreadPoolExecutor
import subprocess
import time

from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import GpuUnavailable

HOSTS = (PRIMARY, BACKUP)


def monitor(groups, execute, score, label, *, eligible_hosts=None, trained_hosts=None, adopted_training=None):
    """Observe adopted (host, GPU, wait callback) workers before dispatching their validation."""
    trained_hosts = trained_hosts or {}
    pending = {key: trained_hosts.get(key) for keys in groups.values() for key in keys}
    active, paired, scores, failures = {}, {}, {}, []
    previous = None
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, (host, gpu, wait) in (adopted_training or {}).items():
            del pending[key]
            active[key] = ("sft", host, gpu, pool.submit(wait))
        while pending or active:
            for key, (phase, host, _, job) in list(active.items()):
                if not job.done():
                    continue
                del active[key]
                try:
                    result = job.result()
                except GpuUnavailable as error:
                    pending[key] = None if phase == 'sft' else trained_hosts.get(key, host)
                    print(f'{error}; returned to queue', flush=True)
                    continue
                except Exception as error:
                    failures.append(str(error))
                    print(str(error), flush=True)
                    continue
                if phase == 'sft':
                    pending[key] = host
                else:
                    paired[key] = (host, result)
            for group, keys in groups.items():
                if group not in scores and all(key in paired for key in keys):
                    scores[group] = pool.submit(score, group, {key: paired[key] for key in keys})
            if pending:
                try:
                    idle = {host: status(host)['idle'] for host in HOSTS}
                except (OSError, subprocess.SubprocessError) as error:
                    print(f'GPU snapshot unavailable: {error}', flush=True)
                    time.sleep(45)
                    continue
                if idle != previous:
                    print(f'{label} idle GPUs: {idle}', flush=True)
                    previous = idle
                if not any(idle.values()):
                    time.sleep(45)
                    continue
                used = {(host, gpu) for _, host, gpu, _ in active.values()}
                for key, affinity in list(pending.items()):
                    phase = 'sft' if affinity is None else 'infer'
                    if isinstance(affinity, tuple):
                        hosts = affinity
                    elif affinity is not None:
                        hosts = (affinity,)
                    else:
                        try:
                            hosts = HOSTS if eligible_hosts is None else eligible_hosts(*key)
                        except (OSError, subprocess.SubprocessError) as error:
                            if isinstance(error, subprocess.CalledProcessError) and error.returncode != 255:
                                raise
                            print(f'{label} readiness observation delayed for {key}: {type(error).__name__}',
                                  flush=True)
                            break
                    available = [(host, gpu) for host in hosts for gpu in idle[host] if (host, gpu) not in used]
                    if not available:
                        continue
                    host, gpu = available[0]
                    active[key] = (phase, host, gpu, pool.submit(execute, *key, phase, host, gpu))
                    used.add((host, gpu))
                    del pending[key]
            if pending or active:
                time.sleep(45)
        for result in scores.values():
            result.result()
        if failures:
            raise RuntimeError('\n'.join(failures))
