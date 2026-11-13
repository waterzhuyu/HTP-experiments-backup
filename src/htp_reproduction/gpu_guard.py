"""Coordinate this workspace's launchers; external jobs still require idle checks."""
from contextlib import contextmanager, ExitStack
import fcntl
from .common import ROOT


@contextmanager
def claim_gpus(gpus, lock_dir=None):
    directory=ROOT/'artifacts/gpu_locks' if lock_dir is None else lock_dir
    directory.mkdir(parents=True,exist_ok=True)
    if len(set(gpus))!=len(gpus):raise ValueError('Repeated GPU ID')
    with ExitStack() as stack:
        for gpu in sorted(gpus):
            handle=stack.enter_context((directory/f'gpu_{gpu}.lock').open('a'))
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f'GPU {gpu} is already claimed by this workspace') from None
        yield
