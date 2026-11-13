"""Expose locked wheel cuRAND to the system compiler without modifying packages."""
import importlib.util
import os
from pathlib import Path
from .common import ROOT, sha256


def prepare_cuda_link():
    spec=importlib.util.find_spec('nvidia.curand')
    candidates=[Path(root)/'lib/libcurand.so.10' for root in spec.submodule_search_locations] if spec else []
    sources=[p.resolve() for p in candidates if p.is_file()]
    if len(set(sources))!=1:raise RuntimeError('Expected exactly one locked-wheel cuRAND library')
    source=sources[0];directory=ROOT/'artifacts/cuda_link';directory.mkdir(parents=True,exist_ok=True)
    link=directory/'libcurand.so'
    if link.exists() or link.is_symlink():
        if link.resolve()!=source:raise FileExistsError('cuRAND compiler link points elsewhere')
    else:link.symlink_to(source)
    env={key:str(path)+((':'+os.environ[key]) if os.environ.get(key) else '') for key,path in
         [('LIBRARY_PATH',directory),('LD_LIBRARY_PATH',source.parent)]}
    return env,dict(source=str(source),source_sha256=sha256(source),compiler_link=str(link),
        reason='System CUDA lacks unversioned libcurand. Link to existing uv-locked nvidia-curand-cu12 wheel; do not install or modify packages.')
