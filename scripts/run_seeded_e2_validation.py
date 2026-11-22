#!/usr/bin/env python3
"""Run a Chengdu E2 validation inference entry point with an explicit RNG seed."""

import json
import random
import runpy
import sys

import numpy as np
import torch


MODULES = {
    "htp_reproduction.stage3_e2_pilot10_cross_city_eval",
    "htp_reproduction.stage3_e2_pilot10_route_eval",
}
SEED = 42


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit("Supply a supported Chengdu E2 inference module")
    module, *arguments = sys.argv[1:]
    if arguments.count("--operation") != 1:
        raise SystemExit("An explicit E2 inference operation is required")
    operation = arguments.index("--operation")
    if arguments[operation + 1:operation + 2] != ["infer"]:
        raise SystemExit("This entry point seeds only E2 inference")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)  # Seeds the Torch CPU and CUDA default generators.
    print(json.dumps(dict(event="e2_validation_rng_initialized", seed=SEED, module=module,
                          seed_scope="Python NumPy and PyTorch default generators at process start")),
          flush=True)
    sys.argv[:] = [module, *arguments]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
