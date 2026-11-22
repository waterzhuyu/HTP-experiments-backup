#!/usr/bin/env python3
"""Wait for one 3090s H4 evaluation, then score its certified predictions on 4090s."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time

from transfer_stage2_portable_val import remote


INSPECT = """
import json
from pathlib import Path
import sys

folder, pid, startticks, city, variant, arm = sys.argv[1:]
receipt = Path(folder) / 'run.json'
if receipt.is_file():
    run = json.loads(receipt.read_text())
    expected = dict(kind='stage4_pilot10_val_inference', seed=42, split='validation',
                    test_dispatch_allowed=False)
    if any(run.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected receipt at the intended inference output')
    status = run['status']
    if status in ('completed', 'failed'):
        if status == 'completed' and any(run.get(k) != v for k, v in
              dict(city=city, variant=variant, arm=arm).items()):
            raise ValueError('The completed receipt is for a different H4 arm')
        print(status)
        sys.exit(0)

proc = Path('/proc') / pid
try:
    stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    argv = (proc / 'cmdline').read_bytes().split(b'\\0')
except FileNotFoundError:
    print('producer_missing')
else:
    expected = [city.encode(), variant.encode(), arm.encode()]
    if stat[19] != startticks or not any(
            name.endswith(b'run_stage4_pilot10_arm_4090s.sh') and argv[i + 1:i + 4] == expected
            for i, name in enumerate(argv)):
        print('producer_missing')
    else:
        print('waiting')
"""


def state(args):
    return remote('3090s', ['python3', '-c', INSPECT, args.inference, str(args.producer),
                            str(args.startticks), args.city, args.variant, args.arm],
                  capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference', required=True)
    parser.add_argument('--producer', required=True, type=int)
    parser.add_argument('--startticks', required=True, type=int)
    parser.add_argument('--city', required=True, choices=('porto', 'chengdu'))
    parser.add_argument('--variant', required=True, choices=('E3-a', 'E3-b', 'E3-c'))
    parser.add_argument('--arm', required=True, choices=('g_only', 'u_only', 'joint_1_1', 'joint_1_2', 'joint_2_1'))
    parser.add_argument('--check', action='store_true', help='Validate the active binding and exit')
    args = parser.parse_args()
    folder = PurePosixPath(args.inference)
    if (folder.parts[:2] != ('artifacts', 'inference') or len(folder.parts) != 3
            or not re.fullmatch(r'[-a-zA-Z0-9_]+_val', folder.name)
            or args.producer <= 1 or args.startticks <= 0):
        parser.error('Expected a canonical H4 validation output and the exact producer identity')
    last = None
    while True:
        try:
            status = state(args)
        except subprocess.CalledProcessError as error:
            if args.check or error.returncode != 255:
                if error.stderr:
                    print(error.stderr, file=sys.stderr)
                raise
            status = 'ssh_unreachable'
        if status != last:
            print(datetime.now(timezone.utc).isoformat(), args.inference, status, flush=True)
            last = status
        if status == 'completed':
            if not args.check:
                transfer = Path(__file__).resolve().with_name('transfer_stage2_portable_val.py')
                subprocess.run([sys.executable, str(transfer), '--protocol', 'h4', '--inference-run',
                                args.inference], check=True)
                remote('4090s', ['bash', 'scripts/score_stage4_pilot10_val_cpu.sh', args.inference])
            return
        if args.check and status == 'waiting':
            return
        if status not in ('waiting', 'ssh_unreachable'):
            parser.exit(1, f'No completed inference artifact: {status}\n')
        time.sleep(60)


if __name__ == '__main__':
    main()
