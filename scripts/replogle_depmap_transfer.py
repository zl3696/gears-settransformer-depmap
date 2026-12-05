#!/usr/bin/env python3
"""Fit, verify, or compare the Replogle DepMap ridge transfer baseline."""

import argparse
import json
import os
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for action in ('run', 'verify', 'compare'):
        command = commands.add_parser(action)
        command.add_argument('--output-root', type=Path, required=True)
        if action != 'compare':
            command.add_argument('--partition', choices=('val', 'test'), required=True)
        if action == 'run':
            command.add_argument('--data-dir', type=Path, required=True)
            command.add_argument('--depmap-features', type=Path, default=REPOSITORY / 'priors/depmap/morph_depmap.npz')
        if action == 'compare':
            command.add_argument('--gears-summary', type=Path, required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = '4'

    from replogle_evaluation.artifacts import load_protocol
    from replogle_evaluation.workflow import output_directory
    from replogle_ridge.transfer import DIRECTIONS, VARIANT, run, verify_run

    root = args.output_root.resolve()
    protocol = load_protocol()
    seeds = protocol['split_seeds']
    if args.command == 'compare':
        from replogle_ridge.transfer_comparison import compare
        print(json.dumps(compare(root, args.gears_summary.resolve(), seeds)))
        return
    for task in DIRECTIONS:
        for seed in seeds:
            if args.command == 'verify':
                result = verify_run(output_directory(root, task, seed, VARIANT, args.partition))
            else:
                result = run(args.data_dir.resolve(), root, args.depmap_features.resolve(), task, seed, args.partition, protocol)
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
