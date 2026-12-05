#!/usr/bin/env python3
"""Run, verify, or compare the paired Replogle DepMap ridge baseline."""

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
    for name in ('run', 'verify', 'compare'):
        command = commands.add_parser(name)
        command.add_argument('--output-root', type=Path, required=True)
        if name != 'compare':
            command.add_argument('--split-seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
            command.add_argument('--partition', choices=('val', 'test'), default='val')
        if name == 'run':
            command.add_argument('--data-dir', type=Path, required=True)
            command.add_argument('--depmap-features', type=Path, default=REPOSITORY / 'priors/depmap/morph_depmap.npz')
        if name == 'compare':
            command.add_argument('--gears-summary', type=Path, required=True)
    args = parser.parse_args()

    # Apply native thread limits before loading numerical libraries.
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = '4'
    from replogle_evaluation.artifacts import load_protocol
    from replogle_evaluation.workflow import output_directory
    from replogle_ridge.study import VARIANT, run, verify_run

    root = args.output_root.resolve()
    protocol = load_protocol()
    if args.command == 'compare':
        from replogle_ridge.comparison import compare
        print(json.dumps(compare(root, args.gears_summary.resolve(), protocol['split_seeds'])))
        return
    seeds = args.split_seeds
    if len(seeds) != len(set(seeds)) or not set(seeds) <= set(protocol['split_seeds']):
        parser.error('Select unique split seeds from 1–5')
    for seed in seeds:
        if args.command == 'verify':
            result = verify_run(output_directory(root, 'main', seed, VARIANT, args.partition))
        else:
            result = run(args.data_dir.resolve(), root, args.depmap_features.resolve(), seed, args.partition, protocol)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
