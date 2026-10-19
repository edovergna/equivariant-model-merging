#!/usr/bin/env python3
"""Time one complete upstream training/validation epoch and project full-run duration."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/qm9/pilot.yaml')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs-to-estimate', type=int)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    epochs = (config['training']['epochs'] if args.epochs_to_estimate is None
              else args.epochs_to_estimate)
    if epochs < 1:
        parser.error('epochs-to-estimate must be positive')
    if config.get('logging', {}).get('enabled', False):
        parser.error('Timing requires logging.enabled=false for CSV metrics')
    if config.get('testing', {}).get('resume_ckpt') or config.get('testing', {}).get('test_ckpt'):
        parser.error('Timing requires a fresh training configuration')
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        parser.error(f'Output directory already exists: {output_dir}')
    command = [sys.executable, str(ROOT / '.deps/PlatonicTransformers/meta_main.py'),
               'qm9_regr', '--config', str(config_path),
               '--training.epochs', '1', '--testing.run_test', 'false',
               '--system.output_dir', str(output_dir)]
    print(f'Timing one full epoch; projecting {epochs} epochs per seed.', flush=True)
    started = time.perf_counter()
    subprocess.run(command, cwd=ROOT, check=True)
    wall_seconds = time.perf_counter() - started
    complete = json.loads((output_dir / 'complete.json').read_text())
    if complete['epochs_completed'] != 1:
        raise RuntimeError('Timing run did not complete exactly one epoch')
    csv_paths = list((output_dir / 'metrics').glob('version_*/metrics.csv'))
    if len(csv_paths) != 1:
        raise RuntimeError('Expected one CSV metrics file; use logging.enabled=false')
    with csv_paths[0].open(newline='') as stream:
        times = [float(row['timing/total_training_min']) * 60
                 for row in csv.DictReader(stream) if row.get('timing/total_training_min')]
    if len(times) != 1 or not math.isfinite(times[0]) or times[0] <= 0:
        raise RuntimeError('Expected one positive full-epoch timing measurement')
    epoch_seconds = times[0]
    startup_seconds = max(0.0, wall_seconds - epoch_seconds)
    projected_seconds = startup_seconds + epochs * epoch_seconds
    report = {
        'config': str(config_path),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'measured_epochs': 1,
        'planned_epochs_per_seed': epochs,
        'measured_process_wall_seconds': wall_seconds,
        'measured_train_and_validation_epoch_seconds': epoch_seconds,
        'startup_and_shutdown_seconds': startup_seconds,
        'projected_wall_hours_per_seed': projected_seconds / 3600,
        'projected_wall_hours_per_seed_with_20_percent_margin': projected_seconds * 1.2 / 3600,
        'projected_gpu_hours_two_seeds': 2 * projected_seconds / 3600
            if config['system']['gpus'] == 1 else None,
        'note': 'Single-epoch extrapolation including validation/checkpointing; excludes queue time. '
                'First-epoch warmup and filesystem variability can affect the estimate. '
                'Two concurrent one-GPU seeds have similar wall time but double GPU hours.',
    }
    (output_dir / 'timing_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'Estimated wall time per seed: {projected_seconds / 3600:.2f} hours; '
          f'with 20% margin: {projected_seconds * 1.2 / 3600:.2f} hours.')


if __name__ == '__main__':
    main()
