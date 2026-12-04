"""Generate a manifest and run individual Slurm jobs for the QM9 alpha sweep."""

import argparse
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parent
ARMS = {'egnn': ('egnn', False), 'raw': ('raw', False), 'aug': ('raw', True)}
MEASUREMENTS = (
    'validation_mae', 'training_seconds', 'examples_processed', 'parameter_count',
    'stored_mae_bohr3', 'rotated_mae_bohr3', 'rms_drift_bohr3',
    'angle_derivative_rms_bohr3_per_rad',
)


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text())


def split_hashes(data_dir):
    hashes = {}
    for split in ('train', 'valid', 'test'):
        digest = hashlib.sha256()
        with (Path(data_dir) / 'qm9' / f'{split}.npz').open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        hashes[split] = digest.hexdigest()
    return hashes


def trainer_command(row):
    config = row['config']
    command = [sys.executable, '-u', str(REPO / 'main_qm9.py')]
    for key, value in config.items():
        flag = '--' + key.replace('_', '-') if key in {
            'no_cuda', 'rotation_aug', 'train_size', 'max_steps', 'eval_steps',
            'validation_steps', 'data_dir',
        } else '--' + key
        if isinstance(value, bool):
            if value:
                command.append(flag)
        elif isinstance(value, list):
            if value:
                command.extend([flag, *map(str, value)])
        else:
            command.extend([flag, str(value)])
    return command


def evaluator_command(row, steps):
    diagnostic = row['diagnostic']
    command = [
        sys.executable, '-u', str(REPO / 'evaluate_qm9.py'),
        '--rotation-seed', str(diagnostic['rotation_seed']),
        '--batch-size', str(diagnostic['batch_size']),
        '--data-dir', row['config']['data_dir'],
    ]
    if diagnostic['test_size'] is not None:
        command.extend(['--test-size', str(diagnostic['test_size'])])
    if row['config']['no_cuda']:
        command.append('--no-cuda')
    return command + [str(Path(row['output_dir']) / f'step_{step}.pt') for step in steps]


def generate(args):
    sizes = sorted(set(args.sizes or ([5000] if args.pilot else [1000, 5000, 20000])))
    seeds = sorted(set(args.seeds or ([1] if args.pilot else [1, 2, 3])))
    steps = sorted(set(args.steps))
    if min(sizes) < 1 or min(steps) < 1 or min(seeds) < 0:
        raise ValueError('sizes and steps must be positive and seeds must be nonnegative')
    if min(args.batch_size, args.nf, args.n_layers) < 1 or args.workers < 0:
        raise ValueError('invalid batch size, model dimensions or worker count')
    if args.test_size is not None and args.test_size < 1:
        raise ValueError('test size must be positive')
    validation = args.validation_steps
    if validation is None:
        validation = list(range(1000, steps[-1], 1000)) if args.pilot else []
    if any(step < 1 or step > steps[-1] for step in validation):
        raise ValueError('validation steps must be within the final checkpoint budget')
    validation = sorted(set(validation) - set(steps))
    data_dir = str(args.data_dir.resolve())
    hashes = split_hashes(data_dir)
    root = args.output.resolve()
    rows = []
    for number, (seed, size, arm) in enumerate(itertools.product(seeds, sizes, ARMS)):
        model, augmentation = ARMS[arm]
        run_id = f'alpha_{arm}_n{size}_s{seed}'
        config = {
            'property': 'alpha', 'model': model, 'rotation_aug': augmentation,
            'seed': seed, 'train_size': size, 'batch_size': args.batch_size,
            'max_steps': steps[-1], 'eval_steps': steps, 'validation_steps': validation,
            'lr': 5e-4, 'nf': args.nf, 'n_layers': args.n_layers, 'attention': 1,
            'node_attr': 0, 'charge_power': 2, 'weight_decay': 1e-16, 'num_workers': args.workers,
            'no_cuda': args.no_cuda, 'data_dir': data_dir, 'outf': str(root), 'exp_name': run_id,
        }
        row = {
            'row': number, 'run_id': run_id, 'arm': arm, 'output_dir': str(root / run_id),
            'config': config, 'split_sha256': hashes,
            'diagnostic': {
                'rotation_seed': args.rotation_seed, 'test_size': args.test_size, 'batch_size': args.batch_size,
            },
        }
        rows.append(row)
    content = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows)
    if args.manifest.exists() and args.manifest.read_text() != content:
        raise ValueError(f'{args.manifest} already contains a different sweep; choose a new manifest')
    write_text(args.manifest, content)
    print(f'{len(rows)} training jobs, {len(rows) * len(steps)} checkpoint evaluations')
    print(f'Manifest: {args.manifest.resolve()}')
    print(f'Slurm array: 0-{len(rows) - 1}')
    if args.dry_run:
        for row in rows:
            print(f"[{row['row']}] {row['run_id']}")
            print(shlex.join(trainer_command(row)))
            print(shlex.join(evaluator_command(row, steps)))


def load_manifest(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or [row['row'] for row in rows] != list(range(len(rows))):
        raise ValueError('manifest must have consecutive row numbers starting at zero')
    return rows


def run_spec(row):
    return {key: value for key, value in row.items() if key != 'row'}


def config_matches(row, config):
    return all(config.get(key) == value for key, value in row['config'].items())


def run_metadata(row):
    output = Path(row['output_dir'])
    spec = output / 'sweep_run.json'
    if not spec.exists():
        return 'incompatible' if output.exists() and any(output.iterdir()) else 'missing', None
    if read_json(spec) != run_spec(row):
        return 'incompatible', None
    path = output / 'run.json'
    if not path.exists():
        return 'incomplete', None
    metadata = read_json(path)
    if not config_matches(row, metadata['config']):
        return 'incompatible', None
    indices = metadata['train_indices']
    if len(indices) != row['config']['train_size'] or len(set(indices)) != len(indices):
        return 'incompatible', None
    return 'trained', metadata


def valid_checkpoints(row, metadata):
    import torch

    output = Path(row['output_dir'])
    metric_path = output / 'metrics.json'
    metrics = read_json(metric_path)['checkpoints'] if metric_path.exists() else []
    summaries = {item['optimizer_steps']: item for item in metrics}
    valid = []
    for step in row['config']['eval_steps']:
        path = output / f'step_{step}.pt'
        if not path.exists() or metadata is None or step not in summaries:
            continue
        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError):
            print(f'Unreadable checkpoint: {path}', file=sys.stderr)
            continue
        if (checkpoint['optimizer_steps'] != step
                or not config_matches(row, checkpoint['config'])
                or any(checkpoint.get(key) != value for key, value in summaries[step].items() if key != 'file')
                or any(checkpoint[key] != metadata[key] for key in
                       ('train_indices', 'normalization', 'parameter_count', 'species'))):
            raise ValueError(f'incompatible checkpoint: {path}')
        valid.append(step)
    return valid


def diagnostic_matches(row, step, record):
    config = row['config']
    diagnostic = row['diagnostic']
    expected = {
        'optimizer_steps': step, 'property': 'alpha', 'property_unit': 'bohr3',
        'model': config['model'], 'rotation_aug': config['rotation_aug'], 'train_size': config['train_size'],
        'training_seed': config['seed'], 'rotation_seed': diagnostic['rotation_seed'],
    }
    if diagnostic['test_size'] is not None:
        expected['test_molecules'] = diagnostic['test_size']
    return all(record.get(key) == value for key, value in expected.items()) and all(
        isinstance(record.get(key), (int, float)) and math.isfinite(record[key]) for key in MEASUREMENTS
    )


def read_diagnostics(row):
    path = Path(row['output_dir']) / 'diagnostics.jsonl'
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            step = record['optimizer_steps']
            if step in records or step not in row['config']['eval_steps'] or not diagnostic_matches(row, step, record):
                raise ValueError(f'incompatible diagnostics: {path}')
            records[step] = record
    return records


def execute_row(row, mode):
    output = Path(row['output_dir'])
    expected = row['config']['eval_steps']
    status, metadata = run_metadata(row)
    if status == 'incompatible':
        raise ValueError(f'incompatible output: {output}; choose a new output root or move the old output')
    if split_hashes(row['config']['data_dir']) != row['split_sha256']:
        raise ValueError('QM9 split files differ from the manifest fingerprints')
    valid = valid_checkpoints(row, metadata)
    print(f"[{row['row']}] {row['run_id']}: {status}, exact checkpoints {valid}", flush=True)
    if mode != 'eval-only' and valid != expected:
        write_text(output / 'sweep_run.json', json.dumps(run_spec(row), indent=2))
        # Invalidate prior results before starting training from step zero.
        for name in ('run.json', 'run.tmp', 'metrics.json', 'metrics.tmp', 'diagnostics.jsonl',
                     'best.pt', 'best.tmp', *(f'step_{step}.{suffix}' for step in expected
                                              for suffix in ('pt', 'tmp'))):
            (output / name).unlink(missing_ok=True)
        subprocess.run(trainer_command(row), check=True)
        _, metadata = run_metadata(row)
        valid = valid_checkpoints(row, metadata)

    if mode != 'train-only' and valid:
        path = output / 'diagnostics.jsonl'
        records = read_diagnostics(row)
        missing = [step for step in valid if step not in records]
        if missing:
            result = subprocess.run(evaluator_command(row, missing), check=True, text=True, stdout=subprocess.PIPE)
            evaluated = [json.loads(line) for line in result.stdout.splitlines()]
            if [item['optimizer_steps'] for item in evaluated] != missing or any(
                not diagnostic_matches(row, step, item) for step, item in zip(missing, evaluated)
            ):
                raise ValueError('evaluator returned incompatible results')
            records.update(zip(missing, evaluated))
            write_text(path, ''.join(json.dumps(records[step]) + '\n' for step in sorted(records)))
        print(f'{len(records)}/{len(expected)} diagnostic records in {path}', flush=True)
        complete = valid == expected and sorted(records) == expected
    else:
        complete = mode == 'train-only' and valid == expected
    print(f"{'complete' if complete else 'incomplete'} ({mode}), available steps: {valid}", flush=True)
    return complete


def run(args):
    rows = load_manifest(args.manifest)
    if not 0 <= args.row < len(rows):
        raise ValueError(f'row must be between 0 and {len(rows) - 1}')
    row = rows[args.row]
    output = Path(row['output_dir'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{row['run_id']}.lock").open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"{row['run_id']} is already running") from error
        return execute_row(row, args.mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('generate')
    create.add_argument('manifest', type=Path)
    create.add_argument('--output', type=Path, required=True)
    create.add_argument('--pilot', action='store_true')
    create.add_argument('--sizes', nargs='+', type=int)
    create.add_argument('--seeds', nargs='+', type=int)
    create.add_argument('--steps', nargs='+', type=int, default=[2000, 10000])
    create.add_argument('--validation-steps', nargs='*', type=int)
    create.add_argument('--data-dir', type=Path, default=Path('qm9/temp'))
    create.add_argument('--batch-size', type=int, default=96)
    create.add_argument('--workers', type=int, default=2)
    create.add_argument('--nf', type=int, default=128)
    create.add_argument('--n-layers', type=int, default=7)
    create.add_argument('--rotation-seed', type=int, default=2026)
    create.add_argument('--test-size', type=int, help='limit test molecules for a smoke test')
    create.add_argument('--no-cuda', action='store_true')
    create.add_argument('--dry-run', action='store_true', help='write the manifest and print commands without running jobs')
    job = commands.add_parser('run')
    job.add_argument('manifest', type=Path)
    job.add_argument('--row', type=int, required=True)
    job.add_argument('--mode', choices=('all', 'train-only', 'eval-only'), default='all')
    args = parser.parse_args()
    try:
        if args.command == 'generate':
            generate(args)
        elif not run(args):
            raise SystemExit(1)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
