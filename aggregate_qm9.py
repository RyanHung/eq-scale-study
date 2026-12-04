"""Collect QM9 sweep artifacts and plot accuracy, paired effects, and sensitivity."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

from sweep_qm9 import ARMS, MEASUREMENTS, load_manifest, read_diagnostics, read_json, run_metadata


LABELS = {'egnn': 'EGNN', 'raw': 'Raw GNN', 'aug': 'Raw GNN + rotations'}
COMPARISONS = {'raw_minus_aug': ('raw', 'aug'), 'aug_minus_egnn': ('aug', 'egnn')}
PAIR_LABELS = {'raw_minus_aug': 'Raw − augmented', 'aug_minus_egnn': 'Augmented − EGNN'}
OUTCOMES = {
    'stored_mae_bohr3': ('stored_mae', 'Stored-orientation test MAE (primary, bohr³)', False),
    'rotated_mae_bohr3': ('rotated_mae', 'Rotated test MAE (bohr³)', False),
    'rms_drift_bohr3': ('rms_drift', 'RMS prediction drift (bohr³)', True),
    'angle_derivative_rms_bohr3_per_rad': (
        'lie_sensitivity', 'RMS Lie-derivative sensitivity (bohr³/radian)', True,
    ),
}
BASE_FIELDS = ('run_id', 'arm', 'train_size', 'training_seed', 'optimizer_steps')
RUN_METRICS = MEASUREMENTS[:4]


def write_csv(path, rows, fields):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def collect(manifest, include_diagnostics=True):
    first = manifest[0]
    shared = ('property', 'batch_size', 'max_steps', 'eval_steps', 'validation_steps',
              'lr', 'nf', 'n_layers', 'attention', 'node_attr', 'charge_power', 'weight_decay',
              'num_workers', 'no_cuda')
    for row in manifest:
        if (row['split_sha256'] != first['split_sha256'] or row['diagnostic'] != first['diagnostic']
                or any(row['config'][key] != first['config'][key] for key in shared)):
            raise ValueError('manifest mixes incompatible sweep settings')
    results, history = [], []
    subsets = {}

    for row in manifest:
        config = row['config']
        output = Path(row['output_dir'])
        base = {
            'run_id': row['run_id'], 'arm': row['arm'],
            'train_size': config['train_size'], 'training_seed': config['seed'],
        }
        try:
            status, metadata = run_metadata(row)
            metric_path = output / 'metrics.json'
            checkpoints, records = {}, {}
            if status == 'trained':
                key = (config['seed'], config['train_size'])
                subset = (metadata['train_indices'], metadata['normalization'])
                if key in subsets and subsets[key] != subset:
                    raise ValueError(f'unpaired training indices or normalization in {row["run_id"]}')
                subsets[key] = subset
                if include_diagnostics:
                    records = read_diagnostics(row)
                if metric_path.is_file():
                    metrics = read_json(metric_path)
                    checkpoints = {item['optimizer_steps']: item for item in metrics['checkpoints']}
                    history.extend({**base, **item, 'parameter_count': metadata['parameter_count']}
                                   for item in metrics['validation_history'])
        except (OSError, KeyError, ValueError) as error:
            print(f"{row['run_id']}: incompatible artifacts ({error})", file=sys.stderr)
            status, metadata, checkpoints, records = 'incompatible', None, {}, {}

        for step in config['eval_steps']:
            result = {**base, 'optimizer_steps': step, 'status': status}
            checkpoint = checkpoints.get(step)
            path = output / f'step_{step}.pt'
            if status == 'trained':
                result['status'] = 'checkpoint_missing'
                if checkpoint and path.is_file() and path.stat().st_size:
                    result.update({key: checkpoint[key] for key in RUN_METRICS if key != 'parameter_count'})
                    result['parameter_count'] = metadata['parameter_count']
                    result['status'] = 'diagnostics_missing'
                    record = records.get(step)
                    if record:
                        if any(record[key] != result[key] for key in RUN_METRICS):
                            result['status'] = 'incompatible'
                        else:
                            result.update({key: record[key] for key in MEASUREMENTS})
                            result['status'] = 'complete'
            results.append(result)

    for (seed, size), (indices, _) in subsets.items():
        for (other_seed, smaller), (prefix, _) in subsets.items():
            if seed == other_seed and smaller < size and indices[:smaller] != prefix:
                raise ValueError(f'seed {seed} has non-nested subsets at sizes {smaller} and {size}')
    return results, history


def paired_differences(results):
    by_pair = {}
    for row in results:
        if row['status'] == 'complete':
            key = (row['train_size'], row['training_seed'], row['optimizer_steps'])
            by_pair.setdefault(key, {})[row['arm']] = row
    pairs = []
    for (size, seed, step), arms in sorted(by_pair.items()):
        for name, (left, right) in COMPARISONS.items():
            if left in arms and right in arms:
                pairs.append({
                    'comparison': name, 'train_size': size, 'training_seed': seed,
                    'optimizer_steps': step,
                    **{metric: arms[left][metric] - arms[right][metric] for metric in
                       ('stored_mae_bohr3', 'rotated_mae_bohr3')},
                })
    return pairs


def pair_means(pairs):
    groups = {}
    for row in pairs:
        key = (row['comparison'], row['train_size'], row['optimizer_steps'])
        groups.setdefault(key, []).append(row)
    return [
        {'comparison': name, 'train_size': size, 'optimizer_steps': step, 'pair_count': len(rows),
         **{metric: mean(row[metric] for row in rows) for metric in ('stored_mae_bohr3', 'rotated_mae_bohr3')}}
        for (name, size, step), rows in sorted(groups.items())
    ]


def panels(output, rows, sizes, steps, metric, filename, ylabel, labels, group_key, log=False):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(steps), figsize=(5 * len(steps), 4.6), sharey=True, squeeze=False)
    positive = [row[metric] for row in rows if row[metric] > 0]
    floor = min(positive) / 3 if positive else 1e-12
    for axis, step in zip(axes[0], steps):
        for index, (group, label) in enumerate(labels.items()):
            color = f'C{index}'
            x, averages = [], []
            for size in sizes:
                values = [row[metric] for row in rows if row[group_key] == group
                          and row['optimizer_steps'] == step and row['train_size'] == size]
                if values:
                    axis.scatter([size] * len(values),
                                 [floor if log and value == 0 else value for value in values],
                                 color=color, alpha=0.45, s=22)
                x.append(size)
                average = mean(values) if values else float('nan')
                averages.append(floor if log and average == 0 else average)
            axis.plot(x, averages, 'o-', color=color, label=label, markersize=5)
        axis.set_title(f'{step:,} optimizer steps')
        axis.set_xlabel('Unique training molecules')
        axis.set_xscale('log')
        axis.set_xticks(sizes, [f'{size:,}' for size in sizes])
        axis.minorticks_off()
        axis.grid(axis='y', alpha=0.25)
        if log:
            axis.set_yscale('log')
        if group_key == 'comparison':
            axis.axhline(0, color='0.5', linewidth=0.8)
    axes[0, 0].set_ylabel(ylabel)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=len(labels))
    caption = 'Dots show individual seeds or seed pairs. Lines show their means.'
    if log and any(row[metric] == 0 for row in rows):
        caption += f' Exact zeros are shown at {floor:.2g}.'
    figure.text(0.5, 0.025, caption, ha='center', fontsize=9)
    figure.tight_layout(rect=(0, 0.06, 1, 0.91))
    figure.savefig(output / f'{filename}.png', dpi=180)
    plt.close(figure)


def validation_plot(output, history):
    import matplotlib.pyplot as plt

    groups = {}
    for row in history:
        groups.setdefault((row['arm'], row['train_size'], row['training_seed']), []).append(row)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for (arm, size, seed), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row['optimizer_steps'])
        label = f'{LABELS[arm]}, n={size:,}, seed={seed}'
        for axis, x in zip(axes, ('optimizer_steps', 'training_seconds')):
            axis.plot([row[x] for row in rows], [row['validation_mae'] for row in rows], 'o-', label=label)
            axis.grid(axis='y', alpha=0.25)
    axes[0].set(xlabel='Optimizer steps', ylabel='Validation MAE (bohr³)')
    axes[1].set_xlabel('Cumulative training time (seconds)')
    if len(groups) <= 6:
        axes[1].legend()
    figure.tight_layout()
    figure.savefig(output / 'validation_curves.png', dpi=180)
    plt.close(figure)


def aggregate(manifest, output, validation_only):
    results, history = collect(manifest, include_diagnostics=not validation_only)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'validation.csv', history, (*BASE_FIELDS, 'epoch', *RUN_METRICS))
    if history:
        validation_plot(output, history)
    if validation_only:
        print(f'{len(history)} validation observations in {output}')
        return

    pairs = paired_differences(results)
    write_csv(output / 'results.csv', results, (*BASE_FIELDS, 'status', *MEASUREMENTS))
    pair_fields = ('comparison', 'train_size', 'optimizer_steps', 'stored_mae_bohr3', 'rotated_mae_bohr3')
    write_csv(output / 'paired_differences.csv', pairs, (*pair_fields, 'training_seed'))
    write_csv(output / 'paired_means.csv', pair_means(pairs), (*pair_fields, 'pair_count'))

    sizes = sorted({row['train_size'] for row in results})
    steps = sorted({row['optimizer_steps'] for row in results})
    complete = [row for row in results if row['status'] == 'complete']
    if complete:
        for metric, (filename, label, log) in OUTCOMES.items():
            panels(output, complete, sizes, steps, metric, filename, label, LABELS, 'arm', log)
    if pairs:
        for metric, filename, label in (
            ('stored_mae_bohr3', 'paired_stored_mae', 'Paired stored MAE difference (bohr³)'),
            ('rotated_mae_bohr3', 'paired_rotated_mae', 'Paired rotated MAE difference (bohr³)'),
        ):
            panels(output, pairs, sizes, steps, metric, filename, label, PAIR_LABELS, 'comparison')

    for row in results:
        if row['status'] != 'complete':
            print(f"{row['run_id']} step {row['optimizer_steps']}: {row['status']}")
    print(f'{len(complete)}/{len(results)} checkpoint results, {len(pairs)} paired differences in {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation-only', action='store_true', help='summarize pilot validation and timing')
    args = parser.parse_args()
    try:
        aggregate(load_manifest(args.manifest), args.output, args.validation_only)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
