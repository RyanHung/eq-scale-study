"""Collect QM9 sweep artifacts and plot accuracy, paired effects, and sensitivity."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

from sweep_qm9 import (
    MEASUREMENTS, budget_targets, checkpoint_path, load_manifest, read_diagnostics,
    read_json, run_metadata, target_field,
)


LABELS = {
    'egnn': 'EGNN', 'raw': 'Raw GNN', 'aug': 'Raw GNN + rotations',
    'painn': 'PaiNN', 'gotennet': 'GotenNet', 'uni-egnn': 'Uni-EGNN',
    'transformer': 'Raw transformer', 'transformer_aug': 'Raw transformer + rotations', 'gatr': 'GATr',
}
COMPARISONS = {
    'raw_minus_aug': ('raw', 'aug'), 'aug_minus_egnn': ('aug', 'egnn'),
    'transformer_minus_aug': ('transformer', 'transformer_aug'),
    'transformer_aug_minus_gatr': ('transformer_aug', 'gatr'),
    'painn_minus_egnn': ('painn', 'egnn'), 'gotennet_minus_egnn': ('gotennet', 'egnn'),
    'uni_egnn_minus_egnn': ('uni-egnn', 'egnn'),
}
PAIR_LABELS = {
    'raw_minus_aug': 'Raw GNN − augmented', 'aug_minus_egnn': 'Augmented GNN − EGNN',
    'transformer_minus_aug': 'Raw transformer − augmented',
    'transformer_aug_minus_gatr': 'Augmented transformer − GATr',
    'painn_minus_egnn': 'PaiNN − EGNN', 'gotennet_minus_egnn': 'GotenNet − EGNN',
    'uni_egnn_minus_egnn': 'Uni-EGNN − EGNN',
}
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
    budget_field = target_field(first)
    uni_egnn_variants = {row['config'].get('uni_egnn_stable_coords', False) for row in manifest
                        if row['config']['model'] == 'uni-egnn'}
    if len(uni_egnn_variants) > 1:
        raise ValueError('manifest mixes Uni-EGNN coordinate-update variants')
    shared = ('property', 'batch_size', 'max_steps', 'eval_steps', 'validation_steps',
              'max_flops', 'eval_flops',
              'lr', 'nf', 'n_layers', 'n_heads', 'attention', 'node_attr', 'charge_power', 'weight_decay',
              'num_workers', 'no_cuda')
    for row in manifest:
        if (row['split_sha256'] != first['split_sha256'] or row['diagnostic'] != first['diagnostic']
                or row.get('flop_estimate_version') != first.get('flop_estimate_version')
                or any(row['config'].get(key) != first['config'].get(key) for key in shared)):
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
                    checkpoints = {item[budget_field]: item for item in metrics['checkpoints']}
                    history.extend({**base, **item, 'parameter_count': metadata['parameter_count']}
                                   for item in metrics['validation_history'])
        except (OSError, KeyError, ValueError) as error:
            print(f"{row['run_id']}: incompatible artifacts ({error})", file=sys.stderr)
            status, metadata, checkpoints, records = 'incompatible', None, {}, {}

        for target in budget_targets(row):
            result = {**base, budget_field: target, 'status': status}
            checkpoint = checkpoints.get(target)
            path = checkpoint_path(row, target)
            if status == 'trained':
                result['status'] = 'checkpoint_missing'
                if checkpoint and path.is_file() and path.stat().st_size:
                    result.update({key: checkpoint[key] for key in RUN_METRICS if key != 'parameter_count'})
                    result['optimizer_steps'] = checkpoint['optimizer_steps']
                    if 'training_flops' in checkpoint:
                        result['training_flops'] = checkpoint['training_flops']
                        if budget_field == 'requested_flops':
                            result['flop_overshoot'] = checkpoint['training_flops'] - target
                            result['flop_estimate_version'] = row['flop_estimate_version']
                    result['parameter_count'] = metadata['parameter_count']
                    result['status'] = 'diagnostics_missing'
                    record = records.get(target)
                    if record:
                        checked = (*RUN_METRICS, 'optimizer_steps', 'training_flops') if (
                            budget_field == 'requested_flops' or 'training_flops' in record
                        ) else (*RUN_METRICS, 'optimizer_steps')
                        if any(record.get(key) != result.get(key) for key in checked):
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


def paired_differences(results, budget_field):
    by_pair = {}
    for row in results:
        if row['status'] == 'complete':
            key = (row['train_size'], row['training_seed'], row[budget_field])
            by_pair.setdefault(key, {})[row['arm']] = row
    pairs = []
    for (size, seed, target), arms in sorted(by_pair.items()):
        for name, (left, right) in COMPARISONS.items():
            if left in arms and right in arms:
                pairs.append({
                    'comparison': name, 'train_size': size, 'training_seed': seed,
                    budget_field: target,
                    **{metric: arms[left][metric] - arms[right][metric] for metric in
                       ('stored_mae_bohr3', 'rotated_mae_bohr3')},
                })
    return pairs


def pair_means(pairs, budget_field):
    groups = {}
    for row in pairs:
        key = (row['comparison'], row['train_size'], row[budget_field])
        groups.setdefault(key, []).append(row)
    return [
        {'comparison': name, 'train_size': size, budget_field: target, 'pair_count': len(rows),
         **{metric: mean(row[metric] for row in rows) for metric in ('stored_mae_bohr3', 'rotated_mae_bohr3')}}
        for (name, size, target), rows in sorted(groups.items())
    ]


def panels(output, rows, sizes, targets, metric, filename, ylabel, labels, group_key, budget_field, log=False):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4.6), sharey=True, squeeze=False)
    present = {row[group_key] for row in rows}
    labels = {group: label for group, label in labels.items() if group in present}
    positive = [row[metric] for row in rows if row[metric] > 0]
    floor = min(positive) / 3 if positive else 1e-12
    for axis, target in zip(axes[0], targets):
        for index, (group, label) in enumerate(labels.items()):
            color = f'C{index}'
            x, averages = [], []
            for size in sizes:
                values = [row[metric] for row in rows if row[group_key] == group
                          and row[budget_field] == target and row['train_size'] == size]
                if values:
                    axis.scatter([size] * len(values),
                                 [floor if log and value == 0 else value for value in values],
                                 color=color, alpha=0.45, s=22)
                x.append(size)
                average = mean(values) if values else float('nan')
                averages.append(floor if log and average == 0 else average)
            axis.plot(x, averages, 'o-', color=color, label=label, markersize=5)
        unit = 'estimated training FLOPs' if budget_field == 'requested_flops' else 'optimizer steps'
        axis.set_title(f'{target:,} {unit}')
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


def validation_plot(output, history, budget_field):
    import matplotlib.pyplot as plt

    groups = {}
    for row in history:
        groups.setdefault((row['arm'], row['train_size'], row['training_seed']), []).append(row)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    x_budget = 'training_flops' if budget_field == 'requested_flops' else 'optimizer_steps'
    for (arm, size, seed), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row['optimizer_steps'])
        label = f'{LABELS[arm]}, n={size:,}, seed={seed}'
        for axis, x in zip(axes, (x_budget, 'training_seconds')):
            axis.plot([row[x] for row in rows], [row['validation_mae'] for row in rows], 'o-', label=label)
            axis.grid(axis='y', alpha=0.25)
    axes[0].set(xlabel='Estimated training FLOPs' if x_budget == 'training_flops' else 'Optimizer steps',
                ylabel='Validation MAE (bohr³)')
    axes[1].set_xlabel('Cumulative training time (seconds)')
    if len(groups) <= 6:
        axes[1].legend()
    figure.tight_layout()
    figure.savefig(output / 'validation_curves.png', dpi=180)
    plt.close(figure)


def aggregate(manifest, output, validation_only):
    budget_field = target_field(manifest[0])
    arms = {row['arm'] for row in manifest}
    labels = {arm: label for arm, label in LABELS.items() if arm in arms}
    pair_labels = {name: label for name, label in PAIR_LABELS.items()
                   if all(arm in arms for arm in COMPARISONS[name])}
    results, history = collect(manifest, include_diagnostics=not validation_only)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'validation.csv', history, (*BASE_FIELDS, 'epoch', 'training_flops', *RUN_METRICS))
    if history:
        validation_plot(output, history, budget_field)
    if validation_only:
        print(f'{len(history)} validation observations in {output}')
        return

    pairs = paired_differences(results, budget_field)
    flop_fields = ('requested_flops', 'flop_overshoot', 'flop_estimate_version') if budget_field == 'requested_flops' else ()
    write_csv(output / 'results.csv', results, (*BASE_FIELDS, *flop_fields, 'training_flops', 'status', *MEASUREMENTS))
    pair_fields = ('comparison', 'train_size', budget_field, 'stored_mae_bohr3', 'rotated_mae_bohr3')
    write_csv(output / 'paired_differences.csv', pairs, (*pair_fields, 'training_seed'))
    write_csv(output / 'paired_means.csv', pair_means(pairs, budget_field), (*pair_fields, 'pair_count'))

    sizes = sorted({row['train_size'] for row in results})
    targets = sorted({row[budget_field] for row in results})
    complete = [row for row in results if row['status'] == 'complete']
    if complete:
        for metric, (filename, label, log) in OUTCOMES.items():
            panels(output, complete, sizes, targets, metric, filename, label, labels, 'arm', budget_field, log)
    if pairs:
        for metric, filename, label in (
            ('stored_mae_bohr3', 'paired_stored_mae', 'Paired stored MAE difference (bohr³)'),
            ('rotated_mae_bohr3', 'paired_rotated_mae', 'Paired rotated MAE difference (bohr³)'),
        ):
            panels(output, pairs, sizes, targets, metric, filename, label, pair_labels, 'comparison', budget_field)

    for row in results:
        if row['status'] != 'complete':
            print(f"{row['run_id']} {budget_field}={row[budget_field]}: {row['status']}")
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
