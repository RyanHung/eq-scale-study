"""Evaluate QM9 checkpoints on stored and randomly rotated test molecules."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from qm9.dataset import QM9_PROPERTY_UNITS, retrieve_dataloaders
from qm9.experiment import build_model, prepare_batch
from symmetry import random_rotate


def angle_derivatives(model, positions, inputs, scale):
    """Differentiate each molecule's prediction at angle zero about x, y, z."""
    derivatives = []
    for axis in torch.eye(3, device=positions.device, dtype=positions.dtype):
        angle = positions.new_zeros((len(positions), 1, 1), requires_grad=True)
        direction = axis.expand_as(positions)
        parallel = (positions * direction).sum(dim=-1, keepdim=True) * direction
        rotated = parallel + angle.cos() * (positions - parallel)
        rotated = rotated + angle.sin() * torch.cross(direction, positions, dim=-1)
        # Each prediction depends only on its own molecule's angle.
        prediction = model(x=rotated.flatten(0, 1), **inputs) * scale
        derivative = torch.autograd.grad(prediction.sum(), angle)[0] if prediction.requires_grad else torch.zeros_like(angle)
        derivatives.append(derivative.flatten())
    return torch.stack(derivatives, dim=-1)


def evaluate_checkpoint(checkpoint, loader, charge_scale, device, rotation_seed):
    config = argparse.Namespace(**checkpoint['config'])
    unit = QM9_PROPERTY_UNITS[config.property]
    model = build_model(config, checkpoint['in_node_nf'], device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    model.requires_grad_(False)
    mean = checkpoint['normalization']['mean']
    scale = checkpoint['normalization']['scale']
    generator = torch.Generator().manual_seed(rotation_seed)
    totals = torch.zeros(5, dtype=torch.float64)
    for data in loader:
        positions, inputs, labels = prepare_batch(data, config, charge_scale, device)
        with torch.no_grad():
            stored = model(x=positions.flatten(0, 1), **inputs) * scale + mean
            rotated_positions = random_rotate(positions, reflections=False, generator=generator)
            rotated = model(x=rotated_positions.flatten(0, 1), **inputs) * scale + mean
            drift = rotated - stored
            errors = torch.stack(((stored - labels).abs(), (rotated - labels).abs(),
                                  drift.abs(), drift.square()), dim=-1)
            totals[:4] += errors.sum(dim=0, dtype=torch.float64).cpu()
        derivatives = angle_derivatives(model, positions, inputs, scale)
        totals[4] += derivatives.square().sum(dtype=torch.float64).cpu()
    count = len(loader.dataset)
    stored_mae, rotated_mae, drift_mae, drift_mse, derivative_sum = totals.tolist()
    return {
        'model': config.model, 'rotation_aug': config.rotation_aug,
        'property': config.property, 'property_unit': unit,
        'train_size': len(checkpoint['train_indices']), 'training_seed': config.seed,
        'optimizer_steps': checkpoint['optimizer_steps'],
        **{key: checkpoint[key] for key in ('requested_flops', 'training_flops', 'flop_estimate_version')
           if key in checkpoint},
        'examples_processed': checkpoint['examples_processed'],
        'training_seconds': checkpoint['training_seconds'],
        'parameter_count': checkpoint['parameter_count'],
        'validation_mae': checkpoint['validation_mae'],
        'test_molecules': count, 'rotation_seed': rotation_seed,
        f'stored_mae_{unit}': stored_mae / count,
        f'rotated_mae_{unit}': rotated_mae / count,
        f'mean_absolute_drift_{unit}': drift_mae / count,
        f'rms_drift_{unit}': (drift_mse / count) ** 0.5,
        f'angle_derivative_rms_{unit}_per_rad': (derivative_sum / (3 * count)) ** 0.5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--data-dir', help='QM9 data directory, defaults to the first checkpoint configuration')
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--test-size', type=int, help='use this many leading test molecules for a smoke test')
    parser.add_argument('--rotation-seed', type=int, default=2026)
    parser.add_argument('--no-cuda', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.test_size is not None and args.test_size < 1):
        parser.error('batch size and test size must be positive')
    device = torch.device('cuda' if not args.no_cuda and torch.cuda.is_available() else 'cpu')

    loader = None
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        target = checkpoint['config']['property']
        if target not in QM9_PROPERTY_UNITS:
            parser.error(f'{path} has unsupported QM9 target {target!r}. '
                         f'Choose from {", ".join(QM9_PROPERTY_UNITS)}.')
        data_dir = args.data_dir or checkpoint['config']['data_dir']
        if loader is None:
            evaluation_dir = Path(data_dir).resolve()
            loaders, charge_scale = retrieve_dataloaders(args.batch_size, 0, data_dir=data_dir)
            loader = loaders['test']
            charge_scale = charge_scale.to(device)
            species = loader.dataset.included_species.tolist()
            if args.test_size is not None:
                if args.test_size > len(loader.dataset):
                    parser.error('--test-size exceeds the test split size')
                loader = DataLoader(Subset(loader.dataset, range(args.test_size)), batch_size=args.batch_size,
                                    collate_fn=loader.collate_fn)
        if Path(data_dir).resolve() != evaluation_dir or checkpoint['species'] != species:
            parser.error('all checkpoints must use the same QM9 data and atom species')
        metrics = evaluate_checkpoint(checkpoint, loader, charge_scale, device, args.rotation_seed)
        print(json.dumps({'checkpoint': str(path), **metrics}), flush=True)


if __name__ == '__main__':
    main()
