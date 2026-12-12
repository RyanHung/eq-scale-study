import argparse
from contextlib import nullcontext
from itertools import count
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn, optim

from qm9.dataset import QM9_PROPERTY_UNITS, retrieve_dataloaders
from qm9.experiment import MODEL_REGISTRY, build_model, prepare_batch
from qm9.flops import FLOP_ESTIMATE_VERSION
from qm9.utils import compute_mean_mad
from symmetry import random_rotate


def save_artifact(path, write):
    temporary = path.with_suffix('.tmp')
    write(temporary)
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description='Train a QM9 molecular property predictor')
    parser.add_argument('--exp_name', default='exp_1')
    parser.add_argument('--batch_size', type=int, default=96)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--log_interval', type=int, default=20)
    parser.add_argument('--test_interval', type=int, default=1, help='validation interval in epochs')
    parser.add_argument('--outf', default='qm9/logs')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--nf', type=int, default=128)
    parser.add_argument('--attention', type=int, default=1)
    parser.add_argument('--n_layers', type=int, default=7)
    parser.add_argument('--n_heads', type=int, default=8, help='attention heads for transformer and gatr')
    parser.add_argument('--property', choices=QM9_PROPERTY_UNITS, default='alpha', help='QM9 target')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--charge_power', type=int, default=2)
    parser.add_argument('--dataset_paper', default='cormorant')
    parser.add_argument('--node_attr', type=int, default=0)
    parser.add_argument('--weight_decay', type=float, default=1e-16)
    parser.add_argument('--data-dir', default='qm9/temp')
    parser.add_argument('--model', choices=MODEL_REGISTRY, default='egnn')
    parser.add_argument('--uni-egnn-stable-coords', action='store_true', default=argparse.SUPPRESS,
                        help='bound Uni-EGNN coordinate updates')
    parser.add_argument('--rotation-aug', action='store_true')
    parser.add_argument('--train-size', type=int, help='seeded subset size, defaults to the full training split')
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--max-steps', type=int, help='optimizer-step budget and cosine schedule horizon')
    budget.add_argument('--max-flops', type=int, help='estimated training FLOP budget and cosine schedule horizon')
    parser.add_argument('--eval-steps', type=int, nargs='+', default=[], help='steps to validate and save')
    parser.add_argument('--eval-flops', type=int, nargs='+', default=[], help='FLOP thresholds to validate and save')
    parser.add_argument('--validation-steps', type=int, nargs='+', default=[],
                        help='extra steps to validate without saving a budget checkpoint')
    args = parser.parse_args()
    model_spec = MODEL_REGISTRY[args.model]
    if getattr(args, 'uni_egnn_stable_coords', False) and args.model != 'uni-egnn':
        parser.error('--uni-egnn-stable-coords requires --model uni-egnn')
    if args.rotation_aug and not model_spec.supports_rotation_aug:
        parser.error(f'--model {args.model} does not support --rotation-aug')
    if model_spec.uses_heads and (args.n_heads < 1 or args.nf % args.n_heads):
        parser.error('--nf must be a positive multiple of --n_heads')
    if args.model == 'gatr' and args.nf % 8:
        parser.error('--model gatr needs --nf divisible by 8')
    if any(value < 1 for value in (args.batch_size, args.epochs, args.test_interval, args.log_interval)):
        parser.error('batch size, epochs, and logging and evaluation intervals must be positive')
    if args.max_steps is not None and args.max_steps < 1:
        parser.error('--max-steps must be positive')
    if args.max_flops is not None and (args.max_flops < 1 or not (model_spec.flop_estimator or model_spec.profile_flops)):
        parser.error('--max-flops requires a positive budget and a model with a FLOP estimator')
    if args.eval_flops and (args.max_flops is None or any(
        target < 1 or target > args.max_flops for target in args.eval_flops
    )):
        parser.error('--eval-flops requires --max-flops and thresholds within that budget')
    requested_steps = args.eval_steps + args.validation_steps
    if requested_steps and (args.max_steps is None or any(
        step < 1 or step > args.max_steps for step in requested_steps
    )):
        parser.error('--eval-steps and --validation-steps require --max-steps and steps within that budget')
    return args


@torch.no_grad()
def evaluate(model, loader, args, charge_scale, device, mean, scale):
    model.eval()
    absolute_error = 0.0
    for data in loader:
        positions, inputs, labels = prepare_batch(data, args, charge_scale, device)
        prediction = model(x=positions.flatten(0, 1), **inputs) * scale + mean
        absolute_error += (prediction - labels).abs().sum().item()
    return absolute_error / len(loader.dataset)


def main():
    args = parse_args()
    device = torch.device('cuda' if not args.no_cuda and torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    started = perf_counter()
    loaders, charge_scale = retrieve_dataloaders(
        args.batch_size, args.num_workers, data_dir=args.data_dir, train_size=args.train_size, seed=args.seed,
    )
    mean, mad = (value.item() for value in compute_mean_mad(loaders, args.property))
    training_seconds = perf_counter() - started
    scale = mad or 1.0
    train = loaders['train'].dataset
    in_node_nf = train.dataset.num_species * (args.charge_power + 1)
    charge_scale = charge_scale.to(device)
    model = build_model(args, in_node_nf, device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{args.model} on {device} | {parameter_count:,} trainable parameters | {len(train):,} training molecules')

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step_mode = args.max_steps is not None
    flop_mode = args.max_flops is not None
    scheduler = None if flop_mode else optim.lr_scheduler.CosineAnnealingLR(optimizer, args.max_steps or args.epochs)
    model_spec = MODEL_REGISTRY[args.model]
    estimator = model_spec.flop_estimator
    batch_flops = estimator(model) if estimator else None
    flop_counter = nullcontext
    if model_spec.profile_flops:
        from torch.utils.flop_counter import FlopCounterMode

        def flop_counter():
            return FlopCounterMode(display=False)

    tracks_flops = batch_flops is not None or model_spec.profile_flops
    rotation_generator = torch.Generator().manual_seed(args.seed + 2)
    loss_fn = nn.L1Loss()
    output = Path(args.outf) / args.exp_name
    output.mkdir(parents=True, exist_ok=True)

    metadata = {
        'config': vars(args), 'device': str(device), 'train_indices': train.indices,
        'normalization': {'mean': mean, 'mad': mad, 'scale': scale},
        'parameter_count': parameter_count, 'in_node_nf': in_node_nf,
        'species': train.dataset.included_species.tolist(),
    }
    if tracks_flops:
        metadata['flop_estimate_version'] = FLOP_ESTIMATE_VERSION
    save_artifact(output / 'run.json', lambda path: path.write_text(json.dumps(metadata, indent=2)))
    results = {'checkpoints': [], 'validation_history': [], 'best_validation': None}
    step = examples = cumulative_flops = 0

    def validate(epoch, save_step=False, flop_targets=()):
        val_mae = evaluate(model, loaders['valid'], args, charge_scale, device, mean, scale)
        if not math.isfinite(val_mae):
            raise ValueError(f'{args.model}: non-finite validation MAE at step {step}')
        metrics = {
            'epoch': epoch, 'optimizer_steps': step, 'examples_processed': examples,
            'training_seconds': training_seconds, 'validation_mae': val_mae,
        }
        if tracks_flops:
            metrics['training_flops'] = cumulative_flops
        if flop_targets:
            metrics['reached_flop_targets'] = flop_targets
        print(json.dumps({
            'model': args.model, 'rotation_aug': args.rotation_aug, 'training_seed': args.seed,
            'train_size': len(train), 'parameter_count': parameter_count, **metrics,
        }), flush=True)
        results['validation_history'].append(metrics)
        checkpoint = {**metadata, **metrics, 'model_state': model.state_dict()}
        budgets = [(f'step_{step}.pt', {})] if save_step else []
        budgets.extend((f'flops_{target}.pt', {'requested_flops': target}) for target in flop_targets)
        for path, budget_metadata in budgets:
            save_artifact(output / path, lambda temporary: torch.save({**checkpoint, **budget_metadata}, temporary))
            results['checkpoints'].append({**metrics, **budget_metadata, 'file': path})
        best = results['best_validation']
        if best is None or val_mae < best['validation_mae']:
            save_artifact(output / 'best.pt', lambda temporary: torch.save(checkpoint, temporary))
            results['best_validation'] = {**metrics, 'file': 'best.pt'}
        save_artifact(output / 'metrics.json', lambda path: path.write_text(json.dumps(results, indent=2)))

    pending_flops = sorted({*args.eval_flops, args.max_flops}) if flop_mode else []
    if step_mode:
        checkpoint_steps = {*args.eval_steps, args.max_steps}
        validation_steps = checkpoint_steps.union(args.validation_steps)
        epochs = (args.max_steps + len(loaders['train']) - 1) // len(loaders['train'])
    else:
        epochs = args.epochs

    for epoch in count(1) if flop_mode else range(1, epochs + 1):
        model.train()
        started = perf_counter()
        for batch_idx, data in enumerate(loaders['train']):
            positions, inputs, labels = prepare_batch(data, args, charge_scale, device)
            if args.rotation_aug:
                positions = random_rotate(positions, reflections=False, generator=rotation_generator)
            batch_cost = batch_flops(data, positions, inputs) if batch_flops else 0
            optimizer.zero_grad()
            with flop_counter() as counter:
                prediction = model(x=positions.flatten(0, 1), **inputs)
                loss = loss_fn(prediction, (labels - mean) / scale)
                if not torch.isfinite(loss):
                    raise ValueError(f'{args.model}: non-finite training loss at epoch {epoch}, step {step + 1}')
                loss.backward()
            if counter is not None:
                batch_cost = counter.get_total_flops()
            if flop_mode and batch_cost <= 0:
                raise ValueError('FLOP estimator must return a positive count for each training batch')
            optimizer.step()
            step += 1
            examples += len(labels)
            cumulative_flops += batch_cost
            if step_mode:
                scheduler.step()
            elif flop_mode:
                progress = min(cumulative_flops / args.max_flops, 1.0)
                for group in optimizer.param_groups:
                    group['lr'] = args.lr * (1 + math.cos(math.pi * progress)) / 2
            crossed = []
            while pending_flops and cumulative_flops >= pending_flops[0]:
                crossed.append(pending_flops.pop(0))
            if batch_idx % args.log_interval == 0:
                print(f'Epoch {epoch} | step {step} | training loss {loss.item():.4f}', flush=True)
            step_validation = step_mode and step in validation_steps
            if step_validation or crossed:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                training_seconds += perf_counter() - started
                validate(epoch, save_step=step_validation and step in checkpoint_steps, flop_targets=crossed)
                if step == args.max_steps or (flop_mode and not pending_flops):
                    break
                model.train()
                started = perf_counter()

        if not step_mode and not flop_mode:
            scheduler.step()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            training_seconds += perf_counter() - started
            if (epoch - 1) % args.test_interval == 0 or epoch == epochs:
                validate(epoch, save_step=epoch == epochs)
        elif step == args.max_steps or (flop_mode and not pending_flops):
            break
        else:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            training_seconds += perf_counter() - started

    if not step_mode and not flop_mode:
        best = torch.load(output / 'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(best['model_state'])
        results['selected_test_mae'] = evaluate(model, loaders['test'], args, charge_scale, device, mean, scale)
        print(f"Selected checkpoint test MAE {results['selected_test_mae']:.6f}", flush=True)
        save_artifact(output / 'metrics.json', lambda path: path.write_text(json.dumps(results, indent=2)))


if __name__ == '__main__':
    main()
