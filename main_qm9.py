import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn, optim

from qm9.dataset import QM9_PROPERTY_UNITS, retrieve_dataloaders
from qm9.experiment import MODEL_REGISTRY, build_model, prepare_batch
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
    parser.add_argument('--property', choices=QM9_PROPERTY_UNITS, default='alpha', help='QM9 target')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--charge_power', type=int, default=2)
    parser.add_argument('--dataset_paper', default='cormorant')
    parser.add_argument('--node_attr', type=int, default=0)
    parser.add_argument('--weight_decay', type=float, default=1e-16)
    parser.add_argument('--data-dir', default='qm9/temp')
    parser.add_argument('--model', choices=MODEL_REGISTRY, default='egnn')
    parser.add_argument('--rotation-aug', action='store_true')
    parser.add_argument('--train-size', type=int, help='seeded subset size, defaults to the full training split')
    parser.add_argument('--max-steps', type=int, help='optimizer-step budget and cosine schedule horizon')
    parser.add_argument('--eval-steps', type=int, nargs='+', default=[], help='steps to validate and save')
    parser.add_argument('--validation-steps', type=int, nargs='+', default=[],
                        help='extra steps to validate without saving a budget checkpoint')
    args = parser.parse_args()
    model_spec = MODEL_REGISTRY[args.model]
    if args.rotation_aug and not model_spec.supports_rotation_aug:
        parser.error(f'--model {args.model} does not support --rotation-aug')
    if any(value < 1 for value in (args.batch_size, args.epochs, args.test_interval, args.log_interval)):
        parser.error('batch size, epochs, and logging and evaluation intervals must be positive')
    if args.max_steps is not None and args.max_steps < 1:
        parser.error('--max-steps must be positive')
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
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, args.max_steps or args.epochs)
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
    save_artifact(output / 'run.json', lambda path: path.write_text(json.dumps(metadata, indent=2)))
    results = {'checkpoints': [], 'validation_history': [], 'best_validation': None}
    step = examples = 0

    def validate(epoch, save_step):
        val_mae = evaluate(model, loaders['valid'], args, charge_scale, device, mean, scale)
        metrics = {
            'epoch': epoch, 'optimizer_steps': step, 'examples_processed': examples,
            'training_seconds': training_seconds, 'validation_mae': val_mae,
        }
        print(json.dumps({
            'model': args.model, 'rotation_aug': args.rotation_aug, 'training_seed': args.seed,
            'train_size': len(train), 'parameter_count': parameter_count, **metrics,
        }), flush=True)
        results['validation_history'].append(metrics)
        checkpoint = {**metadata, **metrics, 'model_state': model.state_dict()}
        if save_step:
            path = f'step_{step}.pt'
            save_artifact(output / path, lambda temporary: torch.save(checkpoint, temporary))
            results['checkpoints'].append({**metrics, 'file': path})
        best = results['best_validation']
        if best is None or val_mae < best['validation_mae']:
            save_artifact(output / 'best.pt', lambda temporary: torch.save(checkpoint, temporary))
            results['best_validation'] = {**metrics, 'file': 'best.pt'}
        save_artifact(output / 'metrics.json', lambda path: path.write_text(json.dumps(results, indent=2)))

    step_mode = args.max_steps is not None
    if step_mode:
        checkpoint_steps = {*args.eval_steps, args.max_steps}
        validation_steps = checkpoint_steps.union(args.validation_steps)
        epochs = (args.max_steps + len(loaders['train']) - 1) // len(loaders['train'])
    else:
        epochs = args.epochs

    for epoch in range(1, epochs + 1):
        model.train()
        started = perf_counter()
        for batch_idx, data in enumerate(loaders['train']):
            positions, inputs, labels = prepare_batch(data, args, charge_scale, device)
            if args.rotation_aug:
                positions = random_rotate(positions, reflections=False, generator=rotation_generator)
            optimizer.zero_grad()
            prediction = model(x=positions.flatten(0, 1), **inputs)
            loss = loss_fn(prediction, (labels - mean) / scale)
            loss.backward()
            optimizer.step()
            step += 1
            examples += len(labels)
            if step_mode:
                scheduler.step()
            if batch_idx % args.log_interval == 0:
                print(f'Epoch {epoch} | step {step} | training loss {loss.item():.4f}', flush=True)
            if step_mode and step in validation_steps:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                training_seconds += perf_counter() - started
                validate(epoch, save_step=step in checkpoint_steps)
                if step == args.max_steps:
                    break
                model.train()
                started = perf_counter()

        if not step_mode:
            scheduler.step()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            training_seconds += perf_counter() - started
            if (epoch - 1) % args.test_interval == 0 or epoch == epochs:
                validate(epoch, save_step=epoch == epochs)
        elif step < args.max_steps:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            training_seconds += perf_counter() - started

    if not step_mode:
        best = torch.load(output / 'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(best['model_state'])
        results['selected_test_mae'] = evaluate(model, loaders['test'], args, charge_scale, device, mean, scale)
        print(f"Selected checkpoint test MAE {results['selected_test_mae']:.6f}", flush=True)
        save_artifact(output / 'metrics.json', lambda path: path.write_text(json.dumps(results, indent=2)))


if __name__ == '__main__':
    main()
