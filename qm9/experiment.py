"""Model construction and batch preparation shared by QM9 training and evaluation."""

from dataclasses import dataclass
from typing import Callable, Optional, Type

import torch

from qm9.flops import dense_linear_flops, dense_transformer_flops, measured_flops
from qm9.models import EGNN, NonEquivGNN
from qm9.transformers import GATrQM9, RawTransformer
from qm9.utils import get_adj_matrix, preprocess_input
from symmetry import center


@dataclass(frozen=True)
class ModelSpec:
    model_type: Type[torch.nn.Module]
    supports_rotation_aug: bool = False
    flop_estimator: Optional[Callable] = None
    uses_heads: bool = False


MODEL_REGISTRY = {
    'egnn': ModelSpec(EGNN, flop_estimator=dense_linear_flops),
    'raw': ModelSpec(NonEquivGNN, supports_rotation_aug=True, flop_estimator=dense_linear_flops),
    'transformer': ModelSpec(RawTransformer, supports_rotation_aug=True,
                             flop_estimator=dense_transformer_flops, uses_heads=True),
    'gatr': ModelSpec(GATrQM9, flop_estimator=measured_flops, uses_heads=True),
}


def build_model(config, in_node_nf, device):
    spec = MODEL_REGISTRY[config.model]
    options = {'n_heads': getattr(config, 'n_heads', 8)} if spec.uses_heads else {}
    return spec.model_type(
        in_node_nf=in_node_nf, in_edge_nf=0, hidden_nf=config.nf, device=device,
        n_layers=config.n_layers, attention=config.attention, node_attr=config.node_attr, **options,
    )


def prepare_batch(data, config, charge_scale, device):
    atom_mask = data['atom_mask'].to(device)
    positions = center(data['positions'].to(device, torch.float32), atom_mask)
    batch_size, n_nodes = atom_mask.shape
    nodes = preprocess_input(
        data['one_hot'].to(device, torch.float32), data['charges'].to(device, torch.float32),
        config.charge_power, charge_scale, device,
    )
    inputs = {
        'h0': nodes.flatten(0, 1),
        'edges': get_adj_matrix(n_nodes, batch_size, device),
        'edge_attr': None,
        'node_mask': atom_mask.reshape(-1, 1).float(),
        'edge_mask': data['edge_mask'].to(device, torch.float32),
        'n_nodes': n_nodes,
    }
    return positions, inputs, data[config.property].to(device, torch.float32)
