"""Model construction and batch preparation shared by QM9 training and evaluation."""

from dataclasses import dataclass
from typing import Callable, Optional, Type

import torch

from qm9.flops import dense_linear_flops, dense_transformer_flops, measured_flops, painn_linear_flops
from qm9.gotennet import GotenNetQM9
from qm9.models import EGNN, NonEquivGNN
from qm9.painn import PaiNNQM9
from qm9.transformers import GATrQM9, RawTransformer
from qm9.uni_egnn import UniEGNNQM9
from qm9.utils import get_adj_matrix, preprocess_input
from symmetry import center


@dataclass(frozen=True)
class ModelSpec:
    model_type: Type[torch.nn.Module]
    supports_rotation_aug: bool = False
    flop_estimator: Optional[Callable] = None
    packed_atoms: bool = False
    profile_flops: bool = False
    packed_features: bool = False
    uses_heads: bool = False


MODEL_REGISTRY = {
    'egnn': ModelSpec(EGNN, flop_estimator=dense_linear_flops),
    'raw': ModelSpec(NonEquivGNN, supports_rotation_aug=True, flop_estimator=dense_linear_flops),
    'transformer': ModelSpec(RawTransformer, supports_rotation_aug=True,
                             flop_estimator=dense_transformer_flops, uses_heads=True),
    'gatr': ModelSpec(GATrQM9, flop_estimator=measured_flops, uses_heads=True),
    'painn': ModelSpec(PaiNNQM9, flop_estimator=painn_linear_flops, packed_atoms=True),
    'gotennet': ModelSpec(GotenNetQM9, packed_atoms=True, profile_flops=True),
    'uni-egnn': ModelSpec(UniEGNNQM9, packed_atoms=True, profile_flops=True, packed_features=True),
}


def build_model(config, in_node_nf, device):
    spec = MODEL_REGISTRY[config.model]
    model_type = spec.model_type
    if spec.packed_atoms:
        node_options = {'in_node_nf': in_node_nf} if spec.packed_features else {}
        if config.model == 'uni-egnn':
            node_options['stable_coords'] = getattr(config, 'uni_egnn_stable_coords', False)
        return model_type(hidden_nf=config.nf, n_layers=config.n_layers, device=device, **node_options)
    options = {'n_heads': getattr(config, 'n_heads', 8)} if spec.uses_heads else {}
    return spec.model_type(
        in_node_nf=in_node_nf, in_edge_nf=0, hidden_nf=config.nf, device=device,
        n_layers=config.n_layers, attention=config.attention, node_attr=config.node_attr, **options,
    )


def prepare_batch(data, config, charge_scale, device):
    atom_mask = data['atom_mask'].to(device)
    positions = center(data['positions'].to(device, torch.float32), atom_mask)
    batch_size, n_nodes = atom_mask.shape
    spec = MODEL_REGISTRY[config.model]
    if spec.packed_atoms:
        # Pack only real atoms. The collator's edge mask excludes self-edges and padding.
        mask = data['atom_mask']
        molecule_ids, atom_slots = mask.nonzero(as_tuple=True)
        packed = mask.flatten().long().cumsum(0).view_as(mask) - 1
        graph, receiver, sender = data['edge_mask'].view(batch_size, n_nodes, n_nodes).nonzero(as_tuple=True)
        inputs = {
            'atom_indices': (molecule_ids * n_nodes + atom_slots).to(device),
            'molecule_ids': molecule_ids.to(device),
            'edges': (packed[graph, receiver].to(device), packed[graph, sender].to(device)),
            'batch_size': batch_size,
        }
        if spec.packed_features:
            inputs['h0'] = preprocess_input(
                data['one_hot'][mask][None].to(device, torch.float32),
                data['charges'][mask][None].to(device, torch.float32),
                config.charge_power, charge_scale, device,
            ).squeeze(0)
        else:
            inputs['atomic_numbers'] = data['charges'][mask].to(device, torch.long)
        return positions, inputs, data[config.property].to(device, torch.float32)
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
