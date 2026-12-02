"""Model construction and batch preparation shared by QM9 training and evaluation."""

import torch

from qm9.models import EGNN, NonEquivGNN
from qm9.utils import get_adj_matrix, preprocess_input
from symmetry import center


def build_model(config, in_node_nf, device):
    model_type = {'egnn': EGNN, 'raw': NonEquivGNN}[config.model]
    return model_type(
        in_node_nf=in_node_nf, in_edge_nf=0, hidden_nf=config.nf, device=device,
        n_layers=config.n_layers, attention=config.attention, node_attr=config.node_attr,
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
