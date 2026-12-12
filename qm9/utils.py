import torch
from torch.utils.data import Subset


def property_values(dataset, label_property):
    if isinstance(dataset, Subset):
        return property_values(dataset.dataset, label_property)[dataset.indices]
    values = dataset.data[label_property]
    return values[:len(dataset)] if dataset.perm is None else values[dataset.perm]

def compute_mean_mad(dataloaders, label_property):
    values = property_values(dataloaders['train'].dataset, label_property)
    meann = torch.mean(values)
    ma = torch.abs(values - meann)
    mad = torch.mean(ma)
    return meann, mad

def get_adj_matrix(n_nodes, batch_size, device):
    nodes = torch.arange(batch_size * n_nodes, device=device).view(batch_size, n_nodes)
    rows = nodes.unsqueeze(2).expand(-1, -1, n_nodes).reshape(-1)
    cols = nodes.unsqueeze(1).expand(-1, n_nodes, -1).reshape(-1)
    return [rows, cols]

def preprocess_input(one_hot, charges, charge_power, charge_scale, device):
    charge_tensor = (charges.unsqueeze(-1) / charge_scale).pow(
        torch.arange(charge_power + 1., device=device, dtype=torch.float32))
    charge_tensor = charge_tensor.view(charges.shape + (1, charge_power + 1))
    atom_scalars = (one_hot.unsqueeze(-1) * charge_tensor).view(charges.shape[:2] + (-1,))
    return atom_scalars
