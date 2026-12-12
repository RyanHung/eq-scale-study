"""Approximate training FLOPs for matrix products in QM9 models."""

FLOP_ESTIMATE_VERSION = 'dense-linear-mac-v1'


def projection_cost(module, passes=3):
    from torch import nn

    return sum(2 * passes * layer.in_features * layer.out_features
               for layer in module.modules() if isinstance(layer, nn.Linear))


def dense_linear_flops(model):
    """Build a per-batch counter from the instantiated model's linear layers.

    Each multiply-add counts as two FLOPs. Count forward and weight-gradient
    products, plus input-gradient products except at the input embedding.
    Bias operations, nonlinearities, geometry, reductions, loss, and optimizer
    operations are outside this estimate. Dense padded edges count in full.
    """
    node_cost = 4 * model.embedding.in_features * model.embedding.out_features
    node_cost += projection_cost(model.node_dec)
    graph_cost = projection_cost(model.graph_dec)
    edge_cost = 0
    for index in range(model.n_layers):
        layer = getattr(model, f'gcl_{index}')
        node_cost += projection_cost(layer.node_mlp)
        edge_cost += projection_cost(layer.edge_mlp)
        if layer.attention:
            edge_cost += projection_cost(layer.att_mlp)

    def batch_flops(data, positions=None, inputs=None):
        batch_size, atoms = data['atom_mask'].shape
        return batch_size * (graph_cost + atoms * node_cost + atoms ** 2 * edge_cost)

    return batch_flops


def painn_linear_flops(model):
    """Count forward and backward linear products over real atoms and radius edges."""
    import torch

    atom_cost = projection_cost(model.node_dec)
    for block in model.blocks:
        atom_cost += projection_cost(block.message) + projection_cost(block.update)
        atom_cost += 3 * projection_cost(block.vector_mix)  # One projection per Cartesian component.
    graph_cost = projection_cost(model.graph_dec)
    # Radial features are fixed inputs in training, so only the weight gradient is needed.
    edge_cost = projection_cost(model.filters, passes=2)

    @torch.no_grad()
    def batch_flops(data, positions, inputs):
        _, _, distances, _ = model.radius_graph(positions.flatten(0, 1), inputs['atom_indices'], inputs['edges'])
        return inputs['atomic_numbers'].numel() * atom_cost + inputs['batch_size'] * graph_cost + distances.numel() * edge_cost

    return batch_flops


def dense_transformer_flops(model):
    """Count ``RawTransformer`` FLOPs with the same convention as ``dense_linear_flops``.

    Linear projections count per padded atom. Attention adds the score and value
    products, which have no weights: 2 * atoms**2 * width multiply-adds forward per
    layer, and twice that backward, so 12 * atoms**2 * width FLOPs. Padded atoms
    count in full, like the dense edges of the GNNs.
    """
    node_cost = 4 * model.embedding.in_features * model.embedding.out_features
    node_cost += projection_cost(model.blocks) + projection_cost(model.node_dec)
    graph_cost = projection_cost(model.graph_dec)
    pair_cost = 12 * model.hidden_nf * model.n_layers

    def batch_flops(data, positions=None, inputs=None):
        batch_size, atoms = data['atom_mask'].shape
        return batch_size * (graph_cost + atoms * node_cost + atoms ** 2 * pair_cost)

    return batch_flops


def measured_flops(model):
    """Count matrix-product FLOPs of one forward and backward pass with PyTorch's counter.

    For models whose layers are not plain ``nn.Linear`` projections, such as GATr's
    equivariant layers. ``torch.utils.flop_counter`` counts two FLOPs per multiply-add
    in matrix products, including attention, and skips elementwise operations and the
    unneeded input gradient of the first layer. This matches the convention of the
    other estimators: on EGNN, the raw GNN and the raw transformer the two agree.
    Each padded batch shape is measured once, with all atoms treated as real.
    """
    cache = {}

    def batch_flops(data, positions=None, inputs=None):
        shape = tuple(data['atom_mask'].shape)
        if shape not in cache:
            cache[shape] = count_training_flops(model, *shape)
        return cache[shape]

    return batch_flops


def count_training_flops(model, batch_size, atoms):
    """Measure one training pass on a dense dummy batch and clear the gradients it leaves."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from qm9.utils import get_adj_matrix

    parameter = next(model.parameters())
    options = {'device': parameter.device, 'dtype': parameter.dtype}
    # Deterministic inputs avoid consuming the training random number stream.
    positions = torch.linspace(-1, 1, batch_size * atoms * 3, **options).view(-1, 3)
    inputs = {
        'h0': torch.ones(batch_size * atoms, model.in_node_nf, **options), 'x': positions,
        'edges': get_adj_matrix(atoms, batch_size, parameter.device), 'edge_attr': None,
        'node_mask': torch.ones(batch_size * atoms, 1, **options),
        'edge_mask': torch.ones(batch_size * atoms * atoms, 1, **options), 'n_nodes': atoms,
    }
    with FlopCounterMode(display=False) as counter:
        model(**inputs).sum().backward()
    model.zero_grad(set_to_none=True)
    return counter.get_total_flops()
