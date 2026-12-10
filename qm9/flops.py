"""Approximate training FLOPs for the linear projections of QM9 models."""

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
