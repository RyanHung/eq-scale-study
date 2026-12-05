"""Approximate training FLOPs for the linear projections of dense QM9 GNNs."""

FLOP_ESTIMATE_VERSION = 'dense-linear-mac-v1'


def dense_linear_flops(model):
    """Build a per-batch counter from the instantiated model's linear layers.

    Each multiply-add counts as two FLOPs. Count forward and weight-gradient
    products, plus input-gradient products except at the input embedding.
    Bias operations, nonlinearities, geometry, reductions, loss, and optimizer
    operations are outside this estimate. Dense padded edges count in full.
    """
    from torch import nn

    def projection_cost(module):
        return sum(6 * layer.in_features * layer.out_features
                   for layer in module.modules() if isinstance(layer, nn.Linear))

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

    def batch_flops(data):
        batch_size, atoms = data['atom_mask'].shape
        return batch_size * (graph_cost + atoms * node_cost + atoms ** 2 * edge_cost)

    return batch_flops
