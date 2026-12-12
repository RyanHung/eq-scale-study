"""Static-molecule adaptation of the local Uni-EGNN architecture."""

import torch
from torch import nn
from torch.nn.functional import silu


def mlp(in_features, width, out_features):
    return nn.Sequential(nn.Linear(in_features, width), nn.SiLU(), nn.Linear(width, out_features))


def mean_messages(messages, receiver, counts):
    summed = messages.new_zeros((len(counts), *messages.shape[1:])).index_add(0, receiver, messages)
    return summed / counts.reshape(-1, *([1] * (messages.ndim - 1)))


def bounded_motion(offset):
    """Smoothly limit each Cartesian update to a norm of at most one ångström."""
    return offset * (1 + offset.square().sum(dim=-1, keepdim=True)).rsqrt()


def unbounded_motion(offset):
    return offset


def normalize_geometry(gram, vectors, edge_molecules, batch_size):
    # The upstream local model normalizes across edges. Do that within each molecule
    # so predictions and angle derivatives do not depend on other batch members.
    squared = gram.square().sum(dim=-1)
    norm = squared.new_zeros(batch_size).index_add(0, edge_molecules, squared)
    norm = norm.clamp_min(torch.finfo(norm.dtype).tiny).sqrt()[edge_molecules, None]
    scale = norm + 1e-3
    return gram / scale, vectors / (norm / scale + 1e-3).unsqueeze(-1)


class VirtualNodeInitialization(nn.Module):
    def __init__(self, width, channels, limit_motion):
        super().__init__()
        self.atom_features = mlp(width, width, width)
        self.messages = mlp(2 * width + 1, width, width)
        self.coefficients = mlp(width, width, channels)
        self.update = mlp(width, width, width)
        self.limit_motion = limit_motion

    def forward(self, features, positions, receiver, sender, counts, edge_molecules, batch_size):
        displacement = (positions[receiver] - positions[sender]).unsqueeze(1)
        squared_distance = displacement.square().sum(dim=-1)
        geometry, displacement = normalize_geometry(squared_distance, displacement, edge_molecules, batch_size)
        messages = self.messages(torch.cat((features[receiver], features[sender], geometry), dim=-1))
        # The upstream basis mixes displacement and velocity difference. In QM9
        # the second vector is zero, leaving only the displacement coefficients.
        offsets = self.coefficients(messages).unsqueeze(-1) * displacement / (2 ** 0.5)
        features = silu(self.atom_features(features)) + self.update(mean_messages(messages, receiver, counts))
        positions = positions.unsqueeze(1) + self.limit_motion(mean_messages(offsets, receiver, counts))
        return features, positions


class LocalUniEGNNLayer(nn.Module):
    def __init__(self, width, channels, limit_motion):
        super().__init__()
        self.channels = channels
        self.limit_motion = limit_motion
        self.atom_message = mlp(2 * width + 1, width, width)
        self.atom_motion = mlp(width, width, 1)
        self.atom_update = mlp(2 * width, width, width)
        self.virtual_message = mlp(2 * width + channels**2, width, width)
        self.real_motion = mlp(width, width, channels)
        self.virtual_motion = mlp(width, width, channels**2)
        self.real_update = mlp(width, width, width)
        self.virtual_update = mlp(width, width, width)

    def forward(self, features, positions, virtual_features, virtual_positions,
                receiver, sender, counts, edge_molecules, batch_size):
        displacement = positions[receiver] - positions[sender]
        distance = displacement.square().sum(dim=-1, keepdim=True)
        messages = silu(self.atom_message(torch.cat((features[receiver], features[sender], distance), dim=-1)))
        positions = positions + self.limit_motion(mean_messages(displacement * self.atom_motion(messages), receiver, counts))
        features = self.atom_update(torch.cat((features, mean_messages(messages, receiver, counts)), dim=-1))

        displacement = positions[receiver, None, :] - virtual_positions[sender]
        gram = (displacement.unsqueeze(2) * displacement.unsqueeze(1)).sum(dim=-1).flatten(1)
        geometry, displacement = normalize_geometry(gram, displacement, edge_molecules, batch_size)
        messages = self.virtual_message(torch.cat((features[receiver], virtual_features[sender], geometry), dim=-1))
        real_weights = self.real_motion(messages).unsqueeze(1)
        virtual_weights = self.virtual_motion(messages).reshape(-1, self.channels, self.channels).transpose(1, 2)
        basis = displacement / (self.channels ** 0.5)
        positions = positions + self.limit_motion(mean_messages(real_weights.bmm(basis).squeeze(1), receiver, counts))
        virtual_positions = virtual_positions - self.limit_motion(mean_messages(virtual_weights.bmm(basis), receiver, counts))
        aggregated = mean_messages(messages, receiver, counts)
        return (features + self.real_update(aggregated), positions,
                virtual_features + self.virtual_update(aggregated), virtual_positions)


class UniEGNNQM9(nn.Module):
    """Local real/virtual message passing with an invariant QM9 readout."""

    def __init__(self, in_node_nf, hidden_nf, n_layers, device='cpu', stable_coords=False):
        super().__init__()
        if hidden_nf < 1 or n_layers < 1:
            raise ValueError('Uni-EGNN width and depth must be positive')
        channels = 4
        limit_motion = bounded_motion if stable_coords else unbounded_motion
        self.embedding = nn.Linear(in_node_nf, hidden_nf)
        self.virtual_init = VirtualNodeInitialization(hidden_nf, channels, limit_motion)
        self.layers = nn.ModuleList(LocalUniEGNNLayer(hidden_nf, channels, limit_motion) for _ in range(n_layers))
        self.node_dec = mlp(hidden_nf, hidden_nf, hidden_nf)
        self.graph_dec = mlp(hidden_nf, hidden_nf, 1)
        self.to(device)

    def forward(self, x, atom_indices, h0, molecule_ids, edges, batch_size):
        positions = x[atom_indices]
        features = self.embedding(h0)
        receiver, sender = edges
        counts = features.new_zeros(len(positions)).index_add(0, receiver, features.new_ones(len(receiver))).clamp_min(1)
        graph_args = receiver, sender, counts, molecule_ids[receiver], batch_size
        virtual_features, virtual_positions = self.virtual_init(features, positions, *graph_args)
        for layer in self.layers:
            features, positions, virtual_features, virtual_positions = layer(
                features, positions, virtual_features, virtual_positions, *graph_args,
            )
        outputs = self.node_dec(features)
        pooled = outputs.new_zeros((batch_size, outputs.size(-1))).index_add(0, molecule_ids, outputs)
        return self.graph_dec(pooled).squeeze(-1)
