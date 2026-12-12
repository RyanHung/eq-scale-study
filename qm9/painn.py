"""PaiNN scalar/vector message passing for QM9 (Schütt et al., ICML 2021)."""

import math

import torch
from torch import nn


class PaiNNBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3 * width))
        self.vector_mix = nn.Linear(width, 2 * width, bias=False)
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 3 * width))

    def forward(self, scalars, vectors, receiver, sender, directions, filters):
        scalar_msg, radial_msg, vector_msg = (self.message(scalars)[sender] * filters).chunk(3, dim=-1)
        scalars = scalars.index_add(0, receiver, scalar_msg)
        vector_msg = directions[:, :, None] * radial_msg[:, None, :] + vectors[sender] * vector_msg[:, None, :]
        vectors = vectors.index_add(0, receiver, vector_msg)

        left, right = self.vector_mix(vectors).chunk(2, dim=-1)
        norm = (left.square().sum(dim=1) + 1e-8).sqrt()
        scalar_update, vector_gate, dot_gate = self.update(torch.cat((scalars, norm), dim=-1)).chunk(3, dim=-1)
        scalars = scalars + scalar_update + dot_gate * (left * right).sum(dim=1)
        vectors = vectors + vector_gate[:, None, :] * right
        return scalars, vectors


class PaiNNQM9(nn.Module):
    """PaiNN backbone with an invariant atom-sum molecular readout."""

    def __init__(self, hidden_nf, n_layers, device='cpu'):
        super().__init__()
        if hidden_nf < 1 or n_layers < 1:
            raise ValueError('PaiNN width and depth must be positive')
        self.cutoff = 5.0
        self.register_buffer('frequencies', torch.arange(1, 21, dtype=torch.float32) / self.cutoff)
        self.embedding = nn.Embedding(10, hidden_nf)  # QM9 elements have atomic numbers at most 9.
        self.filters = nn.Linear(self.frequencies.numel(), 3 * hidden_nf * n_layers)
        self.blocks = nn.ModuleList(PaiNNBlock(hidden_nf) for _ in range(n_layers))
        self.node_dec = nn.Sequential(nn.Linear(hidden_nf, hidden_nf), nn.SiLU(), nn.Linear(hidden_nf, hidden_nf))
        self.graph_dec = nn.Sequential(nn.Linear(hidden_nf, hidden_nf), nn.SiLU(), nn.Linear(hidden_nf, 1))
        self.to(device)

    def radius_graph(self, x, atom_indices, edges):
        positions = x[atom_indices]
        receiver, sender = edges
        displacements = positions[sender] - positions[receiver]
        distances = torch.linalg.vector_norm(displacements, dim=-1)
        neighbors = distances < self.cutoff
        return receiver[neighbors], sender[neighbors], distances[neighbors], displacements[neighbors]

    def forward(self, x, atom_indices, atomic_numbers, molecule_ids, edges, batch_size):
        receiver, sender, distances, displacements = self.radius_graph(x, atom_indices, edges)
        directions = displacements / distances.clamp_min(1e-8)[:, None]

        # sinc gives the finite limit of sin(k*pi*r/cutoff)/r at r=0.
        radial = torch.sinc(distances[:, None] * self.frequencies) * (math.pi * self.frequencies)
        envelope = 0.5 * (1 + torch.cos(math.pi * distances / self.cutoff))
        filters = self.filters(radial) * envelope[:, None]

        scalars = self.embedding(atomic_numbers)
        vectors = scalars.new_zeros((len(scalars), 3, scalars.size(-1)))
        for block, edge_filter in zip(self.blocks, filters.chunk(len(self.blocks), dim=-1)):
            scalars, vectors = block(scalars, vectors, receiver, sender, directions, edge_filter)

        atom_outputs = self.node_dec(scalars)
        pooled = atom_outputs.new_zeros((batch_size, atom_outputs.size(-1)))
        return self.graph_dec(pooled.index_add(0, molecule_ids, atom_outputs)).squeeze(-1)
