"""QM9 scalar readout for the optional GotenNet backbone."""

import torch
from torch import nn


class GotenNetQM9(nn.Module):
    def __init__(self, hidden_nf, n_layers, device='cpu'):
        super().__init__()
        if hidden_nf < 8 or hidden_nf % 8 or n_layers < 1:
            raise ValueError('GotenNet requires a positive depth and a width divisible by 8 attention heads')
        try:
            from gotennet import GotenNet
            from gotennet.models.components.layers import CosineCutoff
        except ImportError as error:
            raise ImportError('--model gotennet needs gotennet==1.1.2 and its dependencies. See the README.') from error

        self.cutoff = 5.0
        self.backbone = GotenNet(
            n_atom_basis=hidden_nf, n_interactions=n_layers, cutoff_fn=CosineCutoff(self.cutoff),
            max_z=10, n_rbf=64, num_heads=8, lmax=2, attn_dropout=0.1,
            scale_edge=False, sep_dir=True, sep_tensor=True,
        )
        self.node_dec = nn.Sequential(nn.Linear(hidden_nf, hidden_nf), nn.SiLU(), nn.Linear(hidden_nf, hidden_nf))
        self.graph_dec = nn.Sequential(nn.Linear(hidden_nf, hidden_nf), nn.SiLU(), nn.Linear(hidden_nf, 1))
        self.to(device)

    def forward(self, x, atom_indices, atomic_numbers, molecule_ids, edges, batch_size):
        positions = x[atom_indices]
        receiver, sender = edges
        displacements = positions[sender] - positions[receiver]
        distances = torch.linalg.vector_norm(displacements, dim=-1)
        neighbors = (distances < self.cutoff) & (distances > 0)
        # The upstream QM9 graph includes one self-loop per atom with zero displacement.
        atoms = torch.arange(len(positions), device=x.device)
        edge_index = torch.stack((torch.cat((sender[neighbors], atoms)), torch.cat((receiver[neighbors], atoms))))
        distances = torch.cat((distances[neighbors], distances.new_zeros(len(atoms))))
        displacements = torch.cat((displacements[neighbors], positions.new_zeros((len(atoms), 3))))
        scalars, _ = self.backbone(atomic_numbers, edge_index, distances, displacements)
        atom_outputs = self.node_dec(scalars)
        pooled = atom_outputs.new_zeros((batch_size, atom_outputs.size(-1)))
        return self.graph_dec(pooled.index_add(0, molecule_ids, atom_outputs)).squeeze(-1)
