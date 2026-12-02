"""Rigid transformations for padded batches of molecular coordinates."""

import torch


def center(positions, atom_mask):
    """Center real atoms in each molecule and zero its padding."""
    real = atom_mask.unsqueeze(-1)
    positions = positions.masked_fill(~real, 0)
    centroid = positions.sum(dim=1, keepdim=True) / real.sum(dim=1, keepdim=True).clamp_min(1)
    return (positions - centroid).masked_fill(~real, 0)


def random_rotate(positions, *, reflections=False, generator=None):
    """Apply an independent Haar rotation to each molecule using unit quaternions.

    Pass a CPU generator for a reproducible stream on either CPU or CUDA.
    """
    quaternions = torch.randn(
        (positions.shape[0], 4), dtype=positions.dtype, generator=generator, device='cpu'
    )
    quaternions = torch.nn.functional.normalize(quaternions, dim=-1).to(positions.device)
    scalar = quaternions[:, None, :1]
    vector = quaternions[:, None, 1:].expand_as(positions)
    cross = torch.cross(vector, positions, dim=-1)
    rotated = positions + 2 * (scalar * cross + torch.cross(vector, cross, dim=-1))
    if reflections:
        sign = 2 * torch.randint(2, (positions.shape[0], 1, 1), generator=generator, device='cpu') - 1
        rotated = rotated * sign.to(positions.device)
    return rotated
