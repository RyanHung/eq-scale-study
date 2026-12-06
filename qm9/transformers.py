"""Transformer models for QM9 that share the GNN models' inputs and readout.

Every model here takes the same forward arguments as ``qm9.models.QM9GNN``: flattened
atom features ``h0`` and centered positions ``x`` with ``n_nodes`` padded atoms per
molecule, plus a node mask. They ignore the dense edge list because attention already
connects every pair of atoms. Each atom is one token, and the molecule's prediction is
the masked sum of per-atom outputs, as in the GNNs.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _readout(hidden_nf, in_features, act_fn):
    node_dec = nn.Sequential(nn.Linear(in_features, hidden_nf), act_fn, nn.Linear(hidden_nf, hidden_nf))
    graph_dec = nn.Sequential(nn.Linear(hidden_nf, hidden_nf), act_fn, nn.Linear(hidden_nf, 1))
    return node_dec, graph_dec


def _pool(node_dec, graph_dec, h, node_mask):
    """Decode each atom, zero the padding, sum over atoms, and decode the molecule."""
    h = node_dec(h) * node_mask
    return graph_dec(h.sum(dim=1)).squeeze(-1)


class TransformerBlock(nn.Module):
    """Pre-norm self-attention block. Padded atoms are masked as keys."""

    def __init__(self, hidden_nf, n_heads, ffn_mult=4):
        super().__init__()
        self.n_heads = n_heads
        self.norm_attention = nn.LayerNorm(hidden_nf)
        self.qkv = nn.Linear(hidden_nf, 3 * hidden_nf)
        self.attention_out = nn.Linear(hidden_nf, hidden_nf)
        self.norm_mlp = nn.LayerNorm(hidden_nf)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_nf, ffn_mult * hidden_nf), nn.GELU(), nn.Linear(ffn_mult * hidden_nf, hidden_nf),
        )

    def forward(self, h, key_mask):
        batch_size, atoms, width = h.shape
        qkv = self.qkv(self.norm_attention(h)).view(batch_size, atoms, 3, self.n_heads, width // self.n_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        # key_mask is (batch, 1, 1, atoms) with True for real atoms. Every query, including
        # a padded one, sees at least one real atom, so no attention row is empty.
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=key_mask)
        h = h + self.attention_out(attended.transpose(1, 2).reshape(batch_size, atoms, width))
        return h + self.mlp(self.norm_mlp(h))


class RawTransformer(nn.Module):
    """Non-equivariant transformer. Tokens are atom features joined with centered xyz.

    Orientation enters only through the absolute coordinates, so the model has to learn
    any rotation invariance from data, like ``NonEquivGNN``.
    """

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu', n_layers=4, n_heads=8,
                 act_fn=nn.SiLU(), **unused):
        super().__init__()
        if hidden_nf % n_heads:
            raise ValueError(f'hidden width {hidden_nf} must be divisible by {n_heads} heads')
        self.in_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.n_layers = n_layers
        self.embedding = nn.Linear(in_node_nf + 3, hidden_nf)
        self.blocks = nn.ModuleList(TransformerBlock(hidden_nf, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(hidden_nf)
        self.node_dec, self.graph_dec = _readout(hidden_nf, hidden_nf, act_fn)
        self.to(device)

    def forward(self, h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes):
        h = self.embedding(torch.cat((h0, x), dim=-1)).view(-1, n_nodes, self.hidden_nf)
        node_mask = node_mask.view(-1, n_nodes, 1)
        key_mask = node_mask.view(-1, 1, 1, n_nodes).bool()
        for block in self.blocks:
            h = block(h, key_mask)
        return _pool(self.node_dec, self.graph_dec, self.norm(h), node_mask)


def _provide_xformers_names():
    """Let GATr import without a compatible xformers.

    GATr imports ``AttentionBias`` and ``memory_efficient_attention`` from
    ``xformers.ops`` when it loads, but it calls xformers only for xformers mask
    objects. ``GATrQM9`` passes a torch tensor mask, so GATr uses
    ``torch.nn.functional.scaled_dot_product_attention``. Recent xformers releases
    no longer export ``AttentionBias`` there, and xformers may not install at all.
    In either case, add placeholders for the missing names.
    """
    import sys
    import types

    try:
        import xformers.ops as ops
    except ImportError:
        package = sys.modules.get('xformers') or types.ModuleType('xformers')
        ops = types.ModuleType('xformers.ops')
        package.ops = ops
        sys.modules['xformers'] = package
        sys.modules['xformers.ops'] = ops
    if not hasattr(ops, 'AttentionBias'):
        try:
            from xformers.ops.fmha.attn_bias import AttentionBias
        except ImportError:
            class AttentionBias:
                """Placeholder: no mask is ever an instance, so GATr uses torch attention."""
        ops.AttentionBias = AttentionBias
    if not hasattr(ops, 'memory_efficient_attention'):
        def memory_efficient_attention(*args, **kwargs):
            raise RuntimeError('xformers attention is unavailable; GATrQM9 uses torch attention')
        ops.memory_efficient_attention = memory_efficient_attention


class GATrQM9(nn.Module):
    """E(3)-equivariant Geometric Algebra Transformer (Brehmer et al., 2023) for QM9.

    Each atom's centered position is embedded as a projective point, one multivector
    channel, and its atom features enter as scalar channels. The output scalar channels
    and the scalar part of the output multivector are invariant, and they feed the same
    readout as the other models.

    Requires the ``gatr`` package, imported here so other models work without it.
    """

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu', n_layers=4, n_heads=8,
                 act_fn=nn.SiLU(), **unused):
        super().__init__()
        _provide_xformers_names()
        try:
            from gatr import GATr, MLPConfig, SelfAttentionConfig
        except ImportError as error:
            raise ImportError('--model gatr needs the gatr package. See the README for installation.') from error
        if hidden_nf % 8:
            raise ValueError('GATr hidden width must be divisible by 8')
        self.in_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.n_layers = n_layers
        # Each multivector channel has 16 components, so nf // 8 multivector channels hold
        # twice as many numbers per atom as nf scalar channels.
        self.gatr = GATr(
            in_mv_channels=1, out_mv_channels=1, hidden_mv_channels=hidden_nf // 8,
            in_s_channels=in_node_nf, out_s_channels=hidden_nf, hidden_s_channels=hidden_nf,
            attention=SelfAttentionConfig(num_heads=n_heads), mlp=MLPConfig(), num_blocks=n_layers,
        )
        self.node_dec, self.graph_dec = _readout(hidden_nf, hidden_nf + 1, act_fn)
        self.to(device)

    def forward(self, h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes):
        from gatr.interface import embed_point, extract_scalar

        multivectors = embed_point(x.view(-1, n_nodes, 1, 3))
        scalars = h0.view(-1, n_nodes, self.in_node_nf)
        node_mask = node_mask.view(-1, n_nodes, 1)
        real = node_mask.view(-1, 1, 1, n_nodes).bool()
        attention_mask = real.expand(-1, 1, n_nodes, n_nodes).contiguous()
        # Positions are centered, so the mean real atom is the origin. Using its embedding
        # as the join reference keeps padded atoms out of the reference.
        reference = embed_point(torch.zeros(3, device=x.device, dtype=x.dtype))
        out_mv, out_s = self.gatr(multivectors, scalars=scalars, attention_mask=attention_mask,
                                  join_reference=reference)
        h = torch.cat((out_s, extract_scalar(out_mv[..., 0, :])), dim=-1)
        return _pool(self.node_dec, self.graph_dec, h, node_mask)
