"""
Two MLP heads for ATLAS (choose with --model):
  flat    : MLPWithCommunityEmbedding        - one concatenated input vector,
            Linear -> LayerNorm -> GELU -> Dropout blocks (Section 4 of the paper).
  channel : ChannelMLPWithCommunityEmbedding - per-channel Linear+LayerNorm projections,
            softmax channel-fusion weights and a learned skip connection from X
            (the head used by dirlpf.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPWithCommunityEmbedding(nn.Module):
    """MLP with optional community embeddings.
    - forward(x): returns log-probabilities (log_softmax) for single-label tasks (use with NLLLoss).
    - forward_logits(x): returns raw logits for multi-label tasks (apply sigmoid + BCELoss).
    """
    def __init__(self, input_dim, hidden_dim, out_dim, num_layers, dropout, batch_size):
        super().__init__()
        self.lins = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = dropout
        self.NormLayer = nn.LayerNorm
        self.lins.append(nn.Linear(input_dim, hidden_dim))
        self.norms.append(self.NormLayer(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.lins.append(nn.Linear(hidden_dim, hidden_dim))
            self.norms.append(self.NormLayer(hidden_dim))

        # Output layer (no norm here)
        self.lins.append(nn.Linear(hidden_dim, out_dim))

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'):
                norm.reset_parameters()

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        # Shared trunk for both paths
        for lin, norm in zip(self.lins[:-1], self.norms):
            x = lin(x)
            x = norm(x)
            x = F.gelu(x)
            #x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Raw logits (before sigmoid). Use for multi-label with BCELoss."""
        x = self._trunk(x)
        return self.lins[-1](x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Log-probabilities (log_softmax). Use for single-label with NLLLoss."""
        x = self._trunk(x)
        return F.log_softmax(self.lins[-1](x), dim=-1)


# =============================================================================
# Channel-wise head (from the dirlpf.py experiments), selected with --model channel.
# Code below is the original channel model, unchanged apart from the class name.
# =============================================================================
class ChannelMLPWithCommunityEmbedding(nn.Module):
    """MLP with separate encoding paths for node features, multi-resolution
    community embeddings, and multi-hop LPF features.

    Three additions over the flat-concat baseline, each mapping to a GloGNN
    hyperparameter:

      1. Per-channel projection  (λₖ analog)
         GloGNN learns a scalar λₖ per hop k in β₂ Σ λₖ Âᵏ.
         Here each community resolution and each LPF hop gets its own
         Linear projector, so the trunk sees channel-specific representations
         rather than treating all dimensions equally.

      2. Learnable channel-fusion weights  (also λₖ analog, soft-attention)
         A softmax over n_channels scalar weights produces a weighted sum
         of the projected channels before concatenation, mimicking GloGNN's
         ability to up- or down-weight each structural scale.

      3. Skip connection from raw X  (γ analog)
         GloGNN keeps H⁽ˡ⁺¹⁾ = (1−γ)Z*H⁽ˡ⁾ + γH⁽⁰⁾, anchoring every
         layer to the initial feature embedding.  Here a learned scalar
         γ ∈ (0,1) blends the trunk output with a direct linear projection
         of X, preventing community/LPF noise from overwriting clean
         attribute signal.

    Interface
    ---------
    forward(x_node, community_feats, lpf_feats)
        x_node          : Tensor [N, D]           – raw node features X
        community_feats : list of Tensor [N, kᵧdc] – one per resolution γ
        lpf_feats       : list of Tensor [N, C]    – one per LPF hop h
        returns log-softmax probabilities (single-label, use NLLLoss)

    forward_logits(x_node, community_feats, lpf_feats)
        returns raw logits (multi-label, use BCEWithLogitsLoss)

    Backward-compatible flat path
    -----------------------------
    If community_feats=[] and lpf_feats=[], the model reduces to the
    original flat MLP (community_proj degenerates, skip still active).
    Pass x_node as the full pre-concatenated tensor in that case and
    set node_feat_dim = input_dim.
    """

    def __init__(
        self,
        node_feat_dim: int,          # dim of raw X
        community_dims: list,        # [kᵧ₁·dc, kᵧ₂·dc, ...] per resolution
        lpf_dims: list,              # [C, C, ...] per LPF hop (usually all = num_classes)
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float,
        channel_hidden: int = 64,    # projection dim for each channel
    ):
        super().__init__()
        self.dropout       = dropout
        self.NormLayer     = nn.LayerNorm
        self.channel_hidden = channel_hidden

        # ── 1. Per-channel projectors (λₖ analog) ─────────────────────────
        self.x_proj = nn.Sequential(
            nn.Linear(node_feat_dim, channel_hidden),
            nn.LayerNorm(channel_hidden),
        )

        # One projector per community resolution
        self.comm_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(d, channel_hidden), nn.LayerNorm(channel_hidden))
            for d in community_dims
        ])

        # One projector per LPF hop
        self.lpf_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(d, channel_hidden), nn.LayerNorm(channel_hidden))
            for d in lpf_dims
        ])

        # ── 2. Learnable channel-fusion weights (soft λₖ) ─────────────────
        n_channels = 1 + len(community_dims) + len(lpf_dims)
        self.n_channels = n_channels
        # Raw logits; softmax applied at forward time
        self.channel_logits = nn.Parameter(torch.zeros(n_channels))

        # ── 3. Skip connection (γ analog) ─────────────────────────────────
        self.skip_proj   = nn.Linear(node_feat_dim, hidden_dim)
        # Raw scalar; sigmoid applied at forward time → γ ∈ (0,1)
        # Init at -0.85 ≈ sigmoid⁻¹(0.3) so γ starts at ~0.3
        self.skip_logit  = nn.Parameter(torch.tensor(-0.85))

        # ── MLP trunk ─────────────────────────────────────────────────────
        # Input: concatenated projected channels [N, n_channels * channel_hidden]
        trunk_in = n_channels * channel_hidden

        self.lins  = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.lins.append(nn.Linear(trunk_in, hidden_dim))
        self.norms.append(self.NormLayer(hidden_dim))

        for _ in range(num_layers - 2):
            self.lins.append(nn.Linear(hidden_dim, hidden_dim))
            self.norms.append(self.NormLayer(hidden_dim))

        # Output layer (no norm)
        self.lins.append(nn.Linear(hidden_dim, out_dim))

    # ── Utilities ────────────────────────────────────────────────────────────

    def reset_parameters(self):
        # x_proj
        self.x_proj[0].reset_parameters()
        if hasattr(self.x_proj[1], 'reset_parameters'):
            self.x_proj[1].reset_parameters()
        # community projectors
        for seq in self.comm_projs:
            seq[0].reset_parameters()
            if hasattr(seq[1], 'reset_parameters'):
                seq[1].reset_parameters()
        # LPF projectors
        for seq in self.lpf_projs:
            seq[0].reset_parameters()
            if hasattr(seq[1], 'reset_parameters'):
                seq[1].reset_parameters()
        # channel fusion weights → uniform init
        nn.init.zeros_(self.channel_logits)
        # skip
        self.skip_proj.reset_parameters()
        nn.init.constant_(self.skip_logit, -0.85)
        # trunk
        for lin in self.lins:
            lin.reset_parameters()
        for norm in self.norms:
            if hasattr(norm, 'reset_parameters'):
                norm.reset_parameters()

    # ── Internal building blocks ──────────────────────────────────────────────

    def _encode_channels(
        self,
        x_node: torch.Tensor,
        community_feats: list,
        lpf_feats: list,
    ) -> torch.Tensor:
        """
        Project each channel to channel_hidden, weight with softmax λ,
        return flat concatenation [N, n_channels * channel_hidden].

        The flat concat (not weighted sum) preserves full per-channel
        information for the trunk; the weighted sum is an additional
        residual added before the trunk to bias the first linear layer
        toward informative channels.
        """
        # Project each channel
        projected = []
        projected.append(self.x_proj(x_node))                         # [N, ch]

        for proj, cf in zip(self.comm_projs, community_feats):
            projected.append(proj(cf))                                 # [N, ch]

        for proj, lf in zip(self.lpf_projs, lpf_feats):
            projected.append(proj(lf))                                 # [N, ch]

        # Stack → [N, n_channels, channel_hidden]
        stacked = torch.stack(projected, dim=1)

        # Softmax channel weights → [n_channels]  (λₖ soft-attention)
        w = F.softmax(self.channel_logits, dim=0)

        # Weighted residual: [N, channel_hidden]
        weighted_residual = (stacked * w.unsqueeze(0).unsqueeze(-1)).sum(dim=1)

        # Flat concat of all channels: [N, n_channels * channel_hidden]
        flat = stacked.view(stacked.shape[0], -1)

        # Add weighted residual to the first channel slot so the trunk
        # has both the fused signal and the individual channels
        flat = flat + weighted_residual.repeat(1, self.n_channels)

        return flat

    def _trunk(self, x: torch.Tensor) -> torch.Tensor:
        """Shared MLP trunk (all layers except the final classifier)."""
        for lin, norm in zip(self.lins[:-1], self.norms):
            x = lin(x)
            x = norm(x)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def _forward_shared(
        self,
        x_node: torch.Tensor,
        community_feats: list,
        lpf_feats: list,
    ) -> torch.Tensor:
        """Compute logits common to both forward paths."""

        # ── Channel encoding ──────────────────────────────────────────────
        fused = self._encode_channels(x_node, community_feats, lpf_feats)

        # ── Trunk ─────────────────────────────────────────────────────────
        h_trunk = self._trunk(fused)                        # [N, hidden_dim]

        # ── Skip connection (γ analog) ────────────────────────────────────
        # γ ∈ (0,1) blends trunk output with direct feature projection
        # h = (1−γ)·h_trunk + γ·skip_proj(X)
        gamma  = torch.sigmoid(self.skip_logit)             # scalar
        h_skip = self.skip_proj(x_node)                     # [N, hidden_dim]
        h = (1.0 - gamma) * h_trunk + gamma * h_skip

        return self.lins[-1](h)                             # [N, out_dim]

    # ── Public forward methods ────────────────────────────────────────────────

    def forward(
        self,
        x_node: torch.Tensor,
        community_feats: list = None,
        lpf_feats: list = None,
    ) -> torch.Tensor:
        """
        Log-probabilities (log_softmax). Use with NLLLoss for single-label tasks.

        Parameters
        ----------
        x_node          : [N, D]          raw node features
        community_feats : list[[N, kᵧ·dc]] one tensor per Louvain resolution
        lpf_feats       : list[[N, C]]     one tensor per LPF hop
        """
        community_feats = community_feats or []
        lpf_feats       = lpf_feats       or []
        logits = self._forward_shared(x_node, community_feats, lpf_feats)
        return F.log_softmax(logits, dim=-1)

    def forward_logits(
        self,
        x_node: torch.Tensor,
        community_feats: list = None,
        lpf_feats: list = None,
    ) -> torch.Tensor:
        """
        Raw logits (before sigmoid). Use with BCEWithLogitsLoss for multi-label tasks.
        """
        community_feats = community_feats or []
        lpf_feats       = lpf_feats       or []
        return self._forward_shared(x_node, community_feats, lpf_feats)

    def channel_weights(self) -> torch.Tensor:
        """
        Returns the current softmax channel weights for interpretability.
        Index 0 = node features X
        Indices 1..|comm| = community resolutions in order
        Indices |comm|+1.. = LPF hops in order
        """
        return F.softmax(self.channel_logits, dim=0).detach()

    def skip_gamma(self) -> float:
        """Returns current γ (skip connection strength) as a Python float."""
        return torch.sigmoid(self.skip_logit).item()
