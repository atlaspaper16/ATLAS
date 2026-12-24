# dir_features.py
"""
Directional extension of ATLAS (Section 3, "Directed graphs").

    T_alpha(.) = alpha * A_in(.) W_in + (1 - alpha) * A_out(.) W_out,   alpha = sigmoid(raw_alpha)

Two branches, each with its own gate and weights:
  - directional NF : inputs A_in X      and A_out X       (label-free, computed once)
  - directional LPF: inputs A_in^k Y0   and A_out^k Y0    (Y0 = TRAIN labels only, per run; k = 1..LPF)

Enabled with --dir: then --NF and --LPF use this operator instead of the undirected one.

A_in / A_out are built from the ORIGINAL (not symmetrized) edge list and row-normalized
(or sym-normalized) separately. The propagated inputs are precomputed once and stored,
so training only indexes rows and applies two linear maps: no message passing per epoch.
The branch outputs are concatenated with the standard ATLAS representation.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalized_sparse(row, col, num_nodes, norm, device, eps=1e-12):
    val = torch.ones(row.numel(), device=device, dtype=torch.float32)
    A = torch.sparse_coo_tensor(torch.stack([row, col]), val, (num_nodes, num_nodes),
                                device=device).coalesce()
    r, c = A.indices()
    v = A.values()
    if norm == "row":
        deg = torch.zeros(num_nodes, device=device).scatter_add_(0, r, v).clamp_min(1.0)
        v = v / (deg[r] + eps)
    else:  # "sym"
        deg_r = torch.zeros(num_nodes, device=device).scatter_add_(0, r, v).clamp_min(1.0)
        deg_c = torch.zeros(num_nodes, device=device).scatter_add_(0, c, v).clamp_min(1.0)
        v = v * deg_r[r].pow(-0.5) * deg_c[c].pow(-0.5)
    return torch.sparse_coo_tensor(A.indices(), v, (num_nodes, num_nodes), device=device).coalesce()


@torch.no_grad()
def build_directed_adjacencies(edge_index, num_nodes, device, norm="row", add_self_loop=False):
    """
    Returns (A_in, A_out), both normalized, from the unsymmetrized edge list.
    Same convention as the rest of this code base: for edge_index = [row, col],
    A_in = Norm(A[row, col]) and A_out = Norm(A[col, row]) (the reverse direction).
    Which one is "in" depends on how the dataset orders its edges; since each
    direction has its own weights and the gate is learned, the naming does not matter.
    """
    if norm not in ("row", "sym"):
        raise ValueError("norm must be 'row' or 'sym'")
    row, col = edge_index.to(device)
    if add_self_loop:
        s = torch.arange(num_nodes, device=device, dtype=row.dtype)
        row, col = torch.cat([row, s]), torch.cat([col, s])
    A_in = _normalized_sparse(row, col, num_nodes, norm, device)
    A_out = _normalized_sparse(col, row, num_nodes, norm, device)
    return A_in, A_out


@torch.no_grad()
def directional_feature_inputs(A_in, A_out, x):
    """Directional NF inputs: (A_in X, A_out X). Label-free, so compute once."""
    x = x.float()
    return torch.sparse.mm(A_in, x), torch.sparse.mm(A_out, x)


@torch.no_grad()
def directional_label_inputs(A_in, A_out, y, train_idx, num_nodes, num_classes, num_hops=2):
    """
    Directional LPF inputs: ([A_in Y0 || ... || A_in^k Y0], [A_out Y0 || ... || A_out^k Y0]),
    hops concatenated like the undirected LPF. Y0 holds one-hot labels of TRAIN nodes only
    (all other rows are zero), so no validation/test label is used.
    """
    if num_hops < 1:
        raise ValueError(f"num_hops must be >= 1, got {num_hops}")
    device = A_in.device
    train_idx = train_idx.to(device=device, dtype=torch.long)
    y = y.to(device)
    if y.dim() == 2 and y.size(1) > 1:                     # multi-label / one-hot
        Y0 = torch.zeros((num_nodes, y.size(1)), device=device)
        Y0[train_idx] = y[train_idx].float()
    else:
        y = y.view(-1).long()
        tr = train_idx[y[train_idx] >= 0]                  # skip unlabeled (-1) nodes
        Y0 = torch.zeros((num_nodes, num_classes), device=device)
        Y0[tr] = F.one_hot(y[tr], num_classes=num_classes).float()

    h_in, h_out = Y0, Y0
    outs_in, outs_out = [], []
    for _ in range(num_hops):
        h_in = torch.sparse.mm(A_in, h_in)
        h_out = torch.sparse.mm(A_out, h_out)
        outs_in.append(h_in)
        outs_out.append(h_out)
    return torch.cat(outs_in, dim=1), torch.cat(outs_out, dim=1)


class DirectionalBranch(nn.Module):
    """
    H[nodes] = alpha * W_in(h_in[nodes]) + (1 - alpha) * W_out(h_out[nodes]),
    alpha = sigmoid(raw_alpha), learned end-to-end with the MLP.
    h_in / h_out are the precomputed propagated inputs (fixed buffers).
    """

    def __init__(self, h_in, h_out, out_dim, init_alpha=0.5, dropout=0.0):
        super().__init__()
        self.register_buffer("h_in", h_in, persistent=False)
        self.register_buffer("h_out", h_out, persistent=False)
        in_dim = h_in.size(1)
        self.W_in = nn.Linear(in_dim, out_dim)
        self.W_out = nn.Linear(in_dim, out_dim)
        self.dropout = dropout
        self.out_dim = out_dim
        a = min(max(float(init_alpha), 1e-4), 1.0 - 1e-4)
        self._raw_init = math.log(a / (1.0 - a))
        self.raw_alpha = nn.Parameter(torch.tensor([self._raw_init]))

    def reset_parameters(self):
        self.W_in.reset_parameters()
        self.W_out.reset_parameters()
        with torch.no_grad():
            self.raw_alpha.fill_(self._raw_init)

    def alpha(self) -> float:
        return float(torch.sigmoid(self.raw_alpha).item())

    def forward(self, nodes):
        nodes = nodes.to(device=self.h_in.device, dtype=torch.long)
        a = torch.sigmoid(self.raw_alpha)
        out_in = self.W_in(self.h_in.index_select(0, nodes))
        out_out = self.W_out(self.h_out.index_select(0, nodes))
        if self.dropout > 0:
            out_in = F.dropout(out_in, p=self.dropout, training=self.training)
            out_out = F.dropout(out_out, p=self.dropout, training=self.training)
        return a * out_in + (1.0 - a) * out_out
