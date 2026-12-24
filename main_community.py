# main_community.py
import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from parse import parser_add_main_args
from community_features import generate_louvain_embeddings
from dataset import load_dataset
from data_utils import *
from model_community import MLPWithCommunityEmbedding,  ChannelMLPWithCommunityEmbedding
from logger import Logger, save_result
from dir_features import (build_directed_adjacencies, directional_feature_inputs,
                          directional_label_inputs, DirectionalBranch)
import os
import gc
import torch
import random



def _cuda_cleanup(local_ns: dict):
    """Delete common CUDA-heavy refs, then flush allocator."""
    # Explicitly drop likely big objects if they exist
    for name in (
        "model", "optimizer", "scheduler", "scaler",
        "community_embeddings", "E", "x_all", "x_all_full",
        "logits_all", "out", "loss", "batch", "y_pred",
        "dir_branches", "b", "h_in", "h_out", "lpf_hops", "y_lp", "probe", "nf_in", "x_attr_nf",
        "train_loader", "val_loader", "test_loader",
    ):
        if name in local_ns:
            try:
                del local_ns[name]
            except Exception:
                pass

    # Finish any outstanding kernels
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Drop Python refs and return unused blocks to the driver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

# -------------------------------
# Repro
# -------------------------------
def fix_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# -------------------------------
# Feature assembly per batch of node IDs
# -------------------------------
def load_features_for_nodes(batch_nodes: torch.Tensor,
                            x_base: torch.Tensor,
                            community_embeddings,
                            all_community_ids,
                            comm_keep_per_layer=None,
                            dir_branches=None,
                            lpf_hops=None,
                            channel=False):
    """
    Gather base features for `batch_nodes` and (if present) concat
    Louvain community embeddings across all resolutions, then the
    directional branch outputs (if any).

    If `comm_keep_per_layer` is given (ATLAS-FR), it is a list with one 1D LongTensor
    per embedding layer, listing the embedding dims to keep for that layer.
    `dir_branches` is a list of DirectionalBranch modules (directional NF / LPF).

    flat    (channel=False): returns one tensor [B, D_total]. LPF is already inside x_base.
    channel (channel=True) : returns (x_node, comm_feats, lpf_feats) for the channel head:
        x_node     = x_base[batch] (attributes, + NF if enabled; no LPF)
        comm_feats = one tensor per community resolution (+ directional NF branch)
        lpf_feats  = one tensor per LPF hop (from `lpf_hops`) (+ directional LPF branch)
    """
    batch_nodes = batch_nodes.to(torch.long)
    x = x_base[batch_nodes]

    emb_list = []
    if community_embeddings is not None:
        for i, (emb_layer, comm_ids) in enumerate(zip(community_embeddings, all_community_ids)):
            batch_comm_ids = comm_ids[batch_nodes]     # already on device
            emb = emb_layer(batch_comm_ids)            # embedding lookup on device
            if comm_keep_per_layer is not None and comm_keep_per_layer[i] is not None:
                keep_idx = comm_keep_per_layer[i].to(device=emb.device, dtype=torch.long)
                emb = emb.index_select(1, keep_idx) if keep_idx.numel() > 0 else emb[:, :0]
            emb_list.append(emb)

    if channel:
        comm_feats = [e for e in emb_list if e.size(1) > 0]   # a layer with 0 kept dims is dropped
        lpf_feats = [Y[batch_nodes] for Y in (lpf_hops or [])]
        for branch in (dir_branches or []):
            (lpf_feats if getattr(branch, "kind", "nf") == "lpf" else comm_feats).append(branch(batch_nodes))
        return x, comm_feats, lpf_feats

    for branch in (dir_branches or []):
        emb_list.append(branch(batch_nodes))       # [B, d], trained end-to-end

    if emb_list:
        emb = torch.cat(emb_list, dim=1)
        x = torch.cat([x, emb], dim=1)
    return x



# -------------------------------
# Torch micro-F1 for multilabel (no CPU copies)
# -------------------------------
def torch_micro_f1(y_true_bin: torch.Tensor, y_hat_bin: torch.Tensor) -> float:
    # y_* are {0,1} tensors on device
    tp = (y_hat_bin & y_true_bin).sum().item()
    fp = (y_hat_bin & (~y_true_bin.bool())).sum().item()
    fn = ((~y_hat_bin.bool()) & y_true_bin).sum().item()
    denom = (2 * tp + fp + fn)
    return float((2 * tp) / denom) if denom > 0 else 0.0


# -------------------------------
# Build full-batch features once (outside eval timer)
# -------------------------------
def build_full_features(data, x_base, community_embeddings, all_community_ids, device,
                        comm_keep_per_layer=None, dir_branches=None, lpf_hops=None, channel=False):
    all_nodes = torch.arange(data.num_nodes, device=device, dtype=torch.long)
    return load_features_for_nodes(all_nodes, x_base, community_embeddings, all_community_ids,
                                   comm_keep_per_layer, dir_branches, lpf_hops, channel)


def _run_model(model, feats, logits=False):
    """flat: feats is one tensor; channel: feats is (x_node, comm_feats, lpf_feats)."""
    if isinstance(feats, tuple):
        return model.forward_logits(*feats) if logits else model(*feats)
    return model.forward_logits(feats) if logits else model(feats)


def _set_branch_mode(dir_branches, training: bool):
    for b in (dir_branches or []):
        b.train(training)


# -------------------------------
# ATLAS-FR: training-only ANOVA F-score feature reduction
# -------------------------------
def _to_class_ids(y: torch.Tensor) -> torch.Tensor:
    if y.dim() == 2 and y.size(1) > 1:
        return y.argmax(dim=1)
    if y.dim() == 2 and y.size(1) == 1:
        return y.squeeze(1).long()
    return y.long()


@torch.no_grad()
def anova_f_scores(x_tr: torch.Tensor, y_tr: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-dimension one-way ANOVA F-score. x_tr: [Nt, D], y_tr: [Nt] class ids >= 0."""
    x_tr = x_tr.float()
    Nt, D = x_tr.shape
    num_classes = int(y_tr.max().item()) + 1

    mu = x_tr.mean(dim=0)
    ss_between = torch.zeros(D, device=x_tr.device)
    ss_within = torch.zeros(D, device=x_tr.device)
    for c in range(num_classes):
        mask = (y_tr == c)
        nc = int(mask.sum().item())
        if nc <= 1:
            continue
        xc = x_tr[mask]
        muc = xc.mean(dim=0)
        ss_between += nc * (muc - mu).pow(2)
        ss_within += (xc - muc).pow(2).sum(dim=0)

    df_between = max(num_classes - 1, 1)
    df_within = max(Nt - num_classes, 1)
    return (ss_between / (df_between + eps)) / (ss_within / (df_within + eps) + eps)


def _train_ids_and_labels(y: torch.Tensor, train_idx: torch.Tensor, device):
    """TRAIN nodes only, dropping unlabeled (-1) nodes."""
    train_idx = train_idx.to(device=device, dtype=torch.long)
    y_ids = _to_class_ids(y.to(device))
    y_tr = y_ids[train_idx]
    keep = y_tr >= 0
    return train_idx[keep], y_tr[keep]


@torch.no_grad()
def select_topk_node_features_by_fscore(x: torch.Tensor, y: torch.Tensor, train_idx: torch.Tensor,
                                        keep_ratio: float = 0.8):
    """Keep the top `keep_ratio` fraction of the columns of x, scored on TRAIN nodes only.
    Returns (x[:, kept], kept_idx, scores)."""
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("keep_ratio must be in (0, 1].")
    tr, y_tr = _train_ids_and_labels(y, train_idx, x.device)
    scores = anova_f_scores(x[tr], y_tr)
    K = max(1, int(round(x.size(1) * keep_ratio)))
    feat_idx = torch.topk(scores, k=K, largest=True).indices.sort().values
    return x[:, feat_idx], feat_idx, scores


@torch.no_grad()
def select_topk_community_dims_by_fscore(community_embeddings, all_community_ids, y: torch.Tensor,
                                         train_idx: torch.Tensor, keep_ratio: float = 0.8):
    """Keep the top `keep_ratio` fraction of the concatenated community-embedding dims,
    scored on TRAIN nodes only. Returns (keep_per_layer, keep_global, scores)."""
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("keep_ratio must be in (0, 1].")
    device = all_community_ids[0].device
    tr, y_tr = _train_ids_and_labels(y, train_idx, device)

    parts, dims = [], []
    for emb_layer, comm_ids in zip(community_embeddings, all_community_ids):
        part = emb_layer(comm_ids.to(device=device, dtype=torch.long)[tr])  # TRAIN only
        parts.append(part)
        dims.append(part.size(1))
    X_tr = torch.cat(parts, dim=1)

    scores = anova_f_scores(X_tr, y_tr)
    K = max(1, int(round(X_tr.size(1) * keep_ratio)))
    keep_global = torch.topk(scores, k=K, largest=True).indices.sort().values

    keep_per_layer, start = [], 0
    for d in dims:
        end = start + d
        sel = keep_global[(keep_global >= start) & (keep_global < end)] - start
        keep_per_layer.append(sel.to(torch.long))
        start = end
    return keep_per_layer, keep_global, scores


# -------------------------------
# TRAIN
# -------------------------------
def train(model, data, community_embeddings, all_community_ids, train_idx, optimizer, criterion, bce_loss, batch_size=8192,
          comm_keep_per_layer=None, dir_branches=None, lpf_hops=None, channel=False):
    model.train()
    _set_branch_mode(dir_branches, True)
    total_loss = 0.0
    perm = torch.randperm(train_idx.size(0), device=train_idx.device)

    device = next(model.parameters()).device
    x_base = data.graph['node_feat'].to(device)

    for i in range(0, train_idx.size(0), batch_size):
        optimizer.zero_grad()
        batch_nodes = train_idx[perm[i:i + batch_size]]
        x_batch = load_features_for_nodes(batch_nodes, x_base, community_embeddings, all_community_ids,
                                          comm_keep_per_layer, dir_branches, lpf_hops, channel)

        # BCE path expects raw logits; NLL path expects log-probs
        if bce_loss:
            logits = _run_model(model, x_batch, logits=True)     # logits [B, C]
            out = torch.sigmoid(logits)
            target = data.label[batch_nodes].float()
        else:
            out = _run_model(model, x_batch)                    # log-probs [B, C]
            target = data.label[batch_nodes]
            if target.dim() == 2 and target.size(1) > 1:
                target = target.argmax(dim=1)
            elif target.dim() == 2 and target.size(1) == 1:
                target = target.squeeze(1)
            target = target.long()

        loss = criterion(out, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch_nodes.size(0)

    return total_loss / train_idx.size(0)


@torch.no_grad()
def evaluate_batch_forward(
    model,
    data,
    split_idx,
    args,
    criterion,
    community_embeddings,
    all_community_ids,
    batch_size: int,
    bce_loss: bool,
    comm_keep_per_layer=None,
    dir_branches=None,
    lpf_hops=None,
    channel=False,
):
    model.eval()
    _set_branch_mode(dir_branches, False)
    device = next(model.parameters()).device
    x_base = data.graph['node_feat'].to(device)
    y_true = data.label

    multilabel = (y_true.dim() == 2 and y_true.size(1) > 1 and y_true.max() <= 1)

    def split_metric(nodes: torch.Tensor) -> float:
        vals = []
        for i in range(0, nodes.numel(), batch_size):
            bnodes = nodes[i:i+batch_size]
            x_b = load_features_for_nodes(bnodes, x_base, community_embeddings, all_community_ids, comm_keep_per_layer, dir_branches, lpf_hops, channel)
            out = _run_model(model, x_b, logits=True).float() if bce_loss else _run_model(model, x_b)
            y_b = y_true[bnodes]

            if multilabel:
                if args.metric in ('f1', 'rocauc'):
                    probs = torch.sigmoid(out)
                    y_hat = (probs >= 0.5).to(torch.int8)
                    vals.append(torch_micro_f1(y_b.to(torch.int8), y_hat))
                else:
                    probs = torch.sigmoid(out)
                    y_hat = (probs >= 0.5)
                    vals.append(float((y_hat == (y_b > 0.5)).all(dim=1).float().mean().item()))
            else:
                if args.metric == 'acc':
                    vals.append(float(eval_acc(y_b.unsqueeze(1) if y_b.dim()==1 else y_b, out)))
                elif args.metric == 'f1':
                    vals.append(float(eval_f1(y_b.unsqueeze(1) if y_b.dim()==1 else y_b, out)))
                else:
                    vals.append(float(eval_rocauc(y_b.unsqueeze(1) if y_b.dim()==1 else y_b, out)))
        return sum(vals) / max(len(vals), 1)

    results = {split: split_metric(split_idx[split]) for split in ['train', 'valid', 'test']}

    # Batched validation loss
    val_nodes = split_idx['valid']
    val_losses = []
    for i in range(0, val_nodes.numel(), batch_size):
        bnodes = val_nodes[i:i+batch_size]
        x_b = load_features_for_nodes(bnodes, x_base, community_embeddings, all_community_ids, comm_keep_per_layer, dir_branches, lpf_hops, channel)
        y_b = y_true[bnodes]
        if bce_loss:
            logits_b = _run_model(model, x_b, logits=True).float()
            val_losses.append(criterion(torch.sigmoid(logits_b), y_b.float()).item())
        else:
            logprobs_b = _run_model(model, x_b)
            if y_b.dim() == 2 and y_b.size(1) > 1:
                labels_ce = y_b.argmax(dim=1).long()
            elif y_b.dim() == 2 and y_b.size(1) == 1:
                labels_ce = y_b.squeeze(1).long()
            else:
                labels_ce = y_b.long()
            val_losses.append(nn.NLLLoss(ignore_index=-1)(logprobs_b, labels_ce).item())

    val_loss = sum(val_losses) / max(len(val_losses), 1)
    return results['train'], results['valid'], results['test'], val_loss, None




# -------------------------------
# EVALUATE (true full-batch; timer only measures forward)
# -------------------------------
@torch.no_grad()
def evaluate_fullbatch_forward(model, data, split_idx, args, criterion, x_all, bce_loss):
    """
    Forward-only, true full-batch inference:
      - x_all is prebuilt [X‖E] for ALL nodes (built outside the timer)
      - Single forward over ALL nodes
      - Metrics per split by indexing logits
    """
    model.eval()
    y_true = data.label
    

    logits_all = _run_model(model, x_all, logits=True) if bce_loss else _run_model(model, x_all)
   # Single forward over ALL nodes (use autocast on CUDA for speed)
    """
    if torch.cuda.is_available():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits_all = _run_model(model, x_all, logits=True) if bce_loss else _run_model(model, x_all)
    """
    # Ensure FP32 for BCE path to avoid Half/Float mismatch
    if bce_loss:
        logits_all = logits_all.float()
    else:
        logits_all = _run_model(model, x_all, logits=True) if bce_loss else _run_model(model, x_all)

    # Ensure FP32 for BCE path to avoid Half/Float mismatch
    if bce_loss:
        logits_all = logits_all.float()
    # Detect multilabel
    multilabel = (y_true.dim() == 2 and y_true.size(1) > 1 and y_true.max() <= 1)

    results = {}
    for split in ['train', 'valid', 'test']:
        nodes = split_idx[split]
        out = logits_all[nodes]
        y  = y_true[nodes]

        if multilabel:
            # F1 / ROC-AUC / exact-match for multilabel
            if args.metric == 'f1':
                probs = torch.sigmoid(out.float())
                y_hat = (probs >= 0.5).to(torch.int8)
                y_bin = y.to(torch.int8)
                metric_val = torch_micro_f1(y_bin, y_hat)
            elif args.metric == 'rocauc':
                # Optional: simple, per-class AUC with torchmetrics would be better;
                # kept minimal here—fallback to exact-match if AUC is requested without sklearn.
                probs = torch.sigmoid(out.float())
                y_hat = (probs >= 0.5).to(torch.int8)
                y_bin = y.to(torch.int8)
                metric_val = torch_micro_f1(y_bin, y_hat)  # safe fallback
            else:  # 'acc' → exact-match (subset) accuracy
                probs = torch.sigmoid(out.float())
                y_hat = (probs >= 0.5)
                metric_val = float((y_hat == (y > 0.5)).all(dim=1).float().mean().item())
        else:
            # Single-label: reuse your helpers (y is long / 1D or one-hot)
            if args.metric == 'acc':
                metric_val = float(eval_acc(y.unsqueeze(1) if y.dim() == 1 else y, out))
            elif args.metric == 'f1':
                metric_val = float(eval_f1(y.unsqueeze(1) if y.dim() == 1 else y, out))
            else:
                metric_val = float(eval_rocauc(y.unsqueeze(1) if y.dim() == 1 else y, out))

        results[split] = metric_val

    # Validation loss (computed on full-batch logits)
    val_idx = split_idx['valid']
    val_logits = logits_all[val_idx]
    val_labels = y_true[val_idx]
    if bce_loss:
        val_loss = criterion(torch.sigmoid(val_logits.float()), val_labels.float())
    else:
        if val_labels.dim() == 2 and val_labels.size(1) > 1:
            labels_ce = val_labels.argmax(dim=1).long()
        elif val_labels.dim() == 2 and val_labels.size(1) == 1:
            labels_ce = val_labels.squeeze(1).long()
        else:
            labels_ce = val_labels.long()
        val_loss = nn.NLLLoss(ignore_index=-1)(val_logits, labels_ce)

    return results['train'], results['valid'], results['test'], float(val_loss.item()), logits_all





@torch.no_grad()
def label_propagate_train(
    data,
    y,                      # (N,) class ids OR (N,C) soft/one-hot
    train_idx,              # indices of train nodes
    device,
    num_hops: int = 1,
    num_classes: int = None,
    normalize: bool = True,
    make_undirected: bool = True,
    return_concat: bool = True,  
    eps: float = 1e-12,
):
    """
    Seed with TRAIN labels only, then do multi-hop propagation: Y^(k) = A Y^(k-1)
    Uses ORIGINAL adjacency from data.graph["edge_index"].
    If return_concat=False: returns Y^(H) with shape [N, C].
    """
    if num_hops < 1:
        raise ValueError("num_hops must be >= 1")
    if "edge_index" not in data.graph:
        raise ValueError("data.graph['edge_index'] missing")
    
    print("Label Propagation working")

    edge_index = data.graph["edge_index"]
    N = data.num_nodes
    row, col = edge_index.to(device)  # row=target, col=source

    if make_undirected:
        row, col = torch.cat([row, col]), torch.cat([col, row])

    idx = torch.stack([row, col], dim=0)
    val = torch.ones(idx.size(1), device=device, dtype=torch.float32)
    A = torch.sparse_coo_tensor(idx, val, (N, N), device=device).coalesce()

    if normalize:  # row-normalize A
        r = A.indices()[0]
        v = A.values()
        deg = torch.zeros(N, device=device, dtype=v.dtype).scatter_add_(0, r, v).clamp(min=1.0)
        v = v / (deg[r] + eps)
        A = torch.sparse_coo_tensor(A.indices(), v, (N, N), device=device).coalesce()

    train_idx = train_idx.to(device=device, dtype=torch.long)
    y = y.to(device)

    # seed Y0 (train only)
    if y.dim() == 1:
        if num_classes is None:
            num_classes = int(y.max().item()) + 1
        Y0 = torch.zeros((N, num_classes), device=device, dtype=torch.float32)
        Y0[train_idx] = F.one_hot(y[train_idx].long(), num_classes=num_classes).float()
    else:
        C = y.size(1)
        Y0 = torch.zeros((N, C), device=device, dtype=torch.float32)
        Y0[train_idx] = y[train_idx].float()

    Y = Y0

    if return_concat:
        outs = []
        for _ in range(num_hops):
            Y = torch.sparse.mm(A, Y)
            outs.append(Y)
        return torch.cat(outs, dim=1)
    else:
        for _ in range(num_hops):
            Y = torch.sparse.mm(A, Y)
        return Y








def aggregate_neighbor_features(
    data,
    x_base: torch.Tensor,
    device: torch.device,
    num_hops: int = 1,
    norm: str = "sum",
):
    """
    Compute multi-hop neighbor-aggregated features using edge_index.
    norm="sum": X^{(k)} = A X^{(k-1)}  (used for the reported results)
    norm="row": X^{(k)} = D^{-1} A X^{(k-1)}  (neighbor mean, Eq. 7)

    For each hop k, we compute:
        X^{(k)} = A X^{(k-1)},  with  X^{(0)} = X_base
    and return the concatenation:
        [X^{(1)} || X^{(2)} || ... || X^{(num_hops)}]

    Implementation does the aggregation on CPU in chunks to avoid GPU OOM.

    Args:
        data: object with data.graph['edge_index'] of shape [2, E]
        x_base (Tensor): [N, F] base features X
        device (torch.device): target device for the output
        num_hops (int): number of hops n (n >= 1)

    Returns:
        x_multi (Tensor): [N, F * num_hops] concatenation of hop features
    """
    print(f"Neighbor Features working! (norm={norm})")
    if num_hops < 1:
        raise ValueError(f"num_hops must be >= 1, got {num_hops}")
    if norm not in ("sum", "row"):
        raise ValueError(f"norm must be 'sum' or 'row', got {norm}")
    if 'edge_index' not in data.graph:
        # No edges -> all neighbor features zero
        N, F = x_base.size()
        return torch.zeros(N, F * num_hops, device=device, dtype=x_base.dtype)

    # Work on CPU to avoid GPU memory blow-up
    edge_index = data.graph['edge_index']
    if edge_index.is_cuda:
        edge_index = edge_index.cpu()

    x_curr_cpu = x_base.detach().cpu()

    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, E]")

    row, col = edge_index  # treat row as target, col as source

    E = edge_index.size(1)
    feat_dim = x_curr_cpu.size(1)
    bytes_per_val = x_curr_cpu.element_size()  # usually 4 for float32

    # Target ~128MB per chunk for x_curr_cpu[col_chunk]
    target_chunk_bytes = 128 * 1024 * 1024
    edges_per_chunk = max(1, target_chunk_bytes // (feat_dim * bytes_per_val))

    inv_deg = None
    if norm == "row":
        deg = torch.zeros(x_curr_cpu.size(0), dtype=x_curr_cpu.dtype)
        deg.scatter_add_(0, row, torch.ones(E, dtype=x_curr_cpu.dtype))
        inv_deg = (1.0 / deg.clamp(min=1.0)).unsqueeze(1)

    hop_features = []

    for hop in range(num_hops):
        # x_neigh_cpu = A * x_curr_cpu
        x_neigh_cpu = torch.zeros_like(x_curr_cpu)

        for start in range(0, E, edges_per_chunk):
            end = min(E, start + edges_per_chunk)
            row_chunk = row[start:end]
            col_chunk = col[start:end]
            x_neigh_cpu.index_add_(0, row_chunk, x_curr_cpu[col_chunk])

        if inv_deg is not None:
            x_neigh_cpu = x_neigh_cpu * inv_deg

        hop_features.append(x_neigh_cpu)
        # Next hop aggregates from this hop's representation
        x_curr_cpu = x_neigh_cpu

    # Concatenate [X^{(1)} || ... || X^{(num_hops)}] along feature dim
    x_multi_cpu = torch.cat(hop_features, dim=1)
    x_multi = x_multi_cpu.to(device)

    return x_multi






# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Community-enhanced MLP Node Classification')
    parser_add_main_args(parser)
    args = parser.parse_args()

    fix_seed(args.seed)

    device = 'cuda' if torch.cuda.is_available() and not getattr(args, "cpu", False) else 'cpu'
    print(f"Using device: {device}")

    # === Load dataset ===
    dataset = load_dataset(args.data_dir, args.dataset)
    # Some loaders (LINKX, Twitch, Deezer) do not set dataset.num_nodes; take it from the graph.
    if not getattr(dataset, "num_nodes", 0):
        dataset.num_nodes = int(dataset.graph['num_nodes'])
    if len(dataset.label.shape) == 1:
        dataset.label = dataset.label.unsqueeze(1)
    dataset.label = dataset.label.to(device)
    x_base = dataset.graph['node_feat'].to(device)




    # Neighbor features are label-free, so compute them once (kept on CPU).
    # They are concatenated per run, after ATLAS-FR picks dims on that run's TRAIN split.
    nf_enabled = args.NF > 0
    if nf_enabled and not (0.0 < args.NF <= 1.0):
        raise ValueError(f"--NF must be in (0, 1], got {args.NF}")
    if not (0.0 < args.CFR <= 1.0):
        raise ValueError(f"--CFR must be in (0, 1], got {args.CFR}")
    use_dir = bool(getattr(args, "dir", False))
    x_neigh0_cpu = None
    if nf_enabled and not use_dir:
        x_neigh0_cpu = aggregate_neighbor_features(dataset, x_base, device,
                                                   num_hops=args.NF_hops, norm=args.NF_norm).cpu()

    lpf_enabled = (args.LPF > 0)

    # --dir: NF and LPF use the directional operator T_alpha. A_in / A_out are built once from
    # the original (unsymmetrized) edges. Directional NF inputs are label-free, so they are also
    # computed once; directional LPF inputs depend on the TRAIN split (per run).
    # Directional NF uses --NF_norm (sum / row), like undirected NF; directional LPF is
    # row-normalized, like undirected LPF.
    dir_A = None
    dir_nf_inputs = None
    if use_dir and nf_enabled:
        print(f"[DIR] Building directed operators for NF (norm={args.NF_norm})")
        A_nf = build_directed_adjacencies(dataset.graph['edge_index'], dataset.num_nodes,
                                          device, norm=args.NF_norm)
        dir_nf_inputs = directional_feature_inputs(A_nf[0], A_nf[1], x_base)
        del A_nf
    if use_dir and lpf_enabled:
        print("[DIR] Building directed operators for LPF (norm=row)")
        dir_A = build_directed_adjacencies(dataset.graph['edge_index'], dataset.num_nodes,
                                           device, norm="row")

    use_channel = (args.head == 'channel')   # --model flat|channel (stored as args.head)
    print(f"[MODEL] head = {args.head}")



    # Output dimension
    if dataset.label.dim() == 2 and dataset.label.size(1) > 1:
        out_dim = dataset.label.size(1)
    else:
        out_dim = int(dataset.label.max().item()) + 1 if dataset.label.numel() > 0 else 1

    # Task detection & criterion (GraphSAINT-style for Yelp/Amazon-Products: use BCELoss over per-class sigmoid probabilities)
    ds_lower = args.dataset.lower()
    bce_loss = ds_lower in ('yelp', 'amazon-products')
    multilabel = (dataset.label.dim() == 2 and dataset.label.size(1) > 1 and dataset.label.max() <= 1)
    bce_loss = bce_loss or multilabel

    if bce_loss:
        criterion = nn.BCELoss()
        dataset.label = dataset.label.float().to(device)
    else:
        criterion = nn.NLLLoss(ignore_index=-1)
        if dataset.label.dim() == 2:
            dataset.label = dataset.label.squeeze(1)
        dataset.label = dataset.label.long().to(device)

    # ATLAS-FR scores dims with a single-label ANOVA F-test; skip it for multi-label tasks.
    fr_supported = not bce_loss
    if not fr_supported and ((nf_enabled and args.NF < 1.0) or args.CFR < 1.0):
        print("[ATLAS-FR] Multi-label task: feature reduction is not supported, keeping all dims.")

    # Preserve initial res for next run
    init_res = args.res

    logger = Logger(args.runs)

    split_idx_lst = []
    
    x_base0_cpu = dataset.graph['node_feat'].detach().cpu()


    for run in range(args.runs):

        # Reset node features so runs are independent (prevents leakage across runs)
        x_base = x_base0_cpu.to(device)
        dataset.graph['node_feat'] = x_base


        print(f"\n========== Run {run} / {args.runs - 1} ==========")

        # --- Community embeddings (preprocessing) ---
        print("Start Community Detection")
        t0 = time.time()
        best_r, community_embeddings, all_community_ids, num_communities_list, args.res = generate_louvain_embeddings(
            data=dataset, args=args, device=device
        )
        clustering_time = time.time() - t0
        print(f"End Community Detection, Time: {clustering_time:.3f}s")
        
        # --- Splits ---
        if args.rand_split:
            #random.seed(args.seed)
            #fix_seed(args.seed)

            train_idx, val_idx, test_idx =  rand_train_test_idx(
                
                    dataset.label,
                    train_prop=args.train_prop,
                    valid_prop=args.valid_prop,
                    pkl_path=f"comm_res{best_r}.pkl" if best_r is not None else None
                )
                
            split_idx_lst.append(
                    {'train': train_idx.to(device),
                         'valid': val_idx.to(device),
                         'test':  test_idx.to(device)})
            
        else:
            split_idx_lst = [
                {k: v.to(device) for k, v in splits.items()}
                    for splits in load_fixed_splits(args.data_dir, dataset, name=args.dataset, pkl_path="")
                ]
            fix_seed(args.seed)

        if len(split_idx_lst) > 1:
            # e.g. 5 LINKX splits with --runs 10: split i is used by runs i and i+5
            split_idx = split_idx_lst[run % len(split_idx_lst)]
        elif len(split_idx_lst) == 1:
            split_idx = split_idx_lst[0]


        train_idx = split_idx["train"]

        # --- Neighbor features (+ ATLAS-FR on NF dims) ---
        if nf_enabled and not use_dir:
            x_neigh = x_neigh0_cpu.to(device)
            if fr_supported and args.NF < 1.0:
                x_neigh, nf_keep_idx, _nf_scores = select_topk_node_features_by_fscore(
                    x_neigh, dataset.label, train_idx, keep_ratio=args.NF)
                print(f"[ATLAS-FR] Kept NF dims: {nf_keep_idx.numel()} / {_nf_scores.numel()}")
            x_aug = torch.cat([x_base, x_neigh], dim=1)
            dataset.graph["node_feat"] = x_aug
            x_base = x_aug

        # --- Label priors (not reduced) ---
        # flat   : concatenated into the node features
        # channel: kept as one tensor per hop (separate channels of the channel head)
        lpf_hops = []
        if lpf_enabled and not use_dir:
            y_lp = label_propagate_train(dataset, dataset.label, train_idx, x_base.device, num_hops=args.LPF)
            if use_channel:
                lpf_hops = list(torch.split(y_lp, y_lp.size(1) // args.LPF, dim=1))
            else:
                x_aug = torch.cat([x_base, y_lp], dim=1)
                dataset.graph["node_feat"] = x_aug
                x_base = x_aug

        # --- ATLAS-FR on community-embedding dims ---
        comm_keep_per_layer = None
        if community_embeddings is not None and fr_supported and args.CFR < 1.0:
            comm_keep_per_layer, comm_keep_global, _comm_scores = select_topk_community_dims_by_fscore(
                community_embeddings, all_community_ids, dataset.label, train_idx, keep_ratio=args.CFR)
            print(f"[ATLAS-FR] Kept community dims: {comm_keep_global.numel()} / {_comm_scores.numel()}")

        # --- Directional NF / LPF (--dir): T_alpha branches, each with its own gate and weights ---
        # Each branch keeps the width of its undirected counterpart (out_dim = input width).
        dir_branches = []
        dir_init_alpha = getattr(args, "dir_init_alpha", 0.5)
        dir_dropout = getattr(args, "dir_dropout", 0.0)
        if use_dir and nf_enabled:
            h_in, h_out = dir_nf_inputs
            b = DirectionalBranch(h_in, h_out, out_dim=h_in.size(1),
                                  init_alpha=dir_init_alpha, dropout=dir_dropout).to(device)
            b.kind = "nf"
            b.reset_parameters()
            dir_branches.append(b)
            print(f"[DIR] Directional NF branch: out_dim={b.out_dim}")
        if use_dir and lpf_enabled:
            h_in, h_out = directional_label_inputs(dir_A[0], dir_A[1], dataset.label, train_idx,
                                                   dataset.num_nodes, out_dim, num_hops=args.LPF)
            b = DirectionalBranch(h_in, h_out, out_dim=h_in.size(1),
                                  init_alpha=dir_init_alpha, dropout=dir_dropout).to(device)
            b.kind = "lpf"
            b.reset_parameters()
            dir_branches.append(b)
            print(f"[DIR] Directional LPF branch: hops={args.LPF}, out_dim={b.out_dim}")

        # --- Model ---
        # Infer the input width from the real feature pipeline
        # (base + NF + LPF + kept community dims + directional branches).
        with torch.no_grad():
            probe = load_features_for_nodes(train_idx[:1], x_base, community_embeddings,
                                            all_community_ids, comm_keep_per_layer,
                                            dir_branches, lpf_hops, use_channel)
        if use_channel:
            x_probe, comm_probe, lpf_probe = probe
            community_dims = [int(t.size(1)) for t in comm_probe]
            lpf_dims = [int(t.size(1)) for t in lpf_probe]
            print(f"[MODEL] channel head: node_feat_dim={x_probe.size(1)}, "
                  f"community_dims={community_dims}, lpf_dims={lpf_dims}, channel_hidden={args.channel_hidden}")
            model = ChannelMLPWithCommunityEmbedding(
                node_feat_dim=int(x_probe.size(1)),
                community_dims=community_dims,
                lpf_dims=lpf_dims,
                hidden_dim=args.hidden_channels,
                out_dim=out_dim,
                num_layers=args.num_layers,
                dropout=args.dropout,
                channel_hidden=args.channel_hidden,
            ).to(device)
        else:
            input_dim = probe.size(1)
            print(f"Inferred input_dim = {input_dim}")
            model = MLPWithCommunityEmbedding(
                input_dim=input_dim,
                hidden_dim=args.hidden_channels,
                out_dim=out_dim,
                num_layers=args.num_layers,
                dropout=args.dropout,
                batch_size=args.batch_size
            ).to(device)

        # --- Optimizer ---
        opt_params = list(model.parameters())
        if community_embeddings is not None:
            opt_params += list(community_embeddings.parameters())
        for b in dir_branches:
            opt_params += list(b.parameters())
        optimizer = torch.optim.Adam(opt_params, lr=args.lr, weight_decay=args.weight_decay)
        

        print("Num train:", len(split_idx["train"]))
        print("Num valid:", len(split_idx["valid"]))
        print("Num test:",  len(split_idx["test"]))

        train_idx = split_idx['train']


        model.reset_parameters()

        best_val = -1e9
        best_test = -1e9
        train_times, eval_times = [], []
        file_name = args.dataset+"_training_log.txt"
        log_file = open(file_name, "a")
        for epoch in range(args.epochs):
            # Train
            t_train0 = time.time()
            loss = train(model, dataset, community_embeddings, all_community_ids,
                         split_idx['train'], optimizer, criterion, bce_loss, batch_size=args.batch_size,
                         comm_keep_per_layer=comm_keep_per_layer, dir_branches=dir_branches,
                         lpf_hops=lpf_hops, channel=use_channel)
            t_train = time.time() - t_train0

            # Build full-batch features OUTSIDE the eval timer
            #x_all_full = build_full_features(dataset, x_base, community_embeddings, all_community_ids, device)
            

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()

            # Evaluate (forward-only timed)
            """
            t_eval0 = time.time()
            train_acc, val_acc, test_acc, val_loss, _ = evaluate_fullbatch_forward(
                model, dataset, split_idx, args, criterion, x_all_full, bce_loss
            )
            t_eval = time.time() - t_eval0
            """
            # --- EVAL ---
            t_eval0 = time.time()
            if args.eval_batch and epoch % args.display_step == 0:
                train_acc, val_acc, test_acc, val_loss, _ = evaluate_batch_forward(
                                        model, dataset, split_idx, args, criterion,
                                        community_embeddings, all_community_ids, args.batch_size, bce_loss,
                                        comm_keep_per_layer=comm_keep_per_layer,
                                        dir_branches=dir_branches,
                                        lpf_hops=lpf_hops, channel=use_channel
                                        )
            elif epoch % args.display_step == 0:
                _set_branch_mode(dir_branches, False)
                with torch.no_grad():
                    x_all_full = build_full_features(dataset,
                                         dataset.graph['node_feat'].to(device),
                                         community_embeddings, all_community_ids, device,
                                         comm_keep_per_layer=comm_keep_per_layer,
                                         dir_branches=dir_branches,
                                         lpf_hops=lpf_hops, channel=use_channel)
                train_acc, val_acc, test_acc, val_loss, _ = evaluate_fullbatch_forward(
                        model, dataset, split_idx, args, criterion, x_all_full, bce_loss
                        )



            t_eval = time.time() - t_eval0
            train_times.append(t_train)
            eval_times.append(t_eval)

            if val_acc > best_val:
                best_val = val_acc
                best_test = test_acc

            if epoch % args.display_step == 0 or epoch == args.epochs - 1:
                print(f"Epoch: {epoch:02d}, Loss: {loss:.4f}, "
                      f"Train: {train_acc * 100:.2f}%, Valid: {val_acc * 100:.2f}%, Test: {test_acc * 100:.2f}%, "
                      f"Best Valid: {best_val * 100:.2f}%, Best Test: {best_test * 100:.2f}%, "
                      f"EpochTime: {t_train + t_eval:.3f}s (train {t_train:.3f}s, infer {t_eval:.3f}s)")

            logger.add_result(run, (train_acc, val_acc, test_acc, val_loss))
            log_str = (f"Epoch: {epoch:02d}, "
                   f"Loss: {loss:.4f}, "
                   f"Train: {100 * train_acc:.2f}%, "
                   f"Valid: {100 * val_acc:.2f}%, "
                   f"Test: {100 * test_acc:.2f}%")
            log_file.write(log_str + "\n")
            log_file.flush()  # ensures content is written immediately
        # Per-run timing & summary
        if use_channel:
            print(f"[MODEL] Run {run} channel weights (X, comm x{len(community_dims)}, "
                  f"LPF x{len(lpf_dims)}): {[round(w, 3) for w in model.channel_weights().cpu().tolist()]}, "
                  f"skip gamma = {model.skip_gamma():.3f}")
        if dir_branches:
            print(f"[DIR] Run {run} learned gates alpha: "
                  + ", ".join(f"{b.alpha():.3f}" for b in dir_branches))
        training_time = sum(train_times) + sum(eval_times)

        # restore original res for next run
        args.res = init_res
        _cuda_cleanup(locals())

    # Final summary and save
    results = logger.print_statistics(args, clustering_time, training_time, run=None, mode='max_acc')
    save_result(args, results)
    log_file.close()
