"""Shared GNN model definitions for the SNA classifier experiments.

Contains:
- PretrainedEmbeddingLookup: frozen embedding layer
- RetweetDataset: PyG dataset wrapping raw sample dicts
- ParquetGNNLoader: streaming DataLoader that reads one parquet file at a time
- RetweetGNN: full model architecture (MagNet + Transformer + shortcut gate)
- soft_f1_loss, combined_loss: training objectives
- evaluate: inference + F1 computation
- train_model: unified training loop with configurable early stopping and LR warmup
"""
import os
import json
import contextlib
import time
import gc
import pickle
import itertools
from random import shuffle as _shuffle_list

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             average_precision_score, precision_recall_curve)
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.data import Data, Dataset, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import softmax as geo_softmax
from torch_geometric_signed_directed.nn.directed import MagNetConv


# ---------------------------------------------------------------------------
# Central-relation features (Direction 1)
# ---------------------------------------------------------------------------
def central_relation(edge_arr, num_nodes):
    """Per-node relation to the central node (local id 0), for Direction 1.

    Categories:
      0 = central, 1 = 2-hop (not adjacent to central),
      2 = followee (central -> node), 3 = follower (node -> central),
      4 = reciprocal.

    Convention: an edge ``src -> dst`` means ``src follows dst``.
    edge_arr: (E, 2) int array of local [src, dst] pairs (node 0 = central).
    Returns a long tensor of shape [num_nodes].
    """
    rel = np.ones(num_nodes, dtype=np.int64)          # default: 2-hop / not adjacent
    edge_arr = np.asarray(edge_arr).reshape(-1, 2)
    if len(edge_arr):
        src, dst = edge_arr[:, 0], edge_arr[:, 1]
        is_followee = np.zeros(num_nodes, dtype=bool)
        is_follower = np.zeros(num_nodes, dtype=bool)
        is_followee[dst[src == 0]] = True             # central -> node  (node is a followee)
        is_follower[src[dst == 0]] = True             # node -> central  (node is a follower)
        rel[is_followee & ~is_follower] = 2
        rel[is_follower & ~is_followee] = 3
        rel[is_followee & is_follower] = 4
    rel[0] = 0                                        # central itself
    return torch.from_numpy(rel)


# ---------------------------------------------------------------------------
# Pretrained Embedding Lookup
# ---------------------------------------------------------------------------
class PretrainedEmbeddingLookup(nn.Module):
    """Maps global user IDs to their pretrained MagNet embeddings. Frozen."""
    def __init__(self, embeddings_path: str, device: str):
        super().__init__()
        pretrained = torch.load(embeddings_path, weights_only=True, map_location=device)
        self.register_buffer("embeddings", pretrained)
        self.embedding_dim = pretrained.shape[1]

    def forward(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.embeddings[user_ids]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class RetweetDataset(Dataset):
    def __init__(self, raw_samples: list):
        super().__init__()
        self.samples = raw_samples

    def len(self):
        return len(self.samples)

    def get(self, idx):
        s = self.samples[idx]
        all_ids = [s["central_user_id"]] + list(s["neighbor_ids"])
        num_nodes = len(all_ids)
        user_ids = torch.tensor(all_ids, dtype=torch.long)
        retweeted_set = set(s["retweeted_ids"])
        retweet_flag = torch.tensor(
            [1.0 if uid in retweeted_set else 0.0 for uid in all_ids],
            dtype=torch.float
        ).unsqueeze(1)
        if len(s["edge_index"]) > 0:
            edge_index = torch.tensor(s["edge_index"], dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        label = torch.tensor(s["label"], dtype=torch.long)
        return Data(
            user_ids=user_ids,
            retweet_flag=retweet_flag,
            edge_index=edge_index,
            central_relation=central_relation(s["edge_index"], num_nodes),
            y=label,
            num_nodes=num_nodes,
            central_mask=torch.zeros(num_nodes, dtype=torch.bool).index_fill_(0, torch.tensor([0]), True)
        )


# ---------------------------------------------------------------------------
# Streaming Parquet DataLoader
# ---------------------------------------------------------------------------
class ParquetGNNLoader:
    """Streaming DataLoader that reads one parquet file at a time.

    Each parquet file contains rows that are a multiple of batch_size.
    On each epoch, file order is shuffled (for train) or sequential (for val).
    Yields PyG Batch objects ready for model consumption.
    """

    def __init__(self, parquet_dir, batch_size=256, shuffle_files=True,
                 fs=None, max_samples=None):
        """
        Args:
            parquet_dir: path to directory containing .parquet files.
            batch_size: number of samples per batch.
            shuffle_files: whether to shuffle file order each epoch.
            fs: optional s3fs.S3FileSystem for S3 paths. None = local.
            max_samples: if set, cap the number of samples yielded per
                epoch to approximately this many (rounded down to full
                batches). Files are shuffled so the subset is random.
        """
        self.parquet_dir = parquet_dir
        self.batch_size = batch_size
        self.shuffle_files = shuffle_files
        self.fs = fs
        self.max_samples = max_samples

        # Discover files
        if fs is not None:
            all_files = sorted(fs.ls(parquet_dir, detail=False))
            self.files = [f for f in all_files if f.endswith('.parquet')]
        else:
            self.files = sorted(
                os.path.join(parquet_dir, f)
                for f in os.listdir(parquet_dir)
                if f.endswith('.parquet')
            )

        # Count total samples for __len__ (read metadata only)
        self._total_samples = 0
        for fpath in self.files:
            if fs is not None:
                pf = pq.ParquetFile(fs.open(fpath, 'rb'))
            else:
                pf = pq.ParquetFile(fpath)
            self._total_samples += pf.metadata.num_rows

    def __len__(self):
        """Total number of batches across all files (respects max_samples)."""
        effective = self._total_samples
        if self.max_samples is not None:
            effective = min(effective, self.max_samples)
        return effective // self.batch_size

    @property
    def total_samples(self):
        if self.max_samples is not None:
            return min(self._total_samples, self.max_samples)
        return self._total_samples

    def _parquet_to_samples(self, fpath):
        """Read a parquet file into a list of sample dicts."""
        if self.fs is not None:
            table = pq.read_table(fpath, filesystem=self.fs)
        else:
            table = pq.read_table(fpath)

        central_ids = table.column('central_user_id').to_pylist()
        neighbor_ids = table.column('neighbor_ids').to_pylist()
        retweeted_ids = table.column('retweeted_ids').to_pylist()
        edge_srcs = table.column('edge_src').to_pylist()
        edge_dsts = table.column('edge_dst').to_pylist()
        labels = table.column('label').to_pylist()
        del table

        samples = []
        for i in range(len(central_ids)):
            src, dst = edge_srcs[i], edge_dsts[i]
            if src:
                edge_arr = np.column_stack([src, dst]).astype(np.int32)
            else:
                edge_arr = np.empty((0, 2), dtype=np.int32)
            samples.append({
                "central_user_id": central_ids[i],
                "neighbor_ids": np.array(neighbor_ids[i], dtype=np.int64),
                "retweeted_ids": np.array(retweeted_ids[i], dtype=np.int64),
                "edge_index": edge_arr,
                "label": labels[i],
            })
        return samples

    def _sample_to_data(self, s):
        """Convert a sample dict to a PyG Data object."""
        all_ids = [s["central_user_id"]] + list(s["neighbor_ids"])
        num_nodes = len(all_ids)
        user_ids = torch.tensor(all_ids, dtype=torch.long)
        retweeted_set = set(s["retweeted_ids"].tolist()) if isinstance(s["retweeted_ids"], np.ndarray) else set(s["retweeted_ids"])
        retweet_flag = torch.tensor(
            [1.0 if uid in retweeted_set else 0.0 for uid in all_ids],
            dtype=torch.float
        ).unsqueeze(1)
        if len(s["edge_index"]) > 0:
            edge_index = torch.tensor(s["edge_index"], dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        label = torch.tensor(s["label"], dtype=torch.long)
        return Data(
            user_ids=user_ids,
            retweet_flag=retweet_flag,
            edge_index=edge_index,
            central_relation=central_relation(s["edge_index"], num_nodes),
            y=label,
            num_nodes=num_nodes,
            central_mask=torch.zeros(num_nodes, dtype=torch.bool).index_fill_(
                0, torch.tensor([0]), True
            ),
        )

    def __iter__(self):
        """Iterate over all files, yielding PyG Batch objects."""
        file_order = list(range(len(self.files)))
        if self.shuffle_files:
            _shuffle_list(file_order)

        max_batches = len(self) if self.max_samples is not None else None
        batches_yielded = 0

        for fi in file_order:
            fpath = self.files[fi]
            samples = self._parquet_to_samples(fpath)

            # Convert to Data objects and batch
            for batch_start in range(0, len(samples), self.batch_size):
                batch_samples = samples[batch_start:batch_start + self.batch_size]
                if len(batch_samples) < self.batch_size:
                    # Skip incomplete last batch (files should be multiples of batch_size)
                    continue
                data_list = [self._sample_to_data(s) for s in batch_samples]
                yield Batch.from_data_list(data_list)
                batches_yielded += 1
                if max_batches is not None and batches_yielded >= max_batches:
                    del samples
                    return

            del samples  # free memory before loading next file

    def get_label_counts(self):
        """Scan all files to count label occurrences (for class weights)."""
        counts = {}
        for fpath in self.files:
            if self.fs is not None:
                table = pq.read_table(fpath, columns=['label'], filesystem=self.fs)
            else:
                table = pq.read_table(fpath, columns=['label'])
            for label in table.column('label').to_pylist():
                counts[label] = counts.get(label, 0) + 1
            del table
        return counts


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RetweetGNN(nn.Module):
    def __init__(self, embeddings_path, device, ff_hidden_dim=256, gcn_hidden_dim=128,
                 transformer_dim=128, transformer_heads=4, num_classes=2, dropout=0.3,
                 q=0.25, K=1, drop_edge_rate=0.2, gate_mode="learned",
                 rel_embed_dim=16, attn_dim=64):
        super().__init__()
        if gate_mode not in ("learned", "shortcut_only", "gnn_only"):
            raise ValueError(f"gate_mode must be learned/shortcut_only/gnn_only, got {gate_mode!r}")
        # learned: blend both branches by sigmoid(gate_param) (default).
        # shortcut_only: gate fixed to 0 -> output is the 2-feature shortcut head alone
        #                (GNN branch gets no gradient); a diagnostic baseline.
        # gnn_only:      gate fixed to 1 -> output is the GNN branch alone (shortcut dropped).
        self.gate_mode = gate_mode
        self.drop_edge_rate = drop_edge_rate
        self.flag_scale = nn.Parameter(torch.tensor(10.0))
        self.lookup = PretrainedEmbeddingLookup(embeddings_path, device)
        embed_dim = self.lookup.embedding_dim
        # Direction 1: each node also carries a learned embedding of its relation to the
        # central node (central / 2-hop / followee / follower / reciprocal; see central_relation()).
        self.rel_embed_dim = rel_embed_dim
        self.rel_embed = nn.Embedding(5, rel_embed_dim)
        ff_input_dim = embed_dim + 1 + rel_embed_dim

        self.ff = nn.Sequential(
            nn.Linear(ff_input_dim, ff_hidden_dim),
            nn.LayerNorm(ff_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_dim, gcn_hidden_dim),
            nn.LayerNorm(gcn_hidden_dim),
            nn.GELU(),
        )
        self.magnet1 = MagNetConv(gcn_hidden_dim, gcn_hidden_dim, q=q, K=K, trainable_q=True)
        self.transformer = TransformerConv(
            in_channels=gcn_hidden_dim * 2,
            out_channels=transformer_dim // transformer_heads,
            heads=transformer_heads,
            edge_dim=1, dropout=dropout, concat=True,
        )
        self.post_transformer_norm = nn.LayerNorm(transformer_dim)
        self.gate_param = nn.Parameter(torch.tensor(0.0))  # start at 50/50 so GNN branch is used

        # Direction 2: attention-pool the post-GNN states of the ACTIVE neighbors, with the
        # central node as the query. Keys/values are relation-aware (node state ++ relation
        # embedding), so 1-hop active neighbors can be upweighted.
        self.attn_dim = attn_dim
        self.active_q = nn.Linear(transformer_dim, attn_dim)
        self.active_k = nn.Linear(transformer_dim + rel_embed_dim, attn_dim)
        self.active_v = nn.Linear(transformer_dim + rel_embed_dim, transformer_dim)
        self.no_active_token = nn.Parameter(torch.zeros(transformer_dim))  # empty-pool fallback

        self.shortcut_head = nn.Sequential(
            nn.Linear(2, 16), nn.GELU(), nn.Linear(16, num_classes),
        )
        # gnn_head now reads central state concatenated with the active-neighborhood pool.
        self.gnn_head = nn.Sequential(
            nn.Linear(transformer_dim * 2, transformer_dim // 2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(transformer_dim // 2, num_classes),
        )
        self.dropout = nn.Dropout(dropout)

    def effective_gate(self):
        """The gate value actually used in forward, honoring gate_mode (for logging)."""
        if self.gate_mode == "shortcut_only":
            return 0.0
        if self.gate_mode == "gnn_only":
            return 1.0
        return torch.sigmoid(self.gate_param).item()

    def _drop_edges(self, edge_index, edge_attr=None):
        """Randomly drop edges during training (DropEdge regularization)."""
        if not self.training or self.drop_edge_rate <= 0:
            return edge_index, edge_attr
        num_edges = edge_index.size(1)
        mask = torch.rand(num_edges, device=edge_index.device) > self.drop_edge_rate
        edge_index = edge_index[:, mask]
        if edge_attr is not None:
            edge_attr = edge_attr[mask]
        return edge_index, edge_attr

    def forward(self, data):
        user_ids = data.user_ids
        retweet_flag = data.retweet_flag
        edge_index = data.edge_index
        batch = data.batch
        central_mask = data.central_mask
        rel = self.rel_embed(data.central_relation)  # Direction 1: [N, rel_embed_dim]

        # DropEdge: randomly remove edges during training
        edge_index, _ = self._drop_edges(edge_index)

        with torch.no_grad():
            pretrained = self.lookup(user_ids)
        x = torch.cat([pretrained, self.flag_scale * retweet_flag, rel], dim=-1)
        x = self.ff(x)

        x_real, x_imag = x, torch.zeros_like(x)
        x_real, x_imag = self.magnet1(x_real, x_imag, edge_index)
        x_real, x_imag = F.gelu(x_real), F.gelu(x_imag)
        x_real, x_imag = self.dropout(x_real), self.dropout(x_imag)

        x = torch.cat([x_real, x_imag], dim=-1)
        edge_attr = retweet_flag[edge_index[1]]  # recompute after DropEdge
        edge_index, edge_attr = self._drop_edges(edge_index, edge_attr)
        x = self.transformer(x, edge_index, edge_attr=edge_attr)
        x = F.gelu(x)
        x = self.post_transformer_norm(x)
        central_x = x[central_mask]  # [G, D], ordered by graph id

        num_graphs = data.batch.max().item() + 1
        non_central = ~central_mask

        # --- Direction 2: attention pool over the ACTIVE neighbors (central = query) ---
        active = (retweet_flag.squeeze(-1) > 0.5) & non_central
        a_idx = active.nonzero(as_tuple=True)[0]              # active node indices
        a_batch = batch[a_idx]                                # graph id per active node
        a_feat = torch.cat([x[a_idx], rel[a_idx]], dim=-1)    # relation-aware key/value input
        q = self.active_q(central_x)[a_batch]                 # [A, attn_dim]
        k = self.active_k(a_feat)                             # [A, attn_dim]
        scores = (q * k).sum(-1) / (self.attn_dim ** 0.5)     # [A]
        alpha = geo_softmax(scores, a_batch, num_nodes=num_graphs)  # per-graph softmax
        v = self.active_v(a_feat)                             # [A, D]
        active_pool = torch.zeros(num_graphs, v.size(-1), device=x.device, dtype=v.dtype)
        active_pool.index_add_(0, a_batch, alpha.unsqueeze(-1) * v)
        has_active = torch.zeros(num_graphs, dtype=torch.bool, device=x.device)
        has_active[a_batch] = True
        # graphs with no active neighbor (the ~88% case) get a learned fallback token
        active_pool = torch.where(has_active.unsqueeze(-1), active_pool,
                                  self.no_active_token.to(active_pool.dtype))
        central_x = torch.cat([central_x, active_pool], dim=-1)  # fed to gnn_head below
        nc_flags = retweet_flag[non_central].squeeze()
        nc_batch = batch[non_central]
        rt_sum = torch.zeros(num_graphs, device=x.device).scatter_add_(0, nc_batch, nc_flags)
        node_counts = torch.zeros(num_graphs, device=x.device).scatter_add_(0, nc_batch, torch.ones_like(nc_flags))
        rt_frac = (rt_sum / node_counts.clamp(min=1)).unsqueeze(-1)
        node_counts = (node_counts / 50.0).unsqueeze(-1)
        shortcuts = torch.cat([rt_frac, node_counts], dim=-1)

        if self.gate_mode == "shortcut_only":
            gate = 0.0   # GNN branch contributes nothing and gets no gradient
        elif self.gate_mode == "gnn_only":
            gate = 1.0   # shortcut branch dropped
        else:
            gate = torch.sigmoid(self.gate_param)
        shortcut_logits = self.shortcut_head(shortcuts)
        gnn_logits = self.gnn_head(central_x)
        logits = (1 - gate) * shortcut_logits + gate * gnn_logits
        return logits


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------
def soft_f1_loss(logits, labels, eps=1e-8):
    probs = F.softmax(logits, dim=-1)[:, 1]
    tp = (probs * labels).sum()
    fp = (probs * (1 - labels)).sum()
    fn = ((1 - probs) * labels).sum()
    f1 = (2 * tp) / (2 * tp + fp + fn + eps)
    return 1 - f1


def combined_loss(logits, labels, class_weights, epoch, warmup_epochs=10):
    ce = F.cross_entropy(logits, labels.long(), weight=class_weights.to(logits.device))
    if epoch <= warmup_epochs:
        return ce
    sf1 = soft_f1_loss(logits, labels)
    return 0.5 * ce + 0.5 * sf1


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, class_weights=None, epoch=None):
    """Evaluate model on loader. Returns (f1, precision, recall, preds, labels, avg_loss).
    If class_weights and epoch are provided, also computes average loss (single pass).
    Otherwise avg_loss is None.
    """
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    n_batches = 0
    compute_loss = class_weights is not None and epoch is not None
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        preds = logits.argmax(dim=-1)
        all_preds.append(preds.cpu())
        all_labels.append(batch.y.cpu())
        n_batches += 1
        if compute_loss:
            total_loss += combined_loss(logits, batch.y.float(), class_weights, epoch).item()
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    f1 = f1_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    avg_loss = total_loss / max(n_batches, 1) if compute_loss else None
    return f1, precision, recall, all_preds, all_labels, avg_loss


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def _fmt_duration(seconds):
    """Format seconds as Xm Ys."""
    m, s = divmod(int(seconds), 60)
    if m > 0:
        return f"{m}m {s}s"
    return f"{seconds:.1f}s"


@torch.no_grad()
def evaluate_scores(model, loader, device, class_weights=None, epoch=None):
    """Single-pass evaluation with threshold-free metrics.

    Returns a dict with:
      f1, precision, recall   — at the default decision rule (argmax = P(pos) > 0.5)
      loss                    — combined_loss average (None unless class_weights and epoch given)
      ap                      — average precision (PR-AUC); depends only on the ranking
      best_f1, best_threshold, best_precision, best_recall
                              — F1 at the P(pos) threshold that maximises it on this set
      n, n_pos                — sample counts
    AP and best_f1 are unaffected by a uniform shift of the model's output bias, which is
    what chunk-ordered training causes between checkpoints.
    """
    model.eval()
    all_probs, all_labels = [], []
    total_loss, n_batches = 0.0, 0
    compute_loss = class_weights is not None and epoch is not None
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        all_probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
        all_labels.append(batch.y.cpu())
        n_batches += 1
        if compute_loss:
            total_loss += combined_loss(logits, batch.y.float(), class_weights, epoch).item()
    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy().astype(int)
    preds = (probs > 0.5).astype(int)
    res = {
        "f1": f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "loss": total_loss / max(n_batches, 1) if compute_loss else None,
        "n": int(len(labels)), "n_pos": int(labels.sum()),
    }
    if res["n_pos"] > 0:
        res["ap"] = float(average_precision_score(labels, probs))
        prec, rec, thr = precision_recall_curve(labels, probs)
        # precision/recall have one more entry than thresholds; drop the final (rec=0) point
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        i = int(np.argmax(f1s))
        res.update(best_f1=float(f1s[i]), best_threshold=float(thr[i]),
                   best_precision=float(prec[i]), best_recall=float(rec[i]))
    else:
        res.update(ap=0.0, best_f1=0.0, best_threshold=0.5, best_precision=0.0, best_recall=0.0)
    return res


class _EMA:
    """Exponential moving average of a model's weights (floating-point tensors only)."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state):
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v)


@contextlib.contextmanager
def _weights_swapped(model, state):
    """Temporarily load `state` into model (no-op if state is None)."""
    if state is None:
        yield
        return
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    try:
        yield
    finally:
        model.load_state_dict(backup)


_SELECTION_METRICS = {"f1": "f1", "ap": "ap", "best_f1": "best_f1", "val_loss": "loss"}


def train_model(model, train_loader, val_loader, experiment_dir,
                class_weights, epochs=50, lr=1e-2, device="cuda",
                log_every_n_steps=100, patience=15, lr_warmup_epochs=0,
                weight_decay=1e-3, resume=False, gradient_accumulation_steps=None,
                mixed_precision=False, train_f1_every_n_epochs=1,
                train_eval_loader=None,
                on_checkpoint=None,
                lr_schedule="linear", scheduler_mode="step",
                count_optimizer_steps=True,
                selection_metric="f1", min_delta=0.0, patience_start_step=0,
                ema_decay=None, lr_continue_on_resume=True):
    """Unified training loop with checkpointing and configurable settings.

    Args:
        model: RetweetGNN instance (already on device).
        train_loader: iterable yielding PyG Batch objects (e.g. ParquetGNNLoader).
            Must support len() returning total number of batches.
        val_loader: iterable yielding PyG Batch objects for validation.
        experiment_dir: path to experiment output directory.
        class_weights: torch tensor of class weights (pre-computed).
        epochs: number of training epochs.
        lr: peak learning rate (reached after warmup).
        device: torch device string.
        log_every_n_steps: how often to log checkpoint metrics.
        patience: early stopping — stop after this many checkpoints without
            improvement of selection_metric. None disables early stopping.
        lr_warmup_epochs: number of epochs for linear LR warmup.
            0 means no warmup.
        weight_decay: L2 regularization strength for AdamW.
        resume: whether to resume from a previous checkpoint.
        gradient_accumulation_steps: if not None and > 1, accumulate gradients
            over this many micro-batches before each optimizer step. Effective
            batch size = batch_size * gradient_accumulation_steps. None or 1
            disables accumulation (default behavior).
        mixed_precision: if True, use automatic mixed precision (float16) with
            GradScaler for faster training on CUDA. Requires CUDA device.
        train_f1_every_n_epochs: compute train F1 every N epochs during
            training. None skips train F1 entirely during the loop. In all
            cases, final train F1 on the best model is computed at the end.
        on_checkpoint: optional callback(history, global_step, is_epoch_end) invoked
            after each periodic checkpoint and end-of-epoch. Use for real-time
            MLflow logging without file polling.
        lr_schedule: "linear" or "cosine" decay after warmup. Only used when
            scheduler_mode="step" (epoch mode always uses cosine).
        scheduler_mode: "step" (default, matches the Optuna tuning notebook 3.2b):
            LambdaLR stepped after every optimizer step, linear warmup from 0
            over lr_warmup_epochs worth of optimizer steps, then linear
            (floored at 0.01x) or cosine decay to the end of training.
            "epoch" (legacy): LinearLR warmup from 0.1x stepped once per epoch,
            then CosineAnnealingLR over epochs.
        lr_continue_on_resume: step mode only. When resuming and the restored LR
            differs from what the current schedule gives at that step (e.g.
            `epochs` was raised), keep the restored LR and decay from there to
            the end of the new horizon instead of jumping (default True).
        count_optimizer_steps: if True (default, matches 3.2b), global_step,
            log_every_n_steps and patience are counted in optimizer steps
            (one per gradient_accumulation_steps micro-batches). If False
            (legacy), they are counted in micro-batches.
        selection_metric: validation metric used to pick the best model and for
            early stopping: "f1" (default, legacy: F1 at the argmax decision),
            "ap" (average precision / PR-AUC), "best_f1" (F1 at the best
            threshold) or "val_loss" (lower is better). "ap" and "best_f1" ignore
            uniform shifts of the output bias.
        min_delta: an improvement must exceed this to count (reset patience and
            replace the best model). 0 = any improvement (legacy).
        patience_start_step: checkpoints at or before this global step never
            count against patience (the best model is still tracked). An int, or
            "warmup" for the end of the LR warmup. 0 = count from the start (legacy).
        ema_decay: if set (e.g. 0.999), keep an exponential moving average of the
            weights, updated after every optimizer step, and evaluate / select /
            save the EMA weights instead of the raw ones. None = disabled (legacy).

    Every validation pass also logs AP and the F1 at the best threshold. When a
    new best model is saved, its best threshold is written to
    best_model_threshold.json next to it.

    Returns:
        (model, history) — model loaded with best weights, and full training history dict.
    """
    import pickle
    import time

    checkpoint_path = f"{experiment_dir}/training_checkpoint.pt"
    best_model_path = f"{experiment_dir}/best_retweet_gnn_general.pt"
    best_threshold_path = f"{experiment_dir}/best_model_threshold.json"
    history_path = f"{experiment_dir}/training_history.pkl"

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay,
    )

    if scheduler_mode not in ("step", "epoch"):
        raise ValueError(f"scheduler_mode must be 'step' or 'epoch', got {scheduler_mode!r}")
    if lr_schedule not in ("linear", "cosine"):
        raise ValueError(f"lr_schedule must be 'linear' or 'cosine', got {lr_schedule!r}")
    if selection_metric not in _SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {list(_SELECTION_METRICS)}, "
                         f"got {selection_metric!r}")
    _sel_key = _SELECTION_METRICS[selection_metric]
    _higher_is_better = selection_metric != "val_loss"

    def _improved(score, best):
        if best is None:
            return True
        return score > best + min_delta if _higher_is_better else score < best - min_delta

    _use_grad_accum = (gradient_accumulation_steps is not None and gradient_accumulation_steps > 1)
    _accum = gradient_accumulation_steps if _use_grad_accum else 1

    # steps_per_epoch is always in micro-batches (what the loader yields); it
    # drives mid-epoch resume and progress printing.
    steps_per_epoch = len(train_loader)
    opt_steps_per_epoch = max(1, steps_per_epoch // _accum)
    # Unit used for global_step / log_every_n_steps / patience
    _step_unit = "optimizer steps" if count_optimizer_steps else "micro-batches"
    _unit_steps_per_epoch = opt_steps_per_epoch if count_optimizer_steps else steps_per_epoch

    if patience_start_step == "warmup":
        _patience_start = _unit_steps_per_epoch * lr_warmup_epochs
    else:
        _patience_start = int(patience_start_step or 0)

    if scheduler_mode == "step":
        # Same as the 3.2b Optuna notebook: LambdaLR stepped per optimizer step.
        _total_opt_steps = opt_steps_per_epoch * epochs
        _warmup_opt_steps = opt_steps_per_epoch * lr_warmup_epochs

        # Optional re-anchoring set on resume: decay from (step0, factor0) instead of
        # (warmup end, 1.0), so a changed horizon doesn't make the LR jump.
        _lr_anchor = {}

        def _lr_lambda(step):
            if _lr_anchor and step >= _lr_anchor["step"]:
                s0, f0 = _lr_anchor["step"], _lr_anchor["factor"]
                progress = min(1.0, (step - s0) / max(_total_opt_steps - s0, 1))
                if lr_schedule == "cosine":
                    return f0 * 0.5 * (1.0 + np.cos(np.pi * progress))
                return max(0.01, f0 + (0.01 - f0) * progress) if f0 > 0.01 else f0
            if step < _warmup_opt_steps:
                return step / max(_warmup_opt_steps, 1)
            progress = (step - _warmup_opt_steps) / max(_total_opt_steps - _warmup_opt_steps, 1)
            if lr_schedule == "cosine":
                return 0.5 * (1.0 + np.cos(np.pi * progress))
            return max(0.01, 1.0 - progress)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    elif lr_warmup_epochs > 0:
        # Legacy: linear warmup → cosine decay, stepped once per epoch
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=lr_warmup_epochs
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - lr_warmup_epochs)
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[lr_warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ema = _EMA(model, ema_decay) if ema_decay else None

    def _eval_state():
        # Weights to evaluate/select/save: the EMA copy when enabled, else the live model
        return ema.state_dict() if ema is not None else None

    n_train = train_loader.total_samples if hasattr(train_loader, 'total_samples') else '?'
    n_val = val_loader.total_samples if hasattr(val_loader, 'total_samples') else '?'
    print(f"Training on {device} | {n_train} train / {n_val} val samples")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Micro-batches/epoch: {steps_per_epoch} | Optimizer steps/epoch: {opt_steps_per_epoch} | "
          f"Total {_step_unit}: {_unit_steps_per_epoch * epochs}")
    print(f"Logging every {log_every_n_steps} {_step_unit} | patience: {patience} checkpoints "
          f"(= {patience * log_every_n_steps if patience else 'disabled'} {_step_unit})")
    print(f"Model selection: {selection_metric} ({'higher' if _higher_is_better else 'lower'} is better) "
          f"| min_delta: {min_delta} | patience counted after step {_patience_start} "
          f"| EMA weights: {ema_decay if ema_decay else 'off'}")
    if scheduler_mode == "step":
        print(f"LR schedule: per-step, warmup {lr_warmup_epochs} epochs "
              f"({_warmup_opt_steps} optimizer steps, from 0) → {lr_schedule} decay "
              f"| weight_decay: {weight_decay}")
    else:
        print(f"LR schedule: per-epoch (legacy), warmup {lr_warmup_epochs} epochs from 0.1x → cosine "
              f"| weight_decay: {weight_decay}")
    print(f"Train F1 every: {train_f1_every_n_epochs} epochs")

    batch_size = train_loader.batch_size if hasattr(train_loader, 'batch_size') else 256
    if _use_grad_accum:
        print(f"Gradient accumulation: {gradient_accumulation_steps} steps | "
              f"Effective batch size: {batch_size * gradient_accumulation_steps}")

    # Mixed precision setup
    scaler = torch.cuda.amp.GradScaler(enabled=mixed_precision)
    _autocast_device = str(device).split(":")[0]  # "cuda:0" -> "cuda", handles torch.device too
    if mixed_precision:
        print(f"Mixed precision: enabled (float16 autocast + GradScaler)")

    # Use sampled train-eval loader if provided, otherwise fall back to full train_loader
    _train_eval = train_eval_loader if train_eval_loader is not None else train_loader
    _train_eval_label = "sampled" if train_eval_loader is not None else "full"
    n_train_eval = _train_eval.total_samples if hasattr(_train_eval, 'total_samples') else '?'
    print(f"Train-eval loader ({_train_eval_label}): {n_train_eval} samples")

    best_score = None
    best_epoch = 0
    global_step = 0   # in _step_unit (optimizer steps or micro-batches)
    batch_step = 0    # always micro-batches (used for mid-epoch resume)
    running_loss = 0.0
    running_steps = 0
    start_epoch = 1
    steps_since_improvement = 0
    _resume_skip_steps = 0

    _STEP_KEYS = ("step", "train_loss", "val_loss", "val_f1", "val_precision", "val_recall",
                  "val_ap", "val_best_f1", "val_best_threshold")
    _EPOCH_KEYS = ("epoch_step", "epoch_train_loss", "epoch_train_f1",
                   "epoch_train_precision", "epoch_train_recall",
                   "epoch_val_f1", "epoch_val_loss", "epoch_val_precision", "epoch_val_recall",
                   "epoch_val_ap", "epoch_val_best_f1", "epoch_val_best_threshold")
    history = {k: [] for k in _STEP_KEYS + _EPOCH_KEYS}

    def _fmt_best():
        return "n/a" if best_score is None else f"{best_score:.4f}"

    def _save_best(res, epoch_):
        # Persist the selected weights and the decision threshold that goes with them
        torch.save(_eval_state() if ema is not None else model.state_dict(), best_model_path)
        with open(best_threshold_path, "w") as f:
            json.dump({"threshold": res["best_threshold"], "f1_at_threshold": res["best_f1"],
                       "precision_at_threshold": res["best_precision"],
                       "recall_at_threshold": res["best_recall"], "ap": res["ap"],
                       "f1_at_0.5": res["f1"], "selection_metric": selection_metric,
                       "score": best_score, "global_step": global_step, "epoch": epoch_,
                       "ema_decay": ema_decay, "val_samples": res["n"], "val_positives": res["n_pos"]},
                      f, indent=2)

    def _checkpoint(epoch_, **kw):
        _save_checkpoint(checkpoint_path, epoch_, global_step, model, optimizer, scheduler,
                         best_score, steps_since_improvement, batch_step=batch_step,
                         selection_metric=selection_metric, best_epoch=best_epoch,
                         ema_state=ema.state_dict() if ema is not None else None, **kw)

    # Resume from checkpoint if available
    if resume and os.path.exists(checkpoint_path):
        print(f"  Resuming from checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scheduler_mode == "step" and lr_continue_on_resume:
            _sd = ckpt["scheduler_state_dict"]
            _s0 = _sd["last_epoch"]
            _f0 = _sd["_last_lr"][0] / _sd["base_lrs"][0]
            _f_new = _lr_lambda(_s0)
            if _s0 >= _warmup_opt_steps and abs(_f_new - _f0) > 1e-6 * max(_f0, 1e-12):
                _lr_anchor.update(step=_s0, factor=_f0)
                print(f"  LR schedule horizon changed: keeping restored LR {_f0:.4f}x at step {_s0} "
                      f"(new schedule alone would give {_f_new:.4f}x) → {lr_schedule} decay to "
                      f"step {_total_opt_steps}")
        global_step = ckpt["global_step"]
        # Older checkpoints have no batch_step: global_step was in micro-batches then
        batch_step = ckpt.get("batch_step", global_step)
        best_score = ckpt.get("best_score", ckpt.get("best_val_f1"))
        best_epoch = ckpt.get("best_epoch", 0)
        steps_since_improvement = ckpt.get("steps_since_improvement", 0)
        _ckpt_metric = ckpt.get("selection_metric", "f1")
        if _ckpt_metric != selection_metric:
            print(f"  WARNING: checkpoint selected on {_ckpt_metric!r}, now {selection_metric!r} — "
                  f"resetting best score and patience counter.")
            best_score, steps_since_improvement = None, 0
        if ema is not None:
            if ckpt.get("ema_state_dict") is not None:
                ema.load_state_dict(ckpt["ema_state_dict"])
            else:
                ema = _EMA(model, ema_decay)  # start the average from the resumed weights
                print("  (checkpoint has no EMA state — EMA restarted from resumed weights)")
        saved_epoch = ckpt["epoch"]
        if "epoch_batch" in ckpt:
            # New format: explicit position within the epoch
            _steps_completed_in_epoch = (
                steps_per_epoch if ckpt.get("epoch_complete") else ckpt["epoch_batch"])
        elif "loader_state" not in ckpt:
            # Older format, end-of-epoch checkpoint (only mid-epoch ones carry loader_state).
            # The batch-count arithmetic below is unreliable here because the loader's
            # len() is an estimate, so treat it as a completed epoch.
            _steps_completed_in_epoch = steps_per_epoch
        else:
            _steps_before_epoch = (saved_epoch - 1) * steps_per_epoch
            _steps_completed_in_epoch = batch_step - _steps_before_epoch
        if _steps_completed_in_epoch >= steps_per_epoch:
            start_epoch = saved_epoch + 1
        else:
            start_epoch = saved_epoch
            _resume_skip_steps = _steps_completed_in_epoch
            print(f"  Mid-epoch checkpoint: {_steps_completed_in_epoch}/{steps_per_epoch} "
                  f"steps completed in epoch {saved_epoch}")
        # Restore loader state for deterministic mid-epoch resume
        _loader_state = ckpt.get("loader_state")
        if _loader_state is not None and hasattr(train_loader, 'set_resume_state'):
            train_loader.set_resume_state(*_loader_state)
            print(f"  Loader state restored (seed={_loader_state[0]}, chunk={_loader_state[1]})")
        if os.path.exists(history_path):
            with open(history_path, "rb") as f:
                history = pickle.load(f)
            for _k in _STEP_KEYS + _EPOCH_KEYS:
                history.setdefault(_k, [])
            # Drop entries logged after this checkpoint (they will be recomputed)
            _keep = [i for i, st in enumerate(history.get("step", [])) if st <= global_step]
            _n_drop = len(history.get("step", [])) - len(_keep)
            if _n_drop:
                for _k in _STEP_KEYS:
                    if len(history[_k]) == len(history["step"]):
                        history[_k] = [history[_k][i] for i in _keep]
                print(f"  Dropped {_n_drop} history checkpoints logged after step {global_step}")
            print(f"  Restored training history "
                  f"({len(history['step'])} checkpoints, {len(history['epoch_step'])} epochs)")
        print(f"  Resumed at epoch {start_epoch}, global_step {global_step}, "
              f"best {selection_metric} {_fmt_best()}")
        # Older checkpoints have no early_stopped flag: infer it from the patience counter
        # Judge against the *current* patience, so raising it lets an early-stopped run continue
        if patience and steps_since_improvement >= patience:
            print(f"  Checkpoint already early-stopped ({steps_since_improvement} checkpoints "
                  f"without improvement, patience {patience}) — not training further.")
            start_epoch = epochs + 1  # skip the training loop; go straight to the final evaluation
        elif ckpt.get("early_stopped"):
            print(f"  Checkpoint was early-stopped, but patience is now {patience or 'disabled'} "
                  f"({steps_since_improvement} checkpoints without improvement so far) — resuming training.")
    elif resume:
        print(f"  No checkpoint found at {checkpoint_path}, starting from scratch.")

    def _finish(reason_msg):
        print(reason_msg)
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, weights_only=True))
        # Compute final train F1 on best model (using sampled loader)
        print(f"    Computing train F1 on best model (epoch {best_epoch}, {_train_eval_label})...")
        t_train_f1 = time.time()
        final_train_f1, final_train_prec, final_train_rec, _, _, _ = evaluate(model, _train_eval, device)
        print(f"    Train F1 took {_fmt_duration(time.time() - t_train_f1)}")
        print(f"    Best model train F1: {final_train_f1:.4f} (P={final_train_prec:.4f} R={final_train_rec:.4f})")
        history["final_train_f1"] = final_train_f1
        history["final_train_precision"] = final_train_prec
        history["final_train_recall"] = final_train_rec
        history["best_epoch"] = best_epoch
        history["selection_metric"] = selection_metric
        history["best_score"] = best_score
        if os.path.exists(best_threshold_path):
            with open(best_threshold_path) as f:
                history["best_threshold"] = json.load(f)["threshold"]
        with open(history_path, "wb") as f:
            pickle.dump(history, f)
        return model, history

    _last_checkpoint_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_loss_batches = 0
        running_loss = 0.0
        running_steps = 0

        # On mid-epoch resume, process only the remaining portion of the epoch
        _remaining_steps = steps_per_epoch
        _epoch_offset = 0  # batches of this epoch done before a mid-epoch resume
        if _resume_skip_steps > 0:
            _remaining_steps = steps_per_epoch - _resume_skip_steps
            _epoch_offset = _resume_skip_steps
            _resume_skip_steps = 0  # Only the first epoch after resume is partial

        print(f"  Epoch {epoch}/{epochs} — {_remaining_steps} steps"
              + (" (resuming mid-epoch)" if _remaining_steps < steps_per_epoch else ""))
        _epoch_start_time = time.time()

        if _use_grad_accum:
            optimizer.zero_grad()

        for step_in_epoch, batch in enumerate(itertools.islice(train_loader, _remaining_steps), 1):
            batch = batch.to(device)
            with torch.autocast(device_type=_autocast_device, dtype=torch.float16, enabled=mixed_precision):
                logits = model(batch)
                loss = combined_loss(logits, batch.y.float(), class_weights, epoch)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch}, step {step_in_epoch}. "
                    f"Rerun with mixed_precision=False for this model/run."
                )

            if _use_grad_accum:
                scaler.scale(loss / gradient_accumulation_steps).backward()
            else:
                optimizer.zero_grad()
                scaler.scale(loss).backward()

            _did_opt_step = not _use_grad_accum or step_in_epoch % gradient_accumulation_steps == 0
            if _did_opt_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if scheduler_mode == "step":
                    scheduler.step()
                if ema is not None:
                    ema.update(model)

            loss_item = loss.item()
            batch_step += 1
            if count_optimizer_steps:
                if _did_opt_step:
                    global_step += 1
            else:
                global_step += 1
            # Only check the checkpoint condition when global_step just advanced
            _step_advanced = _did_opt_step or not count_optimizer_steps
            running_loss += loss_item
            running_steps += 1
            epoch_loss_sum += loss_item
            epoch_loss_batches += 1
            if step_in_epoch % max(1, _remaining_steps // 10) == 0:
                elapsed = time.time() - _epoch_start_time
                print(f"    step {step_in_epoch}/{_remaining_steps} — "
                      f"loss: {loss_item:.4f} — {elapsed:.0f}s elapsed")

            # Periodic checkpoint
            if _step_advanced and global_step % log_every_n_steps == 0:
                avg_loss = running_loss / running_steps
                print(f"\n  --- Checkpoint at step {global_step} ({_step_unit}) "
                      f"(epoch {epoch}/{epochs}, micro-batch {step_in_epoch}/{_remaining_steps}) ---")
                _steps_elapsed = time.time() - _last_checkpoint_time
                print(f"    ⏱ Time since last checkpoint: {_fmt_duration(_steps_elapsed)}")
                print(f"    Computing val F1 + val loss (single pass"
                      f"{', EMA weights' if ema is not None else ''})...")
                t_val = time.time()
                with _weights_swapped(model, _eval_state()):
                    res = evaluate_scores(model, val_loader, device,
                                          class_weights=class_weights, epoch=epoch)
                print(f"    Val eval took {_fmt_duration(time.time() - t_val)}")
                gate_val = model.effective_gate()

                score = res[_sel_key]
                _counting = global_step > _patience_start
                if _improved(score, best_score):
                    best_score = score
                    best_epoch = epoch
                    steps_since_improvement = 0
                    _save_best(res, epoch)
                elif _counting:
                    steps_since_improvement += 1

                print(f"    Loss: {avg_loss:.4f} | Val Loss: {res['loss']:.4f} | "
                      f"Val F1: {res['f1']:.4f} (P={res['precision']:.4f} R={res['recall']:.4f}) | "
                      f"AP: {res['ap']:.4f} | F1@thr: {res['best_f1']:.4f} (thr={res['best_threshold']:.3f}) | "
                      f"Best {selection_metric}: {_fmt_best()} | "
                      f"Gate: {gate_val:.4f} | "
                      f"No improvement: {steps_since_improvement}/{patience}"
                      + ("" if _counting else " (warmup — not counted)"))

                history["step"].append(global_step)
                history["train_loss"].append(avg_loss)
                history["val_loss"].append(res["loss"])
                history["val_f1"].append(res["f1"])
                history["val_precision"].append(res["precision"])
                history["val_recall"].append(res["recall"])
                history["val_ap"].append(res["ap"])
                history["val_best_f1"].append(res["best_f1"])
                history["val_best_threshold"].append(res["best_threshold"])

                # Save history after each checkpoint (not just end-of-epoch)
                with open(history_path, "wb") as f:
                    pickle.dump(history, f)
                if on_checkpoint:
                    on_checkpoint(history, global_step, is_epoch_end=False)

                _loader_st = train_loader.get_state() if hasattr(train_loader, 'get_state') else None

                # Early stopping
                if patience and steps_since_improvement >= patience:
                    _checkpoint(epoch, loader_state=_loader_st,
                                epoch_batch=_epoch_offset + step_in_epoch, early_stopped=True)
                    return _finish(
                        f"\n  Early stopping: no {selection_metric} improvement for {patience} "
                        f"consecutive checkpoints. Best {selection_metric}: {_fmt_best()}")

                # Save a resumable checkpoint so a killed job loses at most one interval
                _checkpoint(epoch, loader_state=_loader_st, epoch_batch=_epoch_offset + step_in_epoch)

                running_loss = 0.0
                running_steps = 0
                _last_checkpoint_time = time.time()
                gc.collect()
                torch.cuda.empty_cache()
                model.train()

        # Flush any remaining accumulated gradients at epoch boundary
        if _use_grad_accum and step_in_epoch % gradient_accumulation_steps != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scheduler_mode == "step":
                scheduler.step()
            if ema is not None:
                ema.update(model)
            if count_optimizer_steps:
                global_step += 1

        if scheduler_mode == "epoch":
            scheduler.step()

        # Free GPU cache between training and evaluation
        gc.collect()
        torch.cuda.empty_cache()

        epoch_train_loss = epoch_loss_sum / max(epoch_loss_batches, 1)

        # End-of-epoch evaluation (on the same weights that are selected/saved)
        print(f"\n  === End of epoch {epoch}/{epochs} ===")
        _epoch_elapsed = time.time() - _last_checkpoint_time
        print(f"    ⏱ Time since last checkpoint: {_fmt_duration(_epoch_elapsed)}")
        _compute_train_f1 = (train_f1_every_n_epochs is not None
                             and epoch % train_f1_every_n_epochs == 0)
        with _weights_swapped(model, _eval_state()):
            if _compute_train_f1:
                print(f"    Computing train F1 ({_train_eval_label})...")
                t_train_f1 = time.time()
                train_f1, train_prec, train_rec, _, _, _ = evaluate(model, _train_eval, device)
                print(f"    Train F1 took {_fmt_duration(time.time() - t_train_f1)}")
            else:
                train_f1 = None
                train_prec = None
                train_rec = None

            print(f"    Computing val F1 + val loss (single pass)...")
            t_val = time.time()
            res = evaluate_scores(model, val_loader, device, class_weights=class_weights, epoch=epoch)
            print(f"    Val eval took {_fmt_duration(time.time() - t_val)}")

        if _improved(res[_sel_key], best_score):
            best_score = res[_sel_key]
            best_epoch = epoch
            steps_since_improvement = 0
            _save_best(res, epoch)

        gate_val = model.effective_gate()
        _train_part = f"Train F1: {train_f1:.4f} | " if train_f1 is not None else ""
        print(f"    Train Loss: {epoch_train_loss:.4f} | {_train_part}"
              f"Val F1: {res['f1']:.4f} | Val Loss: {res['loss']:.4f} | "
              f"AP: {res['ap']:.4f} | F1@thr: {res['best_f1']:.4f} (thr={res['best_threshold']:.3f}) | "
              f"Best {selection_metric}: {_fmt_best()} | Gate: {gate_val:.4f}")

        history["epoch_step"].append(global_step)
        history["epoch_train_loss"].append(epoch_train_loss)
        history["epoch_train_f1"].append(train_f1)
        history["epoch_train_precision"].append(train_prec)
        history["epoch_train_recall"].append(train_rec)
        history["epoch_val_f1"].append(res["f1"])
        history["epoch_val_loss"].append(res["loss"])
        history["epoch_val_precision"].append(res["precision"])
        history["epoch_val_recall"].append(res["recall"])
        history["epoch_val_ap"].append(res["ap"])
        history["epoch_val_best_f1"].append(res["best_f1"])
        history["epoch_val_best_threshold"].append(res["best_threshold"])

        # Save checkpoint
        _checkpoint(epoch, epoch_complete=True)
        with open(history_path, "wb") as f:
            pickle.dump(history, f)
        if on_checkpoint:
            on_checkpoint(history, global_step, is_epoch_end=True)
        print(f"    Checkpoint saved (epoch {epoch}, step {global_step}, "
              f"best {selection_metric} {_fmt_best()})")
        _last_checkpoint_time = time.time()

    return _finish(f"\nTraining complete. Best {selection_metric}: {_fmt_best()} | Total steps: {global_step}")


def _save_checkpoint(path, epoch, global_step, model, optimizer, scheduler,
                    best_score, steps_since_improvement, loader_state=None,
                    batch_step=None, epoch_batch=None, epoch_complete=False,
                    early_stopped=False, selection_metric="f1", best_epoch=0,
                    ema_state=None):
    """Helper to save a training checkpoint.

    epoch_batch: micro-batches completed in `epoch` (for mid-epoch resume).
    epoch_complete: True for end-of-epoch checkpoints (resume starts at epoch + 1).
    best_score is also stored as "best_val_f1" for older readers.
    """
    data = {
        "epoch": epoch,
        "global_step": global_step,
        "batch_step": global_step if batch_step is None else batch_step,
        "epoch_complete": epoch_complete,
        "early_stopped": early_stopped,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_score": best_score,
        "best_val_f1": best_score,
        "selection_metric": selection_metric,
        "best_epoch": best_epoch,
        "steps_since_improvement": steps_since_improvement,
    }
    if ema_state is not None:
        data["ema_state_dict"] = ema_state
    if loader_state is not None:
        data["loader_state"] = loader_state
    if epoch_batch is not None or epoch_complete:
        data["epoch_batch"] = epoch_batch if epoch_batch is not None else 0
    # Write atomically so a job killed mid-save doesn't corrupt the checkpoint
    tmp_path = f"{path}.tmp"
    torch.save(data, tmp_path)
    os.replace(tmp_path, path)
