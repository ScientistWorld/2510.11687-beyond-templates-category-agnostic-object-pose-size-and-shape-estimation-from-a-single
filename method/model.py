"""Scaled implementation of the paper's RGB-D Transformer-MoE pose/shape model."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


def rotation_6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def chamfer_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    dist = torch.cdist(a, b, p=1)
    return 0.5 * (dist.min(dim=2).values.mean() + dist.min(dim=1).values.mean())


class FrozenPatchEncoder(nn.Module):
    """Fallback frozen dense visual encoder used when CLIP weights are absent."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=4, padding=3), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, out_dim, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((14, 14)),
        )
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


class DenseVisualEncoder(nn.Module):
    def __init__(self, model_dir: str | None, out_dim: int):
        super().__init__()
        self.use_clip = False
        if model_dir and Path(model_dir).exists():
            try:
                from transformers import CLIPVisionModel
                self.clip = CLIPVisionModel.from_pretrained(model_dir, local_files_only=True)
                self.clip.eval()
                for p in self.clip.parameters():
                    p.requires_grad = False
                hidden = int(self.clip.config.hidden_size)
                self.layer_weights = nn.Parameter(torch.zeros(3))
                self.proj = nn.Conv2d(hidden, out_dim, 1)
                self.use_clip = True
            except Exception:
                self.use_clip = False
        if not self.use_clip:
            self.fallback = FrozenPatchEncoder(out_dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if not self.use_clip:
            return self.fallback(image)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=image.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=image.device).view(1, 3, 1, 1)
        x = (image - mean) / std
        with torch.no_grad():
            out = self.clip(pixel_values=x, output_hidden_states=True)
            hs = out.hidden_states
            picks = [min(8, len(hs) - 1), min(16, len(hs) - 1), min(23, len(hs) - 1)]
            maps = [hs[i][:, 1:, :] for i in picks]
        weights = torch.softmax(self.layer_weights, dim=0)
        fused = sum(w * m for w, m in zip(weights, maps))
        side = int(math.sqrt(fused.shape[1]))
        return self.proj(fused.transpose(1, 2).reshape(fused.shape[0], fused.shape[2], side, side))


def gather_point_features(feature_map: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feature_map.shape
    grid = uv.clone()
    grid[..., 0] = grid[..., 0] / 223.0 * 2.0 - 1.0
    grid[..., 1] = grid[..., 1] / 223.0 * 2.0 - 1.0
    sampled = F.grid_sample(feature_map, grid.view(b, -1, 1, 2), align_corners=True)
    return sampled.squeeze(-1).transpose(1, 2)


def knn_idx(x: torch.Tensor, k: int) -> torch.Tensor:
    with torch.no_grad():
        dist = torch.cdist(x[..., :3], x[..., :3])
        return dist.topk(k=k + 1, largest=False).indices[..., 1:]


class GraphBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, k: int = 12):
        super().__init__()
        self.k = k
        self.edge = nn.Sequential(nn.Linear(in_dim * 2, out_dim), nn.BatchNorm1d(out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        idx = knn_idx(x, min(self.k, n - 1))
        batch = torch.arange(b, device=x.device).view(b, 1, 1)
        neigh = x[batch, idx]
        center = x.unsqueeze(2).expand_as(neigh)
        edge = torch.cat([center, neigh - center], dim=-1)
        y = self.edge(edge.reshape(-1, d * 2)).reshape(b, n, edge.shape[2], -1).max(dim=2).values
        return y


class DGCNNTokenizer(nn.Module):
    def __init__(self, in_dim: int, token_dim: int = 128, num_tokens: int = 64):
        super().__init__()
        self.num_tokens = num_tokens
        self.g1 = GraphBlock(in_dim, 128)
        self.g2 = GraphBlock(128, token_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.g1(x)
        x = self.g2(x)
        if x.shape[1] <= self.num_tokens:
            return x
        idx = torch.linspace(0, x.shape[1] - 1, self.num_tokens, device=x.device).long()
        return x.index_select(1, idx)


class MoEFeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, experts: int = 8, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(dim, experts)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)) for _ in range(experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.softmax(self.router(x), dim=-1)
        vals, idx = scores.topk(self.top_k, dim=-1)
        y = torch.zeros_like(x)
        for expert_id, expert in enumerate(self.experts):
            mask = idx == expert_id
            if mask.any():
                weights = (vals * mask.float()).sum(dim=-1, keepdim=True)
                y = y + expert(x) * weights
        return y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, use_moe: bool = True):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ff = MoEFeedForward(dim, dim * 4) if use_moe else nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.attn(self.n1(x), self.n1(x), self.n1(x), need_weights=False)
        x = x + y
        return x + self.ff(self.n2(x))


class PoseShapeNet(nn.Module):
    def __init__(
        self,
        visual_model_dir: str | None = "data/downloads/clip-vit-large-patch14",
        visual_dim: int = 128,
        token_dim: int = 128,
        num_tokens: int = 64,
        depth: int = 3,
        use_rgb: bool = True,
        use_moe: bool = True,
        use_shape_head: bool = True,
        dense_points: int = 512,
    ):
        super().__init__()
        self.use_rgb = use_rgb
        self.use_shape_head = use_shape_head
        self.dense_points = dense_points
        self.visual = DenseVisualEncoder(visual_model_dir if use_rgb else None, visual_dim)
        in_dim = 3 + (visual_dim if use_rgb else 0)
        self.tokenizer = DGCNNTokenizer(in_dim, token_dim, num_tokens)
        self.blocks = nn.ModuleList([EncoderBlock(token_dim, 4, use_moe) for _ in range(depth)])
        self.pose = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim), nn.GELU(), nn.Linear(token_dim, 12))
        self.candidate = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, token_dim * 2), nn.GELU(), nn.Linear(token_dim * 2, 256 * 3))
        self.rank = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, 1))
        self.fold = nn.Sequential(nn.Linear(token_dim + 3 + 2, 128), nn.GELU(), nn.Linear(128, 3))
        grid = torch.tensor([[-0.05, -0.05], [-0.05, 0.05], [0.05, -0.05], [0.05, 0.05]], dtype=torch.float32)
        self.register_buffer("fold_grid", grid)

    def forward(self, image: torch.Tensor, points: torch.Tensor, uv: torch.Tensor) -> dict[str, torch.Tensor]:
        point_center = points.mean(dim=1)
        centered_points = points - point_center[:, None, :]
        point_extent = centered_points.abs().quantile(0.95, dim=1) * 2.0
        feats = []
        if self.use_rgb:
            feats.append(gather_point_features(self.visual(image), uv))
        fused = torch.cat([points] + feats, dim=-1) if feats else points
        tokens = self.tokenizer(fused)
        for block in self.blocks:
            tokens = block(tokens)
        global_feat = tokens.max(dim=1).values
        pose = self.pose(global_feat)
        coarse_candidates = self.candidate(global_feat).reshape(points.shape[0], 256, 3)
        pool = torch.cat([coarse_candidates, centered_points[:, :256]], dim=1)
        scores = self.rank(pool).squeeze(-1)
        idx = scores.topk(128, dim=1).indices
        batch = torch.arange(points.shape[0], device=points.device).view(-1, 1)
        coarse = pool[batch, idx]
        g = global_feat[:, None, None, :].expand(-1, coarse.shape[1], 4, -1)
        p = coarse[:, :, None, :].expand(-1, -1, 4, -1)
        grid = self.fold_grid.view(1, 1, 4, 2).expand(points.shape[0], coarse.shape[1], -1, -1)
        dense = p + self.fold(torch.cat([g, p, grid], dim=-1)).reshape(points.shape[0], -1, 4, 3)
        dense = dense.reshape(points.shape[0], -1, 3)
        translation = point_center + 0.35 * torch.tanh(pose[:, 6:9])
        size = torch.clamp(point_extent + 0.35 * torch.tanh(pose[:, 9:12]), min=0.05)
        return {
            "rotation6d": pose[:, :6],
            "rotation": rotation_6d_to_matrix(pose[:, :6]),
            "translation": translation,
            "size": size,
            "coarse": coarse,
            "dense": dense,
        }


def loss_fn(pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], use_shape: bool = True) -> tuple[torch.Tensor, dict[str, float]]:
    rot_loss = F.smooth_l1_loss(pred["rotation6d"], batch["rotation6d"])
    trans_loss = F.smooth_l1_loss(pred["translation"], batch["translation"])
    size_loss = F.smooth_l1_loss(pred["size"], batch["size"])
    recon = pred["translation"].new_tensor(0.0)
    if use_shape:
        dense_gt = batch["dense"]
        recon = chamfer_l1(pred["dense"], dense_gt) + chamfer_l1(pred["coarse"], batch["coarse"])
    loss = rot_loss + trans_loss + size_loss + 0.5 * recon
    return loss, {"loss": float(loss.detach()), "rot_loss": float(rot_loss.detach()), "trans_loss": float(trans_loss.detach()), "size_loss": float(size_loss.detach()), "recon_loss": float(recon.detach())}
