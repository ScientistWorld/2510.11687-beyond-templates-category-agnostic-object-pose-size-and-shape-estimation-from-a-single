"""Scaled implementation of the paper's category-agnostic RGB-D pose / size / shape network.

Pipeline (Sec. 3 and App. 6.1 of the paper):
  frozen dense visual features (CLIP ViT-L/14 here, RADIOv2.5 in the paper; layers 8/16/23,
  learnable layer weights + light conv block) indexed at each point's pixel (DenseFusion style)
  -> concatenated with point coordinates (1024 points)
  -> DGCNN grouper with two farthest-point downsampling stages 1024 -> 512 -> 128 tokens
  -> Transformer encoder whose first block adds kNN geometric attention and whose feed-forward
     layers are top-2-of-8 Mixture-of-Experts
  -> max-pooled global feature
  -> three parallel MLP heads: rotation (continuous 6D), translation, size
  -> shape branch: 512 candidate points regressed by an MLP (P_coarse), concatenated with 512
     input points, scored by a sigmoid confidence MLP, top-512 selected (P_fuse), each expanded
     to 4 points by folding with the global feature (P_dense, 2048 points).
Loss: L = Chamfer_L1(P_coarse) + Chamfer_L1(P_dense) + symmetry-aware SmoothL1 on the first two
rotation columns + SmoothL1 translation + SmoothL1 size (all weights 1), plus a small auxiliary
BCE that trains the selection confidence (the paper does not say how it is supervised).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

L_SCALE = 0.1  # metres per normalised unit inside the network
RES = 112


# ----------------------------------------------------------------------------- geometry helpers

def rotation_6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def index_points(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    batch = torch.arange(b, device=x.device).view(b, *([1] * (idx.dim() - 1)))
    return x[batch, idx]


def knn_idx(q: torch.Tensor, k_pts: torch.Tensor, k: int) -> torch.Tensor:
    with torch.no_grad():
        d = torch.cdist(q.float(), k_pts.float())
        return d.topk(k=min(k, k_pts.shape[1]), dim=-1, largest=False).indices


@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, m: int) -> torch.Tensor:
    xyz = xyz.float()
    b, n, _ = xyz.shape
    idx = torch.zeros(b, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, n), float("inf"), device=xyz.device)
    far = torch.zeros(b, dtype=torch.long, device=xyz.device)
    bi = torch.arange(b, device=xyz.device)
    for i in range(m):
        idx[:, i] = far
        c = xyz[bi, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


def chamfer_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PoinTr-style CD-L1 (mean Euclidean nearest-neighbour distance, both directions), per example."""
    a = a.float()
    b = b.float()
    d2 = (a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :] - 2.0 * a @ b.transpose(1, 2)
    d2 = d2.clamp_min(0.0)
    d_ab = torch.sqrt(d2.min(dim=2).values + 1e-10).mean(dim=1)
    d_ba = torch.sqrt(d2.min(dim=1).values + 1e-10).mean(dim=1)
    return 0.5 * (d_ab + d_ba)


# ----------------------------------------------------------------------------- visual features

class DenseVisualEncoder(nn.Module):
    def __init__(self, model_dir: str, out_dim: int = 256, layers=(8, 16, 23)):
        super().__init__()
        if not (Path(model_dir) / "config.json").exists():
            raise FileNotFoundError(f"visual backbone weights not found in {model_dir}; run scripts/download.sh")
        from transformers import CLIPVisionModel

        self.clip = CLIPVisionModel.from_pretrained(model_dir, local_files_only=True)
        self.clip.requires_grad_(False)
        self.clip.eval()
        hidden = int(self.clip.config.hidden_size)
        self.layers = tuple(layers)
        self.layer_logits = nn.Parameter(torch.zeros(len(self.layers)))
        self.block = nn.Sequential(nn.Conv2d(hidden, out_dim, 1), nn.GELU(), nn.Conv2d(out_dim, out_dim, 3, padding=1))
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip.eval()
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            hs = self.clip(pixel_values=x, output_hidden_states=True).hidden_states
            maps = [hs[i][:, 1:, :] for i in self.layers]
        w = torch.softmax(self.layer_logits, dim=0)
        fused = sum(w[i] * maps[i] for i in range(len(maps)))
        b, t, c = fused.shape
        side = int(math.isqrt(t))
        fmap = fused.transpose(1, 2).reshape(b, c, side, side)
        return self.block(fmap)


def gather_point_features(fmap: torch.Tensor, uv: torch.Tensor, res: int = RES) -> torch.Tensor:
    grid = (uv / res) * 2.0 - 1.0
    out = F.grid_sample(fmap.float(), grid.unsqueeze(2).float(), mode="bilinear", align_corners=False)
    return out.squeeze(-1).transpose(1, 2)


# ----------------------------------------------------------------------------- DGCNN grouper

class EdgeConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 16):
        super().__init__()
        self.k = k
        self.lin = nn.Linear(2 * cin, cout, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, q_xyz, q_f, k_xyz, k_f):
        idx = knn_idx(q_xyz, k_xyz, self.k)
        nb = index_points(k_f, idx)
        ctr = q_f.unsqueeze(2).expand_as(nb)
        y = self.lin(torch.cat([nb - ctr, ctr], dim=-1))
        shp = y.shape
        y = self.bn(y.reshape(-1, shp[-1])).reshape(shp)
        return self.act(y).max(dim=2).values


class DGCNNGrouper(nn.Module):
    """PoinTr-style DGCNN grouper: 1024 -> 512 -> 128 points with graph convolutions."""

    def __init__(self, in_dim: int, k: int = 16, n_mid: int = 512, n_tokens: int = 128):
        super().__init__()
        self.n_mid, self.n_tokens = n_mid, n_tokens
        self.input_trans = nn.Linear(in_dim, 32)
        self.l1 = EdgeConv(32, 64, k)
        self.l2 = EdgeConv(64, 64, k)
        self.l3 = EdgeConv(64, 128, k)
        self.l4 = EdgeConv(128, 128, k)

    def forward(self, xyz, feat):
        f = self.input_trans(feat)
        f = self.l1(xyz, f, xyz, f)
        i1 = farthest_point_sample(xyz, self.n_mid)
        x1 = index_points(xyz, i1)
        f1 = self.l2(x1, index_points(f, i1), xyz, f)
        f1 = self.l3(x1, f1, x1, f1)
        i2 = farthest_point_sample(x1, self.n_tokens)
        x2 = index_points(x1, i2)
        f2 = self.l4(x2, index_points(f1, i2), x1, f1)
        return x1, x2, f2


# ----------------------------------------------------------------------------- transformer + MoE

class MoEFeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, experts: int = 8, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(dim, experts)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
                                      for _ in range(experts)])

    def forward(self, x):
        logits = self.router(x)
        top_v, top_i = logits.topk(self.top_k, dim=-1)
        gate = torch.softmax(top_v.float(), dim=-1).to(x.dtype)
        y = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            w = (gate * (top_i == e)).sum(-1, keepdim=True)
            y = y + w * expert(x)
        return y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, use_moe: bool, geometric: bool, k_geo: int = 8):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ff = MoEFeedForward(dim, 4 * dim) if use_moe else nn.Sequential(
            nn.Linear(dim, 8 * dim), nn.GELU(), nn.Linear(8 * dim, dim))
        self.geometric = geometric
        self.k_geo = k_geo
        if geometric:
            self.geo = nn.Sequential(nn.Linear(2 * dim, dim), nn.LeakyReLU(0.2))
            self.merge = nn.Linear(2 * dim, dim)

    def forward(self, x, pos, xyz):
        h = self.n1(x + pos)
        a = self.attn(h, h, h, need_weights=False)[0]
        if self.geometric:
            idx = knn_idx(xyz, xyz, self.k_geo)
            nb = index_points(h, idx)
            ctr = h.unsqueeze(2).expand_as(nb)
            g = self.geo(torch.cat([nb - ctr, ctr], dim=-1)).max(dim=2).values
            a = self.merge(torch.cat([a, g], dim=-1))
        x = x + a
        return x + self.ff(self.n2(x))


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


# ----------------------------------------------------------------------------- full network

class PoseShapeNet(nn.Module):
    def __init__(self, visual_model_dir: str = "data/downloads/clip-vit-large-patch14", use_rgb: bool = True,
                 use_moe: bool = True, use_shape: bool = True, visual_dim: int = 256, dim: int = 256,
                 depth: int = 6, heads: int = 8, global_dim: int = 512, n_coarse: int = 512, n_dense: int = 2048):
        super().__init__()
        self.use_rgb, self.use_shape = use_rgb, use_shape
        self.n_coarse, self.n_dense = n_coarse, n_dense
        self.visual = DenseVisualEncoder(visual_model_dir, visual_dim) if use_rgb else None
        self.grouper = DGCNNGrouper(3 + (visual_dim if use_rgb else 0))
        self.token_proj = nn.Linear(128, dim)
        self.pos = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, dim))
        self.blocks = nn.ModuleList([EncoderBlock(dim, heads, use_moe, geometric=(i == 0)) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.expand = nn.Linear(dim, global_dim)
        self.rot_head = mlp(global_dim, 256, 6)
        self.trans_head = mlp(global_dim, 256, 3)
        self.size_head = mlp(global_dim, 256, 3)
        if use_shape:
            self.cand_head = nn.Sequential(nn.Linear(global_dim, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(),
                                           nn.Linear(1024, n_coarse * 3))
            self.rank = nn.Sequential(nn.Linear(global_dim + 3, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(),
                                      nn.Linear(64, 1))
            self.fold = nn.Sequential(nn.Linear(global_dim + 3 + 2, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(),
                                      nn.Linear(128, 3))
            self.register_buffer("fold_grid", torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]) * 0.05)

    def forward(self, image_u8: torch.Tensor, points: torch.Tensor, uv: torch.Tensor) -> dict[str, torch.Tensor]:
        points = points.float()
        b = points.shape[0]
        centroid = points.mean(dim=1)
        p = (points - centroid[:, None]) / L_SCALE
        feats = [p]
        if self.use_rgb:
            img = image_u8.permute(0, 3, 1, 2).float() / 255.0
            feats.append(gather_point_features(self.visual(img), uv, image_u8.shape[1]).to(p.dtype))
        x1, x2, f2 = self.grouper(p, torch.cat(feats, dim=-1))
        tok = self.token_proj(f2)
        pos = self.pos(x2)
        for blk in self.blocks:
            tok = blk(tok, pos, x2)
        g = self.expand(self.norm(tok)).max(dim=1).values

        r6 = self.rot_head(g).float()
        out = {
            "centroid": centroid,
            "rotation6d": r6,
            "rotation": rotation_6d_to_matrix(r6),
            "translation": centroid + self.trans_head(g).float() * L_SCALE,
            "size": F.softplus(self.size_head(g).float()) * L_SCALE,
        }
        if self.use_shape:
            cand = self.cand_head(g).float().view(b, self.n_coarse, 3)
            pool = torch.cat([cand, x1.float()], dim=1)
            gf = g[:, None, :].expand(-1, pool.shape[1], -1)
            logit = self.rank(torch.cat([gf, pool.to(g.dtype)], dim=-1)).squeeze(-1).float()
            idx = logit.topk(self.n_coarse, dim=1).indices
            fused = index_points(pool, idx)
            g4 = g[:, None, None, :].expand(-1, self.n_coarse, 4, -1)
            p4 = fused[:, :, None, :].expand(-1, -1, 4, -1)
            grid = self.fold_grid.view(1, 1, 4, 2).expand(b, self.n_coarse, 4, 2)
            off = self.fold(torch.cat([g4, p4.to(g.dtype), grid.to(g.dtype)], dim=-1)).float()
            dense = (p4 + off).reshape(b, -1, 3)
            out.update({"coarse_norm": cand, "pool_norm": pool, "conf_logit": logit, "dense_norm": dense,
                        "coarse": cand * L_SCALE + centroid[:, None], "dense": dense * L_SCALE + centroid[:, None]})
        else:
            reps = self.n_dense // points.shape[1] + 1
            out["dense"] = points.repeat(1, reps, 1)[:, : self.n_dense]
        return out


# ----------------------------------------------------------------------------- loss

SYM_NONE, SYM_CN, SYM_CN_FLIP, SYM_CYL, SYM_CYL_FLIP = 0, 1, 2, 3, 4
MAX_N = 9
M_SYM = 72
CYL_STEPS = 36


def _ry(a: float) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def build_symmetry_table() -> tuple[torch.Tensor, torch.Tensor]:
    """(5*MAX_N, M_SYM, 3, 3) candidate object-frame symmetries and their validity mask."""
    flip = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    table = torch.eye(3).repeat(5 * MAX_N, M_SYM, 1, 1)
    valid = torch.zeros(5 * MAX_N, M_SYM, dtype=torch.bool)
    for kind in range(5):
        for n in range(MAX_N):
            if kind == SYM_NONE:
                mats = [torch.eye(3)]
            elif kind in (SYM_CN, SYM_CN_FLIP):
                nn_ = max(n, 1)
                mats = [_ry(2 * math.pi * k / nn_) for k in range(nn_)]
            else:
                mats = [_ry(2 * math.pi * k / CYL_STEPS) for k in range(CYL_STEPS)]
            if kind in (SYM_CN_FLIP, SYM_CYL_FLIP):
                mats = mats + [m @ flip for m in mats]
            code = kind * MAX_N + n
            for j, m in enumerate(mats[:M_SYM]):
                table[code, j] = m
                valid[code, j] = True
    return table, valid


class PoseShapeLoss(nn.Module):
    def __init__(self, use_shape: bool = True, beta: float = 0.1, conf_weight: float = 0.1, conf_radius: float = 0.1):
        super().__init__()
        table, valid = build_symmetry_table()
        self.register_buffer("sym_table", table, persistent=False)
        self.register_buffer("sym_valid", valid, persistent=False)
        self.use_shape, self.beta = use_shape, beta
        self.conf_weight, self.conf_radius = conf_weight, conf_radius

    def forward(self, pred: dict, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        beta = self.beta
        code = batch["sym_kind"] * MAX_N + batch["sym_n"].clamp(0, MAX_N - 1)
        S = self.sym_table[code]
        valid = self.sym_valid[code]
        Rg = batch["rotation"][:, None] @ S
        tgt = torch.cat([Rg[..., :, 0], Rg[..., :, 1]], dim=-1)
        Rp = pred["rotation"]
        cur = torch.cat([Rp[..., :, 0], Rp[..., :, 1]], dim=-1)[:, None]
        per = F.smooth_l1_loss(cur.expand_as(tgt), tgt, beta=beta, reduction="none").mean(-1)
        per = per.masked_fill(~valid, float("inf"))
        rot = per.min(dim=1).values.mean()
        trans = F.smooth_l1_loss(pred["translation"] / L_SCALE, batch["translation"] / L_SCALE, beta=beta)
        size = F.smooth_l1_loss(pred["size"] / L_SCALE, batch["size"] / L_SCALE, beta=beta)
        loss = rot + trans + size
        parts = {"rot": rot, "trans": trans, "size": size}
        if self.use_shape:
            c = pred["centroid"][:, None]
            dense_gt = (batch["dense"] - c) / L_SCALE
            coarse_gt = dense_gt[:, : self.n_coarse_gt(pred)]
            rec1 = chamfer_l1(pred["coarse_norm"], coarse_gt).mean()
            rec2 = chamfer_l1(pred["dense_norm"], dense_gt).mean()
            with torch.no_grad():
                pool = pred["pool_norm"].float()
                d2 = (pool * pool).sum(-1)[:, :, None] + (dense_gt * dense_gt).sum(-1)[:, None] - 2 * pool @ dense_gt.transpose(1, 2)
                target = (d2.clamp_min(0).min(dim=2).values.sqrt() < self.conf_radius).float()
            conf = F.binary_cross_entropy_with_logits(pred["conf_logit"], target)
            loss = loss + rec1 + rec2 + self.conf_weight * conf
            parts.update({"recon_coarse": rec1, "recon_dense": rec2, "conf": conf})
        parts["loss"] = loss
        return loss, {k: float(v.detach()) for k, v in parts.items()}

    @staticmethod
    def n_coarse_gt(pred: dict) -> int:
        return int(pred["coarse_norm"].shape[1])
