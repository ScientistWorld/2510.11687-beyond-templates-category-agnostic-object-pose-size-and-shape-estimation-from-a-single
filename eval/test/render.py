"""Scene sampling and RGB-D rendering for the procedural pose/size/shape benchmark.

One example = one object resting on a support surface, seen by a pinhole
RGB-D camera.  The renderer produces a square crop around the object:

  rgb    (RES, RES, 3) uint8   shaded colour crop (object, background, occluder)
  depth  (RES, RES)    uint16  measured depth in millimetres inside the object
                               mask, 0 where the sensor returned nothing
  mask   (RES, RES)    bool    visible-object segmentation (from the colour image)
  K      (4,)          float32 crop intrinsics fx, fy, cx, cy (pixels)

plus the labels (camera-frame rotation, translation of the box centre, box
size, symmetry, complete surface samples).  The depth sensor model adds
range-dependent noise, millimetre quantisation, edge dropout, speckle
dropout and large material-induced holes (reflective / transparent
surfaces), so the colour crop sometimes shows object regions the depth map
misses.
"""

from __future__ import annotations

import math

import numpy as np

from .shapes import Family, rx, ry, rz, sample_surface

RES = 112
N_DENSE = 2048
N_DENSE_EVAL = 8192
N_RENDER = 40000


def _rot_axis_angle(axis: np.ndarray, ang: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)


def _hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return np.array([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i], dtype=np.float64)


def _resize_bilinear(img: np.ndarray, out: int) -> np.ndarray:
    h, w = img.shape
    ys = np.linspace(0, h - 1, out)
    xs = np.linspace(0, w - 1, out)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    a = img[y0][:, x0]
    b = img[y0][:, x1]
    c = img[y1][:, x0]
    d = img[y1][:, x1]
    return (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy


def _shift(a: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    ys = slice(max(dy, 0), h + min(dy, 0))
    yd = slice(max(-dy, 0), h + min(-dy, 0))
    xs = slice(max(dx, 0), w + min(dx, 0))
    xd = slice(max(-dx, 0), w + min(-dx, 0))
    out[ys, xs] = a[yd, xd]
    return out


NEIGH8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NEIGH4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def camera_rotation(elevation: float, roll: float) -> np.ndarray:
    """World (y up) -> OpenCV camera (x right, y down, z forward) rotation."""
    f = np.array([0.0, -math.sin(elevation), math.cos(elevation)])
    down = np.array([0.0, -1.0, 0.0])
    y_cam = down - (down @ f) * f
    y_cam /= np.linalg.norm(y_cam)
    x_cam = np.cross(y_cam, f)
    return rz(roll) @ np.stack([x_cam, y_cam, f])


def _albedo_fn(rng: np.random.Generator, n_parts: int, size: np.ndarray):
    def color():
        return _hsv_to_rgb(rng.random(), rng.uniform(0.15, 0.9), rng.uniform(0.25, 0.95))

    base = np.stack([color() for _ in range(n_parts)]) if rng.random() < 0.4 else np.repeat(color()[None], n_parts, 0)
    pattern = rng.choice(["plain", "stripes", "checker", "decal"], p=[0.35, 0.25, 0.15, 0.25])
    period = rng.uniform(0.01, 0.05)
    stripe_axis = int(rng.choice([0, 1, 2], p=[0.2, 0.6, 0.2]))
    second = color()
    half = size / 2.0

    def fn(canon: np.ndarray, pid: np.ndarray) -> np.ndarray:
        alb = base[pid].copy()
        if pattern == "stripes":
            band = np.sin(2 * math.pi * canon[:, stripe_axis] / period) > 0
            alb[band] = 0.55 * alb[band] + 0.45 * second
        elif pattern == "checker":
            cell = (np.floor(canon[:, 0] / period) + np.floor(canon[:, 1] / period) + np.floor(canon[:, 2] / period)) % 2 == 0
            alb[cell] *= 0.6
        elif pattern == "decal":
            dec = (canon[:, 0] > 0.5 * half[0]) & (np.abs(canon[:, 1]) < 0.35 * half[1] + 0.01) & (np.abs(canon[:, 2]) < 0.45 * half[2] + 0.01)
            alb[dec] = second
        return alb

    return fn


def _background(rng: np.random.Generator, res: int) -> np.ndarray:
    c0 = _hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.5), rng.uniform(0.2, 0.9))
    c1 = _hsv_to_rgb(rng.random(), rng.uniform(0.0, 0.5), rng.uniform(0.2, 0.9))
    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:res, 0:res] / res
    g = np.clip(0.5 + (xx - 0.5) * math.cos(ang) + (yy - 0.5) * math.sin(ang), 0, 1)[..., None]
    return c0 * (1 - g) + c1 * g


def _fill_holes(cov, zb, alb, nrm):
    cnt = np.zeros(cov.shape, dtype=np.int32)
    best = np.full(zb.shape, np.inf)
    best_alb = np.zeros_like(alb)
    best_nrm = np.zeros_like(nrm)
    for dy, dx in NEIGH8:
        c = _shift(cov, dy, dx, False)
        z = _shift(zb, dy, dx, np.inf)
        cnt += c
        better = c & (z < best)
        best = np.where(better, z, best)
        best_alb[better] = _shift(alb, dy, dx, 0.0)[better]
        best_nrm[better] = _shift(nrm, dy, dx, 0.0)[better]
    hole = (~cov) & (cnt >= 5)
    zb = np.where(hole, best, zb)
    alb[hole] = best_alb[hole]
    nrm[hole] = best_nrm[hole]
    return cov | hole, zb, alb, nrm


def _sensor_depth(z: np.ndarray, mask: np.ndarray, rng: np.random.Generator, res: int):
    zz = np.where(mask, z, 0.0)
    sigma = 0.001 + 0.0025 * zz ** 2
    meas = zz + rng.normal(size=zz.shape) * sigma
    drop = np.zeros_like(mask)
    inner = mask.copy()
    disc = np.zeros_like(mask)
    for dy, dx in NEIGH4:
        nm = _shift(mask, dy, dx, False)
        inner &= nm
        nz = _shift(zz, dy, dx, 0.0)
        disc |= mask & nm & (np.abs(nz - zz) > 0.02)
    edge = (mask & ~inner) | disc
    drop |= edge & (rng.random(mask.shape) < 0.5)
    drop |= rng.random(mask.shape) < 0.015
    material = 0.0
    if rng.random() < 0.4:
        field = _resize_bilinear(rng.normal(size=(6, 6)), res)
        frac = rng.uniform(0.15, 0.6)
        vals = field[mask]
        if vals.size:
            thr = np.quantile(vals, 1.0 - frac)
            drop |= mask & (field > thr)
            material = frac
    depth = np.where(mask & ~drop, np.round(meas * 1000.0), 0.0)
    return np.clip(depth, 0, 65535).astype(np.uint16), material


def _occluder(rng: np.random.Generator, cov: np.ndarray, res: int):
    ys, xs = np.nonzero(cov)
    if len(ys) == 0:
        return None
    yy, xx = np.mgrid[0:res, 0:res]
    total = cov.sum()
    for _ in range(12):
        k = rng.integers(len(ys))
        cy = ys[k] + rng.normal() * res * 0.15
        cx = xs[k] + rng.normal() * res * 0.15
        ry_, rx_ = rng.uniform(0.12, 0.4, size=2) * res
        if rng.random() < 0.5:
            occ = ((yy - cy) / ry_) ** 2 + ((xx - cx) / rx_) ** 2 < 1.0
        else:
            occ = (np.abs(yy - cy) < ry_) & (np.abs(xx - cx) < rx_)
        frac = (occ & cov).sum() / total
        if 0.08 <= frac <= 0.5:
            return occ
    return None


def render_example(family: Family, params: dict, rng: np.random.Generator, res: int = RES,
                   n_dense: int = N_DENSE, n_dense_eval: int = 0, max_tries: int = 20) -> dict:
    """Pose the object, render the RGB-D crop and return inputs + labels."""
    parts = family.build(params)
    pts, pid, nrm = sample_surface(parts, N_RENDER, rng, with_normals=True)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = (lo + hi) / 2.0
    size = hi - lo
    canon = pts - center
    sym_kind, sym_n = family.symmetry(params)
    albedo = _albedo_fn(rng, len(parts), size)(canon, pid.astype(int))
    diag = float(np.linalg.norm(size))

    for _ in range(max_tries):
        yaw = rng.uniform(0, 2 * math.pi)
        phi = rng.uniform(0, 2 * math.pi)
        tilt = _rot_axis_angle(np.array([math.cos(phi), 0.0, math.sin(phi)]), math.radians(rng.uniform(0, 8)))
        R_wo = tilt @ ry(yaw)
        R_cw = camera_rotation(math.radians(rng.uniform(15, 70)), math.radians(rng.uniform(-8, 8)))
        R = R_cw @ R_wo
        dist = rng.uniform(0.45, 0.8) + 1.5 * diag
        ray = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.25, 0.25), 1.0])
        t = dist * ray / np.linalg.norm(ray)
        cam = canon @ R.T + t
        if cam[:, 2].min() < 0.15:
            continue
        f_full = rng.uniform(580, 620)
        u = f_full * cam[:, 0] / cam[:, 2]
        v = f_full * cam[:, 1] / cam[:, 2]
        side = max(u.max() - u.min(), v.max() - v.min()) * rng.uniform(1.15, 1.35)
        cu = 0.5 * (u.max() + u.min()) + rng.uniform(-0.06, 0.06) * side
        cv = 0.5 * (v.max() + v.min()) + rng.uniform(-0.06, 0.06) * side
        scale = res / side
        fx = fy = f_full * scale
        cx = (0.0 - (cu - side / 2)) * scale
        cy = (0.0 - (cv - side / 2)) * scale

        uu = fx * cam[:, 0] / cam[:, 2] + cx
        vv = fy * cam[:, 1] / cam[:, 2] + cy
        ix = np.floor(uu).astype(np.int64)
        iy = np.floor(vv).astype(np.int64)
        ok = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        lin = np.where(ok, iy * res + ix, 0)
        zbuf = np.full(res * res, np.inf)
        np.minimum.at(zbuf, lin[ok], cam[ok, 2])
        front = ok & (cam[:, 2] <= zbuf[lin] + 1e-9)
        cov = np.isfinite(zbuf).reshape(res, res)
        alb_img = np.zeros((res * res, 3))
        nrm_img = np.zeros((res * res, 3))
        alb_img[lin[front]] = albedo[front]
        nrm_img[lin[front]] = (nrm @ R.T)[front]
        zb = zbuf.reshape(res, res)
        cov, zb, alb_img, nrm_img = _fill_holes(cov, zb, alb_img.reshape(res, res, 3), nrm_img.reshape(res, res, 3))

        # shading
        jj, ii = np.mgrid[0:res, 0:res]
        zf = np.where(cov, zb, 1.0)
        P = np.stack([(ii + 0.5 - cx) * zf / fx, (jj + 0.5 - cy) * zf / fy, zf], axis=-1)
        view = -P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-12)
        n = nrm_img / (np.linalg.norm(nrm_img, axis=-1, keepdims=True) + 1e-12)
        n = np.where(((n * view).sum(-1) < 0)[..., None], -n, n)
        light = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-1.0, 0.2), -1.0])
        light /= np.linalg.norm(light)
        ka = rng.uniform(0.25, 0.45)
        diff = np.clip((n * light).sum(-1), 0, 1)
        hvec = light + view
        hvec /= np.linalg.norm(hvec, axis=-1, keepdims=True) + 1e-12
        ks = rng.uniform(0.0, 0.35)
        spec = np.clip((n * hvec).sum(-1), 0, 1) ** rng.uniform(8, 40)
        obj_rgb = alb_img * (ka + (1 - ka) * diff)[..., None] + ks * spec[..., None]

        img = _background(rng, res)
        img = np.where(cov[..., None], obj_rgb, img)
        mask = cov.copy()
        if rng.random() < 0.35:
            occ = _occluder(rng, cov, res)
            if occ is not None:
                oc = _hsv_to_rgb(rng.random(), rng.uniform(0.1, 0.8), rng.uniform(0.2, 0.9))
                shade = 0.75 + 0.25 * _resize_bilinear(rng.normal(size=(3, 3)), res)
                img = np.where(occ[..., None], oc[None, None] * shade[..., None], img)
                mask &= ~occ
        img = img + rng.normal(size=img.shape) * 0.01
        rgb = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        depth, material = _sensor_depth(np.where(cov, zb, 0.0), mask, rng, res)
        if mask.sum() < 300 or (depth > 0).sum() < 150:
            continue

        perm = rng.permutation(len(canon))
        out = {
            "rgb": rgb,
            "depth": depth,
            "mask": mask,
            "K": np.array([fx, fy, cx, cy], dtype=np.float32),
            "rotation": R.astype(np.float32),
            "translation": t.astype(np.float32),
            "size": size.astype(np.float32),
            "sym_kind": np.int8(sym_kind),
            "sym_n": np.int8(sym_n),
            "family": family.name,
            "params": dict(params),
            "center": center,
            "material_dropout": np.float32(material),
            "dense": cam[perm[:n_dense]].astype(np.float32),
        }
        if n_dense_eval:
            out["dense_eval"] = cam[perm[n_dense:n_dense + n_dense_eval]].astype(np.float32)
        return out
    raise RuntimeError(f"could not render a valid view of {family.name}")
