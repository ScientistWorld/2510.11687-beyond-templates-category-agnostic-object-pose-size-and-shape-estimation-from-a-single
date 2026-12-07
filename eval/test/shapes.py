"""Private copy of data/shapes.py used by the hidden test (do not import data/ from eval/test).

Original docstring follows.


Every object is a union of simple surface parts (boxes, surfaces of
revolution, ellipsoids, torus arcs and extruded polygons).  A family is

    sample_params(rng) -> dict[str, float]      (all randomness lives here)
    build(params)      -> list[Part]            (deterministic)
    symmetry(params)   -> (kind, n)             (proper-rotation symmetry group)

Canonical object frame, shared by every family (seen or not):
  * +y points up: the object rests on its -y side;
  * +x points to the object's front: the side that carries a distinguishing
    attachment (handle, spout, hammer head, open side of a shelf, the seat
    opening of a chair), or, for objects without one, the longer horizontal
    extent;
  * the origin is the centre of the tight axis-aligned box in this frame and
    the object size is that box's extents (metres).

Symmetry kinds (all about the canonical y axis, plus an optional 180 degree
flip about x):  NONE, CN (n-fold), CN_FLIP (n-fold + flip), CYL (continuous),
CYL_FLIP (continuous + flip).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SYM_NONE, SYM_CN, SYM_CN_FLIP, SYM_CYL, SYM_CYL_FLIP = 0, 1, 2, 3, 4


def rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


@dataclass
class Part:
    kind: str
    p: dict
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    solid: bool = True


# --------------------------------------------------------------------------
# geometric helpers
# --------------------------------------------------------------------------

def _point_in_polygon(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    pxc, pyc = px[:, None], py[:, None]
    cond = (y0[None] > pyc) != (y1[None] > pyc)
    dy = np.where(np.abs(y1 - y0) < 1e-15, 1e-15, y1 - y0)
    xint = x0[None] + (pyc - y0[None]) * (x1 - x0)[None] / dy[None]
    cross = cond & (pxc < xint)
    return (np.count_nonzero(cross, axis=1) % 2) == 1


def _dist_to_polyline(px: np.ndarray, py: np.ndarray, poly: np.ndarray, closed: bool = True) -> np.ndarray:
    a = poly
    b = np.roll(poly, -1, axis=0) if closed else poly[1:]
    if not closed:
        a = poly[:-1]
    d = b - a
    ll = np.maximum((d ** 2).sum(1), 1e-18)
    qx = px[:, None] - a[None, :, 0]
    qy = py[:, None] - a[None, :, 1]
    s = np.clip((qx * d[None, :, 0] + qy * d[None, :, 1]) / ll[None], 0.0, 1.0)
    ex = qx - s * d[None, :, 0]
    ey = qy - s * d[None, :, 1]
    return np.sqrt(ex ** 2 + ey ** 2).min(axis=1)


# --------------------------------------------------------------------------
# primitives: area, uniform surface sampling (points + normals), inside test
# --------------------------------------------------------------------------

def _box_area(p: dict) -> float:
    sx, sy, sz = p["sx"], p["sy"], p["sz"]
    return 2.0 * (sx * sy + sy * sz + sx * sz)


def _box_sample(p: dict, n: int, rng: np.random.Generator):
    s = np.array([p["sx"], p["sy"], p["sz"]], dtype=np.float64)
    areas = np.array([s[1] * s[2], s[1] * s[2], s[0] * s[2], s[0] * s[2], s[0] * s[1], s[0] * s[1]])
    face = rng.choice(6, size=n, p=areas / areas.sum())
    pts = (rng.random((n, 3)) - 0.5) * s
    axis = face // 2
    sign = np.where(face % 2 == 0, -1.0, 1.0)
    idx = np.arange(n)
    pts[idx, axis] = sign * s[axis] * 0.5
    nrm = np.zeros((n, 3))
    nrm[idx, axis] = sign
    return pts, nrm


def _box_inside(p: dict, x: np.ndarray, eps: float) -> np.ndarray:
    half = np.array([p["sx"], p["sy"], p["sz"]]) * 0.5
    return np.all(np.abs(x) < half - eps, axis=1)


def _lathe_segments(p: dict):
    prof = np.asarray(p["profile"], dtype=np.float64)
    a, b = prof[:-1], prof[1:]
    length = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    area = math.pi * (a[:, 0] + b[:, 0]) * length
    return a, b, area


def _lathe_area(p: dict) -> float:
    return float(_lathe_segments(p)[2].sum())


def _lathe_sample(p: dict, n: int, rng: np.random.Generator):
    a, b, area = _lathe_segments(p)
    seg = rng.choice(len(area), size=n, p=area / area.sum())
    r0, r1 = a[seg, 0], b[seg, 0]
    y0, y1 = a[seg, 1], b[seg, 1]
    u = rng.random(n)
    dr = r1 - r0
    flat = np.abs(dr) < 1e-12
    root = np.sqrt(np.maximum(r0 ** 2 + u * (r1 ** 2 - r0 ** 2), 0.0))
    s = np.where(flat, u, (root - r0) / np.where(flat, 1.0, dr))
    r = r0 + dr * s
    y = y0 + (y1 - y0) * s
    th = rng.uniform(0.0, 2.0 * math.pi, size=n)
    c, sn = np.cos(th), np.sin(th)
    pts = np.stack([r * c, y, r * sn], axis=1)
    nr, ny = (y1 - y0), -dr
    nn = np.maximum(np.hypot(nr, ny), 1e-12)
    nr, ny = nr / nn, ny / nn
    nrm = np.stack([nr * c, ny, nr * sn], axis=1)
    return pts, nrm


def _lathe_inside(p: dict, x: np.ndarray, eps: float) -> np.ndarray:
    prof = np.asarray(p["profile"], dtype=np.float64)
    rho = np.hypot(x[:, 0], x[:, 2])
    inside = _point_in_polygon(rho, x[:, 1], prof)
    if eps > 0 and inside.any():
        sub = np.flatnonzero(inside)
        d = _dist_to_polyline(rho[sub], x[sub, 1], prof, closed=True)
        inside[sub[d < eps]] = False
    return inside


def _ell_area(p: dict) -> float:
    a, b, c = p["a"], p["b"], p["c"]
    q = 1.6075
    return 4.0 * math.pi * (((a * b) ** q + (a * c) ** q + (b * c) ** q) / 3.0) ** (1.0 / q)


def _ell_sample(p: dict, n: int, rng: np.random.Generator):
    a, b, c = p["a"], p["b"], p["c"]
    gmax = max(b * c, a * c, a * b)
    out = []
    got = 0
    while got < n:
        m = int((n - got) * 2.5) + 32
        u = rng.normal(size=(m, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
        g = np.sqrt((b * c * u[:, 0]) ** 2 + (a * c * u[:, 1]) ** 2 + (a * b * u[:, 2]) ** 2)
        keep = rng.random(m) < g / gmax
        out.append(u[keep])
        got += int(keep.sum())
    u = np.concatenate(out)[:n]
    abc = np.array([a, b, c])
    pts = u * abc
    nrm = u / abc
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    return pts, nrm


def _ell_inside(p: dict, x: np.ndarray, eps: float) -> np.ndarray:
    abc = np.maximum(np.array([p["a"], p["b"], p["c"]]) - eps, 1e-9)
    return ((x / abc) ** 2).sum(axis=1) < 1.0


def _torus_area(p: dict) -> float:
    return (p["a1"] - p["a0"]) * p["R"] * 2.0 * math.pi * p["r"]


def _torus_sample(p: dict, n: int, rng: np.random.Generator):
    R, r = p["R"], p["r"]
    th = rng.uniform(p["a0"], p["a1"], size=n)
    psi = np.empty(n)
    got = 0
    while got < n:
        m = (n - got) * 2 + 16
        cand = rng.uniform(0.0, 2.0 * math.pi, size=m)
        keep = rng.random(m) < (R + r * np.cos(cand)) / (R + r)
        cand = cand[keep][: n - got]
        psi[got:got + len(cand)] = cand
        got += len(cand)
    rr = R + r * np.cos(psi)
    pts = np.stack([rr * np.cos(th), r * np.sin(psi), rr * np.sin(th)], axis=1)
    nrm = np.stack([np.cos(psi) * np.cos(th), np.sin(psi), np.cos(psi) * np.sin(th)], axis=1)
    return pts, nrm


def _torus_inside(p: dict, x: np.ndarray, eps: float) -> np.ndarray:
    rho = np.hypot(x[:, 0], x[:, 2])
    d = np.hypot(rho - p["R"], x[:, 1])
    ang = np.mod(np.arctan2(x[:, 2], x[:, 0]) - p["a0"], 2.0 * math.pi)
    return (d < p["r"] - eps) & (ang <= (p["a1"] - p["a0"]))


def _prism_parts(p: dict):
    poly = np.asarray(p["poly"], dtype=np.float64)
    k = np.asarray(p.get("kernel", poly.mean(axis=0)), dtype=np.float64)
    v0, v1 = poly, np.roll(poly, -1, axis=0)
    edge_len = np.linalg.norm(v1 - v0, axis=1)
    tri = 0.5 * np.abs((v0[:, 0] - k[0]) * (v1[:, 1] - k[1]) - (v1[:, 0] - k[0]) * (v0[:, 1] - k[1]))
    return poly, k, v0, v1, edge_len, tri


def _prism_area(p: dict) -> float:
    _, _, _, _, edge_len, tri = _prism_parts(p)
    return float(edge_len.sum() * p["h"] + 2.0 * tri.sum())


def _prism_sample(p: dict, n: int, rng: np.random.Generator):
    poly, k, v0, v1, edge_len, tri = _prism_parts(p)
    h = p["h"]
    m = len(poly)
    areas = np.concatenate([edge_len * h, tri, tri])
    which = rng.choice(3 * m, size=n, p=areas / areas.sum())
    pts = np.zeros((n, 3))
    nrm = np.zeros((n, 3))
    side = which < m
    if side.any():
        e = which[side]
        s = rng.random(side.sum())
        xz = v0[e] + s[:, None] * (v1[e] - v0[e])
        pts[side, 0] = xz[:, 0]
        pts[side, 2] = xz[:, 1]
        pts[side, 1] = rng.uniform(-h / 2, h / 2, size=side.sum())
        d = v1[e] - v0[e]
        nn = np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        nrm[side, 0] = d[:, 1] / nn[:, 0]
        nrm[side, 2] = -d[:, 0] / nn[:, 0]
    cap = ~side
    if cap.any():
        e = which[cap] % m
        top = which[cap] >= 2 * m
        r1 = np.sqrt(rng.random(cap.sum()))
        r2 = rng.random(cap.sum())
        xz = (1 - r1)[:, None] * k[None] + (r1 * (1 - r2))[:, None] * v0[e] + (r1 * r2)[:, None] * v1[e]
        pts[cap, 0] = xz[:, 0]
        pts[cap, 2] = xz[:, 1]
        pts[cap, 1] = np.where(top, h / 2, -h / 2)
        nrm[cap, 1] = np.where(top, 1.0, -1.0)
    return pts, nrm


def _prism_inside(p: dict, x: np.ndarray, eps: float) -> np.ndarray:
    poly = np.asarray(p["poly"], dtype=np.float64)
    inside = (np.abs(x[:, 1]) < p["h"] / 2 - eps) & _point_in_polygon(x[:, 0], x[:, 2], poly)
    if eps > 0 and inside.any():
        sub = np.flatnonzero(inside)
        d = _dist_to_polyline(x[sub, 0], x[sub, 2], poly, closed=True)
        inside[sub[d < eps]] = False
    return inside


PRIMS = {
    "box": (_box_area, _box_sample, _box_inside),
    "lathe": (_lathe_area, _lathe_sample, _lathe_inside),
    "ellipsoid": (_ell_area, _ell_sample, _ell_inside),
    "torus": (_torus_area, _torus_sample, _torus_inside),
    "prism": (_prism_area, _prism_sample, _prism_inside),
}


def part_area(part: Part) -> float:
    return PRIMS[part.kind][0](part.p)


def part_inside(part: Part, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    local = (x - part.t[None]) @ part.R
    return PRIMS[part.kind][2](part.p, local, eps)


def sample_surface(parts: list[Part], n: int, rng: np.random.Generator, with_normals: bool = False):
    """Uniform sample of the outer surface of a union of parts.

    Points of one part that lie strictly inside another solid part are removed,
    so the density stays uniform over the union's boundary.
    Returns points (n,3), part ids (n,) and optionally normals (n,3).
    """
    areas = np.array([part_area(pt) for pt in parts], dtype=np.float64)
    probs = areas / areas.sum()
    pts_l, nrm_l, pid_l = [], [], []
    got, keep_ratio = 0, 1.0
    for _ in range(8):
        need = n - got
        m = int(need * 1.25 / max(keep_ratio, 0.2)) + 64
        counts = rng.multinomial(m, probs)
        drawn = kept = 0
        for i, part in enumerate(parts):
            if counts[i] == 0:
                continue
            lp, ln = PRIMS[part.kind][1](part.p, int(counts[i]), rng)
            wp = lp @ part.R.T + part.t[None]
            wn = ln @ part.R.T
            keep = np.ones(len(wp), dtype=bool)
            for j, other in enumerate(parts):
                if j != i and other.solid:
                    keep &= ~part_inside(other, wp)
            drawn += len(wp)
            kept += int(keep.sum())
            pts_l.append(wp[keep])
            nrm_l.append(wn[keep])
            pid_l.append(np.full(int(keep.sum()), i, dtype=np.int16))
        keep_ratio = max(kept / max(drawn, 1), 0.05)
        got += kept
        if got >= n:
            break
    pts = np.concatenate(pts_l)
    nrm = np.concatenate(nrm_l)
    pid = np.concatenate(pid_l)
    sel = rng.choice(len(pts), size=n, replace=len(pts) < n)
    if with_normals:
        return pts[sel], pid[sel], nrm[sel]
    return pts[sel], pid[sel]


# --------------------------------------------------------------------------
# part constructors
# --------------------------------------------------------------------------

def P_box(sx, sy, sz, t=(0, 0, 0), R=None, solid=True) -> Part:
    return Part("box", {"sx": float(sx), "sy": float(sy), "sz": float(sz)},
                np.eye(3) if R is None else np.asarray(R, float), np.asarray(t, float), solid)


def P_lathe(profile, t=(0, 0, 0), R=None, solid=True) -> Part:
    prof = [(float(r), float(y)) for r, y in profile]
    return Part("lathe", {"profile": prof}, np.eye(3) if R is None else np.asarray(R, float), np.asarray(t, float), solid)


def P_cyl(r, h, t=(0, 0, 0), R=None) -> Part:
    return P_lathe([(0, -h / 2), (r, -h / 2), (r, h / 2), (0, h / 2)], t, R)


def P_frustum(r0, r1, h, t=(0, 0, 0), R=None) -> Part:
    return P_lathe([(0, -h / 2), (r0, -h / 2), (r1, h / 2), (0, h / 2)], t, R)


def P_ell(a, b, c, t=(0, 0, 0), R=None) -> Part:
    return Part("ellipsoid", {"a": float(a), "b": float(b), "c": float(c)},
                np.eye(3) if R is None else np.asarray(R, float), np.asarray(t, float))


def P_torus(Rr, r, a0=0.0, a1=2 * math.pi, t=(0, 0, 0), R=None) -> Part:
    return Part("torus", {"R": float(Rr), "r": float(r), "a0": float(a0), "a1": float(a1)},
                np.eye(3) if R is None else np.asarray(R, float), np.asarray(t, float))


def P_prism(poly, h, kernel=None, t=(0, 0, 0), R=None) -> Part:
    p = {"poly": [(float(a), float(b)) for a, b in poly], "h": float(h)}
    if kernel is not None:
        p["kernel"] = (float(kernel[0]), float(kernel[1]))
    return Part("prism", p, np.eye(3) if R is None else np.asarray(R, float), np.asarray(t, float))


def U(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


# --------------------------------------------------------------------------
# families (sizes in metres)
# --------------------------------------------------------------------------

class Family:
    name = "base"

    def sample_params(self, rng):  # pragma: no cover - interface
        raise NotImplementedError

    def build(self, q):  # pragma: no cover - interface
        raise NotImplementedError

    def symmetry(self, q):
        return SYM_NONE, 1


class BoxF(Family):
    name = "box"

    def sample_params(self, rng):
        w = U(rng, 0.08, 0.30)
        return {"w": w, "d": w / U(rng, 1.15, 2.5), "h": U(rng, 0.04, 0.30)}

    def build(self, q):
        return [P_box(q["w"], q["h"], q["d"])]

    def symmetry(self, q):
        return SYM_CN_FLIP, 2


class CanF(Family):
    name = "can"

    def sample_params(self, rng):
        return {"r": U(rng, 0.025, 0.08), "h": U(rng, 0.05, 0.25)}

    def build(self, q):
        return [P_cyl(q["r"], q["h"])]

    def symmetry(self, q):
        return SYM_CYL_FLIP, 0


class BottleF(Family):
    name = "bottle"

    def sample_params(self, rng):
        rb = U(rng, 0.025, 0.055)
        rn = rb * U(rng, 0.25, 0.45)
        return {"rb": rb, "hb": U(rng, 0.08, 0.20), "hs": U(rng, 0.015, 0.05), "rn": rn,
                "hn": U(rng, 0.015, 0.05), "rc": rn * U(rng, 1.0, 1.3), "hc": U(rng, 0.008, 0.02)}

    def build(self, q):
        rb, hb, hs, rn, hn, rc, hc = (q[k] for k in ("rb", "hb", "hs", "rn", "hn", "rc", "hc"))
        y1 = hb + hs
        y2 = y1 + hn
        prof = [(0, 0), (rb, 0), (rb, hb), (0.7 * rb + 0.3 * rn, hb + 0.6 * hs), (rn, y1), (rn, y2),
                (rc, y2), (rc, y2 + hc), (0, y2 + hc)]
        return [P_lathe(prof)]

    def symmetry(self, q):
        return SYM_CYL, 0


class MugF(Family):
    name = "mug"

    def sample_params(self, rng):
        h = U(rng, 0.07, 0.13)
        return {"r": U(rng, 0.035, 0.06), "h": h, "wt": U(rng, 0.004, 0.008),
                "Rh": h * U(rng, 0.25, 0.4), "rh": U(rng, 0.005, 0.009), "yh": U(rng, 0.45, 0.55)}

    def build(self, q):
        r, h, wt, Rh, rh = q["r"], q["h"], q["wt"], q["Rh"], q["rh"]
        tb = 0.008
        body = P_lathe([(0, 0), (r, 0), (r, h), (r - wt, h), (r - wt, tb), (0, tb)])
        phi = math.radians(110.0)
        xc = r - 0.5 * wt + Rh * (-math.cos(phi))
        handle = P_torus(Rh, rh, -phi, phi, t=(xc, q["yh"] * h, 0.0), R=rx(math.pi / 2))
        handle.solid = True
        return [body, handle]


class BowlF(Family):
    name = "bowl"

    def sample_params(self, rng):
        rt = U(rng, 0.06, 0.12)
        return {"rt": rt, "h": rt * U(rng, 0.35, 0.6), "rb": rt * U(rng, 0.3, 0.5), "wt": U(rng, 0.004, 0.007)}

    def build(self, q):
        rt, h, rb, wt = q["rt"], q["h"], q["rb"], q["wt"]
        foot = 0.006
        s = np.linspace(0.0, 1.0, 7)
        orr = rb + (rt - rb) * np.sin(0.5 * math.pi * s)
        oy = foot + (h - foot) * (1.0 - np.cos(0.5 * math.pi * s))
        outer = list(zip(orr, oy))
        inner = [(max(rr - wt, 0.0), min(yy + wt, h)) for rr, yy in zip(orr[::-1], oy[::-1])]
        prof = [(0, 0), (0.9 * rb, 0), (0.9 * rb, foot)] + outer + [(rt - wt, h)] + inner[1:] + [(0, foot + wt)]
        return [P_lathe(prof)]

    def symmetry(self, q):
        return SYM_CYL, 0


class FrustumF(Family):
    name = "frustum"

    def sample_params(self, rng):
        ratio = U(rng, 0.3, 0.8) if rng.random() < 0.5 else U(rng, 1.25, 1.8)
        return {"r0": U(rng, 0.03, 0.09), "ratio": ratio, "h": U(rng, 0.05, 0.20)}

    def build(self, q):
        return [P_frustum(q["r0"], q["r0"] * q["ratio"], q["h"])]

    def symmetry(self, q):
        return SYM_CYL, 0


class EllipsoidF(Family):
    name = "ellipsoid"

    def sample_params(self, rng):
        a = U(rng, 0.04, 0.12)
        return {"a": a, "c": a / U(rng, 1.15, 2.0), "b": U(rng, 0.025, 0.12)}

    def build(self, q):
        return [P_ell(q["a"], q["b"], q["c"])]

    def symmetry(self, q):
        return SYM_CN_FLIP, 2


class TorusF(Family):
    name = "torus"

    def sample_params(self, rng):
        R = U(rng, 0.035, 0.08)
        return {"R": R, "r": R * U(rng, 0.2, 0.5)}

    def build(self, q):
        return [P_torus(q["R"], q["r"])]

    def symmetry(self, q):
        return SYM_CYL_FLIP, 0


class TableF(Family):
    name = "table"

    def sample_params(self, rng):
        w = U(rng, 0.14, 0.32)
        return {"w": w, "d": w / U(rng, 1.15, 2.0), "tt": U(rng, 0.01, 0.025), "lh": U(rng, 0.07, 0.22),
                "lr": U(rng, 0.006, 0.014), "inset": U(rng, 0.04, 0.12)}

    def build(self, q):
        w, d, tt, lh, lr, ins = q["w"], q["d"], q["tt"], q["lh"], q["lr"], q["inset"]
        parts = [P_box(w, tt, d, t=(0, lh + tt / 2, 0))]
        lx = w / 2 - ins * w - lr
        lz = d / 2 - ins * d - lr
        for sx in (-1, 1):
            for sz in (-1, 1):
                parts.append(P_cyl(lr, lh + 0.004, t=(sx * lx, (lh + 0.004) / 2, sz * lz)))
        return parts

    def symmetry(self, q):
        return SYM_CN, 2


class StoolF(Family):
    name = "stool"

    def sample_params(self, rng):
        r = U(rng, 0.06, 0.14)
        return {"r": r, "tt": U(rng, 0.01, 0.025), "rp": U(rng, 0.008, 0.02), "H": U(rng, 0.08, 0.22),
                "rbase": r * U(rng, 0.4, 0.8), "tb": U(rng, 0.008, 0.015)}

    def build(self, q):
        r, tt, rp, H, rbase, tb = q["r"], q["tt"], q["rp"], q["H"], q["rbase"], q["tb"]
        prof = [(0, 0), (rbase, 0), (rbase, tb), (rp, tb), (rp, H), (r, H), (r, H + tt), (0, H + tt)]
        return [P_lathe(prof)]

    def symmetry(self, q):
        return SYM_CYL, 0


class HammerF(Family):
    name = "hammer"

    def sample_params(self, rng):
        hx = U(rng, 0.02, 0.035)
        hz = U(rng, 0.05, 0.10)
        return {"L": U(rng, 0.15, 0.30), "rh": U(rng, 0.008, 0.014), "hx": hx, "hy": hx * U(rng, 0.8, 1.2),
                "hz": hz, "zoff": hz * U(rng, 0.1, 0.25)}

    def build(self, q):
        L, rh, hx, hy, hz, zoff = q["L"], q["rh"], q["hx"], q["hy"], q["hz"], q["zoff"]
        handle = P_cyl(rh, L - hx * 0.5, t=(-hx * 0.25, 0, 0), R=rz(-math.pi / 2))
        head = P_box(hx, hy, hz, t=(L / 2 - hx / 2, 0, zoff))
        return [handle, head]


class LBracketF(Family):
    name = "l_bracket"

    def sample_params(self, rng):
        a2 = U(rng, 0.06, 0.15)
        return {"a1": a2 * U(rng, 1.15, 2.0), "a2": a2, "w1": U(rng, 0.02, 0.05), "w2": U(rng, 0.02, 0.05),
                "h": U(rng, 0.02, 0.12)}

    def build(self, q):
        a1, a2, w1, w2, h = q["a1"], q["a2"], q["w1"], q["w2"], q["h"]
        poly = [(0, 0), (a1, 0), (a1, w1), (w2, w1), (w2, a2), (0, a2)]
        return [P_prism(poly, h, kernel=(w2 / 2, w1 / 2))]


class CrateF(Family):
    name = "crate"

    def sample_params(self, rng):
        w = U(rng, 0.10, 0.30)
        return {"w": w, "d": w / U(rng, 1.15, 2.0), "h": U(rng, 0.05, 0.20), "wt": U(rng, 0.004, 0.010)}

    def build(self, q):
        w, d, h, wt = q["w"], q["d"], q["h"], q["wt"]
        return [
            P_box(w, wt, d, t=(0, wt / 2, 0)),
            P_box(wt, h, d, t=(w / 2 - wt / 2, h / 2, 0)),
            P_box(wt, h, d, t=(-w / 2 + wt / 2, h / 2, 0)),
            P_box(w - 2 * wt + 0.002, h, wt, t=(0, h / 2, d / 2 - wt / 2)),
            P_box(w - 2 * wt + 0.002, h, wt, t=(0, h / 2, -d / 2 + wt / 2)),
        ]

    def symmetry(self, q):
        return SYM_CN, 2


# ---- held-out families used only for public validation of generalisation ----

class ChairF(Family):
    name = "chair"

    def sample_params(self, rng):
        return {"sw": U(rng, 0.14, 0.24), "sd": U(rng, 0.14, 0.24), "st": U(rng, 0.01, 0.02),
                "lh": U(rng, 0.10, 0.22), "lw": U(rng, 0.008, 0.016), "bh": U(rng, 0.10, 0.25),
                "bt": U(rng, 0.01, 0.02)}

    def build(self, q):
        sw, sd, st, lh, lw, bh, bt = (q[k] for k in ("sw", "sd", "st", "lh", "lw", "bh", "bt"))
        parts = [P_box(sw, st, sd, t=(0, lh + st / 2, 0))]
        for sx in (-1, 1):
            for sz in (-1, 1):
                parts.append(P_box(lw, lh + 0.004, lw, t=(sx * (sw / 2 - lw / 2), (lh + 0.004) / 2, sz * (sd / 2 - lw / 2))))
        parts.append(P_box(bt, bh + 0.004, sd, t=(-sw / 2 + bt / 2, lh + st + bh / 2 - 0.002, 0)))
        return parts


class StarPrismF(Family):
    name = "star_prism"

    def sample_params(self, rng):
        # even point counts keep the star centre at the canonical box centre (the symmetry axis)
        return {"n": float(rng.choice([4, 6, 8])), "Ro": U(rng, 0.04, 0.10), "ratio": U(rng, 0.4, 0.7),
                "h": U(rng, 0.02, 0.18)}

    def build(self, q):
        n = int(round(q["n"]))
        poly = []
        for k in range(2 * n):
            rr = q["Ro"] if k % 2 == 0 else q["Ro"] * q["ratio"]
            a = k * math.pi / n
            poly.append((rr * math.cos(a), rr * math.sin(a)))
        return [P_prism(poly, q["h"], kernel=(0.0, 0.0))]

    def symmetry(self, q):
        return SYM_CN_FLIP, int(round(q["n"]))


class WineGlassF(Family):
    name = "wine_glass"

    def sample_params(self, rng):
        return {"rf": U(rng, 0.03, 0.045), "tf": U(rng, 0.004, 0.008), "rs": U(rng, 0.004, 0.008),
                "hs": U(rng, 0.04, 0.09), "rbw": U(rng, 0.03, 0.05), "hb": U(rng, 0.05, 0.09)}

    def build(self, q):
        rf, tf, rs, hs, rbw, hb = (q[k] for k in ("rf", "tf", "rs", "hs", "rbw", "hb"))
        wt = 0.003
        y0 = tf + hs
        s = np.linspace(0.0, 1.0, 7)
        orr = rs + (rbw - rs) * np.sin(0.5 * math.pi * s) ** 0.7
        oy = y0 + hb * s
        outer = list(zip(orr, oy))
        inner = [(max(rr - wt, 0.0), yy) for rr, yy in zip(orr[::-1], oy[::-1])][:-1]
        prof = [(0, 0), (rf, 0), (rf, tf), (rs, tf + 0.004)] + outer + [(rbw - wt, y0 + hb)] + inner[1:] + [(0, y0 + 2 * wt)]
        return [P_lathe(prof)]

    def symmetry(self, q):
        return SYM_CYL, 0


SEEN_FAMILIES = [BoxF(), CanF(), BottleF(), MugF(), BowlF(), FrustumF(), EllipsoidF(), TorusF(), TableF(),
                 StoolF(), HammerF(), LBracketF(), CrateF()]
DEV_UNSEEN_FAMILIES = [ChairF(), StarPrismF(), WineGlassF()]
FAMILIES = {f.name: f for f in SEEN_FAMILIES + DEV_UNSEEN_FAMILIES}


def canonical_shape(family: Family, params: dict, rng: np.random.Generator, n_probe: int = 30000):
    """Build the parts and measure the canonical box (centre in design frame, size)."""
    parts = family.build(params)
    pts, _ = sample_surface(parts, n_probe, rng)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return parts, (lo + hi) / 2.0, hi - lo
