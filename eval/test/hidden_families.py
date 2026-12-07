"""Object families that appear only in the hidden unseen-family test split.

They follow the same canonical-frame convention as every public family
(+y up, +x front, origin at the box centre) but are never available for
training or public validation.
"""

from __future__ import annotations

import math

import numpy as np

from .shapes import (DEV_UNSEEN_FAMILIES, SEEN_FAMILIES, SYM_CN, SYM_NONE, Family, P_box, P_cyl, P_frustum,
                     P_lathe, P_torus, U, rx, rz)


class TeapotF(Family):
    name = "teapot"

    def sample_params(self, rng):
        rb = U(rng, 0.05, 0.085)
        hb = rb * U(rng, 1.0, 1.5)
        return {"rb": rb, "hb": hb, "rs": U(rng, 0.008, 0.014), "ls": U(rng, 0.05, 0.09),
                "Rh": hb * U(rng, 0.25, 0.4), "rh": U(rng, 0.005, 0.008), "knob": U(rng, 0.008, 0.015)}

    def build(self, q):
        rb, hb, rs, ls, Rh, rh, kn = (q[k] for k in ("rb", "hb", "rs", "ls", "Rh", "rh", "knob"))
        s = np.linspace(0.0, 1.0, 9)
        rr = rb * (0.62 + 0.38 * np.sin(math.pi * np.clip(0.15 + 0.8 * s, 0, 1)))
        yy = hb * s
        prof = [(0, 0)] + list(zip(rr, yy)) + [(kn, hb), (kn, hb + kn), (0, hb + kn)]
        body = P_lathe(prof)
        ang = math.radians(45.0)
        base = np.array([0.75 * rb, 0.35 * hb, 0.0])
        axis_dir = np.array([math.sin(ang), math.cos(ang), 0.0])
        spout = P_frustum(rs, 0.6 * rs, ls, t=base + axis_dir * ls / 2, R=rz(-ang))
        phi = math.radians(110.0)
        xc = -(0.9 * rb + Rh * (-math.cos(phi)))
        handle = P_torus(Rh, rh, math.pi - phi, math.pi + phi, t=(xc, 0.5 * hb, 0.0), R=rx(math.pi / 2))
        return [body, spout, handle]


class ArmLampF(Family):
    name = "arm_lamp"

    def sample_params(self, rng):
        return {"rbase": U(rng, 0.04, 0.07), "H": U(rng, 0.12, 0.25), "a": U(rng, 0.08, 0.18),
                "rtop": U(rng, 0.012, 0.02), "rbot": U(rng, 0.03, 0.05), "hs": U(rng, 0.04, 0.07)}

    def build(self, q):
        rbase, H, a, rtop, rbot, hs = (q[k] for k in ("rbase", "H", "a", "rtop", "rbot", "hs"))
        tb = 0.012
        base = P_lathe([(0, 0), (rbase, 0), (rbase, tb), (0, tb)], t=(-a / 2, 0, 0))
        pole = P_cyl(0.008, H, t=(-a / 2, H / 2 + tb * 0.5, 0))
        arm = P_cyl(0.006, a + 0.01, t=(0, H, 0), R=rz(-math.pi / 2))
        shade = P_frustum(rbot, rtop, hs, t=(a / 2, H - hs / 2 + 0.004, 0))
        return [base, pole, arm, shade]


class BookshelfF(Family):
    name = "bookshelf"

    def sample_params(self, rng):
        return {"W": U(rng, 0.15, 0.35), "D": U(rng, 0.08, 0.16), "H": U(rng, 0.15, 0.40),
                "pt": U(rng, 0.006, 0.012), "n": float(rng.integers(1, 4))}

    def build(self, q):
        W, D, H, pt = q["W"], q["D"], q["H"], q["pt"]
        n = int(round(q["n"]))
        parts = [
            P_box(D, H, pt, t=(0, H / 2, W / 2 - pt / 2)),
            P_box(D, H, pt, t=(0, H / 2, -W / 2 + pt / 2)),
            P_box(D, pt, W - 2 * pt + 0.002, t=(0, pt / 2, 0)),
            P_box(D, pt, W - 2 * pt + 0.002, t=(0, H - pt / 2, 0)),
            P_box(pt, H - 2 * pt + 0.002, W - 2 * pt + 0.002, t=(-D / 2 + pt / 2, H / 2, 0)),
        ]
        for k in range(1, n + 1):
            y = pt + k * (H - 2 * pt) / (n + 1)
            parts.append(P_box(D - pt + 0.002, pt, W - 2 * pt + 0.002, t=(pt / 2 - 0.001, y, 0)))
        return parts


class TeePipeF(Family):
    name = "tee_pipe"

    def sample_params(self, rng):
        r = U(rng, 0.012, 0.03)
        return {"r": r, "L": U(rng, 0.12, 0.30), "rb": r * U(rng, 0.6, 1.0), "Lb": U(rng, 0.04, 0.12)}

    def build(self, q):
        r, L, rb, Lb = q["r"], q["L"], q["rb"], q["Lb"]
        main = P_cyl(r, L, t=(0, 0, 0), R=rz(-math.pi / 2))
        branch = P_cyl(rb, Lb + r, t=(0, (Lb + r) / 2, 0))
        return [main, branch]

    def symmetry(self, q):
        return SYM_CN, 2


HIDDEN_UNSEEN_FAMILIES = [TeapotF(), ArmLampF(), BookshelfF(), TeePipeF()]
ALL_FAMILIES = {f.name: f for f in SEEN_FAMILIES + DEV_UNSEEN_FAMILIES + HIDDEN_UNSEEN_FAMILIES}

assert SYM_NONE == 0
