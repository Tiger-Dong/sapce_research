"""Joint strong- and weak-lensing Gaussian-basis mass reconstruction."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .boundary import nfw
from .utils import (
    ARCSEC_TO_KPC,
    COSMOLOGY,
    CRIT_DENSITY,
    CatalogData,
    ProjectPaths,
    TangentGrid,
    beta,
    build_tangent_grid,
    load_catalog,
    load_members,
    load_shapes,
)


def basis(sx: np.ndarray, sy: np.ndarray, step: int = 24) -> np.ndarray:
    sets = []
    tree = cKDTree(np.c_[sx, sy])
    for pitch, sigma, limx, limy, reg in [
        (90, 85, 270, 180, 0.24),
        (step, step * 0.85, 216, 144, 0.25),
        (12, 10, 168, 120, 0.42),
    ]:
        yy, xx = np.mgrid[-limy : limy + 1 : pitch, -limx : limx + 1 : pitch]
        if pitch == 12:
            mask = tree.query(np.c_[xx.ravel(), yy.ravel()])[0] < 26
            xx, yy = xx.ravel()[mask], yy.ravel()[mask]
        sets.extend((i, j, sigma, reg) for i, j in zip(xx.ravel(), yy.ravel()))
    return np.array(sets).T


def lens(xx: np.ndarray, yy: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx, cy, s, _ = base
    t = (xx[:, None] - cx) + 1j * (yy[:, None] - cy)
    q = abs(t) ** 2 / (2 * s * s)
    k = np.exp(-q)
    mean = -np.expm1(-q) / np.maximum(q, 1e-16)
    return k, (k - mean) * t**2 / np.maximum(abs(t) ** 2, 1e-16), mean * t


def render(base: np.ndarray, p: np.ndarray, X: np.ndarray, Y: np.ndarray, smoothing: float = 0) -> np.ndarray:
    f = np.zeros_like(X, dtype=float)
    for (cx, cy, s, _), amp in zip(base.T, p):
        if amp > 0:
            v = s * s + smoothing**2
            f += amp * s * s / v * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * v))
    return f


def center_groups(a: np.ndarray, groups: np.ndarray) -> np.ndarray:
    b = a.copy()
    for q in np.unique(groups):
        ix = groups == q
        b[ix] -= a[ix].mean(axis=0)
    return b


@dataclass(frozen=True)
class JointInputs:
    tg: TangentGrid
    cat: CatalogData
    r: np.ndarray
    d: np.ndarray
    mag: np.ndarray
    z: np.ndarray
    sx: np.ndarray
    sy: np.ndarray
    bs: np.ndarray
    groups: np.ndarray
    families: np.ndarray
    idx: np.ndarray
    zs: np.ndarray
    bw: np.ndarray
    wx: np.ndarray
    wy: np.ndarray
    ok: np.ndarray
    e: np.ndarray


def load_joint_inputs(
    paths: ProjectPaths,
    tg: TangentGrid | None = None,
    cat_data: CatalogData | None = None,
) -> JointInputs:
    tg = tg or build_tangent_grid()
    cat_data = cat_data or load_catalog(
        paths.data / "hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits", tg
    )
    r, d, mag, z = load_members(paths.data / "cluster_members_specz_cat.dat")
    sl = np.loadtxt(paths.extra / "bullet_multim_full.dat", dtype=str)
    sl = sl[sl[:, 4] == "gold"]
    sx, sy = tg.xy(*sl[:, 1:3].astype(float).T)
    bs = np.asarray(beta(sl[:, 3].astype(float)))
    groups = np.array([k.split(".")[0] for k in sl[:, 0]])
    families = np.array([re.sub("[a-z]+$", "", q) for q in groups])
    idx, e1, e2, _, _ = load_shapes(paths.results / "shapes.csv")
    c = cat_data.table
    zs = np.where(c["Z_SPEC"][idx] > 0, c["Z_SPEC"][idx], c["Z_ML"][idx])
    bw = np.asarray(beta(zs))
    wx, wy = cat_data.x[idx], cat_data.y[idx]
    ok = cKDTree(np.c_[sx, sy]).query(np.c_[wx, wy])[0] > 20
    e = e1 + 1j * e2
    return JointInputs(
        tg=tg,
        cat=cat_data,
        r=r,
        d=d,
        mag=mag,
        z=z,
        sx=sx,
        sy=sy,
        bs=bs,
        groups=groups,
        families=families,
        idx=idx,
        zs=zs,
        bw=bw,
        wx=wx,
        wy=wy,
        ok=ok,
        e=e,
    )


class Fit:
    def __init__(self, inputs: JointInputs, step: int = 24) -> None:
        self.inputs = inputs
        self.base = basis(inputs.sx, inputs.sy, step=step)
        K, H, _ = lens(inputs.wx, inputs.wy, self.base)
        self.A = np.vstack([K, H.real, H.imag])
        self.S = center_groups(inputs.bs[:, None] * lens(inputs.sx, inputs.sy, self.base)[2], inputs.groups)
        self.t = center_groups(inputs.sx + 1j * inputs.sy, inputs.groups)
        self.norm = np.array([len(set(inputs.groups[inputs.families == q])) for q in inputs.families])
        roi = (np.hypot(inputs.tg.X, inputs.tg.Y) > 130) & (np.hypot(inputs.tg.X, inputs.tg.Y) < 155)
        xa, ya = inputs.tg.X[roi][::5], inputs.tg.Y[roi][::5]
        self.B = np.exp(
            -((xa[:, None] - self.base[0]) ** 2 + (ya[:, None] - self.base[1]) ** 2) / (2 * self.base[2] ** 2)
        ).mean(axis=0)
        centers = np.array(inputs.tg.xy(inputs.r[[0, 2, 3]], inputs.d[[0, 2, 3]])).T
        self.target = float(nfw(xa, ya, centers, COSMOLOGY, ARCSEC_TO_KPC, CRIT_DENSITY).mean())

    def solve(
        self,
        noise: float = 0.85,
        reg: float = 2,
        bound: float = 1,
        err: float = 0.008,
        response: float = 1,
        weight: np.ndarray | None = None,
        sw: np.ndarray | float = 1,
        beta_w: np.ndarray | None = None,
        start: np.ndarray | None = None,
    ) -> np.ndarray:
        weight = self.inputs.ok if weight is None else weight
        beta_w = self.inputs.bw if beta_w is None else beta_w
        wt = weight / 0.29**2
        inv = (reg / self.base[-1]) ** 2
        mult = np.tile(sw / (noise**2 * self.norm), 2)
        U = np.vstack([self.S.real, self.S.imag])
        v = np.r_[self.t.real, self.t.imag]
        U = np.vstack([U, self.B])
        v = np.r_[v, self.target * bound]
        mult = np.r_[mult, 1 / err**2]
        e = self.inputs.e

        def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
            k, g1, g2 = (self.A @ p).reshape(3, -1) * beta_w
            d = 1 - k
            h = g1 + 1j * g2
            h2 = abs(h) ** 2
            high = h2 > d * d
            den = np.maximum(np.maximum(h2, d * d), 1e-12)
            fac = d / den
            res = response * fac * h - e
            bgrad = wt * res * response
            dot = (bgrad * h.conj()).real
            dk = np.where(high, -1, 1) * dot / den
            dh = fac * (bgrad - np.where(high, 2 * dot / den, 0) * h)
            rr = U @ p - v
            ww = mult * rr
            val = float((wt @ abs(res) ** 2 + ww @ rr + inv @ p**2) * 0.5)
            grad = self.A.T @ np.r_[dk * beta_w, dh.real * beta_w, dh.imag * beta_w] + U.T @ ww + inv * p
            return val, grad

        fit = minimize(
            obj,
            np.zeros(len(inv)) if start is None else start,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * len(inv),
            options=dict(maxiter=600, ftol=2e-9, maxcor=12),
        )
        if not fit.success:
            print("optimizer", fit.message)
        return fit.x

    def diagnostics(self, p: np.ndarray) -> tuple[float, float, float]:
        k, a1, a2 = (self.A @ p).reshape(3, -1) * self.inputs.bw
        g = (a1 + 1j * a2) / (1 - k)
        g = g / np.maximum(1, abs(g) ** 2)
        ok = self.inputs.ok
        e = self.inputs.e
        return (
            float(np.sqrt(np.mean(abs(self.S @ p - self.t) ** 2))),
            float(np.mean(abs(e[ok] - g[ok]) ** 2)),
            float(np.mean(abs(e[ok]) ** 2)),
        )
