"""Weak-lensing galaxy shape measurement with Gaussian-weighted moments and PSF correction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from .utils import CatalogData, ProjectPaths, TangentGrid, build_tangent_grid, load_catalog


def moments(img: np.ndarray, dx: np.ndarray, dy: np.ndarray, s: float) -> tuple[np.ndarray, float, float] | None:
    wt = img * np.exp(-0.5 * (dx * dx + dy * dy) / s**2)
    if wt.sum() <= 0:
        return None
    wt = wt / wt.sum()
    cx, cy = (wt * dx).sum(), (wt * dy).sum()
    dx, dy = dx - cx, dy - cy
    q = np.array([[(wt * dx**2).sum(), (wt * dx * dy).sum()], [(wt * dx * dy).sum(), (wt * dy**2).sum()]])
    l, U = np.linalg.eigh(q)
    if l[0] <= 0 or l[1] > 0.92 * s * s:
        return None
    return (U * (l / (1 - l / s**2))) @ U.T, float(cx), float(cy)


def epsilon(t: np.ndarray) -> complex:
    return complex((t[0, 0] - t[1, 1] + 2j * t[0, 1]) / (t.trace() + 2 * np.sqrt(np.linalg.det(t))))


def measure_shapes(paths: ProjectPaths, tg: TangentGrid | None = None, cat_data: CatalogData | None = None) -> Path:
    tg = tg or build_tangent_grid()
    cat_data = cat_data or load_catalog(
        paths.data / "hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits", tg
    )
    c = cat_data.table
    img = fits.getdata(paths.data / "bgsub-sci.fits.gz")
    psf = fits.getdata(paths.data / "psf.fits.gz")
    dy, dx = np.mgrid[-14:15, -14:15]
    psf_res = moments(psf[36:65, 36:65], dx, dy, 1.6)
    assert psf_res is not None
    P = psf_res[0]
    sn = c["FLUX_APER03_F150W"] / np.maximum(c["FLUXERR_APER03_F150W"], 1e-20)
    coords = np.array([c["X"], c["Y"]]).T
    sep = cKDTree(coords).query(coords, k=2)[0][:, 1]

    rows = []
    for i in np.where(cat_data.m & (sn > 5) & (c["FLUXERR_APER03_F150W"] > 0) & (sep > 6))[0]:
        xx, yy = coords[i]
        j, k = int(round(xx)), int(round(yy))
        patch = img[k - 14 : k + 15, j - 14 : j + 15]
        if patch.shape != dx.shape or not np.isfinite(patch).all():
            continue
        patch = patch - np.median(patch[dx**2 + dy**2 > 11**2])
        s = float(np.clip(cat_data.a[i] * 1.3, 2.2, min(5.0, sep[i] / 3 + 0.3)))
        res = moments(patch, dx + j - xx, dy + k - yy, s)
        if res is None:
            continue
        Q, ox, oy = res
        if np.hypot(ox, oy) > 1.5:
            continue
        R = Q - P
        if np.linalg.eigvalsh(R)[0] < 0.12 or R.trace() < 1.3:
            continue
        e = epsilon(R)
        if abs(e) < 0.85:
            u = epsilon(Q)
            rows.append([i, c["RA"][i], c["DEC"][i], sn[i], e.real, e.imag, u.real, u.imag])

    out_path = paths.results / "shapes.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out_path,
        rows,
        delimiter=",",
        header="index0,ra,dec,snr,e1,e2,uncorrected_e1,uncorrected_e2",
        comments="",
    )
    print(f"shapes written: {len(rows)} -> {out_path}")
    return out_path
