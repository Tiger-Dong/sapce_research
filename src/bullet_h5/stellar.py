"""SED fitting of cluster-member galaxies using SVO NIRCam curves and BAGPIPES BC03 templates."""

from __future__ import annotations

import io
import zipfile

import numpy as np
from astropy import units
from astropy.io import fits
from astropy.io.votable import parse_single_table
from scipy.ndimage import gaussian_filter as smooth
from scipy.spatial import cKDTree

from .utils import (
    ARCSEC_TO_KPC,
    COSMOLOGY,
    CatalogData,
    ProjectPaths,
    TangentGrid,
    ZLENS,
    build_tangent_grid,
    load_catalog,
    load_members,
)


def templates(paths: ProjectPaths) -> tuple[list[str], np.ndarray, np.ndarray]:
    whl_path = next(paths.extra.glob("bagpipes-*.whl"))
    with zipfile.ZipFile(whl_path) as f:
        hd = fits.open(io.BytesIO(f.read("bagpipes/models/grids/bc03_miles_stellar_grids.fits")))
    age = hd[-2].data
    lam = hd[-1].data
    ia = np.unique([np.argmin(abs(age - t * 1e9)) for t in [0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9]])
    ia = ia[age[ia] < COSMOLOGY.age(ZLENS).value * 1e9]
    mod = []
    info = []
    for j in (4, 5, 6):
        for av in (0, 0.15, 0.35, 0.65):
            flux = hd[j].data[ia] / hd[-3].data[ia, j, None] * 10 ** (-0.4 * av * (lam / 5500) ** -1)
            mod.extend(flux)
            info.extend([(age[k] / 1e9, [0.4, 1, 2.5][j - 4], av) for k in ia])
    obs = lam * (1 + ZLENS)
    fl = np.array(mod) * 3.826e33 / (4 * np.pi * COSMOLOGY.luminosity_distance(ZLENS).to_value(units.cm) ** 2 * (1 + ZLENS))
    bands = []
    tmps = []
    for f in sorted(paths.extra.glob("F*.xml")):
        curve = parse_single_table(f, verify="ignore").array
        T = np.interp(obs, curve["Wavelength"], curve["Transmission"], left=0, right=0)
        tmps.append(np.trapezoid(fl * T * obs, obs, axis=1) / np.trapezoid(T / obs, obs) / 2.99792458e18 * 1e32)
        bands.append(f.stem)
    return bands, np.array(tmps).T, np.array(info)


def run_stellar(
    paths: ProjectPaths,
    tg: TangentGrid | None = None,
    cat_data: CatalogData | None = None,
) -> None:
    tg = tg or build_tangent_grid()
    cat_data = cat_data or load_catalog(
        paths.data / "hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits", tg
    )
    c = cat_data.table
    r, d, mag, z = load_members(paths.data / "cluster_members_specz_cat.dat")

    bands, model, pars = templates(paths)
    mx, my = tg.xy(r, d)
    sep, match = cKDTree(np.c_[cat_data.x, cat_data.y]).query(np.c_[mx, my])
    keep = (z < 0) | (abs(z - ZLENS) < 0.02)
    mass = np.full(len(r), np.nan)
    fitspec = np.full((len(r), 5), np.nan)

    for j, i in enumerate(match):
        if not keep[j] or sep[j] > 0.35:
            continue
        flux = np.array([c["FLUX_KRON_TOTAL_" + k][i] for k in bands])
        err = np.array([c["FLUXERR_KRON_TOTAL_" + k][i] for k in bands])
        valid = (flux > 0) & np.isfinite(flux) & np.isfinite(err)
        if valid.sum() < 4:
            continue
        yj = flux[valid]
        M = model[:, valid]
        wt = 1 / ((0.1 * yj) ** 2 + np.maximum(0, err[valid]) ** 2)
        norm = (M @ (wt * yj)) / (M**2 @ wt)
        chi = (M * norm[:, None] - yj) ** 2 @ wt
        k = int(chi.argmin())
        if chi[k] / (valid.sum() - 1) > 10:
            continue
        mass[j] = norm[k]
        fitspec[j] = [valid.sum(), *pars[k], chi[k] / (valid.sum() - 1)]

    calibrated = np.isfinite(mass)
    ml = np.nanmedian(mass * 10 ** (0.4 * (mag - 20)))
    mass[~calibrated] = ml * 10 ** (-0.4 * (mag[~calibrated] - 20))
    mass[~keep] = 0

    paths.dm.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        paths.dm / "members.csv",
        np.c_[np.arange(1, len(r) + 1), r, d, z, mag, sep, keep, calibrated, mass, fitspec],
        delimiter=",",
        header="ID,RA,Dec,zspec,F277W,separation_arcsec,included,SED_fit,Mstar_Msun,Nband,age_Gyr,Zsolar,Av,chi2_per_Nminus1",
        comments="",
    )
    print("kept, fitted, total, fallback fraction", sum(keep), sum(calibrated), mass.sum(), mass[~calibrated].sum() / mass.sum())
    star = smooth(tg.grid(mx, my, mass), 2) / ARCSEC_TO_KPC**2
    np.save(paths.dm / "stars.npy", star)
