"""CANUCS gas-model decomposition check and stacked Chandra X-ray plasma calibration."""

from __future__ import annotations

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy.ndimage import gaussian_filter as smooth

from .utils import (
    ARCSEC_TO_KPC,
    CRIT_DENSITY,
    ProjectPaths,
    TangentGrid,
    build_tangent_grid,
    load_members,
    project_chandra_events,
    project_fits,
)

CLOWE_COORDS = SkyCoord(
    [
        "06h58m35.3s -55d56m56.3s",
        "06h58m30.2s -55d56m35.9s",
        "06h58m16.0s -55d56m35.1s",
        "06h58m21.2s -55d56m30.0s",
    ]
)
CLOWE_TARGETS = np.array([5.5, 6.6, 2.7, 5.8]) * 1e12


def run_gas_check(paths: ProjectPaths, tg: TangentGrid | None = None) -> None:
    tg = tg or build_tangent_grid()
    total = project_fits(paths.data / "kappa.fits.gz", tg.ra, tg.dec)
    gas = project_fits(paths.data / "xray_kappa_dsdls1.fits.gz", tg.ra, tg.dec)

    hdus = [fits.PrimaryHDU()]
    for key, field in [("TOTAL", total), ("GAS", gas), ("TOTAL_MINUS_GAS", total - gas)]:
        h = tg.wcs.to_header()
        h["BUNIT"] = "1"
        h["COMMENT"] = "CANUCS model kappa, Dls/Ds=1. Stars remain in TOTAL_MINUS_GAS."
        hdus.append(fits.ImageHDU(field.astype("f4"), header=h, name=key))
    paths.results.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(paths.results / "canucs_gas_check.fits", overwrite=True)

    r, d, _, _ = load_members(paths.data / "cluster_members_specz_cat.dat")
    for j in [0, 3]:
        x0, y0 = tg.xy(r[j], d[j])
        mask = np.hypot(tg.X - x0, tg.Y - y0) * ARCSEC_TO_KPC <= 250
        print(j + 1, r[j], d[j], gas[mask].sum() / total[mask].sum())


def aperture_masses(field: np.ndarray, tg: TangentGrid) -> np.ndarray:
    gx, gy = tg.xy(CLOWE_COORDS.ra.deg, CLOWE_COORDS.dec.deg)
    return np.array(
        [field[np.hypot(tg.X - x0, tg.Y - y0) * ARCSEC_TO_KPC <= 100].sum() * ARCSEC_TO_KPC**2 for x0, y0 in zip(gx, gy)]
    )


def stack_chandra(paths: ProjectPaths, tg: TangentGrid) -> np.ndarray:
    field, hdr = project_chandra_events(paths.data / "evt.fits.gz", tg)
    exposure = hdr["EXPOSURE"]
    for f in sorted(paths.extra.glob("acis*gz")):
        counts, hd = project_chandra_events(f, tg)
        assert "0657" in hd["OBJECT"]
        exposure += hd["EXPOSURE"]
        field += counts
    print("exposure", exposure, "events", field.sum())
    return field


def run_plasma(paths: ProjectPaths, tg: TangentGrid | None = None) -> None:
    tg = tg or build_tangent_grid()
    field = stack_chandra(paths, tg)
    rim = np.hypot(tg.X / 200, tg.Y / 160) > 1.14
    bg = float(field[rim].mean())

    def column(b: float) -> np.ndarray:
        f = np.sqrt(np.maximum(smooth(field, 4) - b, 0))
        ratio = aperture_masses(f, tg) / CLOWE_TARGETS
        return f * ratio.sum() / (ratio @ ratio)

    gas0 = column(bg)
    print("background", bg)
    print("gas", aperture_masses(gas0, tg) / 1e12, "alternative", aperture_masses(column(0), tg) / 1e12)
    print("public", aperture_masses(fits.getdata(paths.results / "canucs_gas_check.fits", "GAS") * CRIT_DENSITY, tg) / 1e12)
    paths.dm.mkdir(parents=True, exist_ok=True)
    np.savez(paths.dm / "plasma.npz", counts=field, gas=gas0, no_bg=column(0), bg=bg)
