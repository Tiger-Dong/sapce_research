from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from bullet_h5.boundary import nfw
from bullet_h5.joint import lens, render
from bullet_h5.shapes import epsilon, moments
from bullet_h5.utils import (
    ARCSEC_TO_KPC,
    COSMOLOGY,
    CRIT_DENSITY,
    blur_masked,
    build_tangent_grid,
    ks_inversion,
    project_chandra_events,
    project_fits,
    stretch_nir_image,
)


def test_tangent_grid_roundtrip_and_histogram():
    tg = build_tangent_grid()
    assert tg.X.shape == (321, 401)
    assert tg.ra.shape == (321, 401)
    x0, y0 = tg.xy(tg.wcs.wcs.crval[0], tg.wcs.wcs.crval[1])
    assert np.isclose(x0, 0.0, atol=1e-6)
    assert np.isclose(y0, 0.0, atol=1e-6)

    g = tg.grid(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -5.0]), np.array([1.0, 2.0, 4.0]))
    assert g[160, 200] == 3.0
    assert g[155, 210] == 4.0
    assert g.sum() == 7.0


def test_project_fits_with_and_without_blocking(tmp_path: Path):
    tg = build_tangent_grid()
    w = WCS(naxis=2)
    w.wcs.crval = list(tg.wcs.wcs.crval)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-0.5 / 3600, 0.5 / 3600]
    w.wcs.crpix = [20.5, 20.5]
    data = np.full((40, 40), 3.0, dtype="f4")
    fits_path = tmp_path / "const.fits"
    fits.PrimaryHDU(data, header=w.to_header()).writeto(fits_path)

    proj1 = project_fits(fits_path, tg.ra, tg.dec, block=1, scale_factor=2.0)
    assert np.isclose(proj1[160, 200], 6.0)

    proj2 = project_fits(fits_path, tg.ra, tg.dec, block=2, scale_factor=2.0)
    assert np.isclose(proj2[160, 200], 6.0)
    assert np.isnan(proj2[0, 0])


def test_blur_masked_handles_nans():
    field = np.ones((21, 21), dtype=float)
    field[0:3, 0:3] = np.nan
    blurred = blur_masked(field, sigma=2.0, floor=0.01)
    assert np.all(np.isfinite(blurred))
    assert np.allclose(blurred[5:, 5:], 1.0, atol=1e-3)


def test_project_chandra_events_filters_energy(tmp_path: Path):
    tg = build_tangent_grid()
    evt_path = tmp_path / "evt.fits"
    col_x = fits.Column(name="x", format="D", array=np.array([100.0, 100.0, 100.0]))
    col_y = fits.Column(name="y", format="D", array=np.array([100.0, 100.0, 100.0]))
    col_e = fits.Column(name="energy", format="D", array=np.array([300.0, 1200.0, 3500.0]))
    hdu = fits.BinTableHDU.from_columns([col_x, col_y, col_e], name="EVENTS")
    hdu.header["TCTYP11"] = "RA---TAN"
    hdu.header["TCTYP12"] = "DEC--TAN"
    hdu.header["TCRVL11"] = tg.wcs.wcs.crval[0]
    hdu.header["TCRVL12"] = tg.wcs.wcs.crval[1]
    hdu.header["TCRPX11"] = 100.0
    hdu.header["TCRPX12"] = 100.0
    hdu.header["TCDLT11"] = -1 / 3600
    hdu.header["TCDLT12"] = 1 / 3600
    hdu.header["EXPOSURE"] = 10000.0
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(evt_path)

    counts, hdr = project_chandra_events(evt_path, tg)
    assert hdr["EXPOSURE"] == 10000.0
    assert counts.sum() == 1.0
    assert counts[160, 200] == 1.0


def test_stretch_nir_image(tmp_path: Path):
    raw = np.full((20, 20), 2.0, dtype="f4")
    raw[0, 0] = np.nan
    path = tmp_path / "sci.fits"
    fits.PrimaryHDU(raw).writeto(path)
    out = stretch_nir_image(path, slice(0, 20), slice(0, 20), block=5, norm_scale=0.5, asinh_div=6.0)
    assert out.shape == (4, 4)
    assert (out >= 0).all() and (out <= 1).all()


def test_moments_and_epsilon_elliptical_gaussian():
    dy, dx = np.mgrid[-14:15, -14:15]
    # Elliptical Gaussian elongated along x (sigma_x=3.0, sigma_y=1.5)
    img = np.exp(-0.5 * ((dx / 3.0) ** 2 + (dy / 1.5) ** 2))
    res = moments(img, dx, dy, s=5.0)
    assert res is not None
    Q, cx, cy = res
    assert abs(cx) < 1e-6 and abs(cy) < 1e-6
    e = epsilon(Q)
    assert e.real > 0.25
    assert abs(e.imag) < 1e-6
    assert moments(-img, dx, dy, s=5.0) is None


def test_ks_inversion_recovers_positive_e_peak():
    tg = build_tangent_grid()
    rng = np.random.default_rng(42)
    xs = rng.uniform(-120, 120, 1200)
    ys = rng.uniform(-90, 90, 1200)
    z = xs + 1j * ys
    r2 = np.maximum(abs(z) ** 2, 15.0**2)
    # Tangential shear around origin: gamma = -(z / |z|)^2 * amp = -z^2 / |z|^2 * amp
    e = -0.3 * (z**2) / r2
    k = ks_inversion(xs, ys, e, tg, sigma=16)
    assert np.nanmax(k.real) > 0.1
    assert k.real[160, 200] > 0.08
    assert abs(k.imag[160, 200]) < 0.05
    assert np.nanmax(np.abs(k.imag)) < np.nanmax(k.real)


def test_gaussian_lens_render_and_nfw():
    tg = build_tangent_grid()
    base = np.array([[0.0], [0.0], [20.0], [0.25]])
    k, g, alpha = lens(np.array([20.0]), np.array([0.0]), base)
    assert np.isclose(k[0], np.exp(-0.5))
    assert g[0].real < 0  # tangential shear along x-axis has negative gamma_1
    assert alpha[0].real > 0

    rendered = render(base, np.array([1.5]), tg.X, tg.Y, smoothing=0)
    assert np.isclose(rendered[160, 200], 1.5)

    vals = nfw(np.array([10.0, 100.0]), np.array([0.0, 0.0]), np.array([[0.0, 0.0]]), COSMOLOGY, ARCSEC_TO_KPC, CRIT_DENSITY)
    assert vals[0] > vals[1] > 0
