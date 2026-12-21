"""Shared WCS, cosmology, FITS projection, smoothing, font, and skip-if-exists helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from astropy import units
from astropy.constants import G, c as light
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter as smooth, map_coordinates, maximum_filter

ZLENS = 0.296
COSMOLOGY = FlatLambdaCDM(H0=70, Om0=0.3)
ARCSEC_TO_KPC = float(COSMOLOGY.kpc_proper_per_arcmin(ZLENS).value / 60)
CRIT_DENSITY = float(
    (light**2 / (4 * np.pi * G * COSMOLOGY.angular_diameter_distance(ZLENS))).to_value(units.Msun / units.kpc**2)
)

DEFAULT_CJK_FONTS = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)


def beta(zs: np.ndarray | float) -> np.ndarray | float:
    return 1 - COSMOLOGY.comoving_distance(ZLENS).value / COSMOLOGY.comoving_distance(zs).value


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def extra(self) -> Path:
        return self.root / "extra"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def dm(self) -> Path:
        return self.root / "dm"

    @property
    def h5_template(self) -> Path:
        return self.root / "h5.template"

    @property
    def index_html(self) -> Path:
        return self.root / "index.html"

    @property
    def index_zh_html(self) -> Path:
        return self.root / "index_zh.html"

    @property
    def dm_report(self) -> Path:
        return self.root / "DM_REPORT.md"

    @property
    def archive_zip(self) -> Path:
        return self.root / "bullet_dm.zip"


@dataclass(frozen=True)
class TangentGrid:
    wcs: WCS
    X: np.ndarray
    Y: np.ndarray
    ra: np.ndarray
    dec: np.ndarray

    def xy(self, a: np.ndarray | float, b: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.wcs.world_to_pixel_values(a, b)
        return x - 200, y - 160

    def grid(self, x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        return np.histogram2d(
            y,
            x,
            bins=(321, 401),
            range=((-160.5, 160.5), (-200.5, 200.5)),
            weights=weights,
        )[0]


def build_tangent_grid() -> TangentGrid:
    w = WCS(naxis=2)
    w.wcs.crval = [104.6160861635693, -55.95467647591464]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-1 / 3600, 1 / 3600]
    w.wcs.crpix = [201, 161]
    Y, X = np.mgrid[-160:161, -200:201]
    ra, dec = w.pixel_to_world_values(X + 200, Y + 160)
    return TangentGrid(wcs=w, X=X, Y=Y, ra=ra, dec=dec)


def project_fits(
    path: Path,
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    block: int = 1,
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Reproject a FITS image onto (ra, dec), optionally block-averaging first."""
    img, hdr = fits.getdata(path, header=True)
    if block > 1:
        ny, nx = img.shape
        img = img.reshape(ny // block, block, nx // block, block).mean(axis=(1, 3))
    px, py = WCS(hdr).world_to_pixel_values(ra, dec)
    if block > 1:
        px = (px + 0.5) / block - 0.5
        py = (py + 0.5) / block - 0.5
    return map_coordinates(img, [py, px], order=1, cval=np.nan) * scale_factor


def blur_masked(field: np.ndarray, sigma: float = 16, *, floor: float = 0.01) -> np.ndarray:
    """NaN-aware Gaussian smoothing."""
    return smooth(np.nan_to_num(field), sigma) / np.maximum(
        floor, smooth(np.isfinite(field).astype(float), sigma)
    )


def project_chandra_events(
    path: Path,
    tg: TangentGrid,
    *,
    energy_min: float = 500.0,
    energy_max: float = 2000.0,
) -> tuple[np.ndarray, fits.Header]:
    """Project 0.5-2 keV Chandra ACIS events from a FITS event table onto the tangent grid."""
    evt, hdr = fits.getdata(path, "EVENTS", header=True)
    ew = WCS(naxis=2)
    for key, pre in [("ctype", "TCTYP"), ("crval", "TCRVL"), ("crpix", "TCRPX"), ("cdelt", "TCDLT")]:
        setattr(ew.wcs, key, [hdr[pre + str(i)] for i in (11, 12)])
    good = (evt["energy"] >= energy_min) & (evt["energy"] <= energy_max)
    counts = tg.grid(*tg.xy(*ew.all_pix2world(evt["x"][good], evt["y"][good], 1)))
    return counts, hdr


def ks_inversion(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    e: np.ndarray,
    tg: TangentGrid,
    sigma: float = 16,
) -> np.ndarray:
    """Kaiser-Squires Fourier inversion from complex ellipticities."""
    n = smooth(tg.grid(x_coords, y_coords), sigma)
    g = sum(f * smooth(tg.grid(x_coords, y_coords, t), sigma) for f, t in [(1, e.real), (1j, e.imag)]) / np.maximum(
        n, 0.024
    )
    g = np.pad(g, 150)
    ky, kx = [np.fft.fftfreq(k) for k in g.shape]
    q = kx[None, :] + 1j * ky[:, None]
    kernel = np.divide(q.conj() ** 2, abs(q) ** 2, out=np.zeros_like(q), where=q != 0)
    k = np.fft.ifft2(np.fft.fft2(g) * kernel)[150:-150, 150:-150]
    k[n < 0.014] = np.nan
    return k


def find_local_peaks(field: np.ndarray, tg: TangentGrid) -> list[tuple[int, int, float]]:
    a = np.nan_to_num(field, nan=-1e9)
    j, i = np.where((a == maximum_filter(a, 41)) & (a > 0) & (abs(tg.Y) < 100) & (abs(tg.X) < 155))
    return [
        (int(tg.X[l, k]), int(tg.Y[l, k]), round(float(a[l, k]), 4))
        for l, k in sorted(zip(j, i), key=lambda t: -a[t])[:6]
    ]


def stretch_nir_image(
    path: Path,
    y_slice: slice,
    x_slice: slice,
    *,
    block: int = 5,
    norm_scale: float = 0.48,
    asinh_div: float = 5.7,
) -> np.ndarray:
    """Crop, block-average, and arcsinh-stretch the JWST F150W background-subtracted mosaic."""
    img = fits.getdata(path)[y_slice, x_slice]
    ny, nx = img.shape
    img = np.nan_to_num(img).reshape(ny // block, block, nx // block, block).mean(axis=(1, 3))
    return np.clip(np.arcsinh(np.maximum(img, 0) / norm_scale) / asinh_div, 0, 1)


def setup_cjk_font(font_paths: Sequence[str] = DEFAULT_CJK_FONTS) -> None:
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib import font_manager as fm, pyplot as plt

    for path in font_paths:
        if Path(path).exists():
            fm.fontManager.addfont(path)
            plt.rcParams["font.family"] = fm.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_shapes(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load shapes.csv returning (index0, e1, e2, uncorrected_e1, uncorrected_e2)."""
    i, _, _, _, e1, e2, u1, u2 = np.loadtxt(path, delimiter=",", skiprows=1).T
    return i.astype(int), e1, e2, u1, u2


@dataclass(frozen=True)
class CatalogData:
    table: np.ndarray
    x: np.ndarray
    y: np.ndarray
    m: np.ndarray
    a: np.ndarray
    ell: np.ndarray
    sel: np.ndarray


def load_catalog(cat_path: Path, tg: TangentGrid) -> CatalogData:
    c = fits.getdata(cat_path)
    x, y = tg.xy(c["RA"], c["DEC"])
    err = np.hypot(x / 0.04 + 5119.5 - c["X"], y / 0.04 + 4119.5 - c["Y"])
    assert err.max() < 0.01, f"WCS consistency check failed: {err.max()}"
    m = (
        (c["USE_PHOT"] == 1)
        & (c["FLAG_POINTSRC"] == 0)
        & np.where(c["Z_SPEC"] > 0, c["Z_SPEC"] > 0.6, (c["Z160"] > 0.5) & (c["Z_ML"] > 0.6))
    )
    a, b = c["A"], c["B"]
    ell = (a - b) / (a + b) * np.exp(2j * np.deg2rad(c["PA"]))
    sel = m & (a > 1) & (b > 0.45) & (c["SNR_DETIMG"] > 12) & (abs(ell) < 0.85)
    return CatalogData(table=c, x=x, y=y, m=m, a=a, ell=ell, sel=sel)


def load_members(mem_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r, d, mag, z = np.loadtxt(mem_path, usecols=(1, 2, 3, 4)).T
    return r, d, mag, z


def build_member_stars_grid(
    r: np.ndarray,
    d: np.ndarray,
    mag: np.ndarray,
    z: np.ndarray,
    tg: TangentGrid,
) -> np.ndarray:
    use = (abs(z - ZLENS) < 0.02) & np.isfinite(mag) & (mag > 10)
    u, v = tg.xy(r[use], d[use])
    return tg.grid(u, v, 10 ** (-0.4 * (mag[use] - 16)))


def should_run(outputs: Sequence[Path], force: bool = False) -> bool:
    if force:
        return True
    return any((not p.exists()) or p.stat().st_size == 0 for p in outputs)


def run_step(name: str, outputs: Sequence[Path], fn: Callable[[], object], *, force: bool = False) -> bool:
    if not should_run(outputs, force=force):
        print(f"[skip] {name} (outputs already exist)")
        return False
    for out in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] {name}")
    fn()
    return True
