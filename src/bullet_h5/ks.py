"""Kaiser-Squires weak-lensing inversion, peak comparisons, optical overlay, and rotation null test."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter as smooth

from .utils import (
    ARCSEC_TO_KPC,
    CatalogData,
    ProjectPaths,
    TangentGrid,
    blur_masked,
    build_member_stars_grid,
    build_tangent_grid,
    ks_inversion,
    load_catalog,
    load_members,
    load_shapes,
    project_chandra_events,
    project_fits,
    setup_cjk_font,
    stretch_nir_image,
)


def locate_peaks(field: np.ndarray, tg: TangentGrid) -> np.ndarray:
    out = []
    for low, high in [(-135, -1), (0, 140)]:
        mask = (tg.X >= low) & (tg.X <= high) & (tg.Y >= -60) & (tg.Y <= 100) & np.isfinite(field)
        j, i = np.unravel_index(np.argmax(np.where(mask, field, -np.inf)), tg.X.shape)
        out.append((tg.X[j, i], tg.Y[j, i]))
    return np.array(out)


def dist(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p - q, axis=-1)


def run_compare(
    paths: ProjectPaths,
    tg: TangentGrid | None = None,
    cat_data: CatalogData | None = None,
) -> None:
    setup_cjk_font()
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    tg = tg or build_tangent_grid()
    cat_data = cat_data or load_catalog(
        paths.data / "hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits", tg
    )
    r, d, mag, z = load_members(paths.data / "cluster_members_specz_cat.dat")
    stars = build_member_stars_grid(r, d, mag, z, tg)
    gas, _ = project_chandra_events(paths.data / "evt.fits.gz", tg)

    idx, e1, e2, p1, p2 = load_shapes(paths.results / "shapes.csv")
    e = e1 + 1j * e2
    K = ks_inversion(cat_data.x[idx], cat_data.y[idx], e, tg)
    A, B = K.real, K.imag
    G = smooth(gas, 8)
    L = smooth(stars, 15)
    M = blur_masked(project_fits(paths.data / "kappa.fits.gz", tg.ra, tg.dec), 15, floor=0.1)
    C = ks_inversion(cat_data.x[cat_data.sel], cat_data.y[cat_data.sel], cat_data.ell[cat_data.sel], tg).real
    fields = dict(F150W_E=A, F150W_B=B, Chandra=G, F277W=L, model=M, catalog_E=C)

    hdr = tg.wcs.to_header()
    hdus = [fits.PrimaryHDU()]
    for key, f in fields.items():
        hdus.append(fits.ImageHDU(f.astype("f4"), header=hdr, name=key))
    fits.HDUList(hdus).writeto(paths.results / "maps.fits", overwrite=True)

    P, Q, T = map(lambda f: locate_peaks(f, tg), [A, G, L])
    with open(paths.results / "peaks.csv", "w", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(["map", "region", "west_arcsec", "north_arcsec", "RA_deg", "Dec_deg", "gas_arcsec", "gas_kpc", "light_arcsec"])
        tests = dict(fields)
        del tests["F150W_B"]
        tests["no_psf"] = ks_inversion(cat_data.x[idx], cat_data.y[idx], p1 + 1j * p2, tg).real
        for s in [12, 20, 24]:
            tests[f"E_sigma{s}"] = ks_inversion(cat_data.x[idx], cat_data.y[idx], e, tg, s).real
        for s in [5, 12, 16]:
            tests[f"gas_sigma{s}"] = smooth(gas, s)
        for key, f in tests.items():
            for j, (xx, yy) in enumerate(locate_peaks(f, tg)):
                dd = dist(np.array([xx, yy]), Q[j])
                out.writerow(
                    [
                        key,
                        ["main", "bullet"][j],
                        xx,
                        yy,
                        tg.ra[yy + 160, xx + 200],
                        tg.dec[yy + 160, xx + 200],
                        dd,
                        dd * ARCSEC_TO_KPC,
                        dist(np.array([xx, yy]), T[j]),
                    ]
                )

    rng = np.random.default_rng(4598)
    boots = []
    for _ in range(200):
        ii = rng.integers(len(e), size=len(e))
        boots.append(locate_peaks(ks_inversion(cat_data.x[idx[ii]], cat_data.y[idx[ii]], e[ii], tg).real, tg))
    boots_arr = np.array(boots)
    np.save(paths.results / "bootstrap.npy", boots_arr)

    fig, axs = plt.subplots(2, 2, figsize=(13, 8.9), facecolor="#081324")
    fig.subplots_adjust(left=0.035, right=0.965, bottom=0.095, top=0.85, hspace=0.24, wspace=0.055)
    fig.text(0.038, 0.942, "子弹星系团   /   引力透镜质量峰与热气体峰的错位", color="white", fontsize=22)
    fig.text(
        0.039,
        0.899,
        f"1E 0657-56     ·     z = 0.296     ·     JWST  F150W   {len(e):,} 个背景候选源     ·     Chandra  ACIS   0.5–2 keV",
        color="#a5bcd1",
        fontsize=12,
    )

    def cmap(col: str) -> LinearSegmentedColormap:
        return LinearSegmentedColormap.from_list("c", ["#081324", col, "#fff9e6"])

    def show(ax, f, col, cap, title):
        ax.set_facecolor("#081324")
        ax.imshow(f, origin="lower", extent=(-200.5, 200.5, -160.5, 160.5), cmap=cmap(col), vmin=0, vmax=cap, interpolation="bilinear")
        ax.set(xlim=(-157, 157), ylim=(-65, 110), xticks=[], yticks=[])
        ax.set_title(title, loc="left", color="white", fontsize=13, pad=9)
        for spine in ax.spines.values():
            spine.set_color("#27425b")

    a0, a1, a2, a3 = axs.flat
    show(a0, G, "#ad2849", G.max() * 1.15, "01   热气体与弱透镜质量等高线")
    show(a1, A, "#0863ad", np.nanmax(A) * 1.08, "02   F150W 形变反演   /   相对总质量")
    show(a2, G, "#c53452", G.max() * 1.08, "03   Chandra 光子计数   /   热气体")
    show(a3, L, "#b27e27", L.max() * 1.08, "04   F277W 亮度   /   光谱成员星系")
    a0.contour(tg.X, tg.Y, A, levels=np.nanmax(A) * np.array([0.3, 0.5, 0.7, 0.9]), colors="#5adfff", linewidths=1.45)
    for ax in axs.flat:
        for p, q, t in zip(P, Q, T):
            if ax == a0:
                ax.plot(*zip(p, q), ls="--", lw=1.2, color="white")
            ax.scatter(*p, marker="+", color="#67ecff", s=150, lw=2)
            ax.scatter(*q, marker="o", facecolors="none", edgecolors="white", s=69, lw=1.6)
            if ax == a3:
                ax.scatter(*t, marker="x", color="#301a00", s=60, lw=2)
        ax.plot([87, 87 + 200 / ARCSEC_TO_KPC], [-48, -48], color="white", lw=2)
        ax.text(87, -41, "200 kpc", fontsize=9, color="white")
    for j, label in enumerate(["主团", "子团"]):
        a0.text([-133, 37][j], 87, f"{label}  {dist(P[j], Q[j]) * ARCSEC_TO_KPC:.0f} kpc", color="white", fontsize=11)
    fig.text(0.039, 0.044, "青色十字为弱透镜峰，白圈为 X 射线峰，深色叉为星系光峰。各图独立定标，北上东左。", color="#bad1e5", fontsize=11)
    fig.savefig(paths.results / "comparison.png", dpi=180)
    plt.close(fig)


def run_overlay(paths: ProjectPaths, tg: TangentGrid | None = None) -> None:
    setup_cjk_font()
    from matplotlib import pyplot as plt

    tg = tg or build_tangent_grid()
    img = stretch_nir_image(
        paths.data / "bgsub-sci.fits.gz",
        slice(2620, 6870),
        slice(1370, 8870),
        block=5,
        norm_scale=0.5,
        asinh_div=6.0,
    )
    fig, ax = plt.subplots(figsize=(12, 7.6), facecolor="#081324")
    fig.subplots_adjust(left=0, right=1, top=0.94, bottom=0.04)
    ax.imshow(img, origin="lower", extent=(-150, 150, -60, 110), cmap="gray", vmin=-0.03, vmax=1)
    for key, col, lev in [("Chandra", "#ff6f61", [0.38, 0.55, 0.72, 0.9]), ("F150W_E", "#54ddff", [0.35, 0.55, 0.75, 0.9])]:
        f = fits.getdata(paths.results / "maps.fits", key)
        ax.contour(tg.X, tg.Y, f, levels=np.nanmax(f) * np.array(lev), colors=col, linewidths=1.4)
    ax.set(xlim=(-150, 150), ylim=(-60, 110))
    ax.axis("off")
    fig.text(0.018, 0.951, "子弹星系团   /   JWST  F150W", fontsize=15, color="white")
    fig.text(0.60, 0.951, "弱透镜总质量", fontsize=13, color="#54ddff")
    fig.text(0.79, 0.951, "Chandra 热气体", fontsize=13, color="#ff6f61")
    fig.text(0.018, 0.017, "北上东左   ·   视场 300″ × 170″   ·   灰度为近红外背景扣除图，等高线按各自峰值分级", fontsize=10, color="#d3dcea")
    fig.savefig(paths.results / "overlay.png", dpi=160)
    plt.close(fig)


def run_nulltest(
    paths: ProjectPaths,
    tg: TangentGrid | None = None,
    cat_data: CatalogData | None = None,
    n_rotations: int = 200,
) -> None:
    tg = tg or build_tangent_grid()
    cat_data = cat_data or load_catalog(
        paths.data / "hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits", tg
    )
    idx, e1, e2, _, _ = load_shapes(paths.results / "shapes.csv")
    rng = np.random.default_rng(3184)
    e = e1 + 1j * e2

    def maximum(ell_vals: np.ndarray) -> tuple[float, float]:
        k = ks_inversion(cat_data.x[idx], cat_data.y[idx], ell_vals, tg)
        return float(np.nanmax(k.real)), float(np.nanmax(abs(k.imag)))

    values = [maximum(e)] + [
        maximum(e * np.exp(2j * rng.uniform(0, np.pi, len(e)))) for _ in range(n_rotations)
    ]
    np.savetxt(paths.results / "rotations.csv", values, delimiter=",", header="max_E,max_abs_B", comments="")
    print("observed", values[0], "null percentiles", np.percentile(values[1:], [50, 95, 100], axis=0))
