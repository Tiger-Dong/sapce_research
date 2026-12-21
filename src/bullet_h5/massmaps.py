"""Assemble 10-layer FITS surface-density cube, aperture budgets, sensitivity CSVs, and verify closure."""

from __future__ import annotations

import csv

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter as smooth, maximum_filter

from .gas import aperture_masses
from .joint import JointInputs, load_joint_inputs, render
from .utils import (
    ARCSEC_TO_KPC,
    CRIT_DENSITY,
    ProjectPaths,
    TangentGrid,
    ZLENS,
    blur_masked,
    project_fits,
)


def find_dm_peaks(f: np.ndarray, roi: np.ndarray, tg: TangentGrid) -> np.ndarray:
    ans = []
    for side in [tg.X < 0, tg.X >= 0]:
        jj, ii = np.unravel_index(
            np.nanargmax(np.where(side & roi & (f == maximum_filter(np.nan_to_num(f), 31)), f, np.nan)),
            tg.X.shape,
        )
        ans.append([tg.X[jj, ii], tg.Y[jj, ii], tg.ra[jj, ii], tg.dec[jj, ii], f[jj, ii]])
    return np.array(ans)


def run_massmaps(paths: ProjectPaths, inputs: JointInputs | None = None) -> None:
    inputs = inputs or load_joint_inputs(paths)
    tg = inputs.tg
    ens = np.load(paths.dm / "ensemble.npz")
    base = ens["base"]
    pub = project_fits(paths.data / "kappa.fits.gz", tg.ra, tg.dec, block=20, scale_factor=CRIT_DENSITY)
    pubgas = project_fits(paths.data / "xray_kappa_dsdls1.fits.gz", tg.ra, tg.dec, block=1, scale_factor=CRIT_DENSITY)
    plasma = np.load(paths.dm / "plasma.npz")
    star = np.load(paths.dm / "stars.npy")
    gasA = plasma["gas"]

    P = np.vstack([ens["params"], ens["boots"]])
    raw = np.array([render(base, p, tg.X, tg.Y).astype("f4") * CRIT_DENSITY for p in P])
    sig = 16
    n = len(ens["names"])
    A = blur_masked(raw[0], sig)
    B = blur_masked(pub, sig)
    SA = blur_masked(star, sig)
    GA = blur_masked(gasA, sig)
    GB = blur_masked(pubgas, sig)
    resid = A - GA - SA
    ref = B - GB - SA
    den = smooth(tg.grid(inputs.wx[inputs.ok], inputs.wy[inputs.ok]), 25)
    roi = (tg.X >= -146) & (tg.X <= 158) & (tg.Y >= -66) & (tg.Y <= 98) & np.isfinite(pub) & np.isfinite(pubgas) & (den > 0.004)
    assert np.isfinite(ref[roi]).all()
    unc = np.std([render(base, p, tg.X, tg.Y, sig) * CRIT_DENSITY for p in ens["boots"]], axis=0)

    maps = dict(
        A_TOTAL=A,
        A_GAS=GA,
        STARS=SA,
        A_DM=resid,
        B_TOTAL=B,
        B_GAS=GB,
        B_DM=ref,
        DELTA=resid - ref,
        A_BOOT_SD=unc,
        A_SHARED_GAS=A - GB - SA,
    )
    hs = [fits.PrimaryHDU()]
    for key, f in maps.items():
        h = tg.wcs.to_header()
        h["BUNIT"] = "Msun kpc-2"
        h["SIGMAAS"] = sig
        h["ZLENS"] = ZLENS
        h["COMMENT"] = "DM is residual after hot gas and catalog stars. Conditional on priors."
        hs.append(fits.ImageHDU(np.where(roi, f, np.nan).astype("f4"), header=h, name=key))
    fits.HDUList(hs).writeto(paths.dm / "mass.fits", overwrite=True, checksum=True)

    logs: list[str] = []

    def log(*parts: object) -> None:
        line = " ".join(str(x) for x in parts)
        logs.append(line)
        print(line)

    log(
        "correlation, median difference, RMS, min",
        np.corrcoef(resid[roi], ref[roi])[0, 1],
        np.median((resid - ref)[roi]),
        np.mean(((resid - ref)[roi]) ** 2) ** 0.5,
        resid[roi].min(),
    )

    with open(paths.dm / "peaks.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "side", "west_arcsec", "north_arcsec", "RA", "Dec", "peak_Msun_kpc2"])
        for key in ["A_DM", "B_DM", "A_GAS", "STARS", "A_TOTAL"]:
            for label, pt in zip(["main", "sub"], find_dm_peaks(maps[key], roi, tg)):
                writer.writerow([key, label, *pt])

    ann = (np.hypot(tg.X, tg.Y) > 130) & (np.hypot(tg.X, tg.Y) < 155)
    log("outer A, B", raw[0][ann].mean() / CRIT_DENSITY, pub[ann].mean() / CRIT_DENSITY)

    with open(paths.dm / "contrast.csv", "w", newline="") as ff:
        wr = csv.writer(ff)
        wr.writerow(["side", "A_excess_Msun", "B_excess_Msun", "A_minus_B_over_B"])
        for side, j in [("main", 0), ("sub", 3)]:
            xx, yy = tg.xy(inputs.r[j], inputs.d[j])
            R = np.hypot(tg.X - xx, tg.Y - yy) * ARCSEC_TO_KPC
            inner = R <= 250
            ring = (R >= 300) & (R < 400)

            def excess(f: np.ndarray) -> float:
                return float((f[inner].mean() - f[ring].mean()) * inner.sum() * ARCSEC_TO_KPC**2)

            v1, v2 = excess(raw[0] - gasA - star), excess(pub - pubgas - star)
            wr.writerow([side, v1, v2, v1 / v2 - 1])

    log("Clowe apertures: stars, gas A, gas B", aperture_masses(star, tg), aperture_masses(gasA, tg), aperture_masses(pubgas, tg))

    with open(paths.dm / "apertures.csv", "w", newline="") as f, open(paths.dm / "sensitivity.csv", "w", newline="") as sf:
        writer = csv.writer(f)
        writer.writerow(
            [
                "side",
                "R_kpc",
                "RA",
                "Dec",
                "A_total",
                "A_gas",
                "stars",
                "A_DM",
                "boot16",
                "boot84",
                "B_total",
                "B_gas",
                "B_DM",
                "relative_delta",
                "A_DM_fraction",
                "A_sharedgas_DM",
                "A_ICL30_DM",
            ]
        )
        wr = csv.writer(sf)
        wr.writerow(["side", "R_kpc", "scenario", "A_DM_Msun", "outer_kappa"])
        for side, j in [("main", 0), ("sub", 3)]:
            xx, yy = tg.xy(inputs.r[j], inputs.d[j])
            for radius in [100, 150, 200, 250]:
                mask = np.hypot(tg.X - xx, tg.Y - yy) * ARCSEC_TO_KPC <= radius

                def mass(field: np.ndarray) -> np.ndarray | float:
                    return field[..., mask].sum(axis=-1, dtype=float) * ARCSEC_TO_KPC**2

                at, ag, st, bt, bg = map(mass, [raw, gasA, star, pub, pubgas])
                assert np.isfinite([bt, bg]).all()
                residuals = at - ag - st
                ad = residuals[0]
                bd = bt - bg - st
                row = [
                    side,
                    radius,
                    inputs.r[j],
                    inputs.d[j],
                    at[0],
                    ag,
                    st,
                    ad,
                    *np.percentile(residuals[n:], [16, 84]),
                    bt,
                    bg,
                    bd,
                    ad / bd - 1,
                    ad / at[0],
                    at[0] - bg - st,
                    ad - 0.3 * st,
                ]
                writer.writerow(row)
                for name, val, outer in zip(ens["names"], residuals, ens["outer"]):
                    wr.writerow([side, radius, name, val, outer])
                for name, val in [
                    ("gas_no_bg", at[0] - mass(plasma["no_bg"]) - st),
                    ("stars_double", ad - st),
                    ("stars_half", ad + 0.5 * st),
                    ("gas_plus20", ad - 0.2 * ag),
                    ("gas_minus20", ad + 0.2 * ag),
                ]:
                    wr.writerow([side, radius, name, val, ens["outer"][0]])
                if radius == 250:
                    log(side, np.round(np.array(row[4:13]) / 1e14, 4), row[13:15])

    (paths.dm / "maps.log").write_text("\n".join(logs) + "\n", encoding="utf-8")


def verify_dm_outputs(paths: ProjectPaths, expected_boots: int = 80) -> None:
    with fits.open(paths.dm / "mass.fits", checksum=True) as f:
        f.verify("exception")
        for h in f:
            assert h.verify_checksum() == 1
        for side in "AB":
            val = f[side + "_TOTAL"].data - f[side + "_GAS"].data - f["STARS"].data
            np.testing.assert_allclose(val, f[side + "_DM"].data, rtol=2e-6)
        np.testing.assert_allclose(f["A_DM"].data - f["B_DM"].data, f["DELTA"].data, atol=256)
        assert np.isfinite(f["A_DM"].data).sum() > 40000
    tab = np.genfromtxt(paths.dm / "apertures.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    assert len(tab) == 8
    for key in "AB":
        np.testing.assert_allclose(tab[key + "_DM"], tab[key + "_total"] - tab[key + "_gas"] - tab["stars"])
    assert np.load(paths.dm / "ensemble.npz")["boots"].shape[0] == expected_boots
    print("FITS checksums, mass closure, apertures and bootstrap size verified.")
