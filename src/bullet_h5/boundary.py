"""Outer NFW boundary prior from Cha et al. arXiv:2512.03150v1 Table 2 (3cS)."""

from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.cosmology import Cosmology


def nfw(
    xx: np.ndarray,
    yy: np.ndarray,
    centers: np.ndarray,
    cos: Cosmology,
    scale: float,
    crit: float,
) -> np.ndarray:
    rho = cos.critical_density(0.296).to_value(u.Msun / u.kpc**3)
    val = 0
    for (x, y), mass, c in zip(centers, [6.09, 4.74, 1.49], [1.68, 2.5, 9.72]):
        rs = (mass * 1e14 / (4 * np.pi / 3 * 200 * rho)) ** (1 / 3) / c
        rhos = rho * 200 / 3 * c**3 / (np.log1p(c) - c / (1 + c))
        a = np.maximum(0.001, np.hypot(xx - x, yy - y) * scale / rs).astype(complex)
        f = (1 - abs(np.arccos(1 / a)) / np.sqrt(abs(a * a - 1))) / (a * a - 1)
        val = val + 2 * rhos * rs * f.real / crit
    return val
