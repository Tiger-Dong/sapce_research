"""Single source of truth for all downloadable input files, URLs, and SHA-256 checksums."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

CANFAR_ROOT = "https://www.canfar.net/storage/vault/file/canucs/BULLET_DR1/"
HEASARC_ROOT = "https://heasarc.gsfc.nasa.gov/FTP/chandra/data/byobsid/"
SVO_ROOT = "https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=JWST/NIRCam.F"
BAGPIPES_PROJECT_URL = "https://pypi.org/project/bagpipes/1.5.0/"
BAGPIPES_PYPI_JSON_URL = "https://pypi.org/pypi/bagpipes/1.5.0/json"
BAGPIPES_WHEEL_NAME = "bagpipes-1.5.0-py2.py3-none-any.whl"


@dataclass(frozen=True)
class DownloadEntry:
    rel_path: str
    group: str
    url: str
    sha256: str
    size: int | None = None
    pypi_json_url: str | None = None


MANIFEST: tuple[DownloadEntry, ...] = (
    # Core weak-lensing, X-ray, and CANUCS public model inputs (data/)
    DownloadEntry(
        rel_path="data/hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits",
        group="core",
        url=CANFAR_ROOT + "catalogs/hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits",
        sha256="536b4d56cad8f00a89a79b7bfcf1acbe1cf68ac37fea7af8355623cf2d830f8e",
    ),
    DownloadEntry(
        rel_path="data/cluster_members_specz_cat.dat",
        group="core",
        url=CANFAR_ROOT + "lensing/cluster_members_specz_cat.dat",
        sha256="47aaefbc9f85f6133daa0b3362b87b07600e134dbecb9421358949aca8f4aab0",
    ),
    DownloadEntry(
        rel_path="data/evt.fits.gz",
        group="core",
        url=HEASARC_ROOT + "4/3184/primary/acisf03184N004_evt2.fits.gz",
        sha256="4361f5e83a066441d65b015df91f85eafb423dee1b6cf04279d57f54b9339112",
    ),
    DownloadEntry(
        rel_path="data/kappa.fits.gz",
        group="core",
        url=CANFAR_ROOT + "lensing/best_fit_model/best_fit_maps/bulletclu-kappa-best-50mas.fits.gz",
        sha256="83a31777f22ceb326dd693ed1c0bcf31e6fd03645bc8ca0f58fcbf59a39d0747",
        size=219011857,
    ),
    DownloadEntry(
        rel_path="data/psf.fits.gz",
        group="core",
        url=CANFAR_ROOT + "images/hlsp_canucs_jwst_nircam_bullet-clu-40mas_f150w_v1_psf.fits.gz",
        sha256="b5e31094a43ab1c2dca31a10e95eee041a7bff7f0063984374fe923794ae569f",
    ),
    DownloadEntry(
        rel_path="data/bgsub-sci.fits.gz",
        group="core",
        url=CANFAR_ROOT + "images/hlsp_canucs_jwst_nircam_bullet-clu-40mas_f150w_v1_bgsub-sci.fits.gz",
        sha256="deae50301430d9183c590609f011e98475846d1171c79a3f56397aacfe00d65d",
        size=130390783,
    ),
    DownloadEntry(
        rel_path="data/xray_kappa_dsdls1.fits.gz",
        group="gas_check",
        url=CANFAR_ROOT + "lensing/best_fit_model/xray_kappa_dsdls1.fits.gz",
        sha256="4d66cdc3c8f7ebd75eeec3bcc2633c0b5170a479add360552aa389f048feacb9",
    ),
    # Strong-lensing catalogs & reference (extra/)
    DownloadEntry(
        rel_path="extra/bullet_multim_full.dat",
        group="dm_extra",
        url=CANFAR_ROOT + "lensing/bullet_multim_full.dat",
        sha256="ef91278798c784a9f5f911d755e8c3a4ffa0f0e464b40e3c19c5fbda61de8c73",
    ),
    DownloadEntry(
        rel_path="extra/bullet_gold_v4.fk5.dat",
        group="dm_extra",
        url=CANFAR_ROOT + "lensing/bullet_gold_v4.fk5.dat",
        sha256="f10fe1f1543ffe37bf8bbedbd5d1642b8f4a1b5a117852a25c5a230eb2c013c8",
    ),
    DownloadEntry(
        rel_path="extra/README.dat",
        group="dm_extra",
        url=CANFAR_ROOT + "lensing/README.dat",
        sha256="b07d5ba4dcdda65342e974faecb23714a8c63887d9711c9b40e38b25c8a6b84e",
    ),
    # Additional Chandra ACIS exposures (extra/)
    DownloadEntry(
        rel_path="extra/acisf04984N004_evt2.fits.gz",
        group="dm_extra",
        url=HEASARC_ROOT + "4/4984/primary/acisf04984N004_evt2.fits.gz",
        sha256="2d760b92d38f15fc57d5b376cdc8e22a57566b71bba4682d0f357bf320ce8a5b",
    ),
    DownloadEntry(
        rel_path="extra/acisf05355N004_evt2.fits.gz",
        group="dm_extra",
        url=HEASARC_ROOT + "5/5355/primary/acisf05355N004_evt2.fits.gz",
        sha256="9c594bec435cd5328e0a49b691c5ac27e1d17efd102a089dfce50300e9cc9953",
    ),
    DownloadEntry(
        rel_path="extra/acisf05356N004_evt2.fits.gz",
        group="dm_extra",
        url=HEASARC_ROOT + "6/5356/primary/acisf05356N004_evt2.fits.gz",
        sha256="ff1dc781e4312fe869fbba9fef9ce4390658e13b57b56a5df70e648be699a41e",
    ),
    DownloadEntry(
        rel_path="extra/acisf05357N004_evt2.fits.gz",
        group="dm_extra",
        url=HEASARC_ROOT + "7/5357/primary/acisf05357N004_evt2.fits.gz",
        sha256="9085fce4a142d4b615248762234b0ec527a3ca6d07cf97aa243f44074b192f4f",
    ),
    DownloadEntry(
        rel_path="extra/acisf05358N004_evt2.fits.gz",
        group="dm_extra",
        url=HEASARC_ROOT + "8/5358/primary/acisf05358N004_evt2.fits.gz",
        sha256="42eb99060c01addb5bb7afa38f6cfaac65b43e843ccd424846b876c30d34ea94",
    ),
    DownloadEntry(
        rel_path="extra/acisf05361N004_evt2.fits.gz",
        group="dm_extra",
        url=HEASARC_ROOT + "1/5361/primary/acisf05361N004_evt2.fits.gz",
        sha256="8fd44428bf4cace35afe0d87355413bea7331dddd6b96a0776a1413dbbc8b6e2",
    ),
    # SVO JWST/NIRCam filter transmission curves (extra/)
    DownloadEntry(
        rel_path="extra/F090W.xml",
        group="dm_extra",
        url=SVO_ROOT + "090W",
        sha256="e543c0bd4e8e15f6b9b49a2b7d04a507fc1e9d36dbaa1dfda5248970a94faed3",
    ),
    DownloadEntry(
        rel_path="extra/F115W.xml",
        group="dm_extra",
        url=SVO_ROOT + "115W",
        sha256="8b20845e7ad4f91063b867bdf4a85d68d37e85beb84c2f3fd3b6ec3d76c20575",
    ),
    DownloadEntry(
        rel_path="extra/F150W.xml",
        group="dm_extra",
        url=SVO_ROOT + "150W",
        sha256="0bdcfd2a9520091b1bab7c0ef0e406852a37f52cab718d74d478064556306637",
    ),
    DownloadEntry(
        rel_path="extra/F200W.xml",
        group="dm_extra",
        url=SVO_ROOT + "200W",
        sha256="ad13a8ec3957cf31ff8b3fed14e97473de48aabd25828e94ace4f30b123fb418",
    ),
    DownloadEntry(
        rel_path="extra/F277W.xml",
        group="dm_extra",
        url=SVO_ROOT + "277W",
        sha256="503870e4b115e9ad534dabb09b40b5d98b1f2834447aac4afb3e209a4d5056f8",
    ),
    DownloadEntry(
        rel_path="extra/F356W.xml",
        group="dm_extra",
        url=SVO_ROOT + "356W",
        sha256="9f1cd99657822fa5adbecc87ead7e81b8d628eb6f0eb4ce309c6a9e8a1a32734",
    ),
    DownloadEntry(
        rel_path="extra/F410M.xml",
        group="dm_extra",
        url=SVO_ROOT + "410M",
        sha256="01b9b8323c4491929b4b5990d1a4142d1ecc79b8cd5ae394c4cdfa1617f864a3",
    ),
    DownloadEntry(
        rel_path="extra/F444W.xml",
        group="dm_extra",
        url=SVO_ROOT + "444W",
        sha256="390eca18429a9258d8442b2e8f0ca94edbea461e61c72d5df1ce5087997a3d6b",
    ),
    # Clowe et al. 2006 reference PDF and BAGPIPES stellar template grid wheel (extra/)
    DownloadEntry(
        rel_path="extra/clowe.pdf",
        group="dm_extra",
        url="https://arxiv.org/pdf/astro-ph/0608407",
        sha256="59f2fb580797de5e5007fcea490a0f6c36036364546dbbb6a319a6e2fb5d0209",
    ),
    DownloadEntry(
        rel_path=f"extra/{BAGPIPES_WHEEL_NAME}",
        group="bagpipes_whl",
        url=BAGPIPES_PROJECT_URL,
        sha256="6bcf3c63ce38b690b94543924a3eb9d98157af22eb8e1b48df0e3f64c63e9dea",
        pypi_json_url=BAGPIPES_PYPI_JSON_URL,
    ),
)


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def select_entries(groups: Iterable[str] | None = None) -> list[DownloadEntry]:
    if groups is None:
        return list(MANIFEST)
    wanted = set(groups)
    return [entry for entry in MANIFEST if entry.group in wanted]


def verify_manifest(root: Path, entries: Iterable[DownloadEntry] | None = None) -> list[str]:
    errors: list[str] = []
    for entry in entries or MANIFEST:
        path = root / entry.rel_path
        if not path.exists():
            errors.append(f"missing: {entry.rel_path}")
            continue
        actual = sha256_file(path)
        if actual != entry.sha256:
            errors.append(f"sha256 mismatch for {entry.rel_path}: expected {entry.sha256}, got {actual}")
    return errors
