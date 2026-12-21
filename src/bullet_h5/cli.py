"""Batch workflow CLI orchestrating: 1) download, 2) analyze, 3) present."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .downloader import download_all
from .ensemble import run_ensemble
from .gas import run_gas_check, run_plasma
from .ks import run_compare, run_nulltest, run_overlay
from .massmaps import run_massmaps, verify_dm_outputs
from .present import run_present
from .shapes import measure_shapes
from .stellar import run_stellar
from .figure import run_figure
from .utils import ProjectPaths, build_tangent_grid, load_catalog, run_step


def run_analyze(paths: ProjectPaths, *, pipeline: str = "all", force: bool = False) -> None:
    tg = build_tangent_grid()
    cat_cache = {}

    def get_cat():
        if "cat" not in cat_cache:
            cat_cache["cat"] = load_catalog(
                paths.data / "hlsp_canucs_jwst-hst_multi_bullet-clu_multi_v1_photometry-cat.fits", tg
            )
        return cat_cache["cat"]

    run_step("shapes", [paths.results / "shapes.csv"], lambda: measure_shapes(paths, tg, get_cat()), force=force)

    if pipeline in ("all", "ks"):
        run_step(
            "ks_compare",
            [
                paths.results / "maps.fits",
                paths.results / "peaks.csv",
                paths.results / "bootstrap.npy",
                paths.results / "comparison.png",
            ],
            lambda: run_compare(paths, tg, get_cat()),
            force=force,
        )
        run_step("ks_overlay", [paths.results / "overlay.png"], lambda: run_overlay(paths, tg), force=force)
        run_step("ks_nulltest", [paths.results / "rotations.csv"], lambda: run_nulltest(paths, tg, get_cat()), force=force)

    if pipeline in ("all", "dm"):
        run_step(
            "gas_check",
            [paths.results / "canucs_gas_check.fits"],
            lambda: run_gas_check(paths, tg),
            force=force,
        )
        run_step(
            "ensemble",
            [paths.dm / "ensemble.npz", paths.dm / "fit.log"],
            lambda: run_ensemble(paths),
            force=force,
        )
        run_step("plasma", [paths.dm / "plasma.npz"], lambda: run_plasma(paths, tg), force=force)
        run_step(
            "stellar",
            [paths.dm / "stars.npy", paths.dm / "members.csv"],
            lambda: run_stellar(paths, tg, get_cat()),
            force=force,
        )
        run_step(
            "massmaps",
            [
                paths.dm / "mass.fits",
                paths.dm / "peaks.csv",
                paths.dm / "contrast.csv",
                paths.dm / "apertures.csv",
                paths.dm / "sensitivity.csv",
                paths.dm / "maps.log",
            ],
            lambda: run_massmaps(paths),
            force=force,
        )
        run_step(
            "figure",
            [paths.dm / "comparison.png", paths.dm / "profiles.png", paths.dm / "profiles_en.png"],
            lambda: run_figure(paths),
            force=force,
        )
        verify_dm_outputs(paths)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bullet-h5",
        description="Bullet Cluster batch workflow: 1) download data, 2) analyze, 3) present H5 & summary.",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root directory (default: cwd)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Stage 1: download raw datasets with SHA-256 verification")
    p_dl.add_argument("--force", action="store_true", help="Re-download files even if already present and valid")
    p_dl.add_argument(
        "--group",
        choices=["all", "core", "extra"],
        default="all",
        help="Subset of manifest entries to download",
    )

    p_an = sub.add_parser("analyze", help="Stage 2: run weak-lensing & DM decomposition analysis")
    p_an.add_argument("--force", action="store_true", help="Re-run analysis steps even if outputs exist")
    p_an.add_argument("--pipeline", choices=["all", "ks", "dm"], default="all", help="Which pipeline to run")

    p_pr = sub.add_parser("present", help="Stage 3: assemble index.html, archive, and print summary")
    p_pr.add_argument("--force", action="store_true", help="Rebuild HTML/JSON/zip even if outputs exist")
    p_pr.add_argument("--serve", action="store_true", help="Start local HTTP server to preview index.html")
    p_pr.add_argument("--port", type=int, default=8000, help="HTTP server port when --serve is set")

    p_run = sub.add_parser("run", help="Batch workflow: execute Stages 1 -> 2 -> 3 sequentially")
    p_run.add_argument("--force", action="store_true", help="Force all stages (download, analyze, present)")
    p_run.add_argument("--force-download", action="store_true", help="Force re-download only")
    p_run.add_argument("--force-analyze", action="store_true", help="Force re-analysis only")
    p_run.add_argument("--force-present", action="store_true", help="Force re-assembly of H5 output only")
    p_run.add_argument("--pipeline", choices=["all", "ks", "dm"], default="all", help="Which analysis pipeline to run")
    p_run.add_argument("--serve", action="store_true", help="Serve index.html locally after completion")
    p_run.add_argument("--port", type=int, default=8000, help="HTTP server port when --serve is set")

    return parser


def _groups_for_flag(group_flag: str) -> set[str] | None:
    if group_flag == "core":
        return {"core", "gas_check"}
    if group_flag == "extra":
        return {"dm_extra", "bagpipes_whl"}
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths(args.root.resolve())

    if args.command == "download":
        download_all(paths.root, force=args.force, groups=_groups_for_flag(args.group))
    elif args.command == "analyze":
        run_analyze(paths, pipeline=args.pipeline, force=args.force)
    elif args.command == "present":
        run_present(paths, force=args.force, serve=args.serve, port=args.port)
    elif args.command == "run":
        print("=== Stage 1/3: Download Data ===")
        download_all(paths.root, force=args.force or args.force_download)
        print("=== Stage 2/3: Process & Analyze Data ===")
        run_analyze(paths, pipeline=args.pipeline, force=args.force or args.force_analyze)
        print("=== Stage 3/3: Present Results ===")
        run_present(paths, force=args.force or args.force_present, serve=args.serve, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
