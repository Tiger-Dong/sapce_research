from __future__ import annotations

import base64
import csv
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from bullet_h5 import cli
from bullet_h5.i18n import HTML_STRINGS, JS_STRINGS
from bullet_h5.massmaps import verify_dm_outputs
from bullet_h5.present import assemble_html, build_archive, run_present, summarize_results
from bullet_h5.utils import ProjectPaths, build_tangent_grid, run_step, should_run


def test_should_run_and_run_step_skip_and_force(tmp_path: Path):
    out = tmp_path / "sub" / "artifact.txt"
    calls = 0

    def produce():
        nonlocal calls
        calls += 1
        out.write_text("ok", encoding="utf-8")

    # Missing file -> runs
    assert should_run([out])
    assert run_step("demo", [out], produce, force=False) is True
    assert calls == 1

    # Present non-empty file -> skipped when force=False
    assert not should_run([out])
    assert run_step("demo", [out], produce, force=False) is False
    assert calls == 1

    # Empty 0-byte file -> re-runs even with force=False
    out.write_text("", encoding="utf-8")
    assert should_run([out])
    assert run_step("demo", [out], produce, force=False) is True
    assert calls == 2

    # Present non-empty file with force=True -> re-runs
    assert run_step("demo", [out], produce, force=True) is True
    assert calls == 3


def _populate_synthetic_dm_outputs(paths: ProjectPaths) -> None:
    tg = build_tangent_grid()
    paths.dm.mkdir(parents=True, exist_ok=True)
    paths.results.mkdir(parents=True, exist_ok=True)

    a_total = np.full(tg.X.shape, 10.0, dtype="f4")
    a_gas = np.full(tg.X.shape, 2.0, dtype="f4")
    stars = np.full(tg.X.shape, 0.5, dtype="f4")
    a_dm = a_total - a_gas - stars
    b_total = np.full(tg.X.shape, 12.0, dtype="f4")
    b_gas = np.full(tg.X.shape, 2.5, dtype="f4")
    b_dm = b_total - b_gas - stars
    delta = a_dm - b_dm
    boot_sd = np.full(tg.X.shape, 0.3, dtype="f4")

    hdus = [fits.PrimaryHDU()]
    for name, arr in [
        ("A_TOTAL", a_total),
        ("A_GAS", a_gas),
        ("STARS", stars),
        ("A_DM", a_dm),
        ("B_TOTAL", b_total),
        ("B_GAS", b_gas),
        ("B_DM", b_dm),
        ("DELTA", delta),
        ("A_BOOT_SD", boot_sd),
        ("A_SHARED_GAS", a_total - b_gas - stars),
    ]:
        hdus.append(fits.ImageHDU(arr, header=tg.wcs.to_header(), name=name))
    fits.HDUList(hdus).writeto(paths.dm / "mass.fits", overwrite=True, checksum=True)

    with open(paths.dm / "apertures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "side", "R_kpc", "RA", "Dec", "A_total", "A_gas", "stars", "A_DM",
                "boot16", "boot84", "B_total", "B_gas", "B_DM", "relative_delta",
                "A_DM_fraction", "A_sharedgas_DM", "A_ICL30_DM",
            ]
        )
        for side in ["main", "sub"]:
            for r_kpc in [100, 150, 200, 250]:
                at, ag, st = 1.8e14, 0.2e14, 0.03e14
                ad = at - ag - st
                bt, bg = 2.4e14, 0.25e14
                bd = bt - bg - st
                w.writerow([side, r_kpc, 104.6, -55.9, at, ag, st, ad, ad * 0.95, ad * 1.05, bt, bg, bd, ad / bd - 1, ad / at, at - bg - st, ad - 0.3 * st])

    np.savez(paths.dm / "ensemble.npz", boots=np.zeros((80, 10)))
    for name in ["contrast.csv", "members.csv", "peaks.csv", "sensitivity.csv", "fit.log", "maps.log", "comparison.png", "profiles.png"]:
        (paths.dm / name).write_bytes(b"placeholder")
    (paths.dm / "profiles.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (paths.dm / "profiles_en.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-en")
    (paths.dm / "plasma.npz").write_bytes(b"fake")
    (paths.dm / "stars.npy").write_bytes(b"fake")

    with open(paths.results / "peaks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["map", "region", "west_arcsec", "north_arcsec", "RA_deg", "Dec_deg", "gas_arcsec", "gas_kpc", "light_arcsec"])
        w.writerow(["F150W_E", "main", -66, 0, 104.6, -55.9, 66.8, 295.0, 13.0])
        w.writerow(["F150W_E", "bullet", 70, 20, 104.5, -55.9, 33.0, 146.0, 4.5])
    for name in ["shapes.csv", "maps.fits", "bootstrap.npy", "comparison.png", "overlay.png", "rotations.csv", "canucs_gas_check.fits"]:
        if not (paths.results / name).exists():
            (paths.results / name).write_bytes(b"placeholder")


def test_verify_assemble_archive_and_summary(tmp_path: Path):
    paths = ProjectPaths(tmp_path)
    _populate_synthetic_dm_outputs(paths)
    verify_dm_outputs(paths)

    repo_root = Path(__file__).resolve().parents[1]
    shutil.copy(repo_root / "h5.template", paths.h5_template)
    shutil.copy(repo_root / "DM_REPORT.md", paths.dm_report)
    shutil.copy(repo_root / "pyproject.toml", paths.root / "pyproject.toml")
    for filename in ("uv.lock", ".python-version"):
        shutil.copy(repo_root / filename, paths.root / filename)
    (paths.dm / ".DS_Store").write_bytes(b"irrelevant")
    (paths.dm / "h5data.json").write_text(
        json.dumps({"obs": "", "maps": {}, "ap": [], "sens": [], "files": [], "arcs": [], "shapes": []}, separators=(",", ":"))
    )

    en_path, zh_path = assemble_html(paths)
    assert en_path == paths.index_html == tmp_path / "index.html"
    assert zh_path == paths.index_zh_html == tmp_path / "index_zh.html"

    zh_text = zh_path.read_text(encoding="utf-8")
    en_text = en_path.read_text(encoding="utf-8")

    for text in (zh_text, en_text):
        assert "H5_DATA" not in text
        assert "I18N_DATA" not in text
        assert "PROFILE_IMG" not in text
        assert "const localInputs=false" in text
        assert "LOCAL_INPUTS" not in text
        assert text.index("const localInputs=") < text.index("$('inventory').textContent")
        assert "navigator.language" not in text
        assert 'http-equiv="refresh"' not in text.lower()
        assert not re.search(r"\{\{[a-z0-9_]+\}\}", text)
        assert '"arcs":[]' in text

    assert '<html lang="zh-CN">' in zh_text
    assert 'href="index.html">English</a>' in zh_text
    assert '<html lang="en">' in en_text
    assert 'href="index_zh.html">中文</a>' in en_text
    assert "After Galaxy Clusters Collide" in en_text
    assert "星系团相撞后" in zh_text
    for page, filename in [(zh_text, "profiles.png"), (en_text, "profiles_en.png")]:
        encoded = base64.b64encode((paths.dm / filename).read_bytes()).decode("ascii")
        assert f'data:image/png;base64,{encoded}"' in page
        assert f"'dm/{filename}'" in page

    # Verify i18n dictionaries have matching keys
    assert set(HTML_STRINGS["zh"].keys()) == set(HTML_STRINGS["en"].keys())
    assert set(JS_STRINGS["zh"].keys()) == set(JS_STRINGS["en"].keys())

    zip_path = build_archive(paths)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "dm/mass.fits" in names
        assert "results/shapes.csv" in names
        assert "dm/h5data.json" not in names
        assert "dm/plasma.npz" not in names
        assert {"uv.lock", ".python-version"} <= names
        assert "dm/.DS_Store" not in names

    summary = summarize_results(paths)
    assert "250 kpc Aperture Mass Budget" in summary
    assert "index_zh.html (ready)" in summary
    assert "295 kpc" in summary

    # Simulate upgrading from the previous Chinese homepage.
    en_path.write_text(zh_text, encoding="utf-8")
    zh_path.unlink()
    run_present(paths, force=False)
    assert en_path.read_text(encoding="utf-8") == en_text
    assert zh_path.read_text(encoding="utf-8") == zh_text

    # An earlier build can have two pages but only a Chinese plot.
    (paths.dm / "profiles_en.png").unlink()
    run_present(paths)
    assert (paths.dm / "profiles_en.png").read_bytes() != (paths.dm / "profiles.png").read_bytes()
    assert en_path.read_text(encoding="utf-8") != en_text
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.read("dm/profiles_en.png") == (paths.dm / "profiles_en.png").read_bytes()


def test_run_analyze_skips_existing_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = ProjectPaths(tmp_path)
    _populate_synthetic_dm_outputs(paths)

    invoked: list[str] = []
    monkeypatch.setattr(cli, "load_catalog", lambda *args, **kwargs: object())
    for attr in ["measure_shapes", "run_compare", "run_overlay", "run_nulltest", "run_gas_check", "run_ensemble", "run_plasma", "run_stellar", "run_massmaps", "run_figure"]:
        monkeypatch.setattr(cli, attr, lambda *args, _a=attr, **kwargs: invoked.append(_a))

    # All outputs exist -> force=False must skip every compute step
    cli.run_analyze(paths, pipeline="all", force=False)
    assert invoked == []

    # force=True must invoke every compute step
    cli.run_analyze(paths, pipeline="all", force=True)
    assert len(invoked) == 10


def test_cli_batch_run_stages_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    order: list[tuple[str, bool]] = []
    monkeypatch.setattr(cli, "download_all", lambda root, force=False, groups=None: order.append(("download", force)))
    monkeypatch.setattr(cli, "run_analyze", lambda paths, pipeline="all", force=False: order.append(("analyze", force)))
    monkeypatch.setattr(cli, "run_present", lambda paths, force=False, serve=False, port=8000: order.append(("present", force)))

    rc = cli.main(["--root", str(tmp_path), "run", "--force-analyze"])
    assert rc == 0
    assert order == [("download", False), ("analyze", True), ("present", False)]


def test_run_serve_builds_both_pages_before_listening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = ProjectPaths(tmp_path)
    _populate_synthetic_dm_outputs(paths)
    shutil.copy(Path(__file__).resolve().parents[1] / "h5.template", paths.h5_template)
    (paths.dm / "h5data.json").write_text('{"maps":{}}', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "download_all", lambda root, force: {})
    served = []

    def check_pages(project, port):
        assert project == paths
        assert '<html lang="zh-CN">' in project.index_zh_html.read_text(encoding="utf-8")
        assert '<html lang="en">' in project.index_html.read_text(encoding="utf-8")
        assert project.archive_zip.is_file()
        served.append(port)

    monkeypatch.setattr("bullet_h5.present.serve_html", check_pages)
    assert cli.main(["run", "--serve"]) == 0
    assert served == [8000]


def test_updated_analysis_refreshes_both_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = ProjectPaths(tmp_path)
    _populate_synthetic_dm_outputs(paths)
    shutil.copy(Path(__file__).resolve().parents[1] / "h5.template", paths.h5_template)
    data = paths.dm / "h5data.json"
    data.write_text('{"old":true}', encoding="utf-8")
    assemble_html(paths)
    os.utime(data, (1, 1))
    monkeypatch.setattr("bullet_h5.present.build_h5_data", lambda p: data.write_text('{"new":true}'))
    run_present(paths)
    for page in (paths.index_html, paths.index_zh_html):
        assert '{"new":true}' in page.read_text(encoding="utf-8")
