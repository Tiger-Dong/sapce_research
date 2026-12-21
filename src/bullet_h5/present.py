"""Stage 3: build H5 data bundle, assemble index.html & bullet_dm.zip, and present results."""

from __future__ import annotations

import base64
import csv
import functools
import http.server
import io
import json
import re
import socketserver
import zipfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import gaussian_filter as smooth

from .figure import run_profiles
from .i18n import HTML_STRINGS, JS_STRINGS
from .joint import load_joint_inputs, render
from .manifest import MANIFEST, sha256_file
from .utils import (
    CRIT_DENSITY,
    ProjectPaths,
    blur_masked,
    ks_inversion,
    load_shapes,
    project_chandra_events,
    run_step,
    stretch_nir_image,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _enc(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _jpeg(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.uint8(img[::-1] * 255)).save(buf, format="JPEG", quality=90)
    return _enc(buf.getvalue())


def _crop(f: np.ndarray) -> np.ndarray:
    return f[94:259, 54:359][::-1]


def _arr(f: np.ndarray) -> str:
    return _enc(_crop(f).astype("<f4").tobytes())


def build_h5_data(paths: ProjectPaths) -> Path:
    inputs = load_joint_inputs(paths)
    tg = inputs.tg

    img = stretch_nir_image(
        paths.data / "bgsub-sci.fits.gz",
        slice(2457, 6582),
        slice(1457, 9082),
        block=5,
        norm_scale=0.48,
        asinh_div=5.7,
    )
    obs = _jpeg(img)

    ens = np.load(paths.dm / "ensemble.npz")
    with fits.open(paths.dm / "mass.fits") as M:
        maps = {
            k: _arr(M[k].data / 1e8)
            for k in ["A_TOTAL", "A_GAS", "STARS", "A_DM", "B_TOTAL", "B_DM", "B_GAS", "A_BOOT_SD"]
        }

    for name, p in zip(ens["names"], ens["params"]):
        maps[str(name)] = _arr(blur_masked(render(ens["base"], p, tg.X, tg.Y)) * CRIT_DENSITY / 1e8)

    plasma = np.load(paths.dm / "plasma.npz")
    maps["no_bg"] = _arr(blur_masked(plasma["no_bg"]) / 1e8)
    maps["xr"] = _arr(smooth(plasma["counts"], 5))
    gas_single, _ = project_chandra_events(paths.data / "evt.fits.gz", tg)
    maps["xr1"] = _arr(smooth(gas_single, 5))

    i, e1, e2, u1, u2 = load_shapes(paths.results / "shapes.csv")
    for label, q in [("psf", e1 + 1j * e2), ("raw", u1 + 1j * u2)]:
        for s in [12, 16, 20, 24]:
            t = ks_inversion(inputs.cat.x[i], inputs.cat.y[i], q, tg, s)
            maps[label + str(s)] = _arr(t.real)
            maps[label + "B" + str(s)] = _arr(t.imag)

    files = []
    for entry in MANIFEST:
        p = paths.root / entry.rel_path
        sig = sha256_file(p)
        assert sig == entry.sha256, f"Checksum mismatch for {entry.rel_path}"
        files.append([entry.rel_path, p.stat().st_size, entry.url, sig])

    data = dict(
        obs=obs,
        maps=maps,
        ap=_read_csv(paths.dm / "apertures.csv"),
        sens=_read_csv(paths.dm / "sensitivity.csv"),
        files=files,
        arcs=np.round(np.c_[inputs.sx, inputs.sy], 2).tolist(),
        shapes=np.round(
            np.c_[inputs.wx[inputs.ok], inputs.wy[inputs.ok], inputs.e.real[inputs.ok], inputs.e.imag[inputs.ok]],
            3,
        ).tolist(),
    )
    out = paths.dm / "h5data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return out


def render_html_language(template: str, h5data: str, profile_b64: str, lang: str, *, local_inputs: bool = False) -> str:
    strings = HTML_STRINGS[lang]
    js_json = json.dumps(JS_STRINGS[lang], ensure_ascii=False, separators=(",", ":"))
    rendered = re.sub(r"\{\{([a-z0-9_]+)\}\}", lambda m: strings[m.group(1)], template)
    return (
        rendered.replace("H5_DATA", h5data)
        .replace("I18N_DATA", js_json)
        .replace("PROFILE_IMG", profile_b64)
        .replace("LOCAL_INPUTS", json.dumps(local_inputs))
    )


def assemble_html(paths: ProjectPaths) -> tuple[Path, Path]:
    template = paths.h5_template.read_text(encoding="utf-8")
    h5data = (paths.dm / "h5data.json").read_text(encoding="utf-8")
    local_inputs = all((paths.root / entry.rel_path).is_file() for entry in MANIFEST)
    for lang, output in (("zh", paths.index_html), ("en", paths.index_en_html)):
        profile_b64 = _enc((paths.dm / HTML_STRINGS[lang]["profile_file"]).read_bytes())
        html = render_html_language(template, h5data, profile_b64, lang, local_inputs=local_inputs)
        output.write_text(html, encoding="utf-8")
    return paths.index_html, paths.index_en_html


def build_archive(paths: ProjectPaths) -> Path:
    archive_files: list[Path] = []
    for folder in [paths.root / "src", paths.root / "tests"]:
        if folder.is_dir():
            archive_files.extend(sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts))
    for static in [
        paths.root / "pyproject.toml",
        paths.root / "uv.lock",
        paths.root / ".python-version",
        paths.root / "h5.template",
        paths.dm_report,
        paths.root / "README.md",
        paths.root / "run_workflow.sh",
    ]:
        if static.is_file():
            archive_files.append(static)
    for out_dir, exclude in [(paths.dm, {"h5data.json", "plasma.npz", "stars.npy"}), (paths.results, set())]:
        if out_dir.is_dir():
            for f in sorted(out_dir.iterdir()):
                if f.is_file() and f.name not in exclude:
                    archive_files.append(f)

    with zipfile.ZipFile(paths.archive_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in archive_files:
            if f.name != ".DS_Store":
                zf.write(f, f.relative_to(paths.root))
    return paths.archive_zip


def summarize_results(paths: ProjectPaths) -> str:
    lines = ["=== Bullet Cluster (1E 0657-56) Results Summary ==="]
    ap_path = paths.dm / "apertures.csv"
    if ap_path.is_file():
        rows = [r for r in _read_csv(ap_path) if int(r["R_kpc"]) == 250]
        lines.append("250 kpc Aperture Mass Budget (1e14 Msun):")
        for r in rows:
            lines.append(
                f"  - {r['side']:4s}: A_total={float(r['A_total'])/1e14:.3f}, "
                f"A_gas={float(r['A_gas'])/1e14:.3f}, stars={float(r['stars'])/1e14:.3f}, "
                f"A_DM={float(r['A_DM'])/1e14:.3f} [{float(r['boot16'])/1e14:.3f}..{float(r['boot84'])/1e14:.3f}], "
                f"B_DM={float(r['B_DM'])/1e14:.3f} (rel={100*float(r['relative_delta']):+.1f}%)"
            )

    peaks_path = paths.results / "peaks.csv"
    if peaks_path.is_file():
        rows = [r for r in _read_csv(peaks_path) if r["map"] == "F150W_E"]
        if rows:
            lines.append("Weak-Lensing (F150W_E) vs X-ray Gas Peak Offsets:")
            for r in rows:
                lines.append(
                    f"  - {r['region']:6s}: offset={float(r['gas_arcsec']):.1f}\" ({float(r['gas_kpc']):.0f} kpc)"
                )

    artifacts = [
        paths.index_html,
        paths.index_en_html,
        paths.archive_zip,
        paths.dm / "comparison.png",
        paths.dm / "profiles.png",
        paths.dm / "profiles_en.png",
        paths.results / "comparison.png",
        paths.results / "overlay.png",
    ]
    lines.append("Available Presentation Artifacts:")
    for a in artifacts:
        status = "ready" if a.is_file() else "missing"
        lines.append(f"  - {a.relative_to(paths.root)} ({status})")
    summary = "\n".join(lines)
    print(summary)
    return summary


def serve_html(paths: ProjectPaths, port: int = 8000) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(paths.root))
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        print(f"Serving {paths.root} (Ctrl+C to stop)\n中文     {base}/index.html\nEnglish  {base}/index_en.html", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped local server.")


def _outdated(outputs: list[Path], inputs: list[Path]) -> bool:
    """Refresh cached outputs when any available upstream file has changed."""
    latest = max((p.stat().st_mtime_ns for p in inputs if p.is_file()), default=0)
    return any(not p.is_file() or p.stat().st_mtime_ns < latest for p in outputs)


def run_present(paths: ProjectPaths, *, force: bool = False, serve: bool = False, port: int = 8000) -> None:
    if (paths.dm / "mass.fits").is_file() and (paths.dm / "apertures.csv").is_file():
        translations = Path(__file__).with_name("i18n.py")
        profiles = [paths.dm / HTML_STRINGS[lang]["profile_file"] for lang in ("zh", "en")]
        plot_inputs = [paths.dm / "apertures.csv", translations, Path(__file__).with_name("figure.py")]
        run_step("profiles", profiles, lambda: run_profiles(paths), force=_outdated(profiles, plot_inputs))
        data = paths.dm / "h5data.json"
        inputs = [paths.dm / name for name in ("mass.fits", "ensemble.npz", "plasma.npz", "apertures.csv", "sensitivity.csv")]
        inputs.append(paths.results / "shapes.csv")
        run_step("h5_data", [data], lambda: build_h5_data(paths), force=force or _outdated([data], inputs))
        pages = [paths.index_html, paths.index_en_html]
        stale = _outdated(pages, [data, paths.h5_template, translations, *profiles])
        rebuilt = run_step("assemble_html", pages, lambda: assemble_html(paths), force=force or stale)
        run_step("build_archive", [paths.archive_zip], lambda: build_archive(paths), force=force or rebuilt)
    else:
        print("[warn] DM outputs missing; skipping HTML assembly until analysis finishes.")
    summarize_results(paths)
    if serve:
        serve_html(paths, port=port)
