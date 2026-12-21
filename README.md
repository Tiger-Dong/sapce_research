# Bullet Cluster · Where is the mass after a collision?

Compare the hot gas seen by Chandra with the projected mass inferred from gravitational lensing in the Bullet Cluster (1E 0657−56, redshift 0.296). Toggle the layers, inspect background galaxy shapes, and test how the inferred residual mass changes when you adjust the model.

[Open the interactive report](https://tiger-dong.github.io/space_research/) · [中文版](https://tiger-dong.github.io/space_research/index_zh.html)

[Download the full project](https://github.com/Tiger-Dong/space_research/archive/refs/heads/main.zip) · [研究报告（中文）](DM_REPORT.md) · [Mass table](dm/apertures.csv) · [Analysis code and results](bullet_dm.zip)

![JWST near-infrared view with cyan weak-lensing contours and orange Chandra X-ray contours](results/overlay.png)

## Explore the interactive report

Extract the full project ZIP and open **`index.html`** for English or **`index_zh.html`** for Chinese. The interactive maps work offline without Python. Keep the extracted folders together for the report and derived data links. The 26 original inputs are linked to their publishers and can be downloaded separately by the workflow.

**中文**　下载并解压完整项目后，双击 `index_zh.html`。先切换「热气体」和「剩余质量」观察两者的峰值位置，再进入「修正实验」，比较不同假设下的质量估计。

## What the calculation shows

At a projected radius of 250 kpc around each selected bright cluster galaxy, the joint fit gives the following estimates in units of 10¹⁴ solar masses.

| Region | Total | Hot gas | Stars | Residual | Residual fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main cluster | 1.890 | 0.216 | 0.029 | 1.645 | 87.0% |
| Bullet subcluster | 1.284 | 0.149 | 0.015 | 1.120 | 87.2% |

Residual mass is the projected lensing estimate after subtracting modeled gas and catalogued stars. It includes possible contributions from unmodeled ordinary matter and projection effects. The absolute mass depends on the outer lensing constraint. The interactive report compares the joint fit with a decomposition of the published CANUCS model.

## Reproduce the analysis

```bash
git clone https://github.com/Tiger-Dong/space_research.git
cd space_research
uv run bullet-h5 run --serve
```

The first run downloads and verifies about 727 MB of inputs. It reuses the included results by default. To recompute the science products from the original inputs, use `uv run bullet-h5 run --force-analyze --force-present --serve`.

## Requirements

- **Python**: `>= 3.12` (tested on `3.14`, pinned in `.python-version`)
- **Package manager**: [`uv`](https://docs.astral.sh/uv/)
- **System tools**: `curl` (used for reliable retryable & HTTP-range chunked downloads)

---

## Installation

Sync the virtual environment and install all runtime and test dependencies defined in `pyproject.toml`:

```bash
uv sync
```

---

## How to Run

### 1. Full Batch Workflow (Stages 1 → 2 → 3)

Run the entire pipeline (download raw data → process & analyze → generate bilingual HTML & summary):

```bash
./run_workflow.sh
# or equivalently:
uv run bullet-h5 run
```

To start a local HTTP server after completion so you can view and switch between the Chinese and English HTML pages online:

```bash
uv run bullet-h5 run --serve
```

After the results summary, open [English](http://127.0.0.1:8000/) or [中文](http://127.0.0.1:8000/index_zh.html). Keep the terminal open while browsing. Press Ctrl+C to stop the server. If port 8000 is busy, append `--port 8001`.

### 2. Running Individual Stages

You can run each stage independently:

```bash
# Stage 1: Download raw datasets into data/ and extra/ with SHA-256 verification
uv run bullet-h5 download

# Stage 2: Run weak-lensing and dark-matter decomposition analysis
uv run bullet-h5 analyze

# Stage 3: Build bilingual HTML pages, zip archive, and print terminal summary
uv run bullet-h5 present
```

### 3. Running Unit Tests

```bash
uv run pytest -v
```

---

## CLI Reference

All commands share a top-level option:

```text
uv run bullet-h5 [--root ROOT] <command> [options]
```

- `--root ROOT`: Project root directory (defaults to the current working directory).

### `download` — Stage 1: Data Acquisition

Downloads all 26 required scientific input files (JWST F150W mosaic & PSF, photometry & member catalogs, CANUCS lensing models, 7 Chandra ACIS event files, 8 SVO NIRCam filter curves, Clowe+2006 PDF, and `bagpipes==1.5.0` wheel for BC03 MILES templates) defined in `src/bullet_h5/manifest.py`.

| Option | Default | Description |
| --- | --- | --- |
| `--force` | `False` | Re-download and overwrite files even if they already exist and pass SHA-256 verification. |
| `--group {all,core,extra}` | `all` | Subset of manifest entries to fetch: `all` (all 26 files), `core` (7 files in `data/`), or `extra` (19 files in `extra/`). |

**Idempotency**: By default (`--force` not set), existing files matching their expected SHA-256 checksum (and expected byte size for chunked downloads) are skipped (`[skip]`). Corrupted or incomplete files are automatically re-downloaded.

### `analyze` — Stage 2: Scientific Processing & Analysis

Executes the weak-lensing Kaiser–Squires pipeline (`results/`) and/or the joint strong+weak lensing dark-matter decomposition pipeline (`dm/`), followed by FITS checksum and mass-closure verification.

| Option | Default | Description |
| --- | --- | --- |
| `--force` | `False` | Re-compute all analysis steps and overwrite existing outputs. |
| `--pipeline {all,ks,dm}` | `all` | Select pipeline: `ks` (galaxy shapes, KS E/B maps, optical overlay, rotation null test), `dm` (CANUCS gas check, joint ensemble fit + 80 Poisson bootstraps, stacked Chandra plasma calibration, 8-band SED stellar mass fit, 10-layer `mass.fits`, publication figures, and verification), or `all`. |

**Idempotency**: Each step checks its expected output files; if all outputs exist and are non-empty, the step is skipped (`[skip]`) unless `--force` is passed.

### `present` — Stage 3: HTML Assembly & Result Summary

Generates `dm/h5data.json`, assembles the bilingual offline HTML reports (`index.html` and `index_zh.html`), packages `bullet_dm.zip`, and prints a 250 kpc aperture mass budget and peak-offset summary to stdout.

Both pages share the same analysis data. The embedded profile chart and its download link follow the page language. Newer analysis results refresh the data bundle. Changes to the template, profile plots or translations refresh both pages.

| Option | Default | Description |
| --- | --- | --- |
| `--force` | `False` | Rebuild `dm/h5data.json`, `index.html`, `index_zh.html`, and `bullet_dm.zip` even if they already exist. |
| `--serve` | `False` | Start a local HTTP server (`127.0.0.1`) serving the project root after assembly. |
| `--port PORT` | `8000` | Port used when `--serve` is enabled. |

### `run` — Batch Orchestrator (Stages 1 → 2 → 3)

Runs `download`, `analyze`, and `present` sequentially.

| Option | Default | Description |
| --- | --- | --- |
| `--force` | `False` | Force re-execution across all three stages. |
| `--force-download` | `False` | Force Stage 1 (`download`) only. |
| `--force-analyze` | `False` | Force Stage 2 (`analyze`) only. |
| `--force-present` | `False` | Force Stage 3 (`present`) only. |
| `--pipeline {all,ks,dm}` | `all` | Analysis pipeline passed to Stage 2. |
| `--serve` | `False` | Serve generated HTML locally after Stage 3. |
| `--port PORT` | `8000` | HTTP server port when `--serve` is enabled. |

---

## Output HTML Files (`index.html` & `index_zh.html`)

Stage 3 produces two self-contained, interactive HTML pages from the shared template `h5.template` and localization dictionary `src/bullet_h5/i18n.py`:

- **`index.html`** opens the English report by default.
- **`index_zh.html`** opens the Simplified Chinese report.

Use the upper-right **中文** or **English** link to switch languages. The home page always opens in English, regardless of browser language or previous visits. The switch works offline as well as on the live site.

### Interactive Sections Inside Each HTML Page

1. **Hero Overview (`#hero`)**: Toggleable multi-layer overlay on the JWST F150W near-infrared mosaic showing our independent residual dark-matter candidate distribution (`A_DM`) and stacked Chandra hot gas (`A_GAS`) with a 200 kpc scale bar.
2. **Observations Viewer (`#obs`)**: Tabbed comparison across the same cropped sky field: F150W NIR mosaic, 2,662 weak-lensing shear sticks, 135 strong-lensing multiple-image positions (27 systems / 49 knots), single Chandra ObsID 3184 exposure (87.5 ks), and the 7-exposure Chandra stack (481.8 ks).
3. **Inversion & KS Interactive Lab (`#method`)**: Live browser explorer switching PSF matrix correction on/off, E-mode vs B-mode maps, and Gaussian smoothing scale ($\sigma \in \{12, 16, 20, 24\}''$), plus step-by-step methodological explanations.
4. **Sensitivity & Mass-Budget Experiment Lab (`#lab`)**: Interactive comparison between **Route A** (independent joint SL+WL fit) and **Route B** (CANUCS public model decomposition). Allows selecting from 13 lensing fit variants (e.g., dropping the outer prior, varying regularization, shear response, photo-$z$ choice), hot-gas subtraction modes, stellar mass multipliers, and aperture radii ($100\text{–}250\text{ kpc}$), with per-pixel pointer readout and live aperture mass tables/bars.
5. **Findings & Data Archive (`#end`, `#data`)**: Summary statistics, embedded cumulative mass profile chart (`dm/profiles.png` in Chinese, `dm/profiles_en.png` in English), direct download links to derived FITS/CSV/PNG/NPZ outputs and `bullet_dm.zip`, and a full SHA-256 provenance catalog of all 26 input datasets.

---

## Project Structure

```text
space_research/
├── pyproject.toml          # uv / hatchling project & dependency configuration
├── run_workflow.sh         # Convenience wrapper for `uv run bullet-h5 run`
├── h5.template             # Shared single-source HTML/CSS/JS visualization template
├── DM_REPORT.md            # Detailed scientific report (Chinese)
├── src/bullet_h5/
│   ├── cli.py              # Batch workflow CLI (`download`, `analyze`, `present`, `run`)
│   ├── manifest.py         # Single source of truth for URLs & SHA-256 checksums
│   ├── downloader.py       # Idempotent curl + range-chunked downloader
│   ├── utils.py            # Shared WCS, cosmology, FITS projection, smoothing & skip helpers
│   ├── shapes.py           # F150W Gaussian-weighted moment & PSF shape measurement
│   ├── ks.py               # Kaiser-Squires inversion, overlays & rotation null test
│   ├── boundary.py         # Outer 3cS NFW convergence prior
│   ├── joint.py            # Joint SL+WL Gaussian-basis solver
│   ├── ensemble.py         # 13 sensitivity scenarios, 5-fold CV & 80 Poisson bootstraps
│   ├── gas.py              # CANUCS gas check & 7-obs Chandra plasma calibration
│   ├── stellar.py          # 8-band JWST SED fitting for cluster member galaxies
│   ├── massmaps.py         # 10-layer mass.fits cube, aperture CSVs & closure verification
│   ├── figure.py           # Publication PNG figures
│   ├── i18n.py             # Chinese & English UI/narrative translations
│   └── present.py          # H5 JSON builder, bilingual HTML assembler, archive & summary
└── tests/                  # Unit tests (`uv run pytest`)
```
