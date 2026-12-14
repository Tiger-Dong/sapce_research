# Bullet Cluster Visualization

An independent astronomy study using Python to compare X-ray-emitting gas with the published gravitational-lensing mass distribution in the Bullet Cluster (1E 0657-56). The visualization highlights the spatial separation between the hot gas and the regions of greatest projected mass.

## My contribution

I reviewed the scientific literature, studied the role of weak gravitational lensing and Kaiser–Squires inversion, and used NumPy and Pillow to produce annotated visualizations. The script uses published image products. Its blue intensity is derived from the color overlay for display and has no calibrated mass units.

## Reproduce the figures

1. Use Python 3.10 or later and install the dependencies with `python -m pip install -r requirements.txt`.
2. Make a `data/` folder in the repository root. Save these original JPEGs there under their given names.

   | Input | Chandra source |
   | --- | --- |
   | `1e0657_xray.jpg` | [Chandra X-ray](https://chandra.harvard.edu/photo/2006/1e0657/1e0657_xray.jpg) |
   | `1e0657_opt_lens.jpg` | [Optical and lensing mass](https://chandra.harvard.edu/photo/2006/1e0657/1e0657_opt_lens.jpg) |
   | `1e0657_xray_lens.jpg` | [X-ray and lensing mass](https://chandra.harvard.edu/photo/2006/1e0657/1e0657_xray_lens.jpg) |

3. Run `python scripts/redraw_bullet_cluster_from_official_products.py` from the repository root. For bilingual labels, the script needs a font with Simplified Chinese glyphs. It defaults to STHeiti on macOS. Set the environment variable `BULLET_CLUSTER_FONT` to a suitable font file on other systems.

The script creates three PNGs in `figures/` showing the X-ray gas, the lensing-derived mass distribution, and the two overlaid.

## Sources and credits

- [Chandra X-ray Center release and image credits](https://chandra.harvard.edu/photo/2006/1e0657/)
- [Clowe et al., 2006, A Direct Empirical Proof of the Existence of Dark Matter](https://arxiv.org/abs/astro-ph/0608407)
- [Cha et al., 2025, A High-Caliber View of the Bullet Cluster Through JWST Strong and Weak Lensing Analyses](https://arxiv.org/abs/2503.21870)

The source imagery is credited to NASA, the Chandra X-ray Center, STScI, ESO WFI, and the teams led by M. Markevitch and D. Clowe, as listed for each layer on the Chandra release page.
