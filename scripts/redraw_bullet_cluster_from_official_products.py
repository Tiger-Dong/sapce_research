import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = Path(os.environ.get("BULLET_CLUSTER_INPUT", ROOT / "data"))
OUTPUT = ROOT / "figures"
FONT = os.environ.get("BULLET_CLUSTER_FONT", "/System/Library/Fonts/STHeiti Medium.ttc")
INPUT_NAMES = ("1e0657_xray.jpg", "1e0657_opt_lens.jpg", "1e0657_xray_lens.jpg")


def font(size):
    return ImageFont.truetype(FONT, size)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def text(draw, xy, value, size=28, fill=(255, 255, 255), anchor=None):
    draw.text(xy, value, font=font(size), fill=fill, anchor=anchor)


def fit_into(img, box):
    left, top, right, bottom = box
    max_w, max_h = right - left, bottom - top
    scale = min(max_w / img.width, max_h / img.height)
    new_size = (int(img.width * scale), int(img.height * scale))
    resized = img.resize(new_size, Image.Resampling.LANCZOS)
    x = left + (max_w - new_size[0]) // 2
    y = top + (max_h - new_size[1]) // 2
    return resized, (x, y)


def make_canvas(title, subtitle, dark=True):
    bg = (6, 9, 12) if dark else (245, 248, 252)
    fg = (255, 255, 255) if dark else (13, 31, 51)
    sub = (186, 207, 224) if dark else (73, 100, 127)
    canvas = Image.new("RGB", (1500, 980), bg)
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, 1500, 18], fill=(30, 91, 136))
    d.rectangle([70, 93, 176, 99], fill=(215, 90, 74))
    text(d, (70, 45), title, 42, fg)
    text(d, (70, 108), subtitle, 24, sub)
    return canvas, d


def add_source_footer(draw, dark=True):
    color = (160, 178, 194) if dark else (73, 100, 127)
    note = "Source: Chandra X-ray Center and collaborators. Image credits and original products are listed in the README."
    text(draw, (70, 930), note, 19, color)


def save_figure(img, name):
    img.save(OUTPUT / name)


def draw_panel_border(draw, box, dark=True):
    fill = (13, 19, 27) if dark else (232, 241, 247)
    outline = (61, 82, 104) if dark else (190, 208, 224)
    draw.rectangle(box, fill=fill, outline=outline, width=2)


def bright_matter():
    xray = load_rgb(f"{PRODUCTS}/1e0657_xray.jpg")
    canvas, d = make_canvas(
        "亮物质分布：Chandra X 射线热气体",
        "Luminous matter tracer: Chandra X-ray hot intracluster gas",
        dark=True,
    )
    panel = (70, 150, 1430, 865)
    draw_panel_border(d, panel, dark=True)
    img, pos = fit_into(xray, (95, 175, 1405, 830))
    canvas.paste(img, pos)

    # Labels match the official Chandra morphology: main gas core plus bullet-shaped subcluster gas.
    sx = img.width / xray.width
    sy = img.height / xray.height
    x0, y0 = pos
    head = (x0 + int(397 * sx), y0 + int(184 * sy))
    main = (x0 + int(281 * sx), y0 + int(210 * sy))
    d.line([(head[0] + 155, head[1] - 90), head], fill=(255, 221, 174), width=3)
    text(d, (head[0] + 165, head[1] - 118), "子弹头状 X 射线前缘", 24, (255, 221, 174))
    text(d, (head[0] + 165, head[1] - 86), "bullet-shaped X-ray front", 18, (255, 221, 174))
    d.line([(main[0] - 170, main[1] + 55), main], fill=(255, 210, 210), width=3)
    text(d, (main[0] - 375, main[1] + 68), "主团热气体峰", 24, (255, 210, 210))
    text(d, (main[0] - 375, main[1] + 100), "main-cluster gas peak", 18, (255, 210, 210))

    add_source_footer(d, dark=True)
    save_figure(canvas, "01_bright_matter_distribution_official.png")


def dark_matter():
    opt_lens = load_rgb(f"{PRODUCTS}/1e0657_opt_lens.jpg")
    arr = np.asarray(opt_lens).astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    # Extract the blue lensing overlay from the official optical+lensing image.
    blue_excess = np.clip(b - 0.55 * r - 0.40 * g, 0, None)
    blue_excess = blue_excess / max(float(blue_excess.max()), 1.0)
    mass = Image.fromarray(np.uint8(blue_excess * 255), "L").filter(ImageFilter.GaussianBlur(radius=7))
    mass_arr = np.asarray(mass).astype(np.float32) / 255.0

    gray = np.asarray(opt_lens.convert("L")).astype(np.float32)
    gray = np.clip((gray - np.percentile(gray, 20)) / (np.percentile(gray, 99) - np.percentile(gray, 20)), 0, 1)
    base = np.dstack([gray * 40, gray * 45, gray * 50]).astype(np.uint8)
    blue = np.zeros_like(base)
    blue[..., 0] = np.uint8(30 * mass_arr)
    blue[..., 1] = np.uint8(115 * mass_arr)
    blue[..., 2] = np.uint8(255 * mass_arr)
    combined = np.clip(base + blue, 0, 255).astype(np.uint8)

    view = Image.fromarray(combined, "RGB")
    canvas, d = make_canvas(
        "暗物质主导分布：透镜反演总质量",
        "Dark-matter-dominated tracer: lensing-derived projected total mass",
        dark=True,
    )
    panel = (70, 150, 1430, 865)
    draw_panel_border(d, panel, dark=True)
    img, pos = fit_into(view, (95, 175, 1405, 830))
    canvas.paste(img, pos)

    text(d, (110, 795), "蓝色来自官方光学+透镜质量图；表示弱透镜反演总质量，而非暗物质直接照片。", 23, (212, 235, 255))
    text(d, (110, 827), "Blue signal is extracted from the official optical+lensing product; it traces total lensing mass.", 17, (180, 210, 235))
    add_source_footer(d, dark=True)
    save_figure(canvas, "02_dark_matter_distribution_official.png")


def overlay_comparison():
    overlay = load_rgb(f"{PRODUCTS}/1e0657_xray_lens.jpg")
    canvas, d = make_canvas(
        "亮暗物质分布对比：X 射线气体与透镜质量错位",
        "Comparison: X-ray gas is spatially offset from lensing mass",
        dark=True,
    )
    panel = (70, 150, 1430, 865)
    draw_panel_border(d, panel, dark=True)
    img, pos = fit_into(overlay, (95, 175, 1405, 830))
    canvas.paste(img, pos)

    text(d, (105, 770), "红色：Chandra X 射线热气体；蓝色：透镜反演总质量。两者峰位分离是核心证据。", 24, (255, 255, 255))
    text(d, (105, 804), "Red: X-ray gas; blue: lensing-derived total mass. The spatial offset is the key evidence.", 18, (200, 220, 238))

    add_source_footer(d, dark=True)
    save_figure(canvas, "03_bright_dark_overlay_comparison_official.png")


def main():
    missing = [name for name in INPUT_NAMES if not (PRODUCTS / name).is_file()]
    if missing:
        raise SystemExit(f"Missing images in {PRODUCTS}: {', '.join(missing)}. See the README for source links.")
    try:
        font(19)
    except OSError as exc:
        raise SystemExit("Set BULLET_CLUSTER_FONT to a font file that supports Simplified Chinese.") from exc
    OUTPUT.mkdir(exist_ok=True)
    bright_matter()
    dark_matter()
    overlay_comparison()
    print(f"Saved three figures in {OUTPUT}")


if __name__ == "__main__":
    main()
