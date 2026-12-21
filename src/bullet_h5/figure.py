"""Publication figures for the dark-matter decomposition and cumulative aperture profiles."""

from __future__ import annotations

import numpy as np
from astropy.io import fits

from .i18n import HTML_STRINGS
from .utils import ProjectPaths, setup_cjk_font


def run_figure(paths: ProjectPaths) -> None:
    setup_cjk_font()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle

    p = paths.dm
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": "#182d46",
            "xtick.color": "#344e62",
            "ytick.color": "#344e62",
            "axes.edgecolor": "#d7e1e7",
            "axes.titlecolor": "#182d46",
        }
    )

    fig, axs = plt.subplots(3, 2, figsize=(13, 12.4), facecolor="#f4f7fa")
    fig.subplots_adjust(top=0.892, bottom=0.082, left=0.038, right=0.954, hspace=0.30, wspace=0.14)
    fig.text(0.04, 0.953, "子弹星系团   /   两种透镜重建的暗物质候选分布", fontsize=22)
    fig.text(0.041, 0.919, "投影面密度单位为每平方千秒差距一亿太阳质量      ·      共同高斯平滑 σ = 16″（71 kpc）      ·      北上东左", fontsize=12)

    with fits.open(p / "mass.fits") as data:
        blue = ["#07182b", "#11416c", "#107a9c", "#5ccec8", "#fffcbb"]
        red = ["#160f2c", "#762750", "#e95b46", "#ffecc8"]
        gold = ["#171633", "#765076", "#edaa49", "#fff8c3"]
        diff = ["#194f96", "#67acd4", "#f9faf8", "#ef9674", "#992626"]
        spec = [
            ("A_DM", "A    自主联合反演  ·  扣除气体和恒星", blue, 0, 16),
            ("B_DM", "B    CANUCS 总质量  ·  扣除气体和恒星", blue, 0, 16),
            ("DELTA", "A - B    面密度差值", diff, -6, 6),
            ("A_BOOT_SD", "A    源样本重采样标准差", gold, 0, 0.85),
            ("A_GAS", "A    Chandra 热气体估计", red, 0, 2.2),
            ("STARS", "共用    成员星系恒星质量", gold, 0, 0.4),
        ]
        for ax, (key, title, colors, lo, hi) in zip(axs.flat, spec):
            ax.set_title(title, loc="left", fontsize=14, pad=8)
            ax.set_facecolor("#e0e7ed")
            im = ax.imshow(
                data[key].data / 1e8,
                origin="lower",
                extent=(-200.5, 200.5, -160.5, 160.5),
                cmap=LinearSegmentedColormap.from_list(key, colors),
                vmin=lo,
                vmax=hi,
                interpolation="nearest",
            )
            ax.set(xlim=(-146, 158), ylim=(-66, 98), xticks=[], yticks=[])
            fig.colorbar(im, ax=ax, shrink=0.94, pad=0.018, aspect=24)
            if key in ("A_DM", "B_DM"):
                for cen in [(-85.92, -8.94), (100.15, 40.72)]:
                    ax.add_patch(Circle(cen, 250 / 4.413, edgecolor="white", ls="--", lw=1, fill=False))
                ax.text(-134, 75, "主团", color="white", fontsize=11)
                ax.text(85, -40, "子团", color="white", fontsize=11)
            if key in ("STARS", "A_GAS"):
                ax.contour(np.arange(-200, 201), np.arange(-160, 161), data["A_DM"].data / 1e8, levels=[7, 10, 13], colors="white", linewidths=0.9)

    fig.text(0.041, 0.044, "虚线圈为以最亮团星系为中心的 250 kpc 孔径。下排白线为 A 的剩余面密度等高线。灰色区域未参与图上比较。", fontsize=11)
    fig.text(0.041, 0.018, "A 使用外部广域质量约束，B 使用已发布的参数模型。重采样仅反映源样本波动，未覆盖质量基线、恒星模板和气体几何误差。", fontsize=10, color="#506477")
    fig.savefig(p / "comparison.png", dpi=170)
    plt.close(fig)

    run_profiles(paths)


def run_profiles(paths: ProjectPaths) -> None:
    setup_cjk_font()
    tab = np.genfromtxt(paths.dm / "apertures.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    for lang in ("zh", "en"):
        _plot_profile(paths, tab, HTML_STRINGS[lang])


def _plot_profile(paths: ProjectPaths, tab: np.ndarray, labels: dict[str, str]) -> None:
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(11, 5), facecolor="#f4f7fa")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.21, wspace=0.13)
    fig.text(0.065, 0.886, labels["profile_title"], fontsize=18)
    fig.text(0.066, 0.813, labels["profile_axes"], fontsize=10)
    for ax, side in zip(axs, ["main", "sub"]):
        sub = tab[tab["side"] == side]
        R = sub["R_kpc"]
        ax.set(ylim=(0, 255), xticks=R, yticks=np.arange(0, 251, 50))
        ax.grid(axis="y", color="#edf0f4")
        ax.fill_between(R, sub["boot16"] / 1e12, sub["boot84"] / 1e12, color="#bfdce8")
        for key, col, lab in [("A_DM", "#12688c", labels["profile_a"]), ("B_DM", "#b45733", labels["profile_b"])]:
            ax.plot(R, sub[key] / 1e12, "o-", color=col, label=lab, lw=2)
        ax.text(0.05, 0.88, labels["profile_" + side], transform=ax.transAxes, fontsize=13)
    axs[1].legend(loc="lower right", frameon=False)
    fig.text(0.068, 0.07, labels["profile_note"], fontsize=10)
    fig.savefig(paths.dm / labels["profile_file"], dpi=170)
    plt.close(fig)
