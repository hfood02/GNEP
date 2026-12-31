"""Plot the single-A100 benchmark with Python and Matplotlib."""

from collections import defaultdict
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np

from scores import codes, read

root = Path(__file__).resolve().parent
zh = "--zh" in sys.argv
suffix = "-zh" if zh else ""
names = ["GST", "SbTe", "Li_ICOF-10n-M", "carbon", "water", "silica"]
short_runs = tuple(c for c in codes if c != "G4L")
metrics = "EFV"
ink, grey, grid = "#1F2832", "#53616D", "#DEE4E7"
teal, slate = "#007D78", "#788BA4"


def tr(en, cn):
    return cn if zh else en


def configure():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    latin = "Arial" if "Arial" in fonts else "DejaVu Sans"
    family = [latin]
    if zh:
        options = ["Noto Sans SC", "Microsoft YaHei", "Heiti SC", "Heiti TC", "WenQuanYi Zen Hei", "SimHei"]
        cn = next((name for name in options if name in fonts), None)
        if not cn:
            raise RuntimeError(
                "Chinese figures need a Simplified Chinese TrueType font, e.g. Noto Sans SC."
            )
        family.append(cn)
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 7,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": ink,
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "legend.handletextpad": 0.5,
            "legend.borderaxespad": 0,
            "legend.columnspacing": 1.4,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "gnep",
            "path.simplify": False,
            "figure.facecolor": "white",
        }
    )


def material(k):
    return {
        "carbon": tr("Carbon", "碳"),
        "water": tr("Water", "液态水"),
        "silica": tr("Silica", "二氧化硅"),
    }.get(k, k)


def metric(q):
    label = dict(E=tr("Energy", "能量"), F=tr("Force", "力"), V=tr("Virial", "维里"))[q]
    return label + (" (meV/Å)" if q == "F" else tr(" (meV/atom)", " (meV/原子)"))


def batch(code):
    return code[1:]


def positive(values):
    a = np.asarray(values, dtype=float)
    assert a.size and np.isfinite(a).all() and (a > 0).all()
    return a


def ticks(values):
    return [f"{v/1000:g}k" if v >= 1000 else f"{v:g}" for v in values]


def xlog(ax, lim, at):
    positive(lim)
    ax.set_xscale("log")
    ax.set_xticks(at, ticks(at))
    ax.set_xlim(*lim)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="x", color=grid, linewidth=0.45)


def make(nrows, ncols, height, title, meta, **spacing):
    fig, axes = plt.subplots(
        nrows,
        ncols,
        squeeze=False,
        figsize=(183 / 25.4, height / 25.4),
        dpi=400,
    )
    fig.subplots_adjust(**spacing)
    top = 1 - 13 / (height / 25.4 * 72)
    fig.text(0.022, top, title, weight="bold", fontsize=10.2, va="center")
    fig.text(0.976, top, meta, ha="right", va="center", fontsize=6.7, color=grey)
    return fig, axes


def panel(ax, index, title):
    anchor = ax.transAxes + ScaledTranslation(0, 5 / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, chr(97 + index), transform=anchor, fontsize=8.5, weight="bold", va="baseline")
    ax.text(0.5, 1, title, transform=anchor, ha="center", va="baseline", fontsize=7.7, weight="bold")


def legend(fig, items, y):
    fig.legend(handles=items, loc="center", bbox_to_anchor=(0.5, y), ncol=len(items), borderpad=0)


def strip(ax, labels, first):
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels if first else [])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)


def info(fig, y, left, right=""):
    fig.text(0.027, y, left, va="center", fontsize=6.9, color=grey)
    if right:
        fig.text(0.973, y, right, va="center", ha="right", fontsize=6.9, color=grey)


def citation(k):
    return {
        "Li_ICOF-10n-M": "Li et al. (2025)",
        "carbon": "Deringer & Csányi (2017)",
        "water": "Zhang et al. (2021)",
        "silica": "Erhard et al. (2022)",
    }.get(k, "")


def source_line(fig):
    text = (
        tr("Data", "数据来源")
        + "    "
        + "     ·     ".join(material(k) + "  " + citation(k) for k in names if citation(k))
    )
    fig.text(0.026, 0.032, text, color=grey, fontsize=6.4, va="center")


def paired_note():
    return tr(
        "GST, SbTe and water show medians of two runs. The others have one run each. Seeds are paired across methods.",
        "GST、SbTe 和液态水各测两次，取中位数。其余各测一次。两种方法使用相同的随机种子。",
    )


def deadline():
    fig, axes = make(
        1,
        3,
        121,
        tr("Train RMSE at equal training time", "相同时间预算下的训练集 RMSE"),
        tr("One A100   ·   9 paired runs", "单张 A100   ·   9 组配对实验"),
        left=0.206,
        right=0.979,
        top=0.782,
        bottom=0.190,
        wspace=0.135,
    )
    legend(
        fig,
        [
            Patch(color=teal, label=tr("GNEP   Batch 4, 2,000 epochs", "GNEP   batch 4，2,000 个 epoch")),
            Patch(color=slate, label=tr("NEP   Full batch, population 50", "NEP   全批量，种群大小 50")),
        ],
        0.882,
    )
    pairs = [r for r in read("matched") if r["code"] == "G4L" and r["report"] == "by"]
    assert len(pairs) == 9 and all(0 < float(r["N_sec"]) <= float(r["G_wall"]) for r in pairs)
    runs = [[r for r in pairs if r["data"] == k] for k in names]
    for i, group in enumerate(runs):
        minute = np.median(positive([r["G_wall"] for r in group])) / 60
        y = 0.782 - (i + 0.5) * (0.782 - 0.190) / 6
        fig.text(0.026, y + 0.022, material(names[i]), fontsize=7.55, weight="bold", va="center")
        budget = tr(f"{minute:.2f} min", f"{minute:.2f} 分钟")
        (step,) = {int(r["N_step"]) for r in group}
        label = tr(f"NEP {step:,} gen.", f"NEP {step:,} 代")
        fig.text(0.026, y - 0.015, budget + "  ·  " + label, fontsize=6.45, color=grey, va="center")
    for j, (ax, q, tick) in enumerate(zip(axes[0], metrics, [50, 500, 100])):
        panel(ax, j, metric(q))
        strip(ax, names, False)
        ax.set_xticks([0, tick, tick * 2])
        ax.set_xlim(0, [141, 1270, 330][j])
        ax.spines["left"].set_visible(True)
        for i, group in enumerate(runs):
            for delta, side, tone in [(-0.181, "G", teal), (0.181, "N", slate)]:
                x = np.median(positive([r[side + "_" + q] for r in group]))
                ax.barh(i + delta, x, height=0.272, color=tone)
                ax.annotate(
                    f"{x:.1f}" if q == "F" else f"{x:.2f}",
                    (x, i + delta),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.1,
                    color=ink,
                )
    info(
        fig,
        0.105,
        tr(
            "The time limit is the GNEP runtime. NEP uses the last report before that limit.",
            "以 GNEP 训练结束为限，取 NEP 在此之前的最后一次记录。",
        ),
    )
    info(fig, 0.068, paired_note())
    source_line(fig)
    return fig


def thresholds():
    fig, axes = make(
        1,
        1,
        115,
        tr("Time to match NEP at 10,000 generations", "达到 NEP 第 10,000 代训练误差所需的时间"),
        tr("One A100   ·   Training logs", "单张 A100   ·   训练日志"),
        left=0.026,
        right=0.974,
        top=0.818,
        bottom=0.173,
    )
    info(
        fig,
        0.879,
        tr(
            "First report with energy, force and virial train RMSEs all at or below the corresponding NEP values.",
            "取训练日志中能量、力和维里 RMSE 首次同时不高于 NEP 对应值的时刻。",
        ),
    )
    ax = axes[0, 0]
    ax.set_axis_off()
    rows = [
        r
        for r in read("first_report")
        if r["code"] == "G4L" and r["metric"] == "EFV" and r["generation"] == "10000"
    ]
    assert len(rows) == 9 and sum(bool(r["ratio"]) for r in rows) == 8
    seeds = sorted({r["seed"] for r in rows})
    positions = [0, 0.148, 0.305, 0.439, 0.556, 0.595]
    titles = [
        tr("Dataset", "数据集"),
        tr("Run", "实验"),
        "GNEP epoch",
        tr("GNEP (min)", "GNEP (分钟)"),
        tr("NEP (min)", "NEP (分钟)"),
        tr("Time ratio   NEP / GNEP", "耗时比   NEP / GNEP"),
    ]
    for i, (x, name) in enumerate(zip(positions, titles)):
        ax.text(
            x,
            -0.93,
            name,
            ha=["left", "center", "right", "right", "right", "left"][i],
            weight="bold",
            size=7.4,
        )
    ax.axhline(-0.59, color=grey, lw=0.65)
    y = 0
    for k in names:
        sample = sorted([r for r in rows if r["data"] == k], key=lambda r: r["seed"])
        ax.text(0, y + (len(sample) - 1) / 2, material(k), va="center", weight="bold", fontsize=7.5)
        for r in sample:
            ratio = float(r["ratio"]) if r["ratio"] else None
            ax.text(
                positions[1],
                y,
                tr(str(1 + seeds.index(r["seed"])), f"第 {1+seeds.index(r['seed'])} 次"),
                ha="center",
                va="center",
                color=grey,
                fontsize=7.4,
            )
            assert r["N_step"] == "10000"
            epoch = f"{int(r['G_epoch']):,}" if r["G_epoch"] else "—"
            ax.text(positions[2], y, epoch, ha="right", va="center", fontsize=7.7)
            for x, field in zip(positions[3:5], ("G_sec", "N_sec")):
                value = f"{float(r[field])/60:.2f}" if r[field] else "—"
                ax.text(x, y, value, ha="right", va="center", fontsize=7.7)
            x = positions[5]
            if ratio:
                assert 0 < ratio < 50 and np.isclose(ratio, float(r["N_sec"]) / float(r["G_sec"]))
                width = (1 - x - 0.058) * ratio / 50
                ax.barh(y, width, left=x, height=0.51, color=teal)
                ax.text(x + width + 0.012, y, f"{ratio:.1f}×", va="center", weight="bold", fontsize=7.6)
            else:
                ax.text(
                    x,
                    y,
                    tr("Not reached in 2,000 epochs", "2,000 个 epoch 内未达到"),
                    color=grey,
                    va="center",
                    fontsize=7.2,
                )
            y += 1
        ax.axhline(y - 0.45, color=grid if k != names[-1] else grey, lw=0.55)
        y += 0.1
    ax.set(xlim=(0, 1), ylim=(y - 0.49, -1.5))
    info(
        fig,
        0.089,
        tr("GNEP   Batch 4, up to 2,000 epochs", "GNEP   batch 4，最多 2,000 个 epoch"),
        tr(
            "NEP   Full batch, population 50, reports every 100 generations",
            "NEP   全批量，种群大小 50，每 100 代记录一次",
        ),
    )
    source_line(fig)
    return fig


def endpoints():
    fig, axes = make(
        1,
        1,
        137,
        tr("Train RMSE by training length", "不同训练长度下的耗时与训练集 RMSE"),
        tr("One A100", "单张 A100"),
        left=0.027,
        right=0.973,
        top=0.846,
        bottom=0.120,
    )
    info(
        fig,
        0.901,
        tr("GNEP   Batch 4, 2,000 epochs", "GNEP   batch 4，2,000 个 epoch"),
        tr("NEP   Full batch, population 50", "NEP   全批量，种群大小 50"),
    )
    a = axes[0, 0]
    a.set_axis_off()
    rows = [r for r in read("checkpoints") if r["code"] == "G4L" and r["N_sec"]]
    specs = [
        ("G", "10000", tr("GNEP   2,000 epochs", "GNEP   2,000 个 epoch")),
        ("N", "10000", tr("NEP   10,000 gen.", "NEP   10,000 代")),
        ("N", "100000", tr("NEP   100,000 gen.", "NEP   100,000 代")),
    ]
    fields = [
        tr("Dataset", "数据集"),
        tr("Method", "训练方法"),
        tr("Time (min)", "耗时 (分钟)"),
        *[metric(q) for q in metrics],
    ]
    anchors = [0, 0.169, 0.457, 0.633, 0.797, 1]
    for j, (x, t) in enumerate(zip(anchors, fields)):
        a.text(x, -0.43, t, fontsize=7.25, weight="bold", ha="left" if j < 2 else "right")
    a.axhline(-0.09, color=grey, lw=0.65)
    y = 0.53
    for k in names:
        group = []
        for side, step, label in specs:
            sample = [r for r in rows if r["data"] == k and r["generation"] == step]
            if not sample:
                assert k == "water" and step == "100000"
                continue
            fields = ["G_wall" if side == "G" else "N_sec", *[side + "_" + q for q in metrics]]
            group.append((label, np.median(positive([[r[f] for f in fields] for r in sample]), axis=0)))
        values = np.stack([g[1] for g in group])
        a.text(0, y + 0.18, material(k), weight="bold", fontsize=7.4)
        for i, (label, v) in enumerate(group):
            a.text(
                anchors[1],
                y + 0.18,
                label,
                color=teal if i == 0 else ink,
                weight="bold" if i == 0 else "normal",
                fontsize=7.1,
            )
            for j, x in enumerate(anchors[2:]):
                best = v[j] == values[:, j].min()
                value = v[j] if j else v[j] / 60
                a.text(
                    x,
                    y + 0.18,
                    f"{value:,.2f}",
                    ha="right",
                    weight="bold" if best else "normal",
                    fontsize=7.25,
                )
            y += 1
        a.axhline(y - 0.40, color=grid if k != names[-1] else grey, lw=0.55)
        y += 0.24
    a.set(xlim=(0, 1), ylim=(y - 0.55, -1.12))
    info(fig, 0.073, paired_note(), tr("Bold = minimum", "每组最小值加粗"))
    source_line(fig)
    return fig


def batches():
    fig, axes = make(
        1,
        2,
        101,
        tr("GNEP batch size at 200 epochs", "GNEP 训练 200 个 epoch 时的批量对比"),
        tr("One A100   ·   Six datasets", "单张 A100   ·   六个数据集"),
        left=0.107,
        right=0.964,
        top=0.718,
        bottom=0.277,
        wspace=0.267,
    )
    info(
        fig,
        0.851,
        tr(
            "Reference   Full-batch NEP, population 50, 10,000 generations",
            "对照为全批量 NEP，种群大小 50，训练 10,000 代。",
        ),
    )
    rows = [r for r in read("checkpoints") if r["generation"] == "10000" and r["code"] != "G4L"]
    ax, bx = axes[0]
    panel(ax, 0, tr("Total training time (min)", "六个数据集的总耗时 (分钟)"))
    panel(bx, 1, tr("Runs matching all three train RMSEs", "三项训练集 RMSE 均达标的次数"))
    for a, lim, at in [(ax, 18.3, [0, 4, 8, 12, 16]), (bx, 12.2, [0, 3, 6, 9, 12])]:
        strip(a, ["Batch " + batch(m) for m in short_runs], True)
        a.set_xticks(at)
        a.set_xlim(0, lim)
        a.spines["left"].set_visible(True)
    for i, code in enumerate(short_runs):
        cases = [r for r in rows if r["code"] == code]
        assert len(cases) == 12
        times = []
        for s in sorted({r["seed"] for r in cases}):
            group = [r for r in cases if r["seed"] == s]
            assert {r["data"] for r in group} == set(names)
            times.append(sum(float(r["G_wall"]) for r in group) / 60)
        assert len(times) == 2
        total = np.mean(positive(times))
        count = sum(int(r["meets_EFV"]) for r in cases)
        for a, x, t in [(ax, total, f"{total:.2f}"), (bx, count, f"{count} / 12")]:
            a.barh(i, x, height=0.49, color=teal)
            a.annotate(
                t,
                (x, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.45,
                weight="bold",
            )
    info(
        fig,
        0.139,
        tr(
            "Time sums the six runs for each seed, averaged over two seeds.",
            "每个随机种子下分别加总六个数据集的训练耗时，再取两次的平均值。",
        ),
    )
    info(
        fig,
        0.091,
        tr(
            "Each dataset has two paired runs. Matching requires final energy, force and virial RMSEs at or below NEP.",
            "每个数据集做两次配对实验。末轮能量、力和维里 RMSE 均不高于 NEP 记为达标。",
        ),
    )
    source_line(fig)
    return fig


def scale(ax, values, axis):
    x = positive(values)
    low, high = np.log10([x.min(), x.max()])
    gap = max((high - low) * 0.07, 0.032)
    lo, hi = 10 ** (low - gap), 10 ** (high + gap)
    for units in [(1, 2, 3, 5, 7), (1, 2, 5), (1, 3), (1,)]:
        vals = [d * 10.0**n for n in range(-2, 7) for d in units if lo <= d * 10.0**n <= hi]
        if len(vals) <= 5:
            break
    if len(vals) < 3:
        v = mpl.ticker.MaxNLocator(4, steps=[1, 2, 3, 4, 5, 10]).tick_values(lo, hi)
        vals = [t for t in v if lo <= t <= hi]
    if axis == "x":
        xlog(ax, (lo, hi), vals)
    else:
        ax.set_yscale("log")
        ax.set_yticks(vals, ticks(vals))
        ax.set_ylim(lo, hi)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=grid, lw=0.4)


def convergence(k, series, final, data):
    n, nv = int(data["train"]), int(data["train_virial"])
    count = series["N"][1].shape[0]
    gens = 10000 if k == "water" else 100000
    title = material(k) + tr("    Train RMSE", "    训练集 RMSE")
    meta = tr(f"One A100   ·   {n:,} structures", f"单张 A100   ·   {n:,} 个构型")
    if nv < n:
        meta += tr(f"   ·   {nv} with virials", f"   ·   {nv} 个含维里标签")
    fig, axes = make(1, 3, 126, title, meta, left=0.076, right=0.976, top=0.811, bottom=0.478, wspace=0.286)
    labels = [
        tr("GNEP   Batch 4, 2,000 epochs", "GNEP   batch 4，2,000 个 epoch"),
        tr(
            f"NEP   Full batch, population 50, {gens:,} generations",
            f"NEP   全批量，种群大小 50，{gens:,} 代",
        ),
    ]
    lines = [("G4L", teal, "-"), ("N", ink, "--")]
    legend(
        fig,
        [Line2D([], [], color=c, ls=ls, lw=1.28, label=lab) for (_, c, ls), lab in zip(lines, labels)],
        0.9,
    )
    for j, q in enumerate(metrics):
        a = axes[0, j]
        panel(a, j, metric(q))
        for m, tone, ls in lines:
            xx, yy = series[m]
            y = yy[:, :, j]
            assert xx.size == (2000 if m == "G4L" else gens // 100)
            assert len(y) == count and np.all(np.diff(xx) > 0)
            if count > 1:
                a.fill_between(xx, y.min(axis=0), y.max(axis=0), color=tone, alpha=0.17, lw=0)
            a.plot(xx, np.median(y, axis=0), color=tone, lw=1.13, linestyle=ls)
        scale(a, np.concatenate([v[0] for v in series.values()]), "x")
        scale(a, np.concatenate([v[1][:, :, j].ravel() for v in series.values()]), "y")
        a.set_xlabel(tr("Wall time (s)", "训练耗时 (秒)"), labelpad=2)
    if count == 2:
        info(
            fig,
            0.369,
            tr(
                "Curves show the median of two paired runs. Shading spans both runs.",
                "曲线为两次配对实验的训练日志中位数，阴影表示两次结果的范围。",
            ),
        )
    else:
        info(
            fig,
            0.369,
            tr("Curves show the training logs of one paired run.", "曲线来自一次配对实验的训练日志。"),
        )
    fig.text(
        0.026,
        0.302,
        tr("GNEP at 200 epochs", "GNEP 训练 200 个 epoch 后的结果"),
        weight="bold",
        fontsize=8.25,
    )
    fig.text(
        0.974,
        0.302,
        tr("Three seeds   ·   Median (range)", "三个随机种子   ·   中位数（范围）"),
        ha="right",
        fontsize=6.9,
        color=grey,
    )
    xpos = [0.026, 0.239, 0.475, 0.713, 0.974]
    headers = [tr("Batch size", "批量大小"), tr("Time (s)", "耗时 (秒)"), *[metric(q) for q in metrics]]
    for j, (x, t) in enumerate(zip(xpos, headers)):
        fig.text(x, 0.251, t, ha="right" if j else "left", weight="bold", fontsize=7.1)
    for y in [0.236, 0.061]:
        fig.add_artist(Line2D([0.026, 0.974], [y, y], lw=0.55, color=grey, transform=fig.transFigure))
    for i, m in enumerate(short_runs):
        y = 0.204 - 0.0325 * i
        rows = [r for r in final if r["data"] == k and r["code"] == m]
        assert len(rows) == 3 and all(r["step"] == 200 for r in rows)
        fig.text(0.033, y, batch(m), fontsize=7.0, weight="bold")
        for j, f in enumerate(("wall", "E", "F", "V"), 1):
            vals = positive([r[f] for r in rows])
            digits = 1 if f == "wall" else 2
            mid, lo, hi = [f"{v:.{digits}f}" for v in [np.median(vals), vals.min(), vals.max()]]
            fig.text(xpos[j], y, f"{mid}   ({lo}–{hi})", ha="right", fontsize=6.9)
    if citation(k):
        info(
            fig,
            0.026,
            tr("Training data    ", "训练集来源    ")
            + citation(k)
            + "    ·    nep-data / "
            + data["source"],
        )
    return fig


def figures():
    configure()
    yield "equal-time", deadline()
    yield "first-report", thresholds()
    yield "endpoints", endpoints()
    yield "batches", batches()
    info = {r["data"]: r for r in read("sets")}
    final = list(read("final"))
    trajectories = defaultdict(lambda: defaultdict(list))
    for r in read("curves"):
        if r["code"] in ("N", "G4L"):
            trajectories[r["data"], r["code"]][r["seed"]].append([r["sec"], r["E"], r["F"], r["V"]])
    assert len(trajectories) == 12 and len(final) == 117
    for k in names:
        seeds = sorted(trajectories[k, "N"])
        assert len(seeds) == (2 if k in ("GST", "water", "SbTe") else 1)
        series = {}
        for m in ("G4L", "N"):
            values = positive([trajectories[k, m][s] for s in seeds])
            series[m] = np.median(values[:, :, 0], axis=0), values[:, :, 1:]
        yield "curves-" + k, convergence(k, series, final, info[k])


def export(items):
    folder = root / ("figures" + suffix)
    folder.mkdir(exist_ok=True)
    metadata = {"CreationDate": None, "Title": tr("GNEP and NEP | Train RMSE", "GNEP 与 NEP 训练集 RMSE")}
    with PdfPages(root / f"GNEP-NEP-train-RMSE{suffix}.pdf", metadata=metadata) as pdf:
        for name, fig in items:
            pdf.savefig(fig)
            fig.savefig(folder / (name + ".svg"), metadata={"Date": None})
            fig.savefig(folder / (name + ".png"), dpi=400)
            plt.close(fig)


if __name__ == "__main__":
    export(figures())
