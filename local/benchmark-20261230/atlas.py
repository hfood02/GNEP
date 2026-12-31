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


def peak_label(fig, rows, epochs, y):
    timed = [r for r in rows if r["ratio"]]
    assert timed and all(r["metric"] == "EFV" and r["generation"] == "10000" for r in rows)
    peak = max(timed, key=lambda r: float(r["ratio"]))
    seconds, ref = positive([peak["G_sec"], peak["N_sec"]])
    speed = ref / seconds
    assert np.isclose(speed, float(peak["ratio"])) and 0 < int(peak["G_epoch"]) <= epochs
    label = material(peak["data"])
    run = sorted({r["seed"] for r in rows}).index(peak["seed"]) + 1
    size = peak["code"][1:].rstrip("L")
    step = int(peak["G_epoch"])
    saved = 1 - seconds / ref
    fig.text(0.025, y, f"{speed:.1f}×", va="center", fontsize=20, weight="bold", color=teal)
    fig.text(
        0.175,
        y + 0.025,
        tr(
            f"Peak GNEP speedup    ·    {label}, run {run}    ·    Batch {size}, {epochs:,} epochs",
            f"GNEP 最高加速比    ·    {label}，第 {run} 次实验    ·    batch {size}，{epochs:,} 个 epoch",
        ),
        va="center",
        weight="bold",
        fontsize=9.1,
    )
    fig.text(
        0.175,
        y - 0.025,
        tr(
            f"GNEP first met all three targets at epoch {step:,} in {seconds/60:.2f} min vs. {ref/60:.2f} min for NEP ({saved:.1%} less time).",
            f"GNEP 在第 {step:,} 个 epoch 首次达到三项目标，用时 {seconds/60:.2f} 分钟。NEP 用时 {ref/60:.2f} 分钟，GNEP 节省 {saved:.1%}。",
        ),
        va="center",
        fontsize=7.15,
        color=grey,
    )
    return speed


def thresholds():
    rows = [
        r
        for r in read("first_report")
        if r["code"] == "G4L" and r["metric"] == "EFV" and r["generation"] == "10000"
    ]
    assert len(rows) == 9 and sum(bool(r["ratio"]) for r in rows) == 8
    fig, axes = make(
        1,
        1,
        122,
        tr("Time to match NEP at 10,000 generations", "达到 NEP 第 10,000 代训练误差所需的时间"),
        tr("One A100   ·   Training logs", "单张 A100   ·   训练日志"),
        left=0.026,
        right=0.974,
        top=0.771,
        bottom=0.167,
    )
    speed = peak_label(fig, rows, 2000, 0.86)
    a = axes[0, 0]
    a.set_axis_off()
    seeds = sorted({r["seed"] for r in rows})
    start = 0.205
    headings = [
        (0, tr("Dataset", "数据集"), "left"),
        (0.148, tr("Run", "实验"), "center"),
        (start, tr("GNEP speedup    NEP time / GNEP time", "GNEP 加速比    NEP 耗时 / GNEP 耗时"), "left"),
        (0.744, "GNEP epoch", "right"),
        (0.879, tr("GNEP (min)", "GNEP (分钟)"), "right"),
        (1, tr("NEP (min)", "NEP (分钟)"), "right"),
    ]
    for x, title, ha in headings:
        a.text(x, -0.91, title, ha=ha, size=7.35, weight="bold")
    a.axhline(-0.59, color=grey, lw=0.6)
    y = 0
    for k in names:
        sample = sorted([r for r in rows if r["data"] == k], key=lambda r: r["seed"])
        a.text(0, y + (len(sample) - 1) / 2, material(k), va="center", weight="bold", fontsize=7.35)
        for r in sample:
            assert r["N_step"] == "10000"
            run = seeds.index(r["seed"]) + 1
            a.text(
                0.148, y, tr(str(run), f"第 {run} 次"), ha="center", va="center", color=grey, fontsize=7.2
            )
            if r["ratio"]:
                ratio = float(r["ratio"])
                assert np.isclose(ratio, float(r["N_sec"]) / float(r["G_sec"]))
                width = 0.376 * ratio / speed
                a.barh(y, width, left=start, height=0.54, color=teal if ratio == speed else "#62A9A5")
                a.text(start + width + 0.010, y, f"{ratio:.1f}×", va="center", weight="bold", fontsize=8.25)
            else:
                a.text(start, y, "—", va="center", color=grey, fontsize=7.6)
            values = [
                f"{int(r['G_epoch']):,}" if r["G_epoch"] else "—",
                f"{float(r['G_sec'])/60:.2f}" if r["G_sec"] else "—",
                f"{float(r['N_sec'])/60:.2f}",
            ]
            for (x, _, _), value in zip(headings[3:], values):
                a.text(x, y, value, ha="right", va="center", fontsize=7.55)
            y += 1
        a.axhline(y - 0.45, color=grid if k != names[-1] else grey, lw=0.55)
        y += 0.1
    a.set(xlim=(0, 1), ylim=(y - 0.49, -1.4))
    info(
        fig,
        0.116,
        tr("GNEP   Batch 4, up to 2,000 epochs", "GNEP   batch 4，最多 2,000 个 epoch"),
        tr(
            "NEP   Full batch, population 50, reports every 100 generations",
            "NEP   全批量，种群大小 50，每 100 代记录一次",
        ),
    )
    info(
        fig,
        0.076,
        tr(
            "Times use the first log entry meeting all three train RMSE targets (energy, force and virial). A dash marks no such entry.",
            "以能量、力和维里训练集 RMSE 首次同时达到目标的日志为准。横线表示训练结束时尚无对应记录。",
        ),
    )
    source_line(fig)
    return fig


def endpoints():
    fig, axes = make(
        1,
        1,
        169,
        tr("Time and train RMSE at fixed training lengths", "固定训练长度下的耗时与训练集 RMSE"),
        tr("One A100", "单张 A100"),
        left=0.027,
        right=0.973,
        top=0.874,
        bottom=0.120,
    )
    info(
        fig,
        0.917,
        tr(
            "GNEP   Batch 4, separate 200- and 2,000-epoch runs",
            "GNEP   batch 4，分别训练 200 和 2,000 个 epoch",
        ),
        tr("NEP   Full batch, population 50", "NEP   全批量，种群大小 50"),
    )
    a = axes[0, 0]
    a.set_axis_off()
    rows = [r for r in read("checkpoints") if r["code"] in ("G4", "G4L") and r["N_sec"]]
    specs = [
        ("G4", "10000", tr("GNEP   200 epochs", "GNEP   200 个 epoch")),
        ("G4L", "10000", tr("GNEP   2,000 epochs", "GNEP   2,000 个 epoch")),
        ("N", "10000", tr("NEP   10,000 gen.", "NEP   10,000 代")),
        ("N", "100000", tr("NEP   100,000 gen.", "NEP   100,000 代")),
    ]
    fields = [
        tr("Dataset", "数据集"),
        tr("Method", "训练方法"),
        tr("Time (min)", "耗时 (分钟)"),
        tr("Relative time", "相对耗时"),
        *[metric(q) for q in metrics],
    ]
    anchors = [0, 0.135, 0.391, 0.501, 0.67, 0.82, 1]
    for j, (x, t) in enumerate(zip(anchors, fields)):
        a.text(x, -0.43, t, fontsize=7.25, weight="bold", ha="left" if j < 2 else "right")
    a.axhline(-0.09, color=grey, lw=0.65)
    y = 0.53
    for k in names:
        group = []
        seeds = {r["seed"] for r in rows if r["data"] == k and r["code"] == "G4L"}
        for method, step, label in specs:
            side = method[0]
            code = method if side == "G" else "G4L"
            sample = [r for r in rows if r["data"] == k and r["code"] == code and r["generation"] == step]
            if not sample:
                assert k == "water" and step == "100000"
                continue
            assert len(sample) == len(seeds) and {r["seed"] for r in sample} == seeds
            fields = ["G_wall" if side == "G" else "N_sec", *[side + "_" + q for q in metrics]]
            group.append(
                (method, label, np.median(positive([[r[f] for f in fields] for r in sample]), axis=0))
            )
        values = np.stack([v for _, _, v in group])
        (baseline,) = [v[0] for method, _, v in group if method == "G4L"]
        a.text(0, y + 0.18, material(k), weight="bold", fontsize=7.4)
        for method, label, v in group:
            a.text(
                anchors[1],
                y + 0.18,
                label,
                color=teal if method != "N" else ink,
                weight="bold" if method != "N" else "normal",
                fontsize=7.1,
            )
            a.text(
                anchors[3],
                y + 0.18,
                f"{v[0]/baseline:.2f}×",
                ha="right",
                color=grey if method == "G4L" else ink,
                fontsize=7.25,
            )
            for j, x in enumerate([anchors[2], *anchors[4:]]):
                best = v[j] == values[:, j].min()
                value = v[j] if j else v[j] / 60
                a.text(
                    x,
                    y + 0.18,
                    f"{value:,.2f}",
                    ha="right",
                    weight="bold" if best and j else "normal",
                    fontsize=7.25,
                )
            y += 1
        a.axhline(y - 0.40, color=grid if k != names[-1] else grey, lw=0.55)
        y += 0.24
    a.set(xlim=(0, 1), ylim=(y - 0.55, -1.12))
    info(
        fig,
        0.092,
        tr(
            "Relative time uses GNEP at 2,000 epochs as 1.00× for each dataset. Bold indicates the lowest RMSE in each column.",
            "各数据集以 GNEP 训练 2,000 个 epoch 的用时为 1.00×。各项 RMSE 的最小值加粗。",
        ),
    )
    info(fig, 0.062, paired_note())
    source_line(fig)
    return fig


def batches():
    fig, axes = make(
        1,
        2,
        112,
        tr("GNEP training across five batch sizes", "五档 batch 下的 GNEP 训练表现"),
        tr("One A100   ·   Six datasets", "单张 A100   ·   六个数据集"),
        left=0.106,
        right=0.966,
        top=0.706,
        bottom=0.255,
        wspace=0.135,
    )
    rows = [r for r in read("checkpoints") if r["generation"] == "10000" and r["code"] in short_runs]
    events = [
        r
        for r in read("first_report")
        if r["code"] in short_runs and r["metric"] == "EFV" and r["generation"] == "10000"
    ]
    assert len(events) == 45
    peak_label(fig, events, 200, 0.847)
    ax, bx = axes[0]
    panel(ax, 0, tr("Total time for 200 epochs (min)", "训练 200 个 epoch 的总耗时 (分钟)"))
    panel(bx, 1, tr("RMSE after 200 epochs vs. NEP", "训练 200 个 epoch 后的 RMSE 变化"))
    labels = ["Batch " + batch(m) for m in short_runs]
    strip(ax, labels, True)
    ax.set_xlim(0, 18.3)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.spines["left"].set_visible(True)
    bx.set_axis_off()
    bx.set(xlim=(0, 3), ylim=(len(labels) - 0.5, -0.5))
    for i, code in enumerate(short_runs):
        cases = [r for r in rows if r["code"] == code]
        assert len(cases) == 12
        totals = []
        for s in sorted({r["seed"] for r in cases}):
            group = [r for r in cases if r["seed"] == s]
            assert {r["data"] for r in group} == set(names)
            totals.append(sum(float(r["G_wall"]) for r in group) / 60)
        assert len(totals) == 2
        total = np.mean(positive(totals))
        ax.barh(i, total, height=0.50, color=teal)
        ax.annotate(
            f"{total:.2f}",
            (total, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.6,
            weight="bold",
        )
        change = np.median(
            positive([[r["G_" + q] for q in metrics] for r in cases])
            / positive([[r["N_" + q] for q in metrics] for r in cases])
            - 1,
            axis=0,
        )
        for j, v in enumerate(change):
            bx.text(j + 0.5, i, f"{v:+.1%}".replace("-", "−"), fontsize=8, ha="center", va="center")
        bx.axhline(i + 0.5, color=grid, lw=0.5)
    for j, label in enumerate([tr("Energy", "能量"), tr("Force", "力"), tr("Virial", "维里")]):
        bx.text(j + 0.5, -0.425, label, ha="center", va="center", fontsize=6.9, color=grey, weight="bold")
    info(
        fig,
        0.135,
        tr(
            "Time sums all six datasets, averaged over two seeds. RMSE changes are medians of 12 pairs. Negative values favor GNEP.",
            "六个数据集的总耗时取两个随机种子的平均值。RMSE 变化取 12 组配对的中位数，负值表示 GNEP 误差更低。",
        ),
    )
    info(
        fig,
        0.092,
        tr(
            "Targets are the logged energy, force and virial train RMSEs of full-batch NEP at 10,000 generations (population 50).",
            "目标取自全批量 NEP（种群大小 50）第 10,000 代训练日志中的能量、力和维里 RMSE。",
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
    yield "first-report", thresholds()
    yield "equal-time", deadline()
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
