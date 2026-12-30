"""Render data-equivalent plots of the three editable Word charts in v24."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def choose_font(path):
    if path:
        font_manager.fontManager.addfont(path)
        return font_manager.FontProperties(fname=path).get_name()
    available = {x.name for x in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "PingFang SC"]:
        if name in available:
            return name
    raise SystemExit("Supply a CJK font using --font")


def draw(num, ticks, series, labels, xlabel, ylabel, ymax, step):
    colors = ["#125970", "#BA4D22"]
    if len(series) == 3:
        colors.insert(0, "#7F949E")
    fig, ax = plt.subplots(figsize=(6.42, 2.33))
    x = np.arange(len(ticks))
    width = .75 / len(series)
    for j, (values, label, color) in enumerate(zip(series, labels, colors, strict=True)):
        ax.bar(x + (j - (len(series)-1)/2)*width, values, width, color=color, label=label)
    ax.set_xticks(x, ticks)
    ax.set_yticks(np.arange(0, ymax+1, step))
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, ymax)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DAE2E6", linewidth=.65)
    ax.legend(ncol=len(labels), loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False, borderaxespad=0)
    ax.margins(x=.02)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"fig{num}.{ext}", dpi=420, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", help="Path to a local CJK font")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": choose_font(args.font), "font.size": 9.4,
                         "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#83939C", "axes.linewidth": .65})
    images = read("b_images.csv")
    bins = list(range(-2, 8))
    series = []
    for model, expected in (("ViT", 40), ("ConvNeXt", 16)):
        histogram = Counter(int(r["gain"]) for r in images if r["model"] == model)
        assert set(histogram) <= set(bins) and histogram.total() == 40
        assert sum(k*v for k, v in histogram.items()) == expected
        series.append([histogram[k] for k in bins])
    draw(4, bins, series, ["ViT-B/16", "ConvNeXt-Tiny"], "净增命中数（条）", "图像数（张）", 30, 5)
    orders = read("orders.csv")
    series = [[int(r[col]) for r in orders] for col in ("native", "fp32")]
    assert list(map(sum, series)) == [732, 1] and len(orders) == 15
    draw(8, [r["batch"] for r in orders], series, ["原生仿射梯度", "FP32 复算"],
         "批次编号", "行序改判数（对）", 70, 10)
    times = read("times.csv")
    assert [int(r["case"]) for r in times if r["subset"] == "trigger"] == [4, 9]
    series = [[float(r[col]) for r in times] for col in ("native", "adaptive", "always")]
    draw(9, [r["case"] for r in times], series, ["原生局部正反向", "按需补测", "始终两次相加"],
         "样例编号", "同步耗时中位数（ms）", 20, 5)
    print("PASS: rebuilt figures 4, 8 and 9 from chart data.")


if __name__ == "__main__":
    main()
