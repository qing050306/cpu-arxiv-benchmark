"""Plot ogbn-arxiv class and publication year counts from raw or aggregate data."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd


DEFAULT_COUNTS = Path(__file__).resolve().parents[1] / "results" / "input_distributions"


def count_raw(data_dir):
    labels = pd.read_csv(data_dir / "raw/node-label.csv.gz", header=None)[0]
    years = pd.read_csv(data_dir / "raw/node_year.csv.gz", header=None)[0]
    # The OGB download includes the misspelling "categeory" in this filename.
    mapping = pd.read_csv(data_dir / "mapping/labelidx2arxivcategeory.csv.gz")
    mapping = mapping.rename(columns={"label idx": "label", "arxiv category": "category"})
    classes = labels.value_counts().rename_axis("label").rename("count").reset_index()
    classes = classes.merge(mapping, on="label", validate="one_to_one").sort_values("label")
    return classes[["label", "category", "count"]], years.value_counts().sort_index()


def draw(classes, years, output):
    if (set(classes.label) != set(range(40)) or len(classes) != 40
            or not years.index.is_unique or not years.index.is_monotonic_increasing
            or classes["count"].sum() != 169343 or years.sum() != 169343
            or (classes["count"] <= 0).any() or (years <= 0).any()):
        raise ValueError("Expected 40 classes and 169343 papers in each aggregate.")
    installed = {item.name for item in font_manager.fontManager.ttflist}
    font = next((name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
                 if name in installed), None)
    if font is None:
        raise RuntimeError("Install Microsoft YaHei, SimHei or Noto Sans CJK SC for Chinese labels.")
    style = {"font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"], "font.size": 11,
             "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False}
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), layout="constrained",
                                    width_ratios=(1.12, 1))
        ax = axes[0]
        ordered = classes.sort_values("count")
        selected = pd.concat([ordered.tail(4).iloc[::-1], ordered.head(4).iloc[::-1]])
        positions = [0, 1, 2, 3, 4.7, 5.7, 6.7, 7.7]
        ax.barh(positions, selected["count"], color=["#245b72"] * 4 + ["#ad673f"] * 4,
                height=.72)
        ax.set_yticks(positions, [name.split()[-1].upper() for name in selected.category])
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(10, 175000)
        ax.set_xticks([10, 100, 1000, 10000, 100000], ["10", "100", "1,000", "10,000", "100,000"])
        for position, count in zip(positions, selected["count"]):
            ax.text(count * 1.10, position, f"{count:,}", va="center", fontsize=9)
        ax.set_xlabel("各学科论文数（对数刻度）")
        ax.set_title("（a）数量最多和最少的各四个学科", fontsize=12, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.15)

        ax = axes[1]
        ax.bar(years.index, years.values, width=.87, color="#245b72")
        ax.set_xlim(1970, 2021.8)
        ax.set_xticks([1971, 1985, 2000, 2010, 2020])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 10000:g}"))
        ax.set_xlabel("发表年份")
        ax.set_ylabel("论文数（万篇）")
        ax.set_title("（b）全库各发表年份的论文数", fontsize=12, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.15)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=270)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Local ogbn-arxiv folder containing raw/ and mapping/.")
    source.add_argument("--counts-dir", type=Path, default=DEFAULT_COUNTS,
                        help="Aggregate folder containing class_counts.csv and year_counts.csv (bundled by default).")
    parser.add_argument("--output", type=Path, required=True, help="Output figure path, e.g. distribution.png.")
    args = parser.parse_args()
    if args.data_dir is None:
        classes = pd.read_csv(args.counts_dir / "class_counts.csv")
        years = pd.read_csv(args.counts_dir / "year_counts.csv").set_index("year")["count"].sort_index()
    else:
        classes, years = count_raw(args.data_dir)
    draw(classes, years, args.output)


if __name__ == "__main__":
    main()
