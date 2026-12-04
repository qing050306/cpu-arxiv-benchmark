"""Publication-style final comparison from the run's saved aggregate CSV.

No model fitting or manual replacement of measured values is performed.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cpu_arxiv.io import file_hash, write_json


def plot(summary_dir, output_dir):
    source, output = Path(summary_dir) / 'grouped_metrics.csv', Path(output_dir)
    data = pd.read_csv(source, dtype={'stage': str})
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold', 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'axes.linewidth': 0.8, 'savefig.facecolor': 'white'})
    groups = [('20', 'Random forest', ['B0', 'L2', 'C100L2', 'C75L2'], '#39759b'),
              ('21', 'MLP', ['M0', 'A100', 'A100P10', 'P10'], '#ad6544'),
              ('22', 'Linear models', ['LR_REF', 'SVC_W0', 'SVC_SQRT'], '#358579')]
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 9.3), gridspec_kw={'width_ratios': [1.05, 1.05, 1.3]})
    selected = []
    for row_index, (stage, title, order, color) in enumerate(groups):
        values = data.loc[data.stage == stage].set_index('variant').loc[order].reset_index()
        selected.append(values)
        y = np.arange(len(values))
        for column, (metric, axis_title) in enumerate([('accuracy', 'Test Accuracy'), ('macro_f1', 'Test Macro-F1'),
                                                       ('fit_seconds', 'CPU training time (s)')]):
            ax = axes[row_index, column]
            means = values[metric + '_mean'].to_numpy()
            errors = values[metric + '_std'].fillna(0).to_numpy()
            if column < 2:
                ax.errorbar(means, y, xerr=errors, fmt='o', color=color, markersize=6, capsize=3, elinewidth=1.1)
                lo, hi = float((means-errors).min()), float((means+errors).max())
                span = max(hi-lo, 0.01)
                ax.set_xlim(max(0, lo-span*0.28), hi+span*0.65)
                for j, value in enumerate(means):
                    ax.annotate(f'{value:.4f}', (value, j), xytext=(8, -13), textcoords='offset points', fontsize=9)
                ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            else:
                ax.barh(y, means, xerr=errors, color=color, alpha=0.85, height=0.5,
                        error_kw={'elinewidth': 1, 'capsize': 3, 'ecolor': '#333333'})
                right = max(float((means+errors).max()), 1)
                ax.set_xlim(0, right*1.36)
                for j, (mean, error) in enumerate(zip(means, errors)):
                    ax.text(mean+error+right*0.025, j, f'{mean:.2f}', va='center', fontsize=9)
            ax.set_yticks(y)
            ax.set_yticklabels(order if column == 0 else [])
            ax.set_ylim(len(values)-0.4, -0.6)
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#e3e7eb', linewidth=0.7)
            ax.tick_params(axis='y', length=0)
            ax.set_title(axis_title if row_index == 0 else '', pad=11, fontsize=11)
            if column == 0:
                ax.text(0, 1.23 if row_index == 0 else 1.09, f'({chr(97+row_index)}) {title}', transform=ax.transAxes,
                        fontsize=11, fontweight='bold', color=color)
    fig.suptitle('Final CPU benchmark: independent repository run', fontsize=15, fontweight='bold', y=0.98)
    fig.text(0.08, 0.025, 'Points / bars: means of three runs. Error bars: sample standard deviations.\n'
                        'RF and MLP vary model seeds; linear models repeat the fixed seed. All use the same 15K test set.', fontsize=9, color='#444444')
    fig.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.11, hspace=0.5, wspace=0.2)
    paths = []
    for suffix in ('png', 'svg'):
        path = output / ('final_comparison.' + suffix)
        fig.savefig(path, dpi=200)
        paths.append(path)
    plt.close(fig)
    table = output / 'final_comparison_data.csv'
    pd.concat(selected, ignore_index=True).to_csv(table, index=False)
    paths.append(table)
    write_json(output / 'figure_manifest.json', {'source': 'summary/grouped_metrics.csv',
               'source_sha256': file_hash(source), 'artifacts': {p.name: file_hash(p) for p in paths},
               'error_bars': 'sample standard deviation, ddof=1', 'runs_per_configuration': 3})
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    for path in plot(args.summary_dir, args.output_dir):
        print(path)


if __name__ == '__main__':
    main()
