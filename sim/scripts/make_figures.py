"""Draw the three main-text figures from the saved results in results/.

  fig_h1         clean success on the seen configurations, SmolVLA vs BC, per input arm and barrier condition
  fig_h2_forest  paired SmolVLA - BC success difference (Aug inputs) against the 10 pp margin
  fig_scaling    BC success vs number of training families (Base vs Aug), 60k updates

  python scripts/make_figures.py [--out figures]
"""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplconfig'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COLORS = {'Base': '#E69F00', 'Aug': '#0072B2', 'Aug-mismatched': '#CC79A7'}
CONDITIONS = ('clear', 'left_opening', 'right_opening')
MARGIN_PP = 10.0
STYLE = {'font.family': 'sans-serif', 'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42,
         'axes.spines.top': False, 'axes.spines.right': False}


def read_csv(name):
    with open(ROOT/'results'/name, newline='') as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.savefig(out/f'{name}.pdf')
    fig.savefig(out/f'{name}.png', dpi=200)
    plt.close(fig)


def fig_h1(out):
    counts = defaultdict(lambda: [0, 0])
    for r in read_csv('t1_episodes.csv'):
        if r['suite'] == 'nominal' and r['arm'] in COLORS:
            cell = counts[(r['model'], r['arm'], r['condition'])]
            cell[0] += int(r['clean_success'])
            cell[1] += 1
    fig, axes = plt.subplots(1, 2, figsize=(6., 3.1), sharey=True)
    width = .23
    for ax, model, letter in zip(axes, ('SmolVLA', 'BC'), 'ab'):
        for i, (arm, color) in enumerate(COLORS.items()):
            x = [j+(i-1)*width for j in range(len(CONDITIONS))]
            k_n = [counts[(model, arm, c)] for c in CONDITIONS]
            values = [100*k/n for k, n in k_n]
            ax.bar(x, values, width=width*.92, color=color, edgecolor='#333333', linewidth=.4,
                   hatch='///' if model == 'BC' else None, zorder=2)
            for xpos, value, (k, _) in zip(x, values, k_n):
                ax.text(xpos, value+2, str(k), ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(3), ['clear', 'left\nopening', 'right\nopening'])
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis='y', alpha=.18, linewidth=.5, zorder=0)
        ax.set_title(f'({letter}) {model}', loc='left', fontsize=9)
    axes[0].set_ylabel('Clean success (%)')
    fig.legend(handles=[Patch(facecolor=c, edgecolor='#333333', linewidth=.4, label=a) for a, c in COLORS.items()],
               loc='lower center', ncol=3, frameon=False)
    fig.subplots_adjust(left=.10, right=.985, top=.90, bottom=.23, wspace=.14)
    save(fig, out, 'fig_h1')


def fig_h2_forest(out):
    rows = read_csv('h2_forest.csv')
    fig, ax = plt.subplots(figsize=(6., 2.6))
    y = list(range(len(rows)))[::-1]
    for yi, r in zip(y, rows):
        d, lo, hi = (float(r[k]) for k in ('difference_pp', 'ci_low_pp', 'ci_high_pp'))
        ax.plot([lo, hi], [yi, yi], color='#0072B2', lw=1.6, solid_capstyle='butt',
                label='two-sided 95% paired-family bootstrap CI' if yi == y[0] else None)
        ax.plot(d, yi, 'o', color='#0072B2', ms=5)
        if r['one_sided_upper_pp']:
            ax.plot(float(r['one_sided_upper_pp']), yi, '|', color='#333333', ms=10, mew=1.5,
                    label='one-sided 95% upper bound' if r is rows[1] else None)
    ax.axvline(0, color='#888888', lw=.8)
    ax.axvline(MARGIN_PP, color='#D55E00', lw=1, ls='--', label=f'margin δ = {MARGIN_PP:g} pp')
    ax.set_yticks(y, [f"{r['label']}\n({r['eval_set']}, {r['n_families']} families)" for r in rows])
    ax.set_ylim(-.6, len(rows)+.3)
    ax.set_xlabel('SmolVLA − BC clean success, Aug inputs (percentage points)')
    ax.legend(frameon=False, loc='upper right', fontsize=7)
    ax.grid(axis='x', alpha=.18, linewidth=.5)
    fig.subplots_adjust(left=.32, right=.98, top=.96, bottom=.2)
    save(fig, out, 'fig_h2_forest')


def fig_scaling(out):
    rows = read_csv('scaling.csv')
    fig, ax = plt.subplots(figsize=(6., 3.2))
    for arm in ('Base', 'Aug'):
        pts = sorted((int(r['training_families']), float(r['success_percent']), float(r['ci_low_percent']),
                      float(r['ci_high_percent'])) for r in rows if r['arm'] == arm)
        xs, ys, lo, hi = zip(*pts)
        ax.plot(xs, ys, color=COLORS[arm], lw=1.3, label=arm, zorder=2)
        ax.errorbar(xs, ys, yerr=[[y-l for y, l in zip(ys, lo)], [h-y for y, h in zip(ys, hi)]],
                    fmt='o', color=COLORS[arm], ms=4, capsize=2, lw=1, zorder=3)
    sizes = sorted({int(r['training_families']) for r in rows})
    ax.set_xscale('log', base=2)
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_ylim(0, 100)
    ax.set_xlabel('Training families (log scale)')
    ax.set_ylabel('Clean success on validation (%)')
    ax.grid(alpha=.18, linewidth=.5)
    ax.legend(frameon=False)
    fig.subplots_adjust(left=.105, right=.975, bottom=.16, top=.965)
    save(fig, out, 'fig_scaling')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default=ROOT/'figures')
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    for draw in (fig_h1, fig_h2_forest, fig_scaling):
        draw(out)
    print(f'wrote fig_h1, fig_h2_forest, fig_scaling (.pdf/.png) to {out}')


if __name__ == '__main__':
    main()
