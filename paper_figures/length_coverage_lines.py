"""Length/coverage line figures for both examples, reproduced from publication_length_coverage_lines.ipynb
(cells 1-3); the notebook's plotting code is unchanged apart from the row labels and data sources.

Higgs measurement: the construction study's TES grid is the pull -0.9 / 0 / 0.9. One pull is the +-0.2% template
shift (config.pipeline.yaml: TES_up tes = 1.002, TES_dn tes = 0.998), so rows are labelled
alpha_TES* = 1 + 0.002 * pull, rounded to 1e-3 (1.002 / 1 / 0.998). The notebook had nu* = 1 / 0 / -1 (single
figures) and alpha_TES* = 1.1 / 1.0 / 0.9 (pairs). Data: examples/FAIR_universe_Higgs_tautau/output/
construction_study/construction_summary_asymptotic_asimov.csv (the notebook's assets/ copy is not on this cluster).

Gaussian mixture: summarised from the merged original + 2026-11-06 retry toys
(construction_results_asymptotic_asimov_merged.csv, written by gmm_coverage_lines.py) on the shared
mu* grid 0, 0.3, ..., 3, so retry toys at mu* = 0.6 and 1.2 (nu* = 0.5) pool with the original ones; the retry's
off-grid mu* and the nu* = 0.45 control are left out. Rows nu* = -0.5 / 0 / 0.5.

Writes PDFs (plus PNGs of the pair figures) to output/coverage_length_lines/.
"""
import argparse
import re
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'output' / 'coverage_length_lines'
SIGMA_LEVELS = [1, 2]
NOMINAL_LEVEL = {s: float(1 - 2 * norm.cdf(-s)) for s in SIGMA_LEVELS}
LRS_COLOR, FTS_COLOR, BAND_ALPHA = 'darkorange', 'blue', 0.25
FTS_STDS = ['0.125', '0.25', '0.5', '1.0']
FTS_DFS = ['5', '10', '20', 'inf']
FTS_VARIANTS = [f'std{sd}_df{df}' for sd in FTS_STDS for df in FTS_DFS]
FOCUS_CENTER = 1.0
ALPHA_PER_PULL = 0.002  # one TES pull = 0.2% energy scale

GMM_DIR = HERE.parent / 'examples' / 'gaussian_mixture_spike_slab' / 'output' / 'construction_study'
EXPERIMENTS = {
    'fair_universe': dict(
        path=HERE.parent / 'examples' / 'FAIR_universe_Higgs_tautau' / 'output' / 'construction_study'
        / 'construction_summary_asymptotic_asimov.csv',
        np_col='tes_true', title='Higgs measurement', flip_np=True, row_symbol=r'\alpha_{\rm TES}^*',
        row_label=lambda pull: f'{round(1 + ALPHA_PER_PULL * pull, 3):g}',  # 0.9 -> 1.0018 -> '1.002'
        single_label_size=17),  # 'alpha_TES* = 1.002' is longer than the notebook's 'nu* = 1.0'
    'gaussian_mixture': dict(
        path=GMM_DIR / 'construction_results_asymptotic_asimov_merged.csv',  # toy-level; see summarize_toys
        np_col='nu_true', title='Gaussian mixture', flip_np=False, row_symbol=r'\nu^*',
        row_label=lambda nu: f'{nu:.1f}', single_label_size=19),
}
GMM_NU_ROWS = [-0.5, 0.0, 0.5]


def summarize_toys(path, np_col, rows):
    """Toy-level construction results -> the construction_summary columns the notebook reads (as in
    perform_construction_study.py: coverage = mean covered, length quartiles over finite lengths). Keeps the
    rows' NP values and the mu* grid they all share, pooling toys from every run at each (mu*, NP) cell."""
    toys = pd.read_csv(path)
    toys = toys[np.isin(toys[np_col].round(6), np.round(rows, 6))]
    shared_mu = set.intersection(*(set(g.mu_true.round(6)) for _, g in toys.groupby(np_col)))
    toys = toys[toys.mu_true.round(6).isin(shared_mu)]
    prefixes = sorted({c[:-len('_1sigma_covered')] for c in toys.columns if c.endswith('_1sigma_covered')})
    agg = {}
    for prefix in prefixes:
        for sigma in SIGMA_LEVELS:
            p = f'{prefix}_{sigma}sigma'
            agg[f'{p}_coverage'] = (f'{p}_covered', 'mean')
            agg[f'{p}_length_q25'] = (f'{p}_length', lambda x: x.quantile(0.25))
            agg[f'{p}_length_q50'] = (f'{p}_length', 'median')
            agg[f'{p}_length_q75'] = (f'{p}_length', lambda x: x.quantile(0.75))
    out = toys.groupby(['mu_true', np_col]).agg(n_toys=('mu_true', 'size'), **agg).reset_index()
    print(f'{path.name}: {len(out)} cells, {out.n_toys.min()}-{out.n_toys.max()} toys per cell')
    return out


PUB_RC = {'font.size': 15, 'axes.labelsize': 15, 'axes.titlesize': 16, 'xtick.labelsize': 13,
          'ytick.labelsize': 13, 'legend.fontsize': 13}
PUB_FIGSIZE = (5.2, 6.6)
PUB_GRID = dict(left=0.24, right=0.97, top=0.82, bottom=0.14, hspace=0.3, wspace=0.28)
PAIR_VARIANTS = ['std1.0_df5', 'std0.5_df5']
PAIR_LABELS = {'std1.0_df5': 'Wide', 'std0.5_df5': 'Narrow'}
PAIR_FIGSIZE = (11, 6.2)
PAIR_GRID = dict(left=0.105, right=0.97, top=0.865, bottom=0.115, hspace=0.3, wspace=0.16)


class Summary:
    def __init__(self, df, np_col, flip_np=False):
        df = df.sort_values(['mu_true', np_col]).reset_index(drop=True)
        self.df = df
        self.mu_grid = np.sort(df['mu_true'].unique())
        self.np_grid = np.sort(df[np_col].unique())
        self.flip_np = flip_np
        if flip_np: self.np_grid = self.np_grid[::-1]

    def grid(self, column):
        g = self.df[column].to_numpy().reshape(len(self.mu_grid), len(self.np_grid))
        return g[:, ::-1] if self.flip_np else g

    def band(self, prefix, sigma):
        return tuple(self.grid(f'{prefix}_{sigma}sigma_length_{q}') for q in ('q50', 'q25', 'q75'))

    def coverage(self, prefix, sigma):
        return 100 * self.grid(f'{prefix}_{sigma}sigma_coverage')


def row_labels(s, cfg):
    return [cfg['row_label'](v) for v in s.np_grid]


def variant_label(variant):
    m = re.match(r'std([\d.]+)_df(\w+)', variant)
    df = r'\infty' if m.group(2) == 'inf' else m.group(2)
    return rf'FTS: $\sigma_f={m.group(1)}$, $\mathrm{{df}}={df}$'


def fts_std(variant):
    return float(re.match(r'std([\d.]+)_df', variant).group(1))


def draw_focus_lines(ax, bounds, std):
    ax.axvline(FOCUS_CENTER, color='red', linewidth=2, linestyle='--', clip_on=False)
    for x in (max(FOCUS_CENTER - std, bounds[0]), min(FOCUS_CENTER + std, bounds[1])):
        ax.axvline(x, color='red', linewidth=2, linestyle='--', alpha=0.5, clip_on=False)


def add_row_label(fig, ax, label, symbol, fontsize):
    pos = ax.get_position()
    fig.text(0.02, (pos.y0 + pos.y1) / 2, rf'${symbol}={label}$', rotation=90, ha='center', va='center', fontsize=fontsize)


def finish(fig, axes, labels, title, ylim_top, path, symbol, label_size=19):
    for ax in axes:
        ax.set_ylim(bottom=0, top=ylim_top if ylim_top else max(a.get_ylim()[1] for a in axes))
    for ndx, label in enumerate(labels):
        add_row_label(fig, axes[ndx], label, symbol, label_size)
    fig.suptitle(title, fontsize=24, y=0.985)
    fig.add_artist(plt.Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor='gainsboro', zorder=-1000, edgecolor='k'))
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.03)
    if 'pair' in path.name:
        fig.savefig(path.with_suffix('.png'), dpi=150, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


def single_figure(name, cfg, s, sigma, variant, metric):
    fig = plt.figure(figsize=PUB_FIGSIZE)
    gs = gridspec.GridSpec(len(s.np_grid), 1, **PUB_GRID)
    axes = []
    _panels(fig, gs, axes, s, sigma, [variant], metric, title_of=variant_label)
    finish(fig, axes, row_labels(s, cfg), cfg['title'], None if metric == 'length' else 100,
           OUT_DIR / f'{name}_{metric}_lines_{variant}_{sigma}sigma.pdf', cfg['row_symbol'],
           label_size=cfg['single_label_size'])


def pair_figure(name, cfg, s, sigma, metric, variants=PAIR_VARIANTS):
    fig = plt.figure(figsize=PAIR_FIGSIZE)
    gs = gridspec.GridSpec(len(s.np_grid), len(variants), **PAIR_GRID)
    axes = []
    _panels(fig, gs, axes, s, sigma, variants, metric, title_of=PAIR_LABELS.get)
    tag = '_'.join(variants)
    finish(fig, axes, row_labels(s, cfg), cfg['title'], None if metric == 'length' else 100,
           OUT_DIR / f'{name}_{metric}_lines_pair_{tag}_{sigma}sigma.pdf', cfg['row_symbol'])


def _panels(fig, gs, axes, s, sigma, variants, metric, title_of):
    """The notebook's panel drawing (identical in length_lines_figure, coverage_lines_figure and pair_figure)."""
    lrs = s.band('LRS', sigma) if metric == 'length' else s.coverage('LRS', sigma)
    for cdx, variant in enumerate(variants):
        fts = s.band(f'FTS_{variant}', sigma) if metric == 'length' else s.coverage(f'FTS_{variant}', sigma)
        for ndx in range(len(s.np_grid)):
            ax = fig.add_subplot(gs[ndx, cdx]); axes.append(ax)
            if metric == 'length':
                for (med, q25, q75), color, label in ((lrs, LRS_COLOR, 'LRS'), (fts, FTS_COLOR, 'FTS')):
                    ax.plot(s.mu_grid, med[:, ndx], color=color, linewidth=3, label=label)
                    ax.fill_between(s.mu_grid, q25[:, ndx], q75[:, ndx], color=color, alpha=BAND_ALPHA, linewidth=0)
            else:
                ax.axhline(100 * NOMINAL_LEVEL[sigma], color='gray', linewidth=2, linestyle='--', alpha=0.7)
                for cov, color, label in ((lrs, LRS_COLOR, 'LRS'), (fts, FTS_COLOR, 'FTS')):
                    ax.plot(s.mu_grid, cov[:, ndx], color=color, linewidth=3, label=label)
            draw_focus_lines(ax, (s.mu_grid.min(), s.mu_grid.max()), fts_std(variant))
            ax.set_xlim(s.mu_grid.min(), s.mu_grid.max())
            if ndx == 0: ax.set_title(title_of(variant))
            if ndx == len(s.np_grid) - 1: ax.set_xlabel(r'True signal, $\mu^*$')
            if cdx == 0: ax.set_ylabel('Length of CI' if metric == 'length' else r'Coverage [\%]')
            if ndx == 0 and cdx == 0: ax.legend(loc=None if metric == 'length' else 'lower left')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--experiment', choices=['all', *EXPERIMENTS], default='all')
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = list(EXPERIMENTS) if args.experiment == 'all' else [args.experiment]
    for name in names:
        cfg = EXPERIMENTS[name]
        if name == 'gaussian_mixture':
            df = summarize_toys(cfg['path'], cfg['np_col'], GMM_NU_ROWS)
            df.to_csv(OUT_DIR / 'gaussian_mixture_construction_summary_merged.csv', index=False)
        else:
            df = pd.read_csv(cfg['path'])
        s = Summary(df, cfg['np_col'], cfg['flip_np'])
        print(name, 'rows:', dict(zip(s.np_grid, row_labels(s, cfg))))
        with plt.rc_context(PUB_RC):
            for sigma in SIGMA_LEVELS:
                for variant in FTS_VARIANTS:
                    for metric in ('length', 'coverage'):
                        single_figure(name, cfg, s, sigma, variant, metric)
                for metric in ('coverage', 'length'):
                    pair_figure(name, cfg, s, sigma, metric)
    print(f'{len(list(OUT_DIR.glob("*.pdf")))} PDFs in {OUT_DIR}')


if __name__ == '__main__':
    main()
