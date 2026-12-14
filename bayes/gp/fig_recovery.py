"""figures for recovery.py runs

usage: python bayes/gp/fig_recovery.py OUTDIR RUN.npz [RUN2.npz ...]
"""
import argparse, json, os, sys
import numpy as np
from scipy.stats import binom
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
from matplotlib.ticker import NullFormatter
from plotstyle import plt, HIER, GRAY, LIGHT, GRID


def load(path):
    with np.load(path) as f:
        r = dict(f)
    r['summ'] = np.stack([M.summaries(x) for x in r['draws']])  # (N, S, 7)
    r['true_summ'] = M.summaries(r['true_theta'])
    r['tapes'] = json.loads(str(r['settings']))['n_tapes']
    return r


def summaries_plot(out, r):
    fig, axes = plt.subplots(2, 4, figsize=(8.8, 4.2))
    for j, (ax, name) in enumerate(zip(axes.ravel(), M.SUMMARIES)):
        t = r['true_summ'][:, j]
        s = r['summ'][:, :, j]
        med, lo, hi = np.median(s, 1), np.quantile(s, .05, 1), np.quantile(s, .95, 1)
        log = name in ('sigma_f', 'sigma_eps', 'beta', 'sigma_r')
        ax.errorbar(t, med, yerr=[med - lo, hi - med], fmt='o', ms=2.5, color=HIER, elinewidth=0.5, alpha=0.8)
        lim = [min(t.min(), lo.min()), max(t.max(), hi.max())]
        ax.plot(lim, lim, color='black', lw=0.6)
        if log:
            ax.set_xscale('log')
            ax.set_yscale('log')
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_minor_formatter(NullFormatter())  # minor labels overlap on short log ranges
        ax.set_title(M.SUMMARY_LABELS[name], loc='left', fontsize=8)
    axes.ravel()[-1].axis('off')
    fig.supxlabel('True value', fontsize=9)
    fig.supylabel('Posterior median (90% CI)', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'recovery_summaries_{r["tapes"]}tapes.png'))
    plt.close(fig)


def sbc_plot(out, r):
    z = r['draws']
    rank = (z < r['true_theta'][:, None, :]).mean(1)  # normalised rank in [0, 1]
    n = len(rank)
    bins = 10
    fig, axes = plt.subplots(2, 5, figsize=(8.0, 3.2), sharey=True)
    lo, hi = binom.interval(0.95, n, 1 / bins)
    for d, ax in enumerate(axes.ravel()):
        ax.axhspan(lo, hi, color=GRID, lw=0)
        ax.hist(rank[:, d], bins=bins, range=(0, 1), color=HIER)
        ax.set_title(M.RAW_LABELS[d], loc='left', fontsize=8)
        ax.set_xticks([0, 0.5, 1])
    fig.supxlabel('Normalised rank of the true value among posterior draws (gray: 95% range if uniform)', fontsize=8)
    fig.supylabel('Participants', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'sbc_ranks_{r["tapes"]}tapes.png'))
    plt.close(fig)


def width_plot(out, runs):
    prior = M.summaries(M.THETA_PRIOR_MEAN + M.THETA_PRIOR_SD * np.random.default_rng(1).normal(size=(20000, M.DIM)))
    pw = np.diff(np.quantile(prior, [.05, .95], 0), axis=0)[0]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ys = np.arange(len(M.SUMMARIES))[::-1]
    for r, color, marker in zip(runs, [GRAY, HIER, LIGHT], ['o', 's', '^']):
        width = np.median(np.diff(np.quantile(r['summ'], [.05, .95], 1), axis=0)[0], 0) / pw
        ax.scatter(width, ys, color=color, marker=marker, s=22, label=f'{r["tapes"]} tapes', zorder=3)
    ax.set_yticks(ys, [M.SUMMARY_LABELS[s] for s in M.SUMMARIES])
    ax.set_xlim(0, 1)
    ax.set_xlabel('Median 90% CI width / 90% interval under the parameter prior')
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'ci_width_ratio.png'))
    plt.close(fig)


def classification_plot(out, runs):
    fig, axes = plt.subplots(1, len(runs), figsize=(3.3 * len(runs), 2.6), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, r in zip(axes[0], runs):
        pp = (r['summ'][:, :, 0] > 0.5).mean(1)
        t = r['true_summ'][:, 0]
        for x, mask in [(0, t < M.CLEAR[0]), (1, t > M.CLEAR[1])]:
            ax.scatter(x + rng.uniform(-0.12, 0.12, mask.sum()), pp[mask], s=10, color=HIER, alpha=0.8)
        clear = M.is_clear(t)
        acc = np.mean((pp[clear] > 0.5) == (t[clear] > M.CLEAR[1]))
        ax.axhline(0.5, color=GRAY, lw=0.8, ls='--')
        ax.set_xticks([0, 1], [f'True π_long < {M.CLEAR[0]}', f'True π_long > {M.CLEAR[1]}'])
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(f'{r["tapes"]} tapes (accuracy {acc:.0%}, n = {clear.sum()})', loc='left')
    axes[0, 0].set_ylabel('Posterior P(π_long > 0.5)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'long_vs_short.png'))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Figures for recovery.py runs.')
    ap.add_argument('out', help='folder for the figures')
    ap.add_argument('runs', nargs='+', metavar='RUN.npz')
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    runs = sorted([load(p) for p in args.runs], key=lambda r: r['tapes'])
    for r in runs:
        summaries_plot(out, r)
        sbc_plot(out, r)
    width_plot(out, runs)
    classification_plot(out, runs)
    print('figures written to', out)


if __name__ == '__main__':
    main()
