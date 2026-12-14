"""partial vs no pooling figures for the simulated hierarchical studies

usage: python bayes/gp/fig_hierarchical.py PREFIX OUTDIR
reads PREFIX_n20.npz, PREFIX_n40_rep1.npz, PREFIX_n40_rep2.npz and PREFIX_n60.npz
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
import hierarchical as H
from plotstyle import plt, HIER, NOPOOL, GRAY, MISS, LIGHT, GRID

STUDIES = [('n20', '20\nparticipants'), ('n40_rep1', '40\n(replicate 1)'), ('n40_rep2', '40\n(replicate 2)'), ('n60', '60\nparticipants')]
LEG = dict(hier='Partial pooling (hierarchical)', nopool='No pooling (individual fits)')
MAX_DRAWS = 800  # thinning for the learner type calls
CLEAR, is_clear = M.CLEAR, M.is_clear


# (N, S, D) partial pooling draws
def hier_draws(d):
    th = d['theta_hier'].astype(float)
    return np.transpose(th.reshape(-1, *th.shape[2:]), (1, 0, 2))


def load(prefix, key):
    d = H.load_result(f'{prefix}_{key}.npz')
    return dict(hier=hier_draws(d), nopool=d['theta_nopool'], truth=d['true_theta'], pop_mean=d['pop_mean'].reshape(-1, M.DIM),
                true_pop_mean=d['true_pop_mean'])


def contains(draws, truth):
    lo, hi = np.quantile(draws, .05, 1), np.quantile(draws, .95, 1)
    return (lo <= truth) & (truth <= hi)  # (N, D)


def stats(r):
    out = {}
    true_pi = M.summaries(r['truth'])[:, 0]
    clear = is_clear(true_pi)
    for name in ('hier', 'nopool'):
        sub = r[name][:, ::max(1, r[name].shape[1] // MAX_DRAWS)]
        pi = np.stack([M.summaries(x)[:, 0] for x in sub])  # (N, S)
        call = (pi > 0.5).mean(1) > 0.5
        out[name] = dict(cover=contains(r[name], r['truth']).mean(), right=(call[clear] == (true_pi[clear] > CLEAR[1])).sum(),
                         n=clear.sum(), med=np.median(pi, 1), lo=np.quantile(pi, .05, 1), hi=np.quantile(pi, .95, 1),
                         width=(np.quantile(r[name], .95, 1) - np.quantile(r[name], .05, 1)) / M.THETA_PRIOR_SD)
    out['true_pi'] = true_pi
    return out


def bars(ax, labels, hier, nopool, fmt):
    x = np.arange(len(labels))
    ax.bar(x - 0.18, nopool, 0.36, color=NOPOOL, label=LEG['nopool'])
    ax.bar(x + 0.18, hier, 0.36, color=HIER, label=LEG['hier'])
    for xi, a, p in zip(x, nopool, hier):
        ax.text(xi - 0.18, a - 0.03, fmt(a), ha='center', va='top', fontsize=7)
        ax.text(xi + 0.18, p - 0.03, fmt(p), ha='center', va='top', fontsize=7, color='white')
    ax.set_xticks(x, labels)
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.16), ncol=2, fontsize=7)


def main():
    ap = argparse.ArgumentParser(description='Partial vs no pooling figures for the simulated studies.')
    ap.add_argument('prefix', help='reads PREFIX_n20.npz, PREFIX_n40_rep1.npz, PREFIX_n40_rep2.npz and PREFIX_n60.npz')
    ap.add_argument('out', help='folder for the figures')
    args = ap.parse_args()
    prefix, out = args.prefix, args.out
    os.makedirs(out, exist_ok=True)
    runs = {k: load(prefix, k) for k, _ in STUDIES}
    st = {k: stats(r) for k, r in runs.items()}
    labels = [lab for _, lab in STUDIES]

    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    h = [st[k]['hier']['right'] / st[k]['hier']['n'] for k in runs]
    n = [st[k]['nopool']['right'] / st[k]['nopool']['n'] for k in runs]
    counts = [int(st[k]['hier']['n']) for k in runs]
    tot = lambda name: sum(st[k][name]['right'] for k in runs) / sum(counts)
    bars(ax, [f'{lab}\nn = {c}' for lab, c in zip(labels + ['All\nstudies'], counts + [sum(counts)])], h + [tot('hier')], n + [tot('nopool')], lambda v: f'{v:.0%}')
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('Long vs short classification accuracy')
    ax.set_xlabel(f'Participants with true π_long < {CLEAR[0]} or > {CLEAR[1]} (call: posterior P(π_long > 0.5) > 0.5)', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'long_vs_short_accuracy.png'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    bars(ax, labels, [st[k]['hier']['cover'] for k in runs], [st[k]['nopool']['cover'] for k in runs], lambda v: f'{v:.0%}')
    ax.axhline(0.9, color='black', lw=0.8, ls='--')
    ax.text(len(labels) - 0.55, 0.91, 'nominal 90%', ha='left', va='bottom', fontsize=7)
    ax.set_ylim(0, 1.12)
    ax.set_xlim(-0.5, len(labels) + 0.2)
    ax.set_ylabel('90% CI coverage\n(all 10 raw parameters)')
    ax.set_xlabel('Only the hierarchical intervals should be nominal: no-pooling fits use p0, not the population', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'ci_coverage.png'))
    plt.close(fig)

    s = st['n60']
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for ax, name, color in zip(axes, ['nopool', 'hier'], [GRAY, HIER]):
        m, lo, hi = s[name]['med'], s[name]['lo'], s[name]['hi']
        ax.plot([0, 1], [0, 1], color='black', lw=0.6)
        ax.errorbar(s['true_pi'], m, yerr=[m - lo, hi - m], fmt='o', ms=3, color=color, elinewidth=0.6, alpha=0.85)
        ax.set_title(LEG[name], loc='left')
        ax.set_xlabel('True π_long')
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel('Posterior median π_long (90% CI)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'pi_long_n60.png'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ys = np.arange(M.DIM)[::-1]
    for key, marker, color in [('n20', 'o', LIGHT), ('n60', 's', HIER)]:
        ratio = np.median(st[key]['hier']['width'] / st[key]['nopool']['width'], 0)
        ax.scatter(ratio, ys, marker=marker, s=22, color=color, label=dict(STUDIES)[key].replace('\n', ' '), zorder=3)
    ax.axvline(1, color='black', lw=0.6)
    ax.set_yticks(ys, M.RAW_LABELS)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel('90% CI width, partial / no pooling (median)')
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.legend(loc='lower right', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'shrinkage_ci_width.png'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    for i, k in enumerate(runs):
        r = runs[k]
        z = (r['pop_mean'] - r['true_pop_mean']) / M.THETA_PRIOR_SD
        lo, med, hi = np.quantile(z, [.05, .5, .95], 0)
        x = i + np.linspace(-0.3, 0.3, M.DIM)
        color = np.where((lo <= 0) & (0 <= hi), HIER, MISS)
        ax.vlines(x, lo, hi, color=color, lw=1.2)
        ax.scatter(x, med, s=8, color=color, zorder=3)
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(range(len(runs)), labels)
    ax.set_ylabel('Population-mean error\n(parameter-prior SDs, 90% CI)')
    ax.plot([], [], color=HIER, label='90% CI contains the true value')
    ax.plot([], [], color=MISS, label='Misses it')
    ax.legend(loc='upper right', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'pop_mean_error.png'))
    plt.close(fig)

    for k in runs:
        print(k, {n: (round(float(st[k][n]['cover']), 3), int(st[k][n]['right']), int(st[k][n]['n'])) for n in ('hier', 'nopool')})


if __name__ == '__main__':
    main()
