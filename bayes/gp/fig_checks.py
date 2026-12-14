"""model checks for the simulated hierarchical studies

recovery, interval calibration, learner type confusion and posterior predictive checks
usage: python bayes/gp/fig_checks.py PREFIX OUTDIR [WORKERS]
reads PREFIX_n20.npz, PREFIX_n40_rep1.npz, PREFIX_n40_rep2.npz and PREFIX_n60.npz
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
import hierarchical as H
from plotstyle import plt, HIER, NOPOOL, GRAY, GRID
from fig_hierarchical import STUDIES, LEG, MAX_DRAWS, hier_draws, load

TYPES = ['No wave\n(ρ < 0.5)', 'Short period\n(π_long < 0.5)', 'Long period\n(π_long ≥ 0.5)']
PPC_DRAWS = 40


def learner_type(theta):
    s = M.summaries(theta)
    return np.where(s[:, 1] < 0.5, 0, np.where(s[:, 0] < 0.5, 1, 2))


# share of draws below the truth, (N, D)
def quantile_rank(draws, truth):
    return np.array([(x < t).mean(0) for x, t in zip(draws, truth)])


def recovery(runs, out):
    truth = np.concatenate([r['truth'] for r in runs.values()])
    hier = [x for r in runs.values() for x in r['hier']]
    med = np.array([np.median(x, 0) for x in hier])
    lo = np.array([np.quantile(x, .05, 0) for x in hier])
    hi = np.array([np.quantile(x, .95, 0) for x in hier])
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.8))
    for d, ax in enumerate(axes.flat):
        t = truth[:, d]
        lim = [min(t.min(), lo[:, d].min()), max(t.max(), hi[:, d].max())]
        pad = 0.05 * (lim[1] - lim[0])
        lim = [lim[0] - pad, lim[1] + pad]
        ax.plot(lim, lim, color='black', lw=0.6)
        ax.vlines(t, lo[:, d], hi[:, d], color=HIER, lw=0.5, alpha=0.3)
        ax.scatter(t, med[:, d], s=5, color=HIER, zorder=3)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        r = np.corrcoef(t, med[:, d])[0, 1]
        cov = ((lo[:, d] <= t) & (t <= hi[:, d])).mean()
        ax.set_title(f'{M.RAW_LABELS[d]}\nr = {r:.2f}, coverage {cov:.0%}', loc='left', fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel('True value')
    for ax in axes[:, 0]:
        ax.set_ylabel('Posterior median (90% CI)')
    fig.suptitle(f'Partial pooling, {len(truth)} simulated participants from {len(runs)} studies. '
                 'Coverage: share of 90% CIs that contain the true value', x=0.01, ha='left', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'parameter_recovery.png'))
    plt.close(fig)


def calibration(runs, out):
    levels = np.linspace(0.05, 0.95, 19)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.plot([0, 1], [0, 1], color='black', lw=0.6)
    for name, color in [('nopool', GRAY), ('hier', HIER)]:
        u = np.concatenate([quantile_rank(r[name], r['truth']) for r in runs.values()])  # (N, D)
        cover = [(np.abs(u - 0.5) <= lv / 2).mean() for lv in levels]
        ax.plot(levels, cover, 'o-', ms=3, lw=1.2, color=color, label=LEG[name])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Credible interval level (central)')
    ax.set_ylabel('Share of true values inside the interval')
    ax.text(0.97, 0.03, f'All 10 parameters, {sum(len(r["truth"]) for r in runs.values())} participants\n'
            'Only partial pooling is expected on the diagonal:\nno-pooling fits use p0, not the population',
            ha='right', va='bottom', fontsize=6.5, color=GRAY)
    ax.legend(loc='upper left', fontsize=7)
    ax.grid(color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'ci_calibration.png'))
    plt.close(fig)


def confusion(runs, out):
    truth = np.concatenate([learner_type(r['truth']) for r in runs.values()])
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for ax, name in zip(axes, ['nopool', 'hier']):
        draws = [x[::max(1, len(x) // MAX_DRAWS)] for r in runs.values() for x in r[name]]
        call = np.array([np.bincount(learner_type(x), minlength=3).argmax() for x in draws])
        cm = np.array([[((truth == i) & (call == j)).sum() for j in range(3)] for i in range(3)])
        share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{cm[i, j]}\n{share[i, j]:.0%}', ha='center', va='center', fontsize=7.5,
                        color='white' if share[i, j] > 0.55 else 'black')
        ax.set_xticks(range(3), TYPES, fontsize=7)
        ax.set_yticks(range(3), [f'{t}\nn = {n}' for t, n in zip(TYPES, cm.sum(1))], fontsize=7)
        ax.set_xlabel('Inferred type (most probable under the posterior)')
        ax.set_title(f'{LEG[name]}: {np.trace(cm) / cm.sum():.0%} correct', loc='left')
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel('True type')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'learner_type_confusion.png'))
    plt.close(fig)


# click distance to the nearest opened cell, share of sliders at 50,
# mean |slider - 50| when moved, and clicks per position
def data_stats(d):
    cells, resp = d['cells'], d['pairs'][:, :, 2]
    near = np.mean([min(abs(c[j] - c[k]) for k in range(j)) for c in cells for j in range(1, len(c))])
    moved = resp[resp != 50]
    return np.array([near, (resp == 50).mean(), np.abs(moved - 50).mean() if len(moved) else np.nan]), np.bincount(cells.ravel(), minlength=M.N_CELLS)


def simulate_stats(args):
    theta, seed = args
    return data_stats(M.simulate(theta, np.random.default_rng(seed)))


def posterior_predictive(path, out, workers):
    d = H.load_result(path)
    people, truth, _ = H.simulate_study(len(d['true_theta']), int(d['seed']))
    if not np.allclose(truth, d['true_theta']):
        sys.exit(f'{path} does not match its seed')
    H.check_study(d, people, print)
    hier = hier_draws(d)
    rng = np.random.default_rng(0)
    jobs = [(hier[i, k], 10_000 * i + j) for i in range(len(people)) for j, k in enumerate(rng.choice(hier.shape[1], PPC_DRAWS, replace=False))]
    with Pool(workers) as pool:
        sims = pool.map(simulate_stats, jobs, chunksize=4)
    pred = np.array([s for s, _ in sims]).reshape(len(people), PPC_DRAWS, 3)
    pos_pred = np.array([p for _, p in sims]).reshape(len(people), PPC_DRAWS, M.N_CELLS).sum(0)  # (draws, cells), whole study
    obs = [data_stats(p) for p in people]
    obs_stats, obs_pos = np.array([s for s, _ in obs]), np.sum([p for _, p in obs], 0)

    names = ['Distance from each click to the\nnearest opened cell (cells)', 'Share of sliders left at 50', 'Mean distance of moved\nsliders from 50 (points)']
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    shares = []
    for k, (ax, nme) in enumerate(zip(axes, names)):
        lo, mid, hi = np.nanquantile(pred[:, :, k], [.05, .5, .95], 1)
        o = obs_stats[:, k]
        inside = (lo <= o) & (o <= hi)
        shares.append(float(np.mean(inside[~np.isnan(o)])))
        lim = [np.nanmin([lo.min(), np.nanmin(o)]), np.nanmax([hi.max(), np.nanmax(o)])]
        pad = 0.05 * (lim[1] - lim[0])
        lim = [lim[0] - pad, lim[1] + pad]
        ax.plot(lim, lim, color='black', lw=0.6)
        ax.vlines(o, lo, hi, color=HIER, lw=0.6, alpha=0.4)
        ax.scatter(o, mid, s=6, color=HIER, zorder=3)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(nme, loc='left')
        ax.set_xlabel('Observed')
        ax.text(0.97, 0.04, f'90% interval contains\nthe observed value: {shares[-1]:.0%}',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
    axes[0].set_ylabel('Predicted (median, 90% interval)')
    fig.suptitle(f'Posterior predictive check, {len(people)} simulated participants; '
                 f'{PPC_DRAWS} replicate datasets per participant', x=0.01, ha='left', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'posterior_predictive_participants.png'))
    plt.close(fig)

    total = obs_pos.sum()
    lo, hi = np.quantile(pos_pred / total, [.05, .95], 0)
    x = np.arange(1, M.N_CELLS + 1)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.bar(x, obs_pos / total, 0.75, color=NOPOOL, label='Observed')
    ax.fill_between(x, lo, hi, step='mid', color=HIER, alpha=0.25, lw=0)
    ax.step(x, np.median(pos_pred / total, 0), where='mid', color=HIER, lw=1.2, label='Predicted (median, 90% interval)')
    ax.set_xticks(x)
    ax.set_xlim(0.4, M.N_CELLS + 0.6)
    ax.set_xlabel('Tape position')
    ax.set_ylabel('Share of all clicks')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'posterior_predictive_click_positions.png'))
    plt.close(fig)
    print('ppc: share inside 90% interval', shares)


def main():
    ap = argparse.ArgumentParser(description='Model checks for the simulated studies.')
    ap.add_argument('prefix', help='reads PREFIX_n20.npz, PREFIX_n40_rep1.npz, PREFIX_n40_rep2.npz and PREFIX_n60.npz')
    ap.add_argument('out', help='folder for the figures')
    ap.add_argument('workers', nargs='?', type=int, default=8)
    args = ap.parse_args()
    prefix, out = args.prefix, args.out
    os.makedirs(out, exist_ok=True)
    runs = {k: load(prefix, k) for k, _ in STUDIES}
    recovery(runs, out)
    calibration(runs, out)
    confusion(runs, out)
    posterior_predictive(f'{prefix}_n60.npz', out, args.workers)


if __name__ == '__main__':
    main()
