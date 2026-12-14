"""idealised learners on random tapes, each sure of one prior component

usage: python bayes/gp/fig_learners.py OUTDIR
"""
import argparse, os, sys
import numpy as np
from scipy.special import softmax
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
from plotstyle import plt, HIER

N = M.N_CELLS
X = np.arange(1, N + 1)
Z50 = 0.67  # half-width of a 50% normal band
LEARNERS = {'short': ('Short-period prior', '#d17a22'), 'long': ('Long-period prior', HIER), 'constant': ('Constant-only prior', '#6b6b6b')}
IDX = {n: k for k, n in enumerate(M.NAMES)}


def learner(kind):
    th = M.THETA_PRIOR_MEAN.copy()
    th[IDX['log_sigma_f']], th[IDX['log_k']], th[IDX['log_beta']] = 1.0, np.log(1.0), np.log(40.0)
    # median periods about 6 and 40 cells
    th[IDX['isp_mu1']], th[IDX['log_delta']], th[IDX['log_s']] = 0.75, np.log(np.log(20) - M.softplus(0.75)), np.log(0.15)
    p = M.unpack(th)
    p['weights'] = {'constant': np.array([1.0, 0, 0]), 'short': np.array([0, 1.0, 0]), 'long': np.array([0, 0, 1.0])}[kind]
    return p


def predict(p, ks, seen, y):
    b = M.Beliefs(ks, p['weights'], p['noise_var'], seen, y, full=False)
    mean = b.resp @ b.mu
    var = b.resp @ b.cov + b.resp @ b.mu ** 2 - mean ** 2
    return mean, np.sqrt(np.maximum(var, 0)), b


def click(p, b, seen, rng):
    u = p['beta'] * b.eig()
    u[seen] = -np.inf
    return int(rng.choice(N, p=softmax(u)))


def same_tape(out, tape, seen):
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for kind, (label, color) in LEARNERS.items():
        p = learner(kind)
        m, s, _ = predict(p, M.kernels(p), seen, tape[seen].astype(float))
        ax.plot(X, m, color=color, lw=1.6, label=label)
        ax.fill_between(X, m - Z50 * s, m + Z50 * s, color=color, alpha=0.12, lw=0)
    ax.scatter(np.array(seen) + 1, tape[seen], color='black', s=22, zorder=5, label='Opened cells')
    ax.set_xticks(X)
    ax.set_ylim(-3, 13)
    ax.set_yticks([0, 5, 10])
    ax.set_xlabel('Position on the tape')
    ax.set_ylabel('Predicted value\n(posterior mean, 50% band)')
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'learners_predictions_same_tape.png'))
    plt.close(fig)


def click_by_click(out, tape, rng):
    steps = [1, 2, 4, 8]
    fig, axes = plt.subplots(2, len(steps), figsize=(7.0, 3.4), sharex=True, sharey=True)
    for row, kind in enumerate(['short', 'long']):
        p = learner(kind)
        ks = M.kernels(p)
        seen, y = [], []
        label, color = LEARNERS[kind]
        for j in range(max(steps)):
            _, _, b = predict(p, ks, seen, y)
            c = click(p, b, seen, rng)
            seen.append(c)
            y.append(float(tape[c]))
            if j + 1 in steps:
                ax = axes[row, steps.index(j + 1)]
                m, s, _ = predict(p, ks, seen, y)
                ax.plot(X, m, color=color, lw=1.4)
                ax.fill_between(X, m - Z50 * s, m + Z50 * s, color=color, alpha=0.15, lw=0)
                ax.scatter(np.array(seen) + 1, y, color='black', s=10, zorder=5)
                if row == 0:
                    ax.set_title(f'After {j + 1} click{"s" if j else ""}', loc='left')
        axes[row, 0].set_ylabel(f'{label}\npredicted value')
    for ax in axes.ravel():
        ax.set_ylim(-3, 13)
        ax.set_yticks([0, 5, 10])
        ax.set_xticks([1, 5, 10, 15, 20])
    for ax in axes[1]:
        ax.set_xlabel('Position')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'learners_click_by_click.png'))
    plt.close(fig)


def run_tapes(kind, rng, tapes=400):
    p = learner(kind)
    ks = M.kernels(p)
    gaps, far, conf = [], [], []
    for _ in range(tapes):
        tape = rng.integers(0, M.N_VALUES, N)
        seen, y = [], []
        for _ in range(M.N_CLICKS):
            b = M.Beliefs(ks, p['weights'], p['noise_var'], seen, y, full=False)
            c = click(p, b, seen, rng)
            if seen:
                gaps.append(np.min(np.abs(np.array(seen) - c)))
            seen.append(c)
            y.append(float(tape[c]))
        b = M.Beliefs(ks, p['weights'], p['noise_var'], seen, y)
        rest = rng.permutation([i for i in range(N) if i not in seen])[:2 * M.N_PAIRS]
        for a, bb in rest.reshape(M.N_PAIRS, 2):
            far.append(max(np.min(np.abs(np.array(seen) - a)), np.min(np.abs(np.array(seen) - bb))))
            conf.append(abs(2 * b.p_a_higher(int(a), int(bb)) - 1))
    return np.array(gaps), np.array(far), np.array(conf)


def clicks_and_sliders(out, rng):
    res = {kind: run_tapes(kind, rng) for kind in LEARNERS}
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    width = 0.27
    for i, (kind, (label, color)) in enumerate(LEARNERS.items()):
        gaps = res[kind][0]
        ax.bar(np.arange(1, 8) + (i - 1) * width, np.bincount(gaps, minlength=8)[1:8] / len(gaps), width, color=color, label=label)
    ax.set_xticks(np.arange(1, 8))
    ax.set_xlabel('Distance from a new click to the nearest opened cell (cells)')
    ax.set_ylabel('Share of clicks 2 to 8')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'learners_click_distance.png'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for kind, (label, color) in LEARNERS.items():
        _, far, conf = res[kind]
        ds = np.arange(1, 5)
        mean = [conf[far == d].mean() if (far == d).sum() >= 100 else np.nan for d in ds]  # skip distances with few pairs
        ax.plot(ds, mean, marker='o', ms=4, color=color, label=label)
    ax.set_xticks(np.arange(1, 5))
    ax.set_ylim(0, 1)
    ax.set_xlabel('Distance from the farther of A and B to the nearest opened cell')
    ax.set_ylabel('Slider confidence |2 P(A > B) − 1|')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'learners_slider_confidence.png'))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Idealised learner figures.')
    ap.add_argument('out', help='folder for the figures')
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(3)
    tape = rng.integers(0, M.N_VALUES, N)
    same_tape(out, tape, [2, 6, 11, 16])
    click_by_click(out, tape, np.random.default_rng(4))
    clicks_and_sliders(out, np.random.default_rng(5))
    print('figures written to', out)


if __name__ == '__main__':
    main()
