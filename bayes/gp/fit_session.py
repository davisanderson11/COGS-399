"""fits one task session on its own under p0, for trying the task yourself

usage: python bayes/gp/fit_session.py SESSION.npz OUTDIR [WORKERS]
SESSION_PARTICLES sets particles per run (default 4000)
"""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
import batched as B
import smc as S
from plotstyle import plt, draw_tape, HIER, GRAY

PARTICLES = int(os.environ.get('SESSION_PARTICLES', 4000))


def prior_predictive_tapes(draws, out, rng, rows=6):
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for r, th in enumerate(draws[rng.choice(len(draws), rows, replace=False)]):
        w, ks, noise_var, *_ = B.kernels(th[None])
        k = ks[0, rng.choice(3, p=w[0] / w[0].sum())]
        chol = np.linalg.cholesky(k + noise_var[0] * np.eye(M.N_CELLS))
        y = np.clip(np.round(M.LEVEL_MEAN + chol @ rng.normal(size=M.N_CELLS)), 0, 10).astype(int)
        draw_tape(ax, y, r * 1.15)
    ax.set_xlim(-0.2, M.N_CELLS)
    ax.set_ylim(-(rows - 1) * 1.15 - 0.2, 1.0)
    ax.axis('off')
    ax.set_title('Tapes drawn from the fitted learner prior', loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'prior_predictive_tapes.png'))
    plt.close(fig)


def posterior_vs_prior(post, prior, out):
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.0))
    for ax, j in zip(axes, [0, 1, 2, 3]):
        # trim more of the long right tails
        lo, hi = np.quantile(np.concatenate([prior[:, j], post[:, j]]), [.005, .99])
        bins = np.linspace(lo, hi, 40)
        ax.hist(prior[:, j], bins, density=True, color=GRAY, alpha=0.45, label='Parameter prior p₀')
        ax.hist(post[:, j], bins, density=True, color=HIER, alpha=0.8, label='Posterior')
        ax.set_xlabel(M.SUMMARY_LABELS[M.SUMMARIES[j]], fontsize=8)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
    axes[0].legend(loc='upper right', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'posterior_vs_parameter_prior.png'))
    plt.close(fig)


def click_positions(cells, out):
    x = np.arange(1, M.N_CELLS + 1)
    fig, ax = plt.subplots(figsize=(5.0, 2.2))
    ax.bar(x, np.bincount(cells.ravel(), minlength=M.N_CELLS), color=GRAY, width=0.8, label='Any click')
    ax.bar(x, np.bincount(cells[:, 0], minlength=M.N_CELLS), color=HIER, width=0.8, label='First click')
    ax.set_xticks(x)
    ax.set_xlabel('Position on the tape')
    ax.set_ylabel(f'Clicks (of {len(cells)} tapes)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'click_positions.png'))
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding='utf-8')  # greek letters in labels
    ap = argparse.ArgumentParser(description='Fit one task session alone under p0.')
    ap.add_argument('session', help='npz from import_jspsych.py holding one session')
    ap.add_argument('out', help='folder for the report and figures')
    ap.add_argument('workers', nargs='?', type=int, default=16)
    args = ap.parse_args()
    with np.load(args.session) as f:
        d = dict(f)
    if len(d['cells']) != 1:
        sys.exit(f'{args.session} holds {len(d["cells"])} sessions, expected one')
    out = args.out
    os.makedirs(out, exist_ok=True)
    data = {k: d[k][0].astype(np.int64) for k in ('cells', 'vals', 'pairs')}
    t0 = time.time()
    with Pool(args.workers) as pool:
        B.POOL = pool
        draws, diag = S.fit_smc(data, np.random.default_rng(0), n=PARTICLES)
        B.POOL = None
    post = M.summaries(draws)
    rng = np.random.default_rng(1)
    prior = M.summaries(M.THETA_PRIOR_MEAN + M.THETA_PRIOR_SD * rng.normal(size=(20000, M.DIM)))
    sd_ratio = ((draws - M.THETA_PRIOR_MEAN) / M.THETA_PRIOR_SD).std(0)
    lines = [f'Session {d["session"][0]}: {len(data["cells"])} tapes, fitted alone under the parameter prior p0 '
             f'(no pooling), {PARTICLES} particles x {diag["runs"]} SMC runs, {time.time() - t0:.0f}s.', '',
             'Learner-prior summaries: posterior median [90% credible interval]   (90% interval under p0, i.e. before the data)']
    for j, name in enumerate(M.SUMMARIES):
        q = np.quantile(post[:, j], [.5, .05, .95])
        pq = np.quantile(prior[:, j], [.05, .95])
        lines.append(f'  {M.SUMMARY_LABELS[name]}: {q[0]:.3g} [{q[1]:.3g}, {q[2]:.3g}]   ({pq[0]:.3g} to {pq[1]:.3g})')
    lines += ['',
              f'Posterior probability that pi_long > 0.5 (most of the learner prior\'s periodic mass on periods longer than the tape): '
              f'{(post[:, 0] > 0.5).mean():.2f}. This is the analysis\'s certainty about the participant, not the participant\'s own belief.',
              '',
              'Diagnostics:',
              f'  split R-hat over the two SMC runs, max over parameters: {diag["split_rhat"].max():.3f} (want < 1.01-1.05)',
              f'  between-run difference in means, max: {diag["run_diff_sd"].max():.2f} posterior SD (want < 0.2)',
              '  posterior SD / parameter-prior SD per raw parameter (near 1 = the data say little; the "estimate" is then mostly p0):',
              '    ' + ', '.join(f'{n} {r:.2f}' for n, r in zip(M.NAMES, sd_ratio)),
              '',
              'Definitions:']
    lines += [f'  {M.SUMMARY_LABELS[n]}: {M.SUMMARY_GLOSS[n]}.' for n in M.SUMMARIES]
    with open(os.path.join(out, 'report.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    posterior_vs_prior(post, prior, out)
    prior_predictive_tapes(draws, out, rng)
    click_positions(data['cells'], out)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
