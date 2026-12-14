"""fits people simulated by the old particle-filter learner with this model

usage: python bayes/gp/cross_model.py STUDY.npz OUT.npz [WORKERS]
"""
import os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M
import smc as S


# comparable quantities from the old particle learner's parameters
def particle_truth(x):
    w, low, high, spread = M.sigmoid(x[:, 0]), x[:, 1], x[:, 1] + np.exp(x[:, 2]), np.exp(x[:, 3])
    return dict(pi_long=M.long_mass(w, low, high, spread), rho=M.sigmoid(x[:, 8]), amplitude=np.exp(x[:, 4]), k=np.exp(x[:, 9]),
                beta=np.exp(x[:, 10]), sigma_r=np.exp(x[:, 12]), lambda50=M.sigmoid(x[:, 13]))


def one(job):
    i, d = job
    if (d['cells'] < 0).any():
        raise ValueError(f'expects all {M.N_CLICKS} clicks on every tape')
    t0 = time.time()
    draws, diag = S.fit_smc(d, np.random.default_rng(7000 + i), n=int(os.environ.get('GP_PARTICLES', 2000)))
    return i, draws, diag['run_diff_sd'], time.time() - t0


def main():
    study, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
    data = dict(np.load(study))
    n = len(data['cells'])
    people = [dict(cells=data['cells'][i], vals=data['vals'][i], pairs=data['pairs'][i]) for i in range(n)]
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(one, enumerate(people)):
            res.append(r)
            print(f'{len(res)}/{n} participants, {time.time() - t0:.0f}s (max between-run difference {r[2].max():.2f} SD)', flush=True)
    res.sort(key=lambda r: r[0])
    draws = np.array([r[1] for r in res])
    diff = np.array([r[2] for r in res])
    np.savez_compressed(out, draws=draws, run_diff_sd=diff, names=np.array(M.NAMES))
    sm = np.array([M.summaries(x) for x in draws])
    lo, mid, hi = (np.quantile(sm, q, 1) for q in (.05, .5, .95))
    print(f'\n{n} participants fitted in {time.time() - t0:.0f}s; parameter fits whose SMC runs differ by over 0.2 posterior SD: {np.mean(diff > 0.2):.3f}')
    print('median 90% CI width per summary: ' + ', '.join(f'{s} {np.median(hi[:, j] - lo[:, j]):.3g}' for j, s in enumerate(M.SUMMARIES)))
    if 'theta' not in data:
        print('FINISHED')
        return
    true = particle_truth(data['theta'])
    col = M.SUMMARIES.index
    checks = [('pi_long', true['pi_long']), ('rho', true['rho']), ('sigma_eps', 1 / np.sqrt(2 * true['k'])),
              ('sigma_r', true['sigma_r']), ('lambda50', true['lambda50'])]
    print('particle-model truth vs fit: 90% CI coverage | share of posterior medians above truth | correlation of median with truth')
    for name, t in checks:
        j = col(name)
        cover = np.mean((lo[:, j] <= t) & (t <= hi[:, j]))
        print(f'    {name:10} {cover:.2f} | {np.mean(mid[:, j] > t):.2f} | {np.corrcoef(mid[:, j], t)[0, 1]:.2f}')
    # info gain is in bits there and nats here
    print(f'    beta       rank correlation {spearmanr(mid[:, col("beta")], true["beta"]).statistic:.2f} (different click utilities)')
    print(f'    sigma_f    correlation {np.corrcoef(np.log(mid[:, col("sigma_f")]), np.log(true["amplitude"]))[0, 1]:.2f} (log scale, different units)')
    if 'kind' in data:
        kind = data['kind'].astype(str)
        pp = (sm[:, :, col('pi_long')] > 0.5).mean(1)
        for k in np.unique(kind):
            print(f'    kind {k:12} mean posterior P(pi_long > 0.5) {pp[kind == k].mean():.2f}')
        clear = np.isin(kind, ['long_waves', 'short_waves'])
        print(f'    long vs short classification accuracy {np.mean((pp[clear] > 0.5) == (kind[clear] == "long_waves")):.2f} (long_waves and short_waves participants)')
    print('FINISHED')


if __name__ == '__main__':
    main()
