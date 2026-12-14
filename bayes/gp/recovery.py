"""parameter recovery and sbc for the single-participant fit

usage: python bayes/gp/recovery.py OUT.npz N_PARTICIPANTS [WORKERS]
env: GP_TAPES, GP_PARTICLES, GP_MOVES
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.stats import kstest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
import smc as S

TAPES = int(os.environ.get('GP_TAPES', M.N_TAPES))
PARTICLES = int(os.environ.get('GP_PARTICLES', 2000))


def one(i):
    rng = np.random.default_rng(1000 + i)
    truth = M.sample_prior(rng)
    data = M.simulate(truth, rng, tapes=TAPES)
    t0 = time.time()
    draws, diag = S.fit_smc(data, np.random.default_rng(5000 + i), n=PARTICLES)
    return i, truth, draws, diag, time.time() - t0


def main():
    out, n = sys.argv[1], int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(one, range(n)):
            res.append(r)
            print(f'{len(res)}/{n} participants, {time.time() - t0:.0f}s (last fit {r[4]:.0f}s, max between-run difference {r[3]["run_diff_sd"].max():.2f} SD)', flush=True)
    res.sort(key=lambda r: r[0])
    truth = np.array([r[1] for r in res])
    draws = np.array([r[2] for r in res])
    diff = np.array([r[3]['run_diff_sd'] for r in res])
    rhat = np.array([r[3]['split_rhat'] for r in res])
    diag = res[0][3]
    settings = dict(n_tapes=TAPES, n_particles=diag['n_particles'], runs=diag['runs'], moves=diag['moves'])
    np.savez_compressed(out, true_theta=truth, draws=draws, run_diff_sd=diff, split_rhat=rhat, names=np.array(M.NAMES), settings=json.dumps(settings))
    z = (draws - M.THETA_PRIOR_MEAN) / M.THETA_PRIOR_SD
    tz = (truth - M.THETA_PRIOR_MEAN) / M.THETA_PRIOR_SD
    rank = (z < tz[:, None, :]).mean(1)
    cover = np.mean((np.quantile(z, .05, 1) <= tz) & (tz <= np.quantile(z, .95, 1)), 0)
    print(f'\n{n} simulated participants, {TAPES} tapes each, {draws.shape[1]} draws each, {time.time() - t0:.0f}s; settings {settings}')
    print('raw parameters: 90% CI coverage | mean SBC rank (95% CI), KS p vs uniform | posterior SD / parameter-prior SD | median between-run difference (SD) | max split R-hat')
    ks = [kstest(rank[:, d], 'uniform').pvalue for d in range(M.DIM)]
    for d, name in enumerate(M.NAMES):
        print(f'    {name:15} {cover[d]:.2f} | {rank[:, d].mean():.3f} ({1.96 * rank[:, d].std() / np.sqrt(n):.3f}), {ks[d]:.2f} | '
              f'{z[:, :, d].std(1).mean():.2f} | {np.median(diff[:, d]):.3f} | {rhat[:, d].max():.3f}')
    sm = np.array([M.summaries(x) for x in draws])
    st = M.summaries(truth)
    prior_sm = M.summaries(M.sample_prior(np.random.default_rng(0), 20000))
    print('summaries: 90% CI coverage | median 90% CI width (90% interval under p0)')
    for j, name in enumerate(M.SUMMARIES):
        lo, hi = np.quantile(sm[:, :, j], .05, 1), np.quantile(sm[:, :, j], .95, 1)
        pw = np.diff(np.quantile(prior_sm[:, j], [.05, .95]))[0]
        print(f'    {name:15} {np.mean((lo <= st[:, j]) & (st[:, j] <= hi)):.2f} | {np.median(hi - lo):.3g} ({pw:.3g})')
    pp = (sm[:, :, 0] > 0.5).mean(1)
    clear = M.is_clear(st[:, 0])
    print(f'long vs short classification (true pi_long < {M.CLEAR[0]} or > {M.CLEAR[1]}, n = {clear.sum()}; call = posterior P(pi_long > 0.5) > 0.5): '
          f'accuracy {np.mean((pp[clear] > 0.5) == (st[clear, 0] > 0.5)):.2f}; mean P(pi_long > 0.5) {pp[clear & (st[:, 0] > 0.5)].mean():.2f} '
          f'for long, {pp[clear & (st[:, 0] < 0.5)].mean():.2f} for short')
    print(f'parameter fits whose two SMC runs differ by over 0.2 posterior SD: {np.mean(diff > 0.2):.3f}')
    print('FINISHED')


if __name__ == '__main__':
    main()
