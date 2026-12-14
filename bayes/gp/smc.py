"""per-participant posterior by tempered smc

the likelihood power goes from 0 to 1 keeping relative ess at 0.8, with random walk
metropolis moves after each resample. fit_smc pools two independent runs
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
import batched as B

MOVES = int(os.environ.get('GP_MOVES', 3))
MIN_SWEEPS, MAX_SWEEPS = 3, 40


# start is an optional working prior with sample() and logpdf(), p0 by default
def smc(data, rng, n=2000, moves=MOVES, target_ess=0.8, start=None):
    if start is None:
        th, lprior = M.sample_prior(rng, n), M.log_theta_prior
    else:
        th, lprior = start.sample(n, rng), start.logpdf
    ll = B.loglik_safe(th, data)
    phi, steps, accs, scale = 0.0, 0, [], 0.5
    while phi < 1.0:
        finite_ll = np.where(np.isfinite(ll), ll, -1e300)

        # unnormalised weights for raising the power from phi to p
        def tempered_w(p):
            lw = (p - phi) * finite_ll
            return np.exp(lw - lw.max())

        def rel_ess(p):
            w = tempered_w(p)
            return w.sum() ** 2 / (w ** 2).sum() / n

        if rel_ess(1.0) >= target_ess:
            nxt = 1.0
        else:
            lo, hi = phi, 1.0
            for _ in range(50):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if rel_ess(mid) >= target_ess else (lo, mid)
            nxt = max(lo, phi + 1e-6)
        w = tempered_w(nxt)
        w /= w.sum()
        u = (rng.random() + np.arange(n)) / n  # systematic resampling
        keep = np.minimum(np.searchsorted(np.cumsum(w), u), n - 1)
        th, ll = th[keep], ll[keep]
        phi = nxt
        steps += 1
        cov = np.cov(th.T) + 1e-9 * np.eye(M.DIM)
        chol = np.linalg.cholesky(cov * (2.38 ** 2 / M.DIM))
        # keep sweeping until each particle has moved ~moves times on average
        moved, sweeps = 0.0, 0
        while sweeps < MAX_SWEEPS and (sweeps < MIN_SWEEPS or moved < moves):
            prop = th + scale * rng.normal(size=th.shape) @ chol.T
            llp = B.loglik_safe(prop, data)
            a = lprior(prop) + phi * llp - lprior(th) - phi * ll
            ok = np.log(rng.random(n)) < np.where(np.isfinite(a), a, -np.inf)
            th[ok], ll[ok] = prop[ok], llp[ok]
            accs.append(ok.mean())
            moved += ok.mean()
            sweeps += 1
            scale *= 0.7 if ok.mean() < 0.15 else 1.3 if ok.mean() > 0.4 else 1.0
    return th, steps, float(np.mean(accs))


# split r-hat, seqs is (sequences, draws, ...)
def split_rhat(seqs):
    m = seqs.shape[1]
    within = seqs.var(1, ddof=1).mean(0)
    between = m * seqs.mean(1).var(0, ddof=1)
    return np.sqrt(((m - 1) / m * within + between / m) / (within + 1e-300))


def fit_smc(data, rng, n=2000, runs=2, start=None, moves=MOVES):
    res = [smc(data, rng, n, moves=moves, start=start) for _ in range(runs)]
    draws = np.concatenate([r[0] for r in res])
    parts = np.array([np.array_split(r[0], 2) for r in res]).reshape(2 * runs, -1, M.DIM)
    run_means = np.array([r[0].mean(0) for r in res])
    run_diff_sd = np.ptp(run_means, 0) / np.sqrt(draws.var(0) + 1e-12)
    return draws, dict(split_rhat=split_rhat(parts), run_diff_sd=run_diff_sd, n_particles=n, runs=runs, moves=moves,
                       steps=[r[1] for r in res], acceptance=[r[2] for r in res])
