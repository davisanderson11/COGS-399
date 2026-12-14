"""hierarchical fit, theta_i ~ N(pop_mean, pop_sd^2), two-stage method (Lunn et al. 2013)

stage 1   each participant alone by smc, under p0 or a prior HIER_STAGE1_WIDTH times wider
stage 2   population by importance reweighting the stage 1 draws, then resample each participant
stage 1b  refit under half population, half stage 1 prior, then stage 2 again (HIER_REFITS rounds)

usage:
  python bayes/gp/hierarchical.py simulate N SEED OUT.npz [WORKERS]
  python bayes/gp/hierarchical.py resume SAVED.npz OUT.npz [WORKERS]
  python bayes/gp/hierarchical.py fit DATA.npz OUT.npz [WORKERS]
env: HIER_CHAINS, HIER_ITERS, HIER_STAGE1_PARTICLES, HIER_STAGE1_WIDTH, HIER_REFITS, GP_MOVES
"""
import csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M
import smc as S

CHAINS = int(os.environ.get('HIER_CHAINS', 8))
ITERS = int(os.environ.get('HIER_ITERS', 15000))
KEEP = 500                      # population draws kept per chain
SAVE_THIN = 5                   # theta_hier draws saved, every SAVE_THIN-th
STAGE1_PARTICLES = int(os.environ.get('HIER_STAGE1_PARTICLES', 2000))
STAGE1_WIDTH = float(os.environ.get('HIER_STAGE1_WIDTH', 2.0))
REFITS = int(os.environ.get('HIER_REFITS', 2))
PROPOSAL_INFLATION = 1.5        # stage 1b widens the fitted population by this
A0 = 2.0                        # pop_sd^2 ~ inverse-gamma(A0, B0)
B0 = (0.5 * M.THETA_PRIOR_SD) ** 2  # people spread about half a p0 sd


def settings():
    return dict(chains=CHAINS, iters=ITERS, burn=ITERS // 3, stage1_particles=STAGE1_PARTICLES, moves=S.MOVES,
                proposal_inflation=PROPOSAL_INFLATION, stage1_width=STAGE1_WIDTH, refits=REFITS, a0=A0, b0=B0.tolist(), n_tapes=M.N_TAPES)


# mixture of diagonal normals, parts = [(weight, mean, sd)]
class WorkingPrior:
    def __init__(self, parts):
        self.parts = parts

    def sample(self, n, rng):
        k = rng.choice(len(self.parts), size=n, p=[w for w, _, _ in self.parts])
        means = np.array([m for _, m, _ in self.parts])[k]
        sds = np.array([sd for _, _, sd in self.parts])[k]
        return means + sds * rng.normal(size=(n, M.DIM))

    def logpdf(self, x):
        x = np.atleast_2d(x)
        terms = [np.log(w) - 0.5 * (((x - m) / sd) ** 2).sum(-1) - np.log(sd).sum() for w, m, sd in self.parts]
        return np.logaddexp.reduce(terms, axis=0)


P0 = WorkingPrior([(1.0, M.THETA_PRIOR_MEAN, M.THETA_PRIOR_SD)])
STAGE1_PRIOR = P0 if STAGE1_WIDTH == 1 else WorkingPrior([(1.0, M.THETA_PRIOR_MEAN, STAGE1_WIDTH * M.THETA_PRIOR_SD)])


# resample draws made under prior so they follow target
def reweight(draws, prior, target, rng):
    lw = target.logpdf(draws) - prior.logpdf(draws)
    w = np.exp(lw - lw.max())
    return draws[rng.choice(len(draws), size=len(draws), p=w / w.sum())]


def fit_participant(d, seed, start=P0):
    draws, _ = S.fit_smc(d, np.random.default_rng(seed), n=STAGE1_PARTICLES, start=start)
    return draws


# log p(data | pop_mean, pop_sd) from draws made under working priors
class PopulationLikelihood:
    def __init__(self, X, starts):
        self.X = X
        self.n_people, self.n_draws, _ = X.shape
        flat = X.reshape(-1, M.DIM)
        self.flat, self.flat2 = flat, flat ** 2
        self.lp0 = np.concatenate([p.logpdf(x) for p, x in zip(starts, X)])  # each participant's working prior

    # (N, M, C), one column per chain
    def log_w(self, mean, sd):
        p = 1 / sd ** 2  # (C, D)
        quad = self.flat2 @ p.T - 2 * self.flat @ (mean * p).T + (mean ** 2 * p).sum(1)
        lw = -0.5 * quad - np.log(sd).sum(1) - self.lp0[:, None]
        return lw.reshape(self.n_people, self.n_draws, -1)

    def log_post(self, mean, log_sd):
        sd = np.exp(log_sd)
        lw = self.log_w(mean, sd)
        m = lw.max(1, keepdims=True)
        ll = (m[:, 0] + np.log(np.exp(lw - m).mean(1))).sum(0)  # (C,)
        prior_mean = -0.5 * (((mean - M.THETA_PRIOR_MEAN) / M.THETA_PRIOR_SD) ** 2).sum(1)
        prior_sd = (-2 * A0 * log_sd - B0 / sd ** 2).sum(1)  # inverse-gamma on pop_sd^2, in terms of log pop_sd
        return ll + prior_mean + prior_sd

    def ess(self, mean, sd):
        lw = self.log_w(mean[None], sd[None])[..., 0]
        w = np.exp(lw - lw.max(1, keepdims=True))
        return w.sum(1) ** 2 / (w ** 2).sum(1)


# returns partial pooling draws (S, C, N, D), pop_mean, pop_sd and ess
def stage2(draws, starts, rng, log=print, iters=ITERS):
    m = min(len(x) for x in draws)
    X = np.stack([x[rng.permutation(len(x))[:m]] for x in draws])
    L = PopulationLikelihood(X, starts)
    med = np.median(X, 1)  # (N, D)
    spread = np.maximum(med.std(0), 0.1 * M.THETA_PRIOR_SD)

    # spread the chains out so r-hat means something
    center = np.concatenate([med.mean(0), np.log(spread)])
    x = center + np.concatenate([spread, np.full(M.DIM, 0.5)]) * rng.normal(size=(CHAINS, 2 * M.DIM))
    split = lambda v: (v[:, :M.DIM], v[:, M.DIM:])
    lp = L.log_post(*split(x))
    chol, scale, accs, hist, keep = 0.05 * np.eye(2 * M.DIM), 2.38 / np.sqrt(2 * M.DIM), [], [], []
    burn = iters // 3
    every = max(1, (iters - burn) // KEEP)
    t0 = time.time()
    for it in range(iters):
        prop = x + scale * rng.normal(size=x.shape) @ chol.T
        lpp = L.log_post(*split(prop))
        ok = np.log(rng.random(CHAINS)) < np.where(np.isfinite(lpp), lpp - lp, -np.inf)
        x[ok], lp[ok] = prop[ok], lpp[ok]
        accs.append(ok.mean())
        if it < burn:
            hist.append(x.copy())
            if it % 200 == 199:  # adapt the proposal, aiming for ~25% acceptance
                h = np.concatenate(hist[len(hist) // 2:])
                chol = np.linalg.cholesky(np.cov(h.T) + 1e-8 * np.eye(2 * M.DIM))
                a = np.mean(accs[-200:])
                scale *= 0.8 if a < 0.15 else 1.25 if a > 0.35 else 1.0
        elif (it - burn) % every == 0:
            keep.append(x.copy())
        if it % 5000 == 0:
            log(f'  stage 2: iteration {it}/{iters}, {time.time() - t0:.0f}s, acceptance {np.mean(accs[-1000:]):.2f}')
    keep = np.array(keep)  # (S, C, 2D)
    pop_mean, pop_sd = keep[..., :M.DIM], np.exp(keep[..., M.DIM:])
    th = np.empty((len(keep), CHAINS, L.n_people, M.DIM))
    for s in range(len(keep)):
        lw = L.log_w(pop_mean[s], pop_sd[s])  # (N, M, C)
        w = np.exp(lw - lw.max(1, keepdims=True))
        cw = np.cumsum(w / w.sum(1, keepdims=True), 1)
        u = rng.random((L.n_people, 1, CHAINS))
        idx = np.minimum((cw < u).sum(1), L.n_draws - 1)  # (N, C)
        th[s] = X[np.arange(L.n_people)[:, None], idx].transpose(1, 0, 2)
    ess = L.ess(pop_mean.reshape(-1, M.DIM).mean(0), pop_sd.reshape(-1, M.DIM).mean(0))
    log(f'stage 2 done in {time.time() - t0:.0f}s, acceptance {np.mean(accs[burn:]):.2f}; importance ESS per participant '
        f'(of {L.n_draws} draws, at the posterior-mean population): min {ess.min():.0f}, median {np.median(ess):.0f}')
    return th, pop_mean, pop_sd, ess


def stage1(people, workers, seed=0, log=print, starts=None, label='stage 1'):
    t0 = time.time()
    starts = starts or [P0] * len(people)
    with Pool(workers) as pool:
        draws = pool.starmap(fit_participant, [(d, seed * 1000 + 100 + i, p) for i, (d, p) in enumerate(zip(people, starts))])
    log(f'{label}: fits for {len(people)} participants in {time.time() - t0:.0f}s')
    return draws


# half the widened population, half the stage 1 prior
def working_prior(pop_mean, pop_sd, base=P0):
    m = pop_mean.reshape(-1, M.DIM).mean(0)
    s = np.sqrt((pop_sd.reshape(-1, M.DIM) ** 2).mean(0) + pop_mean.reshape(-1, M.DIM).var(0)) * PROPOSAL_INFLATION
    return WorkingPrior([(0.5, m, s)] + [(0.5 * w, mu, sd) for w, mu, sd in base.parts])


# non-final rounds of stage 2 are shorter
def round_iters(last):
    return ITERS if last else ITERS // 3


def two_stage_fit(people, workers, seed, log, first=None, nopool=None):
    if first is None:
        first = stage1(people, workers, seed, log, [STAGE1_PRIOR] * len(people), f'stage 1 (prior width {STAGE1_WIDTH:g} x p0)')
    if nopool is None:
        rng = np.random.default_rng(seed + 999)
        nopool = first if STAGE1_PRIOR is P0 else [reweight(x, STAGE1_PRIOR, P0, rng) for x in first]
    log('stage 2 on stage-1 draws')
    th, pop_mean, pop_sd, ess = stage2(first, [STAGE1_PRIOR] * len(first), np.random.default_rng(seed), log,
                                       iters=round_iters(REFITS == 0))
    refit = first
    for r in range(1, REFITS + 1):
        start = working_prior(pop_mean, pop_sd, STAGE1_PRIOR)
        refit = stage1(people, workers, seed + 2 * r - 1, log, [start] * len(people), f'stage 1b, round {r}')
        log(f'stage 2 on stage-1b draws, round {r}')
        th, pop_mean, pop_sd, ess = stage2(refit, [start] * len(people), np.random.default_rng(seed + 2 * r), log,
                                           iters=round_iters(r == REFITS))
    return dict(theta_hier=th, pop_mean=pop_mean, pop_sd=pop_sd, theta_nopool=nopool, theta_stage1=first, theta_stage1b=refit, ess=ess)


# split r-hat, x is (S, C, ...)
def rhat(x):
    s = len(x) // 2
    return S.split_rhat(np.concatenate([x[:s], x[s:2 * s]], 1).swapaxes(0, 1))


def ci_contains(draws, truth, level=0.9):
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, a, 0), np.quantile(draws, 1 - a, 0)
    return (lo <= truth) & (truth <= hi)


def report(fit, log, truth=None, pop=None):
    th = fit['theta_hier']
    flat = th.reshape(-1, *th.shape[2:])  # (S*C, N, D)
    log(f'split R-hat over stage-2 chains: participants max {rhat(th).max():.3f}, pop_mean max {rhat(fit["pop_mean"]).max():.3f}, '
        f'pop_sd max {rhat(fit["pop_sd"]).max():.3f} (population sampler only; see importance ESS above)')
    if truth is None:
        return
    nopool = fit['theta_nopool']
    z = lambda x: (x - M.THETA_PRIOR_MEAN) / M.THETA_PRIOR_SD
    c_h = ci_contains(flat, truth).mean(0)
    c_n = np.mean([ci_contains(x, t) for x, t in zip(nopool, truth)], 0)
    r_h = (z(flat).std(0)).mean(0)
    r_n = np.mean([z(x).std(0) for x in nopool], 0)
    e_h = np.sqrt(((z(np.median(flat, 0)) - z(truth)) ** 2).mean(0))
    e_n = np.sqrt(((z(np.array([np.median(x, 0) for x in nopool])) - z(truth)) ** 2).mean(0))
    md, sd = fit['pop_mean'].reshape(-1, M.DIM), fit['pop_sd'].reshape(-1, M.DIM)
    log('per parameter, partial pooling vs no pooling: 90% CI coverage | posterior SD / parameter-prior SD | RMSE of posterior median (parameter-prior SDs)')
    for d, nme in enumerate(M.NAMES):
        log(f'    {nme:15} {c_h[d]:.2f} vs {c_n[d]:.2f} | {r_h[d]:.2f} vs {r_n[d]:.2f} | {e_h[d]:.2f} vs {e_n[d]:.2f}   '
            f'pop_mean true {pop[0][d]:+.2f}, 90% CI [{np.quantile(md[:, d], .05):+.2f}, {np.quantile(md[:, d], .95):+.2f}]; '
            f'pop_sd true {pop[1][d]:.2f}, 90% CI [{np.quantile(sd[:, d], .05):.2f}, {np.quantile(sd[:, d], .95):.2f}]')
    log(f'overall 90% CI coverage: partial pooling {c_h.mean():.2f}, no pooling {c_n.mean():.2f} (no pooling is not expected to be nominal: '
        f'its p0 is not the population); pop_mean covered {ci_contains(md, pop[0]).sum()}/{M.DIM}, pop_sd {ci_contains(sd, pop[1]).sum()}/{M.DIM}')
    pi_long = lambda t: M.summaries(t)[:, 0]
    thin = lambda x: x[::max(1, len(x) // 400)]
    true_pi = pi_long(truth)
    clear = M.is_clear(true_pi)
    if clear.any():
        sub = thin(flat)
        pp_h = np.array([(pi_long(sub[:, i]) > 0.5).mean() for i in np.where(clear)[0]])
        pp_n = np.array([(pi_long(thin(nopool[i])) > 0.5).mean() for i in np.where(clear)[0]])
        acc = lambda p: ((p > 0.5) == (true_pi[clear] > M.CLEAR[1])).mean()
        log(f'long vs short classification (participants with true pi_long < {M.CLEAR[0]} or > {M.CLEAR[1]}, n = {clear.sum()}; '
            f'call = posterior P(pi_long > 0.5) > 0.5): accuracy {acc(pp_h):.2f} partial pooling, {acc(pp_n):.2f} no pooling')


# one row per participant, partial pooling medians and 90% cis
def write_table(path, fit, sessions, participants):
    th = fit['theta_hier'].reshape(-1, *fit['theta_hier'].shape[2:])  # (S, N, D)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['session', 'participant'] + [f'{s}_{q}' for s in M.SUMMARIES for q in ('median', 'ci05', 'ci95')]
                   + ['pp_pi_long_gt_half', 'importance_ess'])
        for i, (sid, pid) in enumerate(zip(sessions, participants)):
            s = M.summaries(th[:, i])
            q = np.quantile(s, [.5, .05, .95], 0)
            w.writerow([sid, pid] + [f'{q[k, j]:.4g}' for j in range(len(M.SUMMARIES)) for k in range(3)]
                       + [f'{(s[:, 0] > 0.5).mean():.3f}', f'{fit["ess"][i]:.0f}'])


def simulate_study(n, seed):
    rng = np.random.default_rng(seed)
    pop_mean = M.sample_prior(rng)
    pop_sd = np.sqrt(B0 / rng.gamma(A0, 1.0, size=M.DIM))  # same hyperprior as the fit
    truth = pop_mean + pop_sd * rng.normal(size=(n, M.DIM))
    people = [M.simulate(t, np.random.default_rng([seed, i])) for i, t in enumerate(truth)]
    return people, truth, (pop_mean, pop_sd)


def study_data(people):
    return {k: np.array([p[k] for p in people]) for k in ('cells', 'vals', 'pairs')}


# catches a model change since the study was simulated
def check_study(d, people, log):
    if 'cells' not in d:
        log('note: no data saved with this study, using regenerated data')
        return
    now = study_data(people)
    if not all(np.array_equal(d[k], now[k]) for k in now):
        raise ValueError('regenerated data differ from the saved study, the model changed since it was simulated')


def stack(draws):
    m = min(len(x) for x in draws)
    return np.array([x[:m] for x in draws])


def load_result(path):
    return dict(np.load(path))


def save(out, fit, **extra):
    if fit['theta_stage1'] is not fit['theta_nopool']:
        extra['theta_stage1'] = stack(fit['theta_stage1'])
    np.savez_compressed(out, theta_nopool=stack(fit['theta_nopool']), theta_stage1b=stack(fit['theta_stage1b']),
                        theta_hier=fit['theta_hier'][::SAVE_THIN].astype(np.float32), pop_mean=fit['pop_mean'], pop_sd=fit['pop_sd'],
                        ess=fit['ess'], names=np.array(M.NAMES), settings=json.dumps(settings()), **extra)


def main():
    cmd = sys.argv[1]
    log = lambda text: print(text, flush=True)
    nargs = 5 if cmd == 'simulate' else 4
    workers = int(sys.argv[nargs]) if len(sys.argv) > nargs else int(os.environ.get('SLURM_CPUS_PER_TASK', 8))
    if cmd == 'simulate':
        n, seed, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        people, truth, pop = simulate_study(n, seed)
        study = dict(true_theta=truth, true_pop_mean=pop[0], true_pop_sd=pop[1], seed=seed, **study_data(people))
        log(f'simulated study: {n} participants, {M.N_TAPES} tapes each, seed {seed}; settings {settings()}')
        first = stage1(people, workers, seed, log, [STAGE1_PRIOR] * n, f'stage 1 (prior width {STAGE1_WIDTH:g} x p0)')
        np.savez_compressed(out, theta_stage1=stack(first), settings=json.dumps(settings()), **study)
        fit = two_stage_fit(people, workers, seed, log, first=first)
        report(fit, log, truth, pop)
        save(out, fit, **study)
    elif cmd == 'resume':
        path, out = sys.argv[2], sys.argv[3]
        dd = load_result(path)
        seed, n = int(dd['seed']), len(dd['true_theta'])
        people, truth, pop = simulate_study(n, seed)
        if not np.allclose(truth, dd['true_theta']):
            sys.exit(f'{path} does not match its seed')
        check_study(dd, people, log)
        study = dict(true_theta=truth, true_pop_mean=pop[0], true_pop_sd=pop[1], seed=seed, **study_data(people))
        saved_width = json.loads(str(dd['settings'])).get('stage1_width', 1.0) if 'settings' in dd else 1.0
        log(f'simulated study: {n} participants, {M.N_TAPES} tapes each, seed {seed}, from {path} '
            f'(stage 1 width {saved_width:g}); settings {settings()}')
        if saved_width == STAGE1_WIDTH:
            first = list(dd['theta_stage1'] if 'theta_stage1' in dd else dd['theta_nopool'])
            fit = two_stage_fit(people, workers, seed, log, first=first)
        elif saved_width == 1:
            # saved p0 fits stay as the no pooling comparison
            saved = list(dd['theta_nopool'])
            first = stage1(people, workers, seed + 500, log, [STAGE1_PRIOR] * n, f'stage 1 (prior width {STAGE1_WIDTH:g} x p0)')
            np.savez_compressed(out, theta_stage1=stack(first), theta_nopool=stack(saved), settings=json.dumps(settings()), **study)
            fit = two_stage_fit(people, workers, seed, log, first=first, nopool=saved)
        else:
            sys.exit(f'{path} has stage 1 at width {saved_width:g}, set HIER_STAGE1_WIDTH={saved_width:g} to reuse it')
        report(fit, log, truth, pop)
        save(out, fit, **study)
    elif cmd == 'fit':
        data_path, out = sys.argv[2], sys.argv[3]
        dd = np.load(data_path)
        people = [dict(cells=dd['cells'][i], vals=dd['vals'][i], pairs=dd['pairs'][i]) for i in range(len(dd['cells']))]
        log(f'{len(people)} participants from {data_path}; settings {settings()}')
        fit = two_stage_fit(people, workers, 0, log)
        report(fit, log)
        save(out, fit, session=dd['session'], participant=dd['participant'])
        write_table(os.path.splitext(out)[0] + '.csv', fit, dd['session'], dd['participant'])
    else:
        sys.exit(__doc__)
    log('FINISHED')


if __name__ == '__main__':
    main()
