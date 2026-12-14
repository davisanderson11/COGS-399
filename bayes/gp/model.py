"""learner model for the tape task and its exact likelihood

the learner prior is a mixture of three gps over the cells:
  constant    one level plus noise              weight 1 - rho
  periodic 1  log(P/2) ~ N(mu1, s^2)            weight rho * w
  periodic 2  log(P/2) ~ N(mu1 + delta, s^2)    weight rho * (1 - w)
clicks are softmax(beta * expected info gain), sliders are N(100 P(A > B), sigma_r)
mixed with leaving it at 50. parameters are in bayes/README.md
"""
import numpy as np
from scipy.special import ndtr, log_ndtr, logsumexp

N_CELLS, N_CLICKS, N_PAIRS, N_TAPES = 20, 8, 3, 10
N_VALUES = 11  # cell values 0..10, as in config.js
NAMES = ['logit_rho', 'logit_w', 'isp_mu1', 'log_delta', 'log_s', 'log_sigma_f', 'log_k', 'log_beta', 'log_sigma_r', 'logit_lambda50']
DIM = len(NAMES)
# p0, independent normals on the raw scale (the analysis prior, not the learner prior)
THETA_PRIOR_MEAN = np.array([0.0, 0.0, 1.0, 0.5, -0.5, 1.0, np.log(0.3), np.log(40.0), np.log(12.0), -1.7])
THETA_PRIOR_SD = np.array([2.0, 2.0, 1.5, 1.0, 0.7, 0.8, 1.0, 1.5, 0.5, 1.2])
LEVEL_MEAN, LEVEL_SD = 5.0, 2.5
X = np.arange(N_CELLS)
DIST = np.abs(X[:, None] - X[None, :])
LOG_HALF_TAPE = np.log(N_CELLS / 2)  # log(P/2) for a wave as long as the tape


def softplus(x):
    return np.logaddexp(0.0, x)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def unpack(theta):
    rho, w = sigmoid(theta[0]), sigmoid(theta[1])
    mu1 = softplus(theta[2])  # median period of at least 2 cells, shorter waves alias onto longer ones
    mu2 = mu1 + np.exp(theta[3])
    return dict(weights=np.array([1 - rho, rho * w, rho * (1 - w)]), mu=(mu1, mu2), s=np.exp(theta[4]),
                sigma_f=np.exp(theta[5]), noise_var=1.0 / (2.0 * np.exp(theta[6])),
                beta=np.exp(theta[7]), sigma_r=np.exp(theta[8]), lambda50=sigmoid(theta[9]))


# frequencies for lag_cos in cycles per cell, log spaced to 0.02 then steps of 0.001 up to 6
F_GRID = np.concatenate([np.exp(np.arange(np.log(1e-9), np.log(0.02), 0.02)), np.arange(0.02, 6.0 + 1e-9, 1e-3)])
_COS = np.cos(2 * np.pi * F_GRID[:, None] * X[None, :])
_SLOPE = np.diff(_COS, axis=0) / np.diff(F_GRID)[:, None]
_ICPT = _COS[:-1] - F_GRID[:-1, None] * _SLOPE


# E[cos(2 pi d / P)] for lags 0..N_CELLS-1 with log(P/2) ~ N(mu, s^2)
# cos is linearly interpolated on F_GRID and integrated exactly against the
# lognormal frequency, so it stays smooth in mu and s. gauss-hermite in log P
# goes wrong for wide s because its nodes land far below one cell
def lag_cos(mu, s):
    m = -np.log(2.0) - np.asarray(mu, float)[..., None]
    s = np.asarray(s, float)[..., None]
    z = (np.log(F_GRID) - m) / s
    cdf = ndtr(z)
    part = np.exp(m + s ** 2 / 2 + log_ndtr(z - s))  # E[f; f < grid point]
    out = np.diff(cdf, axis=-1) @ _ICPT + np.diff(part, axis=-1) @ _SLOPE + cdf[..., :1]
    out[..., 0] += 1 - cdf[..., -1]  # mass above the grid only counts at lag 0
    return out


def periodic_kernel(mu, s, sigma_f):
    return sigma_f ** 2 * lag_cos(mu, s)[DIST]


def kernels(p):
    level = np.full((N_CELLS, N_CELLS), LEVEL_SD ** 2)
    return [level, level + periodic_kernel(p['mu'][0], p['s'], p['sigma_f']), level + periodic_kernel(p['mu'][1], p['s'], p['sigma_f'])]


# learner posterior on one tape after the cells in seen
class Beliefs:
    def __init__(self, ks, weights, noise_var, seen, y, full=True):
        self.noise_var = noise_var
        n = len(seen)
        mus, covs, logw = [], [], np.log(np.maximum(weights, 1e-300))
        for m, k in enumerate(ks):
            if n == 0:
                mus.append(np.full(N_CELLS, LEVEL_MEAN))
                covs.append(k if full else np.diag(k).copy())
                continue
            kss = k[np.ix_(seen, seen)] + (noise_var + 1e-9 * k[0, 0]) * np.eye(n)  # tiny jitter for extreme settings
            L = np.linalg.cholesky(kss)
            r = np.asarray(y, float) - LEVEL_MEAN
            a = np.linalg.solve(L.T, np.linalg.solve(L, r))
            ksx = k[seen, :]
            v = np.linalg.solve(L, ksx)
            mus.append(LEVEL_MEAN + ksx.T @ a)
            covs.append(k - v.T @ v if full else np.diag(k) - (v * v).sum(0))
            logw[m] += -0.5 * r @ a - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)
        self.mu, self.cov = np.array(mus), np.array(covs)
        self.resp = np.exp(logw - logsumexp(logw))

    # expected info gain per cell (moment matched mixture)
    def eig(self):
        var = self.resp @ (self.cov if self.cov.ndim == 2 else np.einsum('mii->mi', self.cov))
        mean = self.resp @ self.mu
        var = var + self.resp @ (self.mu ** 2) - mean ** 2 + self.noise_var
        return 0.5 * np.log(np.maximum(var, self.noise_var) / self.noise_var)

    def p_a_higher(self, a, b):
        d = self.mu[:, a] - self.mu[:, b]
        v = self.cov[:, a, a] + self.cov[:, b, b] - 2 * self.cov[:, a, b] + 2 * self.noise_var
        return float(self.resp @ ndtr(d / np.sqrt(v)))


def slider_logp(resp, p, sigma_r, lambda50):
    m = 100.0 * p
    if resp <= 0:
        q = ndtr((0.5 - m) / sigma_r)
    elif resp >= 100:
        q = ndtr((m - 99.5) / sigma_r)
    else:
        lo, hi = (resp - 0.5 - m) / sigma_r, (resp + 0.5 - m) / sigma_r
        # lower tail on both sides so far answers don't round to 0
        q = ndtr(hi) - ndtr(lo) if lo < 0 else ndtr(-lo) - ndtr(-hi)
    q = (1 - lambda50) * q + (lambda50 if resp == 50 else 0.0)
    return np.log(max(q, 1e-300))


# reference version, batched.loglik_batch is the fast one
def loglik(theta, data):
    p = unpack(theta)
    ks = kernels(p)
    total = 0.0
    for cells, vals, pairs in zip(data['cells'], data['vals'], data['pairs']):
        seen, y = [], []
        for c, v in zip(cells, vals):
            b = Beliefs(ks, p['weights'], p['noise_var'], seen, y, full=False)
            u = p['beta'] * b.eig()
            mask = np.ones(N_CELLS, bool)
            mask[seen] = False
            total += u[c] - logsumexp(u[mask])
            seen.append(int(c))
            y.append(float(v))
        b = Beliefs(ks, p['weights'], p['noise_var'], seen, y)
        for a, bb, resp in pairs:
            total += slider_logp(int(resp), b.p_a_higher(int(a), int(bb)), p['sigma_r'], p['lambda50'])
    return total


def log_theta_prior(theta):
    z = (theta - THETA_PRIOR_MEAN) / THETA_PRIOR_SD
    return -0.5 * (z ** 2).sum(-1)


# one draw from p0, or n draws as rows
def sample_prior(rng, n=None):
    return THETA_PRIOR_MEAN + THETA_PRIOR_SD * rng.normal(size=DIM if n is None else (n, DIM))


# one simulated participant on random tapes, same design as the task
def simulate(theta, rng, tapes=N_TAPES):
    p = unpack(theta)
    ks = kernels(p)
    cells = np.zeros((tapes, N_CLICKS), np.int64)
    vals = np.zeros((tapes, N_CLICKS), np.int64)
    pairs = np.zeros((tapes, N_PAIRS, 3), np.int64)
    for t in range(tapes):
        tape = rng.integers(0, N_VALUES, N_CELLS)
        seen, y = [], []
        for j in range(N_CLICKS):
            b = Beliefs(ks, p['weights'], p['noise_var'], seen, y, full=False)
            u = p['beta'] * b.eig()
            u[seen] = -np.inf
            c = int(rng.choice(N_CELLS, p=np.exp(u - logsumexp(u))))
            seen.append(c)
            y.append(float(tape[c]))
        b = Beliefs(ks, p['weights'], p['noise_var'], seen, y)
        rest = rng.permutation(np.setdiff1d(np.arange(N_CELLS), seen))[:2 * N_PAIRS]
        for k in range(N_PAIRS):
            a, bb = int(rest[2 * k]), int(rest[2 * k + 1])
            pa = b.p_a_higher(a, bb)
            resp = 50 if rng.random() < p['lambda50'] else int(np.clip(np.round(rng.normal(100 * pa, p['sigma_r'])), 0, 100))
            pairs[t, k] = (a, bb, resp)
        cells[t], vals[t] = seen, tape[seen]
    return dict(cells=cells, vals=vals, pairs=pairs)


SUMMARIES = ['pi_long', 'rho', 'sigma_f', 'sigma_eps', 'beta', 'sigma_r', 'lambda50']
SUMMARY_LABELS = {
    'pi_long': 'Long-period mass, π_long',
    'rho': 'Prior probability of a wave, ρ',
    'sigma_f': 'Wave amplitude, σ_f',
    'sigma_eps': 'Observation noise SD, σ_ε',
    'beta': 'Inverse temperature, β',
    'sigma_r': 'Slider noise SD, σ_r',
    'lambda50': 'Default-response rate, λ₅₀',
}
SUMMARY_GLOSS = {
    'pi_long': 'share of the learner prior\'s periodic mass on periods longer than the 20-cell tape',
    'rho': 'learner prior probability that a tape has periodic structure at all (vs a constant level)',
    'sigma_f': 'how far values swing around their level in a periodic pattern (value units, 0-10 scale)',
    'sigma_eps': 'how far a cell is expected to sit from the underlying pattern (value units)',
    'beta': 'choice determinism: how strongly clicks follow expected information gain',
    'sigma_r': 'scatter of slider answers around the learner\'s P(A > B), in slider points',
    'lambda50': 'probability a slider is left at its starting value of 50',
}
RAW_LABELS = ['ρ (logit)', 'w (logit)', 'μ₁ (inv. softplus)', 'Δ (log)', 's (log)',
              'σ_f (log)', 'k (log)', 'β (log)', 'σ_r (log)', 'λ₅₀ (logit)']


# prior mass on periods longer than the tape
def long_mass(w, mu1, mu2, s):
    return w * ndtr((mu1 - LOG_HALF_TAPE) / s) + (1 - w) * ndtr((mu2 - LOG_HALF_TAPE) / s)


CLEAR = (0.2, 0.8)  # true pi_long cut-offs for a clear short or long learner


def is_clear(pi_long):
    return (pi_long < CLEAR[0]) | (pi_long > CLEAR[1])


# derived quantities per draw, in SUMMARIES order
def summaries(theta):
    theta = np.atleast_2d(theta)
    w = sigmoid(theta[:, 1])
    mu1 = softplus(theta[:, 2])
    mu2 = mu1 + np.exp(theta[:, 3])
    s = np.exp(theta[:, 4])
    pi_long = long_mass(w, mu1, mu2, s)
    return np.column_stack([pi_long, sigmoid(theta[:, 0]), np.exp(theta[:, 5]), 1.0 / np.sqrt(2.0 * np.exp(theta[:, 6])),
                            np.exp(theta[:, 7]), np.exp(theta[:, 8]), sigmoid(theta[:, 9])])
