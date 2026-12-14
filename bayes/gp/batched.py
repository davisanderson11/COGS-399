"""batched model.loglik, many parameter settings at once

check against model.loglik: python bayes/gp/batched.py
"""
import os, sys, time
import numpy as np
from scipy.special import ndtr, logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

N = M.N_CELLS
POOL = None  # set to a Pool to split big batches
MIN_POOL_BATCH = 64
PRIOR_CUTOFF_SD = 8


# theta (B, DIM) -> weights (B, 3), kernels (B, 3, N, N), noise var, beta, sigma_r, lambda50
def kernels(theta):
    th = np.atleast_2d(theta)
    rho, w = M.sigmoid(th[:, 0]), M.sigmoid(th[:, 1])
    mu1 = M.softplus(th[:, 2])
    mu2 = mu1 + np.exp(th[:, 3])
    s = np.exp(th[:, 4])
    sigma_f = np.exp(th[:, 5])
    noise_var = 1.0 / (2.0 * np.exp(th[:, 6]))
    weights = np.stack([1 - rho, rho * w, rho * (1 - w)], 1)
    mus = np.stack([mu1, mu2], 1)  # (B, 2)
    c = M.lag_cos(mus, s[:, None])  # (B, 2, N)
    wave = (sigma_f ** 2)[:, None, None, None] * c[:, :, M.DIST]  # (B, 2, N, N)
    level = np.full((len(th), 1, N, N), M.LEVEL_SD ** 2)
    ks = np.concatenate([level, level + wave], 1)  # (B, 3, N, N)
    return weights, ks, noise_var, np.exp(th[:, 7]), np.exp(th[:, 8]), M.sigmoid(th[:, 9])


# learner posterior for every setting at once
def beliefs(ks, weights, noise_var, seen, y, cols=None):
    B = len(ks)
    n = len(seen)
    logw = np.log(np.maximum(weights, 1e-300))
    if n == 0:
        mu = np.full((B, 3, N), M.LEVEL_MEAN)
        var = np.einsum('bmii->bmi', ks).copy()
        block = ks[:, :, cols][:, :, :, cols] if cols is not None else None
        return weights / weights.sum(1, keepdims=True), mu, var, block
    seen = np.asarray(seen)
    kss = ks[:, :, seen][:, :, :, seen] + (noise_var[:, None, None, None] + 1e-9 * ks[:, :, :1, :1]) * np.eye(n)
    L = np.linalg.cholesky(kss)  # (B, 3, n, n)
    r = np.asarray(y, float) - M.LEVEL_MEAN  # (n,)
    rr = np.broadcast_to(r, (B, 3, n))[..., None]
    z = np.linalg.solve(L, rr)  # L^-1 r
    a = np.linalg.solve(np.swapaxes(L, -1, -2), z)[..., 0]  # (B, 3, n)
    ksx = ks[:, :, seen, :]  # (B, 3, n, N)
    mu = M.LEVEL_MEAN + np.einsum('bmnx,bmn->bmx', ksx, a)
    v = np.linalg.solve(L, ksx)  # (B, 3, n, N)
    var = np.einsum('bmii->bmi', ks) - (v * v).sum(2)
    logdet = np.log(np.einsum('bmii->bmi', L)).sum(-1)
    logw = logw - 0.5 * (z[..., 0] ** 2).sum(-1) - logdet - 0.5 * n * np.log(2 * np.pi)
    resp = np.exp(logw - logsumexp(logw, 1, keepdims=True))
    block = None
    if cols is not None:
        vc = v[:, :, :, cols]
        block = ks[:, :, cols][:, :, :, cols] - np.einsum('bmni,bmnj->bmij', vc, vc)
    return resp, mu, var, block


# same as model.loglik, one value per row of theta
def loglik_batch(theta, data):
    theta = np.atleast_2d(theta)
    B = len(theta)
    weights, ks, noise_var, beta, sigma_r, lambda50 = kernels(theta)
    total = np.zeros(B)
    for cells, vals, pairs in zip(data['cells'], data['vals'], data['pairs']):
        seen, y = [], []
        for c, v in zip(cells, vals):
            resp, mu, var, _ = beliefs(ks, weights, noise_var, seen, y)
            mean = np.einsum('bm,bmx->bx', resp, mu)
            tot = np.einsum('bm,bmx->bx', resp, var + mu ** 2) - mean ** 2 + noise_var[:, None]
            u = beta[:, None] * 0.5 * np.log(np.maximum(tot, noise_var[:, None]) / noise_var[:, None])
            mask = np.ones(N, bool)
            mask[seen] = False
            total += u[:, c] - logsumexp(u[:, mask], 1)
            seen.append(int(c))
            y.append(float(v))
        cols = sorted({int(x) for p in pairs for x in p[:2]})
        idx = {c: i for i, c in enumerate(cols)}
        resp, mu, var, block = beliefs(ks, weights, noise_var, seen, y, cols)
        for a, b, answer in pairs:
            ia, ib = idx[int(a)], idx[int(b)]
            d = mu[:, :, int(a)] - mu[:, :, int(b)]
            vv = block[:, :, ia, ia] + block[:, :, ib, ib] - 2 * block[:, :, ia, ib] + 2 * noise_var[:, None]
            m = 100.0 * (resp * ndtr(d / np.sqrt(vv))).sum(1)
            answer = int(answer)
            if answer <= 0:
                q = ndtr((0.5 - m) / sigma_r)
            elif answer >= 100:
                q = ndtr((m - 99.5) / sigma_r)
            else:
                lo, hi = (answer - 0.5 - m) / sigma_r, (answer + 0.5 - m) / sigma_r
                q = np.where(lo < 0, ndtr(hi) - ndtr(lo), ndtr(-lo) - ndtr(-hi))
            q = (1 - lambda50) * q + (lambda50 if answer == 50 else 0.0)
            total += np.log(np.maximum(q, 1e-300))
    return total


def _safe_one(t, data):
    try:
        return loglik_batch(t[None], data)[0]
    except np.linalg.LinAlgError:
        return -np.inf


# -inf past PRIOR_CUTOFF_SD p0 sds or when the cholesky fails
def loglik_safe(theta, data, chunk=500):
    theta = np.atleast_2d(theta)
    if POOL is not None and len(theta) >= MIN_POOL_BATCH:
        parts = np.array_split(theta, POOL._processes)
        return np.concatenate(POOL.starmap(_loglik_local, [(p, data, chunk) for p in parts]))
    return _loglik_local(theta, data, chunk)


def _loglik_local(theta, data, chunk=500):
    theta = np.atleast_2d(theta)
    out = np.full(len(theta), -np.inf)
    ok = np.all(np.abs((theta - M.THETA_PRIOR_MEAN) / M.THETA_PRIOR_SD) < PRIOR_CUTOFF_SD, 1)
    idx = np.flatnonzero(ok)
    for i in range(0, len(idx), chunk):
        j = idx[i:i + chunk]
        with np.errstate(all='ignore'):
            try:
                ll = loglik_batch(theta[j], data)
            except np.linalg.LinAlgError:
                ll = np.array([_safe_one(t, data) for t in theta[j]])
        out[j] = np.where(np.isfinite(ll), ll, -np.inf)
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for trial in range(3):
        truth = M.sample_prior(rng)
        data = M.simulate(truth, rng)
        th = M.THETA_PRIOR_MEAN + M.THETA_PRIOR_SD * rng.normal(size=(6, M.DIM)) * 0.8
        th[0] = truth
        a = np.array([M.loglik(t, data) for t in th])
        b = loglik_batch(th, data)
        print('max abs difference', np.abs(a - b).max(), a[:2].round(3), b[:2].round(3))
    t0 = time.time()
    th = M.THETA_PRIOR_MEAN + M.THETA_PRIOR_SD * rng.normal(size=(24, M.DIM)) * 0.5
    for _ in range(5):
        loglik_batch(th, data)
    print(f'{(time.time() - t0) / 5 * 1000:.1f} ms for 24 settings ({(time.time() - t0) / 5 / 24 * 1000:.2f} ms each)')
