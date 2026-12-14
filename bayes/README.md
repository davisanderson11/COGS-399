# Analysis

Fits a Bayesian learner model to each participant's clicks and slider answers and infers
their learner prior (what spatial patterns they expect), per participant and across
participants. Only run on simulated participants so far.

On each of 10 tapes (20 hidden cells, values 0 to 10, uniformly random) a participant opens
exactly 8 cells, then answers 3 sliders "How likely is it that A is higher than B?" (0 to
100, starting at 50) for pairs of closed cells.

Needs Python 3 with numpy, scipy and matplotlib (`import_jspsych.py` only needs numpy).

## Layout

| Path | What |
|---|---|
| `import_jspsych.py` | task exports to model arrays, refuses data that don't match the design |
| `test_import.py`, `fixtures/` | importer tests on fake sessions made with the real task code |
| `gp/model.py` | learner model and exact likelihood (reference version) |
| `gp/batched.py` | the same likelihood for many parameter settings at once |
| `gp/smc.py` | per-participant posterior by tempered SMC |
| `gp/hierarchical.py` | hierarchical fit, simulated studies and the real data fit |
| `gp/recovery.py` | parameter recovery and SBC for the per-participant fit |
| `gp/cross_model.py` | misspecification check against the older particle-filter learner |
| `gp/fit_session.py` | fit one session alone (used by `fit_my_session.bat`) |
| `gp/fig_*.py`, `gp/plotstyle.py` | figures |

## Model

- **learner prior**: the participant's prior over tapes, the thing being measured
- **parameter prior** p0(θ): our prior over the learner prior parameters θ
- **hyperprior**: our prior over the population in the hierarchical model

The learner prior is a mixture of three Gaussian processes over the 20 cells:

| Component | Weight | Covariance |
|---|---|---|
| constant | 1 − ρ | LEVEL_SD² (one unknown level, mean LEVEL_MEAN) |
| periodic 1 | ρ w | LEVEL_SD² + σ_f² E[cos(2π d / P)], log(P/2) ~ N(μ₁, s²) |
| periodic 2 | ρ (1 − w) | same with μ₂ = μ₁ + Δ |

d is the distance between cells. A sum of random-phase waves is a GP whose covariance is the
cosine transform of its period distribution (Bochner's theorem; compare the spectral mixture
kernel of Wilson & Adams, 2013). Here the period density is log-normal and each tape comes
from one component. μ₁ ≥ 0 (median period at least 2 cells) because on whole cells shorter
periods alias onto longer ones. Values are observed with noise variance σ_ε² = 1/(2k), and
the learner's beliefs after any set of opened cells are exact GP regression per component.

The expectation over periods (`model.lag_cos`) integrates a linear interpolation of
cos(2π d f) on a fine frequency grid exactly against the log-normal density of f = 1/P. It is
within 0.001 of a dense reference integral and smooth in μ and s. Gauss–Hermite quadrature in
log P, used before 10 December 2026, was off by 0.2 to 0.5 for most of p0 and made the
likelihood jagged; results from before then are superseded.

Responses:
- **click**: softmax with inverse temperature β over closed cells of the expected
  information gain about that cell's value, ½ log(predictive variance / σ_ε²)
- **slider**: p = P(A > B) under the learner's beliefs, answer ~ N(100 p, σ_r²) rounded to
  0..100, mixed with staying at 50 with probability λ₅₀

Not modelled: integer values (treated as Gaussian), ties, whether the slider was moved
(`adjustments`) and keyboard reveals (`keyboard`, focus moves right after each one). The
importer keeps both so they can be used for exclusions.

Fixed constants: LEVEL_MEAN = 5, LEVEL_SD = 2.5, tape length 20, 8 clicks, 3 pairs, 10 tapes.

### Parameters

θ is unconstrained, p0 is independent normals.

| Name | Transform | Meaning | p0 mean | p0 SD |
|---|---|---|---|---|
| `logit_rho` | ρ = σ(x) | prior probability that a tape is periodic | 0 | 2 |
| `logit_w` | w = σ(x) | weight of periodic component 1 (shorter period) | 0 | 2 |
| `isp_mu1` | μ₁ = softplus(x) | component 1 mean of log(P/2), median period 2e^μ₁ | 1 | 1.5 |
| `log_delta` | Δ = e^x | μ₂ − μ₁ | 0.5 | 1 |
| `log_s` | s = e^x | SD of log period within a component | −0.5 | 0.7 |
| `log_sigma_f` | σ_f = e^x | amplitude of the periodic part, value units | 1 | 0.8 |
| `log_k` | k = e^x | noise precision, σ_ε = (2k)^(−½) | log 0.3 | 1 |
| `log_beta` | β = e^x | click inverse temperature | log 40 | 1.5 |
| `log_sigma_r` | σ_r = e^x | slider noise SD, slider points | log 12 | 0.5 |
| `logit_lambda50` | λ₅₀ = σ(x) | rate of leaving the slider at 50 | −1.7 | 1.2 |

### Summaries

`model.summaries` reports π_long (share of the periodic prior mass on periods longer than
the tape), ρ, σ_f, σ_ε, β, σ_r and λ₅₀. π_long only means something when ρ is not near 0.

## Inference

**Per participant (no pooling).** `smc.fit_smc`: tempered SMC, likelihood power raised from
0 to 1 keeping relative ESS at 0.8, random-walk Metropolis moves, two independent runs
pooled. Diagnostics are split R-hat over the runs and the difference between run means in
posterior SDs (under 0.2 is good).

**Hierarchical (partial pooling).** θᵢ ~ N(pop_mean, diag(pop_sd²)),
pop_mean ~ N(p0 mean, p0 SD²), pop_sd² ~ Inverse-Gamma(2, (0.5 p0 SD)²). Fitted in stages
(Lunn et al., 2013):
1. each participant alone by SMC, under a prior twice as wide as p0
2. the population by importance reweighting the stage 1 draws, then each participant's draws
   resampled under it
3. two rounds of refitting each participant under half the population (widened 1.5×) and
   half the stage 1 prior, then stage 2 again

No-pooling results are the stage 1 draws reweighted to p0. Watch the importance ESS per
participant: when it is small the pooled posterior rests on few draws. Split R-hat over the
stage 2 chains only checks the population sampler.

## Validation (simulated, 11 December 2026)

- **Per participant**, 63 people from p0 at 10 tapes: 90% CI coverage 0.84 to 0.94 per
  parameter, SBC ranks centred, long vs short (true π_long < 0.2 or > 0.8) 95% of 41.
  0.8% of parameter fits differ between the two SMC runs by more than 0.2 posterior SD.
- **Hierarchical**, one simulated study each of 20, 40, 40 and 60 people: 90% CI coverage
  0.92, 0.86, 0.88 and 0.82; long vs short 95 of 95 with partial pooling vs 87 of 95 with no
  pooling; learner type (no wave, short, long) 91% vs 79%. Across all 160 people, 86% of true
  values fall in the 90% intervals. Weakest parameters are Δ and w (coverage 71%). Posterior
  predictive intervals contain 85 to 100% of observed data statistics.

Files on Hopper: `hier_lagcos_*.npz`, `recovery_lagcos_t10.npz`.

## Commands

Run on Hopper from `~/cogs`, results in `/work/<user>/cogs/gp`. Each output `.npz` stores
its settings.

| Result | Command |
|---|---|
| recovery / SBC | `python bayes/gp/recovery.py OUT.npz 63 WORKERS` |
| recovery figures | `python bayes/gp/fig_recovery.py FIGDIR RUN.npz [RUN2.npz]` |
| simulated study | `python bayes/gp/hierarchical.py simulate N SEED OUT.npz WORKERS` |
| study figures | `python bayes/gp/fig_hierarchical.py PREFIX FIGDIR` and `python bayes/gp/fig_checks.py PREFIX FIGDIR WORKERS`, which read `PREFIX_n20.npz`, `PREFIX_n40_rep1.npz`, `PREFIX_n40_rep2.npz` and `PREFIX_n60.npz` |
| rerun a simulated study | `python bayes/gp/hierarchical.py resume SAVED.npz OUT.npz WORKERS`, reuses stage 1 if it was fitted at the current `HIER_STAGE1_WIDTH`, refits it wide if SAVED has only p0 fits |
| real data | `python bayes/import_jspsych.py EXPORTS/ data.npz` then `python bayes/gp/hierarchical.py fit data.npz OUT.npz WORKERS` (also writes `OUT.csv`) |
| misspecification check | `python bayes/gp/cross_model.py STUDY.npz OUT.npz WORKERS`, STUDY.npz is a study simulated with the old particle-filter learner (`cells`, `vals`, `pairs`, `theta`, optional `kind`), which this repo can't make |
| one session | `fit_my_session.bat` |
| learner illustrations | `python bayes/gp/fig_learners.py FIGDIR` |

Hierarchical output keys: `theta_hier` (partial pooling draws, thinned), `theta_nopool`,
`theta_stage1`, `theta_stage1b`, `pop_mean`, `pop_sd`, `ess`, `names`, `settings`; for
simulated studies also `true_theta`, `true_pop_mean`, `true_pop_sd`, `seed` and the simulated
data (`cells`, `vals`, `pairs`), and for real data `session` and `participant`. `simulate`
writes a checkpoint after stage 1.

## Still to do

- several simulated studies per group size, since one study per size is noisy (the study of
  60 is at 0.82)
- a bimodal population (short and long period groups)
- fits to simple non-Bayesian clickers, and baseline click and slider models
- sensitivity to p0, the hyperprior and the fixed constants

## References

Lunn, D., Barrett, J., Sweeting, M., & Thompson, S. (2013). Fully Bayesian hierarchical
modelling in two stages, with application to meta-analysis. JRSS C, 62, 551–572.

Talts, S., Betancourt, M., Simpson, D., Vehtari, A., & Gelman, A. (2018). Validating
Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.

Wilson, A. G., & Adams, R. P. (2013). Gaussian process kernels for pattern discovery and
extrapolation. ICML.
