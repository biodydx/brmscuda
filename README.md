# brmscuda

<!-- badges: start -->
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
<!-- badges: end -->

brmscuda runs `brms` models on NVIDIA and AMD GPUs with the No-U-Turn Sampler (NUTS).
You write the model as in brms and get a normal `brmsfit` back.
It can also fit thousands of datasets with the same model in one call, which is where a GPU gains the most over a CPU.

It is experimental. Compare it with `brms::brm()` on your own model before relying on it.
Not affiliated with brms or Stan.

## Installation

You need:

- an NVIDIA GPU and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (Windows or Linux), or an AMD GPU and ROCm (Linux, tested on MI50 cards with ROCm 7.2.1);
- R build tools. On Windows that is Rtools, plus Visual Studio Build Tools with "Desktop development with C++".

This is the test branch of version 0.2.0. Install it in a fresh R session:

```r
install.packages("remotes", repos = "https://cloud.r-project.org")
remotes::install_github("biodydx/brmscuda@v0.2.0", upgrade = "never")

library(brmscuda)            # attaches brms
packageVersion("brmscuda")   # 0.2.0
cuda_devices()               # the GPUs it can use
```

The released version, 0.1.0, is on [R-universe](https://biodydx.r-universe.dev).

A new model compiles once, in 15 to 30 seconds, and is then kept on disk. Changing the data or running more chains does not compile it again.

## Quick start

Add `backend = "cuda"` to a call of `brm()`:

```r
library(brmscuda)

fit <- brm(count ~ zAge + zBase * Trt + (1 | patient), data = epilepsy,
           family = poisson(), backend = "cuda")
summary(fit); loo(fit); update(fit, formula. = ~ . - zAge)
```

After `options(brms.backend = "cuda")`, scripts that call `brm()` need no change.

### Many datasets

Example: a biomarker enrichment trial with two arms, where the drug may work better in
biomarker-positive patients. The model is a logistic regression with a treatment by biomarker
interaction. Simulate the trials and fit them all in one call. Each trial ends in all-comers,
enrich (BM+ only) or stop.

```r
sim_trial <- function(n = 200) {
  arm <- rep(0:1, n / 2); bmpos <- rbinom(n, 1, 0.5)
  p <- ifelse(arm == 0, 0.25, ifelse(bmpos == 1, 0.45, 0.28))   # works mainly in BM+
  data.frame(arm, bmpos, y = rbinom(n, 1, p))
}
pri <- c(prior(normal(-1, 1.5), class = Intercept), prior(normal(0, 1.5), class = b))
trials <- replicate(1000, sim_trial(), simplify = FALSE)

fit <- brm_cuda_batch(y ~ arm * bmpos, data_list = trials, family = bernoulli(), prior = pri,
                      chains = 4, warmup = 500, iter = 1500, return_weights = TRUE)

w <- fit$weights                                               # [draw x coefficient x trial]
pr_pos <- colMeans(w[, "b_arm", ] + w[, "b_arm:bmpos", ] > 0)   # Pr(benefit in BM+)
pr_neg <- colMeans(w[, "b_arm", ] > 0)                          # Pr(benefit in BM-)
decision <- ifelse(pr_pos > 0.95 & pr_neg > 0.95, "all-comers",
                   ifelse(pr_pos > 0.95, "enrich", "stop"))
table(decision) / 1000
fit$diagnostics                                                # R-hat and divergences per trial
```

That is 1,000 full NUTS fits in 1.5 seconds on an RTX 5060 Ti, once the first call has compiled the
model. With version 0.1 it took about 20 seconds.
`demo("oc_simulation", package = "brmscuda")` is a full operating-characteristics example.

### BART

`bart_cuda()` fits Bayesian additive regression trees to one or many datasets, with priors and
defaults as in `dbarts`:

```r
fit <- bart_cuda(y ~ arm + bmpos, trials, family = bernoulli("probit"),
                 newdata = expand.grid(arm = 0:1, bmpos = 0:1), theta = 0.3)
fit$predictions[[1]]   # mean, sd, R-hat and Pr(rate >= 0.3) for each row of `newdata`
```

## What runs on the GPU

| | |
|---|---|
| Continuous | `gaussian`, `student`, `skew_normal`, `lognormal`, `shifted_lognormal`, `gamma`, `exponential`, `weibull`, `frechet`, `inverse.gaussian`, `beta`, `exgaussian`, `asym_laplace`, `von_mises` |
| Binary and counts | `bernoulli`, `binomial`, `beta_binomial`, `poisson`, `geometric`, `negbinomial`, `negbinomial2`, `discrete_weibull` |
| Ordinal, categorical | `cumulative`, `sratio`, `cratio`, `acat`, `categorical` |
| Hurdle, inflated | `hurdle_*` and `zero_inflated_*` for the usual families, `zero_one_inflated_beta` |
| Group-level terms | `(1 + x \| g)`, `(1 + x \|\| g)`, `(1 \| a / b)`, `(1 \| ID \| g)`, `gr(g, by = )`, `mm()` |
| Smooths and GPs | `s()`, `t2()`, `gp(x, k = , c = )`, exact `gp()` with up to 64 distinct points |
| Other terms | `mo()`, `cs()`, `me()`, `mi()`, `offset()`, `trials()`, `weights()`, `rate()`, `cens()`, `trunc()`, `se()` |
| Model types | distributional (`sigma ~ x`), multivariate, non-linear, mixture, `ar()`, `ma()` |
| Priors | the usual densities with bounds, `lkj()`, `dirichlet()`, `horseshoe()`, `R2D2()`, `constant()` |

Anything else, such as `stanvars`, `car()` or `gr(cov = )`, is fitted with Stan, and a message says
so. `brmscuda_check()` tells you in advance, and `fallback = "error"` stops instead.
`brmscuda_supported()` has the details.

## Validate a trial

Compare the GPU's log density and gradient with Stan's for your data and priors (this compiles the
Stan model, so it needs cmdstanr and CmdStan):

```r
brmscuda_check_density(y ~ arm * bmpos, trials[[1]], family = bernoulli(), prior = pri)
```

For a balanced `y ~ arm` logistic model with normal(0, 2.5) priors, `brmscuda_quadrature(26, 51)`
integrates the posterior directly, here for 26 and 51 responses out of 100 per arm.

The package itself was compared with Stan on 163 models. `vignette("validation")` lists all checks,
what they found and what was not checked.

## Benchmarks

Speedup for 1,000 datasets with 4 chains each (500 warmup and 500 sampling iterations) over a Ryzen 9
5950X that runs CmdStan (`dbarts` for BART) on all cores. GPU times are for the whole call, CPU times
for the sampler alone, compilation excluded on both sides.

| Model | RTX 5060 Ti | with an RTX 3060 added |
|---|---:|---:|
| Bernoulli, 2 covariates (200 rows) | 72x | 105x |
| Bernoulli, `s(x) + z` (500 rows) | 103x | 105x |
| Bernoulli, `(1 + x \| g)` (600 rows) | 57x | 63x |
| Negative binomial, 3 covariates (500 rows) | 69x | 77x |
| Gaussian, `gp(x, k = 10)` (200 rows) | 59x | 55x |
| Gaussian, `(1 \| g)` (300 rows) | 24x | 24x |
| Ordinal (200 rows) | 25x | 25x |
| BART, binary, 200 trees (500 rows) | 21x | 29x |
| Censored gaussian (200 rows) | 8.7x | 7.8x |
| Mixture of two gaussians (200 rows) | 5.3x | 6.1x |
| Non-linear, exponential decay (200 rows) | 4.2x | 5.5x |

A second GPU does not help where preparing the data on the CPU takes most of the time. A single
small fit gains much less, mostly 2x to 4.5x, plus the time to compile a new model.

## More

- `vignette("brmscuda")`: the manual, with setup, batches, diagnostics and precision.
- `vignette("validation")`: how the results were checked.
- `NEWS.md`: what changed from 0.1.
- [REFERENCES.md](REFERENCES.md) for the algorithms. MIT licence.
