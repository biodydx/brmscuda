# brmscuda

<!-- badges: start -->
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
<!-- badges: end -->

brmscuda fits lots of small brms models at once on NVIDIA GPUs. You write the
model as usual in brms, and one CUDA kernel runs NUTS on hundreds or thousands
of datasets side by side. No Stan compile per model.

The sampling all happens on the GPU. The CPU does the setup and the checks:
brms builds each dataset's design (spread over your cores for spline, GP and
random-effect models) and R-hat runs multithreaded at the end. So a decent
multi-core CPU helps too.

I built it for trial simulations, where I needed thousands of fits to compare
designs. It's also useful for SBC, bootstraps and power analysis. For a single
fit, Stan will often be just as fast.

It's experimental. It only supports a subset of brms (logistic, binomial,
Gaussian and Poisson models with fixed effects, splines, simple random effects
and one approximate GP), and each dataset can have at most 1,024 rows. Anything
else is rejected with an error. Check it against `brms::brm()` on your own
model before relying on it. Not affiliated with brms or Stan.

## Installation

You need an NVIDIA GPU, the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
(tested with 13.4) and R build tools: Rtools on Windows, plus Visual Studio
Build Tools with "Desktop development with C++". A multi-core CPU helps for
big batches of spline or GP models.

```r
install.packages("brmscuda", type = "source",
                 repos = c("https://biodydx.r-universe.dev", "https://cloud.r-project.org"))

library(brmscuda)
packageVersion("brmscuda")   # 0.1.0
cuda_devices()   # first call compiles the kernel for your GPU (about 2 minutes, once)
```

To install 0.1.0 directly from GitHub, run this in a fresh R session.

```r
install.packages("remotes", repos = "https://cloud.r-project.org")
remotes::install_github("biodydx/brmscuda@v0.1.0", upgrade = "never")
```

## Quick start

Say you're running an enrichment trial: two arms, and you think the drug works
better in biomarker-positive patients. That's a BLRM with a treatment by
biomarker interaction. For one dataset, swap `brm()` for `brm_cuda()` and you
get a normal `brmsfit` back.

```r
library(brms); library(brmscuda)

sim_trial <- function(n = 200) {
  arm <- rep(0:1, n / 2); bmpos <- rbinom(n, 1, 0.5)
  p <- ifelse(arm == 0, 0.25, ifelse(bmpos == 1, 0.45, 0.28))   # works mainly in BM+
  data.frame(arm, bmpos, y = rbinom(n, 1, p))
}
pri <- c(prior(normal(-1, 1.5), class = Intercept), prior(normal(0, 1.5), class = b))

fit <- brm_cuda(y ~ arm * bmpos, data = sim_trial(), family = bernoulli(), prior = pri)
summary(fit); hypothesis(fit, "arm + arm:bmpos > 0")   # effect in BM+
```

For operating characteristics, simulate lots of trials and fit them all in one
call. Each trial ends in all-comers, enrich (BM+ only) or stop.

```r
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

That's 1,000 full NUTS fits in about 20 seconds on the 5060 Ti. A
full operating-characteristics example is `demo("oc_simulation", package = "brmscuda")`.

## Validate a trial

Use the data and priors from the fit. The first call compiles the brms model
with cmdstanr and CmdStan, then compares double-precision log densities
(up to a constant) and gradients at 25 shared parameter points.

```r
brmscuda_check_density(y ~ arm * bmpos, trials[[1]], prior = pri)
```

For a separate, balanced `y ~ arm` logistic model with normal(0, 2.5)
priors on the centred intercept and slope, integrate the posterior directly.
For example, with 26 control and 51 treatment responses out of 100 per arm,
run `brmscuda_quadrature(26, 51)`. See the vignette for a comparison with GPU draws.

## Benchmarks

My PC: Ryzen 9 5950X running brms + CmdStan on 16 workers, vs an RTX 5060 Ti,
and then with an RTX 3060 added. Same data, priors and sampler settings on both
sides, compilation excluded. Times are per fit. The CPU did 128 fits and the
GPUs 1,024 (512 for the 20×20 GP), starting with the same 128 datasets. The
BLRM is the enrichment model above (200 patients per trial); the splines and
GPs are 2D surfaces with 150 rows and a binary outcome.

| Model | CPU | 5060 Ti | Both GPUs |
|---|---|---|---|
| BLRM, enrichment design | 0.29 s | 0.027 s (10.5×) | 0.018 s (16.3×) |
| P-spline, 8×8 | 0.67 s | 0.18 s (3.8×) | 0.08 s (8.4×) |
| P-spline, 16×16 | 1.26 s | 0.24 s (5.3×) | 0.18 s (7.0×) |
| Thin-plate spline, k = 25 | 0.55 s | 0.09 s (6.5×) | 0.07 s (8.4×) |
| 2D Matérn GP, 12×12 | 1.68 s | 0.35 s (4.8×) | 0.24 s (7.0×) |
| 2D GP, 12×12 | 1.39 s | 0.33 s (4.2×) | 0.23 s (6.0×) |
| 2D GP, 20×20 | 3.20 s | 0.76 s (4.2×) | 0.57 s (5.6×) |

The GPU needs big batches to pay off, so these are throughput numbers, not how
long one fit takes. Simple regressions gain the most. GPU and CPU predictions
agreed to within 0.002 on every model. Both samplers had divergences
on 15–45% of the GP trials, even at `adapt_delta = 0.98`, so check those fits.
The scripts are in `inst/benchmarks` and the details are in the manual.

## More

- `vignette("brmscuda")`: the manual. What's supported, batch rules,
  diagnostics, precision, how it differs from Stan, validation results.
- `brmscuda_supported()` lists what's supported, and
  `brmscuda_check_model()` tells you whether your model will run.
- [REFERENCES.md](REFERENCES.md) for the algorithms. MIT licence.
