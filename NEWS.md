# brmscuda 0.2.0

Most `brms` models now run on the GPU, on NVIDIA and AMD cards, and return a normal `brmsfit`.
All functions of 0.1 are still there. `vignette("validation")` lists what was checked.

## New

* `brm(..., backend = "cuda")` and `brm_multiple(..., backend = "cuda")` fit on the GPU. After
  `options(brms.backend = "cuda")`, scripts need no other change. `update()`, `kfold()` and
  `reloo()` of such a fit use the GPU as well.
* 38 families, correlated and nested group-level terms, distributional parameters, exact and
  approximate `gp()` with `by`, `mo()`, `cs()`, `me()`, `mi()`, censoring and truncation,
  multivariate, non-linear and mixture models, `ar()`/`ma()`, and most priors of brms, including
  `horseshoe()` and `R2D2()`. `brmscuda_supported()` has the list. 0.1 had four families and
  stopped at everything else.
* Models that the GPU cannot take are fitted with Stan, with a message. `fallback = "error"` stops
  instead, and `brmscuda_check()` tells you in advance.
* AMD GPUs on Linux with ROCm. Tested on MI50 cards with ROCm 7.2.1.
* `bart_cuda()`: Bayesian additive regression trees for many datasets, continuous or binary.
* `cuda_batch_epred()` predicts from the draws of a batch, also averaged over groups of rows.
  `return_weights = "gpu"` leaves the draws on the GPU for it.
* `metric = "dense_e"` for correlated posteriors with up to 64 parameters.
* Datasets can have up to a million rows (0.1: 1,024).
* Chains start on the scale of the data, so predictors and outcomes need no standardizing.

## Faster

* `brm_cuda_batch()` has a new engine for `bernoulli()` models with population-level terms and
  smooths, or with one `gp(x, y, k = , c = )`. It moves to coordinates in which the posterior is
  close to a standard normal, so NUTS needs 3 to 12 steps per draw instead of 7 to 110. The change
  of coordinates is exact. For `gp()`, products of basis functions below 0.3% of the amplitude are
  left out (0.1% for Matern and exponential kernels, or 0.3% where more would not fit).
  How large `k` can be depends on `c`: for a Matern 5/2 kernel with one length-scale on an NVIDIA
  GPU up to 40, 48, 57 and 64 for `c` = 1.25, 1.5, 2 and 3. Larger ones use the general engine,
  which is slower. The part of the engine for large `k` has not been run on AMD GPUs yet.
* Other linear models sample in single precision, from sufficient statistics where possible. The
  sampler measures the rounding errors of every fit and repeats it in double precision if they are
  large enough to matter. `precision = "double"` always uses double precision.
* Batches use all GPUs, and each takes new datasets as it becomes free.
* Designs of smooths and predictions on grids are computed directly instead of through `mgcv`.
* `engine = "legacy"` in `brm_cuda()` and `brm_cuda_batch()` runs the kernel of 0.1.
  `brmscuda_tune()` and `fp32_gemv` apply to that kernel only.

## Changes from 0.1

* `brm_cuda()` runs `iter = 1200` with `adapt_delta = 0.95` and `max_treedepth = 12` by default.
  `brm(backend = "cuda")` has the defaults of brms.
* Flat priors on coefficients stay flat, as in brms. 0.1 replaced them with `normal(0, 5)`.
* `brm_cuda_batch()` uses all GPUs by default and drops rows with missing values, as brms does. It
  stops for a data-dependent default prior only if that prior differs between the datasets.
* Predictions of `binomial()` batches are expected counts, as in brms. 0.1 returned probabilities.
* Draws differ from those of 0.1 with the same seed.

## Also from 0.1.1, which was not released

* `brmscuda_tune()` works for models with default priors.
* `brmscuda_check_density()` takes the family from `bf(..., family = )`.
* `brmscuda_compile(force = TRUE)` works on Windows when the kernel is loaded.
* The worker processes that prepare data use the library paths of the session.
* `brmscuda_param_names()`, `brmscuda_log_prob()`, `brmscuda_check_density()` and
  `brmscuda_check_model()` take every model that runs on the GPU.

## Differences from Stan

* `inverse.gaussian` with an `identity` or `inverse` link rejects negative means. The Stan code of
  brms accepts them.
* Censored `gaussian` and `lognormal` densities stay finite far from the censoring point, where
  Stan returns `-Inf`. The same holds for `discrete_weibull`, `exgaussian("inverse")` and
  `cumulative("probit_approx")` far from the mode.

# brmscuda 0.1.0

Experimental release for batched NUTS on one or more NVIDIA GPUs.

* Removed `check_n` and the other optional subset refit arguments from
  `brm_cuda_batch()`. Use
  `brmscuda_check_density()` to compare against Stan at shared points
  and `brmscuda_quadrature()` for balanced two-arm trial references.
* Run `demo("validate_trial", package = "brmscuda")` to try both checks
  on one trial. The density check requires cmdstanr and CmdStan.

# brmscuda 0.0.1

* Fit Bernoulli, binomial, Gaussian and Poisson models with fixed effects,
  penalised smooths, independent group effects and approximate Gaussian processes.
* Normal and Student-t priors on the centred intercept and slopes can be
  specified separately. Set explicit priors for comparisons with brms.
* Batch checks include data-dependent GP length scales, factor coding,
  finite designs, scale priors and device allocation.
* Compare posterior summaries and predictions against brms with the scripts
  in inst/validation. The manual describes the validation and benchmarks.

* Batches of smooth, GP or group-level models with `newdata_list` now prepare
  their datasets on several CPU workers (from 64 datasets). This step was
  single-threaded and took longer than the GPU sampling for big batches.
  `options(brmscuda.prep_workers = n)` sets the number of workers; 1 turns it off.
  The designs, and so the draws, are unchanged.
* Batch R-hat now runs in compiled code on all CPU threads (about 30x faster,
  same values). `options(brmscuda.rhat_threads = n)` limits the threads. Full
  diagnostics no longer copy every draw into R.
* The two-GPU split is only learned from batches that fill every GPU, so a small
  batch no longer skews the split for the next big one.
* The README is short; the detail is in the manual, `vignette("brmscuda")`.
