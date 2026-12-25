# ==============================================================================
# sanitizer_smoke.R  (AUDIT-004)
# A small workload that exercises every kernel path, for running under NVIDIA
# compute-sanitizer:
#
#   compute-sanitizer --tool memcheck  --leak-check full Rscript inst/validation/kernel01/sanitizer_smoke.R
#   compute-sanitizer --tool racecheck Rscript inst/validation/kernel01/sanitizer_smoke.R
#   compute-sanitizer --tool initcheck Rscript inst/validation/kernel01/sanitizer_smoke.R
#   compute-sanitizer --tool synccheck Rscript inst/validation/kernel01/sanitizer_smoke.R
#
# Covers: every family, smooths, group-level terms, HSGP, newdata prediction,
# returned weights, full-state capture (brm_cuda / full diagnostics), all three
# precision modes, cached weights + brmscuda_group_epred(), the log density,
# the separable HSGP grid (grid_mode 2). Sizes and iterations are tiny because the sanitizer is slow.
# ==============================================================================
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
options(brmscuda.verbose = FALSE, brmscuda.lineinfo = TRUE)
set.seed(1)
n <- 60
d <- data.frame(x1 = rnorm(n), x2 = runif(n), g = factor(sample(1:4, n, TRUE)), nt = sample(3:6, n, TRUE))
d$yb <- rbinom(n, 1, plogis(d$x1)); d$yn <- rbinom(n, d$nt, plogis(d$x1))
d$yg <- rnorm(n, d$x1); d$yp <- rpois(n, exp(0.3 * d$x1))
pr_b <- prior(normal(0, 1), class = b)
pr_g <- c(pr_b, prior(normal(0, 2), class = Intercept), prior(exponential(1), class = sigma))
nd <- data.frame(x1 = c(-1, 0, 1), x2 = 0.5, g = factor(1, levels = 1:4), nt = 5L)
mc <- list(chains = 2, warmup = 40, iter = 80)
run <- function(f, fam, pr, prec, ...) {
  do.call(brm_cuda_batch, c(list(f, data_list = list(d, d[sample(n), ]), family = fam, prior = pr,
                                 fp32_gemv = prec, seeds = 5, engine = "legacy", ...), mc))
}
for (prec in c("fp64", "mixed", "fp32")) {
  run(yb ~ x1 + s(x2, k = 5) + (1 | g), bernoulli(), c(pr_b, prior(normal(0, 1), class = sd),
      prior(normal(0, 1), class = sds)), prec, newdata_list = nd, return_weights = TRUE)
  run(yn | trials(nt) ~ x1, binomial(), pr_b, prec, diagnostics = "summary")
  run(yg ~ x1 + gp(x2, k = 6, c = 1.5), gaussian(), c(pr_g, prior(normal(0, 1), class = sdgp),
                                                         prior(lognormal(-1, 0.4), class = lscale, coef = gpx2)), prec,
      newdata_list = nd)
  run(yp ~ x1, poisson(), c(pr_b, prior(normal(0, 1), class = Intercept)), prec)
}
fit <- brm_cuda_draws(yb ~ x1 + (1 | g), data = d, family = bernoulli(), prior = pr_b, chains = 2,
                iter = 80, warmup = 40, seed = 1)
lp <- brmscuda:::.kernel01_log_prob(brmscuda_parse_model(yg ~ x1, d, family = gaussian(), prior = pr_g),
                                   q = matrix(rnorm(6), 2, 3), fp32_gemv = "mixed")
# cached weights -> group averages
p <- brmscuda_parse_model(yb ~ x1, d, prior = pr_b)
raw <- brmscuda_run_raw(p$spec_ints, B = 1L, N_vec = p$N, N_max = p$N, M = p$M, D = p$D,
                        X_row = as.numeric(t(p$X)), Y = p$Y, col_group = p$col_group,
                        fixed_priors = p$fixed_priors, hyper_priors = p$hyper_priors, chains = 2L,
                        warmup = 40L, post_per_chain = 40L, seeds = 3L, weights_mode = 2L, devices = 0L,
                        device_weights = 1)
ge <- brmscuda_group_epred(0L, 0L, B = 1L, N_max = p$N, N_new_max = 3L, M = p$M, S_used = 80L, N_vec = p$N,
                           in_group = as.integer(d$x1 > 0), X_obs_row = as.numeric(t(p$X)),
                           N_new_vec = 3L, X_new_row = c(-1, 0, 1) - p$means_X)
stopifnot(all(is.finite(ge$mean_all)))
# separable 2-D HSGP grid (grid_mode 2), G_axis > 128 so several column tiles run; fp64 and mixed
p4 <- brmscuda_parse_model(yb ~ x1 + x2 + I(x1 * x2) + I(x1^2), d, prior = pr_b)
Ga <- 130L
for (prec in c("fp64", "mixed")) {
  sep <- brmscuda_run_raw(p4$spec_ints, B = 1L, N_vec = p4$N, N_max = p4$N, M = p4$M, D = p4$D,
                          X_row = as.numeric(t(p4$X)), Y = p4$Y, col_group = p4$col_group,
                          fixed_priors = p4$fixed_priors, hyper_priors = p4$hyper_priors, chains = 2L,
                          warmup = 20L, post_per_chain = 20L, seeds = 4L, fp32_gemv = prec, grid_mode = 2L,
                          G = Ga * Ga, G_axis = Ga, k_gp = 2L, grid_in1 = rnorm(Ga * 2), grid_in2 = rnorm(Ga * 2),
                          weights_mode = 1L, devices = 0L, device_weights = 1)
  stopifnot(all(is.finite(sep$epred_mean)), length(sep$epred_mean) == Ga * Ga)
}
cat("sanitizer_smoke: all kernel paths ran\n")
