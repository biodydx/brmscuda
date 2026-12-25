test_that("brm_cuda() returns a brmsfit that brms post-processing accepts", {
  skip_on_cran()
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  skip_if_not_installed("rstan")
  set.seed(7); n <- 150
  d <- data.frame(x1 = rnorm(n), x2 = runif(n), g = factor(sample(1:6, n, TRUE)))
  d$y <- rbinom(n, 1, plogis(0.2 + 0.7 * d$x1 + sin(3 * d$x2)))
  fit <- brm_cuda(y ~ x1 + s(x2, k = 5) + (1 | g), data = d, family = brms::bernoulli(),
                  prior = brms::prior(normal(0, 1), class = b), chains = 2, iter = 400, seed = 5,
                  control = list(adapt_delta = 0.9))
  expect_s3_class(fit, "brmsfit")
  expect_equal(brms::ndraws(fit), 400)
  expect_equal(brms::nchains(fit), 2)
  expect_equal(brms::control_params(fit)$adapt_delta, 0.9)
  dd <- posterior::as_draws_df(fit)
  expect_true(all(c("b_Intercept", "b_x1", "bs_sx2_1", "sds_sx2_1", "sd_g__Intercept",
                    "r_g[1,Intercept]", "lprior", "lp__") %in% names(dd)))
  expect_true(all(is.finite(dd$lp__)))
  expect_equal(dim(brms::posterior_epred(fit)), c(400L, n))
  np <- brms::nuts_params(fit)
  expect_setequal(unique(as.character(np$Parameter)),
                  c("accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__", "divergent__", "energy__"))
  expect_s3_class(suppressWarnings(brms::loo(fit)), "loo")
  expect_s3_class(summary(fit), "brmssummary")
  # same seed, same draws
  fit2 <- brm_cuda(y ~ x1 + s(x2, k = 5) + (1 | g), data = d, family = brms::bernoulli(),
                   prior = brms::prior(normal(0, 1), class = b), chains = 2, iter = 400, seed = 5,
                   control = list(adapt_delta = 0.9))
  expect_identical(posterior::as_draws_df(fit2)$b_x1, dd$b_x1)
})

test_that("brm_cuda() rejects brm() arguments it cannot honour", {
  d <- data.frame(y = c(0, 1, 1, 0), x = 1:4)
  f <- function(...) brm_cuda(y ~ x, data = d, family = brms::bernoulli(), fallback = "error", ...)
  expect_error(f(sample_prior = "yes"), "sample_prior")
  expect_error(f(algorithm = "meanfield"), "algorithm")
})


# Clean-room report (2026-12-11): smooth-only models crashed (`vars$b` partially matched
# `vars$bs`), and prior = NULL failed for models with fixed effects.
test_that("brm_cuda works without fixed effects and with prior = NULL", {
  skip_on_cran()
  if (!isTRUE(tryCatch(cuda_available(), error = function(e) FALSE))) skip("no CUDA GPU")
  set.seed(2024); x <- runif(150)
  d <- data.frame(x, y = sin(2 * pi * x) + rnorm(150, 0, 0.4), g = factor(sample(1:5, 150, TRUE)))
  d$yb <- rbinom(150, 1, 0.4)
  op <- options(brmscuda.verbose = FALSE); on.exit(options(op))
  f1 <- brm_cuda(y ~ s(x, k = 8), data = d, prior = brms::prior(normal(0, 2), class = b),
                 chains = 1, iter = 200, seed = 1)
  expect_s3_class(f1, "brmsfit")
  expect_true(all(c("b_Intercept", "bs_sx_1", "sds_sx_1") %in% brms::variables(f1)))
  expect_false(anyNA(posterior::as_draws_df(f1)$lprior))
  for (f in list(y ~ x, y ~ s(x, k = 6), yb ~ 1 + (1 | g), y ~ x + (1 | g))) {
    fam <- if (all.vars(f)[1] == "yb") brms::bernoulli() else gaussian()
    fit <- brm_cuda(f, data = d, family = fam, chains = 1, iter = 200, seed = 1)
    expect_s3_class(fit, "brmsfit")
    expect_false(anyNA(posterior::as_draws_df(fit)$lp__))
  }
  # flat priors stay flat
  fit <- brm_cuda(y ~ x, data = d, chains = 1, iter = 200, seed = 1)
  ps <- brms::prior_summary(fit)
  expect_true(all(ps$prior[ps$class == "b"] == ""))
})
