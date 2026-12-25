# The functions of version 0.1: names, arguments and results.

sim01 <- function(n = 60L) {
  set.seed(11)
  d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), g = factor(rep(1:6, length.out = n)))
  d$y <- rbinom(n, 1, plogis(0.3 * d$x1))
  d$n <- 10L
  d$k <- rbinom(n, 10, 0.4)
  d$yc <- rnorm(n, 0.5 * d$x1)
  d$cnt <- rpois(n, 3)
  d
}
pri01 <- c(brms::prior(normal(0, 2), class = b), brms::prior(normal(0, 2), class = Intercept))
models01 <- function() list(
  list(y ~ x1 + x2, brms::bernoulli(), pri01),
  list(k | trials(n) ~ x1, stats::binomial(), pri01),
  list(cnt ~ x1 + (1 + x2 || g), stats::poisson(), c(pri01, brms::prior(exponential(1), class = sd))),
  list(yc ~ x1 + s(x2, k = 6) + (1 | g), stats::gaussian(), c(pri01, brms::prior(student_t(3, 0, 1), class = sigma))),
  list(y ~ t2(x1, x2, k = 4), brms::bernoulli(), pri01),
  list(yc ~ x1 + gp(x2, k = 6, c = 1.5, cov = "matern32"), stats::gaussian(), pri01),
  list(y ~ (1 | g), brms::bernoulli(), pri01[2, ])
)

test_that("parameter names and their order are those of 0.1", {
  d <- sim01()
  for (m in models01()) {
    old <- brmscuda_parse_model(m[[1]], d, family = m[[2]], prior = m[[3]])
    sc <- old$scalar_names
    expect_identical(brmscuda_param_names(m[[1]], d, family = m[[2]], prior = m[[3]]),
                     c("Intercept", if (length(sc) > 1L) paste0("log_", sc[-1L]), old$col_names), label = deparse(m[[1]]))
  }
  # models that 0.1 did not have: one distinct name per parameter
  more <- list(list(yc ~ x1 + (1 + x1 | g), stats::gaussian()), list(yc ~ 0 + x1, brms::student()),
               list(brms::bf(yc ~ x1, sigma ~ x2), stats::gaussian()), list(cnt ~ mo(k), stats::poisson()))
  for (m in more) {
    nm <- brmscuda_param_names(m[[1]], d, family = m[[2]])
    expect_length(nm, brmscuda_ir(m[[1]], d, m[[2]])$D)
    expect_false(anyDuplicated(nm) > 0L || anyNA(nm))
  }
})

test_that("brmscuda_check_model() and brmscuda_supported() describe the present engines", {
  d <- sim01()
  expect_s3_class(brmscuda_supported(), "tbl_df")
  expect_named(brmscuda_supported(), c("area", "supported", "notes"))
  for (m in models01()) expect_length(brmscuda_check_model(m[[1]], d, m[[2]], m[[3]]), 0L)
  expect_length(brmscuda_check_model(yc ~ x1 + (1 + x1 | g), d, brms::student()), 0L)
  expect_error(brmscuda_check_model(y ~ x1, d, brms::bernoulli(), prior = brms::prior(lasso(1), class = b)), "not supported")
  p <- brmscuda_check_model(y ~ x1, d, brms::bernoulli(), prior = brms::prior(lasso(1), class = b), error = FALSE)
  expect_type(p, "character")
  expect_gt(length(p), 0L)
})

test_that("the 0.1 kernel applies Student-t priors on coefficients exactly", {
  d <- data.frame(y = rep(0:1, 10), x = 1:20, z = (1:20)^2)
  p <- c(brms::prior(student_t(4, 0.3, 1.2), class = b), brms::prior(normal(-0.2, 0.5), class = b, coef = z))
  expect_equal(brmscuda_parse_model(y ~ x + z, d, prior = p)$fixed_priors, c(0.3, 1.2, -0.2, 0.5, 4, 0))
  expect_error(brmscuda_parse_model(y ~ x, d, prior = brms::prior(cauchy(0, 1), class = b)), "not supported")
  expect_error(brmscuda_parse_model(y ~ x + (1 + x | z), d), "correlated")
})

test_that("two-arm integration respects symmetry and observed counts", {
  x <- brmscuda_quadrature(c(26, 26, 51), c(26, 51, 26))
  expect_equal(x$pr_benefit[1], 0.5, tolerance = 1e-9)
  expect_equal(sum(x$pr_benefit[2:3]), 1, tolerance = 1e-9)
  expect_equal(x$rate_control[2], x$rate_treat[3], tolerance = 1e-9)
  expect_gt(x$pr_benefit[2], 0.99)
  expect_error(brmscuda_quadrature(-1, 50), "counts")
  expect_error(brmscuda_quadrature(1, 101), "counts")
  expect_error(brmscuda_quadrature(1:2, 1), "counts")
})

test_that("Rhat of the 0.1 kernel matches posterior::rhat", {
  set.seed(5)
  a <- array(rnorm(4 * 200 * 3), c(200, 4, 3))
  a[, 1, 2] <- a[, 1, 2] + 0.5
  a[, , 3] <- round(a[, , 3])
  expect_equal(brmscuda:::.rhat_rank_arr(a), apply(a, 3, posterior::rhat), tolerance = 1e-10)
})

skip_if_not(cuda_available(), "no usable GPU")

test_that("both engines have the same density, in every precision", {
  d <- sim01()
  set.seed(3)
  for (m in models01()) {
    p <- brmscuda_parse_model(m[[1]], d, family = m[[2]], prior = m[[3]])
    q <- matrix(rnorm(5 * p$D, sd = 0.6), 5)
    new <- brmscuda_log_prob(m[[1]], d, m[[2]], m[[3]], q = q)
    old <- brmscuda:::.kernel01_log_prob(p, q)
    lab <- deparse(m[[1]])
    expect_lt(sd(new$lp - old$lp), 1e-8, label = lab)
    expect_equal(unname(new$grad), unname(old$grad), tolerance = 1e-9, label = lab)
    expect_identical(colnames(new$grad), brmscuda_param_names(m[[1]], d, m[[2]], m[[3]]))
  }
  m <- models01()[[1]]
  q <- matrix(rnorm(9), 3)
  f <- function(..., at = q) brmscuda_log_prob(m[[1]], d, m[[2]], m[[3]], q = at, ...)
  ref <- f()
  mix <- f(fp32 = "mixed")
  expect_identical(mix$lp, ref$lp)
  expect_equal(mix$grad, ref$grad, tolerance = 1e-5)
  expect_equal(f(fp32 = TRUE)$lp, ref$lp, tolerance = 1e-5)
  expect_equal(f(at = q[1, ])$lp, ref$lp[1])
  expect_error(brmscuda_log_prob(m[[1]], d, m[[2]], m[[3]], q = 1:2), "3 columns")
})

test_that("brm_cuda_draws() returns a brmscuda_fit that agrees with brm_cuda()", {
  d <- sim01(200)
  a <- brm_cuda_draws(y ~ x1 + x2, d, prior = pri01, newdata = d[1:3, ], theta = 0.5, chains = 4, warmup = 500, iter = 3000, seed = 3)
  expect_s3_class(a, "brmscuda_fit")
  expect_named(a, c("formula", "family", "parsed", "draws", "weights", "newdata_pred", "diagnostics", "mcmc_args"))
  expect_identical(posterior::variables(posterior::as_draws_array(a)), c("b_Intercept", "b_x1", "b_x2", "Intercept", "lp__"))
  expect_output(print(a), "Draws")
  expect_s3_class(summary(a), "draws_summary")
  b <- brm_cuda(y ~ x1 + x2, d, family = brms::bernoulli(), prior = pri01, chains = 4, warmup = 500, iter = 3000, seed = 4)
  sa <- posterior::summarise_draws(a$draws, "mean", "sd")[1:3, ]
  fb <- brms::fixef(b)
  expect_lt(max(abs(sa$mean - fb[, "Estimate"]) / fb[, "Est.Error"]), 0.1)
  expect_equal(sa$sd, unname(fb[, "Est.Error"]), tolerance = 0.06)
  expect_equal(a$newdata_pred$epred_mean, unname(colMeans(cuda_epred(a, d[1:3, ]))), tolerance = 1e-5)
  k <- brm_cuda_draws(k | trials(n) ~ x1, d, family = stats::binomial(), prior = pri01, chains = 2, iter = 700, warmup = 400)
  expect_equal(mean(cuda_epred(k)), mean(d$k), tolerance = 0.1)   # counts, as in brms
})

test_that("batch results can be read as in 0.1", {
  sets <- lapply(1:4, function(i) { d <- sim01(80 + i); d$y <- rbinom(nrow(d), 1, plogis(d$x1 * i / 4)); d })
  nd <- data.frame(x1 = c(-1, 0, 1), x2 = 0)
  for (engine in c("auto", "general", "legacy")) {
    f <- brm_cuda_batch(y ~ x1 * x2, sets, family = brms::bernoulli(), prior = pri01, newdata_list = nd, theta = 0.5,
                        iter = 1500, warmup = 500, return_weights = TRUE, engine = engine, fp32_gemv = "mixed",
                        diagnostics = "full", devices = "all")
    expect_identical(dim(f$weights), c(3000L, 4L, 4L))
    expect_identical(dimnames(f$weights)[[2]], c("Intercept", "b_x1", "b_x2", "b_x1:x2"))
    expect_identical(dim(f$predictions$epred_mean), c(4L, 3L))
    eta <- f$weights[, "Intercept", 2] + f$weights[, "b_x1", 2] * (1 - mean(sets[[2]]$x1)) -
      f$weights[, "b_x2", 2] * mean(sets[[2]]$x2) - f$weights[, "b_x1:x2", 2] * mean(sets[[2]]$x1 * sets[[2]]$x2)
    expect_equal(f$predictions$epred_mean[2, 3], mean(plogis(eta)), tolerance = 1e-5)
    expect_equal(f$predictions$pr_exceed[2, 3], mean(plogis(eta) >= 0.5), tolerance = 2e-3)
    if (engine == "auto") ref <- f else expect_lt(max(abs(f$predictions$epred_mean - ref$predictions$epred_mean)), 0.02)
    if (engine != "legacy") {
      expect_equal(f$predictions[[2]]$epred_mean, f$predictions$epred_mean[2, ])
      again <- cuda_batch_epred(f, nd)
      expect_equal(again[[2]]$epred_mean, f$predictions[[2]]$epred_mean, tolerance = 1e-5)
    }
  }
})

test_that("brmscuda_group_epred() averages over groups of rows", {
  d <- sim01(50)
  p <- brmscuda_parse_model(y ~ x1 + x2, d, prior = pri01)
  X <- as.numeric(t(p$X))
  raw <- function(mode) brmscuda_run_raw(
    p$spec_ints, B = 1L, N_vec = p$N, N_max = p$N, M = p$M, D = p$D, X_row = X, Y = p$Y, col_group = p$col_group,
    fixed_priors = p$fixed_priors, hyper_priors = p$hyper_priors, chains = 2L, warmup = 200L, post_per_chain = 100L,
    seeds = 5L, weights_mode = mode, devices = 0L)
  w <- t(matrix(raw(1L)$weights, p$M + 1L))
  mu <- plogis(tcrossprod(w[, -1], p$X) + w[, 1])
  raw(2L)
  inside <- as.integer(d$x1 > 0)
  g <- brmscuda_group_epred(0L, 0L, 1L, p$N, 2L, p$M, 200L, p$N, inside, X, 2L, as.numeric(t(p$X[1:2, ])))
  expect_equal(g$mean_all, rowMeans(mu), tolerance = 1e-5)
  expect_equal(g$mean_in, rowMeans(mu[, inside == 1]), tolerance = 1e-5)
  expect_equal(g$mean_out, rowMeans(mu[, inside == 0]), tolerance = 1e-5)
  expect_equal(g$new_mean, unname(colMeans(mu[, 1:2])), tolerance = 1e-5)
  raw(2L)   # the weights on the GPU are used once
  s <- brmscuda_score_subgroups(0L, 0L, 1L, p$N, 2L, p$M, 200L, p$N, inside, X, 2L, as.numeric(t(p$X[1:2, ])))
  expect_identical(unname(s), unname(g))
  expect_named(s, c("p_ALL", "p_R", "p_NR", "p_pop_mean"))
})

test_that("brmscuda_tune(), brmscuda_tuning() and brmscuda_occupancy() work; tuning leaves the draws alone", {
  old <- options(brmscuda.cache_dir = NULL)
  on.exit(options(old))
  d <- sim01(40)
  o <- brmscuda_occupancy(M = 5L, N_max = 40L)
  expect_named(o, c("variant", "chains_per_sm", "sm_count", "chains_on_gpu"))
  expect_true(all(o$chains_per_sm > 0L))
  r <- brmscuda_tune(yc ~ x1, d, family = stats::gaussian(), prior = pri01, devices = 0L, n_datasets = 4L, chains = 1L,
                     warmup = 20L, iter = 40L, save = FALSE, verbose = FALSE)
  expect_named(r, c("device_id", "name", "variant", "chains_per_sm", "datasets", "gpu_s", "fits_per_s", "best"))
  expect_identical(sum(r$best), 1L)
  expect_named(brmscuda_tuning(), c("gpu", "shape", "variant", "fits_per_s"))
  draws <- lapply(c(4L, 12L), function(v) {
    brmscuda:::.set_variant(0L, v)
    on.exit(brmscuda:::.set_variant(0L, 0L))
    withr::with_options(list(brmscuda.tune = FALSE), brm_cuda_draws(y ~ x1, d, prior = pri01, chains = 2, iter = 200, warmup = 100)$draws)
  })
  expect_identical(draws[[1]], draws[[2]])
})

test_that("brmscuda_check_density() passes against Stan", {
  skip_if_not_installed("cmdstanr")
  skip_if(is.null(cmdstanr::cmdstan_version(error_on_NA = FALSE)), "CmdStan is not installed")
  skip_if_not(nzchar(Sys.getenv("BRMSCUDA_SLOW_TESTS")), "slow; set BRMSCUDA_SLOW_TESTS")
  d <- sim01()
  m <- models01()
  for (k in c(3L, 4L, 6L)) {
    r <- brmscuda_check_density(m[[k]][[1]], d, m[[k]][[2]], m[[k]][[3]], include_fp32 = k == 4L)
    expect_true(r$pass, label = deparse(m[[k]][[1]]))
  }
  # a model that 0.1 did not have, with flat priors
  expect_true(brmscuda_check_density(brms::bf(yc ~ x1 + (1 + x1 | g), sigma ~ x2), d, stats::gaussian())$pass)
})
