# These tests are about the kernel of 0.1.
brm_cuda_batch <- function(..., fp32_gemv = "mixed") {
  brmscuda::brm_cuda_batch(..., fp32_gemv = fp32_gemv, engine = "legacy", fallback = "error")
}

# Regression tests for the v0.0.1 review fixes (BUG-001 ... BUG-013).

# ---- BUG-001: split-Rhat ------------------------------------------------------

test_that("rank-normalised split-Rhat matches posterior::rhat", {
  set.seed(1)
  for (k in 1:5) {
    x <- matrix(rnorm(400 * 4), 400, 4)
    if (k > 2) x[, 1] <- x[, 1] + k / 4 # a shifted chain
    if (k == 5) x <- exp(x)             # skewed draws
    expect_equal(brmscuda:::.rhat_rank(x), posterior::rhat(x), tolerance = 1e-8)
  }
  x <- matrix(rnorm(401 * 3), 401, 3) # odd number of iterations
  expect_equal(brmscuda:::.rhat_rank(x), posterior::rhat(x), tolerance = 1e-8)
})

test_that("Rhat is NA for constant or non-finite draws and Inf for stuck chains", {
  expect_true(is.na(brmscuda:::.rhat_rank(matrix(1, 100, 4))))
  x <- matrix(rnorm(400), 100, 4); x[5, 2] <- NA
  expect_true(is.na(brmscuda:::.rhat_rank(x)))
  x[5, 2] <- Inf
  expect_true(is.na(brmscuda:::.rhat_rank(x)))
  stuck <- matrix(rep(c(0, 1, 2, 3), each = 100), 100, 4)
  expect_equal(brmscuda:::.rhat_rank(stuck), Inf)
})

test_that(".max_rhat does not drop NA and names the worst parameter", {
  set.seed(2)
  arr <- array(rnorm(200 * 3 * 3), c(200, 3, 3))
  arr[, 2, 3] <- arr[, 2, 3] + 5
  r <- brmscuda:::.max_rhat(arr, c("a", "b", "c"))
  expect_equal(r$worst, "c")
  expect_gt(r$max_rhat, 1.5)
  arr[, , 2] <- 0
  r <- brmscuda:::.max_rhat(arr, c("a", "b", "c"))
  expect_true(is.na(r$max_rhat))
  expect_equal(r$worst, "b")
})

# ---- BUG-012 / BUG-013: argument validation and seeds ---------------------------

test_that("MCMC arguments are validated", {
  v <- brmscuda:::.validate_mcmc_args
  expect_error(v(0, 100, 200, 1, 0.9, 10), "chains")
  expect_error(v(2.5, 100, 200, 1, 0.9, 10), "chains")
  expect_error(v(2, 100, 100, 1, 0.9, 10), "strictly greater")
  expect_error(v(2, 100, 200, 0, 0.9, 10), "thin")
  expect_error(v(2, 100, 200, 1, 1, 10), "adapt_delta")
  expect_error(v(2, 100, 200, 1, 0.9, 16), "max_treedepth")
  expect_error(v(2, 100, 102, 1, 0.9, 10), "at least 4")
  ok <- v(2, 100, 300, 2, 0.9, 10)
  expect_equal(ok$post_per_chain, 100L)
  expect_error(brmscuda:::.validate_theta(c(0.1, 0.2)), "theta")
  expect_error(brmscuda:::.validate_devices(-1), "device")
})

test_that("seeds never overflow to NA", {
  s <- brmscuda:::.validate_seeds(.Machine$integer.max, 5)
  expect_false(anyNA(s))
  expect_type(s, "integer")
  expect_equal(length(unique(s)), 5L)
  expect_error(brmscuda:::.validate_seeds(NA_real_, 2), "whole")
  expect_error(brmscuda:::.validate_seeds(1:3, 2), "length")
})

# ---- BUG-003: intercept-free models -------------------------------------------

test_that("models without the centred intercept are rejected", {
  set.seed(3)
  d <- data.frame(y = rbinom(40, 1, 0.5), x = rnorm(40), z = rnorm(40))
  pr <- brms::prior(normal(0, 1), class = b)
  for (f in list(y ~ 0 + x, y ~ x - 1, y ~ 0 + Intercept + x)) {
    expect_error(brmscuda_parse_model(f, d, prior = pr), "centred intercept", info = deparse(f))
  }
  expect_length(brmscuda_check_model(y ~ x + z, d, prior = pr, error = FALSE), 0L)
})

# ---- BUG-005 / BUG-006 / BUG-010: batch data checks (no GPU needed) -------------

test_that("batch rejects empty data and mismatched designs", {
  set.seed(4)
  mk <- function(n) data.frame(y = rbinom(n, 1, 0.5), x = rnorm(n))
  pr <- brms::prior(normal(0, 1), class = b)
  expect_error(brm_cuda_batch(y ~ x, list(mk(30), mk(30)[0, ]), prior = pr), "no rows")
  expect_error(brmscuda:::.normalise_newdata_list(list(mk(3), mk(4)), 2), "same number of rows")
  expect_error(brmscuda:::.normalise_newdata_list(list(mk(3)), 2), "length")

  p1 <- list(M = 2L, col_names = c("b_fa", "b_fb"), col_group = c(0L, 0L), K_fixed = 2L)
  des <- list(X = matrix(0, 3, 2), col_names = c("b_fa", "b_fc"), col_group = c(0L, 0L), K_fixed = 2L)
  expect_error(brmscuda:::.check_signature(des, p1, 2L), "same model structure")
  des$col_names <- p1$col_names
  expect_silent(brmscuda:::.check_signature(des, p1, 2L))
})

# ---- BUG-004: data-dependent default priors ------------------------------------

test_that("data-dependent brms default priors are detected", {
  set.seed(5)
  d <- data.frame(y = rnorm(40, 10, 3), x = rnorm(40))
  fi <- brmscuda:::.map_family_id(gaussian())
  skel <- suppressMessages(brms::brm(y ~ x, d, family = gaussian(),
                                     prior = brms::prior(normal(0, 1), class = b), empty = TRUE))
  dd <- brmscuda:::.data_dependent_defaults(skel, fi)
  expect_true(all(c("Intercept", "sigma") %in% dd$class))
  pr_all <- c(brms::prior(normal(0, 1), class = b), brms::prior(normal(10, 5), class = Intercept),
              brms::prior(student_t(3, 0, 3), class = sigma))
  skel2 <- suppressMessages(brms::brm(y ~ x, d, family = gaussian(), prior = pr_all, empty = TRUE))
  expect_null(brmscuda:::.data_dependent_defaults(skel2, fi))
  # bernoulli defaults do not depend on the data
  db <- data.frame(y = rbinom(40, 1, 0.5), x = rnorm(40))
  fb <- brmscuda:::.map_family_id(brms::bernoulli())
  skel3 <- suppressMessages(brms::brm(y ~ x, db, family = brms::bernoulli(), empty = TRUE))
  expect_null(brmscuda:::.data_dependent_defaults(skel3, fb))
  # binomial with trials(): formula needs its family to be parsed
  dn <- data.frame(n = sample(5:9, 40, TRUE), x = rnorm(40)); dn$y <- rbinom(40, dn$n, 0.4)
  fn <- brmscuda:::.map_family_id(binomial())
  skel4 <- suppressMessages(brms::brm(y | trials(n) ~ x, dn, family = binomial(),
                                      prior = brms::prior(normal(0, 1), class = b), empty = TRUE))
  expect_null(brmscuda:::.data_dependent_defaults(skel4, fn))
  # gp(): brms's default lscale prior depends on the spacing of distinct inputs
  dg <- data.frame(y = rbinom(40, 1, 0.5), x = rnorm(40))
  skel5 <- suppressMessages(brms::brm(y ~ gp(x, k = 5, c = 1.5), dg, family = brms::bernoulli(), empty = TRUE))
  expect_equal(brmscuda:::.data_dependent_defaults(skel5, fb)$class, "lscale")
})

# ---- BUG-011: flat b prior policy -----------------------------------------------

test_that("the flat-b replacement names coefficients and can be made an error", {
  set.seed(6)
  d <- data.frame(y = rbinom(40, 1, 0.5), x = rnorm(40), z = rnorm(40))
  env <- brmscuda:::.BRMSCUDA_ENV
  env$flat_b_msg <- NULL
  expect_message(brmscuda_parse_model(y ~ x + z, d), "b_x, b_z")
  op <- options(brmscuda.flat_b = "error"); on.exit(options(op))
  expect_error(brmscuda_parse_model(y ~ x + z, d), "flat")
  expect_silent(brmscuda_parse_model(y ~ x + z, d, prior = brms::prior(normal(0, 2), class = b)))
})

# ---- GPU tests -----------------------------------------------------------------

skip_if_no_gpu <- function() {
  testthat::skip_on_cran()
  if (!isTRUE(tryCatch(cuda_available(), error = function(e) FALSE))) testthat::skip("no CUDA GPU")
}

test_that("Poisson log density and gradient are exact at large eta (BUG-007)", {
  skip_if_no_gpu()
  d <- data.frame(y = c(0L, 3L, 7L, 2L))
  pr <- brms::prior(normal(0, 10), class = Intercept)
  r <- brmscuda_log_prob(y ~ 1, d, family = poisson(), prior = pr, q = matrix(c(24, 25), ncol = 1))
  ll <- function(e) sum(d$y * e - exp(e)) - 0.5 * (e / 10)^2
  expect_equal(diff(r$lp), ll(25) - ll(24), tolerance = 1e-10)
  expect_equal(unname(r$grad[2, 1]), sum(d$y - exp(25)) - 25 / 100, tolerance = 1e-10)
})

test_that("batch: intercept-only predictions, full diagnostics, NA-free N (BUG-002/005/009)", {
  skip_if_no_gpu()
  set.seed(7)
  dl <- replicate(3, data.frame(y = rbinom(50, 1, 0.3)), simplify = FALSE)
  out <- brm_cuda_batch(y ~ 1, dl, prior = brms::prior(normal(0, 2), class = Intercept),
                        newdata_list = data.frame(k = 1:4), theta = 0.3,
                        chains = 2, warmup = 200, iter = 400, seeds = 11)
  expect_equal(dim(out$predictions$epred_mean), c(3L, 4L))
  expect_equal(dim(out$predictions$pr_exceed), c(3L, 4L))
  expect_true(all(out$predictions$epred_mean > 0.1 & out$predictions$epred_mean < 0.6))
  expect_equal(out$diagnostics$N, rep(50L, 3))
  expect_equal(out$diagnostics_scope$mode, "full")

  # A model with more parameters than the 11 summary slots: full mode monitors all of them.
  dl2 <- replicate(2, {
    d <- as.data.frame(matrix(rnorm(80 * 14), 80, 14)); d$y <- rbinom(80, 1, 0.5); d
  }, simplify = FALSE)
  f <- stats::as.formula(paste("y ~", paste0("V", 1:14, collapse = " + ")))
  out2 <- brm_cuda_batch(f, dl2, prior = brms::prior(normal(0, 1), class = b),
                         chains = 2, warmup = 200, iter = 400, seeds = 3, diagnostics = "full")
  expect_equal(out2$diagnostics_scope$n_parameters_monitored, 15L)
  expect_false(anyNA(out2$diagnostics$max_rhat))
  out3 <- brm_cuda_batch(f, dl2, prior = brms::prior(normal(0, 1), class = b),
                         chains = 2, warmup = 200, iter = 400, seeds = 3, diagnostics = "summary")
  expect_equal(out3$diagnostics_scope$n_parameters_monitored, 11L)
})

test_that("binomial batch runs with the default-prior check (trials() formula)", {
  skip_if_no_gpu()
  set.seed(10)
  dl <- replicate(2, { d <- data.frame(n = sample(5:9, 40, TRUE), x = rnorm(40)); d$y <- rbinom(40, d$n, 0.4); d },
                  simplify = FALSE)
  out <- brm_cuda_batch(y | trials(n) ~ x, dl, family = binomial(), prior = brms::prior(normal(0, 1), class = b),
                        chains = 2, warmup = 100, iter = 200, seeds = 1)
  expect_equal(out$B, 2L)
})

test_that("batch stops on unset data-dependent default priors (BUG-004)", {
  skip_if_no_gpu()
  set.seed(8)
  dl <- replicate(2, data.frame(y = rnorm(30, 50, 10), x = rnorm(30)), simplify = FALSE)
  expect_error(brm_cuda_batch(y ~ x, dl, family = gaussian(), prior = brms::prior(normal(0, 5), class = b),
                              chains = 2, warmup = 100, iter = 200),
               "depends? on the data")
})

test_that("binomial cuda_epred returns trials * p (BUG-008)", {
  skip_if_no_gpu()
  set.seed(9)
  d <- data.frame(n = sample(5:20, 40, TRUE), x = rnorm(40))
  d$y <- rbinom(40, d$n, plogis(0.2 + 0.5 * d$x))
  fit <- brm_cuda_draws(y | trials(n) ~ x, d, family = binomial(), prior = brms::prior(normal(0, 1), class = b),
                        chains = 2, warmup = 200, iter = 400, seed = 1)
  p <- plogis(cuda_linpred(fit))
  mu <- cuda_epred(fit)
  expect_equal(mu, sweep(p, 2L, d$n, `*`))
  nd <- data.frame(x = c(0, 1), n = c(10L, 30L))
  mu_nd <- cuda_epred(fit, newdata = nd)
  expect_equal(mu_nd[, 2] / 30, plogis(cuda_linpred(fit, newdata = nd))[, 2])
})

test_that("vectorised Rhat matches posterior, including ties and several parameters", {
  skip_if_not_installed("posterior")
  set.seed(11)
  arr <- array(rnorm(301 * 4 * 5), c(301, 4, 5))
  arr[, , 2] <- round(arr[, , 2], 1)                 # many ties
  arr[, 3, 4] <- arr[, 3, 4] + 2                     # one chain off
  arr[, , 5] <- 7                                    # constant
  ref <- vapply(1:4, function(p) posterior::rhat(arr[, , p]), 0)
  got <- brmscuda:::.rhat_rank_arr(arr)
  expect_equal(got[1:4], ref, tolerance = 1e-12)
  expect_true(is.na(got[5]))
  m <- brmscuda:::.max_rhat_cols(matrix(c(1.01, 1.2, NA, 1.0, 1.003, 1.002), 2), c("a", "b"))
  expect_equal(m$max_rhat, c(1.2, NA, 1.003))
  expect_equal(m$worst, c("b", "a", "a"))
})

test_that("stacked data preparation gives the per-dataset designs", {
  set.seed(12)
  mk <- function(n) {
    d <- data.frame(x = rnorm(n), f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c")),
                    n = sample(5:9, n, TRUE))
    d$f[1:3] <- c("a", "b", "c"); d$k <- rbinom(n, d$n, 0.3); d
  }
  dl <- lapply(c(40, 55, 47), mk)
  nd <- data.frame(x = c(-1, 0, 1), f = factor(c("a", "b", "c"), levels = c("a", "b", "c")), n = 5L)
  p1 <- brmscuda_parse_model(k | trials(n) ~ x * f + I(x^2), data = dl[[1]], family = stats::binomial(),
                             prior = brms::prior(normal(0, 1), class = b), newdata = nd)
  fast <- brmscuda:::.make_fast_standata(p1$skel)
  vars <- brmscuda:::.model_vars(p1$formula, dl[[1]])
  stk <- brmscuda:::.stacked_designs(fast, p1$skel, dl, rep(list(nd), 3), vars, p1$M)
  expect_false(is.null(stk))
  for (b in 1:3) {
    ref <- brmscuda:::.fast_design(fast, dl[[b]], nd)
    one <- brmscuda:::.stacked_one(stk, b, p1$M, nrow(nd))
    expect_true(brmscuda:::.fast_matches(one, ref))
  }
  # Not stacked: data-dependent terms, or a dataset with different categories.
  expect_false(brmscuda:::.stackable(brms::brm(y ~ poly(x, 2), data = data.frame(y = rbinom(20, 1, .5), x = rnorm(20)),
                                               family = brms::bernoulli(), empty = TRUE)))
  dl2 <- dl; dl2[[2]]$f <- factor(rep("a", nrow(dl2[[2]])), levels = c("a", "b", "c"))
  expect_false(brmscuda:::.same_categories(dl2, vars))
})
