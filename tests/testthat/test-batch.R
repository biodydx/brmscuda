# Item 16: Batched general-engine NUTS tests (structure compiled once, ragged N,
# lockstep GPU batch sampling, newdata predictions, draws recovery).

test_that("brm_cuda_batch() runs on the new general engine with ragged N", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  set.seed(1601)
  N_vec <- c(50L, 75L, 60L, 90L)
  d_list <- lapply(N_vec, function(N) {
    x1 <- rnorm(N)
    data.frame(y = 0.5 + 0.8 * x1 + rnorm(N, 0, 0.6), x1 = x1)
  })
  nd <- data.frame(x1 = c(-1, 0, 1))
  res <- brm_cuda_batch(
    y ~ x1, data_list = d_list, family = stats::gaussian(),
    prior = c(brms::prior_string("normal(0, 2)", class = "b"),
              brms::prior_string("normal(0, 2)", class = "Intercept")),
    newdata_list = nd, theta = 0.5,
    chains = 3L, warmup = 300L, iter = 600L, seeds = 42L,
    return_draws = TRUE
  )
  expect_s3_class(res, "brmscuda_batch")
  expect_identical(res$B, 4L)
  expect_identical(res$diagnostics$N, N_vec)
  expect_equal(sum(res$diagnostics$init_fail), 0L)
  expect_lt(max(res$diagnostics$max_rhat), 1.05)
  expect_equal(length(res$predictions), 4L)
  expect_equal(length(res$draws), 4L)
  # Posterior mean slope close to 0.8 across all 4 ragged datasets
  b_means <- vapply(res$draws, function(X) mean(X$b[, 1L]), numeric(1))
  expect_true(all(abs(b_means - 0.8) < 0.35))
  # Predictions increase monotonically with x1
  for (b in seq_len(4L)) {
    expect_lt(res$predictions[[b]]$epred_mean[1L], res$predictions[[b]]$epred_mean[3L])
  }
})

test_that("the covariates of a GP may differ between the datasets of a batch", {
  # centre, scale and boundary of the basis are computed from the covariates
  set.seed(1603)
  sim <- function(i, two) {
    d <- data.frame(x1 = rnorm(80, 0, i), x2 = runif(80, 0, i))
    d$y <- rbinom(80, 1, plogis(sin(d$x1 / i) + if (two) d$x2 / i else 0))
    d
  }
  forms <- list(y ~ gp(x1, k = 6, c = 1.5), y ~ gp(x1, x2, k = 4, c = 1.5))
  for (f in forms) {
    sigs <- lapply(1:2, function(i) brmscuda:::.batch_signature(
      brms::standata(f, data = sim(i, TRUE), family = brms::bernoulli())))
    expect_identical(sigs[[1L]], sigs[[2L]])
  }
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  for (f in forms) {
    dl <- lapply(1:3, sim, two = length(all.vars(f)) > 2L)
    nd <- lapply(dl, function(d) d[1:5, c("x1", "x2")])
    fit <- function(i) suppressWarnings(brm_cuda_batch(
      f, dl[i], family = brms::bernoulli(), prior = brms::prior_string("normal(0, 1)", class = "sdgp"),
      newdata_list = nd[i], chains = 2L, warmup = 200L, iter = 400L, seeds = c(11L, 12L, 13L)[i],
      check_default_priors = FALSE, fallback = "error"))
    all3 <- fit(1:3)
    for (i in 1:3) {
      expect_equal(all3$predictions[[i]]$epred_mean, fit(i)$predictions[[1L]]$epred_mean, tolerance = 1e-6)
    }
  }
})

test_that("batch predictions on the GPU agree with brms", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  set.seed(1604)
  sim <- function(i) {
    n <- 70L + 10L * i
    d <- data.frame(x = rnorm(n, 2), z = runif(n), g = factor(rep_len(c("a", "b"), n)))
    d$y <- sin(d$x) + d$z + rnorm(n, 0, 0.4)
    d$k <- rbinom(n, 1, plogis(d$y))
    d
  }
  dl <- lapply(1:3, sim)
  nd <- lapply(1:3, function(i) data.frame(x = rnorm(100L + 40L * i, 2, 0.7), z = runif(100L + 40L * i),
                                           g = factor(rep_len(c("a", "b"), 100L + 40L * i))))
  models <- list(
    list(y ~ x * g + I(z^2), stats::gaussian()),
    list(k ~ x, brms::bernoulli("probit")),
    list(k ~ s(x, k = 6) + g, brms::bernoulli()),
    list(k ~ t2(x, z, k = c(6, 6)), brms::bernoulli()),
    list(y ~ g + gp(x, z, k = 6, c = 1.5, iso = FALSE, cov = "matern52"), stats::gaussian()))
  run <- function(m) suppressWarnings(brm_cuda_batch(
    m[[1L]], dl, family = m[[2L]], newdata_list = nd, theta = 0.5, chains = 2L, warmup = 200L,
    iter = 500L, seeds = 1:3, check_default_priors = FALSE, fallback = "error",
    devices = cuda_devices()$device_id[1L]))  # gaussian draws differ between GPU models
  old <- options(brmscuda.gpu_predict_min = 0)
  on.exit(options(old), add = TRUE)
  for (m in models) {
    a <- run(m)
    testthat::with_mocked_bindings(b <- run(m), .batch_linear_epred_ok = function(ctx) FALSE,
                                   .package = "brmscuda")
    for (i in 1:3) {
      expect_equal(a$predictions[[i]]$epred_mean, b$predictions[[i]]$epred_mean, tolerance = 1e-6)
      # rounding may move a draw across the threshold
      expect_lt(max(abs(a$predictions[[i]]$pr_exceed - b$predictions[[i]]$pr_exceed)), 2.5 / 600)
    }
  }
})

test_that("cuda_batch_epred() predicts again and averages over groups", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  set.seed(1605)
  dl <- lapply(c(80L, 110L, 95L), function(n) {
    d <- data.frame(x = rnorm(n), z = runif(n))
    d$y <- rbinom(n, 1, plogis(d$x + d$z))
    d
  })
  nd <- lapply(1:3, function(i) data.frame(x = rnorm(20 + i), z = runif(20 + i)))
  old <- options(brmscuda.gpu_predict_min = 0)
  on.exit(options(old), add = TRUE)
  for (f in list(y ~ x + z, y ~ t2(x, z, k = c(6, 6)), y ~ gp(x, z, k = 6, c = 1.5))) {
    fit <- suppressWarnings(brm_cuda_batch(
      f, dl, family = brms::bernoulli(), newdata_list = nd, theta = 0.6, chains = 2L, warmup = 200L,
      iter = 500L, seeds = 1:3, check_default_priors = FALSE, return_weights = TRUE, fallback = "error"))
    nd2 <- nd
    nd2[2L] <- list(NULL)
    again <- cuda_batch_epred(fit, nd2, theta = 0.6)
    expect_null(again[[2L]])
    expect_equal(again[[3L]], fit$predictions[[3L]], tolerance = 1e-6)

    g <- lapply(dl, function(d) d$x > 0)
    g[[2L]][] <- FALSE
    g[[1L]][1:5] <- NA
    avg <- cuda_batch_epred(fit, groups = g)
    expect_true(all(is.na(avg[[2L]][, "TRUE"])))
    # each row on its own, then averaged
    one <- cuda_batch_epred(fit, dl, groups = lapply(dl, function(d) seq_len(nrow(d))))
    for (b in 1:3) {
      expect_identical(dim(avg[[b]]), c(600L, 2L))
      i <- which(!g[[b]])
      expect_equal(avg[[b]][, "FALSE"], unname(rowMeans(one[[b]][, i])), tolerance = 1e-5)
      expect_equal(unname(colMeans(one[[b]])[seq_len(nrow(dl[[b]]))]),
                   cuda_batch_epred(fit)[[b]]$epred_mean, tolerance = 1e-5)
    }
  }
  expect_error(cuda_batch_epred(fit, groups = g[1:2]), "one vector per dataset")
})

test_that("the formula of a batch does not carry the caller's frame", {
  slim <- brmscuda:::.batch_slim_formula
  make <- function() {
    big <- rnorm(1e6)
    kk <- 5
    sq <- function(v) v^2
    environment(sq) <- globalenv()
    list(y ~ s(x, k = kk) + sq(z), brms::bf(y ~ sq(z), sigma ~ x + kk))
  }
  f <- make()
  a <- slim(f[[1L]])
  expect_identical(deparse(a), deparse(f[[1L]]))
  expect_setequal(ls(environment(a)), c("kk", "sq"))
  expect_lt(length(serialize(slim(f[[2L]]), NULL)), 1e6)
  expect_identical(environment(slim(stats::as.formula("y ~ x", globalenv()))), globalenv())
})
