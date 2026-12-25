# These tests are about the kernel of 0.1.
brm_cuda_batch <- function(..., fp32_gemv = "mixed") {
  brmscuda::brm_cuda_batch(..., fp32_gemv = fp32_gemv, engine = "legacy", fallback = "error")
}

test_that("spectral constants match brms formulas", {
  sc_se <- hsgp_spectral_constant("exp_quad", D = 2L)
  expect_equal(sc_se$gp_cov, 0L)
  expect_equal(sc_se$gp_c0, sqrt(2 * pi), tolerance = 1e-14)

  sc_m32 <- hsgp_spectral_constant("matern32", D = 2L)
  expect_equal(sc_m32$gp_cov, 1L)
  expect_true(is.finite(sc_m32$gp_c0) && sc_m32$gp_c0 > 0)

  sc_m52 <- hsgp_spectral_constant("matern52", D = 2L)
  expect_equal(sc_m52$gp_cov, 2L)
  expect_true(is.finite(sc_m52$gp_c0) && sc_m52$gp_c0 > 0)
})

test_that("fast native HSGP and smooth builders match brms standata exactly", {
  set.seed(101)
  df <- data.frame(
    x1 = rnorm(80),
    x2 = rnorm(80),
    y = rbinom(80, 1, 0.4)
  )

  # 2D HSGP exactness
  bi_gp <- build_hsgp_basis_train(df, vars = c("x1", "x2"), k = 8L, c = 1.5)
  sd_gp <- brms::make_standata(
    brms::bf(y ~ gp(x1, x2, k = 8, c = 1.5, scale = TRUE)),
    data = df, family = brms::bernoulli()
  )
  Xgp_brms <- sd_gp$Xgp_1
  if (!is.null(sd_gp$Jgp_1) && nrow(Xgp_brms) != nrow(df)) {
    Xgp_brms <- Xgp_brms[sd_gp$Jgp_1, , drop = FALSE]
  }
  expect_lt(max(abs(bi_gp$Phi - Xgp_brms)), 1e-13)
  expect_lt(max(abs(bi_gp$slambda - sd_gp$slambda_1)), 1e-13)

  # 2D TPS smooth exactness against brms skeleton standata
  skel_tps <- suppressMessages(suppressWarnings(
    brms::brm(y ~ s(x1, x2, bs = "tp", k = 15),
              data = df, family = brms::bernoulli(), empty = TRUE)
  ))
  sd_tps <- brms::standata(skel_tps)
  bi_tps <- build_smooth_basis_train(df, mgcv::s(x1, x2, bs = "tp", k = 15))
  X_brms <- cbind(sd_tps$Xs, sd_tps$Zs_1_1)
  expect_lt(max(abs(bi_tps$X_all - X_brms)), 1e-9)
})

test_that("CUDA compilation, GLM, Smooth, Random Effects, and GP models sample accurately", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")

  devs <- cuda_devices()
  expect_s3_class(devs, "tbl_df")
  expect_gte(nrow(devs), 1L)

  # 1. Gaussian regression with residual sigma + random intercept
  set.seed(202)
  N <- 140
  grp <- factor(rep(1:7, each = 20))
  re_true <- rnorm(7, 0, 0.8)
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  y_gauss <- 1.2 + 0.9 * x1 - 0.6 * x2 + re_true[as.integer(grp)] + rnorm(N, 0, 0.35)
  df_g <- data.frame(y = y_gauss, x1 = x1, x2 = x2, grp = grp)

  fit_g <- brm_cuda_draws(
    y ~ x1 + x2 + (1 | grp),
    data = df_g,
    family = stats::gaussian(),
    prior = brms::prior(normal(0, 2), class = b),
    chains = 4L, warmup = 500L, iter = 1000L, seed = 2026L
  )
  sm_g <- summary(fit_g)
  expect_equal(fit_g$diagnostics$n_divergent, 0L)
  expect_lt(max(sm_g$rhat, na.rm = TRUE), 1.05)
  expect_equal(sm_g$mean[sm_g$variable == "b_x1"], 0.9, tolerance = 0.15)
  expect_equal(sm_g$mean[sm_g$variable == "b_x2"], -0.6, tolerance = 0.15)
  expect_equal(sm_g$mean[sm_g$variable == "sigma"], 0.35, tolerance = 0.12)

  # 2. Bernoulli 2D Matern-3/2 GP with default + custom priors and newdata
  set.seed(303)
  df_gp <- data.frame(x1 = runif(180, -2, 2), x2 = runif(180, -2, 2))
  eta_true <- -1.2 + 2.6 * exp(-0.5 * ((df_gp$x1 - 0.8)^2 + (df_gp$x2 - 0.8)^2))
  df_gp$y <- rbinom(180, 1, stats::plogis(eta_true))
  nd <- expand.grid(x1 = c(-1.4, 0.8), x2 = c(-1.4, 0.8))

  fit_gp <- brm_cuda_draws(
    y ~ gp(x1, x2, k = 10, c = 1.5, cov = "matern32"),
    data = df_gp,
    family = brms::bernoulli(),
    newdata = nd,
    theta = 0.5,
    chains = 4L, warmup = 500L, iter = 1000L, seed = 99L
  )
  sm_gp <- summary(fit_gp)
  expect_lt(max(sm_gp$rhat, na.rm = TRUE), 1.05)
  ep_r <- cuda_epred(fit_gp, newdata = nd, summary = TRUE)
  expect_lt(max(abs(ep_r$Estimate - fit_gp$newdata_pred$epred_mean)), 1e-4)
  # Hotspot (0.8, 0.8) has higher predicted probability than (-1.4, -1.4)
  expect_gt(ep_r$Estimate[4L], ep_r$Estimate[1L] + 0.25)

  # 3. Binomial trials + Poisson count verification
  set.seed(404)
  df_bin <- data.frame(x = rnorm(60), n_tr = rep(12L, 60))
  df_bin$y <- rbinom(60, df_bin$n_tr, stats::plogis(0.4 + 0.7 * df_bin$x))
  fit_bin <- brm_cuda_draws(
    y | trials(n_tr) ~ x,
    data = df_bin,
    family = stats::binomial(),
    chains = 3L, warmup = 400L, iter = 800L, seed = 11L
  )
  sm_bin <- summary(fit_bin)
  expect_equal(sm_bin$mean[sm_bin$variable == "b_x"], 0.7, tolerance = 0.2)

  df_pois <- data.frame(x = runif(80, -1.5, 1.5))
  df_pois$y <- stats::rpois(80, exp(1.1 + 0.6 * df_pois$x))
  fit_pois <- brm_cuda_draws(
    y ~ x,
    data = df_pois,
    family = stats::poisson(),
    chains = 3L, warmup = 400L, iter = 800L, seed = 22L
  )
  sm_pois <- summary(fit_pois)
  expect_equal(sm_pois$mean[sm_pois$variable == "b_x"], 0.6, tolerance = 0.15)

  # 4. Multi-dataset batched GPU wave (`brm_cuda_batch`)
  d_list <- replicate(12L, {
    d <- data.frame(x1 = rnorm(80), x2 = rnorm(80))
    d$y <- rbinom(80, 1, stats::plogis(-0.4 + 0.8 * d$x1 - 0.5 * d$x2))
    d
  }, simplify = FALSE)
  nd_grid <- expand.grid(x1 = c(-1, 0, 1), x2 = c(-1, 0, 1))

  b_out <- brm_cuda_batch(
    y ~ x1 + x2,
    data_list = d_list,
    family = brms::bernoulli(),
    prior = brms::prior(normal(0, 1.5), class = b),
    newdata_list = nd_grid,
    theta = 0.5,
    chains = 3L, warmup = 400L, iter = 800L, seeds = 500L
  )
  expect_s3_class(b_out, "brmscuda_batch")
  expect_equal(b_out$B, 12L)
  expect_equal(dim(b_out$predictions$epred_mean), c(12L, nrow(nd_grid)))
  expect_lt(max(b_out$diagnostics$max_rhat), 1.05)
})
