# Legacy-API golden regression suite (Phase 1 / gate G1)
#
# Shared config + run logic for freezing the legacy brmscuda API. The legacy
# kernel is bit-reproducible at fixed seeds on a given GPU (verified 2026-12-10:
# fp64 and fp32 both `identical()` across repeat runs, device 0), so goldens are
# compared exactly.
#
#   - inst/validation/make_goldens.R  generates tests/testthat/goldens/<name>.rds
#   - tests/testthat/test-legacy-goldens.R  re-runs each config and compares.
#
# Every run uses a fixed seed and device 0 and returns ONLY deterministic
# outputs (wall-clock timing such as dev_ms / gpu_ms is deliberately excluded).

# ---- data generators (deterministic; set.seed inside) -----------------------

.lg_data_gaussian_re <- function() {
  set.seed(11L)
  N <- 80L
  grp <- factor(rep(1:8, each = 10L))
  x1 <- rnorm(N); x2 <- rnorm(N)
  re <- rnorm(8L, 0, 0.5)[as.integer(grp)]
  data.frame(y = 1.0 + 0.8 * x1 - 0.5 * x2 + re + rnorm(N, 0, 0.4), x1 = x1, x2 = x2, grp = grp)
}

.lg_data_bernoulli <- function() {
  set.seed(22L)
  N <- 100L
  x1 <- rnorm(N); x2 <- rnorm(N)
  data.frame(y = rbinom(N, 1, plogis(-0.3 + 0.9 * x1 - 0.6 * x2)), x1 = x1, x2 = x2)
}

.lg_data_binomial <- function() {
  set.seed(33L)
  N <- 60L
  x <- rnorm(N); n_tr <- rep(10L, N)
  data.frame(y = rbinom(N, n_tr, plogis(0.3 + 0.7 * x)), x = x, n_tr = n_tr)
}

.lg_data_poisson <- function() {
  set.seed(44L)
  N <- 80L
  x <- rnorm(N)
  data.frame(y = rpois(N, exp(0.9 + 0.5 * x)), x = x)
}

.lg_data_gp <- function() {
  set.seed(55L)
  N <- 100L
  x1 <- runif(N, -2, 2); x2 <- runif(N, -2, 2)
  eta <- -0.8 + 2.0 * exp(-0.5 * ((x1 - 0.5)^2 + (x2 - 0.5)^2))
  data.frame(y = rbinom(N, 1, plogis(eta)), x1 = x1, x2 = x2)
}

.lg_data_smooth <- function() {
  set.seed(66L)
  N <- 100L
  x1 <- runif(N, -2, 2); x2 <- runif(N, -2, 2)
  eta <- 0.2 + 1.5 * sin(x1) - 0.8 * x2
  data.frame(y = rbinom(N, 1, plogis(eta)), x1 = x1, x2 = x2)
}

# ---- Track A: brm_cuda() end-to-end (B = 1) --------------------------------

.lg_run_brmscuda_fit <- function(formula, data, family, prior = NULL,
                                 fp32 = FALSE, chains = 2L, warmup = 200L,
                                 iter = 400L, seed = 42L) {
  fit <- brm_cuda(
    formula, data = data, family = family, prior = prior,
    chains = chains, warmup = warmup, iter = iter, seed = seed,
    fp32_gemv = fp32, device = 0L, engine = "legacy"
  )
  arr <- as.array(fit$draws)
  list(
    draws = arr,
    draw_dims = dim(arr),
    var_names = dimnames(arr)$variable,
    n_divergent = fit$diagnostics$n_divergent,
    step_size = fit$diagnostics$step_size,
    mean_leapfrogs = fit$diagnostics$mean_leapfrogs
  )
}

# ---- Track C: raw call patterns of trial simulations (B = 3) ------
#
# These replicate how a package that simulates trials calls the kernel:
# build_*_basis_train -> row-major padded X_row/Y -> brmscuda_run_raw with the
# spec_ints/M/D/col_group/prior encoding -> raw output extraction. Device
# is pinned to 0 for reproducibility (callers may shard over GPUs; the kernel
# contract under test is identical).

.lg_fixed_cols <- c("b1_use", "b2_use", "b1_sq", "b2_sq", "b1b2")

.lg_data_wave <- function(B = 3L, N = 60L, seed = 77L) {
  set.seed(seed)
  lapply(seq_len(B), function(b) {
    b1 <- rnorm(N); b2 <- rnorm(N)
    data.frame(
      b1_use = b1, b2_use = b2,
      b1_sq = b1^2, b2_sq = b2^2, b1b2 = b1 * b2,
      y = rbinom(N, 1, plogis(-0.2 + 0.6 * b1 - 0.4 * b2 + 0.3 * b1 * b2))
    )
  })
}

# Shared G_axis x G_axis grid over the pooled covariate range, with the derived
# fixed-effect columns so build_fixed_basis_new() can evaluate it.
.lg_grid <- function(datasets, G_axis) {
  allb1 <- unlist(lapply(datasets, function(d) d$b1_use))
  allb2 <- unlist(lapply(datasets, function(d) d$b2_use))
  gr <- expand.grid(
    b1_use = seq(min(allb1), max(allb1), length.out = G_axis),
    b2_use = seq(min(allb2), max(allb2), length.out = G_axis)
  )
  gr$b1_sq <- gr$b1_use^2
  gr$b2_sq <- gr$b2_use^2
  gr$b1b2 <- gr$b1_use * gr$b2_use
  gr
}

.lg_run_wave_fixed <- function(B = 3L, N = 60L, G_axis = 4L, chains = 2L,
                                warmup = 200L, post_per_chain = 100L,
                                seed_data = 77L, seed = 88L, fp32 = FALSE,
                                theta = 0.3) {
  datasets <- .lg_data_wave(B, N, seed_data)
  N_vec <- vapply(datasets, nrow, integer(1))
  N_max <- max(N_vec)
  M <- length(.lg_fixed_cols)
  G <- G_axis * G_axis
  gr <- .lg_grid(datasets, G_axis)

  bis <- lapply(datasets, function(d) build_fixed_basis_train(d, .lg_fixed_cols))
  X_row_all <- numeric(B * N_max * M)
  Y_all <- numeric(B * N_max)
  g_in1_all <- numeric(B * G * M)
  seeds <- as.integer(seed) + seq_len(B) - 1L
  for (b in seq_len(B)) {
    Nb <- N_vec[b]; bi <- bis[[b]]
    Y_all[((b - 1L) * N_max + 1L):((b - 1L) * N_max + Nb)] <- as.numeric(datasets[[b]]$y)
    X_row_all[((b - 1L) * N_max * M + 1L):((b - 1L) * N_max * M + Nb * M)] <-
      as.numeric(t(bi$Xc))
    Xg <- build_fixed_basis_new(gr, bi)
    g_in1_all[((b - 1L) * G * M + 1L):((b - 1L) * G * M + G * M)] <- as.numeric(t(Xg))
  }

  # `brms_param` prior encoding (non-p2 branch)
  sds <- c(0.8, 1.5, 0.7)
  fixed_priors <- c(0, sds[2], 0, sds[2], 0, sds[3], 0, sds[3], 0, sds[3])
  hp <- numeric(32)
  hp[31] <- 0.0
  hp[1:2] <- c(stats::qlogis(0.25), sds[1])

  raw <- brmscuda_run_raw(
    spec_ints = c(0L, 0L, 0L, 0L, 0L, 0L, 1L, 1L),
    B = B, N_vec = N_vec, N_max = N_max, M = M, D = 6L,
    X_row = X_row_all, Y = Y_all, trials = NULL,
    col_group = rep(0L, M), col_aux = NULL,
    fixed_priors = fixed_priors, hyper_priors = hp,
    chains = chains, warmup = warmup, post_per_chain = post_per_chain,
    thin = 1L, adapt_delta = 0.95, max_treedepth = 12L,
    fp32_gemv = fp32, seeds = seeds,
    grid_mode = 1L, G = G, G_axis = G_axis, k_gp = 0L,
    grid_in1 = g_in1_all, grid_in2 = NULL, theta = theta,
    weights_mode = 1L, devices = 0L, device_weights = 1.0
  )

  S_tot <- chains * post_per_chain
  list(
    hyper_draws = raw$hyper_draws,
    weights = raw$weights,
    epred_mean = raw$epred_mean,
    pr_exceed = raw$pr_exceed,
    n_divergent = raw$n_divergent,
    eps = raw$eps,
    leapfrogs = raw$leapfrogs,
    N_vec = N_vec, N_max = N_max, M = M, D = 6L, S_tot = S_tot, G = G
  )
}

.lg_run_wave_gp <- function(B = 3L, N = 60L, G_axis = 4L, k_gp = 6L, c_gp = 1.5,
                             chains = 2L, warmup = 200L, post_per_chain = 100L,
                             seed_data = 77L, seed = 88L, fp32 = FALSE, theta = 0.3) {
  datasets <- .lg_data_wave(B, N, seed_data)
  N_vec <- vapply(datasets, nrow, integer(1))
  N_max <- max(N_vec)
  M <- k_gp * k_gp
  G <- G_axis * G_axis
  D <- 3L + M

  bis <- lapply(datasets, function(d)
    build_hsgp_basis_train(d, k = k_gp, c = c_gp, vars = c("b1_use", "b2_use")))
  X_row_all <- numeric(B * N_max * M)
  Y_all <- numeric(B * N_max)
  col_aux_all <- numeric(B * M)
  g_in1_all <- numeric(B * G_axis * k_gp)
  g_in2_all <- numeric(B * G_axis * k_gp)
  seeds <- as.integer(seed) + seq_len(B) - 1L
  for (b in seq_len(B)) {
    Nb <- N_vec[b]; bi <- bis[[b]]
    Y_all[((b - 1L) * N_max + 1L):((b - 1L) * N_max + Nb)] <- as.numeric(datasets[[b]]$y)
    X_row_all[((b - 1L) * N_max * M + 1L):((b - 1L) * N_max * M + Nb * M)] <- as.numeric(t(bi$Phi))
    col_aux_all[((b - 1L) * M + 1L):((b - 1L) * M + M)] <- bi$sq_slambda
    b1_seq <- seq(min(datasets[[b]]$b1_use), max(datasets[[b]]$b1_use), length.out = G_axis)
    b2_seq <- seq(min(datasets[[b]]$b2_use), max(datasets[[b]]$b2_use), length.out = G_axis)
    Phi1 <- eval_hsgp_1d(b1_seq, 1L, bi)
    Phi2 <- eval_hsgp_1d(b2_seq, 2L, bi)
    g_off <- (b - 1L) * G_axis * k_gp
    g_in1_all[(g_off + 1L):(g_off + G_axis * k_gp)] <- as.numeric(t(Phi1))
    g_in2_all[(g_off + 1L):(g_off + G_axis * k_gp)] <- as.numeric(t(Phi2))
  }

  # `gp` hyper-prior encoding
  hp <- numeric(32)
  hp[1:2] <- c(stats::qlogis(0.25), 0.9)
  hp[21:23] <- c(1.0, 3.0, 2.5)
  hp[24:26] <- c(3.0, log(0.5), 0.5)
  hp[27] <- sqrt(2 * pi)
  fixed_priors <- rep(c(0, 5), times = M)

  raw <- brmscuda_run_raw(
    spec_ints = c(0L, 0L, 1L, 0L, 2L, 0L, 1L, 3L),
    B = B, N_vec = N_vec, N_max = N_max, M = M, D = D,
    X_row = X_row_all, Y = Y_all, trials = NULL,
    col_group = rep(100L, M), col_aux = col_aux_all,
    fixed_priors = fixed_priors, hyper_priors = hp,
    chains = chains, warmup = warmup, post_per_chain = post_per_chain,
    thin = 1L, adapt_delta = 0.985, max_treedepth = 13L,
    fp32_gemv = fp32, seeds = seeds,
    grid_mode = 2L, G = G, G_axis = G_axis, k_gp = k_gp,
    grid_in1 = g_in1_all, grid_in2 = g_in2_all, theta = theta,
    weights_mode = 1L, devices = 0L, device_weights = 1.0
  )
  S_tot <- chains * post_per_chain
  list(hyper_draws = raw$hyper_draws, weights = raw$weights,
       epred_mean = raw$epred_mean, pr_exceed = raw$pr_exceed,
       n_divergent = raw$n_divergent, eps = raw$eps, leapfrogs = raw$leapfrogs,
       N_vec = N_vec, N_max = N_max, M = M, D = D, S_tot = S_tot, G = G)
}

.lg_run_wave_smooth <- function(B = 3L, N = 60L, G_axis = 4L, k_smooth = 10L,
                                 chains = 2L, warmup = 200L, post_per_chain = 100L,
                                 seed_data = 77L, seed = 88L, fp32 = FALSE, theta = 0.3) {
  datasets <- .lg_data_wave(B, N, seed_data)
  sm_spec <- mgcv::s(b1_use, b2_use, bs = "tp", k = k_smooth)
  bis <- lapply(datasets, function(d) build_smooth_basis_train(d, sm_spec))
  M <- bis[[1]]$M
  n_sd <- bis[[1]]$nb
  idx_z <- 1L + n_sd
  D <- idx_z + M
  N_vec <- vapply(datasets, nrow, integer(1))
  N_max <- max(N_vec)
  G <- G_axis * G_axis
  gr <- .lg_grid(datasets, G_axis)

  X_row_all <- numeric(B * N_max * M)
  Y_all <- numeric(B * N_max)
  g_in1_all <- numeric(B * G * M)
  seeds <- as.integer(seed) + seq_len(B) - 1L
  for (b in seq_len(B)) {
    Nb <- N_vec[b]; bi <- bis[[b]]
    Y_all[((b - 1L) * N_max + 1L):((b - 1L) * N_max + Nb)] <- as.numeric(datasets[[b]]$y)
    X_row_all[((b - 1L) * N_max * M + 1L):((b - 1L) * N_max * M + Nb * M)] <- as.numeric(t(bi$X_all))
    Xg <- build_smooth_basis_new(gr, bi)
    g_in1_all[((b - 1L) * G * M + 1L):((b - 1L) * G * M + G * M)] <- as.numeric(t(Xg))
  }

  # `brms_spline`/`tps` hyper-prior encoding (SD triplets for up to 6 groups)
  hp <- numeric(32)
  hp[1:2] <- c(stats::qlogis(0.25), 1.0)
  sds_trip <- c(1.0, 3.0, 2.5)
  for (g in seq_len(min(n_sd, 6L))) {
    off <- 2L + (g - 1L) * 3L
    hp[(off + 1L):(off + 3L)] <- sds_trip
  }
  fixed_priors <- rep(c(0, 5), times = M)

  raw <- brmscuda_run_raw(
    spec_ints = c(0L, n_sd, 0L, 0L, 0L, 0L, idx_z, idx_z),
    B = B, N_vec = N_vec, N_max = N_max, M = M, D = D,
    X_row = X_row_all, Y = Y_all, trials = NULL,
    col_group = bis[[1]]$col_group, col_aux = NULL,
    fixed_priors = fixed_priors, hyper_priors = hp,
    chains = chains, warmup = warmup, post_per_chain = post_per_chain,
    thin = 1L, adapt_delta = 0.95, max_treedepth = 12L,
    fp32_gemv = fp32, seeds = seeds,
    grid_mode = 1L, G = G, G_axis = G_axis, k_gp = 0L,
    grid_in1 = g_in1_all, grid_in2 = NULL, theta = theta,
    weights_mode = 1L, devices = 0L, device_weights = 1.0
  )
  S_tot <- chains * post_per_chain
  list(hyper_draws = raw$hyper_draws, weights = raw$weights,
       epred_mean = raw$epred_mean, pr_exceed = raw$pr_exceed,
       n_divergent = raw$n_divergent, eps = raw$eps, leapfrogs = raw$leapfrogs,
       N_vec = N_vec, N_max = N_max, M = M, D = D, S_tot = S_tot, G = G, n_sd = n_sd)
}

.lg_run_wave_bart <- function(B = 3L, N = 60L, G_axis = 4L, n_trees = 50L,
                               chains = 2L, burn = 100L, post_per_chain = 50L,
                               thin = 2L, seed_data = 77L, seed = 88L, theta = 0.35) {
  datasets <- .lg_data_wave(B, N, seed_data)
  N_vec <- vapply(datasets, nrow, integer(1))
  N_max <- max(N_vec)
  P <- 2L
  G <- G_axis * G_axis
  gr <- .lg_grid(datasets, G_axis)

  X_row_all <- numeric(B * N_max * P)
  Y_all <- integer(B * N_max)
  Xg_all <- numeric(B * G * P)
  seeds <- as.integer(seed) + seq_len(B) - 1L
  for (b in seq_len(B)) {
    Nb <- N_vec[b]; df_b <- datasets[[b]]
    Y_all[((b - 1L) * N_max + 1L):((b - 1L) * N_max + Nb)] <- as.integer(df_b$y)
    X_row_all[((b - 1L) * N_max * P + 1L):((b - 1L) * N_max * P + Nb * P)] <-
      as.numeric(rbind(df_b$b1_use, df_b$b2_use))
    Xg_all[((b - 1L) * G * P + 1L):((b - 1L) * G * P + G * P)] <-
      as.numeric(rbind(gr$b1_use, gr$b2_use))
  }

  raw <- brmscuda_run_bart_raw(
    B = B, N_vec = N_vec, N_max = N_max, P = P,
    X_row = X_row_all, Y = Y_all,
    n_trees = n_trees, k = 2.0, power = 2.0, base = 0.95,
    chains = chains, burn = burn, post_per_chain = post_per_chain, thin = thin,
    seeds = seeds, G = G, X_grid_row = Xg_all, theta = theta,
    cache_trees = FALSE, devices = 0L, device_weights = 1.0
  )
  list(epred_mean = raw$epred_mean, pr_exceed = raw$pr_exceed,
       N_vec = N_vec, N_max = N_max, G = G)
}

# Final-wave scoring: run the fixed pattern with weights_mode = 2 (caches
# the effective basis weights on device 0), then evaluate subgroup / reference-
# population expectations with brmscuda_score_subgroups(). The run and the score
# must happen back-to-back in one call because the weight cache is per-device.
.lg_run_wave_score <- function(B = 3L, N = 60L, G_axis = 4L, chains = 2L,
                                warmup = 200L, post_per_chain = 100L,
                                seed_data = 77L, seed = 88L, theta = 0.3) {
  datasets <- .lg_data_wave(B, N, seed_data)
  N_vec <- vapply(datasets, nrow, integer(1))
  N_max <- max(N_vec)
  M <- length(.lg_fixed_cols)
  G <- G_axis * G_axis
  gr <- .lg_grid(datasets, G_axis)
  bis <- lapply(datasets, function(d) build_fixed_basis_train(d, .lg_fixed_cols))

  X_row_all <- numeric(B * N_max * M)
  Y_all <- numeric(B * N_max)
  g_in1_all <- numeric(B * G * M)
  seeds <- as.integer(seed) + seq_len(B) - 1L
  for (b in seq_len(B)) {
    Nb <- N_vec[b]; bi <- bis[[b]]
    Y_all[((b - 1L) * N_max + 1L):((b - 1L) * N_max + Nb)] <- as.numeric(datasets[[b]]$y)
    X_row_all[((b - 1L) * N_max * M + 1L):((b - 1L) * N_max * M + Nb * M)] <- as.numeric(t(bi$Xc))
    Xg <- build_fixed_basis_new(gr, bi)
    g_in1_all[((b - 1L) * G * M + 1L):((b - 1L) * G * M + G * M)] <- as.numeric(t(Xg))
  }

  sds <- c(0.8, 1.5, 0.7)
  fixed_priors <- c(0, sds[2], 0, sds[2], 0, sds[3], 0, sds[3], 0, sds[3])
  hp <- numeric(32); hp[31] <- 0.0; hp[1:2] <- c(stats::qlogis(0.25), sds[1])

  raw <- brmscuda_run_raw(
    spec_ints = c(0L, 0L, 0L, 0L, 0L, 0L, 1L, 1L),
    B = B, N_vec = N_vec, N_max = N_max, M = M, D = 6L,
    X_row = X_row_all, Y = Y_all, trials = NULL,
    col_group = rep(0L, M), col_aux = NULL,
    fixed_priors = fixed_priors, hyper_priors = hp,
    chains = chains, warmup = warmup, post_per_chain = post_per_chain,
    thin = 1L, adapt_delta = 0.95, max_treedepth = 12L,
    fp32_gemv = FALSE, seeds = seeds,
    grid_mode = 1L, G = G, G_axis = G_axis, k_gp = 0L,
    grid_in1 = g_in1_all, grid_in2 = NULL, theta = theta,
    weights_mode = 2L, devices = 0L, device_weights = 1.0
  )
  stopifnot(!is.null(raw$n_divergent))

  S_tot <- chains * post_per_chain
  S_used <- min(2000L, S_tot)
  P_max <- G

  in_R_all <- integer(B * N_max)
  for (b in seq_len(B)) {
    Nb <- N_vec[b]
    in_R_all[((b - 1L) * N_max + 1L):((b - 1L) * N_max + Nb)] <-
      as.integer(datasets[[b]]$b1_use > 0)
  }
  N_pop_vec <- rep.int(P_max, B)

  sc <- brmscuda_score_subgroups(
    family_id = 0L, dev_id = 0L, B = B, N_max = N_max, P_max = P_max, M = M,
    S_used = S_used, N_vec = N_vec, in_R = in_R_all, X_pat_row = X_row_all,
    N_pop_vec = N_pop_vec, X_pop_row = g_in1_all
  )
  list(p_ALL = sc$p_ALL, p_R = sc$p_R, p_NR = sc$p_NR, p_pop_mean = sc$p_pop_mean,
       N_vec = N_vec, N_max = N_max, M = M, P_max = P_max, S_used = S_used)
}

# ---- config registry --------------------------------------------------------
# Each entry: list(track, run). `run()` returns the deterministic output list
# that is saved as (and compared against) the golden.

legacy_golden_configs <- function() {
  cfg <- list()

  cfg[["A_gaussian_re_fp64"]] <- list(track = "A", run = function()
    .lg_run_brmscuda_fit(y ~ x1 + x2 + (1 | grp), data = .lg_data_gaussian_re(),
                         family = stats::gaussian(), fp32 = FALSE))

  cfg[["A_bernoulli_fp64"]] <- list(track = "A", run = function()
    .lg_run_brmscuda_fit(y ~ x1 + x2, data = .lg_data_bernoulli(),
                         family = brms::bernoulli(), fp32 = FALSE))

  cfg[["A_binomial_fp64"]] <- list(track = "A", run = function()
    .lg_run_brmscuda_fit(y | trials(n_tr) ~ x, data = .lg_data_binomial(),
                         family = stats::binomial(), fp32 = FALSE))

  cfg[["A_poisson_fp64"]] <- list(track = "A", run = function()
    .lg_run_brmscuda_fit(y ~ x, data = .lg_data_poisson(),
                         family = stats::poisson(), fp32 = FALSE))

  cfg[["A_bernoulli_gp_fp64"]] <- list(track = "A", run = function()
    .lg_run_brmscuda_fit(y ~ gp(x1, x2, k = 6, c = 1.5), data = .lg_data_gp(),
                         family = brms::bernoulli(), fp32 = FALSE))

  cfg[["A_bernoulli_smooth_fp64"]] <- list(track = "A", run = function()
    .lg_run_brmscuda_fit(y ~ s(x1, x2, bs = "tp", k = 10), data = .lg_data_smooth(),
                         family = brms::bernoulli(), fp32 = FALSE))

  # fp32-GEMV path (approximate but reproducible on the same GPU)
  cfg[["A_bernoulli_fp32"]] <- list(track = "A", run = function()
    .lg_run_brmscuda_fit(y ~ x1 + x2, data = .lg_data_bernoulli(),
                         family = brms::bernoulli(), fp32 = TRUE))

  # Track C: raw call patterns of trial simulations
  cfg[["C_fixed_wave"]] <- list(track = "C", run = function() .lg_run_wave_fixed())
  cfg[["C_gp_wave"]] <- list(track = "C", run = function() .lg_run_wave_gp())
  cfg[["C_smooth_wave"]] <- list(track = "C", run = function() .lg_run_wave_smooth())
  # BART epred_mean is reproducible to ~1e-6 relative but NOT bit-exact
  # (floating-point accumulation order in the on-GPU tree likelihood); its
  # pr_exceed is bit-exact. Compare with a tolerance instead of identity.
  cfg[["C_bart_wave"]] <- list(track = "C", run = function() .lg_run_wave_bart(),
                                tolerance = 1e-5)
  cfg[["C_score_wave"]] <- list(track = "C", run = function() .lg_run_wave_score())

  cfg
}

legacy_golden_names <- function(track = NULL) {
  nms <- names(legacy_golden_configs())
  if (!is.null(track)) nms <- nms[vapply(legacy_golden_configs()[nms], function(e) e$track, character(1)) == track]
  nms
}