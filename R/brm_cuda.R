# High-Level `brm_cuda` / `brm_cuda_batch` API & Low-Level Raw Wave Entry ------

#' Execute a pre-assembled batch wave on single or multiple CUDA GPUs
#'
#' Low-level entry point used by [brm_cuda()], [brm_cuda_batch()], and
#' high-throughput simulation code. Automatically compiles
#' and loads the native CUDA runtime on first call.
#'
#' @param spec_ints Integer vector of length 8:
#'   `c(family_id, n_sd, has_gp, gp_cov, D_gp, has_sigma, idx_gp, idx_z)`.
#' @param B Integer number of independent datasets in the batch.
#' @param N_vec Integer vector of length `B` giving sample size per dataset.
#' @param N_max Integer padded maximum sample size (`max(N_vec) <= 1024`).
#' @param M Integer number of non-intercept basis/predictor columns (`<= 700`).
#' @param D Integer total unconstrained MCMC state dimension (`idx_z + M`).
#' @param X_row Numeric vector of length `B * N_max * M` (row-major `[N_max x M]`
#'   blocks stacked across `b = 1..B`).
#' @param Y Numeric vector of length `B * N_max` containing responses.
#' @param trials Optional integer vector of length `B * N_max` for binomial trials.
#' @param col_group Integer vector of length `M` (`0` = fixed/unpenalized,
#'   `1..6` = hierarchical SD group, `100` = HSGP eigenfunction).
#' @param col_aux Optional numeric vector of length `B * M` (`sq_slambda` for
#'   HSGP columns; `0` otherwise).
#' @param fixed_priors Numeric vector of `M` location/scale pairs. Optionally
#'   append `M` degrees of freedom (0 for normal, positive for Student-t).
#' @param hyper_priors Numeric vector of length 32 encoding intercept, SD, GP,
#'   and residual `sigma` priors.
#' @param chains,warmup,post_per_chain,thin Integer HMC/NUTS chain settings.
#' @param adapt_delta Numeric target acceptance rate (`0 < adapt_delta < 1`).
#' @param max_treedepth Integer maximum NUTS tree depth (`<= 15`).
#' @param fp32_gemv Precision of the matrix-vector products: `TRUE`/`"fp32"`,
#'   `FALSE`/`"fp64"` or `"mixed"` (see [brm_cuda()]).
#' @param seeds Integer vector of length `B` giving per-dataset RNG seeds.
#' @param grid_mode Integer: `0` = no grid prediction, `1` = general `[G x M]`
#'   design prediction, `2` = separable 2D HSGP `[G_axis x k_gp]` prediction.
#' @param G,G_axis,k_gp Integer grid dimensions for `grid_mode` `1` or `2`.
#' @param grid_in1,grid_in2 Optional numeric grid basis buffers.
#' @param theta Numeric threshold for posterior exceedance `Pr(mu >= theta)`.
#' @param weights_mode Integer: `0` = discard draws after grid summary,
#'   `1` = return `[B * S_tot * (M + 1)]` effective basis weights to R,
#'   `2` = cache weights in host memory for [brmscuda_group_epred()].
#' @param devices `NULL` (default: the single fastest GPU), `"all"` (every GPU)
#'   or an integer vector of 0-based CUDA device IDs.
#' @param device_weights Optional relative share of the datasets for each device
#'   (finite, non-negative, positive sum; a device with weight 0 is not used).
#' @return Named list returned by the C/CUDA runtime (`epred_mean`, `pr_exceed`,
#'   `hyper_draws`, `weights`, `n_divergent`, `eps`, `leapfrogs`, `dev_ms`).
#' @export
brmscuda_run_raw <- function(
    spec_ints,
    B,
    N_vec,
    N_max,
    M,
    D,
    X_row,
    Y,
    trials = NULL,
    col_group,
    col_aux = NULL,
    fixed_priors,
    hyper_priors,
    chains = 3L,
    warmup = 600L,
    post_per_chain = 667L,
    thin = 1L,
    adapt_delta = 0.95,
    max_treedepth = 12L,
    fp32_gemv = "mixed",
    seeds,
    grid_mode = 0L,
    G = 0L,
    G_axis = 0L,
    k_gp = 0L,
    grid_in1 = NULL,
    grid_in2 = NULL,
    theta = 0.0,
    weights_mode = 0L,
    devices = NULL,
    device_weights = NULL
) {
  .check_raw_finite(X_row, Y, col_aux, if (grid_mode == 1L) grid_in1 else NULL, as.integer(N_max), as.integer(M),
                    as.integer(G), fixed_priors = fixed_priors, hyper_priors = hyper_priors,
                    N_vec = as.integer(N_vec))
  brmscuda_compile(quiet = TRUE)
  devs_df <- .BRMSCUDA_ENV$devices_df
  shape <- .tune_shape(spec_ints[1L], spec_ints[3L] > 0L, .precision_code(fp32_gemv), as.integer(M), as.integer(N_max))
  devices <- .resolve_devices(devices, devs_df, shape)
  device_weights <- .validate_device_weights(device_weights, length(devices))
  if (!is.null(device_weights) && any(device_weights == 0)) {
    keep <- device_weights > 0
    devices <- devices[keep]; device_weights <- device_weights[keep]
  }
  # Cached brmscuda_tune() results: per-device kernel variant, measured split.
  tuned_w <- .apply_tuning(devices, spec_ints, .precision_code(fp32_gemv), as.integer(M), as.integer(N_max))
  if (is.null(device_weights) && !is.null(tuned_w)) device_weights <- tuned_w
  if (is.null(device_weights)) {
    if (nrow(devs_df) > 0L && all(devices %in% devs_df$device_id)) {
      idx <- match(devices, devs_df$device_id)
      device_weights <- devs_df$suggested_weight[idx]
    } else {
      device_weights <- rep(1.0 / length(devices), length(devices))
    }
  }

  cfg_ints <- as.integer(c(
    B, N_max, M, D, chains, warmup, post_per_chain, thin,
    max_treedepth, .precision_code(fp32_gemv),
    grid_mode, G, G_axis, k_gp, weights_mode
  ))
  cfg_dbls <- as.numeric(c(adapt_delta, theta))

  raw <- do.call(".Call", list(
    .BRMSCUDA_ENV$sym_run,
    as.integer(spec_ints),
    cfg_ints,
    cfg_dbls,
    as.integer(N_vec),
    as.numeric(X_row),
    as.numeric(Y),
    if (is.null(trials)) NULL else as.integer(trials),
    as.integer(col_group),
    if (is.null(col_aux)) NULL else as.numeric(col_aux),
    .native_fixed(fixed_priors, M),
    as.numeric(hyper_priors),
    as.integer(seeds),
    if (is.null(grid_in1)) NULL else as.numeric(grid_in1),
    if (is.null(grid_in2)) NULL else as.numeric(grid_in2),
    devices,
    as.numeric(device_weights)
  ))
  .learn_split(raw$dev_ms, devices, device_weights, B, chains, spec_ints, fp32_gemv, M, N_max)
  raw
}

# After a multi-GPU run, store each GPU's measured throughput (datasets per second
# of its own shard) in the tuning cache, so the next run of a similar model splits
# the datasets by real speed. The first run uses the quick estimate from
# cuda_devices(). Shards are formed as in the C bridge (contiguous, rounded). Only
# runs that give every GPU at least two full waves of chains are learned from: a
# part-filled GPU runs at a speed that says little about a big batch, and learning
# from one skewed later two-GPU splits. Draws do not depend on the split, so this
# changes speed only.
.learn_split <- function(dev_ms, devices, device_weights, B, chains, spec_ints, fp32_gemv, M, N_max) {
  nd <- length(devices)
  if (nd < 2L || B < 8L || isFALSE(getOption("brmscuda.tune", TRUE))) return(invisible(NULL))
  w <- as.numeric(device_weights) / sum(device_weights)
  counts <- integer(nd); acc <- 0L
  for (d in seq_len(nd)) {
    cnt <- if (d == nd) B - acc else as.integer(round(B * w[d]))
    cnt <- max(0L, min(cnt, B - acc)); counts[d] <- cnt; acc <- acc + cnt
  }
  devs <- .BRMSCUDA_ENV$devices_df
  sm <- devs$sm_count[match(devices, devs$device_id)]
  ms <- as.numeric(dev_ms)[seq_len(nd)]
  if (anyNA(sm) || any(!is.finite(ms) | ms <= 0) || any(counts * chains < 4L * sm)) return(invisible(NULL))
  shape <- .tune_shape(spec_ints[1L], spec_ints[3L] > 0L, .precision_code(fp32_gemv), M, N_max)
  cache <- .tune_read()
  prec <- .precision_code(fp32_gemv)
  cap <- vapply(seq_len(nd), function(d) {
    v <- cache[[.tune_key(devs$name[match(devices[d], devs$device_id)], shape)]]$variant %||% 0L
    r <- tryCatch(.Call(.BRMSCUDA_ENV$sym_occupancy, as.integer(devices[d]), as.integer(c(M, N_max, prec, v))),
                  error = function(e) c(NA_integer_, NA_integer_))
    as.numeric(r[1L]) * as.numeric(r[2L])                # chains resident at once
  }, 0)
  if (anyNA(cap) || any(cap <= 0) || any(counts * chains < 2 * cap)) return(invisible(NULL))
  fps <- counts / (ms / 1000)
  for (d in seq_len(nd)) {
    key <- .tune_key(devs$name[match(devices[d], devs$device_id)], shape)
    v <- cache[[key]]$variant %||% 0L
    cache[[key]] <- list(variant = v, fits_per_s = fps[d], tuned = Sys.time(), learned = TRUE)
  }
  tryCatch({
    dir.create(dirname(.tune_file()), recursive = TRUE, showWarnings = FALSE)
    saveRDS(cache, .tune_file())
  }, error = function(e) NULL)
  invisible(fps / sum(fps))
}

#' Group-averaged predictions from cached draws (low level)
#'
#' After a [brmscuda_run_raw()] call with `weights_mode = 2L`, computes on the GPU,
#' for every dataset and posterior draw, the mean expected value of the outcome
#' over all observations (`mean_all`), over observations with `in_group == 1`
#' (`mean_in`) and over the rest (`mean_out`); optionally also the posterior-mean
#' expected value at new design rows (`new_mean`). This avoids copying all draws
#' back to R when only these averages are needed.
#'
#' @param family_id Integer family identifier (`0` = bernoulli, `1` = binomial,
#'   `2` = gaussian, `3` = poisson).
#' @param dev_id Integer 0-based CUDA device ID.
#' @param B,N_max,N_new_max,M,S_used Integer numbers of datasets, maximum
#'   observations, maximum new rows, basis columns, and posterior draws.
#' @param N_vec Integer vector of length `B` with observation counts.
#' @param in_group Integer vector (`0`/`1`) of length `B * N_max` giving group
#'   membership of each observation.
#' @param X_obs_row Numeric vector of length `B * N_max * M` of observation design rows.
#' @param N_new_vec Integer vector of length `B` with the number of new rows per dataset.
#' @param X_new_row Optional numeric vector of length `B * N_new_max * M` of new design rows.
#' @return Named list with `mean_all`, `mean_in`, `mean_out` (`B * S_used` vectors;
#'   `-1` where a group is empty) and `new_mean` (`B * N_new_max` vector).
#' @export
brmscuda_group_epred <- function(
    family_id = 0L,
    dev_id = 0L,
    B,
    N_max,
    N_new_max,
    M,
    S_used,
    N_vec,
    in_group,
    X_obs_row,
    N_new_vec,
    X_new_row = NULL
) {
  brmscuda_compile(quiet = TRUE)
  ints <- as.integer(c(family_id, dev_id, B, N_max, N_new_max, M, S_used))
  do.call(".Call", list(
    .BRMSCUDA_ENV$sym_group_epred,
    ints,
    as.integer(N_vec),
    as.integer(in_group),
    as.numeric(X_obs_row),
    as.integer(N_new_vec),
    if (N_new_max > 0L && !is.null(X_new_row)) as.numeric(X_new_row) else NULL
  ))
}

#' Fit one brms model on the GPU and return raw draws (low level)
#'
#' Like [brm_cuda()], but returns a light `brmscuda_fit` (draws, diagnostics,
#' optional predictions on `newdata`) instead of a `brmsfit`. Most users want
#' [brm_cuda()].
#'
#' Parses standard `brms` formulas (`fixed effects`, `s()` / `t2()` penalized
#' splines, `(1 | group)` random intercepts, and `gp(..., k = k, c = c)`
#' Hilbert-space Gaussian processes) and priors, then runs full dynamic
#' multinomial No-U-Turn Sampling (NUTS) with dual-averaging step-size and
#' windowed Welford diagonal mass-matrix adaptation on NVIDIA GPUs.
#'
#' @param formula A model formula or `brms::brmsformula` object.
#' @param data A `data.frame` containing the variables in `formula`.
#' @param family Model family: `brms::bernoulli()`, `stats::binomial()`,
#'   `stats::gaussian()`, or `stats::poisson()`, with their default links. `NULL`
#'   (default) uses the family given in a `brms::bf()` formula, else `bernoulli()`.
#'   A `family` that disagrees with the formula's family is an error.
#' @param prior Optional `brmsprior` object created with `brms::prior()`.
#' @param newdata Optional `data.frame` on which to compute on-GPU posterior
#'   expectations and exceedance probabilities immediately after sampling.
#' @param theta Numeric threshold for `pr_exceed = Pr(mu >= theta | y)` when
#'   `newdata` is supplied.
#' @param chains Integer number of Markov chains (default `4L`).
#' @param warmup Integer warmup iterations per chain (default `600L`).
#' @param iter Integer total iterations per chain including warmup (default
#'   `1200L`, yielding `(iter - warmup) / thin` post-warmup draws per chain).
#' @param thin Integer thinning interval (default `1L`).
#' @param adapt_delta Numeric target NUTS acceptance probability (default `0.95`).
#' @param max_treedepth Integer maximum binary tree depth (default `12L`).
#' @param fp32_gemv Precision of the matrix-vector products. HMC state, priors
#'   and energy accounting are always `FP64`.
#'   * `TRUE` or `"fp32"`: both products in `FP32`; fastest. The log
#'     density differs from Stan's by about 1e-6 relative.
#'   * `"mixed"` (default): the forward product (and so the log density) in `FP64`, the
#'     gradient's `X^T r` product in `FP32`. The target density is identical
#'     to `"fp64"`/Stan; only the gradient used to move is approximate, which
#'     leaves the sampler exact.
#'   * `FALSE` or `"fp64"`: everything in `FP64`; reference precision with matching priors.
#'
#'   The returned coefficient draws (`weights`) and the predictions are stored and
#'   computed in `FP32` in `"mixed"` and `"fp32"` mode, in `FP64` in `"fp64"` mode.
#' @param seed Integer RNG seed.
#' @param device Integer 0-based CUDA device index (default `0L`, fastest GPU).
#' @return An object of class `"brmscuda_fit"`.
#' @export
brm_cuda_draws <- function(
    formula,
    data,
    family = NULL,
    prior = NULL,
    newdata = NULL,
    theta = 0.0,
    chains = 4L,
    warmup = 600L,
    iter = 1200L,
    thin = 1L,
    adapt_delta = 0.95,
    max_treedepth = 12L,
    fp32_gemv = "mixed",
    seed = 1234L,
    device = 0L
) {
  mc <- .validate_mcmc_args(chains, warmup, iter, thin, adapt_delta, max_treedepth)
  chains <- mc$chains; warmup <- mc$warmup; iter <- mc$iter; thin <- mc$thin
  post_per_chain <- mc$post_per_chain
  theta <- .validate_theta(theta)
  device <- .validate_devices(device, single = TRUE)
  .precision_code(fp32_gemv)
  seed <- .validate_seeds(seed, 1L)
  if (!is.data.frame(data)) stop("`data` must be a data.frame.", call. = FALSE)
  .check_dataset(data, 1L, .model_vars(formula, data), what = "data")

  parsed <- brmscuda_parse_model(
    formula = formula,
    data = data,
    family = family,
    prior = prior,
    newdata = newdata
  )

  N <- parsed$N
  M <- parsed$M
  X_row <- if (M > 0L) as.numeric(t(parsed$X)) else numeric(0)
  has_nd <- !is.null(parsed$X_new)
  G <- if (has_nd) nrow(parsed$X_new) else 0L
  if (has_nd && (G != nrow(newdata) || ncol(parsed$X_new) != M)) {
    stop("newdata design is ", G, " x ", ncol(parsed$X_new), ", expected ", nrow(newdata), " x ", M,
         " (rows with missing values?).", call. = FALSE)
  }
  g_in1 <- if (has_nd && M > 0L) as.numeric(t(parsed$X_new)) else if (has_nd) numeric(0) else NULL

  raw <- brmscuda_run_raw(
    spec_ints = parsed$spec_ints,
    B = 1L,
    N_vec = N,
    N_max = N,
    M = M,
    D = parsed$D,
    X_row = X_row,
    Y = parsed$Y,
    trials = parsed$trials,
    col_group = parsed$col_group,
    col_aux = if (parsed$spec_ints[3L] == 1L) parsed$col_aux else NULL,
    fixed_priors = parsed$fixed_priors,
    hyper_priors = parsed$hyper_priors,
    chains = chains,
    warmup = warmup,
    post_per_chain = post_per_chain,
    thin = thin,
    adapt_delta = adapt_delta,
    max_treedepth = max_treedepth,
    fp32_gemv = fp32_gemv,
    seeds = seed,
    grid_mode = if (has_nd && M > 0L) 1L else 0L,
    G = G,
    grid_in1 = g_in1,
    theta = theta,
    weights_mode = 1L,
    devices = as.integer(device),
    device_weights = 1.0
  )

  S_tot <- chains * post_per_chain
  hp_mat <- matrix(raw$hyper_draws, nrow = 12L, ncol = S_tot)
  w_mat <- t(matrix(raw$weights, nrow = M + 1L, ncol = S_tot)) # [S_tot x (M + 1)]

  # Assemble named posterior draws array [post_per_chain, chains, n_vars]
  idx_z <- parsed$spec_ints[8L]
  sc_nms <- parsed$scalar_names
  n_sc <- length(sc_nms)
  K_fx <- parsed$K_fixed

  var_names <- character(0)
  mat_cols <- list()

  # Uncentered b_Intercept when fixed effects exist
  if (K_fx > 0L) {
    b_fx <- w_mat[, 1L + seq_len(K_fx), drop = FALSE]
    b_int <- w_mat[, 1L] - as.numeric(b_fx %*% parsed$means_X)
    var_names <- c(var_names, "b_Intercept")
    mat_cols[[length(mat_cols) + 1L]] <- b_int
    fx_nms <- parsed$col_names[seq_len(K_fx)]
    for (j in seq_len(K_fx)) {
      var_names <- c(var_names, fx_nms[j])
      mat_cols[[length(mat_cols) + 1L]] <- b_fx[, j]
    }
  } else {
    var_names <- c(var_names, "b_Intercept")
    mat_cols[[length(mat_cols) + 1L]] <- w_mat[, 1L]
  }

  var_names <- c(var_names, "Intercept")
  mat_cols[[length(mat_cols) + 1L]] <- hp_mat[1L, ]

  if (n_sc > 1L) {
    for (h in 2L:n_sc) {
      var_names <- c(var_names, sc_nms[h])
      mat_cols[[length(mat_cols) + 1L]] <- hp_mat[h, ]
    }
  }

  var_names <- c(var_names, "lp__")
  mat_cols[[length(mat_cols) + 1L]] <- hp_mat[12L, ]

  full_2d <- do.call(cbind, mat_cols)
  colnames(full_2d) <- var_names

  draws_3d <- array(
    0.0,
    dim = c(post_per_chain, chains, ncol(full_2d)),
    dimnames = list(
      iteration = as.character(seq_len(post_per_chain)),
      chain = as.character(seq_len(chains)),
      variable = var_names
    )
  )
  for (cc in seq_len(chains)) {
    s_idx <- ((cc - 1L) * post_per_chain + 1L):(cc * post_per_chain)
    draws_3d[, cc, ] <- full_2d[s_idx, , drop = FALSE]
  }
  draws_arr <- posterior::as_draws_array(draws_3d)

  nd_pred <- NULL
  if (has_nd) {
    if (M > 0L) {
      nd_pred <- tibble::tibble(
        epred_mean = raw$epred_mean,
        pr_exceed = raw$pr_exceed
      )
    } else {
      mu_draws <- .inv_link_r(parsed$family_info$family_id, w_mat[, 1L])
      nd_pred <- tibble::tibble(
        epred_mean = rep(mean(mu_draws), G),
        pr_exceed = rep(mean(mu_draws >= theta), G)
      )
    }
  }

  structure(
    list(
      formula = parsed$formula,
      family = parsed$family_info$brms_family,
      parsed = parsed,
      draws = draws_arr,
      weights = w_mat,
      newdata_pred = nd_pred,
      diagnostics = list(
        n_divergent = sum(raw$n_divergent),
        divergent_by_chain = raw$n_divergent,
        step_size = raw$eps,
        mean_leapfrogs = raw$leapfrogs,
        gpu_ms = raw$dev_ms[1L]
      ),
      mcmc_args = list(
        chains = chains,
        warmup = warmup,
        iter = iter,
        thin = thin,
        post_per_chain = post_per_chain,
        adapt_delta = adapt_delta,
        max_treedepth = max_treedepth,
        fp32_gemv = fp32_gemv,
        seed = seed,
        device = device
      )
    ),
    class = "brmscuda_fit"
  )
}

#' Fit a batch of independent datasets simultaneously across GPUs
#'
#' Compiles a `brms` formula once and fits `B = length(data_list)` independent
#' datasets simultaneously in lockstep across one or more NVIDIA GPUs (1 CUDA
#' thread-block per chain, `B * chains` concurrent blocks). Suited to
#' simulation studies, simulation-based calibration (SBC), and the
#' non-parametric bootstrap.
#'
#' @param formula A model formula or `brms::brmsformula` object shared across
#'   all datasets in `data_list`.
#' @param data_list Non-empty list of `data.frame` objects (`length(data_list) == B`).
#' @param family Model family: `brms::bernoulli()`, `stats::binomial()`,
#'   `stats::gaussian()`, or `stats::poisson()`, with their default links. `NULL`
#'   (default) uses the family given in a `brms::bf()` formula, else `bernoulli()`.
#'   A `family` that disagrees with the formula's family is an error.
#' @param prior Optional `brmsprior` object created with `brms::prior()`.
#' @param newdata_list Optional list of `B` prediction `data.frame`s (all with
#'   the same row count `G`), or a single shared `data.frame` evaluated against
#'   every fitted dataset on GPU.
#' @param theta Numeric threshold for `pr_exceed = Pr(mu >= theta | y)`.
#' @param chains,warmup,iter,thin,adapt_delta,max_treedepth,fp32_gemv MCMC
#'   sampler controls (see [brm_cuda()]).
#' @param seeds Optional integer vector of length `B` (or scalar base seed).
#' @param devices `NULL` (default: the single fastest GPU), `"all"` (every GPU,
#'   each fitting a share of the datasets) or an integer vector of 0-based CUDA
#'   device IDs. See the "Tuning and several GPUs" section of `vignette("brmscuda")`.
#' @param device_weights Optional relative share of the datasets for each device
#'   (finite, non-negative, positive sum; a device with weight 0 is not used).
#'   By default the measured speed of each GPU, once a batch has run.
#' @param return_weights Logical; if `TRUE`, also returns the effective basis
#'   weight draws, an array `[draws x (M + 1) x datasets]`. Defaults to `FALSE` to minimize
#'   PCIe host-transfer overhead when `newdata_list` summaries suffice.
#' @param diagnostics Which parameters `max_rhat` covers. `"full"`: every sampled
#'   parameter (Intercept, all scales and every coefficient). `"summary"`: the
#'   kernel's 11 summary slots only (Intercept, scales and the first coefficients;
#'   cheaper, but can miss a non-converged coefficient). `"auto"` (default) uses
#'   `"full"` unless draws x parameters x datasets exceeds 5e7 (about 400 MB of
#'   host memory; `options(brmscuda.full_diag_max = )` changes it), and then
#'   says so in a message. Scales (SDs, `sdgp`, `lscale`, `sigma`) are checked as
#'   positive values in both modes; coefficients as sampled (smooth, group-level
#'   and GP coefficients as standardised z). `$diagnostics_scope` gives the mode,
#'   `n_parameters_total`, `n_parameters_monitored`, `monitored_parameters` and
#'   `excluded_parameters`. With `options(brmscuda.rhat_by_param = TRUE)`, `$rhat`
#'   is the `[dataset x parameter]` matrix of every monitored Rhat.
#' @param check_default_priors `TRUE` (default) or `FALSE`. With `TRUE` and
#'   `B > 1`, stop when a default prior that brms would derive from each dataset's
#'   data is left unset: for gaussian models the `Intercept`, `sigma`, `sd`, `sds`
#'   and `sdgp` priors, for poisson the `Intercept`, `sd`, `sds` and `sdgp` priors
#'   (bernoulli and binomial defaults do not depend on the data). The batch would
#'   apply dataset 1's to all datasets. With `FALSE`, dataset 1's are used and a
#'   warning says so.
#' @details All datasets must be complete (no missing values in model variables)
#'   and give the same design structure as dataset 1 (same columns, factor levels
#'   and group sizes); otherwise the call stops. `max_rhat` is the rank-normalised
#'   split-Rhat (bulk and tail) of Vehtari et al. (2021); it is `NA` when a
#'   monitored parameter has non-finite or constant draws, and `Inf` when chains
#'   are each constant at different values. For binomial models, `predictions`
#'   and `theta` are on the probability scale (not counts).
#' @return An object of class `"brmscuda_batch"` with `diagnostics` (a tibble:
#'   `dataset_id`, `N`, `max_rhat`, `worst_param`, `n_divergent`,
#'   `mean_leapfrogs`), `diagnostics_scope`, optional `predictions` (a list of
#'   two `[dataset x newdata row]` matrices, `epred_mean` and
#'   `pr_exceed`), optional `weights` (an array `[draw x coefficient x
#'   dataset]` whose coefficient names are `"Intercept"` and the design columns,
#'   e.g. `"b_arm"`; `"Intercept"` is brms's centred `Intercept`, not
#'   `b_Intercept`; fp32 values unless `fp32_gemv = "fp64"`), the `seeds` used,
#'   per-device GPU timings `gpu_ms`, `prep_route` (`"stacked"`, `"fast"`,
#'   `"brms"` or `"single"`: how the designs were built) and, with
#'   `options(brmscuda.rhat_by_param = TRUE)`, `rhat`, the `[dataset x parameter]`
#'   matrix of monitored Rhat values. Results are across datasets, so per-dataset summaries need no loop, e.g.
#'   `colMeans(fit$weights[, "b_arm", ] > 0)` or `fit$predictions$epred_mean[, 2]`.
#'
#'   For models with only population-level terms, the datasets' designs are built
#'   in one brms call on the stacked data (checked against brms's per-dataset
#'   result on datasets 1, 2 and B, or every dataset with
#'   `options(brmscuda.verify_stacked = TRUE)`); other models are prepared
#'   dataset by dataset.
#'
#'   Fit all datasets in one call rather than calling [brm_cuda()] in a loop:
#'   the GPU needs thousands of chains at once to be busy. By default one GPU
#'   runs the batch, the fastest found; `devices = "all"` uses every GPU. With several GPUs,
#'   each fits a contiguous share of the datasets; after each batch the
#'   measured speed of each GPU is cached (see [brmscuda_tune()]) and later
#'   batches of a similar model are split by it. The split never changes the
#'   draws.
#' @export
brm_cuda_batch <- function(
    formula,
    data_list,
    family = NULL,
    prior = NULL,
    newdata_list = NULL,
    theta = 0.0,
    chains = 3L,
    warmup = 600L,
    iter = 1200L,
    thin = 1L,
    adapt_delta = 0.95,
    max_treedepth = 12L,
    fp32_gemv = "mixed",
    seeds = 1000L,
    devices = NULL,
    device_weights = NULL,
    return_weights = FALSE,
    diagnostics = c("auto", "full", "summary"),
    check_default_priors = TRUE
) {
  if (!is.list(data_list) || inherits(data_list, "data.frame") || length(data_list) < 1L) {
    stop("`data_list` must be a non-empty list of data.frames.", call. = FALSE)
  }
  diagnostics <- match.arg(diagnostics)
  B <- length(data_list)
  mc <- .validate_mcmc_args(chains, warmup, iter, thin, adapt_delta, max_treedepth)
  chains <- mc$chains; warmup <- mc$warmup; iter <- mc$iter; thin <- mc$thin
  post_per_chain <- mc$post_per_chain
  theta <- .validate_theta(theta)
  devices <- .validate_devices(devices)
  .precision_code(fp32_gemv)
  check_default_priors <- .validate_flag(check_default_priors, "check_default_priors")
  return_weights <- .validate_flag(return_weights, "return_weights")
  seeds <- .validate_seeds(seeds, B)
  if (anyDuplicated(seeds)) {
    warning("Some datasets share a seed; their chains use identical random-number streams. ",
            "Give each dataset its own seed for independent fits.", call. = FALSE)
  }

  vars <- .model_vars(formula, data_list[[1L]])
  for (b in seq_len(B)) .check_dataset(data_list[[b]], b, vars)
  .check_factor_coding(data_list, vars)

  newdata_list <- .normalise_newdata_list(newdata_list, B)
  has_nd <- !is.null(newdata_list)

  # Parse dataset 1 fully to establish model structure and priors
  p1 <- .build_plan(formula, data_list[[1L]], family = family, prior = prior,
                    newdata = if (has_nd) newdata_list[[1L]] else NULL, what = "Dataset 1")
  if (has_nd) {
    resp_vars <- all.vars(brms::brmsterms(p1$skel$formula)$respform)
    nd_vars <- setdiff(.model_vars(p1$formula, newdata_list[[1L]]), resp_vars)
    nd_need <- setdiff(.model_vars(p1$formula, data_list[[1L]]), resp_vars)
    for (b in seq_len(B)) .check_dataset(newdata_list[[b]], b, intersect(nd_need, union(nd_vars, nd_need)),
                                         what = "newdata_list")
  }

  if (B >= 2L) {
    dd <- .data_dependent_defaults(p1$skel, p1$family_info)
    if (!is.null(dd)) if (check_default_priors) .stop_data_dependent(dd) else .warn_data_dependent(dd)
  }

  M <- p1$M
  G <- if (has_nd) nrow(newdata_list[[1L]]) else 0L
  if (has_nd && NROW(p1$X_new) != G) {
    stop("brms returned ", NROW(p1$X_new), " design rows for newdata, expected ", G, ".", call. = FALSE)
  }
  has_gp <- p1$spec_ints[3L] == 1L
  has_trials <- !is.null(p1$trials)
  N_vec <- integer(B)
  N_vec[1L] <- p1$N
  N_max <- max(vapply(data_list, nrow, integer(1)))

  if (N_max > 1024L) stop("N = ", N_max, " rows exceeds the limit of 1024 per dataset.", call. = FALSE)
  X_row_all <- numeric(B * N_max * M)
  Y_all <- numeric(B * N_max)
  trials_all <- if (has_trials) integer(B * N_max) else NULL
  col_aux_all <- if (has_gp) numeric(B * M) else NULL
  g_in1_all <- if (has_nd && M > 0L) numeric(B * G * M) else NULL

  fill_dataset <- function(b, des_tr, X_nd = NULL) {
    Nb <- des_tr$N
    if (Nb != nrow(data_list[[b]])) {
      stop("Dataset ", b, ": brms built ", Nb, " rows from ", nrow(data_list[[b]]), " input rows.", call. = FALSE)
    }
    N_vec[b] <<- Nb
    y_off <- (b - 1L) * N_max
    Y_all[(y_off + 1L):(y_off + Nb)] <<- des_tr$Y
    if (has_trials) {
      trials_all[(y_off + 1L):(y_off + Nb)] <<- des_tr$trials
    }
    if (M > 0L) {
      x_off <- (b - 1L) * N_max * M
      X_row_all[(x_off + 1L):(x_off + Nb * M)] <<- as.numeric(t(des_tr$X))
      if (has_gp) {
        s_off <- (b - 1L) * M
        col_aux_all[(s_off + 1L):(s_off + M)] <<- des_tr$col_aux
      }
      if (has_nd) {
        if (is.null(X_nd) || nrow(X_nd) != G || ncol(X_nd) != M) {
          stop("Dataset ", b, ": newdata design is ", NROW(X_nd), " x ", NCOL(X_nd),
               ", expected ", G, " x ", M, ".", call. = FALSE)
        }
        g_off <- (b - 1L) * G * M
        g_in1_all[(g_off + 1L):(g_off + G * M)] <<- as.numeric(t(X_nd))
      }
    }
  }

  fill_dataset(1L, list(N = p1$N, Y = p1$Y, trials = p1$trials, X = p1$X, col_aux = p1$col_aux), p1$X_new)
  prep_route <- "single"

  if (B >= 2L) {
    # Newdata designs that depend on the training data (group levels, GP/smooth bases,
    # poly(), scale(), ...) need each dataset's own brms model, not dataset 1's.
    need_skel_per_b <- has_nd && (p1$spec_ints[2L] > 0L || has_gp || !.stackable(p1$skel))
    nd_of <- function(b) if (has_nd) newdata_list[[b]] else NULL
    slow_args <- list(formula = p1$formula, family = p1$family_info$brms_family, prior = prior,
                      need_skel = need_skel_per_b, skel = if (need_skel_per_b) NULL else p1$skel,
                      has_nd = has_nd, M = M)
    slow_design <- function(b) .slow_design_one(b, data_list[[b]], nd_of(b), slow_args)

    # Fast route: formula and priors parsed once, only data rebuilt per dataset.
    # Not used for group-level terms with newdata (level matching needs brms's full newdata path).
    fast <- if (has_nd && p1$spec_ints[2L] > 0L) NULL else .make_fast_standata(p1$skel)
    slow2 <- slow_design(2L)
    if (!is.null(fast)) {
      ok <- tryCatch(
        .fast_matches(.fast_design(fast, data_list[[1L]], nd_of(1L)),
                      list(N = p1$N, Y = p1$Y, trials = p1$trials, X = p1$X, col_aux = p1$col_aux, X_new = p1$X_new)) &&
          .fast_matches(.fast_design(fast, data_list[[2L]], nd_of(2L)), slow2),
        error = function(e) FALSE)
      if (!ok) {
        if (isTRUE(getOption("brmscuda.verbose", TRUE))) {
          message("brmscuda: fast data preparation did not match brms for this model; using the slower brms route.")
        }
        fast <- NULL
      }
    }
    # Stacked route (fixed-effect models): all datasets in one brms call, checked
    # against the per-dataset route on datasets 1, 2 and B.
    stk <- if (!is.null(fast)) .stacked_designs(fast, p1$skel, data_list, newdata_list, vars, M) else NULL
    if (!is.null(stk)) {
      ref1 <- list(N = p1$N, Y = p1$Y, trials = p1$trials, X = p1$X, col_aux = p1$col_aux, X_new = p1$X_new)
      # options(brmscuda.verify_stacked = TRUE) checks every dataset, not just 1, 2 and B.
      chk <- if (isTRUE(getOption("brmscuda.verify_stacked", FALSE))) seq_len(B)[-(1:2)] else if (B > 2L) B else integer(0)
      ok <- tryCatch(
        .fast_matches(.stacked_one(stk, 1L, M, G), ref1) &&
          .fast_matches(.stacked_one(stk, 2L, M, G), slow2) &&
          all(vapply(chk, function(b) .fast_matches(.stacked_one(stk, b, M, G),
                                                    .fast_design(fast, data_list[[b]], nd_of(b))), logical(1))),
        error = function(e) FALSE)
      if (!ok) {
        if (isTRUE(getOption("brmscuda.verify_stacked", FALSE))) {
          message("brmscuda: the stacked design did not match the per-dataset design; using the per-dataset route.")
        }
        stk <- NULL
      }
    }
    prep_route <- if (!is.null(stk)) "stacked" else if (!is.null(fast)) "fast" else "brms"
    if (!is.null(stk)) {
      N_vec <- stk$N_vec
      pos <- (stk$ds - 1L) * N_max + sequence(N_vec)
      Y_all[pos] <- stk$Y
      if (has_trials) trials_all[pos] <- as.integer(stk$trials)
      X_row_all[rep((pos - 1L) * M, each = M) + rep.int(seq_len(M), length(pos))] <- as.numeric(t(stk$Xc))
      if (has_nd) g_in1_all <- stk$g_in1
    } else {
      # The brms route costs ~0.3 s per dataset; spread it over CPU workers for big batches.
      pre <- if (is.null(fast) && B >= 3L) .par_slow_designs(3L:B, data_list, newdata_list, slow_args) else NULL
      for (b in 2L:B) {
        des_b <- if (b == 2L) {
          slow2
        } else if (!is.null(fast)) {
          .fast_design(fast, data_list[[b]], nd_of(b))
        } else if (!is.null(pre)) {
          pre[[b - 2L]]
        } else {
          slow_design(b)
        }
        .check_signature(des_b, p1, b)
        fill_dataset(b, des_b, des_b$X_new)
      }
    }
  }
  .check_raw_finite(X_row_all, Y_all, col_aux_all, g_in1_all, N_max, M, G, col_names = p1$col_names,
                    N_vec = N_vec)
  N_max_used <- max(N_vec)
  if (N_max_used > 1024L) stop("N = ", N_max_used, " rows exceeds the limit of 1024 per dataset.", call. = FALSE)

  S_tot <- chains * post_per_chain
  D <- p1$D
  full_diag <- switch(diagnostics, full = TRUE, summary = FALSE,
                      auto = (as.numeric(B) * S_tot * D) <= .full_diag_budget())
  if (full_diag) {
    brmscuda_compile(quiet = TRUE)
    .Call(.BRMSCUDA_ENV$sym_set_capture, TRUE)
    on.exit(.Call(.BRMSCUDA_ENV$sym_set_capture, FALSE), add = TRUE)
  }

  raw <- brmscuda_run_raw(
    spec_ints = p1$spec_ints,
    B = B,
    N_vec = N_vec,
    N_max = N_max,
    M = M,
    D = D,
    X_row = X_row_all,
    Y = Y_all,
    trials = trials_all,
    col_group = p1$col_group,
    col_aux = col_aux_all,
    fixed_priors = p1$fixed_priors,
    hyper_priors = p1$hyper_priors,
    chains = chains,
    warmup = warmup,
    post_per_chain = post_per_chain,
    thin = thin,
    adapt_delta = adapt_delta,
    max_treedepth = max_treedepth,
    fp32_gemv = fp32_gemv,
    seeds = seeds,
    grid_mode = if (has_nd && M > 0L) 1L else 0L,
    G = G,
    grid_in1 = g_in1_all,
    theta = theta,
    weights_mode = if (return_weights) 1L else 0L,
    devices = devices,
    device_weights = device_weights
  )

  # Monitored parameters. Full: every sampled parameter (Intercept, scales, all
  # coefficients). Summary: the kernel's 11 summary slots (Intercept, scales, first
  # coefficients). Both on the same scale: scales (SDs, sdgp, lscale, sigma) as
  # positive values, not their logs -- the folded (tail) Rhat is not invariant to
  # log/exp -- and coefficients as sampled (fixed effects on their own scale,
  # smooth, group-level and GP coefficients as standardised z).
  sc_nms <- p1$scalar_names
  st_names <- c(sc_nms, p1$col_names)[seq_len(D)]
  n_mon <- if (full_diag) D else min(11L, D)
  mon_names <- st_names[seq_len(n_mon)]
  idx_z <- p1$spec_ints[8L]                           # number of scalars (Intercept + scales)
  pos_rows <- if (idx_z >= 2L) 2L:min(idx_z, n_mon) else integer(0)
  if (diagnostics == "auto" && !full_diag) {
    message(sprintf(paste0("brmscuda: diagnostics = \"auto\" checks Rhat for %d of %d parameters per dataset ",
                           "(Intercept, scales and the first coefficients) to limit memory; ",
                           "use diagnostics = \"full\" to cover all of them."), n_mon, D))
  }

  fam_id <- p1$family_info$family_id
  n_divs <- as.integer(colSums(matrix(raw$n_divergent, nrow = chains)))
  mean_lfs <- colMeans(matrix(as.numeric(raw$leapfrogs), nrow = chains))
  hp <- array(raw$hyper_draws, c(12L, S_tot, B))     # [12 x draws x datasets]

  # Rhat for every monitored parameter of every dataset, computed in the compiled
  # library on all CPU threads. Full: straight from the captured draws; summary: from
  # the kernel's summary slots (scales already exp()-ed).
  r_all <- if (full_diag) {
    r <- .rhat_native(NULL, D, post_per_chain, chains, B)
    if (length(pos_rows)) {
      # Scales are checked as positive values. exp() them in R, not in the compiled
      # code: a last-digit difference between exp() implementations can break a tie
      # in the folded ranks and change R-hat in the 4th decimal.
      sc <- .Call(.BRMSCUDA_ENV$sym_state_rows, min(pos_rows) - 1L, max(pos_rows) - 1L)
      r <- matrix(r, D)
      r[pos_rows, ] <- .rhat_native(exp(sc), length(pos_rows), post_per_chain, chains, B)
      r <- as.vector(r)
    }
    r
  } else {
    .rhat_native(hp[seq_len(n_mon), , , drop = FALSE], n_mon, post_per_chain, chains, B)
  }
  # options(brmscuda.rhat_by_param = TRUE): also return every monitored Rhat, [B x n_mon].
  rhat_mat <- if (isTRUE(getOption("brmscuda.rhat_by_param", FALSE))) {
    matrix(r_all, B, n_mon, byrow = TRUE, dimnames = list(NULL, mon_names))
  } else NULL
  rh <- .max_rhat_cols(r_all, mon_names)
  max_rhats <- rh$max_rhat
  worst <- rh$worst

  # Predictions: [datasets x newdata rows] matrices.
  preds <- NULL
  if (has_nd) {
    if (M > 0L) {
      preds <- list(epred_mean = matrix(raw$epred_mean, nrow = B, ncol = G, byrow = TRUE),
                    pr_exceed = matrix(raw$pr_exceed, nrow = B, ncol = G, byrow = TRUE))
    } else {
      # Intercept-only model: the prediction is the same for every newdata row.
      mu <- .inv_link_r(fam_id, hp[1L, , ])                   # [draws x datasets]
      mu <- matrix(mu, nrow = S_tot)
      preds <- list(epred_mean = matrix(colMeans(mu), nrow = B, ncol = G),
                    pr_exceed = matrix(colMeans(mu >= theta), nrow = B, ncol = G))
    }
  }
  # Weights: [draws x (Intercept, columns) x datasets].
  weights_arr <- NULL
  if (return_weights) {
    weights_arr <- aperm(array(raw$weights, c(M + 1L, S_tot, B)), c(2L, 1L, 3L))
    w_names <- c("Intercept", p1$col_names)
    if (length(w_names) == M + 1L) dimnames(weights_arr) <- list(NULL, w_names, NULL)
  }

  diag_tbl <- tibble::tibble(
    dataset_id = seq_len(B),
    N = N_vec,
    max_rhat = max_rhats,
    worst_param = worst,
    n_divergent = n_divs,
    mean_leapfrogs = mean_lfs
  )

  structure(
    list(
      B = B,
      formula = p1$formula,
      family = p1$family_info$brms_family,
      diagnostics = diag_tbl,
      diagnostics_scope = list(mode = if (full_diag) "full" else "summary",
                               n_parameters_total = D, n_parameters_monitored = n_mon,
                               monitored_parameters = mon_names,
                               excluded_parameters = st_names[setdiff(seq_len(D), seq_len(n_mon))]),
      rhat = rhat_mat,
      predictions = preds,
      weights = if (return_weights) weights_arr else NULL,
      seeds = seeds,
      gpu_ms = raw$dev_ms,
      prep_route = prep_route
    ),
    class = "brmscuda_batch"
  )
}

.inv_link_r <- function(family_id, eta) {
  if (family_id %in% c(0L, 1L)) return(stats::plogis(eta))
  if (family_id == 2L) return(eta)
  exp(eta)
}

#' Compute posterior linear predictor draws (`S x N_new`) from a `brmscuda_fit`
#'
#' @param object A `brmscuda_fit` object returned by [brm_cuda_draws()].
#' @param newdata Optional `data.frame` of new observations. Defaults to the
#'   training dataset.
#' @return Numeric matrix `[S_draws x nrow(newdata)]` on the link scale.
#' @export
cuda_linpred <- function(object, newdata = NULL) {
  if (!inherits(object, "brmscuda_fit")) stop("`object` must be a 'brmscuda_fit'.", call. = FALSE)
  p <- object$parsed
  X_eval <- if (is.null(newdata)) {
    p$X
  } else {
    if (!is.data.frame(newdata) || nrow(newdata) < 1L) {
      stop("`newdata` must be a data.frame with at least one row.", call. = FALSE)
    }
    resp <- all.vars(brms::brmsterms(p$skel$formula)$respform)
    need <- setdiff(.model_vars(p$formula, p$skel$data), resp)
    .check_dataset(newdata, 1L, need, what = "newdata")
    sd_nd <- brms::standata(p$skel, newdata = newdata, check_response = FALSE)
    Xn <- .assemble_design_from_standata(sd_nd, means_X = p$means_X, is_newdata = TRUE)$X
    if (nrow(Xn) != nrow(newdata) || ncol(Xn) != p$M) {
      stop("newdata design is ", nrow(Xn), " x ", ncol(Xn), ", expected ", nrow(newdata), " x ", p$M, ".",
           call. = FALSE)
    }
    Xn
  }
  w <- object$weights
  if (p$M == 0L) {
    matrix(w[, 1L], nrow = nrow(w), ncol = nrow(X_eval))
  } else {
    tcrossprod(w[, -1L, drop = FALSE], X_eval) + w[, 1L]
  }
}

#' Compute posterior expected-value draws or summaries from a `brmscuda_fit`
#'
#' @param object A `brmscuda_fit` object returned by [brm_cuda_draws()].
#' @param newdata Optional `data.frame` of new observations. Defaults to the
#'   training dataset.
#' @param summary Logical; if `FALSE` (default), returns the `[S_draws x N_new]`
#'   posterior draw matrix (matching `brms::posterior_epred()`). If `TRUE`,
#'   returns a summary `tibble` with `Estimate`, `Est.Error`, and quantiles.
#' @param probs Numeric vector of quantile probabilities when `summary = TRUE`.
#' @details As `brms::posterior_epred()`: for binomial models the expected
#'   count `trials * p` (so `newdata` must contain the trials variable); the
#'   probability scale otherwise.
#' @return Numeric matrix `[S_draws x N_new]` or a summary `tibble`.
#' @export
cuda_epred <- function(object, newdata = NULL, summary = FALSE, probs = c(0.025, 0.975)) {
  eta <- cuda_linpred(object, newdata = newdata)
  fid <- object$parsed$family_info$family_id
  mu <- .inv_link_r(fid, eta)
  if (fid == 1L) {
    # binomial: expected count = trials * p, as brms::posterior_epred()
    tr <- if (is.null(newdata)) object$parsed$trials else
      brms::standata(object$parsed$skel, newdata = newdata, check_response = FALSE)$trials
    if (is.null(tr) || length(tr) != ncol(mu)) {
      stop("binomial cuda_epred() needs the trials variable in `newdata`.", call. = FALSE)
    }
    mu <- sweep(mu, 2L, as.numeric(tr), `*`)
  }
  if (!isTRUE(summary)) return(mu)

  est <- colMeans(mu)
  err <- apply(mu, 2L, stats::sd)
  qs <- t(apply(mu, 2L, stats::quantile, probs = probs))
  if (length(probs) == 1L) qs <- matrix(qs, ncol = 1L)
  colnames(qs) <- paste0("Q", probs * 100)
  tibble::as_tibble(cbind(Estimate = est, Est.Error = err, qs))
}

#' @importFrom posterior as_draws_array
#' @export
as_draws_array.brmscuda_fit <- function(x, ...) {
  x$draws
}

#' @export
print.brmscuda_fit <- function(x, digits = 2, ...) {
  cat(" Family: ", x$family$family, " (", x$family$link, ")\n", sep = "")
  cat("Formula: ", paste(deparse(x$formula$formula), collapse = " "), "\n", sep = "")
  cat("   Data: ", x$parsed$N, " observations | Basis M = ", x$parsed$M,
      " | State D = ", x$parsed$D, "\n", sep = "")
  cat("  Draws: ", x$mcmc_args$chains, " chains x ", x$mcmc_args$post_per_chain,
      " post-warmup (warmup = ", x$mcmc_args$warmup,
      ", GPU = ", round(x$diagnostics$gpu_ms, 1), " ms, div = ",
      x$diagnostics$n_divergent, ")\n\n", sep = "")
  sm <- posterior::summarise_draws(
    x$draws,
    "mean", "sd",
    ~stats::quantile(.x, probs = c(0.025, 0.975)),
    "rhat", "ess_bulk"
  )
  sm <- sm[sm$variable != "lp__", , drop = FALSE]
  print(sm, n = min(nrow(sm), 25L))
  invisible(x)
}

#' @export
summary.brmscuda_fit <- function(object, ...) {
  posterior::summarise_draws(
    object$draws,
    "mean", "sd",
    ~stats::quantile(.x, probs = c(0.025, 0.50, 0.975)),
    "rhat", "ess_bulk", "ess_tail"
  )
}

#' @export
print.brmscuda_batch <- function(x, ...) {
  cat("brmscuda_batch: ", x$B, " datasets | Family: ", x$family$family,
      " (", x$family$link, ")\n", sep = "")
  cat("Formula: ", paste(deparse(x$formula$formula), collapse = " "), "\n", sep = "")
  cat("GPU wall-clock per shard (ms): ", paste(round(x$gpu_ms, 1), collapse = ", "), "\n", sep = "")
  rh <- x$diagnostics$max_rhat
  sc <- x$diagnostics_scope
  cat("Max split-Rhat across batch:   ", if (anyNA(rh)) "NA (some datasets have non-finite or constant draws)" else
        round(max(rh), 4), "\n", sep = "")
  if (!is.null(sc)) cat("Rhat covers:                   ", sc$n_parameters_monitored, " of ", sc$n_parameters_total,
                        " parameters (", sc$mode, ")\n", sep = "")
  cat("Datasets with Rhat > 1.01:     ", sum(is.na(rh) | rh > 1.01), "\n", sep = "")
  cat("Total divergent transitions:   ", sum(x$diagnostics$n_divergent), "\n", sep = "")
  invisible(x)
}

# Precision mode for the kernel's matrix-vector products. Accepts TRUE ("fp32"), FALSE ("fp64")
# or "mixed": log density in fp64 (identical to "fp64"), gradient's X^T r product in fp32.
.precision_code <- function(x) {
  if (is.logical(x) && length(x) == 1L && !is.na(x)) return(if (x) 1L else 0L)
  code <- c(fp64 = 0L, fp32 = 1L, mixed = 2L)[match.arg(as.character(x), c("fp64", "fp32", "mixed"))]
  unname(code)
}
