# Multi-GPU Cooperative Binary Probit BART Interface ---------------------------

#' Execute batched Binary Probit BART across single or multiple CUDA GPUs
#'
#' Implements exact Chipman, George & McCulloch (2010) + Albert & Chib (1993)
#' Binary Probit BART (`1` cooperative CUDA thread-block per Markov chain; zero
#' SIMT warp divergence) with on-GPU grid prediction and optional ensemble
#' caching for [brmscuda_score_bart_subgroups()].
#'
#' @param B Integer number of independent datasets in the batch.
#' @param N_vec Integer vector of length `B` giving sample sizes (`<= 1024`).
#' @param N_max Integer padded row count (`max(N_vec)`).
#' @param P Integer number of continuous predictors (`<= 16`).
#' @param X_row Numeric vector of length `B * N_max * P` (row-major `[N_max x P]`
#'   predictor matrices stacked across `b = 1..B`).
#' @param Y Integer vector (`0`/`1`) of length `B * N_max`.
#' @param n_trees Integer number of trees in the sum-of-trees ensemble (default `200L`).
#' @param k,power,base Numeric CGM BART prior hyperparameters (defaults `2.5, 2.0, 0.95`).
#' @param chains,burn,post_per_chain,thin Integer MCMC controls.
#' @param seeds Integer vector of length `B` giving per-dataset RNG seeds.
#' @param G Integer number of prediction grid points per dataset (`0L` if none).
#' @param X_grid_row Optional numeric vector of length `B * G * P` (row-major).
#' @param theta Numeric threshold for posterior exceedance `Pr(p(x) >= theta)`.
#' @param cache_trees Logical; if `TRUE`, caches post-burnin tree ensembles in
#'   host memory for [brmscuda_score_bart_subgroups()].
#' @param devices,device_weights Optional multi-GPU device IDs and shard weights.
#' @return Named list with `epred_mean`, `pr_exceed`, and `dev_ms`.
#' @export
brmscuda_run_bart_raw <- function(
    B,
    N_vec,
    N_max,
    P,
    X_row,
    Y,
    n_trees = 200L,
    k = 2.5,
    power = 2.0,
    base = 0.95,
    chains = 4L,
    burn = 500L,
    post_per_chain = 250L,
    thin = 2L,
    seeds,
    G = 0L,
    X_grid_row = NULL,
    theta = 0.35,
    cache_trees = FALSE,
    devices = NULL,
    device_weights = NULL
) {
  brmscuda_compile(quiet = TRUE)
  devs_df <- .BRMSCUDA_ENV$devices_df
  if (is.null(devices)) {
    devices <- if (nrow(devs_df) > 0L) devs_df$device_id else 0L
  }
  devices <- as.integer(devices)
  if (is.null(device_weights)) {
    if (nrow(devs_df) > 0L && all(devices %in% devs_df$device_id)) {
      device_weights <- devs_df$suggested_weight[match(devices, devs_df$device_id)]
    } else {
      device_weights <- rep(1.0 / length(devices), length(devices))
    }
  }

  ints <- as.integer(c(
    B, N_max, P, n_trees, chains, burn, post_per_chain, thin,
    G, as.integer(isTRUE(cache_trees))
  ))
  dbls <- as.numeric(c(k, power, base, theta))

  do.call(".Call", list(
    .BRMSCUDA_ENV$sym_bart_run,
    ints,
    dbls,
    as.integer(N_vec),
    as.numeric(X_row),
    as.integer(Y),
    as.integer(seeds),
    if (G > 0L && !is.null(X_grid_row)) as.numeric(X_grid_row) else NULL,
    devices,
    as.numeric(device_weights)
  ))
}

#' Score subgroups and reference populations from cached GPU Probit BART draws
#'
#' @param dev_id Integer 0-based CUDA device ID.
#' @param B,N_max,P_max,P,S_used Integer batch, observation, population,
#'   predictor, and draw counts.
#' @param N_vec Integer vector of length `B` with enrolled counts.
#' @param in_R Integer vector (`0`/`1`) of length `B * N_max` indicating subgroup
#'   membership.
#' @param X_pat_row Numeric vector of length `B * N_max * P` of patient predictors.
#' @param N_pop_vec Integer vector of length `B` with reference population counts.
#' @param X_pop_row Optional numeric vector of length `B * P_max * P` of
#'   reference population predictors.
#' @return Named list with `p_ALL`, `p_R`, `p_NR`, and `p_pop_mean`.
#' @export
brmscuda_score_bart_subgroups <- function(
    dev_id = 0L,
    B,
    N_max,
    P_max,
    P,
    S_used,
    N_vec,
    in_R,
    X_pat_row,
    N_pop_vec,
    X_pop_row = NULL
) {
  brmscuda_compile(quiet = TRUE)
  ints <- as.integer(c(dev_id, B, N_max, P_max, P, S_used))
  do.call(".Call", list(
    .BRMSCUDA_ENV$sym_bart_score,
    ints,
    as.integer(N_vec),
    as.integer(in_R),
    as.numeric(X_pat_row),
    as.integer(N_pop_vec),
    if (P_max > 0L && !is.null(X_pop_row)) as.numeric(X_pop_row) else NULL
  ))
}
