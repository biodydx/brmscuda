# ==============================================================================
# run_g3.R — FULL G3 gate: posterior parity vs the cmdstanr oracle (plan §8).
#
# 4 chains x 1000 warmup x 1000 draws on BOTH sides (GPU NUTS + Stan). For
# every compared parameter element (all scalar params + up to 20 random elements
# of each vector param) and each of mean / sd / q5 / q95:
#
#   |stat_gpu - stat_stan| <= 4 * sqrt(mcse_gpu^2 + mcse_stan^2)
#
# with batch-means MCSE (autocorrelation-aware; the statistic is recomputed on
# each batch and the batch statistics pooled). Sampler-quality checks (GPU side):
#   R-hat < 1.01 (worst over elements), bulk ESS > 400, tail ESS > 400, and
#   divergences <= stan_div + 1% of draws. The bulk/tail ESS estimators are
#   exact dependency-free ports of posterior 1.8.1's ess_bulk/ess_tail (NR-2
#   estimator fix; cross-checked bit-exact).
#
# Multiplicity: at most 1 failed parity test per 100 tests is tolerated. Any
# failure beyond that (or a hard sampler-quality/divergence failure) triggers ONE
# rerun with new seeds; failing the rerun is a hard fail.
#
# NR-2 (human decision 2026-12-11): the ESS > 400 threshold STAYS; the run
# LENGTH adapts. Each model runs at 4 x 1000 warmup x 1000 draws; if the Stan
# ORACLE's own min bulk or tail ESS < 400, the draws are DOUBLED for BOTH
# backends (warmup stays 1000) and repeated, up to 4 x 8000. The GPU must then
# reach bulk and tail ESS >= 400 at the same length Stan did, plus a new hard
# check: GPU ESS per draw >= 0.5x Stan's on every param (ess_ratio_gpu_vs_stan).
# If Stan cannot reach 400 even at 8000 draws, the model is mis-specified for
# validation: change the zoo model's DATA (more groups / obs), never the gate.
#
# Usage:
#   Rscript inst/validation/run_g3.R [--models all|<name>,<name>]
#                                    [--chains 4] [--warmup 1000] [--draws 1000]
#                                    [--seed 20261210] [--force]
#
# Exit code = number of hard-failing models (BLOCKED models do not fail the run).
# ==============================================================================

suppressMessages({
  library(brms)
  library(cmdstanr)
})

ca <- commandArgs(trailingOnly = TRUE)
getopt <- function(flag, default) {
  ti <- match(flag, ca)
  if (!is.na(ti) && length(ca) >= ti + 1L) ca[[ti + 1L]] else default
}
models_arg <- getopt("--models", "all")
chains_n   <- as.integer(getopt("--chains", "4"))
warmup_n   <- as.integer(getopt("--warmup", "1000"))
draws_n    <- as.integer(getopt("--draws", "1000"))
seed_base  <- as.integer(getopt("--seed", "20261210"))
force      <- "--force" %in% ca
rerun_seed <- seed_base + 777L          # new seeds for the single rerun
max_vec_el <- 20L                        # cap random elements per vector param

fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/run_g3.R", call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))   # sources every zoo_*.R corpus
source(file.path(val_dir, "g2_mirrors.R"))
source(file.path(val_dir, "g2_harness.R"))

stan_dir <- file.path(pkg_root, "dev", "logs", "g2_stan")
dir.create(stan_dir, showWarnings = FALSE, recursive = TRUE)
# --shard k/K runs every K-th model and writes its own file; merge_shards.R
# combines them.
shard <- .gate_shard(ca)
results_path <- file.path(pkg_root, "dev", "logs", paste0("g3_results", shard$suffix, ".rds"))

zoo <- .zoo_load_all(val_dir)
if (!identical(models_arg, "all")) {
  want <- trimws(strsplit(models_arg, ",")[[1L]])
  zoo <- zoo[vapply(zoo, function(m) m$name %in% want, logical(1))]
  if (length(zoo) == 0L) stop("no zoo models match --models ", models_arg,
                              call. = FALSE)
}
zoo <- shard$pick(zoo)

if (!brmscuda::cuda_available(compile = TRUE)) {
  cat("CUDA/nvcc unavailable; cannot run GPU sampling.\n")
  quit(status = 2L)
}

# ------------------------------------------------------------------------------
# Statistics helpers (validation-only; dependency-free — the posterior package
# crashed this R session on draws_array construction, see run_g3_short.R).
# ------------------------------------------------------------------------------

# Batch-means MCSE of a single statistic. Splits EACH chain into `batches` equal
# batches, recomputes stat_fn on every batch, pools the chain x batch statistics,
# MCSE = sd(pooled)/sqrt(n_batch). Autocorrelation-aware; conservative.
.g3_stat_mcse <- function(x_chains, stat_fn, batches = 10L) {
  C <- nrow(x_chains); S <- ncol(x_chains)
  b <- min(batches, max(2L, S %/% 10L))
  L <- S %/% b
  if (L < 2L) return(NA_real_)
  stats <- vapply(seq_len(C), function(c) {
    vapply(seq_len(b), function(bb) {
      stat_fn(x_chains[c, ((bb - 1L) * L + 1L):(bb * L)])
    }, numeric(1))
  }, numeric(b))
  sd(as.numeric(stats)) / sqrt(C * b)
}

.g3_batch_mcse <- function(x_chains, batches = 10L)
  .g3_stat_mcse(x_chains, mean, batches)

# Gelman-Rubin R-hat for a chains x S matrix.
.g3_rhat <- function(M) {
  C <- nrow(M); S <- ncol(M)
  if (C < 2L) return(NA_real_)
  cm <- rowMeans(M); cv <- apply(M, 1L, stats::var)
  W <- mean(cv)
  if (!is.finite(W) || W <= 0) return(NA_real_)
  B <- S * stats::var(cm)
  vp <- ((S - 1) / S) * W + B / S
  sqrt(vp / W)
}

# Bulk/tail ESS — EXACT dependency-free ports of posterior 1.8.1's
# ess_bulk/ess_tail (NR-2: the old batch-mean estimators diverged from
# posterior by up to 92% on tail is the cross-check,
# probe_posterior_ess_src.R pins the upstream source). Gate inputs stay
# dependency-free (the posterior package crashed the host R session); the
# numbers now match posterior. Conventions pinned from the deparsed source:
#   - matrices are iterations x chains internally (gate matrices M are
#     chains x S and are transposed at the .g3_*_ess wrappers);
#   - bulk = .ess(z_scale(.split_chains(x))): split each chain in half, pooled
#     Blom rank-normalization, then the Geyer initial-positive/monotone-sequence
#     autocorrelation ESS with the 1/log10(ess) tau cap (posterior warns on the
#     cap; we cap silently);
#   - tail = min(ESS of the x <= q05 indicator, ESS of the x >= q95 indicator),
#     split-chains applied AFTER the indicator (no rank-normalization);
#   - should_return_NA: any NA/infinite value or (near-)constant draws -> NA.
.post_is_constant <- function(x, tol = .Machine$double.eps) {
  r <- range(x)
  spread <- r[2] - r[1]
  r[1] == r[2] || (is.finite(spread) && spread <= tol * max(abs(r)))
}
.post_should_return_NA <- function(x) {
  anyNA(x) || any(is.infinite(x)) || .post_is_constant(x)
}
.post_autocovariance <- function(x) {
  N <- length(x)
  varx <- stats::var(x)
  if (varx == 0) return(rep(0, N))
  M <- stats::nextn(N, factors = c(2, 3, 5))   # FFT padding length
  Mt2 <- 2 * M
  yc <- x - mean(x)
  yc <- c(yc, rep.int(0, Mt2 - N))
  ac <- Re(stats::fft(abs(stats::fft(yc))^2, inverse = TRUE)[1:N])
  ac <- ac / ac[1] * varx * (N - 1) / N
  ac
}
.post_split_chains <- function(x) {
  x <- as.matrix(x)
  niter <- NROW(x)
  if (niter == 1L) return(x)
  half <- niter / 2
  # EXACT upstream behavior, incl. the odd-niter row skip (ceiling(half + 1))
  cbind(x[seq_len(floor(half)), , drop = FALSE],
        x[ceiling(half + 1):niter, , drop = FALSE])
}
.post_z_scale <- function(x, c = 3 / 8) {
  # pooled Blom rank-normalization (backtransform_ranks: (r - c)/(S - 2c + 1))
  r <- rank(as.array(x), ties.method = "average")
  z <- stats::qnorm((r - c) / (length(r) - 2 * c + 1))
  z[is.na(x)] <- NA
  array(z, dim = dim(x))
}
.post_ess <- function(x) {
  x <- as.matrix(x)
  nchains <- NCOL(x)
  niterations <- NROW(x)
  if (niterations < 3L || .post_should_return_NA(x)) return(NA_real_)
  acov <- apply(x, 2, .post_autocovariance)      # niterations x nchains
  acov_means <- rowMeans(acov)
  mean_var <- acov_means[1] * niterations / (niterations - 1)
  var_plus <- mean_var * (niterations - 1) / niterations
  if (nchains > 1L) {
    var_plus <- var_plus + stats::var(colMeans(x))
  }
  rho_hat_t <- rep.int(0, niterations)
  t <- 0
  rho_hat_even <- 1
  rho_hat_t[t + 1] <- rho_hat_even
  rho_hat_odd <- 1 - (mean_var - acov_means[t + 2]) / var_plus
  rho_hat_t[t + 2] <- rho_hat_odd
  while (t < NROW(acov) - 5 && !is.nan(rho_hat_even + rho_hat_odd) &&
         (rho_hat_even + rho_hat_odd > 0)) {
    t <- t + 2
    rho_hat_even <- 1 - (mean_var - acov_means[t + 1]) / var_plus
    rho_hat_odd <- 1 - (mean_var - acov_means[t + 2]) / var_plus
    if ((rho_hat_even + rho_hat_odd) >= 0) {
      rho_hat_t[t + 1] <- rho_hat_even
      rho_hat_t[t + 2] <- rho_hat_odd
    }
  }
  max_t <- t
  if (rho_hat_even > 0) rho_hat_t[max_t + 1] <- rho_hat_even
  t <- 0
  while (t <= max_t - 4) {
    t <- t + 2
    if (rho_hat_t[t + 1] + rho_hat_t[t + 2] > rho_hat_t[t - 1] + rho_hat_t[t]) {
      rho_hat_t[t + 1] <- (rho_hat_t[t - 1] + rho_hat_t[t]) / 2
      rho_hat_t[t + 2] <- rho_hat_t[t + 1]
    }
  }
  ess <- nchains * niterations
  tau_hat <- -1 + 2 * sum(rho_hat_t[1:max_t]) + rho_hat_t[max_t + 1]
  tau_bound <- 1 / log10(ess)
  if (tau_hat < tau_bound) tau_hat <- tau_bound   # cap (posterior warns)
  ess / tau_hat
}
.post_ess_quantile <- function(x, prob) {
  if (.post_should_return_NA(x)) return(NA_real_)
  x <- as.matrix(x)
  q <- stats::quantile(x, prob)
  I <- if (prob > 0.5) x >= q else x <= q
  .post_ess(.post_split_chains(I))
}
# Gate-facing wrappers: M is chains x S (run_g3 layout); transpose to the
# iterations x chains orientation posterior works in.
.g3_bulk_ess <- function(M) {
  X <- t(as.matrix(M))
  .post_ess(.post_z_scale(.post_split_chains(X)))
}
.g3_tail_ess <- function(M) {
  X <- t(as.matrix(M))
  min(.post_ess_quantile(X, 0.05), .post_ess_quantile(X, 0.95))
}

# Constrain a matrix of unconstrained draws (n x D, IR param order) element-wise.
# item 5: transform-4 params (cholesky_factor_corr L_t) contribute their
# K x K CONSTRAINED factor (K^2 columns, column-major — the comparison is on
# the constrained scale), not the K(K-1)/2 free q values.
.g3_constrain_draws <- function(ir, Q) {
  n_x <- ir$D
  for (p in ir$params) {
    if (identical(as.integer(p$transform), 4L))
      n_x <- n_x - p$size + p$K^2L
    else if (identical(as.integer(p$transform), 5L))
      n_x <- n_x - p$size + p$constrained_size
  }
  X <- matrix(NA_real_, nrow(Q), n_x)
  oq <- 1L  # q column (advances by p$size)
  ox <- 1L  # X column (advances by the comparison element count)
  for (p in ir$params) {
    if (identical(as.integer(p$transform), 4L)) {
      K <- p$K
      # NB: lapply, NOT vapply(..., list()) — FUN.VALUE = list() has length
      # 0 and vapply rejects the length-K^2 matrix results.
      Ls <- lapply(seq_len(nrow(Q)), function(r) {
        # oq is 1-BASED (the non-transform-4 branch reads Q[, oq] then
        # advances) — the q columns are oq .. oq + size - 1
        brmscuda:::.brmscuda_constrain_chol(
          K, Q[r, oq + seq_len(p$size) - 1L])$L
      })
      for (j in seq_len(K)) {
        for (i in seq_len(K)) {
          X[, ox] <- vapply(Ls, function(Lm) Lm[i, j], numeric(1))
          ox <- ox + 1L
        }
      }
      oq <- oq + p$size
      next
    }
    if (identical(as.integer(p$transform), 5L)) {
      K <- p$constrained_size
      for (r in seq_len(nrow(Q))) {
        X[r, ox:(ox + K - 1L)] <- brmscuda:::.brmscuda_constrain_simplex(
          Q[r, oq + seq_len(p$size) - 1L])$x
      }
      oq <- oq + p$size
      ox <- ox + K
      next
    }
    if (identical(as.integer(p$transform), 6L)) {
      M <- p$size
      for (r in seq_len(nrow(Q))) {
        X[r, ox:(ox + M - 1L)] <- brmscuda:::.brmscuda_constrain_ordered(
          Q[r, oq + seq_len(M) - 1L])$x
      }
      oq <- oq + M
      ox <- ox + M
      next
    }
    for (k in seq_len(p$size)) {
      X[, ox] <- .g2_constrain1(p$transform, p$lb, p$ub, Q[, oq])
      oq <- oq + 1L
      ox <- ox + 1L
    }
  }
  X
}

# Expand IR params to Stan-style comparison names: scalars as-is, vectors as
# name[i]; cap random elements of a vector param at max_vec_el.
.g3_param_names <- function(ir, max_vec_el, seed) {
  set.seed(seed)
  vnames <- character(0)
  for (p in ir$params) {
    if (brmscuda:::.brmscuda_param_is_vector(p)) {
      # item 5: transform-4 params (L_t) are compared on the CONSTRAINED
      # K x K factor (K^2 entries), not the K(K-1)/2 free q values.
      n_comp <- if (identical(as.integer(p$transform), 4L)) p$K^2L else
                if (!is.null(p$constrained_size)) p$constrained_size else p$size
      idx <- seq_len(n_comp)
      if (n_comp > max_vec_el) idx <- sort(sample(idx, max_vec_el))
      if (!is.null(p$csv_dim)) {
        # item 5 matrix-valued params (correlated z_t; L_t constrained
        # factor): column-major two-index names (coeff fastest), matching
        # .brmscuda_param_vnames.
        M <- p$csv_dim[1]
        nm <- character(length(idx))
        for (j in seq_along(idx)) {
          k <- idx[j]
          nm[j] <- sprintf("%s[%d][%d]", p$name,
                           (k - 1L) %% M + 1L, (k - 1L) %/% M + 1L)
        }
        vnames <- c(vnames, nm)
      } else if (is.null(p$dim)) {
        vnames <- c(vnames, paste0(p$name, "[", idx, "]"))
      } else {
        # P3.7 array[M] vector[N] (z_1): flat index k -> (m, n) row-major
        # (first index slowest), matching the IR's flat q layout.
        nm <- character(length(idx))
        for (j in seq_along(idx)) {
          k <- idx[j]
          m <- (k - 1L) %/% p$dim[2] + 1L
          n <- (k - 1L) %% p$dim[2] + 1L
          nm[j] <- sprintf("%s[%d][%d]", p$name, m, n)
        }
        vnames <- c(vnames, nm)
      }
    } else {
      vnames <- c(vnames, p$name)
    }
  }
  vnames
}

# ------------------------------------------------------------------------------
# One (GPU vs Stan) comparison pass for a model at a given seed. Returns a result
# list; never throws (errors captured).
# ------------------------------------------------------------------------------
run_once <- function(m, seed, chains_n, warmup_n, draws_n, force) {
  res <- list(name = m$name, seed = seed, checks = list(), pass = TRUE,
              blocked = FALSE, error = NULL, params = NULL,
              n_parity_tests = 0L, n_parity_fail = 0L, hard_fail = FALSE,
              stan_min_ess = NA_real_)
  # NOTE: <<- required (closure mutation; see run_g2.R).
  chk <- function(name, ok, detail = "") {
    res$checks[[name]] <<- list(ok = ok, detail = detail)
    if (!ok) res$pass <<- FALSE
    cat(sprintf("  [%s] %-22s %s\n", if (ok) "PASS" else "FAIL", name, detail))
    flush.console()
  }
  t0 <- function() Sys.time()
  elapsed <- function(t) as.numeric(difftime(Sys.time(), t, units = "secs"))

  tryCatch({
    d <- m$data_fn(seed, m$N_default)

    ir <- brmscuda_ir(m$formula, data = d, family = m$family, prior = m$prior)
    cat(sprintf("  IR built: family=%s D=%d N=%d\n", ir$family$name, ir$D,
                ir$data$N))
    flush.console()

    sc <- brms::stancode(m$formula, data = d, family = m$family, prior = m$prior)
    sdta <- brms::standata(m$formula, data = d, family = m$family, prior = m$prior)
    stan_file <- file.path(stan_dir, paste0(m$name, ".stan"))
    writeLines(sc, stan_file)
    t <- t0()
    mod <- cmdstanr::cmdstan_model(stan_file)
    res$stan_compile_s <- elapsed(t)

    # Stan sampling (NR-1 retries)
    t <- t0()
    sres <- .g2_sample_with_retry(mod, sdta, seed,
                                  file.path(stan_dir,
                                            paste0(m$name, "_g3_sample")),
                                  n_chains = chains_n,
                                  warmup = warmup_n, draws = draws_n)
    res$stan_sample_s <- elapsed(t)
    res$sample_tries <- sres$tries
    cat(sprintf("  Stan sampled (%d chain(s) ok after %d attempt(s), %.0fs)\n",
                sres$n_chains, sres$tries, res$stan_sample_s))
    flush.console()

    exp_vnames <- .g3_param_names(ir, max_vec_el, seed)
    # IR flatten order (column order of the constrained GPU draws); P3.7:
    # dim-aware names (z_1[1][1]...) via the package helper.
    flat <- unlist(lapply(ir$params, brmscuda:::.brmscuda_param_vnames),
                   use.names = FALSE)
    # col_idx[j] = column of exp_vnames[j] in the flatten order.
    col_idx <- match(exp_vnames, flat)
    stopifnot(!any(is.na(col_idx)))

    # Stan draws per chain (constrained, comparison-name order) + diagnostics
    X_stan_chains <- list(); stan_div <- 0L; stan_lp <- numeric(0)
    for (cf in sres$csvs) {
      mm <- .g2_read_chain_draws(cf, exp_vnames)
      if (is.null(mm)) next
      X_stan_chains[[length(X_stan_chains) + 1L]] <- mm
      dt <- utils::read.csv(cf, check.names = FALSE, comment.char = "#")
      if ("divergent__" %in% names(dt)) {
        stan_div <- stan_div + sum(as.numeric(dt$divergent__), na.rm = TRUE)
      }
      if ("lp__" %in% names(dt)) stan_lp <- c(stan_lp, dt$lp__)
    }
    stopifnot(length(X_stan_chains) == sres$n_chains)
    X_stan <- do.call(rbind, X_stan_chains)

    # GPU sampling
    t <- t0()
    g <- brmscuda_sample(ir, chains = chains_n, warmup = warmup_n,
                         draws = draws_n, thin = 1L, seed = seed,
                         device = 0L, force = force)
    res$gpu_sample_s <- elapsed(t)
    cat(sprintf("  GPU sampled (%.1fs)\n", res$gpu_sample_s))
    flush.console()

    chk("gpu_sample",
        all(g$init_fail == 0L) && all(is.finite(g$draws_q)) &&
          all(is.finite(g$lp)),
        sprintf("init_fail=%d, finite=%s, n=%d", sum(g$init_fail),
                all(is.finite(g$draws_q)), nrow(g$draws_q)))

    X_gpu_full <- .g3_constrain_draws(ir, g$draws_q)
    X_gpu <- X_gpu_full[, col_idx, drop = FALSE]
    # X_stan is ALREADY in exp_vnames order (.g2_read_chain_draws selects and
    # renames the columns), so it must NOT be re-subset by col_idx — col_idx
    # indexes the FLAT (IR) order and goes out of bounds whenever a vector
    # param is sampled down below its full size (max_vec_el < size, e.g.
    # a23's z_2 with 24 levels). Item 3 fix; harmless identity while every
    # vector param fits under max_vec_el (col_idx == 1:n).
    gpu_div <- sum(g$divergent)

    # ---- per-element parity: mean / sd / q5 / q95 ----------------------------
    rows <- list()
    n_tests <- 0L; n_fail <- 0L
    worst_rhat <- 0; min_bulk_ess <- Inf; min_tail_ess <- Inf
    for (j in seq_along(exp_vnames)) {
      nm <- exp_vnames[j]
      xs <- X_stan[, j]; xg <- X_gpu[, j]
      Ms <- matrix(xs, nrow = sres$n_chains, byrow = TRUE)
      Mg <- matrix(xg, nrow = chains_n, byrow = TRUE)

      stats <- c()
      for (st in c("mean", "sd", "q5", "q95")) {
        fn <- switch(st,
                     mean = function(v) mean(v),
                     sd   = function(v) stats::sd(v),
                     q5   = function(v) stats::quantile(v, 0.05),
                     q95  = function(v) stats::quantile(v, 0.95))
        sg <- fn(xg); ss <- fn(xs)
        eg <- .g3_stat_mcse(Mg, fn); es <- .g3_stat_mcse(Ms, fn)
        band <- 4 * sqrt(es^2 + eg^2)
        ok <- abs(sg - ss) <= band
        # item 5: structural CONSTANTS (cholesky factor diagonal = 1, upper
        # triangle = 0) have zero variance on BOTH sides -> band is 0/NA and
        # the naive comparison would count NA as a fail; exact agreement is
        # parity, disagreement is a hard fail.
        if (!is.finite(band) || band == 0) ok <- isTRUE(sg == ss)
        n_tests <- n_tests + 1L
        if (!isTRUE(ok)) n_fail <- n_fail + 1L   # NA band counts as fail
        stats <- c(stats, sg, ss, eg, es, as.numeric(ok))
      }
      rh <- .g3_rhat(Mg)
      be <- .g3_bulk_ess(Mg); te <- .g3_tail_ess(Mg)
      # NR-2: the ORACLE's own bulk/tail ESS (same estimators, same draws)
      # decides the run length and feeds the ess_ratio_gpu_vs_stan check.
      bs <- .g3_bulk_ess(Ms); ts <- .g3_tail_ess(Ms)
      if (!is.na(rh) && rh > worst_rhat) worst_rhat <- rh
      if (!is.na(be) && be < min_bulk_ess) min_bulk_ess <- be
      if (!is.na(te) && te < min_tail_ess) min_tail_ess <- te
      rows[[length(rows) + 1L]] <- data.frame(
        param = nm,
        mean_g = stats[1], mean_s = stats[2], mcse_g = stats[3], mcse_s = stats[4], ok_mean = stats[5],
        sd_g = stats[6], sd_s = stats[7], sdmcse_g = stats[8], sdmcse_s = stats[9], ok_sd = stats[10],
        q5_g = stats[11], q5_s = stats[12], q5mcse_g = stats[13], q5mcse_s = stats[14], ok_q5 = stats[15],
        q95_g = stats[16], q95_s = stats[17], q95mcse_g = stats[18], q95mcse_s = stats[19], ok_q95 = stats[20],
        rhat_g = rh, bulk_ess_g = be, tail_ess_g = te,
        bulk_ess_s = bs, tail_ess_s = ts,
        stringsAsFactors = FALSE)
    }
    res$params <- do.call(rbind, rows)
    res$n_parity_tests <- n_tests
    res$n_parity_fail <- n_fail

    # ---- sampler-quality + divergence checks (hard) --------------------------
    allowance <- max(1L, n_tests %/% 100L)
    chk("mean_sd_q_parity", n_fail <= allowance,
        sprintf("%d/%d parity tests failed (allow %d by multiplicity)",
                n_fail, n_tests, allowance))
    rhat_ok <- worst_rhat < 1.01
    chk("rhat_gpu", rhat_ok, sprintf("worst GPU R-hat = %.4f (< 1.01)", worst_rhat))
    ess_ok <- (is.finite(min_bulk_ess) && min_bulk_ess > 400) &&
              (is.finite(min_tail_ess) && min_tail_ess > 400)
    chk("ess_gpu", ess_ok,
        sprintf("min bulk ESS = %.0f, min tail ESS = %.0f (> 400)",
                min_bulk_ess, min_tail_ess))

    # NR-2 run-length input: the oracle's own min bulk/tail ESS over all
    # compared elements (NA when every element's ESS is degenerate).
    sme_vals <- c(res$params$bulk_ess_s, res$params$tail_ess_s)
    sme_vals <- sme_vals[is.finite(sme_vals)]
    res$stan_min_ess <- if (length(sme_vals) > 0L) min(sme_vals) else NA_real_

    # NR-2 new hard check: GPU ESS per draw >= 0.5x Stan's on EVERY param
    # (bulk and tail). Both sides ran the same draws_n, so the per-draw ratio
    # equals the ESS ratio; elements with a non-finite ESS on either side are
    # skipped (cannot be evaluated).
    ratio_ok <- TRUE; ratio_worst <- Inf; ratio_worst_param <- "n/a"
    for (j in seq_len(nrow(res$params))) {
      for (kd in c("bulk", "tail")) {
        eg <- res$params[[paste0(kd, "_ess_g")]][j]
        es <- res$params[[paste0(kd, "_ess_s")]][j]
        if (!is.finite(eg) || !is.finite(es) || es <= 0) next
        rr <- (eg / draws_n) / (es / draws_n)
        if (rr < ratio_worst) {
          ratio_worst <- rr
          ratio_worst_param <- sprintf("%s (%s)", res$params$param[j], kd)
        }
        if (rr < 0.5) ratio_ok <- FALSE
      }
    }
    chk("ess_ratio_gpu_vs_stan", ratio_ok && is.finite(ratio_worst),
        sprintf("min GPU/Stan ESS-per-draw ratio = %.2f at %s (>= 0.5 required)",
                ratio_worst, ratio_worst_param))

    div_ok <- gpu_div <= stan_div + 0.01 * (chains_n * draws_n)
    chk("divergences", div_ok,
        sprintf("gpu=%d stan=%d (tol stan + 1%% of draws)", gpu_div, stan_div))

    # plain <- (NOT <<-): the tryCatch body is evaluated in the run_once frame,
    # so <<- would skip it and fail to find res (DECISIONS R <<- pitfall).
    if (n_fail > allowance || !rhat_ok || !ess_ok || !ratio_ok || !div_ok)
      res$hard_fail <- TRUE

    cat(sprintf("  [info] lp mean gpu=%.2f stan=%.2f\n", mean(g$lp), mean(stan_lp)))
    flush.console()
  }, error = function(e) {
    msg <- paste(conditionMessage(e), collapse = "\n")
    res$error <<- msg
    res$pass <<- FALSE
    res$hard_fail <<- TRUE
    if (grepl("Stan sampling failed after", msg, fixed = TRUE)) {
      res$blocked <<- TRUE
    }
    cat(sprintf("  [%s] %-22s ERROR: %s\n",
                if (isTRUE(res$blocked)) "BLOCKED" else "FAIL", "model", msg))
    flush.console()
  })
  res
}

# ------------------------------------------------------------------------------
# Main: run each model; on failure (not blocked) rerun ONCE with new seeds.
# ------------------------------------------------------------------------------
cat(sprintf("G3 run: %d model(s), chains=%d, warmup=%d, draws=%d (NR-2: doubling to %d while Stan oracle min ESS < 400), seed=%d, force=%s\n",
            length(zoo), chains_n, warmup_n, draws_n, 8000L, seed_base,
            as.character(force)))
cat(sprintf("zoo: %s\n", paste(vapply(zoo, function(m) m$name, character(1)),
                               collapse = ", ")))
flush.console()

# NR-2 adaptive length: run at D draws; while the Stan ORACLE's min bulk/tail
# ESS < 400, double D for BOTH backends (warmup stays) up to 8000 and repeat.
# At the first D where Stan reaches 400, run_once's checks ARE the gate (the
# GPU must reach 400 at that same length). Intermediate rungs are probes only.
g3_max_draws <- 8000L
run_model <- function(m, seed) {
  D <- draws_n
  r <- NULL
  repeat {
    r <- run_once(m, seed, chains_n, warmup_n, D, force)
    # run_once threw (error set, e.g. a gate-code bug or a blocked Stan
    # oracle): doubling draws cannot fix a deterministic failure — stop the
    # ladder immediately; the caller's rerun policy decides what happens next.
    # (Without this, an errored run has stan_min_ess = NA and the ladder
    # pointlessly re-samples up to 8000 draws before reporting.)
    if (!is.null(r$error)) break
    sme <- r$stan_min_ess
    if (is.finite(sme) && sme >= 400) {
      cat(sprintf("  [NR-2] Stan oracle min ESS %.0f >= 400 at %d draws; gating at this length\n",
                  sme, D))
      break
    }
    if (D >= g3_max_draws) {
      r$pass <- FALSE; r$hard_fail <- TRUE
      r$error <- sprintf(paste0("NR-2: Stan oracle min bulk/tail ESS %s < 400 even at ",
                                "%d draws: model mis-specified for validation - change the ",
                                "zoo model's DATA (more groups / obs), never the gate"),
                         if (is.finite(sme)) sprintf("%.0f", sme) else "NA", D)
      break
    }
    cat(sprintf("  [NR-2] Stan oracle min ESS %s < 400; doubling draws to %d\n",
                if (is.finite(sme)) sprintf("%.0f", sme) else "NA", D * 2L))
    flush.console()
    D <- D * 2L
  }
  r$draws_final <- D
  r
}

all_res <- list()
for (m in zoo) {
  cat("\n== ", m$name, " ==\n", sep = "")
  r1 <- run_model(m, seed_base)
  if (!r1$pass && !isTRUE(r1$blocked)) {
    cat("  -- failure; rerunning once with new seeds --\n")
    r2 <- run_model(m, rerun_seed)
    r2$rerun <- TRUE
    if (r2$pass) {
      cat("  -- rerun PASSED --\n")
    } else {
      cat("  -- rerun FAILED: hard fail --\n")
    }
    r1 <- r2
  }
  all_res[[m$name]] <- r1
}

merged_res <- if (!identical(models_arg, "all") && file.exists(results_path)) {
  prev <- readRDS(results_path)
  for (nm in names(all_res)) prev[[nm]] <- all_res[[nm]]
  prev
} else {
  all_res
}
saveRDS(merged_res, results_path)
cat("\nwrote ", results_path, " (", length(merged_res), " total model(s))\n", sep = "")

cat("\n================ G3 SUMMARY ================\n")
for (r in all_res) {
  status <- if (r$pass) "PASS" else if (isTRUE(r$blocked)) "BLOCKED" else "FAIL"
  cat(sprintf("%-28s %s  (parity %d/%d failed, %s draws)%s%s\n", r$name, status,
              r$n_parity_fail, r$n_parity_tests,
              if (is.null(r$draws_final)) "?" else format(r$draws_final),
              if (isTRUE(r$rerun)) " [rerun]" else "",
              if (!is.null(r$error)) paste0("  ERROR: ", r$error) else ""))
}
n_fail <- sum(vapply(all_res, function(r) !r$pass && !isTRUE(r$blocked), logical(1)))
n_blocked <- sum(vapply(all_res, function(r) isTRUE(r$blocked), logical(1)))
cat("============================================\n")
if (n_fail == 0L && n_blocked == 0L) {
  cat("G3 ALL PASS\n")
} else if (n_fail == 0L) {
  cat(sprintf("G3 PASS for %d model(s); %d BLOCKED (NR-1 environment)\n",
              length(all_res) - n_blocked, n_blocked))
} else {
  cat(sprintf("G3 FAILURES: %d (blocked: %d)\n", n_fail, n_blocked))
}
quit(status = if (n_fail == 0L) 0L else 1L)