# ==============================================================================
# run_g3_short.R — feature-loop step 8: POSTERIOR PARITY (short run).
#
# Compares the GPU NUTS sampler (brmscuda_sample -> C_engine_run ->
# brmscuda_nuts.cuh) against the cmdstanr oracle on identical data/spec for
# the Tier A0 corpus: for every compared parameter element,
#
#   |mean_gpu - mean_stan| <= 4 * sqrt(mcse_gpu^2 + mcse_stan^2)
#
# with batch-means MCSE (autocorrelation-aware; conservative for short
# chains). Also reported per parameter: sd difference, R-hat, batch ESS, and
# divergences (check: gpu_div <= stan_div + 1% of draws, per plan G3).
#
# This is the SHORT-RUN gate (default 2 chains x 500+500). The full G3 gate
# (plan section 8: 4 chains x 1000+1000, quantile MCSE, rerun-on-failure)
# comes later as run_g3.R once the sampler is wired into brm_cuda.
#
# Usage:
#   Rscript inst/validation/run_g3_short.R [--models all|<name>,<name>]
#                                          [--chains 2] [--warmup 500]
#                                          [--draws 500] [--seed 20261210]
#                                          [--force]
#
# Exit code = number of failing models (BLOCKED models do not fail the run).
# ==============================================================================

suppressMessages({
  library(brms)
  library(cmdstanr)
})

ca <- commandArgs(trailingOnly = TRUE)
models_arg <- "all"
force <- FALSE
chains_n <- 2L
warmup_n <- 500L
draws_n <- 500L
seed_base <- 20261210L
getopt <- function(flag, default) {
  ti <- match(flag, ca)
  if (!is.na(ti) && length(ca) >= ti + 1L) ca[[ti + 1L]] else default
}
models_arg <- getopt("--models", "all")
chains_n <- as.integer(getopt("--chains", "2"))
warmup_n <- as.integer(getopt("--warmup", "500"))
draws_n <- as.integer(getopt("--draws", "500"))
seed_base <- as.integer(getopt("--seed", "20261210"))
if ("--force" %in% ca) force <- TRUE

# Resolve package root from this script's location (inst/validation/run_g3_short.R)
fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/run_g3_short.R", call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))  # sources every zoo_*.R corpus
source(file.path(val_dir, "g2_mirrors.R"))
source(file.path(val_dir, "g2_harness.R"))

stan_dir <- file.path(pkg_root, "dev", "logs", "g2_stan")
dir.create(stan_dir, showWarnings = FALSE, recursive = TRUE)
results_path <- file.path(pkg_root, "dev", "logs", "g3_short_results.rds")

zoo <- .zoo_load_all(val_dir)
if (!identical(models_arg, "all")) {
  want <- trimws(strsplit(models_arg, ",")[[1L]])
  zoo <- zoo[vapply(zoo, function(m) m$name %in% want, logical(1))]
  if (length(zoo) == 0L) stop("no zoo models match --models ", models_arg,
                              call. = FALSE)
}

if (!brmscuda::cuda_available(compile = TRUE)) {
  cat("CUDA/nvcc unavailable; cannot run GPU sampling.\n")
  quit(status = 2L)
}

# ------------------------------------------------------------------------------
# Statistics helpers (validation-only; deliberately dependency-free — the
# posterior package crashed this R session on draws_array construction, see
# g2_ud_extract_debug.R).
# ------------------------------------------------------------------------------

# Batch-means MCSE of the grand mean. Splits EACH chain into `batches` equal
# batches, pools the chain x batch means, MCSE = sd(pooled)/sqrt(n_batch).
# Autocorrelation-aware (batches longer than the autocorrelation time make
# batch means ~independent) and conservative for short chains.
.g3_batch_mcse <- function(x_chains, batches = 10L) {
  C <- nrow(x_chains)
  S <- ncol(x_chains)
  b <- min(batches, max(2L, S %/% 10L))
  L <- S %/% b
  if (L < 2L) return(NA_real_)
  bms <- vapply(seq_len(C), function(c) {
    colMeans(matrix(x_chains[c, seq_len(b * L)], nrow = L))
  }, numeric(b))
  sd(as.numeric(bms)) / sqrt(C * b)
}

# Gelman-Rubin R-hat for a chains x S matrix.
.g3_rhat <- function(M) {
  C <- nrow(M); S <- ncol(M)
  if (C < 2L) return(NA_real_)
  cm <- rowMeans(M)
  cv <- apply(M, 1L, stats::var)
  W <- mean(cv)
  if (!is.finite(W) || W <= 0) return(NA_real_)
  B <- S * stats::var(cm)
  vp <- ((S - 1) / S) * W + B / S
  sqrt(vp / W)
}

# Batch-ESS (report diagnostic): N * W / var_plus with N = C * S.
.g3_ess <- function(M) {
  C <- nrow(M); S <- ncol(M)
  rh <- .g3_rhat(M)
  if (is.na(rh)) return(NA_real_)
  (C * S) / (rh^2)
}

# Constrain a matrix of unconstrained draws (n x D, IR param order) to the
# constrained scale, element-wise with the IR transforms (vectorised).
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

# ------------------------------------------------------------------------------
# One model end to end. Returns a result list; never throws (errors captured).
# ------------------------------------------------------------------------------
run_one_model <- function(m, chains_n, warmup_n, draws_n, seed_base, force) {
  res <- list(name = m$name, tier = m$tier, notes = m$notes,
              checks = list(), pass = TRUE, blocked = FALSE, error = NULL,
              params = list())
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
    d <- m$data_fn(seed_base, m$N_default)

    # 1. IR (same data the GPU sampler will use)
    ir <- brmscuda_ir(m$formula, data = d, family = m$family, prior = m$prior)
    cat(sprintf("  IR built: family=%s D=%d N=%d\n", ir$family$name, ir$D,
                ir$data$N))
    flush.console()

    # 2. Stan model (plain compile — sampling needs no model methods; reuse
    #    the exe from earlier runs when up to date)
    sc <- brms::stancode(m$formula, data = d, family = m$family, prior = m$prior)
    sd <- brms::standata(m$formula, data = d, family = m$family, prior = m$prior)
    stan_file <- file.path(stan_dir, paste0(m$name, ".stan"))
    writeLines(sc, stan_file)
    t <- t0()
    mod <- cmdstanr::cmdstan_model(stan_file)
    res$timings <- list(stan_compile = elapsed(t))
    cat(sprintf("  Stan model ready (%.0fs)\n", res$timings$stan_compile))
    flush.console()

    # 3. Stan sampling (NR-1 retries)
    t <- t0()
    sres <- .g2_sample_with_retry(mod, sd, seed_base,
                                  file.path(stan_dir,
                                            paste0(m$name, "_g3s_sample")),
                                  n_chains = chains_n,
                                  warmup = warmup_n, draws = draws_n)
    res$timings$stan_sample <- elapsed(t)
    res$sample_tries <- sres$tries
    cat(sprintf("  Stan sampled (%d chain(s) ok after %d attempt(s), %.0fs)\n",
                sres$n_chains, sres$tries, res$timings$stan_sample))
    flush.console()

    # P3.7: dim-aware names (array[M] vector[N] params get nested bracket
    # names z_1[1][1]... matching the flattened CSV columns).
    exp_vnames <- unlist(lapply(ir$params, brmscuda:::.brmscuda_param_vnames),
                         use.names = FALSE)

    # Stan draws per chain (constrained, Stan-style names) + diagnostics
    X_stan_chains <- list()
    stan_div <- 0L
    stan_lp <- numeric(0)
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
    stopifnot(all(vapply(X_stan_chains, nrow, integer(1)) == draws_n))
    X_stan <- do.call(rbind, X_stan_chains)

    # 4. GPU sampling
    t <- t0()
    g <- brmscuda_sample(ir, chains = chains_n, warmup = warmup_n,
                         draws = draws_n, thin = 1L, seed = seed_base,
                         device = 0L, force = force)
    res$timings$gpu_sample <- elapsed(t)
    cat(sprintf("  GPU sampled (%.1fs)\n", res$timings$gpu_sample))
    flush.console()

    chk("gpu_sample",
        all(g$init_fail == 0L) && all(is.finite(g$draws_q)) &&
          all(is.finite(g$lp)),
        sprintf("init_fail=%d, finite draws=%s, n=%d",
                sum(g$init_fail), all(is.finite(g$draws_q)), nrow(g$draws_q)))

    # 5. Constrain GPU draws (chain-major rows) and compare per element
    X_gpu <- .g3_constrain_draws(ir, g$draws_q)
    gpu_div <- sum(g$divergent)

    worst_z <- 0
    worst_name <- ""
    rows <- list()
    for (j in seq_along(exp_vnames)) {
      nm <- exp_vnames[j]
      xs <- X_stan[, j]
      xg <- X_gpu[, j]
      # per-chain matrices for R-hat/ESS (chain-major on both sides)
      Ms <- matrix(xs, nrow = sres$n_chains, byrow = TRUE)
      Mg <- matrix(xg, nrow = chains_n, byrow = TRUE)
      ms <- mean(xs); mg <- mean(xg)
      es <- .g3_batch_mcse(Ms); eg <- .g3_batch_mcse(Mg)
      band <- 4 * sqrt(es^2 + eg^2)
      # item 5: structural CONSTANTS (cholesky factor diagonal = 1, upper
      # triangle = 0) have zero variance on BOTH sides -> band = 0 -> z =
      # NaN. Parity holds trivially when the means agree exactly.
      if (!is.finite(band) || band == 0) {
        z <- if (mg == ms) 0 else Inf
      } else {
        z <- abs(mg - ms) / band
      }
      if (z > worst_z) { worst_z <- z; worst_name <- nm }
      rows[[length(rows) + 1L]] <- data.frame(
        param = nm,
        mean_stan = ms, mean_gpu = mg, d_mean = mg - ms,
        mcse_stan = es, mcse_gpu = eg, band = band, z = z,
        sd_stan = stats::sd(xs), sd_gpu = stats::sd(xg),
        rhat_stan = .g3_rhat(Ms), rhat_gpu = .g3_rhat(Mg),
        ess_stan = .g3_ess(Ms), ess_gpu = .g3_ess(Mg),
        stringsAsFactors = FALSE)
    }
    res$params <- do.call(rbind, rows)
    print(res$params, digits = 4)
    flush.console()

    chk("mean_parity", worst_z <= 1,
        sprintf("worst |dmean|/band = %.2f at %s (band = 4*sqrt(mcse^2+mcse^2))",
                worst_z, worst_name))
    chk("divergences",
        gpu_div <= stan_div + 0.01 * (chains_n * draws_n),
        sprintf("gpu=%d stan=%d (tol stan + 1%% of draws)", gpu_div, stan_div))

    cat(sprintf("  [info] lp mean gpu=%.2f stan=%.2f (both incl. Jacobians)\n",
                mean(g$lp), mean(stan_lp)))
    flush.console()
  }, error = function(e) {
    msg <- paste(conditionMessage(e), collapse = "\n")
    res$error <<- msg
    res$pass <<- FALSE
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
# Main
# ------------------------------------------------------------------------------
cat(sprintf("G3-short run: %d model(s), chains=%d, warmup=%d, draws=%d, seed=%d, force=%s\n",
            length(zoo), chains_n, warmup_n, draws_n, seed_base,
            as.character(force)))
cat(sprintf("zoo: %s\n", paste(vapply(zoo, function(m) m$name, character(1)),
                               collapse = ", ")))
flush.console()

all_res <- list()
for (m in zoo) {
  cat("\n== ", m$name, " ==\n", sep = "")
  all_res[[m$name]] <- run_one_model(m, chains_n, warmup_n, draws_n,
                                     seed_base, force)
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

cat("\n================ G3-SHORT SUMMARY ================\n")
for (r in all_res) {
  status <- if (r$pass) "PASS" else if (isTRUE(r$blocked)) "BLOCKED" else "FAIL"
  n_chk <- length(r$checks)
  n_ok <- sum(vapply(r$checks, function(c) c$ok, logical(1)))
  cat(sprintf("%-28s %s  (%d/%d checks)%s\n", r$name, status, n_ok, n_chk,
              if (!is.null(r$error)) paste0("  ERROR: ", r$error) else ""))
}
n_fail <- sum(vapply(all_res, function(r) !r$pass && !isTRUE(r$blocked),
                     logical(1)))
n_blocked <- sum(vapply(all_res, function(r) isTRUE(r$blocked), logical(1)))
cat("====================================================\n")
if (n_fail == 0L && n_blocked == 0L) {
  cat("G3-SHORT ALL PASS\n")
} else if (n_fail == 0L) {
  cat(sprintf("G3-SHORT PASS for %d model(s); %d BLOCKED (NR-1 environment)\n",
              length(all_res) - n_blocked, n_blocked))
} else {
  cat(sprintf("G3-SHORT FAILURES: %d (blocked: %d)\n", n_fail, n_blocked))
}
quit(status = if (n_fail == 0L) 0L else 1L)