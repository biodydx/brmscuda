# ==============================================================================
# run_g4.R — Gate G4: Simulation-Based Calibration (SBC) via brm_cuda_batch()
# (plan section 8).
#
# For each zoo model flagged `sbc = TRUE`:
#   1. Build a proper, fixed (non-data-dependent) SBC prior matching the
#      model's parameter structure, bounds, and transforms (using m$prior
#      where already proper & fixed, substituting proper fixed priors for
#      flat b / data-dependent default Intercept / degenerate gamma(0.01,0.01)).
#   2. Draw B >= 500 prior-predictive datasets (theta_b ~ p(theta),
#      Y_b ~ p(Y | X, theta_b)) at fixed design X.
#   3. Fit all B datasets in lockstep on GPU via brmscuda_sample_batch(),
#      thinned to L = 100 near-independent draws per dataset (4 chains x 25
#      draws, thin = 10, warmup = 500).
#   4. Compute SBC ranks for all scalar parameters (plus up to 5 RE elements)
#      and test uniformity with exact Sailynoja, Burkner & Vehtari (2022)
#      simultaneous ECDF-difference confidence bands at the 99% simultaneous
#      level (Algorithm 1 exact multinomial DP + binary search for gamma).
#   5. Divergence gate: fraction of datasets with > 1% divergent transitions
#      must be < 2% (plan section 8).
#   6. Rerun once with a fresh seed on any failure (multiplicity across many
#      models/params); failing twice is a hard fail.
#
# Usage:
#   Rscript inst/validation/run_g4.R [--models all|<name>,<name>]
#                                    [--tier A|B|all]
#                                    [--B 500] [--chains 4]
#                                    [--warmup 500] [--draws 25] [--thin 10]
#                                    [--seed 20261218]
#
# Exit code = number of failing models.
# ==============================================================================

suppressMessages(library(brms))

ca <- commandArgs(trailingOnly = TRUE)
getopt <- function(flag, default) {
  ti <- match(flag, ca)
  if (!is.na(ti) && length(ca) >= ti + 1L) ca[[ti + 1L]] else default
}
models_arg <- getopt("--models", "all")
tier_arg   <- getopt("--tier", "all")
B_n        <- as.integer(getopt("--B", "500"))
chains_n   <- as.integer(getopt("--chains", "4"))
warmup_n   <- as.integer(getopt("--warmup", "500"))
draws_n    <- as.integer(getopt("--draws", "25"))
thin_n     <- as.integer(getopt("--thin", "10"))
seed_base  <- as.integer(getopt("--seed", "20261218"))

fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/run_g4.R", call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))

# --shard k/K runs every K-th model and writes its own file; merge_shards.R
# combines them.
shard <- .gate_shard(ca)
results_path <- file.path(pkg_root, "dev", "logs", paste0("g4_results", shard$suffix, ".rds"))

zoo <- .zoo_load_all(val_dir)
zoo <- zoo[vapply(zoo, function(m) isTRUE(m$sbc), logical(1))]
if (!identical(tier_arg, "all")) {
  zoo <- zoo[vapply(zoo, function(m) identical(m$tier, tier_arg), logical(1))]
}
if (!identical(models_arg, "all")) {
  want <- trimws(strsplit(models_arg, ",")[[1L]])
  zoo <- zoo[vapply(zoo, function(m) m$name %in% want, logical(1))]
}
zoo <- shard$pick(zoo)
if (length(zoo) == 0L) stop("no SBC zoo models match selection", call. = FALSE)

if (!brmscuda::cuda_available(compile = TRUE)) {
  cat("CUDA/nvcc unavailable; cannot run G4 SBC.\n")
  quit(status = 2L)
}

# ------------------------------------------------------------------------------
# Exact Sailynoja, Burkner & Vehtari (2022) simultaneous ECDF-difference bands
# (Algorithm 1 exact multinomial DP + bisection for gamma at simultaneous level
# `prob = 0.99`, evaluated on K = 20 equispaced PIT grid points).
# ------------------------------------------------------------------------------
.ecdf_coverage <- function(gamma, N, K) {
  z <- seq_len(K - 1L) / K
  lo <- stats::qbinom(gamma / 2, N, z)
  hi <- stats::qbinom(1 - gamma / 2, N, z)
  # Ensure strict containment at boundaries
  p_cur <- c(1.0)
  m_min <- 0L
  for (j in seq_len(K - 1L)) {
    p_step <- 1 / (K - j + 1)
    n_lo <- lo[j]; n_hi <- hi[j]
    if (n_lo > n_hi) return(0)
    p_next <- numeric(n_hi - n_lo + 1L)
    m_vals <- seq.int(m_min, m_min + length(p_cur) - 1L)
    for (idx in seq_along(m_vals)) {
      pm <- p_cur[idx]
      if (pm < 1e-16) next
      m <- m_vals[idx]
      if (m > n_hi) break
      ns_lo <- max(n_lo, m)
      ns_hi <- n_hi
      ns <- seq.int(ns_lo, ns_hi)
      p_next[ns - n_lo + 1L] <- p_next[ns - n_lo + 1L] +
        pm * stats::dbinom(ns - m, N - m, p_step)
    }
    p_cur <- p_next
    m_min <- n_lo
  }
  sum(p_cur)
}

.ecdf_cache <- new.env(parent = emptyenv())
.ecdf_sim_bands <- function(N, K = 20L, prob = 0.99) {
  key <- sprintf("%d_%d_%.6f", N, K, prob)
  if (exists(key, envir = .ecdf_cache, inherits = FALSE)) {
    return(get(key, envir = .ecdf_cache, inherits = FALSE))
  }
  g_lo <- 1e-12
  g_hi <- 1 - prob
  for (it in seq_len(40L)) {
    g_mid <- 0.5 * (g_lo + g_hi)
    cov <- .ecdf_coverage(g_mid, N, K)
    if (cov >= prob) g_lo <- g_mid else g_hi <- g_mid
  }
  gamma_adj <- g_lo
  z <- seq_len(K - 1L) / K
  lo <- stats::qbinom(gamma_adj / 2, N, z)
  hi <- stats::qbinom(1 - gamma_adj / 2, N, z)
  res <- list(z = z, lo = lo, hi = hi, gamma = gamma_adj,
              coverage = .ecdf_coverage(gamma_adj, N, K))
  assign(key, res, envir = .ecdf_cache)
  res
}

# Check one rank vector (values in 0..L) against 99% simultaneous ECDF bands.
.sbc_check_ranks <- function(ranks, L, prob = 0.99, K = 20L) {
  N <- length(ranks)
  bands <- .ecdf_sim_bands(N, K = K, prob = prob)
  # Normalized ranks u in (0, 1): uniform on {1/(L+1), ..., (L+1)/(L+1)} or
  # randomized tie-free PIT (ranks + U(0,1)) / (L+1) -> exact U(0, 1) under H0.
  u <- (ranks + stats::runif(N)) / (L + 1)
  counts <- vapply(bands$z, function(zk) sum(u <= zk), integer(1))
  ok <- all(counts >= bands$lo & counts <= bands$hi)
  # Max standardized excursion outside band (> 1 means outside)
  half_w <- pmax(1, 0.5 * (bands$hi - bands$lo))
  mid <- 0.5 * (bands$hi + bands$lo)
  max_exc <- max(abs(counts - mid) / half_w)
  list(ok = ok, max_exc = max_exc, counts = counts, lo = bands$lo, hi = bands$hi)
}

# ------------------------------------------------------------------------------
# Exact truncated prior sampler matching R/prior_parse.R + R/mirrors.R.
# ------------------------------------------------------------------------------
.rprior_trunc1 <- function(type, args, lb, ub, n = 1L) {
  # Evaluate CDF at bounds using the exact same distributions as prior_parse.R
  cdf_fn <- function(x) {
    if (is.infinite(x)) return(if (x < 0) 0 else 1)
    switch(as.character(type),
      "1" = stats::pnorm(x, args[1], args[2]),
      "2" = stats::pt((x - args[2]) / args[3], df = args[1]),
      "3" = stats::pcauchy(x, args[1], args[2]),
      "4" = if (x < args[1]) 0.5 * exp((x - args[1]) / args[2])
            else 1 - 0.5 * exp(-(x - args[1]) / args[2]),
      "5" = if (x <= 0) 0 else stats::pexp(x, args[1]),
      "6" = if (x <= 0) 0 else stats::pgamma(x, shape = args[1], rate = args[2]),
      "7" = stats::punif(x, args[1], args[2]),
      "8" = if (x <= 0) 0 else stats::pgamma(1 / x, shape = args[1], rate = args[2], lower.tail = FALSE),
      "9" = if (x <= 0) 0 else stats::plnorm(x, args[1], args[2]),
      "10" = if (x <= 0) 0 else if (x >= 1) 1 else stats::pbeta(x, args[1], args[2]),
      "11" = stats::plogis(x, location = args[1], scale = args[2]),
      stop("rprior_trunc1: unsupported prior type ", type, call. = FALSE)
    )
  }
  q_fn <- function(u) {
    switch(as.character(type),
      "1" = stats::qnorm(u, args[1], args[2]),
      "2" = args[2] + args[3] * stats::qt(u, df = args[1]),
      "3" = stats::qcauchy(u, args[1], args[2]),
      "4" = ifelse(u < 0.5, args[1] + args[2] * log(2 * u),
                   args[1] - args[2] * log(2 * (1 - u))),
      "5" = stats::qexp(u, args[1]),
      "6" = stats::qgamma(u, shape = args[1], rate = args[2]),
      "7" = stats::qunif(u, args[1], args[2]),
      "8" = 1 / stats::qgamma(1 - u, shape = args[1], rate = args[2]),
      "9" = stats::qlnorm(u, args[1], args[2]),
      "10" = stats::qbeta(u, args[1], args[2]),
      "11" = stats::qlogis(u, location = args[1], scale = args[2]),
      stop("rprior_trunc1: unsupported prior type ", type, call. = FALSE)
    )
  }
  p_lo <- cdf_fn(lb)
  p_hi <- cdf_fn(ub)
  u <- stats::runif(n, p_lo, p_hi)
  # Clamp away from exact 0/1 to avoid Inf draws in extreme tails
  u <- pmin(pmax(u, 1e-12), 1 - 1e-12)
  q_fn(u)
}

.rdirichlet1 <- function(alpha) {
  g <- stats::rgamma(length(alpha), shape = alpha, rate = 1)
  g / sum(g)
}

# Build a proper, non-data-dependent SBC prior for a zoo model m.
# Preserves m's user bounds/priors where already proper & well-behaved, and
# replaces flat b / data-dependent default Intercept / degenerate gamma(0.01,0.01)
# / heavy-tailed cauchy/student_t(df=3) that generate non-finite Y in prior-pred.
.build_sbc_prior <- function(m, d0) {
  ir0 <- brmscuda_ir(m$formula, data = d0, family = m$family, prior = m$prior)
  fam <- ir0$family$name
  lnk <- ir0$family$link
  prs <- list()

  # 1. Fixed effects b (or shrinkage prior / smooth bs / mo bsp / ordinal bcs)
  if (!is.null(ir0$shrinkage)) {
    # Preserve the user's horseshoe() / R2D2() prior row on class b verbatim
    b_rows <- m$prior[m$prior$class == "b" & !nzchar(m$prior$dpar), , drop = FALSE]
    prs[[length(prs) + 1L]] <- b_rows
  } else if (is.null(ir0$categorical) &&
             (ir0$Kc > 0L ||
              (!is.null(ir0$smooth) && ir0$smooth$Ks > 0L) ||
              !is.null(ir0$mo) ||
              (!is.null(ir0$ordinal) && ir0$ordinal$Kcs > 0L))) {
    pb <- if (ir0$Kc > 0L) Filter(function(p) identical(p$name, "b"), ir0$params)[[1L]] else list(lb = -Inf, ub = Inf)
    if (fam %in% c("gamma", "poisson") && lnk %in% c("inverse", "identity", "sqrt")) {
      prs[[length(prs) + 1L]] <- brms::prior_string("normal(0, 0.4)", class = "b", lb = -1, ub = 1)
    } else if (is.finite(pb$lb) && is.finite(pb$ub)) {
      d1 <- ir0$priors$b$descs[[1L]]
      if (identical(d1$type, 10L)) {
        prs[[length(prs) + 1L]] <- brms::prior_string(
          sprintf("beta(%g, %g)", d1$args[1], d1$args[2]),
          class = "b", lb = pb$lb, ub = pb$ub)
      } else {
        mid <- 0.5 * (pb$lb + pb$ub)
        sd_b <- min(0.5, 0.25 * (pb$ub - pb$lb))
        prs[[length(prs) + 1L]] <- brms::prior_string(
          sprintf("normal(%g, %g)", mid, sd_b),
          class = "b", lb = pb$lb, ub = pb$ub)
      }
    } else if (is.finite(pb$lb)) {
      prs[[length(prs) + 1L]] <- brms::prior_string("normal(0.5, 0.4)", class = "b", lb = pb$lb)
    } else if (is.finite(pb$ub)) {
      prs[[length(prs) + 1L]] <- brms::prior_string("normal(-0.5, 0.4)", class = "b", ub = pb$ub)
    } else {
      sd_b <- if (fam %in% c("poisson", "exponential", "weibull", "negbinomial",
                             "negbinomial2", "geometric", "gamma", "lognormal",
                             "hurdle_poisson", "hurdle_negbinomial", "hurdle_gamma",
                             "hurdle_lognormal", "zero_inflated_poisson",
                             "zero_inflated_negbinomial")) 0.35 else 0.7
      prs[[length(prs) + 1L]] <- brms::prior_string(sprintf("normal(0, %g)", sd_b), class = "b")
    }
  }

  # 2. Intercept (if has_intercept and not constant)
  if (!is.null(ir0$ordinal)) {
    prs[[length(prs) + 1L]] <- brms::prior_string("normal(0, 1)", class = "Intercept")
  } else if (isTRUE(ir0$has_intercept)) {
    if (!is.null(ir0$constants) && !is.null(ir0$constants[["Intercept"]])) {
      prs[[length(prs) + 1L]] <- brms::prior_string(
        sprintf("constant(%g)", ir0$constants[["Intercept"]]), class = "Intercept")
    } else {
      pi_ <- Filter(function(p) identical(p$name, "Intercept"), ir0$params)[[1L]]
      if (fam %in% c("gamma", "poisson") && lnk %in% c("inverse", "identity", "sqrt")) {
        prs[[length(prs) + 1L]] <- brms::prior_string("normal(2.2, 0.4)", class = "Intercept", lb = 1.2)
      } else if (is.finite(pi_$lb) && is.finite(pi_$ub)) {
        prs[[length(prs) + 1L]] <- brms::prior_string(
          sprintf("normal(%g, 0.5)", 0.5 * (pi_$lb + pi_$ub)),
          class = "Intercept", lb = pi_$lb, ub = pi_$ub)
      } else if (is.finite(pi_$lb)) {
        prs[[length(prs) + 1L]] <- brms::prior_string(
          sprintf("normal(%g, 0.5)", pi_$lb + 0.5),
          class = "Intercept", lb = pi_$lb)
      } else {
        mu_i <- if (fam %in% c("poisson", "negbinomial", "negbinomial2", "geometric",
                               "hurdle_poisson", "zero_inflated_poisson")) 0.5 else 0.0
        sd_i <- if (fam %in% c("poisson", "exponential", "weibull", "negbinomial",
                               "negbinomial2", "geometric", "gamma", "lognormal",
                               "hurdle_poisson", "zero_inflated_poisson")) 0.4 else 0.8
        prs[[length(prs) + 1L]] <- brms::prior_string(
          sprintf("normal(%g, %g)", mu_i, sd_i), class = "Intercept")
      }
    }
  }

  # 3. Global param 1 / 2 / 3 (when NOT predicted as dpar)
  add_scalar_global <- function(gpar, dpar) {
    if (is.null(gpar) || !is.null(dpar)) return(invisible(NULL))
    gn <- gpar$name
    if (!is.null(ir0$constants) && !is.null(ir0$constants[[gn]])) {
      prs[[length(prs) + 1L]] <<- brms::prior_string(
        sprintf("constant(%g)", ir0$constants[[gn]]), class = gn)
    } else if (gn == "sigma") {
      if (fam == "lognormal") {
        prs[[length(prs) + 1L]] <<- brms::prior_string("gamma(4, 6)", class = "sigma")
      } else if (fam == "negbinomial2") {
        prs[[length(prs) + 1L]] <<- brms::prior_string("gamma(3, 6)", class = "sigma")
      } else if (!is.null(ir0$gp)) {
        prs[[length(prs) + 1L]] <<- brms::prior_string("gamma(5, 5)", class = "sigma")
      } else {
        prs[[length(prs) + 1L]] <<- brms::prior_string("normal(0, 1)", class = "sigma", lb = 0)
      }
    } else if (gn == "shape") {
      if (fam == "weibull") {
        prs[[length(prs) + 1L]] <<- brms::prior_string("gamma(6, 3)", class = "shape")
      } else {
        prs[[length(prs) + 1L]] <<- brms::prior_string("gamma(5, 1.5)", class = "shape")
      }
    } else if (gn == "phi") {
      prs[[length(prs) + 1L]] <<- brms::prior_string("gamma(8, 1)", class = "phi")
    } else if (gn == "nu") {
      prs[[length(prs) + 1L]] <<- brms::prior_string("gamma(4, 0.5)", class = "nu", lb = 1)
    } else if (gn == "alpha") {
      prs[[length(prs) + 1L]] <<- brms::prior_string("normal(0, 2)", class = "alpha")
    } else if (gn %in% c("hu", "zi", "zoi", "coi")) {
      prs[[length(prs) + 1L]] <<- brms::prior_string("beta(3, 3)", class = gn)
    }
  }
  add_scalar_global(ir0$global, ir0$dpar1)
  add_scalar_global(ir0$global2, ir0$dpar2)
  add_scalar_global(ir0$global3, ir0$dpar3)

  # 3b. Predicted distributional parameters (dpar1 / dpar2 / dpar3)
  for (dp in Filter(Negate(is.null), list(ir0$dpar1, ir0$dpar2, ir0$dpar3))) {
    if (dp$Kc > 0L) {
      prs[[length(prs) + 1L]] <- brms::prior_string("normal(0, 0.25)", class = "b", dpar = dp$name)
    }
    if (isTRUE(dp$has_intercept)) {
      ipr <- switch(dp$name,
        sigma = "normal(-0.3, 0.25)",
        phi   = "normal(2.0, 0.25)",
        shape = "normal(1.4, 0.25)",
        nu    = "normal(1.6, 0.25)",
        alpha = "normal(0, 0.8)",
        "normal(0, 0.7)"
      )
      prs[[length(prs) + 1L]] <- brms::prior_string(ipr, class = "Intercept", dpar = dp$name)
    }
  }

  # 3c. Smooths
  if (!is.null(ir0$smooth)) {
    prs[[length(prs) + 1L]] <- brms::prior_string("normal(0, 0.6)", class = "sds", lb = 0)
  }

  # 3d. GP / HSGP (brms assigns data-dependent default inv_gamma priors at coef
  #     level for lscale, so we must override each lscale coef explicitly)
  if (!is.null(ir0$gp)) {
    prs[[length(prs) + 1L]] <- brms::prior_string("gamma(4, 5)", class = "sdgp", lb = 0)
    dp_gp <- brms::default_prior(m$formula, data = d0, family = m$family)
    ls_coefs <- unique(dp_gp$coef[dp_gp$class == "lscale" & nzchar(dp_gp$coef)])
    if (length(ls_coefs)) {
      for (cn in ls_coefs) {
        prs[[length(prs) + 1L]] <- brms::prior_string(
          "lognormal(-0.5, 0.3)", class = "lscale", coef = cn)
      }
    } else {
      prs[[length(prs) + 1L]] <- brms::prior_string("lognormal(-0.5, 0.3)", class = "lscale", lb = 0)
    }
  }

  # 3e. Monotonic simo dirichlet priors
  if (!is.null(ir0$mo) && !is.null(m$prior)) {
    s_rows <- m$prior[m$prior$class == "simo", , drop = FALSE]
    if (nrow(s_rows)) prs[[length(prs) + 1L]] <- s_rows
  }

  # 3f. Categorical per-category dpars
  if (!is.null(ir0$categorical)) {
    for (dp in ir0$categorical$dpars) {
      if (dp$Kc > 0L) {
        prs[[length(prs) + 1L]] <- brms::prior_string("normal(0, 0.6)", class = "b", dpar = dp$name)
      }
      if (isTRUE(dp$has_intercept)) {
        prs[[length(prs) + 1L]] <- brms::prior_string("normal(0, 0.7)", class = "Intercept", dpar = dp$name)
      }
    }
  }

  # 5. RE sd & LKJ priors
  if (!is.null(ir0$re)) {
    prs[[length(prs) + 1L]] <- brms::prior_string("normal(0, 0.6)", class = "sd", lb = 0)
    if (any(isTRUE(ir0$re$corr_t))) {
      eta_lkj <- ir0$re$corr_eta[which(ir0$re$corr_t)[1L]]
      prs[[length(prs) + 1L]] <- brms::prior_string(
        sprintf("lkj_corr_cholesky(%g)", eta_lkj), class = "L")
    }
  }

  do.call(c, prs)
}

# Simulate one prior draw + synthetic response Y from an IR (exact generative match).
.simulate_from_ir <- function(ir) {
  N <- ir$data$N
  theta <- list()

  # Helper for drawing a scalar or distributional global parameter
  draw_dpar_vec <- function(dp, gpar) {
    if (!is.null(dp)) {
      b_nm <- paste0("b_", dp$name)
      i_nm <- paste0("Intercept_", dp$name)
      eta_d <- rep(0.0, N)
      if (dp$Kc > 0L) {
        bv <- numeric(dp$Kc)
        for (j in seq_len(dp$Kc)) {
          dd <- dp$priors$b$descs[[j]]
          bv[j] <- .rprior_trunc1(dd$type, dd$args, dp$b_lb, dp$b_ub, 1L)
        }
        theta[[b_nm]] <<- bv
        eta_d <- eta_d + as.numeric(dp$Xc %*% bv)
      }
      if (isTRUE(dp$has_intercept)) {
        if (!is.null(dp$const_int)) {
          iv <- as.numeric(dp$const_int)
        } else {
          di <- dp$priors$Intercept
          iv <- .rprior_trunc1(di$type, di$args, dp$i_lb, dp$i_ub, 1L)
          theta[[i_nm]] <<- iv
        }
        eta_d <- eta_d + iv
      }
      if (dp$link == "log") return(exp(eta_d))
      if (dp$link == "logit") return(stats::plogis(eta_d))
      if (dp$link == "logm1") return(exp(eta_d) + 1.0)
      return(eta_d)
    }
    if (!is.null(gpar)) {
      gn <- gpar$name
      g_ub <- if (!is.null(gpar$ub)) gpar$ub else Inf
      if (!is.null(ir$constants) && !is.null(ir$constants[[gn]])) {
        return(as.numeric(ir$constants[[gn]]))
      }
      dg <- ir$priors[[gn]]
      v <- .rprior_trunc1(dg$type, dg$args, gpar$lb, g_ub, 1L)
      theta[[gn]] <<- v
      return(v)
    }
    NULL
  }

  # 1. Global 1 / 2 / 3 (draw BEFORE shrinkage so sigma is ready for autoscale!)
  x_g  <- draw_dpar_vec(ir$dpar1, ir$global)
  x_g2 <- draw_dpar_vec(ir$dpar2, ir$global2)
  x_g3 <- draw_dpar_vec(ir$dpar3, ir$global3)

  # 2. Fixed effects b (or shrinkage zb -> b)
  b_eff <- NULL
  if (!is.null(ir$shrinkage)) {
    sh <- ir$shrinkage
    Ks <- as.integer(sh$Kscales)
    zb_v <- stats::rnorm(Ks)
    theta$zb <- zb_v
    if (identical(sh$type, "horseshoe")) {
      sc_g <- sh$hs_scale_global * if (isTRUE(sh$autoscale)) x_g else 1.0
      tau <- .rprior_trunc1(2L, c(sh$hs_df_global, 0, sc_g), 0, Inf, 1L)
      slab <- .rprior_trunc1(8L, c(0.5 * sh$hs_df_slab, 0.5 * sh$hs_df_slab), 0, Inf, 1L)
      loc <- .rprior_trunc1(2L, c(sh$hs_df, 0, 1), 0, Inf, Ks)
      theta$hs_global <- tau
      theta$hs_slab <- slab
      theta$hs_local <- loc
      c2 <- (sh$hs_scale_slab^2) * slab
      lam2 <- loc^2
      b_eff <- zb_v * (tau * sqrt(c2 * lam2 / (c2 + tau^2 * lam2)))
    } else {
      a1 <- sh$R2D2_mean_R2 * sh$R2D2_prec_R2
      a2 <- (1.0 - sh$R2D2_mean_R2) * sh$R2D2_prec_R2
      r2 <- .rprior_trunc1(10L, c(a1, a2), 0, 1, 1L)
      phi <- .rdirichlet1(sh$R2D2_cons_D2)
      theta$R2D2_R2 <- r2
      theta$R2D2_phi <- phi
      base <- if (isTRUE(sh$autoscale)) x_g^2 else 1.0
      tau2 <- base * r2 / (1.0 - r2)
      b_eff <- zb_v * sqrt(phi * tau2)
    }
  } else if (ir$Kc > 0L) {
    pb <- Filter(function(p) identical(p$name, "b"), ir$params)[[1L]]
    b_v <- numeric(ir$Kc)
    for (j in seq_len(ir$Kc)) {
      d <- ir$priors$b$descs[[j]]
      b_v[j] <- .rprior_trunc1(d$type, d$args, pb$lb, pb$ub, 1L)
    }
    theta$b <- b_v
    b_eff <- b_v
  }

  # 3. Intercept (scalar or ordinal thresholds)
  x_int <- 0.0
  ord_thres <- NULL
  if (!is.null(ir$ordinal)) {
    ord <- ir$ordinal
    tv <- numeric(ord$nthres)
    for (k in seq_len(ord$nthres)) {
      dk <- ord$int_priors[[k]]
      tv[k] <- .rprior_trunc1(dk$type, dk$args, -Inf, Inf, 1L)
    }
    if (isTRUE(ord$is_ordered)) tv <- sort(tv)
    theta$Intercept <- tv
    ord_thres <- matrix(tv, nrow = N, ncol = ord$nthres, byrow = TRUE)
    if (ord$Kcs > 0L) {
      bcs_v <- numeric(ord$Kcs * ord$nthres)
      for (k in seq_len(ord$nthres)) {
        for (j in seq_len(ord$Kcs)) {
          dj <- ord$bcs_priors[[j]]
          bcs_v[(k - 1L) * ord$Kcs + j] <- .rprior_trunc1(dj$type, dj$args, -Inf, Inf, 1L)
        }
        bcs_k <- bcs_v[((k - 1L) * ord$Kcs + 1L):(k * ord$Kcs)]
        ord_thres[, k] <- ord_thres[, k] - as.numeric(ord$Xcs %*% bcs_k)
      }
      theta$bcs <- bcs_v
    }
  } else if (isTRUE(ir$has_intercept)) {
    if (!is.null(ir$constants) && !is.null(ir$constants[["Intercept"]])) {
      x_int <- as.numeric(ir$constants[["Intercept"]])
    } else {
      pi_ <- Filter(function(p) identical(p$name, "Intercept"), ir$params)[[1L]]
      di <- ir$priors$Intercept
      x_int <- .rprior_trunc1(di$type, di$args, pi_$lb, pi_$ub, 1L)
      theta$Intercept <- x_int
    }
  }

  # Linear predictor eta = x_int + Xc %*% b_eff + smooth + gp + mo + RE + offsets
  eta <- rep(x_int, N)
  if (!is.null(b_eff)) eta <- eta + as.numeric(ir$data$Xc %*% b_eff)
  if (isTRUE(ir$likelihood$has_offsets)) eta <- eta + ir$data$offsets

  # 4a. Smooths
  if (!is.null(ir$smooth)) {
    sm <- ir$smooth
    if (sm$Ks > 0L) {
      bs_v <- numeric(sm$Ks)
      for (j in seq_len(sm$Ks)) {
        dj <- sm$priors$bs[[j]]
        bs_v[j] <- .rprior_trunc1(dj$type, dj$args, -Inf, Inf, 1L)
      }
      theta$bs <- bs_v
      eta <- eta + as.numeric(sm$Xs %*% bs_v)
    }
    for (i in seq_len(sm$S)) {
      ti <- sm$terms[[i]]
      if (ti$nb > 0L) {
        ds <- ti$sds_prior
        sds_i <- .rprior_trunc1(ds$type, ds$args, 0, Inf, ti$nb)
        theta[[sprintf("sds_%d", i)]] <- sds_i
        for (j in seq_len(ti$nb)) {
          zs_ij <- stats::rnorm(ti$knots[j])
          theta[[sprintf("zs_%d_%d", i, j)]] <- zs_ij
          eta <- eta + as.numeric(ti$Zs[[j]] %*% (sds_i[j] * zs_ij))
        }
      }
    }
  }

  # 4b. GP / HSGP
  if (!is.null(ir$gp)) {
    spd_base <- function(cov, D) {
      if (cov == "exp_quad") (2 * pi)^(D / 2)
      else if (cov == "matern32") (2^D * pi^(D / 2) * gamma((D + 3) / 2) * 3^1.5) / (0.5 * sqrt(pi))
      else if (cov == "matern52") (2^D * pi^(D / 2) * gamma((D + 5) / 2) * 5^2.5) / (0.75 * sqrt(pi))
      else (2^D * pi^(D / 2) * gamma((D + 1) / 2)) / sqrt(pi)
    }
    for (i in seq_len(ir$gp$G)) {
      gi <- ir$gp$terms[[i]]
      sd_i <- vapply(gi$sdgp_priors, function(d) .rprior_trunc1(d$type, d$args, 0, Inf, 1L), numeric(1))
      ls_i <- vapply(gi$lscale_priors, function(d) .rprior_trunc1(d$type, d$args, 0, Inf, 1L), numeric(1))
      theta[[sprintf("sdgp_%d", i)]] <- sd_i
      theta[[sprintf("lscale_%d", i)]] <- ls_i
      Dgp <- gi$Dgp; Dls <- gi$Dls
      for (k in seq_len(gi$Kgp)) {
        sb <- gi$subs[[k]]
        zk <- stats::rnorm(sb$z_size)
        zk_nm <- if (gi$Kgp == 1L) sprintf("zgp_%d", i) else sprintf("zgp_%d_%d", i, k)
        theta[[zk_nm]] <- zk
        lsv <- ls_i[(k - 1L) * Dls + seq_len(Dls)]
        sdv <- sd_i[k]
        if (gi$is_hsgp) {
          sl <- sb$slambda
          bc <- spd_base(gi$cov, Dgp)
          ls_prod <- if (Dls == 1L) lsv[1L]^Dgp else prod(lsv)
          c_all <- sdv^2 * bc * ls_prod
          qf <- if (Dls == 1L) (lsv[1L]^2) * rowSums(sl^2) else as.numeric((sl^2) %*% (lsv^2))
          spd <- if (gi$cov == "exp_quad") c_all * exp(-0.5 * qf)
                 else if (gi$cov == "matern32") c_all * (3 + qf)^(-(Dgp + 3) / 2)
                 else if (gi$cov == "matern52") c_all * (5 + qf)^(-(Dgp + 5) / 2)
                 else c_all * (1 + qf)^(-(Dgp + 1) / 2)
          eta <- eta + as.numeric(sb$Phi_full %*% (sqrt(spd) * zk))
        } else {
          Xgp <- sb$Xgp; M <- nrow(Xgp)
          Kmat <- matrix(0.0, M, M)
          for (a in seq_len(M)) {
            for (b_i in seq_len(a)) {
              if (a == b_i) {
                Kmat[a, b_i] <- sdv^2 + 1e-12
              } else {
                diff <- Xgp[a, ] - Xgp[b_i, ]
                v <- if (Dls == 1L) sdv^2 * exp(-sum(diff^2) / (2 * lsv[1L]^2))
                     else sdv^2 * exp(-sum((diff / lsv)^2) / 2)
                Kmat[a, b_i] <- v; Kmat[b_i, a] <- v
              }
            }
          }
          f_vec <- as.numeric(t(chol(Kmat)) %*% zk)
          act <- which(sb$j_obs > 0L)
          if (isTRUE(sb$has_cgp)) {
            eta[act] <- eta[act] + sb$c_obs[act] * f_vec[sb$j_obs[act]]
          } else {
            eta[act] <- eta[act] + f_vec[sb$j_obs[act]]
          }
        }
      }
    }
  }

  # 4c. Monotonic mo()
  if (!is.null(ir$mo)) {
    mo <- ir$mo
    mo_cums <- vector("list", mo$Imo)
    for (mi in seq_len(mo$Imo)) {
      sm_v <- .rdirichlet1(mo$con_simo[[mi]])
      theta[[sprintf("simo_%d", mi)]] <- sm_v
      mo_cums[[mi]] <- c(0.0, cumsum(sm_v) * mo$Jmo[mi])
    }
    bsp_v <- vapply(mo$bsp_priors, function(d) .rprior_trunc1(d$type, d$args, -Inf, Inf, 1L), numeric(1))
    theta$bsp <- bsp_v
    for (k in seq_len(mo$Ksp)) {
      tm <- mo$terms[[k]]
      tv <- rep(1.0, N)
      if (tm$ic > 0L) tv <- tv * mo$Csp[, tm$ic]
      for (mi in tm$imo) tv <- tv * mo_cums[[mi]][mo$Xmo[, mi] + 1L]
      eta <- eta + bsp_v[k] * tv
    }
  }

  # 5. RE terms
  if (!is.null(ir$re)) {
    for (t in seq_len(ir$re$T)) {
      M_t <- as.integer(ir$re[[sprintf("M_%d", t)]])
      N_t <- as.integer(ir$re[[sprintf("N_%d", t)]])
      J_t <- ir$re[[sprintf("J_%d", t)]]
      Z_t <- ir$re[[sprintf("Z_%d", t)]]
      Nby_t <- as.integer(ir$re$Nby_t[t])
      dsd <- ir$priors$sd[[t]]
      sd_v <- .rprior_trunc1(dsd$type, dsd$args, 0, Inf, M_t * Nby_t)
      z_v <- stats::rnorm(M_t * N_t)
      theta[[sprintf("sd_%d", t)]] <- sd_v
      theta[[sprintf("z_%d", t)]] <- z_v
      if (isTRUE(ir$re$corr_t[t])) {
        eta_lkj <- ir$re$corr_eta[t]
        rho <- 2 * stats::rbeta(1L, eta_lkj, eta_lkj) - 1
        sL <- sqrt(max(1 - rho^2, 0))
        theta[[sprintf("L_%d", t)]] <- rho # L[2,1]
        z0 <- z_v[(J_t - 1L) * M_t + 1L]
        z1 <- z_v[(J_t - 1L) * M_t + 2L]
        eta <- eta + Z_t[seq_len(N)] * sd_v[1L] * z0 +
          Z_t[N + seq_len(N)] * sd_v[2L] * (rho * z0 + sL * z1)
      } else if (isTRUE(ir$re$by_t[t])) {
        Jby <- ir$re$Jby_t[[t]]
        for (m in seq_len(M_t)) {
          sd_obs <- sd_v[(Jby[J_t] - 1L) * M_t + m]
          z_obs <- z_v[(m - 1L) * N_t + J_t]
          eta <- eta + sd_obs * z_obs * Z_t[(m - 1L) * N + seq_len(N)]
        }
      } else {
        for (m in seq_len(M_t)) {
          z_obs <- z_v[(m - 1L) * N_t + J_t]
          eta <- eta + sd_v[m] * z_obs * Z_t[(m - 1L) * N + seq_len(N)]
        }
      }
    }
  }

  # 6. Simulate response Y
  fam <- ir$family$name
  lnk <- ir$family$link
  inv_link <- function(e) {
    if (lnk == "identity") return(e)
    if (lnk == "logit") return(stats::plogis(e))
    if (lnk == "log") return(exp(e))
    if (lnk == "probit") return(stats::pnorm(e))
    if (lnk == "cloglog") return(1 - exp(-exp(e)))
    if (lnk == "inverse") return(1 / e)
    if (lnk == "sqrt") return(e^2)
    stop("unsupported link ", lnk)
  }
  mu <- if (!is.null(ir$ordinal) || !is.null(ir$categorical)) NULL else inv_link(eta)
  Y <- if (!is.null(ir$categorical)) {
    cat_ir <- ir$categorical
    ncat <- cat_ir$ncat
    eta_mat <- matrix(0.0, nrow = N, ncol = ncat)
    for (dp in cat_ir$dpars) {
      ec <- rep(0.0, N)
      if (dp$Kc > 0L) {
        bv <- numeric(dp$Kc)
        for (j in seq_len(dp$Kc)) {
          dd <- dp$priors$b$descs[[j]]
          bv[j] <- .rprior_trunc1(dd$type, dd$args, dp$b_lb, dp$b_ub, 1L)
        }
        theta[[paste0("b_", dp$name)]] <- bv
        ec <- ec + as.numeric(dp$Xc %*% bv)
      }
      if (isTRUE(dp$has_intercept)) {
        di <- dp$priors$Intercept
        iv <- .rprior_trunc1(di$type, di$args, dp$i_lb, dp$i_ub, 1L)
        theta[[paste0("Intercept_", dp$name)]] <- iv
        ec <- ec + iv
      }
      eta_mat[, dp$cat_idx] <- ec
    }
    row_max <- apply(eta_mat, 1L, max)
    ex <- exp(eta_mat - row_max)
    probs <- ex / rowSums(ex)
    vapply(seq_len(N), function(n) sample.int(ncat, 1L, prob = probs[n, ]), integer(1))
  } else if (!is.null(ir$ordinal)) {
    nth <- ir$ordinal$nthres
    link_F <- function(z) {
      if (lnk == "logit") stats::plogis(z)
      else if (lnk == "probit") stats::pnorm(z)
      else -expm1(-exp(z))
    }
    probs <- matrix(0.0, nrow = N, ncol = nth + 1L)
    if (fam == "cumulative") {
      F_prev <- rep(0.0, N)
      for (k in seq_len(nth)) {
        Fk <- link_F(ord_thres[, k] - eta)
        probs[, k] <- pmax(Fk - F_prev, 0.0)
        F_prev <- Fk
      }
      probs[, nth + 1L] <- pmax(1.0 - F_prev, 0.0)
    } else if (fam == "sratio") {
      surv <- rep(1.0, N)
      for (k in seq_len(nth)) {
        Fk <- link_F(ord_thres[, k] - eta)
        probs[, k] <- surv * Fk
        surv <- surv * (1.0 - Fk)
      }
      probs[, nth + 1L] <- surv
    } else if (fam == "cratio") {
      surv <- rep(1.0, N)
      for (k in seq_len(nth)) {
        Fk <- link_F(eta - ord_thres[, k])
        probs[, k] <- surv * (1.0 - Fk)
        surv <- surv * Fk
      }
      probs[, nth + 1L] <- surv
    } else {
      q_m <- matrix(0.0, nrow = N, ncol = nth)
      for (k in seq_len(nth)) q_m[, k] <- link_F(eta - ord_thres[, k])
      for (k in seq_len(nth + 1L)) {
        pk <- rep(1.0, N)
        if (k > 1L) for (kk in seq_len(k - 1L)) pk <- pk * q_m[, kk]
        if (k <= nth) for (kk in seq.int(k, nth)) pk <- pk * (1.0 - q_m[, kk])
        probs[, k] <- pk
      }
      probs <- probs / rowSums(probs)
    }
    vapply(seq_len(N), function(n) sample.int(nth + 1L, 1L, prob = probs[n, ]), integer(1))
  } else switch(fam,
    gaussian = stats::rnorm(N, mean = mu, sd = x_g),
    bernoulli = stats::rbinom(N, 1L, mu),
    binomial = stats::rbinom(N, ir$data$trials, mu),
    poisson = {
      lam <- if (!is.null(ir$rate)) mu * ir$rate$denom else mu
      stats::rpois(N, lambda = lam)
    },
    gamma = stats::rgamma(N, shape = x_g, rate = x_g / mu),
    exponential = stats::rexp(N, rate = 1 / mu),
    geometric = {
      if (!is.null(ir$rate)) stats::rnbinom(N, size = ir$rate$denom, mu = mu * ir$rate$denom)
      else stats::rnbinom(N, size = 1, mu = mu)
    },
    lognormal = stats::rlnorm(N, meanlog = mu, sdlog = x_g),
    weibull = stats::rweibull(N, shape = x_g, scale = mu / gamma(1 + 1 / x_g)),
    negbinomial = {
      if (!is.null(ir$rate)) stats::rnbinom(N, size = x_g * ir$rate$denom, mu = mu * ir$rate$denom)
      else stats::rnbinom(N, size = x_g, mu = mu)
    },
    negbinomial2 = {
      if (!is.null(ir$rate)) stats::rnbinom(N, size = (1 / x_g) * ir$rate$denom, mu = mu * ir$rate$denom)
      else stats::rnbinom(N, size = 1 / x_g, mu = mu)
    },
    beta = {
      y_b <- stats::rbeta(N, shape1 = mu * x_g, shape2 = (1 - mu) * x_g)
      pmin(pmax(y_b, 1e-12), 1 - 1e-12)
    },
    student = mu + x_g * stats::rt(N, df = x_g2),
    skew_normal = {
      delta <- x_g2 / sqrt(1 + x_g2^2)
      omega <- x_g / sqrt(1 - (2 / pi) * delta^2)
      xi <- mu - omega * delta * sqrt(2 / pi)
      w <- delta * abs(stats::rnorm(N)) + sqrt(1 - delta^2) * stats::rnorm(N)
      xi + omega * w
    },
    hurdle_poisson = {
      is_z <- stats::rbinom(N, 1L, x_g) == 1L
      p0 <- exp(-mu)
      u <- stats::runif(N, pmin(p0, 1 - 1e-12), 1 - 1e-12)
      yp <- pmax(1L, stats::qpois(u, lambda = mu))
      ifelse(is_z, 0L, yp)
    },
    zero_inflated_poisson = {
      is_z <- stats::rbinom(N, 1L, x_g) == 1L
      ifelse(is_z, 0L, stats::rpois(N, lambda = mu))
    },
    zero_one_inflated_beta = {
      is_zo <- stats::rbinom(N, 1L, x_g2) == 1L
      is_one <- stats::rbinom(N, 1L, x_g3) == 1L
      yb <- pmin(pmax(stats::rbeta(N, shape1 = mu * x_g, shape2 = (1 - mu) * x_g), 1e-12), 1 - 1e-12)
      ifelse(is_zo, ifelse(is_one, 1.0, 0.0), yb)
    },
    stop("unsupported SBC family ", fam, call. = FALSE)
  )
  list(theta = theta, Y = as.numeric(Y))
}

# Run one SBC pass for model m at seed `run_seed`.
run_one_sbc <- function(m, B_n, chains_n, warmup_n, draws_n, thin_n, run_seed) {
  set.seed(run_seed)
  # Use N = min(m$N_default, 120) for fast well-conditioned SBC
  N_sbc <- min(as.integer(m$N_default), 120L)
  d0 <- m$data_fn(run_seed, N_sbc)
  sbc_prior <- .build_sbc_prior(m, d0)
  ir <- brmscuda_ir(m$formula, data = d0, family = m$family, prior = sbc_prior)

  re_J <- re_Z <- re_Jby <- NULL
  if (!is.null(ir$re)) {
    re_J <- lapply(seq_len(ir$re$T), function(t) ir$re[[sprintf("J_%d", t)]])
    re_Z <- lapply(seq_len(ir$re$T), function(t) ir$re[[sprintf("Z_%d", t)]])
    re_Jby <- ir$re$Jby_t
  }

  packed <- vector("list", B_n)
  thetas <- vector("list", B_n)
  for (b in seq_len(B_n)) {
    sim <- .simulate_from_ir(ir)
    thetas[[b]] <- sim$theta
    packed[[b]] <- list(
      N = as.integer(ir$data$N),
      Xc = ir$data$Xc,
      Y = sim$Y,
      trials = ir$data$trials,
      offsets = ir$data$offsets,
      weights = ir$data$weights,
      re_J = re_J, re_Z = re_Z, re_Jby = re_Jby,
      obs_d = ir$data$obs_d, obs_i = ir$data$obs_i,
      aux_d = ir$data$aux_d, aux_i = ir$data$aux_i
    )
  }

  t0 <- Sys.time()
  bsamp <- brmscuda_sample_batch(
    ir = ir, packed = packed,
    chains = chains_n, warmup = warmup_n, draws = draws_n, thin = thin_n,
    adapt_delta = 0.9, max_treedepth = 10L,
    seeds = run_seed + 10000L * seq_len(B_n),
    device = 0L, quiet = TRUE
  )
  elapsed_s <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

  S_tot <- chains_n * draws_n
  n_init_fail <- sum(bsamp$init_fail != 0L)
  div_per_ds <- vapply(seq_len(B_n), function(b) {
    idx <- ((b - 1L) * S_tot + 1L):(b * S_tot)
    sum(bsamp$divergent[idx])
  }, integer(1))
  frac_div_ds <- mean(div_per_ds > 0.01 * S_tot)

  # Extract scalar parameters to test (skip high-dim latent z_t, zs_i_j, zgp_i)
  par_specs <- list()
  for (p in ir$params) {
    if (grepl("^(z_|zs_|zgp_)", p$name)) next
    if (identical(as.integer(p$transform), 4L)) {
      par_specs[[length(par_specs) + 1L]] <- list(
        label = paste0(p$name, "[2,1]"), name = p$name, idx = 1L, is_chol = TRUE)
    } else if (identical(as.integer(p$transform), 5L)) {
      # Simplex: test first K - 1 constrained entries
      for (k in seq_len(p$constrained_size - 1L)) {
        par_specs[[length(par_specs) + 1L]] <- list(
          label = sprintf("%s[%d]", p$name, k), name = p$name, idx = k, is_chol = FALSE)
      }
    } else {
      for (k in seq_len(p$size)) {
        lbl <- if (p$size == 1L && !isTRUE(p$is_vector)) p$name else sprintf("%s[%d]", p$name, k)
        par_specs[[length(par_specs) + 1L]] <- list(
          label = lbl, name = p$name, idx = k, is_chol = FALSE)
      }
    }
  }

  ranks_mat <- matrix(0L, nrow = B_n, ncol = length(par_specs))
  colnames(ranks_mat) <- vapply(par_specs, function(s) s$label, character(1))
  for (b in seq_len(B_n)) {
    idx <- ((b - 1L) * S_tot + 1L):(b * S_tot)
    Xb <- brmscuda:::.brmscuda_constrain_draws(ir, bsamp$draws_q[idx, , drop = FALSE])
    tb <- thetas[[b]]
    for (pi_i in seq_along(par_specs)) {
      ps <- par_specs[[pi_i]]
      if (ps$is_chol) {
        draws_v <- Xb[[ps$name]][, 2L, 1L]
        true_v <- tb[[ps$name]]
      } else {
        draws_v <- Xb[[ps$name]][, ps$idx]
        true_v <- tb[[ps$name]][ps$idx]
      }
      ranks_mat[b, pi_i] <- sum(draws_v < true_v)
    }
  }

  set.seed(run_seed + 999L)
  par_res <- lapply(seq_along(par_specs), function(pi_i) {
    ck <- .sbc_check_ranks(ranks_mat[, pi_i], L = S_tot, prob = 0.99, K = 20L)
    list(label = par_specs[[pi_i]]$label, ok = ck$ok, max_exc = ck$max_exc)
  })
  names(par_res) <- colnames(ranks_mat)

  n_outside <- sum(!vapply(par_res, function(r) r$ok, logical(1)))
  worst_exc <- max(vapply(par_res, function(r) r$max_exc, numeric(1)))
  ok_div <- frac_div_ds < 0.02
  ok_init <- n_init_fail == 0L
  pass <- (n_outside == 0L) && ok_div && ok_init

  list(
    name = m$name, tier = m$tier, pass = pass,
    B = B_n, L = S_tot, elapsed_s = elapsed_s,
    n_init_fail = n_init_fail, frac_div_ds = frac_div_ds,
    n_params = length(par_specs), n_outside = n_outside,
    worst_exc = worst_exc, params = par_res
  )
}

cat(sprintf("G4 SBC run: %d model(s), B=%d, chains=%d, warmup=%d, draws=%d, thin=%d (L=%d), seed=%d\n",
            length(zoo), B_n, chains_n, warmup_n, draws_n, thin_n,
            chains_n * draws_n, seed_base))
flush.console()

all_res <- list()
for (i in seq_along(zoo)) {
  m <- zoo[[i]]
  cat(sprintf("\n== [%d/%d] %s ==\n", i, length(zoo), m$name))
  flush.console()
  r <- tryCatch(
    run_one_sbc(m, B_n, chains_n, warmup_n, draws_n, thin_n, seed_base + 100L * i),
    error = function(e) list(name = m$name, tier = m$tier, pass = FALSE,
                             error = conditionMessage(e))
  )
  if (!isTRUE(r$pass) && is.null(r$error)) {
    cat(sprintf("  first pass failed (outside=%d/%d, worst_exc=%.2f, div_ds=%.1f%%, init_fail=%d); rerunning once with fresh seed...\n",
                r$n_outside, r$n_params, r$worst_exc, 100 * r$frac_div_ds, r$n_init_fail))
    flush.console()
    r <- tryCatch(
      run_one_sbc(m, B_n, chains_n, warmup_n, draws_n, thin_n, seed_base + 500000L + 100L * i),
      error = function(e) list(name = m$name, tier = m$tier, pass = FALSE,
                               error = conditionMessage(e))
    )
    r$rerun <- TRUE
  }
  if (!is.null(r$error)) {
    cat(sprintf("  [FAIL] ERROR: %s\n", r$error))
  } else {
    cat(sprintf("  [%s] outside=%d/%d (max_exc=%.2f <= 1.00) | div_ds=%.2f%% (< 2%%) | init_fail=%d | %.1fs\n",
                if (r$pass) "PASS" else "FAIL",
                r$n_outside, r$n_params, r$worst_exc, 100 * r$frac_div_ds,
                r$n_init_fail, r$elapsed_s))
    if (!r$pass) {
      for (pr in r$params) {
        if (!pr$ok) cat(sprintf("    OUTSIDE 99%% band: %s (exc=%.2f)\n", pr$label, pr$max_exc))
      }
    }
  }
  flush.console()
  all_res[[m$name]] <- r
}

merged_res <- if ((!identical(tier_arg, "all") || !identical(models_arg, "all")) &&
                  file.exists(results_path)) {
  prev <- readRDS(results_path)
  for (nm in names(all_res)) prev[[nm]] <- all_res[[nm]]
  prev
} else {
  all_res
}
saveRDS(merged_res, results_path)
cat("\nwrote ", results_path, " (", length(merged_res), " total model(s))\n", sep = "")

cat("\n================ G4 SBC SUMMARY ================\n")
for (r in all_res) {
  if (!is.null(r$error)) {
    cat(sprintf("%-28s FAIL  ERROR: %s\n", r$name, r$error))
  } else {
    cat(sprintf("%-28s %-4s  (outside %d/%d, exc=%.2f, div=%.2f%%, %.1fs)%s\n",
                r$name, if (r$pass) "PASS" else "FAIL",
                r$n_outside, r$n_params, r$worst_exc, 100 * r$frac_div_ds,
                r$elapsed_s, if (isTRUE(r$rerun)) " [rerun]" else ""))
  }
}
n_fail <- sum(!vapply(all_res, function(r) isTRUE(r$pass), logical(1)))
cat("================================================\n")
if (n_fail == 0L) {
  cat("G4 ALL PASS\n")
} else {
  cat(sprintf("G4 FAILURES: %d / %d\n", n_fail, length(all_res)))
}
quit(status = if (n_fail == 0L) 0L else 1L)
