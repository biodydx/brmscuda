# ==============================================================================
# run_g5.R — G5 brmsfit COMPATIBILITY gate (plan section 8).
#
# For each zoo model:
#   1. GPU-sample (brmscuda_sample) and convert with as_brmsfit().
#   2. Run the full G5 method list on the converted fit WITHOUT error:
#      summary, fixef, ranef, VarCorr, posterior_epred, posterior_predict,
#      log_lik, loo, conditional_effects, pp_check, nuts_params.
#   3. epred VALUE parity: brms::posterior_epred(fit) vs an independent R
#      computation straight from the converted draws
#      (eta = b_Intercept + X_raw %*% b, then the family's inverse link).
#   4. epred STRUCTURE parity (the plan's check): inject the GPU draws into
#      the stanfit structure of a REAL Stan fit (read_csv_as_stanfit on the
#      Stan CSVs) and require epred equality to 1e-10 — brms must interpret
#      our stanfit exactly like a Stan-derived one.
#
# Stan sampling failure (NR-1 heap corruption) BLOCKS check 4 only; checks
# 1-3 run without Stan. BLOCKED models do not fail the run (G2/G3 convention).
#
# Usage:
#   Rscript inst/validation/run_g5.R [--models all|<name>,<name>]
#                                    [--chains 2] [--warmup 500]
#                                    [--draws 500] [--seed 20261210]
#                                    [--force]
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

# Resolve package root from this script's location (inst/validation/run_g5.R)
fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/run_g5.R", call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))  # sources every zoo_*.R corpus
source(file.path(val_dir, "g2_harness.R"))

stan_dir <- file.path(pkg_root, "dev", "logs", "g2_stan")
dir.create(stan_dir, showWarnings = FALSE, recursive = TRUE)
# --shard k/K runs every K-th model and writes its own file; merge_shards.R
# combines them.
shard <- .gate_shard(ca)
results_path <- file.path(pkg_root, "dev", "logs", paste0("g5_results", shard$suffix, ".rds"))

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

# Inverse link for the supported family/link combos (epred value parity).
# P3.3 composed links verified bit-identical to brms's linkinv (probe
# 2026-12-10): probit linkinv == pnorm; cloglog linkinv == 1-exp(-exp(eta))
# (== Stan's inv_cloglog).
.g5_inv_link <- function(family, link, eta) {
  if (link == "identity") return(eta)
  if (link == "logit") return(stats::plogis(eta))
  if (link == "log") return(exp(eta))
  if (link == "inverse") return(1 / eta)
  if (link == "sqrt") return(eta^2)
  if (link == "probit") return(stats::pnorm(eta))
  if (link == "cloglog") return(1 - exp(-exp(eta)))
  stop("run_g5: no inverse link for family '", family, "' link '", link,
       "'", call. = FALSE)
}

# ------------------------------------------------------------------------------
# One model end to end. Returns a result list; never throws (errors captured).
# ------------------------------------------------------------------------------
run_one_model <- function(m, chains_n, warmup_n, draws_n, seed_base, force) {
  res <- list(name = m$name, tier = m$tier, notes = m$notes,
              checks = list(), pass = TRUE, blocked = FALSE, error = NULL)
  # NOTE: <<- required (closure mutation; see run_g2.R).
  chk <- function(name, ok, detail = "") {
    res$checks[[name]] <<- list(ok = ok, detail = detail)
    if (!ok) res$pass <<- FALSE
    cat(sprintf("  [%s] %-24s %s\n", if (ok) "PASS" else "FAIL", name, detail))
    flush.console()
  }
  t0 <- function() Sys.time()
  elapsed <- function(t) as.numeric(difftime(Sys.time(), t, units = "secs"))

  # ---------------------------------------------------------------------------
  # Part 1: GPU sample -> convert -> method list -> epred value parity
  # (no Stan needed)
  # ---------------------------------------------------------------------------
  fit_gpu <- NULL
  ir <- NULL
  tryCatch({
    d <- m$data_fn(seed_base, m$N_default)

    ir <- brmscuda_ir(m$formula, data = d, family = m$family, prior = m$prior)
    cat(sprintf("  IR built: family=%s D=%d N=%d\n", ir$family$name, ir$D,
                ir$data$N))
    flush.console()

    t <- t0()
    g <- brmscuda_sample(ir, chains = chains_n, warmup = warmup_n,
                         draws = draws_n, thin = 1L, seed = seed_base,
                         device = 0L, force = force)
    res$timings$gpu_sample <- elapsed(t)
    chk("gpu_sample",
        all(g$init_fail == 0L) && all(is.finite(g$draws_q)),
        sprintf("init_fail=%d, %.1fs", sum(g$init_fail),
                res$timings$gpu_sample))

    t <- t0()
    fit_gpu <- as_brmsfit(m$formula, data = d, ir = ir, sample = g, exclude = character(),
                          family = m$family, prior = m$prior)
    res$timings$convert <- elapsed(t)
    chk("convert", is.brmsfit(fit_gpu),
        sprintf("brmsfit in %.1fs; %d var(s) after rename",
                res$timings$convert, length(brms::variables(fit_gpu))))

    # G5 method list (plan section 8): every method must run without error
    meth <- list(
      summary = function() summary(fit_gpu),
      fixef = function() brms::fixef(fit_gpu),
      ranef = function() brms::ranef(fit_gpu),
      VarCorr = function() brms::VarCorr(fit_gpu),
      posterior_epred = function() brms::posterior_epred(fit_gpu),
      posterior_predict = function() brms::posterior_predict(fit_gpu),
      log_lik = function() brms::log_lik(fit_gpu),
      loo = function() {
        if (!is.null(ir$mi)) {
          suppressMessages(loo::loo(fit_gpu, newdata = d[-ir$mi$Jmi, , drop = FALSE]))
        } else {
          suppressMessages(loo::loo(fit_gpu))
        }
      },
      conditional_effects = function() brms::conditional_effects(
        fit_gpu, categorical = !is.null(ir$categorical)
      ),
      pp_check = function() {
        if (!is.null(ir$mv)) brms::pp_check(fit_gpu, resp = ir$mv$resp_names[1L])
        else brms::pp_check(fit_gpu)
      },
      nuts_params = function() brms::nuts_params(fit_gpu)
    )
    for (nm in names(meth)) {
      r <- tryCatch({
        v <- meth[[nm]]()
        list(ok = TRUE,
             detail = sprintf("class=%s", paste(class(v), collapse = "/")))
      }, error = function(e) {
        msg <- conditionMessage(e)
        # ranef()/VarCorr() error BY DESIGN on fixed-effect models (brms
        # raises "does not contain group-level effects"/"...covariance
        # matrices") — that is correct behavior, not a converter failure;
        # Tier B RE models will exercise them for real.
        if (grepl("does not contain (group-level effects|covariance matrices)",
                  msg)) {
          list(ok = TRUE, detail = "N/A (no group-level terms in model)")
        } else if (identical(nm, "conditional_effects") && ir$Kc == 0L &&
                   grepl("No valid effects detected", msg, fixed = TRUE)) {
          list(ok = TRUE, detail = "N/A (intercept-only model, Kc = 0)")
        } else {
          list(ok = FALSE, detail = msg)
        }
      })
      chk(paste0("method_", nm), r$ok, r$detail)
    }

    # epred VALUE parity: independent R computation from the converted draws
    X <- brmscuda:::.brmscuda_constrain_draws(ir, g$draws_q)
    if (!is.null(ir$shrinkage)) {
      X$b <- brmscuda:::.brmscuda_shrinkage_tpars(ir, X)$b
    }
    n_out <- nrow(g$draws_q)
    if (!is.null(ir$categorical) || !is.null(ir$mv) || !is.null(ir$mixture)) {
      eta <- matrix(0.0, nrow = ir$data$N, ncol = n_out)
    } else if (!is.null(ir$nl)) {
      nlp_mats <- lapply(seq_len(ir$nl$P), function(p_i) {
        np <- ir$nl$nlpars[[p_i]]
        b_p <- X[[paste0("b_", np$name)]]
        b_p %*% t(np$X)  # S x N
      })
      if (!is.null(ir$re)) {
        nobs_nl <- ir$data$N
        for (tt in seq_len(ir$re$T)) {
          M_t <- as.integer(ir$re[[sprintf("M_%d", tt)]])
          N_t <- as.integer(ir$re[[sprintf("N_%d", tt)]])
          J_t <- ir$re[[sprintf("J_%d", tt)]]
          Z_t <- ir$re[[sprintf("Z_%d", tt)]]
          sd_t <- X[[sprintf("sd_%d", tt)]]
          z_t <- X[[sprintf("z_%d", tt)]]
          tgts <- as.integer(ir$re$nlpar_idx_t[[tt]]) + 1L
          if (isTRUE(ir$re$corr_t[tt])) {
            L_t <- X[[sprintf("L_%d", tt)]]
            for (mm in seq_len(M_t)) {
              z_acc <- matrix(0.0, nrow = n_out, ncol = nobs_nl)
              for (kk in seq_len(mm)) {
                z_acc <- z_acc + L_t[, mm, kk] * z_t[, (J_t - 1L) * M_t + kk]
              }
              z_col <- Z_t[(mm - 1L) * nobs_nl + seq_len(nobs_nl)]
              nlp_mats[[tgts[mm]]] <- nlp_mats[[tgts[mm]]] +
                sweep(z_acc * sd_t[, mm], 2L, z_col, "*")
            }
          } else {
            for (mm in seq_len(M_t)) {
              z_col <- Z_t[(mm - 1L) * nobs_nl + seq_len(nobs_nl)]
              nlp_mats[[tgts[mm]]] <- nlp_mats[[tgts[mm]]] +
                sweep(z_t[, (mm - 1L) * N_t + J_t] * sd_t[, mm], 2L, z_col, "*")
            }
          }
        }
      }
      eta <- t(brmscuda:::.brmscuda_nl_eval_r(ir$nl$compiled, nlp_mats, ir$nl$cov_mat))
    } else if (!is.null(ir$ordinal)) {
      eta <- if (ir$Kc > 0L) {
        ir$data$Xc %*% t(X$b)
      } else {
        matrix(0.0, nrow = ir$data$N, ncol = n_out)
      }
    } else {
      b_int <- if (isTRUE(ir$has_intercept)) {
        int_v <- if (!is.null(ir$constants) && !is.null(ir$constants[["Intercept"]])) {
          rep(as.numeric(ir$constants[["Intercept"]]), n_out)
        } else {
          X$Intercept[, 1L]
        }
        if (ir$Kc > 0L) int_v - as.numeric(X$b %*% ir$data$means_X) else int_v
      } else {
        numeric(n_out)
      }
      Xraw <- if (isTRUE(ir$has_intercept)) ir$data$X[, -1, drop = FALSE] else
        ir$data$X
      # eta[n, s] = b_Intercept[s] + X_raw[n, ] %*% b[s, ]  (sweep: b_int is
      # per-COLUMN; plain + would recycle column-major and misalign)
      eta <- if (ir$Kc > 0L) {
        sweep(Xraw %*% t(X$b), 2L, b_int, "+")       # N x S
      } else {
        matrix(rep(b_int, each = ir$data$N), nrow = ir$data$N, ncol = n_out)
      }
    }
    if (!is.null(ir$data$offsets)) {
      eta <- eta + ir$data$offsets
    }
    if (!is.null(ir$smooth)) {
      sm <- ir$smooth
      if (sm$Ks > 0L) {
        eta <- eta + sm$Xs %*% t(X$bs)
      }
      for (i in seq_len(sm$S)) {
        ti <- sm$terms[[i]]
        if (ti$nb > 0L) {
          sds_i <- X[[sprintf("sds_%d", i)]]
          for (j in seq_len(ti$nb)) {
            zs_ij <- X[[sprintf("zs_%d_%d", i, j)]]
            s_ij <- zs_ij * sds_i[, j]
            eta <- eta + ti$Zs[[j]] %*% t(s_ij)
          }
        }
      }
    }
    if (!is.null(ir$gp)) {
      .g5_spd_base <- function(cov, D) {
        if (cov == "exp_quad") (2 * pi)^(D / 2)
        else if (cov == "matern32") (2^D * pi^(D / 2) * gamma((D + 3) / 2) * 3^1.5) / (0.5 * sqrt(pi))
        else if (cov == "matern52") (2^D * pi^(D / 2) * gamma((D + 5) / 2) * 5^2.5) / (0.75 * sqrt(pi))
        else (2^D * pi^(D / 2) * gamma((D + 1) / 2)) / sqrt(pi)
      }
      for (i in seq_len(ir$gp$G)) {
        gi <- ir$gp$terms[[i]]
        sd_i <- X[[sprintf("sdgp_%d", i)]]
        ls_i <- X[[sprintf("lscale_%d", i)]]
        Dgp <- gi$Dgp; Dls <- gi$Dls
        for (k in seq_len(gi$Kgp)) {
          sb <- gi$subs[[k]]
          zk_nm <- if (gi$Kgp == 1L) sprintf("zgp_%d", i) else sprintf("zgp_%d_%d", i, k)
          z_k <- X[[zk_nm]]  # S x M
          ls_cols <- (k - 1L) * Dls + seq_len(Dls)
          if (gi$is_hsgp) {
            sl <- sb$slambda  # NB x Dgp
            bc <- .g5_spd_base(gi$cov, Dgp)
            rgp_m <- matrix(0.0, nrow = n_out, ncol = gi$NBgp)
            for (s_draw in seq_len(n_out)) {
              sdv <- sd_i[s_draw, k]
              lsv <- ls_i[s_draw, ls_cols]
              ls_prod <- if (Dls == 1L) lsv[1L]^Dgp else prod(lsv)
              c_all <- sdv^2 * bc * ls_prod
              qf <- if (Dls == 1L) (lsv[1L]^2) * rowSums(sl^2) else as.numeric((sl^2) %*% (lsv^2))
              spd <- if (gi$cov == "exp_quad") c_all * exp(-0.5 * qf)
                     else if (gi$cov == "matern32") c_all * (3 + qf)^(-(Dgp + 3) / 2)
                     else if (gi$cov == "matern52") c_all * (5 + qf)^(-(Dgp + 5) / 2)
                     else c_all * (1 + qf)^(-(Dgp + 1) / 2)
              rgp_m[s_draw, ] <- sqrt(spd) * z_k[s_draw, ]
            }
            eta <- eta + sb$Phi_full %*% t(rgp_m)
          } else {
            Xgp <- sb$Xgp; M <- nrow(Xgp)
            f_mat <- matrix(0.0, nrow = M, ncol = n_out)
            for (s_draw in seq_len(n_out)) {
              sdv <- sd_i[s_draw, k]
              lsv <- ls_i[s_draw, ls_cols]
              Kmat <- matrix(0.0, M, M)
              for (a in seq_len(M)) {
                for (b_i in seq_len(a)) {
                  if (a == b_i) {
                    Kmat[a, b_i] <- sdv^2 + 1e-12
                  } else {
                    diff <- Xgp[a, ] - Xgp[b_i, ]
                    if (Dls == 1L) {
                      v <- sdv^2 * exp(-sum(diff^2) / (2 * lsv[1L]^2))
                    } else {
                      v <- sdv^2 * exp(-diff[1L]^2 / (2 * lsv[1L]^2))
                      for (dd in seq.int(2L, Dls)) {
                        v <- v * exp(-diff[dd]^2 / (2 * lsv[dd]^2))
                      }
                    }
                    Kmat[a, b_i] <- v; Kmat[b_i, a] <- v
                  }
                }
              }
              Lmat <- t(chol(Kmat))
              f_mat[, s_draw] <- as.numeric(Lmat %*% z_k[s_draw, ])
            }
            act <- which(sb$j_obs > 0L)
            if (isTRUE(sb$has_cgp)) {
              eta[act, ] <- eta[act, ] + sb$c_obs[act] * f_mat[sb$j_obs[act], , drop = FALSE]
            } else {
              eta[act, ] <- eta[act, ] + f_mat[sb$j_obs[act], , drop = FALSE]
            }
          }
        }
      }
    }
    if (!is.null(ir$mo)) {
      mo <- ir$mo
      mo_cums <- lapply(seq_len(mo$Imo), function(mi) {
        xm <- X[[sprintf("simo_%d", mi)]]  # S x Jm
        Jm <- mo$Jmo[mi]
        cbind(0.0, t(apply(xm, 1L, cumsum)) * Jm) # S x (Jm + 1)
      })
      for (k in seq_len(mo$Ksp)) {
        tm <- mo$terms[[k]]
        # N x S matrix of product of mo_cum factors (and optional Csp)
        term_mat <- matrix(1.0, nrow = ir$data$N, ncol = n_out)
        if (tm$ic > 0L) {
          term_mat <- term_mat * mo$Csp[, tm$ic]
        }
        for (mi in tm$imo) {
          idx <- mo$Xmo[, mi] + 1L
          term_mat <- term_mat * t(mo_cums[[mi]][, idx, drop = FALSE])
        }
        eta <- eta + sweep(term_mat, 2L, X$bsp[, k], "*")
      }
    }
    if (!is.null(ir$me)) {
      me <- ir$me
      xme_list <- lapply(seq_len(me$Mme), function(m) {
        zm <- X[[sprintf("zme_%d", m)]]  # S x N
        t(sweep(zm * X$sdme_1[, m], 1L, X$meanme_1[, m], "+"))  # N x S
      })
      for (k in seq_len(me$Ksp)) {
        tm <- me$terms[[k]]
        tm_mat <- xme_list[[tm$me_idx]]
        if (tm$ic > 0L) tm_mat <- tm_mat * me$Csp[, tm$ic]
        eta <- eta + sweep(tm_mat, 2L, X$bsp[, k], "*")
      }
    }
    # P3.7 + item 4 RE: brms's epred includes the group-level term
    # (r_t_m = sd_t[m] * z_t[m], one vector per diagonal coefficient m), so
    # each term contributes
    #   eta_re[n, s] = sum_m Z_t_m[n] * sd_t[s, m] * z_t[s, (m-1)*N_t + J_t[n]]
    # — the same diagonal index gather the generated kernel uses (Z_t is the
    # FLAT M_t-column design, column m at m*N). Non-RE models skip this.
    if (!is.null(ir$arma)) {
      # Apply exact brms ARMA residual recurrence on eta (N x S)
      ar_ir <- ir$arma
      Kar <- ar_ir$Kar; Kma <- ar_ir$Kma; mlag <- ar_ir$max_lag
      J_lag <- ar_ir$J_lag; Yv <- ir$data$Y; N_obs <- ir$data$N
      ar_m <- if (Kar > 0L) X[["ar"]] else NULL
      ma_m <- if (Kma > 0L) X[["ma"]] else NULL
      E_buf <- matrix(0.0, nrow = mlag, ncol = n_out)
      for (n in seq_len(N_obs)) {
        mu_ma <- eta[n, ]
        if (Kma > 0L) {
          for (i in seq_len(Kma)) mu_ma <- mu_ma + E_buf[i, ] * ma_m[, i]
        }
        err_n <- Yv[n] - mu_ma
        mu_fin <- mu_ma
        if (Kar > 0L) {
          for (i in seq_len(Kar)) mu_fin <- mu_fin + E_buf[i, ] * ar_m[, i]
        }
        eta[n, ] <- mu_fin
        jl <- J_lag[n]
        if (mlag > 1L) {
          for (l in seq.int(mlag, 2L, by = -1L)) {
            if (l <= jl) E_buf[l, ] <- E_buf[l - 1L, ] else E_buf[l, ] <- 0.0
          }
        }
        if (jl >= 1L) E_buf[1L, ] <- err_n else E_buf[1L, ] <- 0.0
      }
    }
    eta_re_dpar <- list(NULL, NULL, NULL)
    if (!is.null(ir$re) && is.null(ir$nl)) {
      nobs <- length(ir$re$J_1)
      if (isTRUE(ir$re$has_dpar_re)) {
        for (dp_i in seq_len(max(3L, length(ir$categorical$dpars)))) eta_re_dpar[[dp_i]] <- matrix(0.0, nrow = nobs, ncol = n_out)
      }
      for (tt in seq_len(ir$re$T)) {
        M_t <- as.integer(ir$re[[sprintf("M_%d", tt)]])
        N_t <- as.integer(ir$re[[sprintf("N_%d", tt)]])
        J_t <- ir$re[[sprintf("J_%d", tt)]]
        Z_t <- ir$re[[sprintf("Z_%d", tt)]]
        sd_t <- X[[sprintf("sd_%d", tt)]]
        z_t <- X[[sprintf("z_%d", tt)]]
        td_t <- if (!is.null(ir$re$target_dpar_t)) as.integer(ir$re$target_dpar_t[[tt]]) else integer(M_t)
        # item 6 (by): sd_t is S x (M_t*Nby_t) (one column per by level);
        # non-by Nby_t == 1 so ncol(sd_t) == M_t as before.
        Nby_t <- as.integer(ir$re$Nby_t[tt])
        stopifnot(length(Z_t) == M_t * nobs, ncol(sd_t) == M_t * Nby_t,
                  ncol(z_t) == M_t * N_t)
        # NB: loop var must NOT be `m` — it would shadow run_one_model's
        # `m` argument (the zoo model list) for the rest of the function,
        # breaking the injection block's m$data_fn (hit 2026-12-11).
        mm_k <- if (!is.null(ir$re$mm_K)) as.integer(ir$re$mm_K[tt]) else 0L
        if (mm_k > 0L) {
          mm_J <- ir$re$mm_J[[tt]]
          mm_WZ <- ir$re$mm_WZ[[tt]]
          if (isTRUE(ir$re$corr_t[[tt]])) {
            stopifnot(M_t == 2L)
            L_t <- X[[sprintf("L_%d", tt)]]
            tL <- L_t[, 2L, 1L]; sL <- L_t[, 2L, 2L]
            for (kk in seq_len(mm_k)) {
              Jk <- mm_J[, kk]
              z0 <- z_t[, (Jk - 1L) * M_t + 1L]
              z1 <- z_t[, (Jk - 1L) * M_t + 2L]
              r0 <- z0 * sd_t[, 1L]
              r1 <- (tL * z0 + sL * z1) * sd_t[, 2L]
              eta <- eta + mm_WZ[, kk] * t(r0) + mm_WZ[, mm_k + kk] * t(r1)
            }
          } else {
            for (kk in seq_len(mm_k)) {
              Jk <- mm_J[, kk]
              for (mm in seq_len(M_t)) {
                eta <- eta + t(z_t[, (mm - 1L) * N_t + Jk]) *
                  (mm_WZ[, (mm - 1L) * mm_k + kk] %o% sd_t[, mm])
              }
            }
          }
        } else if (isTRUE(ir$re$corr_t[[tt]])) {
          # item 5 / 32 general K = M_t correlated term: r_t[g, m] =
          # sd_t[m] * sum_{l=1..m} L_t[m, l] * z_t[l, g].
          L_t <- X[[sprintf("L_%d", tt)]]            # n_draws x M_t x M_t
          for (mm in seq_len(M_t)) {
            acc <- matrix(0.0, nrow = nrow(z_t), ncol = nobs)
            for (ll in seq_len(mm)) {
              z_ll <- z_t[, (J_t - 1L) * M_t + ll]   # S x N
              acc <- acc + L_t[, mm, ll] * z_ll
            }
            rm_sn <- acc * sd_t[, mm]                # S x N
            contrib <- Z_t[(mm - 1L) * nobs + seq_len(nobs)] * t(rm_sn)
            if (td_t[mm] == 0L) {
              eta <- eta + contrib
            } else {
              eta_re_dpar[[td_t[mm]]] <- eta_re_dpar[[td_t[mm]]] + contrib
            }
          }
        } else {
          # item 6 (by): group g uses sd_t[m, Jby[g]]; observation n's by
          # level is Jby[J_t[n]], so its sd column is (Jby[J_t[n]]-1)*M_t +
          # mm. Non-by (Jby NULL): sd_t[, mm] is the single sd column.
          Jby <- ir$re$Jby_t[[tt]]
          if (is.null(Jby)) {
            for (mm in seq_len(M_t)) {
              contrib <- t(z_t[, (mm - 1L) * N_t + J_t]) *
                (Z_t[(mm - 1L) * nobs + seq_len(nobs)] %o% sd_t[, mm])
              if (td_t[mm] == 0L) {
                eta <- eta + contrib
              } else {
                eta_re_dpar[[td_t[mm]]] <- eta_re_dpar[[td_t[mm]]] + contrib
              }
            }
          } else {
            for (mm in seq_len(M_t)) {
              sd_obs <- sd_t[, (Jby[J_t] - 1L) * M_t + mm, drop = FALSE]
              eta <- eta + Z_t[(mm - 1L) * nobs + seq_len(nobs)] *
                t(z_t[, (mm - 1L) * N_t + J_t]) * t(sd_obs)
            }
          }
        }
      }
    }
    ep_gpu <- brms::posterior_epred(fit_gpu)             # S x N (or S x N x C)
    if (!is.null(ir$mv)) {
      mv <- ir$mv
      N_obs <- ir$data$N
      ep_mv <- array(0.0, dim = c(n_out, N_obs, mv$R))
      for (ri in seq_len(mv$R)) {
        rp <- mv$resps[[ri]]
        iv <- if (isTRUE(rp$has_intercept)) X[[paste0("Intercept_", rp$name)]][, 1L] else numeric(n_out)
        mu_r <- if (rp$Kc > 0L) {
          sweep(X[[paste0("b_", rp$name)]] %*% t(rp$Xc), 1L, iv, "+")
        } else {
          matrix(iv, nrow = n_out, ncol = N_obs)
        }
        ep_mv[, , ri] <- mu_r
      }
      d_direct <- max(abs(ep_mv - ep_gpu))
    } else if (!is.null(ir$mixture)) {
      mx <- ir$mixture
      N_obs <- ir$data$N
      ep_mix <- matrix(0.0, nrow = n_out, ncol = N_obs)
      th <- X$theta
      for (k in seq_len(mx$K)) {
        cp <- mx$comps[[k]]
        iv <- if (isTRUE(cp$has_intercept)) {
          if (isTRUE(mx$ordered)) X$ordered_Intercept[, k] else X[[paste0("Intercept_", cp$dp_name)]][, 1L]
        } else numeric(n_out)
        eta_k <- if (cp$Kc > 0L) {
          sweep(X[[paste0("b_", cp$dp_name)]] %*% t(cp$Xc), 1L, iv, "+")
        } else {
          matrix(iv, nrow = n_out, ncol = N_obs)
        }
        mu_k <- if (cp$family == "lognormal") {
          sig_k <- X[[cp$g1_name]][, 1L]
          exp(sweep(eta_k, 1L, 0.5 * sig_k^2, "+"))
        } else if (cp$link == "identity") {
          eta_k
        } else if (cp$link == "log") {
          exp(eta_k)
        } else if (cp$link == "logit") {
          stats::plogis(eta_k)
        } else if (cp$link == "probit") {
          stats::pnorm(eta_k)
        } else if (cp$link == "cloglog") {
          -expm1(-exp(eta_k))
        } else if (cp$link == "inverse") {
          1 / eta_k
        } else if (cp$link == "sqrt") {
          eta_k^2
        } else {
          stop("unknown link in mixture epred_direct: ", cp$link)
        }
        ep_mix <- ep_mix + sweep(mu_k, 1L, th[, k], "*")
      }
      d_direct <- max(abs(ep_mix - ep_gpu))
    } else if (!is.null(ir$categorical)) {
      cat_ir <- ir$categorical
      ncat <- cat_ir$ncat
      N_obs <- ir$data$N
      eta_arr <- array(0.0, dim = c(n_out, N_obs, ncat))
      for (ci in seq_along(cat_ir$dpars)) {
        dp <- cat_ir$dpars[[ci]]
        c_idx <- dp$cat_idx
        i_nm <- paste0("Intercept_", dp$name)
        b_nm <- paste0("b_", dp$name)
        int_v <- if (isTRUE(dp$has_intercept)) {
          if (!is.null(dp$const_int)) rep(as.numeric(dp$const_int), n_out) else X[[i_nm]][, 1L]
        } else numeric(n_out)
        ec <- if (dp$Kc > 0L) {
          sweep(t(dp$Xc %*% t(X[[b_nm]])), 1L, int_v, "+")
        } else {
          matrix(rep(int_v, times = N_obs), nrow = n_out, ncol = N_obs)
        }
        if (isTRUE(ir$re$has_dpar_re)) ec <- ec + t(eta_re_dpar[[ci]])
        if (dp$offset_col >= 0L) ec <- sweep(ec, 2L, ir$data$obs_d[, dp$offset_col + 1L], "+")
        eta_arr[, , c_idx] <- ec
      }
      # Softmax across 3rd dim
      max_e <- apply(eta_arr, c(1L, 2L), max)
      ep_cat <- array(0.0, dim = c(n_out, N_obs, ncat))
      sum_e <- matrix(0.0, nrow = n_out, ncol = N_obs)
      for (c_i in seq_len(ncat)) {
        ex <- exp(eta_arr[, , c_i] - max_e)
        ep_cat[, , c_i] <- ex
        sum_e <- sum_e + ex
      }
      for (c_i in seq_len(ncat)) ep_cat[, , c_i] <- ep_cat[, , c_i] / sum_e
      d_direct <- max(abs(ep_cat - ep_gpu))
    } else if (!is.null(ir$ordinal)) {
      ord <- ir$ordinal
      nth <- ord$nthres
      N_obs <- ir$data$N
      link_F <- function(z) {
        if (ir$family$link == "logit") stats::plogis(z)
        else if (ir$family$link == "probit") stats::pnorm(z)
        else -expm1(-exp(z))
      }
      # Build S x N x (nth + 1) probabilities
      ep_ord <- array(0.0, dim = c(n_out, N_obs, nth + 1L))
      eta_sn <- t(eta) # S x N
      # thres_snk[s, n, k] = Intercept[s, k] - sum_j Xcs[n, j] * bcs[s, (k-1)*Kcs + j]
      thres_arr <- array(0.0, dim = c(n_out, N_obs, nth))
      for (k in seq_len(nth)) {
        tk <- matrix(X$Intercept[, k], nrow = n_out, ncol = N_obs)
        if (ord$Kcs > 0L) {
          bcs_k <- X$bcs[, ((k - 1L) * ord$Kcs + 1L):(k * ord$Kcs), drop = FALSE] # S x Kcs
          tk <- tk - (bcs_k %*% t(ord$Xcs))
        }
        thres_arr[, , k] <- tk
      }
      fam_o <- ir$family$name
      if (fam_o == "cumulative") {
        F_prev <- matrix(0.0, n_out, N_obs)
        for (k in seq_len(nth)) {
          Fk <- link_F(thres_arr[, , k] - eta_sn)
          ep_ord[, , k] <- Fk - F_prev
          F_prev <- Fk
        }
        ep_ord[, , nth + 1L] <- 1.0 - F_prev
      } else if (fam_o == "sratio") {
        surv <- matrix(1.0, n_out, N_obs)
        for (k in seq_len(nth)) {
          Fk <- link_F(thres_arr[, , k] - eta_sn)
          ep_ord[, , k] <- surv * Fk
          surv <- surv * (1.0 - Fk)
        }
        ep_ord[, , nth + 1L] <- surv
      } else if (fam_o == "cratio") {
        surv <- matrix(1.0, n_out, N_obs)
        for (k in seq_len(nth)) {
          Fk <- link_F(eta_sn - thres_arr[, , k])
          ep_ord[, , k] <- surv * (1.0 - Fk)
          surv <- surv * Fk
        }
        ep_ord[, , nth + 1L] <- surv
      } else if (fam_o == "acat") {
        # unnormalized p_k = prod_{j<k} F(mu - thres_j) * prod_{j>=k} (1 - F(mu - thres_j))
        q_arr <- array(0.0, dim = c(n_out, N_obs, nth))
        for (k in seq_len(nth)) q_arr[, , k] <- link_F(eta_sn - thres_arr[, , k])
        psum <- matrix(0.0, n_out, N_obs)
        for (k in seq_len(nth + 1L)) {
          pk <- matrix(1.0, n_out, N_obs)
          if (k > 1L) for (kk in seq_len(k - 1L)) pk <- pk * q_arr[, , kk]
          if (k <= nth) for (kk in seq.int(k, nth)) pk <- pk * (1.0 - q_arr[, , kk])
          ep_ord[, , k] <- pk
          psum <- psum + pk
        }
        for (k in seq_len(nth + 1L)) ep_ord[, , k] <- ep_ord[, , k] / psum
      }
      d_direct <- max(abs(ep_ord - ep_gpu))
    } else {
      ep_direct <- .g5_inv_link(ir$family$name, ir$family$link, eta)
      .g5_param_mat <- function(dp, gpar) {
        if (!is.null(dp)) {
          i_nm <- paste0("Intercept_", dp$name)
          b_nm <- paste0("b_", dp$name)
          int_v <- if (isTRUE(dp$has_intercept)) {
            if (!is.null(dp$const_int)) rep(as.numeric(dp$const_int), n_out) else X[[i_nm]][, 1L]
          } else numeric(n_out)
          eta_d <- if (dp$Kc > 0L) {
            sweep(dp$Xc %*% t(X[[b_nm]]), 2L, int_v, "+")
          } else {
            matrix(rep(int_v, each = ir$data$N), nrow = ir$data$N, ncol = n_out)
          }
          dp_slot <- if (!is.null(ir$dpar1) && identical(dp$name, ir$dpar1$name)) 1L else
                     if (!is.null(ir$dpar2) && identical(dp$name, ir$dpar2$name)) 2L else
                     if (!is.null(ir$dpar3) && identical(dp$name, ir$dpar3$name)) 3L else 0L
          if (dp_slot > 0L && !is.null(eta_re_dpar[[dp_slot]])) {
            eta_d <- eta_d + eta_re_dpar[[dp_slot]]
          }
          if (dp$link == "log") exp(eta_d)
          else if (dp$link == "logit") stats::plogis(eta_d)
          else if (dp$link == "logm1") exp(eta_d) + 1.0
          else eta_d
        } else {
          v <- if (!is.null(ir$constants) && !is.null(ir$constants[[gpar$name]])) {
            rep(as.numeric(ir$constants[[gpar$name]]), n_out)
          } else {
            X[[gpar$name]][, 1L]
          }
          matrix(rep(v, each = ir$data$N), nrow = ir$data$N, ncol = n_out)
        }
      }
      if (ir$family$name %in% c("binomial", "beta_binomial")) {
        ep_direct <- ep_direct * ir$data$trials
      } else if (identical(ir$family$name, "asym_laplace")) {
        sig_m <- .g5_param_mat(ir$dpar1, ir$global)
        q_m <- .g5_param_mat(ir$dpar2, ir$global2)
        ep_direct <- eta + sig_m * (1 - 2 * q_m) / (q_m * (1 - q_m))
      } else if (!is.null(ir$rate)) {
        ep_direct <- ep_direct * ir$rate$denom
      } else if (identical(ir$family$name, "lognormal")) {
        sig_m <- .g5_param_mat(ir$dpar1, ir$global)
        ep_direct <- exp(eta + 0.5 * sig_m^2)
      } else if (identical(ir$family$name, "hurdle_poisson")) {
        hu_m <- .g5_param_mat(ir$dpar1, ir$global)
        ep_direct <- (ep_direct / (1 - exp(-ep_direct))) * (1 - hu_m)
      } else if (identical(ir$family$name, "hurdle_negbinomial")) {
        sh_m <- .g5_param_mat(ir$dpar1, ir$global)
        hu_m <- .g5_param_mat(ir$dpar2, ir$global2)
        ep_direct <- (ep_direct / (1 - (sh_m / (ep_direct + sh_m))^sh_m)) * (1 - hu_m)
      } else if (identical(ir$family$name, "hurdle_gamma")) {
        hu_m <- .g5_param_mat(ir$dpar2, ir$global2)
        ep_direct <- ep_direct * (1 - hu_m)
      } else if (identical(ir$family$name, "hurdle_lognormal")) {
        sig_m <- .g5_param_mat(ir$dpar1, ir$global)
        hu_m <- .g5_param_mat(ir$dpar2, ir$global2)
        ep_direct <- exp(eta + 0.5 * sig_m^2) * (1 - hu_m)
      } else if (ir$family$name %in% c("zero_inflated_poisson",
                                       "zero_inflated_negbinomial",
                                       "zero_inflated_beta")) {
        zi_m <- if (identical(ir$family$name, "zero_inflated_poisson")) {
          .g5_param_mat(ir$dpar1, ir$global)
        } else {
          .g5_param_mat(ir$dpar2, ir$global2)
        }
        ep_direct <- ep_direct * (1 - zi_m)
      } else if (identical(ir$family$name, "zero_one_inflated_beta")) {
        zoi_m <- .g5_param_mat(ir$dpar2, ir$global2)
        coi_m <- .g5_param_mat(ir$dpar3, ir$global3)
        ep_direct <- zoi_m * coi_m + ep_direct * (1 - zoi_m)
      }
      if (!is.null(ir$cens_trunc) && isTRUE(ir$cens_trunc$has_trunc)) {
        lb_v <- ir$cens_trunc$lb
        ub_v <- ir$cens_trunc$ub
        if (identical(ir$family$name, "gaussian")) {
          sig_m <- .g5_param_mat(ir$dpar1, ir$global)
          zlb <- (lb_v - ep_direct) / sig_m
          zub <- (ub_v - ep_direct) / sig_m
          tz <- (stats::dnorm(zlb) - stats::dnorm(zub)) / (stats::pnorm(zub) - stats::pnorm(zlb))
          ep_direct <- ep_direct + tz * sig_m
        } else if (identical(ir$family$name, "poisson")) {
          # Mirror brms 2.23.0 posterior_epred_trunc_poisson /
          # posterior_epred_trunc_discrete: sums (lb + 1):ub / (ppois(ub) - ppois(lb)).
          ep_tr <- ep_direct
          for (ni in seq_len(ir$data$N)) {
            l_i <- max(-1L, as.integer(lb_v[ni]))
            u_i <- as.integer(min(ub_v[ni], 3 * max(ep_direct)))
            ys <- seq.int(l_i + 1L, u_i)
            lams <- ep_direct[ni, ]
            pm <- outer(lams, ys, function(l, k) stats::dpois(k, l))
            denom <- stats::ppois(u_i, lams) - stats::ppois(l_i, lams)
            ep_tr[ni, ] <- as.numeric((pm %*% ys) / denom)
          }
          ep_direct <- ep_tr
        }
      }
      d_direct <- max(abs(t(ep_direct) - ep_gpu))
    }
    chk("epred_direct", d_direct <= 1e-9,
        sprintf("max|epred_direct - epred_brms| = %.3e (tol 1e-9)", d_direct))
  }, error = function(e) {
    msg <- paste(conditionMessage(e), collapse = "\n")
    res$error <<- msg
    res$pass <<- FALSE
    cat(sprintf("  [FAIL] %-24s ERROR: %s\n", "model", msg))
    flush.console()
  })

  # ---------------------------------------------------------------------------
  # Part 2: epred STRUCTURE parity — inject GPU draws into a real Stan fit's
  # stanfit structure (NR-1 failures BLOCK this check only)
  # ---------------------------------------------------------------------------
  if (!is.null(fit_gpu) && !is.null(ir)) {
    tryCatch({
      d <- m$data_fn(seed_base, m$N_default)
      sc <- brms::stancode(m$formula, data = d, family = m$family,
                           prior = m$prior)
      sd <- brms::standata(m$formula, data = d, family = m$family,
                           prior = m$prior)
      stan_file <- file.path(stan_dir, paste0(m$name, ".stan"))
      writeLines(sc, stan_file)
      t <- t0()
      mod <- cmdstanr::cmdstan_model(stan_file)
      res$timings$stan_compile <- elapsed(t)
      cat(sprintf("  Stan model ready (%.0fs)\n",
                  res$timings$stan_compile))
      flush.console()

      t <- t0()
      sres <- .g2_sample_with_retry(mod, sd, seed_base,
                                    file.path(stan_dir,
                                              paste0(m$name, "_g5_sample")),
                                    n_chains = chains_n,
                                    warmup = warmup_n, draws = draws_n)
      res$timings$stan_sample <- elapsed(t)
      res$sample_tries <- sres$tries
      cat(sprintf("  Stan sampled (%d chain(s) ok after %d attempt(s), %.0fs)\n",
                  sres$n_chains, sres$tries, res$timings$stan_sample))
      flush.console()

      stanfit_stan <- brms::read_csv_as_stanfit(sres$csvs)
      stanfit_gpu <- brms::read_csv_as_stanfit(attr(fit_gpu, "brmscuda")$csv_files)

      # layout check: same variable set/order as a real Stan fit
      chk("stanfit_layout",
          identical(stanfit_stan@sim$fnames_oi, stanfit_gpu@sim$fnames_oi),
          sprintf("stan: %d var(s); gpu: %d var(s)",
                  length(stanfit_stan@sim$fnames_oi),
                  length(stanfit_gpu@sim$fnames_oi)))

      # inject GPU draws into the Stan stanfit structure (by variable name)
      stanfit_inj <- stanfit_stan
      for (c in seq_along(stanfit_inj@sim$samples)) {
        sg <- stanfit_gpu@sim$samples[[c]]
        ss <- stanfit_inj@sim$samples[[c]]
        for (nm in names(ss)) {
          if (nm %in% names(sg)) ss[[nm]] <- sg[[nm]]
        }
        stanfit_inj@sim$samples[[c]] <- ss
      }
      fit_inj <- suppressMessages(brms::brm(m$formula, data = d,
                                            family = m$family,
                                            prior = m$prior, empty = TRUE))
      fit_inj$fit <- stanfit_inj
      fit_inj <- brms::rename_pars(fit_inj)
      d_inj <- max(abs(brms::posterior_epred(fit_inj) -
                       brms::posterior_epred(fit_gpu)))
      chk("epred_injection", d_inj <= 1e-10,
          sprintf("max|epred_injected - epred_converted| = %.3e (tol 1e-10)",
                  d_inj))
    }, error = function(e) {
      msg <- paste(conditionMessage(e), collapse = "\n")
      if (grepl("Stan sampling failed after", msg, fixed = TRUE)) {
        res$blocked <<- TRUE
        res$pass <<- FALSE
        res$checks[["epred_injection"]] <<- list(
          ok = NA, blocked = TRUE, detail = "NR-1: Stan sampling failed")
        cat(sprintf("  [BLOCKED] %-24s %s\n", "epred_injection", msg))
      } else {
        res$error <<- msg
        res$pass <<- FALSE
        cat(sprintf("  [FAIL] %-24s ERROR: %s\n", "stan_injection", msg))
      }
      flush.console()
    })
  }
  res
}

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
cat(sprintf("G5 run: %d model(s), chains=%d, warmup=%d, draws=%d, seed=%d, force=%s\n",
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

cat("\n================ G5 SUMMARY ================\n")
for (r in all_res) {
  status <- if (r$pass) "PASS" else if (isTRUE(r$blocked)) "BLOCKED" else "FAIL"
  n_chk <- sum(!vapply(r$checks, function(c) isTRUE(c$blocked), logical(1)))
  n_ok <- sum(vapply(r$checks, function(c) isTRUE(c$ok), logical(1)))
  cat(sprintf("%-28s %s  (%d/%d checks)%s\n", r$name, status, n_ok, n_chk,
              if (!is.null(r$error)) paste0("  ERROR: ", r$error) else ""))
}
n_fail <- sum(vapply(all_res, function(r) !r$pass && !isTRUE(r$blocked),
                     logical(1)))
n_blocked <- sum(vapply(all_res, function(r) isTRUE(r$blocked), logical(1)))
cat("================================================\n")
if (n_fail == 0L && n_blocked == 0L) {
  cat("G5 ALL PASS\n")
} else if (n_fail == 0L) {
  cat(sprintf("G5 PASS for %d model(s); %d BLOCKED (NR-1 environment)\n",
              length(all_res) - n_blocked, n_blocked))
} else {
  cat(sprintf("G5 FAILURES: %d (blocked: %d)\n", n_fail, n_blocked))
}
quit(status = if (n_fail == 0L) 0L else 1L)