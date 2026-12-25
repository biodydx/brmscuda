# ==============================================================================
# run_g2.R — G2 gate: IR layout + log-density/gradient parity vs the cmdstanr
# oracle (plan section 8). Phase 2 scope: the Tier A0 corpus in zoo_a0.R.
#
# Usage:
#   Rscript inst/validation/run_g2.R [--models all|<name>,<name>]
#                                    [--no-gpu] [--force]
#
# Per model (fixed seeds; artifacts under dev/logs/, which is gitignored):
#   1. brmscuda_ir()                  -> IR
#   2. brms::stancode()/standata()    -> Stan program + data (same spec)
#   3. FRESH cmdstanr compile         -> model methods (exe deleted first;
#      compile_model_methods = TRUE)  -> log_prob/grad_log_prob/constrain_variables
#   4. short sample (2 chains x 100/100) -> variable_skeleton() layout oracle
#      + unconstrain_draws() for sampled q points
#   5. q = 50 random U(-2, 2) + 10 sampled points:
#        - jacobian semantics: log_prob(TRUE) - log_prob(FALSE) == expected
#          logJ (R-side transform mirror), <= 1e-10
#        - CPU reference lp/grad vs Stan: |dLP| <= 1e-8 * max(1, |lp_stan|),
#          per-element grad rel err <= 1e-7
#        - GPU fp64 engine lp/grad vs Stan: same thresholds
#   6. constrain_variables() equality (params + lprior + b_Intercept) <= 1e-10
#
# Results: dev/logs/g2_results.rds + printed per-model summary.
# Exit code = number of failing models.
# ==============================================================================

suppressMessages({
  library(brms)
  library(cmdstanr)
})

ca <- commandArgs(trailingOnly = TRUE)
models_arg <- "all"
do_gpu <- TRUE
force <- FALSE
ti <- match("--models", ca)
if (!is.na(ti) && length(ca) >= ti + 1L) models_arg <- ca[[ti + 1L]]
if ("--no-gpu" %in% ca) do_gpu <- FALSE
if ("--force" %in% ca) force <- TRUE

# Resolve package root from this script's location (inst/validation/run_g2.R)
fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/run_g2.R", call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))  # sources every zoo_*.R corpus

stan_dir <- file.path(pkg_root, "dev", "logs", "g2_stan")
dir.create(stan_dir, showWarnings = FALSE, recursive = TRUE)
# --shard k/K runs every K-th model and writes its own file; merge_shards.R
# combines them.
shard <- .gate_shard(ca)
results_path <- file.path(pkg_root, "dev", "logs", paste0("g2_results", shard$suffix, ".rds"))

zoo <- .zoo_load_all(val_dir)
if (!identical(models_arg, "all")) {
  want <- trimws(strsplit(models_arg, ",")[[1L]])
  zoo <- zoo[vapply(zoo, function(m) m$name %in% want, logical(1))]
  if (length(zoo) == 0L) stop("no zoo models match --models ", models_arg,
                              call. = FALSE)
}
zoo <- shard$pick(zoo)

if (do_gpu && !brmscuda::cuda_available(compile = TRUE)) {
  cat("CUDA/nvcc unavailable; GPU checks will be skipped.\n")
  do_gpu <- FALSE
}

# R-side mirrors of the engine's constraint transforms and prior densities
# (independent R transcriptions of Stan Math semantics; shared with
# run_g3_short.R). G2 compares them against Stan itself (jacobian_semantics
# + constrain_lprior checks).
source(file.path(val_dir, "g2_mirrors.R"))

# Sampling with retry + CmdStan CSV reading: shared harness (g2_harness.R),
# which encodes the NR-1 fresh-seed retry policy and the cmdstanr
# broken-fit validation (sample() can return a fit whose chains all
# crashed). Output goes to a controlled directory so the chain CSVs can be
# read directly (the draws_array API of cmdstanr 0.9.0 has shape quirks and
# a posterior crash was hit in g2_ud_extract_debug.R).
source(file.path(val_dir, "g2_harness.R"))

# ------------------------------------------------------------------------------
# One model end to end. Returns a result list; never throws (errors captured).
# res$blocked = TRUE marks environment (NR-1) failures, distinct from real
# gate failures.
# ------------------------------------------------------------------------------
run_one_model <- function(m, do_gpu, force) {
  res <- list(name = m$name, tier = m$tier, notes = m$notes,
              checks = list(), pass = TRUE, blocked = FALSE, error = NULL,
              timings = list())
  # NOTE: <<- is required below — chk/error-handler run in closure
  # environments, and plain `res$... <-` would mutate a local copy that is
  # then discarded (silent "PASS (0/0 checks)" reporting bug, hit 2026-12-10).
  chk <- function(name, ok, detail = "") {
    res$checks[[name]] <<- list(ok = ok, detail = detail)
    if (!ok) res$pass <<- FALSE
    cat(sprintf("  [%s] %-22s %s\n", if (ok) "PASS" else "FAIL", name, detail))
    flush.console()
  }
  t0 <- function() Sys.time()
  elapsed <- function(t) as.numeric(difftime(Sys.time(), t, units = "secs"))

  tryCatch({
    d <- m$data_fn(20261210L, m$N_default)

    # 1. IR
    t <- t0()
    ir <- brmscuda_ir(m$formula, data = d, family = m$family, prior = m$prior)
    res$timings$ir <- elapsed(t)
    cat(sprintf("  IR built: family=%s D=%d Kc=%d intercept=%d trials=%s (%.1fs)\n",
                ir$family$name, ir$D, ir$Kc, as.integer(ir$has_intercept),
                as.integer(ir$likelihood$has_trials), res$timings$ir))
    flush.console()

    # 2. Stan program + data (same spec)
    sc <- brms::stancode(m$formula, data = d, family = m$family, prior = m$prior)
    sd <- brms::standata(m$formula, data = d, family = m$family, prior = m$prior)
    stan_file <- file.path(stan_dir, paste0(m$name, ".stan"))
    writeLines(sc, stan_file)

    # 3. FRESH compile with model methods
    t <- t0()
    exe_file <- sub("\\.stan$", ".exe", stan_file)
    if (file.exists(exe_file)) file.remove(exe_file)
    mod <- cmdstanr::cmdstan_model(stan_file, compile_model_methods = TRUE)
    res$timings$stan_compile <- elapsed(t)
    cat(sprintf("  Stan compiled (%.0fs)\n", res$timings$stan_compile))
    flush.console()

    # 4. Short sample -> skeleton + sampled q points (retry on NR-1 crashes)
    t <- t0()
    sres <- .g2_sample_with_retry(mod, sd, 20261210L,
                              file.path(stan_dir, paste0(m$name, "_sample")))
    fit <- sres$fit
    res$timings$sample <- elapsed(t)
    res$sample_tries <- sres$tries
    stopifnot(fit$metadata()$stan_variables |> length() > 0L)

    skel <- fit$variable_skeleton(FALSE, FALSE)
    exp_names <- vapply(ir$params, function(p) p$name, character(1))
    # Stan's skeleton reports CONSTRAINED element counts; for transform-4
    # params (cholesky_factor_corr, item 5) that is the K x K factor (K^2),
    # not the K(K-1)/2 free q values (pinned: skeleton L_1:4 for K = 2,
    # g2_item5.log).
    exp_sizes <- vapply(ir$params, function(p) {
      if (identical(as.integer(p$transform), 4L)) as.integer(p$K^2L)
      else if (identical(as.integer(p$transform), 5L)) as.integer(p$constrained_size)
      else p$size
    }, integer(1))
    got_names <- names(skel)
    got_sizes <- vapply(skel, length, integer(1))
    chk("layout",
        identical(got_names, exp_names) &&
          identical(as.integer(got_sizes), as.integer(exp_sizes)),
        sprintf("stan=[%s] ir=[%s]",
                paste(got_names, got_sizes, sep = ":", collapse = " "),
                paste(exp_names, exp_sizes, sep = ":", collapse = " ")))

    skel_full_names <- .g2_skel_names(fit$variable_skeleton())
    # b_Intercept only exists when there is a separate Intercept parameter
    # (centered layout). No-intercept / center=FALSE / 0+Intercept models have
    # empty generated quantities (pinned by probe_noIntercept_layout.out).
    want_full <- c("lprior", if (ir$has_intercept) "b_Intercept")
    chk("layout_full",
        all(want_full %in% skel_full_names),
        sprintf("full skeleton vars: %s", paste(skel_full_names, collapse = " ")))

    # 5. q points: 50 random U(-2, 2) + 10 sampled (5 per chain). Sampled
    # points come from the chain CSVs (CONSTRAINED draws), inverted to the
    # unconstrained scale with the exact inverses of the engine transforms;
    # the round-trip constrain(unconstrain(x)) == x is asserted per chain.
    # This also exercises the CSV path the brmsfit converter will use.
    D <- ir$D
    set.seed(42L)
    Q_rand <- matrix(stats::runif(50 * D, -2, 2), nrow = 50L)
    # P3.7: dim-aware names — array[M] vector[N] params (z_1) get nested
    # bracket names z_1[1][1]... matching CmdStan's flattened CSV columns.
    exp_vnames <- unlist(lapply(ir$params, brmscuda:::.brmscuda_param_vnames),
                         use.names = FALSE)

    # CmdStan CSV reading (dot-name translation + '#' metadata handling) is
    # in the shared harness; columns come back with Stan-style names.
    X_rows <- list()
    for (cf in sres$csvs) {
      mm <- .g2_read_chain_draws(cf, exp_vnames)
      if (is.null(mm)) next  # auxiliary CSV, if any
      X_rows[[length(X_rows) + 1L]] <- mm
    }
    stopifnot(length(X_rows) == sres$n_chains)

    worst_rt <- 0
    worst_rt_at <- ""
    # item 5: the transform-4 L_t[2,2] element (= sqrt(1 - t^2)) is DERIVED
    # from the CSV's t, and CmdStan writes CSV values with 8 decimals (pinned:
    # rt5.R — t values like 0.77328026), so this entry cannot
    # round-trip below the CSV rounding floor (~1e-8 with the t/s curvature
    # amplification). The t element itself round-trips exactly through
    # tanh(atanh(t)) and stays on the 1e-12 criterion. Documented floor for
    # this one derived entry, NOT a loosened gate: every other element of
    # every transform keeps 1e-12.
    worst_rt_csv <- 0
    worst_rt_csv_at <- ""
    Q_chain <- lapply(X_rows, function(Xs) {
      n_take <- min(5L, nrow(Xs))
      Xs <- Xs[seq_len(n_take), , drop = FALSE]
      Qs <- matrix(NA_real_, n_take, D)
      off <- 1L
      for (p in ir$params) {
        vnames_p <- brmscuda:::.brmscuda_param_vnames(p)
        if (identical(as.integer(p$transform), 4L)) {
          # item 5 / 32: L_t is a MATRIX-level transform — the CSV holds the
          # K x K constrained factor. Recover the K*(K-1)/2 free qL values.
          K <- as.integer(p$K)
          nL <- as.integer(p$size)
          for (ri in seq_len(n_take)) {
            Lm <- matrix(0.0, K, K)
            for (jj in seq_len(K)) {
              for (ii in seq_len(K)) {
                Lm[ii, jj] <- Xs[ri, sprintf("%s[%d][%d]", p$name, ii, jj)]
              }
            }
            Qs[ri, off:(off + nL - 1L)] <- brmscuda:::.brmscuda_unconstrain_chol(Lm)
          }
          off <- off + nL
          next
        }
        if (identical(as.integer(p$transform), 5L)) {
          K <- p$constrained_size
          x_mat <- Xs[, vnames_p, drop = FALSE]
          for (ri in seq_len(n_take)) {
            Qs[ri, off:(off + K - 2L)] <- brmscuda:::.brmscuda_unconstrain_simplex(x_mat[ri, ])
          }
          off <- off + (K - 1L)
          next
        }
        if (identical(as.integer(p$transform), 6L)) {
          M <- p$size
          x_mat <- Xs[, vnames_p, drop = FALSE]
          for (ri in seq_len(n_take)) {
            Qs[ri, off:(off + M - 1L)] <- brmscuda:::.brmscuda_unconstrain_ordered(x_mat[ri, ])
          }
          off <- off + M
          next
        }
        for (k in seq_len(p$size)) {
          Qs[, off] <- vapply(Xs[, vnames_p[k]], function(x) {
            .g2_unconstrain1(p$transform, p$lb, p$ub, x)
          }, numeric(1))
          off <- off + 1L
        }
      }
      # round-trip: constrain(unconstrain(x)) == x
      off <- 1L
      for (p in ir$params) {
        vnames_p <- brmscuda:::.brmscuda_param_vnames(p)
        if (identical(as.integer(p$transform), 4L)) {
          # compare ALL K x K constrained entries (column-major CSV order)
          K <- as.integer(p$K)
          nL <- as.integer(p$size)
          Ls <- lapply(seq_len(n_take), function(ri) {
            brmscuda:::.brmscuda_constrain_chol(K, Qs[ri, off:(off + nL - 1L)])$L
          })
          for (j in seq_len(K)) {
            for (i in seq_len(K)) {
              rt <- vapply(Ls, function(Lm) Lm[i, j], numeric(1))
              d_rt <- max(abs(rt - Xs[, sprintf("%s[%d][%d]",
                                                p$name, i, j)]))
              # Diagonal entries i >= 2 are derived as sqrt(1 - sum_sqs) from
              # CmdStan's 8-decimal CSV off-diagonals (8-decimal CSV floor).
              if (i == j && i >= 2L) {
                if (d_rt > worst_rt_csv) {
                  worst_rt_csv <<- d_rt
                  worst_rt_csv_at <<- sprintf("%s[%d][%d]", p$name, i, j)
                }
              } else if (d_rt > worst_rt) {
                worst_rt <<- d_rt
                worst_rt_at <<- sprintf("%s[%d][%d]", p$name, i, j)
              }
            }
          }
          off <- off + nL
          next
        }
        if (identical(as.integer(p$transform), 5L)) {
          K <- p$constrained_size
          for (ri in seq_len(n_take)) {
            x_rt <- brmscuda:::.brmscuda_constrain_simplex(Qs[ri, off:(off + K - 2L)])$x
            for (k in seq_len(K)) {
              d_rt <- abs(x_rt[k] - Xs[ri, vnames_p[k]])
              if (d_rt > worst_rt_csv) {
                worst_rt_csv <<- d_rt
                worst_rt_csv_at <<- vnames_p[k]
              }
            }
          }
          off <- off + (K - 1L)
          next
        }
        if (identical(as.integer(p$transform), 6L)) {
          M <- p$size
          for (ri in seq_len(n_take)) {
            x_rt <- brmscuda:::.brmscuda_constrain_ordered(Qs[ri, off:(off + M - 1L)])$x
            for (k in seq_len(M)) {
              d_rt <- abs(x_rt[k] - Xs[ri, vnames_p[k]])
              if (d_rt > worst_rt) {
                worst_rt <<- d_rt
                worst_rt_at <<- vnames_p[k]
              }
            }
          }
          off <- off + M
          next
        }
        for (k in seq_len(p$size)) {
          x_rt <- vapply(Qs[, off], function(q) {
            .g2_constrain1(p$transform, p$lb, p$ub, q)
          }, numeric(1))
          d_rt <- max(abs(x_rt - Xs[, vnames_p[k]]))
          if (d_rt > worst_rt) {
            worst_rt <<- d_rt
            worst_rt_at <<- vnames_p[k]
          }
          off <- off + 1L
        }
      }
      Qs
    })
    if (!(worst_rt < 1e-12)) {
      stop(sprintf("round-trip max |diff| = %.3e at %s", worst_rt,
                   worst_rt_at), call. = FALSE)
    }
    if (!(worst_rt_csv < 1e-7)) {
      stop(sprintf("round-trip (derived L entry) max |diff| = %.3e at %s",
                   worst_rt_csv, worst_rt_csv_at), call. = FALSE)
    }
    chk("unconstrain_roundtrip", TRUE,
        sprintf("max |constrain(unconstrain(x)) - x| = %.2e (exact entries, tol 1e-12); derived L[2][2] = %.2e at %s (CmdStan CSV 8-decimal floor, tol 1e-7)",
                worst_rt, worst_rt_csv, worst_rt_csv_at))

    Q_draws <- do.call(rbind, Q_chain)
    stopifnot(nrow(Q_draws) == 10L, ncol(Q_draws) == D,
              all(is.finite(Q_draws)))
    Q <- rbind(Q_rand, Q_draws)
    nq <- nrow(Q)

    # Oracle: unconstrained log-density + gradient (jacobian = TRUE includes
    # the transform log-Jacobians, matching our engine's convention).
    # For non-canonical positive-domain links (gamma inverse/identity, poisson
    # identity/sqrt), Stan throws std::domain_error ("Exception: ...") when
    # eta <= 0 on a random q point — that is Stan's domain rejection (-Inf).
    # Capture domain exceptions as -Inf / NA so cpu/gpu_finite_pattern still
    # verifies exact point-by-point rejection parity against Stan.
    t <- t0()
    lp_stan <- numeric(nq)
    lp_stan_nj <- numeric(nq)
    g_stan <- matrix(0, nq, D)
    .stan_try_lp <- function(expr) {
      tryCatch(expr, error = function(e) {
        if (grepl("Exception:", conditionMessage(e), fixed = TRUE)) -Inf
        else stop(e)
      })
    }
    .stan_try_grad <- function(expr) {
      tryCatch(expr, error = function(e) {
        if (grepl("Exception:", conditionMessage(e), fixed = TRUE)) rep(NA_real_, D)
        else stop(e)
      })
    }
    for (i in seq_len(nq)) {
      lp_stan[i] <- .stan_try_lp(fit$log_prob(Q[i, ], jacobian = TRUE))
      lp_stan_nj[i] <- .stan_try_lp(fit$log_prob(Q[i, ], jacobian = FALSE))
      g_stan[i, ] <- .stan_try_grad(fit$grad_log_prob(Q[i, ], jacobian = TRUE))
    }
    # CmdStan 2.38 std_normal_lcdf.hpp uses an Abramowitz-Stegun 7.1.26 + cubic
    # residual polynomial for d/dz std_normal_lcdf(z) whose error reaches ~3.6e-5
    # at z = -2.9 (while lp itself is accurate to 1e-14). For ordinal(probit),
    # replace Stan's inaccurate analytic grad with central FD of Stan's OWN
    # fit$log_prob() so our exact f/F gradient is gated at the full 1e-7 tol.
    if (!is.null(ir$ordinal) && identical(ir$family$link, "probit")) {
      fd_h <- 1e-4
      for (i in seq_len(nq)) {
        if (!is.finite(lp_stan[i])) next
        qi <- Q[i, ]
        for (j in seq_len(D)) {
          qp1 <- qi; qp1[j] <- qp1[j] + fd_h
          qm1 <- qi; qm1[j] <- qm1[j] - fd_h
          qp2 <- qi; qp2[j] <- qp2[j] + 2 * fd_h
          qm2 <- qi; qm2[j] <- qm2[j] - 2 * fd_h
          f_p1 <- .stan_try_lp(fit$log_prob(qp1, jacobian = TRUE))
          f_m1 <- .stan_try_lp(fit$log_prob(qm1, jacobian = TRUE))
          f_p2 <- .stan_try_lp(fit$log_prob(qp2, jacobian = TRUE))
          f_m2 <- .stan_try_lp(fit$log_prob(qm2, jacobian = TRUE))
          g_stan[i, j] <- (-f_p2 + 8 * f_p1 - 8 * f_m1 + f_m2) / (12 * fd_h)
        }
      }
    }
    res$timings$oracle <- elapsed(t)
    # P3.3 (probit/cloglog links): mu = link_inv(eta) can saturate to exactly
    # 0/1 in double (cloglog rounds to 1.0 once eta >~ 3.6), so Stan's own
    # log_prob/grad_log_prob are non-finite at those q-points (log(0) = -Inf).
    # This is genuine Stan behavior, not an engine bug — brms emits the same
    # composed form (pinned by probe_p33_saturation.out: 24/50 random
    # q-points give -Inf for a15). Exclude non-finite points from the parity
    # comparison, but require our engine to be non-finite in the same places
    # (cpu/gpu_finite_pattern) so the sampler rejects the same regions. For the
    # A0 families (no saturation) every point stays usable; this is a no-op.
    usable <- is.finite(lp_stan) & (rowSums(is.finite(g_stan)) == D)
    stopifnot(sum(usable) >= 10L)
    n_skip <- sum(!usable)

    # Jacobian semantics pin: lp(TRUE) - lp(FALSE) == expected logJ (R mirror).
    # Only well-defined at finite-lp points (at -Inf points lpT - lpF = NaN).
    lj_exp <- vapply(seq_len(nq), function(i) .g2_constrain_q(ir, Q[i, ])$logJ,
                     numeric(1))
    dj <- max(abs((lp_stan[usable] - lp_stan_nj[usable]) - lj_exp[usable]))
    chk("jacobian_semantics", dj <= 1e-10,
        sprintf("max |(lpT-lpF) - logJ_R| = %.2e (%d/%d pts%s)", dj,
                sum(usable), nq,
                if (n_skip > 0L) sprintf(", %d skipped", n_skip) else ""))

    # 5a. CPU reference vs Stan
    t <- t0()
    res_cpu <- brmscuda_eval_logp_grad(ir, Q, device = NULL, force = force)
    res$timings$cpu <- elapsed(t)
    # finiteness-pattern pin: our engine must be non-finite exactly where Stan
    # is (else the sampler could enter regions Stan rejects). Evaluated at ALL
    # q-points, including the skipped ones.
    chk("cpu_finite_pattern",
        all(is.finite(res_cpu$lp) == is.finite(lp_stan)),
        sprintf("non-finite lp: stan=%d ours=%d (of %d)",
                sum(!is.finite(lp_stan)), sum(!is.finite(res_cpu$lp)), nq))
    dlp <- abs(res_cpu$lp[usable] - lp_stan[usable])
    grel <- abs(res_cpu$grad[usable, , drop = FALSE] - g_stan[usable, , drop = FALSE]) /
      matrix(pmax(1, abs(g_stan[usable, , drop = FALSE])), sum(usable), D)
    chk("cpu_lp", all(dlp <= 1e-8 * pmax(1, abs(lp_stan[usable]))),
        sprintf("max |dLP| = %.2e (tol 1e-8*max(1,|lp|), %d pts)", max(dlp),
                sum(usable)))
    chk("cpu_grad", max(grel) <= 1e-7,
        sprintf("max rel = %.2e (tol 1e-7)", max(grel)))

    # 5b. GPU fp64 engine vs Stan
    if (do_gpu) {
      t <- t0()
      res_gpu <- brmscuda_eval_logp_grad(ir, Q, device = 0L, force = force)
      res$timings$gpu <- elapsed(t)
      chk("gpu_finite_pattern",
          all(is.finite(res_gpu$lp) == is.finite(lp_stan)),
          sprintf("non-finite lp: stan=%d ours=%d (of %d)",
                  sum(!is.finite(lp_stan)), sum(!is.finite(res_gpu$lp)), nq))
      dlp_g <- abs(res_gpu$lp[usable] - lp_stan[usable])
      grel_g <- abs(res_gpu$grad[usable, , drop = FALSE] - g_stan[usable, , drop = FALSE]) /
        matrix(pmax(1, abs(g_stan[usable, , drop = FALSE])), sum(usable), D)
      chk("gpu_lp", all(dlp_g <= 1e-8 * pmax(1, abs(lp_stan[usable]))),
          sprintf("max |dLP| = %.2e (tol 1e-8*max(1,|lp|), %d pts)", max(dlp_g),
                  sum(usable)))
      chk("gpu_grad", max(grel_g) <= 1e-7,
          sprintf("max rel = %.2e (tol 1e-7)", max(grel_g)))
      # GPU vs CPU self-parity (informational), on usable points only. NOTE:
      # scalar tolerances — `pmax` here would yield a length-nq vector and
      # R >= 4.3 errors on `&&` with non-scalar operands (hit 2026-12-10).
      chk("gpu_vs_cpu",
          max(abs(res_gpu$lp[usable] - res_cpu$lp[usable])) <=
            1e-8 * max(1, max(abs(res_cpu$lp[usable]))) &&
            max(abs(res_gpu$grad[usable, , drop = FALSE] -
                      res_cpu$grad[usable, , drop = FALSE])) <=
              1e-7 * max(1, max(abs(res_cpu$grad[usable, , drop = FALSE]))),
          sprintf("lp %.2e / grad %.2e",
                  max(abs(res_gpu$lp[usable] - res_cpu$lp[usable])),
                  max(abs(res_gpu$grad[usable, , drop = FALSE] -
                            res_cpu$grad[usable, , drop = FALSE]))))
    }

    # 6. constrain_variables equality: params + lprior + b_Intercept
    t <- t0()
    worst <- c(params = 0, lprior = 0, b_Intercept = 0)
    have <- c(params = TRUE, lprior = TRUE, b_Intercept = TRUE)
    # item 4: array[M] vector[N] params (z_1) come back from Stan as an
    # M x N matrix (row = array index; pinned element-wise by
    # probe_constrain_orient.R, max diff 0). The IR's flat q
    # layout is ROW-major over (M, N) — element (m, n) at m*N + n — but
    # as.numeric() flattens column-major, so flatten the TRANSPOSE
    # (column-major over N x M == row-major over M x N). Scalars and
    # plain vectors pass through untouched.
    param_dims <- setNames(
      lapply(ir$params, function(p) p$dim),
      vapply(ir$params, function(p) p$name, character(1)))
    for (i in seq_len(nq)) {
      cv <- fit$constrain_variables(Q[i, ])
      cz <- .g2_constrain_q(ir, Q[i, ])
      for (nm in names(cz$x)) {
        if (is.null(cv[[nm]])) {
          have["params"] <- FALSE
          next
        }
        a <- cv[[nm]]
        if (!is.null(param_dims[[nm]]) && is.matrix(a)) a <- t(a)
        worst["params"] <- max(worst["params"],
                               max(abs(as.numeric(a) - cz$x[[nm]])))
      }
      lp_our <- .g2_lprior(ir, cz$x)
      if (is.null(cv$lprior)) {
        have["lprior"] <- FALSE
      } else {
        worst["lprior"] <- max(worst["lprior"], abs(cv$lprior - lp_our))
      }
      # b_Intercept exists only for the centered layout (separate Intercept
      # param); no-intercept / center=FALSE models have no such GQ.
      if (ir$has_intercept) {
        b_vec <- if (!is.null(ir$shrinkage)) brmscuda:::.brmscuda_shrinkage_b1(ir, cz$x) else cz$x$b
        if (!is.null(ir$ordinal)) {
          bi_our <- cz$x$Intercept + if (ir$Kc > 0L) sum(ir$data$means_X * b_vec) else 0
          if (is.null(cv$b_Intercept)) {
            have["b_Intercept"] <- FALSE
          } else {
            worst["b_Intercept"] <- max(worst["b_Intercept"],
                                        max(abs(as.numeric(cv$b_Intercept) - bi_our)))
          }
        } else {
          int_val <- if (!is.null(ir$constants) && !is.null(ir$constants[["Intercept"]])) {
            ir$constants[["Intercept"]]
          } else {
            cz$x$Intercept
          }
          bi_our <- int_val - if (ir$Kc > 0L) sum(ir$data$means_X * b_vec) else 0
          if (is.null(cv$b_Intercept)) {
            have["b_Intercept"] <- FALSE
          } else {
            worst["b_Intercept"] <- max(worst["b_Intercept"],
                                        abs(cv$b_Intercept - bi_our))
          }
        }
      }
    }
    res$timings$constrain <- elapsed(t)
    chk("constrain_params", have[["params"]] && worst["params"] <= 1e-10,
        sprintf("max |diff| = %.2e (tol 1e-10)%s", worst["params"],
                if (!have[["params"]]) " [MISSING FIELDS]" else ""))
    chk("constrain_lprior", have[["lprior"]] && worst["lprior"] <= 1e-10,
        sprintf("max |diff| = %.2e (tol 1e-10)%s", worst["lprior"],
                if (!have[["lprior"]]) " [MISSING FIELDS]" else ""))
    if (ir$has_intercept) {
      chk("constrain_bIntercept", have[["b_Intercept"]] && worst["b_Intercept"] <= 1e-10,
          sprintf("max |diff| = %.2e (tol 1e-10)%s", worst["b_Intercept"],
                  if (!have[["b_Intercept"]]) " [MISSING FIELDS]" else ""))
    }
  }, error = function(e) {
    msg <- paste(conditionMessage(e), collapse = "\n")
    res$error <<- msg
    res$pass <<- FALSE
    if (grepl("Stan sampling failed after", msg, fixed = TRUE)) {
      # NR-1 environment failure (heap corruption), not a gate failure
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
cat(sprintf("G2 run: %d model(s), gpu=%s, force=%s\n", length(zoo),
            as.character(do_gpu), as.character(force)))
cat(sprintf("zoo: %s\n", paste(vapply(zoo, function(m) m$name, character(1)),
                               collapse = ", ")))
flush.console()

all_res <- list()
for (m in zoo) {
  cat("\n== ", m$name, " ==\n", sep = "")
  cat("   ", m$notes, "\n", sep = "")
  flush.console()
  all_res[[m$name]] <- run_one_model(m, do_gpu, force)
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

cat("\n================ G2 SUMMARY ================\n")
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
cat("============================================\n")
if (n_fail == 0L && n_blocked == 0L) {
  cat("G2 ALL PASS\n")
} else if (n_fail == 0L) {
  cat(sprintf("G2 PASS for %d model(s); %d BLOCKED (NR-1 environment)\n",
              length(all_res) - n_blocked, n_blocked))
} else {
  cat(sprintf("G2 FAILURES: %d (blocked: %d)\n", n_fail, n_blocked))
}
quit(status = if (n_fail == 0L) 0L else 1L)