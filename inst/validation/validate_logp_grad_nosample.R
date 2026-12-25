# ==============================================================================
# validate_logp_grad_nosample.R — sampling-free logp/grad + constrain parity
# validator (NR-1 workaround).
#
# WHY: NR-1 (heap corruption 0xC0000374, see g2_harness.R) crashes Stan MCMC
# sampling for some fixed-effect models at some seeds (zoo a05/a06 and, on
# 2026-12-10, a14/a15/a16), which blocks run_g2.R / run_g3_short.R / run_g5.R
# because they all need a successful sample-fit. But cmdstanr's optimize() is
# NOT an MCMC trajectory: it returns a model-methods fit
# (log_prob / grad_log_prob / constrain_variables) in <1s WITHOUT tripping
# NR-1. This validator uses that fit as the Stan oracle to check feature-loop
# step 5 (logp/grad parity) and step 6 (constrain parity) at random q-points,
# with NO sampling.
#
# REQUIRES: the model compiled with compile_model_methods=TRUE (the script
# forces a fresh compile; a reused exe reports "pre-compiled" and cannot run
# model methods).
#
# q-point design mirrors run_g2.R step 5 (50 random U(-2,2), set.seed(42)),
# minus the 10 sampled points. The usable-mask / finiteness-pattern handling
# for saturating links (probit/cloglog) mirrors run_g2.R exactly.
#
# Usage:
#   Rscript inst/validation/validate_logp_grad_nosample.R
#         [--models all|<name>,<name>] [--force]
#
# Exit code = number of failing models.
# ==============================================================================

suppressMessages({
  library(brms)
  library(cmdstanr)
})

ca <- commandArgs(trailingOnly = TRUE)
models_arg <- "a14_bernoulli_probit,a15_bernoulli_cloglog,a16_binomial_probit"
force <- FALSE
ti <- match("--models", ca)
if (!is.na(ti) && length(ca) >= ti + 1L) models_arg <- ca[[ti + 1L]]
if ("--force" %in% ca) force <- TRUE

# Resolve package root from this script's location (inst/validation/<this>.R)
fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/validate_logp_grad_nosample.R",
                           call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))  # sources every zoo_*.R corpus
source(file.path(val_dir, "g2_mirrors.R"))

stan_dir <- file.path(pkg_root, "dev", "logs", "g2_stan")
dir.create(stan_dir, showWarnings = FALSE, recursive = TRUE)

zoo <- .zoo_load_all(val_dir)
if (!identical(models_arg, "all")) {
  want <- trimws(strsplit(models_arg, ",")[[1L]])
  zoo <- zoo[vapply(zoo, function(m) m$name %in% want, logical(1))]
  if (length(zoo) == 0L) stop("no zoo models match ", models_arg, call. = FALSE)
}

do_gpu <- TRUE
if (!brmscuda::cuda_available(compile = TRUE)) {
  cat("CUDA/nvcc unavailable; GPU checks will be skipped.\n")
  do_gpu <- FALSE
}

# ------------------------------------------------------------------------------
# One model end to end (sampling-free). Returns a result list; never throws.
# ------------------------------------------------------------------------------
run_one_model <- function(m, do_gpu, force) {
  res <- list(name = m$name, tier = m$tier, notes = m$notes,
              checks = list(), pass = TRUE, error = NULL)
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
    d <- m$data_fn(20261210L, m$N_default)

    # 1. IR
    ir <- brmscuda_ir(m$formula, data = d, family = m$family, prior = m$prior)
    cat(sprintf("  IR built: family=%s link=%s D=%d Kc=%d intercept=%d trials=%s\n",
                ir$family$name, ir$family$link, ir$D, ir$Kc,
                as.integer(ir$has_intercept),
                as.integer(ir$likelihood$has_trials)))
    flush.console()

    # 2. Stan program + FRESH model-methods compile (force: delete exe so the
    #    methods interface is rebuilt; a reused exe is "pre-compiled" and
    #    cannot run model methods).
    sc <- brms::stancode(m$formula, data = d, family = m$family, prior = m$prior)
    sd <- brms::standata(m$formula, data = d, family = m$family, prior = m$prior)
    stan_file <- file.path(stan_dir, paste0(m$name, ".stan"))
    writeLines(sc, stan_file)
    exe_file <- sub("\\.stan$", ".exe", stan_file)
    if (file.exists(exe_file)) file.remove(exe_file)
    t <- t0()
    mod <- cmdstanr::cmdstan_model(stan_file, compile_model_methods = TRUE)
    res$timings <- list(stan_compile = elapsed(t))
    cat(sprintf("  Stan compiled w/ model methods (%.0fs)\n",
                res$timings$stan_compile))
    flush.console()

    # 3. optimize() -> model-methods fit (NOT MCMC; sidesteps NR-1). The fit
    #    exposes log_prob/grad_log_prob/constrain_variables.
    t <- t0()
    opt <- mod$optimize(data = sd, seed = 1L, refresh = 0L)
    res$timings$optimize <- elapsed(t)
    cat(sprintf("  optimize fit ready (%.1fs)\n", res$timings$optimize))
    flush.console()

    # 4. q points: 50 random U(-2,2) (set.seed(42), same as run_g2.R).
    D <- ir$D
    set.seed(42L)
    Q <- matrix(stats::runif(50 * D, -2, 2), nrow = 50L)
    nq <- nrow(Q)

    # 5. Stan oracle via the optimize-fit model methods (jacobian = TRUE
    #    includes transform log-Jacobians, matching our engine's convention).
    t <- t0()
    lp_stan <- numeric(nq)
    lp_stan_nj <- numeric(nq)
    g_stan <- matrix(0, nq, D)
    for (i in seq_len(nq)) {
      lp_stan[i] <- opt$log_prob(Q[i, ], jacobian = TRUE)
      lp_stan_nj[i] <- opt$log_prob(Q[i, ], jacobian = FALSE)
      g_stan[i, ] <- opt$grad_log_prob(Q[i, ], jacobian = TRUE)
    }
    res$timings$oracle <- elapsed(t)

    # usable mask (saturating probit/cloglog links) — mirrors run_g2.R.
    usable <- is.finite(lp_stan) & (rowSums(is.finite(g_stan)) == D)
    stopifnot(sum(usable) >= 10L)
    n_skip <- sum(!usable)
    cat(sprintf("  oracle: %d/%d q-points usable (%d non-finite, mu saturation)\n",
                sum(usable), nq, n_skip))
    flush.console()

    # Jacobian semantics pin (finite-lp points only).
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

    # 6. constrain_variables parity (params + lprior + b_Intercept)
    t <- t0()
    worst <- c(params = 0, lprior = 0, b_Intercept = 0)
    # item 4 (same fix as run_g2.R): array[M] vector[N] params come back
    # from Stan as an M x N matrix (row = array index); the IR flat layout
    # is row-major over (M, N), so flatten the TRANSPOSE.
    param_dims <- setNames(
      lapply(ir$params, function(p) p$dim),
      vapply(ir$params, function(p) p$name, character(1)))
    for (i in seq_len(nq)) {
      cv <- opt$constrain_variables(Q[i, ])
      cz <- .g2_constrain_q(ir, Q[i, ])
      for (nm in names(cz$x)) {
        if (is.null(cv[[nm]])) { worst["params"] <- Inf; next }
        a <- cv[[nm]]
        if (!is.null(param_dims[[nm]]) && is.matrix(a)) a <- t(a)
        worst["params"] <- max(worst["params"],
                               max(abs(as.numeric(a) - cz$x[[nm]])))
      }
      lp_our <- .g2_lprior(ir, cz$x)
      if (!is.null(cv$lprior))
        worst["lprior"] <- max(worst["lprior"], abs(cv$lprior - lp_our))
      if (ir$has_intercept) {
        bi_our <- cz$x$Intercept - sum(ir$data$means_X * cz$x$b)
        if (!is.null(cv$b_Intercept))
          worst["b_Intercept"] <- max(worst["b_Intercept"],
                                      abs(cv$b_Intercept - bi_our))
      }
    }
    res$timings$constrain <- elapsed(t)
    chk("constrain_params", worst["params"] <= 1e-10,
        sprintf("max |diff| = %.2e (tol 1e-10)", worst["params"]))
    chk("constrain_lprior", worst["lprior"] <= 1e-10,
        sprintf("max |diff| = %.2e (tol 1e-10)", worst["lprior"]))
    if (ir$has_intercept)
      chk("constrain_bIntercept", worst["b_Intercept"] <= 1e-10,
          sprintf("max |diff| = %.2e (tol 1e-10)", worst["b_Intercept"]))
  }, error = function(e) {
    msg <- paste(conditionMessage(e), collapse = "\n")
    res$error <<- msg
    res$pass <<- FALSE
    cat(sprintf("  [FAIL] %-22s ERROR: %s\n", "model", msg))
    flush.console()
  })
  res
}

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
cat(sprintf("logp/grad (sampling-free) run: %d model(s), gpu=%s, force=%s\n",
            length(zoo), as.character(do_gpu), as.character(force)))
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

cat("\n================ SAMPLING-FREE SUMMARY ================\n")
for (r in all_res) {
  status <- if (r$pass) "PASS" else "FAIL"
  n_chk <- length(r$checks)
  n_ok <- sum(vapply(r$checks, function(c) c$ok, logical(1)))
  cat(sprintf("%-28s %s  (%d/%d checks)%s\n", r$name, status, n_ok, n_chk,
              if (!is.null(r$error)) paste0("  ERROR: ", r$error) else ""))
}
n_fail <- sum(vapply(all_res, function(r) !r$pass, logical(1)))
cat("=========================================================\n")
if (n_fail == 0L) {
  cat("SAMPLING-FREE ALL PASS\n")
} else {
  cat(sprintf("SAMPLING-FREE FAILURES: %d\n", n_fail))
}
quit(status = if (n_fail == 0L) 0L else 1L)