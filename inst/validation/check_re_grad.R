# ==============================================================================
# check_re_grad.R — stage-4 check (P3.7): finite-difference gradient test for
# the RE codegen (index gather + std_normal model term + sd prior) on EVERY
# RE zoo model (item 2: gaussian + bernoulli/poisson/binomial (1|g)).
#
# The engine's analytic grad must match central differences of its own lp:
#   fd[i, d] = (lp(q + h e_d) - lp(q - h e_d)) / (2h)
# with h = 1e-5. Expected FD error: O(h^2 * f''') + O(eps * |lp| / h). For
# |lp| ~ hundreds the second term is ~1e-8, so the 1e-5 relative tolerance
# (against max(1, |analytic|)) sits far above the noise floor. RE models with
# an LB-transformed sd reach |lp| ~ 1e10 at extreme q (sd = exp(q) blowup x
# large z, poisson exp(eta)), where FD CANNOT resolve below ~eps*|lp|/h — so
# the tolerance also carries that documented noise term (10x safety; 20x for
# the cpu-vs-gpu FD comparison, which stacks two noisy estimates). Points
# inside the floor are unresolvable BY CONSTRUCTION, not engine failures.
#
# Both evaluators are checked: the CPU reference (device = NULL) and the GPU
# fp64 engine (device = 0, when CUDA is available), plus CPU/GPU self-parity
# at the G2 conventions (1e-8 lp / 1e-7 grad).
#
# Structured q-points are built from each model's OWN ir$params layout (slots
# located by parameter name), so gaussian (with sigma) and the non-gaussian
# families (without sigma) share one check.
#
# Usage (container): Rscript inst/validation/check_re_grad.R
# Exit status: 0 = pass, 1 = fail or error.
# ==============================================================================

suppressMessages(library(brms))

fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/check_re_grad.R",
                           call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))

n_fail <- 0L
ok <- function(label, cond, detail = "") {
  if (isTRUE(cond)) {
    cat(sprintf("  [PASS] %s %s\n", label, detail))
  } else {
    cat(sprintf("  [FAIL] %s %s\n", label, detail))
    n_fail <<- n_fail + 1L
  }
  flush.console()
}

# ---- all RE zoo models --------------------------------------------------------
zoo <- .zoo_load_all(val_dir)
re_models <- zoo[vapply(zoo, function(z) identical(z$tier, "RE"),
                        logical(1))]
stopifnot(length(re_models) >= 1L)
cat(sprintf("RE models: %s\n",
            paste(vapply(re_models, function(m) m$name, character(1)),
                  collapse = ", ")))
flush.console()

check_model <- function(m) {
  d <- m$data_fn(20261210L, m$N_default)
  ir <- brmscuda::brmscuda_ir(m$formula, data = d, family = m$family,
                              prior = m$prior)
  D <- ir$D
  cat(sprintf("\n==== %s: D=%d N=%d N_1=%d family=%s ====\n", m$name, D,
              nrow(d), ir$re$N_1, ir$family$name))
  flush.console()

  # slot map: parameter name -> q columns (1-based, IR flatten order)
  slots <- list()
  for (p in ir$params) slots[[p$name]] <- p$q_offset + seq_len(p$size)
  stopifnot(!is.null(slots[["b"]]), !is.null(slots[["sd_1"]]),
            !is.null(slots[["z_1"]]))

  # ---- q points: random + structured (large |z|, origin) ----------------------
  # Structured rows locate their slots by NAME (layout differs across
  # families: gaussian has sigma between Intercept and sd_1, the others
  # do not).
  set.seed(20261212L)
  Q <- matrix(stats::runif(30 * D, -2, 2), nrow = 30L)
  nb <- length(slots[["b"]])
  Q_struct <- matrix(0, nrow = 3L, ncol = D)
  # row 1: FE nonzero, moderate sd, z = 0
  Q_struct[1, slots[["b"]][seq_len(min(nb, 2L))]] <-
    c(0.5, -0.3)[seq_len(min(nb, 2L))]
  if (!is.null(slots[["Intercept"]])) Q_struct[1, slots[["Intercept"]]] <- 0.5
  if (!is.null(slots[["sigma"]])) Q_struct[1, slots[["sigma"]]] <- 0.5
  Q_struct[1, slots[["sd_1"]]] <- 0.5
  # row 2: extreme FE + large sd + large alternating |z|
  Q_struct[2, slots[["b"]][seq_len(min(nb, 2L))]] <-
    c(-1, 1)[seq_len(min(nb, 2L))]
  if (!is.null(slots[["Intercept"]])) Q_struct[2, slots[["Intercept"]]] <- -1
  if (!is.null(slots[["sigma"]])) Q_struct[2, slots[["sigma"]]] <- -1
  Q_struct[2, slots[["sd_1"]]] <- 2
  nz <- length(slots[["z_1"]])
  Q_struct[2, slots[["z_1"]]] <- seq(-2, 2, length.out = nz) * 1.5
  # row 3: origin (all zeros)
  Q <- rbind(Q, Q_struct)
  nq <- nrow(Q)
  cat(sprintf("q points: %d\n", nq))

  h <- 1e-5
  fd_grad <- function(Q, dev) {
    # batched: rows ordered (d, i, [+h, -h])
    Qp <- matrix(0, nrow = 2 * D * nq, ncol = D)
    k <- 1L
    for (dd in seq_len(D)) {
      for (i in seq_len(nq)) {
        qp <- Q[i, ]; qp[dd] <- qp[dd] + h
        qm <- Q[i, ]; qm[dd] <- qm[dd] - h
        Qp[k, ] <- qp; Qp[k + 1L, ] <- qm
        k <- k + 2L
      }
    }
    res <- brmscuda::brmscuda_eval_logp_grad(ir, Qp, device = dev,
                                             force = TRUE)
    stopifnot(all(is.finite(res$lp)))
    fd <- matrix(0, nq, D)
    k <- 1L
    for (dd in seq_len(D)) {
      for (i in seq_len(nq)) {
        fd[i, dd] <- (res$lp[k] - res$lp[k + 1L]) / (2 * h)
        k <- k + 2L
      }
    }
    fd
  }

  # ---- CPU reference -----------------------------------------------------------
  res_cpu <- brmscuda::brmscuda_eval_logp_grad(ir, Q, device = NULL,
                                               force = TRUE)
  ok(paste0(m$name, ":cpu_lp_finite"),
     all(is.finite(res_cpu$lp)) && all(is.finite(res_cpu$grad)),
     sprintf("lp range [%.1f, %.1f]", min(res_cpu$lp), max(res_cpu$lp)))
  fd <- fd_grad(Q, NULL)
  rel_cpu <- abs(fd - res_cpu$grad) /
    matrix(pmax(1, abs(res_cpu$grad)), nq, D)
  # noise-floor-aware tolerance (see header): max(1e-5 relative, FD
  # cancellation floor 10*eps*|lp|/h)
  tol_cpu <- pmax(1e-5 * matrix(pmax(1, abs(res_cpu$grad)), nq, D),
                  10 * .Machine$double.eps * abs(res_cpu$lp) / h)
  ok(paste0(m$name, ":cpu_fd_grad"),
     all(abs(fd - res_cpu$grad) <= tol_cpu),
     sprintf("max rel = %.2e, max excess over tol = %.2e (tol 1e-5 + noise floor)",
             max(rel_cpu), max(abs(fd - res_cpu$grad) - tol_cpu)))
  worst <- which(rel_cpu == max(rel_cpu), arr.ind = TRUE)
  cat(sprintf("  worst: q-point %d, param slot %d (analytic %.6g, fd %.6g)\n",
              worst[1L], worst[2L], res_cpu$grad[worst], fd[worst]))

  # ---- GPU engine --------------------------------------------------------------
  if (brmscuda::cuda_available(compile = TRUE)) {
    res_gpu <- brmscuda::brmscuda_eval_logp_grad(ir, Q, device = 0L,
                                                 force = TRUE)
    ok(paste0(m$name, ":gpu_lp_finite"),
       all(is.finite(res_gpu$lp)) && all(is.finite(res_gpu$grad)), "")
    fdg <- fd_grad(Q, 0L)
    rel_gpu <- abs(fdg - res_gpu$grad) /
      matrix(pmax(1, abs(res_gpu$grad)), nq, D)
    tol_gpu <- pmax(1e-5 * matrix(pmax(1, abs(res_gpu$grad)), nq, D),
                    10 * .Machine$double.eps * abs(res_gpu$lp) / h)
    ok(paste0(m$name, ":gpu_fd_grad"),
       all(abs(fdg - res_gpu$grad) <= tol_gpu),
       sprintf("max rel = %.2e, max excess over tol = %.2e",
               max(rel_gpu), max(abs(fdg - res_gpu$grad) - tol_gpu)))
    ok(paste0(m$name, ":gpu_vs_cpu"),
       max(abs(res_gpu$lp - res_cpu$lp)) <=
         1e-8 * max(1, max(abs(res_cpu$lp))) &&
         max(abs(res_gpu$grad - res_cpu$grad)) <=
           1e-7 * max(1, max(abs(res_cpu$grad))),
       sprintf("lp %.2e / grad %.2e",
               max(abs(res_gpu$lp - res_cpu$lp)),
               max(abs(res_gpu$grad - res_cpu$grad))))
    # fd_vs_fd stacks TWO noisy estimates -> 20x safety on the floor term
    tol_ff <- pmax(1e-5 * matrix(pmax(1, abs(fd)), nq, D),
                   20 * .Machine$double.eps * abs(res_cpu$lp) / h)
    ok(paste0(m$name, ":fd_vs_fd"),
       all(abs(fdg - fd) <= tol_ff),
       sprintf("max |fd_gpu - fd_cpu| = %.2e (tol incl. 20x noise floor)",
               max(abs(fdg - fd))))
  } else {
    cat("  [SKIP] GPU checks (CUDA/nvcc unavailable)\n")
  }
  flush.console()
}

for (m in re_models) {
  tryCatch(check_model(m), error = function(e) {
    cat(sprintf("  [FAIL] %s ERROR: %s\n", m$name, conditionMessage(e)))
    n_fail <<- n_fail + 1L
    flush.console()
  })
}

cat("\n")
if (n_fail == 0L) {
  cat("RE FD-GRADIENT CHECK PASS\n")
  quit(status = 0L)
} else {
  cat(sprintf("RE FD-GRADIENT CHECK FAIL (%d)\n", n_fail))
  quit(status = 1L)
}