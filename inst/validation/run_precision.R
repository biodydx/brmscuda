# ==============================================================================
# run_precision.R -- single against double precision on posterior draws
#
# Every zoo model that the fast engine runs in single precision is sampled, and
# its log density and gradient are compared with the double precision engine at
# the draws. What matters to the sampler is
#   lp_sd    the sd of (single - double) over the draws: limit 0.05
#   grad_sd  the largest gradient error times the posterior sd: limit 0.05
# (a constant offset of the log density has no effect).
# Usage: Rscript inst/validation/run_precision.R [--shard k/K]
# ==============================================================================
ca <- commandArgs(TRUE)
suppressMessages({library(brms); library(brmscuda)})
source(file.path("inst", "validation", "zoo_load.R"))
zoo <- .gate_shard(ca)$pick(.zoo_load_all(file.path("inst", "validation")))
bad <- 0L
for (m in zoo) {
  r <- tryCatch(suppressWarnings(suppressMessages({
    # the datasets of the other gates
    d <- m$data_fn(20261210L, m$N_default)
    ir <- brmscuda_ir(m$formula, d, family = m$family, prior = m$prior)
    ex <- brmscuda:::.brmscuda_linear(ir, list(brmscuda:::.batch_pack_ir(ir)))
    if (is.null(ex) || !isTRUE(ex$ir$linear$fp32)) NULL else {
      s <- brmscuda_sample(ir, chains = 4L, warmup = 500L, draws = 250L, seed = 1L, quiet = TRUE)
      q <- s$draws_q[seq(1L, nrow(s$draws_q), by = 20L), , drop = FALSE]
      a <- brmscuda_eval_logp_grad(ir, q, device = 0L, quiet = TRUE)
      b <- brmscuda_eval_logp_grad(ir, q, device = 0L, quiet = TRUE, precision = "auto")
      ok <- is.finite(a$lp)
      e <- abs(a$grad - b$grad)[ok, , drop = FALSE]
      c(n = sum(ok), lp = stats::sd((a$lp - b$lp)[ok]),
        g = max(sweep(e, 2L, apply(s$draws_q, 2L, stats::sd), "*")))
    }
  })), error = function(e) conditionMessage(e))
  if (is.null(r)) { cat(sprintf("%-32s double precision\n", m$name)); next }
  ok <- is.numeric(r) && all(is.finite(r)) && r[["lp"]] < 0.05 && r[["g"]] < 0.05
  bad <- bad + !ok
  if (is.numeric(r)) cat(sprintf("%-32s %s lp_sd %.1e grad_sd %.1e\n", m$name, if (ok) "PASS" else "FAIL", r[["lp"]], r[["g"]]))
  else cat(sprintf("%-32s ERROR %s\n", m$name, substr(r, 1, 300)))
}
cat(if (bad) sprintf("%d FAILED\n", bad) else "ALL PASS\n")
