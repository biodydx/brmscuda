# ==============================================================================
# run_final_brmsfit.R -- Verify brm_cuda() returns a valid native brmsfit for
# EVERY zoo model (plan section 10 Definition of Done).
#
# Calls the public brm_cuda() entry point (engine = "auto", return = "brmsfit",
# fallback = "error") on all 154 zoo models and verifies:
#   1. brms::is.brmsfit(fit) is TRUE
#   2. attr(fit, "brmscuda") is present (ran on GPU general engine)
#   3. summary(fit) succeeds without error
#   4. brms::posterior_epred(fit) succeeds with all finite values
#
# Usage:
#   Rscript inst/validation/run_final_brmsfit.R [--models all|<name>,<name>]
# ==============================================================================

suppressMessages({
  library(brms)
})

ca <- commandArgs(trailingOnly = TRUE)
getopt <- function(flag, default) {
  ti <- match(flag, ca)
  if (!is.na(ti) && length(ca) >= ti + 1L) ca[[ti + 1L]] else default
}
models_arg <- getopt("--models", "all")
chains_n <- as.integer(getopt("--chains", "2"))
warmup_n <- as.integer(getopt("--warmup", "100"))
iter_n <- as.integer(getopt("--iter", "200"))
seed_base <- as.integer(getopt("--seed", "20261219"))

fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/run_final_brmsfit.R", call. = FALSE)
val_dir <- dirname(sub("^--file=", "", fa[[1L]]))
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))

pkgload::load_all(pkg_root, quiet = TRUE)
source(file.path(val_dir, "zoo_load.R"))

zoo <- .zoo_load_all(val_dir)
if (!identical(models_arg, "all")) {
  want <- trimws(strsplit(models_arg, ",")[[1L]])
  zoo <- zoo[vapply(zoo, function(m) m$name %in% want, logical(1))]
  if (length(zoo) == 0L) stop("no zoo models match --models ", models_arg, call. = FALSE)
}

cat(sprintf("=== Final brm_cuda() brmsfit check: %d model(s) (%dx%d/%d) ===\n",
            length(zoo), chains_n, warmup_n, iter_n - warmup_n))
flush.console()

t_all <- Sys.time()
results <- vector("list", length(zoo))
names(results) <- vapply(zoo, function(m) m$name, character(1))
n_pass <- 0L
n_fail <- 0L

for (i in seq_along(zoo)) {
  m <- zoo[[i]]
  t0 <- Sys.time()
  r <- tryCatch({
    d <- m$data_fn(seed_base, m$N_default)
    fit <- brm_cuda(
      formula = m$formula,
      data = d,
      family = m$family,
      prior = m$prior,
      chains = chains_n,
      warmup = warmup_n,
      iter = iter_n,
      seed = seed_base,
      device = 0L,
      fallback = "error",
      return = "brmsfit",
      engine = "auto"
    )
    ok_cls <- brms::is.brmsfit(fit)
    ok_gpu <- !is.null(attr(fit, "brmscuda"))
    sm <- suppressWarnings(summary(fit))
    ep <- brms::posterior_epred(fit)
    ok_ep <- is.numeric(ep) && length(ep) > 0L && all(is.finite(ep))
    ok <- ok_cls && ok_gpu && !is.null(sm) && ok_ep
    list(name = m$name, tier = m$tier, pass = ok,
         is_brmsfit = ok_cls, is_gpu = ok_gpu,
         epred_dim = paste(dim(ep), collapse = "x"),
         secs = as.numeric(difftime(Sys.time(), t0, units = "secs")),
         error = NULL)
  }, error = function(e) {
    list(name = m$name, tier = m$tier, pass = FALSE,
         is_brmsfit = FALSE, is_gpu = FALSE, epred_dim = "",
         secs = as.numeric(difftime(Sys.time(), t0, units = "secs")),
         error = conditionMessage(e))
  })
  results[[i]] <- r
  if (isTRUE(r$pass)) {
    n_pass <- n_pass + 1L
    cat(sprintf("[%3d/%d] PASS %-32s (%.1fs, epred=%s)\n",
                i, length(zoo), m$name, r$secs, r$epred_dim))
  } else {
    n_fail <- n_fail + 1L
    cat(sprintf("[%3d/%d] FAIL %-32s (%.1fs): %s\n",
                i, length(zoo), m$name, r$secs, r$error %||% "check failed"))
  }
  flush.console()
}

dt <- as.numeric(difftime(Sys.time(), t_all, units = "secs"))
cat(sprintf("\n=== FINAL brm_cuda() brmsfit SUMMARY: %d / %d PASS, %d FAIL (%.1fs) ===\n",
            n_pass, length(zoo), n_fail, dt))

out_rds <- file.path(pkg_root, "dev", "logs", "final_brmsfit_results.rds")
saveRDS(results, out_rds)
cat("Saved:", out_rds, "\n")
quit(status = if (n_fail == 0L) 0L else 1L)
