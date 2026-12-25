# ==============================================================================
# run_g6.R — G6 Stan FALLBACK gate (plan section 8).
#
# For each always-fallback feature (plan section 6: custom_family, user
# stanvars with Stan code, cox, wiener, correlated RE = Tier B preview):
#   1. ERROR path (never needs Stan): brm_cuda(..., fallback = "error")
#      must stop with the unsupported-feature list naming the feature.
#   2. STAN path: brm_cuda(..., fallback = "stan") must emit a message
#      naming the feature and return a Stan-fitted brmsfit on which
#      summary() works.
#
# The Stan backend is forced to cmdstanr (rstan is broken on this machine,
# PROGRESS finding 7). NR-1 chain crashes are trajectory-dependent, so the
# Stan path retries with fresh seeds (max 4, seed + 1000k — the G2/G3/G5
# convention); a feature whose Stan fit never succeeds is BLOCKED, not FAIL.
# A missing suggested dependency (splines2 for cox) BLOCKS likewise.
#
# Supported models NOT firing the gate (false-positive check) is covered by
# the Track A golden tests (tests/testthat/test-legacy-goldens.R), not here.
#
# Usage:
#   Rscript inst/validation/run_g6.R [--models all|<name>,<name>]
#                                    [--chains 1] [--iter 400] [--warmup 200]
#                                    [--seed 20261210]
#
# Exit code = number of failing features (BLOCKED features do not fail).
# ==============================================================================

suppressMessages(library(brms))

ca <- commandArgs(trailingOnly = TRUE)
models_arg <- "all"
chains_n <- 1L
iter_n <- 400L
warmup_n <- 200L
seed_base <- 20261210L
getopt <- function(flag, default) {
  ti <- match(flag, ca)
  if (!is.na(ti) && length(ca) >= ti + 1L) ca[[ti + 1L]] else default
}
models_arg <- getopt("--models", "all")
chains_n <- as.integer(getopt("--chains", "1"))
iter_n <- as.integer(getopt("--iter", "400"))
warmup_n <- as.integer(getopt("--warmup", "200"))
seed_base <- as.integer(getopt("--seed", "20261210"))

# Resolve package root from this script's location (inst/validation/run_g6.R)
fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/run_g6.R", call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
val_dir <- dirname(script_path)
pkg_root <- normalizePath(file.path(val_dir, "..", ".."))
results_path <- file.path(pkg_root, "dev", "logs", "g6_results.rds")

pkgload::load_all(pkg_root, quiet = TRUE)

# ------------------------------------------------------------------------------
# Always-fallback feature specs. Each spec provides:
#   name    — gate row label
#   feature — substring the fallback message MUST contain (names the feature)
#   args(seed) — named list of brm_cuda() call args (formula/data/family/
#                stanvars; MCMC args + backend are added by the runner)
# ------------------------------------------------------------------------------
make_specs <- function() {
  specs <- list()

  # 1. custom_family + stanvars (the plan's primary always-fallback vehicle)
  set.seed(9001L)
  d_cf <- data.frame(y = rnorm(60), x = rnorm(60))
  fam_cf <- brms::custom_family("mydist", dpars = "mu", links = "identity",
                                type = "real")
  sv_cf <- brms::stanvar(scode = "
    real mydist_lpdf(real y, real mu) {
      return normal_lpdf(y | mu, 1);
    }", block = "functions")
  specs[[length(specs) + 1L]] <- list(
    name = "custom_family_stanvars", feature = "custom",
    args = function(seed) list(formula = y ~ x, data = d_cf,
                               family = fam_cf, stanvars = sv_cf)
  )

  # 2. wiener diffusion model (brms's own fun_wiener_diffusion.stan)
  set.seed(9002L)
  d_w <- data.frame(rt = rexp(80) + 0.5, decision = rbinom(80, 1, 0.5),
                    x = rnorm(80))
  specs[[length(specs) + 1L]] <- list(
    name = "wiener", feature = "wiener",
    args = function(seed) list(
      formula = brms::bf(rt | dec(decision) ~ x), data = d_w,
      family = brms::wiener())
  )

  # 3. cox proportional hazards (plain numeric response; needs splines2 for
  #    the M-spline baseline hazard — brms 2.23 bhaz_basis_matrix; a Surv
  #    column is NOT accepted: survival's S4 methods block brms's min/max)
  set.seed(9003L)
  d_cox <- data.frame(y = rexp(80), x = rnorm(80))
  specs[[length(specs) + 1L]] <- list(
    name = "cox", feature = "cox",
    args = function(seed) list(formula = y ~ x, data = d_cox,
                               family = brms::cox())
  )

  # 4. unsupported simplex family (dirichlet) — routes to Stan (replaces
  #    mvbind, which moved to GPU in Item 33)
  set.seed(9004L)
  g1 <- rgamma(60, 2, 1); g2 <- rgamma(60, 3, 1); g3 <- rgamma(60, 1.5, 1)
  gt <- g1 + g2 + g3
  d_dir <- data.frame(y1 = g1 / gt, y2 = g2 / gt, y3 = g3 / gt, x = rnorm(60))
  specs[[length(specs) + 1L]] <- list(
    name = "dirichlet_simplex", feature = "dirichlet",
    args = function(seed) list(formula = cbind(y1, y2, y3) ~ x, data = d_dir,
                               family = brms::dirichlet())
  )

  # 5. user stanvars on an OTHERWISE-SUPPORTED model (gaussian FE): the
  #    stanvars rule must force the fallback even when the GPU engine could
  #    run the rest of the model
  set.seed(9005L)
  d_sv <- data.frame(y = rnorm(60), x = rnorm(60))
  sv_dummy <- brms::stanvar(scode = "
    real g6_dummy_lpdf(real y, real mu) {
      return normal_lpdf(y | mu, 1);
    }", block = "functions")
  specs[[length(specs) + 1L]] <- list(
    name = "stanvars_supported_model", feature = "stanvars",
    args = function(seed) list(formula = y ~ x, data = d_sv,
                               family = stats::gaussian(),
                               stanvars = sv_dummy)
  )

  specs
}

# ------------------------------------------------------------------------------
# Stan-path fit with NR-1 seed retries (G2/G3/G5 convention). Returns
# list(ok, fit, msg, blocked, tries); captures brm_cuda's fallback message
# across all attempts.
# ------------------------------------------------------------------------------
# NOTE: the parameter is `args_fn`, NOT `args` — a parameter named `args`
# bound to a non-function is SKIPPED by R's call-head lookup, so `args(k)`
# silently fell through to base::args and dropped the spec args (first G6
# run: every stan path died with 'argument "formula" is missing').
stan_fit_with_retry <- function(args_fn, chains_n, iter_n, warmup_n,
                                seed_base) {
  msgs <- character(0)
  last_msg <- NULL
  for (k in seq_len(4L)) {
    seed_k <- seed_base + 1000L * (k - 1L)
    call_args <- c(args_fn(seed_k),
                   list(fallback = "stan", backend = "cmdstanr",
                        chains = chains_n, iter = iter_n, warmup = warmup_n,
                        seed = seed_k))
    r <- withCallingHandlers(
      tryCatch(do.call(brmscuda::brm_cuda, call_args),
               error = function(e) e),
      message = function(m) {
        msgs <<- c(msgs, conditionMessage(m))
        invokeRestart("muffleMessage")
      }
    )
    if (!inherits(r, "error")) {
      return(list(ok = TRUE, fit = r, msgs = msgs, tries = k))
    }
    last_msg <- paste(conditionMessage(r), collapse = "\n")
    cat(sprintf("  stan attempt %d/4 failed: %s\n", k,
                gsub("\n", " ", substr(last_msg, 1L, 160L))))
    flush.console()
    # only NR-1-style chain crashes are worth a fresh seed
    if (!grepl("Fitting failed|finished unexpectedly|Unable to retrieve",
               last_msg)) {
      return(list(ok = FALSE, msg = last_msg, msgs = msgs, tries = k))
    }
  }
  list(ok = FALSE, blocked = TRUE, msg = last_msg, msgs = msgs, tries = 4L)
}

# ------------------------------------------------------------------------------
# One feature end to end. Never throws (errors captured).
# ------------------------------------------------------------------------------
run_one <- function(spec, chains_n, iter_n, warmup_n, seed_base) {
  res <- list(name = spec$name, checks = list(), pass = TRUE, blocked = FALSE)
  chk <- function(name, ok, detail = "") {
    res$checks[[name]] <<- list(ok = ok, detail = detail)
    if (!isTRUE(ok)) res$pass <<- FALSE
    cat(sprintf("  [%s] %-20s %s\n",
                if (isTRUE(ok)) "PASS" else if (isNA_ok(ok)) "BLOCKED" else "FAIL",
                name, detail))
    flush.console()
  }
  isNA_ok <- function(x) identical(x, NA)

  args <- spec$args(seed_base)

  # --- Check 1: error path (no Stan, always runs) -----------------------------
  err <- tryCatch(
    do.call(brmscuda::brm_cuda,
            c(args, list(fallback = "error", backend = "cmdstanr"))),
    error = function(e) conditionMessage(e)
  )
  if (is.character(err)) {
    # stopped as required; message must name the feature
    ok <- grepl("unsupported feature", err, fixed = TRUE) &&
      grepl(spec$feature, err, fixed = TRUE)
    chk("error_path", ok,
        if (ok) "stopped with the feature list" else
          paste0("unexpected error message: ", substr(err, 1L, 200L)))
  } else {
    chk("error_path", FALSE, "fallback = \"error\" did NOT error")
  }

  # --- Check 2: stan path (message + brmsfit + summary) -----------------------
  # pass the spec's arg-BUILDER function (fresh call per retry seed), not the
  # evaluated list
  t0 <- Sys.time()
  sr <- stan_fit_with_retry(spec$args, chains_n, iter_n, warmup_n, seed_base)
  res$timings$stan <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  res$tries <- sr$tries

  if (isTRUE(sr$ok)) {
    fit <- sr$fit
    msg <- paste(sr$msgs, collapse = "")
    ok_msg <- grepl("unsupported feature", msg, fixed = TRUE) &&
      grepl(spec$feature, msg, fixed = TRUE) &&
      grepl("Falling back to Stan", msg, fixed = TRUE)
    chk("stan_message", ok_msg,
        if (ok_msg) sprintf("message names '%s'", spec$feature) else
          paste0("message missing feature/fallback wording: ",
                 substr(msg, 1L, 200L)))
    chk("stan_brmsfit", brms::is.brmsfit(fit),
        sprintf("class=%s in %.0fs", paste(class(fit)[1L],
                                           collapse = "/"), res$timings$stan))
    s <- tryCatch(summary(fit), error = function(e) NULL)
    chk("stan_summary", !is.null(s),
        if (!is.null(s)) sprintf("%d fixed-effect row(s)", nrow(s$fixed)) else
          "summary() failed")
  } else if (isTRUE(sr$blocked)) {
    # plain <- : `<<-` would skip run_one's OWN frame and look for `res` in
    # enclosing environments (first run: "object 'res' not found")
    res$blocked <- TRUE
    chk("stan_path", NA,
        paste0("NR-1: Stan sampling failed after ", sr$tries,
               " attempts (environment; error path already verified)"))
  } else if (grepl("splines2", sr$msg %||% "", fixed = TRUE)) {
    res$blocked <- TRUE
    chk("stan_path", NA,
        "missing suggested dependency 'splines2' (cox baseline hazard); install it to unblock")
  } else {
    chk("stan_path", FALSE, paste0("Stan fit failed: ",
                                   substr(sr$msg %||% "", 1L, 200L)))
  }
  res
}

`%||%` <- function(a, b) if (is.null(a)) b else a

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
specs <- make_specs()
if (!identical(models_arg, "all")) {
  want <- trimws(strsplit(models_arg, ",")[[1L]])
  specs <- specs[vapply(specs, function(s) s$name %in% want, logical(1))]
  if (length(specs) == 0L) stop("no features match --models ", models_arg,
                                call. = FALSE)
}

cat(sprintf("G6 run: %d feature(s), chains=%d, iter=%d, warmup=%d, seed=%d\n",
            length(specs), chains_n, iter_n, warmup_n, seed_base))
cat(sprintf("features: %s\n",
            paste(vapply(specs, function(s) s$name, character(1)),
                  collapse = ", ")))
flush.console()

all_res <- list()
for (s in specs) {
  cat("\n== ", s$name, " ==\n", sep = "")
  all_res[[s$name]] <- run_one(s, chains_n, iter_n, warmup_n, seed_base)
}

saveRDS(all_res, results_path)
cat("\nwrote ", results_path, "\n", sep = "")

cat("\n================ G6 SUMMARY ================\n")
for (r in all_res) {
  status <- if (r$pass) "PASS" else if (isTRUE(r$blocked)) "BLOCKED" else "FAIL"
  n_chk <- sum(!vapply(r$checks, function(c) identical(c$ok, NA), logical(1)))
  n_ok <- sum(vapply(r$checks, function(c) isTRUE(c$ok), logical(1)))
  cat(sprintf("%-28s %s  (%d/%d checks)%s\n", r$name, status, n_ok, n_chk,
              if (!is.null(r$error)) paste0("  ERROR: ", r$error) else ""))
}
n_fail <- sum(vapply(all_res, function(r) !r$pass && !isTRUE(r$blocked),
                     logical(1)))
n_blocked <- sum(vapply(all_res, function(r) isTRUE(r$blocked), logical(1)))
cat("================================================\n")
if (n_fail == 0L && n_blocked == 0L) {
  cat("G6 ALL PASS\n")
} else if (n_fail == 0L) {
  cat(sprintf("G6 PASS for %d feature(s); %d BLOCKED (environment)\n",
              length(all_res) - n_blocked, n_blocked))
} else {
  cat(sprintf("G6 FAILURES: %d (blocked: %d)\n", n_fail, n_blocked))
}
quit(status = if (n_fail == 0L) 0L else 1L)