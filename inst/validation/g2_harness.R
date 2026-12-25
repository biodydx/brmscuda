# ==============================================================================
# g2_harness.R — shared validation-harness infrastructure for the G2/G3
# scripts (run_g2.R, run_g3_short.R, later run_g3.R/run_g4.R).
#
# Encodes hard-won environment knowledge:
#  - NR-1: trajectory-dependent heap corruption (0xC0000374) crashes Stan
#    chains on this machine (RE models always; some fixed-effect models at
#    some seeds — zoo a05/a06). Crashed chains are ENVIRONMENT failures, not
#    model failures: retry with fresh seeds before giving up.
#  - cmdstanr 0.9.0 sample() does NOT always throw when chains crash: it can
#    return a fit whose chains all died (header-only CSVs); the failure then
#    surfaces at fit$metadata(). Validate via output_files() before accepting.
#  - CmdStan CSVs carry '#' metadata lines at head AND tail, and headers use
#    flattened dot-separated param names (b[1] -> b.1).
# ==============================================================================

# Sample with fresh-seed retries. Returns list(fit, tries, out_dir, csvs,
# n_chains); stops with a "Stan sampling failed after" message when every
# attempt failed (the G2/G3 runners map that message to BLOCKED).
.g2_sample_with_retry <- function(mod, sd, base_seed, out_dir,
                                  max_tries = 4L, n_chains = 2L,
                                  warmup = 100L, draws = 100L) {
  last_err <- NULL
  for (k in seq_len(max_tries)) {
    unlink(out_dir, recursive = TRUE)
    dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
    fit <- tryCatch(
      suppressWarnings(mod$sample(
        data = sd, chains = n_chains, iter_warmup = as.integer(warmup),
        iter_sampling = as.integer(draws),
        seed = base_seed + 1000L * (k - 1L), refresh = 0L,
        output_dir = out_dir, show_messages = FALSE)),
      error = function(e) e)
    # NR-1 note: cmdstanr 0.9.0 does NOT always throw when chains crash —
    # a06 (2026-12-10) returned a fit whose chains ALL died during warmup
    # (header-only CSVs); the failure only surfaced later at fit$metadata()
    # ("Fitting failed. Unable to retrieve the metadata."). Validate chain
    # success here so the retry loop sees it. output_files(include_failed =
    # FALSE) returns length-0 (never throws) for broken fits.
    if (!inherits(fit, "error")) {
      n_ok <- tryCatch(length(fit$output_files(include_failed = FALSE)),
                       error = function(e) 0L)
      if (n_ok == n_chains) {
        csvs <- sort(list.files(out_dir, pattern = "\\.csv$",
                                recursive = TRUE, full.names = TRUE))
        if (length(csvs) == 0L) {
          stop("no CSV output found in ", out_dir, call. = FALSE)
        }
        return(list(fit = fit, tries = k, out_dir = out_dir, csvs = csvs,
                    n_chains = n_chains))
      }
      last_err <- sprintf("only %d/%d chains succeeded (crashed chains; ",
                          n_ok, n_chains)
      last_err <- paste0(last_err, "metadata/draws retrieval unavailable)")
    } else {
      last_err <- conditionMessage(fit)
    }
    cat(sprintf("  sample attempt %d/%d failed: %s\n", k, max_tries,
                gsub("\n", " ", last_err)))
    flush.console()
  }
  stop("Stan sampling failed after ", max_tries, " attempts (NR-1 heap ",
       "corruption?): ", last_err, call. = FALSE)
}

# CmdStan CSV -> draws matrix for the requested Stan-style variable names
# (e.g. c("b[1]", "b[2]", "Intercept")). Returns NULL when the CSV has none
# of the expected columns (auxiliary file); errors when it has SOME but not
# all. Handles '#' metadata lines (head+tail) and dot-flattened headers.
.g2_read_chain_draws <- function(cf, exp_vnames) {
  # check.names = FALSE: keep raw column names;
  # comment.char = "#": CmdStan CSVs have '#' metadata lines (head+tail)
  dt <- utils::read.csv(cf, check.names = FALSE, comment.char = "#")
  # gsub (not sub): P3.7 array[M] vector[N] names carry TWO bracket pairs
  # (z_1[1][1] -> z_1.1.1); sub would only translate the first.
  csv_vnames <- gsub("\\]", "", gsub("\\[", ".", exp_vnames))
  if (!any(csv_vnames %in% names(dt))) return(NULL)  # auxiliary CSV
  if (!all(csv_vnames %in% names(dt))) {
    stop("CSV ", basename(cf), " lacks expected columns (have: ",
         paste(names(dt), collapse = ", "), ")", call. = FALSE)
  }
  mm <- as.matrix(dt[, csv_vnames, drop = FALSE])
  colnames(mm) <- exp_vnames
  mm
}