#!/usr/bin/env Rscript
# Generate legacy-API goldens for the Phase 1 / G1 regression suite.
#
# Usage:
#   Rscript inst/validation/make_goldens.R [--track A|B|C] [--force]
#
# Loads the package from source (pkgload::load_all), runs every legacy config at
# a fixed seed on device 0, and writes tests/testthat/goldens/<name>.rds.
# Requires a CUDA GPU. Re-running regenerates goldens (use with care: a golden
# that changes means the legacy API behaviour changed).

suppressMessages(library(pkgload))

ca <- commandArgs(trailingOnly = TRUE)
track <- NULL
ti <- match("--track", ca)
if (!is.na(ti) && length(ca) >= ti + 1L) track <- ca[[ti + 1L]]

# Resolve package root from this script's location (inst/validation/make_goldens.R)
fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(fa) == 0L) stop("run with Rscript <path>/make_goldens.R", call. = FALSE)
script_path <- sub("^--file=", "", fa[[1L]])
pkg_root <- normalizePath(file.path(dirname(script_path), "..", ".."))

cat("pkg_root:", pkg_root, "\n")
pkgload::load_all(pkg_root, quiet = TRUE)
if (!brmscuda::cuda_available(compile = TRUE)) {
  stop("CUDA GPU / nvcc toolchain not available; cannot generate goldens.", call. = FALSE)
}

helper <- file.path(pkg_root, "tests", "testthat", "helper-legacy-goldens.R")
source(helper, local = FALSE)
gdir <- file.path(pkg_root, "tests", "testthat", "goldens")
dir.create(gdir, showWarnings = FALSE, recursive = TRUE)

nms <- legacy_golden_names()
if (!is.null(track)) nms <- nms[vapply(legacy_golden_configs()[nms], function(e) identical(e$track, track), logical(1))]
if (length(nms) == 0L) stop("no goldens match --track ", track, call. = FALSE)

cfgs <- legacy_golden_configs()
for (nm in nms) {
  gpath <- file.path(gdir, paste0(nm, ".rds"))
  t0 <- Sys.time()
  out <- cfgs[[nm]]$run()
  saveRDS(out, gpath)
  cat(sprintf("  %-28s -> %s  (%.1fs)\n", nm, basename(gpath),
              as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}
cat("done:", length(nms), "goldens in", gdir, "\n")