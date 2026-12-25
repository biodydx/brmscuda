# Legacy-API golden regression tests (Phase 1 / gate G1).
#
# Goldens are produced by inst/validation/make_goldens.R and committed under
# tests/testthat/goldens/. Each test re-runs the legacy config at the same fixed
# seed on device 0 and requires BIT-IDENTICAL output, which freezes the legacy
# API so later engine work cannot silently change it. The legacy kernel is
# reproducible at fixed seeds (fp64 and fp32 on the same GPU), so exact
# comparison is the right gate. GPU-only: skipped when CUDA is unavailable.
#
# The goldens come from an NVIDIA card. AMD cards round differently, so chains
# drift apart after a few iterations; there the posteriors must agree instead.

expect_same_posterior <- function(golden, new) {
  expect_identical(names(golden), names(new))
  if (!is.null(golden$draws)) {
    se <- function(x) apply(x, 3L, posterior::mcse_mean)
    z <- (apply(golden$draws, 3L, mean) - apply(new$draws, 3L, mean)) / sqrt(se(golden$draws)^2 + se(new$draws)^2)
    expect_lt(max(abs(z)), 4.5)
  }
  for (k in intersect(names(golden), c("epred_mean", "pr_exceed", "p_ALL", "p_R", "p_NR", "p_pop_mean"))) {
    d <- as.numeric(golden[[k]]) - as.numeric(new[[k]])
    expect_lt(sqrt(mean(d^2)), if (k == "epred_mean") .025 else .06)
  }
}

for (nm in legacy_golden_names()) {
  test_that(paste0("legacy golden regression: ", nm), {
    skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
    gpath <- file.path(testthat::test_path("goldens"), paste0(nm, ".rds"))
    skip_if_not(
      file.exists(gpath),
      paste0("golden missing: ", nm, " - run inst/validation/make_goldens.R")
    )
    golden <- readRDS(gpath)
    entry <- legacy_golden_configs()[[nm]]
    recomputed <- entry$run()
    if (.brmscuda_backend() == "hip") {
      expect_same_posterior(golden, recomputed)
    } else if (!is.null(entry$tolerance)) {
      # BART (and any other kernel that is reproducible only to fp-accumulation
      # precision) is compared with a tight tolerance, not identity.
      expect_equal(golden, recomputed, tolerance = entry$tolerance)
    } else {
      expect_identical(golden, recomputed)
    }
  })
}