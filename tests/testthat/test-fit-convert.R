# brmsfit converter tests (plan section 5 Phase 2 deliverable).
#
# Test 1 (CPU-only) pins the CSV emission + read_csv_as_stanfit contract with
# a synthetic sample: bounded-prior model (LB transform on b), independent
# R-side recomputation of constrained values / lprior / b_Intercept, and the
# stanfit structure (pars_oi / dims_oi / fnames_oi).
#
# Test 2 (GPU) runs the full pipeline end to end on a04-style bernoulli data
# and checks brms post-processing works on the converted fit (summary,
# fixef, posterior_summary, posterior_epred, log_lik) and recovers the
# generative truth. The full G5 gate (loo/pp_check/conditional_effects/
# epred-parity vs a Stan fit) lives in inst/validation/run_g5.R.

# ---- Test 1: CSV round-trip contract (no GPU) --------------------------------

test_that("as_brmsfit CSV emission round-trips through read_csv_as_stanfit", {
  skip_if_not_installed("cmdstanr")

  set.seed(11)
  N <- 60L
  x1 <- rnorm(N); x2 <- rnorm(N)
  d <- data.frame(y = rnorm(N, 0.5 + x1 - 0.5 * x2), x1 = x1, x2 = x2)
  # LB transform on b (normal(0,1) with lb = 0) exercises the constrain path
  ir <- brmscuda::brmscuda_ir(
    brms::bf(y ~ x1 + x2), data = d, family = stats::gaussian(),
    prior = c(brms::prior_string("normal(0, 1)", class = "b", lb = 0))
  )

  # synthetic sample: 2 chains x 100 draws, arbitrary unconstrained q
  chains <- 2L; draws <- 100L
  n_out <- chains * draws
  D <- ir$D
  set.seed(12)
  sample <- list(
    draws_q = matrix(rnorm(n_out * D), nrow = n_out),
    lp = rnorm(n_out, -100, 5),
    stepsize = rep(0.9, n_out),
    energy = rnorm(n_out, 100, 5),
    accept = runif(n_out, 0.5, 1),
    divergent = rep(0L, n_out),
    treedepth = sample.int(6L, n_out, replace = TRUE),
    n_leapfrog = sample.int(20L, n_out, replace = TRUE),
    init_fail = rep(0L, chains),
    meta = list(structure_hash = ir$structure_hash, D = D, chains = chains,
                warmup = 100L, draws = draws, thin = 1L, adapt_delta = 0.8,
                max_treedepth = 10L, seed = 999L, device = 0L)
  )

  # emit CSVs via the internal writer
  dir <- file.path(tempdir(), paste0("brmscuda_test1_",
                                     format(Sys.time(), "%OS3")))
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  varnames <- brmscuda:::.brmscuda_csv_varnames(ir)
  expect_identical(varnames,
                   c("b.1", "b.2", "Intercept", "sigma", "lprior",
                     "b_Intercept"))
  M <- brmscuda:::.brmscuda_draws_table(ir, sample)
  expect_identical(names(M),
                   c("lp__", "accept_stat__", "stepsize__", "treedepth__",
                     "n_leapfrog__", "divergent__", "energy__", varnames))
  files <- file.path(dir, c("test1-1.csv", "test1-2.csv"))
  for (ch in seq_len(chains)) {
    brmscuda:::.brmscuda_write_chain_csv(M, varnames, sample, ch,
                                         files[[ch]], "test1",
                                         "2026-12-10 12:00:00 UTC")
  }

  # CSV header shape (CmdStan order, dot-flattened names)
  hdr <- readLines(files[[1L]], n = 100L)
  colhdr <- hdr[grepl("^lp__", hdr)]
  expect_length(colhdr, 1L)
  expect_identical(colhdr, paste(c("lp__",
                                   "accept_stat__", "stepsize__",
                                   "treedepth__", "n_leapfrog__",
                                   "divergent__", "energy__", varnames),
                                 collapse = ","))
  # metadata fields the cmdstanr parser needs
  expect_true(any(grepl("^# method = sample", hdr)))
  expect_true(any(grepl("^#     save_warmup = false", hdr)))
  expect_true(any(grepl("^#     algorithm = hmc", hdr)))
  expect_true(any(grepl("^#         engine = nuts", hdr)))
  expect_true(any(grepl("^#         metric = diag_e", hdr)))
  expect_true(any(grepl("^# id = 1", hdr)))

  # read back through brms's own reader
  stanfit <- brms::read_csv_as_stanfit(files)
  expect_true(is(stanfit, "stanfit"))  # S4
  expect_identical(stanfit@sim$pars_oi,
                   c("b", "Intercept", "sigma", "lprior", "b_Intercept",
                     "lp__"))
  expect_equal(stanfit@sim$dims_oi$b, 2)
  expect_identical(stanfit@sim$fnames_oi,
                   c("b[1]", "b[2]", "Intercept", "sigma", "lprior",
                     "b_Intercept", "lp__"))
  expect_equal(stanfit@sim$chains, 2)
  expect_identical(nrow(stanfit@sim$samples[[1L]]), draws)

  # values: independent recomputation for a few rows of each chain
  for (ch in seq_len(chains)) {
    rows <- ((ch - 1L) * draws + 1L):(ch * draws)
    s <- stanfit@sim$samples[[ch]]
    for (r in c(1L, draws %/% 2L, draws)) {
      i <- rows[r]
      q <- sample$draws_q[i, ]
      off <- 0L
      for (p in ir$params) {
        qj <- q[p$q_offset + seq_len(p$size)]
        xj <- vapply(seq_along(qj), function(k) {
          brmscuda:::.brmscuda_constrain1(p$transform, p$lb, p$ub, qj[k])
        }, numeric(1))
        for (k in seq_along(xj)) {
          nm <- if (!.brmscuda_param_is_vector(p)) p$name else paste0(p$name, "[", k, "]")
          expect_equal(s[[nm]][r], xj[k], tolerance = 1e-12)
        }
        off <- off + p$size
      }
      # lprior via the row-wise mirror
      cz <- brmscuda:::.brmscuda_constrain_q(ir, q)
      expect_equal(s$lprior[r], brmscuda:::.brmscuda_lprior(ir, cz$x),
                   tolerance = 1e-12)
      # b_Intercept = Intercept - dot(means_X, b)
      expect_equal(s$b_Intercept[r],
                   s$Intercept[r] - sum(ir$data$means_X *
                                          s[c("b[1]", "b[2]")][r, ]),
                   tolerance = 1e-12)
      # lp round-trips in samples; diagnostics live in the chain's
      # sampler_params attribute
      expect_equal(s[["lp__"]][r], sample$lp[i], tolerance = 1e-12)
      dp <- attr(s, "sampler_params")
      expect_equal(dp$accept_stat__[r], sample$accept[i], tolerance = 1e-12)
      expect_equal(dp$stepsize__[r], sample$stepsize[i], tolerance = 1e-12)
      expect_equal(dp$treedepth__[r], sample$treedepth[i])
      expect_equal(dp$n_leapfrog__[r], sample$n_leapfrog[i])
      expect_equal(dp$divergent__[r], sample$divergent[i])
      expect_equal(dp$energy__[r], sample$energy[i], tolerance = 1e-12)
    }
  }
})

# ---- Test 2: GPU end to end ---------------------------------------------------

test_that("as_brmsfit produces a working brmsfit from GPU draws", {
  skip_if_not(cuda_available(compile = TRUE),
              "CUDA GPU or nvcc toolchain not available")
  skip_if_not_installed("cmdstanr")

  set.seed(20261210)
  N <- 120L
  x1 <- rnorm(N)
  x2 <- rnorm(N)
  d <- data.frame(y = rbinom(N, 1, plogis(-0.3 + 0.9 * x1 - 0.6 * x2)),
                  x1 = x1, x2 = x2)
  fmla <- brms::bf(y ~ x1 + x2)
  ir <- brmscuda::brmscuda_ir(fmla, data = d, family = brms::bernoulli())
  g <- brmscuda::brmscuda_sample(ir, chains = 2L, warmup = 200L,
                                 draws = 200L, seed = 42L, device = 0L)

  fit <- brmscuda::as_brmsfit(fmla, data = d, ir = ir, sample = g,
                              family = brms::bernoulli())

  expect_s3_class(fit, "brmsfit")
  expect_true(attr(fit, "brmscuda")$structure_hash == ir$structure_hash)

  # renamed parameter set: brms fixed-effect names + kept stanfit extras
  expect_setequal(brms::variables(fit),
                  c("b_Intercept", "b_x1", "b_x2", "Intercept", "lprior",
                    "lp__"))

  # brms post-processing works on the converted fit
  fx <- brms::fixef(fit)
  expect_identical(rownames(fx), c("Intercept", "x1", "x2"))
  # posterior recovery at the generative truth (loose bands: 200 draws)
  expect_lt(abs(fx["x1", "Estimate"] - 0.9), 0.35)
  expect_lt(abs(fx["x2", "Estimate"] + 0.6), 0.35)
  expect_no_error(summary(fit))  # S3 dispatch (summary is not brms-exported)
  expect_no_error(brms::posterior_summary(fit))
  # posterior_epred / log_lik return S x N (draws x observations)
  ep <- brms::posterior_epred(fit)
  expect_identical(dim(ep), c(2L * 200L, N))
  ll <- brms::log_lik(fit)
  expect_identical(dim(ll), c(2L * 200L, N))
  expect_true(all(is.finite(ll)))
})

# ---- Test 3: item-4 CSV column order for array[M] vector[N] params ----------

test_that("z_1 CSV columns follow CmdStan order (first index fastest)", {
  skip_if_not_installed("brms")

  # (1+x1||g): z_1 is array[2] vector[N_g]. CmdStan writes array[M]
  # vector[N] CSV columns with the FIRST index fastest (z_1.1.1 z_1.2.1
  # z_1.1.2 ..., pinned against the oracle's CSV header in
  # probe_g5_inject4.R 2026-12-11), which differs from the IR's
  # flat q order (first index slowest, element (m, n) at (m-1)*N + n).
  set.seed(20261210)
  N <- 60L; G <- 5L
  gid <- sample(seq_len(G), N, replace = TRUE)
  d <- data.frame(y = rnorm(N, mean = 0.5 + 0.3 * gid, sd = 1),
                  x1 = rnorm(N), g = factor(gid))
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x1 + (1 + x1 || g)), data = d,
                              family = stats::gaussian())
  p_z <- Filter(function(p) identical(p$name, "z_1"), ir$params)[[1]]
  Mz <- p_z$dim[1]; Nz <- p_z$dim[2]
  expect_identical(Mz, 2L)

  # synthetic sample (draws_table only needs draws_q + diagnostics)
  n_out <- 6L
  sample <- list(
    draws_q = matrix(stats::rnorm(n_out * ir$D), nrow = n_out),
    lp = rep(-100, n_out), stepsize = rep(0.9, n_out),
    energy = rep(100, n_out), accept = rep(0.9, n_out),
    divergent = rep(0L, n_out), treedepth = rep(2L, n_out),
    n_leapfrog = rep(10L, n_out), init_fail = 0L)

  M <- brmscuda:::.brmscuda_draws_table(ir, sample)
  vn <- brmscuda:::.brmscuda_csv_varnames(ir)
  expect_identical(names(M),
                   c("lp__", brmscuda:::.BRMSCUDA_DIAG_NAMES, vn))

  # z_1 columns: m-fastest order
  got <- grep("^z_1\\.", names(M), value = TRUE)
  exp <- character(0)
  for (n in seq_len(Nz)) for (m in seq_len(Mz))
    exp <- c(exp, sprintf("z_1.%d.%d", m, n))
  expect_identical(got, exp)

  # values: CSV column (m, n) carries q-order element (m-1)*N + n
  X <- brmscuda:::.brmscuda_constrain_draws(ir, sample$draws_q)
  for (n in seq_len(Nz)) for (m in seq_len(Mz)) {
    expect_equal(M[[sprintf("z_1.%d.%d", m, n)]],
                 X$z_1[, (m - 1L) * Nz + n], tolerance = 1e-15)
  }
})