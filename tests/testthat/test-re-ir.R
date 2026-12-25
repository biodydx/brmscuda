# IR builder tests for the RE random intercept (P3.7 stage 3).
#
# Layout source of truth: the pinned Stan layout (development notes,
# probe_re_layout.out):
#   parameters {
#     vector[Kc] b;  real Intercept;  real<lower=0> sigma;
#     vector<lower=0>[M_1] sd_1;      // group-level standard deviations
#     array[M_1] vector[N_1] z_1;     // standardized group-level effects
#   }
# The skeleton comparison against a real CmdStan compile (incl. the flat-vs-
# array presentation of z_1) lives in inst/validation/check_re_layout.R;
# these assertions pin the IR side (fast, no Stan).

set.seed(20261212)
d_re <- data.frame(
  y = rnorm(60),
  x = rnorm(60),
  g = factor(sample(letters[1:5], 60, replace = TRUE))
)

test_that("RE IR: parameter layout mirrors the pinned Stan layout", {
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 | g)), data = d_re,
                              family = stats::gaussian())
  # Stan declaration order: b, Intercept, sigma, sd_1, z_1
  expect_identical(vapply(ir$params, function(p) p$name, character(1)),
                   c("b", "Intercept", "sigma", "sd_1", "z_1"))
  # sizes: Kc = 1 (y ~ x centered), scalars 1/1, sd_1 = M_1 = 1,
  # z_1 = M_1 * N_1 = 5 (flat layout over the array)
  expect_identical(vapply(ir$params, function(p) p$size, integer(1)),
                   c(1L, 1L, 1L, 1L, 5L))
  # q offsets are consecutive over D = 1 + 1 + 1 + 1 + 5 = 9
  expect_identical(vapply(ir$params, function(p) p$q_offset, integer(1)),
                   c(0L, 1L, 2L, 3L, 4L))
  expect_identical(ir$D, 9L)

  # sd_1: vector<lower=0>[M_1] -> LB transform with lb = 0, is_vector = TRUE
  # (a vector even when M_1 == 1 — never size == 1)
  p <- ir$params[[4L]]
  expect_identical(p$name, "sd_1")
  expect_identical(p$transform, 1L)
  expect_identical(p$lb, 0)
  expect_true(isTRUE(p$is_vector))

  # z_1: array[M_1] vector[N_1] -> identity transform, flat q layout of
  # M_1 * N_1 elements; `dim` records the array structure for the
  # skeleton/CSV name machinery
  p <- ir$params[[5L]]
  expect_identical(p$name, "z_1")
  expect_identical(p$transform, 0L)
  expect_identical(p$size, 5L)
  expect_identical(p$dim, c(1L, 5L))
  expect_true(isTRUE(p$is_vector))

  # family/likelihood unchanged (gaussian, code 2)
  expect_identical(ir$family$name, "gaussian")
  expect_identical(ir$likelihood$code, 2L)
})

test_that("RE IR: ir$re carries the standata RE block", {
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 | g)), data = d_re,
                              family = stats::gaussian())
  re <- ir$re
  expect_false(is.null(re))
  expect_identical(re$M_1, 1L)
  expect_identical(re$N_1, 5L)
  expect_identical(length(re$J_1), 60L)
  expect_true(all(re$J_1 >= 1L & re$J_1 <= 5L))
  # item 4: Z_t is stored FLAT — the M_t design columns concatenated
  # column-major. For a random intercept (M_1 == 1) that is just the
  # all-ones column.
  expect_identical(length(re$Z_1), 60L)
  expect_true(all(re$Z_1 == 1))
  # J_1 matches the grouping factor's integer codes
  expect_identical(re$J_1, as.integer(d_re$g))
})

test_that("RE IR: sd prior descriptor = student_t(3, 0, 2.5) + 0-truncation", {
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 | g)), data = d_re,
                              family = stats::gaussian())
  # Item 3: priors$sd is a PER-TERM list (one descriptor per group-level
  # term); the single (1|g) model has exactly one entry.
  expect_type(ir$priors$sd, "list")
  expect_length(ir$priors$sd, 1L)
  d <- ir$priors$sd[[1L]]
  expect_identical(d$type, 2L)  # PRIOR_STUDENT_T
  expect_equal(d$args, c(3, 0, 2.5))
  # truncation constant: -M_1 * student_t_lccdf(0 | 3, 0, 2.5) = log(2) for
  # M_1 = 1 (t-symmetry: lccdf(0) = log(0.5))
  expect_equal(d$trunc, log(2), tolerance = 1e-12)
})

test_that("RE IR: structure hash carries the RE bits", {
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 | g)), data = d_re,
                              family = stats::gaussian())
  str <- brmscuda:::.brmscuda_structure_string(ir)
  expect_true(grepl("re=1", str, fixed = TRUE))
  expect_true(grepl("reM=1:reN=5", str, fixed = TRUE))
  expect_true(grepl("priorSD:", str, fixed = TRUE))
  # a non-RE model keeps the old bits (re=0, no sd prior)
  ir0 <- brmscuda::brmscuda_ir(brms::bf(y ~ x), data = d_re,
                               family = stats::gaussian())
  str0 <- brmscuda:::.brmscuda_structure_string(ir0)
  expect_true(grepl("re=0", str0, fixed = TRUE))
  expect_false(grepl("priorSD:t=", str0, fixed = TRUE))
  expect_null(ir0$re)
})

test_that("RE IR: scope gate — the four families pass; item 4 slope terms", {
  # Item 2 widened the RE scope: bernoulli/poisson/binomial (1|g) are now
  # supported (layout/prior/gather are family-agnostic — pinned by
  # probe_re_families_layout.out).
  d_b <- d_re
  d_b$y <- as.numeric(d_b$y > 0)
  chk <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 | g)), data = d_b,
                                  family = brms::bernoulli())
  expect_true(chk$supported)
  expect_false(is.null(chk$ir$re))
  d_p <- d_re
  d_p$y <- as.integer(pmax(0, round(d_p$y)))
  chk_p <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 | g)), data = d_p,
                                    family = stats::poisson())
  expect_true(chk_p$supported)
  expect_false(is.null(chk_p$ir$re))
  d_bi <- d_re
  d_bi$y <- as.integer(d_bi$y > 0)
  d_bi$n <- rep(5L, nrow(d_bi))
  chk_b <- brmscuda::brmscuda_check(
    brms::bf(y | trials(n) ~ x + (1 | g)), data = d_bi,
    family = stats::binomial())
  expect_true(chk_b$supported)
  expect_false(is.null(chk_b$ir$re))
  # Item 4: (x||g) has M_1 = 2 — brms expands the bare slope form to an
  # implicit intercept + slope (Z_1_1 all ones, Z_1_2 = x; probed
  # 2026-12-11) — now SUPPORTED as a diagonal M_t = 2 term.
  chk2 <- brmscuda::brmscuda_check(brms::bf(y ~ x + (x || g)), data = d_re,
                                   family = stats::gaussian())
  expect_true(chk2$supported)
  expect_identical(chk2$ir$re$M_1, 2L)
  # Item 5: the CORRELATED form (1+x|g) — identical standata plus a class-"L"
  # lkj_corr_cholesky(eta) prior row — is now SUPPORTED for the single
  # M_1 == 2 term with brms's default eta == 1 (the engine bakes the LKJ
  # density as the constant do_lkj_constant(eta, K); other eta is a later
  # item and is rejected with a clear message).
  chk3 <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 + x | g)), data = d_re,
                                   family = stats::gaussian())
  expect_true(chk3$supported)
  expect_identical(chk3$ir$re$corr_t, TRUE)
  expect_equal(chk3$ir$re$corr_eta, 1)
  # item 7: lkj_corr_cholesky(eta = 2) is now SUPPORTED (the engine emits the
  # FULL cholesky LKJ density — constant + (2*eta-2)*log(L[2,2]) — exact for
  # any eta; the item-5 eta == 1 constant path stays byte-identical).
  chk4 <- brmscuda::brmscuda_check(
    brms::bf(y ~ x + (1 + x | g)), data = d_re, family = stats::gaussian(),
    prior = brms::prior(lkj_corr_cholesky(2), class = "cor"))
  expect_true(chk4$supported)
  expect_equal(chk4$ir$re$corr_eta, 2)
})

# ---- item 4: (1+x||g) diagonal slope term (M_t == 2) -------------------------

test_that("RE IR item 4: (1+x||g) builds the M_t == 2 diagonal layout", {
  # Pinned by stancode_slope_uncorr.txt + probe_ir_slope.out:
  # sd_1 = vector<lower=0>[2] (LB transform), z_1 = array[2] vector[N_1]
  # (flat q, identity), r_1_1/r_1_2 transformed parameters, sd prior
  # student_t(3, 0, 2.5) with the -2*lccdf(0|3, 0, 2.5) truncation.
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 + x || g)), data = d_re,
                              family = stats::gaussian())
  expect_identical(ir$re$T, 1L)
  expect_identical(ir$re$M_1, 2L)
  expect_identical(ir$re$N_1, 5L)
  expect_identical(vapply(ir$params, function(p) p$name, character(1)),
                   c("b", "Intercept", "sigma", "sd_1", "z_1"))
  # sizes: 1 + 1 + 1 + 2 + 2*5 = 15 = D; z_1 dim records array[2] vector[5]
  expect_identical(vapply(ir$params, function(p) p$size, integer(1)),
                   c(1L, 1L, 1L, 2L, 10L))
  expect_identical(ir$D, 15L)
  expect_identical(ir$params[[5L]]$dim, c(2L, 5L))
  # flat Z: intercept column (all ones) then the slope column (= raw x),
  # length M_1 * N
  expect_identical(length(ir$re$Z_1), 120L)
  expect_true(all(ir$re$Z_1[1:60] == 1))
  expect_identical(ir$re$Z_1[61:120], as.numeric(d_re$x))
  # sd prior: student_t(3, 0, 2.5); trunc = -M_1 * lccdf(0|3, 0, 2.5)
  # = 2 * log(2) (t-symmetry: lccdf(0) = log(0.5))
  d <- ir$priors$sd[[1L]]
  expect_identical(d$type, 2L)
  expect_equal(d$trunc, 2 * log(2), tolerance = 1e-12)
  # structure hash carries the M_1 = 2 term
  str <- brmscuda:::.brmscuda_structure_string(ir)
  expect_true(grepl("reM=2:reN=5", str, fixed = TRUE))
})

# ---- item 5: (1+x|g) correlated RE (cholesky_factor_corr + LKJ(1)) ----------

test_that("RE IR item 5: (1+x|g) builds the correlated M_t == 2 layout", {
  # Pinned by stancode_re_corr5.txt + probe_item5_cv.R: sd_1 =
  # vector<lower=0>[2] (LB), z_1 = matrix[2, N_1] COLUMN-major (dim = NULL —
  # the q order IS the Stan flattening order, no transpose), L_1 =
  # cholesky_factor_corr[2] (K(K-1)/2 = 1 free q under the matrix-level
  # transform 4), r_1 = transpose(diag_pre_multiply(sd_1, L_1) * z_1) tpar,
  # LKJ(1) prior baked as the constant do_lkj_constant(1, 2).
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 + x | g)), data = d_re,
                              family = stats::gaussian())
  expect_identical(ir$re$T, 1L)
  expect_identical(ir$re$M_1, 2L)
  expect_identical(ir$re$N_1, 5L)
  expect_identical(ir$re$corr_t, TRUE)
  expect_equal(ir$re$corr_eta, 1)
  expect_identical(vapply(ir$params, function(p) p$name, character(1)),
                   c("b", "Intercept", "sigma", "sd_1", "z_1", "L_1"))
  # sizes: 1 + 1 + 1 + 2 + 2*5 + 1 = 16 = D; offsets consecutive
  expect_identical(vapply(ir$params, function(p) p$size, integer(1)),
                   c(1L, 1L, 1L, 2L, 10L, 1L))
  expect_identical(ir$D, 16L)
  expect_identical(vapply(ir$params, function(p) p$q_offset, integer(1)),
                   c(0L, 1L, 2L, 3L, 5L, 15L))
  # z_1: identity, NO dim (column-major q == Stan matrix flattening),
  # csv_dim records the Stan matrix shape for the CSV names
  p <- ir$params[[5L]]
  expect_identical(p$name, "z_1")
  expect_identical(p$transform, 0L)
  expect_null(p$dim)
  expect_identical(p$csv_dim, c(2L, 5L))
  # L_1: matrix-level transform 4, K = 2, constrained shape 2 x 2 in the CSV
  p <- ir$params[[6L]]
  expect_identical(p$name, "L_1")
  expect_identical(p$transform, 4L)
  expect_identical(p$K, 2L)
  expect_identical(p$csv_dim, c(2L, 2L))
  # flat Z unchanged (intercept + slope columns)
  expect_identical(length(ir$re$Z_1), 120L)
  expect_true(all(ir$re$Z_1[1:60] == 1))
  expect_identical(ir$re$Z_1[61:120], as.numeric(d_re$x))
  # sd prior: student_t(3, 0, 2.5); trunc = -2 * lccdf(0|3, 0, 2.5) = 2*log(2)
  d <- ir$priors$sd[[1L]]
  expect_identical(d$type, 2L)
  expect_equal(d$trunc, 2 * log(2), tolerance = 1e-12)
  # structure hash carries the correlated-term bits
  str <- brmscuda:::.brmscuda_structure_string(ir)
  expect_true(grepl("reM=2:reN=5:reCorr=1:reCorrEta=1", str, fixed = TRUE))
})

# ---- item 3: two group-level terms ((1|g1)+(1|g2) and nested (1|g1/g2)) ----

set.seed(20261213)
d_re2 <- d_re
d_re2$g2 <- factor(sample(letters[21:24], 60, replace = TRUE))

test_that("RE IR item 3: (1|g1)+(1|g2) builds the interleaved two-term layout", {
  # Pinned by probe_re_multi_layout.out: Stan declares
  # sd_1/z_1/sd_2/z_2 interleaved, tpar order r_1_1 < r_2_1 < lprior.
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 | g) + (1 | g2)),
                              data = d_re2, family = stats::gaussian())
  expect_identical(ir$re$T, 2L)
  expect_identical(vapply(ir$params, function(p) p$name, character(1)),
                   c("b", "Intercept", "sigma", "sd_1", "z_1",
                     "sd_2", "z_2"))
  expect_identical(vapply(ir$params, function(p) p$size, integer(1)),
                   c(1L, 1L, 1L, 1L, 5L, 1L, 4L))
  # D = 1 + 1 + 1 + 1 + 5 + 1 + 4 = 14, offsets consecutive
  expect_identical(ir$D, 14L)
  expect_identical(vapply(ir$params, function(p) p$q_offset, integer(1)),
                   c(0L, 1L, 2L, 3L, 4L, 9L, 10L))
  # sd_2 is an LB-transformed vector (is_vector even at size 1)
  p <- ir$params[[6L]]
  expect_identical(p$transform, 1L)
  expect_identical(p$lb, 0)
  expect_true(isTRUE(p$is_vector))
  # z_2 dim records array[M_2] vector[N_2]
  expect_identical(ir$params[[7L]]$dim, c(1L, 4L))
  # per-term sd priors: two student_t(3, 0, 2.5) descriptors
  expect_length(ir$priors$sd, 2L)
  for (d in ir$priors$sd) {
    expect_identical(d$type, 2L)
    expect_equal(d$args, c(3, 0, 2.5))
    expect_equal(d$trunc, log(2), tolerance = 1e-12)
  }
  # structure hash carries both terms
  str <- brmscuda:::.brmscuda_structure_string(ir)
  expect_true(grepl("reM=1,1:reN=5,4", str, fixed = TRUE))
})

test_that("RE IR item 3: nested (1|g/g2) is two terms (outer + interaction)", {
  # brms expands (1|g/g2) to (1|g) + (1|g:g2) — pinned by
  # probe_re_multi_layout.out (N_2 = 23 interaction levels there).
  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 | g/g2)), data = d_re2,
                              family = stats::gaussian())
  expect_identical(ir$re$T, 2L)
  expect_identical(ir$re$group_names, c("g", "g:g2"))
  expect_identical(vapply(ir$params, function(p) p$name, character(1)),
                   c("b", "Intercept", "sigma", "sd_1", "z_1",
                     "sd_2", "z_2"))
})

test_that("RE IR item 3: brmscuda_check accepts both two-term forms", {
  chk_m <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 | g) + (1 | g2)),
                                    data = d_re2, family = stats::gaussian())
  expect_true(chk_m$supported)
  expect_identical(chk_m$ir$re$T, 2L)
  chk_n <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 | g/g2)),
                                    data = d_re2, family = stats::gaussian())
  expect_true(chk_n$supported)
  expect_identical(chk_n$ir$re$T, 2L)
})

# ---- item 6: gr(g, by=) by-factor-grouped random intercepts -----------------

test_that("RE IR item 6: (1|gr(g, by=by)) builds the by-grouped sd layout", {
  # Pinned by probe_gr_by_full.out: sd_1 = matrix<lower=0>[M_1,
  # Nby_1] (LB, COLUMN-major q — element (coeff m, by level b) at q offset
  # (b-1)*M_1 + m, so the q order equals Stan's matrix flattening), z_1 =
  # array[M_1] vector[N_1] (row-major flat q), standata adds Nby_1 + Jby_1
  # (array[N_1] by level per group); gather sd_1[m, Jby_1[group]]; sd prior
  # student_t(3, 0, 2.5) over to_vector(sd_1) with the truncation coeff =
  # M_1 (NOT M_1*Nby_1).
  set.seed(20261212)
  n <- 60L
  by_lab <- rep(c("A", "B"), length.out = n)
  by <- factor(by_lab)
  # 4 group levels nested within each by level ("A_1".."A_4", "B_1".."B_4")
  g_lab <- character(n)
  for (bl in c("A", "B")) {
    idx <- which(by_lab == bl)
    g_lab[idx] <- paste0(bl, "_",
                         sample(seq_len(4L), length(idx), replace = TRUE))
  }
  g <- factor(g_lab)
  d_by <- data.frame(y = rnorm(n), x = rnorm(n), g = g, by = by)

  ir <- brmscuda::brmscuda_ir(brms::bf(y ~ x + (1 | gr(g, by = by))),
                              data = d_by, family = stats::gaussian())
  expect_identical(ir$re$T, 1L)
  expect_identical(ir$re$M_1, 1L)
  expect_identical(ir$re$N_1, 8L)
  expect_true(isTRUE(ir$re$by_t[1]))
  expect_identical(ir$re$Nby_t[1], 2L)
  Jby <- ir$re$Jby_t[[1]]
  expect_identical(length(Jby), 8L)
  # each group level's by level matches its "A_"/"B_" prefix
  expect_identical(Jby, unname(vapply(levels(g), function(gl)
    match(substr(gl, 1L, 1L), levels(by)), integer(1))))

  expect_identical(vapply(ir$params, function(p) p$name, character(1)),
                   c("b", "Intercept", "sigma", "sd_1", "z_1"))
  # sizes: 1 + 1 + 1 + (M_1*Nby = 2) + (M_1*N = 8) = 13 = D
  expect_identical(vapply(ir$params, function(p) p$size, integer(1)),
                   c(1L, 1L, 1L, 2L, 8L))
  expect_identical(ir$D, 13L)
  # sd_1: matrix[1, 2] — csv_dim, by flag, Nby
  p_sd <- ir$params[[4L]]
  expect_identical(p_sd$size, 2L)
  expect_identical(p_sd$transform, 1L)
  expect_true(isTRUE(p_sd$by))
  expect_identical(p_sd$Nby, 2L)
  expect_identical(p_sd$csv_dim, c(1L, 2L))
  # z_1: array[1] vector[8] row-major flat q
  p_z <- ir$params[[5L]]
  expect_identical(p_z$size, 8L)
  expect_identical(p_z$dim, c(1L, 8L))
  # sd prior student_t(3, 0, 2.5); trunc coeff = M_1 = 1 -> log(2)
  d <- ir$priors$sd[[1L]]
  expect_identical(d$type, 2L)
  expect_equal(d$trunc, log(2), tolerance = 1e-12)
  # structure hash carries the by bits
  str <- brmscuda:::.brmscuda_structure_string(ir)
  expect_true(grepl(":reBy=1:reNby=2", str, fixed = TRUE))
  # check gate accepts the by form
  chk <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 | gr(g, by = by))),
                                  data = d_by, family = stats::gaussian())
  expect_true(chk$supported)
})

# ---- item 7: group-specific sd priors ----------------------------------------

test_that("RE IR item 7: group-specific sd priors resolve per term", {
  # brms emits each group term's sd prior SEPARATELY (Stan: student_t_lpdf
  # (sd_1 | 3, 0, 1) and cauchy_lpdf(sd_2 | 0, 2), each with its own
  # -M_t*lccdf(0) truncation); the IR's per-term sd resolution carries them
  # (pinned by probe_item7_priors.out case a + probe_item7_ir.out).
  set.seed(20261212)
  n <- 60L
  d7 <- data.frame(y = rnorm(n), x = rnorm(n),
                   g1 = factor(sample(letters[1:3], n, replace = TRUE)),
                   g2 = factor(sample(letters[4:5], n, replace = TRUE)))
  ir <- brmscuda::brmscuda_ir(
    brms::bf(y ~ x + (1 | g1) + (1 | g2)), data = d7, family = stats::gaussian(),
    prior = c(brms::prior(student_t(3, 0, 1), class = "sd", group = "g1"),
              brms::prior(cauchy(0, 2), class = "sd", group = "g2")))
  expect_identical(ir$re$T, 2L)
  expect_identical(ir$re$group_names, c("g1", "g2"))
  expect_identical(length(ir$priors$sd), 2L)
  # term 1: student_t(3, 0, 1); term 2: cauchy(0, 2); each M_t = 1 so the
  # truncation is the single-element -lccdf(0) constant = log(2)
  expect_identical(ir$priors$sd[[1L]]$type, 2L)
  expect_equal(ir$priors$sd[[1L]]$args, c(3, 0, 1))
  expect_equal(ir$priors$sd[[1L]]$trunc, log(2), tolerance = 1e-12)
  expect_identical(ir$priors$sd[[2L]]$type, 3L)
  expect_equal(ir$priors$sd[[2L]]$args, c(0, 2))
  expect_equal(ir$priors$sd[[2L]]$trunc, log(2), tolerance = 1e-12)
  chk <- brmscuda::brmscuda_check(
    brms::bf(y ~ x + (1 | g1) + (1 | g2)), data = d7, family = stats::gaussian(),
    prior = c(brms::prior(student_t(3, 0, 1), class = "sd", group = "g1"),
              brms::prior(cauchy(0, 2), class = "sd", group = "g2")))
  expect_true(chk$supported)
})