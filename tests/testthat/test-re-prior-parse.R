# Prior parser tests for RE group-level sd priors (P3.7 stage 2).
#
# Source of truth: prior_summary(brm(empty = TRUE)) of y ~ x + (1|g), whose
# structure is pinned in development notes: the sd prior is class "sd"
# carrying a `group` column, plus per-coef rows; the default is
# student_t(3, 0, 2.5) with the 0-truncation term
# (- student_t_lccdf(0 | 3, 0, 2.5)).
#
# These run brm(empty = TRUE) skeletons only — no sampling, no GPU, no Stan
# compilation (same convention as test-ir.R).

set.seed(20261211)
d_re <- data.frame(
  y = rnorm(60),
  x = rnorm(60),
  g = factor(sample(letters[1:5], 60, replace = TRUE))
)

test_that("prior_summary of y ~ x + (1|g) carries class-sd rows with a group column", {
  skel <- suppressMessages(brms::brm(brms::bf(y ~ x + (1 | g)), data = d_re,
                                     family = stats::gaussian(), empty = TRUE))
  ps <- brms::prior_summary(skel)
  sd_rows <- ps[ps$class == "sd", , drop = FALSE]
  expect_gt(nrow(sd_rows), 0L)
  # the group column is populated for sd rows (the grouping-factor name)
  expect_true(any(nzchar(sd_rows$group)))
  # a global row (coef == "", group == "") carries the default prior + lb = 0
  global_rows <- sd_rows[!nzchar(sd_rows$coef) & !nzchar(sd_rows$group), ,
                         drop = FALSE]
  expect_identical(nrow(global_rows), 1L)
  expect_equal(brmscuda:::.brmscuda_parse_prior_string(global_rows$prior),
               list(dist = "student_t", args = c(3, 0, 2.5)))
  expect_identical(as.numeric(global_rows$lb), 0)
  # per-coef rows (coef != "", group != "") exist alongside the group rows
  expect_true(any(nzchar(sd_rows$coef) & nzchar(sd_rows$group)))
  # per-group rows (coef == "", group != "") exist (one per grouping factor)
  expect_true(any(!nzchar(sd_rows$coef) & nzchar(sd_rows$group)))
})

test_that("resolver accepts class 'sd' and resolves the (1|g) default prior", {
  skel <- suppressMessages(brms::brm(brms::bf(y ~ x + (1 | g)), data = d_re,
                                     family = stats::gaussian(), empty = TRUE))
  ps <- brms::prior_summary(skel)
  # item 8: the resolver takes the family's global class (gaussian -> sigma)
  res <- brmscuda:::.brmscuda_resolve_priors(ps, coef_names = "x",
                                             global_cls = "sigma")
  # sd entry exists with exactly one group (the (1|g) scope)
  expect_false(is.null(res$sd))
  expect_identical(length(res$sd$groups), 1L)
  g <- names(res$sd$groups)
  # effective base prior for the group: student_t(3, 0, 2.5)
  base <- res$sd$groups[[g]]$base
  expect_false(is.null(base))
  expect_identical(base$dist, "student_t")
  expect_equal(base$args, c(3, 0, 2.5))
  expect_identical(base$type, 2L)  # PRIOR_STUDENT_T
  # class bound: lb = 0 (Stan declares vector<lower=0>[M_1] sd_1)
  expect_identical(res$sd$lb, 0)
  expect_identical(res$sd$ub, Inf)
  # the FE classes resolve as before (no regression from the sd extension)
  expect_false(is.null(res$Intercept))
  expect_false(is.null(res$sigma))
  expect_false(is.null(res$b))
})

test_that("sd 0-truncation term equals -student_t_lccdf(0 | 3, 0, 2.5)", {
  # Stan emits `student_t_lpdf(sd_1 | 3, 0, 2.5) - 1 *
  # student_t_lccdf(0 | 3, 0, 2.5)` (PROGRESS.md item (A) pinned layout).
  # The truncation constant is -ncoef * lccdf(0 | 3, 0, 2.5); by the symmetry
  # of the t distribution around 0, lccdf(0) = log(0.5), so the constant is
  # ncoef * log(2).
  tc <- brmscuda:::.brmscuda_trunc_const
  expect_equal(tc("student_t", c(3, 0, 2.5), 0, Inf, 1, "sd_1"), log(2),
               tolerance = 1e-12)
  # direct cross-check against R's lccdf (the same rule prior_parse uses)
  expect_equal(tc("student_t", c(3, 0, 2.5), 0, Inf, 1, "sd_1"),
               -stats::pt(0, df = 3, lower.tail = FALSE, log.p = TRUE),
               tolerance = 1e-12)
  # ncoef scaling (the - ncoef * lccdf factor brms vectorizes over M_1)
  expect_equal(tc("student_t", c(3, 0, 2.5), 0, Inf, 2, "sd_1"), 2 * log(2),
               tolerance = 1e-12)
})

test_that("group column stays rejected for non-sd classes", {
  # hand-crafted table: class "b" row with a non-empty group must still be a
  # hard error (only class "sd" may carry group)
  ps <- data.frame(
    prior = c("normal(0, 1)", "normal(0, 1)"),
    class = c("b", "b"),
    coef = c("", "x"),
    group = c("g", ""),
    lb = c("", ""),
    ub = c("", ""),
    tag = c("", ""),
    stringsAsFactors = FALSE
  )
  expect_error(brmscuda:::.brmscuda_resolve_priors(ps, coef_names = "x"),
               "non-empty 'group' column")
})

test_that("RE support reaches the IR (stage 3 intercepts; items 4-5 slopes)", {
  # stage 2 pinned (1|g) as unsupported; stage 3 enables gaussian (1|g) in the
  # IR (standata allowlist J_1/Z_1_1/N_1/M_1/NC_1 + .brmscuda_a0_check scope);
  # item 4 enables the M_t == 2 DIAGONAL form — (x||g) and (1+x||g) (brms
  # expands the bare slope to an implicit intercept + slope, M_1 = 2);
  # item 5 enables the CORRELATED (1+x|g) (class-L LKJ(1) row).
  # The IR layout itself is pinned in test-re-ir.R and
  # inst/validation/check_re_layout.R; here only the gating boundary.
  chk <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 | g)), data = d_re,
                                  family = stats::gaussian())
  expect_true(chk$supported)
  expect_identical(chk$reasons, character(0))
  expect_false(is.null(chk$ir$re))
  # item 4: (x||g) is the M_1 = 2 diagonal form — now SUPPORTED.
  chk2 <- brmscuda::brmscuda_check(brms::bf(y ~ x + (x || g)), data = d_re,
                                   family = stats::gaussian())
  expect_true(chk2$supported)
  expect_identical(chk2$ir$re$M_1, 2L)
  # The CORRELATED (1+x|g) carries the SAME standata (M_1 = 2, NC_1 = 1) but
  # brms adds a class-"L" prior row (lkj_corr_cholesky) — item 5 enables it
  # for the single M_1 == 2 term with the default LKJ(eta = 1).
  chk3 <- brmscuda::brmscuda_check(brms::bf(y ~ x + (1 + x | g)), data = d_re,
                                   family = stats::gaussian())
  expect_true(chk3$supported)
  expect_identical(chk3$ir$re$corr_t, TRUE)
  expect_equal(chk3$ir$re$corr_eta, 1)
})