# IR builder + prior parser tests (plan section 5 feature loop step 3).
#
# These run brm(empty = TRUE) skeletons — no sampling, no GPU, no Stan
# compilation — so they are fast and CRAN-safe. The layout assertion against
# the CmdStan variable_skeleton and the logp/grad parity against cmdstanr
# live in inst/validation/ (G2), not here.
#
# Notes:
# - brms::prior() uses NSE (match.call + deparse); here we use the string API
#   brms::prior_string() to stay explicit and codetools-clean.
# - gaussian()/binomial()/poisson() are STATS family constructors (plain
#   'family' objects that brms accepts); bernoulli()/student() are brms's.
#   The IR resolves the family from the brm(empty = TRUE) skeleton either way.

set.seed(99)
d_bern <- data.frame(y = rbinom(50, 1, plogis(0.5)),
                     x1 = rnorm(50), x2 = rnorm(50))
d_gauss <- data.frame(y = rnorm(50), x1 = rnorm(50), x2 = rnorm(50))
d_bin <- data.frame(y = rbinom(50, 5, plogis(0.5)), x1 = rnorm(50))
d_pois <- data.frame(y = rpois(50, 2), x1 = rnorm(50))

test_that("prior strings parse to (dist, args)", {
  expect_identical(brmscuda:::.brmscuda_parse_prior_string("normal(0, 2)")$dist,
                   "normal")
  expect_identical(brmscuda:::.brmscuda_parse_prior_string("normal(0, 2)")$args,
                   c(0, 2))
  expect_identical(
    brmscuda:::.brmscuda_parse_prior_string("student_t(3, 0.4, 2.5)")$args,
    c(3, 0.4, 2.5))
  expect_identical(brmscuda:::.brmscuda_parse_prior_string("")$dist, "flat")
  expect_identical(brmscuda:::.brmscuda_parse_prior_string("(flat)")$dist,
                   "flat")
  # R math expressions in args are evaluated
  expect_equal(
    brmscuda:::.brmscuda_parse_prior_string("normal(0, max(1, 2))")$args[2], 2)
  expect_error(brmscuda:::.brmscuda_parse_prior_string("normal(0,)"),
               "cannot evaluate arguments")
})

test_that("truncation constants match brms stan_target_prior rule", {
  tc <- brmscuda:::.brmscuda_trunc_const
  # lb only: -ncoef * lccdf(lb | args)
  # normal(0,1) at 0: -log(0.5) = log(2) exactly (symmetry)
  expect_equal(tc("normal", c(0, 1), 0, Inf, 1, "t"), log(2),
               tolerance = 1e-12)
  # student_t(3, 0, 2.5) at 0 (the default sigma prior case): log(2)
  expect_equal(tc("student_t", c(3, 0, 2.5), 0, Inf, 1, "t"), log(2),
               tolerance = 1e-12)
  expect_equal(tc("cauchy", c(0, 1), 0, Inf, 1, "t"), log(2),
               tolerance = 1e-12)
  # double_exponential(0, 1) at 0: Stan branch x >= mu -> LOG_HALF - 0
  expect_equal(tc("double_exponential", c(0, 1), 0, Inf, 1, "t"), log(2),
               tolerance = 1e-12)
  # gamma(2, 0.5): natural support (0, Inf); par lb = 0 -> NO truncation
  expect_identical(tc("gamma", c(2, 0.5), 0, Inf, 1, "t"), 0)
  # ub only: -ncoef * lcdf(ub | args)
  expect_equal(tc("normal", c(0, 1), -Inf, 0, 1, "t"), log(2),
               tolerance = 1e-12) # lcdf(0) = log(0.5)
  # both: -ncoef * log_diff_exp(lcdf(ub), lcdf(lb))
  a <- pnorm(1, 0, 1, log.p = TRUE)
  b <- pnorm(-1, 0, 1, log.p = TRUE)
  ldiff <- a + log1p(-exp(b - a)) # log_diff_exp(a, b), a > b
  expect_equal(tc("normal", c(0, 1), -1, 1, 1, "t"), -ldiff,
               tolerance = 1e-12)
  # ncoef scaling
  expect_equal(tc("normal", c(0, 1), 0, Inf, 2, "t"), 2 * log(2),
               tolerance = 1e-12)
  # flat contributes nothing
  expect_identical(tc("flat", numeric(0), 0, Inf, 1, "t"), 0)
})

test_that("IR mirrors the Stan layout for gaussian defaults", {
  ir <- brmscuda_ir(brms::bf(y ~ x1 + x2), data = d_gauss,
                    family = gaussian())
  expect_identical(ir$family$name, "gaussian")
  expect_identical(vapply(ir$params, function(p) p$name, ""),
                   c("b", "Intercept", "sigma"))
  expect_identical(ir$D, 4L) # Kc=2 + Intercept + sigma
  expect_identical(ir$params[[1]]$transform, 0L) # b: identity
  expect_identical(ir$params[[3]]$transform, 1L) # sigma: lb (Stan <lower=0>)
  expect_identical(ir$params[[3]]$lb, 0)
  # default b prior is FLAT (fixes legacy B2)
  expect_true(all(vapply(ir$priors$b$descs,
                         function(dd) dd$type == 0L, logical(1))))
  # default Intercept prior: data-dependent student_t(3, median-ish, 2.5)
  expect_identical(ir$priors$Intercept$type, 2L)
  # default sigma prior student_t(3, 0, 2.5) truncated at lb=0 -> log(2)
  expect_equal(ir$priors$sigma$trunc, log(2), tolerance = 1e-12)
  # Xc centering matches Stan's transformed-data computation
  expect_lt(max(abs(ir$data$Xc -
                    (ir$data$X[, -1] -
                       matrix(colMeans(ir$data$X[, -1]), 50, 2, byrow = TRUE)))),
            1e-12)
})

test_that("prior lb=0 bounds the parameter and truncates (fixes B8)", {
  ir <- brmscuda_ir(brms::bf(y ~ x1 + x2), data = d_bern,
                    family = brms::bernoulli(),
                    prior = brms::prior_string("normal(0, 1)", class = "b",
                                               lb = 0))
  expect_identical(ir$params[[1]]$transform, 1L) # LB: vector<lower=0>[Kc]
  expect_identical(ir$params[[1]]$lb, 0)
  # per-element constant -lccdf(0|0,1) = log(2); sums to brms's -2*lccdf(0)
  expect_equal(unname(vapply(ir$priors$b$descs, function(dd) dd$trunc,
                             numeric(1))),
               c(log(2), log(2)), tolerance = 1e-12)
})

test_that("bounded Intercept prior bounds the Intercept and truncates", {
  # brms turns class-level prior bounds on Intercept into Stan parameter
  # bounds (real<lower=0> Intercept) + truncation constant — verified against
  # stancode() in probe_intercept_bounds.out (2026-12-10).
  ir <- brmscuda_ir(brms::bf(y ~ x1), data = d_bern,
                    family = brms::bernoulli(),
                    prior = c(
                      brms::prior_string("normal(0, 1)", class = "Intercept",
                                         lb = 0),
                      brms::prior_string("normal(0, 1)", class = "b")))
  ip <- ir$params[[2]]
  expect_identical(ip$name, "Intercept")
  expect_identical(ip$transform, 1L) # LB
  expect_identical(ip$lb, 0)
  expect_true(is.infinite(ip$ub))
  # truncation: -1 * normal_lccdf(0 | 0, 1) = log(2)
  expect_equal(ir$priors$Intercept$trunc, log(2), tolerance = 1e-12)
  # b is unaffected (its prior carries no bounds)
  expect_identical(ir$params[[1]]$transform, 0L)
  # brms itself rejects explicit Intercept priors on no-intercept models,
  # so the IR never sees that combination; default-prior rows must not leak.
  ir2 <- suppressWarnings(
    brmscuda_ir(brms::bf(y ~ 0 + x1), data = d_bern,
                family = brms::bernoulli()))
  expect_false(ir2$has_intercept)
  expect_null(ir2$priors$Intercept)
})

test_that("two-sided bounds select the LUB transform", {
  ir <- brmscuda_ir(brms::bf(y ~ x1), data = d_bern,
                    family = brms::bernoulli(),
                    prior = brms::prior_string("normal(0, 1)", class = "b",
                                               lb = -1, ub = 1))
  expect_identical(ir$params[[1]]$transform, 3L)
  a <- pnorm(1, 0, 1, log.p = TRUE)
  b <- pnorm(-1, 0, 1, log.p = TRUE)
  expect_equal(ir$priors$b$descs[[1]]$trunc,
               -(a + log1p(-exp(b - a))), tolerance = 1e-12)
})

test_that("coef-specific priors override the base prior", {
  ir <- brmscuda_ir(brms::bf(y ~ x1 + x2), data = d_bern,
                    family = brms::bernoulli(),
                    prior = c(
                      brms::prior_string("cauchy(0, 2)", class = "b",
                                         coef = "x1"),
                      brms::prior_string("normal(0, 1)", class = "b")))
  types <- vapply(ir$priors$b$descs, function(dd) dd$type, integer(1))
  expect_identical(unname(types[["x1"]]), 3L) # cauchy
  expect_identical(unname(types[["x2"]]), 1L) # normal (base)
  expect_identical(ir$priors$b$descs[["x1"]]$trunc, 0) # unbounded param
})

test_that("no-intercept models use the raw design and no Intercept param", {
  ir <- brmscuda_ir(brms::bf(y ~ 0 + x1 + x2), data = d_bern,
                    family = brms::bernoulli())
  expect_false(ir$has_intercept)
  expect_identical(ir$D, 2L)
  expect_identical(length(ir$params), 1L)
  expect_identical(ir$params[[1]]$size, 2L)
  expect_identical(ir$data$Xc, ir$data$X)
  expect_identical(length(ir$data$means_X), 0L)
})

test_that("binomial carries trials; poisson has no sigma", {
  ir <- brmscuda_ir(brms::bf(y | trials(5) ~ x1), data = d_bin,
                    family = binomial())
  expect_true(ir$likelihood$has_trials)
  expect_true(is.integer(ir$data$trials))
  expect_true(all(ir$data$trials == 5L))
  expect_identical(ir$D, 2L) # Kc=1 + Intercept

  ir2 <- brmscuda_ir(brms::bf(y ~ x1), data = d_pois, family = poisson())
  expect_identical(ir2$D, 2L)
  expect_identical(vapply(ir2$params, function(p) p$name, ""),
                   c("b", "Intercept"))
  # item 8: poisson has no family global parameter
  expect_null(ir2$global)
})

test_that("item 8: gamma(log) global parameter is shape (family-driven)", {
  # The global dispersion/shape slot is a family descriptor
  # (.BRMSCUDA_FAMILY_GLOBAL), no longer hardcoded gaussian sigma: gamma(log)
  # declares real<lower=0> shape (Stan layout pinned by G2 a32,
  # stancode_item8_gamma.txt).
  set.seed(8)
  x1 <- rnorm(60)
  d_gamma <- data.frame(
    y = rgamma(60, shape = 2.5, rate = 2.5 / exp(0.3 + 0.8 * x1)),
    x1 = x1)
  ir <- brmscuda_ir(brms::bf(y ~ x1), data = d_gamma,
                    family = brms::brmsfamily("gamma", "log"))
  expect_identical(ir$family$name, "gamma")
  expect_identical(ir$family$link, "log")
  expect_identical(ir$family$code, 4L)
  expect_identical(ir$global$name, "shape")
  expect_identical(ir$global$lb, 0)
  expect_identical(vapply(ir$params, function(p) p$name, ""),
                   c("b", "Intercept", "shape"))
  sp <- ir$params[[3L]]
  expect_identical(sp$transform, 1L) # LB (real<lower=0>)
  expect_identical(sp$lb, 0)
  expect_identical(sp$q_offset, 2L)
  # brms default shape prior gamma(0.01, 0.01) -> engine type 6
  expect_identical(ir$priors$shape$type, 6L)
  expect_identical(ir$priors$shape$args, c(0.01, 0.01))
  # gaussian keeps sigma as its global parameter
  ir_g <- brmscuda_ir(brms::bf(y ~ x1), data = d_gauss, family = gaussian())
  expect_identical(ir_g$global$name, "sigma")
  expect_identical(ir_g$global$lb, 0)
})

test_that("item 9a: 0- and 1-global-param Tier A families and inv_gamma prior", {
  set.seed(9)
  x1 <- rnorm(60)
  d_pos <- data.frame(y = rexp(60, 1), x1 = x1)
  d_cnt <- data.frame(y = rpois(60, 3), x1 = x1)
  d_unit <- data.frame(y = rbeta(60, 2, 2), x1 = x1)

  ir_exp <- brmscuda_ir(brms::bf(y ~ x1), d_pos, family = brms::exponential())
  expect_null(ir_exp$global)
  expect_identical(ir_exp$D, 2L)

  ir_geo <- brmscuda_ir(brms::bf(y ~ x1), d_cnt, family = brms::geometric())
  expect_null(ir_geo$global)
  expect_identical(ir_geo$D, 2L)

  ir_ln <- brmscuda_ir(brms::bf(y ~ x1), d_pos, family = brms::lognormal())
  expect_identical(ir_ln$global$name, "sigma")
  expect_identical(ir_ln$D, 3L)

  ir_wb <- brmscuda_ir(brms::bf(y ~ x1), d_pos, family = brms::weibull())
  expect_identical(ir_wb$global$name, "shape")
  expect_identical(ir_wb$D, 3L)

  ir_nb <- brmscuda_ir(brms::bf(y ~ x1), d_cnt, family = brms::negbinomial())
  expect_identical(ir_nb$global$name, "shape")
  expect_identical(ir_nb$priors$shape$type, 8L) # inv_gamma
  expect_identical(ir_nb$priors$shape$args, c(0.4, 0.3))

  ir_nb2 <- brmscuda_ir(brms::bf(y ~ x1), d_cnt,
                        family = brms::brmsfamily("negbinomial2"))
  expect_identical(ir_nb2$global$name, "sigma")
  expect_identical(ir_nb2$priors$sigma$type, 6L) # gamma

  ir_beta <- brmscuda_ir(brms::bf(y ~ x1), d_unit, family = brms::Beta())
  expect_identical(ir_beta$global$name, "phi")
  expect_identical(ir_beta$D, 3L)
})

test_that("item 9b: 2-global-param Tier A families (student, skew_normal)", {
  ir_st <- brmscuda_ir(brms::bf(y ~ x1), d_gauss, family = brms::student())
  expect_identical(ir_st$family$name, "student")
  expect_identical(ir_st$global$name, "sigma")
  expect_identical(ir_st$global2$name, "nu")
  expect_identical(ir_st$D, 4L)
  expect_identical(vapply(ir_st$params, function(p) p$name, ""),
                   c("b", "Intercept", "sigma", "nu"))
  expect_identical(ir_st$params[[4L]]$transform, 1L)
  expect_identical(ir_st$params[[4L]]$lb, 1)
  expect_identical(ir_st$priors$nu$type, 6L) # gamma(2, 0.1) truncated at lb=1
  expect_gt(ir_st$priors$nu$trunc, 0)

  ir_sn <- brmscuda_ir(brms::bf(y ~ x1), d_gauss, family = brms::skew_normal())
  expect_identical(ir_sn$family$name, "skew_normal")
  expect_identical(ir_sn$global$name, "sigma")
  expect_identical(ir_sn$global2$name, "alpha")
  expect_identical(ir_sn$D, 4L)
  expect_identical(vapply(ir_sn$params, function(p) p$name, ""),
                   c("b", "Intercept", "sigma", "alpha"))
  expect_identical(ir_sn$params[[4L]]$transform, 0L)
  expect_identical(ir_sn$params[[4L]]$lb, -Inf)
  expect_identical(ir_sn$params[[4L]]$ub, Inf)
  expect_identical(ir_sn$priors$alpha$type, 1L) # normal(0, 4)
  expect_identical(ir_sn$priors$alpha$trunc, 0)
})

test_that("item 9c: gamma(inverse) and gamma(identity) links", {
  set.seed(93)
  x1 <- runif(60, -0.5, 0.5)
  d_gi <- data.frame(y = rgamma(60, shape = 4, rate = 4 * (2 + 0.5 * x1)), x1 = x1)
  ir_inv <- brmscuda_ir(brms::bf(y ~ x1), d_gi,
                        family = brms::brmsfamily("gamma", "inverse"))
  expect_identical(ir_inv$family$name, "gamma")
  expect_identical(ir_inv$family$link, "inverse")
  expect_identical(ir_inv$global$name, "shape")
  expect_identical(ir_inv$D, 3L)

  ir_id <- brmscuda_ir(brms::bf(y ~ x1), d_gi,
                       family = brms::brmsfamily("gamma", "identity"))
  expect_identical(ir_id$family$name, "gamma")
  expect_identical(ir_id$family$link, "identity")
  expect_identical(ir_id$global$name, "shape")
  expect_identical(ir_id$D, 3L)
})

test_that("item 10: poisson(identity) and poisson(sqrt) links", {
  ir_pid <- brmscuda_ir(brms::bf(y ~ x1), d_pois,
                        family = brms::brmsfamily("poisson", "identity"))
  expect_identical(ir_pid$family$name, "poisson")
  expect_identical(ir_pid$family$link, "identity")
  expect_null(ir_pid$global)
  expect_identical(ir_pid$D, 2L)

  ir_psq <- brmscuda_ir(brms::bf(y ~ x1), d_pois,
                        family = brms::brmsfamily("poisson", "sqrt"))
  expect_identical(ir_psq$family$name, "poisson")
  expect_identical(ir_psq$family$link, "sqrt")
  expect_null(ir_psq$global)
  expect_identical(ir_psq$D, 2L)
})

test_that("item 11: offset() and weights() support", {
  d_ow <- d_pois
  d_ow$off <- rnorm(nrow(d_ow), 0, 0.3)
  d_ow$w <- runif(nrow(d_ow), 0.5, 2.0)

  ir_off <- brmscuda_ir(brms::bf(y ~ x1 + offset(off)), d_ow, family = poisson())
  expect_true(ir_off$likelihood$has_offsets)
  expect_false(ir_off$likelihood$has_weights)
  expect_equal(ir_off$data$offsets, d_ow$off)

  ir_wt <- brmscuda_ir(brms::bf(y | weights(w) ~ x1), d_ow, family = poisson())
  expect_false(ir_wt$likelihood$has_offsets)
  expect_true(ir_wt$likelihood$has_weights)
  expect_equal(ir_wt$data$weights, d_ow$w)

  ir_both <- brmscuda_ir(brms::bf(y | weights(w, scale = TRUE) ~ x1 + offset(off)),
                         d_ow, family = poisson())
  expect_true(ir_both$likelihood$has_offsets)
  expect_true(ir_both$likelihood$has_weights)
  expect_equal(sum(ir_both$data$weights), nrow(d_ow), tolerance = 1e-12)
})

test_that("item 12: lognormal, beta, and constant() priors", {
  ir_lb <- brmscuda_ir(
    brms::bf(y ~ x1), d_gauss, family = gaussian(),
    prior = c(
      brms::prior_string("beta(2, 2)", class = "b", lb = 0, ub = 1),
      brms::prior_string("lognormal(0, 0.5)", class = "sigma")
    )
  )
  expect_identical(ir_lb$priors$b$descs[["x1"]]$type, 10L) # beta
  expect_identical(ir_lb$priors$sigma$type, 9L)            # lognormal

  ir_cs <- brmscuda_ir(
    brms::bf(y ~ x1), d_gauss, family = gaussian(),
    prior = brms::prior_string("constant(1)", class = "sigma")
  )
  expect_identical(vapply(ir_cs$params, function(p) p$name, ""), c("b", "Intercept"))
  expect_identical(ir_cs$D, 2L)
  expect_equal(ir_cs$constants$sigma, 1)

  ir_cni <- brmscuda_ir(
    brms::bf(y ~ x1), d_gauss, family = brms::student(),
    prior = c(
      brms::prior_string("constant(5)", class = "nu"),
      brms::prior_string("constant(0.5)", class = "Intercept")
    )
  )
  expect_identical(vapply(ir_cni$params, function(p) p$name, ""), c("b", "sigma"))
  expect_identical(ir_cni$D, 2L)
  expect_equal(ir_cni$constants$Intercept, 0.5)
  expect_equal(ir_cni$constants$nu, 5)
})

test_that("item 13: Kc = 0 intercept-only models", {
  ir_g1 <- brmscuda_ir(brms::bf(y ~ 1), d_gauss, family = gaussian())
  expect_identical(ir_g1$Kc, 0L)
  expect_identical(ir_g1$D, 2L)
  expect_identical(vapply(ir_g1$params, function(p) p$name, ""), c("Intercept", "sigma"))

  ir_b1 <- brmscuda_ir(brms::bf(y ~ 1), d_bern, family = brms::bernoulli())
  expect_identical(ir_b1$Kc, 0L)
  expect_identical(ir_b1$D, 1L)
  expect_identical(vapply(ir_b1$params, function(p) p$name, ""), "Intercept")

  d_re1 <- d_gauss
  set.seed(13)
  d_re1$g <- factor(rep(letters[1:5], length.out = nrow(d_re1)))
  ir_r1 <- brmscuda_ir(brms::bf(y ~ 1 + (1 | g)), d_re1, family = gaussian())
  expect_identical(ir_r1$Kc, 0L)
  expect_identical(vapply(ir_r1$params, function(p) p$name, ""),
                   c("Intercept", "sigma", "sd_1", "z_1"))
})

test_that("unsupported features are detected, not silently accepted", {
  d_re <- d_gauss
  set.seed(7)
  d_re$g <- factor(sample(letters[1:5], 50, replace = TRUE))
  # stage 3 (P3.7): gaussian (1|g) is SUPPORTED (IR layout pinned in
  # test-re-ir.R + inst/validation/check_re_layout.R); item 4 adds the
  # diagonal slope term (M_1 = 2); item 5 adds the CORRELATED (1+x|g)
  # form (class-L LKJ(1) prior row; layout pinned in test-re-ir.R).
  chk <- brmscuda_check(brms::bf(y ~ x1 + (1 + x1 | g)), data = d_re,
                        family = gaussian())
  expect_true(chk$supported)
  expect_identical(chk$ir$re$corr_t, TRUE)
  chk_slope <- brmscuda_check(brms::bf(y ~ x1 + (1 + x1 || g)), data = d_re,
                              family = gaussian())
  expect_true(chk_slope$supported)

  chk2 <- brmscuda_check(brms::bf(y ~ x1), data = d_gauss,
                         family = brms::gen_extreme_value())
  expect_false(chk2$supported)
  expect_match(chk2$reasons, "family 'gen_extreme_value'")

  chk3 <- brmscuda_check(brms::bf(y ~ x1, sigma ~ x2), data = d_gauss,
                         family = gaussian())
  expect_true(chk3$supported)
  expect_false(is.null(chk3$ir$dpar1))
  expect_identical(chk3$ir$dpar1$name, "sigma")

  d_mv <- transform(d_gauss, y2 = rnorm(nrow(d_gauss)))
  chk3_mv <- brmscuda_check(brms::bf(mvbind(y, y2) ~ x1) + brms::set_rescor(TRUE), data = d_mv,
                            family = gaussian())
  expect_true(chk3_mv$supported)
  expect_false(is.null(chk3_mv$ir$mv))
  chk3_mv_pois <- brmscuda_check(brms::bf(mvbind(y, y2) ~ x1) + brms::set_rescor(FALSE),
                                 data = transform(d_gauss, y = rpois(nrow(d_gauss), 2), y2 = rpois(nrow(d_gauss), 2)),
                                 family = poisson())
  expect_false(chk3_mv_pois$supported)

  # Item 34: nl = TRUE supported op set vs unsupported operator rejection
  chk3_nl_ok <- brmscuda_check(
    brms::bf(y ~ a * exp(b * x1), a + b ~ 1, nl = TRUE),
    data = d_gauss, family = gaussian(),
    prior = c(brms::prior(normal(1, 1), nlpar = a),
              brms::prior(normal(0, 1), nlpar = b))
  )
  expect_true(chk3_nl_ok$supported)
  expect_false(is.null(chk3_nl_ok$ir$nl))
  chk3_nl_bad <- brmscuda_check(
    brms::bf(y ~ a * bessel_first_kind(1, x1), a ~ 1, nl = TRUE),
    data = d_gauss, family = gaussian(),
    prior = brms::prior(normal(1, 1), nlpar = a)
  )
  expect_false(chk3_nl_bad$supported)
  expect_match(chk3_nl_bad$reasons, "bessel_first_kind")

  # Item 35: mixture() supported vs unsupported component family rejection
  chk3_mix_ok <- suppressMessages(brmscuda_check(
    brms::bf(y ~ x1), data = d_gauss,
    family = brms::mixture(gaussian(), gaussian())
  ))
  expect_true(chk3_mix_ok$supported)
  expect_false(is.null(chk3_mix_ok$ir$mixture))
  chk3_mix_bad <- suppressMessages(brmscuda_check(
    brms::bf(y ~ x1), data = transform(d_gauss, y = abs(y) + 0.1),
    family = brms::mixture(gaussian(), brms::wiener())
  ))
  expect_false(chk3_mix_bad$supported)

  suppressWarnings({
    chk4 <- brmscuda_check(brms::bf(y ~ x1), data = d_gauss,
                           family = gaussian(),
                           prior = brms::prior_string("pareto(1, 2)",
                                                      class = "b"))
  })
  expect_false(chk4$supported)
  expect_match(chk4$reasons, "pareto")

  chk5 <- brmscuda_check(brms::bf(y ~ x1), data = d_gauss,
                         family = gaussian())
  expect_true(chk5$supported)
  expect_identical(chk5$memory_path, "shared")
  expect_false(is.null(chk5$ir))

  # Large N*Kc*8 > 32768 switches to global memory path (Item 39)
  d_big <- data.frame(y = rnorm(5000), x1 = rnorm(5000))
  chk5_big <- brmscuda_check(brms::bf(y ~ x1), data = d_big, family = gaussian())
  expect_true(chk5_big$supported)
  expect_identical(chk5_big$memory_path, "global")

  # fp32_gemv opt-in produces distinct structure hash while default stays unchanged
  chk5_f32 <- brmscuda_check(brms::bf(y ~ x1), data = d_gauss,
                             family = gaussian(), fp32_gemv = TRUE)
  expect_true(chk5_f32$supported)
  expect_true(isTRUE(chk5_f32$ir$fp32_gemv))
  expect_false(identical(chk5$ir$structure_hash, chk5_f32$ir$structure_hash))
})

test_that("structure hash ignores data values but honours priors", {
  # brms default Intercept priors are data-dependent (median/mad of link(Y)),
  # so use explicit priors to isolate pure-data differences.
  pfix <- c(brms::prior_string("normal(0, 1)", class = "b"),
            brms::prior_string("normal(0, 1)", class = "Intercept"))
  ir_a <- brmscuda_ir(brms::bf(y ~ x1), data = d_pois, family = poisson(),
                      prior = pfix)
  d_pois2 <- d_pois
  set.seed(123)
  d_pois2$y <- rpois(50, 2)
  d_pois2$x1 <- rnorm(50)
  ir_b <- brmscuda_ir(brms::bf(y ~ x1), data = d_pois2, family = poisson(),
                      prior = pfix)
  expect_identical(ir_a$structure_hash, ir_b$structure_hash)

  ir_c <- brmscuda_ir(brms::bf(y ~ x1), data = d_pois, family = poisson(),
                      prior = c(brms::prior_string("normal(0, 1)", class = "b"),
                                brms::prior_string("cauchy(0, 2)",
                                                   class = "Intercept")))
  expect_false(identical(ir_a$structure_hash, ir_c$structure_hash))
})