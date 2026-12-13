# Regression tests for the second review (BUG-014 ... BUG-030, AUDIT-005 ...).

quiet <- function(expr) suppressMessages(suppressWarnings(expr))

mk_data <- function(n = 60, seed = 1) {
  set.seed(seed)
  data.frame(y = rbinom(n, 1, 0.4), x = rnorm(n), z = runif(n),
             g = factor(rep(letters[1:6], length.out = n)))
}

# ---- BUG-014: the family in bf() is the family that is fitted ----------------

test_that("family resolution: none / matching / conflicting / unsupported (BUG-014)", {
  d <- mk_data()
  rhs <- list(fe = y ~ x, re = y ~ x + (1 | g), s = y ~ s(z, k = 5),
              gp = y ~ gp(z, k = 5, c = 5 / 4), uncor = y ~ x + (1 + x || g))
  fams <- list(bernoulli = list(f = brms::bernoulli(), id = 0L, sigma = 0L),
               gaussian  = list(f = stats::gaussian(), id = 2L, sigma = 1L),
               poisson   = list(f = stats::poisson(),  id = 3L, sigma = 0L))
  for (nm in names(rhs)) for (fn in names(fams)) {
    fa <- fams[[fn]]
    other <- fams[[setdiff(names(fams), fn)[1L]]]$f
    f_bf <- brms::bf(rhs[[nm]], family = fa$f)
    # family only in bf(): it is used, whatever the default
    p0 <- quiet(brmscuda_parse_model(f_bf, d))
    expect_identical(p0$family_info$family_id, fa$id, info = paste(nm, fn, "none"))
    expect_identical(p0$family_info$has_sigma, fa$sigma, info = paste(nm, fn, "none"))
    # family only as argument
    p1 <- quiet(brmscuda_parse_model(rhs[[nm]], d, family = fa$f))
    expect_identical(p1$family_info$family_id, fa$id, info = paste(nm, fn, "arg"))
    # matching: same plan (family, state size, design)
    p2 <- quiet(brmscuda_parse_model(f_bf, d, family = fa$f))
    expect_identical(p2$family_info$family_id, fa$id)
    expect_identical(p2$D, p0$D, info = paste(nm, fn, "matching D"))
    expect_identical(p2$spec_ints, p0$spec_ints)
    # conflicting: error, before any sampling, in the parser and the checker
    expect_error(quiet(brmscuda_parse_model(f_bf, d, family = other)), "conflicting families")
    chk <- quiet(brmscuda_check_model(f_bf, d, family = other, error = FALSE))
    expect_false(isTRUE(chk))
  }
  # unsupported link embedded in bf(): rejected, not silently fitted as logit
  expect_error(quiet(brmscuda_parse_model(brms::bf(y ~ x, family = brms::bernoulli("probit")), d)),
               "logit")
  expect_error(quiet(brmscuda_parse_model(brms::bf(y ~ x, family = brms::bernoulli("probit")), d,
                                          family = brms::bernoulli())), "conflicting|logit")
  expect_false(isTRUE(quiet(brmscuda_check_model(brms::bf(y ~ x, family = brms::bernoulli("probit")), d,
                                                 error = FALSE))))
  # unsupported family
  expect_error(quiet(brmscuda_parse_model(brms::bf(y ~ x, family = brms::student()), d)), "Unsupported family")
  # gaussian with sigma has one more state coordinate than bernoulli
  pg <- quiet(brmscuda_parse_model(brms::bf(y ~ x, family = stats::gaussian()), d))
  pb <- quiet(brmscuda_parse_model(y ~ x, d))
  expect_identical(pg$D, pb$D + 1L)
})

test_that("brm_cuda() defaults to gaussian, brm_cuda_batch() to bernoulli (BUG-014)", {
  d <- mk_data()
  expect_identical(.resolve_family(y ~ x, NULL, stats::gaussian())$family_id, 2L)
  expect_identical(.resolve_family(y ~ x, NULL)$family_id, 0L)
  expect_identical(.resolve_family(brms::bf(y ~ x, family = stats::poisson()), NULL, stats::gaussian())$family_id, 3L)
  expect_identical(.resolve_family(y ~ x, "poisson")$family_id, 3L)
  expect_identical(.resolve_family(y ~ x, stats::poisson)$family_id, 3L)
})

# ---- BUG-030 / devices ---------------------------------------------------------

test_that("device ids are validated (BUG-030)", {
  for (bad in list(Inf, -Inf, NaN, NA, -1, 0.5, 1e20, "0", c(0, 0), list(0))) {
    expect_error(.validate_devices(bad), "device", info = deparse(bad))
  }
  expect_error(.validate_devices(c(0, 1), single = TRUE), "single")
  expect_error(.validate_devices("all", single = TRUE), "device")
  expect_null(.validate_devices(NULL))
  expect_identical(.validate_devices("all"), "all")
  expect_identical(.validate_devices(c(1, 0)), c(1L, 0L))
  for (bad in list(c(1, NA), c(1, Inf), c(-1, 2), c(0, 0), 1, "a")) {
    expect_error(.validate_device_weights(bad, 2L), "device_weights", info = deparse(bad))
  }
  expect_identical(.validate_device_weights(c(3, 1), 2L), c(3, 1))
})

test_that("device resolution: NULL is the single fastest GPU, 'all' every GPU (BUG-030)", {
  devs <- data.frame(device_id = 0:1, name = c("A", "B"), suggested_weight = c(0.3, 0.7))
  op <- options(brmscuda.tune = FALSE); on.exit(options(op))
  expect_identical(.resolve_devices(NULL, devs), 1L)
  expect_identical(.resolve_devices("all", devs), 0:1)
  expect_identical(.resolve_devices(0, devs), 0L)
  expect_error(.resolve_devices(2, devs), "not found; available: 0, 1")
  expect_error(.resolve_devices(Inf, devs), "device")
  # no device table (no GPU): NULL means device 0
  expect_identical(.resolve_devices(NULL, NULL), 0L)
})

# ---- BUG-017 / BUG-018: GP settings come from brms, never guessed --------------

test_that("gp(by = ) is rejected for numeric and factor by-variables (BUG-017)", {
  d <- mk_data()
  for (f in list(y ~ gp(z, by = x, k = 5, c = 5 / 4), y ~ gp(z, by = g, k = 5, c = 5 / 4))) {
    expect_error(quiet(brmscuda_parse_model(f, d)), "by = ", info = deparse(f))
    expect_false(isTRUE(quiet(brmscuda_check_model(f, d, error = FALSE))))
  }
})

test_that("GP covariance is brms's resolved value; unresolved GP settings are rejected (BUG-018)", {
  d <- mk_data()
  codes <- c(exp_quad = 0L, matern32 = 1L, matern52 = 2L, exponential = 3L)
  for (cv in names(codes)) {
    f <- stats::as.formula(sprintf("y ~ gp(z, cov = '%s', k = 6, c = 5/4)", cv))
    p <- quiet(brmscuda_parse_model(f, d))
    expect_identical(p$spec_ints[4L], codes[[cv]], info = cv)
  }
  # exact (non-approximate) GP and anisotropic GP are rejected
  expect_error(quiet(brmscuda_parse_model(y ~ gp(z), d)), "exact gp")
  d$w <- runif(nrow(d))
  expect_error(quiet(brmscuda_parse_model(y ~ gp(z, w, k = 5, c = 5 / 4, iso = FALSE), d)), "anisotropic")
  # brms internals unavailable: rejected, not silently fitted as exp_quad
  testthat::local_mocked_bindings(.brms_internal = function(name) NULL)
  expect_error(quiet(brmscuda_parse_model(y ~ gp(z, cov = "matern32", k = 6, c = 5 / 4), d)),
               "could not read the gp")
})

# ---- BUG-019: prior parameter domains --------------------------------------------

test_that("invalid prior parameters are rejected at check, parse and raw level (BUG-019)", {
  d <- mk_data()
  bad <- list(
    brms::set_prior("normal(0, -1)", class = "b"),
    brms::set_prior("normal(0, 0)", class = "Intercept"),
    brms::set_prior("student_t(0, 0, 1)", class = "Intercept"),
    brms::set_prior("student_t(3, 0, -2)", class = "sd"),
    brms::set_prior("exponential(0)", class = "sd"),
    brms::set_prior("exponential(-1)", class = "sd"),
    brms::set_prior("lognormal(0, -1)", class = "sd"),
    brms::set_prior("inv_gamma(0, 1)", class = "sd"),
    brms::set_prior("inv_gamma(2, -1)", class = "sd")
  )
  for (pr in bad) {
    lab <- paste(pr$prior, pr$class)
    expect_error(quiet(brmscuda_parse_model(y ~ x + (1 | g), d, prior = pr)), "needs|must|invalid|finite",
                 info = lab)
    expect_false(isTRUE(quiet(brmscuda_check_model(y ~ x + (1 | g), d, prior = pr, error = FALSE))), info = lab)
  }
  # descriptor level
  p <- quiet(brmscuda_parse_model(y ~ x + (1 | g), d))
  expect_length(.check_prior_descriptors(p$fixed_priors, p$hyper_priors), 0L)
  fp <- p$fixed_priors; fp[2L] <- 0
  expect_match(.check_prior_descriptors(fp, p$hyper_priors), "sd must be > 0")
  fp[2L] <- Inf
  expect_match(.check_prior_descriptors(fp, p$hyper_priors), "non-finite")
  hp <- p$hyper_priors; hp[3:5] <- c(2, -1, 1)          # SD 1: exponential(-1)
  expect_match(.check_prior_descriptors(p$fixed_priors, hp), "SD 1")
  hp <- p$hyper_priors; hp[2L] <- NaN
  expect_match(.check_prior_descriptors(p$fixed_priors, hp), "non-finite")
  # raw level: stops before anything reaches the GPU
  hp <- p$hyper_priors; hp[29:30] <- c(-3, -2.5)
  expect_error(brmscuda_run_raw(spec_ints = p$spec_ints, B = 1L, N_vec = p$N, N_max = p$N, M = p$M, D = p$D,
                                X_row = as.numeric(t(p$X)), Y = p$Y, col_group = p$col_group,
                                fixed_priors = p$fixed_priors, hyper_priors = hp, seeds = 1L),
               "sigma prior")
})

# ---- BUG-020: non-finite design values -------------------------------------------

test_that("non-finite transformed data are rejected with dataset and column (BUG-020)", {
  d <- mk_data(); d$x <- d$z + 0.5
  d0 <- d; d0$x[3] <- 0
  expect_error(quiet(brmscuda_parse_model(y ~ log(x), d0)), "logx.*centring mean")
  expect_error(quiet(brmscuda_parse_model(y ~ log(x), d, newdata = data.frame(x = c(1, -1)))),
               "newdata design matrix: logx \\(row 2\\)")
  expect_false(isTRUE(quiet(brmscuda_check_model(y ~ log(x), d0, error = FALSE))))
  # raw level, located by dataset, row and column
  p <- quiet(brmscuda_parse_model(y ~ x, d))
  X2 <- rep(as.numeric(t(p$X)), 2); X2[p$N + 5L] <- NaN     # dataset 2, row 5, column 1
  expect_error(.check_raw_finite(X2, rep(p$Y, 2), NULL, NULL, p$N, p$M, col_names = "b_x"),
               "dataset 2, row 5, b_x")
  Y2 <- rep(p$Y, 2); Y2[p$N + 7L] <- Inf
  expect_error(.check_raw_finite(rep(as.numeric(t(p$X)), 2), Y2, NULL, NULL, p$N, p$M),
               "response at dataset 2, row 7")
  g <- rep(0.5, 3 * 2); g[6] <- -Inf                       # newdata of dataset 3
  expect_error(.check_raw_finite(as.numeric(t(p$X)), p$Y, NULL, g, p$N, p$M, G = 2L),
               "newdata design value at dataset 3, row 2")
  expect_error(brmscuda_run_raw(spec_ints = p$spec_ints, B = 2L, N_vec = rep(p$N, 2), N_max = p$N, M = p$M,
                                D = p$D, X_row = X2, Y = rep(p$Y, 2), col_group = p$col_group,
                                fixed_priors = p$fixed_priors, hyper_priors = p$hyper_priors, seeds = 1:2),
               "dataset 2, row 5")
})

test_that("batch: non-finite data in a later dataset is reported on every route (BUG-020)", {
  skip_on_cran(); skip_if_not(cuda_available())
  set.seed(3)
  mk <- function() data.frame(y = rbinom(40, 1, 0.4), x = runif(40, 0.5, 2), z = runif(40),
                              g = factor(rep(1:4, 10)))
  dl <- replicate(5, mk(), simplify = FALSE)
  dl[[4]]$x[7] <- 0
  pr <- c(brms::prior(normal(0, 2.5), class = Intercept), brms::prior(normal(0, 2.5), class = b))
  run <- function(f, ..., pri = pr) quiet(brm_cuda_batch(f, data_list = dl, prior = pri, chains = 2, warmup = 20,
                                                         iter = 40, ...))
  expect_error(run(y ~ log(x)), "dataset 4, b_logx")                          # stacked
  expect_error(run(y ~ log(x) + s(z, k = 4)), "dataset 4")                     # fast
  expect_error(run(y ~ log(x) + (1 | g), newdata_list = rep(list(data.frame(x = 1, g = factor(1))), 5),
                   pri = c(pr, brms::prior(normal(0, 1), class = sd))),
               "Dataset 4|dataset 4")                                           # slow (per-dataset brms)
  dl[[4]]$x[7] <- 1
  nd <- rep(list(data.frame(x = c(1, 2))), 5); nd[[3]]$x[2] <- -1
  expect_error(run(y ~ log(x), newdata_list = nd), "dataset 3|Dataset 3")
})

# ---- BUG-026: correlated group-level effects, whatever the syntax ------------------

test_that("correlated random effects are rejected in every syntax (BUG-026)", {
  d <- mk_data(); d$arm <- rep(0:1, length.out = nrow(d))
  for (f in list(y ~ (1 + x | g), y ~ (0 + factor(arm) | g), y ~ (1 | p | g) + (0 + x | p | g))) {
    if (length(all.vars(f)) && "p" %in% all.vars(f)) f <- brms::bf(f)
    expect_error(quiet(brmscuda_parse_model(f, d)), "correlated", info = deparse(f))
    expect_false(isTRUE(quiet(brmscuda_check_model(f, d, error = FALSE))))
  }
  for (f in list(y ~ (1 + x || g), y ~ (0 + factor(arm) || g), y ~ x + (1 | g))) {
    expect_no_error(quiet(brmscuda_parse_model(f, d)))
  }
})

# ---- BUG-015: data-dependent default priors, decided deterministically -------------

test_that("data-dependent default prior classes follow the family, without perturbation (BUG-015)", {
  set.seed(5)
  d <- data.frame(y = rpois(60, 4), x = rnorm(60), z = runif(60), g = factor(rep(1:6, 10)))
  cls <- function(f, fam, pr = NULL) {
    skel <- quiet(brms::brm(f, d, family = fam, prior = pr, empty = TRUE))
    sort(unique(.data_dependent_defaults(skel, .map_family_id(fam))$class))
  }
  pb <- brms::prior(normal(0, 1), class = b)
  expect_identical(cls(y ~ x + (1 | g), stats::gaussian(), pb), c("Intercept", "sd", "sigma"))
  expect_identical(cls(y ~ s(z, k = 5), stats::gaussian()), c("Intercept", "sds", "sigma"))
  expect_identical(cls(y ~ gp(z, k = 5, c = 5 / 4), stats::gaussian()), c("Intercept", "lscale", "sdgp", "sigma"))
  expect_identical(cls(y ~ x + (1 | g), stats::poisson(), pb), c("Intercept", "sd"))
  expect_identical(cls(y ~ gp(z, k = 5, c = 5 / 4), stats::poisson()), c("Intercept", "lscale", "sdgp"))
  d$yb <- as.integer(d$y > 4)
  expect_length(cls(yb ~ x + (1 | g) + s(z, k = 5), brms::bernoulli(), pb), 0L)
  # all set explicitly: nothing flagged
  pr <- c(pb, brms::prior(normal(1, 2), class = Intercept), brms::prior(normal(0, 1), class = sd))
  expect_length(cls(y ~ x + (1 | g), stats::poisson(), pr), 0L)
  # deterministic: the same answer whatever the data values
  d2 <- d; d2$y <- d$y * 10L + 3L; d2$x <- d$x * 100
  skel_a <- quiet(brms::brm(y ~ x + (1 | g), d, family = stats::gaussian(), prior = pb, empty = TRUE))
  skel_b <- quiet(brms::brm(y ~ x + (1 | g), d2, family = stats::gaussian(), prior = pb, empty = TRUE))
  fi <- .map_family_id(stats::gaussian())
  expect_identical(.data_dependent_defaults(skel_a, fi)$class, .data_dependent_defaults(skel_b, fi)$class)
})

test_that("check_default_priors is a logical scalar; FALSE warns instead of silently disabling (BUG-015)", {
  dl <- list(data.frame(y = rnorm(20), x = rnorm(20)), data.frame(y = rnorm(20), x = rnorm(20)))
  for (bad in list(NA, "yes", c(TRUE, FALSE), 1, NULL)) {
    expect_error(brm_cuda_batch(y ~ x, data_list = dl, family = stats::gaussian(), check_default_priors = bad),
                 "check_default_priors", info = deparse(bad))
  }
  expect_error(brm_cuda_batch(y ~ x, data_list = dl, family = stats::gaussian(), return_weights = NA),
               "return_weights")
  expect_error(quiet(brm_cuda_batch(y ~ x, data_list = dl, family = stats::gaussian())),
               "depends on the data")
  skip_on_cran(); skip_if_not(cuda_available())
  expect_warning(suppressMessages(brm_cuda_batch(y ~ x, data_list = dl, family = stats::gaussian(),
                                                 prior = brms::prior(normal(0, 1), class = b),
                                                 check_default_priors = FALSE, chains = 2, warmup = 20, iter = 40)),
                 "used for every dataset")
})

# ---- BUG-016 / AUDIT-005: factor contrasts on the stacked route ---------------------

stk_data <- function(B = 4, coding = NULL, ordered = FALSE, seed = 2) {
  set.seed(seed)
  lapply(seq_len(B), function(b) {
    g <- factor(sample(c("a", "b", "c"), 50, TRUE), levels = c("a", "b", "c"), ordered = ordered)
    if (!is.null(coding)) contrasts(g) <- coding
    data.frame(g = g, x = rnorm(50), y = rbinom(50, 1, 0.4))
  })
}

test_that("stacked designs keep factor contrasts and match every per-dataset design (BUG-016)", {
  codings <- list(treatment = NULL, sum = stats::contr.sum(3), helmert = stats::contr.helmert(3),
                  custom = matrix(c(-1, 0, 1, 1, -2, 1), 3, 2), name = "contr.SAS")
  pr <- c(brms::prior(normal(0, 2.5), class = Intercept), brms::prior(normal(0, 2.5), class = b))
  check <- function(dl) {
    p1 <- quiet(brmscuda_parse_model(y ~ g + x, dl[[1]], prior = pr))
    fast <- .make_fast_standata(p1$skel)
    vars <- .model_vars(p1$formula, dl[[1]])
    stk <- .stacked_designs(fast, p1$skel, dl, NULL, vars, p1$M)
    expect_false(is.null(stk))
    for (b in seq_along(dl)) {
      pb <- quiet(brmscuda_parse_model(y ~ g + x, dl[[b]], prior = pr))
      expect_identical(unname(.stacked_one(stk, b, p1$M, 0L)$X), unname(pb$X))
    }
  }
  for (nm in names(codings)) check(stk_data(coding = codings[[nm]]))
  check(stk_data(ordered = TRUE))                 # poly contrasts
  # dataset-1 coding reapplied after c()
  dl <- stk_data(coding = stats::contr.sum(3))
  long <- .stack_rows(dl, c("g", "x", "y"))
  expect_identical(attr(long$g, "contrasts"), attr(dl[[1]]$g, "contrasts"))
  expect_false(.same_categories(c(dl[1:2], stk_data(1, stats::contr.helmert(3)), dl[3]), c("g", "x", "y")))
  expect_false(.same_categories(c(dl[1:2], stk_data(1, ordered = TRUE)), c("g", "x", "y")))
})

test_that("a dataset with different factor coding in the middle of a batch is rejected (BUG-016)", {
  dl <- stk_data(coding = stats::contr.sum(3))
  dl_bad <- c(dl[1:2], stk_data(1, stats::contr.helmert(3), seed = 9), dl[3:4])
  expect_error(.check_factor_coding(dl_bad, c("g", "x", "y")), "data_list\\[\\[3\\]\\].*different contrasts")
  dl_ord <- c(dl[1:2], stk_data(1, ordered = TRUE, seed = 9))
  expect_error(.check_factor_coding(stk_data(3), c("g", "x", "y")), NA)
  expect_error(.check_factor_coding(c(stk_data(2), stk_data(1, ordered = TRUE)), c("g", "x", "y")),
               "ordered factor")
  expect_error(brm_cuda_batch(y ~ g + x, data_list = dl_bad), "different contrasts")
})

test_that("stacked batch draws equal single-dataset draws for each coding; verify_stacked (AUDIT-005)", {
  skip_on_cran(); skip_if_not(cuda_available())
  pr <- c(brms::prior(normal(0, 2.5), class = Intercept), brms::prior(normal(0, 2.5), class = b))
  run <- function(dl, seeds) quiet(brm_cuda_batch(y ~ g + x, data_list = dl, prior = pr, chains = 2, warmup = 60,
                                                  iter = 120, return_weights = TRUE, seeds = seeds,
                                                  newdata_list = data.frame(g = factor(c("a", "c"), levels = c("a", "b", "c")), x = 0)))
  for (cd in list(NULL, stats::contr.sum(3), stats::contr.helmert(3))) {
    dl <- stk_data(B = 4, coding = cd)
    old <- options(brmscuda.verify_stacked = TRUE)
    fit <- run(dl, 1:4)
    options(old)
    expect_identical(fit$prep_route, "stacked")
    for (b in c(1L, 3L)) {
      one <- run(dl[b], b)
      expect_identical(unname(fit$weights[, , b]), unname(one$weights[, , 1]))
      expect_identical(unname(fit$predictions$epred_mean[b, ]), unname(one$predictions$epred_mean[1, ]))
    }
  }
  dl <- stk_data(B = 4, ordered = TRUE)
  expect_identical(run(dl, 1:4)$prep_route, "stacked")
})

test_that("dot formulas and matrix columns are not stacked (AUDIT-005)", {
  dl <- stk_data(2)
  sk <- quiet(brms::brm(y ~ ., dl[[1]], family = brms::bernoulli(), empty = TRUE))
  # brms expands the dot when it builds the model: the expanded formula is stackable,
  # and every route uses the same expansion
  expect_true(all(c("g", "x") %in% all.vars(brms::brmsterms(sk$formula)$dpars$mu$fe)))
  d <- dl[[1]]; d$m <- matrix(rnorm(100), 50, 2)
  expect_false(.same_categories(list(d, d), c("m", "y")))
})

# ---- AUDIT-006: prediction designs use each dataset's own training metadata ---------

test_that("newdata designs for poly(), scale(), s() and factors match brms per dataset (AUDIT-006)", {
  set.seed(4)
  mk <- function(sh) data.frame(x = rnorm(60, sh, 1 + sh), z = runif(60),
                                g = factor(sample(c("a", "b", "c"), 60, TRUE), levels = c("a", "b", "c")),
                                y = rbinom(60, 1, 0.4))
  d1 <- mk(0); d2 <- mk(2)
  nd <- data.frame(x = c(-1, 0, 3), z = c(0.1, 0.5, 0.9), g = factor(c("a", "a", "c"), levels = c("a", "b", "c")))
  for (f in list(y ~ scale(x), y ~ poly(x, 2), y ~ s(z, k = 5) + x, y ~ g + x)) {
    p1 <- quiet(brmscuda_parse_model(f, d1, newdata = nd))
    fast <- .make_fast_standata(p1$skel)
    for (d in list(d1, d2)) {
      ref <- quiet(brmscuda_parse_model(f, d, newdata = nd))
      expect_equal(unname(.fast_design(fast, d, nd)$X_new), unname(ref$X_new), tolerance = 1e-12,
                   info = deparse(f))
    }
  }
})

test_that("batch predictions with scale()/poly() equal single-dataset predictions (AUDIT-006)", {
  skip_on_cran(); skip_if_not(cuda_available())
  set.seed(4)
  dl <- lapply(c(0, 2, 4), function(sh) data.frame(x = rnorm(60, sh, 1 + sh), y = rbinom(60, 1, 0.4)))
  nd <- data.frame(x = c(-1, 0, 3))
  pr <- c(brms::prior(normal(0, 2.5), class = Intercept), brms::prior(normal(0, 2.5), class = b))
  for (f in list(y ~ scale(x), y ~ poly(x, 2))) {
    fit <- quiet(brm_cuda_batch(f, data_list = dl, prior = pr, newdata_list = nd, chains = 2, warmup = 60,
                                iter = 120, seeds = 1:3))
    for (b in 2:3) {
      one <- quiet(brm_cuda_batch(f, data_list = dl[b], prior = pr, newdata_list = nd, chains = 2, warmup = 60,
                                  iter = 120, seeds = b))
      expect_identical(unname(fit$predictions$epred_mean[b, ]), unname(one$predictions$epred_mean[1, ]),
                       info = deparse(f))
    }
  }
})

# ---- BUG-021 / BUG-022: Rhat scale and diagnostic scope ---------------------------

test_that("full and summary Rhat agree on the same parameters (constrained scale) (BUG-021)", {
  skip_on_cran(); skip_if_not(cuda_available())
  set.seed(8)
  dl <- lapply(1:6, function(b) data.frame(y = rnorm(40, 2), x = rnorm(40), g = factor(rep(1:4, 10))))
  pr <- c(brms::prior(normal(0, 2), class = Intercept), brms::prior(normal(0, 1), class = b),
          brms::prior(exponential(1), class = sd), brms::prior(exponential(1), class = sigma))
  run <- function(mode) quiet(brm_cuda_batch(y ~ x + (1 | g), data_list = dl, family = stats::gaussian(),
                                             prior = pr, chains = 3, warmup = 30, iter = 60, seeds = 1:6,
                                             diagnostics = mode))
  op <- options(brmscuda.rhat_by_param = TRUE); on.exit(options(op))
  full <- run("full"); summ <- run("summary")
  # every parameter, scales (sd_g, sigma) included, on the same scale in both modes
  expect_identical(colnames(full$rhat), colnames(summ$rhat))
  expect_true(all(c("sigma") %in% colnames(full$rhat)))
  expect_equal(full$rhat, summ$rhat, tolerance = 1e-10)
  expect_identical(full$diagnostics_scope$n_parameters_total, summ$diagnostics_scope$n_parameters_total)
  expect_lte(full$diagnostics_scope$n_parameters_total, 11L)   # summary then covers every parameter
  expect_equal(full$diagnostics$max_rhat, summ$diagnostics$max_rhat, tolerance = 1e-10)
  expect_identical(full$diagnostics$worst_param, summ$diagnostics$worst_param)
})

test_that("diagnostic scope is reported, and auto mode says when it reduces coverage (BUG-022)", {
  skip_on_cran(); skip_if_not(cuda_available())
  set.seed(9)
  dl <- lapply(1:3, function(b) data.frame(y = rbinom(40, 1, 0.4), z = runif(40)))
  pr <- c(brms::prior(normal(0, 2), class = Intercept), brms::prior(normal(0, 1), class = b))
  s <- quiet(brm_cuda_batch(y ~ s(z, k = 15), data_list = dl, prior = pr, chains = 2, warmup = 20, iter = 40,
                            diagnostics = "summary"))$diagnostics_scope
  expect_identical(s$mode, "summary")
  expect_identical(s$n_parameters_monitored, 11L)
  expect_identical(length(s$monitored_parameters), 11L)
  expect_identical(length(s$excluded_parameters), s$n_parameters_total - 11L)
  expect_identical(s$monitored_parameters[1], "Intercept")
  op <- options(brmscuda.verbose = FALSE)   # the coverage message is not a verbose message
  on.exit(options(op))
  # force auto to reduce coverage with a tiny memory budget
  testthat::local_mocked_bindings(.full_diag_budget = function() 1)
  expect_message(suppressWarnings(brm_cuda_batch(y ~ s(z, k = 15), data_list = dl, prior = pr, chains = 2,
                                                 warmup = 20, iter = 40)), "checks Rhat for 11 of")
})

# ---- BUG-027: brm() arguments by allowlist, exact names ---------------------------

test_that("brm_cuda() accepts only allowlisted brm() arguments, with exact names (BUG-027)", {
  expect_length(.brm_args_unsupported(list(cores = 4, backend = "cmdstanr", silent = 2, refresh = 0)), 0L)
  expect_length(.brm_args_unsupported(list(sample_prior = "no", init = "random", normalize = TRUE)), 0L)
  expect_match(.brm_args_unsupported(list(sample_prior = "yes")), "sample_prior")
  expect_match(.brm_args_unsupported(list(stanvars = list(1))), "stanvars")
  expect_match(.brm_args_unsupported(list(normalize = FALSE)), "normalize")
  expect_match(.brm_args_unsupported(list(threads = 2, autocor = 1)), "autocor")
  expect_match(.brm_args_unsupported(list(samp = "no")), "samp")          # no partial matching
  expect_match(.brm_args_unsupported(list(file = "x.rds")), "file")
  expect_match(.brm_args_unsupported(list(1)), "unnamed")
  expect_length(.brm_args_unsupported(list(), list(adapt_delta = 0.9, max_treedepth = 11)), 0L)
  expect_match(.brm_args_unsupported(list(), list(adapt_delta = 0.9, stepsize = 0.1)), "stepsize")
  expect_match(.brm_args_unsupported(list(), list(adapt = 0.9)), "adapt")
  expect_match(.brm_args_unsupported(list(), "x"), "must be a list")
  d <- mk_data()
  expect_error(brm_cuda(y ~ x, d, ite = 100), "`ite` must be written in full")
  expect_error(brm_cuda(y ~ x, d, control = list(metric = "dense_e")), "metric")
  expect_error(brm_cuda(y ~ x, d, sample_prior = "only"), "sample_prior")
})

# ---- BUG-029: seeds ------------------------------------------------------------------

test_that("large seeds give distinct per-dataset seeds (BUG-029)", {
  s <- .validate_seeds(1e15, 4)
  expect_false(anyDuplicated(s) > 0)
  expect_identical(diff(as.numeric(s)), c(1, 1, 1))
  expect_identical(.validate_seeds(2^31 - 2, 3), c(2147483646L, 0L, 1L))   # wraps, no NA
  expect_error(.validate_seeds(1e20, 4), "2\\^53")
  expect_error(.validate_seeds(c(1, NA), 2), "whole")
  expect_error(.validate_seeds(1.5, 1), "whole")
  expect_identical(.validate_seeds(-1, 2), c(2147483646L, 0L))
})

# ---- BUG-024: fp64 mode returns fp64 weights and predictions -------------------------

test_that("fp64 weights and predictions are double precision; mixed stays float (BUG-024)", {
  skip_on_cran(); skip_if_not(cuda_available())
  set.seed(11)
  dl <- lapply(1:3, function(b) data.frame(x = rnorm(80), y = rbinom(80, 1, 0.4)))
  pr <- c(brms::prior(normal(0, 2.5), class = Intercept), brms::prior(normal(0, 2.5), class = b))
  nd <- data.frame(x = c(-1.3, 0.2, 2.1))
  run <- function(prec) quiet(brm_cuda_batch(y ~ x, data_list = dl, prior = pr, newdata_list = nd, chains = 2,
                                             warmup = 100, iter = 200, seeds = 1:3, return_weights = TRUE,
                                             fp32_gemv = prec))
  err <- function(fit) {
    vapply(1:3, function(b) {
      w <- fit$weights[, , b]
      mu <- stats::plogis(w[, 1] + outer(w[, 2], nd$x - mean(dl[[b]]$x)))
      max(abs(colMeans(mu) - fit$predictions$epred_mean[b, ]))
    }, 0)
  }
  f64 <- run("fp64"); fmx <- run("mixed")
  expect_lt(max(err(f64)), 1e-12)               # predictions computed in double from the same draws
  expect_gt(max(err(fmx)), 1e-12)               # mixed: float weights and predictions (documented)
  expect_lt(max(err(fmx)), 1e-5)
  # fp64 weights are not float-rounded: they equal the sampler's double state
  as_float <- function(v) { e <- floor(log2(abs(v))); round(v / 2^(e - 23)) * 2^(e - 23) }
  w64 <- as.numeric(f64$weights[, "b_x", ]); wmx <- as.numeric(fmx$weights[, "b_x", ])
  expect_true(mean(w64 != as_float(w64)) > 0.9)
  expect_true(all(wmx == as_float(wmx)))
})

# ---- BUG-025: separable HSGP grid with G_axis > 128 -------------------------------------

test_that("separable grid covers every point for G_axis > 128 and matches the general grid (BUG-025)", {
  skip_on_cran(); skip_if_not(cuda_available())
  set.seed(12)
  d <- data.frame(x1 = rnorm(60), x2 = rnorm(60), x3 = rnorm(60), x4 = rnorm(60))
  d$y <- rbinom(60, 1, 0.4)
  p <- quiet(brmscuda_parse_model(y ~ x1 + x2 + x3 + x4, d,
                                  prior = c(brms::prior(normal(0, 1), class = Intercept), brms::prior(normal(0, 1), class = b))))
  k <- 2L; Ga <- 150L; G <- Ga * Ga
  phi1 <- matrix(rnorm(Ga * k), Ga, k); phi2 <- matrix(rnorm(Ga * k), Ga, k)
  # general-grid rows: column m2 * k + m1 is phi1[i1, m1] * phi2[i2, m2]; row (i1, i2) at (i1 - 1) * Ga + i2
  Xg <- matrix(0, G, k * k)
  for (m2 in 1:k) for (m1 in 1:k) Xg[, (m2 - 1) * k + m1] <- rep(phi1[, m1], each = Ga) * rep(phi2[, m2], Ga)
  base <- list(spec_ints = p$spec_ints, B = 1L, N_vec = p$N, N_max = p$N, M = p$M, D = p$D,
               X_row = as.numeric(t(p$X)), Y = p$Y, col_group = p$col_group, fixed_priors = p$fixed_priors,
               hyper_priors = p$hyper_priors, chains = 2L, warmup = 50L, post_per_chain = 50L, seeds = 5L,
               fp32_gemv = "fp64", theta = 0.5, devices = 0L)
  sep <- do.call(brmscuda_run_raw, c(base, list(grid_mode = 2L, G = G, G_axis = Ga, k_gp = k,
                                                grid_in1 = as.numeric(t(phi1)), grid_in2 = as.numeric(t(phi2)))))
  gen <- do.call(brmscuda_run_raw, c(base, list(grid_mode = 1L, G = G, grid_in1 = as.numeric(t(Xg)))))
  expect_length(sep$epred_mean, G)
  expect_true(all(is.finite(sep$epred_mean)))
  expect_equal(sep$epred_mean, gen$epred_mean, tolerance = 1e-12)
  expect_equal(sep$pr_exceed, gen$pr_exceed)
  # inconsistent dimensions are rejected before launch
  expect_error(do.call(brmscuda_run_raw, c(base, list(grid_mode = 2L, G = G + 1L, G_axis = Ga, k_gp = k,
                                                      grid_in1 = as.numeric(t(phi1)), grid_in2 = as.numeric(t(phi2))))),
               "G == G_axis")
  expect_error(do.call(brmscuda_run_raw, c(base, list(grid_mode = 2L, G = G, G_axis = Ga, k_gp = k,
                                                      grid_in1 = as.numeric(t(phi1))))), "grid_in2")
})

# ---- AUDIT-007: stanfit permutations do not use or change the global RNG ------------

test_that("stanfit permutations depend on the seed only and leave the global RNG alone (AUDIT-007)", {
  set.seed(99); before <- .Random.seed
  p1 <- .stanfit_permutations(123L, 3L, 50L)
  expect_identical(.Random.seed, before)
  set.seed(1); p2 <- .stanfit_permutations(123L, 3L, 50L)
  expect_identical(p1, p2)
  expect_false(identical(p1, .stanfit_permutations(124L, 3L, 50L)))
  expect_true(all(vapply(p1, function(p) identical(sort(p), 1:50), TRUE)))
  rm(".Random.seed", envir = globalenv())
  .stanfit_permutations(1L, 1L, 5L)
  expect_false(exists(".Random.seed", envir = globalenv(), inherits = FALSE))
  set.seed(99)
})

test_that("brm_cuda() with a fixed seed is reproducible and does not advance the RNG (AUDIT-007)", {
  skip_on_cran(); skip_if_not(cuda_available())
  d <- mk_data()
  pr <- c(brms::prior(normal(0, 2), class = Intercept), brms::prior(normal(0, 1), class = b))
  set.seed(5); st <- .Random.seed
  f1 <- quiet(brm_cuda(y ~ x, d, family = brms::bernoulli(), prior = pr, chains = 2, iter = 200, seed = 7))
  expect_identical(.Random.seed, st)
  f2 <- quiet(brm_cuda(y ~ x, d, family = brms::bernoulli(), prior = pr, chains = 2, iter = 200, seed = 7))
  expect_identical(f1$fit@sim$permutation, f2$fit@sim$permutation)
  expect_identical(posterior::as_draws_matrix(f1), posterior::as_draws_matrix(f2))
})

# ---- Parallel brms prep route gives the same designs as the serial route ---------

test_that("parallel dataset preparation matches the serial route", {
  skip_on_cran()
  # The workers load the installed brmscuda; skip if that build predates this code.
  skip_if_not(".slow_design_one" %in% ls(getNamespace("brmscuda"), all.names = TRUE))
  dl <- lapply(1:6, function(s) mk_data(seed = s))
  nd <- rep(list(data.frame(x = c(-1, 1), z = c(0.2, 0.8), g = factor(c("a", "b"), levels = letters[1:6]))), 6)
  cases <- list(
    s = list(f = y ~ x + s(z, k = 5), need_skel = TRUE),
    re = list(f = y ~ x + (1 | g), need_skel = TRUE)
  )
  for (nm in names(cases)) {
    a <- list(formula = cases[[nm]]$f, family = brms::bernoulli(), prior = brms::prior(normal(0, 1), class = b),
              need_skel = TRUE, skel = NULL, has_nd = TRUE, M = NA_integer_)
    ser <- lapply(3:6, function(b) quiet(brmscuda:::.slow_design_one(b, dl[[b]], nd[[b]], a)))
    old <- options(brmscuda.prep_workers = 2L, brmscuda.verbose = TRUE)
    msgs <- character(0)
    par <- withCallingHandlers(brmscuda:::.par_slow_designs(3:6, dl, nd, a),
      message = function(m) { msgs <<- c(msgs, conditionMessage(m)); invokeRestart("muffleMessage") },
      warning = function(w) invokeRestart("muffleWarning"))
    options(old)
    if (is.null(par)) skip(paste("PSOCK preparation unavailable:", paste(msgs, collapse = " ")))
    expect_identical(par, ser, info = nm)
  }
  # One worker means the serial route.
  old <- options(brmscuda.prep_workers = 1L); on.exit(options(old), add = TRUE)
  expect_null(brmscuda:::.par_slow_designs(3:6, dl, nd, list()))
  options(brmscuda.prep_workers = "x")
  expect_error(brmscuda:::.prep_workers(10), "prep_workers")
})

test_that("faster R-hat ranks give the same values as posterior::rhat", {
  set.seed(3)
  for (n in c(200, 199)) {
    a <- array(rnorm(n * 4 * 8), c(n, 4, 8))
    a[, , 2] <- round(a[, , 2]); a[, , 3] <- 1; a[, 2, 4] <- 2
    r <- brmscuda:::.rhat_rank_arr(a)
    for (k in c(1, 2, 4:8)) expect_equal(r[k], posterior::rhat(a[, , k]), tolerance = 1e-12)
    expect_true(is.na(r[3]))
  }
})

test_that("native multithreaded R-hat matches the R implementation", {
  skip_on_cran()
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  brmscuda_compile(quiet = TRUE)
  set.seed(5)
  P <- 9; C <- 4; B <- 3
  for (n in c(200, 199, 3)) {
    a <- array(rnorm(P * n * C * B), c(P, n * C, B))
    a[3, , ] <- round(a[3, , ]); a[4, , 1] <- 1; a[5, (n + 1):(2 * n), 2] <- 2
    a[6, 7, 3] <- NA; a[7, , 2] <- rep(seq_len(C), each = n)
    a[2, , ] <- log(abs(a[2, , ]) + 0.1)
    rn <- brmscuda:::.rhat_native(a, P, n, C, B, exp_rows = c(2, 2))
    ae <- a; ae[2, , ] <- exp(ae[2, , ])
    rr <- brmscuda:::.rhat_rank_arr(array(aperm(array(ae, c(P, n, C, B)), c(2, 3, 1, 4)), c(n, C, P * B)))
    expect_identical(is.na(rn), is.na(rr), info = n)
    expect_equal(rn, rr, tolerance = 1e-12, info = n)
  }
})
