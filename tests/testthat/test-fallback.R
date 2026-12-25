# G6 Stan fallback tests (plan section 3.6, gate G6).
#
# The fallback gate fires BEFORE any GPU compile or Stan fit, so the error
# paths and the routing (via a mocked brms::brm) run without sampling and
# stay fast. Real Stan-fitted brmsfits for the always-fallback families
# (custom_family / cox / wiener / correlated RE) live in the gate script
# inst/validation/run_g6.R (Stan sampling is environment-dependent, NR-1).

set.seed(77)
d_fb <- data.frame(y = rnorm(40), x = rnorm(40),
                   g = factor(sample(letters[1:4], 40, TRUE)))

test_that("fallback = error stops with the unsupported-feature list", {
  # unsupported families: the legacy kernel rejects them up front
  expect_error(
    brm_cuda(y ~ x, data = d_fb, family = brms::cox(), fallback = "error"),
    "unsupported feature"
  )
  expect_error(
    brm_cuda(y ~ x, data = d_fb, family = brms::cox(), fallback = "error"),
    "cox"
  )
  expect_error(
    brm_cuda(y ~ x, data = d_fb, family = brms::wiener(), fallback = "error"),
    "wiener"
  )
  fam_custom <- brms::custom_family("mydist", dpars = "mu",
                                    links = "identity", type = "real")
  expect_error(
    brm_cuda(y ~ x, data = d_fb, family = fam_custom, fallback = "error"),
    "custom"
  )
  # unsupported distributional parameter: disc ~ x
  d_fb_ord <- transform(d_fb, y = factor(rep_len(1:3, nrow(d_fb)), ordered = TRUE))
  expect_error(
    brm_cuda(brms::bf(y ~ x, disc ~ 0 + x), data = d_fb_ord,
             family = brms::cumulative(), fallback = "error"),
    "unsupported"
  )
  # invalid fallback value is rejected before anything else
  expect_error(
    brm_cuda(y ~ x, data = d_fb, fallback = "nonsense"),
    "should be one of"
  )
})

test_that("user stanvars always trigger the fallback", {
  sv <- brms::stanvar(scode = "
    real mydist_lpdf(real y, real mu) {
      return normal_lpdf(y | mu, 1);
    }", block = "functions")
  # stanvars force the fallback even for an otherwise-supported model
  expect_error(
    brm_cuda(y ~ x, data = d_fb, family = stats::gaussian(),
             fallback = "error", stanvars = sv),
    "stanvars"
  )
  # stanvars = NULL does NOT add a stanvars reason (cox reason only)
  err <- tryCatch(
    brm_cuda(y ~ x, data = d_fb, family = brms::cox(), fallback = "error",
             stanvars = NULL),
    error = function(e) conditionMessage(e)
  )
  expect_match(err, "cox")
  expect_false(grepl("stanvars", err, fixed = TRUE))
})

test_that("fallback = stan routes to brms::brm with forwarded args + message", {
  rec <- new.env(parent = emptyenv())
  rec$called <- NULL
  sentinel <- structure(list(mock = TRUE), class = "mock_stan_fit")
  sv <- brms::stanvar(scode = "
    real mydist_lpdf(real y, real mu) {
      return normal_lpdf(y | mu, 1);
    }", block = "functions")

  with_mocked_bindings(
    {
      msgs <- capture_messages(
        fit <- brm_cuda(y ~ x, data = d_fb, family = brms::cox(),
                        fallback = "stan", backend = "cmdstanr",
                        stanvars = sv)
      )
      expect_identical(fit, sentinel)
      msg <- paste(msgs, collapse = "")
      # the message must name the features (plan section 8, G6)
      expect_match(msg, "unsupported feature", fixed = TRUE)
      expect_match(msg, "cox", fixed = TRUE)
      expect_match(msg, "stanvars", fixed = TRUE)
      expect_match(msg, "Falling back to Stan", fixed = TRUE)
    },
    brm = function(...) {
      rec$called <- list(...)
      sentinel
    },
    .package = "brms"
  )

  cal <- rec$called
  expect_identical(cal$family$family, "cox")
  expect_equal(cal$family$link, "log")
  expect_equal(cal$data, d_fb)
  expect_equal(cal$formula, y ~ x)
  # MCMC settings forwarded from brm_cuda's arguments
  expect_equal(cal$chains, 4L)
  expect_equal(cal$iter, 1200L)
  expect_equal(cal$warmup, 600L)
  expect_equal(cal$thin, 1L)
  expect_equal(cal$seed, 1234L)
  expect_equal(cal$control, list(adapt_delta = 0.95, max_treedepth = 12L))
  # dots forwarded; stanvars among them
  expect_equal(cal$backend, "cmdstanr")
  expect_identical(cal$stanvars, sv)
})

test_that("explicit control= via ... overrides the adapt_delta forwarding", {
  rec <- new.env(parent = emptyenv())
  rec$called <- NULL
  sentinel <- structure(list(mock = TRUE), class = "mock_stan_fit")

  with_mocked_bindings(
    {
      suppressMessages(
        brm_cuda(y ~ x, data = d_fb, family = brms::cox(),
                 fallback = "stan", control = list(adapt_delta = 0.99))
      )
    },
    brm = function(...) {
      rec$called <- list(...)
      sentinel
    },
    .package = "brms"
  )
  # user control wins verbatim (no double-control formal clash, no
  # auto-generated control list on top of it)
  expect_equal(rec$called$control, list(adapt_delta = 0.99))
})

test_that("mo() terms that share a simplex go to Stan", {
  d <- transform(d_fb, m = rep(0:3, 10))
  expect_error(
    suppressWarnings(brm_cuda(y ~ mo(m, id = "a") + mo(m, id = "a"):x, data = d, family = gaussian(),
                              fallback = "error")),
    "share a simplex"
  )
})
