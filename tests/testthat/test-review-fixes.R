# Regression tests for two bugs found in review on 2026-12-10.

test_that("a single-predictor model keeps b as a vector (b.1, not bare b)", {
  skip_if_not_installed("brms")
  set.seed(3)
  d <- data.frame(x = rnorm(30))
  d$y <- 1 + 0.7 * d$x + rnorm(30)
  ir <- brmscuda_ir(y ~ x, data = d, family = gaussian())
  pb <- Filter(function(p) p$name == "b", ir$params)[[1]]
  expect_identical(pb$size, 1L)
  expect_true(.brmscuda_param_is_vector(pb))
  vn <- .brmscuda_csv_varnames(ir)
  expect_true("b.1" %in% vn)
  expect_false("b" %in% vn)
  # scalars stay scalars
  expect_true(all(c("Intercept", "sigma") %in% vn))
})

test_that("binomial probit stays finite when Phi(eta) saturates (y == N / y == 0)", {
  skip_if_not_installed("brms")
  skip_if_not(nzchar(Sys.which("nvcc")) || nzchar(Sys.which("g++")),
              "no compiler for the CPU reference")
  x <- seq(-3, 3, length.out = 40)
  n <- rep(10L, 40)
  y <- ifelse(x > 0, n, 0L)           # perfectly separated
  d <- data.frame(y = y, n = n, x = x)
  ir <- brmscuda_ir(brms::bf(y | trials(n) ~ x), data = d,
                    family = binomial(link = "probit"))
  q <- c(6, 0)                         # eta = 6 * x: saturates at |x| > 1.375 / 6.25
  res <- brmscuda_eval_logp_grad(ir, matrix(q, nrow = 1), quiet = TRUE)
  expect_true(is.finite(res$lp))
  expect_true(all(is.finite(res$grad)))
  # Independent reference: R's dbinom handles mu = 0 / 1 exactly like Stan's
  # binomial_lpmf branches; brms default Intercept prior student_t(3, 0, 2.5),
  # flat b, no Jacobian (both unbounded).
  eta <- q[2] + q[1] * (x - mean(x))
  ll <- sum(stats::dbinom(y, n, stats::pnorm(eta), log = TRUE))
  lprior <- stats::dt(q[2] / 2.5, df = 3, log = TRUE) - log(2.5)
  expect_equal(res$lp, ll + lprior, tolerance = 1e-10)
})
