set.seed(11)
d <- data.frame(x1 = rnorm(60), x2 = rnorm(60), g = factor(rep(1:6, 10)))
d$y <- rbinom(60, 1, plogis(0.3 * d$x1))
d$n <- 10L
d$k <- rbinom(60, 10, 0.4)
d$yc <- rnorm(60)
d$cnt <- rpois(60, 3)

# the kernel of 0.1 takes these models only (engine = "legacy")
reject <- function(..., pattern) {
  expect_error(brmscuda_parse_model(...), pattern)
}

test_that("supported models pass the check", {
  expect_length(brmscuda_check_model(y ~ x1 + x2, d, brms::bernoulli()), 0)
  expect_length(brmscuda_check_model(y ~ s(x1, k = 5) + (1 | g), d, brms::bernoulli()), 0)
  expect_length(brmscuda_check_model(y ~ gp(x1, x2, k = 6, c = 1.5), d, brms::bernoulli()), 0)
  expect_length(brmscuda_check_model(k | trials(n) ~ x1, d, binomial()), 0)
  expect_length(brmscuda_check_model(yc ~ x1, d, gaussian()), 0)
  expect_length(brmscuda_check_model(cnt ~ x1, d, poisson()), 0)
  ok_pri <- c(brms::prior(normal(0, 1), class = b),
              brms::prior(student_t(3, 0, 2), class = Intercept),
              brms::prior(exponential(2), class = sd))
  expect_length(brmscuda_check_model(y ~ x1 + (1 | g), d, brms::bernoulli(), prior = ok_pri), 0)
  expect_s3_class(brmscuda_supported(), "tbl_df")
})

test_that("unsupported families and links are rejected", {
  reject(y ~ x1, d, brms::bernoulli("probit"), pattern = "logit link")
  reject(cnt ~ x1, d, brms::negbinomial(), pattern = "Unsupported family")
})

test_that("unsupported priors are rejected, not silently replaced", {
  reject(y ~ x1, d, brms::bernoulli(), prior = brms::prior(cauchy(0, 1), class = b),
         pattern = "not supported")
  reject(y ~ x1, d, brms::bernoulli(), prior = brms::prior(horseshoe(1), class = b),
         pattern = "not supported")
  reject(y ~ x1, d, brms::bernoulli(), prior = brms::prior(normal(0, 1), class = b, lb = 0),
         pattern = "bounds")
  reject(y ~ x1 + (1 | g), d, brms::bernoulli(), prior = brms::prior(gamma(2, 1), class = sd),
         pattern = "not supported")
  reject(y ~ x1 + (1 | g), d, brms::bernoulli(), prior = brms::prior(normal(1, 1), class = sd),
         pattern = "mean 0")
})

test_that("unsupported formula features are rejected", {
  reject(y ~ x1 + (1 + x1 | g), d, brms::bernoulli(), pattern = "correlated")
  reject(y ~ gp(x1), d, brms::bernoulli(), pattern = "exact gp")
  reject(y ~ gp(x1, k = 5, c = 1.5) + gp(x2, k = 5, c = 1.5), d, brms::bernoulli(), pattern = "more than one gp")
  reject(brms::bf(yc ~ x1, sigma ~ x2), d, gaussian(), pattern = "distributional")
  reject(y | weights(n) ~ x1, d, brms::bernoulli(), pattern = "weights")
  reject(y ~ x1 + offset(x2), d, brms::bernoulli(), pattern = "offset")
  reject(y ~ mo(as.integer(g)), d, brms::bernoulli(), pattern = "special terms")
})

test_that("size limits are reported before fitting", {
  big <- data.frame(x1 = rnorm(1100)); big$y <- rbinom(1100, 1, 0.5)
  reject(y ~ x1, big, brms::bernoulli(), pattern = "exceeds the limit of 1024")
})
