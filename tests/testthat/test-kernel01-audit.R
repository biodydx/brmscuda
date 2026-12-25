test_that("the density functions take the family from bf()", {
  d <- data.frame(x = rnorm(20), y = rnorm(20))
  expect_identical(brmscuda_param_names(brms::bf(y ~ x, family = stats::gaussian()), d),
                   c("Intercept", "log_sigma", "b_x"))
})

test_that("brm_cuda() handles explicit coef-specific and empty flat b priors cleanly", {
  skip_on_cran()
  skip_if_not(cuda_available(), "CUDA GPU/toolchain not available")
  set.seed(11)
  d <- data.frame(x1 = rnorm(40), x2 = rnorm(40), y = rnorm(40))
  pri_all <- c(
    brms::prior(normal(0, 1), class = b, coef = x1),
    brms::prior(normal(0, 2), class = b, coef = x2),
    brms::prior(normal(0, 2), class = Intercept),
    brms::prior(exponential(1), class = sigma)
  )
  expect_no_warning(
    fit_all <- brm_cuda(y ~ x1 + x2, d, family = stats::gaussian(), prior = pri_all,
                        chains = 1, iter = 30, warmup = 20, seed = 1)
  )
  ps_b <- brms::prior_summary(fit_all)
  ps_b <- ps_b[ps_b$class == "b" & ps_b$coef == "", , drop = FALSE]
  expect_true(all(ps_b$prior %in% c("", "(flat)")))

  fit_empty <- suppressMessages(
    brm_cuda(y ~ x1, d, family = stats::gaussian(),
             prior = brms::set_prior("", class = "b"),
             chains = 1, iter = 30, warmup = 20, seed = 2)
  )
  expect_s3_class(fit_empty, "brmsfit")
})

test_that("brmscuda_tune() works on Gaussian models with default priors", {
  skip_on_cran()
  skip_if_not(cuda_available(), "CUDA GPU/toolchain not available")
  set.seed(12)
  d <- data.frame(x = rnorm(40), y = rnorm(40))
  res <- suppressMessages(
    brmscuda_tune(y ~ x, d, family = stats::gaussian(), n_datasets = 4L,
                  chains = 1L, warmup = 20L, iter = 30L, save = FALSE, verbose = FALSE)
  )
  expect_true(is.data.frame(res) && nrow(res) >= 1L && any(res$best))
})

test_that("brmscuda_compile(force = TRUE) succeeds after runtime is loaded", {
  skip_on_cran()
  skip_if_not(cuda_available(), "CUDA GPU/toolchain not available")
  brmscuda_compile(quiet = TRUE)
  expect_no_error(brmscuda_compile(force = TRUE, quiet = TRUE))
  expect_true(nrow(cuda_devices()) >= 1L)
})
