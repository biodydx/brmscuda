test_that("coefficient-specific Normal and Student-t priors override each other", {
  d <- data.frame(y = rep(0:1, 10), x = 1:20, z = (1:20)^2)
  p <- c(brms::prior(student_t(4, 0.3, 1.2), class = b),
         brms::prior(normal(-0.2, 0.5), class = b, coef = z))
  expect_equal(brmscuda_parse_model(y ~ x + z, d, prior = p)$fixed_priors,
               c(0.3, 1.2, -0.2, 0.5, 4, 0))
  expect_error(brmscuda_check_model(y ~ x, d, prior = brms::prior(student_t(0, 1, 2), class = b)), "nu")
  expect_null(brmscuda:::.prior_args("normal(mean(1), 1)"))
  expect_null(brmscuda:::.prior_args("normal(sd = 2, mean = 1)"))
})

test_that("GP batch requires an explicit length scale prior", {
  d <- data.frame(y = rep(0:1, 5), x = 1:10)
  e <- d
  e$x[10] <- 100
  f <- y ~ gp(x, k = 5, cov = "matern32")
  expect_error(brm_cuda_batch(f, list(d, e)), "lscale")
  p <- brms::prior(lognormal(-1, 0.4), class = lscale, coef = gpx)
  plan <- brmscuda_parse_model(f, d, prior = p)
  expect_null(brmscuda:::.data_dependent_defaults(plan$skel, plan$family_info))
})

test_that("batch fitting has no subset refit arguments", {
  expect_identical(grep("^check_", names(formals(brm_cuda_batch)), value = TRUE),
                   "check_default_priors")
})

test_that("two-arm integration respects symmetry and observed counts", {
  x <- brmscuda_quadrature(c(26, 26, 51), c(26, 51, 26))
  expect_equal(x$pr_benefit[1], 0.5, tolerance = 1e-9)
  expect_equal(sum(x$pr_benefit[2:3]), 1, tolerance = 1e-9)
  expect_equal(x$rate_control[2], x$rate_treat[3], tolerance = 1e-9)
  expect_true(x$pr_benefit[2] > 0.99)
  expect_error(brmscuda_quadrature(-1, 50), "counts")
  expect_error(brmscuda_quadrature(1, 101), "counts")
  expect_error(brmscuda_quadrature(1:2, 1), "counts")
})
