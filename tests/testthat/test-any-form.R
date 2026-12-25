# A model may be written in any form that brms takes, and gives a fit that brms can use.

skip_no_gpu <- function() {
  skip_on_cran()
  skip_if_not(cuda_available(), "no GPU / toolchain")
}
set.seed(11)
n <- 90L
d <- data.frame(x = rnorm(n), z = rnorm(n), g = factor(sample(c("a", "b", "c", "d"), n, TRUE)))
d$y <- 1 + 0.5 * d$x + c(-0.6, 0, 0.3, 0.6)[d$g] + rnorm(n, 0, 0.7)
d$r <- as.integer(d$y > 1)
pr <- brms::prior(normal(0, 2), class = "b")
quiet <- function(expr) suppressWarnings(suppressMessages(expr))
run <- function(formula, data = d, ...) {
  quiet(brm_cuda(formula, data, ..., chains = 2, iter = 200, seed = 3, fallback = "error"))
}
draws <- function(fit) { m <- as.matrix(fit); matrix(m, nrow(m)) }

# ---- no GPU needed -----------------------------------------------------------

test_that("data are taken in the forms brm() takes", {
  plain <- brmscuda:::.plain_data
  ref <- d[c("x", "y")]
  expect_identical(plain(ref), ref)
  expect_identical(plain(tibble::as_tibble(ref)), ref)
  expect_identical(plain(as.list(ref)), ref)
  expect_equal(plain(as.matrix(ref)), ref)
  expect_error(plain(quote(a + b)), "coercible")
  expect_error(plain(NULL), "must be specified")
  expect_error(brm_cuda(y ~ x), "missing|specified")
})

test_that("the family comes from the formula, the argument or the response", {
  fam <- function(...) quiet(brmscuda:::.model_family(..., fun = "f"))
  expect_identical(fam(brms::bf(y ~ x) + brms::student(), d, brms::bernoulli())$family, "student")
  expect_identical(fam(y ~ x, d, "poisson"), "poisson")
  expect_identical(fam(y ~ x, d, NULL)$family, "gaussian")
  expect_identical(fam(r ~ x, d, NULL)$family, "bernoulli")
  expect_identical(fam("r ~ x", d, NULL)$family, "bernoulli")
  expect_identical(fam(brms::bf(r ~ x), transform(d, r = r == 1), NULL)$family, "bernoulli")
  expect_identical(fam(r ~ x, transform(d, r = factor(r, labels = c("no", "yes"))), NULL)$family, "bernoulli")
  expect_identical(fam(r | weights(x) ~ x, d, NULL)$family, "bernoulli")
  expect_identical(fam(log(y^2) ~ x, d, NULL)$family, "gaussian")
  expect_identical(fam(brms::bf(y ~ x) + brms::bf(z ~ x), d, NULL)$family, "gaussian")
  expect_message(brmscuda:::.model_family(r ~ x, d, NULL, "brm_cuda"), "using bernoulli")
})

test_that("brm() hands other backends to brms unchanged", {
  mock <- function(...) brm(y ~ x, data = d, ..., backend = "mock", mock_fit = "m", rename = FALSE)
  f <- mock(prior = pr)
  expect_identical(f$fit, "m")
  expect_identical(class(f), "brmsfit")
  expect_identical(attr(f$data, "data_name"), "d")
  expect_identical(f$family$family, "gaussian")
  l <- lapply(list(y ~ x, z ~ x), brm, data = d, backend = "mock", mock_fit = "m", rename = FALSE)
  expect_identical(l[[2L]]$fit, "m")
  expect_error(brm(y ~ x, data = d, backend = "nonsense"), "should be one of")
})

test_that("a failed GPU run falls back to Stan with a warning, or stops", {
  local_mocked_bindings(brmscuda_sample = function(...) stop("out of memory"),
                        cuda_available = function(...) TRUE)
  expect_error(brm_cuda(y ~ x, d, gaussian(), fallback = "error"), "GPU run failed: out of memory")
  used <- NULL
  real <- brms::brm
  local_mocked_bindings(brm = function(..., empty = FALSE) {
    if (isTRUE(empty)) return(real(..., empty = TRUE))
    used <<- list(...)
    "stan"
  }, .package = "brms")
  expect_warning(f <- brm_cuda(y ~ x, d, gaussian(), backend = "cuda"), "out of memory")
  expect_identical(f, "stan")
  expect_true(used$backend %in% c("cmdstanr", "rstan"))
  local_mocked_bindings(cuda_available = function(...) FALSE)
  expect_warning(brm_cuda(y ~ x, d, gaussian()), "no usable GPU")
})

# ---- GPU -----------------------------------------------------------------------

test_that("every way to write a model gives the same draws", {
  skip_no_gpu()
  ref <- draws(run(y ~ x + (1 | g), d, gaussian(), pr))
  same <- function(...) expect_identical(draws(run(...)), ref)
  fo <- y ~ x + (1 | g)
  same(fo, d, "gaussian", pr)
  same("y ~ x + (1 | g)", d, gaussian, pr)
  same(brms::bf(y ~ x + (1 | g)), d, brms::brmsfamily("gaussian"), pr)
  same(brms::bf(y ~ 1 + x + (1 | gr(g))) + gaussian(), prior = pr)
  same(brms::bf(y ~ (1 | g) + x, family = gaussian()), prior = pr)
  same(fo, d, gaussian(), brms::set_prior("normal(0, 2)", class = "b"))
  same(fo, d, gaussian(), brms::prior(normal(0, 1 + 1), coef = "x"))
  table <- quiet(brms::default_prior(fo, d))
  table$prior[table$class == "b"] <- "normal(0, 2)"
  same(fo, d, gaussian(), table)
  same(fo, tibble::as_tibble(d), gaussian(), pr)
  same(fo, as.list(d), gaussian(), pr)
  same(fo, transform(d, g = as.character(g)), gaussian(), pr)
  same(fo, transform(d, g = factor(g, levels = c(levels(g), "unused"))), gaussian(), pr)
  same(fo, rbind(d, transform(d[1:3, ], y = NA)), gaussian(), pr)
  same(fo, d, NULL, pr)
  same(fo, d, gaussian(), pr, cores = 2, backend = "cmdstanr", refresh = 0, init = 0, sample_prior = "no",
       control = list(adapt_delta = 0.95))
  expect_identical(draws(do.call(run, list(fo, d, gaussian(), pr))), ref)
  expect_identical(draws((function(f, dat, ...) run(f, dat, ...))(fo, d, gaussian(), pr)), ref)

  ref <- draws(run(r ~ x + z, d, brms::bernoulli(), pr))
  same(r ~ x + z, transform(d, r = r == 1), brms::bernoulli(), pr)
  same(r ~ x + z, transform(d, r = factor(r, labels = c("no", "yes"))), "bernoulli", pr)
  same(r ~ ., d[c("r", "x", "z")], prior = pr)
})

test_that("a GPU fit looks like a Stan fit to brms", {
  skip_no_gpu()
  fit <- quiet(brm(y ~ x + (1 | g), data = d, backend = "cuda", seed = 1))
  expect_s3_class(fit, c("brmsfit_cuda", "brmsfit"), exact = TRUE)
  expect_equal(c(brms::ndraws(fit), brms::nchains(fit), brms::niterations(fit)), c(4000, 4, 1000))
  # the variables of a Stan fit, in its order; z_1 needs save_pars(all = TRUE)
  expect_identical(brms::variables(fit), c(
    "b_Intercept", "b_x", "sd_g__Intercept", "sigma", "Intercept",
    sprintf("r_g[%s,Intercept]", c("a", "b", "c", "d")), "lprior", "lp__"))
  all_pars <- run(y ~ x + (1 | g), d, gaussian(), save_pars = brms::save_pars(all = TRUE))
  expect_true("z_1[1,1]" %in% brms::variables(all_pars))
  expect_output(print(fit), "Data: d (Number of observations: 90)", fixed = TRUE)
  op <- options(brms.backend = "cuda")
  on.exit(options(op))
  expect_identical(draws(quiet(brm(y ~ x + (1 | g), data = d, seed = 1))), draws(fit))
})

test_that("any number of chains, draws and thinning works", {
  skip_no_gpu()
  f <- quiet(brm_cuda(r ~ x + z, d, brms::bernoulli(), pr, chains = 6, iter = 300, thin = 3))
  expect_equal(c(brms::nchains(f), brms::ndraws(f)), c(6, 300))
  s <- summary(f)
  expect_identical(c(s$iter, s$warmup, s$thin), c(300, 150, 3))
  expect_length(unique(as.matrix(f)[, "b_x"]), 300L)
  expect_identical(vapply(f$fit@sim$samples, function(x) attr(x, "args")$chain_id, 1L), 1:6)
  f0 <- brm_cuda(r ~ x + z, d, brms::bernoulli(), pr, chains = 0)
  expect_error(as.matrix(f0), "posterior draws")
  expect_equal(brms::ndraws(quiet(update(f0, newdata = d, iter = 200))), 400)
})

test_that("update(), kfold() and brm_multiple() run on the GPU", {
  skip_no_gpu()
  local_mocked_bindings(.stan_backend = function(...) stop("went to Stan"))
  fit <- run(y ~ x + (1 | g), d, gaussian(), pr)
  half <- d[1:60, ]
  u <- quiet(update(fit, newdata = half, seed = 3))
  expect_identical(draws(u), draws(run(y ~ x + (1 | g), half, gaussian(), pr)))
  expect_identical(attr(u$data, "data_name"), "half")
  expect_false(identical(draws(quiet(update(fit))), draws(fit)))
  u <- quiet(update(fit, formula. = ~ . + z, newdata = d, iter = 100, chains = 1))
  expect_s3_class(u, "brmsfit_cuda")
  expect_equal(c(brms::ndraws(u), nrow(brms::fixef(u))), c(50, 3))
  u <- quiet(update(fit, prior = brms::prior(normal(0, 0.001), class = "b")))
  expect_lt(abs(brms::fixef(u)["x", "Estimate"]), 0.01)
  expect_error(update(fit, data = d), "newdata")

  k <- quiet(brms::kfold(fit, K = 2))
  expect_s3_class(k, "kfold")
  l <- quiet(brms::loo(fit))
  expect_lt(abs(k$estimates[1L, 1L] - l$estimates[1L, 1L]), 3 * l$estimates[1L, 2L])

  sets <- list(d, half, d[31:90, ])
  m <- quiet(brm_multiple(y ~ x + (1 | g), sets, prior = pr, chains = 2, iter = 200, seed = 3, backend = "cuda"))
  expect_s3_class(m, "brmsfit_multiple")
  expect_equal(brms::nchains(m), 6)
  one <- quiet(brm_cuda(y ~ x + (1 | g), d, gaussian(), pr, chains = 2, iter = 200, seed = 3))
  expect_equal(draws(m)[1:200, ], draws(one)[, ], ignore_attr = TRUE, tolerance = 0)
  expect_equal(brms::nchains(quiet(update(m, newdata = sets[1:2]))), 4)
})

test_that("`file` keeps a fit until the model or the data change", {
  skip_no_gpu()
  tf <- tempfile()
  a <- run(y ~ x, d, gaussian(), pr, file = tf)
  expect_true(file.exists(paste0(tf, ".rds")))
  expect_identical(draws(run(y ~ x, d[1:50, ], gaussian(), pr, file = tf)), draws(a))
  expect_identical(draws(run(y ~ x, d, gaussian(), pr, file = tf, file_refit = "on_change")), draws(a))
  b <- run(y ~ x, d[1:50, ], gaussian(), pr, file = tf, file_refit = "on_change")
  expect_identical(stats::nobs(b), 50L)
})

test_that("brm_cuda_batch() and bart_cuda() take data in any form", {
  skip_no_gpu()
  sets <- list(d, d[1:70, ], d[20:90, ])
  b <- function(s, ...) quiet(brm_cuda_batch(r ~ x + z, s, prior = pr, newdata_list = d[1:5, ], theta = 0.5,
                                             chains = 2, iter = 200, seeds = 1, fallback = "error", ...))
  ref <- b(sets, family = brms::bernoulli())$predictions
  expect_identical(b(sets)$predictions, ref)
  expect_identical(b(lapply(sets, tibble::as_tibble), family = "bernoulli")$predictions, ref)
  expect_identical(b(stats::setNames(sets, c("u", "v", "w")), family = brms::bernoulli)$predictions, ref,
                   ignore_attr = TRUE)
  t1 <- bart_cuda(y ~ x + z, sets, ntree = 20, chains = 2, iter = 100, seeds = 1)$fitted
  t2 <- bart_cuda(y ~ x + z, lapply(sets, tibble::as_tibble), ntree = 20, chains = 2, iter = 100, seeds = 1)$fitted
  expect_equal(t2, t1, ignore_attr = TRUE)
})
