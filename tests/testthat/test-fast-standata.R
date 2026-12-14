# The fast per-dataset data path in brm_cuda_batch() must reproduce the full brms route exactly.
skip_if_not_installed("brms")

mk <- function(seed, n = 120) {
  set.seed(seed)
  d <- data.frame(x1 = rnorm(n), x2 = runif(n), g = factor(sample(letters[1:6], n, TRUE)), n_t = sample(5:9, n, TRUE))
  d$y <- rbinom(n, 1, plogis(0.3 * d$x1 - d$x2))
  d$yb <- rbinom(n, d$n_t, plogis(0.2 * d$x1))
  d$yg <- rnorm(n, d$x1)
  d
}
nd_of <- function(d) expand.grid(x1 = seq(min(d$x1), max(d$x1), length.out = 7), x2 = seq(0, 1, length.out = 5))

cases <- list(
  fixed  = list(f = y ~ x1 + x2 + I(x1^2), fam = brms::bernoulli(), nd = TRUE),
  smooth = list(f = y ~ s(x1, k = 6) + x2, fam = brms::bernoulli(), nd = TRUE),
  gp     = list(f = y ~ gp(x1, x2, k = 6, c = 1.5), fam = brms::bernoulli(), nd = TRUE),
  binom  = list(f = yb | trials(n_t) ~ x1, fam = stats::binomial(), nd = FALSE),
  gauss  = list(f = yg ~ x1 + x2, fam = stats::gaussian(), nd = TRUE),
  ranef  = list(f = y ~ x1 + (1 | g), fam = brms::bernoulli(), nd = FALSE)
)
pr <- c(brms::set_prior("normal(0, 2)", class = "b"))

for (nm in names(cases)) {
  test_that(paste("fast data path matches brms:", nm), {
    cs <- cases[[nm]]
    d1 <- mk(1); d2 <- mk(2)
    nd1 <- if (cs$nd) nd_of(d1); nd2 <- if (cs$nd) nd_of(d2)
    old <- options(brmscuda.verbose = FALSE); on.exit(options(old))
    pr <- if (nm == "gp") NULL else pr
    p1 <- brmscuda:::brmscuda_parse_model(cs$f, d1, cs$fam, pr, newdata = nd1)
    p2 <- brmscuda:::brmscuda_parse_model(cs$f, d2, cs$fam, pr, newdata = nd2)   # dataset 2's own full parse
    fast <- brmscuda:::.make_fast_standata(p1$skel)
    expect_false(is.null(fast))
    f2 <- brmscuda:::.fast_design(fast, d2, nd2)
    expect_true(brmscuda:::.fast_matches(f2, list(N = p2$N, Y = p2$Y, trials = p2$trials, X = p2$X,
                                                   col_aux = p2$col_aux, X_new = p2$X_new)))
  })
}

test_that("support check accepts (1 + x || g) and rejects (1 + x | g)", {
  set.seed(3)
  d <- data.frame(y = rbinom(60, 1, 0.5), x1 = rnorm(60), g = rep(1:6, 10))
  ok <- brmscuda_check_model(y ~ x1 + (1 + x1 || g), d, brms::bernoulli(), error = FALSE)
  bad <- brmscuda_check_model(y ~ x1 + (1 + x1 | g), d, brms::bernoulli(), error = FALSE)
  int <- brmscuda_check_model(y ~ x1 + (1 | g), d, brms::bernoulli(), error = FALSE)
  expect_false(any(grepl("correlated", unlist(ok))))
  expect_true(any(grepl("correlated", unlist(bad))))
  expect_false(any(grepl("correlated", unlist(int))))
})
