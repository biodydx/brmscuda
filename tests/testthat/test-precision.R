# The fast engine computes in single precision. Its densities keep their digits when the data
# are very precise, and a run whose rounding errors are too large is repeated in double precision.

skip_no_gpu <- function() {
  skip_on_cran()
  skip_if_not(cuda_available(), "no GPU / toolchain")
}
quiet <- function(expr) suppressWarnings(suppressMessages(expr))

test_that("densities of very precise data keep their digits", {
  skip_no_gpu()
  set.seed(7)
  n <- 4000L
  x <- rnorm(n)
  beta_y <- rbeta(n, 5e3 * plogis(0.5 * x), 5e3 * plogis(-0.5 * x))
  # the data, and the parameters they were made with
  cases <- list(
    student = list(y ~ x, 0.5 * x + rnorm(n), brms::student(), c(sigma = 0, nu = log(5e3))),
    gamma = list(y ~ x, rgamma(n, 5e3, 5e3 / exp(0.5 * x)), Gamma("log"), c(shape = log(5e3))),
    beta = list(y ~ x, beta_y, brms::Beta(), c(phi = log(5e3))),
    negbinomial = list(y ~ x, rnbinom(n, size = 50, mu = exp(6 + 0.5 * x)), brms::negbinomial(), c(shape = log(50), Intercept = 6)),
    binomial = list(y | trials(m) ~ x, rbinom(n, 5000L, plogis(0.5 * x)), binomial(), numeric()),
    poisson = list(y ~ x, rpois(n, 500 * exp(0.5 * x)), poisson(), c(Intercept = log(500))),
    weibull = list(y ~ x, rweibull(n, 50, exp(0.5 * x) / gamma(1.02)), brms::weibull(), c(shape = log(50))))
  if (!nzchar(Sys.getenv("BRMSCUDA_SLOW_TESTS"))) cases <- cases[c("student", "binomial")]
  for (nm in names(cases)) {
    m <- cases[[nm]]
    d <- data.frame(x, y = m[[2L]], m = 5000L)
    ir <- quiet(brmscuda_ir(m[[1L]], d, family = m[[3L]]))
    ex <- brmscuda:::.brmscuda_linear(ir, list(brmscuda:::.batch_pack_ir(ir)))
    expect_true(brmscuda:::.lm_fp32(ex$ir), label = paste(nm, "in single precision"))
    q <- numeric(ir$D)
    at <- function(name) Filter(function(p) p$name == name, ir$params)[[1L]]$q_offset + 1L
    q[at("b")] <- 0.5
    for (k in names(m[[4L]])) q[at(k)] <- m[[4L]][[k]]
    if (nm == "poisson" || nm == "gamma" || nm == "weibull") q[at("Intercept")] <- q[at("Intercept")] + 0.5 * mean(x)
    # points a few posterior standard deviations around the truth
    ev <- function(q, precision) quiet(brmscuda_eval_logp_grad(ir, q, device = 0L, precision = precision))
    h <- 1e-4
    g <- ev(rbind(matrix(q, ir$D, ir$D, TRUE) + diag(h, ir$D), matrix(q, ir$D, ir$D, TRUE) - diag(h, ir$D)), "double")$grad
    s <- 1 / sqrt(abs(diag(g[seq_len(ir$D), , drop = FALSE] - g[ir$D + seq_len(ir$D), , drop = FALSE])) / (2 * h))
    Q <- matrix(q, 60, ir$D, TRUE) + matrix(rnorm(60 * ir$D), 60) %*% diag(s, ir$D)
    a <- ev(Q, "double")
    b <- ev(Q, "auto")
    expect_lt(sd(a$lp - b$lp), 0.02, label = paste(nm, "log density error"))
    expect_lt(abs(mean(a$lp - b$lp)), 2e-5 * abs(mean(a$lp)), label = paste(nm, "constant"))
    expect_lt(max(abs(a$grad - b$grad) %*% diag(s, ir$D)), 0.02, label = paste(nm, "gradient error"))
  }
})

test_that("datasets that need double precision get it, and no others", {
  skip_no_gpu()
  set.seed(8)
  make <- function(n) {
    x <- rnorm(n)
    data.frame(x, y = 0.5 * x + rt(n, 5))
  }
  dl <- list(make(40), make(20000), make(40))
  ir <- quiet(brmscuda_ir(y ~ x, dl[[1L]], family = brms::student()))
  packed <- lapply(dl, function(d) brmscuda:::.batch_pack_ir(quiet(brmscuda_ir(y ~ x, d, family = brms::student()))))
  run <- function(i, ...) {
    brmscuda_sample_batch(ir, packed[i], chains = 2, warmup = 120, draws = 30, seeds = 100L + i, device = 0L,
                          adapt_delta = 0.9995, quiet = TRUE, ...)
  }
  a <- run(1:3)
  expect_identical(a$meta$double, 2L)
  expect_true(all(a$init_fail == 0L))
  expect_true(all(is.finite(a$draws_q)))
  rows <- function(b) (b - 1L) * 60L + 1:60
  one <- run(2L, precision = "double")
  expect_identical(a$draws_q[rows(2L), ], one$draws_q)
  expect_identical(a$lp[rows(2L)], one$lp)
  # (the largest dataset sets the number of threads per chain, so it stays in the batch)
  for (b in c(1L, 3L)) expect_identical(a$draws_q[rows(b), ], run(c(2L, b))$draws_q[rows(2L), ])
  s <- run(1:3, summary_only = TRUE)
  expect_identical(s$meta$double, 2L)
  expect_identical(s$init_fail_b, c(0L, 0L, 0L))
  expect_equal(s$mean_lf, as.numeric(tapply(a$n_leapfrog, rep(1:3, each = 60L), mean)))
  # a single fit
  big <- quiet(brmscuda_ir(y ~ x, dl[[2L]], family = brms::student()))
  expect_message(
    f <- brmscuda_sample(big, chains = 2, warmup = 120, draws = 30, seed = 102L, device = 0L, adapt_delta = 0.9995),
    "double precision")
  expect_match(f$meta$engine, "general|double")
})

test_that("arrays that do not fit into shared memory move to the workspace", {
  ir <- list(D = 10L)
  src <- c("  static constexpr int J = 3000;", "    __shared__ double s_a[J];", "    __shared__ double s_b[4000];",
           "    __shared__ int s_c[100];", "    double x = s_a[0];")
  r <- brmscuda:::.brmscuda_spill(paste(src, collapse = "\n"), ir)
  x <- unlist(strsplit(r$text, "\n"))
  expect_match(x[3L], "BRMSCUDA_SCRATCH(double, s_b, 4000, 0);", fixed = TRUE)
  expect_identical(x[-3L], src[-3L])
  expect_identical(r$scratch, 4000)
  small <- paste(src[-3L], collapse = "\n")
  expect_identical(brmscuda:::.brmscuda_spill(small, ir), list(text = small, scratch = 0))

  skip_no_gpu()
  # 2,000 groups in the general engine: more than 48 KB of arrays
  set.seed(9)
  d <- data.frame(g = factor(rep(1:2000, 2)), x = rnorm(4000))
  d$y <- 3 + 0.5 * d$x + rnorm(2000, 0, 0.5)[d$g] + rnorm(4000)
  d <- d[d$y > 0, ]
  ir <- quiet(brmscuda_ir(y | trunc(lb = 0) ~ x + (1 | g), d))
  Q <- matrix(rnorm(2 * ir$D, 0, 0.2), 2)
  a <- quiet(brmscuda_eval_logp_grad(ir, Q))
  b <- quiet(brmscuda_eval_logp_grad(ir, Q, device = 0L))
  expect_equal(a$lp, b$lp, tolerance = 1e-10)
  expect_equal(a$grad, b$grad, tolerance = 1e-8)
  s <- quiet(brmscuda_sample(ir, chains = 2, warmup = 60, draws = 20, device = 0L))
  expect_true(all(is.finite(s$draws_q)) && all(s$init_fail == 0L))
})

test_that("large models use the fast engine", {
  mode <- function(f, d, fam = gaussian()) {
    ir <- quiet(brmscuda_ir(f, d, family = fam))
    ex <- brmscuda:::.brmscuda_linear(ir, list(brmscuda:::.batch_pack_ir(ir)))
    if (is.null(ex)) "general" else brmscuda:::.brmscuda_engine_label(ex$ir)
  }
  d <- data.frame(x = rnorm(9000), g = factor(rep(1:3000, 3)))
  d$y <- rnorm(9000)
  d$b <- as.integer(d$y > 0)
  expect_match(mode(b ~ x + (1 + x | g), d, brms::bernoulli()), "single precision")
  expect_match(mode(y ~ x + (1 | g), d), "linear|sufficient")
  d <- data.frame(x = rnorm(70000), b = rbinom(70000, 1, 0.5))
  expect_match(mode(b ~ x, d, brms::bernoulli()), "linear")
})

test_that("coefficients of an exact GP are right for any amplitude", {
  skip_no_gpu()
  # amplitudes far above 1 need a larger jitter. The conversion of the draws and the prediction
  # must use the same one: a different one moves the predicted function at the later points.
  set.seed(10)
  d <- data.frame(x = seq(-2, 2, length.out = 25))
  d$y <- 4e4 + 9e3 * sin(2 * d$x) + rnorm(25, 0, 1e3)
  f <- quiet(brm_cuda(y ~ gp(x), d, chains = 8, iter = 1200, warmup = 700, seed = 4, fallback = "error"))
  p <- as.matrix(f, variable = c("b_Intercept", "sdgp_gpx", "lscale_gpx", "sigma"))
  expect_gt(median(p[, 2L]), 1000)
  expect_lt(max(abs(as.matrix(f, variable = "^zgp_", regex = TRUE))), 7)   # standard normal a priori
  # posterior mean of the function given the other parameters, in closed form
  cov <- function(x, y, p) p[2L]^2 * exp(-outer(x / 4, y / 4, "-")^2 / (2 * p[3L]^2))
  exact <- function(new) rowMeans(apply(p, 1L, function(p) {
    p[1L] + cov(new, d$x, p) %*% solve(cov(d$x, d$x, p) + diag(p[4L]^2, 25L), d$y - p[1L])
  }))
  near <- function(new, e) expect_lt(max(abs(colMeans(e) - exact(new)) / apply(e, 2L, sd)), 0.2)
  near(d$x, brms::posterior_epred(f))
  new <- c(-1.9, 0.07, 1.33)
  near(new, brms::posterior_epred(f, newdata = data.frame(x = new)))
  # an ordinary amplitude, through brms alone as well
  big <- d
  d$y <- d$y / 1e4
  u <- quiet(brm_cuda(y ~ gp(x), d, chains = 8, iter = 1200, warmup = 700, seed = 4, fallback = "error"))
  p <- as.matrix(u, variable = c("b_Intercept", "sdgp_gpx", "lscale_gpx", "sigma"))
  near(d$x, brms::posterior_epred(u))
  near(new, brms::posterior_epred(u, newdata = data.frame(x = new)))
  low <- which(p[, 2L] <= 10)
  p <- p[low, ]
  class(u) <- setdiff(class(u), "brmsfit_cuda")
  near(d$x, brms::posterior_epred(u, draw_ids = low))
  d <- big
  expect_true(is.finite(quiet(brms::loo(f))$estimates[1L, 1L]))
  # the same draws through a factor and a numeric `by`
  d$g <- factor(rep(c("a", "b"), length.out = 25))
  d$z <- 2
  g <- quiet(brm_cuda(y ~ gp(x, by = g), d, chains = 2, iter = 400, warmup = 300, seed = 4, fallback = "error"))
  expect_equal(colMeans(brms::posterior_epred(g, newdata = transform(d, x = x + 1e-5))), colMeans(brms::posterior_epred(g)), tolerance = 0.01)
  h <- quiet(brm_cuda(y ~ gp(x, by = z), d, chains = 2, iter = 400, warmup = 300, seed = 4, fallback = "error"))
  expect_equal(colMeans(brms::posterior_epred(h)), d$y, tolerance = 0.1)
  expect_equal(colMeans(brms::posterior_epred(h, newdata = transform(d, x = x + 1e-5))), colMeans(brms::posterior_epred(h)), tolerance = 0.01)
})
