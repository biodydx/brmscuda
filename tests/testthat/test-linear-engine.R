# The fast engine for linear predictors must agree with the general double
# precision engine, on the CPU and inside the sampler.

skip_no_gpu <- function() {
  skip_on_cran()
  skip_if_not(cuda_available(), "no CUDA GPU / toolchain")
}
q_ <- function(expr) suppressWarnings(suppressMessages(expr))

lin_data <- function(n = 120) {
  set.seed(3)
  d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), g = factor(sample(7, n, TRUE)),
                  h = factor(sample(5, n, TRUE)), k = factor(sample(4, n, TRUE)),
                  o = rnorm(n, 0, .3), w = runif(n, .5, 2), tr = sample(5:12, n, TRUE))
  e <- .3 * d$x1 - .2 * d$x2
  d$y <- 100 + e + rnorm(n)
  d$b <- rbinom(n, 1, plogis(e))
  d$bn <- rbinom(n, d$tr, plogis(e))
  d$c <- rnbinom(n, mu = exp(1 + e), size = 3)
  d$p <- rgamma(n, 3, 3 / exp(e))
  d$u <- rbeta(n, 3 * plogis(e), 3 * plogis(-e))
  d$ord <- factor(findInterval(e + rlogis(n), c(-1, 0, 1.2)), ordered = TRUE)
  d$cen <- sample(c("none", "right", "left"), n, TRUE, c(.6, .25, .15))
  d$cat <- factor(sample(letters[1:4], n, TRUE))
  d$xg <- rep(seq(-24, 24, length.out = 10), length.out = n)
  d
}

lin_models <- function() {
  b <- brms::bf
  list(
    list(y | weights(w) ~ x1 + s(x2, k = 5) + offset(o) + (1 + x1 | g) + (1 | h) + (1 + x2 || k),
         gaussian(), "sufficient"),
    list(y ~ x2 + gp(x1, k = 6, c = 5 / 4), gaussian(), "sufficient"),
    list(y ~ gp(x1, by = x2, k = 6, c = 5 / 4), gaussian(), "sufficient"),
    list(c ~ k + gp(x1, by = k, k = 5, c = 5 / 4) + gp(x2, k = 5, c = 5 / 4, cov = "matern32") + (1 | g),
         poisson(), "linear (single precision)"),
    list(b ~ gp(x1, x2, by = h, k = 3, c = 5 / 4, iso = FALSE), brms::bernoulli(),
         "linear (single precision)"),
    list(y | weights(w) ~ gp(xg, scale = FALSE), gaussian(), "sufficient"),
    list(y ~ gp(xg, by = x2, scale = FALSE) + (1 | g), gaussian(), "sufficient"),
    list(c ~ k + gp(xg, by = k, scale = FALSE) + gp(x2, k = 5, c = 5 / 4), poisson(),
         "linear (single precision)"),
    list(p ~ x1 + (1 | g), brms::lognormal(), "sufficient"),
    list(b | weights(w) ~ x1 + offset(o) + s(x2, k = 5) + (1 + x1 + x2 | g) + (1 | h),
         brms::bernoulli(), "linear (single precision)"),
    list(b ~ x1 + (1 + x1 | g), brms::bernoulli(), "linear (single precision)"),
    list(bn | trials(tr) ~ x1 + (1 | g), binomial(), "linear (single precision)"),
    list(c | weights(w) ~ x1 + (1 | g), brms::negbinomial(), "linear (single precision)"),
    list(c ~ x1 + offset(o), poisson(), "linear (single precision)"),
    list(p ~ x1, Gamma("log"), "linear (single precision)"),
    list(p ~ x1 + x2, brms::weibull(), "linear (single precision)"),
    list(u ~ x1 + (1 | g), brms::Beta(), "linear (single precision)"),
    list(y ~ x1 + (1 | g), brms::student(), "linear (single precision)"),
    list(b(y ~ x1 + (1 | g), sigma ~ x2), gaussian(), "linear (single precision)"),
    list(b(c ~ x1 + (1 | g), zi ~ x2), brms::zero_inflated_poisson(), "double precision density"),
    list(b ~ x1, brms::bernoulli("probit"), "double precision density"),
    list(ord | weights(w) ~ x1 + (1 + x1 | g), brms::cumulative(), "linear (single precision)"),
    list(ord ~ x1, brms::sratio(), "linear (single precision)"),
    list(ord ~ x1, brms::cratio(), "linear (single precision)"),
    list(ord ~ x1, brms::acat(), "linear (single precision)"),
    list(ord ~ x1, brms::cumulative("cauchit"), "double precision density"),
    list(ord ~ x1, brms::acat("probit_approx"), "double precision density"),
    list(y | cens(cen) + weights(w) ~ x1 + (1 + x1 | g), gaussian(), "linear (single precision)"),
    list(b(y | cens(cen) ~ x1 + offset(o), sigma ~ x2), gaussian(), "linear (single precision)"),
    list(p | cens(cen) ~ x1 + s(x2, k = 5), brms::lognormal(), "linear (single precision)"),
    list(p | cens(cen) ~ x1 + (1 | g), brms::weibull(), "linear (single precision)"),
    list(p | cens(cen) + weights(w) ~ x1, brms::exponential(), "linear (single precision)"),
    list(cat | weights(w) ~ x1 + x2, brms::categorical(), "linear (single precision)"),
    list(cat ~ 1, brms::categorical(), "linear (single precision)"),
    list(cat ~ x1 + offset(o) + (1 + x1 | g) + (1 | p | h), brms::categorical(),
         "linear (single precision)"),
    list(b(y ~ x1 + (1 + x1 | p | g), sigma ~ x2 + (1 | p | g) + (1 | h)), gaussian(),
         "linear (single precision)"),
    list(b(c ~ x1 + (1 | g), zi ~ (1 + x2 || h)), brms::zero_inflated_poisson(),
         "double precision density"))
}

check_lin <- function(m, device) {
  ir <- q_(brmscuda_ir(m[[1L]], lin_data(), family = m[[2L]]))
  ex <- brmscuda:::.brmscuda_linear(ir, list(brmscuda:::.batch_pack_ir(ir)))
  expect_false(is.null(ex))
  expect_match(brmscuda:::.brmscuda_engine_label(ex$ir), m[[3L]], fixed = TRUE)
  set.seed(1)
  Q <- matrix(runif(12 * ir$D, -.8, .8), 12)
  int <- unlist(lapply(ir$params, function(p) if (p$name == "Intercept") p$q_offset + 1))
  if (identical(all.vars(as.formula(if (inherits(m[[1L]], "brmsformula")) m[[1L]]$formula else m[[1L]]))[1L], "y")) {
    Q[, int] <- Q[, int] + 100
  }
  a <- brmscuda_eval_logp_grad(ir, Q, quiet = TRUE)
  b <- brmscuda_eval_logp_grad(ir, Q, device = device, quiet = TRUE, precision = "auto")
  # an intercept near 100 is stored to 4e-6, which the gradient magnifies
  near100 <- length(int) > 0 && max(abs(Q[, int])) > 50
  # the derivative of the interpolated root of an exact GP is good to 1e-4
  root <- !is.null(ex$ir$linear$gpx)
  expect_true(all(is.finite(a$lp)))
  expect_lt(max(abs(a$lp - b$lp) / abs(a$lp)), 1e-5)
  expect_lt(max(abs(a$grad - b$grad) / pmax(1, abs(a$grad))), if (near100 || root) 5e-4 else 1e-4)
}

test_that("models outside the linear engine stay on the general engine", {
  d <- lin_data()
  mode <- function(f, fam) brmscuda:::.brmscuda_linear_mode(q_(brmscuda_ir(f, d, family = fam)))
  d <- d[1:50, ]
  expect_null(mode(y ~ gp(x1, x2, iso = FALSE), gaussian()))
  expect_null(mode(ord ~ x1 + cs(x2), brms::acat()))
  expect_null(mode(y | trunc(lb = 0) ~ x1, gaussian()))
  expect_null(mode(c | cens(cen) ~ x1, poisson()))
  expect_identical(mode(y ~ x1, gaussian()), "gram")
  expect_identical(mode(ord ~ x1, brms::cumulative()), "single")
})

test_that("similar count data share one compiled kernel", {
  hash <- function(top) {
    d <- lin_data()
    d$c[1L] <- top
    ir <- q_(brmscuda_ir(c ~ x1, d, family = brms::negbinomial()))
    brmscuda:::.brmscuda_linear(ir, list(brmscuda:::.batch_pack_ir(ir)))$ir$structure_hash
  }
  expect_identical(hash(12L), hash(90L))
})

test_that("linear engine matches the general engine on the GPU", {
  skip_no_gpu()
  ms <- lin_models()
  if (!nzchar(Sys.getenv("BRMSCUDA_SLOW_TESTS"))) ms <- ms[c(1, 4, 8, 11, 13, 20, 22, 28, 31, 33, 35, 36)]
  for (m in ms) check_lin(m, 0L)
})

test_that("censored normal density is accurate far in the tail", {
  # Stan's normal_lccdf is -Inf beyond 8.25 standard deviations
  set.seed(4)
  d <- data.frame(x = rnorm(40))
  d$y <- d$x + rnorm(40)
  d$cen <- rep(c("none", "right", "left"), length.out = 40)
  ir <- q_(brmscuda_ir(y | cens(cen) ~ 1, d, family = gaussian(),
                       prior = c(brms::prior(normal(0, 1), class = Intercept),
                                 brms::prior(normal(0, 1), class = sigma))))
  Q <- cbind(c(0, .5, -.5, 0), c(0, -1, -2.5, -4))
  sg <- c(none = 0, right = 1, left = -1)[d$cen]
  ex <- t(apply(Q, 1, function(q) {
    s <- exp(q[2])
    z <- (d$y - q[1]) / s
    u <- -sg * z
    m <- exp(dnorm(u, log = TRUE) - pnorm(u, log.p = TRUE))
    c(sum(ifelse(sg == 0, dnorm(z, log = TRUE) - q[2], pnorm(u, log.p = TRUE))) +
        dnorm(q[1], log = TRUE) + dnorm(s, log = TRUE) + log(2) + q[2],
      sum(ifelse(sg == 0, z, sg * m)) / s - q[1],
      sum(ifelse(sg == 0, z^2 - 1, -u * m)) - s^2 + 1)
  }))
  r <- brmscuda_eval_logp_grad(ir, Q, quiet = TRUE, precision = "auto")
  expect_lt(max(abs(r$lp / ex[, 1] - 1)), 1e-5)
  expect_lt(max(abs(r$grad - ex[, 2:3]) / pmax(1, abs(ex[, 2:3]))), 1e-4)
})

test_that("state is not carried over between gradient calls (2 x 2 correlations)", {
  # The correlation gradient was once not reset for exactly two coefficients per
  # group, which only shows when the sampler calls the model repeatedly.
  skip_no_gpu()
  set.seed(5)
  g <- rep(1:20, each = 30)
  u <- rnorm(20, 0, .7)
  d <- data.frame(x = rnorm(600), g = factor(g))
  d$y <- rbinom(600, 1, plogis(.5 * d$x + u[g]))
  ir <- q_(brmscuda_ir(y ~ x + (1 + x | g), d, family = brms::bernoulli(),
                       prior = c(brms::prior(normal(0, 2), class = b),
                                 brms::prior(exponential(1), class = sd))))
  s <- lapply(c("auto", "double"), function(p)
    brmscuda_sample(ir, chains = 4, warmup = 500, draws = 1000, seed = 1L, quiet = TRUE, precision = p))
  expect_match(s[[1L]]$meta$engine, "single precision")
  expect_match(s[[2L]]$meta$engine, "general")
  expect_lt(mean(s[[1L]]$divergent), .01)
  expect_gt(min(s[[1L]]$stepsize), .02)
  m <- vapply(s, function(x) colMeans(x$draws_q), numeric(ir$D))
  sds <- apply(s[[2L]]$draws_q, 2, stats::sd)
  expect_lt(max(abs(m[, 1L] - m[, 2L]) / sds), .25)
})

test_that("single precision is used only where it is precise enough", {
  engine <- function(y, x = rnorm(length(y)), fam = gaussian()) {
    ir <- q_(brmscuda_ir(y ~ x, data.frame(y, x), family = fam))
    brmscuda:::.brmscuda_linear(ir, list(brmscuda:::.batch_pack_ir(ir)))$ir$linear$fp32
  }
  set.seed(1)
  e <- rnorm(200)
  expect_true(engine(e))
  expect_true(engine(500 + e))
  expect_false(engine(1e5 + e))      # mean far larger than the residual sd
  expect_true(engine(1e5 + 1e4 * e))
  expect_true(engine(rpois(200, 5), fam = poisson()))
  expect_false(engine(rpois(200, 1e6), fam = poisson()))
  # one unsuitable dataset puts the whole batch on double precision
  irs <- lapply(c(0, 1e5), function(m) q_(brmscuda_ir(y ~ x, data.frame(y = m + e, x = rev(e)), family = gaussian())))
  expect_false(brmscuda:::.brmscuda_linear(irs[[1L]], lapply(irs, brmscuda:::.batch_pack_ir))$ir$linear$fp32)
})

test_that("the reference point stays small for nearly collinear columns", {
  x <- seq(-1, 1, length.out = 100)
  A <- cbind(1, 1 + 1e-6 * x, x, x + 1e-7 * x^2)
  b <- brmscuda:::.lm_reference(A, 100 + x, rep(1, 100))
  expect_lt(max(abs(b)), 200)
  expect_equal(as.numeric(A %*% b), 100 + x, tolerance = 1e-6)
})

test_that("a numeric by-variable multiplies a GP", {
  d <- lin_data()
  cols <- function(f) {
    ir <- q_(brmscuda_ir(f, d, family = gaussian()))
    brmscuda:::.lm_dense(ir, brmscuda:::.batch_pack_ir(ir))[, -1L]
  }
  expect_equal(cols(y ~ gp(x1, by = x2, k = 6, c = 5 / 4)),
               d$x2 * cols(y ~ gp(x1, k = 6, c = 5 / 4)))
  expect_equal(cols(y ~ gp(xg, by = x2)), d$x2 * cols(y ~ gp(xg)))
  # without grouping of equal values
  expect_equal(cols(y ~ gp(xg, by = x2, k = 6, c = 5 / 4, gr = FALSE)),
               cols(y ~ gp(xg, by = x2, k = 6, c = 5 / 4)))
})

test_that("the table of an exact GP reproduces its covariance", {
  skip_no_gpu()
  set.seed(4)
  d <- data.frame(y = rnorm(60), x = rnorm(60))
  ir <- q_(brmscuda_ir(y ~ gp(x), d, family = gaussian()))
  packed <- list(brmscuda:::.batch_pack_ir(ir))
  g <- brmscuda:::.lm_gps(ir)[[1L]]
  tab <- brmscuda:::.lm_gpx_plan(ir, packed)[[1L]]
  des <- brmscuda:::.lm_gpx_design(g, packed[[1L]])
  for (a in c(1L, 20L, 60L, tab$nodes)) {
    S <- matrix(0, g$size, g$size)
    S[upper.tri(S, TRUE)] <- tab$tab[(a - 1L) * tab$tri + seq_len(tab$tri), 1L]
    S <- S + t(S) - diag(diag(S))
    l <- des$D / (0.5 * sinh(0.08 * (a - 1L)))
    expect_equal(S %*% S, exp(-0.5 * des$d2 / l^2) + diag(1e-12, g$size), tolerance = 1e-9)
  }
  # the rotation to the parametrisation of brms keeps f = L z and is orthogonal
  n <- 5L
  q <- matrix(rnorm(n * ir$D), n)
  b <- brmscuda:::.lm_gpx_rotate(ir, packed, q)
  off <- stats::setNames(lapply(ir$params, `[[`, "q_offset"), vapply(ir$params, `[[`, "", "name"))
  jj <- off$zgp_1 + seq_len(g$size)
  expect_equal(rowSums(b[, jj]^2), rowSums(q[, jj]^2), tolerance = 1e-3)
  expect_equal(b[, -jj], q[, -jj])
  for (i in seq_len(n)) {
    K <- exp(2 * q[i, off$sdgp_1 + 1L]) * exp(-0.5 * des$d2 / exp(2 * q[i, off$lscale_1 + 1L]))
    e <- eigen(K + diag(1e-12, g$size), TRUE)
    f <- e$vectors %*% (sqrt(pmax(e$values, 0)) * crossprod(e$vectors, q[i, jj]))
    L <- t(chol(K + diag(1e-12, g$size)))
    expect_equal(drop(L %*% b[i, jj]), drop(f), tolerance = 1e-5)
  }
})

test_that("exact GP draws give the posterior of the general engine", {
  skip_no_gpu()
  skip_if(Sys.getenv("BRMSCUDA_SLOW_TESTS") != "1", "slow")
  set.seed(5)
  x <- rep(seq(-2, 2, length.out = 12), 5)
  d <- data.frame(x = x, y = sin(2 * x) + rnorm(60, 0, .4))
  fit <- function(precision) {
    q_(brm_cuda_batch(y ~ gp(x), rep(list(d), 20), family = gaussian(), chains = 4, warmup = 500,
                      iter = 1000, seeds = 1L, adapt_delta = .95, return_draws = TRUE,
                      check_default_priors = FALSE, fallback = "error", precision = precision))
  }
  stat <- function(r) t(vapply(r$draws, function(z) {
    f <- function(nm) colMeans(as.matrix(z[[nm]]))
    c(f("sdgp_1"), f("lscale_1"), f("sigma"), f("zgp_1"))
  }, numeric(15)))
  a <- stat(fit("auto"))
  b <- stat(fit("double"))
  z <- (colMeans(a) - colMeans(b)) / sqrt((apply(a, 2, var) + apply(b, 2, var)) / 20)
  expect_lt(max(abs(z)), 4.5)
})
