# Chains start, and first move, on the scale of the data. Models of raw data then fit as
# well as models of standardized data, which keep Stan's start.

skip_no_gpu <- function() {
  skip_on_cran()
  skip_if_not(cuda_available(), "no GPU / toolchain")
}
quiet <- function(expr) suppressWarnings(suppressMessages(expr))
start <- function(formula, data, family = gaussian(), prior = NULL) {
  ir <- quiet(brmscuda_ir(formula, data, family = family, prior = prior))
  s <- brmscuda:::.brmscuda_start(ir, brmscuda:::.batch_pack_ir(ir))
  at <- function(name) {
    p <- Filter(function(p) p$name == name, ir$params)[[1L]]
    p$q_offset + seq_len(p$size)
  }
  list(all = s, D = ir$D, centre = function(name) s[at(name)], scale = function(name) s[ir$D + at(name)])
}
set.seed(5)
n <- 160L
d <- data.frame(age = round(runif(n, 18, 80)), year = sample(1990:2020, n, TRUE), g = factor(rep(1:16, 10)))
d$z <- (d$age - 49) / 18
d$salary <- 5e4 + 5e3 * d$z + 4e3 * rnorm(16)[d$g] + rnorm(n, 0, 1.5e4)
d$cost <- rgamma(n, 2, 2 / exp(8 + 0.4 * d$z))
d$count <- rpois(n, (3 + 0.4 * d$z)^2)
d$y <- 0.5 * d$z + rnorm(n)
d$o <- cut(d$y, c(-Inf, -0.5, 0.5, Inf), labels = FALSE)
d$k <- rpois(n, exp(0.5 + 0.3 * d$z))
d$b <- as.integer(d$y > 0)

test_that("standardized data keep Stan's start", {
  same <- function(...) {
    s <- start(...)
    expect_identical(s$all, rep(c(0, 1), each = s$D))
  }
  same(y ~ z + (1 + z | g), d)
  same(brms::bf(y ~ z, sigma ~ z), d, brms::student())
  same(b ~ z + (1 | g), d, brms::bernoulli())
  same(k ~ z, d, brms::negbinomial())
  same(o ~ z, d, brms::cumulative())
  same(y ~ gp(z, k = 5, c = 1.5), d)
})

test_that("raw data move and stretch the start", {
  s <- start(salary ~ age + year + (1 + age | g), d)
  sy <- sd(d$salary)
  near <- function(x, size) all(abs(log(x / size)) <= log(4.01))  # rounded to a power of 4
  expect_true(near(s$scale("b"), sy / c(sd(d$age), sd(d$year))))
  expect_lt(abs(s$centre("Intercept") - mean(d$salary)), 4 * sy)
  expect_true(near(s$scale("Intercept"), sy))
  expect_true(near(exp(s$centre("sigma")), sy))
  expect_true(near(exp(s$centre("sd_1")), sy / c(1, sqrt(mean(d$age^2)))))
  s <- start(cost ~ age, d, Gamma("log"))
  expect_true(near(s$scale("b"), 1 / sd(d$age)))
  expect_lt(abs(s$centre("Intercept") - log(mean(d$cost))), 2)
  s <- start(brms::bf(salary ~ age, sigma ~ age), d)
  expect_true(near(s$scale("b_sigma"), 1 / sd(d$age)))
  expect_lt(abs(s$centre("Intercept_sigma") - log(sy)), 2)
})

test_that("priors limit the start", {
  s <- start(salary ~ age, d, prior = c(brms::set_prior("normal(100, 1)", class = "b"), brms::set_prior("exponential(1)", class = "sigma")))
  expect_identical(s$scale("b"), 1)
  expect_identical(s$centre("b"), 100)
  expect_identical(s$centre("sigma"), 0)
})

test_that("chains start inside the range of links that limit the predictor", {
  for (f in list(poisson("identity"), poisson("sqrt"), Gamma("inverse"))) {
    s <- start(count ~ age, transform(d, count = pmax(count, 1L)), f)
    low <- s$centre("Intercept") - 2 * s$scale("Intercept") - 2 * s$scale("b") * max(abs(d$age - mean(d$age)))
    expect_gte(low, -1e-9)
    expect_identical(s$centre("b"), 0)
  }
})

test_that("models of raw data fit on the GPU without lost chains", {
  skip_no_gpu()
  check <- function(formula, family, ref) {
    f <- quiet(brm_cuda(formula, d, family, chains = 32, iter = 800, warmup = 500, seed = 2, fallback = "error"))
    lp <- brms::log_posterior(f)
    m <- tapply(lp$Value, lp$Chain, mean)
    expect_lt(diff(range(m)), 6 * sd(lp$Value))
    expect_lt(max(brms::rhat(f), na.rm = TRUE), 1.05)
    x <- posterior::summarise_draws(posterior::as_draws_array(f), "mean", "sd", "mcse_mean")
    x <- x[match(paste0("b_", names(ref)), x$variable), ]
    expect_lt(max(abs(x$mean - ref) / x$sd), 0.35)
  }
  check(salary ~ age + year, gaussian(), coef(lm(salary ~ age + year, d))[c("age", "year")])
  check(cost ~ age + year, Gamma("log"), coef(glm(cost ~ age + year, Gamma("log"), d))[c("age", "year")])
  check(count ~ age, poisson("sqrt"), coef(glm(count ~ age, poisson("sqrt"), d))["age"])
})
