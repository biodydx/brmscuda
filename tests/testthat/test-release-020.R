# Regression tests for the defects found in the 0.2.0 pre-release review.

skip_no_gpu <- function() {
  skip_on_cran()
  skip_if_not(cuda_available(), "no CUDA GPU / toolchain")
}
q_ <- function(expr) suppressWarnings(suppressMessages(expr))

pr_fixed <- c(brms::prior(normal(0, 5), class = b),
              brms::prior(normal(0, 10), class = Intercept),
              brms::prior(exponential(1), class = sigma))
sim_lm <- function(seed, n = 60, a = 1, s = 1) {
  set.seed(seed)
  x <- rnorm(n)
  data.frame(x = x, y = a + 2 * x + rnorm(n, sd = s))
}

# ---- no GPU needed -----------------------------------------------------------

test_that("chain and dataset seeds wrap instead of overflowing", {
  expect_identical(brmscuda:::.brmscuda_chain_seeds(5L, 3L), c(5L, 1005L, 2005L))
  expect_silent(s <- brmscuda:::.brmscuda_chain_seeds(.Machine$integer.max, 3L))
  expect_false(anyNA(s))
  expect_silent(s <- brmscuda:::.brmscuda_dataset_seeds(.Machine$integer.max, 3L))
  expect_false(anyNA(s))
  expect_error(brmscuda:::.brmscuda_dataset_seeds(1:2, 3L), "seeds")
})

test_that("publishing a binary never overwrites unless asked to", {
  d <- tempfile("pub"); dir.create(d)
  a <- file.path(d, "a"); b <- file.path(d, "b"); final <- file.path(d, "cache", "x")
  writeLines("one", a); writeLines("two", b)
  brmscuda:::.brmscuda_publish(a, final)
  brmscuda:::.brmscuda_publish(b, final)
  expect_identical(readLines(final), "one")
  brmscuda:::.brmscuda_publish(b, final, replace = TRUE)
  expect_identical(readLines(final), "two")
  expect_identical(list.files(file.path(d, "cache")), "x")
})

test_that("split R-hat flags non-finite and stuck chains", {
  set.seed(1)
  Q <- matrix(rnorm(400), 200, 2)
  r <- brmscuda:::.max_split_rhat(Q, 2L)
  expect_lt(r, 1.05)
  Q2 <- Q; Q2[7, 1] <- NaN
  expect_true(is.nan(brmscuda:::.max_split_rhat(Q2, 2L)))
  Q3 <- Q; Q3[, 1] <- rep(1:2, each = 100)
  expect_identical(brmscuda:::.max_split_rhat(Q3, 2L), Inf)
})

test_that("brm() arguments the engine cannot honour are recognised", {
  f <- brmscuda:::.brm_args_needing_stan
  expect_identical(f(list(cores = 4, backend = "cmdstanr", sample_prior = "no")), character(0))
  expect_identical(f(list(sample_prior = "only")), "sample_prior")
  expect_identical(f(list(init = 0, knots = list())), character(0))
  expect_identical(f(list(init = list(list(b = 1)), seed = 1)[1L]), "init")
  expect_error(brm_cuda(y ~ x, sim_lm(1), gaussian(), sample_prior = "only",
                        fallback = "error"), "sample_prior")
})

test_that("older brms versions are refused and newer ones warn once", {
  chk <- brmscuda:::.brmscuda_check_brms_version
  env <- brmscuda:::.BRMSCUDA_ENV
  old <- env$brms_version_warned
  on.exit(env$brms_version_warned <- old)
  env$brms_version_warned <- NULL
  expect_error(chk("2.22.0"), "needs brms")
  expect_silent(chk("2.23.0"))
  expect_warning(chk("9.9.9"), "validated")
  expect_silent(chk("9.9.9"))
})

test_that("data-dependent default priors are compared across a batch", {
  dl <- list(sim_lm(1), sim_lm(2, a = 200, s = 50))
  skel <- q_(brms::brm(y ~ x, dl[[1]], gaussian(), empty = TRUE))
  chk <- brmscuda:::.batch_check_default_priors
  expect_error(chk(skel, dl, y ~ x, gaussian()), "Intercept.*sigma")
  expect_warning(chk(skel, dl, y ~ x, gaussian(), stop_on_diff = FALSE), "dataset 1")
  expect_silent(chk(skel, list(dl[[1]], dl[[1]]), y ~ x, gaussian()))
  skel2 <- q_(brms::brm(y ~ x, dl[[1]], gaussian(), prior = pr_fixed, empty = TRUE))
  expect_silent(chk(skel2, dl, y ~ x, gaussian()))
  # the quick rule must agree with brms itself for every link it covers
  set.seed(3)
  yy <- list(gaussian = rnorm(50, 40, 9), poisson = rpois(50, 30), Gamma = rgamma(50, 2, 0.01))
  fams <- list(gaussian = gaussian(), poisson = poisson(), Gamma = Gamma("log"))
  for (nm in names(yy)) {
    p <- as.data.frame(brms::default_prior(y ~ 1, data.frame(y = yy[[nm]]), fams[[nm]]))
    ls <- brmscuda:::.batch_response_prior(yy[[nm]], fams[[nm]]$link)
    expect_identical(p$prior[p$class == "Intercept"],
                     sprintf("student_t(3, %s, %s)", format(ls[1]), format(ls[2])))
  }
})

test_that("two correlated or by-group terms keep their flags in the structure", {
  set.seed(4)
  d <- data.frame(y = rnorm(80), x = rnorm(80), g = gl(8, 10), h = factor(rep(1:5, 16)))
  ir <- brmscuda_ir(y ~ x + (1 + x | g) + (1 | h), d, gaussian())
  vn <- brmscuda:::.brmscuda_csv_varnames(ir)
  expect_true(all(c("Cor_1.1.1", "cor_1.1") %in% vn))
  Q <- matrix(rnorm(4 * ir$D), 4)
  s <- list(draws_q = Q, lp = 1:4, accept = 1:4, stepsize = 1:4, treedepth = 1:4,
            n_leapfrog = 1:4, divergent = 1:4, energy = 1:4)
  expect_identical(ncol(brmscuda:::.brmscuda_draws_table(ir, s)), length(vn) + 7L)
})

test_that("fast packing equals standata packing and steps aside when unsure", {
  set.seed(5)
  mk <- function(n) data.frame(y = rnorm(n), x = rnorm(n), f = factor(rep(c("a", "b", "c"), length.out = n)),
                               g = factor(rep(1:6, length.out = n)))
  forms <- list(brms::bf(y ~ x + f), brms::bf(y ~ x + (1 + x | g)), brms::bf(y ~ x + (1 | g), sigma ~ f))
  for (fo in forms) {
    dl <- list(mk(40), mk(55))
    ir <- brmscuda_ir(fo, dl[[1]], gaussian())
    sk <- q_(brms::brm(fo, dl[[1]], gaussian(), empty = TRUE))
    ctx <- brmscuda:::.batch_context(fo, gaussian(), NULL, ir, sk, dl[[1]], FALSE)
    expect_type(ctx$fast, "closure")
    slow <- brmscuda:::.batch_pack_slow(ctx, dl[[2]], 2L)
    expect_lt(brmscuda:::.batch_pack_diff(ctx$fast(dl[[2]]), slow), 1e-11)
    bad <- dl[[2]]; bad$x[3] <- NA
    expect_null(ctx$fast(bad))
    bad <- dl[[2]]; bad$y <- factor(rep(c("u", "v"), length.out = 55))
    expect_null(ctx$fast(bad))
  }
  lv <- dl[[2]]; lv$f <- factor(lv$f, levels = c("b", "a", "c"))
  expect_null(ctx$fast(lv))
  expect_error(brmscuda:::.batch_pack_slow(ctx, lv, 2L), "same model structure")
})

# ---- GPU ---------------------------------------------------------------------

test_that("a GPU id that does not exist is an error, also with fallback = 'stan'", {
  skip_if_not(cuda_available())
  d <- data.frame(x = rnorm(20)); d$y <- rbinom(20, 1, 0.5)
  bad <- "not found; available"
  expect_error(brm_cuda(y ~ x, d, family = brms::bernoulli(), device = 99L), bad)
  expect_error(brm_cuda_batch(y ~ x, list(d), family = brms::bernoulli(), devices = 99L), bad)
  expect_error(brmscuda_log_prob(y ~ x, d, brms::bernoulli(), q = c(0, 0), device = 99L), bad)
  expect_error(bart_cuda(y ~ x, list(d), family = brms::bernoulli("probit"), devices = 99L), bad)
})

test_that("cuda_devices() lists devices with weights", {
  skip_no_gpu()
  d <- cuda_devices()
  expect_gte(nrow(d), 1L)
  expect_identical(d$device_id, seq_len(nrow(d)) - 1L)
  expect_equal(sum(d$suggested_weight), 1, tolerance = 1e-3)
})

test_that("momentum draws are independent: exact conjugate variances", {
  skip_no_gpu()
  # y ~ 0 + x1..x4 with known sigma: the posterior is exactly normal
  set.seed(6)
  X <- matrix(rnorm(4 * 50), 50)
  d <- data.frame(y = as.numeric(X %*% c(1, -1, 0.5, 0)) + rnorm(50), X)
  p <- c(brms::prior(normal(0, 1), class = b), brms::prior(constant(1), class = sigma))
  ir <- brmscuda_ir(y ~ 0 + X1 + X2 + X3 + X4, d, gaussian(), p)
  s <- q_(brmscuda_sample(ir, chains = 1024L, warmup = 500L, draws = 1000L, seed = 11L, quiet = TRUE))
  V <- diag(solve(crossprod(X) + diag(4)))
  # chains are independent, so the chain-wise second moments give the error
  m <- as.numeric(solve(crossprod(X) + diag(4), crossprod(X, d$y)))
  z <- sweep(s$draws_q, 2, m)^2
  ch <- rep(seq_len(1024), each = 1000)
  sm <- rowsum(z, ch) / 1000
  tstat <- (colMeans(sm) - V) / (apply(sm, 2, sd) / sqrt(1024))
  expect_lt(max(abs(tstat)), 4)
})

test_that("draws do not depend on batch position, and on the device only by rounding", {
  skip_no_gpu()
  dl <- lapply(1:9, sim_lm)
  a <- q_(brm_cuda_batch(y ~ x, dl, gaussian(), pr_fixed, chains = 2, iter = 400, warmup = 200,
                         seeds = 21:29, return_draws = TRUE, devices = 0L))
  b <- function(dev) q_(brm_cuda_batch(y ~ x, dl[6:7], gaussian(), pr_fixed, chains = 2, iter = 400,
                                       warmup = 200, seeds = 26:27, return_draws = TRUE, devices = dev))$draws_q
  sub <- a$draws_q[(5 * 400 + 1):(7 * 400), ]
  expect_identical(b(0L), sub)
  # GPUs of another generation round differently in this engine
  for (dev in cuda_devices()$device_id) expect_equal(b(dev), sub, tolerance = 1e-3)
})

test_that("factor responses are coded as in a single fit", {
  skip_no_gpu()
  set.seed(7)
  mk <- function() { x <- rnorm(200); data.frame(x = x, y = factor(ifelse(runif(200) < plogis(-1 + x), "yes", "no"))) }
  dl <- list(mk(), mk(), mk())
  p <- c(brms::prior(normal(0, 5), class = b), brms::prior(normal(0, 5), class = Intercept))
  r <- q_(brm_cuda_batch(y ~ x, dl, brms::bernoulli(), p, return_draws = TRUE))
  for (b in 1:3) {
    g <- coef(glm(y ~ x, binomial(), dl[[b]]))
    est <- colMeans(cbind(r$draws[[b]]$Intercept[, 1] - r$draws[[b]]$b[, 1] * mean(dl[[b]]$x),
                          r$draws[[b]]$b[, 1]))
    expect_lt(max(abs(est - g)), 0.15)
  }
})

test_that("missing values are dropped per dataset", {
  skip_no_gpu()
  dl <- lapply(1:3, sim_lm)
  dl[[2]]$x[1:4] <- NA
  dl[[3]]$y[1:2] <- NA
  r <- q_(brm_cuda_batch(y ~ x, dl, gaussian(), pr_fixed))
  expect_identical(r$diagnostics$N, c(60L, 56L, 58L))
  expect_true(all(r$diagnostics$init_fail == 0L))
  expect_lt(max(r$diagnostics$max_rhat), 1.05)
})

test_that("batch predictions agree with single fits for structured models", {
  skip_no_gpu()
  set.seed(8)
  mk <- function() {
    x <- runif(90, -2, 2); g <- gl(6, 15)
    data.frame(x = x, g = g, y = rnorm(90, sin(2 * x) + rnorm(6)[g], 0.3),
               k = rpois(90, exp(0.5 + 0.3 * x)) * rbinom(90, 1, 0.7))
  }
  dl <- list(mk(), mk())
  nd <- data.frame(x = c(-1, 0, 1), g = factor(c(1, 3, 6)))
  p_g <- c(brms::prior(normal(0, 10), class = Intercept), brms::prior(exponential(1), class = sigma))
  cases <- list(
    list(y ~ s(x), gaussian(), c(p_g, brms::prior(normal(0, 5), class = b), brms::prior(exponential(1), class = sds))),
    list(y ~ x + (1 | g), gaussian(), c(p_g, brms::prior(normal(0, 5), class = b), brms::prior(exponential(1), class = sd))),
    list(k ~ x, brms::hurdle_poisson(), c(brms::prior(normal(0, 5), class = b), brms::prior(normal(0, 5), class = Intercept)))
  )
  for (cs in cases) {
    r <- q_(brm_cuda_batch(cs[[1]], dl, cs[[2]], cs[[3]], newdata_list = nd, chains = 4, iter = 1500, warmup = 500))
    f <- q_(brm_cuda(cs[[1]], dl[[2]], cs[[2]], cs[[3]], chains = 4, iter = 1500, warmup = 500, seed = 99))
    e <- brms::posterior_epred(f, newdata = nd)
    expect_lt(max(abs(r$predictions[[2]]$epred_mean - colMeans(e)) / apply(e, 2, sd)), 0.25)
  }
})

test_that("ordinal batch predictions are returned per category", {
  skip_no_gpu()
  set.seed(9)
  mk <- function() { x <- rnorm(120); data.frame(x = x, y = as.integer(cut(x + rlogis(120), c(-Inf, -1, 1, Inf)))) }
  p <- c(brms::prior(normal(0, 5), class = b), brms::prior(normal(0, 5), class = Intercept))
  r <- q_(brm_cuda_batch(y ~ x, list(mk(), mk()), brms::cumulative(), p, newdata_list = data.frame(x = c(0, 1))))
  pd <- r$predictions[[2]]
  expect_identical(names(pd)[1:2], c("row", "category"))
  expect_equal(as.numeric(tapply(pd$epred_mean, pd$row, sum)), c(1, 1), tolerance = 1e-8)
})

test_that("models with two group terms, one of them correlated, become brmsfits", {
  skip_no_gpu()
  set.seed(10)
  d <- data.frame(x = rnorm(120), g = gl(8, 15), h = factor(rep(1:5, 24)))
  d$y <- rnorm(120, d$x + rnorm(8)[d$g] + rnorm(5, sd = 0.5)[d$h])
  f <- q_(brm_cuda(y ~ x + (1 + x | g) + (1 | h), d, gaussian(), chains = 2, iter = 600, warmup = 300))
  expect_s3_class(f, "brmsfit")
  expect_true("cor_g__Intercept__x" %in% brms::variables(f))
})

test_that("tree depth counts completed doublings", {
  skip_no_gpu()
  ir <- brmscuda_ir(y ~ x, sim_lm(1), gaussian(), pr_fixed)
  s <- q_(brmscuda_sample(ir, chains = 2, warmup = 200, draws = 200, max_treedepth = 1, quiet = TRUE))
  expect_true(any(s$treedepth == 1L))
  expect_true(all(s$treedepth <= 1L))
  s <- q_(brmscuda_sample(ir, chains = 2, warmup = 200, draws = 200, quiet = TRUE))
  full <- s$treedepth > 0
  expect_true(all(s$n_leapfrog[full] >= 2^s$treedepth[full] - 1))
})

test_that("raw fits keep newdata predictions and work with cuda_epred()", {
  skip_no_gpu()
  nd <- data.frame(x = c(-1, 1))
  r <- q_(brm_cuda(y ~ x, sim_lm(1), gaussian(), pr_fixed, newdata = nd, return = "raw", chains = 2))
  expect_s3_class(r, "brmscuda_raw")
  expect_equal(colMeans(cuda_epred(r, nd)), r$newdata_pred$epred_mean)
  f <- as_brmsfit(y ~ x, sim_lm(1), r$ir, r$sample, gaussian(), pr_fixed)
  expect_equal(cuda_epred(f, nd), cuda_epred(r, nd))
})

test_that("concurrent sessions sharing a cache do not mix up results", {
  skip_no_gpu()
  dl <- lapply(1:4, function(b) sim_lm(b, a = 100 * b))
  p <- c(brms::prior(normal(0, 1000), class = Intercept), brms::prior(normal(0, 5), class = b),
         brms::prior(exponential(1), class = sigma))
  q_(brmscuda_sample(brmscuda_ir(y ~ x, dl[[1]], gaussian(), p), chains = 2, warmup = 100, draws = 100, quiet = TRUE))
  cl <- .batch_cluster(4L)
  on.exit(parallel::stopCluster(cl))
  parallel::clusterCall(cl, eval, call(".libPaths", .libPaths()), envir = globalenv())
  res <- parallel::clusterApply(cl, dl, function(d, p) {
    ir <- brmscuda::brmscuda_ir(y ~ x, d, stats::gaussian(), p)
    vapply(1:10, function(i) {
      s <- brmscuda::brmscuda_sample(ir, chains = 2, warmup = 200, draws = 200, seed = i, quiet = TRUE)
      mean(s$draws_q[, 2])
    }, numeric(1))
  }, p = p)
  for (b in 1:4) expect_lt(max(abs(res[[b]] - mean(dl[[b]]$y))), 3)
})

test_that("a loaded library can be rebuilt", {
  skip_no_gpu()
  skip_if_not(nzchar(Sys.getenv("BRMSCUDA_SLOW_TESTS")), "set BRMSCUDA_SLOW_TESTS to run")
  brmscuda_compile(quiet = TRUE)
  expect_error(brmscuda_compile(force = TRUE, quiet = TRUE), NA)
  expect_true(cuda_available())
})

test_that("no device header calls a host-only std:: maths function", {
  # With MSVC std::isfinite() and friends exist only on the host. nvcc merely
  # warns and the GPU then returns wrong densities without any error.
  dir <- system.file("cuda", "engine", package = "brmscuda")
  f <- list.files(dir, "[.]cuh$", full.names = TRUE)
  expect_gt(length(f), 5L)
  for (h in f) {
    x <- sub("//.*", "", readLines(h, warn = FALSE))
    expect_identical(grep("std::(isfinite|isnan|isinf|signbit)", x, value = TRUE), character())
  }
})

test_that("censored and truncated densities are the same on GPU and CPU", {
  skip_no_gpu()
  set.seed(1)
  n <- 60
  d <- data.frame(x = rnorm(n))
  d$y <- pmin(pmax(.5 + .6 * d$x + rnorm(n), -2.5), 3.5)
  d$cen <- sample(c("none", "right", "left"), n, TRUE)
  d$k <- pmin(rpois(n, 3) + 1L, 9L)
  ms <- list(
    list(y | cens(cen) ~ x, gaussian()),
    list(y | trunc(lb = -3, ub = 4) ~ x, gaussian()),
    list(y | cens(cen) + trunc(lb = -3, ub = 4) ~ x, gaussian()),
    list(k | trunc(lb = 0, ub = 10) ~ x, poisson()))
  for (m in ms) {
    ir <- suppressMessages(suppressWarnings(brmscuda_ir(m[[1L]], d, family = m[[2L]])))
    q <- matrix(runif(8 * ir$D, -1, 1), 8)
    a <- brmscuda_eval_logp_grad(ir, q, quiet = TRUE)
    b <- brmscuda_eval_logp_grad(ir, q, device = 0L, quiet = TRUE)
    expect_equal(b$lp, a$lp, tolerance = 1e-9, info = deparse(m[[1L]]))
    expect_equal(b$grad, a$grad, tolerance = 1e-8, info = deparse(m[[1L]]))
  }
})

pack_ctx <- function(fo, dl, fam, pr = NULL) {
  ir <- q_(brmscuda_ir(fo, dl[[1]], fam, prior = pr))
  sk <- q_(brms::brm(fo, dl[[1]], fam, prior = pr, empty = TRUE))
  q_(brmscuda:::.batch_context(fo, fam, pr, ir, sk, dl[[1]], FALSE))
}

test_that("fast packing covers ordinal, categorical, censored, non-linear and mixture models", {
  set.seed(6)
  mk <- function(n) {
    d <- data.frame(x = rnorm(n), f = factor(rep(c("a", "b", "c"), length.out = n)),
                    g = factor(rep(1:6, length.out = n)), y = rnorm(n))
    d$o <- factor(rep(c("lo", "mid", "hi"), length.out = n)[sample(n)], levels = c("lo", "mid", "hi"), ordered = TRUE)
    d$k <- factor(as.character(d$o))
    d$cen <- rep(c("none", "left", "right"), length.out = n)
    d$pos <- rgamma(n, 2)
    d
  }
  dl <- list(mk(60), mk(75))
  nl <- c(brms::prior(normal(0, 1), nlpar = "a"), brms::prior(normal(0, 1), nlpar = "k"))
  cases <- list(
    list(brms::bf(o ~ x + f), brms::cumulative(), NULL),
    list(brms::bf(o ~ x + (1 | g)), brms::acat(), NULL),
    list(brms::bf(k ~ x + f), brms::categorical(), NULL),
    list(brms::bf(y | cens(cen) ~ x), gaussian(), NULL),
    list(brms::bf(pos | cens(cen) + trunc(lb = 0, ub = 50) ~ x + (1 | g)), brms::lognormal(), NULL),
    list(brms::bf(y | trunc(ub = 9) ~ x), gaussian(), NULL),
    list(brms::bf(y ~ a * exp(-exp(k) * x), a ~ f, k ~ 1, nl = TRUE), gaussian(), nl),
    list(brms::bf(y ~ x), brms::mixture(gaussian, gaussian), NULL),
    list(brms::bf(y ~ 1, mu2 ~ x), brms::mixture(gaussian, gaussian), NULL))
  for (cs in cases) {
    lab <- paste(deparse(cs[[1]]$formula), collapse = "")
    ctx <- pack_ctx(cs[[1]], dl, cs[[2]], cs[[3]])
    expect_type(ctx$fast, "closure")
    full <- ctx
    full$quick <- NULL
    slow <- q_(brmscuda:::.batch_pack_slow(full, dl[[2]], 2L))
    expect_lt(brmscuda:::.batch_pack_diff(ctx$fast(dl[[2]]), slow), 1e-11, label = lab)
    bad <- dl[[2]]; bad$x[3] <- NA
    if ("x" %in% ctx$vars) expect_null(ctx$fast(bad))
  }
  # values that need the full path: a missing category, unknown censoring codes,
  # responses outside the bounds
  ctx <- pack_ctx(cases[[1]][[1]], dl, cases[[1]][[2]])
  bad <- dl[[2]]; bad$o[bad$o == "hi"] <- "lo"
  expect_null(ctx$fast(bad))
  ctx <- pack_ctx(cases[[4]][[1]], dl, gaussian())
  bad <- dl[[2]]; bad$cen[1] <- "interval"
  expect_null(ctx$fast(bad))
  ctx <- pack_ctx(cases[[6]][[1]], dl, gaussian())
  bad <- dl[[2]]; bad$y[1] <- 10
  expect_null(ctx$fast(bad))
})

test_that("the standata() shortcut returns exactly what standata() returns", {
  set.seed(7)
  mk <- function(n) data.frame(y = rnorm(n), x = rnorm(n), w = runif(n), m = factor(rep(1:4, length.out = n), ordered = TRUE),
                               f = factor(rep(c("a", "b"), length.out = n)), g = factor(rep(1:6, length.out = n)))
  dl <- list(mk(60), mk(75))
  for (fo in list(brms::bf(y | weights(w) ~ x + offset(w)), brms::bf(y ~ mo(m) + x), brms::bf(y ~ s(x, by = f, k = 4)),
                  brms::bf(y ~ x + (1 + x | gr(g))), brms::bf(y ~ gp(x, k = 5, c = 1.3), sigma ~ f))) {
    ctx <- pack_ctx(fo, dl, gaussian())
    expect_type(ctx$quick, "closure")
    full <- q_(brms::standata(fo, dl[[2]], family = gaussian()))
    expect_identical(unclass(q_(ctx$quick(dl[[2]]))), unclass(full))
  }
})

test_that("categorical models take group-level terms and offsets, also in batches", {
  sim <- function(seed) {
    set.seed(seed)
    data.frame(y = factor(rep_len(c("a", "b", "c"), 60)), x = rnorm(60), o = rnorm(60),
               g = factor(rep(1:5, 12)))
  }
  fam <- brms::categorical()
  f <- y ~ x + offset(o) + (1 + x | g)
  ir <- lapply(1:2, function(i) suppressWarnings(brmscuda_ir(f, sim(i), family = fam)))
  sd2 <- brms::standata(f, sim(2), family = fam)
  # dataset 2 packed on the layout of dataset 1 equals dataset 2 on its own
  expect_equal(brmscuda:::.batch_pack_sd(ir[[1L]], sd2, 2L)[c("Y", "obs_d", "re_J", "re_Z")],
               brmscuda:::.batch_pack_ir(ir[[2L]])[c("Y", "obs_d", "re_J", "re_Z")],
               ignore_attr = TRUE)
  r <- suppressWarnings(brmscuda_check(y ~ x + (1 | gr(g, by = h)), cbind(sim(1), h = rep(1:5, 12) > 2),
                                       family = fam))
  expect_false(r$supported)
  expect_match(paste(r$reasons, collapse = " "), "not supported in categorical models")
})

test_that("offsets of a categorical model without offsets are not invented", {
  # `$` on a list matches names partially
  d <- data.frame(y = factor(rep_len(c("a", "b", "c"), 30)), x = rnorm(30))
  ir <- suppressWarnings(brmscuda_ir(y ~ x, d, family = brms::categorical()))
  expect_true(all(vapply(ir$categorical$dpars, `[[`, 1L, "offset_col") == -1L))
  expect_identical(ncol(ir$data$obs_d), 2L)
})
