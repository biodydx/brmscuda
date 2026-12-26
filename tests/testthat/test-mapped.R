# The mapped engine: batches of common Bernoulli-logit models (R/mapped.R).

map_data <- function(N, seed = 1L) {
  set.seed(seed)
  lapply(N, function(n) {
    d <- data.frame(x = rnorm(n), z = runif(n, -2, 2),
                    g = factor(rep_len(c("a", "b", "c"), n)))
    d$y <- rbinom(n, 1, plogis(-0.5 + d$x + sin(2 * d$z)))
    d
  })
}

map_models <- function() {
  p <- brms::prior_string
  mu <- p("normal(0, 1.5)", class = "Intercept")
  b <- p("normal(0, 2)", class = "b")
  sds <- p("exponential(1.5)", class = "sds")
  list(
    fixed = list(y ~ g + x * z, c(mu, b)),
    plate = list(y ~ x + s(x, z, bs = "tp", k = 12), c(mu, b, sds)),
    two = list(y ~ s(x, k = 6) + s(z, bs = "ps", k = 7), c(mu, sds)),
    tensor = list(y ~ t2(x, z, bs = "ps", k = c(5, 11)), c(mu, sds)),
    gp = list(y ~ gp(x, z, k = 8, c = 1.5), c(mu, p("student_t(3, 0, 2.5)", class = "sdgp"),
                                              p("lognormal(-0.7, 0.5)", class = "lscale", coef = "gpxz"))),
    matern = list(y ~ gp(x, z, k = 8, c = 1.5, cov = "matern32"),
                  c(mu, p("student_t(3, 0, 2.5)", class = "sdgp"),
                    p("lognormal(-0.7, 0.5)", class = "lscale", coef = "gpxz"))),
    scales = list(y ~ gp(x, z, k = 8, c = 1.5, cov = "matern52", iso = FALSE),
                  c(mu, p("student_t(3, 0, 2.5)", class = "sdgp"),
                    p("lognormal(-0.7, 0.5)", class = "lscale", coef = c("gpxzx", "gpxzz")))),
    blocks = list(y ~ gp(x, z, k = 20, c = 1.5, cov = "matern52"),   # four blocks of products
                  c(mu, p("student_t(3, 0, 2.5)", class = "sdgp"),
                    p("lognormal(-0.7, 0.5)", class = "lscale", coef = "gpxz"))))
}

map_context <- function(m, data) brmscuda:::.map_context(m[[1L]], brms::bernoulli(), m[[2L]], data)

map_fit <- function(m, data, ..., chains = 3L, warmup = 300L, draws = 400L, thin = 1L, seeds = 5L) {
  suppressMessages(brm_cuda_batch(
    m[[1L]], data, family = brms::bernoulli(), prior = m[[2L]], theta = 0.4, chains = chains,
    warmup = warmup, iter = warmup + draws * thin, thin = thin, seeds = seeds,
    check_default_priors = FALSE, fallback = "error", ...))
}

test_that("the mapped engine takes the models it can fit", {
  d <- map_data(60)[[1L]]
  kind <- function(f, family = brms::bernoulli(), prior = NULL) {
    chk <- brmscuda_check(formula = f, data = d, family = family, prior = prior)
    if (isTRUE(chk$supported)) brmscuda:::.map_plan(chk$ir)$kind
  }
  expect_identical(lapply(map_models(), function(m) kind(m[[1L]], prior = m[[2L]])),
                   list(fixed = "dense", plate = "dense", two = "dense", tensor = "tensor", gp = "gp",
                        matern = "hsgp", scales = "hsgp", blocks = "hsgp"))
  expect_null(kind(y ~ x, stats::gaussian()))
  expect_null(kind(y ~ x, brms::bernoulli("probit")))
  expect_null(kind(y ~ x + (1 | g)))
  expect_null(kind(y ~ 0 + x))
  expect_null(kind(y ~ s(x) + gp(z, k = 5, c = 1.5)))
  expect_identical(kind(y ~ gp(x, z, k = 5, c = 1.5, iso = FALSE)), "hsgp")
  expect_identical(kind(y ~ gp(x, z, k = 5, c = 1.5, cov = "exponential")), "hsgp")
  expect_identical(kind(y ~ gp(x, z, k = 33, c = 1.5, cov = "matern52")), "hsgp")
  expect_null(kind(y ~ gp(x, z, k = 60, c = 1.25, cov = "matern52")))   # too many products
})

test_that("every GP basis fits into its tiles and into shared memory", {
  max_bytes <- if (brmscuda:::.brmscuda_backend() == "hip") 65536 else 48000
  n <- 0L
  for (k in c(3:40, 50L, 64L)) for (c in c(1, 1.1, 1.25, 1.5, 2, 3, 5)) {
    f <- seq_len(k) * pi / (2 * c)
    b <- brmscuda:::.map_gp_basis(list(f, f))
    if (is.null(b)) next   # left to the general engine
    n <- n + 1L
    plan <- c(b, list(kind = "gp", K = k))
    bytes <- brmscuda:::.map_block_bytes(plan, brmscuda:::.map_layout(plan, 4L, 300L)$chains)
    if (max(b$count) > b$R || length(b$count) > b$R || b$R > k || bytes > max_bytes) {
      fail(sprintf("k = %d, c = %g: R = %d, largest count %d, %d bytes", k, c, b$R, max(b$count), bytes))
    }
  }
  expect_gt(n, 200L)
  for (nu2 in c(0L, 1L, 3L, 5L)) for (k in c(3L, 8L, 20L, 40L)) for (c in c(1.25, 2, 5)) {
    f <- seq_len(k) * pi / (2 * c)
    b <- brmscuda:::.map_gp_products(list(f, f), nu2)
    if (!is.null(b)) expect_true(b$products <= b$R^2 && b$R <= k && b$R %% b$J == 0L)
    b <- brmscuda:::.map_gp_split(list(f, f), nu2)
    if (!is.null(b)) {
      expect_true(b$products <= b$R^2 && b$products %% 8L == 0L && b$R <= k && b$R %% 2L == 0L && b$RV >= b$R && b$RV %% b$J == 0L)
    }
  }
})

test_that("the mapped engine computes the design brms uses", {
  d <- map_data(c(80, 55))
  for (m in map_models()) {
    cx <- map_context(m, d[[1L]])
    expect_true(is.environment(cx))
    expect_identical(is.null(cx$terms), "g" %in% all.vars(m[[1L]]))   # factors are left to brms
    if (is.null(cx$terms)) next
    # the second dataset: the context was made with the first
    mine <- brmscuda:::.map_as_packed(brmscuda:::.map_pack_terms(cx$terms, d[[2L]]), cx$plan)
    ref <- brmscuda:::.batch_pack_all(cx$ctx, d, first = FALSE)[[2L]]
    expect_lt(brmscuda:::.batch_pack_diff(mine, ref[names(mine)]), 1e-9)
  }
})

test_that("density and gradient of the mapped engine are those of the model", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  d <- map_data(c(90, 61), seed = 2L)
  for (m in map_models()[c("plate", "tensor", "gp", "matern", "scales", "blocks")]) {
    cx <- map_context(m, d[[1L]])
    lib <- brmscuda:::.map_library(cx$plan, 3L, 90L, test = TRUE)
    P <- switch(cx$plan$kind, gp = sum(cx$plan$count) + 3L, hsgp = cx$plan$products + 2L + cx$plan$LS, cx$plan$D)   # sampled coordinates
    density <- function(p, q) {
      k <- ncol(q)
      r <- list(lp = double(k), lj = double(k), grad = matrix(0, P, k),
                natural = matrix(0, cx$ctx$ir1$D, k), rest = double(k))
      part <- function(v) if (is.null(v)) list() else list(v)
      brmscuda:::.map_call(lib$density, 0L, 0L, list(p$Y), part(p$Xc), part(p$Z), part(p$aux), q,
                           r$lp, r$lj, r$grad, r$natural, r$rest)
      r
    }
    for (i in 1:2) {
      p <- brmscuda:::.map_pack(cx, d[[i]], i)
      q <- matrix(rnorm(P * 6L), P) * rep(seq(0.2, 1.2, length.out = 6L), each = P)
      r <- density(p, q)
      ir <- brmscuda_check(formula = m[[1L]], data = d[[i]], family = brms::bernoulli(), prior = m[[2L]])$ir
      # log posterior at the natural parameters + log Jacobian of the change of variables
      expect_lt(max(abs(r$lp - r$lj + r$rest - brmscuda_eval_logp_grad(ir, t(r$natural), quiet = TRUE)$lp)), 0.01)
      h <- 2^-6
      at <- matrix(q[, 3L], P, 2L * P) + h * cbind(diag(P), -diag(P))
      l <- density(p, at)$lp
      expect_equal((l[seq_len(P)] - l[P + seq_len(P)]) / (2 * h), r$grad[, 3L], tolerance = 0.01)
    }
  }
})

test_that("the mapped engine has the posterior of the general engine", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  d <- map_data(c(70, 45), seed = 3L)
  nd <- expand.grid(x = seq(-2, 2, length.out = 9), z = seq(-2, 2, length.out = 9))
  nd$g <- factor("b", levels = c("a", "b", "c"))
  for (m in map_models()) {
    a <- map_fit(m, d, newdata_list = nd, return_weights = "gpu", chains = 4L, warmup = 400L, draws = 1500L)
    expect_false(is.null(a$predictor$handle))   # it was used
    b <- map_fit(m, d, newdata_list = nd, engine = "general", chains = 4L, warmup = 400L, draws = 1500L, seeds = 6L)
    expect_lt(max(a$diagnostics$max_rhat), 1.02)
    expect_identical(sum(a$diagnostics$n_divergent), 0L)
    for (i in 1:2) {
      expect_lt(max(abs(a$predictions[[i]]$epred_mean - b$predictions[[i]]$epred_mean)), 0.025)
      expect_lt(max(abs(a$predictions[[i]]$pr_exceed - b$predictions[[i]]$pr_exceed)), 0.07)
    }
  }
})

test_that("predictions of the mapped engine are those of brms for the same draws", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  d <- map_data(c(70, 45, 58), seed = 4L)
  axis <- function(v, n) seq(min(v) - 0.2, max(v) + 0.2, length.out = n)
  grid <- lapply(d, function(x) expand.grid(x = axis(x$x, 9), z = axis(x$z, 14)))
  set.seed(5)
  points <- lapply(d, function(x) data.frame(x = rnorm(33), z = runif(33, -2.2, 2.2)))
  add <- function(l) lapply(l, function(x) { x$g <- factor(rep_len(c("c", "a"), nrow(x)), levels = c("a", "b", "c")); x })
  grid <- add(grid)
  points <- add(points)
  same <- function(p, e) {
    expect_equal(p$epred_mean, colMeans(e), tolerance = 1e-5)
    expect_lt(max(abs(p$pr_exceed - colMeans(e >= 0.4))), 1.5 / nrow(e))   # rounding may move a draw
  }
  use <- c(2L, 77L, 400L, 401L, 1200L)
  for (m in map_models()) {
    fit <- map_fit(m, d, newdata_list = grid, return_weights = "gpu", return_draws = TRUE)
    ctx <- fit$predictor$cx$ctx
    ctx$template <- brmscuda:::.brmscuda_stanfit_template(ctx$ir1, list(
      chains = 3L, draws = 400L, warmup = 1L, thin = 1L, adapt_delta = 0.8, max_treedepth = 10L))
    ctx$chains <- 3L
    epred <- function(b, nd) {
      q <- fit$draws_q[(b - 1L) * 1200L + 1:1200, ]
      s <- data.frame(lp = rep(0, 1200), stepsize = 1, energy = 0, accept = 1, divergent = 0, treedepth = 1, n_leapfrog = 1)
      brms::posterior_epred(brmscuda:::.batch_brmsfit(ctx, list(data = d[[b]], sample = c(list(draws_q = q), as.list(s))), 2L),
                            newdata = nd)
    }
    nd <- points
    nd[2L] <- list(NULL)
    p <- cuda_batch_epred(fit, nd, theta = 0.4)
    expect_null(p[[2L]])
    some <- cuda_batch_epred(fit, points, theta = 0.4, draws = use)
    turned <- cuda_batch_epred(fit, lapply(grid, function(x) x[order(x$x, x$z), ]), theta = 0.4)
    side <- lapply(points, function(x) ifelse(x$x > 1, NA, x$z > 0))
    avg <- cuda_batch_epred(fit, points, groups = side, draws = use)
    rows <- cuda_batch_epred(fit, theta = 0.4)
    for (b in c(1L, 3L)) {
      same(fit$predictions[[b]], epred(b, grid[[b]]))
      expect_equal(turned[[b]]$epred_mean, fit$predictions[[b]]$epred_mean[order(grid[[b]]$x, grid[[b]]$z)], tolerance = 1e-6)
      e <- epred(b, points[[b]])
      same(p[[b]], e)
      same(some[[b]], e[use, ])
      expect_equal(unname(avg[[b]][, "TRUE"]), rowMeans(e[use, which(side[[b]])]), tolerance = 1e-5)
      same(rows[[b]], epred(b, d[[b]]))
    }
  }
})

test_that("a dataset has the same draws in any batch and with any number of chains", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  d <- map_data(c(64, 90, 33, 51), seed = 6L)
  m <- map_models()$plate
  fit <- function(i, ...) map_fit(m, d[i], newdata_list = d[i], return_draws = TRUE, seeds = c(9L, 8L, 7L, 6L)[i], ...)
  all4 <- fit(1:4)
  expect_identical(fit(3L)$draws_q, all4$draws_q[2400L + 1:1200, ])
  expect_identical(fit(4:3)$predictions[[2L]], all4$predictions[[3L]])
  for (dev in cuda_devices()$device_id) expect_identical(fit(1:4, devices = dev)$draws_q, all4$draws_q)
  many <- fit(1:2, chains = 7L)
  expect_identical(many$draws_q[1:1200, ], all4$draws_q[1:1200, ])
  expect_true(all(many$predictions[[2L]]$pr_exceed %in% ((0:2800) / 2800)))
  thin <- fit(1L, draws = 100L, thin = 4L)
  expect_identical(thin$draws_q[1:100, ], all4$draws_q[seq(1L, 400L, by = 4L), ])
})

test_that("a share of draws equal to a threshold is not rounded below it", {
  # 0.35 is smaller in single precision: 700 of 2,000 draws must give 0.35
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  d <- map_data(rep(50, 4), seed = 7L)
  nd <- data.frame(x = seq(-3, 3, length.out = 500), z = 0)
  fit <- map_fit(list(y ~ x + z, map_models()$fixed[[2L]]), d, newdata_list = nd, chains = 1L, draws = 100L)
  s <- unlist(lapply(fit$predictions, `[[`, "pr_exceed"))
  expect_true(all(s %in% ((0:100) / 100)))
})

test_that("the mapped engine takes data as brms does", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  m <- list(y ~ x + g, map_models()$fixed[[2L]])
  d <- map_data(c(40, 48), seed = 8L)
  ref <- map_fit(m, d, newdata_list = d)
  as_other <- lapply(d, function(x) { x$g <- as.character(x$g); x$y <- x$y == 1; x })
  expect_equal(map_fit(m, as_other, newdata_list = as_other)$predictions, ref$predictions)
  as_other <- lapply(d, function(x) { x$y <- factor(x$y, labels = c("no", "yes")); x })
  expect_equal(map_fit(m, as_other, newdata_list = as_other)$predictions, ref$predictions)
  # rows with missing values are left out of the fit; new rows with them have no prediction
  holes <- lapply(d, function(x) rbind(x[1:9, ], transform(x[3:4, ], x = NA_real_), x[-(1:9), ]))
  expect_warning(expect_warning(h <- map_fit(m, holes, newdata_list = holes), "NAs were excluded"), "NAs were excluded")
  for (i in 1:2) {
    expect_true(all(is.na(h$predictions[[i]]$epred_mean[10:11])))
    expect_equal(h$predictions[[i]]$epred_mean[-(10:11)], ref$predictions[[i]]$epred_mean, tolerance = 1e-6)
  }
})

test_that("the comparison with brms is made once per model", {
  skip_if_not(cuda_available(), "CUDA GPU or nvcc toolchain not available")
  # a new model for this session: other packages' versions and priors are part of the key
  m <- list(y ~ x, c(brms::prior_string("normal(0, 1.51)", class = "Intercept"), brms::prior_string("normal(0, 2)", class = "b")))
  d <- map_data(c(40, 48), seed = 9L)
  marks <- function() list.files(brmscuda_cache_dir(), pattern = "[.]checked$", full.names = TRUE)
  before <- marks()
  map_fit(m, d, newdata_list = d)
  new <- setdiff(marks(), before)
  if (length(new)) {
    expect_length(new, 1L)
    unlink(new)
  }
  cx <- map_context(m, d[[1L]])
  expect_true(cx$verified)
  cx$verified <- NULL
  called <- 0L
  make <- brmscuda:::.batch_brmsfit
  testthat::with_mocked_bindings(
    { map_fit(m, d, newdata_list = d); cx$verified <- NULL; map_fit(m, d, newdata_list = d) },
    .batch_brmsfit = function(...) { called <<- called + 1L; make(...) },
    .package = "brmscuda")
  expect_lte(called, 1L)
})
