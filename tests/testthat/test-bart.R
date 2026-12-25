# bart_cuda(): the sampler against posteriors computed by enumerating all trees

bart_gpu <- function() {
  testthat::skip_on_cran()
  testthat::skip_if_not(isTRUE(cuda_available()), "no GPU")
}

# Exact posterior means of f per cell and of sigma for a sum of two trees.
# cells: data frame with the distinct predictor rows; every cell must have data.
exact_bart <- function(cells, id, y, X, numcut, k = 2, base = .95, power = 2) {
  n <- length(y)
  nj <- as.numeric(table(id))
  K <- nrow(cells)
  sc <- diff(range(y))
  mid <- mean(range(y))
  ys <- (y - mid) / sc
  f0 <- .lm.fit(cbind(1, X), ys)
  lam <- sum(f0$residuals^2) / (n - f0$rank) * qchisq(.1, 3) / 3
  tau <- (.5 / k)^2 / 2
  ps <- function(d) if (d >= 4) 0 else base * (1 + d)^-power
  cuts <- lapply(cells, function(z) min(z) + diff(range(z)) * seq_len(numcut) / (numcut + 1))
  # lo, hi: cut points still available to each predictor. A split that leaves a
  # child without data is not a valid tree, so the prior sums to less than one.
  trees <- function(cs, d, lo, hi) {
    av <- pmax(hi - lo + 1L, 0L)
    nv <- sum(av > 0L)
    out <- list(list(p = if (nv) 1 - ps(d) else 1, z = list(cs)))
    if (!nv || ps(d) == 0) return(out)
    for (j in which(av > 0L)) for (q in lo[j]:hi[j]) {
      L <- cs[cells[[j]][cs] <= cuts[[j]][q]]
      if (!length(L) || length(L) == length(cs)) next
      for (a in trees(L, d + 1, lo, replace(hi, j, q - 1L))) {
        for (b in trees(setdiff(cs, L), d + 1, replace(lo, j, q + 1L), hi)) {
          out[[length(out) + 1L]] <- list(p = ps(d) / nv / av[j] * a$p * b$p, z = c(a$z, b$z))
        }
      }
    }
    out
  }
  tr <- trees(seq_len(K), 0, rep(1L, ncol(cells)), rep(as.integer(numcut), ncol(cells)))
  key <- vapply(tr, function(a) {
    z <- integer(K)
    for (s in a$z) z[s] <- min(s)
    paste(z, collapse = "")
  }, "")
  pr <- tapply(vapply(tr, `[[`, 0, "p"), key, sum)
  Z <- lapply(names(pr), function(s) {
    z <- strsplit(s, "")[[1L]]
    outer(z, z, "==") + 0
  })
  yb <- as.numeric(tapply(ys, id, mean))
  ssw <- sum((ys - yb[id])^2)
  sg <- exp(seq(log(.03), log(1.5), length.out = 150))
  lps <- dchisq(3 * lam / sg^2, 3, log = TRUE) - 2 * log(sg)
  r <- sqrt(nj)
  W <- M <- S <- 0
  for (i in seq_along(pr)) for (j in i:length(pr)) {
    E <- eigen(outer(r, r) * tau * (Z[[i]] + Z[[j]]), symmetric = TRUE)
    u <- drop(crossprod(E$vectors, r * yb))
    v <- outer(E$values, sg^2, "+")
    w <- exp(log((1 + (i != j)) * pr[i] * pr[j]) + lps - .5 * colSums(log(v)) - .5 * colSums(u^2 / v) -
               ssw / (2 * sg^2) - (n - K) * log(sg) - 20)
    W <- W + sum(w)
    S <- S + sum(w * sg)
    M <- M + drop(E$vectors %*% (E$values * u * drop((1 / v) %*% w))) / r
  }
  list(prior = sum(pr), f = M / W * sc + mid, sigma = S / W * sc)
}

test_that("bart_cuda() reproduces exact posteriors", {
  bart_gpu()
  set.seed(6)
  # one numeric predictor, then one numeric and one 0/1 predictor
  for (cells in list(data.frame(x = 1:4), expand.grid(x = 1:3, b = 0:1))) {
    K <- nrow(cells)
    id <- rep(seq_len(K), c(4, 7, 5, 6, 3, 5)[seq_len(K)])
    X <- cells[id, , drop = FALSE]
    y <- c(0, .5, .2, .1, 1.3, .4)[id] + rnorm(length(id), 0, .4)
    ex <- exact_bart(cells, id, y, as.matrix(X), numcut = 7L)
    expect_lte(ex$prior, 1 + 1e-12)
    fit <- bart_cuda(y ~ ., cbind(X, y = y), ntree = 2, chains = 64, iter = 31000, warmup = 1000,
                     thin = 5, seeds = 1, numcut = 7)
    f <- fit$fitted[[1L]]
    expect_lt(max(abs(f$epred_mean[match(seq_len(K), id)] - ex$f)), 0.003)
    expect_lt(abs(mean(fit$sigma) - ex$sigma), 0.001)
    expect_lt(max(f$rhat), 1.01)
  }
})

test_that("bart_cuda() results do not depend on the batch", {
  bart_gpu()
  set.seed(2)
  mk <- function(n) {
    d <- data.frame(x = runif(n), g = factor(sample(letters[1:3], n, TRUE), levels = letters[1:3]))
    d$y <- d$x + (d$g == "b") + rnorm(n, 0, .3)
    d$z <- d$y > .8
    d
  }
  dl <- lapply(sample(60:100, 12), mk)
  nd <- mk(7)
  for (bin in c(FALSE, TRUE)) {
    fm <- if (bin) z ~ x + g else y ~ x + g
    fam <- if (bin) brms::bernoulli("probit") else gaussian()
    a <- bart_cuda(fm, dl, fam, newdata = nd, ntree = 20, iter = 200, seeds = 5, theta = .6)
    b <- bart_cuda(fm, dl[[9L]], fam, newdata = nd, ntree = 20, iter = 200, seeds = 13, theta = .6,
                   return_draws = TRUE)
    expect_identical(a$fitted[[9L]], b$fitted[[1L]])
    expect_identical(a$predictions[[9L]], b$predictions[[1L]])
    expect_identical(vapply(a$fitted, nrow, 1L), vapply(dl, nrow, 1L))
    expect_equal(colMeans(b$draws[[1L]]), b$fitted[[1L]]$epred_mean, tolerance = 1e-5)
    expect_equal(apply(b$draws_new[[1L]], 2, sd), b$predictions[[1L]]$epred_sd, tolerance = 1e-2)
    expect_equal(colMeans(b$draws_new[[1L]] >= .6), b$predictions[[1L]]$pr_exceed, tolerance = 5e-3)
    if (bin) expect_true(all(b$draws[[1L]] >= 0 & b$draws[[1L]] <= 1))
  }
})

test_that("bart_cuda() finds a known function, and probabilities", {
  bart_gpu()
  set.seed(3)
  d <- data.frame(x1 = runif(1000), x2 = runif(1000), noise = runif(1000))
  f <- sin(6 * d$x1) + (d$x2 > .5)
  d$y <- 100 + 20 * (f + rnorm(1000, 0, .2))
  d$z <- rbinom(1000, 1, pnorm(f))
  g <- bart_cuda(y ~ ., d[-5L], seeds = 1)
  expect_gt(cor(g$fitted[[1L]]$epred_mean, f), .99)
  expect_lt(abs(mean(g$sigma) - 4), .5)
  p <- bart_cuda(z ~ x1 + x2 + noise, d, brms::bernoulli("probit"), ntree = 50, seeds = 1)
  expect_lt(sqrt(mean((p$fitted[[1L]]$epred_mean - pnorm(f))^2)), .08)
  expect_null(p$sigma)
})

test_that("bart_cuda() rejects what it cannot fit", {
  d <- data.frame(y = rnorm(20), x = rnorm(20), g = rep(c("a", "b"), 10))
  expect_error(bart_cuda(y ~ x, transform(d, x = replace(x, 3, NA))), "missing values")
  expect_error(bart_cuda(y ~ x, transform(d, x = replace(x, 3, Inf))), "not finite")
  expect_error(bart_cuda(y ~ x + (1 | g), d), "group-level")
  expect_error(bart_cuda(y ~ x + offset(x), d), "offsets")
  expect_error(bart_cuda(y ~ x, d, brms::bernoulli("probit")), "0 or 1")
  expect_error(bart_cuda(y ~ x, d, brms::bernoulli()), "family")
  expect_error(bart_cuda(y ~ g, d, newdata = data.frame(g = "c")), "level")
  expect_error(bart_cuda(y ~ x, transform(d, y = 1)), "constant")
  expect_error(bart_cuda(y ~ x, d, ntree = 1.5), "ntree")
  expect_error(bart_cuda(~x, d), "outcome")
})

test_that("bart_cuda() cuts every predictor at equally spaced points, as dbarts does", {
  bart_gpu()
  # nothing lies between 0.1 and 10, so most cut points fall into that gap
  d <- data.frame(x = c(0, .1, 10), y = 0)[rep(1:3, each = 20), ]
  set.seed(3)
  d$y <- (d$x > 5) + rnorm(60, 0, .1)
  p <- bart_cuda(y ~ x, d, newdata = data.frame(x = c(.1, 1, 9, 10)), ntree = 50, iter = 2000,
                 seeds = 1)$predictions[[1L]]$epred_mean
  # the step is spread over the gap instead of sitting at its middle
  expect_true(all(diff(p) > .02))
})

test_that("binary bart_cuda() matches the exact posterior of one tree on two predictors", {
  bart_gpu()
  set.seed(77)
  n <- 60L
  d <- data.frame(a = runif(n), b = rnorm(n))
  d$y <- rbinom(n, 1, pnorm(2 * d$a - 1 + 0.6 * d$b))
  nc <- 5L
  K <- nc + 1L
  k <- 1.5
  cell <- vapply(d[c("a", "b")], function(v) {
    rowSums(outer(v, min(v) + seq_len(nc) * diff(range(v)) / K, ">")) + 1
  }, numeric(n))
  # Leaves are independent given the tree, so the sum over trees is a recursion
  # over rectangles of cells. Rectangles without data are not valid leaves.
  u <- (seq_len(400) - .5) / 400 * 12 - 6
  w <- dnorm(u) * 12 / 400
  mu <- u * 3 / k
  memo <- new.env()
  tree <- function(r, dep) {
    key <- paste(c(r, dep), collapse = "_")
    if (!is.null(memo[[key]])) return(memo[[key]])
    M <- matrix(0, K, K)
    i <- cell[, 1] >= r[1] & cell[, 1] <= r[2] & cell[, 2] >= r[3] & cell[, 2] <= r[4]
    z <- 0
    if (any(i)) {
      s <- sum(d$y[i])
      l <- exp(s * pnorm(mu, log.p = TRUE) + (sum(i) - s) * pnorm(-mu, log.p = TRUE)) * w
      av <- which(c(r[2] > r[1], r[4] > r[3]))
      ps <- if (!length(av) || dep >= 4) 0 else .9 / (1 + dep)^1.2
      z <- (1 - ps) * sum(l)
      M[r[1]:r[2], r[3]:r[4]] <- (1 - ps) * sum(l * pnorm(mu))
      if (ps > 0) for (v in av) {
        lo <- r[2 * v - 1]
        hi <- r[2 * v]
        for (q in lo:(hi - 1)) {
          L <- tree(replace(r, 2 * v, q), dep + 1)
          R <- tree(replace(r, 2 * v - 1, q + 1), dep + 1)
          p <- ps / length(av) / (hi - lo)
          z <- z + p * L$z * R$z
          M <- M + p * (L$M * R$z + R$M * L$z)
        }
      }
    }
    memo[[key]] <- list(z = z, M = M)
  }
  o <- tree(c(1, K, 1, K), 0)
  fit <- bart_cuda(y ~ a + b, d, family = brms::bernoulli("probit"), ntree = 1L, k = k,
                   power = 1.2, base = .9, numcut = nc, chains = 512L, warmup = 20000L,
                   iter = 120000L, thin = 100L, seeds = 1L)
  expect_lt(max(abs(fit$fitted[[1]]$epred_mean - (o$M / o$z)[cell])), 0.002)
})

test_that("draws of bart_cuda() that stay on the GPU give the same predictions", {
  bart_gpu()
  set.seed(8)
  dl <- lapply(c(70, 200, 33, 128), function(n) {
    d <- data.frame(x = rnorm(n), z = runif(n))
    d$y <- rbinom(n, 1, pnorm((d$x > 0) * (d$z > .4) - .3))
    d
  })
  nd <- lapply(1:4, function(i) data.frame(x = rnorm(24), z = runif(24, -.2, 1.2)))
  fit <- function(...) {
    bart_cuda(y ~ x + z, dl, brms::bernoulli("probit"), newdata = nd, ntree = 40, warmup = 200,
              iter = 800, thin = 2, chains = 4, theta = .4, seeds = 3, ...)
  }
  ref <- fit(return_draws = TRUE)
  res <- fit(return_draws = "gpu")
  expect_identical(res$fitted, ref$fitted)
  expect_identical(res$predictions, ref$predictions)
  # 480 of 1,200 draws are 0.4, not a little less as in single precision
  share <- unlist(lapply(c(ref$fitted, ref$predictions), `[[`, "pr_exceed"))
  expect_true(all(share %in% ((0:1200) / 1200)))

  side <- lapply(dl, function(d) ifelse(d$x > 1, NA, d$z > .5))
  side[[2L]][] <- TRUE
  use <- c(1L, 17L, 600L, 1200L)
  avg <- cuda_batch_epred(res, groups = side)
  some <- cuda_batch_epred(res, groups = side, draws = use)
  for (b in 1:4) {
    expect_equal(unname(avg[[b]][, "TRUE"]), rowMeans(ref$draws[[b]][, which(side[[b]])]), tolerance = 1e-5)
    expect_identical(some[[b]], avg[[b]][use, , drop = FALSE])
  }
  expect_true(all(is.na(avg[[2L]][, "FALSE"])))
  new <- nd
  new[[1L]] <- nd[[1L]][5:7, ]
  new[3L] <- list(NULL)
  p <- cuda_batch_epred(res, new)
  expect_null(p[[3L]])
  expect_equal(p[[1L]]$epred_mean, res$predictions[[1L]]$epred_mean[5:7], tolerance = 1e-6)
  expect_equal(p[[4L]]$epred_mean, res$predictions[[4L]]$epred_mean, tolerance = 1e-6)
  expect_identical(p[[4L]]$pr_exceed, res$predictions[[4L]]$pr_exceed)
  expect_error(cuda_batch_epred(res, nd, draws = 1:5), "all draws")
  expect_error(cuda_batch_epred(res, nd, theta = .5), "theta")

  # neither the length of the launches nor the GPU matters
  old <- options(brmscuda.launch_ms = 2)
  on.exit(options(old), add = TRUE)
  for (dev in cuda_devices()$device_id) expect_identical(fit(devices = dev)$predictions, ref$predictions)
})

test_that("both engines of bart_cuda() have the same posterior", {
  bart_gpu()
  set.seed(9)
  d <- data.frame(x = runif(150), z = runif(150))
  d$y <- 2 * (d$x > .6) * (d$z > .4) + rnorm(150, 0, .5)
  d$b <- d$y > .8
  for (f in list(y ~ x + z, b ~ x + z, b ~ x)) {
    fit <- function(seed, fast) {
      old <- options(brmscuda.bart_fast = fast)
      on.exit(options(old))
      bart_cuda(f, d, if (all.vars(f)[1L] == "y") gaussian() else brms::bernoulli("probit"), ntree = 50,
                chains = 16, warmup = 500, iter = 4500, thin = 2, min_leaf = 3, theta = .5, seeds = seed)
    }
    a <- fit(1, TRUE)
    b <- fit(2, FALSE)
    expect_lt(max(abs(a$fitted[[1L]]$epred_mean - b$fitted[[1L]]$epred_mean)), .02)
    expect_lt(max(abs(a$fitted[[1L]]$pr_exceed - b$fitted[[1L]]$pr_exceed)), .04)
    expect_equal(a$diagnostics$mean_leaves, b$diagnostics$mean_leaves, tolerance = .01)
    expect_equal(a$diagnostics$accept, b$diagnostics$accept, tolerance = .01)
  }
})
