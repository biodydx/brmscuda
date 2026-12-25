# ==============================================================================
# run_estimates.R - are the estimates right? Three checks of what a user sees.
#
#   exact  posteriors with a known answer (conjugate, or integrated numerically):
#          means, sds and tail probabilities of a long GPU run. No Stan involved.
#   real   models of real datasets, most of them from the help pages of brms:
#          coefficients, predictions and elpd_loo of brm_cuda() against brm().
#   truth  1,000 simulated datasets per model with parameters drawn from the prior:
#          intervals must cover the truth at their nominal rate, and the errors of the
#          posterior means must average zero and be as large as the posterior sds say.
#
#   Rscript run_estimates.R exact|truth|real [--shard k/K] [--device d] [--B 1000] [--seed 100] [--out file.rds]
#   Rscript run_estimates.R stan [--shard k/K] --out ref.rds   # reference fits for `real`
#   Rscript run_estimates.R real --ref ref1.rds,ref2.rds       # compare with saved ones
# ==============================================================================
suppressPackageStartupMessages({ library(brmscuda); library(brms) })
ca <- commandArgs(TRUE)
arg <- function(k, d) { i <- match(k, ca); if (is.na(i)) d else ca[[i + 1L]] }
part <- ca[1L]; dev <- as.integer(arg("--device", "0"))
shard <- as.integer(strsplit(arg("--shard", "1/1"), "/")[[1L]])
q_ <- function(e) suppressWarnings(suppressMessages(e))
mine <- function(l) l[(seq_along(l) - 1L) %% shard[2L] == shard[1L] - 1L]
summ <- function(x) {   # x: iterations x chains x variables
  s <- posterior::summarise_draws(posterior::as_draws_array(x), "mean", "sd", "rhat", se = posterior::mcse_mean, sse = posterior::mcse_sd)
  as.data.frame(s)
}
out <- list()

# ---- posteriors with a known answer --------------------------------------------
if (part == "exact") {
  # moments and tail probability of functions of the parameters on a grid of log densities
  grid_post <- function(lp, f) {
    w <- exp(lp - max(lp)); w <- w / sum(w)
    m <- sum(w * f); c(mean = m, sd = sqrt(sum(w * (f - m)^2)))
  }
  set.seed(1); n <- 60L; x <- rnorm(n); z <- rnorm(n); g <- rep(1:6, each = 10L)
  cases <- list(
    `normal regression, known sigma` = function() {
      d <- data.frame(y = 1 + .5 * x - .3 * z + rnorm(n), x, z); X <- cbind(1, x, z)
      V <- solve(crossprod(X) + diag(c(1 / 4, 1, 1))); m <- V %*% crossprod(X, d$y)
      list(y ~ 0 + Intercept + x + z, d, gaussian(), c(prior(normal(0, 2), class = b, coef = Intercept), prior(normal(0, 1), class = b), prior(constant(1), class = sigma)),
           list(b_Intercept = c(m[1], sqrt(V[1, 1])), b_x = c(m[2], sqrt(V[2, 2])), b_z = c(m[3], sqrt(V[3, 3]))))
    },
    `proportion with a beta prior` = function() {
      d <- data.frame(y = rep(1:0, c(17, 43))); a <- 2 + 17; b <- 3 + 43
      list(y ~ 1, d, bernoulli("identity"), prior(beta(2, 3), class = Intercept, lb = 0, ub = 1),
           list(b_Intercept = c(a / (a + b), sqrt(a * b / ((a + b)^2 * (a + b + 1))))))
    },
    `rate with a gamma prior` = function() {
      y <- rpois(n, 3.2); d <- data.frame(y = y); a <- 2 + sum(y); b <- 1 + n
      list(y ~ 1, d, poisson("identity"), prior(gamma(2, 1), class = Intercept, lb = 0), list(b_Intercept = c(a / b, sqrt(a) / b)))
    },
    `logistic regression` = function() {
      d <- data.frame(y = rbinom(n, 1, plogis(-.4 + .9 * x)), x)
      G <- expand.grid(a = seq(-4, 4, length.out = 1201), b = seq(-4, 6, length.out = 1201)); eta <- outer(G$b, x) + G$a
      lp <- drop(eta %*% d$y) - rowSums(log1p(exp(eta))) + dnorm(G$a, 0, 2, TRUE) + dnorm(G$b, 0, 2, TRUE)
      list(y ~ 0 + Intercept + x, d, bernoulli(), prior(normal(0, 2), class = b), list(b_Intercept = grid_post(lp, G$a), b_x = grid_post(lp, G$b)))
    },
    `Poisson regression` = function() {
      d <- data.frame(y = rpois(n, exp(.5 + .4 * x)), x)
      G <- expand.grid(a = seq(-1.5, 2.5, length.out = 1201), b = seq(-1.5, 2.5, length.out = 1201)); eta <- outer(G$b, x) + G$a
      lp <- drop(eta %*% d$y) - rowSums(exp(eta)) + dnorm(G$a, 0, 2, TRUE) + dnorm(G$b, 0, 2, TRUE)
      list(y ~ 0 + Intercept + x, d, poisson(), prior(normal(0, 2), class = b), list(b_Intercept = grid_post(lp, G$a), b_x = grid_post(lp, G$b)))
    },
    `random intercepts` = function() {
      # y = mu + r[g] + e: given both sds everything is normal, so integrate over the two sds
      y <- 1 + rnorm(6, 0, .7)[g] + rnorm(n, 0, .9); d <- data.frame(y, g = factor(g)); m <- 10; yb <- tapply(y, g, mean); W <- sum((y - yb[g])^2)
      G <- expand.grid(ls = seq(log(.4), log(2.2), length.out = 700), lt = seq(log(1e-3), log(12), length.out = 1600)); s <- exp(G$ls); t <- exp(G$lt)
      v <- t^2 + s^2 / m; p <- 6 / v + 1 / 9; mu <- (sum(yb) / v) / p     # mu ~ normal(0, 3)
      lp <- -(n - 6) * G$ls - W / (2 * s^2) - 3 * log(v) - (sum(yb^2) / v - mu^2 * p) / 2 - log(p) / 2 - s - t + G$ls + G$lt   # exponential(1) on both sds
      k <- t^2 / v; mom <- function(e, vv) { a <- grid_post(lp, e); w <- exp(lp - max(lp)); c(a[1], sqrt(sum(w * (vv + (e - a[1])^2)) / sum(w))) }
      r1 <- k * (yb[1] - mu)
      list(y ~ 1 + (1 | g), d, gaussian(), c(prior(normal(0, 3), class = Intercept), prior(exponential(1), class = sigma), prior(exponential(1), class = sd)),
           list(b_Intercept = mom(mu, 1 / p), sigma = grid_post(lp, s), sd_g__Intercept = grid_post(lp, t), `r_g[1,Intercept]` = mom(r1, k * s^2 / m + k^2 / p)))
    })
  cat(sprintf("%-32s %-18s %9s %9s %6s %9s %9s %6s\n", "model", "parameter", "exact", "GPU", "z", "exact sd", "GPU sd", "z"))
  for (nm in names(mine(cases))) {
    s <- cases[[nm]](); ex <- s[[5L]]
    f <- q_(brm_cuda(s[[1L]], s[[2L]], s[[3L]], s[[4L]], chains = 64, iter = 5000, warmup = 1000, seed = 7, device = dev, fallback = "error"))
    r <- summ(as.array(f)[, , names(ex), drop = FALSE]); e <- do.call(rbind, ex)
    r$exact <- e[, 1L]; r$exact_sd <- e[, 2L]; r$z <- (r$mean - r$exact) / r$se; r$z_sd <- (r$sd - r$exact_sd) / r$sse; r$model <- nm; out[[nm]] <- r
    cat(sprintf("%-32s %-18s %9.5f %9.5f %6.2f %9.5f %9.5f %6.2f\n", nm, r$variable, r$exact, r$mean, r$z, r$exact_sd, r$sd, r$z_sd), sep = "")
  }
}

# ---- real data ------------------------------------------------------------------
real <- list(
  epilepsy = list(quote(count ~ zAge + zBase * Trt + (1 | patient) + (1 | obs)), function() brms::epilepsy, poisson(), NULL),
  inhaler = list(quote(rating ~ treat + period + carry + (1 | subject)), function() brms::inhaler, cumulative(), NULL),
  kidney = list(quote(time | cens(censored) ~ age * sex + disease + (1 | patient)), function() brms::kidney, weibull(), NULL),
  loss = list(quote(bf(cum ~ ult * (1 - exp(-(dev / theta)^omega)), ult ~ 1 + (1 | AY), omega ~ 1, theta ~ 1, nl = TRUE)), function() brms::loss, gaussian(),
              quote(c(prior(normal(5000, 1000), nlpar = "ult"), prior(normal(1, 2), nlpar = "omega"), prior(normal(45, 10), nlpar = "theta")))),
  orthodont = list(quote(distance ~ age * Sex + (1 + age | Subject)), function() nlme::Orthodont, gaussian(), NULL),
  bacteria = list(quote(y ~ trt + week + (1 | ID)), function() MASS::bacteria, bernoulli(), quote(prior(normal(0, 2), class = b))),
  birthwt = list(quote(low ~ age + lwt + factor(race) + smoke + ptl + ht + ui), function() MASS::birthwt, bernoulli(), quote(prior(normal(0, 5), class = b))),
  quine = list(quote(Days ~ Sex * Age + Eth + Lrn), function() MASS::quine, negbinomial(), quote(prior(normal(0, 3), class = b))),
  mcycle = list(quote(bf(accel ~ s(times, k = 15), sigma ~ times)), function() MASS::mcycle, gaussian(), NULL),
  esoph = list(quote(ncases | trials(ncontrols) ~ agegp + alcgp + tobgp), function() transform(datasets::esoph, ncontrols = ncases + ncontrols), binomial(), quote(prior(normal(0, 5), class = b))),
  chickweight = list(quote(weight ~ Time * Diet + (Time | Chick)), function() datasets::ChickWeight, lognormal(), NULL),
  mtcars = list(quote(mpg ~ wt + hp + factor(cyl)), function() datasets::mtcars, student(), NULL),
  iris = list(quote(bf(mvbind(Sepal.Length, Sepal.Width) ~ Species) + set_rescor(TRUE)), function() datasets::iris, gaussian(), NULL),
  nlschools = list(quote(lang ~ IQ + SES + COMB + (1 | class)), function() MASS::nlschools, gaussian(), NULL),
  airquality = list(quote(Ozone ~ Solar.R + Wind + Temp), function() datasets::airquality, Gamma("log"), quote(prior(normal(0, 1), class = b))),
  lakehuron = list(quote(level ~ year + ar(time, p = 1)), function() data.frame(level = as.numeric(datasets::LakeHuron) - 579, year = (1:98 - 49.5) / 10, time = 1:98), gaussian(), NULL),
  insurance = list(quote(Claims ~ District + as.numeric(Group) + as.numeric(Age) + offset(log(Holders))), function() MASS::Insurance, poisson(), quote(prior(normal(0, 1), class = b))),
  schools = list(quote(y | se(s) ~ 1 + (1 | school)), function() data.frame(y = c(28, 8, -3, 7, -1, 1, 18, 12), s = c(15, 10, 16, 11, 9, 11, 10, 18), school = 1:8), gaussian(),
                 quote(c(prior(normal(0, 20), class = Intercept), prior(normal(0, 10), class = sd)))),
  faithful = list(quote(eruptions ~ 1), function() datasets::faithful, quote(mixture(gaussian, gaussian)), quote(c(prior(normal(2, 1), Intercept, dpar = mu1), prior(normal(4, 1), Intercept, dpar = mu2)))),
  gp = list(quote(accel ~ gp(times, k = 20, c = 5 / 4)), function() MASS::mcycle, gaussian(), NULL),
  monotonic = list(quote(ncases | trials(ncontrols) ~ mo(agegp) + mo(alcgp)), function() transform(datasets::esoph, ncontrols = ncases + ncontrols), binomial(), quote(prior(normal(0, 1), class = b))),
  hurdle = list(quote(bf(Days ~ Sex + Eth + Lrn, hu ~ Eth)), function() MASS::quine, hurdle_negbinomial(), quote(prior(normal(0, 3), class = b))))
# With raw predictors under a log link, Stan's own start loses chains; it starts at 0 there.
stan_init <- c(airquality = 0)
fit_real <- function(m, stan, init = NA) {
  a <- list(eval(m[[1L]]), m[[2L]](), if (is.call(m[[3L]])) q_(eval(m[[3L]])) else m[[3L]], eval(m[[4L]]), chains = 4, iter = 6000, warmup = 1000, seed = 20)
  if (is.call(m[[1L]]) && identical(m[[1L]][[1L]], quote(`~`))) a[[1L]] <- stats::as.formula(m[[1L]])
  t0 <- proc.time()[[3L]]
  f <- q_(do.call(if (stan) brm else brm_cuda, c(a, if (stan) list(backend = "cmdstanr", cores = 4, refresh = 0, silent = 2, control = list(adapt_delta = .95, max_treedepth = 12), init = if (is.na(init)) NULL else init) else list(device = dev, fallback = "error"))))
  secs <- proc.time()[[3L]] - t0
  v <- grep("^(r_|z_|lp__|lprior|s_|zgp|Intercept|Rescor|simo)", variables(f), invert = TRUE, value = TRUE)
  ep <- posterior_epred(f, newdata = NULL, resp = if (length(f$family$family) == 0L) names(f$formula$forms)[1L])
  if (length(dim(ep)) == 3L) ep <- ep[, , dim(ep)[3L]]      # last category
  ep <- ep[, unique(round(seq(1, ncol(ep), length.out = 25)))]; nc <- nchains(f)
  np <- nuts_params(f)
  list(coef = summ(as.array(f)[, , v, drop = FALSE]), epred = summ(array(ep, c(nrow(ep) / nc, nc, ncol(ep)), list(NULL, NULL, paste0("row", seq_len(ncol(ep)))))),
       loo = tryCatch(q_(loo(f))$estimates[1L, ], error = function(e) c(NA, NA)), div = sum(np$Value[np$Parameter == "divergent__"]), secs = secs, n = nobs(f))
}
if (part %in% c("stan", "real")) {
  ref <- if (nzchar(arg("--ref", ""))) do.call(c, lapply(strsplit(arg("--ref", ""), ",")[[1L]], readRDS))
  for (nm in names(mine(real))) {
    if (part == "stan") {
      out[[nm]] <- fit_real(real[[nm]], TRUE, stan_init[nm]); cat(sprintf("%-12s Stan %4.0f s, %d divergent, max rhat %.3f\n", nm, out[[nm]]$secs, out[[nm]]$div, max(out[[nm]]$coef$rhat, na.rm = TRUE))); next
    }
    a <- fit_real(real[[nm]], FALSE); b <- if (is.null(ref)) fit_real(real[[nm]], TRUE, stan_init[nm]) else ref[[nm]]
    stopifnot(identical(a$coef$variable, b$coef$variable))
    z <- function(x, y) (x$mean - y$mean) / sqrt(x$se^2 + y$se^2)
    zc <- z(a$coef, b$coef); zp <- z(a$epred, b$epred); i <- which.max(abs(a$coef$mean - b$coef$mean) / b$coef$sd)
    ok <- is.finite(zc); d <- abs(a$coef$mean - b$coef$mean) / b$coef$sd
    out[[nm]] <- list(gpu = a, stan = b, z = zc[ok], z_epred = zp, d = max(d[ok]), d_epred = max(abs(a$epred$mean - b$epred$mean) / b$epred$sd))
    cat(sprintf("%-12s n %4d, %2d parameters: largest difference %.3f sd (%s), rms z %.2f, max |z| %.1f, sd ratio %.2f-%.2f | predictions: %.3f sd, max |z| %.1f | elpd_loo %.1f vs %.1f | rhat %.3f, divergent %d vs %d\n",
                nm, a$n, sum(ok), max(d[ok]), a$coef$variable[i], sqrt(mean(zc[ok]^2)), max(abs(zc[ok])), min((a$coef$sd / b$coef$sd)[ok]), max((a$coef$sd / b$coef$sd)[ok]),
                out[[nm]]$d_epred, max(abs(zp)), a$loo[1L], b$loo[1L], max(a$coef$rhat, na.rm = TRUE), a$div, b$div))
  }
}

# ---- known truth ------------------------------------------------------------------
if (part == "truth") {
  B <- as.integer(arg("--B", "1000")); re <- function(k, s) rnorm(k, 0, s)
  # each case: formula, family, prior, and a function that draws the parameters and then the data
  cases <- list(
    `gaussian, 2 covariates` = list(y ~ x + z, gaussian(), c(prior(normal(0, 1), class = b), prior(normal(0, 2), class = Intercept), prior(exponential(1), class = sigma)), function() {
      n <- 40; x <- rnorm(n); z <- rnorm(n); b <- rnorm(2); a <- rnorm(1, 0, 2); s <- rexp(1); list(data.frame(y = a + b[1] * (x - mean(x)) + b[2] * (z - mean(z)) + rnorm(n, 0, s), x, z), c(Intercept = a, `b[1]` = b[1], `b[2]` = b[2], sigma = s)) }),
    `logistic, 2 covariates` = list(y ~ x + z, bernoulli(), c(prior(normal(0, 1), class = b), prior(normal(0, 1), class = Intercept)), function() {
      n <- 80; x <- rnorm(n); z <- rnorm(n); b <- rnorm(2); a <- rnorm(1); list(data.frame(y = rbinom(n, 1, plogis(a + b[1] * (x - mean(x)) + b[2] * (z - mean(z)))), x, z), c(Intercept = a, `b[1]` = b[1], `b[2]` = b[2])) }),
    `gaussian, random intercepts` = list(y ~ x + (1 | g), gaussian(), c(prior(normal(0, 1), class = b), prior(normal(0, 2), class = Intercept), prior(exponential(1), class = sigma), prior(exponential(1), class = sd)), function() {
      g <- rep(1:8, each = 8); n <- 64; x <- rnorm(n); b <- rnorm(1); a <- rnorm(1, 0, 2); s <- rexp(1); t <- rexp(1); r <- re(8, t); list(data.frame(y = a + b * (x - mean(x)) + r[g] + rnorm(n, 0, s), x, g = factor(g)), c(Intercept = a, `b[1]` = b, sigma = s, `sd_1` = t, `r[1]` = r[1])) }),
    `Poisson, random intercepts` = list(y ~ x + (1 | g), poisson(), c(prior(normal(0, .5), class = b), prior(normal(1, .5), class = Intercept), prior(exponential(2), class = sd)), function() {
      g <- rep(1:8, each = 8); n <- 64; x <- rnorm(n); b <- rnorm(1, 0, .5); a <- rnorm(1, 1, .5); t <- rexp(1, 2); r <- re(8, t); list(data.frame(y = rpois(n, exp(a + b * (x - mean(x)) + r[g])), x, g = factor(g)), c(Intercept = a, `b[1]` = b, `sd_1` = t, `r[1]` = r[1])) }),
    `negative binomial` = list(y ~ x, negbinomial(), c(prior(normal(0, .5), class = b), prior(normal(1, .5), class = Intercept), prior(gamma(4, 1), class = shape)), function() {
      n <- 80; x <- rnorm(n); b <- rnorm(1, 0, .5); a <- rnorm(1, 1, .5); s <- rgamma(1, 4, 1); list(data.frame(y = rnbinom(n, mu = exp(a + b * (x - mean(x))), size = s), x), c(Intercept = a, `b[1]` = b, shape = s)) }))
  cat(sprintf("%d datasets per model; standard errors of the rates: %.1f, %.1f and %.1f points\n%-29s %-10s %7s %7s %7s %12s %10s\n", B, 100 * sqrt(.25 / B), 100 * sqrt(.16 / B), 100 * sqrt(.0475 / B),
              "model", "parameter", "50%", "80%", "95%", "mean error z", "error/sd"))
  for (nm in names(mine(cases))) {
    s <- cases[[nm]]; set.seed(as.integer(arg("--seed", "100")) + match(nm, names(cases))); sim <- lapply(seq_len(B), function(i) s[[4L]]())
    f <- q_(brm_cuda_batch(s[[1L]], lapply(sim, `[[`, 1L), s[[2L]], s[[3L]], chains = 4, iter = 1500, warmup = 500, seeds = 5, return_draws = TRUE, devices = dev, fallback = "error"))
    truth <- do.call(rbind, lapply(sim, `[[`, 2L))
    get <- function(b, v) {
      D <- f$draws[[b]]; if (v == "r[1]") return(D$sd_1[, 1L] * D$z_1[, 1L])
      i <- if (grepl("\\[", v)) as.integer(sub(".*\\[(.*)\\]", "\\1", v)) else 1L; as.matrix(D[[sub("\\[.*", "", v)]])[, i]
    }
    for (v in colnames(truth)) {
      u <- vapply(seq_len(B), function(b) { x <- get(b, v); c(mean(x < truth[b, v]), mean(x), stats::sd(x)) }, numeric(3L)); t <- truth[, v]
      cov <- vapply(c(.5, .8, .95), function(p) mean(abs(u[1L, ] - .5) < p / 2), 1); e <- (u[2L, ] - t) / u[3L, ]
      r <- c(cov, z = mean(e) * sqrt(B) / stats::sd(e), ratio = sqrt(mean((u[2L, ] - t)^2) / mean(u[3L, ]^2))); out[[nm]][[v]] <- r
      cat(sprintf("%-29s %-10s %6.1f%% %6.1f%% %6.1f%% %12.2f %10.3f\n", nm, v, 100 * cov[1L], 100 * cov[2L], 100 * cov[3L], r[[4L]], r[[5L]]))
    }
    cat(sprintf("%-29s max rhat above 1.02 in %d datasets, divergent draws in %d\n", "", sum(f$diagnostics$max_rhat > 1.02), sum(f$diagnostics$n_divergent > 0)))
  }
}
if (nzchar(arg("--out", ""))) saveRDS(out, arg("--out", ""))
