# Compare independent posterior draws under identical priors and sampler controls.
# Requires CmdStan, cmdstanr and a working CUDA installation.
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
options(brmscuda.flat_b = "error")
set.seed(8080)
n <- 180L
d <- data.frame(x = runif(n, -1, 1), z = runif(n, -1, 1), a = rnorm(n), b = rnorm(n),
                m = sample(3:8, n, TRUE))
eta <- with(d, -0.4 + sin(3 * x) - 0.5 * z + x * z)
d$y <- rbinom(n, 1, plogis(eta))
d$count <- rpois(n, exp(eta / 2))
d$hits <- rbinom(n, d$m, plogis(eta))
d$value <- rnorm(n, eta, 0.8)
nd <- data.frame(x = seq(-0.9, 0.9, length.out = 9), z = rep(c(-0.6, 0, 0.6), 3),
                 a = 0.2, b = -0.3, m = 5L)
ip <- prior(normal(-0.3, 1.2), class = Intercept)
bp <- prior(normal(0, 1.5), class = b)
tp <- prior(student_t(5, 0.2, 1), class = b)
sp <- c(ip, bp, prior(exponential(1.5), class = sds))
gp_prior <- function(coef) c(ip, prior(normal(0, 1), class = sdgp),
                            set_prior("lognormal(-1, 0.4)", class = "lscale", coef = coef))
model <- function(f, p, family = bernoulli()) list(formula = f, prior = p, family = family)
cases <- list(
  blrm1 = model(y ~ 1, ip),
  blrm2 = model(y ~ x, c(ip, bp)),
  blrm3 = model(y ~ x + z, c(ip, tp, prior(normal(-0.2, 0.5), class = b, coef = z))),
  blrm4 = model(y ~ x + z + a, c(prior(student_t(4, 0, 2), class = Intercept), bp)),
  blrm5 = model(y ~ x + z + a + b, c(ip, tp)),
  surface = model(y ~ x + z + I(x^2) + I(z^2) + x:z, c(ip, prior(normal(0, 0.7), class = b),
                  prior(normal(0, 1.5), class = b, coef = x), prior(normal(0, 1.5), class = b, coef = z))),
  binomial = model(hits | trials(m) ~ x + z, c(ip, tp), binomial()),
  poisson = model(count ~ x + z, c(ip, bp), poisson()),
  gaussian = model(value ~ x + z, c(ip, bp, prior(exponential(1), class = sigma)), gaussian()),
  spline = model(y ~ s(x, k = 8), sp),
  thin_plate = model(y ~ s(x, z, k = 15), sp),
  tensor = model(y ~ t2(x, z, bs = "ps", k = c(5, 5)), sp),
  matern32 = model(y ~ gp(x, k = 10, c = 1.5, cov = "matern32"), gp_prior("gpx")),
  matern52 = model(y ~ gp(x, z, k = 6, c = 1.5, cov = "matern52"), gp_prior("gpxz"))
)
out <- Sys.getenv("VAL_OUT", ".")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
summ <- function(fit) {
  draws <- posterior::as_draws_array(fit)
  pars <- grep("^(b_|sds_|sdgp_|lscale_|sigma$)", posterior::variables(draws), value = TRUE)
  stopifnot("b_Intercept" %in% pars)
  vals <- lapply(pars, function(p) as.matrix(unclass(draws)[, , p]))
  mu <- posterior_epred(fit, newdata = nd)
  stopifnot(ncol(mu) == nrow(nd), nrow(mu) == prod(dim(draws)[1:2]))
  vals <- c(vals, lapply(seq_len(ncol(mu)), function(j) matrix(mu[, j], ncol = 4)))
  names(vals) <- c(pars, paste0("epred", seq_len(nrow(nd))))
  nuts <- nuts_params(fit)
  div <- nuts$Value[nuts$Parameter == "divergent__"]
  stopifnot(length(div) == nrow(mu))
  do.call(rbind, lapply(names(vals), function(p) {
    v <- vals[[p]]
    data.frame(parameter = p, mean = mean(v), sd = sd(v), se = posterior::mcse_mean(v),
               rhat = posterior::rhat(v), ess = posterior::ess_bulk(v), divergences = sum(div))
  }))
}
rows <- list()
for (nm in names(cases)) {
  message("Comparing ", nm)
  args <- c(cases[[nm]], list(data = d, chains = 4L, iter = 4000L, warmup = 1000L,
                             control = list(adapt_delta = 0.98, max_treedepth = 12L)))
  gpu <- summ(do.call(brm_cuda, c(args, list(seed = 123L))))
  ref <- summ(do.call(brm, c(args, list(seed = 456L, backend = "cmdstanr", cores = 4L,
                                       refresh = 0, silent = 2))))
  stopifnot(setequal(gpu$parameter, ref$parameter))
  r <- merge(gpu, ref, by = "parameter", suffixes = c("_cuda", "_stan"))
  r$model <- nm
  r$z <- with(r, (mean_cuda - mean_stan) / sqrt(se_cuda^2 + se_stan^2))
  r$ratio <- r$sd_cuda / r$sd_stan
  r$pass <- with(r, abs(z) < 4.5 & ratio > 0.85 & ratio < 1.18 &
                 pmax(rhat_stan, rhat_cuda) < 1.01 & pmin(ess_cuda, ess_stan) >= 400 &
                 divergences_cuda == 0 & divergences_stan == 0)
  rows[[nm]] <- r
  print(data.frame(model = nm, max_z = max(abs(r$z)), pass = all(r$pass)))
  write.csv(do.call(rbind, rows), file.path(out, "posterior_progress.csv"), row.names = FALSE)
}
results <- do.call(rbind, rows)
brmscuda:::.validation_report("validate_vs_brms", results, all(results$pass), out_dir = out,
  criteria = "Means within 4.5 combined MCSE, SD ratio 0.85 to 1.18, Rhat < 1.01, bulk ESS >= 400, no divergences")
