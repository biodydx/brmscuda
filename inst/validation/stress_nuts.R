# ==============================================================================
# stress_nuts.R  (AUDIT-010)
# NUTS variants and precision modes on hard posterior geometries, against long
# Stan runs of the same brms models:
#   funnel      gaussian y ~ 1 + (1 | g), 8 groups x 2 observations (Neal-type funnel
#               between sd_g and the group effects)
#   correlated  bernoulli y ~ x1 + x2 with cor(x1, x2) ~ 0.999 (posterior correlation
#               of b_x1 and b_x2 near -1)
#   counts      poisson y ~ x with counts around 150 (sharp likelihood: stresses the
#               fp32 gradient of "mixed" and the fp32 density of "fp32")
#   smooth_re   bernoulli y ~ s(x) + (1 | g) (two SD parameters)
# For each model, brm_cuda() runs in every precision mode ("fp64", "mixed", "fp32")
# with both NUTS variants (brmscuda.nuts_flags = 0, the default, and 3 = Stan's
# step-size re-initialisation and extra U-turn checks), 4 chains x 5000 draws.
# Criteria, per model, mode, variant and parameter (b_*, Intercept, sd_*, sigma):
#   |mean difference| / sqrt(mcse_cuda^2 + mcse_stan^2) < 4.5 (Bonferroni-type bound for
#   the number of comparisons), posterior sd ratio in [0.85, 1.18], 5% and 95%
#   quantiles within 4.5 combined MCSEs, and R-hat < 1.01 for every brmscuda fit.
# Divergences are reported. Requires cmdstanr with a working CmdStan.
#   Rscript inst/validation/stress_nuts.R       (results in $VAL_OUT, default ".")
# ==============================================================================
suppressPackageStartupMessages({ library(brms); library(brmscuda); library(posterior) })
options(brmscuda.verbose = FALSE)
set.seed(20261212)

J <- 8L
funnel_d <- data.frame(g = factor(rep(seq_len(J), each = 2)))
funnel_d$y <- rnorm(J, 0, 0.3)[funnel_d$g] + rnorm(2 * J, 0, 1)
n <- 200L
corr_d <- data.frame(x1 = rnorm(n)); corr_d$x2 <- corr_d$x1 + rnorm(n, 0, 0.05)
corr_d$y <- rbinom(n, 1, plogis(0.3 + 0.5 * corr_d$x1 + 0.5 * corr_d$x2))
count_d <- data.frame(x = runif(100, -1, 1)); count_d$y <- rpois(100, exp(5 + 0.3 * count_d$x))
sre_d <- data.frame(x = runif(150), g = factor(sample(1:10, 150, TRUE)))
sre_d$y <- rbinom(150, 1, plogis(sin(2 * pi * sre_d$x) + rnorm(10, 0, 0.5)[sre_d$g]))

cases <- list(
  funnel = list(f = y ~ 1 + (1 | g), d = funnel_d, fam = gaussian(),
                prior = c(set_prior("normal(0, 5)", class = "Intercept"), set_prior("normal(0, 5)", class = "sd"),
                          set_prior("exponential(1)", class = "sigma"))),
  correlated = list(f = y ~ x1 + x2, d = corr_d, fam = bernoulli(),
                    prior = c(set_prior("normal(0, 5)", class = "b"), set_prior("normal(0, 2.5)", class = "Intercept"))),
  counts = list(f = y ~ x, d = count_d, fam = poisson(),
                prior = c(set_prior("normal(0, 2)", class = "b"), set_prior("normal(5, 3)", class = "Intercept"))),
  smooth_re = list(f = y ~ s(x, k = 8) + (1 | g), d = sre_d, fam = bernoulli(),
                   prior = c(set_prior("normal(0, 2)", class = "b"), set_prior("normal(0, 2.5)", class = "Intercept"),
                             set_prior("exponential(1)", class = "sds"), set_prior("normal(0, 1)", class = "sd")))
)
mc <- list(chains = 4L, iter = 6000L, warmup = 1000L, control = list(adapt_delta = 0.95, max_treedepth = 12L))
pars_of <- function(fit) {
  v <- variables(as_draws_array(fit))
  v[grepl("^(b_|sd_|sds_|sigma$|Intercept$)", v)]
}
summ <- function(fit, pars) {
  dr <- subset_draws(as_draws_array(fit), variable = pars)
  summarise_draws(dr, mean, sd, ~quantile(.x, c(0.05, 0.95)), rhat, mcse_mean,
                  ~mcse_quantile(.x, 0.05), ~mcse_quantile(.x, 0.95))
}

rows <- list()
for (nm in names(cases)) {
  cs <- cases[[nm]]
  cat(sprintf("== %s: Stan reference\n", nm))
  ref <- suppressMessages(brm(cs$f, cs$d, family = cs$fam, prior = cs$prior, backend = "cmdstanr",
                              chains = mc$chains, iter = mc$iter, warmup = mc$warmup, control = mc$control,
                              seed = 1, refresh = 0, silent = 2))
  pars <- pars_of(ref)
  s_ref <- summ(ref, pars)
  for (prec in c("fp64", "mixed", "fp32")) for (flags in c(0L, 3L)) {
    old <- options(brmscuda.nuts_flags = flags)
    fit <- suppressMessages(brm_cuda(cs$f, cs$d, family = cs$fam, prior = cs$prior, chains = mc$chains,
                                     iter = mc$iter, warmup = mc$warmup, control = mc$control, seed = 2,
                                     fp32_gemv = prec))
    options(old)
    s <- summ(fit, pars)
    ndiv <- sum(nuts_params(fit)$Value[nuts_params(fit)$Parameter == "divergent__"])
    se_m <- sqrt(s$mcse_mean^2 + s_ref$mcse_mean^2)
    se_lo <- sqrt(s[[8]]^2 + s_ref[[8]]^2); se_hi <- sqrt(s[[9]]^2 + s_ref[[9]]^2)
    r <- data.frame(model = nm, precision = prec, nuts_flags = flags, parameter = s$variable,
                    mean_cuda = s$mean, mean_stan = s_ref$mean, z_mean = (s$mean - s_ref$mean) / se_m,
                    sd_ratio = s$sd / s_ref$sd,
                    z_q05 = (s[["5%"]] - s_ref[["5%"]]) / se_lo, z_q95 = (s[["95%"]] - s_ref[["95%"]]) / se_hi,
                    rhat_cuda = s$rhat, divergent_cuda = ndiv)
    r$pass <- abs(r$z_mean) < 4.5 & r$sd_ratio > 0.85 & r$sd_ratio < 1.18 & abs(r$z_q05) < 4.5 &
      abs(r$z_q95) < 4.5 & r$rhat_cuda < 1.01
    rows[[length(rows) + 1L]] <- r
    cat(sprintf("  %-5s flags=%d: max|z_mean| %.2f, sd ratio %.3f-%.3f, max rhat %.4f, divergences %d -> %s\n",
                prec, flags, max(abs(r$z_mean)), min(r$sd_ratio), max(r$sd_ratio), max(r$rhat_cuda), ndiv,
                if (all(r$pass)) "pass" else "FAIL"))
  }
}
R <- do.call(rbind, rows)
out_dir <- Sys.getenv("VAL_OUT", ".")
brmscuda:::.validation_report("stress_nuts", R, all(R$pass), out_dir = out_dir,
  criteria = paste("per parameter: |mean diff|/combined MCSE < 4.5; sd ratio in [0.85, 1.18];",
                   "5%/95% quantiles within 4.5 combined MCSEs; brmscuda R-hat < 1.01"))
