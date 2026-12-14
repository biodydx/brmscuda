# ==============================================================================
# density_vs_stan.R
# 1:1 density check: brmscuda's log density and gradient vs Stan's, at the SAME
# unconstrained parameter values, for every supported model type.
#
# Stan side: the Stan program and data that brms itself generates (stancode(),
# standata()), compiled by cmdstanr with model methods; log_prob(jacobian = TRUE)
# and grad_log_prob(). brmscuda side: brmscuda_log_prob(), which runs the same
# device function the sampler uses.
#
# Pass criteria (per model, over 25 random points):
#   * lp_stan - lp_cuda is the same constant at every point (sd < 1e-8): the two
#     densities are identical up to dropped normalising constants;
#   * gradients agree: max |grad_stan - grad_cuda| < 1e-8 (relative to scale).
# Requires: cmdstanr with a working CmdStan.  Run from the package root:
#   Rscript -e 'source("inst/validation/density_vs_stan.R")'
# ==============================================================================
suppressPackageStartupMessages({ library(brms); library(brmscuda); library(cmdstanr) })
options(brmscuda.verbose = FALSE)
set.seed(424242)
N <- 120L
d <- data.frame(x1 = runif(N, -2, 2), x2 = runif(N, -2, 2), g = factor(sample(letters[1:7], N, TRUE)),
                n_t = sample(3:12, N, TRUE))
d$y   <- rbinom(N, 1, plogis(0.4 * d$x1 - 0.3 * d$x2))
d$yg  <- rnorm(N, 0.5 * d$x1, 1)
d$yp  <- rpois(N, exp(0.3 + 0.2 * d$x1))
d$yb  <- rbinom(N, d$n_t, plogis(0.2 * d$x2))

P <- function(...) do.call(c, list(...))
pb  <- set_prior("normal(0, 1.5)", class = "b")
pI  <- set_prior("student_t(3, 0, 2.5)", class = "Intercept")
cases <- list(
  student_slopes = list(f = y ~ x1 + x2, fam = bernoulli(),
    prior = P(pI, set_prior("student_t(4, 0.3, 1.2)", class = "b"),
              set_prior("normal(-0.2, 0.5)", class = "b", coef = "x2"))),
  gp_matern52 = list(f = y ~ gp(x1, x2, k = 5, c = 1.5, cov = "matern52"), fam = bernoulli(),
    prior = P(pI, set_prior("normal(0, 1)", class = "sdgp"),
              set_prior("lognormal(-1, 0.4)", class = "lscale", coef = "gpx1x2"))),
  tensor = list(f = y ~ t2(x1, x2, bs = "ps", k = c(5, 5)), fam = bernoulli(),
    prior = P(pb, pI, set_prior("exponential(1.5)", class = "sds"))),
  bernoulli_glm = list(f = y ~ x1 + x2 + I(x1^2) + x1:x2, fam = bernoulli(), prior = P(pb, pI)),
  gaussian_glm  = list(f = yg ~ x1 + x2, fam = gaussian(),
                       prior = P(pb, set_prior("normal(0, 2)", class = "Intercept"), set_prior("exponential(1)", class = "sigma"))),
  poisson_glm   = list(f = yp ~ x1 + x2, fam = poisson(), prior = P(pb, pI)),
  binomial_glm  = list(f = yb | trials(n_t) ~ x1 + x2, fam = binomial(), prior = P(pb, pI)),
  random_int    = list(f = y ~ x1 + (1 | g), fam = bernoulli(),
                       prior = P(pb, pI, set_prior("normal(0, 1)", class = "sd"))),
  uncorr_slopes = list(f = y ~ x1 + (1 + x1 || g), fam = bernoulli(),
                       prior = P(pb, pI, set_prior("student_t(3, 0, 1)", class = "sd"))),
  smooth_tp     = list(f = y ~ s(x1, k = 8) + x2, fam = bernoulli(),
                       prior = P(pb, pI, set_prior("exponential(2)", class = "sds"))),
  gp_exp_quad   = list(f = y ~ gp(x1, x2, k = 6, c = 1.5), fam = bernoulli(),
                       prior = P(pI, set_prior("normal(0, 1)", class = "sdgp"),
                                 set_prior("lognormal(-1, 0.4)", class = "lscale", coef = "gpx1x2"))),
  gp_matern32   = list(f = y ~ gp(x1, k = 10, c = 1.5, cov = "matern32"), fam = bernoulli(),
                       prior = P(pI, set_prior("normal(0, 1)", class = "sdgp"),
                                 set_prior("inv_gamma(3, 1)", class = "lscale", coef = "gpx1"))),
  mixed         = list(f = y ~ x2 + s(x1, k = 6) + (1 | g), fam = bernoulli(),
                       prior = P(pb, pI, set_prior("exponential(2)", class = "sds"), set_prior("normal(0, 1)", class = "sd")))
)

rows <- list()
for (nm_case in names(cases)) {
  cs <- cases[[nm_case]]
  pn <- brmscuda_param_names(cs$f, d, cs$fam, cs$prior); D <- length(pn)
  Q <- matrix(rnorm(25 * D, 0, 0.7), 25, D)
  Q[, 1] <- Q[, 1] + if (nm_case == "poisson_glm") 1 else 0
  rows[[nm_case]] <- brmscuda_check_density(cs$f, d, cs$fam, cs$prior, q = Q, include_fp32 = TRUE)
  rows[[nm_case]] <- cbind(model = nm_case, rows[[nm_case]])
  print(rows[[nm_case]], row.names = FALSE)
}
R <- do.call(rbind, rows); rownames(R) <- NULL
cat("\n"); print(format(R, digits = 3), row.names = FALSE)
out_dir <- Sys.getenv("DENS_OUT", "."); saveRDS(R, file.path(out_dir, "density_vs_stan.rds"))
brmscuda:::.validation_report("density_vs_stan", R, all(R$pass), out_dir = out_dir,
  criteria = "fp64: sd of (Stan lp - brmscuda lp) < 1e-8 across points; max relative gradient diff < 1e-8")
