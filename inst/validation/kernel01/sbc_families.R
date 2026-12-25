# ==============================================================================
# sbc_families.R
# Simulation-based calibration (Talts et al., 2018) for every supported model type:
#   gaussian GLM, bernoulli + random intercept, bernoulli + s() smooth,
#   poisson GLM, binomial GLM with trials(), bernoulli + 2-D Hilbert-space GP.
#   SBC_MODELS=gaussian,gp selects a subset; SBC_NREP sets fits per model (default 500);
#   SBC_SEED draws other datasets.
#
# For each model: draw parameters from the prior, simulate y from the model as
# brmscuda defines it (same design matrix as brms, checked exact in
# validate_vs_brms.R Tier 1), refit with brm_cuda_batch(), and compute the rank of
# each true value among the posterior draws. If the sampler, priors and Jacobians are
# right, ranks are Uniform(0, 1) and central intervals have nominal coverage.
#
# The covariates are fixed across replicates (SBC conditional on the design).
# Run:  Rscript -e 'source("inst/validation/kernel01/sbc_families.R")'   (from the package root)
# ==============================================================================
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
options(brmscuda.verbose = FALSE)
NREP <- as.integer(Sys.getenv("SBC_NREP", "500"))
# SBC_PRECISION = mixed (default, the package default), fp64 or fp32
PRECISION <- match.arg(Sys.getenv("SBC_PRECISION", "mixed"), c("mixed", "fp64", "fp32"))
N <- 150L
set.seed(20261210)
x1 <- sort(runif(N, -2, 2)); x2 <- runif(N, -2, 2)
g <- factor(rep(seq_len(10), length.out = N))
base <- data.frame(x1 = x1, x2 = x2, g = g, y = rbinom(N, 1, 0.5), n_t = rep(c(5L, 10L, 20L), length.out = N))

if (nzchar(Sys.getenv("SBC_SEED"))) set.seed(as.integer(Sys.getenv("SBC_SEED")))

# Half-normal / exponential / lognormal draws matching the priors below
rhalfnorm <- function(s) abs(rnorm(1, 0, s))

models <- list(
  gaussian = list(
    f = y ~ x1 + x2, fam = gaussian(),
    prior = c(set_prior("normal(0, 1)", class = "Intercept"), set_prior("normal(0, 1)", class = "b"),
              set_prior("exponential(1)", class = "sigma")),
    hyper = function() c(sigma = rexp(1, 1))),
  ranef = list(
    f = y ~ x1 + (1 | g), fam = bernoulli(),
    prior = c(set_prior("normal(0, 1)", class = "Intercept"), set_prior("normal(0, 1)", class = "b"),
              set_prior("normal(0, 1)", class = "sd")),
    hyper = function() c(sd = rhalfnorm(1))),
  smooth = list(
    f = y ~ s(x1, k = 8), fam = bernoulli(),
    prior = c(set_prior("normal(0, 1)", class = "Intercept"), set_prior("normal(0, 1)", class = "b"),
              set_prior("exponential(2)", class = "sds")),
    hyper = function() c(sds = rexp(1, 2))),
  poisson = list(
    f = y ~ x1 + x2, fam = poisson(),
    prior = c(set_prior("normal(1, 0.5)", class = "Intercept"), set_prior("normal(0, 0.3)", class = "b")),
    bsd = 0.3, hyper = function() c()),
  binomial = list(
    f = y | trials(n_t) ~ x1 + x2, fam = binomial(),
    prior = c(set_prior("normal(0, 1)", class = "Intercept"), set_prior("normal(0, 1)", class = "b")),
    hyper = function() c()),
  gp = list(
    f = y ~ gp(x1, x2, k = 6, c = 1.5), fam = bernoulli(),
    prior = c(set_prior("normal(0, 1)", class = "Intercept"), set_prior("normal(0, 1)", class = "sdgp"),
              set_prior("lognormal(-1, 0.4)", class = "lscale", coef = "gpx1x2")),
    hyper = function() c(sdgp = rhalfnorm(1), lscale = rlnorm(1, -1, 0.4)))
)

# Capture the raw kernel output (hyperparameter draws) from brm_cuda_batch()
.RAW <- new.env()
trace(brmscuda:::brmscuda_run_raw, exit = quote(assign("raw", returnValue(), envir = .RAW)),
      print = FALSE, where = asNamespace("brmscuda"))

sbc_one <- function(name, spec) {
  p <- brmscuda:::brmscuda_parse_model(spec$f, base, spec$fam, spec$prior)
  X <- p$X; M <- p$M; grp <- p$col_group
  sc <- p$scalar_names                      # Intercept, sd..., sdgp, lscale, sigma
  c0 <- p$hyper_priors[27L]; D_gp <- p$spec_ints[5L]
  truth <- vector("list", NREP); dl <- vector("list", NREP)
  for (r in seq_len(NREP)) {
    h <- spec$hyper()
    z <- rnorm(M)                           # fixed b ~ N(0, bsd); group/basis z ~ N(0,1)
    z[grp == 0] <- z[grp == 0] * (spec$bsd %||% 1)
    am <- rep(1, M)
    if (any(grp >= 1 & grp < 100)) am[grp >= 1 & grp < 100] <- h[1]   # one sd / sds term in these models
    if (any(grp == 100)) {
      l <- h[["lscale"]]
      am[grp == 100] <- h[["sdgp"]] * c0 * l^(D_gp / 2) * exp(-0.25 * l^2 * p$col_aux[grp == 100])
    }
    w <- am * z; a <- rnorm(1, if (name == "poisson") 1 else 0, if (name == "poisson") 0.5 else 1)
    eta <- a + as.vector(X %*% w)
    d <- base
    d$y <- switch(name, gaussian = rnorm(N, eta, h[["sigma"]]), poisson = rpois(N, exp(eta)),
                  binomial = rbinom(N, d$n_t, plogis(eta)), rbinom(N, 1, plogis(eta)))
    dl[[r]] <- d
    truth[[r]] <- c(Intercept = a, h, w1 = w[1], wlast = w[M])
  }
  t0 <- Sys.time()
  fit <- brm_cuda_batch(spec$f, data_list = dl, family = spec$fam, prior = spec$prior, chains = 3L,
                        warmup = 600L, iter = 1100L, adapt_delta = 0.95, seeds = 77000L + seq_len(NREP),
                        return_weights = TRUE,
                        fp32_gemv = PRECISION, engine = "legacy")
  secs <- as.numeric(Sys.time() - t0, units = "secs")
  raw <- .RAW$raw; S <- 3L * 500L
  hp_rows <- seq_len(1L + length(spec$hyper()))   # rows: Intercept, then hypers in scalar_names order
  out <- lapply(seq_len(NREP), function(r) {
    hp <- matrix(raw$hyper_draws[((r - 1) * S * 12 + 1):(r * S * 12)], nrow = 12)
    draws <- cbind(t(hp[hp_rows, , drop = FALSE]), fit$weights[, 2, r], fit$weights[, M + 1, r])
    tv <- truth[[r]]
    thin <- seq(1, S, by = 5)               # 300 roughly independent draws for ranks
    data.frame(par = names(tv),
               u = vapply(seq_along(tv), function(k) (sum(draws[thin, k] < tv[k]) + runif(1)) / (length(thin) + 1), 1),
               in50 = vapply(seq_along(tv), function(k) { q <- quantile(draws[, k], c(.25, .75)); tv[k] > q[1] & tv[k] < q[2] }, TRUE),
               in90 = vapply(seq_along(tv), function(k) { q <- quantile(draws[, k], c(.05, .95)); tv[k] > q[1] & tv[k] < q[2] }, TRUE))
  })
  o <- do.call(rbind, out)
  res <- do.call(rbind, lapply(split(o, o$par), function(s) data.frame(
    model = name, par = s$par[1], cov50 = 100 * mean(s$in50), cov90 = 100 * mean(s$in90),
    ks_p = suppressWarnings(stats::ks.test(s$u, "punif")$p.value),
    chisq20_p = stats::chisq.test(table(cut(s$u, seq(0, 1, 0.05))))$p.value)))
  res$fits <- NREP; res$secs <- round(secs, 1)
  res$max_rhat <- round(max(fit$diagnostics$max_rhat), 3); res$divergent <- sum(fit$diagnostics$n_divergent)
  list(summary = res, ranks = o)
}

if (nzchar(Sys.getenv("SBC_MODELS"))) models <- models[strsplit(Sys.getenv("SBC_MODELS"), ",")[[1]]]
all <- lapply(names(models), function(nm) { cat("SBC:", nm, "\n"); sbc_one(nm, models[[nm]]) })
names(all) <- names(models)
S <- do.call(rbind, lapply(all, `[[`, "summary")); rownames(S) <- NULL
num <- vapply(S, is.numeric, TRUE); S[num] <- lapply(S[num], function(x) signif(x, 3))
print(S, row.names = FALSE)
out_dir <- Sys.getenv("SBC_OUT", ".")
saveRDS(all, file.path(out_dir, sprintf("sbc_%s.rds", paste(names(models), collapse = "_"))))
cat("\nNominal: cov50 = 50, cov90 = 90 (with", NREP, "fits the 95% band is about +/-",
    round(100 * 1.96 * sqrt(.25 / NREP), 1), "and +/-", round(100 * 1.96 * sqrt(.09 / NREP), 1), "points).\n")
cat("p-values: uniform ranks expected; with ~25 tests, one or two p < 0.05 is expected by chance.\n")
# Pass: every central-interval coverage inside its 99.9% binomial band, and no rank test
# below a Bonferroni-corrected 0.001 / n_tests.
band <- function(p) 100 * 3.29 * sqrt(p * (1 - p) / NREP)
S$pass <- abs(S$cov50 - 50) <= band(.5) & abs(S$cov90 - 90) <= band(.1) & S$ks_p > 0.001 / nrow(S)
brmscuda:::.validation_report(sprintf("sbc_%s_%s", paste(names(models), collapse = "_"), PRECISION), S,
  all(S$pass), out_dir = out_dir,
  criteria = "coverage within 99.9% binomial band of nominal; KS p > 0.001/n_tests", extra = list(nrep = NREP))
