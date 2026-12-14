# ==============================================================================
# brmsfit_vs_stan.R
# Checks that brm_cuda()'s brmsfit holds exactly what a Stan fit of the same
# brms model would hold, draw by draw, for every supported model type,
# including models without fixed effects and with prior = NULL.
#
# For each model, brm_cuda() samples (keeping its unconstrained draws via
# options(brmscuda.keep_state = TRUE)); then, for 30 of those draws, the Stan
# program brms generates is evaluated at the same unconstrained point:
#   * names:  variable names and order == CmdStan's output columns (minus lp__);
#   * values: parameters, transformed parameters (incl. lprior) and generated
#             quantities == constrain_variables(..., TRUE, TRUE)   (max abs < 1e-8);
#   * lp__:   == log_prob(u, jacobian = TRUE), constants included     (max abs < 1e-6).
# Requires cmdstanr with a working CmdStan. Run from the package root:
#   Rscript -e 'source("inst/validation/brmsfit_vs_stan.R")'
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
                       prior = P(pb, pI, set_prior("exponential(2)", class = "sds"), set_prior("normal(0, 1)", class = "sd"))),
  # No fixed effects besides the intercept (a smooth's null space only; group terms only)
  smooth_only   = list(f = yg ~ s(x1, k = 8), fam = gaussian(),
                       prior = P(pb, set_prior("normal(0, 2)", class = "Intercept"), set_prior("exponential(1)", class = "sigma"),
                                 set_prior("exponential(2)", class = "sds"))),
  ranef_only    = list(f = y ~ 1 + (1 | g), fam = bernoulli(), prior = P(pI, set_prior("normal(0, 1)", class = "sd"))),
  # prior = NULL: brms defaults, with brmscuda's normal(0, 5) in place of the flat b prior
  default_prior = list(f = yg ~ x1 + s(x2, k = 6), fam = gaussian(), prior = NULL)
)

# Map a brmscuda unconstrained vector to Stan's named constrained parameters.
to_stan_list <- function(q, nm, sd_ = exp) {
  v <- stats::setNames(q, nm); out <- list()
  put <- function(name, idx, val) { cur <- out[[name]]; if (is.null(cur)) cur <- numeric(0); cur[idx] <- val; out[[name]] <<- cur }
  for (k in seq_along(nm)) {
    n <- nm[k]; x <- v[[k]]
    if (n == "Intercept") out$Intercept <- x
    else if (n == "log_sigma") out$sigma <- exp(x)
    else if (n == "log_sdgp") out$sdgp_1 <- exp(x)
    else if (n == "log_lscale") out$lscale_1 <- matrix(exp(x), 1, 1)
    else if (grepl("^log_sds_", n)) { ij <- as.integer(strsplit(sub("^log_sds_", "", n), "_")[[1]]); put(paste0("sds_", ij[1]), ij[2], exp(x)) }
    else if (grepl("^log_sd_", n))  { ij <- as.integer(strsplit(sub("^log_sd_", "", n), "_")[[1]]);  put(paste0("sd_", ij[1]), ij[2], exp(x)) }
    else if (grepl("^b_", n)) put("b", length(out$b) + 1L, x)
    else if (grepl("^bs_", n)) put("bs", length(out$bs) + 1L, x)
    else if (grepl("^zs_", n)) { key <- sub("\\[.*", "", n); put(key, length(out[[key]]) + 1L, x) }
    else if (grepl("^zgp\\[", n)) put("zgp_1", length(out$zgp_1) + 1L, x)
    else if (grepl("^r_", n)) {           # r_<g>_<m>[level]  ->  z_<g> matrix [M_g x N_g], row m
      ij <- as.integer(strsplit(sub("\\[.*", "", sub("^r_", "", n)), "_")[[1]])
      lev <- as.integer(sub(".*\\[(\\d+)\\]$", "\\1", n)); key <- paste0("z_", ij[1])
      cur <- out[[key]]; if (is.null(cur)) cur <- matrix(0, 0, 0)
      if (nrow(cur) < ij[2] || ncol(cur) < lev) { nc <- max(ncol(cur), lev); nr <- max(nrow(cur), ij[2])
        m2 <- matrix(0, nr, nc); if (length(cur)) m2[seq_len(nrow(cur)), seq_len(ncol(cur))] <- cur; cur <- m2 }
      cur[ij[2], lev] <- x; out[[key]] <- cur
    } else stop("unmapped parameter ", n)
  }
  out
}


options(brmscuda.keep_state = TRUE)
# BFS_CASES=smooth_only,ranef_only selects a subset
if (nzchar(Sys.getenv("BFS_CASES"))) cases <- cases[strsplit(Sys.getenv("BFS_CASES"), ",")[[1]]]
rows <- list()
for (nm_case in names(cases)) {
  cs <- cases[[nm_case]]
  longer <- startsWith(nm_case, "gp_") || nm_case %in% c("smooth_only", "default_prior")
  bf <- brm_cuda(cs$f, data = d, family = cs$fam, prior = cs$prior, chains = 2,
                 iter = if (longer) 3000 else 600, seed = 11,
                 control = list(adapt_delta = if (longer) 0.99 else 0.8, max_treedepth = 12))
  pn <- brmscuda_param_names(cs$f, d, cs$fam, cs$prior); D <- length(pn)
  Q <- bf$brmscuda$state; sv <- bf$brmscuda$stan_vars
  V <- do.call(cbind, unname(sv))
  lp_fit <- posterior::as_draws_df(bf)$lp__

  # The Stan program of the model the brmsfit says it holds (incl. any prior brmscuda added)
  sc <- stancode(bf)
  sdat <- standata(bf)
  mod <- cmdstan_model(write_stan_file(sc), compile_model_methods = TRUE, quiet = TRUE, force_recompile = TRUE,
                       cpp_options = list(CXXFLAGS_OPTIM = "-O2", STAN_CPP_OPTIMS = "false"))
  fit <- mod$sample(data = unclass(sdat), chains = 1, iter_sampling = 1, fixed_param = TRUE, refresh = 0,
                    show_messages = FALSE, init = 0)
  stopifnot(all(fit$return_codes() == 0))
  fit$init_model_methods()
  stan_names <- setdiff(fit$metadata()$variables, "lp__")

  probe <- seq(0.11, by = 0.0137, length.out = D)
  u_probe <- fit$unconstrain_variables(to_stan_list(probe, pn))
  perm <- vapply(probe, function(v) which.min(abs(u_probe - v)), 1L)
  stopifnot(!anyDuplicated(perm), max(abs(u_probe[perm] - probe)) < 1e-12, length(u_probe) == D)

  idx <- unique(round(seq(1, nrow(Q), length.out = 30)))
  dv <- dl <- 0
  for (i in idx) {
    u <- numeric(D); u[perm] <- Q[i, ]
    cv <- fit$constrain_variables(u, transformed_parameters = TRUE, generated_quantities = TRUE)
    sv_i <- as.numeric(unlist(cv[intersect(names(cv), names(sv))]))
    stopifnot(identical(sort(names(cv)), sort(names(sv))))
    dv <- max(dv, abs(sv_i - V[i, ]))
    dl <- max(dl, abs(fit$log_prob(u, jacobian = TRUE) - lp_fit[i]))
  }
  rows[[nm_case]] <- data.frame(model = nm_case, n_vars = ncol(V),
    names_match = identical(colnames(V), stan_names), max_abs_value_diff = dv, max_abs_lp_diff = dl,
    divergent = bf$brmscuda$n_divergent)
  rows[[nm_case]]$pass <- with(rows[[nm_case]], names_match && dv < 1e-8 && dl < 1e-6)
  if (!rows[[nm_case]]$names_match) {
    cat("  names differ:\n"); print(rbind(head(colnames(V), 40), head(stan_names, 40)))
  }
  print(rows[[nm_case]], row.names = FALSE)
}
R <- do.call(rbind, rows); rownames(R) <- NULL
cat("\n"); print(format(R, digits = 3), row.names = FALSE)
out_dir <- Sys.getenv("DENS_OUT", "."); saveRDS(R, file.path(out_dir, "brmsfit_vs_stan.rds"))
brmscuda:::.validation_report("brmsfit_vs_stan", R, all(R$pass), out_dir = out_dir,
  criteria = "names identical to brms/Stan; max |value diff| < 1e-8; max |lp__ diff| < 1e-6")
