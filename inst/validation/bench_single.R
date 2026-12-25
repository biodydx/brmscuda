# ==============================================================================
# bench_single.R -- one model, one dataset: brm_cuda() sampling vs CmdStan
#
# 4 chains, 1000 warmup + 1000 draws, compiled beforehand on both sides. CmdStan
# runs the chains on 4 cores. Times are wall clock around the sampling call.
# Usage: Rscript inst/validation/bench_single.R [out.rds] [regex]
#   with a regex, only matching models run and their rows are added to out.rds
# ==============================================================================
suppressMessages({library(brms); library(cmdstanr); library(posterior); library(brmscuda)})
a <- commandArgs(TRUE); out <- if (length(a)) a[1] else "bench_single.rds"
e1 <- function(cl) set_prior("exponential(1)", class = cl)
P0 <- function(...) c(prior(normal(0, 2), class = Intercept), prior(normal(0, 2), class = b), ...)
gdat <- function(n, G) { set.seed(1); u <- rnorm(G, 0, .7); v <- rnorm(G, 0, .4)
  d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), g = factor(rep_len(seq_len(G), n)))
  d$eta <- .3 + (.5 + v[d$g]) * d$x1 - .3 * d$x2 + u[d$g]
  d$y <- d$eta + rnorm(n, 0, .8); d$b <- rbinom(n, 1, plogis(d$eta))
  d$c <- rnbinom(n, mu = exp(d$eta), size = 3); d }
S <- list(
  "Bernoulli, 2 covariates (N=200)" = list(b ~ x1 + x2, bernoulli(), P0(), gdat(200, 10)),
  "Gaussian, (1 + x1 | g) (N=300, 15 groups)" = list(y ~ x1 + x2 + (1 + x1 | g), gaussian(), P0(e1("sigma"), e1("sd")), gdat(300, 15)),
  "Gaussian, (1 + x1 | g) (N=5000, 50 groups)" = list(y ~ x1 + x2 + (1 + x1 | g), gaussian(), P0(e1("sigma"), e1("sd")), gdat(5000, 50)),
  "Gaussian, (1 + x1 | g) (N=50000, 50 groups)" = list(y ~ x1 + x2 + (1 + x1 | g), gaussian(), P0(e1("sigma"), e1("sd")), gdat(50000, 50)),
  "Bernoulli, (1 + x1 | g) (N=5000, 50 groups)" = list(b ~ x1 + x2 + (1 + x1 | g), bernoulli(), P0(e1("sd")), gdat(5000, 50)),
  "Negative binomial, (1 | g) (N=5000, 50 groups)" = list(c ~ x1 + x2 + (1 | g), negbinomial(), P0(e1("sd")), gdat(5000, 50)))
# the small models of bench_allcore.R, one dataset each
src <- readLines(file.path("inst", "validation", "bench_allcore.R"))
env <- new.env()
eval(parse(text = src[grep("^P0 <-", src):(grep("^if \\(!is.null\\(only", src) - 1L)]), env)
for (nm in names(env$specs)[-1L]) { sp <- env$specs[[nm]]; set.seed(1); S[[nm]] <- list(sp[[2]], sp[[3]], sp[[4]], sp[[5]]()) }
skip <- "^(lp__|lprior|Cor|L_|r_|z_|zs_|zgp_|s_)"
rows <- list()
if (length(a) > 1) {
  if (file.exists(out)) { o <- readRDS(out); rows <- split(o, factor(o$model, levels = o$model)) }
  S <- S[grepl(a[2], names(S))]
}
for (nm in names(S)) {
  s <- S[[nm]]
  ir <- brmscuda_ir(s[[1]], s[[4]], family = s[[2]], prior = s[[3]])
  invisible(brmscuda_sample(ir, warmup = 20, draws = 20, quiet = TRUE))
  sm <- cmdstan_model(write_stan_file(stancode(s[[1]], s[[4]], family = s[[2]], prior = s[[3]])), quiet = TRUE)
  sd <- unclass(standata(s[[1]], s[[4]], family = s[[2]], prior = s[[3]]))
  tc <- system.time(fc <- sm$sample(sd, chains = 4, parallel_chains = 4, iter_warmup = 1000, iter_sampling = 1000,
    adapt_delta = .95, max_treedepth = 12, seed = 1, refresh = 0, show_messages = FALSE))[[3]]
  tg <- system.time(fg <- brmscuda_sample(ir, chains = 4, warmup = 1000, draws = 1000, adapt_delta = .95,
    max_treedepth = 12, seed = 1, quiet = TRUE))[[3]]
  # ESS of the same unconstrained-scale group: population-level and sd parameters
  ix <- unlist(lapply(ir$params, function(p) if (grepl("^(b|Intercept|sigma|shape|sd|sdgp|lscale|a$|k$|mu|theta)", p$name)) p$q_offset + seq_len(p$size)))
  eg <- min(vapply(ix, function(i) ess_bulk(matrix(fg$draws_q[, i], 1000, 4)), 0))
  x <- summarise_draws(fc$draws(), "ess_bulk"); ec <- min(x$ess_bulk[!grepl(skip, x$variable)], na.rm = TRUE)
  rows[[nm]] <- data.frame(model = nm, cpu_s = tc, gpu_s = tg, speedup = tc / tg, ess_cpu = ec, ess_gpu = eg,
                           ess_rate_ratio = (eg / tg) / (ec / tc), engine = fg$meta$engine)
  print(format(rows[[nm]], digits = 3))
  saveRDS(do.call(rbind, rows), out)
}
