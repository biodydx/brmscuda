# ==============================================================================
# run_family_links.R -- every supported family x link vs Stan's density
#
# For each pair: log density and gradient of the CPU reference and of the GPU at
# 30 random points against CmdStan's log_prob / grad_log_prob.
# Usage: Rscript inst/validation/run_family_links.R [k] [K] [regex] [outdir]
#   runs every K-th pair starting at k (default 0 1 = all) and writes w<k>.txt
#
# Known differences, all at points where one side has zero density:
#   discrete_weibull (all links but logit and probit), exgaussian inverse: Stan underflows
#     to -Inf where the engine still returns a finite value
#   inverse.gaussian identity/inverse: Stan accepts negative means, we do not
# brms' own code for the softit link does not compile ("/" instead of "./"
# between vectors); it is corrected here before the comparison.
# ==============================================================================
a <- c("-", commandArgs(TRUE))
k <- if (length(a) > 1) as.integer(a[2]) else 0L; K <- if (length(a) > 2) as.integer(a[3]) else 1L
only <- if (length(a) > 3) a[4] else ""; outdir <- if (length(a) > 4) a[5] else tempdir()
suppressMessages({library(brms); library(cmdstanr); library(brmscuda)})
L <- brmscuda:::.BRMSCUDA_FAMILY_LINKS
L <- L[!names(L) %in% c("cumulative","sratio","cratio","acat","categorical")]
G <- do.call(rbind, lapply(names(L), function(f) data.frame(f = f, l = L[[f]])))
G$id <- paste(G$f, G$l); if (nzchar(only)) G <- G[grepl(only, G$id), ]
G <- G[seq_len(nrow(G)) %% K == k, ]
out <- file.path(outdir, sprintf("w%d.txt", k)); dir.create(outdir, FALSE, TRUE)
say <- function(...) cat(sprintf(...), "\n", file = out, append = TRUE)
set.seed(11); N <- 40; x <- runif(N, -.4, .4); tr <- sample(3:9, N, TRUE)
unit <- plogis(rnorm(N, .2, .8)); pos <- rgamma(N, 3, 2) + .2; cnt <- rpois(N, 2)
for (i in seq_len(nrow(G))) { f <- G$f[i]; l <- G$l[i]; r <- try({
  y <- if (grepl("one_inf", f)) replace(unit, 1:6, c(0,1,0,1,0,1)) else if (f == "zero_inflated_beta") replace(unit, 1:6, 0) else
    if (f == "beta") unit else if (f == "bernoulli") rbinom(N, 1, .5) else if (grepl("binomial", f) && !grepl("neg", f)) rbinom(N, tr, .4) else
    if (grepl("pois|neg|geom|discrete", f)) cnt else if (f %in% c("hurdle_gamma","hurdle_lognormal","zero_inflated_asym_laplace")) replace(pos, 1:6, 0) else
    if (f == "von_mises") runif(N, -3, 3) else if (f == "gaussian" || f == "student" || f == "skew_normal") rnorm(N, .5, .5) else pos
  d <- data.frame(y = y, x = x, tr = tr)
  fo <- if (grepl("binomial", f) && !grepl("neg", f)) y | trials(tr) ~ x else y ~ x
  fam <- if (f %in% c("poisson","Gamma","gaussian")) brmsfamily(f, link = l) else brmsfamily(f, link = l)
  ir <- suppressWarnings(brmscuda_ir(fo, data = d, family = fam))
  Q <- matrix(runif(30 * ir$D, -1.5, 1.5), 30); Q[1:20, 1] <- Q[1:20, 1] * .3; Q[1:20, 2] <- if (l %in% c("identity","log","inverse","1/mu^2")) { if (l == "log") -abs(Q[1:20,2]) - .5 else if (grepl("inverse$|mu", l)) abs(Q[1:20,2]) + .5 else runif(20, .25, .75) } else Q[1:20,2]
  sf <- file.path(tempdir(), sprintf("m%d_%d.stan", k, i)); writeLines({ z <- strsplit(stancode(fo, d, fam), "\n", fixed = TRUE)[[1]]; v <- grep("^ *vector (inv_)?softit", z) + 1L; z[v] <- gsub(" / ", " ./ ", z[v], fixed = TRUE); z }, sf)
  m <- cmdstan_model(sf, compile_model_methods = TRUE, quiet = TRUE)
  ft <- suppressMessages(m$sample(standata(fo, d, fam), chains = 1, iter_warmup = 20, iter_sampling = 20, refresh = 0, show_messages = FALSE, show_exceptions = FALSE, seed = 1, init = .1))
  try(suppressMessages(ft$init_model_methods()), silent = TRUE)
  lp <- apply(Q, 1, function(q) tryCatch(suppressMessages(ft$log_prob(q)), error = function(e) -Inf))
  gr <- t(apply(Q, 1, function(q) tryCatch(suppressMessages(as.numeric(ft$grad_log_prob(q))), error = function(e) rep(NA_real_, ir$D))))
  lp[is.nan(lp)] <- -Inf
  for (dev in list(NULL, 0L)) {
    e <- brmscuda_eval_logp_grad(ir, Q, device = dev, quiet = TRUE); el <- e$lp; eg <- e$grad
    ok <- is.finite(lp) & is.finite(el)
    dl <- max(0, abs(el - lp)[ok] / pmax(1, abs(lp[ok]))); og <- ok & apply(is.finite(gr) | !is.finite(eg), 1, all)  # Stan's gradient can be NaN close to underflow
    dg <- max(0, (abs(eg - gr) / pmax(1, abs(gr)))[og, ])
    say("%s %-28s %-13s %s n=%d mism=%d dlp=%.1e dg=%.1e", if (dl < 1e-8 && dg < 1e-6 && sum(ok) > 5 && all(is.finite(lp) == is.finite(el))) "OK  " else "BAD ", f, l, if (is.null(dev)) "cpu" else "gpu", sum(ok), sum(is.finite(lp) != is.finite(el)), dl, dg)
  } }, silent = TRUE)
  if (inherits(r, "try-error")) say("ERR  %s %s: %s", f, l, substr(gsub("\n", " ", r), 1, 400)) }
say("DONE %d", k)
cat(readLines(out), sep = "\n")
