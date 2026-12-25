# ==============================================================================
# run_zoo_gpu.R - every zoo model on the installed GPU (NVIDIA or AMD).
#
# Per model: log density and gradient on the GPU (double precision, and the
# package's own choice) against the CPU reference at 12 random points, then one
# sampler run. The posterior summaries of two machines can be compared:
#
#   Rscript run_zoo_gpu.R <zoo dir> <out.rds> [--shard k/K] [--models a,b] [--device d] [--arch 86]
#   Rscript run_zoo_gpu.R --compare <a.rds,...> <b.rds,...>
# ==============================================================================
ca <- commandArgs(TRUE)
arg <- function(k, d) { i <- match(k, ca); if (is.na(i)) d else ca[[i + 1L]] }

if (identical(ca[1L], "--compare")) {
  rd <- function(x) do.call(c, lapply(strsplit(x, ",")[[1L]], readRDS))
  a <- rd(ca[2L]); b <- rd(ca[3L]); n <- 0L; Z <- numeric()
  for (m in intersect(names(a), names(b))) {
    x <- a[[m]]$post; y <- b[[m]]$post
    if (is.null(x) || is.null(y)) next
    z <- (x$mean - y$mean) / sqrt(x$se^2 + y$se^2)
    r <- log(x$sd / y$sd); z <- z[is.finite(z)]; n <- n + 1L; Z <- c(Z, z)
    if (max(abs(z)) > 4 || max(abs(r), na.rm = TRUE) > .35)
      cat(sprintf("%-38s max|z| %.1f  max sd ratio %.2f  rhat %.3f %.3f  divergent %.3f %.3f\n", m, max(abs(z)), exp(max(abs(r), na.rm = TRUE)), x$rhat, y$rhat, x$div, y$div))
  }
  if (n == 0L) stop("the two files have no model with posterior summaries in common", call. = FALSE)
  cat(sprintf("%d models, %d parameters: sd of z %.3f, share beyond 3: %.4f (0.0027 expected)\n", n, length(Z), sd(Z), mean(abs(Z) > 3)))
  quit(status = 0L)
}

suppressPackageStartupMessages({ library(brmscuda); library(brms) })
source(file.path(ca[1L], "zoo_load.R"))
sh <- .gate_shard(ca); zoo <- sh$pick(.zoo_load_all(ca[1L]))
only <- arg("--models", ""); if (nzchar(only)) zoo <- Filter(function(m) m$name %in% strsplit(only, ",")[[1L]], zoo)
dev <- as.integer(arg("--device", "0")); out <- list()
if (nzchar(arg("--arch", ""))) options(brmscuda.sm_archs = arg("--arch", ""))  # e.g. 86: build for one card only
q_ <- function(e) suppressWarnings(suppressMessages(e))
rel <- function(a, b, ok) {
  f <- ok & is.finite(b$lp)
  c(lp = max(abs(a$lp - b$lp)[ok] / pmax(1, abs(a$lp[ok]))), grad = max(abs(a$grad - b$grad)[ok, ] / pmax(1, abs(a$grad[ok, ]))), lost = sum(ok) - sum(f))
}
for (m in zoo) {
  t0 <- proc.time()[[3L]]; r <- list(name = m$name)
  r$error <- tryCatch({
    ir <- q_(brmscuda_ir(m$formula, m$data_fn(1L, m$N_default), family = m$family, prior = m$prior))
    set.seed(42); Q <- matrix(runif(12L * ir$D, -1, 1), 12L)
    ref <- q_(brmscuda_eval_logp_grad(ir, Q, quiet = TRUE))
    ok <- is.finite(ref$lp) & apply(is.finite(ref$grad), 1L, all)
    r$n_ok <- sum(ok)
    for (p in c("double", "auto")) r[[p]] <- rel(ref, q_(brmscuda_eval_logp_grad(ir, Q, device = dev, quiet = TRUE, precision = p)), ok)
    s <- q_(brmscuda_sample(ir, chains = 8L, warmup = 1000L, draws = 1000L, seed = 11L, quiet = TRUE, device = dev, precision = "auto"))
    d <- posterior::as_draws_array(s$draws); sm <- posterior::summarise_draws(d, "mean", "sd", "rhat", se = posterior::mcse_mean)
    r$engine <- s$meta$engine
    r$post <- list(mean = sm$mean, sd = sm$sd, se = sm$se, rhat = max(sm$rhat, na.rm = TRUE), div = mean(s$divergent), lf = mean(s$n_leapfrog))
    NULL
  }, error = function(e) substr(gsub("\n", " ", conditionMessage(e)), 1L, 300L))
  out[[m$name]] <- r
  cat(sprintf("%-38s %s  %.0f s\n", m$name, if (!is.null(r$error)) paste("ERROR", r$error) else
    sprintf("ok %2d  double lp %.0e grad %.0e lost %d | auto lp %.0e grad %.0e lost %d | rhat %.3f div %.3f lf %.0f | %s", r$n_ok, r$double[1L], r$double[2L], as.integer(r$double[3L]),
            r$auto[1L], r$auto[2L], as.integer(r$auto[3L]), r$post$rhat, r$post$div, r$post$lf, r$engine), proc.time()[[3L]] - t0))
}
saveRDS(out, ca[2L])
