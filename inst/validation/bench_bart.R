# ==============================================================================
# BART: bart_cuda() against dbarts on every CPU core
#
# CPU side: one single-threaded dbarts::bart2() job per chain, handed out
# dynamically. More workers are not always faster (memory bandwidth), so every
# model is run with 1/4, 1/2 and all of the hardware threads, and the fastest
# counts. cpu_wall_s is the time for all jobs without starting the workers.
# cpu_ideal_s is stricter: the time of the bart2() calls themselves, summed and
# divided by the number of workers.
# GPU side: the full bart_cuda() call (packing, sampling, summaries, R-hat).
# Same datasets, trees, priors, chains and iterations on both sides.
#
# Usage: Rscript inst/validation/bench_bart.R [B] [B_cpu] [out.rds]
# Run it on an idle machine.
# ==============================================================================
suppressMessages(library(brmscuda))
a <- commandArgs(TRUE)
B <- if (length(a) > 0) as.integer(a[1]) else 1000L
B_cpu <- min(B, if (length(a) > 1) as.integer(a[2]) else 100L)
out <- if (length(a) > 2) a[3] else "bench_bart.rds"
chains <- 4L; warmup <- 500L; draws <- 500L
cores <- parallel::detectCores()
devs <- cuda_devices(); print(devs)

# Friedman (1991): five of ten predictors matter
friedman <- function(n, binary) {
  x <- matrix(runif(n * 10), n)
  f <- 10 * sin(pi * x[, 1] * x[, 2]) + 20 * (x[, 3] - .5)^2 + 10 * x[, 4] + 5 * x[, 5]
  p <- pnorm((f - 14) / 5)
  data.frame(y = if (binary) rbinom(n, 1, p) else f + rnorm(n), x, truth = if (binary) p else f)
}
fm <- reformulate(paste0("X", 1:10), "y")
specs <- list(
  list("Gaussian, 200 trees (N=200)", 200L, 200L, FALSE),
  list("Gaussian, 200 trees (N=500)", 500L, 200L, FALSE),
  list("Gaussian, 50 trees (N=500)", 500L, 50L, FALSE),
  list("Binary (probit), 200 trees (N=500)", 500L, 200L, TRUE),
  list("Gaussian, 200 trees (N=2000)", 2000L, 200L, FALSE))

cl <- NULL
for (i in 1:20) {  # the port may be taken
  cl <- tryCatch(parallel::makePSOCKcluster(cores, port = 20000L + sample.int(9000L, 1L)), error = function(e) NULL)
  if (!is.null(cl)) break
}
invisible(parallel::clusterEvalQ(cl, library(dbarts)))
res <- list()
for (s in specs) {
  n <- s[[2L]]; m <- s[[3L]]; bin <- s[[4L]]
  set.seed(1)
  dl <- lapply(seq_len(B), function(b) friedman(n, bin))
  fam <- if (bin) brms::bernoulli("probit") else gaussian()
  gpu <- function(devices) {
    t <- system.time(r <- bart_cuda(fm, dl, family = fam, ntree = m, chains = chains, iter = warmup + draws,
                                    warmup = warmup, seeds = 1L, devices = devices))[[3L]]
    list(t = t, r = r)
  }
  invisible(bart_cuda(fm, dl[1:2], family = fam, ntree = m, iter = 20))  # compile
  g0 <- gpu(devs$device_id[which.max(devs$suggested_weight)]); ga <- gpu(NULL)
  jobs <- rep(seq_len(B_cpu), each = chains)
  parallel::clusterExport(cl, c("dl", "jobs", "m", "warmup", "draws"), envir = environment())
  one <- function(i) {
    d <- dl[[jobs[i]]]
    x <- as.matrix(d[paste0("X", 1:10)])
    t <- system.time(b <- dbarts::bart2(x, d$y, n.trees = m, k = 2, n.samples = draws, n.burn = warmup,
                                        n.chains = 1L, n.threads = 1L, verbose = FALSE))[[3L]]
    f <- b$yhat.train
    if (all(d$y %in% 0:1)) f <- pnorm(f)
    dim(f) <- c(length(f) / nrow(d), nrow(d))
    list(t = t, m = colMeans(f), sigma = if (is.null(b$sigma)) NA else mean(b$sigma))
  }
  runs <- lapply(unique(pmax(1L, c(cores %/% 4L, cores %/% 2L, cores))), function(k) {
    w <- system.time(z <- parallel::clusterApplyLB(cl[seq_len(k)], seq_along(jobs), one))[[3L]]
    list(k = k, z = z, wall = w * B / B_cpu, ideal = sum(vapply(z, `[[`, 0, "t")) / k * B / B_cpu)
  })
  best <- runs[[which.min(vapply(runs, `[[`, 0, "ideal"))]]
  z <- best$z; ideal <- best$ideal; wall <- min(vapply(runs, `[[`, 0, "wall"))
  rm_ <- function(fit) mean(vapply(seq_len(B_cpu), function(b) sqrt(mean((fit(b) - dl[[b]]$truth)^2)), 0))
  cpu_fit <- function(b) rowMeans(vapply(which(jobs == b), function(i) z[[i]]$m, numeric(n)))
  gpu_fit <- function(b) ga$r$fitted[[b]]$epred_mean
  r <- data.frame(model = s[[1L]], B = B, cpu_workers = best$k, cpu_wall_s = wall, cpu_ideal_s = ideal, gpu0_s = g0$t, gpu_all_s = ga$t,
    speedup_gpu0_vs_ideal = ideal / g0$t, speedup_all_vs_ideal = ideal / ga$t, speedup_all_vs_wall = wall / ga$t,
    rmse_cpu = rm_(cpu_fit), rmse_gpu = rm_(gpu_fit),
    sigma_cpu = mean(vapply(z, `[[`, 0, "sigma")), sigma_gpu = if (bin) NA else mean(ga$r$sigma[, seq_len(B_cpu)]))
  print(r, digits = 3)
  res[[length(res) + 1L]] <- r
}
parallel::stopCluster(cl)
res <- do.call(rbind, res)
saveRDS(list(results = res, devices = devs, cores = cores, date = Sys.time()), out)
