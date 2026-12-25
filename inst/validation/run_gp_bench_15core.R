# ==============================================================================
# run_gp_bench_15core.R -- True 15-core CmdStan vs Dual-GPU HSGP Benchmark
#
# Compares true 15-core CmdStan 2.38 (5 concurrent datasets x 3 chains = 15 CPU
# cores saturated, warm-compiled) against:
#   - v0.2.0 general (2-GPU, fp64)
#   - v0.2.0 general (2-GPU, fp32_gemv = TRUE, packed [phi_col | phi_row])
#   - v0.1.0 legacy  (2-GPU, fp32_gemv = TRUE)
# on:
#   A. 2D Bernoulli HSGP gp(x1, x2, k = 12, c = 1.5), N = 200, M = 144, D = 147
#   B. 1D Gaussian  HSGP gp(x,      k = 10, c = 1.25), N = 200, M = 10,  D = 13
# at B = 100 datasets (3 chains x 600 warmup / 600 draws).
# ==============================================================================

suppressMessages({
  library(brms)
  library(cmdstanr)
  library(parallel)
})

fa <- grep("^--file=", commandArgs(FALSE), value = TRUE)
pkg_root <- normalizePath(file.path(dirname(sub("^--file=", "", fa[[1L]])), "..", ".."))
pkgload::load_all(pkg_root, quiet = TRUE)

devs <- cuda_devices()
print(devs)
dev_ids <- devs$device_id
dev_wts <- devs$suggested_weight

make_2d_bern <- function(seed, N = 200L) {
  set.seed(seed)
  x1 <- runif(N, -2, 2); x2 <- runif(N, -2, 2)
  y <- rbinom(N, 1, plogis(-0.4 + 1.1 * sin(x1) * cos(x2)))
  data.frame(y = y, x1 = x1, x2 = x2)
}

make_1d_gauss <- function(seed, N = 200L) {
  set.seed(seed)
  x <- runif(N, -2, 2)
  y <- sin(1.5 * x) + rnorm(N, 0, 0.4)
  data.frame(y = y, x = x)
}

make_smooth_gauss <- function(seed, N = 200L) {
  set.seed(seed)
  x <- seq(-2, 2, length.out = N)
  y <- sin(1.5 * x) + rnorm(N, 0, 0.4)
  data.frame(y = y, x = x)
}

make_bern_fe <- function(seed, N = 200L) {
  set.seed(seed)
  x1 <- rnorm(N); x2 <- rnorm(N)
  y <- rbinom(N, 1, plogis(0.3 + 0.8 * x1 - 0.5 * x2))
  data.frame(y = y, x1 = x1, x2 = x2)
}

workloads <- list(
  hsgp_2d_bern = list(
    label = "2D Bernoulli HSGP gp(x1, x2, k=12, c=1.5) (N=200, M=144, D=147)",
    formula = bf(y ~ gp(x1, x2, k = 12, c = 1.5, cov = "exp_quad")),
    family = bernoulli(),
    prior = c(
      prior(normal(0, 1.5), class = Intercept),
      prior(student_t(3, 0, 2.5), class = sdgp),
      prior(lognormal(log(0.5), 0.5), class = lscale, coef = gpx1x2)
    ),
    data_fn = make_2d_bern,
    cpu_vars = c("Intercept", "sdgp_1", "lscale_1"),
    B_cpu = 15L,  # 3 full waves of 5 concurrent datasets x 3 chains = 15 cores
    B_gpu = 100L
  ),
  hsgp_1d_gauss = list(
    label = "1D Gaussian HSGP gp(x, k=10, c=1.25) (N=200, M=10, D=13)",
    formula = bf(y ~ gp(x, k = 10, c = 1.25, cov = "exp_quad")),
    family = gaussian(),
    prior = c(
      prior(normal(0, 2), class = Intercept),
      prior(exponential(1), class = sigma),
      prior(student_t(3, 0, 2.5), class = sdgp),
      prior(lognormal(log(0.6), 0.5), class = lscale, coef = gpx)
    ),
    data_fn = make_1d_gauss,
    cpu_vars = c("Intercept", "sigma", "sdgp_1", "lscale_1"),
    B_cpu = 20L,  # 4 full waves of 5 concurrent datasets x 3 chains = 15 cores
    B_gpu = 100L
  ),
  smooth_gauss = list(
    label = "Smooth Gaussian s(x, k=6) (N=200, D=8)",
    formula = bf(y ~ s(x, k = 6)),
    family = gaussian(),
    prior = c(
      prior(normal(0, 2), class = Intercept),
      prior(exponential(1), class = sigma),
      prior(student_t(3, 0, 2.5), class = sds)
    ),
    data_fn = make_smooth_gauss,
    cpu_vars = c("Intercept", "sigma"),
    B_cpu = 25L,
    B_gpu = 100L
  ),
  bern_fe = list(
    label = "Bernoulli FE y ~ 1 + x1 + x2 (N=200, D=3)",
    formula = bf(y ~ 1 + x1 + x2),
    family = bernoulli(),
    prior = c(
      prior(normal(0, 2), class = Intercept),
      prior(normal(0, 2), class = b)
    ),
    data_fn = make_bern_fe,
    cpu_vars = c("Intercept", "b"),
    B_cpu = 25L,
    B_gpu = 100L
  )
)

chains <- 3L; warmup <- 600L; iter <- 1200L
stan_dir <- file.path(pkg_root, "dev", "logs", "bench_gp15_stan")
dir.create(stan_dir, showWarnings = FALSE, recursive = TRUE)

rows <- list()

for (wname in names(workloads)) {
  w <- workloads[[wname]]
  cat("\n====================================================================\n")
  cat("Workload:", w$label, "\n")
  cat("====================================================================\n")
  flush.console()

  d_list <- lapply(seq_len(w$B_gpu), function(b) w$data_fn(2000L + b))

  # 1. Warm-compile CmdStan model ONCE
  sc <- brms::make_stancode(w$formula, data = d_list[[1L]], family = w$family, prior = w$prior)
  sf <- file.path(stan_dir, paste0(wname, ".stan"))
  writeLines(sc, sf)
  mod <- cmdstanr::cmdstan_model(sf, dir = stan_dir, quiet = TRUE)

  # Pre-build standata for B_cpu datasets
  sd_cpu <- lapply(seq_len(w$B_cpu), function(b) {
    unclass(brms::make_standata(w$formula, data = d_list[[b]], family = w$family, prior = w$prior))
  })

  # 15-core CmdStan: 5 parallel datasets x 3 parallel_chains = 15 CPU cores saturated
  cat(sprintf("Running 15-core CmdStan (B=%d = %d waves x 5 datasets x 3 chains)...\n",
              w$B_cpu, w$B_cpu / 5L))
  flush.console()
  t0 <- Sys.time()
  cpu_out <- parallel::mclapply(seq_len(w$B_cpu), function(b) {
    out_dir <- tempfile(paste0("stan_", wname, "_", b, "_"))
    dir.create(out_dir, showWarnings = FALSE)
    on.exit(unlink(out_dir, recursive = TRUE), add = TRUE)
    fit <- mod$sample(
      data = sd_cpu[[b]],
      chains = chains, parallel_chains = chains,
      iter_warmup = warmup, iter_sampling = iter - warmup,
      adapt_delta = 0.95, max_treedepth = 12L,
      seed = 1000L + b, output_dir = out_dir,
      refresh = 0, show_messages = FALSE, show_exceptions = FALSE
    )
    sm <- fit$summary(variables = w$cpu_vars)
    list(rhat = max(sm$rhat, na.rm = TRUE),
         div = sum(fit$diagnostic_summary(quiet = TRUE)$num_divergent))
  }, mc.cores = 5L)
  t_cpu_meas <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  t_cpu_100 <- t_cpu_meas * (w$B_gpu / w$B_cpu)
  cpu_rhat <- max(vapply(cpu_out, function(x) x$rhat, numeric(1)), na.rm = TRUE)
  cat(sprintf("  15-core CmdStan: B=%d in %.2fs -> B=%d est = %.2fs (max R-hat=%.4f)\n",
              w$B_cpu, t_cpu_meas, w$B_gpu, t_cpu_100, cpu_rhat))
  flush.console()

  # 2. Warm-compile GPU engines (general fp64, general fp32, legacy fp32)
  cat("Warming GPU binaries (general fp64, general fp32, legacy fp32)...\n")
  flush.console()
  ir64 <- brmscuda_ir(w$formula, d_list[[1L]], family = w$family, prior = w$prior, fp32_gemv = FALSE)
  ir32 <- brmscuda_ir(w$formula, d_list[[1L]], family = w$family, prior = w$prior, fp32_gemv = TRUE)
  brmscuda:::.brmscuda_compile_engine(ir64, force = FALSE, quiet = TRUE)
  brmscuda:::.brmscuda_compile_engine(ir32, force = FALSE, quiet = TRUE)
  brmscuda_compile(force = FALSE, quiet = TRUE)

  # 3. Run GPU benchmarks (B = 100, 1-GPU and 2-GPU)
  run_gpu <- function(label_tag, engine, fp32, use_devs = dev_ids, use_wts = dev_wts,
                      dl_use = d_list, cpu_ref = t_cpu_100) {
    t1 <- Sys.time()
    res <- brm_cuda_batch(
      w$formula, data_list = dl_use, family = w$family, prior = w$prior,
      chains = chains, warmup = warmup, iter = iter,
      adapt_delta = 0.95, max_treedepth = 12L,
      fp32_gemv = fp32, seeds = 1000L,
      devices = use_devs, device_weights = use_wts,
      engine = engine
    )
    wall <- as.numeric(difftime(Sys.time(), t1, units = "secs"))
    kern <- if (!is.null(res$gpu_ms)) max(res$gpu_ms) / 1000 else NA_real_
    mr <- if (!is.null(res$diagnostics$max_rhat)) max(res$diagnostics$max_rhat, na.rm = TRUE) else NA_real_
    nd <- if (!is.null(res$diagnostics$n_divergent)) sum(res$diagnostics$n_divergent, na.rm = TRUE) else NA_integer_
    cat(sprintf("  %-28s: wall = %6.2fs (kernel = %6.2fs) | vs 15-core CPU = %5.2fx (kern %5.2fx) | max R-hat = %.4f, div = %d\n",
                label_tag, wall, kern, cpu_ref / wall, cpu_ref / kern, mr, nd))
    flush.console()
    list(workload = w$label, mode = label_tag, cpu15_s = cpu_ref,
         wall_s = wall, kern_s = kern, wall_x = cpu_ref / wall,
         kern_x = cpu_ref / kern, max_rhat = mr, n_div = nd)
  }

  rows[[length(rows) + 1L]] <- run_gpu("v0.2.0 general (1-GPU, fp32)", "general", TRUE,  dev_ids[1L], 1.0)
  rows[[length(rows) + 1L]] <- run_gpu("v0.1.0 legacy  (1-GPU, fp32)", "legacy",  TRUE,  dev_ids[1L], 1.0)
  rows[[length(rows) + 1L]] <- run_gpu("v0.2.0 general (2-GPU, fp64)", "general", FALSE, dev_ids, dev_wts)
  rows[[length(rows) + 1L]] <- run_gpu("v0.2.0 general (2-GPU, fp32)", "general", TRUE,  dev_ids, dev_wts)
  rows[[length(rows) + 1L]] <- run_gpu("v0.1.0 legacy  (2-GPU, fp32)", "legacy",  TRUE,  dev_ids, dev_wts)

  # High-batch throughput check on 2D Bern HSGP (B = 500)
  if (identical(wname, "hsgp_2d_bern")) {
    cat("Running B=500 high-batch 2D Bern HSGP comparison (2-GPU)...\n")
    flush.console()
    d_list500 <- lapply(seq_len(500L), function(b) w$data_fn(5000L + b))
    t_cpu_500 <- t_cpu_meas * (500 / w$B_cpu)
    r_g500 <- run_gpu("v0.2.0 general (2-GPU, fp32, B=500)", "general", TRUE, dev_ids, dev_wts, d_list500, t_cpu_500)
    r_g500$workload <- "2D Bernoulli HSGP (B=500, N=200, M=144, D=147)"
    rows[[length(rows) + 1L]] <- r_g500
    r_l500 <- run_gpu("v0.1.0 legacy  (2-GPU, fp32, B=500)", "legacy", TRUE, dev_ids, dev_wts, d_list500, t_cpu_500)
    r_l500$workload <- "2D Bernoulli HSGP (B=500, N=200, M=144, D=147)"
    rows[[length(rows) + 1L]] <- r_l500
  }
}

# Write dev/BENCHMARKS_GP.md
md <- c(
  "# brmscuda 0.2.0 Benchmark: 15-Core CmdStan vs v0.2.0 General vs v0.1.0 Legacy",
  "",
  sprintf("Generated: %s UTC by `inst/validation/run_gp_bench_15core.R`.", format(Sys.time(), "%Y-%m-%d %H:%M:%S", tz = "UTC")),
  "",
  "- **CPU baseline:** 15-core `cmdstanr` (CmdStan 2.38, warm-compiled, 5 concurrent datasets x 3 `parallel_chains` = 15 CPU cores saturated, scaled to `B`).",
  sprintf("- **GPUs:** %s (weights: %s).",
          paste(sprintf("dev %d: %s (sm_%s)", devs$device_id, devs$name, gsub("\\.", "", devs$sm_arch)), collapse = " + "),
          paste(round(dev_wts, 3), collapse = ", ")),
  "- **Sampling:** `B = 100` independent datasets (plus `B = 500` on 2D HSGP), `3 chains x 600 warmup / 600 draws`, `adapt_delta = 0.95`, `max_treedepth = 12`.",
  "",
  "| Workload | Backend | 15-Core CPU est (s) | GPU Wall (s) | GPU Kernel (s) | Wall Speedup vs 15-Core | Kernel Speedup vs 15-Core | Max R-hat |",
  "|---|---|---:|---:|---:|---:|---:|---:|"
)
for (r in rows) {
  md <- c(md, sprintf("| %s | %s | %.1f | %.2f | %.2f | **%.2fx** | **%.2fx** | %.4f |",
                      r$workload, r$mode, r$cpu15_s, r$wall_s, r$kern_s, r$wall_x, r$kern_x, r$max_rhat))
}
out_md <- file.path(pkg_root, "dev", "BENCHMARKS_GP.md")
writeLines(md, out_md)
cat("\nWrote:", out_md, "\n")
