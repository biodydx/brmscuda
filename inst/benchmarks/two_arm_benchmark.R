# ==============================================================================
# two_arm_benchmark.R
# Throughput of the README's two-arm trial model: brmscuda vs brms + CmdStan.
#
# Both sides fit the same model, priors and MCMC settings (chains, warmup, iter,
# adapt_delta, max_treedepth). The CPU side uses the whole machine: a PSOCK cluster
# of BENCH_WORKERS workers (default: physical cores), each fitting whole trials with
# its chains in sequence, reusing one compiled model. Reported: wall seconds per
# trial for each side, their ratio, and settings, hardware and versions (CSV + JSON).
#
# Environment variables:
#   BENCH_GPU_TRIALS (1000)  trials fitted by brmscuda (one brm_cuda_batch call, no loop)
#   BENCH_CPU_TRIALS (96)    trials fitted by brms (a subset; throughput is per trial)
#   BENCH_WORKERS            CPU workers (default parallel::detectCores(logical = FALSE))
#   BENCH_CHAINS (4), BENCH_WARMUP (500), BENCH_ITER (1500)
#   BENCH_PRECISION (mixed)  brmscuda fp32_gemv
#   BENCH_DEVICES            unset: the fastest GPU only; "all": every GPU
#   VAL_OUT (.)              output directory
# The first brmscuda call compiles the CUDA kernel; it is warmed up before timing.
# ==============================================================================
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
options(brmscuda.verbose = FALSE)
env_int <- function(k, d) as.integer(Sys.getenv(k, d))
# Set BENCH_DEVICES=both to time one GPU and then a warmed multi-GPU split.
n_gpu <- env_int("BENCH_GPU_TRIALS", "1000"); n_cpu <- env_int("BENCH_CPU_TRIALS", "96")
workers <- env_int("BENCH_WORKERS", as.character(parallel::detectCores(logical = FALSE)))
chains <- env_int("BENCH_CHAINS", "4"); warmup <- env_int("BENCH_WARMUP", "500"); iter <- env_int("BENCH_ITER", "1500")
precision <- Sys.getenv("BENCH_PRECISION", "mixed")
devices <- if (Sys.getenv("BENCH_DEVICES", "") == "all") "all" else NULL
out_dir <- Sys.getenv("VAL_OUT", ".")
pri <- c(prior(normal(0, 2.5), class = Intercept), prior(normal(0, 2.5), class = b))

set.seed(1)
n_sim <- max(n_gpu, n_cpu)
sims <- data.frame(trial = rep(seq_len(n_sim), each = 200), arm = rep(rep(0:1, each = 100), n_sim))
sims$y <- rbinom(nrow(sims), 1, ifelse(sims$arm == 1, 0.45, 0.25))
trials <- unname(split(sims[c("arm", "y")], sims$trial))

# ---- GPU ----------------------------------------------------------------------
# Warm-up: same family and options as the timed call, so the timed call reuses the compiled kernel.
invisible(brm_cuda_batch(y ~ arm, trials[1:2], family = bernoulli(), prior = pri, chains = chains,
                         warmup = 100, iter = 200, fp32_gemv = precision))
# Default: the single fastest GPU. BENCH_DEVICES=all uses every GPU (timed after one
# untimed batch, so the split uses each GPU's measured speed).
gpu_run <- function() {
  t0 <- Sys.time()
  g <- brm_cuda_batch(y ~ arm, data_list = trials[seq_len(n_gpu)], family = bernoulli(), prior = pri,
                      newdata_list = data.frame(arm = 0:1), chains = chains, warmup = warmup, iter = iter,
                      adapt_delta = 0.95, max_treedepth = 12, devices = devices,
                      fp32_gemv = precision, return_weights = TRUE)
  list(g = g, secs = as.numeric(Sys.time() - t0, units = "secs"))
}
both <- identical(Sys.getenv("BENCH_DEVICES"), "both")
if (identical(devices, "all")) invisible(gpu_run())
run <- gpu_run()
g <- run$g
gpu_secs <- run$secs
gpu_label <- if (identical(devices, "all")) paste(nrow(cuda_devices()), "GPUs") else
  cuda_devices()$name[cuda_devices()$device_id == brmscuda:::.resolve_devices(NULL, cuda_devices())]
gpu_pr <- colMeans(g$weights[, "b_arm", , drop = FALSE] > 0, dims = 2)
if (both) {
  stopifnot(nrow(cuda_devices()) >= 2)
  devices <- "all"
  invisible(gpu_run())
  multi <- gpu_run()
  stopifnot(all(multi$g$gpu_ms > 0), identical(g$weights, multi$g$weights),
            identical(g$predictions, multi$g$predictions))
}

# ---- CPU ----------------------------------------------------------------------
# brms has no batch interface: the baseline is one brms fit per trial, spread over a
# cluster of workers so that every core is busy.
t_compile <- Sys.time()
tmpl <- brm(y ~ arm, data = trials[[1]], family = bernoulli(), prior = pri, chains = 0,
            backend = "cmdstanr", silent = 2, refresh = 0)
compile_secs <- as.numeric(Sys.time() - t_compile, units = "secs")
cl <- parallel::makePSOCKcluster(workers)

invisible(parallel::clusterEvalQ(cl, suppressPackageStartupMessages(library(brms))))
parallel::clusterExport(cl, c("tmpl", "chains", "warmup", "iter"), envir = environment())
t0 <- Sys.time()
cpu_pr <- unlist(parallel::parLapplyLB(cl, trials[seq_len(n_cpu)], function(d) {
  f <- update(tmpl, newdata = d, recompile = FALSE, chains = chains, cores = 1, warmup = warmup,
              iter = iter, refresh = 0, silent = 2, seed = 1,
              control = list(adapt_delta = 0.95, max_treedepth = 12))
  mean(as.matrix(f, variable = "b_arm") > 0)
}))
cpu_secs <- as.numeric(Sys.time() - t0, units = "secs")
parallel::stopCluster(cl)
stopifnot(length(cpu_pr) == n_cpu, all(is.finite(cpu_pr)), all(is.finite(gpu_pr)))

common <- seq_len(min(n_gpu, n_cpu))
res <- data.frame(
  side = c("brmscuda", "brms_cmdstan"),
  trials = c(n_gpu, n_cpu),
  wall_secs = c(gpu_secs, cpu_secs),
  secs_per_trial = c(gpu_secs / n_gpu, cpu_secs / n_cpu),
  parallelism = c(gpu_label, paste(workers, "CPU workers x 1 core")),
  mean_pr_benefit_common_trials = c(mean(gpu_pr[common]), mean(cpu_pr[common])))
res$speedup_vs_cpu <- res$secs_per_trial[2] / res$secs_per_trial
if (both) {
  row <- res[1, ]
  row$parallelism <- paste(cuda_devices()$name, collapse = " + ")
  row$wall_secs <- multi$secs
  row$secs_per_trial <- multi$secs / n_gpu
  row$speedup_vs_cpu <- res$secs_per_trial[2] / row$secs_per_trial
  res <- rbind(res, row)
}
cpu_name <- tryCatch(if (.Platform$OS.type == "windows")
  trimws(system2("powershell", c("-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"), stdout = TRUE)[1])
  else sub(".*: ", "", grep("model name", readLines("/proc/cpuinfo"), value = TRUE)[1]), error = function(e) NA)
print(res, row.names = FALSE, digits = 4)
brmscuda:::.validation_report("two_arm_benchmark", res, TRUE, out_dir = out_dir,
  criteria = "benchmark (no pass criterion)",
  extra = list(settings = list(chains = chains, warmup = warmup, iter = iter, precision = precision,
                               adapt_delta = 0.95, max_treedepth = 12,
                               stan_compile_secs_excluded = compile_secs),
               cpu = cpu_name, cpu_logical_cores = parallel::detectCores()))
