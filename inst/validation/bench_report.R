# ==============================================================================
# bench_report.R -- write dev/BENCHMARKS.md from saved benchmark results
# Usage: Rscript inst/validation/bench_report.R single.rds bart.rds allcore.rds [more_allcore.rds ...]
#   later all-core files replace rows of earlier ones
# ==============================================================================
a <- commandArgs(TRUE)
s <- readRDS(a[1]); bt <- readRDS(a[2])$results; L <- lapply(a[-(1:2)], readRDS)
x <- L[[1]]$rows
for (l in L[-1]) { m <- match(l$rows$model, x$model); x[m[!is.na(m)], ] <- l$rows[!is.na(m), ]; x <- rbind(x, l$rows[is.na(m), ]) }
dv <- L[[1]]$devices
f <- function(v) trimws(formatC(signif(v, 3), format = "fg", digits = 3, big.mark = ","))
x$model <- gsub("|", "\\|", x$model, fixed = TRUE); s$model <- gsub("|", "\\|", s$model, fixed = TRUE)
f1 <- function(v) ifelse(v >= 20, sprintf("%.0f", v), sprintf("%.1f", v))
r <- function(...) paste0("| ", paste(..., sep = " | "), " |")
gp <- grep("^gpu[0-9]+_s$", names(x), value = TRUE)
out <- c("# Benchmarks", "",
  sprintf("Written by `inst/validation/bench_report.R` on %s from the results of `bench_allcore.R` and `bench_single.R`.", format(Sys.Date())), "",
  sprintf("- GPUs: %s. Device numbers are CUDA's; `nvidia-smi` may list them in another order.", paste(sprintf("CUDA %d = %s (%d SMs)", dv$device_id, sub("NVIDIA GeForce ", "", dv$name), dv$sm_count), collapse = ", ")),
  sprintf("- CPU: %d logical cores, CmdStan %s (default compiler flags, no `-march=native`), one chain per worker. Every model runs with one worker per logical core and with half as many; the faster setup counts.", L[[1]]$cores, "2.38.0"),
  "- `brm_cuda_batch()` with the default `precision = \"auto\"`, models compiled beforehand on both sides.", "",
  "## Many datasets", "",
  sprintf("%d datasets, %d chains with %d warmup and %d sampling iterations, `adapt_delta = %g`. The CPU fits %s of the datasets and its time is scaled up. All datasets of the GP models have the same x values.", x$B[1], L[[1]]$chains, L[[1]]$warmup, L[[1]]$draws, L[[1]]$adapt_delta, paste(unique(range(vapply(L, function(z) as.numeric(z$B_cpu), 0))), collapse = " to ")), "",
  "- *CPU wall*: running every chain, on all cores. Reading results and preparing data are not counted.",
  "- *CPU ideal*: the sampling time CmdStan itself reports, spread perfectly over all workers, with no process start-up. If chains get stuck, the median chain stands for all of them.",
  "- *GPU*: the whole `brm_cuda_batch()` call, including data preparation and R-hat.",
  "- The speedup is CPU ideal over GPU, the comparison that is least favourable to the GPU.", "",
  r("Model", "CPU wall (s)", "CPU ideal (s)", paste("GPU", sub("gpu([0-9]+)_s", "\\1", gp), "(s)", collapse = " | "), "Both GPUs (s)", "Speedup, GPU 0", "Speedup, both", "Median min ESS CPU / GPU"),
  paste0("|---|", strrep("---:|", 6 + length(gp))),
  vapply(seq_len(nrow(x)), function(i) r(x$model[i], f(x$cpu_s[i]), f(x$cpu_ideal_s[i]), paste(f(unlist(x[i, gp])), collapse = " | "), f(x$all_gpus_s[i]),
    paste0(f1(x$cpu_ideal_s[i] / x[[gp[1]]][i]), "x"), paste0("**", f1(x$speedup_all_vs_ideal[i]), "x**"), paste(f(x$ess_cpu[i]), "/", f(x$ess_gpu[i]))), ""), "",
  "Datasets with R-hat above 1.05 (CPU / GPU):", "",
  {b <- which(x$bad_cpu > 0 | x$bad_gpu > 0); if (length(b)) sprintf("- %s: %.1f%% / %.1f%%", x$model[b], 100 * x$bad_cpu[b], 100 * x$bad_gpu[b]) else "- none"},
  if (any(grepl("^Poisson, HSGP", x$model))) c("", "These are fractions of the few datasets that the CPU also fits. On 500 other datasets of each GP model, fitted by both, the shares are: Poisson HSGP 2.0% with CmdStan and 1.4% to 2.2% on the GPU (four seeds), HSGP with a `by` factor 1.0% and 0.2% to 1.0%."), "",
  if (any(grepl("^Negative binomial, 3", x$model) & x$cpu_s > 3 * x$cpu_ideal_s)) "In the negative binomial model some CmdStan chains get stuck at very large `shape` values, where Stan's density is numerically unstable. That is why CPU wall is so long there; do not read it as a speedup.", "",
  "The non-linear and mixture models run on the general double precision engine, the others on the fast linear engine, in single precision.", "",
  "## BART", "",
  sprintf("`bart_cuda()` against `dbarts::bart2()`: %d datasets with ten predictors (Friedman's function), 4 chains with 500 warmup and 500 sampling iterations, the same priors. The CPU runs one single-threaded job per chain, with 8, 16 and 32 at a time; the fastest setup counts. RMSE is against the true function.", bt$B[1]), "",
  r("Model", "CPU workers", "CPU wall (s)", "CPU ideal (s)", "GPU 0 (s)", "Both GPUs (s)", "Speedup, GPU 0", "Speedup, both", "RMSE CPU / GPU"),
  "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
  vapply(seq_len(nrow(bt)), function(i) r(bt$model[i], bt$cpu_workers[i], f(bt$cpu_wall_s[i]), f(bt$cpu_ideal_s[i]), f(bt$gpu0_s[i]), f(bt$gpu_all_s[i]),
    paste0(f1(bt$speedup_gpu0_vs_ideal[i]), "x"), paste0("**", f1(bt$speedup_all_vs_ideal[i]), "x**"), paste(f(bt$rmse_cpu[i]), "/", f(bt$rmse_gpu[i]))), ""), "",
  "## One dataset", "",
  "4 chains, 1000 warmup and 1000 sampling iterations. CmdStan runs the chains on 4 cores through `cmdstanr`. Times are wall clock of the sampling call.", "",
  r("Model", "CmdStan (s)", "GPU 0 (s)", "Speedup", "Min ESS CPU / GPU"), "|---|---:|---:|---:|---:|",
  vapply(seq_len(nrow(s)), function(i) r(s$model[i], f(s$cpu_s[i]), f(s$gpu_s[i]), paste0(f1(s$speedup[i]), "x"), paste(f(s$ess_cpu[i]), "/", f(s$ess_gpu[i]))), ""), "",
  "For small models much of both times is start-up, so these ratios say little about sampling speed. In the negative binomial model with 500 rows CmdStan got stuck (its ESS is 7), so that ratio is not a speedup. The gain comes from large data, above all where sufficient statistics replace the pass over the observations (gaussian and lognormal with one sigma).", "")
writeLines(out, file.path("dev", "BENCHMARKS.md"), useBytes = TRUE)
