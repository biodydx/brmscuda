# ==============================================================================
# bench_allcore.R -- many-dataset throughput: GPU batch vs CmdStan on every core
#
# The CPU side runs the compiled CmdStan executables directly, one chain per
# process, with as many processes at a time as there are logical cores. Its time
# covers sampling only: data preparation and reading the CSV files are left out.
# cpu_ideal_s is stricter still: the time CmdStan itself reports for sampling,
# summed and divided by the number of workers (one per hardware thread or half as many, whichever is
# faster), without process start-up. If a few
# chains get stuck, the median chain time counts for all of them instead.
# The GPU side is the full brm_cuda_batch() call (packing, sampling, R-hat).
# Both use the same datasets, chains, iterations, adapt_delta and tree depth.
#
# Usage: Rscript inst/validation/bench_allcore.R [B] [B_cpu] [models] [out.rds]
#   B      datasets on the GPU (default 1000)
#   B_cpu  datasets on the CPU (default 200; its time is scaled to B)
# Run it on an idle machine.
# ==============================================================================
suppressMessages({library(brms); library(cmdstanr); library(posterior); library(brmscuda)})
a <- commandArgs(TRUE)
B <- if (length(a) > 0) as.integer(a[1]) else 1000L
B_cpu <- min(B, if (length(a) > 1) as.integer(a[2]) else 200L)
only <- if (length(a) > 2 && nzchar(a[3])) strsplit(a[3], ",")[[1]]
out <- if (length(a) > 3) a[4] else "bench_allcore.rds"
chains <- 4L; warmup <- 500L; draws <- 500L; delta <- 0.95; depth <- 12L
cores <- parallel::detectCores()
devs <- cuda_devices()
print(devs)

P0 <- function(...) c(prior(normal(0, 2), class = Intercept), ...)
b2 <- prior(normal(0, 2), class = b)
e1 <- function(cl) set_prior("exponential(1)", class = cl)
grp <- function(G, m) factor(rep(seq_len(G), each = m))
specs <- list(
  "Bernoulli, 2 covariates (N=200)" = list("bern", y ~ x1 + x2, bernoulli(), P0(b2), function() {
    d <- data.frame(x1 = rnorm(200), x2 = rnorm(200))
    d$y <- rbinom(200, 1, plogis(-.3 + .8 * d$x1 - .5 * d$x2)); d }),
  "Negative binomial, 3 covariates (N=500)" = list("nb", y ~ x1 + x2 + x3, negbinomial(), P0(b2), function() {
    d <- data.frame(x1 = rnorm(500), x2 = rnorm(500), x3 = rnorm(500))
    d$y <- rnbinom(500, mu = exp(1 + .3 * d$x1 - .2 * d$x2), size = 3); d }),
  "Gaussian, sigma ~ x2 (N=200)" = list("dpar", bf(y ~ x1, sigma ~ x2), gaussian(), P0(b2), function() {
    d <- data.frame(x1 = rnorm(200), x2 = rnorm(200))
    d$y <- rnorm(200, 1 + .5 * d$x1, exp(-.2 + .4 * d$x2)); d }),
  "Gaussian, (1 | g) (N=300, 15 groups)" = list("re", y ~ x1 + x2 + (1 | g), gaussian(), P0(b2, e1("sigma"), e1("sd")), function() {
    u <- rnorm(15, 0, .7); d <- data.frame(x1 = rnorm(300), x2 = rnorm(300), g = grp(15, 20))
    d$y <- 1 + .5 * d$x1 - .3 * d$x2 + u[d$g] + rnorm(300, 0, .8); d }),
  "Bernoulli, (1 + x1 | g) (N=600, 20 groups)" = list("rs", y ~ x1 + (1 + x1 | g), bernoulli(), P0(b2, e1("sd")), function() {
    u <- rnorm(20, 0, .7); v <- rnorm(20, 0, .4); d <- data.frame(x1 = rnorm(600), g = grp(20, 30))
    d$y <- rbinom(600, 1, plogis(u[d$g] + (.5 + v[d$g]) * d$x1)); d }),
  "Gaussian, s(x, k = 6) (N=200)" = list("smooth", y ~ s(x, k = 6), gaussian(), P0(b2, e1("sigma"), e1("sds")), function() {
    d <- data.frame(x = runif(200, -2, 2)); d$y <- sin(2 * d$x) + rnorm(200, 0, .3); d }),
  "Gaussian, HSGP gp(x, k = 10) (N=200)" = list("hsgp", y ~ gp(x, k = 10, c = 5/4), gaussian(),
    P0(e1("sigma"), e1("sdgp")), function() {  # length-scale: the brms default, set by x
    d <- data.frame(x = seq(-2, 2, length.out = 200)); d$y <- sin(2 * d$x) + rnorm(200, 0, .3); d }),
  "Bernoulli, s(x, k = 10) + z (N=500)" = list("smoothb", y ~ s(x, k = 10) + z, bernoulli(), P0(b2, e1("sds")), function() {
    d <- data.frame(x = runif(500, -2, 2), z = rnorm(500)); d$y <- rbinom(500, 1, plogis(1.5 * sin(2 * d$x) + .5 * d$z)); d }),
  "Poisson, HSGP gp(x, k = 10) (N=200)" = list("hsgpp", y ~ gp(x, k = 10, c = 5/4), poisson(),
    P0(e1("sdgp")), function() {
    d <- data.frame(x = seq(-2, 2, length.out = 200)); d$y <- rpois(200, exp(1 + .7 * sin(2 * d$x))); d }),
  "Gaussian, HSGP gp(x, by = f, k = 10) (N=200, 2 levels)" = list("hsgpby", y ~ f + gp(x, by = f, k = 10, c = 5/4), gaussian(),
    P0(b2, e1("sigma"), e1("sdgp")), function() {
    d <- data.frame(x = rep(seq(-2, 2, length.out = 100), 2), f = grp(2, 100))
    d$y <- ifelse(d$f == "1", sin(2 * d$x), cos(2 * d$x)) + rnorm(200, 0, .3); d }),
  "Gaussian, exact gp(x) (N=200, 40 distinct x)" = list("gpx", y ~ gp(x), gaussian(),
    P0(e1("sigma"), e1("sdgp")), function() {
    d <- data.frame(x = rep(seq(-2, 2, length.out = 40), 5)); d$y <- sin(2 * d$x) + rnorm(200, 0, .3); d }),
  "Ordinal cumulative (N=200)" = list("ord", y ~ x1, cumulative(), P0(b2), function() {
    d <- data.frame(x1 = rnorm(200))
    d$y <- factor(findInterval(.9 * d$x1 + rlogis(200), c(-.8, .8)), levels = 0:2, ordered = TRUE); d }),
  "Censored gaussian (N=200)" = list("cens", y | cens(cen) ~ x1 + x2, gaussian(), P0(b2, e1("sigma")), function() {
    d <- data.frame(x1 = rnorm(200), x2 = rnorm(200)); z <- .5 + .6 * d$x1 - .3 * d$x2 + rnorm(200)
    d$y <- pmin(z, 1.2); d$cen <- ifelse(z > 1.2, "right", "none"); d }),
  "Categorical, 3 outcomes (N=200)" = list("cat", y ~ x1, categorical(),
    c(set_prior("normal(0, 2)", class = "Intercept", dpar = c("mub", "muc")), set_prior("normal(0, 2)", class = "b", dpar = c("mub", "muc"))), function() {
    d <- data.frame(x1 = rnorm(200)); e <- cbind(0, .3 + .7 * d$x1, -.2 - .5 * d$x1) - log(-log(matrix(runif(600), 200)))
    d$y <- factor(c("a", "b", "c")[max.col(e)], levels = c("a", "b", "c")); d }),
  "Categorical, (1 | g) (N=400, 20 groups)" = list("catre", y ~ x1 + (1 | g), categorical(),
    do.call(c, lapply(c("mu2", "mu3"), function(d) c(prior_string("normal(0, 2)", class = "Intercept", dpar = d),
      prior_string("normal(0, 2)", class = "b", dpar = d), prior_string("exponential(1)", class = "sd", dpar = d)))), function() {
      n <- 400; g <- rep(1:20, 20); x1 <- rnorm(n); u <- matrix(rnorm(40, 0, .7), 20)
      e <- cbind(0, .3 + .7 * x1 + u[g, 1], -.2 - .5 * x1 + u[g, 2]) - log(-log(matrix(runif(3 * n), n)))
      data.frame(y = factor(max.col(e), levels = 1:3), x1, g = factor(g)) }),
  "Non-linear, exponential decay (N=200)" = list("nl", bf(y ~ a * exp(-exp(k) * x), a + k ~ 1, nl = TRUE), gaussian(),
    c(prior(normal(3, 1), nlpar = a), prior(normal(0, 1), nlpar = k), e1("sigma")), function() {
    d <- data.frame(x = runif(200, 0, 4)); d$y <- 3 * exp(-.8 * d$x) + rnorm(200, 0, .2); d }),
  "Two-component gaussian mixture (N=200)" = list("mix", bf(y ~ 1), mixture(gaussian, gaussian),
    c(prior(normal(-2, 1), class = Intercept, dpar = mu1), prior(normal(2, 1), class = Intercept, dpar = mu2),
      prior(exponential(1), class = sigma1), prior(exponential(1), class = sigma2)), function() {
    data.frame(y = ifelse(runif(200) < .4, rnorm(200, -2, .8), rnorm(200, 2, .8))) }))
if (!is.null(only)) specs <- specs[vapply(specs, function(s) s[[1]] %in% only, NA)]

cl <- NULL
for (i in 1:20) {  # the port may be taken
  cl <- tryCatch(parallel::makePSOCKcluster(cores, port = 20000L + sample.int(9000L, 1L)), error = function(e) { message(conditionMessage(e)); NULL })
  if (!is.null(cl)) break
}
stopifnot(!is.null(cl))
skip <- "^(lp__|lprior|Cor|L_|r_|z_|zs_|zgp_|s_)"
cpu_run <- function(sp, dl) {
  sm <- cmdstan_model(write_stan_file(stancode(sp[[2]], dl[[1]], family = sp[[3]], prior = sp[[4]])), quiet = TRUE)
  dir <- tempfile("cpu"); dir.create(dir)
  js <- vapply(seq_along(dl), function(b) {
    f <- file.path(dir, sprintf("d%d.json", b))
    write_stan_json(unclass(standata(sp[[2]], dl[[b]], family = sp[[3]], prior = sp[[4]])), f); f }, "")
  jobs <- expand.grid(ch = seq_len(chains), b = seq_along(dl))
  csv <- file.path(dir, sprintf("o_%d_%d.csv", jobs$b, jobs$ch))
  args <- lapply(seq_len(nrow(jobs)), function(i) c("sample", paste0("num_samples=", draws),
    paste0("num_warmup=", warmup), "adapt", paste0("delta=", delta), "algorithm=hmc", "engine=nuts",
    paste0("max_depth=", depth), paste0("id=", jobs$ch[i]), "data", paste0("file=", js[jobs$b[i]]),
    "random", paste0("seed=", 1000 + jobs$b[i]), "output", paste0("file=", csv[i]), "refresh=0"))
  exe <- sm$exe_file()
  path <- paste(c(file.path(cmdstan_path(), "stan/lib/stan_math/lib/tbb"), Sys.getenv("PATH")), collapse = .Platform$path.sep)
  parallel::clusterCall(cl, function(p) Sys.setenv(PATH = p), path)
  # no closure over this frame: it would be sent along with every job
  run1 <- function(x, exe) system2(exe, x, stdout = FALSE, stderr = FALSE)
  environment(run1) <- globalenv()
  # CmdStan's own clock, spread perfectly over all workers: no process start-up,
  # no idle cores. Nothing run through CmdStan on this machine can be faster.
  secs <- function(csv) vapply(csv, function(f) {
    x <- grep("seconds \\(Total\\)", readLines(f), value = TRUE)
    as.numeric(sub(".*?([0-9.eE+-]+) seconds.*", "\\1", x[1L])) }, 0)
  # One worker per core can beat one per hardware thread: the faster one counts.
  runs <- lapply(c(cores, cores %/% 2L), function(k) {
    t <- system.time(st <- unlist(parallel::clusterApplyLB(cl[seq_len(k)], args, run1, exe = exe)))[[3]]
    if (any(st != 0)) stop(sum(st != 0), " CmdStan runs failed")
    el <- secs(csv)
    list(k = k, t = t, ideal = min(sum(el), median(el) * length(el)) / k, el = el)
  })
  best <- runs[[which.min(vapply(runs, `[[`, 0, "ideal"))]]
  q <- vapply(seq_along(dl), function(b) {
    x <- as_draws_df(read_cmdstan_csv(csv[jobs$b == b], variables = NULL,
                                      sampler_diagnostics = "divergent__")$post_warmup_draws)
    v <- setdiff(names(x), c(".chain", ".iteration", ".draw"))
    v <- v[!grepl(skip, v)]
    m <- lapply(v, function(k) matrix(x[[k]], draws, chains))
    c(max(vapply(m, rhat_basic, 0), na.rm = TRUE), min(vapply(m, ess_bulk, 0), na.rm = TRUE)) }, c(0, 0))
  unlink(dir, recursive = TRUE)
  list(t = min(vapply(runs, `[[`, 0, "t")), ideal = best$ideal, workers = best$k, rhat = q[1L, ], ess = q[2L, ],
       chain_s = best$el)
}
gpu_run <- function(sp, dl, dev, keep = FALSE) {
  t <- system.time(r <- brm_cuda_batch(sp[[2]], dl, family = sp[[3]], prior = sp[[4]], chains = chains,
    warmup = warmup, iter = warmup + draws, adapt_delta = delta, max_treedepth = depth, devices = dev,
    seeds = 1000L, check_default_priors = FALSE, return_draws = keep, fallback = "error"))[[3]]
  list(t = t, r = r)
}
rows <- list()
for (nm in names(specs)) {
  sp <- specs[[nm]]
  set.seed(20260101)
  dl <- lapply(seq_len(B), function(i) sp[[5]]())
  invisible(gpu_run(sp, dl[1:2], NULL))  # compile
  g <- lapply(as.list(devs$device_id), function(dv) gpu_run(sp, dl, dv))
  ga <- if (nrow(devs) > 1L) gpu_run(sp, dl, NULL) else g[[1L]]
  # quality on the datasets that the CPU also fits, computed the same way
  k <- gpu_run(sp, dl[seq_len(B_cpu)], NULL, keep = TRUE)$r$draws
  q <- vapply(k, function(x) {
    x <- x[!grepl(skip, names(x))]  # (chains * draws) x dim matrices, chains stacked
    m <- unlist(lapply(x, function(z) lapply(seq_len(NCOL(z)), function(i)
      matrix(as.matrix(z)[, i], draws, chains))), recursive = FALSE)
    c(max(vapply(m, rhat_basic, 0), na.rm = TRUE), min(vapply(m, ess_bulk, 0), na.rm = TRUE)) }, c(0, 0))
  c1 <- cpu_run(sp, dl[seq_len(B_cpu)])
  t_cpu <- c1$t * B / B_cpu
  ideal <- c1$ideal * B / B_cpu
  dg <- ga$r$diagnostics
  rows[[nm]] <- data.frame(model = nm, B = B, cpu_s = t_cpu, cpu_ideal_s = ideal, cpu_workers = c1$workers, t(stats::setNames(vapply(g, `[[`, 0, "t"),
      paste0("gpu", devs$device_id, "_s"))), all_gpus_s = ga$t,
    speedup_gpu0 = t_cpu / g[[1L]]$t, speedup_all = t_cpu / ga$t,
    speedup_gpu0_vs_ideal = ideal / g[[1L]]$t, speedup_all_vs_ideal = ideal / ga$t,
    ess_cpu = median(c1$ess), ess_gpu = median(q[2L, ]),
    rhat_cpu_max = max(c1$rhat), rhat_gpu_max = max(q[1L, ]),
    bad_cpu = mean(c1$rhat > 1.05), bad_gpu = mean(q[1L, ] > 1.05),
    chain_s_median = median(c1$chain_s), chain_s_max = max(c1$chain_s),
    div_gpu_per_1000 = 1000 * sum(dg$n_divergent) / (B * chains * draws), check.names = FALSE)
  print(format(rows[[nm]], digits = 3))
  saveRDS(list(rows = do.call(rbind, rows), devices = devs, cores = cores, B_cpu = B_cpu,
               chains = chains, warmup = warmup, draws = draws, adapt_delta = delta), out)
}
parallel::stopCluster(cl)
