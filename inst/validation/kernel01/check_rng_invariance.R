# Same dataset + seed must give identical draws whatever its batch position or GPU
# (AUDIT-003). With two GPUs, a 41-dataset batch is split across both.
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
set.seed(3)
mk <- function(n) { d <- data.frame(x1 = rnorm(n), x2 = rnorm(n)); d$y <- rbinom(n, 1, plogis(-0.3 + 0.8 * d$x1 - 0.5 * d$x2)); d }
target <- mk(150); others <- lapply(1:40, function(i) mk(120 + i))
grid <- expand.grid(x1 = seq(-2, 2, length.out = 20), x2 = seq(-2, 2, length.out = 20))
f <- y ~ x1 + x2 + I(x1^2) + x1:x2
pri <- prior(normal(0, 1.5), class = b)
fit_b <- function(dl, seeds, devices = NULL) {
  args <- list(f, data_list = dl, family = bernoulli(), prior = pri, newdata_list = grid, theta = 0.5,
               chains = 3, warmup = 400, iter = 800, seeds = seeds,
               engine = "legacy", fp32_gemv = "mixed")
  if (!is.null(devices)) args$devices <- devices
  do.call(brm_cuda_batch, args)
}
alone <- fit_b(list(target), 777L)
first <- fit_b(c(list(target), others), c(777L, 1000L + seq_along(others)))
last  <- fit_b(c(others, list(target)), c(1000L + seq_along(others), 777L))
two_gpus <- nrow(cuda_devices()) > 1L
other_gpu <- if (two_gpus) fit_b(list(target), 777L, devices = 1L) else NULL
rerun <- fit_b(list(target), 777L)
m <- function(r, i) r$predictions$epred_mean[i, ]
B <- length(others) + 1L
res <- c(rerun = max(abs(m(rerun, 1) - m(alone, 1))),
         first_lane = max(abs(m(first, 1) - m(alone, 1))),
         last_lane = max(abs(m(last, B) - m(alone, 1))),
         gpu1_alone = if (two_gpus) max(abs(m(other_gpu, 1) - m(alone, 1))) else NA)
res <- res[!is.na(res)]
print(signif(res, 3))
brmscuda:::.validation_report("rng_invariance", data.frame(check = names(res), max_abs_diff = unname(res)),
  all(res < 1e-10), out_dir = Sys.getenv("VAL_OUT", "."),
  criteria = "posterior means identical (< 1e-10) on rerun, in any batch position and on another GPU")
