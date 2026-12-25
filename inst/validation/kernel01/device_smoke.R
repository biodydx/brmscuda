# Run after installation, outside the source tree. Always check one device.
# Set REQUIRE_TWO_GPUS=true to fail instead of skipping two-device comparisons.
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
print(find.package("brmscuda"))
print(packageDescription("brmscuda", fields = c("Version", "RemoteSha")))
stopifnot(cuda_available())
dev <- cuda_devices()
print(dev)
stopifnot(nrow(dev) >= 1L)
if (Sys.getenv("REQUIRE_TWO_GPUS") == "true") stopifnot(nrow(dev) >= 2L)
set.seed(149)
dl <- lapply(1:8, function(i) {
  x <- runif(80 + i, -1, 1)
  data.frame(x, y = rbinom(length(x), 1, plogis(x)), v = rnorm(length(x), x),
             n = rpois(length(x), exp(0.5 * x)), m = 4L, hits = rbinom(length(x), 4, plogis(x)))
})
ip <- prior(normal(0, 2), class = Intercept)
bp <- prior(normal(0, 1), class = b)
tp <- prior(student_t(5, 0, 1), class = b)
run_case <- function(f, fam, pr) {
  run <- function(ids) brm_cuda_batch(f, dl, family = fam, prior = pr, engine = "legacy", fp32_gemv = "mixed",
    chains = 4, iter = 1500, warmup = 500, adapt_delta = 0.98, seeds = 404,
    devices = ids, device_weights = rep(1, length(ids)), return_weights = TRUE,
    newdata_list = data.frame(x = c(-0.5, 0.5), m = 4L))
  a <- run(dev$device_id[1])
  stopifnot(all(is.finite(a$weights)), all(is.finite(a$predictions$epred_mean)),
            identical(dim(a$predictions$epred_mean), c(8L, 2L)), all(a$gpu_ms > 0))
  cat(deparse(f), "max Rhat", max(a$diagnostics$max_rhat),
      "divergences", sum(a$diagnostics$n_divergent), "ms", a$gpu_ms)
  if (nrow(dev) >= 2L) {
    b <- run(dev$device_id[1:2])
    cat(" split ms", b$gpu_ms, "max draw difference", max(abs(a$weights - b$weights)))
    stopifnot(length(b$gpu_ms) == 2L, all(b$gpu_ms > 0),
              identical(a$weights, b$weights), identical(a$predictions, b$predictions),
              identical(a$diagnostics, b$diagnostics))
  }
  cat("\n")
  stopifnot(all(is.finite(a$diagnostics$max_rhat)))
}
run_case(y ~ 1, bernoulli(), ip)
run_case(y ~ x, bernoulli(), c(ip, tp))
run_case(v ~ x, gaussian(), c(ip, bp, prior(exponential(1), class = sigma)))
run_case(n ~ x, poisson(), c(ip, bp))
run_case(hits | trials(m) ~ x, binomial(), c(ip, tp))
run_case(y ~ s(x, k = 5), bernoulli(), c(ip, bp, prior(exponential(2), class = sds)))
run_case(y ~ gp(x, k = 6, c = 1.5, cov = "matern32"), bernoulli(),
         c(ip, prior(normal(0, 1), class = sdgp), prior(lognormal(-1, 0.4), class = lscale, coef = gpx)))
cat("Device smoke tests passed\n")
