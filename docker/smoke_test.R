# Off-the-shelf check: GPU visible, kernels compile, a brms model fits and brms post-processing works.
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
ok <- function(label, expr) {
  t0 <- Sys.time()
  r <- tryCatch({ force(expr); TRUE }, error = function(e) { cat("  ERROR:", conditionMessage(e), "\n"); FALSE })
  cat(sprintf("[%s] %-45s %6.1fs\n", if (r) "PASS" else "FAIL", label, as.numeric(Sys.time() - t0, units = "secs")))
  r
}
cat("brmscuda", as.character(packageVersion("brmscuda")), "| brms", as.character(packageVersion("brms")),
    "|", R.version.string, "\n")
system("nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv")
res <- c(
  gpu      = ok("cuda_available()", stopifnot(cuda_available())),
  compile  = ok("compile the 0.1 kernel (first run only)", brmscuda_compile()),
  fit      = ok("brm_cuda(): smooth + random intercept", {
    set.seed(1); n <- 300
    d <- data.frame(x1 = rnorm(n), x2 = runif(n), g = factor(sample(1:8, n, TRUE)))
    d$y <- rbinom(n, 1, plogis(0.3 + 0.8 * d$x1 + sin(4 * d$x2)))
    fit <<- brm_cuda(y ~ x1 + s(x2) + (1 | g), data = d, family = bernoulli(),
                     prior = prior(normal(0, 1), class = b), chains = 4, iter = 2000, seed = 1, control = list(adapt_delta = 0.98))
    stopifnot(inherits(fit, "brmsfit"))
  }),
  summary  = ok("summary()", print(summary(fit))),
  rhat     = ok("Rhat < 1.05", stopifnot(max(brms::rhat(fit), na.rm = TRUE) < 1.05)),
  epred    = ok("posterior_epred()", stopifnot(all(dim(posterior_epred(fit)) == c(4000, 300)))),
  loo      = ok("loo()", print(loo(fit))),
  ce       = ok("conditional_effects()", conditional_effects(fit)),
  gp       = ok("brm_cuda(): HSGP", {
    set.seed(2); n <- 200; d2 <- data.frame(x = runif(n, -2, 2)); d2$y <- rbinom(n, 1, plogis(sin(2 * d2$x)))
    f2 <- brm_cuda(y ~ gp(x, k = 15, c = 1.5), data = d2, family = bernoulli(), chains = 4, iter = 2000, seed = 2, control = list(adapt_delta = 0.99))
    print(summary(f2)$gp)
  }),
  batch    = ok("brm_cuda_batch(): 20 datasets", {
    set.seed(3)
    sims <- data.frame(set = rep(1:20, each = 150), x = rnorm(3000))
    sims$y <- rbinom(3000, 1, plogis(0.5 * sims$x))
    dl <- split(sims[c("x", "y")], sims$set)
    b <- brm_cuda_batch(y ~ x, data_list = dl, family = bernoulli(), prior = prior(normal(0, 2), class = b),
                        newdata_list = data.frame(x = c(-1, 1)), chains = 4, warmup = 500, iter = 1000,
                        return_weights = TRUE)
    print(b)
    stopifnot(identical(dim(b$predictions$epred_mean), c(20L, 2L)), dim(b$weights)[3] == 20L)
    print(summary(colMeans(b$weights[, "b_x", ] > 0)))
  })
)
cat("\n", sum(res), "/", length(res), "checks passed\n")
quit(status = if (all(res)) 0 else 1)
