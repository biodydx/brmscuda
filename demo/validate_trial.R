# Run in a fresh R session. Requires cmdstanr, CmdStan and an NVIDIA GPU.
library(brms)
library(brmscuda)

set.seed(42)
trial <- data.frame(arm = rep(0:1, each = 100))
trial$y <- rbinom(200, 1, ifelse(trial$arm == 1, 0.45, 0.25))
pri <- c(prior(normal(0, 2.5), class = Intercept), prior(normal(0, 2.5), class = b))

# Integrate the posterior using the observed counts.
ref <- brmscuda_quadrature(sum(trial$y[trial$arm == 0]), sum(trial$y[trial$arm == 1]))
print(ref)

# Compare the same trial's GPU estimates with the numerical reference.
fit_cuda <- brm_cuda(y ~ arm, trial, family = bernoulli(), prior = pri,
                     chains = 4, iter = 2000, warmup = 1000, seed = 42)
print(summary(fit_cuda))
rates <- colMeans(posterior_epred(fit_cuda, newdata = data.frame(arm = 0:1)))
draws <- posterior::as_draws_df(fit_cuda)
comparison <- data.frame(
  quantity = c("Control rate", "Treatment rate", "Pr(arm effect > 0)"),
  quadrature = c(ref$rate_control, ref$rate_treat, ref$pr_benefit),
  cuda = c(rates, mean(draws$b_arm > 0))
)
print(comparison)

# Allow time for Stan compilation. Check 25 identical parameter points.
density_check <- brmscuda_check_density(y ~ arm, trial, prior = pri)
print(density_check)
stopifnot(density_check$pass)
