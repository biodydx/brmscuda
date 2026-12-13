## Operating characteristics of a two-arm trial with a binary endpoint, by simulation.
##
## Design: 100 patients per arm, logistic regression y ~ arm.
## Decision: "Go" if Pr(treatment better than control | data) > 0.975.
## Scenarios: no effect (25% vs 25%) and a real effect (25% vs 45%).
## Every simulated trial is a full Bayesian (NUTS) fit. All trials of both scenarios
## are fitted in one brm_cuda_batch() call; nothing below loops over trials.
library(brms)
library(brmscuda)

n_trials  <- 1000          # per scenario; try 5000
n_per_arm <- 100

# 1. Simulate the trials ----------------------------------------------------------
set.seed(1)
design <- data.frame(scenario  = rep(c("null", "effect"), each = n_trials),
                     control   = 0.25,
                     treatment = rep(c(0.25, 0.45), each = n_trials))
sims <- data.frame(trial = rep(seq_len(nrow(design)), each = 2 * n_per_arm),
                   arm   = rep(rep(0:1, each = n_per_arm), nrow(design)))
p <- ifelse(sims$arm == 1, design$treatment[sims$trial], design$control[sims$trial])
sims$y <- rbinom(nrow(sims), 1, p)
trials <- split(sims[c("arm", "y")], sims$trial)       # one data.frame per trial

# 2. Fit every trial on the GPU, in one call --------------------------------------
t0 <- Sys.time()
fit <- brm_cuda_batch(
  y ~ arm, data_list = trials, family = bernoulli(),
  prior = c(prior(normal(0, 2.5), class = Intercept), prior(normal(0, 2.5), class = b)),
  newdata_list = data.frame(arm = 0:1),   # posterior response rate in each arm
  chains = 4, warmup = 500, iter = 1500,
  return_weights = TRUE                   # posterior draws [draw x coefficient x trial]
)
secs <- as.numeric(Sys.time() - t0, units = "secs")
cat(sprintf("%d trials fitted in %.0f s\n", nrow(design), secs))

# 3. Per-trial results ------------------------------------------------------------
res <- data.frame(
  design,
  pr_benefit   = colMeans(fit$weights[, "b_arm", ] > 0),  # Pr(log OR > 0 | data)
  rate_control = fit$predictions$epred_mean[, 1],
  rate_treat   = fit$predictions$epred_mean[, 2],
  max_rhat     = fit$diagnostics$max_rhat,
  divergent    = fit$diagnostics$n_divergent
)
res$go <- res$pr_benefit > 0.975
# A fit fails the checks if R-hat is NA (constant or non-finite draws) or > 1.01, or if
# it has divergences. Failed fits stay in the denominators.
res$failed_rhat <- is.na(res$max_rhat) | res$max_rhat > 1.01
res$failed_fit  <- res$failed_rhat | res$divergent > 0
res$go_ok       <- res$go %in% TRUE & !res$failed_fit     # Go only from a fit that passed
head(res)

# 4. Operating characteristics ----------------------------------------------------
oc <- aggregate(cbind(n = 1, n_go = go_ok, n_failed_rhat = failed_rhat, n_failed_fit = failed_fit,
                      n_go_or_failed = go_ok | failed_fit) ~ scenario + control + treatment,
                data = res, FUN = sum, na.action = na.pass)
oc$pr_go       <- oc$n_go / oc$n                  # failed fits counted as No Go
oc$pr_go_upper <- oc$n_go_or_failed / oc$n        # failed fits counted as Go: the range they allow
oc$mc_se       <- sqrt(oc$pr_go * (1 - oc$pr_go) / oc$n)
oc$mean_rate_treat <- tapply(res$rate_treat, res$scenario, mean, na.rm = TRUE)[oc$scenario]
print(oc[order(oc$treatment), c("scenario", "control", "treatment", "n", "pr_go", "pr_go_upper", "mc_se",
                                "mean_rate_treat", "n_failed_rhat", "n_failed_fit")],
      row.names = FALSE, digits = 3)
