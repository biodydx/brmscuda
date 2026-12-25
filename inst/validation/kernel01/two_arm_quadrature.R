# ==============================================================================
# two_arm_quadrature.R  (VALIDATION-003 / VALIDATION-004)
# Deterministic reference for the README's two-arm operating-characteristics example.
#
# Model:  y ~ arm, bernoulli(logit), Intercept ~ normal(0, 2.5), b ~ normal(0, 2.5),
#         100 patients per arm. As in brms, the Intercept prior is on the centred
#         intercept (arm centred at its mean, 0.5).  Decision: Go if Pr(b > 0 | data) > 0.975.
#
# With a binary endpoint and one covariate, the data reduce to (y0, y1) = responders
# per arm, so every quantity can be computed exactly:
#   1. Pr(b > 0 | y0, y1) and E[p_treatment | y0, y1] for all 101 x 101 outcomes, by
#      2-D quadrature in (a, c) = (Intercept, Intercept + b), where the likelihood
#      factorises: L(a) for arm 0 and L(c) for arm 1.
#   2. Population operating characteristics, Pr(Go) = sum over outcomes of
#      dbinom(y0) * dbinom(y1) * 1{Pr(b > 0 | y) > 0.975}, with no Monte Carlo error.
#   3. brmscuda's Pr(b > 0 | y) and E[p_treatment | y] on outcomes chosen around the
#      decision boundary, compared with the exact values within Monte Carlo error.
#   4. Decision agreement: every brmscuda decision must match the exact decision unless
#      the exact probability is within Monte Carlo error of the threshold.
#
# Run: Rscript inst/validation/kernel01/two_arm_quadrature.R   (VAL_OUT=<dir> for the outputs)
# ==============================================================================
suppressPackageStartupMessages({ library(brms); library(brmscuda) })
options(brmscuda.verbose = FALSE)
n <- 100L; thr <- 0.975; s_prior <- 2.5
scen <- list(null = c(0.25, 0.25), alt = c(0.25, 0.45))
out_dir <- Sys.getenv("VAL_OUT", ".")

# ---- 1. Exact posterior summaries for every outcome --------------------------------
exact_table <- function(G, lim) brmscuda:::.two_arm_table(G, lim, n, s_prior)
ex <- exact_table(G = 2401L, lim = 12)
ex_fine <- exact_table(G = 3201L, lim = 14)
quad_err <- max(abs(ex$pr_benefit - ex_fine$pr_benefit))
cat(sprintf("Quadrature: max change in Pr(b > 0 | y) from a finer grid = %.2e\n", quad_err))

# ---- 2. Population operating characteristics ---------------------------------------
go <- ex$pr_benefit > thr
pop <- do.call(rbind, lapply(names(scen), function(sc) {
  w <- outer(dbinom(0:n, n, scen[[sc]][1]), dbinom(0:n, n, scen[[sc]][2]))
  data.frame(scenario = sc, true_control = scen[[sc]][1], true_treatment = scen[[sc]][2],
             pr_go_exact = sum(w * go), mean_rate_treat_exact = sum(w * ex$rate_treat),
             mean_rate_control_exact = sum(w * ex$rate_control))
}))
print(pop, row.names = FALSE, digits = 6)

# ---- 3. brmscuda against the exact posterior ---------------------------------------
# Outcomes: the decision boundary (for each y0, the y1 values either side of it) plus a
# spread of ordinary and extreme outcomes.
bnd <- do.call(rbind, lapply(seq(5L, 45L, by = 5L), function(y0) {
  y1 <- which(go[y0 + 1L, ])[1L] - 1L
  if (is.na(y1)) return(NULL)
  data.frame(y0 = y0, y1 = c(y1 - 1L, y1, y1 + 1L))
}))
pts <- unique(rbind(bnd, data.frame(y0 = c(25, 25, 0, 0, 100, 50, 10, 30), y1 = c(25, 45, 0, 100, 100, 50, 20, 30))))
pts <- pts[pts$y1 >= 0 & pts$y1 <= n, ]
mk <- function(y0, y1) data.frame(arm = rep(0:1, each = n),
                                  y = c(rep(1L, y0), rep(0L, n - y0), rep(1L, y1), rep(0L, n - y1)))
dl <- Map(mk, pts$y0, pts$y1)
fit <- brm_cuda_batch(y ~ arm, data_list = dl, family = bernoulli(),
                      prior = c(prior(normal(0, 2.5), class = Intercept), prior(normal(0, 2.5), class = b)),
                      newdata_list = data.frame(arm = 0:1), chains = 4, warmup = 1000, iter = 6000,
                      seeds = 4242L, return_weights = TRUE,
                      engine = "legacy", fp32_gemv = "mixed")
S <- dim(fit$weights)[1L]
cmp <- data.frame(
  y0 = pts$y0, y1 = pts$y1,
  pr_exact = ex$pr_benefit[cbind(pts$y0 + 1L, pts$y1 + 1L)],
  pr_cuda = colMeans(fit$weights[, "b_arm", ] > 0),
  ess = apply(fit$weights[, "b_arm", , drop = FALSE] > 0, 3L, function(w) {
    m <- matrix(as.numeric(w), ncol = 4L)
    if (stats::var(as.vector(m)) == 0) NA_real_ else posterior::ess_mean(m)
  }),
  rate_exact = ex$rate_treat[cbind(pts$y0 + 1L, pts$y1 + 1L)],
  rate_cuda = fit$predictions$epred_mean[, 2],
  max_rhat = fit$diagnostics$max_rhat, divergent = fit$diagnostics$n_divergent)
cmp$ess[is.na(cmp$ess)] <- S
cmp$mcse <- sqrt(pmax(cmp$pr_exact * (1 - cmp$pr_exact), 1 / S) / cmp$ess)
cmp$z <- (cmp$pr_cuda - cmp$pr_exact) / cmp$mcse
cmp$pr_ok <- abs(cmp$z) < 4 | abs(cmp$pr_cuda - cmp$pr_exact) < 2 / S
cmp$rate_ok <- abs(cmp$rate_cuda - cmp$rate_exact) < 0.005

# ---- 4. Decision agreement --------------------------------------------------------
cmp$go_exact <- cmp$pr_exact > thr
cmp$go_cuda <- cmp$pr_cuda > thr
cmp$near_threshold <- abs(cmp$pr_exact - thr) < 4 * cmp$mcse
cmp$decision_ok <- cmp$go_exact == cmp$go_cuda | cmp$near_threshold
print(format(cmp, digits = 4), row.names = FALSE)
cat(sprintf("Decisions: %d of %d agree with the exact decision; %d disagreements, all within MC error of the threshold: %s\n",
            sum(cmp$go_exact == cmp$go_cuda), nrow(cmp), sum(cmp$go_exact != cmp$go_cuda),
            all(cmp$decision_ok)))

# ---- 5. README simulation numbers vs the exact population values -----------------
readme <- data.frame(scenario = c("null", "alt"), pr_go_readme = c(0.030, 0.859), n_trials = 1000L)
rd <- merge(readme, pop[, c("scenario", "pr_go_exact")])
rd$z <- (rd$pr_go_readme - rd$pr_go_exact) / sqrt(rd$pr_go_exact * (1 - rd$pr_go_exact) / rd$n_trials)
rd$consistent <- abs(rd$z) < 3
print(rd, row.names = FALSE, digits = 4)

pass <- quad_err < 1e-4 && all(cmp$pr_ok) && all(cmp$rate_ok) && all(cmp$decision_ok) &&
  all(rd$consistent) && all(cmp$max_rhat < 1.01, na.rm = TRUE) && !anyNA(cmp$max_rhat)
saveRDS(list(population = pop, comparison = cmp, readme = rd, quad_err = quad_err),
        file.path(out_dir, "two_arm_quadrature.rds"))
brmscuda:::.validation_report("two_arm_quadrature", cmp, pass, out_dir = out_dir,
  criteria = paste("quadrature stable to 1e-4 (finer grid); |Pr(b>0) - exact| < 4 MCSE; |E[p1] - exact| < 0.005;",
                   "decisions agree unless exact Pr is within 4 MCSE of 0.975; README OC within 3 SE of exact;",
                   "max Rhat < 1.01"),
  extra = list(population = pop, readme_check = rd, quadrature_max_change = quad_err))
