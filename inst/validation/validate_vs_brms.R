# ==============================================================================
# validate_vs_brms.R
# Formal 3-Tier Validation Suite for `brmscuda` (Paper & Peer-Review Companion)
#
# Tier 1: Exactness of `brms` Hook (Design Matrices, Centering, Spline & HSGP)
# Tier 2: Simulation-Based Calibration (SBC; Talts et al., 2018) across B = 200
#         prior-predictive datasets via `brm_cuda_batch()`
# Tier 3: Head-to-Head Posterior & Surface Parity vs `brms::brm()` (Stan NUTS)
# ==============================================================================

library(brms)
library(brmscuda)
library(posterior)

cat("======================================================================\n")
cat("TIER 1: Exactness of brms Formula / Design / Spectral Hook\n")
cat("======================================================================\n")
set.seed(2026)
df_hook <- data.frame(
  x1  = runif(100, -2, 2),
  x2  = runif(100, -2, 2),
  grp = factor(sample(1:6, 100, replace = TRUE))
)
df_hook$y <- rbinom(100, 1, plogis(-0.4 + 0.7 * df_hook$x1 - 0.5 * df_hook$x2))

f_mixed <- bf(y ~ x1 + x2 + s(x1, bs = "tp", k = 8) + (1 | grp) +
                gp(x1, x2, k = 8, c = 1.5, cov = "matern32"))
parsed <- brmscuda_parse_model(f_mixed, data = df_hook, family = bernoulli())
sdata  <- standata(parsed$skel)

# Verify fixed-effect centering Xc
Xc_brms <- sweep(sdata$X[, -1, drop = FALSE], 2, colMeans(sdata$X[, -1, drop = FALSE]), "-")
max_diff_xc <- max(abs(parsed$X[, 1:2] - Xc_brms))

# Verify GP basis Xgp_1 and squared spectral frequencies
Xgp_brms <- if (!is.null(sdata$Jgp_1) && nrow(sdata$Xgp_1) != nrow(df_hook)) {
  sdata$Xgp_1[sdata$Jgp_1, , drop = FALSE]
} else {
  sdata$Xgp_1
}
gp_cols <- which(parsed$col_group == 100L)
max_diff_xgp <- max(abs(parsed$X[, gp_cols] - Xgp_brms))
max_diff_sl  <- max(abs(parsed$col_aux[gp_cols] - rowSums(sdata$slambda_1^2)))

cat(sprintf("  Fixed Xc max |diff|       : %.3e\n", max_diff_xc))
cat(sprintf("  HSGP Xgp_1 max |diff|     : %.3e\n", max_diff_xgp))
cat(sprintf("  HSGP slambda^2 max |diff| : %.3e\n", max_diff_sl))
stopifnot(max_diff_xc < 1e-14, max_diff_xgp < 1e-14, max_diff_sl < 1e-14)

cat("\n======================================================================\n")
cat("TIER 2: Simulation-Based Calibration (SBC, B = 200 Replicates on GPU)\n")
cat("======================================================================\n")
# Generative model:
#   Intercept ~ Normal(-0.5, 0.7)   [on centered Xc]
#   b_x1      ~ Normal(0, 0.8)
#   b_x2      ~ Normal(0, 0.8)
#   y_i       ~ Bernoulli(logit^-1(Intercept + Xc_i * b))
set.seed(4040)
B_sbc <- 200L
N_sbc <- 150L
true_int <- rnorm(B_sbc, -0.5, 0.7)
true_b1  <- rnorm(B_sbc,  0.0, 0.8)
true_b2  <- rnorm(B_sbc,  0.0, 0.8)

sbc_data <- vector("list", B_sbc)
for (b in seq_len(B_sbc)) {
  x1 <- rnorm(N_sbc)
  x2 <- rnorm(N_sbc)
  x1c <- x1 - mean(x1)
  x2c <- x2 - mean(x2)
  eta <- true_int[b] + true_b1[b] * x1c + true_b2[b] * x2c
  y   <- rbinom(N_sbc, 1L, plogis(eta))
  sbc_data[[b]] <- data.frame(y = y, x1 = x1c, x2 = x2c)
}

sbc_priors <- c(
  prior(normal(-0.5, 0.7), class = Intercept),
  prior(normal(0, 0.8), class = b)
)

t0 <- proc.time()[["elapsed"]]
sbc_batch <- brm_cuda_batch(
  y ~ x1 + x2,
  data_list      = sbc_data,
  family         = bernoulli(),
  prior          = sbc_priors,
  chains         = 3L,
  warmup         = 600L,
  iter           = 1200L,
  fp32_gemv      = TRUE,
  seeds          = 9000L,
  return_weights = TRUE
)
t_sbc <- proc.time()[["elapsed"]] - t0

# Compute normalized rank in [0, 1] and empirical 50% / 90% CI coverage
u_int <- numeric(B_sbc); cov50_int <- logical(B_sbc); cov90_int <- logical(B_sbc)
u_b1  <- numeric(B_sbc); cov50_b1  <- logical(B_sbc); cov90_b1  <- logical(B_sbc)
u_b2  <- numeric(B_sbc); cov50_b2  <- logical(B_sbc); cov90_b2  <- logical(B_sbc)

for (b in seq_len(B_sbc)) {
  w <- sbc_batch$weights[[b]] # [S x 3]: [Intercept, b_x1, b_x2]
  S_w <- nrow(w)
  u_int[b] <- (sum(w[, 1] < true_int[b]) + runif(1)) / (S_w + 1)
  u_b1[b]  <- (sum(w[, 2] < true_b1[b])  + runif(1)) / (S_w + 1)
  u_b2[b]  <- (sum(w[, 3] < true_b2[b])  + runif(1)) / (S_w + 1)

  q_int <- quantile(w[, 1], c(0.05, 0.25, 0.75, 0.95))
  q_b1  <- quantile(w[, 2], c(0.05, 0.25, 0.75, 0.95))
  q_b2  <- quantile(w[, 3], c(0.05, 0.25, 0.75, 0.95))

  cov50_int[b] <- true_int[b] >= q_int[2] && true_int[b] <= q_int[3]
  cov90_int[b] <- true_int[b] >= q_int[1] && true_int[b] <= q_int[4]
  cov50_b1[b]  <- true_b1[b]  >= q_b1[2]  && true_b1[b]  <= q_b1[3]
  cov90_b1[b]  <- true_b1[b]  >= q_b1[1]  && true_b1[b]  <= q_b1[4]
  cov50_b2[b]  <- true_b2[b]  >= q_b2[2]  && true_b2[b]  <= q_b2[3]
  cov90_b2[b]  <- true_b2[b]  >= q_b2[1]  && true_b2[b]  <= q_b2[4]
}

sbc_tbl <- data.frame(
  parameter   = c("Intercept", "b_x1", "b_x2"),
  cov_50_pct  = round(100 * c(mean(cov50_int), mean(cov50_b1), mean(cov50_b2)), 1),
  cov_90_pct  = round(100 * c(mean(cov90_int), mean(cov90_b1), mean(cov90_b2)), 1),
  ks_pvalue   = round(c(ks.test(u_int, "punif")$p.value,
                        ks.test(u_b1,  "punif")$p.value,
                        ks.test(u_b2,  "punif")$p.value), 3)
)
cat(sprintf("  Completed B = %d x 3 chains = %d chains in %.2f s (max Rhat = %.4f, div = %d)\n",
            B_sbc, B_sbc * 3L, t_sbc, max(sbc_batch$diagnostics$max_rhat),
            sum(sbc_batch$diagnostics$n_divergent)))
print(sbc_tbl, row.names = FALSE)

cat("\n======================================================================\n")
cat("TIER 3: Head-to-Head Posterior Parity vs Stan (`brms::brm`)\n")
cat("======================================================================\n")
if (requireNamespace("cmdstanr", quietly = TRUE)) {
  set.seed(8080)
  N_h2h <- 180L
  df_h2h <- data.frame(x1 = runif(N_h2h, -2, 2), x2 = runif(N_h2h, -2, 2))
  eta_h2h <- -0.6 + 1.5 * sin(df_h2h$x1) * cos(df_h2h$x2)
  df_h2h$y <- rbinom(N_h2h, 1L, plogis(eta_h2h))
  nd_grid <- expand.grid(x1 = seq(-1.8, 1.8, length.out = 30),
                         x2 = seq(-1.8, 1.8, length.out = 30))

  f_gp <- bf(y ~ gp(x1, x2, k = 10, c = 1.5, cov = "exp_quad"))
  p_gp <- c(
    prior(normal(-0.5, 1.0), class = Intercept),
    prior(student_t(3, 0, 2.5), class = sdgp),
    prior(lognormal(log(0.5), 0.5), class = lscale, coef = gpx1x2)
  )

  cpp_opts <- if (.Platform$OS.type == "windows") list("CXXFLAGS += -mno-avx") else list()
  t0 <- proc.time()[["elapsed"]]
  fit_stan <- brm(
    f_gp, data = df_h2h, family = bernoulli(), prior = p_gp,
    backend = "cmdstanr", chains = 4, warmup = 600, iter = 1400, cores = 4,
    stan_model_args = list(cpp_options = cpp_opts),
    silent = 2, refresh = 0, seed = 123
  )
  t_stan <- proc.time()[["elapsed"]] - t0
  ep_stan <- colMeans(posterior_epred(fit_stan, newdata = nd_grid))

  t0 <- proc.time()[["elapsed"]]
  fit_cuda <- brm_cuda(
    f_gp, data = df_h2h, family = bernoulli(), prior = p_gp,
    newdata = nd_grid, chains = 4, warmup = 600, iter = 1400, seed = 123
  )
  t_cuda <- proc.time()[["elapsed"]] - t0
  ep_cuda <- fit_cuda$newdata_pred$epred_mean

  cat(sprintf("  Stan (cmdstanr 4c): %.2f s | brmscuda (1 GPU): %.2f s\n", t_stan, t_cuda))
  cat(sprintf("  30x30 Grid E[p] Pearson r : %.5f\n", cor(ep_stan, ep_cuda)))
  cat(sprintf("  30x30 Grid E[p] RMSE      : %.5f\n", sqrt(mean((ep_stan - ep_cuda)^2))))
}
