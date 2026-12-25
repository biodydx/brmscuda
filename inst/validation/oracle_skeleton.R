# ==============================================================================
# oracle_skeleton.R  (Phase 0 deliverable, plan section 5)
#
# Demonstrates and pins down the exact cmdstanr call chain that the G2
# log-density/gradient parity tests will rely on:
#
#   brms::stancode() + brms::standata()            (front end, no fitting)
#     -> cmdstanr::cmdstan_model(compile_model_methods = TRUE)
#        NOTE: must be a FRESH compile; cmdstanr skips setup of model methods
#        when an up-to-date exe already exists (compile() early-returns).
#     -> CmdStanFit$sample()                       (short run)
#     -> fit$variable_skeleton()                   (parameter layout oracle)
#     -> fit$unconstrain_draws() / unconstrain_variables()
#     -> fit$constrain_variables()
#     -> fit$log_prob(q, jacobian = TRUE) / fit$grad_log_prob(q)
#        NOTE: log_prob/grad_log_prob/constrain_variables take ONE vector q
#        of length D (loop over points; no batched matrix input in 0.9.0).
#
# Writes the reference artifacts for the model into
#   $BRMSCUDA_REF_DIR/stancode/<model>.stan
#   $BRMSCUDA_REF_DIR/standata/<model>.rds
#
# Usage: Rscript inst/validation/oracle_skeleton.R [model_name]
# ==============================================================================

library(brms)
library(cmdstanr)

args <- commandArgs(trailingOnly = TRUE)
model_name <- if (length(args) >= 1) args[[1]] else "oracle_a01_gaussian_re"

ref_dir <- Sys.getenv("BRMSCUDA_REF_DIR", "ref")
dir.create(file.path(ref_dir, "stancode"), showWarnings = FALSE, recursive = TRUE)
dir.create(file.path(ref_dir, "standata"), showWarnings = FALSE, recursive = TRUE)

step <- function(msg) cat("\n== ", msg, " ==\n", sep = "")

# ------------------------------------------------------------------------------
step("1. model spec (small gaussian GLMM: intercept + fixed + 1 RE group)")
set.seed(20261210)
N <- 60L
d <- data.frame(
  y = rnorm(N),
  x = rnorm(N),
  g = factor(sample(1:5, N, replace = TRUE))
)
form <- bf(y ~ 1 + x + (1 | g))
priors <- c(
  prior(normal(0, 2), class = "b"),
  prior(cauchy(0, 2), class = "sd"),
  prior(student_t(3, 0, 5), class = "sigma")
)
fam <- gaussian()

# ------------------------------------------------------------------------------
step("2. brms front end: standata() and stancode() without fitting")
sd_list <- standata(form, data = d, family = fam, prior = priors)
cat("standata elements:\n"); print(names(sd_list))
sc <- stancode(form, data = d, family = fam, prior = priors)
cat("stancode lines:", length(strsplit(sc, "\n")[[1]]), "\n")

stan_file <- file.path(ref_dir, "stancode", paste0(model_name, ".stan"))
writeLines(sc, stan_file)
saveRDS(sd_list, file.path(ref_dir, "standata", paste0(model_name, ".rds")))
cat("wrote:", stan_file, "\n")
cat("wrote:", file.path(ref_dir, "standata", paste0(model_name, ".rds")), "\n")

# ------------------------------------------------------------------------------
step("3. compile with cmdstanr, compile_model_methods = TRUE (fresh exe)")
exe_file <- sub("\\.stan$", ".exe", stan_file)
if (file.exists(exe_file)) file.remove(exe_file)  # force fresh compile
t0 <- Sys.time()
mod <- cmdstan_model(stan_file, compile_model_methods = TRUE)
cat("compiled in", format(difftime(Sys.time(), t0)), "\n")
cat("exe:", mod$exe_file(), "\n")

# ------------------------------------------------------------------------------
step("4. short sampling run to obtain a CmdStanFit")
fit <- mod$sample(
  data = sd_list, chains = 2L,
  iter_warmup = 250L, iter_sampling = 250L,
  seed = 123L, refresh = 0L, show_messages = TRUE
)
cat("lp (mean):", mean(fit$lp()), "\n")
cat("stan variables:\n"); print(fit$metadata()$stan_variables)

# ------------------------------------------------------------------------------
step("5. variable_skeleton(): the layout oracle")
skel <- fit$variable_skeleton()
str(skel, max.level = 1)
D <- length(unlist(skel, use.names = FALSE))
cat("total unconstrained dimension D =", D, "\n")
# skeleton includes transformed parameters and generated quantities; the
# unconstrained dimension equals the parameters-only part:
skel_pars <- fit$variable_skeleton(FALSE, FALSE)
D_pars <- length(unlist(skel_pars, use.names = FALSE))
cat("parameters-only dimension D_pars =", D_pars, "\n")

# ------------------------------------------------------------------------------
step("6. unconstrain_draws() (batch) and unconstrain_variables() (single point)")
ud <- fit$unconstrain_draws()
cat("unconstrain_draws class:", class(ud)[1], "\n")
cat("unconstrain_draws dim:", paste(dim(ud), collapse = " x "), "\n")
cat("unconstrained names:\n"); print(posterior::variables(ud))
ud_mat <- as.matrix(ud)  # chains concatenated in order; row 1 = chain 1 draw 1

# single-point API: constrain_variables() returns a relisted nested list;
# unconstrain_variables() accepts it (subsets to model parameters) and must
# invert it exactly
cv1 <- fit$constrain_variables(as.numeric(ud_mat[1, ]))
u1 <- fit$unconstrain_variables(cv1)
cat("unconstrain_variables(constrain(q)) round-trip max diff:",
    max(abs(u1 - as.numeric(ud_mat[1, ]))), "\n")
stopifnot(max(abs(u1 - as.numeric(ud_mat[1, ]))) < 1e-12)

# ------------------------------------------------------------------------------
step("7. log_prob / grad_log_prob at random and at sampled q")
set.seed(42L)
n_rand <- 50L
Q <- matrix(runif(n_rand * D_pars, -2, 2), nrow = n_rand)
lp_r <- numeric(n_rand)
g_r <- matrix(NA_real_, nrow = n_rand, ncol = D_pars)
for (i in seq_len(n_rand)) {
  lp_r[i] <- fit$log_prob(Q[i, ], jacobian = TRUE)
  g_r[i, ] <- fit$grad_log_prob(Q[i, ], jacobian = TRUE)
}
cat("log_prob range:", range(lp_r), "\n")
cat("grad range:", range(g_r), "\n")
stopifnot(all(is.finite(lp_r)), all(is.finite(g_r)))

# lp without jacobian vs with: differ by the transform log-Jacobians only
lp_nj <- sapply(seq_len(n_rand), function(i) fit$log_prob(Q[i, ], jacobian = FALSE))
cat("max |lp_j - lp_nj| (should be > 0, finite):",
    max(abs(lp_r - lp_nj)), "\n")
stopifnot(all(is.finite(lp_r - lp_nj)), max(abs(lp_r - lp_nj)) > 0)

# at a sampled unconstrained draw, log_prob(jacobian=FALSE) must reproduce lp
lp_at_u1 <- fit$log_prob(as.numeric(ud_mat[1, ]), jacobian = FALSE)
cat("log_prob(ud[1,]) =", lp_at_u1, " vs fit$lp()[1] =", fit$lp()[1], "\n")
stopifnot(abs(lp_at_u1 - fit$lp()[1]) < 1e-12)

# ------------------------------------------------------------------------------
step("8. constrain_variables(): structure")
cv <- fit$constrain_variables(as.numeric(ud_mat[2, ]))
str(cv, max.level = 2)
# compare against the fit's own draws for the same iteration
cat("constrain(lp) vs draws lp__ at same iteration: handled by layout tests later\n")

# ------------------------------------------------------------------------------
step("9. gradient vs central finite differences (sanity of the oracle itself)")
i <- 1L
h <- 1e-6
fd <- numeric(D_pars)
for (j in seq_len(D_pars)) {
  qp <- Q[i, ]; qp[j] <- qp[j] + h
  qm <- Q[i, ]; qm[j] <- qm[j] - h
  fd[j] <- (fit$log_prob(qp, jacobian = FALSE) -
              fit$log_prob(qm, jacobian = FALSE)) / (2 * h)
}
rel <- max(abs(fd - g_r[i, ]) / pmax(1, abs(g_r[i, ])))
cat("max rel diff FD vs grad_log_prob (point 1):", rel, "\n")
stopifnot(rel < 1e-5)

step("ORACLE SKELETON OK")
cat("All calls above are the pinned oracle API for G2.\n")