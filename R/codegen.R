# Model-specific CUDA codegen for the brmscuda general GPU backend
# (plan section 3.4).
#
# Turns an IR (R/ir.R) into three generated files, all keyed by the IR
# structure hash so identical structures reuse compiled artifacts:
#
#   model_<hash>.cuh  -- the `brmscuda_model::Model` struct with a static
#                       logp_grad() matching the brmscuda_nuts.cuh driver
#                       interface. Everything structure-specific is baked in
#                       as constexpr literals: parameter layout/offsets,
#                       constraint transforms + bounds, per-element prior
#                       type codes/args/truncation constants, family dispatch.
#   run_<hash>.cu     -- CUDA translation unit exporting C_engine_dims(),
#                       C_engine_logp_grad() (G2 parity harness, loaded at
#                       runtime by gpu_runner) and C_engine_run() (the full
#                       NUTS sampler launcher, wired in Phase 2 step 5).
#   cpu_ref_main.cpp  -- host-only reference evaluator (compiled with cl/g++,
#                       no CUDA) reading the SAME binary file formats as
#                       gpu_runner, for CPU-side validation + finite-diff.
#
# Data/q/out binary formats (native little-endian, R writeBin/readBin):
#   datafile: int32 N | int32 KC | int32 n_q | int32 has_trials |
#             float64 Xc_row[N*KC] (row-major) | float64 Y[N] |
#             int32 trials[N]  (only when has_trials == 1) |
#             int32 has_re | int32 T | per-term blocks
#               (only when has_re == 1; optional RE block, P3.7 -- the IR's
#               ir$re list, NULL for models without group-level terms. Each
#               term block is int32 N_t | int32 M_t | int32 J_t[N] |
#               float64 Z_t_1[N]; the term-2 block exists only when T == 2)
#   qfile:    float64 q[n_q * D]   (row-major: n_q rows of D)
#   outfile:  float64 lp[n_q] | float64 grad[n_q * D]   (row-major)
#
# Prior truncation constants are baked in as literals computed in R
# (prior_parse.R, stan_target_prior rule) -- engine-header design decision.
# The generated likelihood mirrors Stan's *_glm_lpmf per-observation
# decomposition exactly (bernoulli_logit_glm_lpmf.hpp cutoff branches,
# binomial lchoose constant, poisson lgamma constant, normal_id_glm
# y_scaled form) -- verified against CmdStan 2.38 headers 2026-12-10.

# ---- number formatting ------------------------------------------------------

# Format a double as a C++ literal. Inf/-Inf become the
# std::numeric_limits spellings (portable across MSVC/nvcc/g++).
.brmscuda_fmt_num <- function(x) {
  stopifnot(length(x) == 1L, is.numeric(x))
  if (is.infinite(x)) {
    return(if (x > 0) "std::numeric_limits<double>::infinity()"
                else "-std::numeric_limits<double>::infinity()")
  }
  if (is.nan(x)) {
    stop("brmscuda: cannot codegen a NaN literal", call. = FALSE)
  }
  sprintf("%.17g", x) # 17 significant digits round-trip fp64 exactly
}

# Pad prior args to the engine's 4-slot arg vector, as a C array literal.
.brmscuda_fmt_args4 <- function(args) {
  a <- as.numeric(args)
  if (length(a) > 4L) {
    stop("brmscuda: prior args longer than 4 (", length(a), ")", call. = FALSE)
  }
  a <- c(a, rep(0, 4L - length(a)))
  paste0("{ ", paste(vapply(a, .brmscuda_fmt_num, character(1)),
                     collapse = ", "), " }")
}

# ---- likelihood emission (family x link) ------------------------------------

# C++ lines computing `ll`, `deta`, `dg` (the global-parameter gradient) from
# `eta` for ONE observation, specialized to the model's (family, link) -- both
# constexpr per model, so the generated code needs exactly one path (no runtime
# switch). `dg` feeds the family's global dispersion/shape parameter (gaussian
# sigma, gamma shape, item 8); families without one declare no dg usage.
#
# Canonical links use the FUSED *_lpdf forms (they mirror Stan's *_glm
# primitives, which have numerically distinct cutoff branches). Non-canonical
# links (P3.3: probit/cloglog) compose mu = link_inv(eta) with a plain lpdf and
# apply the chain rule deta = (dll/dmu) * (dmu/deta).
# Scale on which each family density is written. Any other brms mean link goes
# through brmscuda::links::canon().
.BRMSCUDA_CANONICAL_LINK <- c(
  gaussian = "identity", student = "identity", skew_normal = "identity",
  lognormal = "identity", exgaussian = "identity", asym_laplace = "identity",
  zero_inflated_asym_laplace = "identity", shifted_lognormal = "identity",
  hurdle_lognormal = "identity", von_mises = "identity",
  poisson = "log", geometric = "log", negbinomial = "log", negbinomial2 = "log",
  gamma = "log", weibull = "log", exponential = "log", frechet = "log",
  inverse.gaussian = "log", hurdle_poisson = "log", hurdle_negbinomial = "log",
  hurdle_gamma = "log", zero_inflated_poisson = "log",
  zero_inflated_negbinomial = "log", discrete_weibull = "log",
  beta = "logit", beta_binomial = "logit", zero_inflated_beta = "logit",
  zero_one_inflated_beta = "logit", zero_inflated_binomial = "logit",
  zero_inflated_beta_binomial = "logit", bernoulli = "logit", binomial = "logit"
)
.BRMSCUDA_LINK_ENUM <- c(
  identity = "L_IDENTITY", log = "L_LOG", inverse = "L_INVERSE", sqrt = "L_SQRT",
  softplus = "L_SOFTPLUS", squareplus = "L_SQUAREPLUS", "1/mu^2" = "L_INVSQ",
  logit = "L_LOGIT", probit = "L_PROBIT", probit_approx = "L_PROBIT_APPROX",
  cloglog = "L_CLOGLOG", cauchit = "L_CAUCHIT", softit = "L_SOFTIT",
  tan_half = "L_TAN_HALF"
)
# Families whose density lives in brmscuda_links.cuh.
.BRMSCUDA_LINKS_HDR_FAMILIES <- c(
  "shifted_lognormal", "von_mises", "discrete_weibull", "zero_inflated_binomial",
  "zero_inflated_beta_binomial", "zero_inflated_asym_laplace"
)

# TRUE if (family, link) has no dedicated density and needs the adapter.
.brmscuda_link_adapted <- function(fam, link) {
  canon <- .BRMSCUDA_CANONICAL_LINK[fam]
  if (is.na(canon) || identical(unname(canon), link)) return(FALSE)
  !(paste(fam, link) %in% c("gamma inverse", "gamma identity",
                            "poisson identity", "poisson sqrt",
                            "bernoulli probit", "bernoulli cloglog",
                            "binomial probit"))
}
.brmscuda_needs_links_hdr <- function(fam, link) {
  fam %in% .BRMSCUDA_LINKS_HDR_FAMILIES || .brmscuda_link_adapted(fam, link)
}

.brmscuda_adapted_lik_lines <- function(ir) {
  fam <- ir$family$name
  en <- .BRMSCUDA_LINK_ENUM[ir$family$link]
  if (is.na(en)) {
    stop("brmscuda: codegen has no link function for link '", ir$family$link,
         "' (family ", fam, ")", call. = FALSE)
  }
  zero <- paste0("deta = 0.0;", if (!is.null(ir$global)) " dg = 0.0;",
                 if (!is.null(ir$global2)) " dg2 = 0.0;",
                 if (!is.null(ir$global3)) " dg3 = 0.0;")
  if (fam %in% c("bernoulli", "binomial")) {
    # Composed on the mu scale: mu = 0 and mu = 1 are valid arguments.
    call <- if (fam == "bernoulli") "bernoulli_lpdf(data.Y[n], mu_l, &dmu_l)"
            else "binomial_lpdf(data.Y[n], (double)data.trials[n], mu_l, &dmu_l)"
    return(c(
      "      {",
      "        double dc_l = 0.0, dmu_l = 0.0;",
      sprintf("        const double mu_l = brmscuda::links::inv_link(brmscuda::links::%s, eta, &dc_l);", en),
      "        if (mu_l >= 0.0 && mu_l <= 1.0) {",
      sprintf("          ll = %s;", call),
      "          deta = (dc_l == 0.0) ? 0.0 : dmu_l * dc_l;",
      sprintf("        } else { ll = -kInf; %s }", zero),
      "      }"
    ))
  }
  canon <- unname(.BRMSCUDA_CANONICAL_LINK[fam])
  ir$family$link <- canon
  inner <- gsub("\\beta\\b", "eta_l", .brmscuda_lik_lines(ir), perl = TRUE)
  # These densities do not use mu at the inflated values, so an invalid mu
  # must not reject the point there.
  skip <- if (grepl("^hurdle_", fam) ||
              fam %in% c("zero_inflated_beta", "zero_inflated_asym_laplace")) {
    "data.Y[n] == 0.0"
  } else if (fam == "zero_one_inflated_beta") {
    "data.Y[n] == 0.0 || data.Y[n] == 1.0"
  } else NULL
  c(
    "      {",
    "        double dc_l = 0.0;",
    sprintf("        %sdouble eta_l = brmscuda::links::canon(brmscuda::links::%s, brmscuda::links::%s, eta, &dc_l);",
            if (is.null(skip)) "const " else "",
            c(identity = "C_IDENTITY", log = "C_LOG", logit = "C_LOGIT")[[canon]], en),
    if (!is.null(skip)) sprintf("        if (%s) { eta_l = 0.0; dc_l = 0.0; }", skip),
    "        if (eta_l == eta_l) {",
    paste0("    ", inner),
    "          deta *= dc_l;",
    sprintf("        } else { ll = -kInf; %s }", zero),
    "      }"
  )
}

.brmscuda_lik_lines <- function(ir, fast_gauss = FALSE) {
  fam <- ir$family$name
  link <- ir$family$link
  if (!is.null(ir$cens_trunc)) {
    ct <- ir$cens_trunc
    dg_arg <- if (!is.null(ir$global)) "&dg" else "nullptr"
    xg_arg <- if (!is.null(ir$global)) "x_g" else "0.0"
    cens_expr <- if (isTRUE(ct$has_cens)) "data.obs_i[(size_t)n * data.n_obs_i_cols + CT_CENS_OI]" else "0"
    rc_expr <- if (isTRUE(ct$has_rcens)) "data.obs_d[(size_t)n * data.n_obs_d_cols + CT_RCENS_OD]" else "0.0"
    lb_expr <- if (isTRUE(ct$has_trunc)) "data.obs_d[(size_t)n * data.n_obs_d_cols + CT_LB_OD]" else "-kInf"
    ub_expr <- if (isTRUE(ct$has_trunc)) "data.obs_d[(size_t)n * data.n_obs_d_cols + CT_UB_OD]" else "kInf"
    return(c(sprintf(
      "      ll = brmscuda::censtrunc::cens_trunc_lpdf(FAMILY, %s, data.Y[n], %s, %s, %s, %s, %s, eta, %s, &deta, %s);",
      if (isTRUE(ct$is_discrete)) "true" else "false",
      cens_expr, rc_expr,
      if (isTRUE(ct$has_trunc)) "true" else "false",
      lb_expr, ub_expr, xg_arg, dg_arg
    )))
  }
  if (!is.null(ir$se)) {
    xg2_arg <- if (!is.null(ir$global2)) "x_g2" else "0.0"
    dg2_arg <- if (!is.null(ir$global2)) "&dg2" else "nullptr"
    return(c(sprintf(
      "      ll = brmscuda::measerr::se_eval_lpdf(FAMILY, SE_HAS_SIGMA, data.Y[n], eta, x_g, %s, data.obs_d[(size_t)n * data.n_obs_d_cols + SE_OBS_D], &deta, &dg, %s);",
      xg2_arg, dg2_arg
    )))
  }
  if (!is.null(ir$mi)) {
    xg2_arg <- if (!is.null(ir$global2)) "x_g2" else "0.0"
    dg2_arg <- if (!is.null(ir$global2)) "&dg2" else "nullptr"
    return(c(sprintf(
      "      ll = brmscuda::measerr::mi_eval_lpdf_dy(FAMILY, y_n_mi, eta, x_g, %s, &deta, &dg, %s, &dy_mi);",
      xg2_arg, dg2_arg
    )))
  }
  if (.brmscuda_link_adapted(fam, link)) return(.brmscuda_adapted_lik_lines(ir))
  zl <- function(dp) if (!is.null(dp) && identical(dp$link, "logit")) "true" else "false"
  if (fam == "shifted_lognormal") {
    return("      ll = brmscuda::links::shifted_lognormal_lpdf(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);")
  }
  if (fam == "von_mises") {
    return("      ll = brmscuda::links::von_mises_lpdf(data.Y[n], eta, x_g, &deta, &dg);")
  }
  if (fam == "discrete_weibull") {
    return("      ll = brmscuda::links::discrete_weibull_lpmf(data.Y[n], eta, x_g, &deta, &dg);")
  }
  if (fam == "zero_inflated_binomial") {
    return(sprintf("      ll = brmscuda::links::zi_binomial_lpmf<%s>(data.Y[n], (double)data.trials[n], eta, x_g, &deta, &dg);",
                   zl(ir$dpar1)))
  }
  if (fam == "zero_inflated_beta_binomial") {
    return(sprintf("      ll = brmscuda::links::zi_beta_binomial_lpmf<%s>(data.Y[n], (double)data.trials[n], eta, x_g, x_g2, &deta, &dg, &dg2);",
                   zl(ir$dpar2)))
  }
  if (fam == "zero_inflated_asym_laplace") {
    # A predicted zi arrives on the probability scale (third slot).
    return("      ll = brmscuda::links::zi_asym_laplace_lpdf<false>(data.Y[n], eta, x_g, x_g2, x_g3, &deta, &dg, &dg2, &dg3);")
  }
  # Canonical (fused) forms.
  if (fam == "gaussian" && link == "identity") {
    if (isTRUE(fast_gauss)) {
      return(c("      ll = normal_lpdf_fast(data.Y[n], eta, g_inv_sig, g_inv_sig2, g_log_c, &deta, &dg);"))
    }
    return(c("      ll = normal_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "gamma" && link == "log") {
    # Item 8: gamma(log) -- Stan model block is mu = exp(eta);
    # target += gamma_lpdf(Y | shape, shape ./ mu). The engine's fused form
    # takes (y, eta, shape) with rate = shape * exp(-eta).
    return(c("      ll = gamma_log_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "gamma" && link == "inverse") {
    return(c("      ll = brmscuda::families::gamma_inv_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "gamma" && link == "identity") {
    return(c("      ll = brmscuda::families::gamma_id_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "exponential" && link == "log") {
    return(c("      ll = brmscuda::families::exponential_log_lpdf(data.Y[n], eta, &deta);"))
  }
  if (fam == "geometric" && link == "log") {
    if (!is.null(ir$rate)) {
      return(c("      ll = brmscuda::families::negbinomial_log_lpdf(data.Y[n], eta + log(rate_denom), rate_denom, &deta, nullptr);"))
    }
    return(c("      ll = brmscuda::families::geometric_log_lpdf(data.Y[n], eta, &deta);"))
  }
  if (fam == "lognormal" && link == "identity") {
    return(c("      ll = brmscuda::families::lognormal_id_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "weibull" && link == "log") {
    return(c("      ll = brmscuda::families::weibull_log_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "negbinomial" && link == "log") {
    if (!is.null(ir$rate)) {
      return(c(
        "      ll = brmscuda::families::negbinomial_log_lpdf(data.Y[n], eta + log(rate_denom), x_g * rate_denom, &deta, &dg);",
        "      dg *= rate_denom;"
      ))
    }
    return(c("      ll = brmscuda::families::negbinomial_log_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "negbinomial2" && link == "log") {
    if (!is.null(ir$rate)) {
      return(c(
        "      ll = brmscuda::families::negbinomial2_log_lpdf(data.Y[n], eta + log(rate_denom), x_g / rate_denom, &deta, &dg);",
        "      dg /= rate_denom;"
      ))
    }
    return(c("      ll = brmscuda::families::negbinomial2_log_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "beta" && link == "logit") {
    return(c("      ll = brmscuda::families::beta_logit_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "student" && link == "identity") {
    return(c("      ll = brmscuda::families::student_t_lik_lpdf(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);"))
  }
  if (fam == "skew_normal" && link == "identity") {
    return(c("      ll = brmscuda::families::skew_normal_lik_lpdf(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);"))
  }
  if (fam == "bernoulli" && link == "logit") {
    return(c("      ll = bernoulli_logit_lpdf(data.Y[n], eta, &deta);"))
  }
  if (fam == "binomial" && link == "logit") {
    return(c("      ll = binomial_logit_lpdf(data.Y[n], (double)data.trials[n],",
             "                                   eta, &deta);"))
  }
  if (fam == "poisson" && link == "log") {
    if (!is.null(ir$rate)) {
      return(c("      ll = poisson_log_lpdf(data.Y[n], eta + log(rate_denom), &deta);"))
    }
    return(c("      ll = poisson_log_lpdf(data.Y[n], eta, &deta);"))
  }
  if (fam == "poisson" && link == "identity") {
    if (!is.null(ir$rate)) {
      return(c(
        "      ll = brmscuda::families::poisson_id_lpdf(data.Y[n], eta * rate_denom, &deta);",
        "      deta *= rate_denom;"
      ))
    }
    return(c("      ll = brmscuda::families::poisson_id_lpdf(data.Y[n], eta, &deta);"))
  }
  if (fam == "poisson" && link == "sqrt") {
    if (!is.null(ir$rate)) {
      return(c(
        "      { const double rate_sd = sqrt(rate_denom); ll = brmscuda::families::poisson_sqrt_lpdf(data.Y[n], eta * rate_sd, &deta); deta *= rate_sd; }"
      ))
    }
    return(c("      ll = brmscuda::families::poisson_sqrt_lpdf(data.Y[n], eta, &deta);"))
  }
  if (fam %in% c("cumulative", "sratio", "cratio", "acat")) {
    ord_fn <- paste0("brmscuda::ordinal::", fam, "_lpmf")
    return(c(
      sprintf("      ll = %s(ORD_LINK, (int)data.Y[n], eta, ORD_NTHRES, thres_n, &deta, dthres_n);", ord_fn)
    ))
  }
  if (fam == "categorical") {
    return(c(
      "      ll = brmscuda::categorical::categorical_logit_lpmf(CAT_NCAT, (int)data.Y[n], eta_cat, deta_cat);"
    ))
  }
  if (fam == "hurdle_poisson" && link == "log") {
    fn <- if (!is.null(ir$dpar1) && identical(ir$dpar1$link, "logit"))
      "hurdle_poisson_log_logit_lpdf" else "hurdle_poisson_log_lpdf"
    return(c(sprintf("      ll = brmscuda::zihurdle::%s(data.Y[n], eta, x_g, &deta, &dg);", fn)))
  }
  if (fam == "hurdle_negbinomial" && link == "log") {
    fn <- if (!is.null(ir$dpar2) && identical(ir$dpar2$link, "logit"))
      "hurdle_negbinomial_log_logit_lpdf" else "hurdle_negbinomial_log_lpdf"
    return(c(sprintf("      ll = brmscuda::zihurdle::%s(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);", fn)))
  }
  if (fam == "hurdle_gamma" && link == "log") {
    fn <- if (!is.null(ir$dpar2) && identical(ir$dpar2$link, "logit"))
      "hurdle_gamma_log_logit_lpdf" else "hurdle_gamma_log_lpdf"
    return(c(sprintf("      ll = brmscuda::zihurdle::%s(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);", fn)))
  }
  if (fam == "hurdle_lognormal" && link == "identity") {
    fn <- if (!is.null(ir$dpar2) && identical(ir$dpar2$link, "logit"))
      "hurdle_lognormal_id_logit_lpdf" else "hurdle_lognormal_id_lpdf"
    return(c(sprintf("      ll = brmscuda::zihurdle::%s(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);", fn)))
  }
  if (fam == "zero_inflated_poisson" && link == "log") {
    fn <- if (!is.null(ir$dpar1) && identical(ir$dpar1$link, "logit"))
      "zero_inflated_poisson_log_logit_lpdf" else "zero_inflated_poisson_log_lpdf"
    return(c(sprintf("      ll = brmscuda::zihurdle::%s(data.Y[n], eta, x_g, &deta, &dg);", fn)))
  }
  if (fam == "zero_inflated_negbinomial" && link == "log") {
    fn <- if (!is.null(ir$dpar2) && identical(ir$dpar2$link, "logit"))
      "zero_inflated_negbinomial_log_logit_lpdf" else "zero_inflated_negbinomial_log_lpdf"
    return(c(sprintf("      ll = brmscuda::zihurdle::%s(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);", fn)))
  }
  if (fam == "zero_inflated_beta" && link == "logit") {
    fn <- if (!is.null(ir$dpar2) && identical(ir$dpar2$link, "logit"))
      "zero_inflated_beta_logit_logit_lpdf" else "zero_inflated_beta_logit_lpdf"
    return(c(sprintf("      ll = brmscuda::zihurdle::%s(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);", fn)))
  }
  if (fam == "zero_one_inflated_beta" && link == "logit") {
    return(c("      ll = brmscuda::zihurdle::zero_one_inflated_beta_logit_lpdf(data.Y[n], eta, x_g, x_g2, x_g3, &deta, &dg, &dg2, &dg3);"))
  }
  if (fam == "asym_laplace" && link == "identity") {
    return(c("      ll = brmscuda::families_extra::asym_laplace_id_lpdf(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);"))
  }
  if (fam == "frechet" && link == "log") {
    return(c("      ll = brmscuda::families_extra::frechet_log_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "inverse.gaussian" && link == "log") {
    return(c("      ll = brmscuda::families_extra::inv_gaussian_log_lpdf(data.Y[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "beta_binomial" && link == "logit") {
    return(c("      ll = brmscuda::families_extra::beta_binomial_logit_lpmf(data.Y[n], (double)data.trials[n], eta, x_g, &deta, &dg);"))
  }
  if (fam == "exgaussian" && link == "identity") {
    return(c("      ll = brmscuda::families_extra::exgaussian_id_lpdf(data.Y[n], eta, x_g, x_g2, &deta, &dg, &dg2);"))
  }
  # Non-canonical (composed) forms.
  if (link == "probit") {
    link_fn <- "link_probit"
  } else if (link == "cloglog") {
    link_fn <- "link_cloglog"
  } else {
    stop("brmscuda: codegen has no link function for link '", link,
         "' (family ", fam, ")", call. = FALSE)
  }
  if (fam == "bernoulli") {
    fam_lpdf <- "bernoulli_lpdf"
    trials_arg <- ""
  } else if (fam == "binomial") {
    fam_lpdf <- "binomial_lpdf"
    trials_arg <- "(double)data.trials[n], "
  } else {
    stop("brmscuda: codegen has no plain lpdf for family '", fam,
         "' with link '", link, "'", call. = FALSE)
  }
  c(
    "      {",
    "        double dmu_deta = 0.0, dldm = 0.0;",
    sprintf("        double mu = %s(eta, &dmu_deta);", link_fn),
    sprintf("        ll = %s(data.Y[n], %smu, &dldm);", fam_lpdf, trials_arg),
    "        deta = dldm * dmu_deta;",
    "      }"
  )
}

# ---- model_<hash>.cuh -------------------------------------------------------

# Group-level terms 3.. live in the obs_i / obs_d pools: redirect the pointers.
.brmscuda_pool_re_access <- function(txt, re) {
  if (is.null(re) || re$T < 3L) return(txt)
  for (t in seq.int(3L, re$T)) {
    if (re$mm_K[t] > 0L) next
    od <- sprintf("data.obs_d[(size_t)n * data.n_obs_d_cols + %d", re$mm_od_off[t])
    txt <- gsub(sprintf("data.J_%d[n]", t),
                sprintf("data.obs_i[(size_t)n * data.n_obs_i_cols + %d]", re$mm_oi_off[t]),
                txt, fixed = TRUE)
    txt <- gsub(sprintf("data.Z_%d[(size_t)m * data.N + n]", t), paste0(od, " + m]"),
                txt, fixed = TRUE)
    txt <- gsub(sprintf("data.Z_%d[(size_t)data.N + n]", t), paste0(od, " + 1]"),
                txt, fixed = TRUE)
    txt <- gsub(sprintf("data.Z_%d[n]", t), paste0(od, "]"), txt, fixed = TRUE)
    if (grepl(sprintf("data\\.J(by)?_%d\\b|data\\.Z_%d\\b", t, t), txt, perl = TRUE)) {
      stop("brmscuda: internal error, unmapped access to group-level term ", t, call. = FALSE)
    }
  }
  txt
}

# Dimension-dependent constant of the HSGP spectral densities.
.brmscuda_spd_base <- function(cov_code, Dgp) {
  d <- as.numeric(Dgp)
  if (cov_code == 0L) return((2 * pi)^(0.5 * d))
  if (cov_code == 1L) return((2^d * pi^(0.5 * d) * gamma(0.5 * (d + 3)) * 3^1.5) / (0.5 * sqrt(pi)))
  if (cov_code == 2L) return((2^d * pi^(0.5 * d) * gamma(0.5 * (d + 5)) * 5^2.5) / (0.75 * sqrt(pi)))
  (2^d * pi^(0.5 * d) * gamma(0.5 * (d + 1))) / sqrt(pi)
}

# Families whose density takes the logit of dpar 1 / 2 / 3 directly.
.BRMSCUDA_RAW_LOGIT_DPAR <- list(
  c("hurdle_poisson", "zero_inflated_poisson", "zero_inflated_binomial"),
  c("hurdle_negbinomial", "hurdle_gamma", "hurdle_lognormal",
    "zero_inflated_negbinomial", "zero_inflated_beta", "zero_inflated_beta_binomial"),
  character(0)
)

.brmscuda_codegen_model_text <- function(ir) {
  if (!is.null(ir$linear)) return(.brmscuda_codegen_linear_text(ir))
  if (!is.null(ir$mv)) return(.brmscuda_codegen_mv_model_text(ir))
  if (!is.null(ir$nl)) return(.brmscuda_codegen_nl_model_text(ir))
  if (!is.null(ir$mixture)) return(.brmscuda_codegen_mixture_model_text(ir))
  if (!is.null(ir$arma)) return(.brmscuda_codegen_arma_model_text(ir))
  h <- ir$structure_hash
  D <- as.integer(ir$D)
  KC <- as.integer(ir$Kc)
  D_P <- max(D, 1L)
  KC_P <- max(KC, 1L)
  fam <- ir$family$name
  fam_code <- as.integer(ir$family$code)
  has_i <- isTRUE(ir$has_intercept)
  has_off <- isTRUE(ir$likelihood$has_offsets)
  has_wt <- isTRUE(ir$likelihood$has_weights)
  # Item 8/9b/12/19/25: family global parameter descriptors, constant() scalars,
  # and predicted distributional parameters (dpar1, dpar2, dpar3).
  gpar <- ir$global
  has_s <- !is.null(gpar)
  gpar2 <- ir$global2
  has_s2 <- !is.null(gpar2)
  gpar3 <- ir$global3
  has_s3 <- !is.null(gpar3)
  dpar1 <- ir$dpar1
  has_dpar1 <- !is.null(dpar1)
  dpar2 <- ir$dpar2
  has_dpar2 <- !is.null(dpar2)
  dpar3 <- ir$dpar3
  has_dpar3 <- !is.null(dpar3)
  has_any_dpar <- has_dpar1 || has_dpar2 || has_dpar3
  consts <- ir$constants
  const_i <- has_i && !is.null(consts) && !is.null(consts[["Intercept"]])
  const_s <- has_s && !has_dpar1 && !is.null(consts) && !is.null(consts[[gpar$name]])
  const_s2 <- has_s2 && !has_dpar2 && !is.null(consts) && !is.null(consts[[gpar2$name]])
  const_s3 <- has_s3 && !has_dpar3 && !is.null(consts) && !is.null(consts[[gpar3$name]])
  ord <- ir$ordinal
  has_ord <- !is.null(ord)
  has_i_free <- has_i && !const_i && !has_ord
  has_s_free <- has_s && !has_dpar1 && !const_s
  has_s2_free <- has_s2 && !has_dpar2 && !const_s2
  has_s3_free <- has_s3 && !has_dpar3 && !const_s3

  # Logit-dpar pass-through for ZI/hurdle families where brms passes the logit
  # linear predictor directly into *_logit_lpmf / *_logit_lpdf.
  dpar1_raw_logit <- has_dpar1 && identical(dpar1$link, "logit") &&
    fam %in% .BRMSCUDA_RAW_LOGIT_DPAR[[1L]]
  dpar2_raw_logit <- has_dpar2 && identical(dpar2$link, "logit") &&
    fam %in% .BRMSCUDA_RAW_LOGIT_DPAR[[2L]]

  shr <- ir$shrinkage
  has_shr <- !is.null(shr)
  p_map <- stats::setNames(ir$params, vapply(ir$params, function(p) p$name, character(1)))
  b_par_nm <- if (has_shr) "zb" else "b"
  pb <- if (KC > 0L) p_map[[b_par_nm]] else NULL
  pi_ <- if (has_i_free) p_map[["Intercept"]] else NULL
  ps <- if (has_s_free) p_map[[gpar$name]] else NULL
  ps2 <- if (has_s2_free) p_map[[gpar2$name]] else NULL
  ps3 <- if (has_s3_free) p_map[[gpar3$name]] else NULL
  stopifnot(KC == 0L || identical(pb$name, b_par_nm),
            is.null(pi_) || identical(pi_$name, "Intercept"),
            is.null(ps) || identical(ps$name, gpar$name),
            is.null(ps2) || identical(ps2$name, gpar2$name),
            is.null(ps3) || identical(ps3$name, gpar3$name))

  # Helper for Item 19 dpar codegen metadata
  dpar_meta <- function(dp, idx) {
    if (is.null(dp)) return(NULL)
    kc_d <- as.integer(dp$Kc)
    kc_dp <- max(kc_d, 1L)
    has_id <- isTRUE(dp$has_intercept)
    const_id <- has_id && !is.null(dp$const_int)
    has_id_free <- has_id && !const_id
    pb_d <- if (kc_d > 0L) p_map[[paste0("b_", dp$name)]] else NULL
    pi_d <- if (has_id_free) p_map[[paste0("Intercept_", dp$name)]] else NULL
    descs_d <- dp$priors$b$descs
    if (kc_d > 0L) {
      tb <- vapply(descs_d, function(d) as.integer(d$type), integer(1))
      ab <- vapply(descs_d, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      ab <- paste0("  ", ab, c(rep(",", kc_dp - 1L), ""))
      trb <- vapply(descs_d, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    } else {
      tb <- 0L; ab <- "  { 0, 0, 0, 0 }"; trb <- "0"
    }
    di_d <- if (has_id_free) dp$priors$Intercept else NULL
    if (is.null(di_d)) di_d <- list(type = 0L, args = numeric(0), trunc = 0)
    list(idx = idx, dp = dp, kc = kc_d, kc_p = kc_dp,
         has_i = has_id, const_i = const_id, has_i_free = has_id_free,
         pb = pb_d, pi = pi_d, tb = tb, ab = ab, trb = trb, di = di_d)
  }
  dm1 <- dpar_meta(dpar1, 1L)
  dm2 <- dpar_meta(dpar2, 2L)
  dm3 <- dpar_meta(dpar3, 3L)
  dpar_list <- Filter(Negate(is.null), list(dm1, dm2, dm3))

  # Item 20: smooth metadata (NULL for non-smooth models -> byte-identical)
  sm <- ir$smooth
  has_sm <- !is.null(sm)
  sm_Ks <- if (has_sm) as.integer(sm$Ks) else 0L
  sm_Ks_p <- max(sm_Ks, 1L)
  sm_pb <- if (has_sm && sm_Ks > 0L) p_map[["bs"]] else NULL
  sm_bs_tb <- sm_bs_ab <- sm_bs_trb <- NULL
  sm_blocks <- list()
  sm_sds_info <- list()
  if (has_sm) {
    if (sm_Ks > 0L) {
      bs_d <- sm$priors$bs
      sm_bs_tb <- vapply(bs_d, function(d) as.integer(d$type), integer(1))
      sm_bs_ab <- vapply(bs_d, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      sm_bs_ab <- paste0("  ", sm_bs_ab, c(rep(",", sm_Ks_p - 1L), ""))
      sm_bs_trb <- vapply(bs_d, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    }
    b_idx <- 0L
    for (i in seq_len(sm$S)) {
      ti <- sm$terms[[i]]
      if (ti$nb > 0L) {
        p_sds <- p_map[[sprintf("sds_%d", i)]]
        sm_sds_info[[length(sm_sds_info) + 1L]] <- list(
          term_i = i, nb = as.integer(ti$nb),
          off = as.integer(p_sds$q_offset),
          prior = ti$sds_prior
        )
        for (j in seq_len(ti$nb)) {
          b_idx <- b_idx + 1L
          p_zs <- p_map[[sprintf("zs_%d_%d", i, j)]]
          sm_blocks[[b_idx]] <- list(
            b = b_idx, term_i = i, basis_j = j,
            knots = as.integer(ti$knots[j]),
            zs_off = as.integer(p_zs$q_offset),
            obs_off = as.integer(ti$obs_offs[j])
          )
        }
      }
    }
  }

  # Item 21: GP / HSGP metadata (NULL for non-GP models -> byte-identical)
  gp <- ir$gp
  has_gp <- !is.null(gp)
  gp_subs <- list()
  gp_terms_meta <- list()
  has_exact_gp <- FALSE
  has_hsgp <- FALSE
  exact_max_m <- 0L
  n_exact_subs <- 0L
  if (has_gp) {
    sub_idx <- 0L
    for (i in seq_len(gp$G)) {
      gi <- gp$terms[[i]]
      p_sd <- p_map[[sprintf("sdgp_%d", i)]]
      p_ls <- p_map[[sprintf("lscale_%d", i)]]
      sd_tb <- vapply(gi$sdgp_priors, function(d) as.integer(d$type), integer(1))
      sd_ab <- vapply(gi$sdgp_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      sd_ab <- paste0("  ", sd_ab, c(rep(",", gi$Kgp - 1L), ""))
      sd_trb <- vapply(gi$sdgp_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
      n_ls <- gi$Kgp * gi$Dls
      ls_tb <- vapply(gi$lscale_priors, function(d) as.integer(d$type), integer(1))
      ls_ab <- vapply(gi$lscale_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      ls_ab <- paste0("  ", ls_ab, c(rep(",", n_ls - 1L), ""))
      ls_trb <- vapply(gi$lscale_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
      gp_terms_meta[[i]] <- list(
        i = i, Kgp = gi$Kgp, Dgp = gi$Dgp, Dls = gi$Dls, n_ls = n_ls,
        is_hsgp = gi$is_hsgp, cov_code = gi$cov_code,
        off_sd = as.integer(p_sd$q_offset), off_ls = as.integer(p_ls$q_offset),
        sd_tb = sd_tb, sd_ab = sd_ab, sd_trb = sd_trb,
        ls_tb = ls_tb, ls_ab = ls_ab, ls_trb = ls_trb
      )
      for (k in seq_len(gi$Kgp)) {
        sub_idx <- sub_idx + 1L
        sb <- gi$subs[[k]]
        zk_nm <- if (gi$Kgp == 1L) sprintf("zgp_%d", i) else sprintf("zgp_%d_%d", i, k)
        p_z <- p_map[[zk_nm]]
        if (!gi$is_hsgp) {
          has_exact_gp <- TRUE
          n_exact_subs <- n_exact_subs + 1L
          if (sb$Nsubgp > exact_max_m) exact_max_m <- as.integer(sb$Nsubgp)
        } else {
          has_hsgp <- TRUE
        }
        gp_subs[[sub_idx]] <- list(
          s = sub_idx, term_i = i, k = k,
          is_hsgp = gi$is_hsgp, cov_code = gi$cov_code,
          Dgp = gi$Dgp, Dls = gi$Dls,
          M = as.integer(sb$z_size),
          off_z = as.integer(p_z$q_offset),
          obs_d_off = as.integer(sb$obs_d_off),
          obs_i_col = as.integer(sb$obs_i_col),
          aux_d_off = as.integer(sb$aux_d_off),
          has_cgp = isTRUE(sb$has_cgp)
        )
      }
    }
  }
  hsgp_subs <- if (has_hsgp) Filter(function(g) g$is_hsgp, gp_subs) else list()
  exact_subs <- if (has_exact_gp) Filter(function(g) !g$is_hsgp, gp_subs) else list()
  use_fp32_hsgp_pack <- .brmscuda_use_fp32_hsgp_pack(ir)
  use_fp32_sm_pack <- .brmscuda_use_fp32_sm_pack(ir)
  fuse_hsgp_red <- has_hsgp && length(hsgp_subs) == 1L &&
    hsgp_subs[[1L]]$Dls == 1L && !has_dpar1
  fast_gauss_lik <- (fam == "gaussian" && ir$family$link == "identity" &&
    !has_dpar1 && is.null(ir$se) && is.null(ir$cens_trunc) && is.null(ir$mi))
  pure_hsgp_fast <- has_hsgp && !has_exact_gp && !has_sm && !has_any_dpar &&
    is.null(ir$re) && is.null(ir$mo) && is.null(ir$me) && is.null(ir$ordinal) &&
    is.null(ir$categorical) && is.null(ir$shrinkage) && !has_s2_free && !has_s3_free &&
    is.null(ir$mi)
  total_sm_knots <- if (has_sm && length(sm_blocks)) sum(vapply(sm_blocks, function(sb) sb$knots, integer(1))) else 0L
  sm_m_tot <- sm_Ks + total_sm_knots
  pure_fe_sm_fast <- !has_hsgp && !has_exact_gp && !has_any_dpar &&
    is.null(ir$re) && is.null(ir$mo) && is.null(ir$me) && is.null(ir$ordinal) &&
    is.null(ir$categorical) && is.null(ir$shrinkage) && !has_s2_free && !has_s3_free &&
    is.null(ir$mi) && is.null(ir$arma) && KC <= 32L && total_sm_knots <= 8L
  coop_sm_fast <- has_sm && !has_hsgp && !has_exact_gp && !has_any_dpar &&
    is.null(ir$re) && is.null(ir$mo) && is.null(ir$me) && is.null(ir$ordinal) &&
    is.null(ir$categorical) && is.null(ir$shrinkage) && !has_s2_free && !has_s3_free &&
    is.null(ir$mi) && is.null(ir$arma) &&
    is.null(ir$rate) && is.null(ir$cens_trunc) && is.null(ir$se) &&
    KC <= 32L && total_sm_knots > 8L
  prior_norm_const <- function(type, args) {
    tp <- as.integer(type)
    if (tp == 1L) return(-log(args[2L]) - 0.5 * log(2 * pi))
    if (tp == 2L) return(lgamma(0.5 * (args[1L] + 1)) - lgamma(0.5 * args[1L]) -
                           0.5 * log(args[1L] * pi) - log(args[3L]))
    if (tp == 3L) return(-log(args[2L]) - log(pi))
    if (tp == 4L) return(-log(2 * args[2L]))
    if (tp == 5L) return(log(args[1L]))
    if (tp == 6L) return(args[1L] * log(args[2L]) - lgamma(args[1L]))
    if (tp == 8L) return(args[1L] * log(args[2L]) - lgamma(args[1L]))
    if (tp == 9L) return(-log(args[2L]) - 0.5 * log(2 * pi))
    if (tp == 10L) return(lgamma(args[1L] + args[2L]) - lgamma(args[1L]) - lgamma(args[2L]))
    if (tp == 11L) return(-log(args[2L]))
    0.0
  }

  # Item 22: monotonic effects (mo()) metadata on mu
  has_mo <- !is.null(ir$mo)
  mo <- ir$mo
  mo_bsp_p <- NULL
  mo_bsp_tb <- NULL; mo_bsp_ab <- NULL; mo_bsp_trb <- NULL
  mo_simos <- list()
  if (has_mo) {
    mo_bsp_p <- p_map[["bsp"]]
    mo_bsp_tb <- vapply(mo$bsp_priors, function(d) as.integer(d$type), integer(1))
    mo_bsp_ab <- vapply(mo$bsp_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    mo_bsp_ab <- paste0("  ", mo_bsp_ab, c(rep(",", mo$Ksp - 1L), ""))
    mo_bsp_trb <- vapply(mo$bsp_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    mo_simos <- lapply(seq_len(mo$Imo), function(m) {
      pm <- p_map[[sprintf("simo_%d", m)]]
      list(m = m, K = as.integer(mo$Jmo[m]), off = as.integer(pm$q_offset),
           oi_col = as.integer(mo$xmo_obs_i_cols[m]),
           ad_off = as.integer(mo$con_aux_d_offs[m]))
    })
  }

  # Item 23: ordinal + cs() metadata
  ord_int_p <- NULL; ord_bcs_p <- NULL
  ord_int_tb <- NULL; ord_int_ab <- NULL; ord_int_trb <- NULL
  ord_bcs_tb <- NULL; ord_bcs_ab <- NULL; ord_bcs_trb <- NULL
  if (has_ord) {
    ord_int_p <- p_map[["Intercept"]]
    ord_int_tb <- vapply(ord$int_priors, function(d) as.integer(d$type), integer(1))
    ord_int_ab <- vapply(ord$int_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    ord_int_ab <- paste0("  ", ord_int_ab, c(rep(",", ord$nthres - 1L), ""))
    ord_int_trb <- vapply(ord$int_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    if (ord$Kcs > 0L) {
      ord_bcs_p <- p_map[["bcs"]]
      ord_bcs_tb <- vapply(ord$bcs_priors, function(d) as.integer(d$type), integer(1))
      ord_bcs_ab <- vapply(ord$bcs_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      ord_bcs_ab <- paste0("  ", ord_bcs_ab, c(rep(",", ord$Kcs - 1L), ""))
      ord_bcs_trb <- vapply(ord$bcs_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    }
  }

  # Item 24: categorical per-category linear predictors
  cat_ir <- ir$categorical
  has_cat <- !is.null(cat_ir)
  has_rate <- !is.null(ir$rate)
  ct_ir <- ir$cens_trunc
  has_ct <- !is.null(ct_ir)
  se_ir <- ir$se
  has_se <- !is.null(se_ir)
  mi_ir <- ir$mi
  has_mi <- !is.null(mi_ir)
  me_ir <- ir$me
  has_me <- !is.null(me_ir)
  me_bsp_p <- NULL; me_bsp_tb <- NULL; me_bsp_ab <- NULL; me_bsp_trb <- NULL
  me_mm_p <- NULL; me_mm_tb <- NULL; me_mm_ab <- NULL; me_mm_trb <- NULL
  me_sm_p <- NULL; me_sm_tb <- NULL; me_sm_ab <- NULL; me_sm_trb <- NULL
  me_z_offs <- NULL
  if (has_me) {
    me_bsp_p <- p_map[["bsp"]]
    me_bsp_tb <- vapply(me_ir$bsp_priors, function(d) as.integer(d$type), integer(1))
    me_bsp_ab <- vapply(me_ir$bsp_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    me_bsp_ab <- paste0("  ", me_bsp_ab, c(rep(",", me_ir$Ksp - 1L), ""))
    me_bsp_trb <- vapply(me_ir$bsp_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    me_mm_p <- p_map[["meanme_1"]]
    me_mm_tb <- vapply(me_ir$meanme_priors, function(d) as.integer(d$type), integer(1))
    me_mm_ab <- vapply(me_ir$meanme_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    me_mm_ab <- paste0("  ", me_mm_ab, c(rep(",", me_ir$Mme - 1L), ""))
    me_mm_trb <- vapply(me_ir$meanme_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    me_sm_p <- p_map[["sdme_1"]]
    me_sm_tb <- vapply(me_ir$sdme_priors, function(d) as.integer(d$type), integer(1))
    me_sm_ab <- vapply(me_ir$sdme_priors, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    me_sm_ab <- paste0("  ", me_sm_ab, c(rep(",", me_ir$Mme - 1L), ""))
    me_sm_trb <- vapply(me_ir$sdme_priors, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    me_z_offs <- vapply(seq_len(me_ir$Mme), function(m) as.integer(p_map[[sprintf("zme_%d", m)]]$q_offset), integer(1))
  }
  cat_list <- if (has_cat) {
    lapply(seq_along(cat_ir$dpars), function(ci) {
      cm <- dpar_meta(cat_ir$dpars[[ci]], ci)
      cm$cat_slot <- as.integer(cat_ir$dpars[[ci]]$cat_idx) - 1L
      cm
    })
  } else list()

  descs <- ir$priors$b$descs
  stopifnot(length(descs) == KC)
  if (KC > 0L) {
    types_b <- vapply(descs, function(d) as.integer(d$type), integer(1))
    args_b_rows <- vapply(descs, function(d)
      paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    args_b_rows <- paste0("  ", args_b_rows, c(rep(",", KC_P - 1L), ""))
    trunc_b <- vapply(descs, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)),
                      character(1))
  } else {
    types_b <- 0L
    args_b_rows <- "  { 0, 0, 0, 0 }"
    trunc_b <- "0"
  }

  di <- if (has_i_free) ir$priors$Intercept else NULL
  if (is.null(di)) di <- list(type = 0L, args = numeric(0), trunc = 0)
  ds <- if (has_s_free) ir$priors[[gpar$name]] else NULL
  if (is.null(ds)) ds <- list(type = 0L, args = numeric(0), trunc = 0)
  ds2 <- if (has_s2_free) ir$priors[[gpar2$name]] else NULL
  if (is.null(ds2)) ds2 <- list(type = 0L, args = numeric(0), trunc = 0)
  ds3 <- if (has_s3_free) ir$priors[[gpar3$name]] else NULL
  if (is.null(ds3)) ds3 <- list(type = 0L, args = numeric(0), trunc = 0)

  # P3.7 RE block (gaussian/bernoulli/poisson/binomial -- scope-validated by
  # .brmscuda_a0_check in R/ir.R): per group-level term t, sd_t
  # (vector<lower=0>[M_t], LB transform) + z_t (array[M_t] vector[N_t] ->
  # flat q layout of M_t*N_t elements, identity transform); up to two terms
  # (item 3: (1|g1)+(1|g2) and nested (1|g1/g2)). The RE codegen (gather +
  # prior + model term) is family-agnostic; all RE codegen is emitted only
  # for RE models, so non-RE generated text is byte-identical to before.
  has_re <- !is.null(ir$re)
  re_T <- if (has_re) as.integer(ir$re$T) else 0L
  re_par <- NULL
  if (has_re) {
    p_by_name <- stats::setNames(ir$params,
                          vapply(ir$params, function(p) p$name, character(1)))
    re_par <- lapply(seq_len(re_T), function(t) {
      pp <- list(sd = p_by_name[[sprintf("sd_%d", t)]],
                 z = p_by_name[[sprintf("z_%d", t)]])
      stopifnot(!is.null(pp$sd), !is.null(pp$z),
                identical(pp$sd$name, sprintf("sd_%d", t)),
                identical(pp$z$name, sprintf("z_%d", t)))
      # item 5: a correlated term carries a cholesky_factor_corr L_t param.
      pp$corr <- isTRUE(ir$re$corr_t[t])
      if (pp$corr) {
        pp$L <- p_by_name[[sprintf("L_%d", t)]]
        stopifnot(!is.null(pp$L), identical(pp$L$name, sprintf("L_%d", t)))
      }
      pp
    })
    re_corr <- vapply(seq_len(re_T), function(t)
      isTRUE(ir$re$corr_t[t]), logical(1))
    # item 6: by-factor terms (sd is matrix[M_t, Nby_t]; the gather picks
    # sd_t[m, Jby_t[group]]). Mutually exclusive with re_corr (correlated-by
    # is rejected in R/ir.R).
    re_by <- vapply(seq_len(re_T), function(t)
      isTRUE(ir$re$by_t[t]), logical(1))
    re_mm_K <- if (!is.null(ir$re$mm_K)) as.integer(ir$re$mm_K) else integer(re_T)
    re_M <- vapply(seq_len(re_T), function(t) as.integer(ir$re[[sprintf("M_%d", t)]]), integer(1))
    re_td <- if (!is.null(ir$re$target_dpar_t)) ir$re$target_dpar_t else lapply(re_M, function(M_t) integer(M_t))
    has_dpar_re <- isTRUE(ir$re$has_dpar_re)
    re_gen <- vapply(seq_len(re_T), function(t) {
      (re_corr[t] && (re_M[t] > 2L || any(re_td[[t]] > 0L))) || any(re_td[[t]] > 0L)
    }, logical(1))
    has_re_gen <- any(re_gen)
  } else {
    has_dpar_re <- FALSE
    has_re_gen <- FALSE
    re_gen <- logical(0)
    re_M <- integer(0)
    re_td <- list()
  }

  L <- c(
    "// ============================================================================",
    "// Generated by brmscuda codegen -- DO NOT EDIT.",
    sprintf("// structure hash: %s | family: %s(%s) | D=%d K=%d Kc=%d",
            h, fam, ir$family$link, D, as.integer(ir$K), KC),
    sprintf("// intercept=%d trials=%d", as.integer(has_i),
            as.integer(ir$likelihood$has_trials)),
    "// Regenerate with brmscuda::brmscuda_codegen(ir).",
    "// ============================================================================",
    "",
    sprintf("#ifndef BRMSCUDA_MODEL_%s_H_", toupper(h)),
    sprintf("#define BRMSCUDA_MODEL_%s_H_", toupper(h)),
    "",
    "#include \"brmscuda_engine.cuh\"",
    if (fam %in% c("exponential", "geometric", "lognormal", "weibull",
                   "negbinomial", "negbinomial2", "beta",
                   "student", "skew_normal") ||
        (fam %in% c("gamma", "poisson") && ir$family$link != "log"))
      "#include \"brmscuda_families.cuh\"",
    if (has_re) "#include \"brmscuda_re.cuh\"",
    if (has_re_gen) "#include \"brmscuda_re_cor.cuh\"",
    if (has_any_dpar) "#include \"brmscuda_dpar.cuh\"",
    if (has_sm) "#include \"brmscuda_smooth.cuh\"",
    if (has_gp) "#include \"brmscuda_gp.cuh\"",
    if (has_mo) "#include \"brmscuda_special.cuh\"",
    if (has_ord) "#include \"brmscuda_ordinal.cuh\"",
    if (has_cat) "#include \"brmscuda_categorical.cuh\"",
    if (fam %in% c("hurdle_poisson", "hurdle_negbinomial", "hurdle_gamma",
                   "hurdle_lognormal", "zero_inflated_poisson",
                   "zero_inflated_negbinomial", "zero_inflated_beta",
                   "zero_one_inflated_beta"))
      "#include \"brmscuda_zihurdle.cuh\"",
    if (fam %in% c("asym_laplace", "frechet", "inverse.gaussian",
                   "beta_binomial", "exgaussian"))
      "#include \"brmscuda_families_extra.cuh\"",
    if (.brmscuda_needs_links_hdr(fam, ir$family$link))
      "#include \"brmscuda_links.cuh\"",
    if (has_shr) "#include \"brmscuda_shrinkage.cuh\"",
    if (has_ct) "#include \"brmscuda_cens_trunc.cuh\"",
    if (has_se || has_mi || has_me) "#include \"brmscuda_meas_err.cuh\"",
    "",
    "namespace brmscuda_model {",
    "",
    "using namespace brmscuda::engine;",
    "",
    sprintf("constexpr int D = %d;", D),
    sprintf("constexpr int KC = %d;", KC),
    sprintf("constexpr int K = %d;", as.integer(ir$K)),
    sprintf("constexpr bool HAS_INTERCEPT = %s;", if (has_i_free) "true" else "false"),
    sprintf("constexpr bool HAS_G = %s;", if (has_s_free) "true" else "false"),
    sprintf("constexpr int FAMILY = %d;", fam_code),
    "",
    "// Parameter offsets in the unconstrained vector q (Stan layout order).",
    sprintf("constexpr int OFF_B = %d;", if (KC > 0L) as.integer(pb$q_offset) else 0L),
    sprintf("constexpr int OFF_INTERCEPT = %d;",
            if (has_i_free) as.integer(pi_$q_offset) else 0L),
    sprintf("constexpr int OFF_G = %d;", if (has_s_free) as.integer(ps$q_offset) else 0L),
    if (has_s2_free) sprintf("constexpr int OFF_G2 = %d;", as.integer(ps2$q_offset)),
    if (has_s3_free) sprintf("constexpr int OFF_G3 = %d;", as.integer(ps3$q_offset)),
    if (has_rate) sprintf("constexpr int RATE_OBS_D = %d;", as.integer(ir$rate$obs_d_col)),
    if (has_ct) c(
      "// Item 29 cens() / trunc() pool column offsets",
      if (isTRUE(ct_ir$has_cens)) sprintf("constexpr int CT_CENS_OI = %d;", as.integer(ct_ir$cens_oi_col)),
      if (isTRUE(ct_ir$has_rcens)) sprintf("constexpr int CT_RCENS_OD = %d;", as.integer(ct_ir$rcens_od_col)),
      if (isTRUE(ct_ir$has_trunc)) c(
        sprintf("constexpr int CT_LB_OD = %d;", as.integer(ct_ir$lb_od_col)),
        sprintf("constexpr int CT_UB_OD = %d;", as.integer(ct_ir$ub_od_col))
      )
    ),
    if (has_se) c(
      "// Item 30 se() known sampling error",
      sprintf("constexpr bool SE_HAS_SIGMA = %s;", if (isTRUE(se_ir$has_sigma)) "true" else "false"),
      sprintf("constexpr int SE_OBS_D = %d;", as.integer(se_ir$obs_d_col))
    ),
    if (has_mi) c(
      "// Item 30 mi() missing response imputation",
      sprintf("constexpr int OFF_YMI = %d;", as.integer(p_map[["Ymi"]]$q_offset)),
      sprintf("constexpr int MI_NMI = %d;", as.integer(mi_ir$Nmi)),
      sprintf("constexpr bool MI_LOWER0 = %s;", if (identical(as.integer(mi_ir$transform), 1L)) "true" else "false"),
      sprintf("constexpr int MI_OBS_I = %d;", as.integer(mi_ir$obs_i_col))
    ),
    if (has_me) c(
      "// Item 30 me() measurement error predictors",
      sprintf("constexpr int ME_KSP = %d;", as.integer(me_ir$Ksp)),
      sprintf("constexpr int ME_M = %d;", as.integer(me_ir$Mme)),
      sprintf("constexpr int ME_N = %d;", as.integer(me_ir$N)),
      sprintf("constexpr int OFF_ME_BSP = %d;", as.integer(me_bsp_p$q_offset)),
      sprintf("constexpr int ME_BSP_TRANSFORM = %d;", as.integer(me_bsp_p$transform)),
      sprintf("constexpr double ME_BSP_LB = %s;", .brmscuda_fmt_num(me_bsp_p$lb)),
      sprintf("constexpr double ME_BSP_UB = %s;", .brmscuda_fmt_num(me_bsp_p$ub)),
      sprintf("__device__ int PR_TYPE_ME_BSP[%d] = { %s };", me_ir$Ksp, paste(me_bsp_tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_ME_BSP[%d][4] = {", me_ir$Ksp), me_bsp_ab, "};",
      sprintf("__device__ double TRUNC_ME_BSP[%d] = { %s };", me_ir$Ksp, paste(me_bsp_trb, collapse = ", ")),
      sprintf("constexpr int OFF_MEANME = %d;", as.integer(me_mm_p$q_offset)),
      sprintf("constexpr int MEANME_TRANSFORM = %d;", as.integer(me_mm_p$transform)),
      sprintf("constexpr double MEANME_LB = %s;", .brmscuda_fmt_num(me_mm_p$lb)),
      sprintf("constexpr double MEANME_UB = %s;", .brmscuda_fmt_num(me_mm_p$ub)),
      sprintf("__device__ int PR_TYPE_MEANME[%d] = { %s };", me_ir$Mme, paste(me_mm_tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_MEANME[%d][4] = {", me_ir$Mme), me_mm_ab, "};",
      sprintf("__device__ double TRUNC_MEANME[%d] = { %s };", me_ir$Mme, paste(me_mm_trb, collapse = ", ")),
      sprintf("constexpr int OFF_SDME = %d;", as.integer(me_sm_p$q_offset)),
      sprintf("__device__ int PR_TYPE_SDME[%d] = { %s };", me_ir$Mme, paste(me_sm_tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_SDME[%d][4] = {", me_ir$Mme), me_sm_ab, "};",
      sprintf("__device__ double TRUNC_SDME[%d] = { %s };", me_ir$Mme, paste(me_sm_trb, collapse = ", ")),
      sprintf("__device__ int OFF_ZME[%d] = { %s };", me_ir$Mme, paste(me_z_offs, collapse = ", ")),
      sprintf("__device__ int ME_XN_OD[%d] = { %s };", me_ir$Mme, paste(as.integer(me_ir$xn_obs_d_cols), collapse = ", ")),
      sprintf("__device__ int ME_NOISE_OD[%d] = { %s };", me_ir$Mme, paste(as.integer(me_ir$noise_obs_d_cols), collapse = ", ")),
      if (me_ir$n_csp > 0L) unlist(lapply(seq_len(me_ir$n_csp), function(c_i)
        sprintf("constexpr int ME_CSP_OD_%d = %d;", c_i, as.integer(me_ir$csp_obs_d_cols[c_i]))
      ))
    ),
    if (has_shr) {
      if (identical(shr$type, "horseshoe")) c(
        "// Item 27 horseshoe() shrinkage prior",
        sprintf("constexpr int OFF_HS_GLOBAL = %d;", as.integer(p_map[["hs_global"]]$q_offset)),
        sprintf("constexpr int OFF_HS_SLAB = %d;", as.integer(p_map[["hs_slab"]]$q_offset)),
        sprintf("constexpr int OFF_HS_LOCAL = %d;", as.integer(p_map[["hs_local"]]$q_offset)),
        sprintf("constexpr double HS_DF = %s;", .brmscuda_fmt_num(shr$hs_df)),
        sprintf("constexpr double HS_DF_GLOBAL = %s;", .brmscuda_fmt_num(shr$hs_df_global)),
        sprintf("constexpr double HS_DF_SLAB = %s;", .brmscuda_fmt_num(shr$hs_df_slab)),
        sprintf("constexpr double HS_SCALE_GLOBAL = %s;", .brmscuda_fmt_num(shr$hs_scale_global)),
        sprintf("constexpr double HS_SCALE_SLAB = %s;", .brmscuda_fmt_num(shr$hs_scale_slab)),
        sprintf("constexpr bool HS_AUTOSCALE = %s;", if (isTRUE(shr$autoscale)) "true" else "false")
      ) else c(
        "// Item 27 R2D2() shrinkage prior",
        sprintf("constexpr int OFF_R2D2_R2 = %d;", as.integer(p_map[["R2D2_R2"]]$q_offset)),
        sprintf("constexpr int OFF_R2D2_PHI = %d;", as.integer(p_map[["R2D2_phi"]]$q_offset)),
        sprintf("constexpr double R2D2_A1 = %s;", .brmscuda_fmt_num(shr$R2D2_mean_R2 * shr$R2D2_prec_R2)),
        sprintf("constexpr double R2D2_A2 = %s;", .brmscuda_fmt_num((1.0 - shr$R2D2_mean_R2) * shr$R2D2_prec_R2)),
        sprintf("constexpr int R2D2_CONS_AD = %d;", as.integer(shr$cons_aux_d_off)),
        sprintf("constexpr bool R2D2_AUTOSCALE = %s;", if (isTRUE(shr$autoscale)) "true" else "false")
      )
    },
    if (has_sm) c(
      "// Item 20 smooths (s() / t2()) on mu",
      sprintf("constexpr int SM_KS = %d;", sm_Ks),
      sprintf("constexpr int SM_XS_OFF = %d;", as.integer(sm$xs_obs_off)),
      if (sm_Ks > 0L) c(
        sprintf("constexpr int OFF_SM_BS = %d;", as.integer(sm_pb$q_offset)),
        sprintf("constexpr int SM_BS_TRANSFORM = %d;", as.integer(sm_pb$transform)),
        sprintf("constexpr double SM_BS_LB = %s;", .brmscuda_fmt_num(sm_pb$lb)),
        sprintf("constexpr double SM_BS_UB = %s;", .brmscuda_fmt_num(sm_pb$ub)),
        sprintf("__device__ int PR_TYPE_SM_BS[%d] = { %s };", sm_Ks_p, paste(sm_bs_tb, collapse = ", ")),
        sprintf("__device__ double PR_ARGS_SM_BS[%d][4] = {", sm_Ks_p),
        sm_bs_ab,
        "};",
        sprintf("__device__ double TRUNC_SM_BS[%d] = { %s };", sm_Ks_p, paste(sm_bs_trb, collapse = ", "))
      ),
      unlist(lapply(sm_sds_info, function(si) c(
        sprintf("constexpr int OFF_SDS_%d = %d;", si$term_i, si$off),
        sprintf("constexpr int NB_SM_%d = %d;", si$term_i, si$nb),
        sprintf("constexpr int PR_TYPE_SDS_%d = %d;", si$term_i, as.integer(si$prior$type)),
        sprintf("__device__ double PR_ARGS_SDS_%d[4] = %s;", si$term_i, .brmscuda_fmt_args4(si$prior$args)),
        sprintf("constexpr double TRUNC_SDS_%d = %s;", si$term_i, .brmscuda_fmt_num(si$prior$trunc))
      ))),
      unlist(lapply(sm_blocks, function(sb) c(
        sprintf("constexpr int OFF_ZS_%d = %d;", sb$b, sb$zs_off),
        sprintf("constexpr int KNOTS_SM_%d = %d;", sb$b, sb$knots),
        sprintf("constexpr int OBS_OFF_ZS_%d = %d;", sb$b, sb$obs_off)
      ))),
      ""
    ),
    if (has_gp) c(
      "// Item 21 GP / HSGP terms on mu",
      if (has_exact_gp) sprintf("constexpr int GP_EXACT_MAX_TRI = %d;",
                                as.integer((exact_max_m * (exact_max_m + 1L)) %/% 2L)),
      unlist(lapply(gp_terms_meta, function(gm) c(
        sprintf("constexpr int OFF_SDGP_%d = %d;", gm$i, gm$off_sd),
        sprintf("constexpr int KGP_%d = %d;", gm$i, gm$Kgp),
        sprintf("constexpr int OFF_LSCALE_%d = %d;", gm$i, gm$off_ls),
        sprintf("constexpr int N_LSCALE_%d = %d;", gm$i, gm$n_ls),
        sprintf("__device__ const int PR_TYPE_SDGP_%d[%d] = { %s };", gm$i, gm$Kgp, paste(gm$sd_tb, collapse = ", ")),
        sprintf("__device__ const double PR_ARGS_SDGP_%d[%d][4] = {", gm$i, gm$Kgp),
        gm$sd_ab,
        "};",
        sprintf("__device__ const double TRUNC_SDGP_%d[%d] = { %s };", gm$i, gm$Kgp, paste(gm$sd_trb, collapse = ", ")),
        sprintf("__device__ const int PR_TYPE_LSCALE_%d[%d] = { %s };", gm$i, gm$n_ls, paste(gm$ls_tb, collapse = ", ")),
        sprintf("__device__ const double PR_ARGS_LSCALE_%d[%d][4] = {", gm$i, gm$n_ls),
        gm$ls_ab,
        "};",
        sprintf("__device__ const double TRUNC_LSCALE_%d[%d] = { %s };", gm$i, gm$n_ls, paste(gm$ls_trb, collapse = ", "))
      ))),
      unlist(lapply(gp_subs, function(gs) c(
        sprintf("constexpr int OFF_ZGP_%d = %d;", gs$s, gs$off_z),
        sprintf("constexpr int GP_M_%d = %d;", gs$s, gs$M),
        sprintf("constexpr int GP_COV_%d = %d;", gs$s, gs$cov_code),
        sprintf("constexpr int GP_DGP_%d = %d;", gs$s, gs$Dgp),
        sprintf("constexpr int GP_DLS_%d = %d;", gs$s, gs$Dls),
        sprintf("constexpr int GP_OBS_D_%d = %d;", gs$s, gs$obs_d_off),
        sprintf("constexpr int GP_OBS_I_%d = %d;", gs$s, gs$obs_i_col),
        sprintf("constexpr int GP_AUX_D_%d = %d;", gs$s, gs$aux_d_off),
        if (gs$is_hsgp) sprintf("constexpr double GP_SPD_BASE_%d = %s;",
                                gs$s, .brmscuda_fmt_num(.brmscuda_spd_base(gs$cov_code, gs$Dgp)))
      ))),
      ""
    ),
    if (has_mo) c(
      "// Item 22 monotonic effects (mo()) on mu",
      sprintf("constexpr int MO_KSP = %d;", as.integer(mo$Ksp)),
      sprintf("constexpr int OFF_MO_BSP = %d;", as.integer(mo_bsp_p$q_offset)),
      sprintf("constexpr int MO_BSP_TRANSFORM = %d;", as.integer(mo_bsp_p$transform)),
      sprintf("constexpr double MO_BSP_LB = %s;", .brmscuda_fmt_num(mo_bsp_p$lb)),
      sprintf("constexpr double MO_BSP_UB = %s;", .brmscuda_fmt_num(mo_bsp_p$ub)),
      sprintf("__device__ int PR_TYPE_MO_BSP[%d] = { %s };", mo$Ksp, paste(mo_bsp_tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_MO_BSP[%d][4] = {", mo$Ksp),
      mo_bsp_ab,
      "};",
      sprintf("__device__ double TRUNC_MO_BSP[%d] = { %s };", mo$Ksp, paste(mo_bsp_trb, collapse = ", ")),
      unlist(lapply(mo_simos, function(ms) c(
        sprintf("constexpr int JMO_%d = %d;", ms$m, ms$K),
        sprintf("constexpr int OFF_SIMO_%d = %d;", ms$m, ms$off),
        sprintf("constexpr int MO_OI_%d = %d;", ms$m, ms$oi_col),
        sprintf("constexpr int MO_AD_%d = %d;", ms$m, ms$ad_off)
      ))),
      if (mo$n_csp > 0L) unlist(lapply(seq_len(mo$n_csp), function(c_i)
        sprintf("constexpr int MO_CSP_OD_%d = %d;", c_i, as.integer(mo$csp_obs_d_cols[c_i])))),
      ""
    ),
    if (has_ord) c(
      "// Item 23 ordinal thresholds + optional cs() category-specific effects",
      sprintf("constexpr int ORD_NTHRES = %d;", as.integer(ord$nthres)),
      sprintf("constexpr int ORD_LINK = %d;", as.integer(ord$link_code)),
      sprintf("constexpr bool ORD_IS_ORDERED = %s;", if (isTRUE(ord$is_ordered)) "true" else "false"),
      sprintf("constexpr int OFF_ORD_INT = %d;", as.integer(ord_int_p$q_offset)),
      sprintf("__device__ int PR_TYPE_ORD_INT[%d] = { %s };", ord$nthres, paste(ord_int_tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_ORD_INT[%d][4] = {", ord$nthres),
      ord_int_ab,
      "};",
      sprintf("__device__ double TRUNC_ORD_INT[%d] = { %s };", ord$nthres, paste(ord_int_trb, collapse = ", ")),
      sprintf("constexpr int ORD_KCS = %d;", as.integer(ord$Kcs)),
      if (ord$Kcs > 0L) c(
        sprintf("constexpr int OFF_ORD_BCS = %d;", as.integer(ord_bcs_p$q_offset)),
        sprintf("constexpr int ORD_XCS_OD = %d;", as.integer(ord$xcs_obs_d_off)),
        sprintf("constexpr int ORD_BCS_TRANSFORM = %d;", as.integer(ord_bcs_p$transform)),
        sprintf("constexpr double ORD_BCS_LB = %s;", .brmscuda_fmt_num(ord_bcs_p$lb)),
        sprintf("constexpr double ORD_BCS_UB = %s;", .brmscuda_fmt_num(ord_bcs_p$ub)),
        sprintf("__device__ int PR_TYPE_ORD_BCS[%d] = { %s };", ord$Kcs, paste(ord_bcs_tb, collapse = ", ")),
        sprintf("__device__ double PR_ARGS_ORD_BCS[%d][4] = {", ord$Kcs),
        ord_bcs_ab,
        "};",
        sprintf("__device__ double TRUNC_ORD_BCS[%d] = { %s };", ord$Kcs, paste(ord_bcs_trb, collapse = ", "))
      ),
      ""
    ),
    if (has_cat) c(
      sprintf("// Item 24 categorical softmax (ncat = %d, ref_idx = %d)",
              as.integer(cat_ir$ncat), as.integer(cat_ir$ref_idx)),
      sprintf("constexpr int CAT_NCAT = %d;", as.integer(cat_ir$ncat)),
      unlist(lapply(cat_list, function(cm) c(
        sprintf("constexpr int CAT_KC_%d = %d;", cm$idx, cm$kc),
        sprintf("constexpr int CAT_OBS_OFF_%d = %d;", cm$idx, as.integer(cm$dp$obs_d_offset)),
        sprintf("constexpr bool CAT_HAS_I_%d = %s;", cm$idx, if (cm$has_i_free) "true" else "false"),
        sprintf("constexpr int OFF_CAT_B_%d = %d;", cm$idx, if (cm$kc > 0L) as.integer(cm$pb$q_offset) else 0L),
        sprintf("constexpr int OFF_CAT_I_%d = %d;", cm$idx, if (cm$has_i_free) as.integer(cm$pi$q_offset) else 0L),
        sprintf("constexpr int CAT_B_TR_%d = %d;", cm$idx, if (cm$kc > 0L) as.integer(cm$pb$transform) else 0L),
        sprintf("constexpr double CAT_B_LB_%d = %s;", cm$idx, if (cm$kc > 0L) .brmscuda_fmt_num(cm$pb$lb) else "-std::numeric_limits<double>::infinity()"),
        sprintf("constexpr double CAT_B_UB_%d = %s;", cm$idx, if (cm$kc > 0L) .brmscuda_fmt_num(cm$pb$ub) else "std::numeric_limits<double>::infinity()"),
        sprintf("constexpr int CAT_I_TR_%d = %d;", cm$idx, if (cm$has_i_free) as.integer(cm$pi$transform) else 0L),
        sprintf("constexpr double CAT_I_LB_%d = %s;", cm$idx, if (cm$has_i_free) .brmscuda_fmt_num(cm$pi$lb) else "-std::numeric_limits<double>::infinity()"),
        sprintf("constexpr double CAT_I_UB_%d = %s;", cm$idx, if (cm$has_i_free) .brmscuda_fmt_num(cm$pi$ub) else "std::numeric_limits<double>::infinity()"),
        sprintf("__device__ int PR_TYPE_CAT_B_%d[%d] = { %s };", cm$idx, cm$kc_p, paste(cm$tb, collapse = ", ")),
        sprintf("__device__ double PR_ARGS_CAT_B_%d[%d][4] = {", cm$idx, cm$kc_p),
        cm$ab,
        "};",
        sprintf("__device__ double TRUNC_CAT_B_%d[%d] = { %s };", cm$idx, cm$kc_p, paste(cm$trb, collapse = ", ")),
        sprintf("constexpr int PR_TYPE_CAT_I_%d = %d;", cm$idx, as.integer(cm$di$type)),
        sprintf("__device__ double PR_ARGS_CAT_I_%d[4] = %s;", cm$idx, .brmscuda_fmt_args4(cm$di$args)),
        sprintf("constexpr double TRUNC_CAT_I_%d = %s;", cm$idx, .brmscuda_fmt_num(cm$di$trunc))
      ))),
      ""
    ),
    if (has_any_dpar) unlist(lapply(dpar_list, function(dm) c(
      sprintf("// Item 19 distributional parameter %d (%s, link=%s)",
              dm$idx, dm$dp$name, dm$dp$link),
      sprintf("constexpr int KC_D%d = %d;", dm$idx, dm$kc),
      sprintf("constexpr int DPAR%d_LINK = %d;", dm$idx, as.integer(dm$dp$link_code)),
      sprintf("constexpr int DPAR%d_OBS_OFF = %d;", dm$idx, as.integer(dm$dp$obs_d_offset)),
      sprintf("constexpr bool HAS_I_D%d = %s;", dm$idx, if (dm$has_i_free) "true" else "false"),
      sprintf("constexpr int OFF_B_D%d = %d;", dm$idx, if (dm$kc > 0L) as.integer(dm$pb$q_offset) else 0L),
      sprintf("constexpr int OFF_I_D%d = %d;", dm$idx, if (dm$has_i_free) as.integer(dm$pi$q_offset) else 0L),
      sprintf("constexpr int B_D%d_TRANSFORM = %d;", dm$idx, if (dm$kc > 0L) as.integer(dm$pb$transform) else 0L),
      sprintf("constexpr double B_D%d_LB = %s;", dm$idx, if (dm$kc > 0L) .brmscuda_fmt_num(dm$pb$lb) else "-std::numeric_limits<double>::infinity()"),
      sprintf("constexpr double B_D%d_UB = %s;", dm$idx, if (dm$kc > 0L) .brmscuda_fmt_num(dm$pb$ub) else "std::numeric_limits<double>::infinity()"),
      sprintf("constexpr int I_D%d_TRANSFORM = %d;", dm$idx, if (dm$has_i_free) as.integer(dm$pi$transform) else 0L),
      sprintf("constexpr double I_D%d_LB = %s;", dm$idx, if (dm$has_i_free) .brmscuda_fmt_num(dm$pi$lb) else "-std::numeric_limits<double>::infinity()"),
      sprintf("constexpr double I_D%d_UB = %s;", dm$idx, if (dm$has_i_free) .brmscuda_fmt_num(dm$pi$ub) else "std::numeric_limits<double>::infinity()"),
      sprintf("__device__ int PR_TYPE_B_D%d[%d] = { %s };", dm$idx, dm$kc_p, paste(dm$tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_B_D%d[%d][4] = {", dm$idx, dm$kc_p),
      dm$ab,
      "};",
      sprintf("__device__ double TRUNC_B_D%d[%d] = { %s };", dm$idx, dm$kc_p, paste(dm$trb, collapse = ", ")),
      sprintf("constexpr int PR_TYPE_I_D%d = %d;", dm$idx, as.integer(dm$di$type)),
      sprintf("__device__ double PR_ARGS_I_D%d[4] = %s;", dm$idx, .brmscuda_fmt_args4(dm$di$args)),
      sprintf("constexpr double TRUNC_I_D%d = %s;", dm$idx, .brmscuda_fmt_num(dm$di$trunc)),
      ""
    ))),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) {
      base <- c(
        sprintf("constexpr int OFF_SD%d = %d;", t,
                as.integer(re_par[[t]]$sd$q_offset)),
        sprintf("constexpr int OFF_Z%d = %d;", t,
                as.integer(re_par[[t]]$z$q_offset)),
        sprintf("constexpr int N_%d = %d;", t,
                as.integer(ir$re[[sprintf("N_%d", t)]])),
        sprintf("constexpr int M_%d = %d;", t,
                as.integer(ir$re[[sprintf("M_%d", t)]])),
        sprintf("constexpr int SD%d_TRANSFORM = %d;", t,
                as.integer(re_par[[t]]$sd$transform)),
        sprintf("constexpr double SD%d_LB = %s;", t,
                .brmscuda_fmt_num(re_par[[t]]$sd$lb))
      )
      if (re_by[t]) {
        # item 6 by term: sd_t is `matrix<lower=0>[M_t, Nby_t]` (COLUMN-major
        # q: element (coeff m, by level b) at OFF_SD_t + b*M_t + m); the gather
        # picks sd_t[m, Jby_t[group]]. z_t stays array[M_t] vector[N_t].
        Nby_t <- as.integer(ir$re$Nby_t[t])
        c(
          sprintf("// item 6 BY RE term %d: sd_%d (matrix<lower=0>[M_%d, Nby_%d],", t, t, t, t),
          "// LB; COLUMN-major q: element (coeff m, by level b) at",
          sprintf("// OFF_SD%d + b*M_%d + m); z_%d (array[M_%d] vector[N_%d];", t, t, t, t, t),
          sprintf("// flat q row-major). Gather: sd_%d[m, Jby_%d[group]].", t, t),
          base,
          sprintf("constexpr int NBY_%d = %d;", t, Nby_t),
          ""
        )
      } else if (re_corr[t]) {
        # item 5/7 correlated: z_t is matrix[M_t, N_t] COLUMN-major in q; L_t
        # is the cholesky_factor_corr[M_t] param; the LKJ(eta) prior is the
        # FULL density do_lkj_constant(eta, K) + the K == 2 variable part
        # (2*eta - 2) * log(L[2,2]) -- exact for ANY eta (item 7). eta == 1
        # makes the variable part vanish: constant-only, byte-identical to
        # the item-5 emission.
        eta <- as.numeric(ir$re$corr_eta[t])
        K <- as.integer(re_par[[t]]$L$K)
        if (!re_gen[t]) stopifnot(K == 2L)
        lkj_const <- .brmscuda_do_lkj_constant(eta, K)
        if (re_gen[t]) {
          lkj_lines <- c(
            sprintf("constexpr double LKJ_ETA%d = %s;", t, .brmscuda_fmt_num(eta)),
            sprintf("constexpr double LKJ_CONST%d = %s;", t, .brmscuda_fmt_num(lkj_const))
          )
        } else if (abs(eta - 1) <= 1e-12) {
          lkj_lines <- c(
            sprintf("// LKJ(eta = %s) cholesky prior on L_%d; eta == 1 makes it the",
                    .brmscuda_fmt_num(eta), t),
            sprintf("// constant do_lkj_constant(eta, K) = %s.",
                    .brmscuda_fmt_num(lkj_const)),
            sprintf("constexpr double LKJ_CONST%d = %s;", t,
                    .brmscuda_fmt_num(lkj_const))
          )
        } else {
          lkj_lines <- c(
            sprintf("// LKJ(eta = %s) cholesky prior on L_%d (item 7: full",
                    .brmscuda_fmt_num(eta), t),
            sprintf("// density = do_lkj_constant + (2*eta-2)*log(L[2,2])) = %s.",
                    .brmscuda_fmt_num(lkj_const)),
            sprintf("constexpr double LKJ_CONST%d = %s;", t,
                    .brmscuda_fmt_num(lkj_const)),
            sprintf("constexpr double LKJ_ETA%d = %s;", t,
                    .brmscuda_fmt_num(eta))
          )
        }
        c(
          sprintf("// item 5 CORRELATED RE term %d: sd_%d (vector<lower=0>[M_%d],", t, t, t),
          sprintf("// LB) + z_%d (matrix[M_%d, N_%d]; COLUMN-major q: element", t, t, t),
          sprintf("// (coeff i, group j) at OFF_Z%d + j*M_%d + i) + L_%d", t, t, t),
          sprintf("// (cholesky_factor_corr[M_%d], K = M_%d).", t, t),
          base,
          sprintf("constexpr int OFF_L%d = %d;", t,
                  as.integer(re_par[[t]]$L$q_offset)),
          sprintf("constexpr int K_CORR%d = %d;", t, K),
          lkj_lines,
          ""
        )
      } else {
        c(
          sprintf("// P3.7 RE term %d: sd_%d (vector<lower=0>[M_%d], LB transform,", t, t, t),
          sprintf("// lb = 0) and z_%d (array[M_%d] vector[N_%d]; flat q layout over", t, t, t),
          sprintf("// M_%d*N_%d elements, identity transform -- row-major: element", t, t),
          sprintf("// (m, n) at OFF_Z%d + m*N_%d+n).", t, t),
          base,
          ""
        )
      }
    })),
    "",
    "// b: constraint transform + bounds (class-level prior bounds -> Stan",
    "// parameter bounds).",
    sprintf("constexpr int B_TRANSFORM = %d;", if (KC > 0L) as.integer(pb$transform) else 0L),
    sprintf("constexpr double B_LB = %s;", if (KC > 0L) .brmscuda_fmt_num(pb$lb) else "-std::numeric_limits<double>::infinity()"),
    sprintf("constexpr double B_UB = %s;", if (KC > 0L) .brmscuda_fmt_num(pb$ub) else "std::numeric_limits<double>::infinity()"),
    "// Intercept (identity unless the prior carried bounds).",
    sprintf("constexpr int I_TRANSFORM = %d;",
            if (has_i_free) as.integer(pi_$transform) else 0L),
    sprintf("constexpr double I_LB = %s;",
            if (has_i_free) .brmscuda_fmt_num(pi_$lb) else "-std::numeric_limits<double>::infinity()"),
    sprintf("constexpr double I_UB = %s;",
            if (has_i_free) .brmscuda_fmt_num(pi_$ub) else "std::numeric_limits<double>::infinity()"),
    if (has_s_free) sprintf("// %s: family global parameter (item 8); Stan declares",
                            gpar$name) else
      "// (no family global parameter)",
    if (has_s_free) sprintf("//   real<lower=%s> %s (lb transform).",
                            .brmscuda_fmt_num(ps$lb), gpar$name) else "",
    sprintf("constexpr int G_TRANSFORM = %d;", if (has_s_free) as.integer(ps$transform) else 1L),
    sprintf("constexpr double G_LB = %s;", if (has_s_free) .brmscuda_fmt_num(ps$lb) else "0"),
    if (has_s2_free) c(
      sprintf("// %s: second family global parameter (item 9b).", gpar2$name),
      sprintf("constexpr int G2_TRANSFORM = %d;", as.integer(ps2$transform)),
      sprintf("constexpr double G2_LB = %s;", .brmscuda_fmt_num(ps2$lb)),
      if (is.null(ir$runtime_ub)) sprintf("constexpr double G2_UB = %s;", .brmscuda_fmt_num(ps2$ub))
      else sprintf("#define G2_UB (data.obs_d[%d])  // min(Y) of this dataset",
                   as.integer(ir$runtime_ub$obs_d_col))
    ),
    if (has_s3_free) c(
      sprintf("// %s: third family global parameter (item 25).", gpar3$name),
      sprintf("constexpr int G3_TRANSFORM = %d;", as.integer(ps3$transform)),
      sprintf("constexpr double G3_LB = %s;", .brmscuda_fmt_num(ps3$lb)),
      sprintf("constexpr double G3_UB = %s;", .brmscuda_fmt_num(ps3$ub))
    ),
    "",
    "// Per-element b priors (base prior broadcast + coef overrides):",
    sprintf("//   coefficients: %s", paste(ir$coef_names, collapse = ", ")),
    "// NOTE: arrays get __device__ storage (nvcc requires explicit device",
    "// storage for namespace-scope arrays read by device code; constexpr",
    "// scalars constant-fold and stay as-is). The host shim expands",
    "// __device__ to nothing for cl/g++ builds.",
    sprintf("__device__ int PR_TYPE_B[KC_P] = { %s };",
            paste(types_b, collapse = ", ")),
    sprintf("__device__ double PR_ARGS_B[KC_P][4] = {"),
    args_b_rows,
    "};",
    sprintf("__device__ double TRUNC_B[KC_P] = { %s };",
            paste(trunc_b, collapse = ", ")),
    "",
    "// Scalar priors (type 0 = flat, contributes 0; truncation baked in).",
    sprintf("constexpr int PR_TYPE_INTERCEPT = %d;", as.integer(di$type)),
    sprintf("__device__ double PR_ARGS_INTERCEPT[4] = %s;",
            .brmscuda_fmt_args4(di$args)),
    sprintf("constexpr double TRUNC_INTERCEPT = %s;", .brmscuda_fmt_num(di$trunc)),
    sprintf("constexpr int PR_TYPE_G = %d;", as.integer(ds$type)),
    sprintf("__device__ double PR_ARGS_G[4] = %s;",
            .brmscuda_fmt_args4(ds$args)),
    sprintf("constexpr double TRUNC_G = %s;", .brmscuda_fmt_num(ds$trunc)),
    if (has_s2_free) c(
      sprintf("constexpr int PR_TYPE_G2 = %d;", as.integer(ds2$type)),
      sprintf("__device__ double PR_ARGS_G2[4] = %s;",
              .brmscuda_fmt_args4(ds2$args)),
      sprintf("constexpr double TRUNC_G2 = %s;", .brmscuda_fmt_num(ds2$trunc))
    ),
    if (has_s3_free) c(
      sprintf("constexpr int PR_TYPE_G3 = %d;", as.integer(ds3$type)),
      sprintf("__device__ double PR_ARGS_G3[4] = %s;",
              .brmscuda_fmt_args4(ds3$args)),
      sprintf("constexpr double TRUNC_G3 = %s;", .brmscuda_fmt_num(ds3$trunc))
    ),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) c(
      sprintf("// sd_%d prior (Stan lprior block: student_t_lpdf(sd_%d | ...) plus", t, t),
      sprintf("// the 0-truncation constant; R/ir.R distributes it over M_%d elements).", t),
      sprintf("constexpr int PR_TYPE_SD%d = %d;", t,
              as.integer(ir$priors$sd[[t]]$type)),
      sprintf("__device__ double PR_ARGS_SD%d[4] = %s;", t,
              .brmscuda_fmt_args4(ir$priors$sd[[t]]$args)),
      sprintf("constexpr double TRUNC_SD%d = %s;", t,
              .brmscuda_fmt_num(ir$priors$sd[[t]]$trunc)),
      if (re_mm_K[t] > 0L) c(
        sprintf("constexpr int MM_K_%d = %d;", t, as.integer(re_mm_K[t])),
        sprintf("constexpr int MM_OI_%d = %d;", t, as.integer(ir$re$mm_oi_off[t])),
        sprintf("constexpr int MM_OD_%d = %d;", t, as.integer(ir$re$mm_od_off[t]))
      ),
      if (re_gen[t]) sprintf("__device__ int TARGET_DPAR_RE%d[%d] = { %s };", t, re_M[t], paste(as.integer(re_td[[t]]), collapse = ", ")),
      if (!is.null(ir$priors$sd[[t]]$per_m)) {
        pm <- ir$priors$sd[[t]]$per_m
        pm_t <- vapply(pm, function(d) as.integer(d$type), integer(1))
        pm_a <- vapply(pm, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
        pm_a <- paste0("  ", pm_a, c(rep(",", length(pm) - 1L), ""))
        pm_tr <- vapply(pm, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
        c(
          sprintf("__device__ int PR_TYPE_SD%d_M[%d] = { %s };", t, re_M[t], paste(pm_t, collapse = ", ")),
          sprintf("__device__ double PR_ARGS_SD%d_M[%d][4] = {", t, re_M[t]), pm_a, "};",
          sprintf("__device__ double TRUNC_SD%d_M[%d] = { %s };", t, re_M[t], paste(pm_tr, collapse = ", "))
        )
      },
      ""
    ))),
    "",
    "struct Model {",
    "  static constexpr int kD = D;",
    "  // Full unconstrained log-density + gradient w.r.t. q, including",
    "  // constraint-transform log-Jacobians. `grad` must have D slots;",
    "  // `s_red` a block-reduction scratch of >= 4 doubles (device) and may",
    "  // be ignored on host. Matches the brmscuda_nuts.cuh Model concept.",
    "  // DEVICE-only under nvcc (block_reduce_sum is __device__); the host",
    "  // portability shim expands __device__ to nothing for cl/g++ builds.",
    "  __device__ static double logp_grad(",
    "      const brmscuda::engine::EngineData& data, const double* q,",
    "      double* grad, double* s_red) {",
    "    const int tid = BRMSCUDA_M_TID;",
    "    const int nthreads = BRMSCUDA_M_NTHREADS;",
    "",
    "    // ---- Step 1: constraint transforms (redundant per thread; D is small)",
    "    // dlogj_* carry d(log-Jacobian)/dq -- the second chain-rule term of",
    "    // the full unconstrained gradient.",
    sprintf("    double x_b[KC_P];"),
    sprintf("    double dx_b[KC_P];"),
    sprintf("    double dlogj_b[KC_P];"),
    "    double lp = 0.0;",
    "    for (int j = 0; j < KC; ++j)",
    "      x_b[j] = constrain_scalar(B_TRANSFORM, q[OFF_B + j], B_LB, B_UB,",
    "                                &lp, &dx_b[j], &dlogj_b[j]);",
    sprintf("    double x_int = %s;",
            if (const_i) .brmscuda_fmt_num(consts[["Intercept"]]) else "0.0"),
    sprintf("    double dx_int = %s;", if (const_i) "0.0" else "1.0"),
    "    double dlogj_int = 0.0;",
    "    if (HAS_INTERCEPT)",
    "      x_int = constrain_scalar(I_TRANSFORM, q[OFF_INTERCEPT], I_LB, I_UB,",
    "                               &lp, &dx_int, &dlogj_int);",
    sprintf("    double x_g = %s;",
            if (const_s) .brmscuda_fmt_num(consts[[gpar$name]]) else "0.0"),
    sprintf("    double dx_g = %s;", if (const_s) "0.0" else "1.0"),
    "    double dlogj_g = 0.0;",
    "    if (HAS_G)",
    sprintf("      x_g = constrain_scalar(G_TRANSFORM, q[OFF_G], G_LB, %s,",
            if (has_s_free && is.finite(ps$ub)) .brmscuda_fmt_num(ps$ub) else "kInf"),
    "                             &lp, &dx_g, &dlogj_g);",
    if (has_s2_free) c(
      "    double x_g2 = 0.0;",
      "    double dx_g2 = 1.0;",
      "    double dlogj_g2 = 0.0;",
      "    x_g2 = constrain_scalar(G2_TRANSFORM, q[OFF_G2], G2_LB, G2_UB,",
      "                            &lp, &dx_g2, &dlogj_g2);"
    ) else if (const_s2) c(
      sprintf("    double x_g2 = %s;", .brmscuda_fmt_num(consts[[gpar2$name]])),
      "    double dx_g2 = 0.0;",
      "    double dlogj_g2 = 0.0;"
    ) else if (has_dpar2) c(
      "    double x_g2 = 0.0;"
    ),
    if (has_s3_free) c(
      "    double x_g3 = 0.0;",
      "    double dx_g3 = 1.0;",
      "    double dlogj_g3 = 0.0;",
      "    x_g3 = constrain_scalar(G3_TRANSFORM, q[OFF_G3], G3_LB, G3_UB,",
      "                            &lp, &dx_g3, &dlogj_g3);"
    ) else if (const_s3) c(
      sprintf("    double x_g3 = %s;", .brmscuda_fmt_num(consts[[gpar3$name]])),
      "    double dx_g3 = 0.0;",
      "    double dlogj_g3 = 0.0;"
    ) else if (has_dpar3) c(
      "    double x_g3 = 0.0;"
    ),
    if (has_shr) {
      if (identical(shr$type, "horseshoe")) c(
        "    double x_zb[KC_P], x_sdb[KC_P];",
        "    for (int j = 0; j < KC; ++j) x_zb[j] = x_b[j];",
        "    double dx_hs_g = 1.0, dlogj_hs_g = 0.0;",
        "    double x_hs_g = constrain_scalar(TRANSFORM_LB, q[OFF_HS_GLOBAL], 0.0, kInf, &lp, &dx_hs_g, &dlogj_hs_g);",
        "    double dx_hs_sl = 1.0, dlogj_hs_sl = 0.0;",
        "    double x_hs_sl = constrain_scalar(TRANSFORM_LB, q[OFF_HS_SLAB], 0.0, kInf, &lp, &dx_hs_sl, &dlogj_hs_sl);",
        "    double x_hs_loc[KC_P], dx_hs_loc[KC_P], dlogj_hs_loc[KC_P];",
        "    for (int j = 0; j < KC; ++j)",
        "      x_hs_loc[j] = constrain_scalar(TRANSFORM_LB, q[OFF_HS_LOCAL + j], 0.0, kInf, &lp, &dx_hs_loc[j], &dlogj_hs_loc[j]);",
        "    brmscuda::shrinkage::horseshoe_forward(KC, x_zb, x_hs_loc, x_hs_g, x_hs_sl, HS_SCALE_SLAB, x_b, x_sdb);"
      ) else c(
        "    double x_zb[KC_P], x_sdb[KC_P];",
        "    for (int j = 0; j < KC; ++j) x_zb[j] = x_b[j];",
        "    double dx_r2 = 1.0, dlogj_r2 = 0.0;",
        "    double x_r2 = constrain_scalar(TRANSFORM_LUB, q[OFF_R2D2_R2], 0.0, 1.0, &lp, &dx_r2, &dlogj_r2);",
        "    double x_r2_phi[KC_P], lx_r2_phi[KC_P];",
        "    {",
        "      double lp_jac_r2 = 0.0;",
        "      brmscuda::special::simplex_constrain(KC, q + OFF_R2D2_PHI, x_r2_phi, lx_r2_phi, &lp_jac_r2);",
        "      lp += lp_jac_r2;",
        "    }",
        "    brmscuda::shrinkage::r2d2_forward(KC, x_zb, x_r2_phi, x_r2, R2D2_AUTOSCALE, x_g, x_b, x_sdb);"
      )
    },
    if (has_any_dpar) unlist(lapply(dpar_list, function(dm) c(
      sprintf("    double x_b_d%d[%d];", dm$idx, dm$kc_p),
      sprintf("    double dx_b_d%d[%d];", dm$idx, dm$kc_p),
      sprintf("    double dlogj_b_d%d[%d];", dm$idx, dm$kc_p),
      sprintf("    for (int j = 0; j < KC_D%d; ++j)", dm$idx),
      sprintf("      x_b_d%d[j] = constrain_scalar(B_D%d_TRANSFORM, q[OFF_B_D%d + j], B_D%d_LB, B_D%d_UB, &lp, &dx_b_d%d[j], &dlogj_b_d%d[j]);",
              dm$idx, dm$idx, dm$idx, dm$idx, dm$idx, dm$idx, dm$idx),
      sprintf("    double x_int_d%d = %s;", dm$idx,
              if (dm$const_i) .brmscuda_fmt_num(dm$dp$const_int) else "0.0"),
      sprintf("    double dx_int_d%d = %s;", dm$idx, if (dm$const_i) "0.0" else "1.0"),
      sprintf("    double dlogj_int_d%d = 0.0;", dm$idx),
      sprintf("    if (HAS_I_D%d)", dm$idx),
      sprintf("      x_int_d%d = constrain_scalar(I_D%d_TRANSFORM, q[OFF_I_D%d], I_D%d_LB, I_D%d_UB, &lp, &dx_int_d%d, &dlogj_int_d%d);",
              dm$idx, dm$idx, dm$idx, dm$idx, dm$idx, dm$idx, dm$idx)
    ))),
    if (has_sm) c(
      if (sm_Ks > 0L) c(
        sprintf("    double x_sm_bs[%d], dx_sm_bs[%d], dlogj_sm_bs[%d];", sm_Ks_p, sm_Ks_p, sm_Ks_p),
        "    for (int j = 0; j < SM_KS; ++j)",
        "      x_sm_bs[j] = constrain_scalar(SM_BS_TRANSFORM, q[OFF_SM_BS + j], SM_BS_LB, SM_BS_UB, &lp, &dx_sm_bs[j], &dlogj_sm_bs[j]);"
      ),
      unlist(lapply(sm_sds_info, function(si) c(
        sprintf("    double x_sds_%d[%d], dx_sds_%d[%d], dlogj_sds_%d[%d];",
                si$term_i, si$nb, si$term_i, si$nb, si$term_i, si$nb),
        sprintf("    for (int j = 0; j < NB_SM_%d; ++j)", si$term_i),
        sprintf("      x_sds_%d[j] = constrain_scalar(TRANSFORM_LB, q[OFF_SDS_%d + j], 0.0, kInf, &lp, &dx_sds_%d[j], &dlogj_sds_%d[j]);",
                si$term_i, si$term_i, si$term_i, si$term_i)
      ))),
      if (!coop_sm_fast) unlist(lapply(sm_blocks, function(sb) c(
        sprintf("    double x_zs_%d[%d];", sb$b, sb$knots),
        sprintf("    for (int k = 0; k < KNOTS_SM_%d; ++k) x_zs_%d[k] = q[OFF_ZS_%d + k];",
                sb$b, sb$b, sb$b)
      )))
    ),
    if (has_gp) c(
      unlist(lapply(gp_terms_meta, function(gm) c(
        sprintf("    double x_sdgp_%d[%d], dx_sdgp_%d[%d], dlogj_sdgp_%d[%d];",
                gm$i, gm$Kgp, gm$i, gm$Kgp, gm$i, gm$Kgp),
        sprintf("    for (int k = 0; k < KGP_%d; ++k)", gm$i),
        sprintf("      x_sdgp_%d[k] = constrain_scalar(TRANSFORM_LB, q[OFF_SDGP_%d + k], 0.0, kInf, &lp, &dx_sdgp_%d[k], &dlogj_sdgp_%d[k]);",
                gm$i, gm$i, gm$i, gm$i),
        sprintf("    double x_ls_%d[%d], dx_ls_%d[%d], dlogj_ls_%d[%d];",
                gm$i, gm$n_ls, gm$i, gm$n_ls, gm$i, gm$n_ls),
        sprintf("    for (int e = 0; e < N_LSCALE_%d; ++e)", gm$i),
        sprintf("      x_ls_%d[e] = constrain_scalar(TRANSFORM_LB, q[OFF_LSCALE_%d + e], 0.0, kInf, &lp, &dx_ls_%d[e], &dlogj_ls_%d[e]);",
                gm$i, gm$i, gm$i, gm$i)
      ))),
      unlist(lapply(exact_subs, function(gs) c(
        sprintf("    double x_zgp_%d[%d];", gs$s, gs$M),
        sprintf("    for (int m = 0; m < GP_M_%d; ++m) x_zgp_%d[m] = q[OFF_ZGP_%d + m];",
                gs$s, gs$s, gs$s)
      )))
    ),
    if (has_mo) c(
      unlist(lapply(mo_simos, function(ms) c(
        sprintf("    double x_simo_%d[%d], lx_simo_%d[%d], mo_cum_%d[%d];",
                ms$m, ms$K, ms$m, ms$K, ms$m, ms$K + 1L),
        "    {",
        "      double lp_jac_mo = 0.0;",
        sprintf("      brmscuda::special::simplex_constrain(JMO_%d, q + OFF_SIMO_%d, x_simo_%d, lx_simo_%d, &lp_jac_mo);",
                ms$m, ms$m, ms$m, ms$m),
        "      lp += lp_jac_mo;",
        sprintf("      brmscuda::special::mo_build_cum(JMO_%d, x_simo_%d, mo_cum_%d);",
                ms$m, ms$m, ms$m),
        "    }"
      ))),
      sprintf("    double x_bsp[%d], dx_bsp[%d], dlogj_bsp[%d];", mo$Ksp, mo$Ksp, mo$Ksp),
      "    for (int j = 0; j < MO_KSP; ++j)",
      "      x_bsp[j] = constrain_scalar(MO_BSP_TRANSFORM, q[OFF_MO_BSP + j], MO_BSP_LB, MO_BSP_UB, &lp, &dx_bsp[j], &dlogj_bsp[j]);"
    ),
    if (has_me) c(
      sprintf("    double x_me_bsp[%d], dx_me_bsp[%d], dlogj_me_bsp[%d];", me_ir$Ksp, me_ir$Ksp, me_ir$Ksp),
      "    for (int j = 0; j < ME_KSP; ++j)",
      "      x_me_bsp[j] = constrain_scalar(ME_BSP_TRANSFORM, q[OFF_ME_BSP + j], ME_BSP_LB, ME_BSP_UB, &lp, &dx_me_bsp[j], &dlogj_me_bsp[j]);",
      sprintf("    double x_meanme[%d], dx_meanme[%d], dlogj_meanme[%d];", me_ir$Mme, me_ir$Mme, me_ir$Mme),
      "    for (int m = 0; m < ME_M; ++m)",
      "      x_meanme[m] = constrain_scalar(MEANME_TRANSFORM, q[OFF_MEANME + m], MEANME_LB, MEANME_UB, &lp, &dx_meanme[m], &dlogj_meanme[m]);",
      sprintf("    double x_sdme[%d], dx_sdme[%d], dlogj_sdme[%d];", me_ir$Mme, me_ir$Mme, me_ir$Mme),
      "    for (int m = 0; m < ME_M; ++m)",
      "      x_sdme[m] = constrain_scalar(TRANSFORM_LB, q[OFF_SDME + m], 0.0, kInf, &lp, &dx_sdme[m], &dlogj_sdme[m]);"
    ),
    if (has_ord) c(
      sprintf("    double x_ord_int[%d];", ord$nthres),
      if (isTRUE(ord$is_ordered)) c(
        "    {",
        "      double lp_jac_ord = 0.0;",
        "      brmscuda::ordinal::ordered_constrain(ORD_NTHRES, q + OFF_ORD_INT, x_ord_int, &lp_jac_ord);",
        "      lp += lp_jac_ord;",
        "    }"
      ) else c(
        "    for (int k = 0; k < ORD_NTHRES; ++k) x_ord_int[k] = q[OFF_ORD_INT + k];"
      ),
      if (ord$Kcs > 0L) c(
        sprintf("    double x_bcs[%d], dx_bcs[%d], dlogj_bcs[%d];",
                ord$Kcs * ord$nthres, ord$Kcs * ord$nthres, ord$Kcs * ord$nthres),
        "    for (int e = 0; e < ORD_KCS * ORD_NTHRES; ++e)",
        "      x_bcs[e] = constrain_scalar(ORD_BCS_TRANSFORM, q[OFF_ORD_BCS + e], ORD_BCS_LB, ORD_BCS_UB, &lp, &dx_bcs[e], &dlogj_bcs[e]);"
      )
    ),
    if (has_cat) unlist(lapply(cat_list, function(cm) c(
      sprintf("    double x_cat_b_%d[%d], dx_cat_b_%d[%d], dlogj_cat_b_%d[%d];",
              cm$idx, cm$kc_p, cm$idx, cm$kc_p, cm$idx, cm$kc_p),
      sprintf("    for (int j = 0; j < CAT_KC_%d; ++j)", cm$idx),
      sprintf("      x_cat_b_%d[j] = constrain_scalar(CAT_B_TR_%d, q[OFF_CAT_B_%d + j], CAT_B_LB_%d, CAT_B_UB_%d, &lp, &dx_cat_b_%d[j], &dlogj_cat_b_%d[j]);",
              cm$idx, cm$idx, cm$idx, cm$idx, cm$idx, cm$idx, cm$idx),
      sprintf("    double x_cat_i_%d = %s, dx_cat_i_%d = 0.0, dlogj_cat_i_%d = 0.0;",
              cm$idx, if (isTRUE(cm$const_i)) .brmscuda_fmt_num(cm$dp$const_int) else "0.0", cm$idx, cm$idx),
      sprintf("    if (CAT_HAS_I_%d)", cm$idx),
      sprintf("      x_cat_i_%d = constrain_scalar(CAT_I_TR_%d, q[OFF_CAT_I_%d], CAT_I_LB_%d, CAT_I_UB_%d, &lp, &dx_cat_i_%d, &dlogj_cat_i_%d);",
              cm$idx, cm$idx, cm$idx, cm$idx, cm$idx, cm$idx, cm$idx)
    ))),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) {
      if (re_by[t]) {
        # item 6 by term: sd is matrix[M_t, Nby_t] -- M_t*Nby_t LB elements.
        sd_z <- c(
          sprintf("    double x_sd%d[M_%d * NBY_%d];", t, t, t),
          sprintf("    double dx_sd%d[M_%d * NBY_%d];", t, t, t),
          sprintf("    double dlogj_sd%d[M_%d * NBY_%d];", t, t, t),
          sprintf("    for (int e = 0; e < M_%d * NBY_%d; ++e)", t, t),
          sprintf("      x_sd%d[e] = constrain_scalar(SD%d_TRANSFORM, q[OFF_SD%d + e], SD%d_LB,", t, t, t, t),
          sprintf("                                kInf, &lp, &dx_sd%d[e], &dlogj_sd%d[e]);", t, t),
          sprintf("    double x_z%d[M_%d * N_%d];", t, t, t),
          sprintf("    for (int j = 0; j < M_%d * N_%d; ++j) x_z%d[j] = q[OFF_Z%d + j];", t, t, t, t)
        )
      } else {
        sd_z <- c(
          sprintf("    double x_sd%d[M_%d];", t, t),
          sprintf("    double dx_sd%d[M_%d];", t, t),
          sprintf("    double dlogj_sd%d[M_%d];", t, t),
          sprintf("    for (int m = 0; m < M_%d; ++m)", t),
          sprintf("      x_sd%d[m] = constrain_scalar(SD%d_TRANSFORM, q[OFF_SD%d + m], SD%d_LB,", t, t, t, t),
          sprintf("                                kInf, &lp, &dx_sd%d[m], &dlogj_sd%d[m]);", t, t),
          sprintf("    double x_z%d[M_%d * N_%d];", t, t, t),
          sprintf("    for (int j = 0; j < M_%d * N_%d; ++j) x_z%d[j] = q[OFF_Z%d + j];", t, t, t, t)
        )
      }
      if (re_by[t]) {
        c(
          sprintf("// item 6 BY RE term %d: sd_%d (matrix[M_%d, Nby_%d], LB,", t, t, t, t),
          sprintf("// COLUMN-major: (coeff m, by level b) at OFF_SD%d + b*M_%d + m)", t, t),
          sprintf("// + z_%d (array identity, row-major).", t),
          sd_z,
          ""
        )
      } else if (re_corr[t] && re_gen[t]) {
        c(
          sprintf("// item 32 general K = M_%d correlated RE term %d", t, t),
          sd_z,
          sprintf("    double L_%d[M_%d * M_%d];", t, t, t),
          sprintf("    brmscuda::recor::chol_corr_constrain_K(M_%d, q + OFF_L%d, L_%d, &lp);", t, t, t),
          ""
        )
      } else if (re_corr[t]) {
        c(
          sprintf("// item 5 CORRELATED RE term %d: sd_%d (LB) + z_%d (matrix,", t, t, t),
          sprintf("// COLUMN-major: (coeff i, group j) at OFF_Z%d + j*M_%d + i) +", t, t),
          sprintf("// L_%d (cholesky_factor_corr, K = M_%d).", t, t),
          sd_z,
          sprintf("    double t_L%d, s_L%d, dlogjL_L%d;", t, t, t),
          "    {",
          sprintf("      double logj_L%d = 0.0;", t),
          sprintf("      brmscuda::re::chol_corr_constrain_K2(q[OFF_L%d], &t_L%d, &s_L%d,", t, t, t),
          sprintf("                                           &logj_L%d, &dlogjL_L%d);", t, t),
          sprintf("      lp += logj_L%d;", t),
          "    }",
          ""
        )
      } else {
        c(
          sprintf("// P3.7 RE term %d: sd_%d (vector<lower=0>[M_%d], LB transform) +", t, t, t),
          sprintf("// z_%d (array[M_%d] vector[N_%d]; identity -- no transform, no", t, t, t),
          "// log-Jacobian; x_z aliases q directly, flat row-major: element",
          sprintf("// (m, n) at OFF_Z%d + m*N_%d + n).", t, t),
          sd_z,
          ""
        )
      }
    })),
    "",
    "    // ---- Step 2: priors",
    if (pure_hsgp_fast) {
      pr_i_c <- if (has_i_free) prior_norm_const(di$type, di$args) else 0.0
      pr_g_c <- if (has_s_free) prior_norm_const(ds$type, ds$args) else 0.0
      c(
        "#ifdef __CUDACC__",
        "    __shared__ double g_prior[D_P];",
        "#else",
        "    double g_prior[D_P];",
        "#endif",
        "    double lp_pri_t0 = 0.0;",
        "    if (tid == 0) {",
        "      for (int j = 0; j < KC; ++j) {",
        "        double dxj = 0.0;",
        "        lp_pri_t0 += prior_lpdf(PR_TYPE_B[j], x_b[j], PR_ARGS_B[j], &dxj) + TRUNC_B[j];",
        "        g_prior[OFF_B + j] = dxj * dx_b[j];",
        "      }",
        if (has_i_free) c(
          "      {",
          "        double dxi = 0.0;",
          sprintf("        lp_pri_t0 += prior_lpdf_noconst(PR_TYPE_INTERCEPT, x_int, PR_ARGS_INTERCEPT, &dxi) + %s;",
                  .brmscuda_fmt_num(di$trunc + pr_i_c)),
          "        g_prior[OFF_INTERCEPT] = dxi * dx_int;",
          "      }"
        ),
        if (has_s_free) c(
          "      {",
          "        double dxs = 0.0;",
          sprintf("        lp_pri_t0 += prior_lpdf_noconst(PR_TYPE_G, x_g, PR_ARGS_G, &dxs) + %s;",
                  .brmscuda_fmt_num(ds$trunc + pr_g_c)),
          "        g_prior[OFF_G] = dxs * dx_g;",
          "      }"
        ),
        unlist(lapply(gp_terms_meta, function(gm) {
          gi <- gp$terms[[gm$i]]
          c(
            unlist(lapply(seq_len(gm$Kgp), function(k) {
              dc <- gi$sdgp_priors[[k]]
              c(
                "      {",
                "        double dxs = 0.0;",
                sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_sdgp_%d[%d], PR_ARGS_SDGP_%d[%d], &dxs) + %s;",
                        as.integer(gm$sd_tb[k]), gm$i, k - 1L, gm$i, k - 1L,
                        .brmscuda_fmt_num(as.numeric(dc$trunc) + prior_norm_const(dc$type, dc$args))),
                sprintf("        g_prior[OFF_SDGP_%d + %d] = dxs * dx_sdgp_%d[%d];", gm$i, k - 1L, gm$i, k - 1L),
                "      }"
              )
            })),
            unlist(lapply(seq_len(gm$n_ls), function(e) {
              dc <- gi$lscale_priors[[e]]
              c(
                "      {",
                "        double dxl = 0.0;",
                sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_ls_%d[%d], PR_ARGS_LSCALE_%d[%d], &dxl) + %s;",
                        as.integer(gm$ls_tb[e]), gm$i, e - 1L, gm$i, e - 1L,
                        .brmscuda_fmt_num(as.numeric(dc$trunc) + prior_norm_const(dc$type, dc$args))),
                sprintf("        g_prior[OFF_LSCALE_%d + %d] = dxl * dx_ls_%d[%d];", gm$i, e - 1L, gm$i, e - 1L),
                "      }"
              )
            }))
          )
        })),
        "    }"
      )
    } else if (pure_fe_sm_fast) {
      pr_i_c <- if (has_i_free) prior_norm_const(di$type, di$args) else 0.0
      pr_g_c <- if (has_s_free) prior_norm_const(ds$type, ds$args) else 0.0
      c(
        "    double g_prior[D_P];",
        "    double lp_pri_t0 = 0.0;",
        "    if (tid == 0) {",
        "      for (int d = 0; d < D; ++d) g_prior[d] = 0.0;",
        if (KC > 0L) unlist(lapply(seq_len(KC), function(j) {
          dc <- descs[[j]]
          c(
            "      {",
            "        double dxj = 0.0;",
            sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_b[%d], PR_ARGS_B[%d], &dxj) + %s;",
                    as.integer(dc$type), j - 1L, j - 1L,
                    .brmscuda_fmt_num(as.numeric(dc$trunc) + prior_norm_const(dc$type, dc$args))),
            sprintf("        g_prior[OFF_B + %d] = dxj * dx_b[%d];", j - 1L, j - 1L),
            "      }"
          )
        })),
        if (has_i_free) c(
          "      {",
          "        double dxi = 0.0;",
          sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_int, PR_ARGS_INTERCEPT, &dxi) + %s;",
                  as.integer(di$type), .brmscuda_fmt_num(di$trunc + pr_i_c)),
          "        g_prior[OFF_INTERCEPT] = dxi * dx_int;",
          "      }"
        ),
        if (has_s_free) c(
          "      {",
          "        double dxs = 0.0;",
          sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_g, PR_ARGS_G, &dxs) + %s;",
                  as.integer(ds$type), .brmscuda_fmt_num(ds$trunc + pr_g_c)),
          "        g_prior[OFF_G] = dxs * dx_g;",
          "      }"
        ),
        if (has_sm && sm_Ks > 0L) unlist(lapply(seq_len(sm_Ks), function(j) {
          dc <- sm$priors$bs[[j]]
          c(
            "      {",
            "        double dxj = 0.0;",
            sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_sm_bs[%d], PR_ARGS_SM_BS[%d], &dxj) + %s;",
                    as.integer(dc$type), j - 1L, j - 1L,
                    .brmscuda_fmt_num(as.numeric(dc$trunc) + prior_norm_const(dc$type, dc$args))),
            sprintf("        g_prior[OFF_SM_BS + %d] = dxj * dx_sm_bs[%d];", j - 1L, j - 1L),
            "      }"
          )
        })),
        if (has_sm) unlist(lapply(sm_sds_info, function(si) c(
          "      {",
          sprintf("        for (int j = 0; j < NB_SM_%d; ++j) {", si$term_i),
          "          double dxs = 0.0;",
          sprintf("          lp_pri_t0 += prior_lpdf_noconst(%d, x_sds_%d[j], PR_ARGS_SDS_%d, &dxs);",
                  as.integer(si$prior$type), si$term_i, si$term_i),
          sprintf("          g_prior[OFF_SDS_%d + j] = dxs * dx_sds_%d[j];", si$term_i, si$term_i),
          "        }",
          sprintf("        lp_pri_t0 += %s;",
                  .brmscuda_fmt_num(as.numeric(si$prior$trunc) +
                                    as.numeric(si$nb) * prior_norm_const(si$prior$type, si$prior$args))),
          "      }"
        ))),
        if (has_sm) unlist(lapply(sm_blocks, function(sb) c(
          sprintf("      for (int k = 0; k < KNOTS_SM_%d; ++k) {", sb$b),
          "        double dz = 0.0;",
          sprintf("        lp_pri_t0 += brmscuda::smooth::std_normal_lpdf1(x_zs_%d[k], &dz);", sb$b),
          sprintf("        g_prior[OFF_ZS_%d + k] = dz;", sb$b),
          "      }"
        ))),
        "    }"
      )
    } else if (coop_sm_fast) {
      pr_i_c <- if (has_i_free) prior_norm_const(di$type, di$args) else 0.0
      pr_g_c <- if (has_s_free) prior_norm_const(ds$type, ds$args) else 0.0
      c(
        "    double lp_pri_t0 = 0.0;",
        "    double g_pri_int = 0.0, g_pri_g = 0.0;",
        sprintf("    double g_pri_b[%d];", KC_P),
        if (sm_Ks > 0L) sprintf("    double g_pri_bs[%d];", sm_Ks_p),
        unlist(lapply(sm_sds_info, function(si)
          sprintf("    double g_pri_sds_%d[%d];", si$term_i, si$nb))),
        "    if (tid == 0) {",
        if (KC > 0L) unlist(lapply(seq_len(KC), function(j) {
          dc <- descs[[j]]
          c(
            "      {",
            "        double dxj = 0.0;",
            sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_b[%d], PR_ARGS_B[%d], &dxj) + %s;",
                    as.integer(dc$type), j - 1L, j - 1L,
                    .brmscuda_fmt_num(as.numeric(dc$trunc) + prior_norm_const(dc$type, dc$args))),
            sprintf("        g_pri_b[%d] = dxj * dx_b[%d];", j - 1L, j - 1L),
            "      }"
          )
        })),
        if (has_i_free) c(
          "      {",
          "        double dxi = 0.0;",
          sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_int, PR_ARGS_INTERCEPT, &dxi) + %s;",
                  as.integer(di$type), .brmscuda_fmt_num(di$trunc + pr_i_c)),
          "        g_pri_int = dxi * dx_int;",
          "      }"
        ),
        if (has_s_free) c(
          "      {",
          "        double dxs = 0.0;",
          sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_g, PR_ARGS_G, &dxs) + %s;",
                  as.integer(ds$type), .brmscuda_fmt_num(ds$trunc + pr_g_c)),
          "        g_pri_g = dxs * dx_g;",
          "      }"
        ),
        if (sm_Ks > 0L) unlist(lapply(seq_len(sm_Ks), function(j) {
          dc <- sm$priors$bs[[j]]
          c(
            "      {",
            "        double dxj = 0.0;",
            sprintf("        lp_pri_t0 += prior_lpdf_noconst(%d, x_sm_bs[%d], PR_ARGS_SM_BS[%d], &dxj) + %s;",
                    as.integer(dc$type), j - 1L, j - 1L,
                    .brmscuda_fmt_num(as.numeric(dc$trunc) + prior_norm_const(dc$type, dc$args))),
            sprintf("        g_pri_bs[%d] = dxj * dx_sm_bs[%d];", j - 1L, j - 1L),
            "      }"
          )
        })),
        unlist(lapply(sm_sds_info, function(si) c(
          "      {",
          sprintf("        for (int j = 0; j < NB_SM_%d; ++j) {", si$term_i),
          "          double dxs = 0.0;",
          sprintf("          lp_pri_t0 += prior_lpdf_noconst(%d, x_sds_%d[j], PR_ARGS_SDS_%d, &dxs);",
                  as.integer(si$prior$type), si$term_i, si$term_i),
          sprintf("          g_pri_sds_%d[j] = dxs * dx_sds_%d[j];", si$term_i, si$term_i),
          "        }",
          sprintf("        lp_pri_t0 += %s;",
                  .brmscuda_fmt_num(as.numeric(si$prior$trunc) +
                                    as.numeric(si$nb) * prior_norm_const(si$prior$type, si$prior$args))),
          "      }"
        ))),
        "    }"
      )
    } else c(
      if (has_hsgp) c(
        "#ifdef __CUDACC__",
        "    __shared__ double g_prior[D_P];",
        "    for (int d = tid; d < D; d += nthreads) g_prior[d] = 0.0;",
        "    __syncthreads();",
        "#else",
        "    double g_prior[D_P];",
        "    for (int d = 0; d < D; ++d) g_prior[d] = 0.0;",
        "#endif"
      ) else c(
        sprintf("    double g_prior[D_P];"),
        "    for (int d = 0; d < D; ++d) g_prior[d] = 0.0;"
      ),
      "    for (int j = 0; j < KC; ++j) {",
      "      double dxj = 0.0;",
      "      lp += prior_lpdf(PR_TYPE_B[j], x_b[j], PR_ARGS_B[j], &dxj)",
      "            + TRUNC_B[j];",
      "      g_prior[OFF_B + j] = dxj * dx_b[j];",
      "    }",
      "    if (HAS_INTERCEPT) {",
      "      double dxi = 0.0;",
      sprintf("      lp += prior_lpdf_noconst(PR_TYPE_INTERCEPT, x_int, PR_ARGS_INTERCEPT, &dxi) + %s;",
              .brmscuda_fmt_num(di$trunc + prior_norm_const(di$type, di$args))),
      "      g_prior[OFF_INTERCEPT] = dxi * dx_int;",
      "    }",
      "    if (HAS_G) {",
      "      double dxs = 0.0;",
      sprintf("      lp += prior_lpdf_noconst(PR_TYPE_G, x_g, PR_ARGS_G, &dxs) + %s;",
              .brmscuda_fmt_num(ds$trunc + prior_norm_const(ds$type, ds$args))),
      "      g_prior[OFF_G] = dxs * dx_g;",
      "    }"
    ),
    if (has_s2_free) c(
      "    {",
      "      double dxs2 = 0.0;",
      # brms's default uniform(0, min_Y) depends on the data: emit it at run time
      if (isTRUE(ir$runtime_ub$default_prior)) "      lp -= log(G2_UB);" else c(
        "      lp += prior_lpdf(PR_TYPE_G2, x_g2, PR_ARGS_G2, &dxs2)",
        "            + TRUNC_G2;"),
      "      g_prior[OFF_G2] = dxs2 * dx_g2;",
      "    }"
    ),
    if (has_s3_free) c(
      "    {",
      "      double dxs3 = 0.0;",
      "      lp += prior_lpdf(PR_TYPE_G3, x_g3, PR_ARGS_G3, &dxs3)",
      "            + TRUNC_G3;",
      "      g_prior[OFF_G3] = dxs3 * dx_g3;",
      "    }"
    ),
    if (has_shr) {
      if (identical(shr$type, "horseshoe")) c(
        "    for (int j = 0; j < KC; ++j) {",
        "      double dz = 0.0;",
        "      lp += brmscuda::shrinkage::std_normal_lpdf1(x_zb[j], &dz);",
        "      g_prior[OFF_B + j] += dz;",
        "    }",
        "    {",
        "      const double sc_g = HS_AUTOSCALE ? (HS_SCALE_GLOBAL * x_g) : HS_SCALE_GLOBAL;",
        "      double dxg = 0.0, dsc = 0.0;",
        "      lp += brmscuda::shrinkage::half_student_t_lpdf_dscale(x_hs_g, HS_DF_GLOBAL, sc_g, &dxg, &dsc);",
        "      g_prior[OFF_HS_GLOBAL] += dxg * dx_hs_g;",
        "      if (HS_AUTOSCALE) g_prior[OFF_G] += dsc * HS_SCALE_GLOBAL * dx_g;",
        "    }",
        "    {",
        "      double dxsl = 0.0;",
        "      lp += inv_gamma_lpdf(x_hs_sl, 0.5 * HS_DF_SLAB, 0.5 * HS_DF_SLAB, &dxsl);",
        "      g_prior[OFF_HS_SLAB] += dxsl * dx_hs_sl;",
        "    }",
        "    for (int j = 0; j < KC; ++j) {",
        "      double dxl = 0.0;",
        "      lp += brmscuda::shrinkage::half_student_t_lpdf_dscale(x_hs_loc[j], HS_DF, 1.0, &dxl, nullptr);",
        "      g_prior[OFF_HS_LOCAL + j] += dxl * dx_hs_loc[j];",
        "    }"
      ) else c(
        "    for (int j = 0; j < KC; ++j) {",
        "      double dz = 0.0;",
        "      lp += brmscuda::shrinkage::std_normal_lpdf1(x_zb[j], &dz);",
        "      g_prior[OFF_B + j] += dz;",
        "    }",
        "    {",
        "      double dxr2 = 0.0;",
        "      lp += beta_prior_lpdf(x_r2, R2D2_A1, R2D2_A2, &dxr2);",
        "      g_prior[OFF_R2D2_R2] += dxr2 * dx_r2;",
        "    }",
        "    lp += brmscuda::special::dirichlet_lpdf_and_qgrad(KC, x_r2_phi, lx_r2_phi, data.aux_d + R2D2_CONS_AD, g_prior + OFF_R2D2_PHI);"
      )
    },
    if (has_any_dpar) unlist(lapply(dpar_list, function(dm) c(
      sprintf("    for (int j = 0; j < KC_D%d; ++j) {", dm$idx),
      "      double dxj = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_B_D%d[j], x_b_d%d[j], PR_ARGS_B_D%d[j], &dxj) + TRUNC_B_D%d[j];",
              dm$idx, dm$idx, dm$idx, dm$idx),
      sprintf("      g_prior[OFF_B_D%d + j] = dxj * dx_b_d%d[j];", dm$idx, dm$idx),
      "    }",
      sprintf("    if (HAS_I_D%d) {", dm$idx),
      "      double dxi = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_I_D%d, x_int_d%d, PR_ARGS_I_D%d, &dxi) + TRUNC_I_D%d;",
              dm$idx, dm$idx, dm$idx, dm$idx),
      sprintf("      g_prior[OFF_I_D%d] = dxi * dx_int_d%d;", dm$idx, dm$idx),
      "    }"
    ))),
    if (has_sm && !pure_fe_sm_fast && !coop_sm_fast) c(
      if (sm_Ks > 0L) c(
        "    for (int j = 0; j < SM_KS; ++j) {",
        "      double dxj = 0.0;",
        "      lp += prior_lpdf(PR_TYPE_SM_BS[j], x_sm_bs[j], PR_ARGS_SM_BS[j], &dxj) + TRUNC_SM_BS[j];",
        "      g_prior[OFF_SM_BS + j] = dxj * dx_sm_bs[j];",
        "    }"
      ),
      unlist(lapply(sm_sds_info, function(si) c(
        "    {",
        sprintf("      for (int j = 0; j < NB_SM_%d; ++j) {", si$term_i),
        "        double dxs = 0.0;",
        sprintf("        lp += prior_lpdf_noconst(PR_TYPE_SDS_%d, x_sds_%d[j], PR_ARGS_SDS_%d, &dxs);",
                si$term_i, si$term_i, si$term_i),
        sprintf("        g_prior[OFF_SDS_%d + j] = dxs * dx_sds_%d[j];", si$term_i, si$term_i),
        "      }",
        sprintf("      lp += %s;", .brmscuda_fmt_num(as.numeric(si$prior$trunc) + as.numeric(si$nb) * prior_norm_const(si$prior$type, si$prior$args))),
        "    }"
      )))
    ),
    if (has_gp) c(
      if (!pure_hsgp_fast) unlist(lapply(gp_terms_meta, function(gm) c(
        unlist(lapply(seq_len(gm$Kgp), function(k) c(
          "    {",
          "      double dxs = 0.0;",
          sprintf("      lp += prior_lpdf(%d, x_sdgp_%d[%d], PR_ARGS_SDGP_%d[%d], &dxs) + %s;",
                  as.integer(gm$sd_tb[k]), gm$i, k - 1L, gm$i, k - 1L, gm$sd_trb[k]),
          sprintf("      g_prior[OFF_SDGP_%d + %d] = dxs * dx_sdgp_%d[%d];", gm$i, k - 1L, gm$i, k - 1L),
          "    }"
        ))),
        unlist(lapply(seq_len(gm$n_ls), function(e) c(
          "    {",
          "      double dxl = 0.0;",
          sprintf("      lp += prior_lpdf(%d, x_ls_%d[%d], PR_ARGS_LSCALE_%d[%d], &dxl) + %s;",
                  as.integer(gm$ls_tb[e]), gm$i, e - 1L, gm$i, e - 1L, gm$ls_trb[e]),
          sprintf("      g_prior[OFF_LSCALE_%d + %d] = dxl * dx_ls_%d[%d];", gm$i, e - 1L, gm$i, e - 1L),
          "    }"
        )))
      ))),
      unlist(lapply(exact_subs, function(gs) c(
        sprintf("    for (int m = 0; m < GP_M_%d; ++m) {", gs$s),
        "      double dz = 0.0;",
        sprintf("      lp += brmscuda::gp::std_normal_lpdf1(x_zgp_%d[m], &dz);", gs$s),
        sprintf("      g_prior[OFF_ZGP_%d + m] = dz;", gs$s),
        "    }"
      ))),
      # Forward GP / HSGP evaluation before the observation loop
      "    bool gp_ok = true;",
      if (has_exact_gp) c(
        "#ifdef __CUDACC__",
        "    __shared__ double s_gp_L[GP_EXACT_MAX_TRI];",
        "    __shared__ double s_gp_B[GP_EXACT_MAX_TRI];",
        "    __shared__ int s_gp_ok;",
        unlist(lapply(exact_subs, function(gs)
          sprintf("    __shared__ double s_gp_f_%d[%d];", gs$s, gs$M))),
        "#else",
        "    double s_gp_L[GP_EXACT_MAX_TRI];",
        "    double s_gp_B[GP_EXACT_MAX_TRI];",
        "    int s_gp_ok = 1;",
        unlist(lapply(exact_subs, function(gs)
          sprintf("    double s_gp_f_%d[%d];", gs$s, gs$M))),
        "#endif",
        "    if (tid == 0) {",
        "      s_gp_ok = 1;",
        unlist(lapply(exact_subs, function(gs) c(
          sprintf("      if (s_gp_ok && !brmscuda::gp::exact_gp_forward_exp_quad(GP_M_%d, GP_DGP_%d, GP_DLS_%d, data.aux_d + GP_AUX_D_%d, x_sdgp_%d[%d], x_ls_%d + %d, x_zgp_%d, s_gp_L, s_gp_f_%d)) s_gp_ok = 0;",
                  gs$s, gs$s, gs$s, gs$s, gs$term_i, gs$k - 1L, gs$term_i, (gs$k - 1L) * gs$Dls, gs$s, gs$s)
        ))),
        "    }",
        "#ifdef __CUDACC__",
        "    __syncthreads();",
        "#endif",
        "    if (!s_gp_ok) gp_ok = false;"
      ),
      if (has_hsgp) c(
        "#ifdef __CUDACC__",
        unlist(lapply(hsgp_subs, function(gs) c(
          sprintf("    __shared__ double s_gp_ss_%d[%d];", gs$s, gs$M),
          sprintf("    __shared__ double s_gp_rgp_%d[%d];", gs$s, gs$M),
          if (isTRUE(ir$fp32_gemv)) sprintf("    __shared__ float s_gp_rgpf_%d[%d];", gs$s, gs$M)
        ))),
        "#else",
        unlist(lapply(hsgp_subs, function(gs) c(
          sprintf("    double s_gp_ss_%d[%d];", gs$s, gs$M),
          sprintf("    double s_gp_rgp_%d[%d];", gs$s, gs$M),
          if (isTRUE(ir$fp32_gemv)) sprintf("    float s_gp_rgpf_%d[%d];", gs$s, gs$M)
        ))),
        "#endif",
        unlist(lapply(hsgp_subs, function(gs) c(
          "    if (gp_ok) {",
          "      double sqrt_c_all = 0.0, c_m = 0.0, half_expo = 0.0;",
          sprintf("      if (!brmscuda::gp::hsgp_forward_setup_fast(GP_COV_%d, GP_DGP_%d, GP_DLS_%d, GP_SPD_BASE_%d, x_sdgp_%d[%d], x_ls_%d + %d, &sqrt_c_all, &c_m, &half_expo)) {",
                  gs$s, gs$s, gs$s, gs$s, gs$term_i, gs$k - 1L, gs$term_i, (gs$k - 1L) * gs$Dls),
          "        gp_ok = false;",
          "      } else {",
          sprintf("        for (int m = tid; m < GP_M_%d; m += nthreads) {", gs$s),
          "          double ss_m = 0.0, rgp_m = 0.0;",
          sprintf("          brmscuda::gp::hsgp_forward_elem_fast(GP_COV_%d, GP_DGP_%d, GP_DLS_%d, data.aux_d + GP_AUX_D_%d + (size_t)m * GP_DGP_%d, x_ls_%d + %d, sqrt_c_all, c_m, half_expo, q[OFF_ZGP_%d + m], &ss_m, &rgp_m);",
                  gs$s, gs$s, gs$s, gs$s, gs$s, gs$term_i, (gs$k - 1L) * gs$Dls, gs$s),
          sprintf("          s_gp_ss_%d[m] = ss_m;", gs$s),
          sprintf("          s_gp_rgp_%d[m] = rgp_m;", gs$s),
          if (isTRUE(ir$fp32_gemv)) sprintf("          s_gp_rgpf_%d[m] = (float)rgp_m;", gs$s),
          "        }",
          "      }",
          "    }"
        ))),
        "#ifdef __CUDACC__",
        "    __syncthreads();",
        "#endif"
      ),
      "    if (!gp_ok) {",
      "      if (tid == 0) { for (int d = 0; d < D; ++d) grad[d] = 0.0; }",
      "      return -kInf;",
      "    }"
    ),
    if (has_mo) c(
      unlist(lapply(mo_simos, function(ms)
        sprintf("    lp += brmscuda::special::dirichlet_lpdf_and_qgrad(JMO_%d, x_simo_%d, lx_simo_%d, data.aux_d + MO_AD_%d, g_prior + OFF_SIMO_%d);",
                ms$m, ms$m, ms$m, ms$m, ms$m)
      )),
      "    for (int j = 0; j < MO_KSP; ++j) {",
      "      double dxj = 0.0;",
      "      lp += prior_lpdf(PR_TYPE_MO_BSP[j], x_bsp[j], PR_ARGS_MO_BSP[j], &dxj) + TRUNC_MO_BSP[j];",
      "      g_prior[OFF_MO_BSP + j] = dxj * dx_bsp[j];",
      "    }"
    ),
    if (has_me) c(
      "    for (int j = 0; j < ME_KSP; ++j) {",
      "      double dxj = 0.0;",
      "      lp += prior_lpdf(PR_TYPE_ME_BSP[j], x_me_bsp[j], PR_ARGS_ME_BSP[j], &dxj) + TRUNC_ME_BSP[j];",
      "      g_prior[OFF_ME_BSP + j] = dxj * dx_me_bsp[j];",
      "    }",
      "    for (int m = 0; m < ME_M; ++m) {",
      "      double dxm = 0.0;",
      "      lp += prior_lpdf(PR_TYPE_MEANME[m], x_meanme[m], PR_ARGS_MEANME[m], &dxm) + TRUNC_MEANME[m];",
      "      g_prior[OFF_MEANME + m] = dxm * dx_meanme[m];",
      "      double dxs = 0.0;",
      "      lp += prior_lpdf(PR_TYPE_SDME[m], x_sdme[m], PR_ARGS_SDME[m], &dxs) + TRUNC_SDME[m];",
      "      g_prior[OFF_SDME + m] = dxs * dx_sdme[m];",
      "    }"
    ),
    if (has_ord) c(
      sprintf("    double g_ord_int_pr[%d];", ord$nthres),
      "    for (int k = 0; k < ORD_NTHRES; ++k) {",
      "      double dxk = 0.0;",
      "      lp += prior_lpdf(PR_TYPE_ORD_INT[k], x_ord_int[k], PR_ARGS_ORD_INT[k], &dxk) + TRUNC_ORD_INT[k];",
      "      g_ord_int_pr[k] = dxk;",
      "    }",
      if (ord$Kcs > 0L) c(
        "    for (int k = 0; k < ORD_NTHRES; ++k) {",
        "      for (int j = 0; j < ORD_KCS; ++j) {",
        "        const int e = k * ORD_KCS + j;",
        "        double dxe = 0.0;",
        "        lp += prior_lpdf(PR_TYPE_ORD_BCS[j], x_bcs[e], PR_ARGS_ORD_BCS[j], &dxe) + TRUNC_ORD_BCS[j];",
        "        g_prior[OFF_ORD_BCS + e] = dxe * dx_bcs[e];",
        "      }",
        "    }"
      )
    ),
    if (has_cat) unlist(lapply(cat_list, function(cm) c(
      sprintf("    for (int j = 0; j < CAT_KC_%d; ++j) {", cm$idx),
      "      double dxj = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_CAT_B_%d[j], x_cat_b_%d[j], PR_ARGS_CAT_B_%d[j], &dxj) + TRUNC_CAT_B_%d[j];",
              cm$idx, cm$idx, cm$idx, cm$idx),
      sprintf("      g_prior[OFF_CAT_B_%d + j] = dxj * dx_cat_b_%d[j];", cm$idx, cm$idx),
      "    }",
      sprintf("    if (CAT_HAS_I_%d) {", cm$idx),
      "      double dxi = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_CAT_I_%d, x_cat_i_%d, PR_ARGS_CAT_I_%d, &dxi) + TRUNC_CAT_I_%d;",
              cm$idx, cm$idx, cm$idx, cm$idx),
      sprintf("      g_prior[OFF_CAT_I_%d] = dxi * dx_cat_i_%d;", cm$idx, cm$idx),
      "    }"
    ))),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) c(
      if (re_by[t]) c(
        sprintf("// item 6 BY: sd_%d prior (Stan lprior block: student_t_lpdf(", t),
        sprintf("// to_vector(sd_%d | ...)) sums over the M_%d*Nby_%d = %d", t, t, t,
                as.integer(ir$re[[sprintf("M_%d", t)]] * ir$re$Nby_t[t])),
        sprintf("// elements; the -M_%d*lccdf truncation is added once).", t)
      ) else c(
        sprintf("// P3.7 RE: sd_%d prior (Stan lprior block: the vectorised", t),
        sprintf("// student_t_lpdf(sd_%d | ...) is the sum over the M_%d elements,", t, t),
        sprintf("// plus the -M_%d*lccdf truncation constant, which is added once).", t)
      ),
      "    {",
      if (!is.null(ir$priors$sd[[t]]$per_m)) c(
        sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
        "        double dxsd = 0.0;",
        sprintf("        lp += prior_lpdf(PR_TYPE_SD%d_M[m], x_sd%d[m], PR_ARGS_SD%d_M[m], &dxsd) + TRUNC_SD%d_M[m];", t, t, t, t),
        sprintf("        g_prior[OFF_SD%d + m] = dxsd * dx_sd%d[m];", t, t),
        "      }"
      ) else c(
        if (re_by[t]) sprintf("      for (int e = 0; e < M_%d * NBY_%d; ++e) {", t, t)
        else           sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
        "        double dxsd = 0.0;",
        if (re_by[t]) c(
          sprintf("        lp += prior_lpdf(PR_TYPE_SD%d, x_sd%d[e], PR_ARGS_SD%d, &dxsd);", t, t, t),
          sprintf("        g_prior[OFF_SD%d + e] = dxsd * dx_sd%d[e];", t, t)
        ) else c(
          sprintf("        lp += prior_lpdf(PR_TYPE_SD%d, x_sd%d[m], PR_ARGS_SD%d, &dxsd);", t, t, t),
          sprintf("        g_prior[OFF_SD%d + m] = dxsd * dx_sd%d[m];", t, t)
        ),
        "      }",
        sprintf("      lp += TRUNC_SD%d;", t)
      ),
      "    }",
      if (re_corr[t] && re_gen[t]) c(
        sprintf("    lp += brmscuda::recor::lkj_corr_cholesky_lpdf_K(M_%d, L_%d, LKJ_ETA%d);", t, t, t)
      ) else if (re_corr[t]) {
        eta7 <- as.numeric(ir$re$corr_eta[t])
        if (abs(eta7 - 1) <= 1e-12) c(
          sprintf("// item 5: LKJ(eta) prior on L_%d (Stan lprior block:", t),
          sprintf("// lkj_corr_cholesky_lpdf(L_%d | eta)). eta == 1 makes the", t),
          "// L-dependent terms vanish, so the density is the constant",
          "// do_lkj_constant(eta, K) -- zero gradient contribution.",
          sprintf("    lp += LKJ_CONST%d;", t)
        ) else c(
          sprintf("// item 7: LKJ(eta = %s) prior on L_%d -- FULL density:", t, eta7),
          sprintf("// do_lkj_constant + (2*eta-2)*log(s_L%d); chain rule", t),
          "// d/dqL[(2*eta-2)*log(s)] = (2*eta-2)*(-t) = 2*(1-eta)*t:",
          sprintf("    lp += LKJ_CONST%d + (2 * LKJ_ETA%d - 2) * log(s_L%d);", t, t, t),
          sprintf("    g_prior[OFF_L%d] += 2 * (1 - LKJ_ETA%d) * t_L%d;", t, t, t)
        )
      },
      ""
    ))),
    "",
    "    // ---- Step 3: likelihood (observations split across threads)",
    if (fast_gauss_lik) c(
      "    const double g_inv_sig = (x_g > 0.0 && x_g < kInf) ? (1.0 / x_g) : 0.0;",
      "    const double g_inv_sig2 = g_inv_sig * g_inv_sig;",
      "    const double g_log_c = (x_g > 0.0 && x_g < kInf) ? (-log(x_g) - 0.5 * kLog2Pi) : -kInf;"
    ),
    if (pure_hsgp_fast || pure_fe_sm_fast || coop_sm_fast) "    double loc_lp = lp_pri_t0;" else "    double loc_lp = 0.0;",
    "    double loc_gi = 0.0;",
    "    double loc_gs = 0.0;",
    if (has_s2_free) "    double loc_gs2 = 0.0;",
    if (has_s3_free) "    double loc_gs3 = 0.0;",
    sprintf("    double loc_gb[KC_P];"),
    "    for (int j = 0; j < KC; ++j) loc_gb[j] = 0.0;",
    if (has_any_dpar) unlist(lapply(dpar_list, function(dm) c(
      sprintf("    double loc_gi_d%d = 0.0;", dm$idx),
      sprintf("    double loc_gb_d%d[%d];", dm$idx, dm$kc_p),
      sprintf("    for (int j = 0; j < KC_D%d; ++j) loc_gb_d%d[j] = 0.0;", dm$idx, dm$idx)
    ))),
    if (coop_sm_fast) c(
      unlist(lapply(sm_blocks, function(sb)
        sprintf("    double loc_gsds_b_%d = 0.0;", sb$b))),
      if (use_fp32_sm_pack) c(
        "#ifdef __CUDACC__",
        sprintf("    __shared__ float s_sm_wf[%d];", sm_m_tot),
        "    __shared__ float s_deta_sm[512];",
        "    const float* sm_obs_col = reinterpret_cast<const float*>(data.obs_d);",
        "    const float* sm_obs_row = sm_obs_col + (size_t)data.N * (size_t)data.n_obs_d_cols;",
        if (sm_Ks > 0L)
          "    for (int j = tid; j < SM_KS; j += nthreads) s_sm_wf[SM_XS_OFF + j] = (float)x_sm_bs[j];",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("    for (int k = tid; k < KNOTS_SM_%d; k += nthreads) s_sm_wf[OBS_OFF_ZS_%d + k] = (float)(x_sds_%d[%d] * q[OFF_ZS_%d + k]);",
                  sb$b, sb$b, sb$term_i, sb$basis_j - 1L, sb$b))),
        "    __syncthreads();",
        "#else",
        sprintf("    double s_sm_w[%d];", sm_m_tot),
        "    double s_deta_sm[512];",
        if (sm_Ks > 0L)
          "    for (int j = 0; j < SM_KS; ++j) s_sm_w[SM_XS_OFF + j] = x_sm_bs[j];",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("    for (int k = 0; k < KNOTS_SM_%d; ++k) s_sm_w[OBS_OFF_ZS_%d + k] = x_sds_%d[%d] * q[OFF_ZS_%d + k];",
                  sb$b, sb$b, sb$term_i, sb$basis_j - 1L, sb$b))),
        "#endif"
      ) else c(
        "#ifdef __CUDACC__",
        sprintf("    __shared__ double s_sm_w[%d];", sm_m_tot),
        if (isTRUE(ir$fp32_gemv)) "    __shared__ float s_deta_sm[512];" else "    __shared__ double s_deta_sm[512];",
        "#else",
        sprintf("    double s_sm_w[%d];", sm_m_tot),
        if (isTRUE(ir$fp32_gemv)) "    float s_deta_sm[512];" else "    double s_deta_sm[512];",
        "#endif",
        if (sm_Ks > 0L)
          "    for (int j = tid; j < SM_KS; j += nthreads) s_sm_w[SM_XS_OFF + j] = x_sm_bs[j];",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("    for (int k = tid; k < KNOTS_SM_%d; k += nthreads) s_sm_w[OBS_OFF_ZS_%d + k] = x_sds_%d[%d] * q[OFF_ZS_%d + k];",
                  sb$b, sb$b, sb$term_i, sb$basis_j - 1L, sb$b))),
        "#ifdef __CUDACC__",
        "    __syncthreads();",
        "#endif"
      )
    ) else if (has_sm && pure_fe_sm_fast) c(
      if (use_fp32_sm_pack) c(
        "#ifdef __CUDACC__",
        "    const float* sm_obs_col = reinterpret_cast<const float*>(data.obs_d);",
        "#endif"
      ),
      if (sm_Ks > 0L) c(
        if (use_fp32_sm_pack) c(
          "#ifdef __CUDACC__",
          sprintf("    float loc_gbs_sm[%d]; float x_sm_bsf[%d];", sm_Ks_p, sm_Ks_p),
          "    for (int j = 0; j < SM_KS; ++j) { loc_gbs_sm[j] = 0.0f; x_sm_bsf[j] = (float)x_sm_bs[j]; }",
          "#else",
          sprintf("    double loc_gbs_sm[%d];", sm_Ks_p),
          "    for (int j = 0; j < SM_KS; ++j) loc_gbs_sm[j] = 0.0;",
          "#endif"
        ) else c(
          sprintf("    double loc_gbs_sm[%d];", sm_Ks_p),
          "    for (int j = 0; j < SM_KS; ++j) loc_gbs_sm[j] = 0.0;"
        )
      ),
      unlist(lapply(sm_blocks, function(sb) c(
        sprintf("    double w_sm_%d[%d];", sb$b, sb$knots),
        sprintf("    for (int k = 0; k < KNOTS_SM_%d; ++k) w_sm_%d[k] = x_sds_%d[%d] * x_zs_%d[k];",
                sb$b, sb$b, sb$term_i, sb$basis_j - 1L, sb$b),
        if (use_fp32_sm_pack) c(
          "#ifdef __CUDACC__",
          sprintf("    float wf_sm_%d[%d]; float loc_gzs_%d[%d];", sb$b, sb$knots, sb$b, sb$knots),
          sprintf("    for (int k = 0; k < KNOTS_SM_%d; ++k) { wf_sm_%d[k] = (float)w_sm_%d[k]; loc_gzs_%d[k] = 0.0f; }",
                  sb$b, sb$b, sb$b, sb$b),
          "#else",
          sprintf("    double loc_gzs_%d[%d];", sb$b, sb$knots),
          sprintf("    for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] = 0.0;", sb$b, sb$b),
          "#endif"
        ) else c(
          sprintf("    double loc_gzs_%d[%d];", sb$b, sb$knots),
          sprintf("    for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] = 0.0;", sb$b, sb$b)
        )
      )))
    ) else if (has_sm) c(
      if (sm_Ks > 0L) c(
        sprintf("    double loc_gbs_sm[%d];", sm_Ks_p),
        "    for (int j = 0; j < SM_KS; ++j) loc_gbs_sm[j] = 0.0;"
      ),
      unlist(lapply(sm_sds_info, function(si) c(
        sprintf("    double loc_gsds_%d[%d];", si$term_i, si$nb),
        sprintf("    for (int j = 0; j < NB_SM_%d; ++j) loc_gsds_%d[j] = 0.0;", si$term_i, si$term_i)
      ))),
      unlist(lapply(sm_blocks, function(sb) c(
        sprintf("    double loc_gzs_%d[%d];", sb$b, sb$knots),
        sprintf("    for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] = 0.0;", sb$b, sb$b)
      )))
    ),
    if (has_exact_gp) unlist(lapply(exact_subs, function(gs) c(
      sprintf("    double loc_ggp_%d[%d];", gs$s, gs$M),
      sprintf("    for (int m = 0; m < GP_M_%d; ++m) loc_ggp_%d[m] = 0.0;", gs$s, gs$s)
    ))),
    if (has_mo) c(
      sprintf("    double loc_gbsp[%d];", mo$Ksp),
      "    for (int j = 0; j < MO_KSP; ++j) loc_gbsp[j] = 0.0;",
      unlist(lapply(mo_simos, function(ms) c(
        sprintf("    double loc_gmo_%d[%d];", ms$m, ms$K),
        sprintf("    for (int j = 0; j < JMO_%d; ++j) loc_gmo_%d[j] = 0.0;", ms$m, ms$m)
      )))
    ),
    if (has_me) c(
      sprintf("    double loc_gme_bsp[%d];", me_ir$Ksp),
      "    for (int j = 0; j < ME_KSP; ++j) loc_gme_bsp[j] = 0.0;",
      sprintf("    double loc_gmeanme[%d], loc_gsdme[%d];", me_ir$Mme, me_ir$Mme),
      "    for (int m = 0; m < ME_M; ++m) { loc_gmeanme[m] = 0.0; loc_gsdme[m] = 0.0; }"
    ),
    if (has_ord) c(
      sprintf("    double loc_gord_int[%d];", ord$nthres),
      "    for (int k = 0; k < ORD_NTHRES; ++k) loc_gord_int[k] = 0.0;",
      if (ord$Kcs > 0L) c(
        sprintf("    double loc_gbcs[%d];", ord$Kcs * ord$nthres),
        "    for (int e = 0; e < ORD_KCS * ORD_NTHRES; ++e) loc_gbcs[e] = 0.0;"
      )
    ),
    if (has_cat) unlist(lapply(cat_list, function(cm) c(
      sprintf("    double loc_gcat_i_%d = 0.0;", cm$idx),
      sprintf("    double loc_gcat_b_%d[%d];", cm$idx, cm$kc_p),
      sprintf("    for (int j = 0; j < CAT_KC_%d; ++j) loc_gcat_b_%d[j] = 0.0;", cm$idx, cm$idx)
    ))),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) c(
      if (re_by[t]) sprintf("    double loc_gsd%d[M_%d * NBY_%d];", t, t, t)
      else           sprintf("    double loc_gsd%d[M_%d];", t, t),
      if (re_by[t]) sprintf("    for (int e = 0; e < M_%d * NBY_%d; ++e) loc_gsd%d[e] = 0.0;", t, t, t)
      else           sprintf("    for (int m = 0; m < M_%d; ++m) loc_gsd%d[m] = 0.0;", t, t),
      sprintf("    double loc_gz%d[M_%d * N_%d];", t, t, t),
      sprintf("    for (int j = 0; j < M_%d * N_%d; ++j) loc_gz%d[j] = 0.0;", t, t, t),
      if (re_corr[t] && re_gen[t]) c(
        sprintf("    double loc_gL%d[M_%d * M_%d];", t, t, t),
        sprintf("    for (int e = 0; e < M_%d * M_%d; ++e) loc_gL%d[e] = 0.0;", t, t, t)
      ) else if (re_corr[t]) sprintf("    double loc_gL%d = 0.0;", t),
      ""
    ))),
    if (has_hsgp) c(
      unlist(lapply(hsgp_subs, function(gs) c(
        sprintf("    double loc_gsd_gp_%d = 0.0;", gs$s),
        sprintf("    double loc_gls_gp_%d[%d];", gs$s, gs$Dls),
        sprintf("    for (int d = 0; d < GP_DLS_%d; ++d) loc_gls_gp_%d[d] = 0.0;", gs$s, gs$s)
      ))),
      if (isTRUE(ir$fp32_gemv)) c(
        "#ifdef __CUDACC__",
        "    __shared__ float s_deta_gp[512];",
        if (use_fp32_hsgp_pack) "    const float* gp_obs_col = reinterpret_cast<const float*>(data.obs_d);",
        if (use_fp32_hsgp_pack) "    const float* gp_obs_row = gp_obs_col + (size_t)data.N * (size_t)data.n_obs_d_cols;",
        "#else",
        "    float s_deta_gp[512];",
        "#endif"
      ) else c(
        "#ifdef __CUDACC__",
        "    __shared__ double s_deta_gp[512];",
        "#else",
        "    double s_deta_gp[512];",
        "#endif"
      ),
      "    for (int n0 = 0; n0 < data.N; n0 += 512) {",
      "      const int n_end = (n0 + 512 < data.N) ? (n0 + 512) : data.N;",
      "      const int n_len = n_end - n0;",
      "      const bool is_last_tile = (n_end >= data.N);",
      "      for (int n = n0 + tid; n < n_end; n += nthreads) {"
    ) else if (coop_sm_fast) c(
      "    for (int n0 = 0; n0 < data.N; n0 += 512) {",
      "      const int n_end = (n0 + 512 < data.N) ? (n0 + 512) : data.N;",
      "      const int n_len = n_end - n0;",
      "      const bool is_last_tile = (n_end >= data.N);",
      "      for (int n = n0 + tid; n < n_end; n += nthreads) {"
    ) else "    for (int n = tid; n < data.N; n += nthreads) {",
    "      double eta = x_int;",
    "      const double* xr = data.Xc_row + (size_t)n * KC;",
    if (isTRUE(ir$fp32_gemv))
      "      { float acc = 0.0f; for (int j = 0; j < KC; ++j) acc += (float)xr[j] * (float)x_b[j]; eta += (double)acc; }"
    else
      "      for (int j = 0; j < KC; ++j) eta += xr[j] * x_b[j];",
    if (has_off) "      eta += data.offsets[n];",
    if (coop_sm_fast) c(
      if (use_fp32_sm_pack) c(
        "#ifdef __CUDACC__",
        "      { float acc_sm = 0.0f;",
        "        const float* col_base = sm_obs_col + n;",
        "        #pragma unroll 4",
        sprintf("        for (int m = 0; m < %d; ++m) acc_sm = fmaf(col_base[(size_t)m * (size_t)data.N], s_sm_wf[m], acc_sm);", sm_m_tot),
        "        eta += (double)acc_sm; }",
        "#else",
        "      const double* sm_obs_r = data.obs_d + (size_t)n * data.n_obs_d_cols;",
        sprintf("      for (int m = 0; m < %d; ++m) eta += sm_obs_r[m] * s_sm_w[m];", sm_m_tot),
        "#endif"
      ) else c(
        "      const double* sm_obs_r = data.obs_d + (size_t)n * data.n_obs_d_cols;",
        sprintf("      for (int m = 0; m < %d; ++m) eta += sm_obs_r[m] * s_sm_w[m];", sm_m_tot)
      )
    ) else if (has_sm && pure_fe_sm_fast) c(
      if (use_fp32_sm_pack) c(
        "#ifdef __CUDACC__",
        "      { float acc_sm = 0.0f;",
        if (sm_Ks > 0L)
          "        for (int j = 0; j < SM_KS; ++j) acc_sm = fmaf(sm_obs_col[(size_t)(SM_XS_OFF + j) * (size_t)data.N + n], x_sm_bsf[j], acc_sm);",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("        for (int k = 0; k < KNOTS_SM_%d; ++k) acc_sm = fmaf(sm_obs_col[(size_t)(OBS_OFF_ZS_%d + k) * (size_t)data.N + n], wf_sm_%d[k], acc_sm);",
                  sb$b, sb$b, sb$b)
        )),
        "        eta += (double)acc_sm; }",
        "#else",
        "      const double* sm_obs_r = data.obs_d + (size_t)n * data.n_obs_d_cols;",
        if (sm_Ks > 0L)
          "      for (int j = 0; j < SM_KS; ++j) eta += sm_obs_r[SM_XS_OFF + j] * x_sm_bs[j];",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("      for (int k = 0; k < KNOTS_SM_%d; ++k) eta += sm_obs_r[OBS_OFF_ZS_%d + k] * w_sm_%d[k];",
                  sb$b, sb$b, sb$b)
        )),
        "#endif"
      ) else c(
        "      const double* sm_obs_r = data.obs_d + (size_t)n * data.n_obs_d_cols;",
        if (sm_Ks > 0L)
          "      for (int j = 0; j < SM_KS; ++j) eta += sm_obs_r[SM_XS_OFF + j] * x_sm_bs[j];",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("      for (int k = 0; k < KNOTS_SM_%d; ++k) eta += sm_obs_r[OBS_OFF_ZS_%d + k] * w_sm_%d[k];",
                  sb$b, sb$b, sb$b)
        ))
      )
    ) else if (has_sm) c(
      "      const double* sm_obs_r = data.obs_d + (size_t)n * data.n_obs_d_cols;",
      if (sm_Ks > 0L)
        "      for (int j = 0; j < SM_KS; ++j) eta += sm_obs_r[SM_XS_OFF + j] * x_sm_bs[j];",
      unlist(lapply(sm_blocks, function(sb) c(
        sprintf("      double sm_dot_%d = 0.0;", sb$b),
        if (isTRUE(ir$fp32_gemv))
          sprintf("      { float acc = 0.0f; for (int k = 0; k < KNOTS_SM_%d; ++k) acc = fmaf((float)sm_obs_r[OBS_OFF_ZS_%d + k], (float)x_zs_%d[k], acc); sm_dot_%d = (double)acc; }",
                  sb$b, sb$b, sb$b, sb$b)
        else
          sprintf("      for (int k = 0; k < KNOTS_SM_%d; ++k) sm_dot_%d += sm_obs_r[OBS_OFF_ZS_%d + k] * x_zs_%d[k];",
                  sb$b, sb$b, sb$b, sb$b),
        sprintf("      eta += x_sds_%d[%d] * sm_dot_%d;", sb$term_i, sb$basis_j - 1L, sb$b)
      )))
    ),
    if (has_gp) c(
      unlist(lapply(gp_subs, function(gs) {
        if (gs$is_hsgp) {
          if (use_fp32_hsgp_pack) {
            c(
              "#ifdef __CUDACC__",
              "      { float acc = 0.0f;",
              sprintf("        const float* col_base = gp_obs_col + (size_t)GP_OBS_D_%d * (size_t)data.N + n;", gs$s),
              "        #pragma unroll 4",
              sprintf("        for (int m = 0; m < GP_M_%d; ++m) acc = fmaf(col_base[(size_t)m * (size_t)data.N], s_gp_rgpf_%d[m], acc);", gs$s, gs$s),
              "        eta += (double)acc; }",
              "#else",
              sprintf("      { const double* gp_phi = data.obs_d + (size_t)n * data.n_obs_d_cols + GP_OBS_D_%d;", gs$s),
              sprintf("        float acc = 0.0f; for (int m = 0; m < GP_M_%d; ++m) acc += (float)gp_phi[m] * s_gp_rgpf_%d[m]; eta += (double)acc; }", gs$s, gs$s),
              "#endif"
            )
          } else if (isTRUE(ir$fp32_gemv)) {
            c(
              sprintf("      { const double* gp_phi = data.obs_d + (size_t)n * data.n_obs_d_cols + GP_OBS_D_%d;", gs$s),
              sprintf("        float acc = 0.0f; for (int m = 0; m < GP_M_%d; ++m) acc = fmaf((float)gp_phi[m], s_gp_rgpf_%d[m], acc); eta += (double)acc; }", gs$s, gs$s)
            )
          } else {
            c(
              sprintf("      { const double* gp_phi = data.obs_d + (size_t)n * data.n_obs_d_cols + GP_OBS_D_%d;", gs$s),
              sprintf("        for (int m = 0; m < GP_M_%d; ++m) eta += gp_phi[m] * s_gp_rgp_%d[m]; }", gs$s, gs$s)
            )
          }
        } else {
          c(
            sprintf("      int gp_j_%d = data.obs_i[(size_t)n * data.n_obs_i_cols + GP_OBS_I_%d];", gs$s, gs$s),
            if (gs$has_cgp)
              sprintf("      double gp_c_%d = (gp_j_%d > 0) ? data.obs_d[(size_t)n * data.n_obs_d_cols + GP_OBS_D_%d] : 0.0;",
                      gs$s, gs$s, gs$s),
            if (gs$has_cgp)
              sprintf("      if (gp_j_%d > 0) eta += gp_c_%d * s_gp_f_%d[gp_j_%d - 1];",
                      gs$s, gs$s, gs$s, gs$s)
            else
              sprintf("      if (gp_j_%d > 0) eta += s_gp_f_%d[gp_j_%d - 1];",
                      gs$s, gs$s, gs$s)
          )
        }
      }))
    ),
    if (has_mo) c(
      unlist(lapply(mo_simos, function(ms)
        sprintf("      int xmo_%d = data.obs_i[(size_t)n * data.n_obs_i_cols + MO_OI_%d];",
                ms$m, ms$m)
      )),
      if (mo$n_csp > 0L) unlist(lapply(seq_len(mo$n_csp), function(c_i)
        sprintf("      double csp_%d = data.obs_d[(size_t)n * data.n_obs_d_cols + MO_CSP_OD_%d];",
                c_i, c_i)
      )),
      unlist(lapply(seq_len(mo$Ksp), function(k) {
        tm <- mo$terms[[k]]
        facs <- c(if (tm$ic > 0L) sprintf("csp_%d", tm$ic),
                  vapply(tm$imo, function(m) sprintf("mo_cum_%d[xmo_%d]", m, m), character(1)))
        c(
          sprintf("      double mo_val_%d = %s;", k, paste(facs, collapse = " * ")),
          sprintf("      eta += x_bsp[%d] * mo_val_%d;", k - 1L, k)
        )
      }))
    ),
    if (has_me) c(
      sprintf("      double me_z[%d], me_x[%d];", me_ir$Mme, me_ir$Mme),
      "      for (int m = 0; m < ME_M; ++m) {",
      "        me_z[m] = q[OFF_ZME[m] + n];",
      "        me_x[m] = x_meanme[m] + x_sdme[m] * me_z[m];",
      "      }",
      if (me_ir$n_csp > 0L) unlist(lapply(seq_len(me_ir$n_csp), function(c_i)
        sprintf("      double me_csp_%d = data.obs_d[(size_t)n * data.n_obs_d_cols + ME_CSP_OD_%d];",
                c_i, c_i)
      )),
      unlist(lapply(seq_len(me_ir$Ksp), function(k) {
        tm <- me_ir$terms[[k]]
        v_expr <- if (tm$ic > 0L) sprintf("me_x[%d] * me_csp_%d", tm$me_idx - 1L, tm$ic)
                  else sprintf("me_x[%d]", tm$me_idx - 1L)
        c(
          sprintf("      double me_val_%d = %s;", k, v_expr),
          sprintf("      eta += x_me_bsp[%d] * me_val_%d;", k - 1L, k)
        )
      }))
    ),
    if (has_dpar_re) sprintf("      double re_dpar_add[%d] = { 0.0 };", if (has_cat) length(cat_list) + 1L else 4L),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) {
      if (re_gen[t] && re_corr[t]) {
        c(
          sprintf("      int re_j%d = data.J_%d[n] - 1;", t, t),
          sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
          "        double s_m = 0.0;",
          sprintf("        for (int l = 0; l <= m; ++l) s_m += L_%d[m * M_%d + l] * x_z%d[re_j%d * M_%d + l];", t, t, t, t, t),
          sprintf("        double eff = x_sd%d[m] * s_m * data.Z_%d[(size_t)m * data.N + n];", t, t),
          if (has_dpar_re) sprintf("        re_dpar_add[TARGET_DPAR_RE%d[m]] += eff;", t)
          else "        eta += eff;",
          "      }"
        )
      } else if (re_gen[t]) {
        c(
          sprintf("      int re_j%d = data.J_%d[n] - 1;", t, t),
          sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
          sprintf("        double eff = x_sd%d[m] * x_z%d[m * N_%d + re_j%d] * data.Z_%d[(size_t)m * data.N + n];", t, t, t, t, t),
          sprintf("        re_dpar_add[TARGET_DPAR_RE%d[m]] += eff;", t),
          "      }"
        )
      } else if (re_mm_K[t] > 0L && re_corr[t]) {
        c(
          sprintf("      for (int mmk = 0; mmk < MM_K_%d; ++mmk) {", t),
          sprintf("        int re_j%d = data.obs_i[(size_t)n * data.n_obs_i_cols + MM_OI_%d + mmk] - 1;", t, t),
          sprintf("        double wz1 = data.obs_d[(size_t)n * data.n_obs_d_cols + MM_OD_%d + mmk];", t),
          sprintf("        double wz2 = data.obs_d[(size_t)n * data.n_obs_d_cols + MM_OD_%d + MM_K_%d + mmk];", t, t),
          "        eta += brmscuda::re::scale_r_cor_effect_K2(",
          sprintf("            x_sd%d[0], x_sd%d[1],", t, t),
          sprintf("            x_z%d[re_j%d * M_%d], x_z%d[re_j%d * M_%d + 1],", t, t, t, t, t, t),
          sprintf("            t_L%d, s_L%d, wz1, wz2);", t, t),
          "      }"
        )
      } else if (re_mm_K[t] > 0L) {
        c(
          sprintf("      for (int mmk = 0; mmk < MM_K_%d; ++mmk) {", t),
          sprintf("        int re_j%d = data.obs_i[(size_t)n * data.n_obs_i_cols + MM_OI_%d + mmk] - 1;", t, t),
          sprintf("        for (int m = 0; m < M_%d; ++m) {", t),
          sprintf("          double wz = data.obs_d[(size_t)n * data.n_obs_d_cols + MM_OD_%d + m * MM_K_%d + mmk];", t, t),
          sprintf("          eta += brmscuda::re::re_effect(x_sd%d[m], x_z%d[m * N_%d + re_j%d], wz);", t, t, t, t),
          "        }",
          "      }"
        )
      } else if (re_by[t]) {
        c(
          sprintf("// item 6 BY RE term %d: mu[n] += sum_m sd_%d[m, Jby_%d[group]]", t, t, t),
          sprintf("//   * z_%d[m, group] * Z_%d_m[n] -- diagonal gather with the sd", t, t),
          sprintf("//   column picked by the group's by level. sd_%d is COLUMN-major:", t),
          sprintf("//   sd_%d[m, b] at OFF_SD%d + b*M_%d + m; Jby_%d is 1-based.",
                  t, t, t, t),
          sprintf("      int re_j%d = data.J_%d[n] - 1;", t, t),
          sprintf("      int re_b%d = data.Jby_%d[re_j%d] - 1;", t, t, t),
          sprintf("      for (int m = 0; m < M_%d; ++m)", t),
          sprintf("        eta += brmscuda::re::re_effect(x_sd%d[re_b%d * M_%d + m],", t, t, t),
          sprintf("                                       x_z%d[m * N_%d + re_j%d],", t, t, t),
          sprintf("                                       data.Z_%d[(size_t)m * data.N + n]);", t),
          ""
        )
      } else if (re_corr[t]) {
        c(
          sprintf("// item 5 CORRELATED RE term %d: mu[n] += r_%d[group, :] . Z-row", t, t),
          "//   -- scale_r_cor (brmscuda_re.cuh): re = sd0*z0*Z1 +",
          sprintf("//   sd1*(t*z0 + s*z1)*Z2, z0/z1 the K = M_%d z_%d entries for this", t, t),
          sprintf("//   group (z_%d COLUMN-major: coeff i of group j at OFF_Z%d + j*M_%d + i,", t, t, t),
          sprintf("//   so group re_j's pair is adjacent at re_j*M_%d) and Z1/Z2 the", t),
          sprintf("//   intercept/slope design columns of Z_%d.", t),
          sprintf("      int re_j%d = data.J_%d[n] - 1;", t, t),
          "      eta += brmscuda::re::scale_r_cor_effect_K2(",
          sprintf("          x_sd%d[0], x_sd%d[1],", t, t),
          sprintf("          x_z%d[re_j%d * M_%d], x_z%d[re_j%d * M_%d + 1],", t, t, t, t, t, t),
          sprintf("          t_L%d, s_L%d,", t, t),
          sprintf("          data.Z_%d[n], data.Z_%d[(size_t)data.N + n]);", t, t),
          ""
        )
      } else {
        c(
          sprintf("// P3.7 RE term %d: mu[n] += sum_m sd_%d[m] * z_%d[m, J_%d[n]] * Z_%d_m[n]", t, t, t, t, t),
          sprintf("//   -- INDEX GATHER over the M_%d DIAGONAL coefficients (Stan's", t),
          sprintf("//   dense-indicator form is algebraically identical; no N x N_%d", t),
          sprintf("//   indicator matrix is formed). J_%d is 1-based; Z_%d is the flat", t, t),
          sprintf("//   design array (column m at offset m*N); z_%d flat row-major (m, level).", t),
          sprintf("      int re_j%d = data.J_%d[n] - 1;", t, t),
          sprintf("      for (int m = 0; m < M_%d; ++m)", t),
          sprintf("        eta += brmscuda::re::re_effect(x_sd%d[m], x_z%d[m * N_%d + re_j%d],", t, t, t, t),
          sprintf("                                       data.Z_%d[(size_t)m * data.N + n]);", t),
          ""
        )
      }
    })),
    if (has_dpar_re) "      eta += re_dpar_add[0];",
    "      double deta = 0.0;",
    if (has_s) "      double dg = 0.0;",
    if (has_s2) "      double dg2 = 0.0;",
    if (has_s3) "      double dg3 = 0.0;",
    if (has_dpar1) c(
      "      double dxg_deta1 = 0.0;",
      "      const double* xd1r = (KC_D1 > 0) ? (data.obs_d + (size_t)n * data.n_obs_d_cols + DPAR1_OBS_OFF) : nullptr;",
      "      {",
      "        double eta_d1 = x_int_d1;",
      "        for (int j = 0; j < KC_D1; ++j) eta_d1 += xd1r[j] * x_b_d1[j];",
      if (has_dpar_re) "        eta_d1 += re_dpar_add[1];",
      if (dpar1_raw_logit) "        x_g = eta_d1; dxg_deta1 = 1.0;"
      else "        x_g = brmscuda::dpar::dpar_inv_link(DPAR1_LINK, eta_d1, &dxg_deta1);",
      "      }"
    ),
    if (has_dpar2) c(
      "      double dxg_deta2 = 0.0;",
      "      const double* xd2r = (KC_D2 > 0) ? (data.obs_d + (size_t)n * data.n_obs_d_cols + DPAR2_OBS_OFF) : nullptr;",
      "      {",
      "        double eta_d2 = x_int_d2;",
      "        for (int j = 0; j < KC_D2; ++j) eta_d2 += xd2r[j] * x_b_d2[j];",
      if (has_dpar_re) "        eta_d2 += re_dpar_add[2];",
      if (dpar2_raw_logit) "        x_g2 = eta_d2; dxg_deta2 = 1.0;"
      else "        x_g2 = brmscuda::dpar::dpar_inv_link(DPAR2_LINK, eta_d2, &dxg_deta2);",
      "      }"
    ),
    if (has_dpar3) c(
      "      double dxg_deta3 = 0.0;",
      "      const double* xd3r = (KC_D3 > 0) ? (data.obs_d + (size_t)n * data.n_obs_d_cols + DPAR3_OBS_OFF) : nullptr;",
      "      {",
      "        double eta_d3 = x_int_d3;",
      "        for (int j = 0; j < KC_D3; ++j) eta_d3 += xd3r[j] * x_b_d3[j];",
      if (has_dpar_re) "        eta_d3 += re_dpar_add[3];",
      "        x_g3 = brmscuda::dpar::dpar_inv_link(DPAR3_LINK, eta_d3, &dxg_deta3);",
      "      }"
    ),
    "      double ll = 0.0;",
    if (has_mi) c(
      "      const int mi_idx = data.obs_i[(size_t)n * data.n_obs_i_cols + MI_OBS_I];",
      "      double y_n_mi = data.Y[n];",
      "      double dy_mi = 0.0;",
      "      double mi_logj = 0.0;",
      "      if (mi_idx >= 0) {",
      "        const double q_mi = q[OFF_YMI + mi_idx];",
      "        if (MI_LOWER0) { y_n_mi = exp(q_mi); mi_logj = q_mi; }",
      "        else { y_n_mi = q_mi; }",
      "      }"
    ),
    if (has_rate) "      const double rate_denom = data.obs_d[(size_t)n * data.n_obs_d_cols + RATE_OBS_D];",
    if (has_ord) c(
      sprintf("      double thres_n[%d], dthres_n[%d];", ord$nthres, ord$nthres),
      "      for (int k = 0; k < ORD_NTHRES; ++k) thres_n[k] = x_ord_int[k];",
      if (ord$Kcs > 0L) c(
        "      const double* xcs_r = data.obs_d + (size_t)n * data.n_obs_d_cols + ORD_XCS_OD;",
        "      for (int k = 0; k < ORD_NTHRES; ++k) {",
        "        for (int j = 0; j < ORD_KCS; ++j) thres_n[k] -= xcs_r[j] * x_bcs[k * ORD_KCS + j];",
        "      }"
      )
    ),
    if (has_cat) c(
      sprintf("      double eta_cat[%d], deta_cat[%d];", as.integer(cat_ir$ncat), as.integer(cat_ir$ncat)),
      "      for (int c = 0; c < CAT_NCAT; ++c) eta_cat[c] = 0.0;",
      unlist(lapply(cat_list, function(cm) c(
        sprintf("      const double* xcr_%d = (CAT_KC_%d > 0) ? (data.obs_d + (size_t)n * data.n_obs_d_cols + CAT_OBS_OFF_%d) : nullptr;",
                cm$idx, cm$idx, cm$idx),
        "      {",
        sprintf("        double ec = x_cat_i_%d;", cm$idx),
        sprintf("        for (int j = 0; j < CAT_KC_%d; ++j) ec += xcr_%d[j] * x_cat_b_%d[j];",
                cm$idx, cm$idx, cm$idx),
        if (cm$dp$offset_col >= 0L) sprintf("        ec += data.obs_d[(size_t)n * data.n_obs_d_cols + %d];", cm$dp$offset_col),
        if (has_dpar_re) sprintf("        ec += re_dpar_add[%d];", cm$idx),
        sprintf("        eta_cat[%d] = ec;", cm$cat_slot),
        "      }"
      )))
    ),
    # Specialized to the model's (family, link) -- both constexpr, so one path.
    .brmscuda_lik_lines(ir, fast_gauss = fast_gauss_lik),
    if (has_wt) c(
      "      {",
      "        const double w_n = data.weights[n];",
      "        ll *= w_n;",
      "        deta *= w_n;",
      if (has_s) "        dg *= w_n;",
      if (has_s2) "        dg2 *= w_n;",
      if (has_s3) "        dg3 *= w_n;",
      if (has_ord) "        for (int k = 0; k < ORD_NTHRES; ++k) dthres_n[k] *= w_n;",
      if (has_cat) "        for (int c = 0; c < CAT_NCAT; ++c) deta_cat[c] *= w_n;",
      if (has_mi) "        dy_mi *= w_n;",
      "      }"
    ),
    if (has_mi) c(
      "      if (mi_idx >= 0) {",
      "        loc_lp += mi_logj;",
      "        grad[OFF_YMI + mi_idx] = MI_LOWER0 ? (y_n_mi * dy_mi + 1.0) : dy_mi;",
      "      }"
    ),
    "      loc_lp += ll;",
    if (has_cat) unlist(lapply(cat_list, function(cm) c(
      sprintf("      for (int j = 0; j < CAT_KC_%d; ++j) loc_gcat_b_%d[j] += xcr_%d[j] * deta_cat[%d] * dx_cat_b_%d[j];",
              cm$idx, cm$idx, cm$idx, cm$cat_slot, cm$idx),
      sprintf("      loc_gcat_i_%d += deta_cat[%d] * dx_cat_i_%d;", cm$idx, cm$cat_slot, cm$idx)
    ))),
    if (has_ord) c(
      "      for (int k = 0; k < ORD_NTHRES; ++k) loc_gord_int[k] += dthres_n[k];",
      if (ord$Kcs > 0L) c(
        "      for (int k = 0; k < ORD_NTHRES; ++k) {",
        "        for (int j = 0; j < ORD_KCS; ++j) {",
        "          const int e = k * ORD_KCS + j;",
        "          loc_gbcs[e] -= xcs_r[j] * dthres_n[k] * dx_bcs[e];",
        "        }",
        "      }"
      )
    ),
    "      // chain rule through the constraint transforms (dx/dq)",
    if (isTRUE(ir$fp32_gemv))
      "      for (int j = 0; j < KC; ++j) loc_gb[j] += (double)((float)xr[j] * (float)deta) * dx_b[j];"
    else
      "      for (int j = 0; j < KC; ++j) loc_gb[j] += xr[j] * deta * dx_b[j];",
    "      loc_gi += deta * dx_int;",
    if (has_s && !has_dpar1) "      loc_gs += dg * dx_g;",
    if (has_dpar1) c(
      "      {",
      "        const double deta_d1 = (dg == 0.0) ? 0.0 : (dg * dxg_deta1);",
      "        for (int j = 0; j < KC_D1; ++j) loc_gb_d1[j] += xd1r[j] * deta_d1 * dx_b_d1[j];",
      "        loc_gi_d1 += deta_d1 * dx_int_d1;",
      "      }"
    ),
    if (has_s2_free) "      loc_gs2 += dg2 * dx_g2;",
    if (has_dpar2) c(
      "      {",
      "        const double deta_d2 = (dg2 == 0.0) ? 0.0 : (dg2 * dxg_deta2);",
      "        for (int j = 0; j < KC_D2; ++j) loc_gb_d2[j] += xd2r[j] * deta_d2 * dx_b_d2[j];",
      "        loc_gi_d2 += deta_d2 * dx_int_d2;",
      "      }"
    ),
    if (has_s3_free) "      loc_gs3 += dg3 * dx_g3;",
    if (has_dpar3) c(
      "      {",
      "        const double deta_d3 = (dg3 == 0.0) ? 0.0 : (dg3 * dxg_deta3);",
      "        for (int j = 0; j < KC_D3; ++j) loc_gb_d3[j] += xd3r[j] * deta_d3 * dx_b_d3[j];",
      "        loc_gi_d3 += deta_d3 * dx_int_d3;",
      "      }"
    ),
    if (coop_sm_fast) (
      if (use_fp32_sm_pack) c(
        "#ifdef __CUDACC__",
        "      s_deta_sm[n - n0] = (float)deta;",
        "#else",
        "      s_deta_sm[n - n0] = deta;",
        "#endif"
      ) else if (isTRUE(ir$fp32_gemv)) "      s_deta_sm[n - n0] = (float)deta;"
      else "      s_deta_sm[n - n0] = deta;"
    ) else if (has_sm && pure_fe_sm_fast) c(
      if (use_fp32_sm_pack) c(
        "#ifdef __CUDACC__",
        "      { const float detaf = (float)deta;",
        if (sm_Ks > 0L)
          "        for (int j = 0; j < SM_KS; ++j) loc_gbs_sm[j] = fmaf(sm_obs_col[(size_t)(SM_XS_OFF + j) * (size_t)data.N + n], detaf, loc_gbs_sm[j]);",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("        for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] = fmaf(sm_obs_col[(size_t)(OBS_OFF_ZS_%d + k) * (size_t)data.N + n], detaf, loc_gzs_%d[k]);",
                  sb$b, sb$b, sb$b, sb$b)
        )),
        "      }",
        "#else",
        if (sm_Ks > 0L)
          "      for (int j = 0; j < SM_KS; ++j) loc_gbs_sm[j] += sm_obs_r[SM_XS_OFF + j] * deta;",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("      for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] += deta * sm_obs_r[OBS_OFF_ZS_%d + k];",
                  sb$b, sb$b, sb$b)
        )),
        "#endif"
      ) else c(
        if (sm_Ks > 0L)
          "      for (int j = 0; j < SM_KS; ++j) loc_gbs_sm[j] += sm_obs_r[SM_XS_OFF + j] * deta;",
        unlist(lapply(sm_blocks, function(sb)
          sprintf("      for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] += deta * sm_obs_r[OBS_OFF_ZS_%d + k];",
                  sb$b, sb$b, sb$b)
        ))
      )
    ) else if (has_sm) c(
      if (sm_Ks > 0L)
        "      for (int j = 0; j < SM_KS; ++j) loc_gbs_sm[j] += sm_obs_r[SM_XS_OFF + j] * deta * dx_sm_bs[j];",
      unlist(lapply(sm_blocks, function(sb) c(
        sprintf("      loc_gsds_%d[%d] += deta * sm_dot_%d * dx_sds_%d[%d];",
                sb$term_i, sb$basis_j - 1L, sb$b, sb$term_i, sb$basis_j - 1L),
        sprintf("      { const double sc_sm = deta * x_sds_%d[%d];", sb$term_i, sb$basis_j - 1L),
        if (isTRUE(ir$fp32_gemv))
          sprintf("        const float sc_smf = (float)sc_sm; for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] += (double)(sc_smf * (float)sm_obs_r[OBS_OFF_ZS_%d + k]); }",
                  sb$b, sb$b, sb$b)
        else
          sprintf("        for (int k = 0; k < KNOTS_SM_%d; ++k) loc_gzs_%d[k] += sc_sm * sm_obs_r[OBS_OFF_ZS_%d + k]; }",
                  sb$b, sb$b, sb$b)
      )))
    ),
    if (has_hsgp) (
      if (isTRUE(ir$fp32_gemv)) "      s_deta_gp[n - n0] = (float)deta;"
      else                      "      s_deta_gp[n - n0] = deta;"
    ),
    if (has_exact_gp) unlist(lapply(exact_subs, function(gs) {
      if (gs$has_cgp) {
        sprintf("      if (gp_j_%d > 0) loc_ggp_%d[gp_j_%d - 1] += deta * gp_c_%d;",
                gs$s, gs$s, gs$s, gs$s)
      } else {
        sprintf("      if (gp_j_%d > 0) loc_ggp_%d[gp_j_%d - 1] += deta;",
                gs$s, gs$s, gs$s)
      }
    })),
    if (has_mo) unlist(lapply(seq_len(mo$Ksp), function(k) {
      tm <- mo$terms[[k]]
      out_k <- sprintf("      loc_gbsp[%d] += deta * mo_val_%d * dx_bsp[%d];",
                       k - 1L, k, k - 1L)
      for (r in seq_along(tm$imo)) {
        mr <- tm$imo[r]
        others <- c(sprintf("deta * x_bsp[%d]", k - 1L),
                    if (tm$ic > 0L) sprintf("csp_%d", tm$ic),
                    vapply(tm$imo[-r], function(m) sprintf("mo_cum_%d[xmo_%d]", m, m), character(1)))
        out_k <- c(out_k, sprintf("      if (xmo_%d > 0) loc_gmo_%d[xmo_%d - 1] += %s;",
                                  mr, mr, mr, paste(others, collapse = " * ")))
      }
      out_k
    })),
    if (has_me) c(
      sprintf("      double me_dx[%d];", me_ir$Mme),
      "      for (int m = 0; m < ME_M; ++m) me_dx[m] = 0.0;",
      unlist(lapply(seq_len(me_ir$Ksp), function(k) {
        tm <- me_ir$terms[[k]]
        dx_expr <- if (tm$ic > 0L) sprintf("deta * x_me_bsp[%d] * me_csp_%d", k - 1L, tm$ic)
                   else sprintf("deta * x_me_bsp[%d]", k - 1L)
        c(
          sprintf("      loc_gme_bsp[%d] += deta * me_val_%d * dx_me_bsp[%d];", k - 1L, k, k - 1L),
          sprintf("      me_dx[%d] += %s;", tm$me_idx - 1L, dx_expr)
        )
      })),
      "      for (int m = 0; m < ME_M; ++m) {",
      "        const double xn_m = data.obs_d[(size_t)n * data.n_obs_d_cols + ME_XN_OD[m]];",
      "        const double ns_m = data.obs_d[(size_t)n * data.n_obs_d_cols + ME_NOISE_OD[m]];",
      "        double dx_obs = 0.0;",
      "        loc_lp += brmscuda::measerr::me_obs_lpdf(xn_m, me_x[m], ns_m, me_z[m], &dx_obs);",
      "        const double dx_tot = me_dx[m] + dx_obs;",
      "        loc_gmeanme[m] += dx_tot * dx_meanme[m];",
      "        loc_gsdme[m] += dx_tot * me_z[m] * dx_sdme[m];",
      "        grad[OFF_ZME[m] + n] = dx_tot * x_sdme[m] - me_z[m];",
      "      }"
    ),
    if (has_dpar_re) c(
      if (has_cat) sprintf("      double deta_re[%d] = { 0.0, %s };", length(cat_list) + 1L,
                           paste(sprintf("deta_cat[%d]", vapply(cat_list, `[[`, 1L, "cat_slot")), collapse = ", "))
      else "      double deta_re[4] = { deta, 0.0, 0.0, 0.0 };",
      if (has_dpar1) "      deta_re[1] = (dg == 0.0) ? 0.0 : (dg * dxg_deta1);",
      if (has_dpar2) "      deta_re[2] = (dg2 == 0.0) ? 0.0 : (dg2 * dxg_deta2);",
      if (has_dpar3) "      deta_re[3] = (dg3 == 0.0) ? 0.0 : (dg3 * dxg_deta3);"
    ),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) {
      if (re_gen[t] && re_corr[t]) {
        c(
          sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
          "        double s_m = 0.0;",
          sprintf("        for (int l = 0; l <= m; ++l) s_m += L_%d[m * M_%d + l] * x_z%d[re_j%d * M_%d + l];", t, t, t, t, t),
          if (has_dpar_re) sprintf("        double gr = deta_re[TARGET_DPAR_RE%d[m]] * data.Z_%d[(size_t)m * data.N + n];", t, t)
          else sprintf("        double gr = deta * data.Z_%d[(size_t)m * data.N + n];", t),
          sprintf("        loc_gsd%d[m] += gr * s_m * dx_sd%d[m];", t, t),
          sprintf("        double gs = gr * x_sd%d[m];", t),
          "        for (int l = 0; l <= m; ++l) {",
          sprintf("          loc_gL%d[m * M_%d + l] += gs * x_z%d[re_j%d * M_%d + l];", t, t, t, t, t),
          sprintf("          loc_gz%d[re_j%d * M_%d + l] += gs * L_%d[m * M_%d + l];", t, t, t, t, t),
          "        }",
          "      }"
        )
      } else if (re_gen[t]) {
        c(
          sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
          sprintf("        double gr = deta_re[TARGET_DPAR_RE%d[m]] * data.Z_%d[(size_t)m * data.N + n];", t, t),
          sprintf("        loc_gsd%d[m] += gr * x_z%d[m * N_%d + re_j%d] * dx_sd%d[m];", t, t, t, t, t),
          sprintf("        loc_gz%d[m * N_%d + re_j%d] += gr * x_sd%d[m];", t, t, t, t),
          "      }"
        )
      } else if (re_mm_K[t] > 0L && re_corr[t]) {
        c(
          sprintf("      for (int mmk = 0; mmk < MM_K_%d; ++mmk) {", t),
          sprintf("        int re_j%d = data.obs_i[(size_t)n * data.n_obs_i_cols + MM_OI_%d + mmk] - 1;", t, t),
          sprintf("        double re_z0 = x_z%d[re_j%d * M_%d];", t, t, t),
          sprintf("        double re_z1 = x_z%d[re_j%d * M_%d + 1];", t, t, t),
          sprintf("        double re_Z1 = data.obs_d[(size_t)n * data.n_obs_d_cols + MM_OD_%d + mmk];", t),
          sprintf("        double re_Z2 = data.obs_d[(size_t)n * data.n_obs_d_cols + MM_OD_%d + MM_K_%d + mmk];", t, t),
          sprintf("        loc_gsd%d[0] += deta * re_z0 * re_Z1 * dx_sd%d[0];", t, t),
          sprintf("        loc_gsd%d[1] += deta * (t_L%d * re_z0 + s_L%d * re_z1) * re_Z2 * dx_sd%d[1];", t, t, t, t),
          sprintf("        loc_gz%d[re_j%d * M_%d] += deta * (x_sd%d[0] * re_Z1 + x_sd%d[1] * t_L%d * re_Z2);", t, t, t, t, t, t),
          sprintf("        loc_gz%d[re_j%d * M_%d + 1] += deta * x_sd%d[1] * s_L%d * re_Z2;", t, t, t, t, t),
          sprintf("        loc_gL%d += deta * x_sd%d[1] * re_Z2 * (s_L%d * (s_L%d * re_z0 - t_L%d * re_z1));", t, t, t, t, t),
          "      }"
        )
      } else if (re_mm_K[t] > 0L) {
        c(
          sprintf("      for (int mmk = 0; mmk < MM_K_%d; ++mmk) {", t),
          sprintf("        int re_j%d = data.obs_i[(size_t)n * data.n_obs_i_cols + MM_OI_%d + mmk] - 1;", t, t),
          sprintf("        for (int m = 0; m < M_%d; ++m) {", t),
          sprintf("          double re_z = x_z%d[m * N_%d + re_j%d];", t, t, t),
          sprintf("          double re_Z = data.obs_d[(size_t)n * data.n_obs_d_cols + MM_OD_%d + m * MM_K_%d + mmk];", t, t),
          sprintf("          loc_gsd%d[m] += deta * re_z * re_Z * dx_sd%d[m];", t, t),
          sprintf("          loc_gz%d[m * N_%d + re_j%d] += deta * x_sd%d[m] * re_Z;", t, t, t, t),
          "        }",
          "      }"
        )
      } else if (re_by[t]) {
        c(
          "// chain rule through the BY RE gather, per diagonal coefficient m:",
          sprintf("//   the sd entry is sd_%d[m, by level re_b_%d] at re_b*M_%d + m.", t, t, t),
          sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
          sprintf("        double re_z = x_z%d[m * N_%d + re_j%d];", t, t, t),
          sprintf("        double re_Z = data.Z_%d[(size_t)m * data.N + n];", t),
          sprintf("        int re_si%d = re_b%d * M_%d + m;", t, t, t),
          sprintf("        loc_gsd%d[re_si%d] += deta * re_z * re_Z * dx_sd%d[re_si%d];", t, t, t, t),
          sprintf("        loc_gz%d[m * N_%d + re_j%d] += deta * x_sd%d[re_si%d] * re_Z;", t, t, t, t, t),
          "      }",
          ""
        )
      } else if (re_corr[t]) {
        c(
          "// chain rule through the scale_r_cor gather (K = 2), with",
          "//   re = sd0*z0*Z1 + sd1*(t*z0 + s*z1)*Z2,  t = tanh(qL),",
          "//   s = sqrt(1 - t^2),  dt/dqL = s^2,  ds/dqL = -t*s:",
          sprintf("      double re_z0 = x_z%d[re_j%d * M_%d];", t, t, t),
          sprintf("      double re_z1 = x_z%d[re_j%d * M_%d + 1];", t, t, t),
          sprintf("      double re_Z1 = data.Z_%d[n];", t),
          sprintf("      double re_Z2 = data.Z_%d[(size_t)data.N + n];", t),
          sprintf("      loc_gsd%d[0] += deta * re_z0 * re_Z1 * dx_sd%d[0];", t, t),
          sprintf("      loc_gsd%d[1] += deta * (t_L%d * re_z0 + s_L%d * re_z1)", t, t, t),
          sprintf("                       * re_Z2 * dx_sd%d[1];", t),
          sprintf("      loc_gz%d[re_j%d * M_%d] += deta * (x_sd%d[0] * re_Z1", t, t, t, t),
          sprintf("                             + x_sd%d[1] * t_L%d * re_Z2);", t, t),
          sprintf("      loc_gz%d[re_j%d * M_%d + 1] += deta * x_sd%d[1] * s_L%d * re_Z2;", t, t, t, t, t),
          sprintf("      loc_gL%d += deta * x_sd%d[1] * re_Z2", t, t),
          sprintf("               * (s_L%d * (s_L%d * re_z0 - t_L%d * re_z1));", t, t, t),
          ""
        )
      } else {
        c(
          "// chain rule through the RE gather (brmscuda_re.cuh), per diagonal",
          "// coefficient m (re_z/re_Z recomputed -- cheap, avoids storage):",
          sprintf("//   d(re)/dq_sd%d[m]      = re_z * re_Z * dx_sd%d[m]  (sd via its transform)", t, t),
          sprintf("//   d(re)/dq_z%d[m,level] = x_sd%d[m] * re_Z          (z is identity)", t, t),
          sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
          sprintf("        double re_z = x_z%d[m * N_%d + re_j%d];", t, t, t),
          sprintf("        double re_Z = data.Z_%d[(size_t)m * data.N + n];", t),
          sprintf("        loc_gsd%d[m] += deta * re_z * re_Z * dx_sd%d[m];", t, t),
          sprintf("        loc_gz%d[m * N_%d + re_j%d] += deta * x_sd%d[m] * re_Z;", t, t, t, t),
          "      }",
          ""
        )
      }
    })),
    "    }",
    if (has_hsgp) c(
      "#ifdef __CUDACC__",
      "      __syncthreads();",
      "#endif",
      unlist(lapply(hsgp_subs, function(gs) c(
        "      {",
        sprintf("        const double h_cm = (GP_COV_%d == 1) ? 3.0 : (GP_COV_%d == 2) ? 5.0 : 1.0;", gs$s, gs$s),
        sprintf("        const double h_ex = (GP_COV_%d == 1) ? -0.5 * (GP_DGP_%d + 3.0) : (GP_COV_%d == 2) ? -0.5 * (GP_DGP_%d + 5.0) : -0.5 * (GP_DGP_%d + 1.0);", gs$s, gs$s, gs$s, gs$s, gs$s),
        sprintf("        const double h_inv_sd = 1.0 / x_sdgp_%d[%d];", gs$term_i, gs$k - 1L),
        sprintf("        const double h_inv_ls0 = 1.0 / x_ls_%d[%d];", gs$term_i, (gs$k - 1L) * gs$Dls),
        sprintf("        for (int m = tid; m < GP_M_%d; m += nthreads) {", gs$s),
        if (use_fp32_hsgp_pack) c(
          "#ifdef __CUDACC__",
          sprintf("          const float* row_base = gp_obs_row + (size_t)n0 * (size_t)data.n_obs_d_cols + GP_OBS_D_%d + m;", gs$s),
          "          const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "          float gwf = 0.0f;",
          "          #pragma unroll 4",
          "          for (int i = 0; i < n_len; ++i) gwf = fmaf(row_base[(size_t)i * stride_d], s_deta_gp[i], gwf);",
          "          double g_rgp_m = (double)gwf;",
          "#else",
          sprintf("          const double* col_base = data.obs_d + (size_t)n0 * (size_t)data.n_obs_d_cols + GP_OBS_D_%d + m;", gs$s),
          "          const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "          float gwf = 0.0f;",
          "          for (int i = 0; i < n_len; ++i) gwf += (float)col_base[(size_t)i * stride_d] * s_deta_gp[i];",
          "          double g_rgp_m = (double)gwf;",
          "#endif"
        ) else if (isTRUE(ir$fp32_gemv)) c(
          sprintf("          const double* col_base = data.obs_d + (size_t)n0 * (size_t)data.n_obs_d_cols + GP_OBS_D_%d + m;", gs$s),
          "          const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "          float gwf = 0.0f;",
          "          #pragma unroll 4",
          "          for (int i = 0; i < n_len; ++i) gwf = fmaf((float)col_base[(size_t)i * stride_d], s_deta_gp[i], gwf);",
          "          double g_rgp_m = (double)gwf;"
        ) else c(
          sprintf("          const double* col_base = data.obs_d + (size_t)n0 * (size_t)data.n_obs_d_cols + GP_OBS_D_%d + m;", gs$s),
          "          const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "          double gwd = 0.0;",
          "          #pragma unroll 4",
          "          for (int i = 0; i < n_len; ++i) gwd += col_base[(size_t)i * stride_d] * s_deta_gp[i];",
          "          double g_rgp_m = gwd;"
        ),
        sprintf("          if (n0 > 0) g_rgp_m += grad[OFF_ZGP_%d + m];", gs$s),
        "          if (!is_last_tile) {",
        sprintf("            grad[OFF_ZGP_%d + m] = g_rgp_m;", gs$s),
        "          } else {",
        sprintf("            const double zm = q[OFF_ZGP_%d + m];", gs$s),
        "            double dz_pr = 0.0;",
        "            loc_lp += brmscuda::gp::std_normal_lpdf1(zm, &dz_pr);",
        sprintf("            grad[OFF_ZGP_%d + m] = g_rgp_m * s_gp_ss_%d[m] + dz_pr;", gs$s, gs$s),
        sprintf("            brmscuda::gp::hsgp_backward_elem_fast(GP_COV_%d, GP_DGP_%d, GP_DLS_%d, h_cm, h_ex, h_inv_sd, h_inv_ls0, data.aux_d + GP_AUX_D_%d + (size_t)m * GP_DGP_%d, x_ls_%d + %d, s_gp_rgp_%d[m], g_rgp_m, &loc_gsd_gp_%d, loc_gls_gp_%d);",
                gs$s, gs$s, gs$s, gs$s, gs$s, gs$term_i, (gs$k - 1L) * gs$Dls, gs$s, gs$s, gs$s),
        "          }",
        "        }",
        "      }"
      ))),
      "#ifdef __CUDACC__",
      "      if (!is_last_tile) __syncthreads();",
      "#endif",
      "    }"
    ),
    if (coop_sm_fast) c(
      "#ifdef __CUDACC__",
      "      __syncthreads();",
      "#endif",
      if (sm_Ks > 0L) c(
        "      for (int j = tid; j < SM_KS; j += nthreads) {",
        if (use_fp32_sm_pack) c(
          "#ifdef __CUDACC__",
          "        const float* row_base = sm_obs_row + (size_t)n0 * (size_t)data.n_obs_d_cols + SM_XS_OFF + j;",
          "        const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "        float gwf = 0.0f;",
          "        #pragma unroll 4",
          "        for (int i = 0; i < n_len; ++i) gwf = fmaf(row_base[(size_t)i * stride_d], s_deta_sm[i], gwf);",
          "        double g_j = (double)gwf * dx_sm_bs[j];",
          "#else",
          "        const double* col_base = data.obs_d + (size_t)n0 * (size_t)data.n_obs_d_cols + SM_XS_OFF + j;",
          "        const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "        double gwd = 0.0;",
          "        for (int i = 0; i < n_len; ++i) gwd += col_base[(size_t)i * stride_d] * s_deta_sm[i];",
          "        double g_j = gwd * dx_sm_bs[j];",
          "#endif"
        ) else c(
          "        const double* col_base = data.obs_d + (size_t)n0 * (size_t)data.n_obs_d_cols + SM_XS_OFF + j;",
          "        const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "        double gwd = 0.0;",
          "        for (int i = 0; i < n_len; ++i) gwd += col_base[(size_t)i * stride_d] * (double)s_deta_sm[i];",
          "        double g_j = gwd * dx_sm_bs[j];"
        ),
        "        if (n0 == 0) grad[OFF_SM_BS + j] = g_j;",
        "        else         grad[OFF_SM_BS + j] += g_j;",
        "      }"
      ),
      unlist(lapply(sm_blocks, function(sb) c(
        sprintf("      for (int k = tid; k < KNOTS_SM_%d; k += nthreads) {", sb$b),
        if (use_fp32_sm_pack) c(
          "#ifdef __CUDACC__",
          sprintf("        const float* row_base = sm_obs_row + (size_t)n0 * (size_t)data.n_obs_d_cols + OBS_OFF_ZS_%d + k;", sb$b),
          "        const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "        float gwf = 0.0f;",
          "        #pragma unroll 4",
          "        for (int i = 0; i < n_len; ++i) gwf = fmaf(row_base[(size_t)i * stride_d], s_deta_sm[i], gwf);",
          "        double g_raw = (double)gwf;",
          "#else",
          sprintf("        const double* col_base = data.obs_d + (size_t)n0 * (size_t)data.n_obs_d_cols + OBS_OFF_ZS_%d + k;", sb$b),
          "        const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "        double gwd = 0.0;",
          "        for (int i = 0; i < n_len; ++i) gwd += col_base[(size_t)i * stride_d] * s_deta_sm[i];",
          "        double g_raw = gwd;",
          "#endif"
        ) else c(
          sprintf("        const double* col_base = data.obs_d + (size_t)n0 * (size_t)data.n_obs_d_cols + OBS_OFF_ZS_%d + k;", sb$b),
          "        const size_t stride_d = (size_t)data.n_obs_d_cols;",
          "        double gwd = 0.0;",
          "        for (int i = 0; i < n_len; ++i) gwd += col_base[(size_t)i * stride_d] * (double)s_deta_sm[i];",
          "        double g_raw = gwd;"
        ),
        sprintf("        const double zk = q[OFF_ZS_%d + k];", sb$b),
        sprintf("        loc_gsds_b_%d += g_raw * zk;", sb$b),
        "        if (is_last_tile) {",
        "          double dz = 0.0;",
        "          loc_lp += brmscuda::smooth::std_normal_lpdf1(zk, &dz);",
        sprintf("          const double gv = g_raw * x_sds_%d[%d] + dz;", sb$term_i, sb$basis_j - 1L),
        sprintf("          if (n0 == 0) grad[OFF_ZS_%d + k] = gv;", sb$b),
        sprintf("          else         grad[OFF_ZS_%d + k] += gv;", sb$b),
        "        } else {",
        sprintf("          const double gv = g_raw * x_sds_%d[%d];", sb$term_i, sb$basis_j - 1L),
        sprintf("          if (n0 == 0) grad[OFF_ZS_%d + k] = gv;", sb$b),
        sprintf("          else         grad[OFF_ZS_%d + k] += gv;", sb$b),
        "        }",
        "      }"
      ))),
      "#ifdef __CUDACC__",
      "      if (!is_last_tile) __syncthreads();",
      "#endif",
      "    }"
    ),
    if (has_sm && length(sm_blocks) && !pure_fe_sm_fast && !coop_sm_fast) unlist(lapply(sm_blocks, function(sb) c(
      sprintf("    for (int k = tid; k < KNOTS_SM_%d; k += nthreads) {", sb$b),
      "      double dz = 0.0;",
      sprintf("      loc_lp += brmscuda::smooth::std_normal_lpdf1(x_zs_%d[k], &dz);", sb$b),
      sprintf("      loc_gzs_%d[k] += dz;", sb$b),
      "    }"
    ))),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) c(
      sprintf("// P3.7 RE model term: target += std_normal_lpdf(z_%d[m]) for each", t),
      sprintf("// of the M_%d coefficients -- Stan places it in the MODEL block", t),
      "// (NOT lprior). std_normal is per-element, so one flat loop over the",
      sprintf("// M_%d*N_%d z elements is exact (partials = -z).", t, t),
      sprintf("    for (int j = tid; j < M_%d * N_%d; j += nthreads) {", t, t),
      "      double dz = 0.0;",
      sprintf("      loc_lp += brmscuda::re::std_normal_lpdf1(x_z%d[j], &dz);", t),
      sprintf("      loc_gz%d[j] += dz;", t),
      "    }",
      ""
    ))),
    "",
    "    // ---- Step 4: block reduction + finalize (tid 0 owns grad)",
    if (coop_sm_fast) {
      red_exprs <- c("loc_lp")
      idx_gi <- NA_integer_; idx_gs <- NA_integer_
      idx_gb <- integer(0); idx_sds <- integer(length(sm_blocks))
      if (has_i_free) { red_exprs <- c(red_exprs, "loc_gi"); idx_gi <- length(red_exprs) }
      if (has_s_free) { red_exprs <- c(red_exprs, "loc_gs"); idx_gs <- length(red_exprs) }
      if (KC > 0L) {
        idx_gb <- seq.int(length(red_exprs) + 1L, length(red_exprs) + KC)
        red_exprs <- c(red_exprs, sprintf("loc_gb[%d]", seq_len(KC) - 1L))
      }
      for (bi in seq_along(sm_blocks)) {
        sb <- sm_blocks[[bi]]
        red_exprs <- c(red_exprs, sprintf("loc_gsds_b_%d", sb$b))
        idx_sds[bi] <- length(red_exprs)
      }
      n_red <- length(red_exprs)
      red_lines <- c(sprintf("    double red_out[%d];", n_red))
      pos_r <- 1L
      while (pos_r <= n_red) {
        rem_r <- n_red - pos_r + 1L
        if (rem_r >= 4L) {
          red_lines <- c(red_lines, sprintf(
            "    block_reduce_4(%s, %s, %s, %s, s_red, red_out[%d], red_out[%d], red_out[%d], red_out[%d]);",
            red_exprs[pos_r], red_exprs[pos_r + 1L], red_exprs[pos_r + 2L], red_exprs[pos_r + 3L],
            pos_r - 1L, pos_r, pos_r + 1L, pos_r + 2L))
          pos_r <- pos_r + 4L
        } else if (rem_r == 3L) {
          red_lines <- c(red_lines,
            "    { double red_pad = 0.0;",
            sprintf("      block_reduce_4(%s, %s, %s, 0.0, s_red, red_out[%d], red_out[%d], red_out[%d], red_pad); }",
                    red_exprs[pos_r], red_exprs[pos_r + 1L], red_exprs[pos_r + 2L],
                    pos_r - 1L, pos_r, pos_r + 1L))
          pos_r <- pos_r + 3L
        } else if (rem_r == 2L) {
          red_lines <- c(red_lines, sprintf(
            "    block_reduce_2(%s, %s, s_red, red_out[%d], red_out[%d]);",
            red_exprs[pos_r], red_exprs[pos_r + 1L], pos_r - 1L, pos_r))
          pos_r <- pos_r + 2L
        } else {
          red_lines <- c(red_lines, sprintf(
            "    red_out[%d] = block_reduce_sum(%s, s_red);", pos_r - 1L, red_exprs[pos_r]))
          pos_r <- pos_r + 1L
        }
      }
      c(
        if (!has_i_free) "    (void)loc_gi;",
        if (!has_s_free) "    (void)loc_gs;",
        red_lines,
        "    lp += red_out[0];",
        "    if (tid == 0) {",
        if (!is.na(idx_gi)) sprintf("      grad[OFF_INTERCEPT] = g_pri_int + dlogj_int + red_out[%d];", idx_gi - 1L),
        if (!is.na(idx_gs)) sprintf("      grad[OFF_G] = g_pri_g + dlogj_g + red_out[%d];", idx_gs - 1L),
        if (length(idx_gb)) vapply(seq_along(idx_gb), function(j)
          sprintf("      grad[OFF_B + %d] = g_pri_b[%d] + dlogj_b[%d] + red_out[%d];",
                  j - 1L, j - 1L, j - 1L, idx_gb[j] - 1L), character(1)),
        if (sm_Ks > 0L)
          "      for (int j = 0; j < SM_KS; ++j) grad[OFF_SM_BS + j] += g_pri_bs[j] + dlogj_sm_bs[j];",
        vapply(seq_along(sm_blocks), function(bi) {
          sb <- sm_blocks[[bi]]
          sprintf("      grad[OFF_SDS_%d + %d] = g_pri_sds_%d[%d] + dlogj_sds_%d[%d] + red_out[%d] * dx_sds_%d[%d];",
                  sb$term_i, sb$basis_j - 1L, sb$term_i, sb$basis_j - 1L,
                  sb$term_i, sb$basis_j - 1L, idx_sds[bi] - 1L, sb$term_i, sb$basis_j - 1L)
        }, character(1)),
        "    }",
        "    return lp;"
      )
    } else if (pure_fe_sm_fast) {
      red_exprs <- c("loc_lp")
      idx_gi <- NA_integer_; idx_gs <- NA_integer_
      idx_gb <- integer(0); idx_bs <- integer(0)
      idx_zs <- vector("list", length(sm_blocks))
      if (has_i_free) { red_exprs <- c(red_exprs, "loc_gi"); idx_gi <- length(red_exprs) }
      if (has_s_free) { red_exprs <- c(red_exprs, "loc_gs"); idx_gs <- length(red_exprs) }
      if (KC > 0L) {
        idx_gb <- seq.int(length(red_exprs) + 1L, length(red_exprs) + KC)
        red_exprs <- c(red_exprs, sprintf("loc_gb[%d]", seq_len(KC) - 1L))
      }
      if (has_sm && sm_Ks > 0L) {
        idx_bs <- seq.int(length(red_exprs) + 1L, length(red_exprs) + sm_Ks)
        red_exprs <- c(red_exprs, sprintf("(double)loc_gbs_sm[%d]", seq_len(sm_Ks) - 1L))
      }
      if (has_sm && length(sm_blocks)) {
        for (bi in seq_along(sm_blocks)) {
          sb <- sm_blocks[[bi]]
          idx_zs[[bi]] <- seq.int(length(red_exprs) + 1L, length(red_exprs) + sb$knots)
          red_exprs <- c(red_exprs, sprintf("(double)loc_gzs_%d[%d]", sb$b, seq_len(sb$knots) - 1L))
        }
      }
      n_red <- length(red_exprs)
      red_lines <- c(sprintf("    double red_out[%d];", n_red))
      pos_r <- 1L
      while (pos_r <= n_red) {
        rem_r <- n_red - pos_r + 1L
        if (rem_r >= 4L) {
          red_lines <- c(red_lines, sprintf(
            "    block_reduce_4(%s, %s, %s, %s, s_red, red_out[%d], red_out[%d], red_out[%d], red_out[%d]);",
            red_exprs[pos_r], red_exprs[pos_r + 1L], red_exprs[pos_r + 2L], red_exprs[pos_r + 3L],
            pos_r - 1L, pos_r, pos_r + 1L, pos_r + 2L))
          pos_r <- pos_r + 4L
        } else if (rem_r == 3L) {
          red_lines <- c(red_lines,
            "    { double red_pad = 0.0;",
            sprintf("      block_reduce_4(%s, %s, %s, 0.0, s_red, red_out[%d], red_out[%d], red_out[%d], red_pad); }",
                    red_exprs[pos_r], red_exprs[pos_r + 1L], red_exprs[pos_r + 2L],
                    pos_r - 1L, pos_r, pos_r + 1L))
          pos_r <- pos_r + 3L
        } else if (rem_r == 2L) {
          red_lines <- c(red_lines, sprintf(
            "    block_reduce_2(%s, %s, s_red, red_out[%d], red_out[%d]);",
            red_exprs[pos_r], red_exprs[pos_r + 1L], pos_r - 1L, pos_r))
          pos_r <- pos_r + 2L
        } else {
          red_lines <- c(red_lines, sprintf(
            "    red_out[%d] = block_reduce_sum(%s, s_red);", pos_r - 1L, red_exprs[pos_r]))
          pos_r <- pos_r + 1L
        }
      }
      c(
        if (!has_i_free) "    (void)loc_gi;",
        if (!has_s_free) "    (void)loc_gs;",
        red_lines,
        "    lp += red_out[0];",
        "    if (tid == 0) {",
        "      for (int d = 0; d < D; ++d) grad[d] = g_prior[d];",
        "      for (int j = 0; j < KC; ++j) grad[OFF_B + j] += dlogj_b[j];",
        "      if (HAS_INTERCEPT) grad[OFF_INTERCEPT] += dlogj_int;",
        "      if (HAS_G) grad[OFF_G] += dlogj_g;",
        if (has_sm && sm_Ks > 0L)
          "      for (int j = 0; j < SM_KS; ++j) grad[OFF_SM_BS + j] += dlogj_sm_bs[j];",
        if (has_sm) unlist(lapply(sm_sds_info, function(si)
          sprintf("      for (int j = 0; j < NB_SM_%d; ++j) grad[OFF_SDS_%d + j] += dlogj_sds_%d[j];",
                  si$term_i, si$term_i, si$term_i))),
        if (!is.na(idx_gi)) sprintf("      grad[OFF_INTERCEPT] += red_out[%d];", idx_gi - 1L),
        if (!is.na(idx_gs)) sprintf("      grad[OFF_G] += red_out[%d];", idx_gs - 1L),
        if (length(idx_gb)) vapply(seq_along(idx_gb), function(j)
          sprintf("      grad[OFF_B + %d] += red_out[%d];", j - 1L, idx_gb[j] - 1L), character(1)),
        if (length(idx_bs)) vapply(seq_along(idx_bs), function(j)
          sprintf("      grad[OFF_SM_BS + %d] += red_out[%d] * dx_sm_bs[%d];", j - 1L, idx_bs[j] - 1L, j - 1L), character(1)),
        if (has_sm && length(sm_blocks)) unlist(lapply(seq_along(sm_blocks), function(bi) {
          sb <- sm_blocks[[bi]]
          iz <- idx_zs[[bi]]
          c(
            "      {",
            "        double dot_sm = 0.0;",
            vapply(seq_len(sb$knots), function(k)
              sprintf("        { const double rzk = red_out[%d]; dot_sm += rzk * x_zs_%d[%d]; grad[OFF_ZS_%d + %d] += rzk * x_sds_%d[%d]; }",
                      iz[k] - 1L, sb$b, k - 1L, sb$b, k - 1L, sb$term_i, sb$basis_j - 1L),
              character(1)),
            sprintf("        grad[OFF_SDS_%d + %d] += dot_sm * dx_sds_%d[%d];",
                    sb$term_i, sb$basis_j - 1L, sb$term_i, sb$basis_j - 1L),
            "      }"
          )
        })),
        "    }",
        "    return lp;"
      )
    } else c(
    if (fuse_hsgp_red) {
      gs1 <- hsgp_subs[[1L]]
      if (has_s) c(
        "    double fused_lp = 0.0, fused_gi = 0.0, fused_gs = 0.0, fused_sdgp = 0.0;",
        sprintf("    block_reduce_4(loc_lp, loc_gi, loc_gs, loc_gsd_gp_%d, s_red, fused_lp, fused_gi, fused_gs, fused_sdgp);", gs1$s),
        "    lp += fused_lp;"
      ) else c(
        "    (void)loc_gs;",
        "    double fused_lp = 0.0, fused_gi = 0.0, fused_sdgp = 0.0, fused_ls0 = 0.0;",
        sprintf("    block_reduce_4(loc_lp, loc_gi, loc_gsd_gp_%d, loc_gls_gp_%d[0], s_red, fused_lp, fused_gi, fused_sdgp, fused_ls0);", gs1$s, gs1$s),
        "    lp += fused_lp;"
      )
    } else "    lp += block_reduce_sum(loc_lp, s_red);",
    if (has_mi || has_me || has_hsgp) c(
      "    if (tid == 0) {",
      "      for (int d = 0; d < D; ++d) {",
      if (has_mi) "        if (d >= OFF_YMI && d < OFF_YMI + MI_NMI) continue;",
      if (has_me) "        if (d >= OFF_ZME[0] && d < OFF_ZME[0] + ME_M * ME_N) continue;",
      if (has_hsgp) unlist(lapply(hsgp_subs, function(gs)
        sprintf("        if (d >= OFF_ZGP_%d && d < OFF_ZGP_%d + GP_M_%d) continue;", gs$s, gs$s, gs$s))),
      "        grad[d] = g_prior[d];",
      "      }"
    ) else c(
      "    if (tid == 0) {",
      "      for (int d = 0; d < D; ++d) grad[d] = g_prior[d];"
    ),
    "      // log-Jacobian derivative terms (second chain-rule term)",
    "      for (int j = 0; j < KC; ++j) grad[OFF_B + j] += dlogj_b[j];",
    "      if (HAS_INTERCEPT) grad[OFF_INTERCEPT] += dlogj_int;",
    "      if (HAS_G) grad[OFF_G] += dlogj_g;",
      if (has_s2_free) "      grad[OFF_G2] += dlogj_g2;",
      if (has_s3_free) "      grad[OFF_G3] += dlogj_g3;",
      if (has_shr) {
        if (identical(shr$type, "horseshoe")) c(
          "      grad[OFF_HS_GLOBAL] += dlogj_hs_g;",
          "      grad[OFF_HS_SLAB] += dlogj_hs_sl;",
          "      for (int j = 0; j < KC; ++j) grad[OFF_HS_LOCAL + j] += dlogj_hs_loc[j];"
        ) else c(
          "      grad[OFF_R2D2_R2] += dlogj_r2;"
        )
      },
      if (has_any_dpar) unlist(lapply(dpar_list, function(dm) c(
        sprintf("      for (int j = 0; j < KC_D%d; ++j) grad[OFF_B_D%d + j] += dlogj_b_d%d[j];",
                dm$idx, dm$idx, dm$idx),
        sprintf("      if (HAS_I_D%d) grad[OFF_I_D%d] += dlogj_int_d%d;",
                dm$idx, dm$idx, dm$idx)
      ))),
      if (has_sm) c(
        if (sm_Ks > 0L)
          "      for (int j = 0; j < SM_KS; ++j) grad[OFF_SM_BS + j] += dlogj_sm_bs[j];",
        unlist(lapply(sm_sds_info, function(si) c(
          sprintf("      for (int j = 0; j < NB_SM_%d; ++j) grad[OFF_SDS_%d + j] += dlogj_sds_%d[j];",
                  si$term_i, si$term_i, si$term_i)
        )))
      ),
      if (has_gp) unlist(lapply(gp_terms_meta, function(gm) c(
        sprintf("      for (int k = 0; k < KGP_%d; ++k) grad[OFF_SDGP_%d + k] += dlogj_sdgp_%d[k];",
                gm$i, gm$i, gm$i),
        sprintf("      for (int e = 0; e < N_LSCALE_%d; ++e) grad[OFF_LSCALE_%d + e] += dlogj_ls_%d[e];",
                gm$i, gm$i, gm$i)
      ))),
      if (has_mo) "      for (int j = 0; j < MO_KSP; ++j) grad[OFF_MO_BSP + j] += dlogj_bsp[j];",
      if (has_me) c(
        "      for (int j = 0; j < ME_KSP; ++j) grad[OFF_ME_BSP + j] += dlogj_me_bsp[j];",
        "      for (int m = 0; m < ME_M; ++m) {",
        "        grad[OFF_MEANME + m] += dlogj_meanme[m];",
        "        grad[OFF_SDME + m] += dlogj_sdme[m];",
        "      }"
      ),
      if (has_ord && ord$Kcs > 0L)
        "      for (int e = 0; e < ORD_KCS * ORD_NTHRES; ++e) grad[OFF_ORD_BCS + e] += dlogj_bcs[e];",
      if (has_cat) unlist(lapply(cat_list, function(cm) c(
        sprintf("      for (int j = 0; j < CAT_KC_%d; ++j) grad[OFF_CAT_B_%d + j] += dlogj_cat_b_%d[j];",
                cm$idx, cm$idx, cm$idx),
        sprintf("      if (CAT_HAS_I_%d) grad[OFF_CAT_I_%d] += dlogj_cat_i_%d;",
                cm$idx, cm$idx, cm$idx)
      ))),
    if (has_re) unlist(lapply(seq_len(re_T), function(t) c(
      if (re_by[t]) sprintf("      for (int e = 0; e < M_%d * NBY_%d; ++e) grad[OFF_SD%d + e] += dlogj_sd%d[e];", t, t, t, t)
      else           sprintf("      for (int m = 0; m < M_%d; ++m) grad[OFF_SD%d + m] += dlogj_sd%d[m];", t, t, t),
      sprintf("      // z_%d: identity, no log-Jacobian", t),
      if (re_corr[t] && !re_gen[t]) c(
        sprintf("      // L_%d: cholesky_factor_corr log-Jacobian derivative", t),
        sprintf("      grad[OFF_L%d] += dlogjL_L%d;", t, t)
      ),
      ""
    ))),
    "    }",
    if (has_shr) c(
      "    {",
      "      double red_gb[KC_P];",
      "      for (int j = 0; j < KC; ++j) red_gb[j] = block_reduce_sum(loc_gb[j], s_red);",
      "      if (tid == 0) {",
      if (identical(shr$type, "horseshoe"))
        "        brmscuda::shrinkage::horseshoe_backward(KC, x_zb, x_hs_loc, x_hs_g, x_hs_sl, HS_SCALE_SLAB, x_sdb, red_gb, dx_hs_loc, dx_hs_g, dx_hs_sl, grad + OFF_B, grad + OFF_HS_LOCAL, &grad[OFF_HS_GLOBAL], &grad[OFF_HS_SLAB]);"
      else
        "        brmscuda::shrinkage::r2d2_backward(KC, x_r2_phi, x_b, x_sdb, red_gb, R2D2_AUTOSCALE, x_g, dx_g, grad + OFF_B, grad + OFF_R2D2_PHI, &grad[OFF_R2D2_R2], HAS_G ? &grad[OFF_G] : nullptr);",
      "      }",
      "    }"
    ) else c(
      "    for (int j = 0; j < KC; ++j) {",
      "      double rj = block_reduce_sum(loc_gb[j], s_red);",
      "      if (tid == 0) grad[OFF_B + j] += rj;",
      "    }"
    ),
    if (fuse_hsgp_red) {
      gs1 <- hsgp_subs[[1L]]
      if (has_s) c(
        "    if (tid == 0) {",
        "      if (HAS_INTERCEPT) grad[OFF_INTERCEPT] += fused_gi;",
        "      if (HAS_G) grad[OFF_G] += fused_gs;",
        sprintf("      grad[OFF_SDGP_%d + %d] += fused_sdgp * dx_sdgp_%d[%d];",
                gs1$term_i, gs1$k - 1L, gs1$term_i, gs1$k - 1L),
        "    }"
      ) else c(
        "    if (tid == 0) {",
        "      if (HAS_INTERCEPT) grad[OFF_INTERCEPT] += fused_gi;",
        sprintf("      grad[OFF_SDGP_%d + %d] += fused_sdgp * dx_sdgp_%d[%d];",
                gs1$term_i, gs1$k - 1L, gs1$term_i, gs1$k - 1L),
        sprintf("      grad[OFF_LSCALE_%d + %d] += fused_ls0 * dx_ls_%d[%d];",
                gs1$term_i, (gs1$k - 1L) * gs1$Dls, gs1$term_i, (gs1$k - 1L) * gs1$Dls),
        "    }"
      )
    } else c(
      "    if (HAS_INTERCEPT) {",
      "      double ri = block_reduce_sum(loc_gi, s_red);",
      "      if (tid == 0) grad[OFF_INTERCEPT] += ri;",
      "    }",
      "    if (HAS_G) {",
      "      double rs = block_reduce_sum(loc_gs, s_red);",
      "      if (tid == 0) grad[OFF_G] += rs;",
      "    }"
    ),
    if (has_s2_free) c(
      "    {",
      "      double rs2 = block_reduce_sum(loc_gs2, s_red);",
      "      if (tid == 0) grad[OFF_G2] += rs2;",
      "    }"
    ),
    if (has_s3_free) c(
      "    {",
      "      double rs3 = block_reduce_sum(loc_gs3, s_red);",
      "      if (tid == 0) grad[OFF_G3] += rs3;",
      "    }"
    ),
    if (has_any_dpar) unlist(lapply(dpar_list, function(dm) c(
      sprintf("    for (int j = 0; j < KC_D%d; ++j) {", dm$idx),
      sprintf("      double rjd = block_reduce_sum(loc_gb_d%d[j], s_red);", dm$idx),
      sprintf("      if (tid == 0) grad[OFF_B_D%d + j] += rjd;", dm$idx),
      "    }",
      sprintf("    if (HAS_I_D%d) {", dm$idx),
      sprintf("      double rid = block_reduce_sum(loc_gi_d%d, s_red);", dm$idx),
      sprintf("      if (tid == 0) grad[OFF_I_D%d] += rid;", dm$idx),
      "    }"
    ))),
    if (has_sm) c(
      if (sm_Ks > 0L) c(
        "    for (int j = 0; j < SM_KS; ++j) {",
        "      double rbs = block_reduce_sum(loc_gbs_sm[j], s_red);",
        "      if (tid == 0) grad[OFF_SM_BS + j] += rbs;",
        "    }"
      ),
      unlist(lapply(sm_sds_info, function(si) c(
        sprintf("    for (int j = 0; j < NB_SM_%d; ++j) {", si$term_i),
        sprintf("      double rsds = block_reduce_sum(loc_gsds_%d[j], s_red);", si$term_i),
        sprintf("      if (tid == 0) grad[OFF_SDS_%d + j] += rsds;", si$term_i),
        "    }"
      ))),
      unlist(lapply(sm_blocks, function(sb) c(
        sprintf("    for (int k = 0; k < KNOTS_SM_%d; k += 4) {", sb$b),
        sprintf("      const double v0 = loc_gzs_%d[k];", sb$b),
        sprintf("      const double v1 = (k + 1 < KNOTS_SM_%d) ? loc_gzs_%d[k + 1] : 0.0;", sb$b, sb$b),
        sprintf("      const double v2 = (k + 2 < KNOTS_SM_%d) ? loc_gzs_%d[k + 2] : 0.0;", sb$b, sb$b),
        sprintf("      const double v3 = (k + 3 < KNOTS_SM_%d) ? loc_gzs_%d[k + 3] : 0.0;", sb$b, sb$b),
        "      double r0, r1, r2, r3;",
        "      block_reduce_4(v0, v1, v2, v3, s_red, r0, r1, r2, r3);",
        "      if (tid == 0) {",
        sprintf("        grad[OFF_ZS_%d + k] += r0;", sb$b),
        sprintf("        if (k + 1 < KNOTS_SM_%d) grad[OFF_ZS_%d + k + 1] += r1;", sb$b, sb$b),
        sprintf("        if (k + 2 < KNOTS_SM_%d) grad[OFF_ZS_%d + k + 2] += r2;", sb$b, sb$b),
        sprintf("        if (k + 3 < KNOTS_SM_%d) grad[OFF_ZS_%d + k + 3] += r3;", sb$b, sb$b),
        "      }",
        "    }"
      )))
    ),
    if (has_hsgp) {
      if (fuse_hsgp_red) {
        gs1 <- hsgp_subs[[1L]]
        if (has_s) c(
          "    {",
          sprintf("      double r_ls = block_reduce_sum(loc_gls_gp_%d[0], s_red);", gs1$s),
          sprintf("      if (tid == 0) grad[OFF_LSCALE_%d + %d] += r_ls * dx_ls_%d[%d];",
                  gs1$term_i, (gs1$k - 1L) * gs1$Dls, gs1$term_i, (gs1$k - 1L) * gs1$Dls),
          "    }"
        ) else character(0)
      } else unlist(lapply(hsgp_subs, function(gs) c(
        "    {",
        sprintf("      double r_sd = block_reduce_sum(loc_gsd_gp_%d, s_red);", gs$s),
        sprintf("      if (tid == 0) grad[OFF_SDGP_%d + %d] += r_sd * dx_sdgp_%d[%d];",
                gs$term_i, gs$k - 1L, gs$term_i, gs$k - 1L),
        sprintf("      for (int d = 0; d < GP_DLS_%d; ++d) {", gs$s),
        sprintf("        double r_ls = block_reduce_sum(loc_gls_gp_%d[d], s_red);", gs$s),
        sprintf("        if (tid == 0) grad[OFF_LSCALE_%d + %d + d] += r_ls * dx_ls_%d[%d + d];",
                gs$term_i, (gs$k - 1L) * gs$Dls, gs$term_i, (gs$k - 1L) * gs$Dls),
        "      }",
        "    }"
      )))
    },
    if (has_exact_gp) unlist(lapply(exact_subs, function(gs) c(
      "    {",
      sprintf("      double red_ggp_%d[%d];", gs$s, gs$M),
      sprintf("      for (int m = 0; m < GP_M_%d; ++m) red_ggp_%d[m] = block_reduce_sum(loc_ggp_%d[m], s_red);",
              gs$s, gs$s, gs$s),
      "      if (tid == 0) {",
      "        double g_sd = 0.0;",
      sprintf("        double g_ls[%d]; for (int d = 0; d < GP_DLS_%d; ++d) g_ls[d] = 0.0;", gs$Dls, gs$s),
      sprintf("        double g_z[%d]; for (int m = 0; m < GP_M_%d; ++m) g_z[m] = 0.0;", gs$M, gs$s),
      if (n_exact_subs > 1L)
        sprintf("        brmscuda::gp::exact_gp_forward_exp_quad(GP_M_%d, GP_DGP_%d, GP_DLS_%d, data.aux_d + GP_AUX_D_%d, x_sdgp_%d[%d], x_ls_%d + %d, x_zgp_%d, s_gp_L, s_gp_f_%d);",
                gs$s, gs$s, gs$s, gs$s, gs$term_i, gs$k - 1L, gs$term_i, (gs$k - 1L) * gs$Dls, gs$s, gs$s),
      sprintf("        brmscuda::gp::exact_gp_backward_exp_quad(GP_M_%d, GP_DGP_%d, GP_DLS_%d, data.aux_d + GP_AUX_D_%d, x_sdgp_%d[%d], x_ls_%d + %d, x_zgp_%d, s_gp_L, red_ggp_%d, s_gp_B, &g_sd, g_ls, g_z);",
              gs$s, gs$s, gs$s, gs$s, gs$term_i, gs$k - 1L, gs$term_i, (gs$k - 1L) * gs$Dls, gs$s, gs$s),
      sprintf("        grad[OFF_SDGP_%d + %d] += g_sd * dx_sdgp_%d[%d];",
              gs$term_i, gs$k - 1L, gs$term_i, gs$k - 1L),
      sprintf("        for (int d = 0; d < GP_DLS_%d; ++d) grad[OFF_LSCALE_%d + %d + d] += g_ls[d] * dx_ls_%d[%d + d];",
              gs$s, gs$term_i, (gs$k - 1L) * gs$Dls, gs$term_i, (gs$k - 1L) * gs$Dls),
      sprintf("        for (int m = 0; m < GP_M_%d; ++m) grad[OFF_ZGP_%d + m] += g_z[m];",
              gs$s, gs$s),
      "      }",
      "#ifdef __CUDACC__",
      "      __syncthreads();",
      "#endif",
      "    }"
    ))),
    if (has_mo) c(
      "    for (int j = 0; j < MO_KSP; ++j) {",
      "      double rbsp = block_reduce_sum(loc_gbsp[j], s_red);",
      "      if (tid == 0) grad[OFF_MO_BSP + j] += rbsp;",
      "    }",
      unlist(lapply(mo_simos, function(ms) c(
        "    {",
        sprintf("      double red_gmo_%d[%d];", ms$m, ms$K),
        sprintf("      for (int j = 0; j < JMO_%d; ++j) red_gmo_%d[j] = block_reduce_sum(loc_gmo_%d[j], s_red);",
                ms$m, ms$m, ms$m),
        "      if (tid == 0) {",
        sprintf("        double gx_simo_%d[%d];", ms$m, ms$K),
        sprintf("        brmscuda::special::mo_idx_grad_to_xgrad(JMO_%d, red_gmo_%d, gx_simo_%d);",
                ms$m, ms$m, ms$m),
        sprintf("        brmscuda::special::simplex_backward_qgrad(JMO_%d, x_simo_%d, gx_simo_%d, grad + OFF_SIMO_%d);",
                ms$m, ms$m, ms$m, ms$m),
        "      }",
        "    }"
      )))
    ),
    if (has_ord) c(
      "    {",
      sprintf("      double gx_ord_int[%d];", ord$nthres),
      "      for (int k = 0; k < ORD_NTHRES; ++k) {",
      "        gx_ord_int[k] = g_ord_int_pr[k] + block_reduce_sum(loc_gord_int[k], s_red);",
      "      }",
      "      if (tid == 0) {",
      if (isTRUE(ord$is_ordered))
        "        brmscuda::ordinal::ordered_backward_qgrad(ORD_NTHRES, q + OFF_ORD_INT, gx_ord_int, grad + OFF_ORD_INT);"
      else
        "        for (int k = 0; k < ORD_NTHRES; ++k) grad[OFF_ORD_INT + k] += gx_ord_int[k];",
      "      }",
      "    }",
      if (ord$Kcs > 0L) c(
        "    for (int e = 0; e < ORD_KCS * ORD_NTHRES; ++e) {",
        "      double rbcs = block_reduce_sum(loc_gbcs[e], s_red);",
        "      if (tid == 0) grad[OFF_ORD_BCS + e] += rbcs;",
        "    }"
      )
    ),
    if (has_cat) unlist(lapply(cat_list, function(cm) c(
      sprintf("    for (int j = 0; j < CAT_KC_%d; ++j) {", cm$idx),
      sprintf("      double rjb = block_reduce_sum(loc_gcat_b_%d[j], s_red);", cm$idx),
      sprintf("      if (tid == 0) grad[OFF_CAT_B_%d + j] += rjb;", cm$idx),
      "    }",
      sprintf("    if (CAT_HAS_I_%d) {", cm$idx),
      sprintf("      double ric = block_reduce_sum(loc_gcat_i_%d, s_red);", cm$idx),
      sprintf("      if (tid == 0) grad[OFF_CAT_I_%d] += ric;", cm$idx),
      "    }"
    ))),
    if (has_re) c(
      "// P3.7 RE reductions: per term t, sd_t (M_t elements) + z_t (M_t*N_t",
      "// elements). The loops are uniform across threads (M_t, N_t are constexpr;",
      "// no divergent __syncthreads).",
      unlist(lapply(seq_len(re_T), function(t) c(
        "    {",
        if (re_by[t]) c(
          sprintf("      for (int e = 0; e < M_%d * NBY_%d; ++e) {", t, t),
          sprintf("        double rsd = block_reduce_sum(loc_gsd%d[e], s_red);", t),
          sprintf("        if (tid == 0) grad[OFF_SD%d + e] += rsd;", t),
          "      }"
        ) else c(
          sprintf("      for (int m = 0; m < M_%d; ++m) {", t),
          sprintf("        double rsd = block_reduce_sum(loc_gsd%d[m], s_red);", t),
          sprintf("        if (tid == 0) grad[OFF_SD%d + m] += rsd;", t),
          "      }"
        ),
        sprintf("      for (int j = 0; j < M_%d * N_%d; ++j) {", t, t),
        sprintf("        double rz = block_reduce_sum(loc_gz%d[j], s_red);", t),
        sprintf("        if (tid == 0) grad[OFF_Z%d + j] += rz;", t),
        "      }",
        if (re_corr[t] && re_gen[t]) c(
          "      {",
          sprintf("        double red_gL%d[M_%d * M_%d];", t, t, t),
          sprintf("        for (int e = 0; e < M_%d * M_%d; ++e) red_gL%d[e] = 0.0;", t, t, t),
          sprintf("        for (int m = 1; m < M_%d; ++m) {", t),
          "          for (int l = 0; l <= m; ++l) {",
          sprintf("            red_gL%d[m * M_%d + l] = block_reduce_sum(loc_gL%d[m * M_%d + l], s_red);", t, t, t, t),
          "          }",
          "        }",
          "        if (tid == 0) {",
          sprintf("          brmscuda::recor::chol_corr_backward_K(M_%d, q + OFF_L%d, L_%d, red_gL%d, LKJ_ETA%d, grad + OFF_L%d);", t, t, t, t, t, t),
          "        }",
          "      }"
        ) else if (re_corr[t]) c(
          sprintf("      // L_%d: scale_r_cor chain-rule contribution", t),
          "      {",
          sprintf("        double rL = block_reduce_sum(loc_gL%d, s_red);", t),
          sprintf("        if (tid == 0) grad[OFF_L%d] += rL;", t),
          "      }"
        ),
        "    }",
        ""
      )))
    ),
    if (has_me) c(
      "    for (int j = 0; j < ME_KSP; ++j) {",
      "      double rbsp = block_reduce_sum(loc_gme_bsp[j], s_red);",
      "      if (tid == 0) grad[OFF_ME_BSP + j] += rbsp;",
      "    }",
      "    for (int m = 0; m < ME_M; ++m) {",
      "      double rmm = block_reduce_sum(loc_gmeanme[m], s_red);",
      "      double rsm = block_reduce_sum(loc_gsdme[m], s_red);",
      "      if (tid == 0) { grad[OFF_MEANME + m] += rmm; grad[OFF_SDME + m] += rsm; }",
      "    }"
    ),
    "    return lp;"
    ),
    "  }",
    "};",
    "",
    "}  // namespace brmscuda_model",
    "",
    sprintf("#endif  // BRMSCUDA_MODEL_%s_H_", toupper(h)),
    ""
  )
  # KC_P/D_P are emitted as literal sizes (arrays must be constant-sized)
  L <- gsub("KC_P", as.character(KC_P), L, fixed = TRUE)
  L <- gsub("D_P", as.character(D_P), L, fixed = TRUE)
  .brmscuda_pool_re_access(paste(L, collapse = "\n"), ir$re)
}

# ---- Item 33: Multivariate mvbind() model_<hash>.cuh ------------------------
.brmscuda_codegen_mv_model_text <- function(ir) {
  h <- ir$structure_hash
  D <- as.integer(ir$D)
  D_P <- max(D, 1L)
  mv <- ir$mv
  R <- as.integer(mv$R)
  has_rescor <- isTRUE(mv$has_rescor)
  is_student <- identical(mv$family_name, "student")
  p_map <- stats::setNames(ir$params, vapply(ir$params, function(p) p$name, character(1)))

  rmeta <- lapply(seq_len(R), function(r) {
    rp <- mv$resps[[r]]
    kc <- as.integer(rp$Kc)
    kc_p <- max(kc, 1L)
    pb <- if (kc > 0L) p_map[[paste0("b_", rp$name)]] else NULL
    pi_ <- if (isTRUE(rp$has_intercept)) p_map[[paste0("Intercept_", rp$name)]] else NULL
    ps <- p_map[[paste0("sigma_", rp$name)]]
    pn <- if (identical(rp$family, "student") && !has_rescor) p_map[[paste0("nu_", rp$name)]] else NULL
    tb <- if (kc > 0L) vapply(rp$priors$b$descs, function(d) as.integer(d$type), integer(1)) else 0L
    ab <- if (kc > 0L) {
      rows <- vapply(rp$priors$b$descs, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      paste0("  ", rows, c(rep(",", kc - 1L), ""))
    } else "  { 0, 0, 0, 0 }"
    trb <- if (kc > 0L) vapply(rp$priors$b$descs, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1)) else "0"
    di <- rp$priors$Intercept %||% list(type = 0L, args = numeric(0), trunc = 0)
    ds <- rp$priors$sigma %||% list(type = 0L, args = numeric(0), trunc = 0)
    dn <- rp$priors$nu %||% list(type = 0L, args = numeric(0), trunc = 0)
    list(r = r, rp = rp, kc = kc, kc_p = kc_p, pb = pb, pi = pi_, ps = ps, pn = pn,
         tb = tb, ab = ab, trb = trb, di = di, ds = ds, dn = dn,
         is_stud = identical(rp$family, "student"))
  })
  p_L <- if (has_rescor) p_map[["Lrescor"]] else NULL
  p_nu <- if (has_rescor && is_student) p_map[["nu"]] else NULL
  d_nu <- mv$nu_prior %||% list(type = 0L, args = numeric(0), trunc = 0)

  L <- c(
    "// ============================================================================",
    "// Generated by brmscuda codegen (Item 33 mvbind) -- DO NOT EDIT.",
    sprintf("// structure hash: %s | mvbind R=%d rescor=%d fam=%s | D=%d",
            h, R, as.integer(has_rescor), mv$family_name, D),
    "// ============================================================================",
    "",
    sprintf("#ifndef BRMSCUDA_MODEL_%s_H_", toupper(h)),
    sprintf("#define BRMSCUDA_MODEL_%s_H_", toupper(h)),
    "",
    "#include \"brmscuda_engine.cuh\"",
    "#include \"brmscuda_mv.cuh\"",
    "",
    "namespace brmscuda_model {",
    "",
    "using namespace brmscuda::engine;",
    "",
    sprintf("constexpr int D = %d;", D),
    "constexpr int KC = 0;",
    "constexpr int K = 0;",
    sprintf("constexpr int MV_R = %d;", R),
    sprintf("constexpr bool MV_RESCOR = %s;", if (has_rescor) "true" else "false"),
    if (has_rescor) c(
      sprintf("constexpr int OFF_LRESCOR = %d;", as.integer(p_L$q_offset)),
      sprintf("constexpr double RESCOR_ETA = %s;", .brmscuda_fmt_num(mv$rescor_eta))
    ),
    if (!is.null(p_nu)) c(
      sprintf("constexpr int OFF_MV_NU = %d;", as.integer(p_nu$q_offset)),
      sprintf("constexpr int PR_TYPE_MV_NU = %d;", as.integer(d_nu$type)),
      sprintf("__device__ double PR_ARGS_MV_NU[4] = %s;", .brmscuda_fmt_args4(d_nu$args)),
      sprintf("constexpr double TRUNC_MV_NU = %s;", .brmscuda_fmt_num(d_nu$trunc))
    ),
    unlist(lapply(rmeta, function(rm) c(
      sprintf("constexpr int MV_KC_%d = %d;", rm$r, rm$kc),
      sprintf("constexpr int MV_Y_OD_%d = %d;", rm$r, as.integer(rm$rp$y_obs_d_col)),
      sprintf("constexpr int MV_X_OD_%d = %d;", rm$r, as.integer(rm$rp$x_obs_d_off)),
      sprintf("constexpr int OFF_MV_B_%d = %d;", rm$r, if (!is.null(rm$pb)) as.integer(rm$pb$q_offset) else 0L),
      sprintf("constexpr int MV_B_TR_%d = %d;", rm$r, as.integer(rm$rp$b_transform)),
      sprintf("constexpr double MV_B_LB_%d = %s;", rm$r, .brmscuda_fmt_num(rm$rp$b_lb)),
      sprintf("constexpr double MV_B_UB_%d = %s;", rm$r, .brmscuda_fmt_num(rm$rp$b_ub)),
      sprintf("__device__ int PR_TYPE_MV_B_%d[%d] = { %s };", rm$r, rm$kc_p, paste(rm$tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_MV_B_%d[%d][4] = {", rm$r, rm$kc_p), rm$ab, "};",
      sprintf("__device__ double TRUNC_MV_B_%d[%d] = { %s };", rm$r, rm$kc_p, paste(rm$trb, collapse = ", ")),
      sprintf("constexpr bool MV_HAS_I_%d = %s;", rm$r, if (!is.null(rm$pi)) "true" else "false"),
      sprintf("constexpr int OFF_MV_I_%d = %d;", rm$r, if (!is.null(rm$pi)) as.integer(rm$pi$q_offset) else 0L),
      sprintf("constexpr int MV_I_TR_%d = %d;", rm$r, as.integer(rm$rp$i_transform)),
      sprintf("constexpr double MV_I_LB_%d = %s;", rm$r, .brmscuda_fmt_num(rm$rp$i_lb)),
      sprintf("constexpr double MV_I_UB_%d = %s;", rm$r, .brmscuda_fmt_num(rm$rp$i_ub)),
      sprintf("constexpr int PR_TYPE_MV_I_%d = %d;", rm$r, as.integer(rm$di$type)),
      sprintf("__device__ double PR_ARGS_MV_I_%d[4] = %s;", rm$r, .brmscuda_fmt_args4(rm$di$args)),
      sprintf("constexpr double TRUNC_MV_I_%d = %s;", rm$r, .brmscuda_fmt_num(rm$di$trunc)),
      sprintf("constexpr int OFF_MV_S_%d = %d;", rm$r, as.integer(rm$ps$q_offset)),
      sprintf("constexpr int PR_TYPE_MV_S_%d = %d;", rm$r, as.integer(rm$ds$type)),
      sprintf("__device__ double PR_ARGS_MV_S_%d[4] = %s;", rm$r, .brmscuda_fmt_args4(rm$ds$args)),
      sprintf("constexpr double TRUNC_MV_S_%d = %s;", rm$r, .brmscuda_fmt_num(rm$ds$trunc)),
      if (!is.null(rm$pn)) c(
        sprintf("constexpr int OFF_MV_N_%d = %d;", rm$r, as.integer(rm$pn$q_offset)),
        sprintf("constexpr int PR_TYPE_MV_N_%d = %d;", rm$r, as.integer(rm$dn$type)),
        sprintf("__device__ double PR_ARGS_MV_N_%d[4] = %s;", rm$r, .brmscuda_fmt_args4(rm$dn$args)),
        sprintf("constexpr double TRUNC_MV_N_%d = %s;", rm$r, .brmscuda_fmt_num(rm$dn$trunc))
      )
    ))),
    "",
    "struct Model {",
    "  static constexpr int kD = D;",
    "  __device__ static double logp_grad(",
    "      const brmscuda::engine::EngineData& data, const double* q,",
    "      double* grad, double* s_red) {",
    "#ifdef __CUDA_ARCH__",
    "    const int tid = threadIdx.x;",
    "    const int nthreads = blockDim.x;",
    "#else",
    "    const int tid = 0;",
    "    const int nthreads = 1;",
    "#endif",
    "    double lp = 0.0;",
    sprintf("    double g_prior[%d];", D_P),
    "    for (int d = 0; d < D; ++d) g_prior[d] = 0.0;",
    sprintf("    double x_sig[%d], dx_sig[%d], dlogj_sig[%d];", R, R, R),
    unlist(lapply(rmeta, function(rm) c(
      sprintf("    double x_b_%d[%d], dx_b_%d[%d], dlogj_b_%d[%d];", rm$r, rm$kc_p, rm$r, rm$kc_p, rm$r, rm$kc_p),
      sprintf("    for (int j = 0; j < MV_KC_%d; ++j) {", rm$r),
      sprintf("      x_b_%d[j] = constrain_scalar(MV_B_TR_%d, q[OFF_MV_B_%d + j], MV_B_LB_%d, MV_B_UB_%d, &lp, &dx_b_%d[j], &dlogj_b_%d[j]);",
              rm$r, rm$r, rm$r, rm$r, rm$r, rm$r, rm$r),
      "      double dxj = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_MV_B_%d[j], x_b_%d[j], PR_ARGS_MV_B_%d[j], &dxj) + TRUNC_MV_B_%d[j];", rm$r, rm$r, rm$r, rm$r),
      sprintf("      g_prior[OFF_MV_B_%d + j] = dxj * dx_b_%d[j];", rm$r, rm$r),
      "    }",
      sprintf("    double x_i_%d = 0.0, dx_i_%d = 0.0, dlogj_i_%d = 0.0;", rm$r, rm$r, rm$r),
      sprintf("    if (MV_HAS_I_%d) {", rm$r),
      sprintf("      x_i_%d = constrain_scalar(MV_I_TR_%d, q[OFF_MV_I_%d], MV_I_LB_%d, MV_I_UB_%d, &lp, &dx_i_%d, &dlogj_i_%d);",
              rm$r, rm$r, rm$r, rm$r, rm$r, rm$r, rm$r),
      "      double dxi = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_MV_I_%d, x_i_%d, PR_ARGS_MV_I_%d, &dxi) + TRUNC_MV_I_%d;", rm$r, rm$r, rm$r, rm$r),
      sprintf("      g_prior[OFF_MV_I_%d] = dxi * dx_i_%d;", rm$r, rm$r),
      "    }",
      sprintf("    x_sig[%d] = constrain_scalar(TRANSFORM_LB, q[OFF_MV_S_%d], 0.0, kInf, &lp, &dx_sig[%d], &dlogj_sig[%d]);",
              rm$r - 1L, rm$r, rm$r - 1L, rm$r - 1L),
      "    {",
      "      double dxs = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_MV_S_%d, x_sig[%d], PR_ARGS_MV_S_%d, &dxs) + TRUNC_MV_S_%d;", rm$r, rm$r - 1L, rm$r, rm$r),
      sprintf("      g_prior[OFF_MV_S_%d] = dxs * dx_sig[%d];", rm$r, rm$r - 1L),
      "    }",
      if (!is.null(rm$pn)) c(
        sprintf("    double dx_n_%d = 1.0, dlogj_n_%d = 0.0;", rm$r, rm$r),
        sprintf("    double x_n_%d = constrain_scalar(TRANSFORM_LB, q[OFF_MV_N_%d], 1.0, kInf, &lp, &dx_n_%d, &dlogj_n_%d);", rm$r, rm$r, rm$r, rm$r),
        "    { double dxn = 0.0;",
        sprintf("      lp += prior_lpdf(PR_TYPE_MV_N_%d, x_n_%d, PR_ARGS_MV_N_%d, &dxn) + TRUNC_MV_N_%d;", rm$r, rm$r, rm$r, rm$r),
        sprintf("      g_prior[OFF_MV_N_%d] = dxn * dx_n_%d; }", rm$r, rm$r)
      )
    ))),
    if (has_rescor) c(
      sprintf("    double Lres[%d];", R * R),
      "    brmscuda::recor::chol_corr_constrain_K(MV_R, q + OFF_LRESCOR, Lres, &lp);",
      "    lp += brmscuda::recor::lkj_corr_cholesky_lpdf_K(MV_R, Lres, RESCOR_ETA);"
    ),
    if (!is.null(p_nu)) c(
      "    double dx_nu = 1.0, dlogj_nu = 0.0;",
      "    double x_nu = constrain_scalar(TRANSFORM_LB, q[OFF_MV_NU], 1.0, kInf, &lp, &dx_nu, &dlogj_nu);",
      "    { double dxn = 0.0; lp += prior_lpdf(PR_TYPE_MV_NU, x_nu, PR_ARGS_MV_NU, &dxn) + TRUNC_MV_NU; g_prior[OFF_MV_NU] = dxn * dx_nu; }"
    ),
    "    double loc_lp = 0.0;",
    sprintf("    double loc_gi[%d], loc_gs[%d];", R, R),
    "    for (int r = 0; r < MV_R; ++r) { loc_gi[r] = 0.0; loc_gs[r] = 0.0; }",
    unlist(lapply(rmeta, function(rm) c(
      sprintf("    double loc_gb_%d[%d]; for (int j = 0; j < MV_KC_%d; ++j) loc_gb_%d[j] = 0.0;", rm$r, rm$kc_p, rm$r, rm$r),
      if (!is.null(rm$pn)) sprintf("    double loc_gn_%d = 0.0;", rm$r)
    ))),
    if (has_rescor) sprintf("    double loc_gL[%d]; for (int e = 0; e < MV_R * MV_R; ++e) loc_gL[e] = 0.0;", R * R),
    if (!is.null(p_nu)) "    double loc_gnu = 0.0;",
    "    for (int n = tid; n < data.N; n += nthreads) {",
    "      const double* obs = data.obs_d + (size_t)n * data.n_obs_d_cols;",
    sprintf("      double yv[%d], muv[%d], dmu[%d], dsig[%d];", R, R, R, R),
    unlist(lapply(rmeta, function(rm) c(
      sprintf("      yv[%d] = obs[MV_Y_OD_%d];", rm$r - 1L, rm$r),
      sprintf("      { double e = x_i_%d; for (int j = 0; j < MV_KC_%d; ++j) e += obs[MV_X_OD_%d + j] * x_b_%d[j]; muv[%d] = e; }",
              rm$r, rm$r, rm$r, rm$r, rm$r - 1L)
    ))),
    if (has_rescor && is_student) c(
      "      double dnu_n = 0.0;",
      "      loc_lp += brmscuda::mv::mv_student_t_chol_lpdf(MV_R, x_nu, yv, muv, x_sig, Lres, &dnu_n, dmu, dsig, loc_gL);",
      "      loc_gnu += dnu_n * dx_nu;"
    ) else if (has_rescor) c(
      "      loc_lp += brmscuda::mv::mv_normal_chol_lpdf(MV_R, yv, muv, x_sig, Lres, dmu, dsig, loc_gL);"
    ) else unlist(lapply(rmeta, function(rm) {
      if (rm$is_stud) c(
        sprintf("      { double dn = 0.0; loc_lp += brmscuda::families::student_t_lik_lpdf(yv[%d], muv[%d], x_sig[%d], x_n_%d, &dmu[%d], &dsig[%d], &dn); loc_gn_%d += dn * dx_n_%d; }",
                rm$r - 1L, rm$r - 1L, rm$r - 1L, rm$r, rm$r - 1L, rm$r - 1L, rm$r, rm$r)
      ) else c(
        sprintf("      loc_lp += normal_lpdf(yv[%d], muv[%d], x_sig[%d], &dmu[%d], &dsig[%d]);",
                rm$r - 1L, rm$r - 1L, rm$r - 1L, rm$r - 1L, rm$r - 1L)
      )
    })),
    unlist(lapply(rmeta, function(rm) c(
      sprintf("      for (int j = 0; j < MV_KC_%d; ++j) loc_gb_%d[j] += obs[MV_X_OD_%d + j] * dmu[%d] * dx_b_%d[j];",
              rm$r, rm$r, rm$r, rm$r - 1L, rm$r),
      sprintf("      loc_gi[%d] += dmu[%d] * dx_i_%d;", rm$r - 1L, rm$r - 1L, rm$r),
      sprintf("      loc_gs[%d] += dsig[%d] * dx_sig[%d];", rm$r - 1L, rm$r - 1L, rm$r - 1L)
    ))),
    "    }",
    "    lp += block_reduce_sum(loc_lp, s_red);",
    "    if (tid == 0) {",
    "      for (int d = 0; d < D; ++d) grad[d] = g_prior[d];",
    unlist(lapply(rmeta, function(rm) c(
      sprintf("      for (int j = 0; j < MV_KC_%d; ++j) grad[OFF_MV_B_%d + j] += dlogj_b_%d[j];", rm$r, rm$r, rm$r),
      sprintf("      if (MV_HAS_I_%d) grad[OFF_MV_I_%d] += dlogj_i_%d;", rm$r, rm$r, rm$r),
      sprintf("      grad[OFF_MV_S_%d] += dlogj_sig[%d];", rm$r, rm$r - 1L),
      if (!is.null(rm$pn)) sprintf("      grad[OFF_MV_N_%d] += dlogj_n_%d;", rm$r, rm$r)
    ))),
    if (!is.null(p_nu)) "      grad[OFF_MV_NU] += dlogj_nu;",
    "    }",
    unlist(lapply(rmeta, function(rm) c(
      sprintf("    for (int j = 0; j < MV_KC_%d; ++j) { double rj = block_reduce_sum(loc_gb_%d[j], s_red); if (tid == 0) grad[OFF_MV_B_%d + j] += rj; }",
              rm$r, rm$r, rm$r),
      sprintf("    if (MV_HAS_I_%d) { double ri = block_reduce_sum(loc_gi[%d], s_red); if (tid == 0) grad[OFF_MV_I_%d] += ri; }",
              rm$r, rm$r - 1L, rm$r),
      sprintf("    { double rs = block_reduce_sum(loc_gs[%d], s_red); if (tid == 0) grad[OFF_MV_S_%d] += rs; }",
              rm$r - 1L, rm$r),
      if (!is.null(rm$pn))
        sprintf("    { double rn = block_reduce_sum(loc_gn_%d, s_red); if (tid == 0) grad[OFF_MV_N_%d] += rn; }", rm$r, rm$r)
    ))),
    if (has_rescor) c(
      "    {",
      sprintf("      double red_gL[%d]; for (int e = 0; e < MV_R * MV_R; ++e) red_gL[e] = 0.0;", R * R),
      "      for (int i = 0; i < MV_R; ++i) for (int j = 0; j <= i; ++j) red_gL[i * MV_R + j] = block_reduce_sum(loc_gL[i * MV_R + j], s_red);",
      "      if (tid == 0) brmscuda::recor::chol_corr_backward_K(MV_R, q + OFF_LRESCOR, Lres, red_gL, RESCOR_ETA, grad + OFF_LRESCOR);",
      "    }"
    ),
    if (!is.null(p_nu)) "    { double rnu = block_reduce_sum(loc_gnu, s_red); if (tid == 0) grad[OFF_MV_NU] += rnu; }",
    "    return lp;",
    "  }",
    "};",
    "",
    "}  // namespace brmscuda_model",
    "",
    sprintf("#endif  // BRMSCUDA_MODEL_%s_H_", toupper(h)),
    ""
  )
  paste(L, collapse = "\n")
}

# ---- Item 34: Non-linear (nl = TRUE) model_<hash>.cuh codegen ----------------
.brmscuda_codegen_nl_model_text <- function(ir) {
  h <- ir$structure_hash
  nl <- ir$nl
  D <- as.integer(ir$D)
  D_P <- max(D, 1L)
  P <- as.integer(nl$P)
  C_cov <- as.integer(nl$n_cov)
  C_P <- max(C_cov, 1L)
  M_ssa <- as.integer(nl$compiled$n_nodes)
  fam <- ir$family$name
  link <- ir$family$link
  has_wt <- isTRUE(ir$likelihood$has_weights)

  gpar <- ir$global
  has_s <- !is.null(gpar)
  gpar2 <- ir$global2
  has_s2 <- !is.null(gpar2)

  has_re <- !is.null(ir$re)
  re_T <- if (has_re) as.integer(ir$re$T) else 0L
  has_corr_re <- has_re && any(ir$re$corr_t)

  need_fam_hdr <- (fam %in% c("exponential", "geometric", "lognormal", "weibull",
                              "negbinomial", "negbinomial2", "beta", "student",
                              "skew_normal")) ||
    (fam == "gamma" && link != "log") ||
    (fam == "poisson" && link != "log")

  p_map <- stats::setNames(ir$params, vapply(ir$params, function(p) p$name, character(1)))

  pmeta <- lapply(seq_len(P), function(p) {
    np <- nl$nlpars[[p]]
    pb <- p_map[[paste0("b_", np$name)]]
    K_p <- as.integer(np$K)
    tb <- vapply(np$priors$b$descs, function(d) as.integer(d$type), integer(1))
    ab <- vapply(np$priors$b$descs, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    ab <- paste0("  ", ab, c(rep(",", K_p - 1L), ""))
    trb <- vapply(np$priors$b$descs, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    list(p = p, idx = p - 1L, np = np, pb = pb, K = K_p, tb = tb, ab = ab, trb = trb)
  })

  ps <- if (has_s) p_map[[gpar$name]] else NULL
  ds <- if (has_s) ir$priors[[gpar$name]] else NULL
  ps2 <- if (has_s2) p_map[[gpar2$name]] else NULL
  ds2 <- if (has_s2) ir$priors[[gpar2$name]] else NULL

  re_meta <- if (has_re) {
    lapply(seq_len(re_T), function(t) {
      M_t <- as.integer(ir$re[[sprintf("M_%d", t)]])
      N_t <- as.integer(ir$re[[sprintf("N_%d", t)]])
      is_corr <- isTRUE(ir$re$corr_t[t])
      p_sd <- p_map[[sprintf("sd_%d", t)]]
      p_z <- p_map[[sprintf("z_%d", t)]]
      p_L <- if (is_corr) p_map[[sprintf("L_%d", t)]] else NULL
      sd_pm <- ir$priors$sd[[t]]$per_m
      sd_tb <- vapply(sd_pm, function(d) as.integer(d$type), integer(1))
      sd_ab <- vapply(sd_pm, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      sd_ab <- paste0("  ", sd_ab, c(rep(",", M_t - 1L), ""))
      sd_trb <- vapply(sd_pm, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
      list(t = t, M = M_t, N = N_t, is_corr = is_corr,
           eta = if (is_corr) as.numeric(ir$re$corr_eta[t]) else 1.0,
           p_sd = p_sd, p_z = p_z, p_L = p_L,
           targets = as.integer(ir$re$nlpar_idx_t[[t]]),
           sd_tb = sd_tb, sd_ab = sd_ab, sd_trb = sd_trb)
    })
  } else list()

  lik_lines <- .brmscuda_lik_lines(ir)
  nl_cpp_fns <- .brmscuda_nl_emit_cpp(nl$compiled, P)

  L <- c(
    "// ============================================================================",
    "// Generated by brmscuda codegen (Item 34 nl = TRUE) -- DO NOT EDIT.",
    sprintf("// structure hash: %s | family=%s(%s) | P=%d C=%d D=%d",
            h, fam, link, P, C_cov, D),
    "// ============================================================================",
    "",
    sprintf("#ifndef BRMSCUDA_MODEL_%s_H_", toupper(h)),
    sprintf("#define BRMSCUDA_MODEL_%s_H_", toupper(h)),
    "",
    "#include \"brmscuda_engine.cuh\"",
    "#include \"brmscuda_nl.cuh\"",
    if (need_fam_hdr) "#include \"brmscuda_families.cuh\"",
    if (.brmscuda_needs_links_hdr(fam, link)) "#include \"brmscuda_links.cuh\"",
    if (has_re) "#include \"brmscuda_re.cuh\"",
    if (has_corr_re) "#include \"brmscuda_re_cor.cuh\"",
    "",
    "namespace brmscuda_model {",
    "",
    "using namespace brmscuda::engine;",
    "",
    sprintf("constexpr int D = %d;", D),
    "constexpr int KC = 0;",
    "constexpr int K = 0;",
    sprintf("constexpr int NL_P = %d;", P),
    sprintf("constexpr int NL_C = %d;", C_cov),
    sprintf("constexpr int NL_M = %d;", M_ssa),
    if (C_cov > 0L)
      sprintf("__device__ int NL_COV_OD[%d] = { %s };",
              C_cov, paste(as.integer(nl$cov_obs_d_cols), collapse = ", ")),
    unlist(lapply(pmeta, function(pm) c(
      sprintf("constexpr int NL_K_%d = %d;", pm$p, pm$K),
      sprintf("constexpr int NL_X_OD_%d = %d;", pm$p, as.integer(pm$np$x_obs_d_off)),
      sprintf("constexpr int OFF_NL_B_%d = %d;", pm$p, as.integer(pm$pb$q_offset)),
      sprintf("constexpr int NL_B_TR_%d = %d;", pm$p, as.integer(pm$np$b_transform)),
      sprintf("constexpr double NL_B_LB_%d = %s;", pm$p, .brmscuda_fmt_num(pm$np$b_lb)),
      sprintf("constexpr double NL_B_UB_%d = %s;", pm$p, .brmscuda_fmt_num(pm$np$b_ub)),
      sprintf("__device__ int PR_TYPE_NL_B_%d[%d] = { %s };", pm$p, pm$K, paste(pm$tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_NL_B_%d[%d][4] = {", pm$p, pm$K), pm$ab, "};",
      sprintf("__device__ double TRUNC_NL_B_%d[%d] = { %s };", pm$p, pm$K, paste(pm$trb, collapse = ", "))
    ))),
    if (has_s) c(
      sprintf("constexpr int OFF_G = %d;", as.integer(ps$q_offset)),
      sprintf("constexpr int G_TR = %d;", as.integer(ps$transform)),
      sprintf("constexpr double G_LB = %s;", .brmscuda_fmt_num(ps$lb)),
      sprintf("constexpr double G_UB = %s;", .brmscuda_fmt_num(ps$ub)),
      sprintf("constexpr int PR_TYPE_G = %d;", as.integer(ds$type)),
      sprintf("__device__ double PR_ARGS_G[4] = %s;", .brmscuda_fmt_args4(ds$args)),
      sprintf("constexpr double TRUNC_G = %s;", .brmscuda_fmt_num(ds$trunc))
    ),
    if (has_s2) c(
      sprintf("constexpr int OFF_G2 = %d;", as.integer(ps2$q_offset)),
      sprintf("constexpr int G2_TR = %d;", as.integer(ps2$transform)),
      sprintf("constexpr double G2_LB = %s;", .brmscuda_fmt_num(ps2$lb)),
      sprintf("constexpr double G2_UB = %s;", .brmscuda_fmt_num(ps2$ub)),
      sprintf("constexpr int PR_TYPE_G2 = %d;", as.integer(ds2$type)),
      sprintf("__device__ double PR_ARGS_G2[4] = %s;", .brmscuda_fmt_args4(ds2$args)),
      sprintf("constexpr double TRUNC_G2 = %s;", .brmscuda_fmt_num(ds2$trunc))
    ),
    if (has_re) unlist(lapply(re_meta, function(rm) c(
      sprintf("constexpr int RE_M_%d = %d;", rm$t, rm$M),
      sprintf("constexpr int RE_N_%d = %d;", rm$t, rm$N),
      sprintf("constexpr int OFF_SD_%d = %d;", rm$t, as.integer(rm$p_sd$q_offset)),
      sprintf("constexpr int OFF_Z_%d = %d;", rm$t, as.integer(rm$p_z$q_offset)),
      if (rm$is_corr) c(
        sprintf("constexpr int OFF_L_%d = %d;", rm$t, as.integer(rm$p_L$q_offset)),
        sprintf("constexpr double LKJ_ETA_%d = %s;", rm$t, .brmscuda_fmt_num(rm$eta))
      ),
      sprintf("__device__ int RE_NL_TGT_%d[%d] = { %s };", rm$t, rm$M, paste(rm$targets, collapse = ", ")),
      sprintf("__device__ int PR_TYPE_SD_%d[%d] = { %s };", rm$t, rm$M, paste(rm$sd_tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_SD_%d[%d][4] = {", rm$t, rm$M), rm$sd_ab, "};",
      sprintf("__device__ double TRUNC_SD_%d[%d] = { %s };", rm$t, rm$M, paste(rm$sd_trb, collapse = ", "))
    ))),
    "",
    "struct Model {",
    "  static constexpr int kD = D;",
    nl_cpp_fns,
    "",
    "  __device__ static double logp_grad(",
    "      const brmscuda::engine::EngineData& data, const double* q,",
    "      double* grad, double* s_red) {",
    "#ifdef __CUDA_ARCH__",
    "    const int tid = threadIdx.x;",
    "    const int nthreads = blockDim.x;",
    "#else",
    "    const int tid = 0;",
    "    const int nthreads = 1;",
    "#endif",
    "    double lp = 0.0;",
    sprintf("    double g_prior[%d];", D_P),
    "    for (int d = 0; d < D; ++d) g_prior[d] = 0.0;",
    unlist(lapply(pmeta, function(pm) c(
      sprintf("    double x_b_%d[%d], dx_b_%d[%d], dlogj_b_%d[%d];", pm$p, pm$K, pm$p, pm$K, pm$p, pm$K),
      sprintf("    for (int j = 0; j < NL_K_%d; ++j) {", pm$p),
      sprintf("      x_b_%d[j] = constrain_scalar(NL_B_TR_%d, q[OFF_NL_B_%d + j], NL_B_LB_%d, NL_B_UB_%d, &lp, &dx_b_%d[j], &dlogj_b_%d[j]);",
              pm$p, pm$p, pm$p, pm$p, pm$p, pm$p, pm$p),
      "      double dxj = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_NL_B_%d[j], x_b_%d[j], PR_ARGS_NL_B_%d[j], &dxj) + TRUNC_NL_B_%d[j];",
              pm$p, pm$p, pm$p, pm$p),
      sprintf("      g_prior[OFF_NL_B_%d + j] += dxj * dx_b_%d[j];", pm$p, pm$p),
      "    }"
    ))),
    if (has_s) c(
      "    double dx_g = 0.0, dlogj_g = 0.0;",
      "    double x_g = constrain_scalar(G_TR, q[OFF_G], G_LB, G_UB, &lp, &dx_g, &dlogj_g);",
      "    { double dxg = 0.0; lp += prior_lpdf(PR_TYPE_G, x_g, PR_ARGS_G, &dxg) + TRUNC_G; g_prior[OFF_G] += dxg * dx_g; }"
    ),
    if (has_s2) c(
      "    double dx_g2 = 0.0, dlogj_g2 = 0.0;",
      "    double x_g2 = constrain_scalar(G2_TR, q[OFF_G2], G2_LB, G2_UB, &lp, &dx_g2, &dlogj_g2);",
      "    { double dxg2 = 0.0; lp += prior_lpdf(PR_TYPE_G2, x_g2, PR_ARGS_G2, &dxg2) + TRUNC_G2; g_prior[OFF_G2] += dxg2 * dx_g2; }"
    ),
    if (has_re) unlist(lapply(re_meta, function(rm) c(
      sprintf("    double x_sd_%d[%d], dx_sd_%d[%d], dlogj_sd_%d[%d];", rm$t, rm$M, rm$t, rm$M, rm$t, rm$M),
      sprintf("    for (int m = 0; m < RE_M_%d; ++m) {", rm$t),
      sprintf("      x_sd_%d[m] = constrain_scalar(1, q[OFF_SD_%d + m], 0.0, 0.0, &lp, &dx_sd_%d[m], &dlogj_sd_%d[m]);",
              rm$t, rm$t, rm$t, rm$t),
      "      double dxs = 0.0;",
      sprintf("      lp += prior_lpdf(PR_TYPE_SD_%d[m], x_sd_%d[m], PR_ARGS_SD_%d[m], &dxs) + TRUNC_SD_%d[m];",
              rm$t, rm$t, rm$t, rm$t),
      sprintf("      g_prior[OFF_SD_%d + m] += dxs * dx_sd_%d[m];", rm$t, rm$t),
      "    }",
      sprintf("    const double* x_z_%d = q + OFF_Z_%d;", rm$t, rm$t),
      if (rm$is_corr) c(
        sprintf("    double L_re_%d[%d];", rm$t, rm$M * rm$M),
        sprintf("    brmscuda::recor::chol_corr_constrain_K(RE_M_%d, q + OFF_L_%d, L_re_%d, &lp);", rm$t, rm$t, rm$t),
        sprintf("    lp += brmscuda::recor::lkj_corr_cholesky_lpdf_K(RE_M_%d, L_re_%d, LKJ_ETA_%d);", rm$t, rm$t, rm$t)
      )
    ))),
    "",
    "    // Local thread accumulators",
    "    double loc_lp = 0.0;",
    unlist(lapply(pmeta, function(pm) c(
      sprintf("    double loc_gb_%d[%d]; for (int j = 0; j < NL_K_%d; ++j) loc_gb_%d[j] = 0.0;",
              pm$p, pm$K, pm$p, pm$p)
    ))),
    if (has_s) "    double loc_dg = 0.0;",
    if (has_s2) "    double loc_dg2 = 0.0;",
    if (has_re) unlist(lapply(re_meta, function(rm) c(
      sprintf("    double loc_gsd_%d[%d]; for (int m = 0; m < RE_M_%d; ++m) loc_gsd_%d[m] = 0.0;",
              rm$t, rm$M, rm$t, rm$t),
      sprintf("    double loc_gz_%d[%d]; for (int j = 0; j < RE_M_%d * RE_N_%d; ++j) loc_gz_%d[j] = 0.0;",
              rm$t, rm$M * rm$N, rm$t, rm$t, rm$t),
      if (rm$is_corr)
        sprintf("    double loc_gL_%d[%d]; for (int e = 0; e < RE_M_%d * RE_M_%d; ++e) loc_gL_%d[e] = 0.0;",
                rm$t, rm$M * rm$M, rm$t, rm$t, rm$t)
    ))),
    "",
    "    const int od_s = data.n_obs_d_cols;",
    "    for (int n = tid; n < data.N; n += nthreads) {",
    "      const double* od = data.obs_d + (size_t)n * od_s;",
    sprintf("      double nlp[%d];", P),
    unlist(lapply(pmeta, function(pm) c(
      sprintf("      { double a = 0.0; for (int j = 0; j < NL_K_%d; ++j) a += od[NL_X_OD_%d + j] * x_b_%d[j]; nlp[%d] = a; }",
              pm$p, pm$p, pm$p, pm$idx)
    ))),
    if (has_re) unlist(lapply(re_meta, function(rm) {
      if (rm$is_corr) {
        c(
          sprintf("      int re_j_%d = data.J_%d[n] - 1;", rm$t, rm$t),
          sprintf("      double re_acc_%d[%d];", rm$t, rm$M),
          sprintf("      for (int m = 0; m < RE_M_%d; ++m) {", rm$t),
          "        double a = 0.0;",
          sprintf("        for (int k = 0; k <= m; ++k) a += L_re_%d[m * RE_M_%d + k] * x_z_%d[re_j_%d * RE_M_%d + k];",
                  rm$t, rm$t, rm$t, rm$t, rm$t),
          sprintf("        re_acc_%d[m] = a;", rm$t),
          sprintf("        nlp[RE_NL_TGT_%d[m]] += x_sd_%d[m] * a * data.Z_%d[(size_t)m * data.N + n];",
                  rm$t, rm$t, rm$t),
          "      }"
        )
      } else {
        c(
          sprintf("      int re_j_%d = data.J_%d[n] - 1;", rm$t, rm$t),
          sprintf("      for (int m = 0; m < RE_M_%d; ++m) {", rm$t),
          sprintf("        nlp[RE_NL_TGT_%d[m]] += x_sd_%d[m] * x_z_%d[m * RE_N_%d + re_j_%d] * data.Z_%d[(size_t)m * data.N + n];",
                  rm$t, rm$t, rm$t, rm$t, rm$t, rm$t),
          "      }"
        )
      }
    })),
    sprintf("      double cov[%d];", C_P),
    if (C_cov > 0L)
      "      for (int c = 0; c < NL_C; ++c) cov[c] = od[NL_COV_OD[c]];"
    else
      "      cov[0] = 0.0;",
    sprintf("      double nl_v[%d];", M_ssa),
    "      double eta = 0.0;",
    "      if (!nl_forward(nlp, cov, eta, nl_v)) {",
    "        loc_lp = -kInf;",
    "        continue;",
    "      }",
    "      double ll = 0.0, deta = 0.0;",
    if (has_s) "      double dg = 0.0;",
    if (has_s2) "      double dg2 = 0.0;",
    lik_lines,
    "      if (!nl_is_finite(ll)) {",
    "        loc_lp = -kInf;",
    "        continue;",
    "      }",
    if (has_wt) c(
      "      double w_n = data.weights[n];",
      "      ll *= w_n; deta *= w_n;",
      if (has_s) "      dg *= w_n;",
      if (has_s2) "      dg2 *= w_n;"
    ),
    "      loc_lp += ll;",
    if (has_s) "      loc_dg += dg * dx_g;",
    if (has_s2) "      loc_dg2 += dg2 * dx_g2;",
    sprintf("      double dnlp[%d];", P),
    "      nl_backward(nl_v, deta, dnlp);",
    unlist(lapply(pmeta, function(pm) c(
      sprintf("      for (int j = 0; j < NL_K_%d; ++j) loc_gb_%d[j] += dnlp[%d] * od[NL_X_OD_%d + j] * dx_b_%d[j];",
              pm$p, pm$p, pm$idx, pm$p, pm$p)
    ))),
    if (has_re) unlist(lapply(re_meta, function(rm) {
      if (rm$is_corr) {
        c(
          sprintf("      for (int m = 0; m < RE_M_%d; ++m) {", rm$t),
          sprintf("        double dr = dnlp[RE_NL_TGT_%d[m]] * data.Z_%d[(size_t)m * data.N + n];", rm$t, rm$t),
          sprintf("        loc_gsd_%d[m] += dr * re_acc_%d[m] * dx_sd_%d[m];", rm$t, rm$t, rm$t),
          sprintf("        double drs = dr * x_sd_%d[m];", rm$t),
          "        for (int k = 0; k <= m; ++k) {",
          sprintf("          loc_gz_%d[re_j_%d * RE_M_%d + k] += drs * L_re_%d[m * RE_M_%d + k];",
                  rm$t, rm$t, rm$t, rm$t, rm$t),
          sprintf("          loc_gL_%d[m * RE_M_%d + k] += drs * x_z_%d[re_j_%d * RE_M_%d + k];",
                  rm$t, rm$t, rm$t, rm$t, rm$t),
          "        }",
          "      }"
        )
      } else {
        c(
          sprintf("      for (int m = 0; m < RE_M_%d; ++m) {", rm$t),
          sprintf("        double dr = dnlp[RE_NL_TGT_%d[m]] * data.Z_%d[(size_t)m * data.N + n];", rm$t, rm$t),
          sprintf("        loc_gsd_%d[m] += dr * x_z_%d[m * RE_N_%d + re_j_%d] * dx_sd_%d[m];",
                  rm$t, rm$t, rm$t, rm$t, rm$t),
          sprintf("        loc_gz_%d[m * RE_N_%d + re_j_%d] += dr * x_sd_%d[m];",
                  rm$t, rm$t, rm$t, rm$t),
          "      }"
        )
      }
    })),
    "    }",
    if (has_re) unlist(lapply(re_meta, function(rm) c(
      sprintf("    for (int j = tid; j < RE_M_%d * RE_N_%d; j += nthreads) {", rm$t, rm$t),
      "      double dz = 0.0;",
      sprintf("      loc_lp += brmscuda::re::std_normal_lpdf1(x_z_%d[j], &dz);", rm$t),
      sprintf("      loc_gz_%d[j] += dz;", rm$t),
      "    }"
    ))),
    "",
    "    lp += block_reduce_sum(loc_lp, s_red);",
    "    if (tid == 0) {",
    "      for (int d = 0; d < D; ++d) grad[d] = g_prior[d];",
    unlist(lapply(pmeta, function(pm)
      sprintf("      for (int j = 0; j < NL_K_%d; ++j) grad[OFF_NL_B_%d + j] += dlogj_b_%d[j];", pm$p, pm$p, pm$p))),
    if (has_s) "      grad[OFF_G] += dlogj_g;",
    if (has_s2) "      grad[OFF_G2] += dlogj_g2;",
    if (has_re) unlist(lapply(re_meta, function(rm)
      sprintf("      for (int m = 0; m < RE_M_%d; ++m) grad[OFF_SD_%d + m] += dlogj_sd_%d[m];", rm$t, rm$t, rm$t))),
    "    }",
    unlist(lapply(pmeta, function(pm)
      sprintf("    for (int j = 0; j < NL_K_%d; ++j) { double r = block_reduce_sum(loc_gb_%d[j], s_red); if (tid == 0) grad[OFF_NL_B_%d + j] += r; }",
              pm$p, pm$p, pm$p))),
    if (has_s) "    { double r = block_reduce_sum(loc_dg, s_red); if (tid == 0) grad[OFF_G] += r; }",
    if (has_s2) "    { double r = block_reduce_sum(loc_dg2, s_red); if (tid == 0) grad[OFF_G2] += r; }",
    if (has_re) unlist(lapply(re_meta, function(rm) c(
      sprintf("    for (int m = 0; m < RE_M_%d; ++m) { double r = block_reduce_sum(loc_gsd_%d[m], s_red); if (tid == 0) grad[OFF_SD_%d + m] += r; }",
              rm$t, rm$t, rm$t),
      sprintf("    for (int j = 0; j < RE_M_%d * RE_N_%d; ++j) { double r = block_reduce_sum(loc_gz_%d[j], s_red); if (tid == 0) grad[OFF_Z_%d + j] += r; }",
              rm$t, rm$t, rm$t, rm$t),
      if (rm$is_corr) c(
        "    {",
        sprintf("      double red_gL_%d[%d]; for (int e = 0; e < RE_M_%d * RE_M_%d; ++e) red_gL_%d[e] = 0.0;",
                rm$t, rm$M * rm$M, rm$t, rm$t, rm$t),
        sprintf("      for (int i = 0; i < RE_M_%d; ++i) for (int j = 0; j <= i; ++j) red_gL_%d[i * RE_M_%d + j] = block_reduce_sum(loc_gL_%d[i * RE_M_%d + j], s_red);",
                rm$t, rm$t, rm$t, rm$t, rm$t),
        sprintf("      if (tid == 0) brmscuda::recor::chol_corr_backward_K(RE_M_%d, q + OFF_L_%d, L_re_%d, red_gL_%d, LKJ_ETA_%d, grad + OFF_L_%d);",
                rm$t, rm$t, rm$t, rm$t, rm$t, rm$t),
        "    }"
      )
    ))),
    "    return lp;",
    "  }",
    "};",
    "",
    "}  // namespace brmscuda_model",
    "",
    sprintf("#endif  // BRMSCUDA_MODEL_%s_H_", toupper(h)),
    ""
  )
  paste(L, collapse = "\n")
}

# ---- Item 35: Finite mixture (mixture()) model_<hash>.cuh codegen ------------
.brmscuda_codegen_mixture_model_text <- function(ir) {
  h <- ir$structure_hash
  mx <- ir$mixture
  K_mix <- as.integer(mx$K)
  is_ordered <- isTRUE(mx$ordered)
  D <- as.integer(ir$D)
  D_P <- max(D, 1L)
  has_wt <- isTRUE(ir$likelihood$has_weights)
  p_map <- stats::setNames(ir$params, vapply(ir$params, function(p) p$name, character(1)))

  p_th <- p_map[["theta"]]
  p_ord <- if (is_ordered) p_map[["ordered_Intercept"]] else NULL

  cmeta <- lapply(seq_len(K_mix), function(k) {
    cp <- mx$comps[[k]]
    kc <- as.integer(cp$Kc)
    kc_p <- max(kc, 1L)
    pb <- if (kc > 0L) p_map[[paste0("b_", cp$dp_name)]] else NULL
    pi <- if (!is_ordered && isTRUE(cp$has_intercept)) p_map[[paste0("Intercept_", cp$dp_name)]] else NULL
    pg1 <- if (!is.null(cp$g1_name)) p_map[[cp$g1_name]] else NULL
    pg2 <- if (!is.null(cp$g2_name)) p_map[[cp$g2_name]] else NULL

    if (kc > 0L) {
      tb <- vapply(cp$priors$b$descs, function(d) as.integer(d$type), integer(1))
      ab <- vapply(cp$priors$b$descs, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
      ab <- paste0("  ", ab, c(rep(",", kc_p - 1L), ""))
      trb <- vapply(cp$priors$b$descs, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
    } else {
      tb <- 0L; ab <- "  { 0.0, 0.0, 0.0, 0.0 }"; trb <- "0.0"
    }
    di <- cp$priors$Intercept %||% list(type = 0L, args = c(0, 0, 0, 0), trunc = 0)
    dg1 <- cp$priors$g1 %||% list(type = 0L, args = c(0, 0, 0, 0), trunc = 0)
    dg2 <- cp$priors$g2 %||% list(type = 0L, args = c(0, 0, 0, 0), trunc = 0)

    # Synthetic minimal per-component IR for .brmscuda_lik_lines()
    ir_k <- list(
      family = list(name = cp$family, link = cp$link),
      global = cp$gpar1, global2 = cp$gpar2,
      cens_trunc = NULL, se = NULL, mi = NULL, rate = NULL,
      dpar1 = NULL, dpar2 = NULL
    )
    lik_k <- .brmscuda_lik_lines(ir_k)
    list(k = k, idx = k - 1L, cp = cp, kc = kc, kc_p = kc_p,
         pb = pb, pi = pi, pg1 = pg1, pg2 = pg2,
         tb = tb, ab = ab, trb = trb, di = di, dg1 = dg1, dg2 = dg2,
         lik_k = lik_k)
  })

  con_str <- paste(vapply(mx$con_theta, .brmscuda_fmt_num, character(1)), collapse = ", ")

  L <- c(
    "// ============================================================================",
    "// Generated by brmscuda codegen (Item 35 mixture) -- DO NOT EDIT.",
    sprintf("// structure hash: %s | mixture K=%d ordered=%d | D=%d",
            h, K_mix, as.integer(is_ordered), D),
    "// ============================================================================",
    "",
    sprintf("#ifndef BRMSCUDA_MODEL_%s_H_", toupper(h)),
    sprintf("#define BRMSCUDA_MODEL_%s_H_", toupper(h)),
    "",
    "#include \"brmscuda_engine.cuh\"",
    "#include \"brmscuda_mixture.cuh\"",
    if (any(vapply(mx$comps, function(cp) .brmscuda_needs_links_hdr(cp$family, cp$link), logical(1))))
      "#include \"brmscuda_links.cuh\"",
    "",
    "namespace brmscuda_model {",
    "",
    "using namespace brmscuda::engine;",
    "",
    sprintf("constexpr int D = %d;", D),
    "constexpr int KC = 0;",
    "constexpr int K = 0;",
    sprintf("constexpr int MIX_K = %d;", K_mix),
    sprintf("constexpr bool MIX_ORDERED = %s;", if (is_ordered) "true" else "false"),
    sprintf("constexpr int OFF_THETA = %d;", as.integer(p_th$q_offset)),
    sprintf("__device__ double CON_THETA[%d] = { %s };", K_mix, con_str),
    if (is_ordered) sprintf("constexpr int OFF_ORD_INT = %d;", as.integer(p_ord$q_offset)),
    unlist(lapply(cmeta, function(cm) c(
      sprintf("constexpr int MIX_KC_%d = %d;", cm$k, cm$kc),
      sprintf("constexpr int MIX_X_OD_%d = %d;", cm$k, as.integer(cm$cp$x_obs_d_off)),
      sprintf("constexpr int OFF_MIX_B_%d = %d;", cm$k, if (!is.null(cm$pb)) as.integer(cm$pb$q_offset) else 0L),
      sprintf("constexpr int MIX_B_TR_%d = %d;", cm$k, as.integer(cm$cp$b_transform)),
      sprintf("constexpr double MIX_B_LB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$cp$b_lb)),
      sprintf("constexpr double MIX_B_UB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$cp$b_ub)),
      sprintf("__device__ int PR_TYPE_MIX_B_%d[%d] = { %s };", cm$k, cm$kc_p, paste(cm$tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_MIX_B_%d[%d][4] = {", cm$k, cm$kc_p), cm$ab, "};",
      sprintf("__device__ double TRUNC_MIX_B_%d[%d] = { %s };", cm$k, cm$kc_p, paste(cm$trb, collapse = ", ")),
      sprintf("constexpr bool MIX_HAS_I_%d = %s;", cm$k, if (isTRUE(cm$cp$has_intercept)) "true" else "false"),
      if (!is.null(cm$pi)) c(
        sprintf("constexpr int OFF_MIX_I_%d = %d;", cm$k, as.integer(cm$pi$q_offset)),
        sprintf("constexpr int MIX_I_TR_%d = %d;", cm$k, as.integer(cm$cp$i_transform)),
        sprintf("constexpr double MIX_I_LB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$cp$i_lb)),
        sprintf("constexpr double MIX_I_UB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$cp$i_ub))
      ),
      sprintf("constexpr int PR_TYPE_MIX_I_%d = %d;", cm$k, as.integer(cm$di$type)),
      sprintf("__device__ double PR_ARGS_MIX_I_%d[4] = %s;", cm$k, .brmscuda_fmt_args4(cm$di$args)),
      sprintf("constexpr double TRUNC_MIX_I_%d = %s;", cm$k, .brmscuda_fmt_num(cm$di$trunc)),
      if (!is.null(cm$pg1)) c(
        sprintf("constexpr int OFF_MIX_G1_%d = %d;", cm$k, as.integer(cm$pg1$q_offset)),
        sprintf("constexpr int MIX_G1_TR_%d = %d;", cm$k, as.integer(cm$pg1$transform)),
        sprintf("constexpr double MIX_G1_LB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$pg1$lb)),
        sprintf("constexpr double MIX_G1_UB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$pg1$ub)),
        sprintf("constexpr int PR_TYPE_MIX_G1_%d = %d;", cm$k, as.integer(cm$dg1$type)),
        sprintf("__device__ double PR_ARGS_MIX_G1_%d[4] = %s;", cm$k, .brmscuda_fmt_args4(cm$dg1$args)),
        sprintf("constexpr double TRUNC_MIX_G1_%d = %s;", cm$k, .brmscuda_fmt_num(cm$dg1$trunc))
      ),
      if (!is.null(cm$pg2)) c(
        sprintf("constexpr int OFF_MIX_G2_%d = %d;", cm$k, as.integer(cm$pg2$q_offset)),
        sprintf("constexpr int MIX_G2_TR_%d = %d;", cm$k, as.integer(cm$pg2$transform)),
        sprintf("constexpr double MIX_G2_LB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$pg2$lb)),
        sprintf("constexpr double MIX_G2_UB_%d = %s;", cm$k, .brmscuda_fmt_num(cm$pg2$ub)),
        sprintf("constexpr int PR_TYPE_MIX_G2_%d = %d;", cm$k, as.integer(cm$dg2$type)),
        sprintf("__device__ double PR_ARGS_MIX_G2_%d[4] = %s;", cm$k, .brmscuda_fmt_args4(cm$dg2$args)),
        sprintf("constexpr double TRUNC_MIX_G2_%d = %s;", cm$k, .brmscuda_fmt_num(cm$dg2$trunc))
      )
    ))),
    "",
    "struct Model {",
    "  static constexpr int kD = D;",
    "  __device__ static double logp_grad(",
    "      const brmscuda::engine::EngineData& data, const double* q,",
    "      double* grad, double* s_red) {",
    "#ifdef __CUDA_ARCH__",
    "    const int tid = threadIdx.x;",
    "    const int nthreads = blockDim.x;",
    "#else",
    "    const int tid = 0;",
    "    const int nthreads = 1;",
    "#endif",
    "    double lp = 0.0;",
    sprintf("    double g_prior[%d];", D_P),
    "    for (int d = 0; d < D; ++d) g_prior[d] = 0.0;",
    "",
    "    // Simplex theta + Dirichlet prior (singularity-free ILR)",
    sprintf("    double theta[%d], log_theta[%d];", K_mix, K_mix),
    "    {",
    "      double lp_th_jac = 0.0;",
    "      brmscuda::special::simplex_constrain(MIX_K, q + OFF_THETA, theta, log_theta, &lp_th_jac);",
    "      lp += lp_th_jac;",
    "      lp += brmscuda::special::dirichlet_lpdf_and_qgrad(MIX_K, theta, log_theta, CON_THETA, g_prior + OFF_THETA);",
    "    }",
    "",
    if (is_ordered) c(
      sprintf("    double x_int[%d], g_int_prior[%d];", K_mix, K_mix),
      "    {",
      "      double lp_oj = 0.0;",
      "      brmscuda::ordinal::ordered_constrain(MIX_K, q + OFF_ORD_INT, x_int, &lp_oj);",
      "      lp += lp_oj;",
      "    }",
      sprintf("    for (int k = 0; k < %d; ++k) g_int_prior[k] = 0.0;", K_mix)
    ) else c(
      sprintf("    double x_int[%d], dx_int[%d], dlogj_int[%d];", K_mix, K_mix, K_mix),
      sprintf("    for (int k = 0; k < %d; ++k) { x_int[k] = 0.0; dx_int[k] = 0.0; dlogj_int[k] = 0.0; }", K_mix)
    ),
    unlist(lapply(cmeta, function(cm) c(
      if (cm$kc > 0L) c(
        sprintf("    double x_b_%d[%d], dx_b_%d[%d], dlogj_b_%d[%d];", cm$k, cm$kc_p, cm$k, cm$kc_p, cm$k, cm$kc_p),
        sprintf("    for (int j = 0; j < MIX_KC_%d; ++j) {", cm$k),
        sprintf("      x_b_%d[j] = constrain_scalar(MIX_B_TR_%d, q[OFF_MIX_B_%d + j], MIX_B_LB_%d, MIX_B_UB_%d, &lp, &dx_b_%d[j], &dlogj_b_%d[j]);",
                cm$k, cm$k, cm$k, cm$k, cm$k, cm$k, cm$k),
        "      double dxj = 0.0;",
        sprintf("      lp += prior_lpdf(PR_TYPE_MIX_B_%d[j], x_b_%d[j], PR_ARGS_MIX_B_%d[j], &dxj) + TRUNC_MIX_B_%d[j];",
                cm$k, cm$k, cm$k, cm$k),
        sprintf("      g_prior[OFF_MIX_B_%d + j] += dxj * dx_b_%d[j];", cm$k, cm$k),
        "    }"
      ),
      if (is_ordered) c(
        sprintf("    { double dxi = 0.0; lp += prior_lpdf(PR_TYPE_MIX_I_%d, x_int[%d], PR_ARGS_MIX_I_%d, &dxi) + TRUNC_MIX_I_%d; g_int_prior[%d] = dxi; }",
                cm$k, cm$idx, cm$k, cm$k, cm$idx)
      ) else if (!is.null(cm$pi)) c(
        sprintf("    x_int[%d] = constrain_scalar(MIX_I_TR_%d, q[OFF_MIX_I_%d], MIX_I_LB_%d, MIX_I_UB_%d, &lp, &dx_int[%d], &dlogj_int[%d]);",
                cm$idx, cm$k, cm$k, cm$k, cm$k, cm$idx, cm$idx),
        sprintf("    { double dxi = 0.0; lp += prior_lpdf(PR_TYPE_MIX_I_%d, x_int[%d], PR_ARGS_MIX_I_%d, &dxi) + TRUNC_MIX_I_%d; g_prior[OFF_MIX_I_%d] += dxi * dx_int[%d]; }",
                cm$k, cm$idx, cm$k, cm$k, cm$k, cm$idx)
      ),
      if (!is.null(cm$pg1)) c(
        sprintf("    double dx_g1_%d = 0.0, dlogj_g1_%d = 0.0;", cm$k, cm$k),
        sprintf("    double x_g1_%d = constrain_scalar(MIX_G1_TR_%d, q[OFF_MIX_G1_%d], MIX_G1_LB_%d, MIX_G1_UB_%d, &lp, &dx_g1_%d, &dlogj_g1_%d);",
                cm$k, cm$k, cm$k, cm$k, cm$k, cm$k, cm$k),
        sprintf("    { double dxg = 0.0; lp += prior_lpdf(PR_TYPE_MIX_G1_%d, x_g1_%d, PR_ARGS_MIX_G1_%d, &dxg) + TRUNC_MIX_G1_%d; g_prior[OFF_MIX_G1_%d] += dxg * dx_g1_%d; }",
                cm$k, cm$k, cm$k, cm$k, cm$k, cm$k)
      ),
      if (!is.null(cm$pg2)) c(
        sprintf("    double dx_g2_%d = 0.0, dlogj_g2_%d = 0.0;", cm$k, cm$k),
        sprintf("    double x_g2_%d = constrain_scalar(MIX_G2_TR_%d, q[OFF_MIX_G2_%d], MIX_G2_LB_%d, MIX_G2_UB_%d, &lp, &dx_g2_%d, &dlogj_g2_%d);",
                cm$k, cm$k, cm$k, cm$k, cm$k, cm$k, cm$k),
        sprintf("    { double dxg = 0.0; lp += prior_lpdf(PR_TYPE_MIX_G2_%d, x_g2_%d, PR_ARGS_MIX_G2_%d, &dxg) + TRUNC_MIX_G2_%d; g_prior[OFF_MIX_G2_%d] += dxg * dx_g2_%d; }",
                cm$k, cm$k, cm$k, cm$k, cm$k, cm$k)
      )
    ))),
    "",
    "    // Local thread accumulators",
    "    double loc_lp = 0.0;",
    sprintf("    double loc_W[%d]; for (int k = 0; k < %d; ++k) loc_W[k] = 0.0;", K_mix, K_mix),
    sprintf("    double loc_gi[%d]; for (int k = 0; k < %d; ++k) loc_gi[k] = 0.0;", K_mix, K_mix),
    unlist(lapply(cmeta, function(cm) c(
      if (cm$kc > 0L) sprintf("    double loc_gb_%d[%d]; for (int j = 0; j < MIX_KC_%d; ++j) loc_gb_%d[j] = 0.0;",
                              cm$k, cm$kc_p, cm$k, cm$k),
      if (!is.null(cm$pg1)) sprintf("    double loc_dg1_%d = 0.0;", cm$k),
      if (!is.null(cm$pg2)) sprintf("    double loc_dg2_%d = 0.0;", cm$k)
    ))),
    "",
    "    const int od_s = data.n_obs_d_cols;",
    "    for (int n = tid; n < data.N; n += nthreads) {",
    "      const double* od = (od_s > 0) ? (data.obs_d + (size_t)n * od_s) : nullptr;",
    sprintf("      double ps[%d], deta_c[%d], dg1_c[%d], dg2_c[%d];", K_mix, K_mix, K_mix, K_mix),
    unlist(lapply(cmeta, function(cm) c(
      "      {",
      sprintf("        double eta = MIX_HAS_I_%d ? x_int[%d] : 0.0;", cm$k, cm$idx),
      if (cm$kc > 0L)
        sprintf("        for (int j = 0; j < MIX_KC_%d; ++j) eta += od[MIX_X_OD_%d + j] * x_b_%d[j];",
                cm$k, cm$k, cm$k),
      if (!is.null(cm$pg1)) sprintf("        double x_g = x_g1_%d;", cm$k),
      if (!is.null(cm$pg2)) sprintf("        double x_g2 = x_g2_%d;", cm$k),
      "        double ll = 0.0, deta = 0.0, dg = 0.0, dg2 = 0.0;",
      "        (void)dg; (void)dg2;",
      cm$lik_k,
      sprintf("        ps[%d] = log_theta[%d] + ll;", cm$idx, cm$idx),
      sprintf("        deta_c[%d] = deta; dg1_c[%d] = dg; dg2_c[%d] = dg2;", cm$idx, cm$idx, cm$idx),
      "      }"
    ))),
    sprintf("      double resp[%d];", K_mix),
    "      double lse = brmscuda::mixture::log_sum_exp_resp(MIX_K, ps, resp);",
    "      if (!brmscuda::mixture::mix_isfinite(lse)) { loc_lp = -kInf; continue; }",
    if (has_wt) "      double w_n = data.weights[n];" else "      double w_n = 1.0;",
    "      loc_lp += w_n * lse;",
    sprintf("      for (int k = 0; k < %d; ++k) loc_W[k] += w_n * resp[k];", K_mix),
    unlist(lapply(cmeta, function(cm) c(
      sprintf("      { double wk = w_n * resp[%d]; double dk = wk * deta_c[%d];", cm$idx, cm$idx),
      if (is_ordered) sprintf("        loc_gi[%d] += dk;", cm$idx)
      else if (!is.null(cm$pi)) sprintf("        loc_gi[%d] += dk * dx_int[%d];", cm$idx, cm$idx),
      if (cm$kc > 0L)
        sprintf("        for (int j = 0; j < MIX_KC_%d; ++j) loc_gb_%d[j] += dk * od[MIX_X_OD_%d + j] * dx_b_%d[j];",
                cm$k, cm$k, cm$k, cm$k),
      if (!is.null(cm$pg1)) sprintf("        loc_dg1_%d += wk * dg1_c[%d] * dx_g1_%d;", cm$k, cm$idx, cm$k),
      if (!is.null(cm$pg2)) sprintf("        loc_dg2_%d += wk * dg2_c[%d] * dx_g2_%d;", cm$k, cm$idx, cm$k),
      "      }"
    ))),
    "    }",
    "",
    "    lp += block_reduce_sum(loc_lp, s_red);",
    "    if (tid == 0) {",
    "      for (int d = 0; d < D; ++d) grad[d] = g_prior[d];",
    unlist(lapply(cmeta, function(cm) c(
      if (cm$kc > 0L) sprintf("      for (int j = 0; j < MIX_KC_%d; ++j) grad[OFF_MIX_B_%d + j] += dlogj_b_%d[j];", cm$k, cm$k, cm$k),
      if (!is_ordered && !is.null(cm$pi)) sprintf("      grad[OFF_MIX_I_%d] += dlogj_int[%d];", cm$k, cm$idx),
      if (!is.null(cm$pg1)) sprintf("      grad[OFF_MIX_G1_%d] += dlogj_g1_%d;", cm$k, cm$k),
      if (!is.null(cm$pg2)) sprintf("      grad[OFF_MIX_G2_%d] += dlogj_g2_%d;", cm$k, cm$k)
    ))),
    "    }",
    "    {",
    sprintf("      double W_red[%d];", K_mix),
    sprintf("      for (int k = 0; k < %d; ++k) W_red[k] = block_reduce_sum(loc_W[k], s_red);", K_mix),
    "      if (tid == 0) brmscuda::mixture::theta_logw_qgrad(MIX_K, theta, W_red, grad + OFF_THETA);",
    "    }",
    if (is_ordered) c(
      "    {",
      sprintf("      double g_ord[%d];", K_mix),
      sprintf("      for (int k = 0; k < %d; ++k) g_ord[k] = g_int_prior[k] + block_reduce_sum(loc_gi[k], s_red);", K_mix),
      "      if (tid == 0) brmscuda::ordinal::ordered_backward_qgrad(MIX_K, q + OFF_ORD_INT, g_ord, grad + OFF_ORD_INT);",
      "    }"
    ) else unlist(lapply(cmeta, function(cm)
      if (!is.null(cm$pi))
        sprintf("    { double r = block_reduce_sum(loc_gi[%d], s_red); if (tid == 0) grad[OFF_MIX_I_%d] += r; }", cm$idx, cm$k)
    )),
    unlist(lapply(cmeta, function(cm) c(
      if (cm$kc > 0L)
        sprintf("    for (int j = 0; j < MIX_KC_%d; ++j) { double r = block_reduce_sum(loc_gb_%d[j], s_red); if (tid == 0) grad[OFF_MIX_B_%d + j] += r; }",
                cm$k, cm$k, cm$k),
      if (!is.null(cm$pg1))
        sprintf("    { double r = block_reduce_sum(loc_dg1_%d, s_red); if (tid == 0) grad[OFF_MIX_G1_%d] += r; }", cm$k, cm$k),
      if (!is.null(cm$pg2))
        sprintf("    { double r = block_reduce_sum(loc_dg2_%d, s_red); if (tid == 0) grad[OFF_MIX_G2_%d] += r; }", cm$k, cm$k)
    ))),
    "    return lp;",
    "  }",
    "};",
    "",
    "}  // namespace brmscuda_model",
    "",
    sprintf("#endif  // BRMSCUDA_MODEL_%s_H_", toupper(h)),
    ""
  )
  paste(L, collapse = "\n")
}

# ---- Item 36: AR / MA / ARMA model_<hash>.cuh codegen -----------------------
.brmscuda_codegen_arma_model_text <- function(ir) {
  h <- ir$structure_hash
  ar <- ir$arma
  Kar <- as.integer(ar$Kar)
  Kma <- as.integer(ar$Kma)
  max_lag <- as.integer(ar$max_lag)
  D <- as.integer(ir$D)
  D_P <- max(D, 1L)
  KC <- as.integer(ir$Kc)
  KC_P <- max(KC, 1L)
  has_i <- isTRUE(ir$has_intercept)
  has_off <- isTRUE(ir$likelihood$has_offsets)
  has_wt <- isTRUE(ir$likelihood$has_weights)
  gpar <- ir$global
  has_s <- !is.null(gpar)
  gpar2 <- ir$global2
  has_s2 <- !is.null(gpar2)

  p_map <- stats::setNames(ir$params, vapply(ir$params, function(p) p$name, character(1)))
  pb <- if (KC > 0L) p_map[["b"]] else NULL
  pi_ <- if (has_i) p_map[["Intercept"]] else NULL
  par_p <- if (Kar > 0L) p_map[["ar"]] else NULL
  pma_p <- if (Kma > 0L) p_map[["ma"]] else NULL
  ps <- if (has_s) p_map[[gpar$name]] else NULL
  ps2 <- if (has_s2) p_map[[gpar2$name]] else NULL

  D_MU <- KC + (if (has_i) 1L else 0L) + Kar + Kma
  slot_I <- KC
  slot_AR <- KC + (if (has_i) 1L else 0L)
  slot_MA <- slot_AR + Kar

  if (KC > 0L) {
    tb <- vapply(ir$priors$b$descs, function(d) as.integer(d$type), integer(1))
    ab <- vapply(ir$priors$b$descs, function(d) paste(.brmscuda_fmt_args4(d$args), collapse = ""), character(1))
    ab <- paste0("  ", ab, c(rep(",", KC_P - 1L), ""))
    trb <- vapply(ir$priors$b$descs, function(d) .brmscuda_fmt_num(as.numeric(d$trunc)), character(1))
  } else {
    tb <- 0L; ab <- "  { 0.0, 0.0, 0.0, 0.0 }"; trb <- "0.0"
  }
  di <- ir$priors$Intercept %||% list(type = 0L, args = c(0, 0, 0, 0), trunc = 0)
  dar <- ar$ar_prior %||% list(type = 0L, args = c(0, 0, 0, 0), trunc = 0)
  dma <- ar$ma_prior %||% list(type = 0L, args = c(0, 0, 0, 0), trunc = 0)
  ds <- if (has_s) ir$priors[[gpar$name]] else NULL
  ds2 <- if (has_s2) ir$priors[[gpar2$name]] else NULL

  lik_lines <- .brmscuda_lik_lines(ir)

  L <- c(
    "// ============================================================================",
    "// Generated by brmscuda codegen (Item 36 AR/MA/ARMA) -- DO NOT EDIT.",
    sprintf("// structure hash: %s | family=%s | Kar=%d Kma=%d D=%d",
            h, ir$family$name, Kar, Kma, D),
    "// ============================================================================",
    "",
    sprintf("#ifndef BRMSCUDA_MODEL_%s_H_", toupper(h)),
    sprintf("#define BRMSCUDA_MODEL_%s_H_", toupper(h)),
    "",
    "#include \"brmscuda_engine.cuh\"",
    "#include \"brmscuda_autocor.cuh\"",
    "",
    "namespace brmscuda_model {",
    "",
    "using namespace brmscuda::engine;",
    "",
    sprintf("constexpr int D = %d;", D),
    sprintf("constexpr int KC = %d;", KC),
    sprintf("constexpr int K = %d;", as.integer(ir$K)),
    sprintf("constexpr int KAR = %d;", Kar),
    sprintf("constexpr int KMA = %d;", Kma),
    sprintf("constexpr int MAX_LAG = %d;", max_lag),
    sprintf("constexpr int D_MU = %d;", D_MU),
    sprintf("constexpr int SLOT_I = %d;", slot_I),
    sprintf("constexpr int SLOT_AR = %d;", slot_AR),
    sprintf("constexpr int SLOT_MA = %d;", slot_MA),
    sprintf("constexpr bool HAS_I = %s;", if (has_i) "true" else "false"),
    if (KC > 0L) c(
      sprintf("constexpr int OFF_B = %d;", as.integer(pb$q_offset)),
      sprintf("constexpr int B_TR = %d;", as.integer(pb$transform)),
      sprintf("constexpr double B_LB = %s;", .brmscuda_fmt_num(pb$lb)),
      sprintf("constexpr double B_UB = %s;", .brmscuda_fmt_num(pb$ub)),
      sprintf("__device__ int PR_TYPE_B[%d] = { %s };", KC_P, paste(tb, collapse = ", ")),
      sprintf("__device__ double PR_ARGS_B[%d][4] = {", KC_P), ab, "};",
      sprintf("__device__ double TRUNC_B[%d] = { %s };", KC_P, paste(trb, collapse = ", "))
    ),
    if (has_i) c(
      sprintf("constexpr int OFF_I = %d;", as.integer(pi_$q_offset)),
      sprintf("constexpr int I_TR = %d;", as.integer(pi_$transform)),
      sprintf("constexpr double I_LB = %s;", .brmscuda_fmt_num(pi_$lb)),
      sprintf("constexpr double I_UB = %s;", .brmscuda_fmt_num(pi_$ub)),
      sprintf("constexpr int PR_TYPE_I = %d;", as.integer(di$type)),
      sprintf("__device__ double PR_ARGS_I[4] = %s;", .brmscuda_fmt_args4(di$args)),
      sprintf("constexpr double TRUNC_I = %s;", .brmscuda_fmt_num(di$trunc))
    ),
    if (Kar > 0L) c(
      sprintf("constexpr int OFF_AR = %d;", as.integer(par_p$q_offset)),
      sprintf("constexpr int AR_TR = %d;", as.integer(par_p$transform)),
      sprintf("constexpr double AR_LB = %s;", .brmscuda_fmt_num(par_p$lb)),
      sprintf("constexpr double AR_UB = %s;", .brmscuda_fmt_num(par_p$ub)),
      sprintf("constexpr int PR_TYPE_AR = %d;", as.integer(dar$type)),
      sprintf("__device__ double PR_ARGS_AR[4] = %s;", .brmscuda_fmt_args4(dar$args)),
      sprintf("constexpr double TRUNC_AR = %s;", .brmscuda_fmt_num(dar$trunc))
    ),
    if (Kma > 0L) c(
      sprintf("constexpr int OFF_MA = %d;", as.integer(pma_p$q_offset)),
      sprintf("constexpr int MA_TR = %d;", as.integer(pma_p$transform)),
      sprintf("constexpr double MA_LB = %s;", .brmscuda_fmt_num(pma_p$lb)),
      sprintf("constexpr double MA_UB = %s;", .brmscuda_fmt_num(pma_p$ub)),
      sprintf("constexpr int PR_TYPE_MA = %d;", as.integer(dma$type)),
      sprintf("__device__ double PR_ARGS_MA[4] = %s;", .brmscuda_fmt_args4(dma$args)),
      sprintf("constexpr double TRUNC_MA = %s;", .brmscuda_fmt_num(dma$trunc))
    ),
    if (has_s) c(
      sprintf("constexpr int OFF_G = %d;", as.integer(ps$q_offset)),
      sprintf("constexpr int G_TR = %d;", as.integer(ps$transform)),
      sprintf("constexpr double G_LB = %s;", .brmscuda_fmt_num(ps$lb)),
      sprintf("constexpr double G_UB = %s;", .brmscuda_fmt_num(ps$ub)),
      sprintf("constexpr int PR_TYPE_G = %d;", as.integer(ds$type)),
      sprintf("__device__ double PR_ARGS_G[4] = %s;", .brmscuda_fmt_args4(ds$args)),
      sprintf("constexpr double TRUNC_G = %s;", .brmscuda_fmt_num(ds$trunc))
    ),
    if (has_s2) c(
      sprintf("constexpr int OFF_G2 = %d;", as.integer(ps2$q_offset)),
      sprintf("constexpr int G2_TR = %d;", as.integer(ps2$transform)),
      sprintf("constexpr double G2_LB = %s;", .brmscuda_fmt_num(ps2$lb)),
      sprintf("constexpr double G2_UB = %s;", .brmscuda_fmt_num(ps2$ub)),
      sprintf("constexpr int PR_TYPE_G2 = %d;", as.integer(ds2$type)),
      sprintf("__device__ double PR_ARGS_G2[4] = %s;", .brmscuda_fmt_args4(ds2$args)),
      sprintf("constexpr double TRUNC_G2 = %s;", .brmscuda_fmt_num(ds2$trunc))
    ),
    "",
    "struct Model {",
    "  static constexpr int kD = D;",
    "  __device__ static double logp_grad(",
    "      const brmscuda::engine::EngineData& data, const double* q,",
    "      double* grad, double* s_red) {",
    "#ifdef __CUDA_ARCH__",
    "    const int tid = threadIdx.x;",
    "#else",
    "    const int tid = 0;",
    "#endif",
    "    double loc_lp = 0.0;",
    "    if (tid == 0) {",
    "      double lp = 0.0;",
    "      for (int d = 0; d < D; ++d) grad[d] = 0.0;",
    if (KC > 0L) c(
      sprintf("      double x_b[%d], dx_b[%d], dlogj_b[%d];", KC_P, KC_P, KC_P),
      "      for (int j = 0; j < KC; ++j) {",
      "        x_b[j] = constrain_scalar(B_TR, q[OFF_B + j], B_LB, B_UB, &lp, &dx_b[j], &dlogj_b[j]);",
      "        double dxj = 0.0;",
      "        lp += prior_lpdf(PR_TYPE_B[j], x_b[j], PR_ARGS_B[j], &dxj) + TRUNC_B[j];",
      "        grad[OFF_B + j] += dxj * dx_b[j] + dlogj_b[j];",
      "      }"
    ),
    if (has_i) c(
      "      double dx_i = 0.0, dlogj_i = 0.0;",
      "      double x_i = constrain_scalar(I_TR, q[OFF_I], I_LB, I_UB, &lp, &dx_i, &dlogj_i);",
      "      { double dxi = 0.0; lp += prior_lpdf(PR_TYPE_I, x_i, PR_ARGS_I, &dxi) + TRUNC_I; grad[OFF_I] += dxi * dx_i + dlogj_i; }"
    ),
    if (Kar > 0L) c(
      sprintf("      double x_ar[%d], dx_ar[%d], dlogj_ar[%d];", Kar, Kar, Kar),
      "      for (int i = 0; i < KAR; ++i) {",
      "        x_ar[i] = constrain_scalar(AR_TR, q[OFF_AR + i], AR_LB, AR_UB, &lp, &dx_ar[i], &dlogj_ar[i]);",
      "        double dxa = 0.0;",
      "        lp += prior_lpdf(PR_TYPE_AR, x_ar[i], PR_ARGS_AR, &dxa) + TRUNC_AR;",
      "        grad[OFF_AR + i] += dxa * dx_ar[i] + dlogj_ar[i];",
      "      }"
    ),
    if (Kma > 0L) c(
      sprintf("      double x_ma[%d], dx_ma[%d], dlogj_ma[%d];", Kma, Kma, Kma),
      "      for (int i = 0; i < KMA; ++i) {",
      "        x_ma[i] = constrain_scalar(MA_TR, q[OFF_MA + i], MA_LB, MA_UB, &lp, &dx_ma[i], &dlogj_ma[i]);",
      "        double dxm = 0.0;",
      "        lp += prior_lpdf(PR_TYPE_MA, x_ma[i], PR_ARGS_MA, &dxm) + TRUNC_MA;",
      "        grad[OFF_MA + i] += dxm * dx_ma[i] + dlogj_ma[i];",
      "      }"
    ),
    if (has_s) c(
      "      double dx_g = 0.0, dlogj_g = 0.0;",
      "      double x_g = constrain_scalar(G_TR, q[OFF_G], G_LB, G_UB, &lp, &dx_g, &dlogj_g);",
      "      { double dxg = 0.0; lp += prior_lpdf(PR_TYPE_G, x_g, PR_ARGS_G, &dxg) + TRUNC_G; grad[OFF_G] += dxg * dx_g + dlogj_g; }"
    ),
    if (has_s2) c(
      "      double dx_g2 = 0.0, dlogj_g2 = 0.0;",
      "      double x_g2 = constrain_scalar(G2_TR, q[OFF_G2], G2_LB, G2_UB, &lp, &dx_g2, &dlogj_g2);",
      "      { double dxg2 = 0.0; lp += prior_lpdf(PR_TYPE_G2, x_g2, PR_ARGS_G2, &dxg2) + TRUNC_G2; grad[OFF_G2] += dxg2 * dx_g2 + dlogj_g2; }"
    ),
    "",
    "      double E[MAX_LAG];",
    "      double dE[MAX_LAG][D_MU];",
    "      for (int l = 0; l < MAX_LAG; ++l) {",
    "        E[l] = 0.0;",
    "        for (int s = 0; s < D_MU; ++s) dE[l][s] = 0.0;",
    "      }",
    "      double d_mu_ma[D_MU], d_err[D_MU], d_mu_fin[D_MU];",
    "",
    "      for (int n = 0; n < data.N; ++n) {",
    "        double mu_base = 0.0;",
    "        for (int s = 0; s < D_MU; ++s) d_mu_ma[s] = 0.0;",
    if (has_i) c(
      "        mu_base += x_i;",
      "        d_mu_ma[SLOT_I] = dx_i;"
    ),
    if (KC > 0L) c(
      "        const double* xn = data.Xc_row + (size_t)n * KC;",
      "        for (int j = 0; j < KC; ++j) {",
      "          mu_base += xn[j] * x_b[j];",
      "          d_mu_ma[j] = xn[j] * dx_b[j];",
      "        }"
    ),
    if (has_off) "        mu_base += data.offsets[n];",
    "        double mu_ma = mu_base;",
    if (Kma > 0L) c(
      "        for (int i = 0; i < KMA; ++i) {",
      "          mu_ma += E[i] * x_ma[i];",
      "          d_mu_ma[SLOT_MA + i] += E[i] * dx_ma[i];",
      "          for (int s = 0; s < D_MU; ++s) d_mu_ma[s] += dE[i][s] * x_ma[i];",
      "        }"
    ),
    "        double err_n = data.Y[n] - mu_ma;",
    "        for (int s = 0; s < D_MU; ++s) { d_err[s] = -d_mu_ma[s]; d_mu_fin[s] = d_mu_ma[s]; }",
    "        double eta = mu_ma;",
    if (Kar > 0L) c(
      "        for (int i = 0; i < KAR; ++i) {",
      "          eta += E[i] * x_ar[i];",
      "          d_mu_fin[SLOT_AR + i] += E[i] * dx_ar[i];",
      "          for (int s = 0; s < D_MU; ++s) d_mu_fin[s] += dE[i][s] * x_ar[i];",
      "        }"
    ),
    "        double ll = 0.0, deta = 0.0, dg = 0.0, dg2 = 0.0;",
    "        (void)dg; (void)dg2;",
    lik_lines,
    if (has_wt) c(
      "        double w_n = data.weights[n];",
      "        ll *= w_n; deta *= w_n; dg *= w_n; dg2 *= w_n;"
    ),
    "        lp += ll;",
    "        for (int s = 0; s < D_MU; ++s) grad[s] += deta * d_mu_fin[s];",
    if (has_s) "        grad[OFF_G] += dg * dx_g;",
    if (has_s2) "        grad[OFF_G2] += dg2 * dx_g2;",
    "        int j_lag = data.obs_i[n];",
    "        brmscuda::autocor::advance_lag_buf<MAX_LAG, D_MU>(j_lag, err_n, d_err, E, dE);",
    "      }",
    "      loc_lp = lp;",
    "    }",
    "    return block_reduce_sum(loc_lp, s_red);",
    "  }",
    "};",
    "",
    "}  // namespace brmscuda_model",
    "",
    sprintf("#endif  // BRMSCUDA_MODEL_%s_H_", toupper(h)),
    ""
  )
  paste(L, collapse = "\n")
}

# ---- run_<hash>.cu ----------------------------------------------------------

.brmscuda_use_fp32_hsgp_pack <- function(ir) {
  isTRUE(ir$fp32_gemv) &&
    !is.null(ir$gp) &&
    length(ir$gp$terms) > 0L &&
    all(vapply(ir$gp$terms, function(gt) isTRUE(gt$is_hsgp), logical(1))) &&
    is.null(ir$smooth) &&
    is.null(ir$dpar1) && is.null(ir$dpar2) && is.null(ir$dpar3) &&
    is.null(ir$mo) && is.null(ir$me) && is.null(ir$ordinal) &&
    is.null(ir$cens_trunc) && is.null(ir$se) && is.null(ir$rate) &&
    (is.null(ir$re) || (ir$re$T <= 2L && !any(ir$re$mm_K > 0L)))
}

.brmscuda_use_fp32_sm_pack <- function(ir) {
  isTRUE(ir$fp32_gemv) &&
    !is.null(ir$smooth) &&
    is.null(ir$gp) &&
    is.null(ir$dpar1) && is.null(ir$dpar2) && is.null(ir$dpar3) &&
    is.null(ir$mo) && is.null(ir$me) && is.null(ir$ordinal) &&
    is.null(ir$cens_trunc) && is.null(ir$se) && is.null(ir$rate) &&
    (is.null(ir$re) || (ir$re$T <= 2L && !any(ir$re$mm_K > 0L)))
}

# Arrays of a model that do not fit into the shared memory of a block (48 KB on NVIDIA
# GPUs) move to the chain's part of the workspace, the largest first. Returns the source
# and the number of values a chain needs there.
.BRMSCUDA_SHARED_BYTES <- 48000

.brmscuda_spill <- function(text, ir) {
  x <- unlist(strsplit(text, "\n", fixed = TRUE))
  re <- "^(\\s*)(__shared__|LM_SHARED) (double|float|int) (\\w+)\\[(\\w+)\\];$"
  at <- grep(re, x)
  if (!length(at)) return(list(text = text, scratch = 0))
  m <- do.call(rbind, regmatches(x[at], regexec(re, x[at])))
  size <- function(s) {
    if (grepl("^[0-9]+$", s)) return(as.numeric(s))
    def <- grep(sprintf("constexpr int %s = [0-9]+;", s), x, value = TRUE)
    as.numeric(sub(sprintf(".*constexpr int %s = ([0-9]+);.*", s), "\\1", def[1L]))
  }
  n <- vapply(m[, 6L], size, 0, USE.NAMES = FALSE)
  real <- if (.lm_fp32(ir)) 4 else 8
  bytes <- n * ifelse(m[, 4L] == "double", real, 4)
  used <- sum(bytes) + 1024 + (if (ir$D <= 192L) 4 * ir$D * real else 0)  # with the sampler's
  scratch <- 0
  for (k in order(-bytes)) {
    if (used <= .BRMSCUDA_SHARED_BYTES) break
    x[at[k]] <- sprintf("%sBRMSCUDA_SCRATCH(%s, %s, %s, %.0f);", m[k, 2L], m[k, 4L], m[k, 5L], m[k, 6L], scratch)
    scratch <- scratch + 16 * ceiling(bytes[k] / real / 16)
    used <- used - bytes[k]
  }
  if (scratch == 0) list(text = text, scratch = 0) else list(text = x, scratch = scratch)
}

.brmscuda_codegen_run_text <- function(ir, scratch = 0) {
  h <- ir$structure_hash
  fp32_hsgp <- .brmscuda_use_fp32_hsgp_pack(ir) || .brmscuda_use_fp32_sm_pack(ir)
  L <- c(
    "// ============================================================================",
    "// Generated by brmscuda codegen -- DO NOT EDIT. CUDA translation unit:",
    "// exports the C ABI consumed by gpu_runner (G2 parity) and the future R",
    "// sampler bridge (Phase 2 step 5).",
    sprintf("// structure hash: %s", h),
    "// ============================================================================",
    "",
    "#include <cstdio>",
    "#include <cstdlib>",
    "#include <cstdint>",
    "#include <vector>",
    if (.lm_fp32(ir)) "#define BRMSCUDA_FP32 1",
    if (.lm_threads(ir) != 128L) sprintf("#define BRMSCUDA_NUTS_BLOCK_THREADS %d", .lm_threads(ir)),
    if (scratch > 0) sprintf("#define BRMSCUDA_MODEL_SCRATCH %.0f", scratch),
    "#include \"brmscuda_engine.cuh\"",
    "#include \"brmscuda_nuts.cuh\"",
    sprintf("#include \"model_%s.cuh\"", h),
    "",
    "#ifdef _WIN32",
    "#define BRMSCUDA_EXPORT __declspec(dllexport)",
    "#else",
    "#define BRMSCUDA_EXPORT __attribute__((visibility(\"default\")))",
    "#endif",
    "",
    "#define BRMSCUDA_RUN_ALLOC(ptr, bytes)                                     \\",
    "  do {                                                                     \\",
    "    err = cudaMalloc((void**)&(ptr), (bytes));                             \\",
    "    if (err != cudaSuccess) {                                              \\",
    "      fprintf(stderr, \"C_engine_run: cudaMalloc %s\\n\", #ptr);            \\",
    "      goto cleanup;                                                        \\",
    "    }                                                                      \\",
    "  } while (0)",
    "",
    "#define BRMSCUDA_RUN_CHK(call)                                             \\",
    "  do {                                                                     \\",
    "    err = (call);                                                          \\",
    "    if (err != cudaSuccess) {                                              \\",
    "      fprintf(stderr, \"C_engine_run: %s: %s\\n\", #call,                   \\",
    "              cudaGetErrorString(err));                                    \\",
    "      goto cleanup;                                                        \\",
    "    }                                                                      \\",
    "  } while (0)",
    "",
    "namespace {",
    if (fp32_hsgp) c(
      "",
      "// Pack [N x C] double obs_d into [phi_col (C x N) | phi_row (N x C)] floats",
      "// inside the exact same N*C*sizeof(double) byte footprint for 100% coalesced",
      "// FP32 fmaf() forward & backward HSGP GEMVs with zero CVT.F32.F64 overhead.",
      "static void pack_obs_d_fp32(const double* src, int N, int C, float* dst) {",
      "  float* dst_col = dst;",
      "  float* dst_row = dst + (size_t)N * (size_t)C;",
      "  for (int n = 0; n < N; ++n) {",
      "    const double* sr = src + (size_t)n * (size_t)C;",
      "    float* dr = dst_row + (size_t)n * (size_t)C;",
      "    for (int c = 0; c < C; ++c) {",
      "      float v = (float)sr[c];",
      "      dr[c] = v;",
      "      dst_col[(size_t)c * (size_t)N + (size_t)n] = v;",
      "    }",
      "  }",
      "}"
    ),
    "",
    "// One-shot evaluation kernel: 1 block x 128 threads, same Model as NUTS.",
    "// J_t/Z_t/N_t/M_t are the optional RE block (Z_t is the FLAT M_t-column",
    "// design; nullptr/0 when the model has no group-level terms; term 2",
    "// nullptr/0 when T < 2).",
    "__global__ void brmscuda_eval_kernel(",
    "    int N, int KC, const double* Xc_row, const double* Y,",
    "    const int* trials, const int* J_1, const double* Z_1,",
    "    int N_1, int M_1, const int* Jby_1,",
    "    const int* J_2, const double* Z_2,",
    "    int N_2, int M_2, const int* Jby_2,",
    "    const double* offsets, const double* weights,",
    "    const double* obs_d, int n_obs_d_cols,",
    "    const int* obs_i, int n_obs_i_cols,",
    "    const double* aux_d, int n_aux_d,",
    "    const int* aux_i, int n_aux_i,",
    "    const io_double* q_in, io_double* lp_out, io_double* grad_out, real* scratch) {",
    "  brmscuda::engine::EngineData data;",
    "  data.N = N;",
    "  data.KC = KC;",
    "  data.Xc_row = reinterpret_cast<const real*>(Xc_row);",
    "  data.Xc_col = nullptr;",
    "  data.Y = reinterpret_cast<const real*>(Y);",
    "  data.trials = trials;",
    "  data.J_1 = J_1;",
    "  data.Z_1 = reinterpret_cast<const real*>(Z_1);",
    "  data.N_1 = N_1;",
    "  data.M_1 = M_1;",
    "  data.Jby_1 = Jby_1;",
    "  data.J_2 = J_2;",
    "  data.Z_2 = reinterpret_cast<const real*>(Z_2);",
    "  data.N_2 = N_2;",
    "  data.M_2 = M_2;",
    "  data.Jby_2 = Jby_2;",
    "  data.offsets = reinterpret_cast<const real*>(offsets);",
    "  data.weights = reinterpret_cast<const real*>(weights);",
    "  data.obs_d = reinterpret_cast<const real*>(obs_d);",
    "  data.n_obs_d_cols = n_obs_d_cols;",
    "  data.obs_i = obs_i;",
    "  data.n_obs_i_cols = n_obs_i_cols;",
    "  data.aux_d = reinterpret_cast<const real*>(aux_d);",
    "  data.n_aux_d = n_aux_d;",
    "  data.aux_i = aux_i;",
    "  data.n_aux_i = n_aux_i;",
    "  __shared__ real s_red[4 * BRMSCUDA_NUTS_NUM_WARPS];",
    "  real *q = scratch, *g = scratch + brmscuda_model::D;",
    "  data.scratch = g + brmscuda_model::D;",
    "  for (int d = threadIdx.x; d < brmscuda_model::D; d += blockDim.x) q[d] = (real)q_in[d];",
    "  __syncthreads();",
    "  // Twice, as the sampler does: state left over from a call would show up.",
    "  real lp = 0;",
    "  for (int rep = 0; rep < 2; ++rep) {",
    "    lp = brmscuda_model::Model::logp_grad(data, q, g, s_red);",
    "    __syncthreads();",
    "  }",
    "  for (int d = threadIdx.x; d < brmscuda_model::D; d += blockDim.x) grad_out[d] = g[d];",
    if (.lm_fp32(ir)) "  if (threadIdx.x == 0) lp_out[0] = (io_double)lp + brmscuda_model::Model::lp_const(data);"
    else "  if (threadIdx.x == 0) lp_out[0] = lp;",
    "}",
    "",
    "}  // namespace",
    "",
    "extern \"C\" {",
    "",
    "BRMSCUDA_EXPORT int C_engine_dims() {",
    "  return brmscuda_model::D;",
    "}",
    "",
    "// G2 parity entry point (signature pinned by gpu_runner.cpp).",
    "// J_t/Z_t/N_t/M_t: optional RE block (Z_t is the FLAT M_t-column design,",
    "// length M_t*N; nullptr/0 when no RE terms; term 2 nullptr/0 when T < 2).",
    "BRMSCUDA_EXPORT void C_engine_logp_grad(",
    "    int device, const double* Xc_row, const double* Y, const int* trials,",
    "    const int* J_1, const double* Z_1, int N_1, int M_1,",
    "    const int* Jby_1,",
    "    const int* J_2, const double* Z_2, int N_2, int M_2,",
    "    const int* Jby_2,",
    "    const double* offsets, const double* weights,",
    "    const double* obs_d, int n_obs_d_cols,",
    "    const int* obs_i, int n_obs_i_cols,",
    "    const double* aux_d, int n_aux_d,",
    "    const int* aux_i, int n_aux_i,",
    "    int N, int KC, const double* q, double* lp_out, double* grad_out) {",
    "  const int D = brmscuda_model::D;",
    "  cudaSetDevice(device);",
    "  double *d_x = nullptr, *d_y = nullptr, *d_q = nullptr, *d_lp = nullptr,",
    "         *d_g = nullptr, *d_z = nullptr, *d_z2 = nullptr,",
    "         *d_off = nullptr, *d_wt = nullptr,",
    "         *d_obs_d = nullptr, *d_aux_d = nullptr;",
    "  int* d_t = nullptr;",
    "  int* d_j = nullptr;",
    "  int* d_jby1 = nullptr;",
    "  int* d_j2 = nullptr;",
    "  int* d_jby2 = nullptr;",
    "  int* d_obs_i = nullptr;",
    "  int* d_aux_i = nullptr;",
    "  if (KC > 0) cudaMalloc((void**)&d_x, (size_t)N * KC * sizeof(double));",
    "  cudaMalloc((void**)&d_y, (size_t)N * sizeof(double));",
    "  cudaMalloc((void**)&d_q, (size_t)D * sizeof(double));",
    "  cudaMalloc((void**)&d_lp, sizeof(double));",
    "  cudaMalloc((void**)&d_g, (size_t)D * sizeof(double));",
    "  real* d_scr = nullptr;",
    "  cudaMalloc((void**)&d_scr, (2 * (size_t)D + BRMSCUDA_MODEL_SCRATCH) * sizeof(real));",
    "  if (trials != nullptr) {",
    "    cudaMalloc((void**)&d_t, (size_t)N * sizeof(int));",
    "    cudaMemcpy(d_t, trials, (size_t)N * sizeof(int),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (J_1 != nullptr) {",
    "    cudaMalloc((void**)&d_j, (size_t)N * sizeof(int));",
    "    cudaMemcpy(d_j, J_1, (size_t)N * sizeof(int),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (Z_1 != nullptr) {",
    "    cudaMalloc((void**)&d_z, (size_t)M_1 * N * sizeof(double));",
    "    cudaMemcpy(d_z, Z_1, (size_t)M_1 * N * sizeof(double),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (Jby_1 != nullptr) {",
    "    cudaMalloc((void**)&d_jby1, (size_t)N_1 * sizeof(int));",
    "    cudaMemcpy(d_jby1, Jby_1, (size_t)N_1 * sizeof(int),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (J_2 != nullptr) {",
    "    cudaMalloc((void**)&d_j2, (size_t)N * sizeof(int));",
    "    cudaMemcpy(d_j2, J_2, (size_t)N * sizeof(int),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (Z_2 != nullptr) {",
    "    cudaMalloc((void**)&d_z2, (size_t)M_2 * N * sizeof(double));",
    "    cudaMemcpy(d_z2, Z_2, (size_t)M_2 * N * sizeof(double),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (Jby_2 != nullptr) {",
    "    cudaMalloc((void**)&d_jby2, (size_t)N_2 * sizeof(int));",
    "    cudaMemcpy(d_jby2, Jby_2, (size_t)N_2 * sizeof(int),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (offsets != nullptr) {",
    "    cudaMalloc((void**)&d_off, (size_t)N * sizeof(double));",
    "    cudaMemcpy(d_off, offsets, (size_t)N * sizeof(double),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (weights != nullptr) {",
    "    cudaMalloc((void**)&d_wt, (size_t)N * sizeof(double));",
    "    cudaMemcpy(d_wt, weights, (size_t)N * sizeof(double),",
    "               cudaMemcpyHostToDevice);",
    "  }",
    "  if (obs_d != nullptr && n_obs_d_cols > 0) {",
    "    size_t nb = (size_t)N * (size_t)n_obs_d_cols * sizeof(double);",
    "    cudaMalloc((void**)&d_obs_d, nb);",
    if (fp32_hsgp) c(
      "    float* h_obs_f = (float*)malloc(nb);",
      "    pack_obs_d_fp32(obs_d, N, n_obs_d_cols, h_obs_f);",
      "    cudaMemcpy(d_obs_d, h_obs_f, nb, cudaMemcpyHostToDevice);",
      "    free(h_obs_f);"
    ) else "    cudaMemcpy(d_obs_d, obs_d, nb, cudaMemcpyHostToDevice);",
    "  }",
    "  if (obs_i != nullptr && n_obs_i_cols > 0) {",
    "    size_t nb = (size_t)N * (size_t)n_obs_i_cols * sizeof(int);",
    "    cudaMalloc((void**)&d_obs_i, nb);",
    "    cudaMemcpy(d_obs_i, obs_i, nb, cudaMemcpyHostToDevice);",
    "  }",
    "  if (aux_d != nullptr && n_aux_d > 0) {",
    "    std::vector<real> h_aux(aux_d, aux_d + (size_t)n_aux_d);",
    "    size_t nb = (size_t)n_aux_d * sizeof(real);",
    "    cudaMalloc((void**)&d_aux_d, nb);",
    "    cudaMemcpy(d_aux_d, h_aux.data(), nb, cudaMemcpyHostToDevice);",
    "  }",
    "  if (aux_i != nullptr && n_aux_i > 0) {",
    "    size_t nb = (size_t)n_aux_i * sizeof(int);",
    "    cudaMalloc((void**)&d_aux_i, nb);",
    "    cudaMemcpy(d_aux_i, aux_i, nb, cudaMemcpyHostToDevice);",
    "  }",
    "  if (KC > 0) cudaMemcpy(d_x, Xc_row, (size_t)N * KC * sizeof(double),",
    "                         cudaMemcpyHostToDevice);",
    "  cudaMemcpy(d_y, Y, (size_t)N * sizeof(double), cudaMemcpyHostToDevice);",
    "  cudaMemcpy(d_q, q, (size_t)D * sizeof(double), cudaMemcpyHostToDevice);",
    "  brmscuda_eval_kernel<<<1, BRMSCUDA_NUTS_BLOCK_THREADS>>>(",
    "      N, KC, d_x, d_y, d_t, d_j, d_z, N_1, M_1, d_jby1,",
    "      d_j2, d_z2, N_2, M_2, d_jby2,",
    "      d_off, d_wt,",
    "      d_obs_d, n_obs_d_cols, d_obs_i, n_obs_i_cols,",
    "      d_aux_d, n_aux_d, d_aux_i, n_aux_i,",
    "      d_q, d_lp, d_g, d_scr);",
    "  cudaError_t err = cudaGetLastError();",
    "  if (err != cudaSuccess)",
    "    fprintf(stderr, \"C_engine_logp_grad: launch: %s\\n\",",
    "            cudaGetErrorString(err));",
    "  cudaMemcpy(lp_out, d_lp, sizeof(double), cudaMemcpyDeviceToHost);",
    "  cudaMemcpy(grad_out, d_g, (size_t)D * sizeof(double),",
    "             cudaMemcpyDeviceToHost);",
    "  cudaDeviceSynchronize();",
    "  if (d_x != nullptr) cudaFree(d_x);",
    "  cudaFree(d_y); cudaFree(d_q);",
    "  cudaFree(d_lp); cudaFree(d_g); cudaFree(d_scr);",
    "  if (d_t != nullptr) cudaFree(d_t);",
    "  if (d_j != nullptr) cudaFree(d_j);",
    "  if (d_z != nullptr) cudaFree(d_z);",
    "  if (d_jby1 != nullptr) cudaFree(d_jby1);",
    "  if (d_j2 != nullptr) cudaFree(d_j2);",
    "  if (d_z2 != nullptr) cudaFree(d_z2);",
    "  if (d_jby2 != nullptr) cudaFree(d_jby2);",
    "  if (d_off != nullptr) cudaFree(d_off);",
    "  if (d_wt != nullptr) cudaFree(d_wt);",
    "  if (d_obs_d != nullptr) cudaFree(d_obs_d);",
    "  if (d_obs_i != nullptr) cudaFree(d_obs_i);",
    "  if (d_aux_d != nullptr) cudaFree(d_aux_d);",
    "  if (d_aux_i != nullptr) cudaFree(d_aux_i);",
    "}",
    "",
    "// Full NUTS sampler launcher: one block per chain, Stan-default adaptation.",
    "// seeds: n_chains int32 seeds (widened to uint64 here). All output buffers",
    "// are host pointers sized n_chains * n_post (draws: * D); init_fail:",
    "// n_chains. Returns 0 on success, 1 on any CUDA failure.",
    "BRMSCUDA_EXPORT int C_engine_run(",
    "    int device, int n_chains, int N, int KC,",
    "    const double* Xc_row, const double* Y, const int* trials,",
    "    const int* J_1, const double* Z_1, int N_1, int M_1,",
    "    const int* Jby_1,",
    "    const int* J_2, const double* Z_2, int N_2, int M_2,",
    "    const int* Jby_2,",
    "    const double* offsets, const double* weights,",
    "    const double* obs_d, int n_obs_d_cols,",
    "    const int* obs_i, int n_obs_i_cols,",
    "    const double* aux_d, int n_aux_d,",
    "    const int* aux_i, int n_aux_i,",
    "    int n_warmup, int n_post, int thin, double adapt_delta,",
    "    int max_treedepth, const int* seeds,",
    "    double* draws_out, double* lp_out, int* div_out, double* eps_out,",
    "    int* td_out, int* nlf_out, double* energy_out, double* acc_out,",
    "    int* init_fail_out) {",
    "  using namespace brmscuda;",
    "  const int D = brmscuda_model::D;",
    "  const size_t n_out = (size_t)n_chains * (size_t)n_post;",
    "  cudaError_t err;",
    "  double *d_x = nullptr, *d_y = nullptr, *d_ws = nullptr, *d_draws = nullptr;",
    "  double *d_lp = nullptr, *d_eps = nullptr, *d_energy = nullptr,",
    "         *d_acc = nullptr, *d_z = nullptr, *d_z2 = nullptr,",
    "         *d_off = nullptr, *d_wt = nullptr,",
    "         *d_obs_d = nullptr, *d_aux_d = nullptr;",
    "  int *d_t = nullptr, *d_div = nullptr, *d_td = nullptr, *d_nlf = nullptr,",
    "      *d_init = nullptr, *d_j = nullptr, *d_j2 = nullptr,",
    "      *d_jby1 = nullptr, *d_jby2 = nullptr,",
    "      *d_obs_i = nullptr, *d_aux_i = nullptr;",
    "  uint64_t* h_seeds = nullptr;",
    "  uint64_t* d_seeds = nullptr;",
    "",
    "  if (cudaSetDevice(device) != cudaSuccess) {",
    "    fprintf(stderr, \"C_engine_run: cudaSetDevice(%d) failed\\n\", device);",
    "    return 1;",
    "  }",
    "  if (KC > 0) { BRMSCUDA_RUN_ALLOC(d_x, (size_t)N * KC * sizeof(double)); }",
    "  BRMSCUDA_RUN_ALLOC(d_y, (size_t)N * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_ws, nuts::nuts_workspace_bytes(n_chains, D, (max_treedepth >> 8) & 1));",
    "  BRMSCUDA_RUN_ALLOC(d_draws, n_out * (size_t)D * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_lp, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_eps, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_energy, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_acc, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_div, n_out * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_td, n_out * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_nlf, n_out * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_init, (size_t)n_chains * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_seeds, (size_t)n_chains * sizeof(uint64_t));",
    "  h_seeds = (uint64_t*)std::malloc((size_t)n_chains * sizeof(uint64_t));",
    "  if (h_seeds == nullptr) {",
    "    fprintf(stderr, \"C_engine_run: malloc(seeds) failed\\n\");",
    "    goto cleanup;",
    "  }",
    "  for (int i = 0; i < n_chains; ++i)",
    "    h_seeds[i] = (uint64_t)(uint32_t)seeds[i];",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(d_seeds, h_seeds,",
    "                      (size_t)n_chains * sizeof(uint64_t),",
    "                      cudaMemcpyHostToDevice));",
    "  if (KC > 0) { BRMSCUDA_RUN_CHK(cudaMemcpy(d_x, Xc_row,",
    "                      (size_t)N * KC * sizeof(double),",
    "                      cudaMemcpyHostToDevice)); }",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(d_y, Y, (size_t)N * sizeof(double),",
    "                      cudaMemcpyHostToDevice));",
    "  if (trials != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_t, (size_t)N * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_t, trials, (size_t)N * sizeof(int),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (J_1 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_j, (size_t)N * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_j, J_1, (size_t)N * sizeof(int),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (Z_1 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_z, (size_t)M_1 * N * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_z, Z_1, (size_t)M_1 * N * sizeof(double),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (Jby_1 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_jby1, (size_t)N_1 * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_jby1, Jby_1, (size_t)N_1 * sizeof(int),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (J_2 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_j2, (size_t)N * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_j2, J_2, (size_t)N * sizeof(int),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (Z_2 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_z2, (size_t)M_2 * N * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_z2, Z_2, (size_t)M_2 * N * sizeof(double),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (Jby_2 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_jby2, (size_t)N_2 * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_jby2, Jby_2, (size_t)N_2 * sizeof(int),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (offsets != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_off, (size_t)N * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_off, offsets, (size_t)N * sizeof(double),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (weights != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_wt, (size_t)N * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_wt, weights, (size_t)N * sizeof(double),",
    "                          cudaMemcpyHostToDevice));",
    "  }",
    "  if (obs_d != nullptr && n_obs_d_cols > 0) {",
    "    size_t nb = (size_t)N * (size_t)n_obs_d_cols * sizeof(double);",
    "    BRMSCUDA_RUN_ALLOC(d_obs_d, nb);",
    if (fp32_hsgp) c(
      "    float* h_obs_f = (float*)malloc(nb);",
      "    pack_obs_d_fp32(obs_d, N, n_obs_d_cols, h_obs_f);",
      "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_obs_d, h_obs_f, nb, cudaMemcpyHostToDevice));",
      "    free(h_obs_f);"
    ) else "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_obs_d, obs_d, nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if (obs_i != nullptr && n_obs_i_cols > 0) {",
    "    size_t nb = (size_t)N * (size_t)n_obs_i_cols * sizeof(int);",
    "    BRMSCUDA_RUN_ALLOC(d_obs_i, nb);",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_obs_i, obs_i, nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if (aux_d != nullptr && n_aux_d > 0) {",
    "    std::vector<real> h_aux(aux_d, aux_d + (size_t)n_aux_d);",
    "    size_t nb = (size_t)n_aux_d * sizeof(real);",
    "    BRMSCUDA_RUN_ALLOC(d_aux_d, nb);",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_aux_d, h_aux.data(), nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if (aux_i != nullptr && n_aux_i > 0) {",
    "    size_t nb = (size_t)n_aux_i * sizeof(int);",
    "    BRMSCUDA_RUN_ALLOC(d_aux_i, nb);",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_aux_i, aux_i, nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if ((max_treedepth >> 8) & 1) {",
    "    nuts::brmscuda_nuts_kernel<brmscuda_model::Model, true>",
    "        <<<n_chains, BRMSCUDA_NUTS_BLOCK_THREADS>>>(",
    "        D, n_chains, N, KC, d_x, d_y, d_t, d_j, d_z, N_1, M_1, d_jby1,",
    "        d_j2, d_z2, N_2, M_2, d_jby2,",
    "        d_off, d_wt,",
    "        d_obs_d, n_obs_d_cols, d_obs_i, n_obs_i_cols,",
    "        d_aux_d, n_aux_d, d_aux_i, n_aux_i,",
    "        n_warmup, n_post, thin,",
    "        adapt_delta, max_treedepth, d_seeds, d_ws, d_draws, d_lp, d_div,",
    "        d_eps, d_td, d_nlf, d_energy, d_acc, d_init);",
    "  } else {",
    "    nuts::brmscuda_nuts_kernel<brmscuda_model::Model, false>",
    "        <<<n_chains, BRMSCUDA_NUTS_BLOCK_THREADS>>>(",
    "        D, n_chains, N, KC, d_x, d_y, d_t, d_j, d_z, N_1, M_1, d_jby1,",
    "        d_j2, d_z2, N_2, M_2, d_jby2,",
    "        d_off, d_wt,",
    "        d_obs_d, n_obs_d_cols, d_obs_i, n_obs_i_cols,",
    "        d_aux_d, n_aux_d, d_aux_i, n_aux_i,",
    "        n_warmup, n_post, thin,",
    "        adapt_delta, max_treedepth, d_seeds, d_ws, d_draws, d_lp, d_div,",
    "        d_eps, d_td, d_nlf, d_energy, d_acc, d_init);",
    "  }",
    "  BRMSCUDA_RUN_CHK(cudaGetLastError());",
    "  BRMSCUDA_RUN_CHK(cudaDeviceSynchronize());",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(draws_out, d_draws,",
    "                      n_out * (size_t)D * sizeof(double),",
    "                      cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(lp_out, d_lp, n_out * sizeof(double),",
    "                      cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(div_out, d_div, n_out * sizeof(int),",
    "                      cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(eps_out, d_eps, n_out * sizeof(double),",
    "                      cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(td_out, d_td, n_out * sizeof(int),",
    "                      cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(nlf_out, d_nlf, n_out * sizeof(int),",
    "                      cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(energy_out, d_energy,",
    "                      n_out * sizeof(double), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(acc_out, d_acc, n_out * sizeof(double),",
    "                      cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(init_fail_out, d_init,",
    "                      (size_t)n_chains * sizeof(int),",
    "                      cudaMemcpyDeviceToHost));",
    "",
    "cleanup:",
    "  if (h_seeds != nullptr) std::free(h_seeds);",
    "  if (d_x != nullptr) cudaFree(d_x);",
    "  if (d_y != nullptr) cudaFree(d_y);",
    "  if (d_ws != nullptr) cudaFree(d_ws);",
    "  if (d_draws != nullptr) cudaFree(d_draws);",
    "  if (d_lp != nullptr) cudaFree(d_lp);",
    "  if (d_eps != nullptr) cudaFree(d_eps);",
    "  if (d_energy != nullptr) cudaFree(d_energy);",
    "  if (d_acc != nullptr) cudaFree(d_acc);",
    "  if (d_t != nullptr) cudaFree(d_t);",
    "  if (d_j != nullptr) cudaFree(d_j);",
    "  if (d_z != nullptr) cudaFree(d_z);",
    "  if (d_jby1 != nullptr) cudaFree(d_jby1);",
    "  if (d_j2 != nullptr) cudaFree(d_j2);",
    "  if (d_z2 != nullptr) cudaFree(d_z2);",
    "  if (d_jby2 != nullptr) cudaFree(d_jby2);",
    "  if (d_off != nullptr) cudaFree(d_off);",
    "  if (d_wt != nullptr) cudaFree(d_wt);",
    "  if (d_obs_d != nullptr) cudaFree(d_obs_d);",
    "  if (d_obs_i != nullptr) cudaFree(d_obs_i);",
    "  if (d_aux_d != nullptr) cudaFree(d_aux_d);",
    "  if (d_aux_i != nullptr) cudaFree(d_aux_i);",
    "  if (d_div != nullptr) cudaFree(d_div);",
    "  if (d_td != nullptr) cudaFree(d_td);",
    "  if (d_nlf != nullptr) cudaFree(d_nlf);",
    "  if (d_init != nullptr) cudaFree(d_init);",
    "  if (d_seeds != nullptr) cudaFree(d_seeds);",
    "  return 0;",
    "}",
    "",
    "// Batched NUTS launcher (Item 16): B independent datasets x n_chains chains",
    "// in lockstep on GPU with ragged N_vec[b] and prefix obs_offsets[b].",
    "BRMSCUDA_EXPORT int C_engine_run_batch(",
    "    int device, int B, int n_chains, const int* N_vec, const int* obs_offsets,",
    "    int N_tot, int KC,",
    "    const double* Xc_row, const double* Y, const int* trials,",
    "    const int* J_1, const double* Z_1, int N_1, int M_1, const int* Jby_1,",
    "    const int* J_2, const double* Z_2, int N_2, int M_2, const int* Jby_2,",
    "    const double* offsets, const double* weights,",
    "    const double* obs_d, int n_obs_d_cols,",
    "    const int* obs_i, int n_obs_i_cols,",
    "    const double* aux_d, int n_aux_d,",
    "    const int* aux_i, int n_aux_i,",
    "    int n_warmup, int n_post, int thin, double adapt_delta,",
    "    int max_treedepth, const int* seeds,",
    "    double* draws_out, double* lp_out, int* div_out, double* eps_out,",
    "    int* td_out, int* nlf_out, double* energy_out, double* acc_out,",
    "    int* init_fail_out) {",
    "  using namespace brmscuda;",
    "  const int D = brmscuda_model::D;",
    "  const int total_chains = B * n_chains;",
    "  const size_t n_out = (size_t)total_chains * (size_t)n_post;",
    "  cudaError_t err;",
    "  int rc = 1;",
    "  int *d_Nvec = nullptr, *d_ooff = nullptr;",
    "  double *d_x = nullptr, *d_y = nullptr, *d_ws = nullptr, *d_draws = nullptr;",
    "  double *d_lp = nullptr, *d_eps = nullptr, *d_energy = nullptr,",
    "         *d_acc = nullptr, *d_z = nullptr, *d_z2 = nullptr,",
    "         *d_off = nullptr, *d_wt = nullptr,",
    "         *d_obs_d = nullptr, *d_aux_d = nullptr;",
    "  int *d_t = nullptr, *d_div = nullptr, *d_td = nullptr, *d_nlf = nullptr,",
    "      *d_init = nullptr, *d_j = nullptr, *d_j2 = nullptr,",
    "      *d_jby1 = nullptr, *d_jby2 = nullptr,",
    "      *d_obs_i = nullptr, *d_aux_i = nullptr;",
    "  uint64_t* h_seeds = nullptr;",
    "  uint64_t* d_seeds = nullptr;",
    "",
    "  if (cudaSetDevice(device) != cudaSuccess) {",
    "    fprintf(stderr, \"C_engine_run_batch: cudaSetDevice(%d) failed\\n\", device);",
    "    return 1;",
    "  }",
    "  BRMSCUDA_RUN_ALLOC(d_Nvec, (size_t)B * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_ooff, (size_t)B * sizeof(int));",
    "  if (KC > 0) { BRMSCUDA_RUN_ALLOC(d_x, (size_t)N_tot * KC * sizeof(double)); }",
    "  BRMSCUDA_RUN_ALLOC(d_y, (size_t)N_tot * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_ws, nuts::nuts_workspace_bytes(total_chains, D, (max_treedepth >> 8) & 1));",
    "  BRMSCUDA_RUN_ALLOC(d_draws, n_out * (size_t)D * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_lp, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_eps, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_energy, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_acc, n_out * sizeof(double));",
    "  BRMSCUDA_RUN_ALLOC(d_div, n_out * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_td, n_out * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_nlf, n_out * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_init, (size_t)total_chains * sizeof(int));",
    "  BRMSCUDA_RUN_ALLOC(d_seeds, (size_t)total_chains * sizeof(uint64_t));",
    "  h_seeds = (uint64_t*)std::malloc((size_t)total_chains * sizeof(uint64_t));",
    "  if (h_seeds == nullptr) goto cleanup;",
    "  for (int i = 0; i < total_chains; ++i)",
    "    h_seeds[i] = (uint64_t)(uint32_t)seeds[i];",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(d_Nvec, N_vec, (size_t)B * sizeof(int), cudaMemcpyHostToDevice));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(d_ooff, obs_offsets, (size_t)B * sizeof(int), cudaMemcpyHostToDevice));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(d_seeds, h_seeds, (size_t)total_chains * sizeof(uint64_t), cudaMemcpyHostToDevice));",
    "  if (KC > 0) { BRMSCUDA_RUN_CHK(cudaMemcpy(d_x, Xc_row, (size_t)N_tot * KC * sizeof(double), cudaMemcpyHostToDevice)); }",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(d_y, Y, (size_t)N_tot * sizeof(double), cudaMemcpyHostToDevice));",
    "  if (trials != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_t, (size_t)N_tot * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_t, trials, (size_t)N_tot * sizeof(int), cudaMemcpyHostToDevice));",
    "  }",
    "  if (J_1 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_j, (size_t)N_tot * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_j, J_1, (size_t)N_tot * sizeof(int), cudaMemcpyHostToDevice));",
    "  }",
    "  if (Z_1 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_z, (size_t)M_1 * N_tot * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_z, Z_1, (size_t)M_1 * N_tot * sizeof(double), cudaMemcpyHostToDevice));",
    "  }",
    "  if (Jby_1 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_jby1, (size_t)B * N_1 * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_jby1, Jby_1, (size_t)B * N_1 * sizeof(int), cudaMemcpyHostToDevice));",
    "  }",
    "  if (J_2 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_j2, (size_t)N_tot * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_j2, J_2, (size_t)N_tot * sizeof(int), cudaMemcpyHostToDevice));",
    "  }",
    "  if (Z_2 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_z2, (size_t)M_2 * N_tot * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_z2, Z_2, (size_t)M_2 * N_tot * sizeof(double), cudaMemcpyHostToDevice));",
    "  }",
    "  if (Jby_2 != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_jby2, (size_t)B * N_2 * sizeof(int));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_jby2, Jby_2, (size_t)B * N_2 * sizeof(int), cudaMemcpyHostToDevice));",
    "  }",
    "  if (offsets != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_off, (size_t)N_tot * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_off, offsets, (size_t)N_tot * sizeof(double), cudaMemcpyHostToDevice));",
    "  }",
    "  if (weights != nullptr) {",
    "    BRMSCUDA_RUN_ALLOC(d_wt, (size_t)N_tot * sizeof(double));",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_wt, weights, (size_t)N_tot * sizeof(double), cudaMemcpyHostToDevice));",
    "  }",
    "  if (obs_d != nullptr && n_obs_d_cols > 0) {",
    "    size_t nb = (size_t)N_tot * (size_t)n_obs_d_cols * sizeof(double);",
    "    BRMSCUDA_RUN_ALLOC(d_obs_d, nb);",
    if (fp32_hsgp) c(
      "    float* h_obs_f = (float*)malloc(nb);",
      "    for (int b = 0; b < B; ++b) {",
      "      size_t off_b = (size_t)obs_offsets[b] * (size_t)n_obs_d_cols;",
      "      pack_obs_d_fp32(obs_d + off_b, N_vec[b], n_obs_d_cols, h_obs_f + 2 * off_b);",
      "    }",
      "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_obs_d, h_obs_f, nb, cudaMemcpyHostToDevice));",
      "    free(h_obs_f);"
    ) else "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_obs_d, obs_d, nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if (obs_i != nullptr && n_obs_i_cols > 0) {",
    "    size_t nb = (size_t)N_tot * (size_t)n_obs_i_cols * sizeof(int);",
    "    BRMSCUDA_RUN_ALLOC(d_obs_i, nb);",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_obs_i, obs_i, nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if (aux_d != nullptr && n_aux_d > 0) {",
    "    std::vector<real> h_aux(aux_d, aux_d + (size_t)B * (size_t)n_aux_d);",
    "    size_t nb = (size_t)B * (size_t)n_aux_d * sizeof(real);",
    "    BRMSCUDA_RUN_ALLOC(d_aux_d, nb);",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_aux_d, h_aux.data(), nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if (aux_i != nullptr && n_aux_i > 0) {",
    "    size_t nb = (size_t)B * (size_t)n_aux_i * sizeof(int);",
    "    BRMSCUDA_RUN_ALLOC(d_aux_i, nb);",
    "    BRMSCUDA_RUN_CHK(cudaMemcpy(d_aux_i, aux_i, nb, cudaMemcpyHostToDevice));",
    "  }",
    "  if ((max_treedepth >> 8) & 1) {",
    "    nuts::brmscuda_nuts_batch_kernel<brmscuda_model::Model, true>",
    "        <<<total_chains, BRMSCUDA_NUTS_BLOCK_THREADS>>>(",
    "        D, B, n_chains, d_Nvec, d_ooff, KC, d_x, d_y, d_t,",
    "        d_j, d_z, N_1, M_1, d_jby1,",
    "        d_j2, d_z2, N_2, M_2, d_jby2,",
    "        d_off, d_wt,",
    "        d_obs_d, n_obs_d_cols, d_obs_i, n_obs_i_cols,",
    "        d_aux_d, n_aux_d, d_aux_i, n_aux_i,",
    "        n_warmup, n_post, thin, adapt_delta, max_treedepth,",
    "        d_seeds, d_ws, d_draws, d_lp, d_div, d_eps, d_td, d_nlf,",
    "        d_energy, d_acc, d_init);",
    "  } else {",
    "    nuts::brmscuda_nuts_batch_kernel<brmscuda_model::Model, false>",
    "        <<<total_chains, BRMSCUDA_NUTS_BLOCK_THREADS>>>(",
    "        D, B, n_chains, d_Nvec, d_ooff, KC, d_x, d_y, d_t,",
    "        d_j, d_z, N_1, M_1, d_jby1,",
    "        d_j2, d_z2, N_2, M_2, d_jby2,",
    "        d_off, d_wt,",
    "        d_obs_d, n_obs_d_cols, d_obs_i, n_obs_i_cols,",
    "        d_aux_d, n_aux_d, d_aux_i, n_aux_i,",
    "        n_warmup, n_post, thin, adapt_delta, max_treedepth,",
    "        d_seeds, d_ws, d_draws, d_lp, d_div, d_eps, d_td, d_nlf,",
    "        d_energy, d_acc, d_init);",
    "  }",
    "  BRMSCUDA_RUN_CHK(cudaGetLastError());",
    "  BRMSCUDA_RUN_CHK(cudaDeviceSynchronize());",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(draws_out, d_draws, n_out * (size_t)D * sizeof(double), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(lp_out, d_lp, n_out * sizeof(double), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(div_out, d_div, n_out * sizeof(int), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(eps_out, d_eps, n_out * sizeof(double), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(td_out, d_td, n_out * sizeof(int), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(nlf_out, d_nlf, n_out * sizeof(int), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(energy_out, d_energy, n_out * sizeof(double), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(acc_out, d_acc, n_out * sizeof(double), cudaMemcpyDeviceToHost));",
    "  BRMSCUDA_RUN_CHK(cudaMemcpy(init_fail_out, d_init, (size_t)total_chains * sizeof(int), cudaMemcpyDeviceToHost));",
    "  rc = 0;",
    "",
    "cleanup:",
    "  if (h_seeds != nullptr) std::free(h_seeds);",
    "  if (d_Nvec != nullptr) cudaFree(d_Nvec);",
    "  if (d_ooff != nullptr) cudaFree(d_ooff);",
    "  if (d_x != nullptr) cudaFree(d_x);",
    "  if (d_y != nullptr) cudaFree(d_y);",
    "  if (d_ws != nullptr) cudaFree(d_ws);",
    "  if (d_draws != nullptr) cudaFree(d_draws);",
    "  if (d_lp != nullptr) cudaFree(d_lp);",
    "  if (d_eps != nullptr) cudaFree(d_eps);",
    "  if (d_energy != nullptr) cudaFree(d_energy);",
    "  if (d_acc != nullptr) cudaFree(d_acc);",
    "  if (d_t != nullptr) cudaFree(d_t);",
    "  if (d_j != nullptr) cudaFree(d_j);",
    "  if (d_z != nullptr) cudaFree(d_z);",
    "  if (d_jby1 != nullptr) cudaFree(d_jby1);",
    "  if (d_j2 != nullptr) cudaFree(d_j2);",
    "  if (d_z2 != nullptr) cudaFree(d_z2);",
    "  if (d_jby2 != nullptr) cudaFree(d_jby2);",
    "  if (d_off != nullptr) cudaFree(d_off);",
    "  if (d_wt != nullptr) cudaFree(d_wt);",
    "  if (d_obs_d != nullptr) cudaFree(d_obs_d);",
    "  if (d_obs_i != nullptr) cudaFree(d_obs_i);",
    "  if (d_aux_d != nullptr) cudaFree(d_aux_d);",
    "  if (d_aux_i != nullptr) cudaFree(d_aux_i);",
    "  if (d_div != nullptr) cudaFree(d_div);",
    "  if (d_td != nullptr) cudaFree(d_td);",
    "  if (d_nlf != nullptr) cudaFree(d_nlf);",
    "  if (d_init != nullptr) cudaFree(d_init);",
    "  if (d_seeds != nullptr) cudaFree(d_seeds);",
    "  return rc;",
    "}",
    "",
    "}  // extern \"C\"",
    ""
  )
  paste(L, collapse = "\n")
}

# ---- cpu_ref_main.cpp (host-only reference) ---------------------------------

.brmscuda_codegen_cpu_text <- function(ir) {
  h <- ir$structure_hash
  L <- c(
    "// ============================================================================",
    "// Generated by brmscuda codegen -- DO NOT EDIT. Host-only (no CUDA) logp/grad",
    "// reference evaluator. Same binary file formats as gpu_runner:",
    "//   argv[1]=datafile argv[2]=qfile argv[3]=outfile",
    sprintf("// structure hash: %s", h),
    "// ============================================================================",
    "",
    "#include <cstdio>",
    "#include <cstdlib>",
    "#include <cstring>",
    "#include <cstdint>",
    "#include <vector>",
    "#include \"brmscuda_engine.cuh\"",
    sprintf("#include \"model_%s.cuh\"", h),
    "",
    "static bool read_file(const char* path, std::vector<uint8_t>& buf) {",
    "  FILE* f = fopen(path, \"rb\");",
    "  if (!f) {",
    "    fprintf(stderr, \"cpu_ref: cannot open %s\\n\", path);",
    "    return false;",
    "  }",
    "  fseek(f, 0, SEEK_END);",
    "  long n = ftell(f);",
    "  fseek(f, 0, SEEK_SET);",
    "  if (n < 0) { fclose(f); return false; }",
    "  buf.resize((size_t)n);",
    "  size_t rd = (n > 0) ? fread(buf.data(), 1, (size_t)n, f) : 0;",
    "  fclose(f);",
    "  return rd == (size_t)n;",
    "}",
    "",
    "static bool write_file(const char* path, const void* data, size_t bytes) {",
    "  FILE* f = fopen(path, \"wb\");",
    "  if (!f) {",
    "    fprintf(stderr, \"cpu_ref: cannot open %s for writing\\n\", path);",
    "    return false;",
    "  }",
    "  size_t wr = fwrite(data, 1, bytes, f);",
    "  fclose(f);",
    "  return wr == bytes;",
    "}",
    "",
    "int main(int argc, char** argv) {",
    "  if (argc < 4) {",
    "    fprintf(stderr,",
    "            \"usage: cpu_ref <datafile> <qfile> <outfile>\\n\");",
    "    return 2;",
    "  }",
    "  const int D = brmscuda_model::D;",
    "",
    "  std::vector<uint8_t> dbuf;",
    "  if (!read_file(argv[1], dbuf)) return 6;",
    "  size_t off = 0;",
    "  auto take_i32 = [&]() -> int32_t {",
    "    int32_t v; memcpy(&v, dbuf.data() + off, 4); off += 4; return v;",
    "  };",
    "  auto take_f64 = [&](size_t n) -> const double* {",
    "    const double* p = reinterpret_cast<const double*>(dbuf.data() + off);",
    "    off += n * sizeof(double);",
    "    return p;",
    "  };",
    "  if (dbuf.size() < 16) {",
    "    fprintf(stderr, \"cpu_ref: data file too small\\n\");",
    "    return 7;",
    "  }",
    "  const int32_t N = take_i32();",
    "  const int32_t KC = take_i32();",
    "  const int32_t n_q = take_i32();",
    "  const int32_t has_trials = take_i32();",
    "  const double* Xc_row = take_f64((size_t)N * KC);",
    "  const double* Y = take_f64((size_t)N);",
    "  const int* trials = nullptr;",
    "  if (has_trials) {",
    "    const int32_t* t = reinterpret_cast<const int32_t*>(dbuf.data() + off);",
    "    trials = reinterpret_cast<const int*>(t);",
    "    off += (size_t)N * 4;",
    "  }",
    "  // Optional RE block (P3.7 + item 4): int32 has_re | int32 T | per term",
    "  // t: int32 N_t | int32 M_t | int32 J_t[N] | float64 Z_t[M_t * N] (flat,",
    "  // column m at m*N). nullptr/0 for terms beyond T (T <= 2; the gate caps).",
    "  if (off + 4 > dbuf.size()) {",
    "    fprintf(stderr, \"cpu_ref: data file truncated (has_re flag)\\n\");",
    "    return 7;",
    "  }",
    "  const int32_t has_re = take_i32();",
    "  int32_t T_re = 0;",
    "  int32_t Nt[3] = {0, 0, 0}, Mt[3] = {0, 0, 0};",
    "  const int* Jt[3] = {nullptr, nullptr, nullptr};",
    "  const double* Zt[3] = {nullptr, nullptr, nullptr};",
    "  const int* Jbyt[3] = {nullptr, nullptr, nullptr};",
    "  if (has_re) {",
    "    if (off + 4 > dbuf.size()) {",
    "      fprintf(stderr, \"cpu_ref: RE block truncated (T flag)\\n\");",
    "      return 7;",
    "    }",
    "    T_re = take_i32();",
    "    if (T_re < 1 || T_re > 2) {",
    "      fprintf(stderr, \"cpu_ref: bad RE term count T=%d\\n\", (int)T_re);",
    "      return 7;",
    "    }",
    "    for (int t = 0; t < T_re; ++t) {",
    "      if (dbuf.size() < off + 8) {",
    "        fprintf(stderr, \"cpu_ref: RE block truncated (term %d dims)\\n\", t + 1);",
    "        return 7;",
    "      }",
    "      Nt[t] = take_i32();",
    "      Mt[t] = take_i32();",
    "      if (Nt[t] <= 0 || Mt[t] <= 0) {",
    "        fprintf(stderr, \"cpu_ref: bad RE dims (N_%d=%d M_%d=%d)\\n\",",
    "                t + 1, (int)Nt[t], t + 1, (int)Mt[t]);",
    "        return 7;",
    "      }",
    "      if (dbuf.size() < off + (size_t)N * 4 + (size_t)Mt[t] * N * 8) {",
    "        fprintf(stderr, \"cpu_ref: RE block truncated (term %d)\\n\", t + 1);",
    "        return 7;",
    "      }",
    "      const int32_t* j = reinterpret_cast<const int32_t*>(dbuf.data() + off);",
    "      Jt[t] = reinterpret_cast<const int*>(j);",
    "      off += (size_t)N * 4;",
    "      Zt[t] = take_f64((size_t)Mt[t] * N);",
    "      // item 6 by block: int32 Nby_t; if >= 1, int32 Jby_t[N_t].",
    "      if (dbuf.size() < off + 4) {",
    "        fprintf(stderr, \"cpu_ref: RE block truncated (by flag)\\n\");",
    "        return 7;",
    "      }",
    "      int32_t Nby_t = take_i32();",
    "      if (Nby_t >= 1) {",
    "        if (dbuf.size() < off + (size_t)Nt[t] * 4) {",
    "          fprintf(stderr, \"cpu_ref: RE block truncated (Jby_%d)\\n\", t + 1);",
    "          return 7;",
    "        }",
    "        const int32_t* jb = reinterpret_cast<const int32_t*>(dbuf.data() + off);",
    "        Jbyt[t] = reinterpret_cast<const int*>(jb);",
    "        off += (size_t)Nt[t] * 4;",
    "      }",
    "    }",
    "  }",
    "  const double* offsets = nullptr;",
    "  const double* weights = nullptr;",
    "  if (off + 4 <= dbuf.size()) {",
    "    int32_t has_offsets = take_i32();",
    "    if (has_offsets) offsets = take_f64((size_t)N);",
    "  }",
    "  if (off + 4 <= dbuf.size()) {",
    "    int32_t has_weights = take_i32();",
    "    if (has_weights) weights = take_f64((size_t)N);",
    "  }",
    "  const double* obs_d = nullptr; int32_t n_obs_d_cols = 0;",
    "  const int* obs_i = nullptr;    int32_t n_obs_i_cols = 0;",
    "  const double* aux_d = nullptr; int32_t n_aux_d = 0;",
    "  const int* aux_i = nullptr;    int32_t n_aux_i = 0;",
    "  if (off + 16 <= dbuf.size()) {",
    "    n_obs_d_cols = take_i32();",
    "    n_obs_i_cols = take_i32();",
    "    n_aux_d = take_i32();",
    "    n_aux_i = take_i32();",
    "    if (n_obs_d_cols > 0) obs_d = take_f64((size_t)N * (size_t)n_obs_d_cols);",
    "    if (n_obs_i_cols > 0) {",
    "      obs_i = reinterpret_cast<const int*>(dbuf.data() + off);",
    "      off += (size_t)N * (size_t)n_obs_i_cols * 4;",
    "    }",
    "    if (n_aux_d > 0) aux_d = take_f64((size_t)n_aux_d);",
    "    if (n_aux_i > 0) {",
    "      aux_i = reinterpret_cast<const int*>(dbuf.data() + off);",
    "      off += (size_t)n_aux_i * 4;",
    "    }",
    "  }",
    "",
    "  std::vector<uint8_t> qbuf;",
    "  if (!read_file(argv[2], qbuf)) return 8;",
    "  if (qbuf.size() < (size_t)n_q * D * sizeof(double)) {",
    "    fprintf(stderr, \"cpu_ref: q file too small (need %d x %d doubles)\\n\",",
    "            n_q, D);",
    "    return 9;",
    "  }",
    "  const double* q = reinterpret_cast<const double*>(qbuf.data());",
    "",
    "  brmscuda::engine::EngineData data;",
    "  data.N = N;",
    "  data.KC = KC;",
    "  data.Xc_row = Xc_row;",
    "  data.Xc_col = nullptr;",
    "  data.Y = Y;",
    "  data.trials = trials;",
    "  data.J_1 = Jt[0];",
    "  data.Z_1 = Zt[0];",
    "  data.N_1 = Nt[0];",
    "  data.M_1 = Mt[0];",
    "  data.Jby_1 = Jbyt[0];",
    "  data.J_2 = (T_re >= 2) ? Jt[1] : nullptr;",
    "  data.Z_2 = (T_re >= 2) ? Zt[1] : nullptr;",
    "  data.N_2 = Nt[1];",
    "  data.M_2 = Mt[1];",
    "  data.Jby_2 = (T_re >= 2) ? Jbyt[1] : nullptr;",
    "  data.offsets = offsets;",
    "  data.weights = weights;",
    "  data.obs_d = obs_d;",
    "  data.n_obs_d_cols = (int)n_obs_d_cols;",
    "  data.obs_i = obs_i;",
    "  data.n_obs_i_cols = (int)n_obs_i_cols;",
    "  data.aux_d = aux_d;",
    "  data.n_aux_d = (int)n_aux_d;",
    "  data.aux_i = aux_i;",
    "  data.n_aux_i = (int)n_aux_i;",
    "",
    "  std::vector<double> lp((size_t)n_q);",
    "  std::vector<double> grad((size_t)n_q * D);",
    "  double dummy_red[16];  // ignored on host (block_reduce_sum = identity)",
    "  for (int i = 0; i < n_q; ++i) {",
    "    lp[i] = brmscuda_model::Model::logp_grad(",
    "        data, q + (size_t)i * D, grad.data() + (size_t)i * D, dummy_red);",
    "  }",
    "",
    "  std::vector<double> out;",
    "  out.resize((size_t)n_q + (size_t)n_q * D);",
    "  for (int i = 0; i < n_q; ++i) out[(size_t)i] = lp[i];",
    "  for (size_t i = 0; i < (size_t)n_q * D; ++i)",
    "    out[(size_t)n_q + i] = grad[i];",
    "  if (!write_file(argv[3], out.data(), out.size() * sizeof(double)))",
    "    return 10;",
    "",
    "  fprintf(stderr, \"cpu_ref: OK (D=%d, n_q=%d, N=%d, KC=%d)\\n\",",
    "          D, n_q, (int)N, (int)KC);",
    "  return 0;",
    "}",
    ""
  )
  paste(L, collapse = "\n")
}

# ---- build directory + cache keys -------------------------------------------

# Every engine header (*.cuh) shipped in inst/cuda/engine, sorted. All of them
# are copied into each build dir and hashed into the cache keys, so feature
# work can add brmscuda_<topic>.cuh headers (included from
# brmscuda_engine.cuh) without touching this file.
.brmscuda_engine_header_names <- function() {
  hs <- sort(list.files(.brmscuda_engine_src_dir(), pattern = "\\.cuh$"))
  need <- c("brmscuda_engine.cuh", "brmscuda_nuts.cuh")
  miss <- setdiff(need, hs)
  if (length(miss)) {
    stop("brmscuda: engine source missing: ", paste(miss, collapse = ", "),
         call. = FALSE)
  }
  hs
}

.brmscuda_engine_src_dir <- function() {
  d <- system.file("cuda", "engine", package = "brmscuda")
  if (nzchar(d) && dir.exists(d)) return(d)
  stop("brmscuda: cannot locate inst/cuda/engine in the installed package",
       call. = FALSE)
}

# Content key: generated texts + engine headers + environment. Any change
# (IR structure, engine math, arch, toolchain-visible R version, OS) forces a
# rebuild; identical inputs reuse the cached artifacts.
.brmscuda_key <- function(texts, hdr_files, extra = character()) {
  h <- unname(tools::md5sum(hdr_files))
  raw_str <- paste(c(texts, h, extra, R.version.string, .Platform$OS.type),
                   collapse = "|")
  tf <- tempfile("brmscuda_key_")
  on.exit(unlink(tf), add = TRUE)
  writeLines(raw_str, tf)
  substr(unname(tools::md5sum(tf)), 1L, 16L)
}

# Build dir for one IR: holds engine-header copies, generated sources, and
# compiled artifacts (keyed names inside).
.brmscuda_build_dir <- function(ir) {
  file.path(brmscuda_cache_dir(),
            paste0("brmscuda_gen_", ir$structure_hash))
}

# ---- codegen entry point -----------------------------------------------------

#' Generate model-specific CUDA/host sources from a brmscuda IR
#'
#' Writes `model_<hash>.cuh`, `run_<hash>.cu` and `cpu_ref_main.cpp` into
#' [brmscuda_cache_dir()] (one directory per structure hash, engine headers
#' copied alongside) and returns their paths. Does NOT compile; use
#' [brmscuda_eval_logp_grad()] (which compiles on demand) for evaluation.
#'
#' @param ir An IR list from [brmscuda_ir()].
#' @param quiet Logical; suppress messages.
#' @param dir Output directory; `NULL` (default) uses one directory per
#'   structure hash below [brmscuda_cache_dir()].
#' @return Invisibly a list with `dir`, `model`, `run`, `cpu` paths.
#' @export
brmscuda_codegen <- function(ir, quiet = FALSE, dir = NULL) {
  if (!is.list(ir) || is.null(ir$structure_hash)) {
    stop("brmscuda: 'ir' must be a brmscuda_ir() result", call. = FALSE)
  }
  src_dir <- .brmscuda_engine_src_dir()
  if (is.null(dir)) dir <- .brmscuda_build_dir(ir)
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)

  # engine headers (copied so the build dir is self-contained + hashed)
  for (f in .brmscuda_engine_header_names()) {
    src <- file.path(src_dir, f)
    if (!file.exists(src)) {
      stop("brmscuda: engine source missing: ", src, call. = FALSE)
    }
    file.copy(src, file.path(dir, f), overwrite = TRUE)
  }

  model <- .brmscuda_spill(.brmscuda_codegen_model_text(ir), ir)
  model_text <- model$text
  run_text <- .brmscuda_codegen_run_text(ir, model$scratch)
  cpu_text <- .brmscuda_codegen_cpu_text(ir)

  model_f <- file.path(dir, sprintf("model_%s.cuh", ir$structure_hash))
  run_f <- file.path(dir, sprintf("run_%s.cu", ir$structure_hash))
  cpu_f <- file.path(dir, "cpu_ref_main.cpp")
  writeLines(model_text, model_f)
  writeLines(run_text, run_f)
  writeLines(cpu_text, cpu_f)

  if (!quiet) message("brmscuda codegen -> ", dir)
  invisible(list(dir = dir, model = model_f, run = run_f, cpu = cpu_f))
}

# ---- private work directories + atomic publication ----------------------------
#
# Several R sessions may share one cache directory. Nothing in it is ever
# modified in place: sources, configs and outputs live in a directory private to
# one call, and finished binaries are moved into the cache under their content
# key.

.brmscuda_scratch_dir <- function(tag = "run") {
  d <- tempfile(paste0("brmscuda_", tag, "_"))
  if (!dir.create(d, recursive = TRUE, showWarnings = FALSE)) {
    stop("brmscuda: cannot create temporary directory ", d, call. = FALSE)
  }
  d
}

.brmscuda_shq <- function(x) {
  shQuote(x, type = if (.Platform$OS.type == "windows") "cmd" else "sh")
}

# Move a finished binary `tmp` to its cache path `final`. If another session
# published the same key first, its (identical) file is kept. With
# `replace = TRUE` an existing file is moved aside first, which also works on
# Windows while the old library is loaded.
.brmscuda_publish <- function(tmp, final, replace = FALSE) {
  dir.create(dirname(final), recursive = TRUE, showWarnings = FALSE)
  if (file.exists(final)) {
    if (!replace) return(final)
    old <- tempfile(paste0(basename(final), ".old_"), tmpdir = dirname(final))
    suppressWarnings(file.rename(final, old))
    suppressWarnings(unlink(old))
  }
  # copy next to the target first: rename is atomic only within one volume
  part <- tempfile(paste0(basename(final), ".part_"), tmpdir = dirname(final))
  on.exit(suppressWarnings(unlink(part)), add = TRUE)
  if (!file.copy(tmp, part, overwrite = TRUE)) {
    stop("brmscuda: cannot write to cache directory ", dirname(final),
         call. = FALSE)
  }
  Sys.chmod(part, "0755")
  ok <- suppressWarnings(file.rename(part, final))
  if (!ok && !file.exists(final)) {
    stop("brmscuda: cannot move compiled file into the cache: ", final,
         call. = FALSE)
  }
  final
}

# Per-chain seeds seed + 1000 * (c - 1), wrapped into the integer range.
.brmscuda_chain_seeds <- function(seed, chains) {
  x <- rep(as.numeric(seed), each = chains) +
    1000 * rep(seq_len(chains) - 1, times = length(seed))
  as.integer(ifelse(x > .Machine$integer.max, x - .Machine$integer.max, x))
}

.brmscuda_dataset_seeds <- function(seeds, B) {
  if (length(seeds) == 1L) {
    if (is.na(seeds)) seeds <- sample.int(.Machine$integer.max, 1L)
    x <- as.numeric(seeds) + seq_len(B) - 1
    seeds <- ifelse(x > .Machine$integer.max, x - .Machine$integer.max, x)
  } else if (length(seeds) != B) {
    stop("brmscuda: 'seeds' must have length 1 or one entry per dataset",
         call. = FALSE)
  }
  if (anyNA(seeds)) stop("brmscuda: 'seeds' contains NA", call. = FALSE)
  as.integer(seeds)
}

# ---- compilation -------------------------------------------------------------

.brmscuda_nvcc_gencodes <- function(archs) {
  g <- unlist(lapply(archs, function(a)
    paste0("-gencode=arch=compute_", a, ",code=sm_", a)))
  max_arch <- archs[length(archs)]
  c(g, paste0("-gencode=arch=compute_", max_arch,
              ",code=compute_", max_arch))
}

.brmscuda_run_bat <- function(cmds) {
  bat <- tempfile("brmscuda_gen_", fileext = ".bat")
  writeLines(c("@echo off", cmds), bat)
  out <- system2("cmd.exe", c("/c", shQuote(bat, type = "cmd")),
                 stdout = TRUE, stderr = TRUE)
  status <- attr(out, "status") %||% 0L
  unlink(bat)
  list(status = status, out = out)
}

# Hash ONLY the headers actually #included by this model's generated sources
# (+ brmscuda_engine.cuh, and brmscuda_nuts.cuh for GPU builds), so adding new
# feature headers (brmscuda_gp.cuh, etc.) does NOT invalidate cached DLLs of
# models that don't include them.
.brmscuda_used_headers <- function(dir, model_f, base_hdrs) {
  txt <- paste(readLines(model_f, warn = FALSE), collapse = "\n")
  m <- gregexpr('#include\\s+"(brmscuda_[A-Za-z0-9_]+\\.cuh)"', txt, perl = TRUE)
  inc <- unique(sub('^#include\\s+"([^"]+)"$', "\\1", regmatches(txt, m)[[1L]]))
  all_h <- sort(unique(c(base_hdrs, inc)))
  c(file.path(dir, all_h), model_f)
}

# Compile one CUDA source file into a shared library, with `more` host sources and
# compiler `flags`.
.brmscuda_nvcc_dll <- function(run_f, dll, archs, more = character(), flags = character()) {
  if (.brmscuda_backend() == "hip") return(.brmscuda_hipcc_dll(run_f, dll, archs, more, flags))
  dir <- dirname(run_f)
  nvcc <- .find_nvcc()
  if (!nzchar(nvcc)) {
    stop(.no_compiler_message(), call. = FALSE)
  }
  .ensure_cuda_path_env(nvcc)
  gencodes <- .brmscuda_nvcc_gencodes(archs)
  if (.Platform$OS.type == "windows") {
    vcvars <- .find_vcvars64()
    if (!nzchar(vcvars)) {
      stop("brmscuda: vcvars64.bat not found; required by nvcc on Windows",
           call. = FALSE)
    }
    nvcc_win <- normalizePath(nvcc, winslash = "\\", mustWork = TRUE)
    run_win <- normalizePath(c(run_f, more), winslash = "\\", mustWork = TRUE)
    dll_win <- gsub("/", "\\\\", dll)
    nvcc_cmd <- paste(
      c(shQuote(nvcc_win, type = "cmd"), "-O3", "-std=c++17", "--shared", "-Werror", "cross-execution-space-call",
        flags, gencodes, "-Xcompiler", "\"/MD /EHsc /O2\"",
        shQuote(run_win, type = "cmd"), "-o", shQuote(dll_win, type = "cmd"),
        "-lcudart"),
      collapse = " ")
    res <- .brmscuda_run_bat(c(
      paste0("call ", shQuote(vcvars, type = "cmd"), " >nul"),
      "if errorlevel 1 exit /b 1",
      paste0("cd /d ", shQuote(dir, type = "cmd")),
      nvcc_cmd))
  } else {
    out <- system2(nvcc, c("-O3", "-std=c++17", "--shared", "-Werror", "cross-execution-space-call", flags, gencodes,
                           "-Xcompiler", "-fPIC", .brmscuda_shq(c(run_f, more)), "-o",
                           .brmscuda_shq(dll), "-lcudart"),
                   stdout = TRUE, stderr = TRUE)
    res <- list(status = attr(out, "status") %||% 0L, out = out)
  }
  if (res$status != 0L || !file.exists(dll)) {
    stop("brmscuda: compilation of a CUDA source failed:\n",
         paste(res$out, collapse = "\n"), call. = FALSE)
  }
  invisible(dll)
}

# Compiled library of one of the package's own .cu files, built once per set of `flags`.
.brmscuda_cached_dll <- function(file, what, headers = character(), flags = character()) {
  src <- file.path(.brmscuda_engine_src_dir(), file)
  headers <- file.path(.brmscuda_engine_src_dir(), headers)
  archs <- .detect_sm_archs()
  key <- .brmscuda_key(readLines(src, warn = FALSE), c(src, headers), extra = c(paste0("sm_", archs), flags, .brmscuda_hip_key()))
  final <- file.path(brmscuda_cache_dir(),
                     paste0(tools::file_path_sans_ext(file), "_", key, .Platform$dynlib.ext))
  if (!file.exists(final)) {
    message("brmscuda: compiling ", what, " (once)...")
    dir <- .brmscuda_scratch_dir("build")
    on.exit(unlink(dir, recursive = TRUE), add = TRUE)
    f <- file.path(dir, file)
    file.copy(c(src, headers), dir)
    dll <- file.path(dir, basename(final))
    .brmscuda_nvcc_dll(f, dll, archs, flags = flags)
    .brmscuda_publish(dll, final)
  }
  final
}

# Loads a library that is called with .Call() once: the addresses of its functions.
# Every such library keeps GPU memory for its next call; only the last one may.
.brmscuda_library <- function(key, prefix, functions, dll) {
  if (is.null(.BRMSCUDA_ENV[[key]])) {
    d <- dyn.load(dll)
    .BRMSCUDA_ENV[[key]] <- stats::setNames(lapply(functions, function(x)
      getNativeSymbolInfo(paste0(prefix, x), d)$address), functions)
  }
  last <- .BRMSCUDA_ENV$last_library
  if (!is.null(last) && last != key) .Call(.BRMSCUDA_ENV[[last]]$free, 0L)
  .BRMSCUDA_ENV$last_library <- key
  .BRMSCUDA_ENV[[key]]
}

# Compile the model engine DLL (nvcc, all detected SM archs).
.brmscuda_compile_engine <- function(ir, force = FALSE, quiet = FALSE) {
  # ALWAYS regenerate: content-addressed keys below pick up codegen changes
  dir <- .brmscuda_scratch_dir("build")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  brmscuda_codegen(ir, quiet = TRUE, dir = dir)
  if (.lm_fp32(ir)) .brmscuda_fp32_dir(dir)
  archs <- .detect_sm_archs()
  model_f <- file.path(dir, sprintf("model_%s.cuh", ir$structure_hash))
  hdrs <- .brmscuda_used_headers(dir, model_f,
                                 c("brmscuda_engine.cuh", "brmscuda_nuts.cuh"))
  run_f <- file.path(dir, sprintf("run_%s.cu", ir$structure_hash))
  key <- .brmscuda_key(readLines(run_f, warn = FALSE), hdrs,
                       extra = c(paste0("sm_", archs), .brmscuda_hip_key()))
  ext <- .Platform$dynlib.ext
  dll_cache <- file.path(.brmscuda_build_dir(ir),
                         paste0("brmscuda_engine_", key, ext))
  if (!force && file.exists(dll_cache)) return(dll_cache)
  dll <- file.path(dir, paste0("brmscuda_engine_", key, ext))

  if (!quiet) {
    message("brmscuda: compiling engine (",
            paste0(if (.brmscuda_backend() == "cuda") "sm_", archs, collapse = ", "), ")...")
  }

  .brmscuda_nvcc_dll(run_f, dll, archs)
  .brmscuda_publish(dll, dll_cache, replace = force)
}

# Compile the host-only CPU reference executable (cl on Windows, g++ else).
.brmscuda_compile_cpu_ref <- function(ir, force = FALSE, quiet = FALSE) {
  # ALWAYS regenerate: content-addressed keys below pick up codegen changes
  dir <- .brmscuda_scratch_dir("build")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  brmscuda_codegen(ir, quiet = TRUE, dir = dir)
  cpu_f <- file.path(dir, "cpu_ref_main.cpp")
  model_f <- file.path(dir, sprintf("model_%s.cuh", ir$structure_hash))
  hdrs <- .brmscuda_used_headers(dir, model_f, "brmscuda_engine.cuh")
  key <- .brmscuda_key(readLines(cpu_f, warn = FALSE), hdrs)
  exe_name <- if (.Platform$OS.type == "windows")
    paste0("cpu_ref_", key, ".exe") else paste0("cpu_ref_", key)
  exe_cache <- file.path(.brmscuda_build_dir(ir), exe_name)
  if (!force && file.exists(exe_cache)) return(exe_cache)
  exe <- file.path(dir, exe_name)

  if (!quiet) message("brmscuda: compiling CPU reference...")
  if (.Platform$OS.type == "windows") {
    vcvars <- .find_vcvars64()
    if (!nzchar(vcvars)) {
      stop("brmscuda: vcvars64.bat not found; required for the host build",
           call. = FALSE)
    }
    res <- .brmscuda_run_bat(c(
      paste0("call ", shQuote(vcvars, type = "cmd"), " >nul"),
      "if errorlevel 1 exit /b 1",
      paste0("cd /d ", shQuote(dir, type = "cmd")),
      paste0("cl /nologo /std:c++17 /EHsc /O2 cpu_ref_main.cpp /Fe:",
             shQuote(exe_name, type = "cmd"))))
  } else {
    out <- system2("g++", c("-O2", "-std=c++17", .brmscuda_shq(cpu_f), "-o",
                            .brmscuda_shq(exe)),
                   stdout = TRUE, stderr = TRUE)
    res <- list(status = attr(out, "status") %||% 0L, out = out)
  }
  if (res$status != 0L || !file.exists(exe)) {
    stop("brmscuda: CPU reference compilation failed:\n",
         paste(res$out, collapse = "\n"), call. = FALSE)
  }
  .brmscuda_publish(exe, exe_cache, replace = force)
}

# Compile the generic GPU runner once per toolchain (model-agnostic).
.brmscuda_compile_runner <- function(force = FALSE, quiet = FALSE) {
  src <- file.path(.brmscuda_engine_src_dir(), "gpu_runner.cpp")
  if (!file.exists(src)) stop("brmscuda: gpu_runner.cpp missing", call. = FALSE)
  key <- .brmscuda_key(readLines(src, warn = FALSE), src)
  exe_name <- paste0("brmscuda_gpu_runner_", key,
                     if (.Platform$OS.type == "windows") ".exe" else "")
  exe_cache <- file.path(brmscuda_cache_dir(), exe_name)
  if (!force && file.exists(exe_cache)) return(exe_cache)
  dir <- .brmscuda_scratch_dir("build")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  exe <- file.path(dir, exe_name)

  if (!quiet) message("brmscuda: compiling GPU runner...")
  if (.Platform$OS.type == "windows") {
    vcvars <- .find_vcvars64()
    if (!nzchar(vcvars)) {
      stop("brmscuda: vcvars64.bat not found; required for the host build",
           call. = FALSE)
    }
    src_win <- normalizePath(src, winslash = "\\", mustWork = TRUE)
    dir_win <- normalizePath(dir, winslash = "\\", mustWork = TRUE)
    res <- .brmscuda_run_bat(c(
      paste0("call ", shQuote(vcvars, type = "cmd"), " >nul"),
      "if errorlevel 1 exit /b 1",
      paste0("cd /d ", shQuote(dir_win, type = "cmd")),
      paste0("cl /nologo /std:c++17 /EHsc /O2 ",
             shQuote(src_win, type = "cmd"), " /Fe:",
             shQuote(exe_name, type = "cmd"))))
  } else {
    out <- system2("g++", c("-O2", "-std=c++17", "-pthread", .brmscuda_shq(src),
                            "-o", .brmscuda_shq(exe), "-ldl"),
                   stdout = TRUE, stderr = TRUE)
    res <- list(status = attr(out, "status") %||% 0L, out = out)
  }
  if (res$status != 0L || !file.exists(exe)) {
    stop("brmscuda: GPU runner compilation failed:\n",
         paste(res$out, collapse = "\n"), call. = FALSE)
  }
  .brmscuda_publish(exe, exe_cache, replace = force)
}

# ---- evaluation driver -------------------------------------------------------

.brmscuda_write_eval_data <- function(path, ir, n_q) {
  # NOTE: writeBin writes NATIVE endianness (little on all supported
  # platforms); the C++ side reads native bytes, so no byte-swap is needed.
  con <- file(path, "wb")
  on.exit(close(con), add = TRUE)
  writeBin(as.integer(ir$data$N), con, size = 4L)
  writeBin(as.integer(ir$Kc), con, size = 4L)
  writeBin(as.integer(n_q), con, size = 4L)
  writeBin(as.integer(ir$likelihood$has_trials), con, size = 4L)
  writeBin(as.vector(t(ir$data$Xc)), con, size = 8L)
  writeBin(as.numeric(ir$data$Y), con, size = 8L)
  if (isTRUE(ir$likelihood$has_trials)) {
    writeBin(as.integer(ir$data$trials), con, size = 4L)
  }
  # Optional RE block (P3.7 + item 4): int32 has_re | int32 T | per term
  # t = 1..T: int32 N_t | int32 M_t | int32 J_t[N] | float64 Z_t[M_t * N]
  # (flat: the M_t design columns concatenated column-major; only when
  # has_re == 1). The term-2 block exists only when T == 2; readers pass
  # nullptr/0 to the engine for missing terms.
  re <- ir$re
  writeBin(as.integer(!is.null(re)), con, size = 4L)
  if (!is.null(re)) {
    writeBin(min(as.integer(re$T), 2L), con, size = 4L)
    for (t in seq_len(min(re$T, 2L))) {
      writeBin(as.integer(c(re[[sprintf("N_%d", t)]],
                            re[[sprintf("M_%d", t)]])), con, size = 4L)
      writeBin(as.integer(re[[sprintf("J_%d", t)]]), con, size = 4L)
      writeBin(as.numeric(re[[sprintf("Z_%d", t)]]), con, size = 8L)
      # item 6 by block: int32 Nby_t (0 when the term has no by factor);
      # if >= 1, int32 Jby_t[N_t] (by level per group level).
      nby_field <- if (isTRUE(re$by_t[t])) as.integer(re$Nby_t[t]) else 0L
      writeBin(as.integer(nby_field), con, size = 4L)
      if (nby_field >= 1L) {
        writeBin(as.integer(re$Jby_t[[t]]), con, size = 4L)
      }
    }
  }
  # Item 11: optional offsets & weights blocks.
  has_off <- isTRUE(ir$likelihood$has_offsets)
  writeBin(as.integer(has_off), con, size = 4L)
  if (has_off) writeBin(as.numeric(ir$data$offsets), con, size = 8L)
  has_wt <- isTRUE(ir$likelihood$has_weights)
  writeBin(as.integer(has_wt), con, size = 4L)
  if (has_wt) writeBin(as.numeric(ir$data$weights), con, size = 8L)
  # IR v4 general extra pools trailer (Item 19+)
  .brmscuda_write_extra_pools(con, ir$data$obs_d, ir$data$obs_i,
                              ir$data$aux_d, ir$data$aux_i)
}

.brmscuda_write_extra_pools <- function(con, obs_d, obs_i, aux_d, aux_i) {
  n_od <- if (!is.null(obs_d) && ncol(obs_d) > 0L) as.integer(ncol(obs_d)) else 0L
  n_oi <- if (!is.null(obs_i) && ncol(obs_i) > 0L) as.integer(ncol(obs_i)) else 0L
  n_ad <- if (!is.null(aux_d) && length(aux_d) > 0L) as.integer(length(aux_d)) else 0L
  n_ai <- if (!is.null(aux_i) && length(aux_i) > 0L) as.integer(length(aux_i)) else 0L
  if (n_od > 0L || n_oi > 0L || n_ad > 0L || n_ai > 0L) {
    writeBin(as.integer(c(n_od, n_oi, n_ad, n_ai)), con, size = 4L)
    if (n_od > 0L) writeBin(as.vector(t(obs_d)), con, size = 8L)
    if (n_oi > 0L) writeBin(as.integer(as.vector(t(obs_i))), con, size = 4L)
    if (n_ad > 0L) writeBin(as.numeric(aux_d), con, size = 8L)
    if (n_ai > 0L) writeBin(as.integer(aux_i), con, size = 4L)
  }
}

#' Evaluate the generated engine's log-density + gradient at given q points
#'
#' Compiles on demand (host CPU reference when `device = NULL`, GPU engine
#' DLL + runner otherwise) and evaluates the model's FULL unconstrained
#' log-density (including constraint log-Jacobians and prior truncation
#' constants) and gradient w.r.t. the unconstrained vector q. This is the
#' primitive behind the G2 parity gate (plan section 8): compare against
#' cmdstanr's `log_prob`/`grad_log_prob` at identical q.
#'
#' @param ir An IR list from [brmscuda_ir()].
#' @param q Numeric matrix `n_q x D` of UNCONSTRAINED parameter vectors
#'   (or a length-D vector for a single point).
#' @param device CUDA device index for GPU evaluation, or `NULL` (default)
#'   for the host CPU reference.
#' @param force Logical; force recompilation.
#' @param quiet Logical; suppress build messages.
#' @param precision `"double"` (default) evaluates the general double precision
#'   engine; `"auto"` evaluates the engine that sampling with
#'   `precision = "auto"` would use.
#' @return A list with `lp` (numeric, length n_q) and `grad` (numeric
#'   matrix n_q x D).
#' @export
brmscuda_eval_logp_grad <- function(ir, q, device = NULL, force = FALSE,
                                    quiet = FALSE,
                                    precision = c("double", "auto")) {
  .brmscuda_eval(ir, q, device, force, quiet, match.arg(precision))
}

# native: q uses the engine's own parametrisation of exact GPs.
.brmscuda_eval <- function(ir, q, device, force, quiet, precision, native = FALSE) {
  if (!is.list(ir) || is.null(ir$structure_hash)) {
    stop("brmscuda: 'ir' must be a brmscuda_ir() result", call. = FALSE)
  }
  q <- .brmscuda_as_q_matrix(ir, q)
  n_q <- nrow(q)
  .check_devices_exist(device)
  if (precision == "auto") {
    p0 <- list(.batch_pack_ir(ir))
    ex <- .brmscuda_linear(ir, p0)
    if (!is.null(ex$ir$linear$gpx) && !native) {
      return(.lm_gpx_eval(ir, p0, q, device, force, quiet))
    }
    if (!is.null(ex)) ir <- ex$ir
  }

  dir <- .brmscuda_scratch_dir("eval")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  data_f <- file.path(dir, "eval_data.bin")
  q_f <- file.path(dir, "eval_q.bin")
  out_f <- file.path(dir, "eval_out.bin")
  .brmscuda_write_eval_data(data_f, ir, n_q)

  qcon <- file(q_f, "wb")
  writeBin(as.vector(t(q)), qcon, size = 8L)
  close(qcon)

  if (is.null(device)) {
    exe <- .brmscuda_compile_cpu_ref(ir, force = force, quiet = quiet)
    out <- system2(exe, .brmscuda_shq(c(data_f, q_f, out_f)), stdout = TRUE, stderr = TRUE)
    status <- attr(out, "status") %||% 0L
  } else {
    dll <- .brmscuda_compile_engine(ir, force = force, quiet = quiet)
    runner <- .brmscuda_compile_runner(force = force, quiet = quiet)
    out <- system2(runner, c(.brmscuda_shq(c(dll, data_f, q_f, out_f)),
                             as.character(device)),
                   stdout = TRUE, stderr = TRUE)
    status <- attr(out, "status") %||% 0L
  }
  if (status != 0L || !file.exists(out_f)) {
    stop("brmscuda: evaluation failed (status ", status, "):\n",
         paste(out, collapse = "\n"), call. = FALSE)
  }

  res <- readBin(out_f, what = "double", n = n_q + n_q * ir$D,
                 size = 8L, endian = "little")
  if (length(res) != n_q + n_q * ir$D) {
    stop("brmscuda: evaluation output truncated", call. = FALSE)
  }
  lp <- res[seq_len(n_q)]
  grad <- matrix(res[-seq_len(n_q)], nrow = n_q, byrow = TRUE)
  list(lp = lp, grad = grad)
}

.brmscuda_as_q_matrix <- function(ir, q) {
  D <- as.integer(ir$D)
  if (is.vector(q) && length(q) == D) {
    q <- matrix(q, nrow = 1L)
  }
  q <- as.matrix(q)
  storage.mode(q) <- "double"
  if (ncol(q) != D) {
    stop("brmscuda: q must have ", D, " column(s) (IR D=", D, "), got ",
         ncol(q), call. = FALSE)
  }
  if (any(!is.finite(q))) {
    stop("brmscuda: q contains non-finite values", call. = FALSE)
  }
  q
}

# ---- sampling driver ---------------------------------------------------------

# Binary config for gpu_runner sample mode. Layout (see gpu_runner.cpp header):
#   int32 n_chains | N | KC | n_warmup | n_post | thin | has_trials |
#         max_treedepth | float64 adapt_delta | int32 seeds[n_chains] |
#   float64 Xc_row[N*KC] (row-major) | float64 Y[N] | int32 trials[N]? |
#   int32 has_re | int32 T | per-term int32 N_t | int32 M_t |
#         int32 J_t[N] | float64 Z_t[M_t * N]?  (flat; term-2 block only when T == 2)
.brmscuda_write_sample_config <- function(path, ir, chains, warmup, draws,
                                          thin, adapt_delta, max_treedepth,
                                          seeds) {
  con <- file(path, "wb")
  on.exit(close(con), add = TRUE)
  writeBin(as.integer(c(chains, ir$data$N, ir$Kc, warmup, draws, thin,
                        as.integer(ir$likelihood$has_trials),
                        max_treedepth)), con, size = 4L)
  writeBin(as.numeric(adapt_delta), con, size = 8L)
  writeBin(as.integer(seeds), con, size = 4L)
  writeBin(as.vector(t(ir$data$Xc)), con, size = 8L)
  writeBin(as.numeric(ir$data$Y), con, size = 8L)
  if (isTRUE(ir$likelihood$has_trials)) {
    writeBin(as.integer(ir$data$trials), con, size = 4L)
  }
  # Optional RE block (P3.7 + item 4): int32 has_re | int32 T | per term
  # t = 1..T: int32 N_t | int32 M_t | int32 J_t[N] | float64 Z_t[M_t * N]
  # (flat; only when has_re == 1; see .brmscuda_write_eval_data).
  re <- ir$re
  writeBin(as.integer(!is.null(re)), con, size = 4L)
  if (!is.null(re)) {
    writeBin(min(as.integer(re$T), 2L), con, size = 4L)
    for (t in seq_len(min(re$T, 2L))) {
      writeBin(as.integer(c(re[[sprintf("N_%d", t)]],
                            re[[sprintf("M_%d", t)]])), con, size = 4L)
      writeBin(as.integer(re[[sprintf("J_%d", t)]]), con, size = 4L)
      writeBin(as.numeric(re[[sprintf("Z_%d", t)]]), con, size = 8L)
      # item 6 by block: int32 Nby_t (0 when the term has no by factor);
      # if >= 1, int32 Jby_t[N_t] (by level per group level).
      nby_field <- if (isTRUE(re$by_t[t])) as.integer(re$Nby_t[t]) else 0L
      writeBin(as.integer(nby_field), con, size = 4L)
      if (nby_field >= 1L) {
        writeBin(as.integer(re$Jby_t[[t]]), con, size = 4L)
      }
    }
  }
  # Item 11: optional offsets & weights blocks.
  has_off <- isTRUE(ir$likelihood$has_offsets)
  writeBin(as.integer(has_off), con, size = 4L)
  if (has_off) writeBin(as.numeric(ir$data$offsets), con, size = 8L)
  has_wt <- isTRUE(ir$likelihood$has_weights)
  writeBin(as.integer(has_wt), con, size = 4L)
  if (has_wt) writeBin(as.numeric(ir$data$weights), con, size = 8L)
  # IR v4 general extra pools trailer (Item 19+)
  .brmscuda_write_extra_pools(con, ir$data$obs_d, ir$data$obs_i,
                              ir$data$aux_d, ir$data$aux_i)
}

#' Run the generated NUTS sampler on the GPU
#'
#' Compiles the model engine on demand and runs the full generic-D NUTS
#' sampler (inst/cuda/engine/brmscuda_nuts.cuh: one cooperative 128-thread
#' block per chain, Stan-default dual-averaging adaptation, windowed metric
#' updates; chains start at U(-2, 2) on the unconstrained scale, moved and stretched to
#' the scale of the data where that is far from 1) via the generic
#' gpu_runner. Returns UNCONSTRAINED draws (the engine's native scale) plus
#' the per-draw diagnostics of Stan's `nuts_params` set. Constrain the draws
#' with the model's transforms before comparing to Stan/brms output.
#'
#' @param ir An IR list from [brmscuda_ir()].
#' @param chains Number of Markov chains (one GPU block each).
#' @param warmup Warmup iterations per chain.
#' @param draws Post-warmup iterations retained per chain (thinning applied).
#' @param thin Thinning interval.
#' @param adapt_delta Target acceptance probability (Stan default 0.8).
#' @param max_treedepth Maximum tree depth (Stan default 10).
#' @param seed Integer base seed; chain `c` uses `seed + 1000 * (c - 1)`.
#' @param device CUDA device index.
#' @param metric Mass-matrix geometry: `"diag_e"` (default) or `"dense_e"`
#'   (`D <= 64`).
#' @param force Logical; force recompilation.
#' @param quiet Logical; suppress build messages.
#' @param precision Arithmetic of the general engine: `"auto"` (default) lets
#'   models with a linear predictor sample in single precision, from sufficient
#'   statistics where possible (gaussian and lognormal), which is much faster on
#'   consumer GPUs. Models without a fast path use double precision, and so do data
#'   that need more digits: the sampler measures the rounding errors of the log
#'   density, and if they are large enough to matter the run is repeated in double
#'   precision. `"double"` uses it for every model.
#' @return A list with `draws_q` (matrix (chains * draws) x D, chain-major,
#'   UNCONSTRAINED), `lp`, `stepsize`, `energy`, `accept` (numeric, chains *
#'   draws), `divergent`, `treedepth`, `n_leapfrog` (integer, chains *
#'   draws), `init_fail` (integer, chains; 1 = initialisation failed), and
#'   `meta` (list of the run configuration incl. `structure_hash`).
#'
#' @export
brmscuda_sample <- function(ir, chains = 4L, warmup = 1000L, draws = 1000L,
                            thin = 1L, adapt_delta = 0.8, max_treedepth = 10L,
                            seed = 123L, device = 0L,
                            metric = c("diag_e", "dense_e"),
                            force = FALSE, quiet = FALSE,
                            precision = c("auto", "double")) {
  precision <- match.arg(precision)
  metric <- match.arg(metric)
  if (!is.list(ir) || is.null(ir$structure_hash)) {
    stop("brmscuda: 'ir' must be a brmscuda_ir() result", call. = FALSE)
  }
  if (identical(metric, "dense_e") && as.integer(ir$D) > 64L) {
    stop("brmscuda: metric = 'dense_e' supports D <= 64 (got D = ", ir$D,
         "); use metric = 'diag_e'", call. = FALSE)
  }
  chains <- as.integer(chains); warmup <- as.integer(warmup)
  draws <- as.integer(draws); thin <- as.integer(thin)
  max_treedepth <- as.integer(max_treedepth)
  td_packed <- max_treedepth + if (identical(metric, "dense_e")) 256L else 0L
  if (chains < 1L || warmup < 1L || draws < 1L || thin < 1L) {
    stop("brmscuda: chains/warmup/draws/thin must be >= 1", call. = FALSE)
  }
  if (!is.finite(adapt_delta) || adapt_delta <= 0 || adapt_delta >= 1) {
    stop("brmscuda: adapt_delta must be in (0, 1)", call. = FALSE)
  }
  if (length(seed) != 1L) stop("brmscuda: 'seed' must be one number", call. = FALSE)
  if (is.na(seed)) seed <- sample.int(.Machine$integer.max, 1L)
  seeds <- .brmscuda_chain_seeds(seed, chains)
  hash0 <- ir$structure_hash
  ir0 <- ir
  p0 <- .batch_pack_ir(ir)
  if (precision == "auto") {
    ex <- .brmscuda_linear(ir, list(p0))
    if (!is.null(ex)) ir <- ex$ir
  }
  ir$data$aux_d <- .brmscuda_add_start(ir$data$aux_d, ir0, p0)
  to_brms <- function(q) {
    if (is.null(ir$linear$gpx)) q else .lm_gpx_rotate(ir0, list(p0), q)
  }

  dir <- .brmscuda_scratch_dir("sample")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  cfg_f <- file.path(dir, "sample_cfg.bin")
  out_f <- file.path(dir, "sample_out.bin")
  .brmscuda_write_sample_config(cfg_f, ir, chains, warmup, draws, thin,
                                adapt_delta, td_packed, seeds)

  dll <- .brmscuda_compile_engine(ir, force = force, quiet = quiet)
  runner <- .brmscuda_compile_runner(force = force, quiet = quiet)
  out <- suppressWarnings(system2(runner,
                                  c("sample", .brmscuda_shq(c(dll, cfg_f, out_f)),
                                    as.character(device)),
                                  stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status") %||% 0L
  if (status != 0L || !file.exists(out_f)) {
    stop("brmscuda: sampling failed (status ", status, "):\n",
         paste(out, collapse = "\n"), call. = FALSE)
  }

  # Output layout (gpu_runner sample mode): draws[n_out*D] | lp | stepsize |
  # energy | accept (float64 blocks) | divergent | treedepth | n_leapfrog |
  # init_fail (int32 blocks). One connection: readBin(path) would reopen.
  n_out <- chains * draws
  D <- as.integer(ir$D)
  n_f64 <- n_out * (D + 4L)
  n_i32 <- 3L * n_out + chains
  con <- file(out_f, "rb")
  on.exit(close(con), add = TRUE, after = FALSE)
  res <- readBin(con, what = "double", n = n_f64, size = 8L,
                 endian = "little")
  res_i <- readBin(con, what = "integer", n = n_i32, size = 4L,
                   endian = "little")
  if (length(res) != n_f64 || length(res_i) != n_i32) {
    stop("brmscuda: sampling output truncated (got ", length(res), "/",
         n_f64, " doubles, ", length(res_i), "/", n_i32, " ints)",
         call. = FALSE)
  }

  if (any(utils::tail(res_i, chains) == 2L)) {
    if (!quiet) message("brmscuda: these data need double precision; sampling again with it.")
    return(brmscuda_sample(ir0, chains = chains, warmup = warmup, draws = draws, thin = thin,
                           adapt_delta = adapt_delta, max_treedepth = max_treedepth, seed = seed,
                           device = device, metric = metric, force = force, quiet = quiet,
                           precision = "double"))
  }

  o <- n_out * D
  list(
    draws_q = to_brms(matrix(res[seq_len(o)], nrow = n_out, byrow = TRUE)),
    lp = res[o + seq_len(n_out)],
    stepsize = res[o + n_out + seq_len(n_out)],
    energy = res[o + 2L * n_out + seq_len(n_out)],
    accept = res[o + 3L * n_out + seq_len(n_out)],
    divergent = res_i[seq_len(n_out)],
    treedepth = res_i[n_out + seq_len(n_out)],
    n_leapfrog = res_i[2L * n_out + seq_len(n_out)],
    init_fail = res_i[3L * n_out + seq_len(chains)],
    meta = list(structure_hash = hash0, engine = .brmscuda_engine_label(ir),
                D = D, chains = chains,
                warmup = warmup, draws = draws, thin = thin,
                adapt_delta = adapt_delta, max_treedepth = max_treedepth,
                metric = metric, seed = seed, device = device)
  )
}

# Write binary batch config for `gpu_runner batch`.
# `packed` is a list of per-dataset data lists (each with N, Xc, Y, trials,
# offsets, weights, re_J, re_Z, re_Jby).
.brmscuda_write_batch_config <- function(path, ir, packed, chains, warmup,
                                         draws, thin, adapt_delta,
                                         max_treedepth, seeds_all) {
  B <- length(packed)
  N_vec <- vapply(packed, function(p) as.integer(p$N), integer(1))
  con <- file(path, "wb")
  on.exit(close(con), add = TRUE)
  writeBin(as.integer(c(B, chains, ir$Kc, warmup, draws, thin,
                        as.integer(ir$likelihood$has_trials),
                        max_treedepth)), con, size = 4L)
  writeBin(as.numeric(adapt_delta), con, size = 8L)
  writeBin(as.integer(N_vec), con, size = 4L)
  writeBin(as.integer(seeds_all), con, size = 4L)
  if (ir$Kc > 0L) {
    for (b in seq_len(B)) {
      writeBin(as.vector(t(packed[[b]]$Xc)), con, size = 8L)
    }
  }
  for (b in seq_len(B)) {
    writeBin(as.numeric(packed[[b]]$Y), con, size = 8L)
  }
  if (isTRUE(ir$likelihood$has_trials)) {
    for (b in seq_len(B)) {
      writeBin(as.integer(packed[[b]]$trials), con, size = 4L)
    }
  }
  re <- ir$re
  writeBin(as.integer(!is.null(re)), con, size = 4L)
  if (!is.null(re)) {
    writeBin(min(as.integer(re$T), 2L), con, size = 4L)
    for (t in seq_len(min(re$T, 2L))) {
      N_t <- as.integer(re[[sprintf("N_%d", t)]])
      M_t <- as.integer(re[[sprintf("M_%d", t)]])
      writeBin(as.integer(c(N_t, M_t)), con, size = 4L)
      for (b in seq_len(B)) {
        writeBin(as.integer(packed[[b]]$re_J[[t]]), con, size = 4L)
      }
      for (b in seq_len(B)) {
        writeBin(as.numeric(packed[[b]]$re_Z[[t]]), con, size = 8L)
      }
      nby_field <- if (isTRUE(re$by_t[t])) as.integer(re$Nby_t[t]) else 0L
      writeBin(as.integer(nby_field), con, size = 4L)
      if (nby_field >= 1L) {
        for (b in seq_len(B)) {
          writeBin(as.integer(packed[[b]]$re_Jby[[t]]), con, size = 4L)
        }
      }
    }
  }
  has_off <- isTRUE(ir$likelihood$has_offsets)
  writeBin(as.integer(has_off), con, size = 4L)
  if (has_off) {
    for (b in seq_len(B)) writeBin(as.numeric(packed[[b]]$offsets), con, size = 8L)
  }
  has_wt <- isTRUE(ir$likelihood$has_weights)
  writeBin(as.integer(has_wt), con, size = 4L)
  if (has_wt) {
    for (b in seq_len(B)) writeBin(as.numeric(packed[[b]]$weights), con, size = 8L)
  }
  # IR v4 general extra pools trailer (Item 19+)
  p1 <- packed[[1L]]
  n_od <- if (!is.null(p1$obs_d) && ncol(p1$obs_d) > 0L) as.integer(ncol(p1$obs_d)) else 0L
  n_oi <- if (!is.null(p1$obs_i) && ncol(p1$obs_i) > 0L) as.integer(ncol(p1$obs_i)) else 0L
  n_ad <- if (!is.null(p1$aux_d) && length(p1$aux_d) > 0L) as.integer(length(p1$aux_d)) else 0L
  n_ai <- if (!is.null(p1$aux_i) && length(p1$aux_i) > 0L) as.integer(length(p1$aux_i)) else 0L
  if (n_od > 0L || n_oi > 0L || n_ad > 0L || n_ai > 0L) {
    writeBin(as.integer(c(n_od, n_oi, n_ad, n_ai)), con, size = 4L)
    if (n_od > 0L) {
      for (b in seq_len(B)) writeBin(as.vector(t(packed[[b]]$obs_d)), con, size = 8L)
    }
    if (n_oi > 0L) {
      for (b in seq_len(B)) writeBin(as.integer(as.vector(t(packed[[b]]$obs_i))), con, size = 4L)
    }
    if (n_ad > 0L) {
      for (b in seq_len(B)) writeBin(as.numeric(packed[[b]]$aux_d), con, size = 8L)
    }
    if (n_ai > 0L) {
      for (b in seq_len(B)) writeBin(as.integer(packed[[b]]$aux_i), con, size = 4L)
    }
  }
}

#' Run the generated NUTS sampler in batch across B datasets on GPU
#'
#' Compiles the model structure ONCE and launches `B * chains` concurrent
#' CUDA blocks in lockstep with ragged per-dataset observation counts `N_b`.
#' Batches too large for GPU memory are split automatically, and with several
#' `devices` each GPU takes the next range of datasets as soon as it is free.
#' The draws of a dataset depend only on its seed, not on the split. GPUs of
#' different generations can round differently, which changes the last digits.
#' With `precision = "auto"`, the datasets for which single precision turns out to be
#' too coarse are sampled again in double precision.
#'
#' @param ir Template IR from [brmscuda_ir()] (defines model structure & priors).
#' @param packed List of length `B` of per-dataset data records (`N`, `Xc`, `Y`,
#'   and optional `trials`, `offsets`, `weights`, `re_J`, `re_Z`, `re_Jby`).
#' @param chains,warmup,draws,thin,adapt_delta,max_treedepth,device,metric,force,quiet
#'   MCMC controls (see [brmscuda_sample()]).
#' @param seeds Integer vector of length `B` (base seed per dataset).
#' @param devices Optional integer vector of 0-based CUDA device IDs for
#'   concurrent multi-GPU sharding (overrides `device` when supplied).
#' @param device_weights Optional numeric vector of relative device speeds
#'   (default: estimated from [cuda_devices()]); sets only the size of the ranges
#'   handed out, so it affects run time but never results.
#' @param summary_only Logical; if `TRUE`, computes per-dataset diagnostics
#'   (`max_rhat`, `mean_lf`, `n_div`, `init_fail_b`) directly in C++ without
#'   writing raw posterior draws to disk (default `FALSE`).
#' @param precision `"auto"` (default) or `"double"`, see [brmscuda_sample()].
#' @return A list with `draws_q` (`(B * chains * draws) x D`), `lp`, `stepsize`,
#'   `energy`, `accept`, `divergent`, `treedepth`, `n_leapfrog`, `init_fail`
#'   (`B * chains`), `gpu_ms`, and `meta`.
#' @export
brmscuda_sample_batch <- function(ir, packed, chains = 4L, warmup = 1000L,
                                  draws = 1000L, thin = 1L, adapt_delta = 0.8,
                                  max_treedepth = 10L, seeds = 123L,
                                  device = 0L, devices = NULL,
                                  device_weights = NULL,
                                  metric = c("diag_e", "dense_e"),
                                  summary_only = FALSE,
                                  force = FALSE, quiet = FALSE,
                                  precision = c("auto", "double")) {
  precision <- match.arg(precision)
  metric <- match.arg(metric)
  if (!is.list(ir) || is.null(ir$structure_hash)) {
    stop("brmscuda: 'ir' must be a brmscuda_ir() result", call. = FALSE)
  }
  if (identical(metric, "dense_e") && as.integer(ir$D) > 64L) {
    stop("brmscuda: metric = 'dense_e' supports D <= 64 (got D = ", ir$D,
         "); use metric = 'diag_e'", call. = FALSE)
  }
  B <- length(packed)
  if (B < 1L) stop("brmscuda: 'packed' must be non-empty", call. = FALSE)
  chains <- as.integer(chains); warmup <- as.integer(warmup)
  draws <- as.integer(draws); thin <- as.integer(thin)
  max_treedepth <- as.integer(max_treedepth)
  td_packed <- max_treedepth + if (identical(metric, "dense_e")) 256L else 0L
  seeds <- .brmscuda_dataset_seeds(seeds, B)
  if (chains < 1L || warmup < 1L || draws < 1L || thin < 1L) {
    stop("brmscuda: chains/warmup/draws/thin must be >= 1", call. = FALSE)
  }

  dw <- .brmscuda_devices_and_weights(if (is.null(devices)) device else devices, device_weights)
  devs <- dw$devices
  w <- dw$weights

  hash0 <- ir$structure_hash
  ir0 <- ir
  packed0 <- packed
  if (precision == "auto") {
    ex <- .brmscuda_linear(ir, packed)
    if (!is.null(ex)) {
      ir <- ex$ir
      packed <- ex$packed
    }
  }
  for (b in seq_len(B)) packed[[b]]$aux_d <- .brmscuda_add_start(packed[[b]]$aux_d, ir0, packed0[[b]])
  dll <- .brmscuda_compile_engine(ir, force = force, quiet = quiet)
  runner <- .brmscuda_compile_runner(force = force, quiet = quiet)

  # One runner process drives all devices: it hands contiguous dataset ranges to
  # each GPU as it becomes free, splits launches that would not fit in device
  # memory, and writes the results in dataset order. Draws depend only on the
  # dataset seed and the chain index, never on the device or launch.
  dir <- .brmscuda_scratch_dir("batch")
  on.exit(unlink(dir, recursive = TRUE), add = TRUE)
  cfg_f <- file.path(dir, "cfg.bin")
  out_f <- file.path(dir, "out.bin")
  .brmscuda_write_batch_config(cfg_f, ir, packed, chains, warmup, draws, thin,
                               adapt_delta, td_packed,
                               .brmscuda_chain_seeds(seeds, chains))
  t0 <- proc.time()[["elapsed"]]
  out <- suppressWarnings(system2(runner,
                                  c(if (isTRUE(summary_only)) "batch_summary" else "batch",
                                    .brmscuda_shq(c(dll, cfg_f, out_f)),
                                    paste(devs, collapse = ","),
                                    paste(format(w, digits = 6, trim = TRUE,
                                                 scientific = FALSE), collapse = ",")),
                                  stdout = TRUE, stderr = TRUE))
  wall_ms <- (proc.time()[["elapsed"]] - t0) * 1000
  status <- attr(out, "status") %||% 0L
  if (status != 0L || !file.exists(out_f)) {
    stop("brmscuda: batch sampling failed (status ", status, "):\n",
         paste(out, collapse = "\n"), call. = FALSE)
  }

  D <- as.integer(ir$D)
  con <- file(out_f, "rb")
  on.exit(close(con), add = TRUE, after = FALSE)
  rd <- function(n) {
    v <- readBin(con, what = "double", n = n, size = 8L)
    if (length(v) != n) stop("brmscuda: batch output truncated", call. = FALSE)
    v
  }
  ri <- function(n) {
    v <- readBin(con, what = "integer", n = n, size = 4L)
    if (length(v) != n) stop("brmscuda: batch output truncated", call. = FALSE)
    v
  }
  dev_ms <- rd(length(devs))
  dev_count <- ri(length(devs))
  meta <- list(structure_hash = hash0, engine = .brmscuda_engine_label(ir),
               B = B, D = D,
               chains = chains, warmup = warmup, draws = draws, thin = thin,
               adapt_delta = adapt_delta, max_treedepth = max_treedepth,
               metric = metric, seeds = seeds, devices = devs,
               shard_counts = dev_count, wall_ms = wall_ms)
  # Datasets for which single precision is too coarse, sampled again in double precision
  again <- function(bad) {
    if (!quiet) message("brmscuda: ", length(bad), " of ", B, " dataset(s) need double precision; ",
                        "sampling them again with it.")
    brmscuda_sample_batch(ir0, packed0[bad], chains = chains, warmup = warmup, draws = draws,
                          thin = thin, adapt_delta = adapt_delta, max_treedepth = max_treedepth,
                          seeds = seeds[bad], devices = devs, device_weights = w, metric = metric,
                          summary_only = summary_only, force = force, quiet = quiet,
                          precision = "double")
  }
  if (isTRUE(summary_only)) {
    res <- list(summary_only = TRUE, max_rhat = rd(B), mean_lf = rd(B),
                n_div = ri(B), init_fail_b = ri(B), gpu_ms = dev_ms,
                meta = meta)
    bad <- which(res$init_fail_b < 0L)
    if (length(bad)) {
      r2 <- again(bad)
      for (k in c("max_rhat", "mean_lf", "n_div", "init_fail_b")) res[[k]][bad] <- r2[[k]]
      res$gpu_ms <- res$gpu_ms + r2$gpu_ms
      res$meta$double <- bad
    }
    return(res)
  }
  n_out <- as.numeric(B) * chains * draws
  q <- matrix(rd(n_out * D), nrow = n_out, byrow = TRUE)
  res <- list(
    draws_q = NULL,
    lp = rd(n_out), stepsize = rd(n_out), energy = rd(n_out),
    accept = rd(n_out), divergent = ri(n_out), treedepth = ri(n_out),
    n_leapfrog = ri(n_out), init_fail = ri(B * chains),
    gpu_ms = dev_ms, meta = meta
  )
  bad <- which(colSums(matrix(res$init_fail == 2L, nrow = chains)) > 0)
  good <- setdiff(seq_len(B), bad)
  rows <- function(b, n) as.vector(outer(seq_len(n), (b - 1) * n, `+`))
  if (!is.null(ir$linear$gpx) && length(good)) {
    k <- rows(good, chains * draws)
    q[k, ] <- .lm_gpx_rotate(ir0, packed0[good], q[k, , drop = FALSE])
  }
  if (length(bad)) {
    r2 <- again(bad)
    k <- rows(bad, chains * draws)
    q[k, ] <- r2$draws_q
    for (v in c("lp", "stepsize", "energy", "accept", "divergent", "treedepth", "n_leapfrog")) {
      res[[v]][k] <- r2[[v]]
    }
    res$init_fail[rows(bad, chains)] <- r2$init_fail
    res$gpu_ms <- res$gpu_ms + r2$gpu_ms
    res$meta$double <- bad
  }
  res$draws_q <- q
  res
}
