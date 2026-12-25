# Model IR builder for the brmscuda general GPU backend (plan section 3.2).
#
# Builds a versioned, plain-list IR from three brms sources:
#   1. `brm(empty = TRUE)` skeleton  -> resolved prior table + family object
#   2. `brms::standata(...)`          -> data (X, Y, trials, K, Kc)
#   3. `prior_summary(skel)`          -> RESOLVED priors (user overrides +
#      data-dependent defaults; `get_prior()` is defaults-only and is NOT
#      used — see R/prior_parse.R header)
#
# Central rule (plan section 3.1): the IR's parameter layout mirrors the Stan
# program brms generates EXACTLY (names, order, transforms):
#   vector[Kc] b        (centered design Xc = X[,-1] - means_X)   [if intercept]
#   vector[K]  b        (raw design X)                            [if no intercept]
#   real Intercept      (separate scalar; likelihood uses literal 0 when absent)
#   real<lower=0> sigma (gaussian family)
# Verified against brms 2.23.0 stancode() output
# probe_ir_semantics{,2}.out, 2026-12-10.
#
# Tier A0 scope (Phase 2): intercept + fixed effects, families
# gaussian(identity)/bernoulli(logit)/binomial(logit)/poisson(log).
# Everything else is detected up front and reported as unsupported so
# brm_cuda() can fall back to Stan (plan sections 1, 3.6).

# v2 (item 6): the C_engine_logp_grad / C_engine_run ABI grew Jby_t/Nby_t
# params (gr(g, by=) by-factor indicator), so every cached engine DLL must be
# invalidated — the structure hash carries ir_version, bumping it forces a
# one-time recompile of all models against the new ABI.
# v3 (item 11): engine ABI adds optional offsets/weights pointers.
# v4 (item 19): engine ABI adds general extra data pools (obs_d, obs_i, aux_d, aux_i).
.BRMSCUDA_IR_VERSION <- 4L
.BRMSCUDA_BRMS_PINNED <- "2.23.0"

# The engine reproduces the Stan programs of one brms version. Older versions are
# refused (brm_cuda() then falls back to Stan); newer ones work as long as brms
# keeps its parameterisation, so they only warn once per session.
.brmscuda_check_brms_version <- function(bv = as.character(utils::packageVersion("brms"))) {
  cmp <- utils::compareVersion(bv, .BRMSCUDA_BRMS_PINNED)
  if (cmp < 0) {
    stop("brmscuda: the GPU engine needs brms >= ", .BRMSCUDA_BRMS_PINNED,
         ", but brms ", bv, " is installed", call. = FALSE)
  }
  if (cmp > 0 && !isTRUE(.BRMSCUDA_ENV$brms_version_warned)) {
    .BRMSCUDA_ENV$brms_version_warned <- TRUE
    warning("brmscuda was validated against brms ", .BRMSCUDA_BRMS_PINNED,
            "; brms ", bv, " is installed. Compare a fit with brms::brm() before ",
            "relying on the results.", call. = FALSE)
  }
  invisible(NULL)
}

# Family codes — must match inst/cuda/engine/brmscuda_engine.cuh
.BRMSCUDA_FAMILY_CODES <- c(bernoulli = 0L, binomial = 1L, gaussian = 2L,
                            poisson = 3L, gamma = 4L, exponential = 5L,
                            geometric = 6L, lognormal = 7L, weibull = 8L,
                            negbinomial = 9L, negbinomial2 = 10L, beta = 11L,
                            student = 12L, skew_normal = 13L,
                            cumulative = 14L, sratio = 15L, cratio = 16L, acat = 17L,
                            categorical = 18L,
                            hurdle_poisson = 19L, hurdle_negbinomial = 20L,
                            hurdle_gamma = 21L, hurdle_lognormal = 22L,
                            zero_inflated_poisson = 23L,
                            zero_inflated_negbinomial = 24L,
                            zero_inflated_beta = 25L,
                            zero_one_inflated_beta = 26L,
                            asym_laplace = 27L,
                            frechet = 28L,
                            inverse.gaussian = 29L,
                            beta_binomial = 30L,
                            exgaussian = 31L,
                            zero_inflated_binomial = 32L,
                            zero_inflated_beta_binomial = 33L,
                            shifted_lognormal = 34L,
                            von_mises = 35L,
                            discrete_weibull = 36L,
                            zero_inflated_asym_laplace = 37L)
.BRMSCUDA_ORDINAL_FAMILIES <- c("cumulative", "sratio", "cratio", "acat")
.BRMSCUDA_ORDINAL_LINK_CODES <- c(logit = 0L, probit = 1L, cloglog = 2L,
                                   probit_approx = 3L, cauchit = 4L)
# Supported mean links per family: every link brms 2.23 accepts, except for the
# ordinal families. Links without a dedicated density go through
# inst/cuda/engine/brmscuda_links.cuh.
.BRMSCUDA_LINKS_POS <- c("log", "identity", "softplus", "squareplus")
.BRMSCUDA_LINKS_REAL <- c("identity", "log", "inverse", "softplus", "squareplus")
.BRMSCUDA_LINKS_UNIT <- c("logit", "probit", "probit_approx", "cloglog",
                          "cauchit", "softit", "identity", "log")
.BRMSCUDA_FAMILY_LINKS <- c(
  lapply(stats::setNames(nm = c("bernoulli", "binomial", "beta",
    "zero_inflated_beta", "zero_one_inflated_beta", "zero_inflated_binomial",
    "zero_inflated_beta_binomial")),
    function(f) .BRMSCUDA_LINKS_UNIT),
  lapply(stats::setNames(nm = c("gaussian", "student", "skew_normal")),
    function(f) unique(c(.BRMSCUDA_LINKS_REAL, .BRMSCUDA_LINKS_UNIT))),
  lapply(stats::setNames(nm = c("exgaussian", "asym_laplace",
    "zero_inflated_asym_laplace")), function(f) .BRMSCUDA_LINKS_REAL),
  lapply(stats::setNames(nm = c("poisson", "geometric", "negbinomial",
    "negbinomial2", "hurdle_poisson", "hurdle_negbinomial",
    "zero_inflated_poisson", "zero_inflated_negbinomial")),
    function(f) c(.BRMSCUDA_LINKS_POS, "sqrt")),
  lapply(stats::setNames(nm = c("gamma", "weibull", "exponential", "frechet",
    "hurdle_gamma")), function(f) c(.BRMSCUDA_LINKS_POS, "inverse")),
  lapply(stats::setNames(nm = c("lognormal", "hurdle_lognormal",
    "shifted_lognormal")), function(f) c("identity", "inverse")),
  list(
    beta_binomial = setdiff(.BRMSCUDA_LINKS_UNIT, "log"),
    discrete_weibull = setdiff(.BRMSCUDA_LINKS_UNIT, "log"),
    inverse.gaussian = c(.BRMSCUDA_LINKS_POS, "inverse", "1/mu^2"),
    von_mises = c("tan_half", "identity"),
    cumulative = c("logit", "probit", "probit_approx", "cloglog", "cauchit"),
    sratio = c("logit", "probit", "probit_approx", "cloglog", "cauchit"),
    cratio = c("logit", "probit", "probit_approx", "cloglog", "cauchit"),
    acat = c("logit", "probit", "probit_approx", "cloglog", "cauchit"),
    categorical = "logit"
  )
)
# Families with a GLOBAL dispersion/shape parameter: the parameter Stan
# declares after Intercept (before any RE block). `name` = the Stan parameter
# name, `lb` = its lower bound (Stan real<lower=lb>, LB transform). Item 8
# generalizes the previously hardcoded gaussian sigma to a family-driven
# descriptor, so non-gaussian families (gamma's shape) reuse the same slot.
# Families absent from this list have no global parameter.
.BRMSCUDA_FAMILY_GLOBAL <- list(
  gaussian     = list(name = "sigma", lb = 0),
  gamma        = list(name = "shape", lb = 0),
  lognormal    = list(name = "sigma", lb = 0),
  weibull      = list(name = "shape", lb = 0),
  negbinomial  = list(name = "shape", lb = 0),
  negbinomial2 = list(name = "sigma", lb = 0),
  beta         = list(name = "phi",   lb = 0),
  student      = list(name = "sigma", lb = 0),
  skew_normal  = list(name = "sigma", lb = 0),
  hurdle_poisson            = list(name = "hu",    lb = 0, ub = 1, transform = 3L),
  hurdle_negbinomial        = list(name = "shape", lb = 0),
  hurdle_gamma              = list(name = "shape", lb = 0),
  hurdle_lognormal          = list(name = "sigma", lb = 0),
  zero_inflated_poisson     = list(name = "zi",    lb = 0, ub = 1, transform = 3L),
  zero_inflated_negbinomial = list(name = "shape", lb = 0),
  zero_inflated_beta        = list(name = "phi",   lb = 0),
  zero_one_inflated_beta    = list(name = "phi",   lb = 0),
  asym_laplace              = list(name = "sigma", lb = 0),
  frechet                   = list(name = "nu",    lb = 1),
  inverse.gaussian          = list(name = "shape", lb = 0),
  beta_binomial             = list(name = "phi",   lb = 0),
  exgaussian                = list(name = "sigma", lb = 0),
  zero_inflated_binomial      = list(name = "zi", lb = 0, ub = 1, transform = 3L),
  zero_inflated_beta_binomial = list(name = "phi", lb = 0),
  shifted_lognormal           = list(name = "sigma", lb = 0),
  von_mises                   = list(name = "kappa", lb = 0),
  discrete_weibull            = list(name = "shape", lb = 0),
  zero_inflated_asym_laplace  = list(name = "sigma", lb = 0)
)
# Families with a SECOND global parameter (item 9b): declared immediately after
# the first global parameter in Stan (student: real<lower=1> nu; skew_normal:
# real alpha). Absent for 0/1-global families (generated code byte-identical).
.BRMSCUDA_FAMILY_GLOBAL2 <- list(
  student     = list(name = "nu",    lb = 1,    ub = Inf, transform = 1L),
  skew_normal = list(name = "alpha", lb = -Inf, ub = Inf, transform = 0L),
  hurdle_negbinomial        = list(name = "hu",  lb = 0, ub = 1, transform = 3L),
  hurdle_gamma              = list(name = "hu",  lb = 0, ub = 1, transform = 3L),
  hurdle_lognormal          = list(name = "hu",  lb = 0, ub = 1, transform = 3L),
  zero_inflated_negbinomial = list(name = "zi",  lb = 0, ub = 1, transform = 3L),
  zero_inflated_beta        = list(name = "zi",  lb = 0, ub = 1, transform = 3L),
  zero_one_inflated_beta    = list(name = "zoi", lb = 0, ub = 1, transform = 3L),
  asym_laplace              = list(name = "quantile", lb = 0, ub = 1, transform = 3L),
  exgaussian                = list(name = "beta",     lb = 0, ub = Inf, transform = 1L),
  zero_inflated_beta_binomial = list(name = "zi",       lb = 0, ub = 1, transform = 3L),
  zero_inflated_asym_laplace  = list(name = "quantile", lb = 0, ub = 1, transform = 3L),
  # ub is min(Y), filled in per dataset (runtime_ub)
  shifted_lognormal           = list(name = "ndt",      lb = 0, ub = NA_real_, transform = 3L)
)
# Families with a THIRD global parameter (Item 25: zero_one_inflated_beta coi).
.BRMSCUDA_FAMILY_GLOBAL3 <- list(
  zero_one_inflated_beta = list(name = "coi", lb = 0, ub = 1, transform = 3L),
  zero_inflated_asym_laplace = list(name = "zi", lb = 0, ub = 1, transform = 3L)
)

# standata elements the IR understands. Anything else (Xs/Zs smooths, Xgp GPs,
# offset, weights, cens_*, trunc_*, se, rate, thres, subset, ...) is an
# unsupported feature — the allowlist is the robust detector (version-tolerant,
# no Stan-text parsing). The J_*/Z_*/N_*/M_*/NC_* RE block (P3.7) is allowed
# through but validated (up to two group-level terms, M_t <= 2 diagonal
# coefficients) in .brmscuda_a0_check. Z_t_m is the m-th group-level design
# column (item 4: (1+x||g) has Z_1_1 = intercept + Z_1_2 = slope; standata is
# IDENTICAL for || and |, so the correlated form is rejected via the class-L
# prior row, not the standata).
# Distributional parameter (dpar) inverse-link codes — must match
# inst/cuda/engine/brmscuda_dpar.cuh (Item 19).
.BRMSCUDA_DPAR_LINK_CODES <- c(identity = 0L, log = 1L, logm1 = 2L, logit = 3L,
                               softplus = 4L, squareplus = 5L)
.BRMSCUDA_DPAR_NAMES <- c("sigma", "phi", "shape", "nu", "alpha",
                          "hu", "zi", "zoi", "coi",
                          "kappa", "ndt", "quantile", "beta")

.BRMSCUDA_STANDATA_ALLOWED <- c(
  "N", "Y", "K", "X", "Kc", "trials", "prior_only",
  "offsets", "weights", "denom",
  "cens", "rcens", "lb", "ub",
  "se", "sigma", "Nmi", "Jmi", "lbmi", "ubmi",
  "Kscales", "hs_df", "hs_df_global", "hs_df_slab",
  "hs_scale_global", "hs_scale_slab",
  "R2D2_mean_R2", "R2D2_prec_R2", "R2D2_cons_D2",
  "nthres", "disc", "Kcs", "Xcs",
  as.vector(outer(c("J_", "N_", "M_", "NC_", "Nby_", "Jby_"), 1:8, paste0)),
  unlist(lapply(.BRMSCUDA_DPAR_NAMES, function(dp)
    paste0(c("K_", "Kc_", "X_"), dp)), use.names = FALSE)
)

# Formula-level red flags (structure checks that standata alone cannot make:
# nonlinear formulas, mvbind, custom_family, still-unsupported dpars).
.BRMSCUDA_FORMULA_REJECT <- paste0(
  "nl\\s*=\\s*TRUE|custom_family|",
  "\\bdisc\\s*~|",
  "\\bbias\\s*~|\\bxi\\s*~"
)

# ---- support checking --------------------------------------------------------

# Returns list(unsupported = character(0) | <reasons>) for one IR build.
# fam_obj: the RESOLVED family from the brm(empty = TRUE) skeleton — brms
# accepts brmsfamily objects AND plain stats family objects (gaussian(),
# binomial(), poisson() are stats constructors; verified 2026-12-10), so the
# skeleton is the only reliable source for family/link.
# ps: the prior_summary() table. standata CANNOT distinguish the diagonal
# (1+x||g, item 4) from the correlated (1+x|g, item 5) form — both carry
# M_t = 2, NC_t = 1, identical Z columns — but
# brms adds a class-"L" prior row (lkj_corr_cholesky) for the correlated form
# only (probe_re_slope3.out). That row is the robust rejection signal.
# Number of group-level terms in brms standata (J_<t> or, for mm(), J_<t>_1).
.brmscuda_n_re_terms <- function(sd) {
  t <- 0L
  while (any(c(sprintf("J_%d", t + 1L), sprintf("J_%d_1", t + 1L)) %in% names(sd))) t <- t + 1L
  t
}

.brmscuda_a0_check <- function(fam_obj, sd, deparsed, ps) {
  reasons <- character(0)

  if (grepl(.BRMSCUDA_FORMULA_REJECT, deparsed, perl = TRUE)) {
    reasons <- c(reasons, "formula uses features not supported yet (nonlinear / mvbind / custom_family / unsupported dpars)")
    return(list(unsupported = reasons))
  }

  if (inherits(fam_obj, "customfamily")) {
    reasons <- c(reasons, sprintf("custom_family '%s' is not supported on GPU",
                                  fam_obj$name %||% fam_obj$family))
    return(list(unsupported = reasons))
  }

  fam <- fam_obj$family
  if (is.null(fam) || length(fam) != 1L || !(fam %in% names(.BRMSCUDA_FAMILY_CODES))) {
    reasons <- c(reasons, sprintf("family '%s' not supported yet",
                                  paste(fam %||% "unknown", collapse = "/")))
    return(list(unsupported = reasons))
  }
  link <- fam_obj$link
  supported_links <- .BRMSCUDA_FAMILY_LINKS[[fam]]
  if (!is.na(link) && !(link %in% supported_links)) {
    reasons <- c(reasons, sprintf(
      "family '%s' with link '%s' not supported yet (supported: %s)",
      fam, link, paste(supported_links, collapse = "/")))
  }

  unknown <- setdiff(names(sd), .BRMSCUDA_STANDATA_ALLOWED)
  # Item 20: allow smooth standata keys on mu (Ks, Xs, nb_i, knots_i, Zs_i_j)
  unknown <- unknown[!grepl("^(Ks|Xs|nb_[0-9]+|knots_[0-9]+|Zs_[0-9]+_[0-9]+)$", unknown)]
  # Item 21: allow GP / HSGP standata keys on mu
  unknown <- unknown[!grepl(
    "^(Kgp|Dgp|NBgp|Ngp|Nsubgp|Igp|Cgp|Jgp|Xgp|Xgp_prior|slambda|Lgp|dmax|cmeans)_[0-9]+(_[0-9]+)?$",
    unknown
  )]
  # Item 22/30: allow monotonic & measurement-error standata keys on mu
  unknown <- unknown[!grepl(
    "^(Ksp|Imo|Jmo|Xmo_[0-9]+|con_simo_[0-9]+|Csp_[0-9]+|Mme_1|NCme_1|Xn_[0-9]+|noise_[0-9]+)$",
    unknown
  )]
  if (length(sd$Jmo) > sum(grepl("^con_simo_[0-9]+$", names(sd)))) {
    reasons <- c(reasons, "mo(id = ) terms that share a simplex are not supported yet")
  }
  if (("Mme_1" %in% names(sd)) && ("Lme" %in% ps$class)) {
    reasons <- c(reasons, "correlated multiple me() terms (set_mecor(TRUE)) are not supported yet; use set_mecor(FALSE)")
  }
  # Item 24: allow categorical standata keys (ncat, K_mu*, Kc_mu*, X_mu*)
  if (identical(fam, "categorical")) {
    unknown <- unknown[!grepl("^(ncat|(K|Kc|X|offsets)_mu.+)$", unknown)]
  }
  # Item 31/32: allow multi-membership RE keys J_t_k, W_t_k, Z_t_m_k and
  # general M_t <= 8 + cross-dpar Z_t_<dp>_m keys (t in 1..8)
  unknown <- unknown[!grepl("^(J_[1-8]_[0-9]+|W_[1-8]_[0-9]+|Z_[1-8]_[1-8]_[0-9]+|Z_[1-8]_[1-8]|Z_[1-8]_[A-Za-z0-9_]+_[1-8])$", unknown)]
  if (length(unknown)) {
    reasons <- c(reasons, sprintf("standata element(s) not supported: %s",
                                  paste(unknown, collapse = ", ")))
  }

  # RE block (P3.7 + item 4): present iff standata carries J_1. Scope: up to
  # two group-level terms, each with M_t in 1..2 DIAGONAL (uncorrelated)
  # coefficients — item 3 added (1|g1)+(1|g2) and nested (1|g1/g2) (two
  # M_t == 1 terms); item 4 adds
  # (1+x||g), a single M_t == 2 term (intercept + slope) whose Stan program
  # is the diagonal branch of stan-predictor.R: sd_t = vector<lower=0>[M_t],
  # z_t = array[M_t] vector[N_t], r_t_m = sd_t[m] * z_t[m], one
  # std_normal_lpdf(z_t[m]) each, vectorised sd prior with -M_t*lccdf
  #. Correlated terms (1+x|g) carry the
  # SAME standata (M_t = 2, NC_t = 1) but brms adds a class-"L" prior row
  # (lkj_corr_cholesky) — rejected here until item 5. NC_t itself is NOT a
  # rejection signal (a diagonal M_t = 2 term has NC_t = 1). Families
  # gaussian/bernoulli/poisson/binomial (item 2: the RE layout, gather and
  # priors are family-agnostic — probe_re_families_layout.out).
  has_re1 <- ("J_1" %in% names(sd)) || ("J_1_1" %in% names(sd))
  n_re <- .brmscuda_n_re_terms(sd)
  N_obs <- if (is.null(sd$X)) as.integer(sd$N) else nrow(sd$X)
  if (has_re1 && fam == "categorical" && any(grepl("^(Nby_[0-9]+|J_[0-9]+_[0-9]+)$", names(sd)))) {
    reasons <- c(reasons, "mm() and gr(by = ) are not supported in categorical models")
  } else if (has_re1) {
    if (!(fam %in% names(.BRMSCUDA_FAMILY_CODES))) {
      reasons <- c(reasons, sprintf("random effects not supported for family '%s'", fam))
    }
    has_corr <- "L" %in% ps$class
    by_terms <- grepl("^Nby_[0-9]+$", names(sd))
    if (has_corr) {
      if (any(by_terms)) {
        reasons <- c(reasons, paste(
          "correlated group-level effects with a by-factor (scale_r_cor_by)",
          "are not supported yet"))
      }
    }
    if (n_re > 8L) {
      reasons <- c(reasons, "more than eight group-level terms are not supported")
    }
    for (t in seq_len(n_re)) {
      has_by <- sprintf("Nby_%d", t) %in% names(sd)
      if (has_by && t > 2L) {
        reasons <- c(reasons, sprintf(
          "gr(by = ) is supported on the first two group-level terms only, not on term %d", t))
      }
      M_t <- suppressWarnings(as.integer(sd[[sprintf("M_%d", t)]]))
      N_t <- suppressWarnings(as.integer(sd[[sprintf("N_%d", t)]]))
      is_mm_t <- sprintf("J_%d_1", t) %in% names(sd)
      M_ok <- length(M_t) == 1L && !is.na(M_t) && M_t >= 1L && M_t <= 8L
      if (!M_ok) {
        reasons <- c(reasons, sprintf(
          "random-effect terms support M_%d in 1..8 only; got M_%d = %s",
          t, t, paste(sd[[sprintf("M_%d", t)]], collapse = ",")))
      }
      if (length(N_t) != 1L || is.na(N_t) || N_t < 1L) {
        reasons <- c(reasons, sprintf(
          "invalid N_%d (number of grouping levels) in standata", t))
      }
      if (is_mm_t) {
        if (sprintf("Nby_%d", t) %in% names(sd)) {
          reasons <- c(reasons, sprintf("mm() combined with by= on term %d is not supported yet", t))
        }
        k_mm <- 0L
        while (sprintf("J_%d_%d", t, k_mm + 1L) %in% names(sd)) k_mm <- k_mm + 1L
        if (k_mm < 2L) {
          reasons <- c(reasons, sprintf("mm() term %d requires at least 2 memberships", t))
        }
        for (k in seq_len(k_mm)) {
          Jk <- suppressWarnings(as.integer(sd[[sprintf("J_%d_%d", t, k)]]))
          Wk <- suppressWarnings(as.numeric(sd[[sprintf("W_%d_%d", t, k)]]))
          if (length(Jk) != N_obs || anyNA(Jk) || any(Jk < 1L) ||
              (length(N_t) == 1L && !is.na(N_t) && any(Jk > N_t))) {
            reasons <- c(reasons, sprintf("J_%d_%d out of range 1..N_%d", t, k, t))
          }
          if (length(Wk) != N_obs || anyNA(Wk)) {
            reasons <- c(reasons, sprintf("W_%d_%d must be numeric of length N", t, k))
          }
          if (M_ok) {
            for (m in seq_len(M_t)) {
              Zmk <- suppressWarnings(as.numeric(sd[[sprintf("Z_%d_%d_%d", t, m, k)]]))
              if (length(Zmk) != N_obs || anyNA(Zmk)) {
                reasons <- c(reasons, sprintf("Z_%d_%d_%d must be numeric of length N", t, m, k))
              }
            }
          }
        }
      } else {
        J_t <- suppressWarnings(as.integer(sd[[sprintf("J_%d", t)]]))
        if (anyNA(J_t) || any(J_t < 1L) ||
            (length(N_t) == 1L && !is.na(N_t) && any(J_t > N_t))) {
          reasons <- c(reasons, sprintf(
            "J_%d grouping indicator out of range 1..N_%d", t, t))
        }
        if (has_by) {
          Nby_t <- suppressWarnings(as.integer(sd[[sprintf("Nby_%d", t)]]))
          Jby_t <- suppressWarnings(as.integer(sd[[sprintf("Jby_%d", t)]]))
          if (length(Nby_t) != 1L || is.na(Nby_t) || Nby_t < 1L) {
            reasons <- c(reasons, sprintf(
              "invalid Nby_%d (number of by-factor levels) in standata", t))
          } else if (anyNA(Jby_t) || any(Jby_t < 1L) || any(Jby_t > Nby_t) ||
                     (length(N_t) == 1L && !is.na(N_t) &&
                      length(Jby_t) != N_t)) {
            reasons <- c(reasons, sprintf(
              "Jby_%d by-factor indicator must be array[N_%d] with values 1..Nby_%d",
              t, t, t))
          }
        }
        if (M_ok) {
          for (m in seq_len(M_t)) {
            z_key <- sprintf("Z_%d_%d", t, m)
            if (!(z_key %in% names(sd))) {
              cand <- grep(sprintf("^Z_%d_[A-Za-z0-9_]+_%d$", t, m), names(sd), value = TRUE)
              if (length(cand) == 1L) z_key <- cand[1L]
            }
            Z_nm <- suppressWarnings(as.numeric(sd[[z_key]]))
            if (length(Z_nm) != N_obs || anyNA(Z_nm)) {
              reasons <- c(reasons, sprintf(
                "%s group-level design must be numeric with length N", z_key))
            }
          }
        }
      }
    }
    if (length(reasons)) return(list(unsupported = reasons))
  }

  if (grepl(.BRMSCUDA_FORMULA_REJECT, deparsed, perl = TRUE)) {
    reasons <- c(reasons, "formula uses features not supported yet (nonlinear / distributional / mvbind / custom_family)")
  }
  list(unsupported = reasons)
}

# ---- IR construction ---------------------------------------------------------

# Build the parameter layout (plan section 3.1: mirror Stan exactly).
.brmscuda_build_params <- function(has_intercept, K, Kc, gpar,
                                   res_b, res_i, res_gpar, re = NULL,
                                   gpar2 = NULL, constants = NULL,
                                   dpar1 = NULL, dpar2 = NULL,
                                   smooth = NULL, gp = NULL, mo = NULL,
                                   ordinal = NULL, categorical = NULL,
                                   gpar3 = NULL, dpar3 = NULL,
                                   shrinkage = NULL,
                                   me = NULL, mi = NULL) {
  params <- list()
  off <- 0L

  # Item 30: mi() missing response vector[Nmi] Ymi is declared FIRST in Stan.
  if (!is.null(mi)) {
    params[[length(params) + 1L]] <- list(
      name = "Ymi", size = as.integer(mi$Nmi),
      transform = as.integer(mi$transform),
      lb = mi$lb, ub = Inf, q_offset = off, is_vector = TRUE
    )
    off <- off + as.integer(mi$Nmi)
  }

  b_size <- if (has_intercept) Kc else K
  if (b_size > 0L) {
    if (!is.null(shrinkage)) {
      # Item 27: horseshoe() / R2D2() replace vector[Kc] b with vector[Kc] zb
      params[[length(params) + 1L]] <- list(
        name = "zb", size = as.integer(b_size), transform = 0L,
        lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE
      )
      off <- off + b_size
    } else {
      # b: transform from class-level bounds (brms turns prior lb/ub into Stan
      # parameter bounds — probe case 1/3)
      b_lb <- res_b$lb
      b_ub <- res_b$ub
      b_transform <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
                     if (is.finite(b_lb)) 1L else
                     if (is.finite(b_ub)) 2L else 0L
      params[[length(params) + 1L]] <- list(
        name = "b", size = as.integer(b_size), transform = b_transform,
        lb = b_lb, ub = b_ub, q_offset = off,
        # Stan declares `vector[K] b` even when K == 1, so CSV/skeleton names are
        # b.1 / b[1], never bare `b` (a size-1 vector is NOT a scalar).
        is_vector = TRUE
      )
      off <- off + b_size
    }
  }

  if (!is.null(ordinal)) {
    # Item 23: ordinal thresholds (ordered[nthres] Intercept for cumulative;
    # vector[nthres] Intercept for sratio/cratio/acat) + optional bcs[Kcs, nthres].
    ord_tr <- if (isTRUE(ordinal$is_ordered)) 6L else 0L
    params[[length(params) + 1L]] <- list(
      name = "Intercept", size = as.integer(ordinal$nthres),
      transform = ord_tr, lb = -Inf, ub = Inf, q_offset = off,
      is_vector = TRUE
    )
    off <- off + as.integer(ordinal$nthres)
    if (ordinal$Kcs > 0L) {
      b_lb <- if (is.null(res_b)) -Inf else res_b$lb
      b_ub <- if (is.null(res_b)) Inf else res_b$ub
      b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
              if (is.finite(b_lb)) 1L else
              if (is.finite(b_ub)) 2L else 0L
      params[[length(params) + 1L]] <- list(
        name = "bcs", size = as.integer(ordinal$Kcs * ordinal$nthres),
        csv_dim = c(as.integer(ordinal$Kcs), as.integer(ordinal$nthres)),
        transform = b_tr, lb = b_lb, ub = b_ub, q_offset = off,
        is_vector = TRUE
      )
      off <- off + as.integer(ordinal$Kcs * ordinal$nthres)
    }
  } else if (has_intercept && is.null(constants[["Intercept"]])) {
    # brms turns class-level prior bounds on Intercept into Stan parameter
    # bounds too (real<lower=0> Intercept + truncation constant, verified
    # 2026-12-10 in probe_intercept_bounds.out)
    i_lb <- if (is.null(res_i)) -Inf else res_i$lb
    i_ub <- if (is.null(res_i)) Inf else res_i$ub
    i_transform <- if (is.finite(i_lb) && is.finite(i_ub)) 3L else
                   if (is.finite(i_lb)) 1L else
                   if (is.finite(i_ub)) 2L else 0L
    params[[length(params) + 1L]] <- list(
      name = "Intercept", size = 1L, transform = i_transform,
      lb = i_lb, ub = i_ub, q_offset = off
    )
    off <- off + 1L
  }

  # Item 20: smooth parameters on mu (exact Stan order: bs, then per smooth i:
  # zs_i_1 .. zs_i_{nb_i}, sds_i — before gpar/dpar/re).
  if (!is.null(smooth)) {
    if (smooth$Ks > 0L) {
      b_lb <- res_b$lb; b_ub <- res_b$ub
      b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
              if (is.finite(b_lb)) 1L else
              if (is.finite(b_ub)) 2L else 0L
      params[[length(params) + 1L]] <- list(
        name = "bs", size = as.integer(smooth$Ks), transform = b_tr,
        lb = b_lb, ub = b_ub, q_offset = off, is_vector = TRUE
      )
      off <- off + as.integer(smooth$Ks)
    }
    for (i in seq_len(smooth$S)) {
      nb_i <- smooth$terms[[i]]$nb
      if (nb_i > 0L) {
        knots_i <- smooth$terms[[i]]$knots
        for (j in seq_len(nb_i)) {
          kj <- as.integer(knots_i[j])
          params[[length(params) + 1L]] <- list(
            name = sprintf("zs_%d_%d", i, j), size = kj, transform = 0L,
            lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE
          )
          off <- off + kj
        }
        params[[length(params) + 1L]] <- list(
          name = sprintf("sds_%d", i), size = as.integer(nb_i), transform = 1L,
          lb = 0, ub = Inf, q_offset = off, is_vector = TRUE
        )
        off <- off + as.integer(nb_i)
      }
    }
  }

  # Item 22: monotonic special effects on mu (exact Stan order: simo_1..Imo
  # [simplex[Jmo[m]], q size Jmo[m]-1, constrained size Jmo[m]], then bsp[Ksp]).
  if (!is.null(mo)) {
    for (m in seq_len(mo$Imo)) {
      Jm <- as.integer(mo$Jmo[m])
      params[[length(params) + 1L]] <- list(
        name = sprintf("simo_%d", m), size = Jm - 1L,
        constrained_size = Jm, transform = 5L,
        lb = 0, ub = 1, q_offset = off, is_vector = TRUE
      )
      off <- off + (Jm - 1L)
    }
    b_lb <- if (is.null(res_b)) -Inf else res_b$lb
    b_ub <- if (is.null(res_b)) Inf else res_b$ub
    b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
            if (is.finite(b_lb)) 1L else
            if (is.finite(b_ub)) 2L else 0L
    params[[length(params) + 1L]] <- list(
      name = "bsp", size = as.integer(mo$Ksp), transform = b_tr,
      lb = b_lb, ub = b_ub, q_offset = off, is_vector = TRUE
    )
    off <- off + as.integer(mo$Ksp)
  }
  if (!is.null(me)) {
    b_lb <- if (is.null(res_b)) -Inf else res_b$lb
    b_ub <- if (is.null(res_b)) Inf else res_b$ub
    b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
            if (is.finite(b_lb)) 1L else
            if (is.finite(b_ub)) 2L else 0L
    params[[length(params) + 1L]] <- list(
      name = "bsp", size = as.integer(me$Ksp), transform = b_tr,
      lb = b_lb, ub = b_ub, q_offset = off, is_vector = TRUE
    )
    off <- off + as.integer(me$Ksp)
  }

  # Item 21: GP / HSGP parameters on mu (exact Stan order: per GP term i:
  # sdgp_i [vector<lower=0>[Kgp_i]], lscale_i [array[Kgp_i] vector<lower=0>[Dls_i]],
  # zgp_i (or zgp_i_1 .. zgp_i_{Kgp_i}) — after smooths, before gpar/dpar/re).
  if (!is.null(gp)) {
    for (i in seq_len(gp$G)) {
      gi <- gp$terms[[i]]
      Kgp <- as.integer(gi$Kgp)
      Dls <- as.integer(gi$Dls)
      params[[length(params) + 1L]] <- list(
        name = sprintf("sdgp_%d", i), size = Kgp, transform = 1L,
        lb = 0, ub = Inf, q_offset = off, is_vector = TRUE
      )
      off <- off + Kgp
      params[[length(params) + 1L]] <- list(
        name = sprintf("lscale_%d", i), size = Kgp * Dls, transform = 1L,
        lb = 0, ub = Inf, q_offset = off, is_vector = TRUE,
        dim = c(Kgp, Dls)
      )
      off <- off + Kgp * Dls
      for (k in seq_len(Kgp)) {
        zk_nm <- if (Kgp == 1L) sprintf("zgp_%d", i) else sprintf("zgp_%d_%d", i, k)
        zk_sz <- as.integer(gi$subs[[k]]$z_size)
        params[[length(params) + 1L]] <- list(
          name = zk_nm, size = zk_sz, transform = 0L,
          lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE
        )
        off <- off + zk_sz
      }
    }
  }

  # Item 27: shrinkage hyperparameters (exact Stan order: after Intercept/smooth/mo/gp,
  # BEFORE gpar/sigma/RE).
  if (!is.null(shrinkage)) {
    Ks <- as.integer(shrinkage$Kscales)
    if (identical(shrinkage$type, "horseshoe")) {
      params[[length(params) + 1L]] <- list(
        name = "hs_global", size = 1L, transform = 1L,
        lb = 0, ub = Inf, q_offset = off
      )
      off <- off + 1L
      params[[length(params) + 1L]] <- list(
        name = "hs_slab", size = 1L, transform = 1L,
        lb = 0, ub = Inf, q_offset = off
      )
      off <- off + 1L
      params[[length(params) + 1L]] <- list(
        name = "hs_local", size = Ks, transform = 1L,
        lb = 0, ub = Inf, q_offset = off, is_vector = TRUE
      )
      off <- off + Ks
    } else if (identical(shrinkage$type, "R2D2")) {
      params[[length(params) + 1L]] <- list(
        name = "R2D2_R2", size = 1L, transform = 3L,
        lb = 0, ub = 1, q_offset = off
      )
      off <- off + 1L
      params[[length(params) + 1L]] <- list(
        name = "R2D2_phi", size = Ks - 1L, constrained_size = Ks,
        transform = 5L, lb = 0, ub = 1, q_offset = off, is_vector = TRUE
      )
      off <- off + (Ks - 1L)
    }
  }

  # Item 19: helper to emit a predicted distributional parameter's (b_<dp>,
  # Intercept_<dp>) in its exact Stan slot (replacing the scalar gpar/gpar2).
  emit_dpar_params <- function(dp) {
    if (dp$Kc > 0L) {
      params[[length(params) + 1L]] <<- list(
        name = paste0("b_", dp$name), size = as.integer(dp$Kc),
        transform = dp$b_transform, lb = dp$b_lb, ub = dp$b_ub,
        q_offset = off, is_vector = TRUE
      )
      off <<- off + as.integer(dp$Kc)
    }
    if (isTRUE(dp$has_intercept) && is.null(dp$const_int)) {
      params[[length(params) + 1L]] <<- list(
        name = paste0("Intercept_", dp$name), size = 1L,
        transform = dp$i_transform, lb = dp$i_lb, ub = dp$i_ub,
        q_offset = off
      )
      off <<- off + 1L
    }
  }

  if (!is.null(dpar1)) {
    emit_dpar_params(dpar1)
  } else if (!is.null(gpar) && is.null(constants[[gpar$name]])) {
    # Stan declares real<lower=gpar$lb[,upper=gpar$ub]> <gpar$name> (item 8/25).
    g_tr <- if (!is.null(gpar$transform)) as.integer(gpar$transform) else 1L
    g_ub <- if (!is.null(gpar$ub)) gpar$ub else Inf
    params[[length(params) + 1L]] <- list(
      name = gpar$name, size = 1L, transform = g_tr,
      lb = gpar$lb, ub = g_ub, q_offset = off
    )
    off <- off + 1L
  }

  if (!is.null(dpar2)) {
    emit_dpar_params(dpar2)
  } else if (!is.null(gpar2) && is.null(constants[[gpar2$name]])) {
    # Item 9b/25: second global parameter.
    params[[length(params) + 1L]] <- list(
      name = gpar2$name, size = 1L, transform = as.integer(gpar2$transform),
      lb = gpar2$lb, ub = gpar2$ub, q_offset = off
    )
    off <- off + 1L
  }
  if (!is.null(dpar3)) {
    emit_dpar_params(dpar3)
  } else if (!is.null(gpar3) && is.null(constants[[gpar3$name]])) {
    # Item 25: third global parameter (zero_one_inflated_beta coi).
    params[[length(params) + 1L]] <- list(
      name = gpar3$name, size = 1L, transform = as.integer(gpar3$transform),
      lb = gpar3$lb, ub = gpar3$ub, q_offset = off
    )
    off <- off + 1L
  }
  if (!is.null(categorical)) {
    for (dp in categorical$dpars) {
      emit_dpar_params(dp)
    }
  }

  # RE block (P3.7) — Stan declares, after sigma, per group-level term t
  # (pinned layout — terms are INTERLEAVED
  # in the exact Stan order: sd_1, z_1, sd_2, z_2):
  #   vector<lower=0>[M_t] sd_t;   // group-level standard deviations
  #   array[M_t] vector[N_t] z_t;  // standardized group-level effects
  # sd_t: LB transform (x = 0 + exp(q)); is_vector = TRUE (a vector even when
  # M_t == 1 — never size == 1). z_t: identity transform, flat q layout over
  # M_t * N_t elements; `dim` records the array structure (M_t vectors of N_t)
  # for the skeleton/CSV name machinery; is_vector = TRUE.
  if (!is.null(re)) {
    for (t in seq_len(re$T)) {
      M_t <- as.integer(re[[sprintf("M_%d", t)]])
      N_t <- as.integer(re[[sprintf("N_%d", t)]])
      corr_t <- isTRUE(re$corr_t[t])
      Nby_t <- as.integer(re$Nby_t[t])
      sd_size <- as.integer(M_t * Nby_t)
      sd_par <- list(
        name = sprintf("sd_%d", t), size = sd_size, transform = 1L,
        lb = 0, ub = Inf, q_offset = off, is_vector = TRUE
      )
      if (isTRUE(re$by_t[t])) {
        # item 6 by term: Stan declares `matrix<lower=0>[M_t, Nby_t] sd_t`
        # (one sd column per by level). Flat q is COLUMN-major — element
        # (coeff m, by level b) at q offset (b-1)*M_t + m — so the q order
        # equals Stan's own matrix flattening (csv_qidx identity). csv_dim
        # records the matrix shape for the CSV/skeleton name machinery.
        sd_par$by <- TRUE
        sd_par$Nby <- as.integer(Nby_t)
        sd_par$csv_dim <- c(M_t, Nby_t)
      }
      params[[length(params) + 1L]] <- sd_par
      off <- off + sd_size
      if (corr_t) {
        # item 5 correlated term: z_t is Stan's `matrix[M_t, N_t]`, stored
        # COLUMN-major — element (coeff i, group j) at q offset (j-1)*M_t +
        # (i-1). Its flat q order therefore EQUALS Stan's own matrix
        # flattening, so the G2/G3 constrain_params parity must NOT transpose
        # it (item 4's diagonal `array[M] vector[N]` is row-major and IS
        # transposed there). Hence dim = NULL for the correlated z_t. Identity
        # transform, log-Jacobian 0.
        params[[length(params) + 1L]] <- list(
          name = sprintf("z_%d", t), size = M_t * N_t, transform = 0L,
          lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE,
          # Stan CSV shape (matrix[M_t, N_t]: two-index dot names, first
          # index fastest). The q order IS the CSV order here (both
          # column-major), so csv_qidx is the identity — unlike the
          # diagonal z_t above (dim = c(M_t, N_t), row-major q).
          csv_dim = c(M_t, N_t)
        )
        off <- off + M_t * N_t
        # L_t = cholesky_factor_corr[M_t] (Stan Math cholesky_corr_constrain):
        # K(K-1)/2 free q values under a MATRIX-LEVEL transform (code 4). The
        # constrained value is the K x K lower-triangular unit-diagonal factor
        # (a K x K matrix, not a length-K(K-1)/2 vector); `K` records the
        # cholesky size and `size` the q count. Mirrors/codegen special-case
        # transform 4 (see R/mirrors.R .brmscuda_constrain_chol).
        K <- M_t
        nL <- (K * (K - 1L)) %/% 2L # cholesky_factor_corr free q count
        params[[length(params) + 1L]] <- list(
          name = sprintf("L_%d", t), size = as.integer(nL), transform = 4L,
          lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE, K = K,
          # CSV shape: the CONSTRAINED K x K factor (not the K(K-1)/2 free
          # q values); column-major dot names L_t.i.j (pinned against the
          # oracle CSV header).
          csv_dim = c(K, K)
        )
        off <- off + as.integer(nL)
      } else {
        params[[length(params) + 1L]] <- list(
          name = sprintf("z_%d", t), size = M_t * N_t, transform = 0L,
          lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE,
          dim = c(M_t, N_t)
        )
        off <- off + M_t * N_t
      }
    }
  }

  # Item 30: me() latent parameters declared AFTER RE in Stan:
  #   vector[Mme_1] meanme_1;
  #   vector<lower=0>[Mme_1] sdme_1;
  #   vector[N] zme_1; ... vector[N] zme_M;
  if (!is.null(me)) {
    Mme <- as.integer(me$Mme)
    N_me <- as.integer(me$N)
    params[[length(params) + 1L]] <- list(
      name = "meanme_1", size = Mme, transform = as.integer(me$meanme_transform),
      lb = me$meanme_lb, ub = me$meanme_ub, q_offset = off, is_vector = TRUE
    )
    off <- off + Mme
    params[[length(params) + 1L]] <- list(
      name = "sdme_1", size = Mme, transform = 1L,
      lb = 0, ub = Inf, q_offset = off, is_vector = TRUE
    )
    off <- off + Mme
    for (m in seq_len(Mme)) {
      params[[length(params) + 1L]] <- list(
        name = sprintf("zme_%d", m), size = N_me, transform = 0L,
        lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE
      )
      off <- off + N_me
    }
  }

  list(params = params, D = off)
}

# Canonical structural string for the cache hash. Excludes data values and N
# (plan section 3.2: structure hash ignores data).
.hash_num <- function(x) if (is.numeric(x)) sprintf("%.17g", x) else format(x)
.brmscuda_structure_string <- function(ir) {
  bits <- c(
    sprintf("ir_version=%d", ir$ir_version),
    sprintf("brms=%s", ir$brms_version),
    sprintf("family=%s:link=%s", ir$family$name, ir$family$link),
    sprintf("D=%d", ir$D),
    sprintf("K=%d", ir$K),
    sprintf("Kc=%d", ir$Kc),
    sprintf("intercept=%d", as.integer(ir$has_intercept)),
    sprintf("trials=%d", as.integer(ir$likelihood$has_trials)),
    if (isTRUE(ir$likelihood$has_offsets)) "offsets=1",
    if (isTRUE(ir$likelihood$has_weights)) "weights=1",
    sprintf("re=%d", as.integer(!is.null(ir$re))),
    if (is.null(ir$re)) "reM=none" else paste0(
      "reM=", paste(vapply(seq_len(ir$re$T), function(t)
        as.integer(ir$re[[sprintf("M_%d", t)]]), integer(1)), collapse = ","),
      ":reN=", paste(vapply(seq_len(ir$re$T), function(t)
        as.integer(ir$re[[sprintf("N_%d", t)]]), integer(1)), collapse = ","),
      # item 5: correlated-term flags + LKJ eta (only when a correlated term
      # exists, so diagonal/non-RE structure hashes are unchanged). The L_t
      # param (transform 4) is also in the per-param list below.
      if (any(ir$re$corr_t %in% TRUE)) paste0(
        ":reCorr=", paste(vapply(seq_len(ir$re$T), function(t)
          as.integer(isTRUE(ir$re$corr_t[t])), integer(1)), collapse = ""),
        ":reCorrEta=", paste(.hash_num(ir$re$corr_eta), collapse = ",")) else "",
      # item 6: by-factor flags + level counts (only when a by term exists, so
      # non-by RE structure hashes are unchanged). The sd param size (M_t*Nby)
      # is also in the per-param list below.
      if (any(ir$re$by_t %in% TRUE)) paste0(
        ":reBy=", paste(vapply(seq_len(ir$re$T), function(t)
          as.integer(isTRUE(ir$re$by_t[t])), integer(1)), collapse = ""),
        ":reNby=", paste(vapply(seq_len(ir$re$T), function(t)
          as.integer(ir$re$Nby_t[t]), integer(1)), collapse = ",")) else "",
      if (!is.null(ir$re$mm_K) && any(ir$re$mm_K > 0L)) paste0(
        ":reMM=", paste(as.integer(ir$re$mm_K), collapse = ","),
        ":reMMoi=", paste(as.integer(ir$re$mm_oi_off), collapse = ","),
        ":reMMod=", paste(as.integer(ir$re$mm_od_off), collapse = ",")) else "",
      if (!is.null(ir$re$has_dpar_re) && isTRUE(ir$re$has_dpar_re)) paste0(
        ":reDP=", paste(vapply(ir$re$target_dpar_t, function(v) paste(v, collapse = ","), character(1)), collapse = ";")) else ""),
    paste0("coef=", paste(ir$coef_names, collapse = ",")),
    vapply(ir$params, function(p) {
      sprintf("param:%s:size=%d:tr=%d:lb=%s:ub=%s", p$name, p$size,
              p$transform, .hash_num(p$lb),
              if (identical(p$name, ir$runtime_ub$name)) "runtime" else .hash_num(p$ub))
    }, character(1)),
    vapply(seq_along(ir$priors$b$descs), function(j) {
      d <- ir$priors$b$descs[[j]]
      sprintf("priorb[%d]:t=%d:args=%s:trunc=%.17g", j, d$type,
              paste(.hash_num(d$args), collapse = ","), d$trunc)
    }, character(1)),
    if (is.null(ir$priors$Intercept)) "priorI:none" else sprintf(
      "priorI:t=%d:args=%s:trunc=%.17g", ir$priors$Intercept$type,
      paste(.hash_num(ir$priors$Intercept$args), collapse = ","),
      ir$priors$Intercept$trunc),
    if (is.null(ir$global)) "priorS:none"
    else if (is.null(ir$priors[[ir$global$name]])) "priorS:none"
    else sprintf(
      "priorS:t=%d:args=%s:trunc=%.17g",
      ir$priors[[ir$global$name]]$type,
      paste(.hash_num(ir$priors[[ir$global$name]]$args), collapse = ","),
      ir$priors[[ir$global$name]]$trunc),
    if (!is.null(ir$global2)) {
      if (is.null(ir$priors[[ir$global2$name]])) "priorS2:none"
      else sprintf(
        "priorS2:t=%d:args=%s:trunc=%.17g",
        ir$priors[[ir$global2$name]]$type,
        if (isTRUE(ir$runtime_ub$default_prior)) "runtime"
        else paste(.hash_num(ir$priors[[ir$global2$name]]$args), collapse = ","),
        ir$priors[[ir$global2$name]]$trunc)
    },
    if (!is.null(ir$global3)) {
      if (is.null(ir$priors[[ir$global3$name]])) "priorS3:none"
      else sprintf(
        "priorS3:t=%d:args=%s:trunc=%.17g",
        ir$priors[[ir$global3$name]]$type,
        paste(.hash_num(ir$priors[[ir$global3$name]]$args), collapse = ","),
        ir$priors[[ir$global3$name]]$trunc)
    },
    if (is.null(ir$priors$sd)) "priorSD:none" else paste0(
      "priorSD:", paste(vapply(seq_along(ir$priors$sd), function(t) {
        d <- ir$priors$sd[[t]]
        if (!is.null(d$per_m)) {
          paste0("pm[", paste(vapply(d$per_m, function(dm)
            sprintf("t=%d:args=%s:trunc=%.17g", dm$type, paste(.hash_num(dm$args), collapse = ","), dm$trunc),
            character(1)), collapse = ";"), "]")
        } else {
          sprintf("t=%d:args=%s:trunc=%.17g", d$type,
                  paste(.hash_num(d$args), collapse = ","), d$trunc)
        }
      }, character(1)), collapse = "|")),
    if (!is.null(ir$constants)) paste0(
      "const:", paste(sprintf("%s=%.17g", names(ir$constants),
                              as.numeric(unlist(ir$constants))),
                      collapse = ",")),
    if (!is.null(ir$dpar1)) {
      dp <- ir$dpar1
      paste0(
        sprintf("dpar1=%s:link=%s:K=%d:Kc=%d:int=%d:off=%d:coef=%s",
                dp$name, dp$link, dp$K, dp$Kc, as.integer(dp$has_intercept),
                dp$obs_d_offset, paste(dp$coef_names, collapse = ",")),
        ":prb=", paste(vapply(seq_along(dp$priors$b$descs), function(j) {
          d <- dp$priors$b$descs[[j]]
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc)
        }, character(1)), collapse = ";"),
        ":prI=", if (is.null(dp$priors$Intercept)) "none" else sprintf(
          "%d:%s:%.17g", dp$priors$Intercept$type,
          paste(.hash_num(dp$priors$Intercept$args), collapse = ","),
          dp$priors$Intercept$trunc)
      )
    },
    if (!is.null(ir$dpar2)) {
      dp <- ir$dpar2
      paste0(
        sprintf("dpar2=%s:link=%s:K=%d:Kc=%d:int=%d:off=%d:coef=%s",
                dp$name, dp$link, dp$K, dp$Kc, as.integer(dp$has_intercept),
                dp$obs_d_offset, paste(dp$coef_names, collapse = ",")),
        ":prb=", paste(vapply(seq_along(dp$priors$b$descs), function(j) {
          d <- dp$priors$b$descs[[j]]
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc)
        }, character(1)), collapse = ";"),
        ":prI=", if (is.null(dp$priors$Intercept)) "none" else sprintf(
          "%d:%s:%.17g", dp$priors$Intercept$type,
          paste(.hash_num(dp$priors$Intercept$args), collapse = ","),
          dp$priors$Intercept$trunc)
      )
    },
    if (!is.null(ir$dpar3)) {
      dp <- ir$dpar3
      paste0(
        sprintf("dpar3=%s:link=%s:K=%d:Kc=%d:int=%d:off=%d:coef=%s",
                dp$name, dp$link, dp$K, dp$Kc, as.integer(dp$has_intercept),
                dp$obs_d_offset, paste(dp$coef_names, collapse = ",")),
        ":prb=", paste(vapply(seq_along(dp$priors$b$descs), function(j) {
          d <- dp$priors$b$descs[[j]]
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc)
        }, character(1)), collapse = ";"),
        ":prI=", if (is.null(dp$priors$Intercept)) "none" else sprintf(
          "%d:%s:%.17g", dp$priors$Intercept$type,
          paste(.hash_num(dp$priors$Intercept$args), collapse = ","),
          dp$priors$Intercept$trunc)
      )
    },
    if (!is.null(ir$smooth)) {
      sm <- ir$smooth
      paste0(
        sprintf("sm:Ks=%d:S=%d:xsoff=%d", sm$Ks, sm$S, sm$xs_obs_off),
        ":bs=", paste(vapply(seq_along(sm$priors$bs), function(j) {
          d <- sm$priors$bs[[j]]
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc)
        }, character(1)), collapse = ";"),
        ":terms=", paste(vapply(seq_len(sm$S), function(i) {
          ti <- sm$terms[[i]]
          ds <- ti$sds_prior
          sprintf("nb=%d:k=%s:off=%s:pr=%s",
                  ti$nb, paste(ti$knots, collapse = ","),
                  paste(ti$obs_offs, collapse = ","),
                  if (is.null(ds)) "none" else sprintf("%d:%s:%.17g",
                    ds$type, paste(.hash_num(ds$args), collapse = ","), ds$trunc))
        }, character(1)), collapse = "|")
      )
    },
    if (!is.null(ir$gp)) {
      gp <- ir$gp
      paste0(
        sprintf("gp:G=%d:", gp$G),
        paste(vapply(seq_len(gp$G), function(i) {
          gi <- gp$terms[[i]]
          paste0(
            sprintf("hsgp=%d:cov=%d:K=%d:D=%d:Dls=%d",
                    as.integer(gi$is_hsgp), gi$cov_code, gi$Kgp, gi$Dgp, gi$Dls),
            ":subs=", paste(vapply(gi$subs, function(sb) {
              sprintf("z=%d:od=%d:oi=%d:ad=%d:c=%d",
                      sb$z_size, sb$obs_d_off, sb$obs_i_col, sb$aux_d_off, as.integer(sb$has_cgp))
            }, character(1)), collapse = ","),
            ":prsd=", paste(vapply(gi$sdgp_priors, function(d)
              sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
              character(1)), collapse = ";"),
            ":prls=", paste(vapply(gi$lscale_priors, function(d)
              sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
              character(1)), collapse = ";")
          )
        }, character(1)), collapse = "|")
      )
    },
    if (!is.null(ir$mo)) {
      mo <- ir$mo
      paste0(
        sprintf("mo:Ksp=%d:Imo=%d:Jmo=%s:oi=%s:ad=%s:ncsp=%d:od=%s",
                mo$Ksp, mo$Imo, paste(mo$Jmo, collapse = ","),
                paste(mo$xmo_obs_i_cols, collapse = ","),
                paste(mo$con_aux_d_offs, collapse = ","),
                mo$n_csp, paste(mo$csp_obs_d_cols, collapse = ",")),
        ":terms=", paste(vapply(mo$terms, function(tm)
          sprintf("%s:%d", paste(tm$imo, collapse = "*"), tm$ic),
          character(1)), collapse = ";"),
        ":prbsp=", paste(vapply(mo$bsp_priors, function(d)
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
          character(1)), collapse = ";")
      )
    },
    if (!is.null(ir$ordinal)) {
      ord <- ir$ordinal
      paste0(
        sprintf("ord:nt=%d:ord=%d:lk=%d:Kcs=%d:od=%d",
                ord$nthres, as.integer(ord$is_ordered), ord$link_code,
                ord$Kcs, ord$xcs_obs_d_off),
        ":pri=", paste(vapply(ord$int_priors, function(d)
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
          character(1)), collapse = ";"),
        ":prcs=", paste(vapply(ord$bcs_priors, function(d)
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
          character(1)), collapse = ";")
      )
    },
    if (!is.null(ir$rate)) sprintf("rate:col=%d", ir$rate$obs_d_col),
    if (!is.null(ir$cens_trunc)) {
      ct <- ir$cens_trunc
      sprintf("ct:c=%d:rc=%d:t=%d:ci=%d:rcd=%d:lbd=%d:ubd=%d",
              as.integer(ct$has_cens), as.integer(ct$has_rcens),
              as.integer(ct$has_trunc), ct$cens_oi_col, ct$rcens_od_col,
              ct$lb_od_col, ct$ub_od_col)
    },
    if (!is.null(ir$se)) {
      sprintf("se:hs=%d:od=%d", as.integer(ir$se$has_sigma), ir$se$obs_d_col)
    },
    if (!is.null(ir$mi)) {
      sprintf("mi:n=%d:tr=%d:oi=%d", ir$mi$Nmi, ir$mi$transform, ir$mi$obs_i_col)
    },
    if (!is.null(ir$me)) {
      me <- ir$me
      paste0(
        sprintf("me:Ksp=%d:M=%d:N=%d:xn=%s:ns=%s:ncsp=%d:csp=%s:sp=%s",
                me$Ksp, me$Mme, me$N,
                paste(me$xn_obs_d_cols, collapse = ","),
                paste(me$noise_obs_d_cols, collapse = ","),
                me$n_csp, paste(me$csp_obs_d_cols, collapse = ","),
                paste(vapply(me$terms, function(tm) sprintf("%d:%d", tm$me_idx, tm$ic), character(1)), collapse = ";")),
        ":prbsp=", paste(vapply(me$bsp_priors, function(d)
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
          character(1)), collapse = ";"),
        ":prmm=", paste(vapply(me$meanme_priors, function(d)
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
          character(1)), collapse = ";"),
        ":prsm=", paste(vapply(me$sdme_priors, function(d)
          sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
          character(1)), collapse = ";")
      )
    },
    if (!is.null(ir$shrinkage)) {
      sh <- ir$shrinkage
      if (identical(sh$type, "horseshoe")) {
        sprintf("shr=hs:Ks=%d:auto=%d:df=%.17g:dfg=%.17g:dfs=%.17g:sg=%.17g:ss=%.17g",
                sh$Kscales, as.integer(sh$autoscale), sh$hs_df, sh$hs_df_global,
                sh$hs_df_slab, sh$hs_scale_global, sh$hs_scale_slab)
      } else {
        sprintf("shr=r2d2:Ks=%d:auto=%d:m=%.17g:p=%.17g:ad=%d:cons=%s",
                sh$Kscales, as.integer(sh$autoscale), sh$R2D2_mean_R2,
                sh$R2D2_prec_R2, sh$cons_aux_d_off,
                paste(sprintf("%.17g", sh$R2D2_cons_D2), collapse = ","))
      }
    },
    if (!is.null(ir$mv)) {
      mv <- ir$mv
      paste0(
        sprintf("mv:R=%d:rescor=%d:fam=%s:eta=%.17g",
                mv$R, as.integer(mv$has_rescor), mv$family_name,
                if (isTRUE(mv$has_rescor)) mv$rescor_eta else 0),
        if (!is.null(mv$nu_prior)) sprintf(":prnu=%d:%s:%.17g", mv$nu_prior$type,
                                           paste(.hash_num(mv$nu_prior$args), collapse = ","),
                                           mv$nu_prior$trunc) else "",
        ":resps=", paste(vapply(mv$resps, function(rp) {
          paste0(
            sprintf("nm=%s:fam=%s:K=%d:Kc=%d:int=%d:yo=%d:xo=%d",
                    rp$name, rp$family, rp$K, rp$Kc, as.integer(rp$has_intercept),
                    rp$y_obs_d_col, rp$x_obs_d_off),
            ":prb=", paste(vapply(rp$priors$b$descs, function(d)
              sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
              character(1)), collapse = ";"),
            ":prI=", if (is.null(rp$priors$Intercept)) "none" else sprintf(
              "%d:%s:%.17g", rp$priors$Intercept$type,
              paste(.hash_num(rp$priors$Intercept$args), collapse = ","),
              rp$priors$Intercept$trunc),
            ":prS=", if (is.null(rp$priors$sigma)) "none" else sprintf(
              "%d:%s:%.17g", rp$priors$sigma$type,
              paste(.hash_num(rp$priors$sigma$args), collapse = ","),
              rp$priors$sigma$trunc),
            ":prN=", if (is.null(rp$priors$nu)) "none" else sprintf(
              "%d:%s:%.17g", rp$priors$nu$type,
              paste(.hash_num(rp$priors$nu$args), collapse = ","),
              rp$priors$nu$trunc)
          )
        }, character(1)), collapse = "|")
      )
    },
    if (!is.null(ir$nl)) {
      nl <- ir$nl
      paste0(
        sprintf("nl:P=%d:C=%d:expr=%s:", nl$P, nl$n_cov, nl$compiled$expr_str),
        paste(vapply(nl$nlpars, function(np) {
          paste0(
            sprintf("nm=%s:K=%d:xo=%d:tr=%d:lb=%s:ub=%s",
                    np$name, np$K, np$x_obs_d_off, np$b_transform,
                    .hash_num(np$b_lb), .hash_num(np$b_ub)),
            ":prb=", paste(vapply(np$priors$b$descs, function(d)
              sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
              character(1)), collapse = ";")
          )
        }, character(1)), collapse = "|")
      )
    },
    if (!is.null(ir$mixture)) {
      mx <- ir$mixture
      paste0(
        sprintf("mix:K=%d:ord=%d:con=%s:", mx$K, as.integer(mx$ordered),
                paste(.hash_num(mx$con_theta), collapse = ",")),
        paste(vapply(mx$comps, function(cp) {
          paste0(
            sprintf("k=%d:fam=%s(%s):K=%d:Kc=%d:int=%d:xo=%d",
                    cp$k, cp$family, cp$link, cp$K, cp$Kc, as.integer(cp$has_intercept), cp$x_obs_d_off),
            ":prb=", paste(vapply(cp$priors$b$descs, function(d)
              sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc),
              character(1)), collapse = ";"),
            ":prI=", if (is.null(cp$priors$Intercept)) "none" else sprintf(
              "%d:%s:%.17g", cp$priors$Intercept$type,
              paste(.hash_num(cp$priors$Intercept$args), collapse = ","),
              cp$priors$Intercept$trunc),
            ":prG1=", if (is.null(cp$priors$g1)) "none" else sprintf(
              "%d:%s:%.17g", cp$priors$g1$type,
              paste(.hash_num(cp$priors$g1$args), collapse = ","),
              cp$priors$g1$trunc),
            ":prG2=", if (is.null(cp$priors$g2)) "none" else sprintf(
              "%d:%s:%.17g", cp$priors$g2$type,
              paste(.hash_num(cp$priors$g2$args), collapse = ","),
              cp$priors$g2$trunc)
          )
        }, character(1)), collapse = "|")
      )
    },
    if (!is.null(ir$arma)) {
      ar <- ir$arma
      paste0(
        sprintf("arma:Kar=%d:Kma=%d:jcol=%d:artr=%d:arlb=%s:arub=%s:matr=%d:malb=%s:maub=%s",
                ar$Kar, ar$Kma, ar$jlag_obs_i_col,
                ar$ar_transform, .hash_num(ar$ar_lb), .hash_num(ar$ar_ub),
                ar$ma_transform, .hash_num(ar$ma_lb), .hash_num(ar$ma_ub)),
        ":prar=", if (is.null(ar$ar_prior)) "none" else sprintf("%d:%s:%.17g", ar$ar_prior$type, paste(.hash_num(ar$ar_prior$args), collapse = ","), ar$ar_prior$trunc),
        ":prma=", if (is.null(ar$ma_prior)) "none" else sprintf("%d:%s:%.17g", ar$ma_prior$type, paste(.hash_num(ar$ma_prior$args), collapse = ","), ar$ma_prior$trunc)
      )
    },
    if (isTRUE(ir$fp32_gemv)) "fp32_gemv=1",
    if (!is.null(ir$categorical)) {
      cat_ir <- ir$categorical
      paste0(
        sprintf("cat:ncat=%d:ref=%d:", cat_ir$ncat, cat_ir$ref_idx),
        paste(vapply(cat_ir$dpars, function(dp) {
          paste0(
            sprintf("c=%d:nm=%s:K=%d:Kc=%d:int=%d:off=%d",
                    dp$cat_idx, dp$name, dp$K, dp$Kc, as.integer(dp$has_intercept), dp$obs_d_offset),
            if (dp$offset_col >= 0L) sprintf(":offs=%d", dp$offset_col),
            ":prb=", paste(vapply(seq_along(dp$priors$b$descs), function(j) {
              d <- dp$priors$b$descs[[j]]
              sprintf("%d:%s:%.17g", d$type, paste(.hash_num(d$args), collapse = ","), d$trunc)
            }, character(1)), collapse = ";"),
            ":prI=", if (is.null(dp$priors$Intercept)) "none" else sprintf(
              "%d:%s:%.17g", dp$priors$Intercept$type,
              paste(.hash_num(dp$priors$Intercept$args), collapse = ","),
              dp$priors$Intercept$trunc)
          )
        }, character(1)), collapse = "|")
      )
    }
  )
  paste(bits, collapse = "|")
}

.brmscuda_hash_string <- function(s) {
  tf <- tempfile("brmscuda_irhash_")
  on.exit(unlink(tf), add = TRUE)
  writeLines(s, tf)
  substr(unname(tools::md5sum(tf)), 1L, 16L)
}

# ---- main entry points -------------------------------------------------------

#' Build the brmscuda model IR for a brms model (debugging / validation)
#'
#' Constructs a versioned plain-list IR (plan section 3.2) mirroring the Stan
#' program brms generates for the given formula/data/family/prior. Throws an
#' error for features that are not supported yet; use [brmscuda_check()] for a
#' non-throwing supported/unsupported report.
#'
#' @param formula A brms formula (`brms::bf()` or plain formula).
#' @param data Data frame.
#' @param family A brms family (anything `brms::brm()` accepts, including
#'   plain `stats` family objects); default `NULL` = brms default (gaussian).
#'   The RESOLVED family is read back from the `brm(empty = TRUE)` skeleton.
#' @param prior Priors as in `brms::brm()`; default `NULL` (brms defaults).
#' @param fp32_gemv Logical; if `TRUE`, opt in to `FP32` `fmaf()` inner
#'   fixed-effect GEMV while keeping state, priors, and Hamiltonian in `FP64`
#'   (default `FALSE` = full IEEE-754 `FP64`).
#' @param ... Passed on to `brms::brm(empty = TRUE)` and `brms::standata()`.
#' @return An IR list (see plan section 3.2).
#' @export
brmscuda_ir <- function(formula, data, family = NULL,
                        prior = NULL, fp32_gemv = FALSE, ...) {
  bv <- as.character(utils::packageVersion("brms"))
  .brmscuda_check_brms_version(bv)
  data <- .plain_data(data)
  if (inherits(formula, "brmsformula") && !is.null(formula$family)) family <- formula$family
  if (is.null(family)) family <- stats::gaussian()

  deparsed <- paste(deparse(formula), collapse = " ")

  if (inherits(formula, "mvbrmsformula") || grepl("\\bmvbind\\s*\\(", deparsed, perl = TRUE)) {
    return(.brmscuda_ir_mv(formula, data = data, family = family,
                           prior = prior, bv = bv, ...))
  }

  # Item 35: mixture() family branch (must run BEFORE single-family pre-check)
  if (!is.null(family) && (inherits(family, "mixfamily") ||
      (is.list(family) && is.character(family$family) &&
       length(family$family) == 1L && identical(tolower(family$family), "mixture")))) {
    return(.brmscuda_ir_mixture(formula, data = data, family = family,
                                prior = prior, bv = bv, ...))
  }

  # Fast pre-check on explicit family objects before invoking brm(empty = TRUE):
  # avoids unnecessary brms skeleton work on always-fallback families (custom,
  # cox, wiener, ...) and keeps mocked-brm fallback tests clean.
  if (!is.null(family)) {
    if (inherits(family, "customfamily")) {
      stop("brmscuda: unsupported feature(s): custom_family '",
           family$name %||% family$family, "' is not supported on GPU",
           call. = FALSE)
    }
    if (is.list(family) && is.character(family$family) && length(family$family) == 1L) {
      f_low <- tolower(family$family)
      if (!(f_low %in% names(.BRMSCUDA_FAMILY_CODES))) {
        stop("brmscuda: unsupported feature(s): family '", family$family,
             "' not supported yet", call. = FALSE)
      }
    }
  }

  # 1. skeleton: resolved priors (data-dependent defaults included)
  skel <- tryCatch(
    .brms_empty(formula, data = data, family = family, prior = prior, ...),
    error = function(e) e
  )
  if (inherits(skel, "error")) {
    stop("brmscuda: brm(empty = TRUE) failed: ", conditionMessage(skel),
         call. = FALSE)
  }

  # Item 34: non-linear formula (nl = TRUE) branch
  bt_nl_chk <- tryCatch(brms::brmsterms(skel$formula), error = function(e) NULL)
  if (!is.null(bt_nl_chk) && !is.null(bt_nl_chk$dpars$mu) &&
      inherits(bt_nl_chk$dpars$mu, "btnl")) {
    return(.brmscuda_ir_nl(formula, data = data, family = family,
                           prior = prior, skel = skel, bt = bt_nl_chk,
                           bv = bv, ...))
  }

  # 2. standata (resolved family from the skeleton; pass prior so Dirichlet
  #    concentrations con_simo_* and horseshoe/R2D2 data priors are populated)
  sd <- tryCatch(
    suppressMessages(brms::standata(formula, data = data, family = skel$family,
                                    prior = prior, ...)),
    error = function(e) e
  )
  if (inherits(sd, "error")) {
    stop("brmscuda: standata() failed: ", conditionMessage(sd), call. = FALSE)
  }

  # Item 36: ar() / ma() / arma() residual autocorrelation branch
  if (any(c("Kar", "Kma") %in% names(sd))) {
    return(.brmscuda_ir_arma(formula, data = data, family = family,
                             prior = prior, skel = skel, sd = sd, bv = bv, ...))
  }

  # 3. prior table + support checks. prior_summary() is computed BEFORE the
  # gate because the gate needs it: the class-"L" row is what separates the
  # diagonal (1+x||g) from the correlated (1+x|g) form (identical standata).
  ps <- brms::prior_summary(skel)
  chk <- .brmscuda_a0_check(skel$family, sd, deparsed, ps)
  if (length(chk$unsupported)) {
    stop("brmscuda: unsupported feature(s): ",
         paste(chk$unsupported, collapse = "; "),
         ". Use brmscuda_check() for a report, or let brm_cuda() fall back.",
         call. = FALSE)
  }

  # 3b. class-"L" rows (item 5 correlated RE): parse the LKJ eta, then REMOVE
  # the rows from ps — .brmscuda_resolve_priors knows only
  # b/Intercept/sigma/sd and would reject class "L" (and its group column).
  # The LKJ prior applies to the cholesky factor L_t of each correlated term;
  # for the in-scope single (1+x|g) term there is one GLOBAL class-L row
  # (coef == "", group == "") carrying lkj_corr_cholesky(eta) and one group row
  # (group = g, empty prior = inherits the global) — probe_prior_corr5.R.
  ps_corr <- ps[ps$class == "L", , drop = FALSE]
  ps <- ps[ps$class != "L", , drop = FALSE]
  corr_eta <- NULL
  corr_eta_group <- list()
  corr_eta_of <- function(g) corr_eta_group[[g]] %||% corr_eta
  if (nrow(ps_corr)) {
    gl <- ps_corr[!nzchar(ps_corr$coef) & !nzchar(ps_corr$group), , drop = FALSE]
    if (nrow(gl) != 1L) {
      stop("brmscuda: expected exactly one global class-L (LKJ) prior row, got ",
           nrow(gl), call. = FALSE)
    }
    lkp <- .brmscuda_parse_prior_string(gl$prior)
    if (!identical(lkp$dist, "lkj_corr_cholesky")) {
      stop("brmscuda: class-L prior '", gl$prior,
           "' is not lkj_corr_cholesky", call. = FALSE)
    }
    if (length(lkp$args) != 1L || !is.finite(lkp$args[1]) || lkp$args[1] <= 0) {
      stop("brmscuda: lkj_corr_cholesky needs a single positive eta",
           call. = FALSE)
    }
    corr_eta <- lkp$args[1]
    # item 7: the engine emits the FULL lkj_corr_cholesky_lpdf — the constant
    # do_lkj_constant(eta, K) plus the K == 2 variable part (2*eta - 2) *
    # log(L[2,2]) — exact for ANY eta. eta == 1 makes the variable part vanish
    # (the item-5 constant path; generated code stays byte-identical).
    # A group row with its own prior string overrides the global eta.
    gr <- ps_corr[nzchar(ps_corr$group) & nzchar(ps_corr$prior), , drop = FALSE]
    for (i in seq_len(nrow(gr))) {
      gp_i <- .brmscuda_parse_prior_string(gr$prior[i])
      if (!identical(gp_i$dist, "lkj_corr_cholesky") || length(gp_i$args) != 1L ||
          !is.finite(gp_i$args[1]) || gp_i$args[1] <= 0) {
        stop("brmscuda: unsupported correlation prior '", gr$prior[i], "' for group '",
             gr$group[i], "'", call. = FALSE)
      }
      corr_eta_group[[gr$group[i]]] <- gp_i$args[1]
    }
    if (any(nzchar(c(ps_corr$lb, ps_corr$ub)))) {
      stop("brmscuda: bounds on the class-L (LKJ) prior are not supported yet",
           call. = FALSE)
    }
  }

  # 4. prior table -> resolved descriptors
  fam_name_early <- skel$family$family
  is_ordinal <- fam_name_early %in% .BRMSCUDA_ORDINAL_FAMILIES
  is_categorical <- identical(fam_name_early, "categorical")
  if (is_categorical) {
    X <- matrix(numeric(0), nrow = as.integer(sd$N), ncol = 0L)
    has_intercept <- FALSE
    K <- 0L
    Kc <- 0L
    coef_names <- character(0)
  } else {
    X <- sd$X
    has_intercept <- "Kc" %in% names(sd)
    K <- as.integer(sd$K)
    Kc <- if (has_intercept) as.integer(sd$Kc) else K
  }

  if (is_categorical) {
    # handled below via categorical$dpars
  } else if (is_ordinal) {
    if (!("nthres" %in% names(sd)) || as.integer(sd$nthres) < 1L) {
      stop("brmscuda: ordinal model missing valid nthres in standata", call. = FALSE)
    }
    if (!has_intercept || Kc != K) {
      stop("brmscuda: ordinal model without centered threshold layout is not supported yet",
           call. = FALSE)
    }
    coef_names <- if (Kc > 0L) colnames(X) else character(0)
  } else {
    if (has_intercept) {
      if (Kc != K - 1L || colnames(X)[1] != "Intercept") {
        stop("brmscuda: unexpected centered layout (K=", K, ", Kc=", Kc,
             ", colnames[1]=", colnames(X)[1], ")", call. = FALSE)
      }
    }
    coef_names <- if (has_intercept) colnames(X)[-1] else colnames(X)
  }
  if (anyDuplicated(coef_names)) {
    stop("brmscuda: duplicated coefficient names in design matrix", call. = FALSE)
  }

  fam_name <- skel$family$family
  # Item 8/9b/25: family-driven global dispersion/shape/ZI/hurdle descriptors.
  gpar <- .BRMSCUDA_FAMILY_GLOBAL[[fam_name]]
  gpar2 <- .BRMSCUDA_FAMILY_GLOBAL2[[fam_name]]
  gpar3 <- .BRMSCUDA_FAMILY_GLOBAL3[[fam_name]]
  # shifted_lognormal: ndt is bounded by min(Y), which changes with the data, so
  # the generated code reads it from the obs_d pool.
  runtime_ub <- NULL
  if (identical(fam_name, "shifted_lognormal") && !("K_ndt" %in% names(sd))) {
    min_y <- min(as.numeric(sd$Y))
    if (!is.finite(min_y) || min_y <= 0) {
      stop("brmscuda: shifted_lognormal() needs positive responses", call. = FALSE)
    }
    gpar2$ub <- min_y
    is_ndt <- ps$class == "ndt"
    runtime_ub <- list(
      name = "ndt", ub = min_y,
      default_prior = all(gsub("\\s", "", ps$prior[is_ndt]) %in% c("", "uniform(0,min_Y)")))
    for (col in intersect(c("prior", "lb", "ub"), names(ps))) {
      ps[[col]][is_ndt] <- gsub("min_Y", sprintf("%.17g", min_y), ps[[col]][is_ndt], fixed = TRUE)
    }
  }

  # Item 19/25: detect predicted distributional parameters.
  if (length(skel$formula$pfix) > 0L) {
    stop("brmscuda: fixed distributional parameters (",
         paste(names(skel$formula$pfix), collapse = ", "),
         ") are not supported yet", call. = FALSE)
  }
  pred_dpars <- character(0)
  for (dp in .BRMSCUDA_DPAR_NAMES) {
    if (paste0("K_", dp) %in% names(sd)) pred_dpars <- c(pred_dpars, dp)
  }
  valid_dpars <- c(if (!is.null(gpar)) gpar$name,
                   if (!is.null(gpar2)) gpar2$name,
                   if (!is.null(gpar3)) gpar3$name)
  bad_dpars <- setdiff(pred_dpars, valid_dpars)
  if (length(bad_dpars)) {
    stop("brmscuda: unsupported distributional parameter(s): ",
         paste(bad_dpars, collapse = ", "), call. = FALSE)
  }
  has_dpar1 <- !is.null(gpar) && (gpar$name %in% pred_dpars)
  has_dpar2 <- !is.null(gpar2) && (gpar2$name %in% pred_dpars)
  has_dpar3 <- !is.null(gpar3) && (gpar3$name %in% pred_dpars)

  bt_skel <- if (length(pred_dpars) || is_categorical) brms::brmsterms(skel$formula) else NULL
  parse_dpar <- function(dp_name) {
    lnk <- bt_skel$dpars[[dp_name]]$family$link
    if (is.null(lnk) || !(lnk %in% names(.BRMSCUDA_DPAR_LINK_CODES))) {
      stop("brmscuda: unsupported link '", lnk %||% "NULL",
           "' for distributional parameter '", dp_name, "'", call. = FALSE)
    }
    X_d <- sd[[paste0("X_", dp_name)]]
    K_d <- as.integer(sd[[paste0("K_", dp_name)]])
    has_int_d <- paste0("Kc_", dp_name) %in% names(sd)
    Kc_d <- if (has_int_d) as.integer(sd[[paste0("Kc_", dp_name)]]) else K_d
    if (has_int_d) {
      if (Kc_d != K_d - 1L || colnames(X_d)[1L] != "Intercept") {
        stop("brmscuda: unexpected centered layout for dpar '", dp_name, "'",
             call. = FALSE)
      }
    }
    cn_d <- if (has_int_d) colnames(X_d)[-1L] else colnames(X_d)
    if (anyDuplicated(cn_d)) {
      stop("brmscuda: duplicated coefficient names in X_", dp_name, call. = FALSE)
    }
    ps_d <- ps[ps$dpar == dp_name, , drop = FALSE]
    ps_d$dpar <- ""
    res_d <- tryCatch(.brmscuda_resolve_priors(ps_d, cn_d, global_cls = NULL),
                      error = function(e) e)
    if (inherits(res_d, "error")) {
      stop("brmscuda: unsupported priors for dpar '", dp_name, "': ",
           conditionMessage(res_d), call. = FALSE)
    }
    res_b_d <- res_d[["b"]] %||% list(lb = -Inf, ub = Inf, coefs = list(),
                                      ncoef = 0L, base = NULL)
    res_i_d <- res_d[["Intercept"]]
    b_lb <- res_b_d$lb; b_ub <- res_b_d$ub
    b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
            if (is.finite(b_lb)) 1L else
            if (is.finite(b_ub)) 2L else 0L
    const_int <- NULL
    if (has_int_d && !is.null(res_i_d) && !is.null(res_i_d$base) &&
        identical(res_i_d$base$dist, "constant")) {
      const_int <- res_i_d$base$args[1L]
    }
    i_lb <- if (is.null(res_i_d)) -Inf else res_i_d$lb
    i_ub <- if (is.null(res_i_d)) Inf else res_i_d$ub
    i_tr <- if (is.finite(i_lb) && is.finite(i_ub)) 3L else
            if (is.finite(i_lb)) 1L else
            if (is.finite(i_ub)) 2L else 0L
    descs_d <- if (length(cn_d) > 0L) {
      .brmscuda_expand_b_priors(res_b_d, cn_d, par_lb = b_lb, par_ub = b_ub)
    } else list()
    pr_int_d <- if (has_int_d && is.null(const_int) && !is.null(res_i_d)) {
      .brmscuda_expand_scalar_prior(res_i_d, i_lb, i_ub,
                                    paste0("Intercept_", dp_name))
    } else NULL
    means_d <- if (has_int_d && Kc_d > 0L) colMeans(X_d[, -1L, drop = FALSE]) else numeric(0)
    Xc_d <- if (has_int_d) {
      if (Kc_d > 0L) {
        X_d[, -1L, drop = FALSE] - matrix(means_d, nrow = nrow(X_d),
                                          ncol = Kc_d, byrow = TRUE)
      } else {
        matrix(numeric(0), nrow = nrow(X_d), ncol = 0L)
      }
    } else {
      X_d
    }
    storage.mode(Xc_d) <- "double"
    list(
      name = dp_name,
      link = unname(lnk),
      link_code = unname(.BRMSCUDA_DPAR_LINK_CODES[[lnk]]),
      K = K_d, Kc = Kc_d, has_intercept = has_int_d,
      const_int = const_int,
      coef_names = cn_d,
      means_X = means_d,
      Xc = Xc_d,
      b_lb = b_lb, b_ub = b_ub, b_transform = b_tr,
      i_lb = i_lb, i_ub = i_ub, i_transform = i_tr,
      priors = list(b = list(descs = descs_d), Intercept = pr_int_d),
      sd_priors = res_d[["sd"]],
      obs_d_offset = 0L
    )
  }

  dpar1 <- if (has_dpar1) parse_dpar(gpar$name) else NULL
  dpar2 <- if (has_dpar2) parse_dpar(gpar2$name) else NULL
  dpar3 <- if (has_dpar3) parse_dpar(gpar3$name) else NULL
  if (length(pred_dpars)) {
    ps <- ps[!(ps$dpar %in% pred_dpars), , drop = FALSE]
  }

  # Item 24: parse categorical per-category linear predictors (b_mu<c>, Intercept_mu<c>)
  cat_raw <- NULL
  if (is_categorical) {
    ncat <- as.integer(sd$ncat)
    if (length(ncat) != 1L || is.na(ncat) || ncat < 2L || ncat > 32L) {
      stop("brmscuda: categorical ncat must be in 2..32", call. = FALSE)
    }
    cat_dp_names <- names(bt_skel$dpars)
    if (length(cat_dp_names) != ncat - 1L) {
      stop("brmscuda: categorical dpar count mismatch", call. = FALSE)
    }
    cats <- skel$family$cats
    ref_idx <- if (!is.null(cats) && !is.null(skel$family$refcat)) {
      match(skel$family$refcat, cats)
    } else 1L
    if (is.na(ref_idx)) ref_idx <- 1L
    cat_idxs <- setdiff(seq_len(ncat), ref_idx)
    cat_dpars <- vector("list", length(cat_dp_names))
    for (ci in seq_along(cat_dp_names)) {
      dp_c <- parse_dpar(cat_dp_names[ci])
      dp_c$cat_idx <- as.integer(cat_idxs[ci])
      dp_c$off_values <- if (!is.null(sd[[paste0("offsets_", dp_c$name)]]))
        as.numeric(sd[[paste0("offsets_", dp_c$name)]])
      dp_c$offset_col <- -1L
      cat_dpars[[ci]] <- dp_c
    }
    ps <- ps[!(ps$dpar %in% cat_dp_names), , drop = FALSE]
    cat_raw <- list(ncat = ncat, ref_idx = as.integer(ref_idx), dpars = cat_dpars)
  }

  # Item 20: detect smooth terms (s() / t2()) on mu
  has_smooth <- ("Ks" %in% names(sd)) || ("nb_1" %in% names(sd))
  sm_bs_names <- character(0)
  sm_labels <- character(0)
  sm_terms_raw <- list()
  sm_Ks <- 0L
  sm_Xs <- NULL
  if (has_smooth) {
    sm_Ks <- if ("Ks" %in% names(sd)) as.integer(sd$Ks) else 0L
    if (sm_Ks > 0L) {
      sm_Xs <- as.matrix(sd$Xs)
      storage.mode(sm_Xs) <- "double"
      sm_bs_names <- colnames(sm_Xs)
    }
    si <- 1L
    while (sprintf("nb_%d", si) %in% names(sd)) {
      nb_i <- as.integer(sd[[sprintf("nb_%d", si)]])
      knots_i <- if (nb_i > 0L) as.integer(sd[[sprintf("knots_%d", si)]]) else integer(0)
      Zs_i <- lapply(seq_len(nb_i), function(j) {
        m <- as.matrix(sd[[sprintf("Zs_%d_%d", si, j)]])
        storage.mode(m) <- "double"
        m
      })
      sm_terms_raw[[si]] <- list(nb = nb_i, knots = knots_i, Zs = Zs_i)
      si <- si + 1L
    }
    sm_b <- skel$basis$dpars$mu$sm
    if (!is.null(sm_b) && length(sm_b)) {
      sm_labels <- unlist(lapply(names(sm_b), function(nm) rep(nm, length(sm_b[[nm]]$sm))),
                          use.names = FALSE)
    }
    if (length(sm_labels) != length(sm_terms_raw)) {
      stop("brmscuda: smooth basis label count mismatch (",
           length(sm_labels), " vs ", length(sm_terms_raw), ")", call. = FALSE)
    }
  }
  any_pen_sm <- has_smooth && any(vapply(sm_terms_raw, function(t) t$nb > 0L, logical(1)))

  # Item 21: detect GP / HSGP terms on mu
  has_gp <- "Kgp_1" %in% names(sd)
  gp_terms_raw <- list()
  gp_sdgp_coefs <- NULL
  gp_lscale_coefs <- NULL
  if (has_gp) {
    bt_gp <- if (is.null(bt_skel)) brms::brmsterms(skel$formula) else bt_skel
    gp_tl <- attr(stats::terms(bt_gp$dpars$mu$gp), "term.labels")
    gp_cov_codes <- c(exp_quad = 0L, matern32 = 1L, matern52 = 2L, exponential = 3L)
    gi <- 1L
    while (sprintf("Kgp_%d", gi) %in% names(sd)) {
      Kgp_i <- as.integer(sd[[sprintf("Kgp_%d", gi)]])
      Dgp_i <- as.integer(sd[[sprintf("Dgp_%d", gi)]])
      is_hsgp <- sprintf("NBgp_%d", gi) %in% names(sd)
      NBgp_i <- if (is_hsgp) as.integer(sd[[sprintf("NBgp_%d", gi)]]) else 0L
      gp_call <- eval(parse(text = gp_tl[gi]), envir = asNamespace("brms"))
      cov_nm <- gp_call$cov %||% "exp_quad"
      if (!(cov_nm %in% names(gp_cov_codes))) {
        stop("brmscuda: unsupported GP covariance kernel '", cov_nm, "'", call. = FALSE)
      }
      if (!is_hsgp && cov_nm != "exp_quad") {
        stop("brmscuda: exact GP currently supports cov = 'exp_quad' only (use k = ... for HSGP '",
             cov_nm, "')", call. = FALSE)
      }
      iso_i <- isTRUE(gp_call$iso)
      Dls_i <- if (iso_i || Dgp_i == 1L) 1L else Dgp_i
      subs <- vector("list", Kgp_i)
      for (k in seq_len(Kgp_i)) {
        sfx <- if (Kgp_i == 1L) sprintf("_%d", gi) else sprintf("_%d_%d", gi, k)
        Xgp_k <- as.matrix(sd[[paste0("Xgp", sfx)]])
        storage.mode(Xgp_k) <- "double"
        Igp_k <- if (Kgp_i == 1L) seq_len(nrow(X)) else as.integer(sd[[paste0("Igp", sfx)]])
        # with gr = FALSE every observation has its own row of Xgp
        Jgp_k <- as.integer(sd[[paste0("Jgp", sfx)]] %||% seq_along(Igp_k))
        # a multiplier: the values of a numeric `by`, contrasts of a factor
        has_cgp <- !is.null(sd[[paste0("Cgp", sfx)]])
        Cgp_k <- if (has_cgp) as.numeric(sd[[paste0("Cgp", sfx)]]) else rep(1.0, length(Igp_k))
        Nsub_k <- nrow(Xgp_k)
        if (!is_hsgp && Nsub_k > 64L) {
          stop("brmscuda: exact GP with Nsubgp=", Nsub_k,
               " exceeds GPU shared-memory cap (64); use HSGP (k = ...) or Stan fallback",
               call. = FALSE)
        }
        sl_k <- if (is_hsgp) {
          m <- as.matrix(sd[[paste0("slambda", sfx)]])
          storage.mode(m) <- "double"
          m
        } else NULL
        subs[[k]] <- list(
          Xgp = Xgp_k, Jgp = Jgp_k, Igp = Igp_k, Cgp = Cgp_k,
          Nsubgp = Nsub_k, slambda = sl_k,
          z_size = if (is_hsgp) NBgp_i else Nsub_k,
          has_cgp = Kgp_i > 1L || has_cgp
        )
      }
      gp_terms_raw[[gi]] <- list(
        Kgp = Kgp_i, Dgp = Dgp_i, Dls = Dls_i, iso = iso_i,
        is_hsgp = is_hsgp, NBgp = NBgp_i,
        cov = cov_nm, cov_code = unname(gp_cov_codes[[cov_nm]]),
        subs = subs
      )
      gi <- gi + 1L
    }
    gp_sdgp_coefs <- ps$coef[ps$class == "sdgp" & nzchar(ps$coef)]
    gp_lscale_coefs <- ps$coef[ps$class == "lscale" & nzchar(ps$coef)]
  }

  # Item 22 / 30: detect special effects (mo() monotonic or me() measurement error) on mu
  has_sp <- ("Ksp" %in% names(sd)) && (as.integer(sd$Ksp) > 0L)
  has_mo <- FALSE
  has_me <- FALSE
  mo_raw <- NULL
  me_raw <- NULL
  sp_coef_names <- NULL
  me_coef_names <- NULL
  if (has_sp) {
    bfrm_sp <- brms:::brmsframe(skel$formula, data = data)$dpars$mu$frame$sp
    if (is.null(bfrm_sp) || nrow(bfrm_sp) != as.integer(sd$Ksp)) {
      stop("brmscuda: could not extract special-effects frame", call. = FALSE)
    }
    has_any_mi_sp <- any(!vapply(bfrm_sp$calls_mi, is.null, logical(1)))
    has_any_me_sp <- any(!vapply(bfrm_sp$calls_me, is.null, logical(1)))
    has_any_mo_sp <- any(!vapply(bfrm_sp$calls_mo, is.null, logical(1)))
    if (has_any_mi_sp) {
      stop("brmscuda: predictor mi() special effects are not supported yet", call. = FALSE)
    }
    if (has_any_me_sp && has_any_mo_sp) {
      stop("brmscuda: combining me() and mo() in the same formula is not supported yet", call. = FALSE)
    }
    sp_coef_names <- as.character(bfrm_sp$coef)
    if (has_any_me_sp) {
      has_me <- TRUE
      if (!("Mme_1" %in% names(sd)) || as.integer(sd$Mme_1) < 1L) {
        stop("brmscuda: me() special effects require Mme_1 >= 1", call. = FALSE)
      }
      Mme <- as.integer(sd$Mme_1)
      Ksp <- as.integer(sd$Ksp)
      if ("Lme" %in% ps$class) {
        stop("brmscuda: correlated multiple me() terms (set_mecor(TRUE)) are not supported yet; use set_mecor(FALSE)",
             call. = FALSE)
      }
      me_coef_names <- ps$coef[ps$class == "meanme" & nzchar(ps$coef)]
      if (length(me_coef_names) != Mme) {
        me_coef_names <- sprintf("me_%d", seq_len(Mme))
      }
      Xn_list <- lapply(seq_len(Mme), function(m) as.numeric(sd[[sprintf("Xn_%d", m)]]))
      noise_list <- lapply(seq_len(Mme), function(m) as.numeric(sd[[sprintf("noise_%d", m)]]))
      ic_vec <- as.integer(bfrm_sp$Ic)
      n_csp <- if (any(ic_vec > 0L)) max(ic_vec) else 0L
      Csp_list <- if (n_csp > 0L) {
        lapply(seq_len(n_csp), function(c_i) as.numeric(sd[[sprintf("Csp_%d", c_i)]]))
      } else list()
      # Map each special-effect term k to its me variable index (1..Mme)
      me_idx_vec <- integer(Ksp)
      for (k in seq_len(Ksp)) {
        cm <- bfrm_sp$calls_me[[k]]
        if (length(cm) != 1L) {
          stop("brmscuda: interactions between two me() variables are not supported yet", call. = FALSE)
        }
        me_idx_vec[k] <- if (Ksp == Mme) k else {
          idx <- match(sub("^me\\(([^,]+),.*$", "me\\1", gsub("\\s+", "", cm)), me_coef_names)
          if (is.na(idx)) k else idx
        }
      }
      me_terms <- lapply(seq_len(Ksp), function(k) {
        list(coef = sp_coef_names[k], me_idx = as.integer(me_idx_vec[k]), ic = ic_vec[k])
      })
      me_raw <- list(
        Ksp = Ksp, Mme = Mme, N = nrow(X),
        Xn_list = Xn_list, noise_list = noise_list,
        n_csp = n_csp, Csp_list = Csp_list,
        terms = me_terms, coef_names = sp_coef_names,
        me_coef_names = me_coef_names
      )
    } else {
      has_mo <- TRUE
      if (!("Imo" %in% names(sd)) || as.integer(sd$Imo) < 1L) {
        stop("brmscuda: special effects without monotonic terms are not supported yet",
             call. = FALSE)
      }
      Imo <- as.integer(sd$Imo)
      Jmo <- as.integer(sd$Jmo)
      if (any(Jmo < 2L)) {
        stop("brmscuda: monotonic simplex size Jmo must be >= 2", call. = FALSE)
      }
      Xmo_list <- lapply(seq_len(Imo), function(m) as.integer(sd[[sprintf("Xmo_%d", m)]]))
      con_simo <- lapply(seq_len(Imo), function(m) as.numeric(sd[[sprintf("con_simo_%d", m)]]))
      ic_vec <- as.integer(bfrm_sp$Ic)
      n_csp <- if (any(ic_vec > 0L)) max(ic_vec) else 0L
      Csp_list <- if (n_csp > 0L) {
        lapply(seq_len(n_csp), function(c_i) as.numeric(sd[[sprintf("Csp_%d", c_i)]]))
      } else list()
      mo_terms <- lapply(seq_len(as.integer(sd$Ksp)), function(k) {
        list(coef = sp_coef_names[k],
             imo = as.integer(bfrm_sp$Imo[[k]]),
             ic = ic_vec[k])
      })
      mo_raw <- list(
        Ksp = as.integer(sd$Ksp), Imo = Imo, Jmo = Jmo,
        Xmo_list = Xmo_list, con_simo = con_simo,
        n_csp = n_csp, Csp_list = Csp_list,
        terms = mo_terms, coef_names = sp_coef_names
      )
    }
  }

  # Item 23: ordinal + cs() metadata
  ord_nthres <- if (is_ordinal) as.integer(sd$nthres) else 0L
  ord_Kcs <- if (is_ordinal && ("Kcs" %in% names(sd))) as.integer(sd$Kcs) else 0L
  ord_Xcs <- if (ord_Kcs > 0L) {
    m <- as.matrix(sd$Xcs); storage.mode(m) <- "double"; m
  } else NULL
  cs_coef_names <- if (ord_Kcs > 0L) colnames(ord_Xcs) else NULL
  int_coef_names <- if (is_ordinal) as.character(seq_len(ord_nthres)) else NULL

  # Item 27: detect global-local shrinkage prior (horseshoe() / R2D2()) on class b
  shrinkage_raw <- NULL
  if ("Kscales" %in% names(sd)) {
    sp_info <- tryCatch(
      brms:::get_special_prior(skel$prior, list(dpar = "", resp = "", nlpar = ""), main = TRUE),
      error = function(e) NULL
    )
    if (is.null(sp_info) || !(sp_info$name %in% c("horseshoe", "R2D2"))) {
      stop("brmscuda: unsupported special prior on class b (supported: horseshoe, R2D2)",
           call. = FALSE)
    }
    Kscales <- as.integer(sd$Kscales)
    b_size_chk <- if (has_intercept) Kc else K
    if (b_size_chk < 1L || Kscales != b_size_chk) {
      stop("brmscuda: horseshoe()/R2D2() currently requires Kscales == Kc (class b only, Kc >= 1); got Kscales=",
           Kscales, ", Kc=", b_size_chk, call. = FALSE)
    }
    if (identical(sp_info$name, "R2D2") && Kscales < 2L) {
      stop("brmscuda: R2D2() requires at least 2 predictors (simplex Kscales >= 2)",
           call. = FALSE)
    }
    b_rows <- which(ps$class == "b" & !nzchar(ps$dpar))
    if (any(nzchar(ps$lb[b_rows]) | nzchar(ps$ub[b_rows]))) {
      stop("brmscuda: explicit bounds on class b with horseshoe()/R2D2() are not supported",
           call. = FALSE)
    }
    autoscale <- isTRUE(sp_info$autoscale)
    if (autoscale && (is.null(gpar) || !identical(gpar$name, "sigma") || has_dpar1)) {
      stop("brmscuda: horseshoe()/R2D2() autoscale requires a scalar sigma parameter",
           call. = FALSE)
    }
    ps <- ps[-b_rows, , drop = FALSE]
    if (identical(sp_info$name, "horseshoe")) {
      shrinkage_raw <- list(
        type = "horseshoe",
        Kscales = Kscales,
        autoscale = autoscale,
        hs_df = as.numeric(sd$hs_df),
        hs_df_global = as.numeric(sd$hs_df_global),
        hs_df_slab = as.numeric(sd$hs_df_slab),
        hs_scale_global = as.numeric(sd$hs_scale_global),
        hs_scale_slab = as.numeric(sd$hs_scale_slab)
      )
    } else {
      shrinkage_raw <- list(
        type = "R2D2",
        Kscales = Kscales,
        autoscale = autoscale,
        R2D2_mean_R2 = as.numeric(sd$R2D2_mean_R2),
        R2D2_prec_R2 = as.numeric(sd$R2D2_prec_R2),
        R2D2_cons_D2 = as.numeric(sd$R2D2_cons_D2)
      )
    }
  }

  # Item 30: se() known sampling error — when sigma = FALSE (default), brms sets
  # standata$sigma = 0 and omits sigma from parameters (emitted in transformed parameters).
  has_se <- "se" %in% names(sd)
  se_has_sigma <- if (has_se) !("sigma" %in% names(sd)) else TRUE

  global_cls <- c(if (!is.null(gpar) && !has_dpar1 && !(has_se && !se_has_sigma && identical(gpar$name, "sigma"))) gpar$name,
                  if (!is.null(gpar2) && !has_dpar2) gpar2$name,
                  if (!is.null(gpar3) && !has_dpar3) gpar3$name)

  res <- tryCatch(.brmscuda_resolve_priors(
                    ps, c(coef_names, sm_bs_names),
                    global_cls = global_cls,
                    sds_coef_names = if (any_pen_sm) unique(sm_labels) else NULL,
                    gp_sdgp_coefs = gp_sdgp_coefs,
                    gp_lscale_coefs = gp_lscale_coefs,
                    sp_coef_names = sp_coef_names,
                    allow_simo = has_mo,
                    int_coef_names = int_coef_names,
                    cs_coef_names = cs_coef_names,
                    me_coef_names = me_coef_names),
                  error = function(e) e)
  if (inherits(res, "error")) {
    stop("brmscuda: unsupported priors: ", conditionMessage(res), call. = FALSE)
  }

  # global-parameter bounds: only natural bounds supported
  if (!is.null(gpar) && !has_dpar1 && !is.null(res[[gpar$name]])) {
    gp <- res[[gpar$name]]
    gpar_ub <- if (!is.null(gpar$ub)) gpar$ub else Inf
    if (!identical(gp$lb, gpar$lb) || !identical(gp$ub, gpar_ub)) {
      stop("brmscuda: priors on ", gpar$name, " with non-default bounds are ",
           "not supported yet", call. = FALSE)
    }
  }
  if (!is.null(gpar2) && !has_dpar2 && !is.null(res[[gpar2$name]])) {
    gp2 <- res[[gpar2$name]]
    if (!identical(gp2$lb, gpar2$lb) || !identical(gp2$ub, gpar2$ub)) {
      stop("brmscuda: priors on ", gpar2$name, " with non-default bounds are ",
           "not supported yet", call. = FALSE)
    }
  }
  if (!is.null(gpar3) && !has_dpar3 && !is.null(res[[gpar3$name]])) {
    gp3 <- res[[gpar3$name]]
    if (!identical(gp3$lb, gpar3$lb) || !identical(gp3$ub, gpar3$ub)) {
      stop("brmscuda: priors on ", gpar3$name, " with non-default bounds are ",
           "not supported yet", call. = FALSE)
    }
  }

  # 4b. RE block (P3.7 + item 4): up to two group-level terms, each with
  # M_t in 1..2 diagonal coefficients — item 3: (1|g1)+(1|g2) / nested
  # (1|g1/g2) (two M_t == 1 terms); item 4: (1+x||g) (one M_t == 2 term,
  # diagonal branch of stan-predictor.R). The standata scope is already
  # validated by .brmscuda_a0_check (M_t <= 2 diagonal, J_t in range, no
  # class-L row). Z_t is stored FLAT: the M_t design columns concatenated
  # column-major (Z_t_1[1..N], Z_t_2[1..N], ...), length M_t * N — the layout
  # the binary RE block and the generated gather (data.Z_t[m * N + n]) use.
  # The layout/prior/gather code below is family-agnostic (only the likelihood
  # differs, per family).
  # The sd prior resolves PER TERM to that group's effective base prior with
  # the class bound [0, Inf] (Stan declares vector<lower=0>[M_t] sd_t); the
  # truncation constant is distributed over M_t elements per term (brms
  # vectorises `- ncoef * lccdf(...)` over each sd vector). res_sd$groups
  # comes in Stan term order.
  re <- NULL
  re_sd <- list()
  re_sd_per_m <- list()
  res_sd <- NULL
  if (("J_1" %in% names(sd)) || ("J_1_1" %in% names(sd))) {
    T_re <- .brmscuda_n_re_terms(sd)
    N_obs_re <- nrow(X)
    ranef_tbl <- skel$ranef
    dpar_name_t <- vector("list", T_re)
    target_dpar_t <- vector("list", T_re)
    ranef_coefs_t <- vector("list", T_re)
    group_names_t <- character(T_re)
    corr_t <- rep(FALSE, T_re)
    corr_eta_t <- rep(NA_real_, T_re)
    dpar_slot_map <- c(
      stats::setNames(1L, if (!is.null(dpar1)) dpar1$name else character(0)),
      stats::setNames(2L, if (!is.null(dpar2)) dpar2$name else character(0)),
      stats::setNames(3L, if (!is.null(dpar3)) dpar3$name else character(0)),
      # the predictors of a categorical model are targets 1, 2, ...
      stats::setNames(seq_along(cat_raw$dpars), vapply(cat_raw$dpars, `[[`, "", "name"))
    )
    for (t in seq_len(T_re)) {
      M_t <- as.integer(sd[[sprintf("M_%d", t)]])
      sub_rf <- if (!is.null(ranef_tbl)) ranef_tbl[ranef_tbl$id == t, , drop = FALSE] else NULL
      if (!is.null(sub_rf) && nrow(sub_rf) == M_t) {
        sub_rf <- sub_rf[order(sub_rf$cn), , drop = FALSE]
        dp_nms <- as.character(sub_rf$dpar)
        ranef_coefs_t[[t]] <- as.character(sub_rf$coef)
        group_names_t[t] <- as.character(sub_rf$group[1L])
        corr_t[t] <- isTRUE(sub_rf$cor[1L]) && M_t >= 2L && !is.null(corr_eta)
        if (corr_t[t]) corr_eta_t[t] <- corr_eta_of(group_names_t[t])
      } else {
        dp_nms <- rep("", M_t)
        corr_t[t] <- !is.null(corr_eta) && (t == 1L)
        if (corr_t[t]) corr_eta_t[t] <- corr_eta
      }
      td_t <- integer(M_t)
      for (m in seq_len(M_t)) {
        if (!nzchar(dp_nms[m])) {
          td_t[m] <- 0L
        } else if (dp_nms[m] %in% names(dpar_slot_map)) {
          td_t[m] <- unname(dpar_slot_map[[dp_nms[m]]])
        } else {
          stop("brmscuda: RE targeting unsupported distributional parameter '", dp_nms[m], "'",
               call. = FALSE)
        }
      }
      dpar_name_t[[t]] <- dp_nms
      target_dpar_t[[t]] <- td_t
    }
    has_dpar_re <- any(vapply(target_dpar_t, function(v) any(v > 0L), logical(1)))
    mm_K <- integer(T_re)
    mm_J <- vector("list", T_re)
    mm_WZ <- vector("list", T_re)
    for (t in seq_len(T_re)) {
      if (sprintf("J_%d_1", t) %in% names(sd)) {
        k_mm <- 0L
        while (sprintf("J_%d_%d", t, k_mm + 1L) %in% names(sd)) k_mm <- k_mm + 1L
        mm_K[t] <- k_mm
        M_t <- as.integer(sd[[sprintf("M_%d", t)]])
        mm_J[[t]] <- do.call(cbind, lapply(seq_len(k_mm), function(k)
          as.integer(sd[[sprintf("J_%d_%d", t, k)]])))
        wz_cols <- list()
        for (m in seq_len(M_t)) {
          for (k in seq_len(k_mm)) {
            wz_cols[[length(wz_cols) + 1L]] <-
              as.numeric(sd[[sprintf("W_%d_%d", t, k)]]) *
              as.numeric(sd[[sprintf("Z_%d_%d_%d", t, m, k)]])
          }
        }
        mm_WZ[[t]] <- do.call(cbind, wz_cols)
      }
    }
    flat_Z <- function(t) {
      M_t <- as.integer(sd[[sprintf("M_%d", t)]])
      if (mm_K[t] > 0L) return(numeric(M_t * N_obs_re))
      dp_nms <- dpar_name_t[[t]]
      unlist(lapply(seq_len(M_t), function(m) {
        z_key <- if (nzchar(dp_nms[m])) sprintf("Z_%d_%s_%d", t, dp_nms[m], m) else sprintf("Z_%d_%d", t, m)
        as.numeric(sd[[z_key]])
      }), use.names = FALSE)
    }
    re <- list(
      T = T_re,
      mm_K = mm_K,
      mm_J = mm_J,
      mm_WZ = mm_WZ,
      mm_oi_off = rep(-1L, T_re),
      mm_od_off = rep(-1L, T_re),
      dpar_name_t = dpar_name_t,
      target_dpar_t = target_dpar_t,
      has_dpar_re = has_dpar_re
    )
    for (t in seq_len(T_re)) {
      re[[sprintf("N_%d", t)]] <- as.integer(sd[[sprintf("N_%d", t)]])
      re[[sprintf("M_%d", t)]] <- as.integer(sd[[sprintf("M_%d", t)]])
      re[[sprintf("J_%d", t)]] <- if (mm_K[t] > 0L) rep(1L, N_obs_re) else
        as.integer(sd[[sprintf("J_%d", t)]])
      re[[sprintf("Z_%d", t)]] <- flat_Z(t)
    }
    re$by_t <- rep(FALSE, T_re)
    re$Nby_t <- rep(1L, T_re)
    re$Jby_t <- vector("list", T_re)
    for (t in seq_len(T_re)) {
      nby_key <- sprintf("Nby_%d", t)
      if (nby_key %in% names(sd)) {
        re$by_t[t] <- TRUE
        re$Nby_t[t] <- as.integer(sd[[nby_key]])
        re$Jby_t[[t]] <- as.integer(sd[[sprintf("Jby_%d", t)]])
      }
    }
    res_sd <- res[["sd"]]
    re$corr_t <- corr_t
    re$corr_eta <- corr_eta_t
    if (!has_dpar_re) {
      if (is.null(res_sd)) {
        stop("brmscuda: RE model without an sd prior table entry", call. = FALSE)
      }
      if (!identical(res_sd$lb, 0) || is.finite(res_sd$ub)) {
        stop("brmscuda: priors on sd with non-default bounds are not supported ",
             "yet", call. = FALSE)
      }
      # Look priors up by grouping factor: several terms may share one factor.
      if (!all(group_names_t %in% names(res_sd$groups))) {
        if (length(res_sd$groups) != T_re) {
          stop("brmscuda: cannot match the sd prior table (",
               paste(names(res_sd$groups), collapse = ", "),
               ") to the group-level terms", call. = FALSE)
        }
        group_names_t <- names(res_sd$groups)
      }
      re$group_names <- group_names_t
      re_sd_per_m <- vector("list", T_re)
      for (t in seq_len(T_re)) {
        g0 <- res_sd$groups[[group_names_t[t]]]
        re_sd[[t]] <- g0$base
        cn_t <- ranef_coefs_t[[t]]
        if (any(cn_t %in% names(g0$coefs))) {
          if (re$by_t[t]) {
            stop("brmscuda: coef-specific sd priors with gr(by = ) are not ",
                 "supported yet", call. = FALSE)
          }
          re_sd_per_m[[t]] <- lapply(cn_t, function(cn) g0$coefs[[cn]] %||% g0$base)
          re_sd[[t]] <- re_sd_per_m[[t]][[1L]]
        }
      }
    } else {
      re$group_names <- group_names_t
      sd_sources <- list(res[["sd"]],
                         if (!is.null(dpar1)) dpar1$sd_priors else NULL,
                         if (!is.null(dpar2)) dpar2$sd_priors else NULL,
                         if (!is.null(dpar3)) dpar3$sd_priors else NULL)
      if (is_categorical) sd_sources <- c(list(NULL), lapply(cat_raw$dpars, `[[`, "sd_priors"))
      for (t in seq_len(T_re)) {
        M_t <- as.integer(sd[[sprintf("M_%d", t)]])
        td_t <- target_dpar_t[[t]]
        grp_t <- group_names_t[t]
        pm_list <- vector("list", M_t)
        for (m in seq_len(M_t)) {
          src <- sd_sources[[td_t[m] + 1L]]
          if (is.null(src) || is.null(src$groups[[grp_t]])) {
            stop("brmscuda: missing sd prior entry for group '", grp_t, "'", call. = FALSE)
          }
          if (!identical(src$lb, 0) || is.finite(src$ub)) {
            stop("brmscuda: priors on sd with non-default bounds are not supported yet", call. = FALSE)
          }
          g0 <- src$groups[[grp_t]]
          pm_list[m] <- list(g0$coefs[[ranef_coefs_t[[t]][m]]] %||% g0$base)
        }
        re_sd[[t]] <- pm_list[[1L]]
        re_sd_per_m[[t]] <- pm_list
      }
    }
  }

  # 5. parameter layout (item 12: extract constant() scalar parameters — Stan
  # moves them out of parameters {} into transformed parameters {})
  constants <- list()
  res_i <- res[["Intercept"]]
  if (has_intercept && !is.null(res_i) && !is.null(res_i$base) &&
      identical(res_i$base$dist, "constant")) {
    constants[["Intercept"]] <- res_i$base$args[1]
  }
  if (!is.null(dpar1) && !is.null(dpar1$const_int)) {
    constants[[paste0("Intercept_", dpar1$name)]] <- dpar1$const_int
  }
  res_gpar <- if (is.null(gpar) || has_dpar1) NULL else res[[gpar$name]]
  if (!is.null(gpar) && !has_dpar1 && !is.null(res_gpar) && !is.null(res_gpar$base) &&
      identical(res_gpar$base$dist, "constant")) {
    cv <- res_gpar$base$args[1]
    gpar_ub <- if (!is.null(gpar$ub)) gpar$ub else Inf
    if (!(cv > gpar$lb && cv < gpar_ub)) {
      stop("brmscuda: constant(", cv, ") for ", gpar$name,
           " violates bounds [", gpar$lb, ", ", gpar_ub, "]", call. = FALSE)
    }
    constants[[gpar$name]] <- cv
  }
  if (!is.null(dpar2) && !is.null(dpar2$const_int)) {
    constants[[paste0("Intercept_", dpar2$name)]] <- dpar2$const_int
  }
  res_gpar2 <- if (is.null(gpar2) || has_dpar2) NULL else res[[gpar2$name]]
  if (!is.null(gpar2) && !has_dpar2 && !is.null(res_gpar2) && !is.null(res_gpar2$base) &&
      identical(res_gpar2$base$dist, "constant")) {
    cv2 <- res_gpar2$base$args[1]
    if (!(cv2 > gpar2$lb && cv2 < gpar2$ub)) {
      stop("brmscuda: constant(", cv2, ") for ", gpar2$name,
           " violates bounds [", gpar2$lb, ", ", gpar2$ub, "]", call. = FALSE)
    }
    constants[[gpar2$name]] <- cv2
  }
  if (!is.null(dpar3) && !is.null(dpar3$const_int)) {
    constants[[paste0("Intercept_", dpar3$name)]] <- dpar3$const_int
  }
  res_gpar3 <- if (is.null(gpar3) || has_dpar3) NULL else res[[gpar3$name]]
  if (!is.null(gpar3) && !has_dpar3 && !is.null(res_gpar3) && !is.null(res_gpar3$base) &&
      identical(res_gpar3$base$dist, "constant")) {
    cv3 <- res_gpar3$base$args[1]
    if (!(cv3 > gpar3$lb && cv3 < gpar3$ub)) {
      stop("brmscuda: constant(", cv3, ") for ", gpar3$name,
           " violates bounds [", gpar3$lb, ", ", gpar3$ub, "]", call. = FALSE)
    }
    constants[[gpar3$name]] <- cv3
  }
  if (is_ordinal) {
    constants[["disc"]] <- if ("disc" %in% names(sd)) as.numeric(sd$disc) else 1.0
  }
  if (has_se && !se_has_sigma) {
    constants[["sigma"]] <- as.numeric(sd$sigma)
  }
  constants_ir <- if (length(constants)) constants else NULL

  # Pack extra obs_d columns (Item 19+: dpar1 Xc, dpar2 Xc; Item 20: Xs, Zs_i_j)
  obs_d_cols <- list()
  obs_d_off <- 0L
  if (!is.null(dpar1) && dpar1$Kc > 0L) {
    dpar1$obs_d_offset <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- dpar1$Xc
    obs_d_off <- obs_d_off + dpar1$Kc
  }
  if (!is.null(dpar2) && dpar2$Kc > 0L) {
    dpar2$obs_d_offset <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- dpar2$Xc
    obs_d_off <- obs_d_off + dpar2$Kc
  }
  if (!is.null(dpar3) && dpar3$Kc > 0L) {
    dpar3$obs_d_offset <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- dpar3$Xc
    obs_d_off <- obs_d_off + dpar3$Kc
  }

  # Item 20: assemble smooth IR + pack Xs and Zs_i_j into obs_d
  smooth_ir <- NULL
  res_b <- res[["b"]] %||% list(lb = -Inf, ub = Inf, coefs = list(),
                                ncoef = 0L, base = NULL)
  if (has_smooth) {
    xs_off <- obs_d_off
    if (sm_Ks > 0L) {
      obs_d_cols[[length(obs_d_cols) + 1L]] <- sm_Xs
      obs_d_off <- obs_d_off + sm_Ks
    }
    res_sds <- res[["sds"]]
    if (any_pen_sm) {
      if (is.null(res_sds)) {
        stop("brmscuda: penalized smooth model without sds prior entry", call. = FALSE)
      }
      if (!identical(res_sds$lb, 0) || is.finite(res_sds$ub)) {
        stop("brmscuda: priors on sds with non-default bounds are not supported yet",
             call. = FALSE)
      }
    }
    sm_terms <- vector("list", length(sm_terms_raw))
    for (i in seq_along(sm_terms_raw)) {
      ti <- sm_terms_raw[[i]]
      obs_offs_i <- integer(ti$nb)
      for (j in seq_len(ti$nb)) {
        obs_offs_i[j] <- obs_d_off
        obs_d_cols[[length(obs_d_cols) + 1L]] <- ti$Zs[[j]]
        obs_d_off <- obs_d_off + as.integer(ti$knots[j])
      }
      sds_pr <- NULL
      if (ti$nb > 0L) {
        lbl <- sm_labels[i]
        d_raw <- if (!is.null(res_sds$coefs[[lbl]])) res_sds$coefs[[lbl]] else res_sds$base
        if (is.null(d_raw) || identical(d_raw$dist, "flat")) {
          sds_pr <- list(type = 0L, args = numeric(0), trunc = 0)
        } else if (identical(d_raw$dist, "constant")) {
          stop("brmscuda: constant() prior on sds is not supported yet", call. = FALSE)
        } else {
          # Exact brms stan_smooths truncation rule: ncoef = 1 per sds_i vector
          # (even when nb_i > 1, e.g. t2(x1, x2); verified against brms 2.23.0).
          sds_pr <- list(
            type = d_raw$type,
            args = d_raw$args,
            trunc = .brmscuda_trunc_const(d_raw$dist, d_raw$args,
                                          par_lb = 0, par_ub = Inf,
                                          ncoef = 1L, what = sprintf("sds_%d", i))
          )
        }
      }
      sm_terms[[i]] <- list(
        nb = ti$nb, knots = ti$knots, label = sm_labels[i],
        obs_offs = obs_offs_i, sds_prior = sds_pr, Zs = ti$Zs
      )
    }
    bs_descs <- if (sm_Ks > 0L) {
      .brmscuda_expand_b_priors(res_b, sm_bs_names,
                                par_lb = res_b$lb, par_ub = res_b$ub)
    } else list()
    smooth_ir <- list(
      Ks = sm_Ks, bs_names = sm_bs_names, Xs = sm_Xs, xs_obs_off = xs_off,
      S = length(sm_terms), terms = sm_terms,
      priors = list(bs = bs_descs)
    )
  }

  # Item 21: assemble GP IR + pack HSGP Phi/slambda & exact GP Xgp/Jgp/Cgp
  obs_i_cols <- list()
  obs_i_off <- 0L
  aux_d_parts <- list()
  aux_d_off <- 0L
  gp_ir <- NULL
  if (has_gp) {
    res_sdgp <- res[["sdgp"]]
    res_lscale <- res[["lscale"]]
    if (is.null(res_sdgp) || is.null(res_lscale)) {
      stop("brmscuda: GP model missing sdgp/lscale prior entries", call. = FALSE)
    }
    if (!identical(res_sdgp$lb, 0) || is.finite(res_sdgp$ub) ||
        !identical(res_lscale$lb, 0) || is.finite(res_lscale$ub)) {
      stop("brmscuda: priors on sdgp/lscale with non-default bounds are not supported yet",
           call. = FALSE)
    }
    sd_pos <- 0L
    ls_pos <- 0L
    gp_terms <- vector("list", length(gp_terms_raw))
    for (i in seq_along(gp_terms_raw)) {
      gi <- gp_terms_raw[[i]]
      Kgp <- gi$Kgp; Dgp <- gi$Dgp; Dls <- gi$Dls
      sdgp_prs <- vector("list", Kgp)
      for (k in seq_len(Kgp)) {
        sd_pos <- sd_pos + 1L
        cn <- gp_sdgp_coefs[sd_pos]
        d_raw <- if (!is.null(res_sdgp$coefs[[cn]])) res_sdgp$coefs[[cn]] else res_sdgp$base
        if (is.null(d_raw) || identical(d_raw$dist, "flat")) {
          sdgp_prs[[k]] <- list(type = 0L, args = numeric(0), trunc = 0)
        } else if (identical(d_raw$dist, "constant")) {
          stop("brmscuda: constant() prior on sdgp is not supported yet", call. = FALSE)
        } else {
          sdgp_prs[[k]] <- list(
            type = d_raw$type, args = d_raw$args,
            trunc = .brmscuda_trunc_const(d_raw$dist, d_raw$args, 0, Inf,
                                          ncoef = 1L, what = sprintf("sdgp_%d[%d]", i, k))
          )
        }
      }
      lscale_prs <- vector("list", Kgp * Dls)
      for (k in seq_len(Kgp)) {
        for (d in seq_len(Dls)) {
          ls_pos <- ls_pos + 1L
          cn <- gp_lscale_coefs[ls_pos]
          d_raw <- if (!is.null(res_lscale$coefs[[cn]])) res_lscale$coefs[[cn]] else res_lscale$base
          idx_kd <- (k - 1L) * Dls + d
          if (is.null(d_raw) || identical(d_raw$dist, "flat")) {
            lscale_prs[[idx_kd]] <- list(type = 0L, args = numeric(0), trunc = 0)
          } else if (identical(d_raw$dist, "constant")) {
            stop("brmscuda: constant() prior on lscale is not supported yet", call. = FALSE)
          } else {
            lscale_prs[[idx_kd]] <- list(
              type = d_raw$type, args = d_raw$args,
              trunc = .brmscuda_trunc_const(d_raw$dist, d_raw$args, 0, Inf,
                                            ncoef = 1L, what = sprintf("lscale_%d[%d,%d]", i, k, d))
            )
          }
        }
      }
      subs_out <- vector("list", Kgp)
      for (k in seq_len(Kgp)) {
        sb <- gi$subs[[k]]
        if (gi$is_hsgp) {
          # Pre-scatter Phi_full[N, NBgp] into obs_d; slambda[NBgp x Dgp] row-major into aux_d
          Phi_full <- matrix(0.0, nrow = nrow(X), ncol = gi$NBgp)
          Phi_full[sb$Igp, ] <- sb$Cgp * sb$Xgp[sb$Jgp, , drop = FALSE]
          od_off <- obs_d_off
          obs_d_cols[[length(obs_d_cols) + 1L]] <- Phi_full
          obs_d_off <- obs_d_off + gi$NBgp
          ad_off <- aux_d_off
          aux_d_parts[[length(aux_d_parts) + 1L]] <- as.vector(t(sb$slambda))
          aux_d_off <- aux_d_off + gi$NBgp * Dgp
          subs_out[[k]] <- list(
            z_size = sb$z_size, Nsubgp = sb$Nsubgp,
            obs_d_off = od_off, obs_i_col = -1L, aux_d_off = ad_off,
            has_cgp = FALSE, Phi_full = Phi_full, slambda = sb$slambda
          )
        } else {
          # Exact GP: Xgp[Nsubgp x Dgp] row-major in aux_d; j_obs[N] in obs_i; optional c_obs[N] in obs_d
          ad_off <- aux_d_off
          aux_d_parts[[length(aux_d_parts) + 1L]] <- as.vector(t(sb$Xgp))
          aux_d_off <- aux_d_off + sb$Nsubgp * Dgp
          j_obs <- integer(nrow(X))
          j_obs[sb$Igp] <- sb$Jgp
          oi_col <- obs_i_off
          obs_i_cols[[length(obs_i_cols) + 1L]] <- matrix(j_obs, ncol = 1L)
          obs_i_off <- obs_i_off + 1L
          od_off <- -1L
          c_obs <- NULL
          if (isTRUE(sb$has_cgp)) {
            c_obs <- numeric(nrow(X))
            c_obs[sb$Igp] <- sb$Cgp
            od_off <- obs_d_off
            obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(c_obs, ncol = 1L)
            obs_d_off <- obs_d_off + 1L
          }
          subs_out[[k]] <- list(
            z_size = sb$z_size, Nsubgp = sb$Nsubgp,
            obs_d_off = od_off, obs_i_col = oi_col, aux_d_off = ad_off,
            has_cgp = isTRUE(sb$has_cgp),
            Xgp = sb$Xgp, j_obs = j_obs, c_obs = c_obs
          )
        }
      }
      gp_terms[[i]] <- list(
        Kgp = Kgp, Dgp = Dgp, Dls = Dls, iso = gi$iso,
        is_hsgp = gi$is_hsgp, NBgp = gi$NBgp,
        cov = gi$cov, cov_code = gi$cov_code,
        subs = subs_out, sdgp_priors = sdgp_prs, lscale_priors = lscale_prs
      )
    }
    gp_ir <- list(G = length(gp_terms), terms = gp_terms)
  }

  # Item 22: pack mo() Xmo into obs_i, Csp into obs_d, con_simo into aux_d
  mo_ir <- NULL
  if (has_mo) {
    xmo_oi_cols <- integer(mo_raw$Imo)
    con_ad_offs <- integer(mo_raw$Imo)
    for (m in seq_len(mo_raw$Imo)) {
      xmo_oi_cols[m] <- obs_i_off
      obs_i_cols[[length(obs_i_cols) + 1L]] <- matrix(mo_raw$Xmo_list[[m]], ncol = 1L)
      obs_i_off <- obs_i_off + 1L
      con_ad_offs[m] <- aux_d_off
      aux_d_parts[[length(aux_d_parts) + 1L]] <- mo_raw$con_simo[[m]]
      aux_d_off <- aux_d_off + length(mo_raw$con_simo[[m]])
    }
    csp_od_cols <- integer(mo_raw$n_csp)
    for (c_i in seq_len(mo_raw$n_csp)) {
      csp_od_cols[c_i] <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(mo_raw$Csp_list[[c_i]], ncol = 1L)
      obs_d_off <- obs_d_off + 1L
    }
    bsp_priors <- .brmscuda_expand_b_priors(res_b, mo_raw$coef_names,
                                            par_lb = res_b$lb, par_ub = res_b$ub)
    mo_ir <- list(
      Ksp = mo_raw$Ksp, Imo = mo_raw$Imo, Jmo = mo_raw$Jmo,
      con_simo = mo_raw$con_simo,
      terms = mo_raw$terms, coef_names = mo_raw$coef_names,
      n_csp = mo_raw$n_csp,
      Xmo = do.call(cbind, mo_raw$Xmo_list),
      Csp = if (mo_raw$n_csp > 0L) do.call(cbind, mo_raw$Csp_list) else NULL,
      xmo_obs_i_cols = xmo_oi_cols,
      con_aux_d_offs = con_ad_offs,
      csp_obs_d_cols = csp_od_cols,
      bsp_priors = bsp_priors
    )
  }

  # Item 23: pack ordinal Xcs into obs_d + resolve threshold & bcs priors
  ordinal_ir <- NULL
  if (is_ordinal) {
    if (!is.null(res_i) && (is.finite(res_i$lb) || is.finite(res_i$ub))) {
      stop("brmscuda: explicit bounds on ordinal Intercept are not supported yet",
           call. = FALSE)
    }
    xcs_od_off <- -1L
    if (ord_Kcs > 0L) {
      xcs_od_off <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- ord_Xcs
      obs_d_off <- obs_d_off + ord_Kcs
    }
    int_priors <- lapply(seq_len(ord_nthres), function(k) {
      ck <- as.character(k)
      cand <- if (!is.null(res_i) && !is.null(res_i$coefs[[ck]])) res_i$coefs[[ck]] else
              if (!is.null(res_i)) res_i$base else NULL
      if (is.null(cand) || identical(cand$dist, "flat")) {
        list(type = 0L, args = numeric(0), trunc = 0)
      } else {
        list(type = cand$type, args = cand$args, trunc = 0)
      }
    })
    bcs_priors <- if (ord_Kcs > 0L) {
      .brmscuda_expand_b_priors(res_b, cs_coef_names,
                                par_lb = res_b$lb, par_ub = res_b$ub)
    } else list()
    ordinal_ir <- list(
      nthres = ord_nthres,
      is_ordered = identical(fam_name, "cumulative"),
      link_code = unname(.BRMSCUDA_ORDINAL_LINK_CODES[[skel$family$link]]),
      int_priors = int_priors,
      Kcs = ord_Kcs,
      Xcs = ord_Xcs,
      xcs_obs_d_off = xcs_od_off,
      cs_coef_names = cs_coef_names,
      bcs_priors = bcs_priors
    )
  }

  # Item 24: pack categorical Xc_<dp> into obs_d
  categorical_ir <- NULL
  if (is_categorical) {
    for (ci in seq_along(cat_raw$dpars)) {
      dp_c <- cat_raw$dpars[[ci]]
      if (dp_c$Kc > 0L) {
        dp_c$obs_d_offset <- obs_d_off
        obs_d_cols[[length(obs_d_cols) + 1L]] <- dp_c$Xc
        obs_d_off <- obs_d_off + dp_c$Kc
      } else {
        dp_c$obs_d_offset <- -1L
      }
      if (!is.null(dp_c$off_values)) {
        dp_c$offset_col <- obs_d_off
        obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(dp_c$off_values, ncol = 1L)
        obs_d_off <- obs_d_off + 1L
      }
      cat_raw$dpars[[ci]] <- dp_c
    }
    categorical_ir <- cat_raw
  }

  # Item 26: rate(denom) — pack denom into obs_d
  rate_ir <- NULL
  if ("denom" %in% names(sd)) {
    if (!(fam_name %in% c("poisson", "negbinomial", "negbinomial2", "geometric"))) {
      stop("brmscuda: rate() is not supported for family '", fam_name, "'",
           call. = FALSE)
    }
    denom <- as.numeric(sd$denom)
    if (length(denom) != nrow(X) || any(!is.finite(denom)) || any(denom <= 0)) {
      stop("brmscuda: rate() denom must be positive finite numeric of length N",
           call. = FALSE)
    }
    rate_od_col <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(denom, ncol = 1L)
    obs_d_off <- obs_d_off + 1L
    rate_ir <- list(obs_d_col = rate_od_col, denom = denom)
  }

  if (!is.null(runtime_ub)) {
    runtime_ub$obs_d_col <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(rep(runtime_ub$ub, nrow(X)), ncol = 1L)
    obs_d_off <- obs_d_off + 1L
  }

  # Item 27: pack R2D2_cons_D2 into aux_d
  shrinkage_ir <- NULL
  if (!is.null(shrinkage_raw)) {
    if (isTRUE(shrinkage_raw$autoscale) && !is.null(constants_ir[["sigma"]])) {
      stop("brmscuda: horseshoe()/R2D2() autoscale with constant() sigma is not supported yet",
           call. = FALSE)
    }
    shrinkage_ir <- shrinkage_raw
    if (identical(shrinkage_ir$type, "R2D2")) {
      shrinkage_ir$cons_aux_d_off <- aux_d_off
      aux_d_parts[[length(aux_d_parts) + 1L]] <- shrinkage_ir$R2D2_cons_D2
      aux_d_off <- aux_d_off + length(shrinkage_ir$R2D2_cons_D2)
    }
  }

  # Item 29: cens() and trunc() — pack cens into obs_i, rcens/lb/ub into obs_d
  cens_trunc_ir <- NULL
  has_cens <- "cens" %in% names(sd)
  has_trunc <- ("lb" %in% names(sd)) || ("ub" %in% names(sd))
  if (has_cens || has_trunc) {
    ct_ok <- (fam_name == "gaussian" && skel$family$link == "identity") ||
             (fam_name == "lognormal" && skel$family$link == "identity") ||
             (fam_name == "exponential" && skel$family$link == "log") ||
             (fam_name == "weibull" && skel$family$link == "log") ||
             (fam_name == "poisson" && skel$family$link == "log")
    if (!ct_ok) {
      stop("brmscuda: cens()/trunc() is currently supported for gaussian(identity), lognormal(identity), exponential(log), weibull(log), and poisson(log); got ",
           fam_name, "(", skel$family$link, ")", call. = FALSE)
    }
    cens_oi_col <- -1L
    rcens_od_col <- -1L
    lb_od_col <- -1L
    ub_od_col <- -1L
    has_rcens <- FALSE
    lb_vec <- NULL
    ub_vec <- NULL
    if (has_cens) {
      cens_v <- as.integer(sd$cens)
      cens_oi_col <- obs_i_off
      obs_i_cols[[length(obs_i_cols) + 1L]] <- matrix(cens_v, ncol = 1L)
      obs_i_off <- obs_i_off + 1L
      if ("rcens" %in% names(sd)) {
        has_rcens <- TRUE
        rcens_od_col <- obs_d_off
        obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(as.numeric(sd$rcens), ncol = 1L)
        obs_d_off <- obs_d_off + 1L
      }
    }
    if (has_trunc) {
      lb_vec <- if ("lb" %in% names(sd)) as.numeric(sd$lb) else rep(-Inf, nrow(X))
      ub_vec <- if ("ub" %in% names(sd)) as.numeric(sd$ub) else rep(Inf, nrow(X))
      if (length(lb_vec) == 1L) lb_vec <- rep(lb_vec, nrow(X))
      if (length(ub_vec) == 1L) ub_vec <- rep(ub_vec, nrow(X))
      lb_od_col <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(lb_vec, ncol = 1L)
      obs_d_off <- obs_d_off + 1L
      ub_od_col <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(ub_vec, ncol = 1L)
      obs_d_off <- obs_d_off + 1L
    }
    cens_trunc_ir <- list(
      has_cens = has_cens, has_rcens = has_rcens, has_trunc = has_trunc,
      is_discrete = identical(fam_name, "poisson"),
      cens_oi_col = cens_oi_col, rcens_od_col = rcens_od_col,
      lb_od_col = lb_od_col, ub_od_col = ub_od_col,
      lb = lb_vec, ub = ub_vec
    )
  }

  # Item 30: se() known sampling error — pack se into obs_d
  se_ir <- NULL
  if (has_se) {
    se_ok <- (fam_name %in% c("gaussian", "student", "skew_normal")) &&
             identical(skel$family$link, "identity") &&
             !has_dpar1 && is.null(cens_trunc_ir)
    if (!se_ok) {
      stop("brmscuda: se() is supported for gaussian/student/skew_normal (identity) without sigma dpar or cens/trunc",
           call. = FALSE)
    }
    se_vec <- as.numeric(sd$se)
    if (length(se_vec) != nrow(X) || any(!is.finite(se_vec)) || any(se_vec < 0)) {
      stop("brmscuda: se() vector must be non-negative finite of length N", call. = FALSE)
    }
    se_od_col <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(se_vec, ncol = 1L)
    obs_d_off <- obs_d_off + 1L
    se_ir <- list(has_sigma = se_has_sigma, obs_d_col = se_od_col, se = se_vec)
  }

  # Item 30: mi() missing response — pack mi_pos into obs_i
  mi_ir <- NULL
  if (("Nmi" %in% names(sd)) && (as.integer(sd$Nmi) > 0L)) {
    mi_ok <- (fam_name %in% c("gaussian", "lognormal", "student", "skew_normal")) &&
             identical(skel$family$link, "identity") &&
             is.null(cens_trunc_ir) && is.null(se_ir)
    if (!mi_ok) {
      stop("brmscuda: mi() response imputation is supported for gaussian/lognormal/student/skew_normal (identity) without cens/trunc/se",
           call. = FALSE)
    }
    Nmi <- as.integer(sd$Nmi)
    Jmi <- as.integer(sd$Jmi)
    if (length(Jmi) != Nmi || anyNA(Jmi) || any(Jmi < 1L) || any(Jmi > nrow(X))) {
      stop("brmscuda: invalid Jmi indices for mi()", call. = FALSE)
    }
    lbmi <- if ("lbmi" %in% names(sd)) as.numeric(sd$lbmi) else -Inf
    ubmi <- if ("ubmi" %in% names(sd)) as.numeric(sd$ubmi) else Inf
    if (is.finite(ubmi) || (is.finite(lbmi) && lbmi != 0)) {
      stop("brmscuda: finite custom bounds lbmi/ubmi on mi() are not supported yet", call. = FALSE)
    }
    mi_tr <- if (is.finite(lbmi) && lbmi == 0) 1L else 0L
    mi_pos <- rep(-1L, nrow(X))
    mi_pos[Jmi] <- seq.int(0L, Nmi - 1L)
    mi_oi_col <- obs_i_off
    obs_i_cols[[length(obs_i_cols) + 1L]] <- matrix(mi_pos, ncol = 1L)
    obs_i_off <- obs_i_off + 1L
    mi_ir <- list(Nmi = Nmi, Jmi = Jmi, lb = lbmi, ub = ubmi,
                  transform = mi_tr, obs_i_col = mi_oi_col, mi_pos = mi_pos)
  }

  # Item 30: me() measurement error predictors — pack Xn_m, noise_m, Csp into obs_d
  me_ir <- NULL
  if (has_me) {
    Mme <- me_raw$Mme
    xn_od_cols <- integer(Mme)
    noise_od_cols <- integer(Mme)
    for (m in seq_len(Mme)) {
      xn_od_cols[m] <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(me_raw$Xn_list[[m]], ncol = 1L)
      obs_d_off <- obs_d_off + 1L
      noise_od_cols[m] <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(me_raw$noise_list[[m]], ncol = 1L)
      obs_d_off <- obs_d_off + 1L
    }
    csp_od_cols <- integer(me_raw$n_csp)
    for (c_i in seq_len(me_raw$n_csp)) {
      csp_od_cols[c_i] <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(me_raw$Csp_list[[c_i]], ncol = 1L)
      obs_d_off <- obs_d_off + 1L
    }
    bsp_priors <- .brmscuda_expand_b_priors(res_b, me_raw$coef_names,
                                            par_lb = res_b$lb, par_ub = res_b$ub)
    res_mm <- res[["meanme"]] %||% list(lb = -Inf, ub = Inf, coefs = list(), base = NULL)
    res_sm <- res[["sdme"]] %||% list(lb = 0, ub = Inf, coefs = list(), base = NULL)
    if (!identical(res_sm$lb, 0) || is.finite(res_sm$ub)) {
      stop("brmscuda: non-default bounds on sdme are not supported yet", call. = FALSE)
    }
    mm_tr <- if (is.finite(res_mm$lb) && is.finite(res_mm$ub)) 3L else
             if (is.finite(res_mm$lb)) 1L else
             if (is.finite(res_mm$ub)) 2L else 0L
    meanme_priors <- .brmscuda_expand_b_priors(res_mm, me_raw$me_coef_names,
                                               par_lb = res_mm$lb, par_ub = res_mm$ub)
    sdme_priors <- .brmscuda_expand_b_priors(res_sm, me_raw$me_coef_names,
                                             par_lb = 0, par_ub = Inf)
    me_ir <- list(
      Ksp = me_raw$Ksp, Mme = Mme, N = me_raw$N,
      terms = me_raw$terms, coef_names = me_raw$coef_names,
      me_coef_names = me_raw$me_coef_names,
      n_csp = me_raw$n_csp,
      Xn = do.call(cbind, me_raw$Xn_list),
      noise = do.call(cbind, me_raw$noise_list),
      Csp = if (me_raw$n_csp > 0L) do.call(cbind, me_raw$Csp_list) else NULL,
      xn_obs_d_cols = xn_od_cols,
      noise_obs_d_cols = noise_od_cols,
      csp_obs_d_cols = csp_od_cols,
      bsp_priors = bsp_priors,
      meanme_lb = res_mm$lb, meanme_ub = res_mm$ub, meanme_transform = mm_tr,
      meanme_priors = meanme_priors,
      sdme_priors = sdme_priors
    )
  }

  # Item 31: pack mm() multi-membership J_t_k (obs_i) and W_t_k * Z_t_m_k (obs_d).
  # Group-level terms 3.. use the same pools (the engine ABI has pointers for two
  # terms): J_t is one obs_i column, Z_t_m are M_t obs_d columns.
  if (!is.null(re)) {
    for (t in seq_len(re$T)) {
      if (re$mm_K[t] == 0L && t > 2L) {
        re$mm_oi_off[t] <- obs_i_off
        obs_i_cols[[length(obs_i_cols) + 1L]] <- matrix(re[[sprintf("J_%d", t)]], ncol = 1L)
        obs_i_off <- obs_i_off + 1L
        re$mm_od_off[t] <- obs_d_off
        M_t <- re[[sprintf("M_%d", t)]]
        obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(re[[sprintf("Z_%d", t)]], ncol = M_t)
        obs_d_off <- obs_d_off + M_t
      } else if (re$mm_K[t] > 0L) {
        re$mm_oi_off[t] <- obs_i_off
        obs_i_cols[[length(obs_i_cols) + 1L]] <- re$mm_J[[t]]
        obs_i_off <- obs_i_off + ncol(re$mm_J[[t]])
        re$mm_od_off[t] <- obs_d_off
        obs_d_cols[[length(obs_d_cols) + 1L]] <- re$mm_WZ[[t]]
        obs_d_off <- obs_d_off + ncol(re$mm_WZ[[t]])
      }
    }
  }

  obs_d <- if (length(obs_d_cols)) do.call(cbind, obs_d_cols) else NULL
  if (!is.null(obs_d)) storage.mode(obs_d) <- "double"
  obs_i <- if (length(obs_i_cols)) do.call(cbind, obs_i_cols) else NULL
  if (!is.null(obs_i)) storage.mode(obs_i) <- "integer"
  aux_d <- if (length(aux_d_parts)) unlist(aux_d_parts, use.names = FALSE) else NULL
  if (!is.null(aux_d)) storage.mode(aux_d) <- "double"

  lay <- .brmscuda_build_params(has_intercept, K, Kc, gpar,
                                res_b,
                                res_i, res_gpar, re = re,
                                gpar2 = gpar2, constants = constants_ir,
                                dpar1 = dpar1, dpar2 = dpar2,
                                smooth = smooth_ir, gp = gp_ir, mo = mo_ir,
                                ordinal = ordinal_ir, categorical = categorical_ir,
                                gpar3 = gpar3, dpar3 = dpar3,
                                shrinkage = shrinkage_ir,
                                me = me_ir, mi = mi_ir)

  # 6. prior descriptors (per-element for b, scalars for Intercept/sigma)
  descs <- if (!is.null(shrinkage_ir)) {
    lapply(seq_along(coef_names), function(j)
      list(type = 0L, args = numeric(0), trunc = 0))
  } else if (length(coef_names) > 0L) {
    .brmscuda_expand_b_priors(res_b, coef_names,
                              par_lb = res_b$lb, par_ub = res_b$ub)
  } else {
    list()
  }
  priors <- list(b = list(descs = descs))
  if (has_intercept && !is_ordinal && is.null(constants_ir[["Intercept"]])) {
    priors$Intercept <- if (is.null(res_i)) NULL else
      .brmscuda_expand_scalar_prior(res_i, res_i$lb, res_i$ub, "Intercept")
  }
  if (!is.null(gpar) && !has_dpar1 && is.null(constants_ir[[gpar$name]])) {
    gpar_ub <- if (!is.null(gpar$ub)) gpar$ub else Inf
    priors[[gpar$name]] <- if (is.null(res_gpar)) NULL else
      .brmscuda_expand_scalar_prior(res_gpar, gpar$lb, gpar_ub, gpar$name)
  }
  if (!is.null(gpar2) && !has_dpar2 && is.null(constants_ir[[gpar2$name]])) {
    priors[[gpar2$name]] <- if (is.null(res_gpar2)) NULL else
      .brmscuda_expand_scalar_prior(res_gpar2, gpar2$lb, gpar2$ub, gpar2$name)
  }
  if (!is.null(gpar3) && !has_dpar3 && is.null(constants_ir[[gpar3$name]])) {
    priors[[gpar3$name]] <- if (is.null(res_gpar3)) NULL else
      .brmscuda_expand_scalar_prior(res_gpar3, gpar3$lb, gpar3$ub, gpar3$name)
  }
  if (!is.null(re)) {
    priors$sd <- lapply(seq_len(re$T), function(t) {
      pm_list <- re_sd_per_m[[t]]
      if (!is.null(pm_list)) {
        per_m <- lapply(seq_along(pm_list), function(m) {
          d <- pm_list[[m]]
          if (is.null(d) || identical(d$dist, "flat")) {
            return(list(type = 0L, args = numeric(0), trunc = 0))
          }
          list(
            type = d$type,
            args = d$args,
            trunc = .brmscuda_trunc_const(d$dist, d$args,
                                          par_lb = 0, par_ub = Inf,
                                          ncoef = 1L,
                                          what = sprintf("sd_%d[%d]", t, m))
          )
        })
        return(list(type = 0L, args = numeric(0), trunc = 0, per_m = per_m))
      }
      d <- re_sd[[t]]
      if (is.null(d) || identical(d$dist, "flat")) {
        return(list(type = 0L, args = numeric(0), trunc = 0))
      }
      list(
        type = d$type,
        args = d$args,
        trunc = .brmscuda_trunc_const(d$dist, d$args,
                                      par_lb = res_sd$lb, par_ub = res_sd$ub,
                                      ncoef = re[[sprintf("M_%d", t)]],
                                      what = sprintf("sd_%d", t))
      )
    })
  }

  # 7. likelihood + data
  Y <- as.numeric(sd$Y)
  if (!is.null(mi_ir)) {
    Y[mi_ir$Jmi] <- 0.0
  }
  trials <- if ("trials" %in% names(sd)) as.integer(sd$trials) else NULL
  offsets <- if ("offsets" %in% names(sd)) as.numeric(sd$offsets) else NULL
  weights <- if ("weights" %in% names(sd)) as.numeric(sd$weights) else NULL
  if (fam_name %in% c("binomial", "beta_binomial") && is.null(trials)) {
    stop("brmscuda: binomial model without trials in standata", call. = FALSE)
  }
  means_X <- if (is_ordinal) {
    if (Kc > 0L) colMeans(X) else numeric(0)
  } else if (has_intercept) {
    colMeans(X[, -1, drop = FALSE])
  } else {
    numeric(0)
  }
  Xc <- if (is_ordinal) {
    if (Kc > 0L) X - matrix(means_X, nrow = nrow(X), ncol = Kc, byrow = TRUE) else X
  } else if (has_intercept) {
    X[, -1, drop = FALSE] - matrix(means_X, nrow = nrow(X), ncol = length(means_X),
                                   byrow = TRUE)
  } else {
    X
  }
  storage.mode(Xc) <- "double"

  ir <- list(
    ir_version = .BRMSCUDA_IR_VERSION,
    brms_version = bv,
    supported = TRUE,
    family = list(name = fam_name,
                  link = unname(skel$family$link),
                  code = unname(.BRMSCUDA_FAMILY_CODES[fam_name])),
    params = lay$params,
    D = lay$D,
    K = K,
    Kc = Kc,
    has_intercept = has_intercept,
    coef_names = coef_names,
    colnames_X = colnames(X),
    priors = priors,
    likelihood = list(code = unname(.BRMSCUDA_FAMILY_CODES[[fam_name]]),
                      has_trials = !is.null(trials),
                      has_offsets = !is.null(offsets),
                      has_weights = !is.null(weights)),
    # Item 8/9b: family-driven global parameter descriptors (NULL when absent).
    global = gpar,
    global2 = gpar2,
    global3 = gpar3,
    runtime_ub = runtime_ub,
    dpar1 = dpar1,
    dpar2 = dpar2,
    dpar3 = dpar3,
    smooth = smooth_ir,
    gp = gp_ir,
    mo = mo_ir,
    ordinal = ordinal_ir,
    categorical = categorical_ir,
    rate = rate_ir,
    cens_trunc = cens_trunc_ir,
    se = se_ir,
    me = me_ir,
    mi = mi_ir,
    shrinkage = shrinkage_ir,
    constants = constants_ir,
    re = re,
    data = list(N = nrow(X), X = X, Y = Y, trials = trials,
                offsets = offsets, weights = weights,
                means_X = means_X, Xc = Xc,
                obs_d = obs_d, obs_i = obs_i,
                aux_d = aux_d, aux_i = NULL)
  )
  if (isTRUE(fp32_gemv)) ir$fp32_gemv <- TRUE
  ir$structure_hash <- .brmscuda_hash_string(.brmscuda_structure_string(ir))
  ir
}


#' Check whether a brms model is supported by the brmscuda GPU backend
#'
#' Non-throwing companion to [brmscuda_ir()]. Returns a report listing
#' supported/unsupported status, the reasons, and the memory path the
#' code generator would choose. `brm_cuda()` uses this before compiling and
#' falls back to Stan (`brms::brm()`) when unsupported (plan section 3.6).
#'
#' @inheritParams brmscuda_ir
#' @return A list with elements `supported` (logical), `reasons`
#'   (character vector; empty when supported), `memory_path` ("shared" or
#'   "global"; NA when unsupported), and `ir` (the IR when supported, else
#'   NULL).
#' @export
brmscuda_check <- function(formula, data, family = NULL,
                           prior = NULL, ...) {
  ir <- tryCatch(brmscuda_ir(formula, data, family, prior, ...),
                 error = function(e) e)
  if (inherits(ir, "error")) {
    msg <- conditionMessage(ir)
    msg <- sub("^brmscuda: ", "", msg)
    return(list(supported = FALSE, reasons = msg, memory_path = NA_character_,
                ir = NULL))
  }
  mp <- .brmscuda_memory_path(ir)
  list(supported = TRUE, reasons = character(0), memory_path = mp, ir = ir)
}

# Memory-path decision (plan section 3.4, Item 39): models whose centered
# design matrix fits in <= 32 KB per block (N * Kc * 8 <= 32768) qualify for
# the shared-memory fast path; larger models use the L2-cached global-memory
# path. Nothing falls back to Stan for memory reasons.
.brmscuda_memory_path <- function(ir) {
  n_obs <- as.numeric(ir$data$N %||% 0L)
  kc <- as.numeric(ir$Kc %||% 0L)
  if (kc > 0 && n_obs * kc * 8 <= 32768) "shared" else "global"
}

# ---- Item 33: Multivariate mvbind() IR builder -------------------------------
.brmscuda_ir_mv <- function(formula, data, family = NULL, prior = NULL, bv, ...) {
  skel <- tryCatch(
    .brms_empty(formula, data = data, family = family, prior = prior, ...),
    error = function(e) e
  )
  if (inherits(skel, "error")) {
    stop("brmscuda: brm(empty = TRUE) failed: ", conditionMessage(skel), call. = FALSE)
  }
  if (!inherits(skel$formula, "mvbrmsformula")) {
    stop("brmscuda: expected mvbrmsformula for mvbind()", call. = FALSE)
  }
  sd <- tryCatch(
    suppressMessages(brms::standata(formula, data = data, family = family,
                                    prior = prior, ...)),
    error = function(e) e
  )
  if (inherits(sd, "error")) {
    stop("brmscuda: standata() failed: ", conditionMessage(sd), call. = FALSE)
  }
  ps <- brms::prior_summary(skel)
  bt <- brms::brmsterms(skel$formula)
  mv_forms <- if (!is.null(bt$terms)) bt$terms else skel$formula$forms
  resp_names <- names(mv_forms)
  R <- length(resp_names)
  if (R < 2L || R > 8L) {
    stop("brmscuda: mvbind() supports 2..8 responses; got ", R, call. = FALSE)
  }
  has_rescor <- isTRUE(bt$rescor) || isTRUE(skel$formula$rescor)
  N_obs <- as.integer(sd$N)

  # Strict allowlist of standata keys for mvbind()
  allowed_mv <- c("N", "prior_only", if (has_rescor) c("nresp", "nrescor"))
  for (rn in resp_names) {
    allowed_mv <- c(allowed_mv,
                    paste0(c("N_", "Y_", "K_", "Kc_", "X_", "nu_"), rn))
  }
  unk <- setdiff(names(sd), allowed_mv)
  if (length(unk)) {
    stop("brmscuda: unsupported feature(s) in mvbind() standata: ",
         paste(unk, collapse = ", "), call. = FALSE)
  }

  fams <- unname(vapply(resp_names, function(rn) mv_forms[[rn]]$family$family, character(1)))
  lnks <- unname(vapply(resp_names, function(rn) mv_forms[[rn]]$family$link, character(1)))
  if (any(!(fams %in% c("gaussian", "student"))) || any(lnks != "identity")) {
    stop("brmscuda: mvbind() currently supports gaussian(identity) and student(identity) only; got ",
         paste(sprintf("%s(%s)", fams, lnks), collapse = ", "), call. = FALSE)
  }
  if (has_rescor && length(unique(fams)) != 1L) {
    stop("brmscuda: mvbind() with set_rescor(TRUE) requires all responses to share family",
         call. = FALSE)
  }
  mv_fam <- if (has_rescor) fams[1L] else "gaussian"

  # Parse global Lrescor and (for student + rescor) shared nu priors
  rescor_eta <- 1.0
  if (has_rescor) {
    ps_l <- ps[ps$class == "Lrescor", , drop = FALSE]
    ps <- ps[ps$class != "Lrescor", , drop = FALSE]
    if (nrow(ps_l)) {
      lkp <- .brmscuda_parse_prior_string(ps_l$prior[1L])
      if (!identical(lkp$dist, "lkj_corr_cholesky") || length(lkp$args) != 1L || lkp$args[1L] <= 0) {
        stop("brmscuda: unsupported Lrescor prior '", ps_l$prior[1L], "'", call. = FALSE)
      }
      rescor_eta <- as.numeric(lkp$args[1L])
    }
  }
  nu_prior <- NULL
  if (has_rescor && identical(mv_fam, "student")) {
    ps_nu <- ps[ps$class == "nu" & !nzchar(ps$resp), , drop = FALSE]
    ps <- ps[!(ps$class == "nu" & !nzchar(ps$resp)), , drop = FALSE]
    if (nrow(ps_nu) != 1L) {
      stop("brmscuda: expected single global nu prior for student mvbind()", call. = FALSE)
    }
    res_nu <- .brmscuda_resolve_priors(ps_nu, character(0), global_cls = "nu")
    if (!identical(res_nu$nu$lb, 1) || is.finite(res_nu$nu$ub)) {
      stop("brmscuda: non-default bounds on global nu are not supported", call. = FALSE)
    }
    nu_prior <- .brmscuda_expand_scalar_prior(res_nu$nu, 1, Inf, "nu")
  }

  # Parse each response sub-model & pack Y_<r> and Xc_<r> into obs_d
  obs_d_cols <- list()
  obs_d_off <- 0L
  params <- list()
  off <- 0L
  resps <- vector("list", R)
  constants <- list()

  for (r in seq_len(R)) {
    rn <- resp_names[r]
    fam_r <- fams[r]
    N_r <- as.integer(sd[[paste0("N_", rn)]])
    if (N_r != N_obs) {
      stop("brmscuda: mvbind() requires equal N across responses", call. = FALSE)
    }
    Y_r <- as.numeric(sd[[paste0("Y_", rn)]])
    X_r <- as.matrix(sd[[paste0("X_", rn)]])
    storage.mode(X_r) <- "double"
    K_r <- as.integer(sd[[paste0("K_", rn)]])
    has_int_r <- paste0("Kc_", rn) %in% names(sd)
    Kc_r <- if (has_int_r) as.integer(sd[[paste0("Kc_", rn)]]) else K_r
    cn_r <- if (has_int_r) colnames(X_r)[-1L] else colnames(X_r)
    means_r <- if (has_int_r && Kc_r > 0L) colMeans(X_r[, -1L, drop = FALSE]) else numeric(0)
    Xc_r <- if (has_int_r) {
      if (Kc_r > 0L) X_r[, -1L, drop = FALSE] - matrix(means_r, nrow = N_obs, ncol = Kc_r, byrow = TRUE)
      else matrix(numeric(0), nrow = N_obs, ncol = 0L)
    } else X_r
    storage.mode(Xc_r) <- "double"

    ps_r <- ps[ps$resp == rn, , drop = FALSE]
    ps_r$resp <- ""
    gcls_r <- c("sigma", if (identical(fam_r, "student") && !has_rescor) "nu")
    res_r <- .brmscuda_resolve_priors(ps_r, cn_r, global_cls = gcls_r)
    res_b_r <- res_r[["b"]] %||% list(lb = -Inf, ub = Inf, coefs = list(), base = NULL)
    res_i_r <- res_r[["Intercept"]]
    res_s_r <- res_r[["sigma"]]
    res_n_r <- if (identical(fam_r, "student") && !has_rescor) res_r[["nu"]] else NULL

    b_lb <- res_b_r$lb; b_ub <- res_b_r$ub
    b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
            if (is.finite(b_lb)) 1L else
            if (is.finite(b_ub)) 2L else 0L
    i_lb <- if (is.null(res_i_r)) -Inf else res_i_r$lb
    i_ub <- if (is.null(res_i_r)) Inf else res_i_r$ub
    i_tr <- if (is.finite(i_lb) && is.finite(i_ub)) 3L else
            if (is.finite(i_lb)) 1L else
            if (is.finite(i_ub)) 2L else 0L
    descs_b <- if (Kc_r > 0L) .brmscuda_expand_b_priors(res_b_r, cn_r, par_lb = b_lb, par_ub = b_ub) else list()
    pr_i <- if (has_int_r && !is.null(res_i_r)) .brmscuda_expand_scalar_prior(res_i_r, i_lb, i_ub, paste0("Intercept_", rn)) else NULL
    pr_s <- if (!is.null(res_s_r)) .brmscuda_expand_scalar_prior(res_s_r, 0, Inf, paste0("sigma_", rn)) else NULL
    pr_n <- if (!is.null(res_n_r)) .brmscuda_expand_scalar_prior(res_n_r, 1, Inf, paste0("nu_", rn)) else NULL

    if (Kc_r > 0L) {
      params[[length(params) + 1L]] <- list(
        name = paste0("b_", rn), size = Kc_r, transform = b_tr,
        lb = b_lb, ub = b_ub, q_offset = off, is_vector = TRUE
      )
      off <- off + Kc_r
    }
    if (has_int_r) {
      params[[length(params) + 1L]] <- list(
        name = paste0("Intercept_", rn), size = 1L, transform = i_tr,
        lb = i_lb, ub = i_ub, q_offset = off
      )
      off <- off + 1L
    }
    params[[length(params) + 1L]] <- list(
      name = paste0("sigma_", rn), size = 1L, transform = 1L,
      lb = 0, ub = Inf, q_offset = off
    )
    off <- off + 1L
    if (identical(fam_r, "student") && !has_rescor) {
      params[[length(params) + 1L]] <- list(
        name = paste0("nu_", rn), size = 1L, transform = 1L,
        lb = 1, ub = Inf, q_offset = off
      )
      off <- off + 1L
    }
    if (identical(fam_r, "student") && has_rescor) {
      constants[[paste0("nu_", rn)]] <- 1.0
    }

    y_col <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(Y_r, ncol = 1L)
    obs_d_off <- obs_d_off + 1L
    x_off <- -1L
    if (Kc_r > 0L) {
      x_off <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- Xc_r
      obs_d_off <- obs_d_off + Kc_r
    }

    resps[[r]] <- list(
      name = rn, family = fam_r, K = K_r, Kc = Kc_r,
      has_intercept = has_int_r, coef_names = cn_r,
      means_X = means_r, Xc = Xc_r, Y = Y_r,
      b_lb = b_lb, b_ub = b_ub, b_transform = b_tr,
      i_lb = i_lb, i_ub = i_ub, i_transform = i_tr,
      y_obs_d_col = y_col, x_obs_d_off = x_off,
      priors = list(b = list(descs = descs_b), Intercept = pr_i, sigma = pr_s, nu = pr_n)
    )
  }

  if (has_rescor) {
    nL <- (R * (R - 1L)) %/% 2L
    params[[length(params) + 1L]] <- list(
      name = "Lrescor", size = as.integer(nL), transform = 4L,
      lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE,
      K = R, csv_dim = c(R, R)
    )
    off <- off + as.integer(nL)
    if (identical(mv_fam, "student")) {
      params[[length(params) + 1L]] <- list(
        name = "nu", size = 1L, transform = 1L,
        lb = 1, ub = Inf, q_offset = off
      )
      off <- off + 1L
    }
  }

  obs_d <- do.call(cbind, obs_d_cols)
  storage.mode(obs_d) <- "double"
  constants_ir <- if (length(constants)) constants else NULL

  ir <- list(
    ir_version = .BRMSCUDA_IR_VERSION,
    brms_version = bv,
    supported = TRUE,
    family = list(name = mv_fam, link = "identity",
                  code = unname(.BRMSCUDA_FAMILY_CODES[[mv_fam]])),
    params = params,
    D = off,
    K = 0L,
    Kc = 0L,
    has_intercept = FALSE,
    coef_names = character(0),
    colnames_X = character(0),
    priors = list(b = list(descs = list())),
    likelihood = list(code = unname(.BRMSCUDA_FAMILY_CODES[[mv_fam]]),
                      has_trials = FALSE, has_offsets = FALSE, has_weights = FALSE),
    global = NULL, global2 = NULL, global3 = NULL,
    dpar1 = NULL, dpar2 = NULL, dpar3 = NULL,
    smooth = NULL, gp = NULL, mo = NULL, ordinal = NULL,
    categorical = NULL, rate = NULL, cens_trunc = NULL,
    se = NULL, me = NULL, mi = NULL, shrinkage = NULL,
    mv = list(
      R = R, resp_names = resp_names,
      has_rescor = has_rescor, rescor_eta = rescor_eta,
      family_name = mv_fam, nu_prior = nu_prior,
      resps = resps
    ),
    constants = constants_ir,
    re = NULL,
    data = list(N = N_obs,
                X = matrix(numeric(0), nrow = N_obs, ncol = 0L),
                Y = numeric(N_obs),
                trials = NULL, offsets = NULL, weights = NULL,
                means_X = numeric(0),
                Xc = matrix(numeric(0), nrow = N_obs, ncol = 0L),
                obs_d = obs_d, obs_i = NULL, aux_d = NULL, aux_i = NULL)
  )
  ir$structure_hash <- .brmscuda_hash_string(.brmscuda_structure_string(ir))
  ir
}

# ---- Item 34: Non-linear (nl = TRUE) IR builder ------------------------------
.BRMSCUDA_NL_FAMILIES <- c(
  "gaussian", "student", "skew_normal", "lognormal",
  "gamma", "weibull", "exponential",
  "bernoulli", "binomial", "poisson", "negbinomial", "negbinomial2",
  "geometric", "beta"
)

.brmscuda_ir_nl <- function(formula, data, family = NULL, prior = NULL,
                            skel, bt, bv, ...) {
  fam_name <- skel$family$family
  link_name <- skel$family$link
  if (!(fam_name %in% .BRMSCUDA_NL_FAMILIES)) {
    stop("brmscuda: nl = TRUE does not support family '", fam_name, "'",
         call. = FALSE)
  }
  ok_links <- .BRMSCUDA_FAMILY_LINKS[[fam_name]]
  if (is.null(ok_links) || !(link_name %in% ok_links)) {
    stop("brmscuda: nl = TRUE does not support link '", link_name,
         "' for family '", fam_name, "'", call. = FALSE)
  }
  if (length(setdiff(names(bt$dpars), "mu")) > 0L) {
    stop("brmscuda: nl = TRUE with distributional parameters is not supported yet",
         call. = FALSE)
  }
  if (!is.null(bt$dpars$mu$adforms) && length(bt$dpars$mu$adforms) > 0L) {
    # Check allowed adforms (trials, weights) only
    bad_ad <- setdiff(names(bt$dpars$mu$adforms), c("trials", "weights"))
    if (length(bad_ad)) {
      stop("brmscuda: nl = TRUE does not support addition term(s): ",
           paste(bad_ad, collapse = ", "), call. = FALSE)
    }
  }

  sd <- tryCatch(
    suppressMessages(brms::standata(formula, data = data, family = skel$family,
                                    prior = prior, ...)),
    error = function(e) e
  )
  if (inherits(sd, "error")) {
    stop("brmscuda: standata() failed: ", conditionMessage(sd), call. = FALSE)
  }
  ps <- brms::prior_summary(skel)

  nlpar_names <- names(bt$nlpars)
  P <- length(nlpar_names)
  if (P < 1L || P > 16L) {
    stop("brmscuda: nl = TRUE supports 1..16 nlpars; got ", P, call. = FALSE)
  }
  covar_names <- if (!is.null(bt$dpars$mu$covars)) all.vars(bt$dpars$mu$covars) else character(0)
  n_cov <- length(covar_names)

  # Compile and validate the AST over the restricted op set first
  compiled <- .brmscuda_nl_compile_ast(bt$dpars$mu$formula, nlpar_names, covar_names)

  N_obs <- as.integer(sd$N)
  Y <- as.numeric(sd$Y)
  has_trials <- "trials" %in% names(sd)
  trials <- if (has_trials) as.integer(sd$trials) else NULL
  has_weights <- "weights" %in% names(sd)
  weights <- if (has_weights) as.numeric(sd$weights) else NULL

  # Detect optional RE terms on nlpars
  n_re_terms <- 0L
  for (t_idx in seq_len(8L)) {
    if (sprintf("N_%d", t_idx) %in% names(sd)) n_re_terms <- t_idx else break
  }

  # Build strict standata allowlist
  allowed <- c("N", "Y", "prior_only",
               if (has_trials) "trials",
               if (has_weights) "weights")
  if (n_cov > 0L) allowed <- c(allowed, paste0("C_", seq_len(n_cov)))
  for (pn in nlpar_names) {
    allowed <- c(allowed, paste0("K_", pn), paste0("X_", pn))
  }
  if (n_re_terms > 0L) {
    for (t_idx in seq_len(n_re_terms)) {
      allowed <- c(allowed, sprintf(c("N_%d", "M_%d", "J_%d", "NC_%d"), t_idx))
      M_t <- as.integer(sd[[sprintf("M_%d", t_idx)]])
      for (m in seq_len(M_t)) {
        cand <- grep(sprintf("^Z_%d_[A-Za-z0-9_]+_%d$", t_idx, m), names(sd), value = TRUE)
        if (length(cand) == 1L) allowed <- c(allowed, cand[1L])
      }
    }
  }
  unk <- setdiff(names(sd), allowed)
  if (length(unk)) {
    stop("brmscuda: unsupported feature(s) in nl = TRUE standata: ",
         paste(unk, collapse = ", "), call. = FALSE)
  }

  # Pack covariates and X_<p> into obs_d
  obs_d_cols <- list()
  obs_d_off <- 0L
  cov_obs_d_cols <- integer(n_cov)
  cov_mat <- if (n_cov > 0L) matrix(0.0, nrow = N_obs, ncol = n_cov) else NULL
  for (c_idx in seq_len(n_cov)) {
    ck <- paste0("C_", c_idx)
    cv <- as.numeric(sd[[ck]])
    if (length(cv) != N_obs || anyNA(cv)) {
      stop("brmscuda: nl covariate ", ck, " must be finite numeric length N", call. = FALSE)
    }
    cov_obs_d_cols[c_idx] <- obs_d_off
    cov_mat[, c_idx] <- cv
    obs_d_cols[[length(obs_d_cols) + 1L]] <- matrix(cv, ncol = 1L)
    obs_d_off <- obs_d_off + 1L
  }

  # Parse nlpar designs & priors
  params <- list()
  off <- 0L
  nlpars_ir <- vector("list", P)
  for (p in seq_len(P)) {
    pn <- nlpar_names[p]
    K_p <- as.integer(sd[[paste0("K_", pn)]])
    X_p <- as.matrix(sd[[paste0("X_", pn)]])
    storage.mode(X_p) <- "double"
    if (nrow(X_p) != N_obs || ncol(X_p) != K_p) {
      stop("brmscuda: nl design matrix X_", pn, " dimension mismatch", call. = FALSE)
    }
    cn_p <- colnames(X_p)
    if (is.null(cn_p)) cn_p <- paste0("V", seq_len(K_p))

    ps_p <- ps[ps$nlpar == pn & ps$class == "b", , drop = FALSE]
    ps_p$nlpar <- ""
    res_p <- .brmscuda_resolve_priors(ps_p, cn_p, global_cls = character(0))
    res_b_p <- res_p[["b"]] %||% list(lb = -Inf, ub = Inf, coefs = list(), base = NULL)
    b_lb <- res_b_p$lb; b_ub <- res_b_p$ub
    b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
            if (is.finite(b_lb)) 1L else
            if (is.finite(b_ub)) 2L else 0L
    descs_b <- .brmscuda_expand_b_priors(res_b_p, cn_p, par_lb = b_lb, par_ub = b_ub)

    params[[length(params) + 1L]] <- list(
      name = paste0("b_", pn), size = K_p, transform = b_tr,
      lb = b_lb, ub = b_ub, q_offset = off, is_vector = TRUE
    )
    off <- off + K_p

    x_off <- obs_d_off
    obs_d_cols[[length(obs_d_cols) + 1L]] <- X_p
    obs_d_off <- obs_d_off + K_p

    nlpars_ir[[p]] <- list(
      name = pn, K = K_p, coef_names = cn_p, X = X_p,
      b_lb = b_lb, b_ub = b_ub, b_transform = b_tr,
      x_obs_d_off = x_off,
      priors = list(b = list(descs = descs_b))
    )
  }

  # Global family parameters (global / global2)
  gpar <- .BRMSCUDA_FAMILY_GLOBAL[[fam_name]]
  gpar2 <- .BRMSCUDA_FAMILY_GLOBAL2[[fam_name]]
  gcls <- c(if (!is.null(gpar)) gpar$name, if (!is.null(gpar2)) gpar2$name)
  priors_top <- list(b = list(descs = list()), sd = list())
  if (length(gcls) > 0L) {
    ps_g <- ps[!nzchar(ps$nlpar) & !nzchar(ps$dpar) & ps$class %in% gcls, , drop = FALSE]
    res_g <- .brmscuda_resolve_priors(ps_g, character(0), global_cls = gcls)
    if (!is.null(gpar)) {
      rg1 <- res_g[[gpar$name]]
      g1_lb <- gpar$lb
      g1_ub <- gpar$ub %||% Inf
      g1_tr <- gpar$transform %||% 1L
      if (!identical(rg1$lb, g1_lb) || !identical(rg1$ub, g1_ub)) {
        stop("brmscuda: non-default bounds on ", gpar$name, " not supported in nl", call. = FALSE)
      }
      priors_top[[gpar$name]] <- .brmscuda_expand_scalar_prior(rg1, g1_lb, g1_ub, gpar$name)
      params[[length(params) + 1L]] <- list(
        name = gpar$name, size = 1L, transform = as.integer(g1_tr),
        lb = g1_lb, ub = g1_ub, q_offset = off
      )
      off <- off + 1L
    }
    if (!is.null(gpar2)) {
      rg2 <- res_g[[gpar2$name]]
      g2_lb <- gpar2$lb
      g2_ub <- gpar2$ub %||% Inf
      g2_tr <- gpar2$transform %||% (if (is.finite(g2_lb)) 1L else 0L)
      if (!identical(rg2$lb, g2_lb) || !identical(rg2$ub, g2_ub)) {
        stop("brmscuda: non-default bounds on ", gpar2$name, " not supported in nl", call. = FALSE)
      }
      priors_top[[gpar2$name]] <- .brmscuda_expand_scalar_prior(rg2, g2_lb, g2_ub, gpar2$name)
      params[[length(params) + 1L]] <- list(
        name = gpar2$name, size = 1L, transform = as.integer(g2_tr),
        lb = g2_lb, ub = g2_ub, q_offset = off
      )
      off <- off + 1L
    }
  }

  # Optional RE on nlpars
  re_ir <- NULL
  re_data <- list()
  if (n_re_terms > 0L) {
    ranef_tbl <- skel$ranef
    if (is.null(ranef_tbl) || nrow(ranef_tbl) == 0L) {
      stop("brmscuda: missing skel$ranef for nl RE", call. = FALSE)
    }
    ps_corr <- ps[ps$class == "L", , drop = FALSE]
    corr_eta_global <- 1.0
    if (nrow(ps_corr)) {
      gl <- ps_corr[!nzchar(ps_corr$coef) & !nzchar(ps_corr$group), , drop = FALSE]
      if (nrow(gl) == 1L && nzchar(gl$prior)) {
        lkp <- .brmscuda_parse_prior_string(gl$prior)
        if (!identical(lkp$dist, "lkj_corr_cholesky") || length(lkp$args) != 1L || lkp$args[1L] <= 0) {
          stop("brmscuda: unsupported L prior '", gl$prior, "'", call. = FALSE)
        }
        corr_eta_global <- as.numeric(lkp$args[1L])
      }
    }
    ps_sd_all <- ps[ps$class == "sd", , drop = FALSE]

    re_ir <- list(
      T = n_re_terms,
      group_names = character(n_re_terms),
      corr_t = logical(n_re_terms),
      corr_eta = rep(NA_real_, n_re_terms),
      by_t = rep(FALSE, n_re_terms),
      Nby_t = rep(1L, n_re_terms),
      Jby_t = vector("list", n_re_terms),
      dpar_name_t = vector("list", n_re_terms),
      has_dpar_re = FALSE,
      nlpar_idx_t = vector("list", n_re_terms)
    )
    sd_priors <- vector("list", n_re_terms)

    for (t_idx in seq_len(n_re_terms)) {
      N_t <- as.integer(sd[[sprintf("N_%d", t_idx)]])
      M_t <- as.integer(sd[[sprintf("M_%d", t_idx)]])
      NC_t <- as.integer(sd[[sprintf("NC_%d", t_idx)]])
      J_t <- as.integer(sd[[sprintf("J_%d", t_idx)]])
      is_corr <- NC_t > 0L
      if (M_t > 8L) stop("brmscuda: nl RE supports M_t <= 8", call. = FALSE)
      re_ir[[sprintf("N_%d", t_idx)]] <- N_t
      re_ir[[sprintf("M_%d", t_idx)]] <- M_t
      re_ir$corr_t[t_idx] <- is_corr
      if (is_corr) re_ir$corr_eta[t_idx] <- corr_eta_global

      rf_t <- ranef_tbl[ranef_tbl$id == t_idx, , drop = FALSE]
      rf_t <- rf_t[order(rf_t$cn), , drop = FALSE]
      if (nrow(rf_t) != M_t) {
        stop("brmscuda: ranef row count mismatch for nl RE term ", t_idx, call. = FALSE)
      }
      grp_t <- as.character(rf_t$group[1L])
      re_ir$group_names[t_idx] <- grp_t

      nl_idxs <- integer(M_t)
      dp_nms <- character(M_t)
      Z_t_list <- vector("list", M_t)
      per_m_sd <- vector("list", M_t)

      for (m in seq_len(M_t)) {
        nl_nm <- as.character(rf_t$nlpar[m])
        p_idx <- match(nl_nm, nlpar_names)
        if (is.na(p_idx)) {
          stop("brmscuda: RE term ", t_idx, " slot ", m, " targets unknown nlpar '", nl_nm, "'",
               call. = FALSE)
        }
        nl_idxs[m] <- as.integer(p_idx - 1L)
        dp_nms[m] <- nl_nm
        z_key <- sprintf("Z_%d_%s_%d", t_idx, nl_nm, m)
        if (!(z_key %in% names(sd))) {
          stop("brmscuda: missing standata key ", z_key, call. = FALSE)
        }
        Z_t_list[[m]] <- as.numeric(sd[[z_key]])

        # Resolve sd prior for (nlpar = nl_nm, group = grp_t, coef = rf_t$coef[m])
        cf_m <- as.character(rf_t$coef[m])
        cand_rows <- ps_sd_all[ps_sd_all$nlpar == nl_nm & ps_sd_all$group == grp_t &
                               ps_sd_all$coef == cf_m & nzchar(ps_sd_all$prior), , drop = FALSE]
        if (!nrow(cand_rows)) {
          cand_rows <- ps_sd_all[ps_sd_all$nlpar == nl_nm & ps_sd_all$group == grp_t &
                                 !nzchar(ps_sd_all$coef) & nzchar(ps_sd_all$prior), , drop = FALSE]
        }
        if (!nrow(cand_rows)) {
          cand_rows <- ps_sd_all[ps_sd_all$nlpar == nl_nm & !nzchar(ps_sd_all$group) &
                                 nzchar(ps_sd_all$prior), , drop = FALSE]
        }
        if (!nrow(cand_rows)) {
          cand_rows <- ps_sd_all[!nzchar(ps_sd_all$nlpar) & !nzchar(ps_sd_all$group) &
                                 nzchar(ps_sd_all$prior), , drop = FALSE]
        }
        if (!nrow(cand_rows)) {
          per_m_sd[[m]] <- list(type = 0L, args = c(0, 0, 0, 0), trunc = 0.0)
        } else {
          r1 <- cand_rows[1L, , drop = FALSE]
          r1$class <- "sigma"; r1$group <- ""; r1$nlpar <- ""; r1$coef <- ""; r1$lb <- "0"; r1$ub <- ""
          r_sd <- .brmscuda_resolve_priors(r1, character(0), global_cls = "sigma")
          per_m_sd[[m]] <- .brmscuda_expand_scalar_prior(r_sd$sigma, 0, Inf, sprintf("sd_%d[%d]", t_idx, m))
        }
      }
      re_ir$nlpar_idx_t[[t_idx]] <- nl_idxs
      re_ir$dpar_name_t[[t_idx]] <- dp_nms
      re_ir$Jby_t[[t_idx]] <- rep(1L, N_t)
      re_ir[[sprintf("J_%d", t_idx)]] <- J_t
      re_ir[[sprintf("Z_%d", t_idx)]] <- unlist(Z_t_list, use.names = FALSE)

      sd_priors[[t_idx]] <- list(
        type = per_m_sd[[1L]]$type,
        args = per_m_sd[[1L]]$args,
        trunc = sum(vapply(per_m_sd, function(x) x$trunc, numeric(1))),
        per_m = per_m_sd
      )

      # Stan parameter order: sd_t, z_t, (L_t if correlated)
      params[[length(params) + 1L]] <- list(
        name = sprintf("sd_%d", t_idx), size = M_t, transform = 1L,
        lb = 0, ub = Inf, q_offset = off, is_vector = TRUE
      )
      off <- off + M_t

      if (is_corr) {
        # Matrix z_t[M_t, N_t]: column-major (M_t fastest)
        params[[length(params) + 1L]] <- list(
          name = sprintf("z_%d", t_idx), size = as.integer(M_t * N_t),
          transform = 0L, lb = -Inf, ub = Inf, q_offset = off,
          is_vector = TRUE, csv_dim = c(M_t, N_t)
        )
        off <- off + as.integer(M_t * N_t)
        nL <- (M_t * (M_t - 1L)) %/% 2L
        params[[length(params) + 1L]] <- list(
          name = sprintf("L_%d", t_idx), size = as.integer(nL),
          transform = 4L, lb = -Inf, ub = Inf, q_offset = off,
          is_vector = TRUE, K = M_t, csv_dim = c(M_t, M_t)
        )
        off <- off + as.integer(nL)
      } else {
        # Array[M_t] vector[N_t] z_t: level-fastest within each m
        params[[length(params) + 1L]] <- list(
          name = sprintf("z_%d", t_idx), size = as.integer(M_t * N_t),
          transform = 0L, lb = -Inf, ub = Inf, q_offset = off,
          is_vector = TRUE, csv_dim = c(M_t, N_t), array_of_vec = TRUE
        )
        off <- off + as.integer(M_t * N_t)
      }
    }
    priors_top$sd <- sd_priors
  }

  obs_d <- do.call(cbind, obs_d_cols)
  storage.mode(obs_d) <- "double"

  data_list <- c(
    list(N = N_obs,
         X = matrix(numeric(0), nrow = N_obs, ncol = 0L),
         Y = Y,
         trials = trials, offsets = NULL, weights = weights,
         means_X = numeric(0),
         Xc = matrix(numeric(0), nrow = N_obs, ncol = 0L),
         obs_d = obs_d, obs_i = NULL, aux_d = NULL, aux_i = NULL),
    re_data
  )

  ir <- list(
    ir_version = .BRMSCUDA_IR_VERSION,
    brms_version = bv,
    supported = TRUE,
    family = list(name = fam_name, link = link_name,
                  code = unname(.BRMSCUDA_FAMILY_CODES[[fam_name]])),
    params = params,
    D = off,
    K = 0L,
    Kc = 0L,
    has_intercept = FALSE,
    coef_names = character(0),
    colnames_X = character(0),
    priors = priors_top,
    likelihood = list(code = unname(.BRMSCUDA_FAMILY_CODES[[fam_name]]),
                      has_trials = has_trials, has_offsets = FALSE,
                      has_weights = has_weights),
    global = gpar, global2 = gpar2, global3 = NULL,
    dpar1 = NULL, dpar2 = NULL, dpar3 = NULL,
    smooth = NULL, gp = NULL, mo = NULL, ordinal = NULL,
    categorical = NULL, rate = NULL, cens_trunc = NULL,
    se = NULL, me = NULL, mi = NULL, shrinkage = NULL,
    mv = NULL,
    nl = list(
      P = P,
      nlpar_names = nlpar_names,
      nlpars = nlpars_ir,
      n_cov = n_cov,
      covar_names = covar_names,
      cov_obs_d_cols = cov_obs_d_cols,
      cov_mat = cov_mat,
      compiled = compiled
    ),
    constants = NULL,
    re = re_ir,
    data = data_list
  )
  ir$structure_hash <- .brmscuda_hash_string(.brmscuda_structure_string(ir))
  ir
}

# ---- Item 35: Finite mixture (mixture()) IR builder -------------------------
.brmscuda_ir_mixture <- function(formula, data, family, prior = NULL, bv, ...) {
  skel <- tryCatch(
    .brms_empty(formula, data = data, family = family, prior = prior, ...),
    error = function(e) e
  )
  if (inherits(skel, "error")) {
    stop("brmscuda: brm(empty = TRUE) failed: ", conditionMessage(skel), call. = FALSE)
  }
  if (!inherits(skel$family, "mixfamily") || !identical(skel$family$family, "mixture")) {
    stop("brmscuda: expected mixfamily for mixture()", call. = FALSE)
  }
  sd <- tryCatch(
    suppressMessages(brms::standata(formula, data = data, family = skel$family,
                                    prior = prior, ...)),
    error = function(e) e
  )
  if (inherits(sd, "error")) {
    stop("brmscuda: standata() failed: ", conditionMessage(sd), call. = FALSE)
  }
  ps <- brms::prior_summary(skel)
  mix_fams <- skel$family$mix
  K_mix <- length(mix_fams)
  if (K_mix < 2L || K_mix > 8L) {
    stop("brmscuda: mixture() supports 2..8 components; got ", K_mix, call. = FALSE)
  }
  order_mode <- skel$family$order %||% "none"
  if (!(order_mode %in% c("mu", "none"))) {
    stop("brmscuda: mixture() order = '", order_mode, "' not supported (use 'mu' or 'none')",
         call. = FALSE)
  }
  is_ordered <- identical(order_mode, "mu")

  # Validate component families & links
  comp_fams <- vapply(mix_fams, function(f) f$family, character(1))
  comp_lnks <- vapply(mix_fams, function(f) f$link, character(1))
  for (k in seq_len(K_mix)) {
    if (!(comp_fams[k] %in% .BRMSCUDA_NL_FAMILIES)) {
      stop("brmscuda: mixture() component ", k, " family '", comp_fams[k], "' not supported",
           call. = FALSE)
    }
    ok_l <- .BRMSCUDA_FAMILY_LINKS[[comp_fams[k]]]
    if (is.null(ok_l) || !(comp_lnks[k] %in% ok_l)) {
      stop("brmscuda: mixture() component ", k, " link '", comp_lnks[k],
           "' not supported for ", comp_fams[k], call. = FALSE)
    }
  }

  N_obs <- as.integer(sd$N)
  Y <- as.numeric(sd$Y)
  has_trials <- "trials" %in% names(sd)
  trials <- if (has_trials) as.integer(sd$trials) else NULL
  has_weights <- "weights" %in% names(sd)
  weights <- if (has_weights) as.numeric(sd$weights) else NULL

  # Strict standata allowlist (no RE / dpars on theta / smooths in mixture)
  allowed <- c("N", "Y", "con_theta", "prior_only",
               if (has_trials) "trials",
               if (has_weights) "weights")
  for (k in seq_len(K_mix)) {
    dp <- paste0("mu", k)
    allowed <- c(allowed, paste0("K_", dp), paste0("Kc_", dp), paste0("X_", dp))
  }
  unk <- setdiff(names(sd), allowed)
  if (length(unk)) {
    stop("brmscuda: unsupported feature(s) in mixture() standata: ",
         paste(unk, collapse = ", "), call. = FALSE)
  }
  if (!("con_theta" %in% names(sd))) {
    stop("brmscuda: mixture() with predicted theta is not supported yet", call. = FALSE)
  }
  con_theta <- as.numeric(sd$con_theta)
  if (length(con_theta) != K_mix || any(!is.finite(con_theta)) || any(con_theta <= 0)) {
    stop("brmscuda: invalid con_theta in mixture() standata", call. = FALSE)
  }

  # Remove theta row from ps (handled by con_theta)
  ps_rem <- ps[ps$class != "theta", , drop = FALSE]

  obs_d_cols <- list()
  obs_d_off <- 0L
  params <- list()
  off <- 0L
  comps <- vector("list", K_mix)

  for (k in seq_len(K_mix)) {
    dp <- paste0("mu", k)
    fam_k <- unname(comp_fams[k])
    lnk_k <- unname(comp_lnks[k])
    gpar1 <- .BRMSCUDA_FAMILY_GLOBAL[[fam_k]]
    gpar2 <- .BRMSCUDA_FAMILY_GLOBAL2[[fam_k]]

    has_X_k <- paste0("X_", dp) %in% names(sd)
    if (has_X_k) {
      X_k <- as.matrix(sd[[paste0("X_", dp)]])
      storage.mode(X_k) <- "double"
      K_k <- as.integer(sd[[paste0("K_", dp)]])
      has_int_k <- paste0("Kc_", dp) %in% names(sd)
      Kc_k <- if (has_int_k) as.integer(sd[[paste0("Kc_", dp)]]) else K_k
      cn_k <- if (has_int_k) colnames(X_k)[-1L] else colnames(X_k)
      means_k <- if (has_int_k && Kc_k > 0L) colMeans(X_k[, -1L, drop = FALSE]) else numeric(0)
      Xc_k <- if (has_int_k) {
        if (Kc_k > 0L) X_k[, -1L, drop = FALSE] - matrix(means_k, nrow = N_obs, ncol = Kc_k, byrow = TRUE)
        else matrix(numeric(0), nrow = N_obs, ncol = 0L)
      } else X_k
      storage.mode(Xc_k) <- "double"
    } else {
      # Intercept-only (Kc = 0): brms omits X_mu<k>, K_mu<k>, Kc_mu<k>
      K_k <- 1L; Kc_k <- 0L; has_int_k <- TRUE
      cn_k <- character(0); means_k <- numeric(0)
      Xc_k <- matrix(numeric(0), nrow = N_obs, ncol = 0L)
    }
    if (is_ordered && !has_int_k) {
      stop("brmscuda: mixture() order = 'mu' requires intercept on every component", call. = FALSE)
    }

    # Resolve priors for component k: b/Intercept have dpar == dp, global params have class == <gname><k>
    g1_cls <- if (!is.null(gpar1)) paste0(gpar1$name, k) else NULL
    g2_cls <- if (!is.null(gpar2)) paste0(gpar2$name, k) else NULL
    gcls_k <- c(g1_cls, g2_cls)

    ps_k_mu <- ps_rem[ps_rem$dpar == dp, , drop = FALSE]
    ps_k_mu$dpar <- ""
    ps_k_g <- ps_rem[!nzchar(ps_rem$dpar) & ps_rem$class %in% gcls_k, , drop = FALSE]
    ps_k <- rbind(ps_k_mu, ps_k_g)
    res_k <- .brmscuda_resolve_priors(ps_k, cn_k, global_cls = gcls_k)

    res_b_k <- res_k[["b"]] %||% list(lb = -Inf, ub = Inf, coefs = list(), base = NULL)
    res_i_k <- res_k[["Intercept"]]
    res_g1_k <- if (!is.null(g1_cls)) res_k[[g1_cls]] else NULL
    res_g2_k <- if (!is.null(g2_cls)) res_k[[g2_cls]] else NULL

    b_lb <- res_b_k$lb; b_ub <- res_b_k$ub
    b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else
            if (is.finite(b_lb)) 1L else
            if (is.finite(b_ub)) 2L else 0L
    i_lb <- if (is.null(res_i_k)) -Inf else res_i_k$lb
    i_ub <- if (is.null(res_i_k)) Inf else res_i_k$ub
    if (is_ordered && (is.finite(i_lb) || is.finite(i_ub))) {
      stop("brmscuda: bounds on ordered mixture Intercept not supported", call. = FALSE)
    }
    i_tr <- if (is.finite(i_lb) && is.finite(i_ub)) 3L else
            if (is.finite(i_lb)) 1L else
            if (is.finite(i_ub)) 2L else 0L

    descs_b <- if (Kc_k > 0L) .brmscuda_expand_b_priors(res_b_k, cn_k, par_lb = b_lb, par_ub = b_ub) else list()
    pr_i <- if (has_int_k && !is.null(res_i_k)) .brmscuda_expand_scalar_prior(res_i_k, i_lb, i_ub, paste0("Intercept_", dp)) else NULL
    pr_g1 <- if (!is.null(gpar1)) {
      g1_lb <- gpar1$lb; g1_ub <- gpar1$ub %||% Inf
      .brmscuda_expand_scalar_prior(res_g1_k, g1_lb, g1_ub, g1_cls)
    } else NULL
    pr_g2 <- if (!is.null(gpar2)) {
      g2_lb <- gpar2$lb; g2_ub <- gpar2$ub %||% Inf
      .brmscuda_expand_scalar_prior(res_g2_k, g2_lb, g2_ub, g2_cls)
    } else NULL

    # Stan parameter order per component: b_mu<k>, [Intercept_mu<k> if !ordered], [g1<k>], [g2<k>]
    if (Kc_k > 0L) {
      params[[length(params) + 1L]] <- list(
        name = paste0("b_", dp), size = Kc_k, transform = b_tr,
        lb = b_lb, ub = b_ub, q_offset = off, is_vector = TRUE
      )
      off <- off + Kc_k
    }
    if (has_int_k && !is_ordered) {
      params[[length(params) + 1L]] <- list(
        name = paste0("Intercept_", dp), size = 1L, transform = i_tr,
        lb = i_lb, ub = i_ub, q_offset = off
      )
      off <- off + 1L
    }
    if (!is.null(gpar1)) {
      g1_lb <- gpar1$lb; g1_ub <- gpar1$ub %||% Inf; g1_tr <- gpar1$transform %||% 1L
      params[[length(params) + 1L]] <- list(
        name = g1_cls, size = 1L, transform = as.integer(g1_tr),
        lb = g1_lb, ub = g1_ub, q_offset = off
      )
      off <- off + 1L
    }
    if (!is.null(gpar2)) {
      g2_lb <- gpar2$lb; g2_ub <- gpar2$ub %||% Inf
      g2_tr <- gpar2$transform %||% (if (is.finite(g2_lb)) 1L else 0L)
      params[[length(params) + 1L]] <- list(
        name = g2_cls, size = 1L, transform = as.integer(g2_tr),
        lb = g2_lb, ub = g2_ub, q_offset = off
      )
      off <- off + 1L
    }

    x_off <- -1L
    if (Kc_k > 0L) {
      x_off <- obs_d_off
      obs_d_cols[[length(obs_d_cols) + 1L]] <- Xc_k
      obs_d_off <- obs_d_off + Kc_k
    }

    comps[[k]] <- list(
      k = k, dp_name = dp, family = fam_k, link = lnk_k,
      K = K_k, Kc = Kc_k, has_intercept = has_int_k,
      coef_names = cn_k, means_X = means_k, Xc = Xc_k,
      b_lb = b_lb, b_ub = b_ub, b_transform = b_tr,
      i_lb = i_lb, i_ub = i_ub, i_transform = i_tr,
      g1_name = g1_cls, gpar1 = gpar1,
      g2_name = g2_cls, gpar2 = gpar2,
      x_obs_d_off = x_off,
      priors = list(b = list(descs = descs_b), Intercept = pr_i, g1 = pr_g1, g2 = pr_g2)
    )
  }

  # simplex[K] theta (size K-1 unconstrained, K constrained)
  params[[length(params) + 1L]] <- list(
    name = "theta", size = as.integer(K_mix - 1L),
    constrained_size = as.integer(K_mix), transform = 5L,
    lb = 0, ub = 1, q_offset = off, is_vector = TRUE
  )
  off <- off + as.integer(K_mix - 1L)

  # ordered[K] ordered_Intercept (when order == "mu")
  if (is_ordered) {
    params[[length(params) + 1L]] <- list(
      name = "ordered_Intercept", size = as.integer(K_mix), transform = 6L,
      lb = -Inf, ub = Inf, q_offset = off, is_vector = TRUE
    )
    off <- off + as.integer(K_mix)
  }

  obs_d <- if (length(obs_d_cols)) {
    m <- do.call(cbind, obs_d_cols)
    storage.mode(m) <- "double"
    m
  } else NULL

  max_Kc <- max(vapply(comps, function(cp) cp$Kc, integer(1)))

  ir <- list(
    ir_version = .BRMSCUDA_IR_VERSION,
    brms_version = bv,
    supported = TRUE,
    family = list(name = "mixture", link = "identity", code = 0L),
    params = params,
    D = off,
    K = 0L,
    Kc = 0L,
    has_intercept = FALSE,
    coef_names = character(0),
    colnames_X = character(0),
    priors = list(b = list(descs = list())),
    likelihood = list(code = 0L, has_trials = has_trials,
                      has_offsets = FALSE, has_weights = has_weights),
    global = NULL, global2 = NULL, global3 = NULL,
    dpar1 = NULL, dpar2 = NULL, dpar3 = NULL,
    smooth = NULL, gp = NULL, mo = NULL, ordinal = NULL,
    categorical = NULL, rate = NULL, cens_trunc = NULL,
    se = NULL, me = NULL, mi = NULL, shrinkage = NULL,
    mv = NULL, nl = NULL,
    mixture = list(
      K = K_mix,
      ordered = is_ordered,
      con_theta = con_theta,
      comps = comps
    ),
    constants = NULL,
    re = NULL,
    data = list(N = N_obs,
                X = matrix(numeric(0), nrow = N_obs, ncol = 0L),
                Y = Y,
                trials = trials, offsets = NULL, weights = weights,
                means_X = numeric(0),
                Xc = matrix(numeric(0), nrow = N_obs, ncol = 0L),
                obs_d = obs_d, obs_i = NULL, aux_d = NULL, aux_i = NULL)
  )
  ir$structure_hash <- .brmscuda_hash_string(.brmscuda_structure_string(ir))
  ir
}

# ---- Item 36: AR / MA / ARMA residual autocorrelation IR builder -------------
.brmscuda_ir_arma <- function(formula, data, family = NULL, prior = NULL,
                              skel, sd, bv, ...) {
  fam_name <- skel$family$family
  link_name <- skel$family$link
  if (!(fam_name %in% c("gaussian", "student", "skew_normal")) || link_name != "identity") {
    stop("brmscuda: ar()/ma()/arma() supports gaussian/student/skew_normal (identity) only; got ",
         fam_name, "(", link_name, ")", call. = FALSE)
  }
  allowed <- c("N", "Y", "K", "X", "Kc", "Kar", "Kma", "J_lag", "prior_only",
               "offsets", "weights")
  unk <- setdiff(names(sd), allowed)
  if (length(unk)) {
    stop("brmscuda: unsupported feature(s) combined with ar()/ma()/arma(): ",
         paste(unk, collapse = ", "), call. = FALSE)
  }
  Kar <- as.integer(sd$Kar %||% 0L)
  Kma <- as.integer(sd$Kma %||% 0L)
  if ((Kar + Kma) < 1L || Kar > 4L || Kma > 4L) {
    stop("brmscuda: ar()/ma()/arma() supports Kar, Kma in 0..4 with Kar + Kma >= 1",
         call. = FALSE)
  }
  N_obs <- as.integer(sd$N)
  Y <- as.numeric(sd$Y)
  J_lag <- as.integer(sd$J_lag)
  if (length(J_lag) != N_obs || anyNA(J_lag)) {
    stop("brmscuda: invalid J_lag in standata", call. = FALSE)
  }
  has_off <- "offsets" %in% names(sd)
  offsets <- if (has_off) as.numeric(sd$offsets) else NULL
  has_wt <- "weights" %in% names(sd)
  weights <- if (has_wt) as.numeric(sd$weights) else NULL

  if ("X" %in% names(sd)) {
    X <- as.matrix(sd$X); storage.mode(X) <- "double"
    K_x <- as.integer(sd$K)
    has_int <- "Kc" %in% names(sd)
    Kc_x <- if (has_int) as.integer(sd$Kc) else K_x
    cn <- if (has_int) colnames(X)[-1L] else colnames(X)
    means_X <- if (has_int && Kc_x > 0L) colMeans(X[, -1L, drop = FALSE]) else numeric(0)
    Xc <- if (has_int) {
      if (Kc_x > 0L) X[, -1L, drop = FALSE] - matrix(means_X, nrow = N_obs, ncol = Kc_x, byrow = TRUE)
      else matrix(numeric(0), nrow = N_obs, ncol = 0L)
    } else X
    storage.mode(Xc) <- "double"
  } else {
    X <- matrix(numeric(0), nrow = N_obs, ncol = 0L)
    K_x <- 1L; Kc_x <- 0L; has_int <- TRUE; cn <- character(0); means_X <- numeric(0)
    Xc <- matrix(numeric(0), nrow = N_obs, ncol = 0L)
  }

  ps <- brms::prior_summary(skel)
  gpar <- .BRMSCUDA_FAMILY_GLOBAL[[fam_name]]
  gpar2 <- .BRMSCUDA_FAMILY_GLOBAL2[[fam_name]]
  gcls <- c(if (!is.null(gpar)) gpar$name, if (!is.null(gpar2)) gpar2$name,
            if (Kar > 0L) "ar", if (Kma > 0L) "ma")
  res <- .brmscuda_resolve_priors(ps, cn, global_cls = gcls)

  res_b <- res[["b"]] %||% list(lb = -Inf, ub = Inf, coefs = list(), base = NULL)
  res_i <- res[["Intercept"]]
  b_lb <- res_b$lb; b_ub <- res_b$ub
  b_tr <- if (is.finite(b_lb) && is.finite(b_ub)) 3L else if (is.finite(b_lb)) 1L else if (is.finite(b_ub)) 2L else 0L
  i_lb <- if (is.null(res_i)) -Inf else res_i$lb
  i_ub <- if (is.null(res_i)) Inf else res_i$ub
  i_tr <- if (is.finite(i_lb) && is.finite(i_ub)) 3L else if (is.finite(i_lb)) 1L else if (is.finite(i_ub)) 2L else 0L

  descs_b <- if (Kc_x > 0L) .brmscuda_expand_b_priors(res_b, cn, par_lb = b_lb, par_ub = b_ub) else list()
  pr_i <- if (has_int && !is.null(res_i)) .brmscuda_expand_scalar_prior(res_i, i_lb, i_ub, "Intercept") else NULL

  ar_lb <- -Inf; ar_ub <- Inf; ar_tr <- 0L; pr_ar <- NULL
  if (Kar > 0L) {
    ra <- res[["ar"]]
    ar_lb <- ra$lb; ar_ub <- ra$ub
    ar_tr <- if (is.finite(ar_lb) && is.finite(ar_ub)) 3L else if (is.finite(ar_lb)) 1L else if (is.finite(ar_ub)) 2L else 0L
    pr_ar <- .brmscuda_expand_scalar_prior(ra, ar_lb, ar_ub, "ar")
  }
  ma_lb <- -Inf; ma_ub <- Inf; ma_tr <- 0L; pr_ma <- NULL
  if (Kma > 0L) {
    rm <- res[["ma"]]
    ma_lb <- rm$lb; ma_ub <- rm$ub
    ma_tr <- if (is.finite(ma_lb) && is.finite(ma_ub)) 3L else if (is.finite(ma_lb)) 1L else if (is.finite(ma_ub)) 2L else 0L
    pr_ma <- .brmscuda_expand_scalar_prior(rm, ma_lb, ma_ub, "ma")
  }

  priors_top <- list(b = list(descs = descs_b), Intercept = pr_i)
  params <- list()
  off <- 0L
  if (Kc_x > 0L) {
    params[[length(params) + 1L]] <- list(
      name = "b", size = Kc_x, transform = b_tr, lb = b_lb, ub = b_ub,
      q_offset = off, is_vector = TRUE
    )
    off <- off + Kc_x
  }
  if (has_int) {
    params[[length(params) + 1L]] <- list(
      name = "Intercept", size = 1L, transform = i_tr, lb = i_lb, ub = i_ub,
      q_offset = off
    )
    off <- off + 1L
  }
  if (Kar > 0L) {
    params[[length(params) + 1L]] <- list(
      name = "ar", size = Kar, transform = ar_tr, lb = ar_lb, ub = ar_ub,
      q_offset = off, is_vector = TRUE
    )
    off <- off + Kar
  }
  if (Kma > 0L) {
    params[[length(params) + 1L]] <- list(
      name = "ma", size = Kma, transform = ma_tr, lb = ma_lb, ub = ma_ub,
      q_offset = off, is_vector = TRUE
    )
    off <- off + Kma
  }
  if (!is.null(gpar)) {
    rg1 <- res[[gpar$name]]
    g1_lb <- gpar$lb; g1_ub <- gpar$ub %||% Inf; g1_tr <- gpar$transform %||% 1L
    priors_top[[gpar$name]] <- .brmscuda_expand_scalar_prior(rg1, g1_lb, g1_ub, gpar$name)
    params[[length(params) + 1L]] <- list(
      name = gpar$name, size = 1L, transform = as.integer(g1_tr),
      lb = g1_lb, ub = g1_ub, q_offset = off
    )
    off <- off + 1L
  }
  if (!is.null(gpar2)) {
    rg2 <- res[[gpar2$name]]
    g2_lb <- gpar2$lb; g2_ub <- gpar2$ub %||% Inf
    g2_tr <- gpar2$transform %||% (if (is.finite(g2_lb)) 1L else 0L)
    priors_top[[gpar2$name]] <- .brmscuda_expand_scalar_prior(rg2, g2_lb, g2_ub, gpar2$name)
    params[[length(params) + 1L]] <- list(
      name = gpar2$name, size = 1L, transform = as.integer(g2_tr),
      lb = g2_lb, ub = g2_ub, q_offset = off
    )
    off <- off + 1L
  }

  obs_i <- matrix(J_lag, nrow = N_obs, ncol = 1L)
  storage.mode(obs_i) <- "integer"

  ir <- list(
    ir_version = .BRMSCUDA_IR_VERSION,
    brms_version = bv,
    supported = TRUE,
    family = list(name = fam_name, link = link_name,
                  code = unname(.BRMSCUDA_FAMILY_CODES[[fam_name]])),
    params = params,
    D = off,
    K = K_x,
    Kc = Kc_x,
    has_intercept = has_int,
    coef_names = cn,
    colnames_X = if (ncol(X) > 0L) colnames(X) else character(0),
    priors = priors_top,
    likelihood = list(code = unname(.BRMSCUDA_FAMILY_CODES[[fam_name]]),
                      has_trials = FALSE, has_offsets = has_off,
                      has_weights = has_wt),
    global = gpar, global2 = gpar2, global3 = NULL,
    dpar1 = NULL, dpar2 = NULL, dpar3 = NULL,
    smooth = NULL, gp = NULL, mo = NULL, ordinal = NULL,
    categorical = NULL, rate = NULL, cens_trunc = NULL,
    se = NULL, me = NULL, mi = NULL, shrinkage = NULL,
    mv = NULL, nl = NULL, mixture = NULL,
    arma = list(
      Kar = Kar, Kma = Kma, max_lag = max(Kar, Kma),
      jlag_obs_i_col = 0L, J_lag = J_lag,
      ar_lb = ar_lb, ar_ub = ar_ub, ar_transform = ar_tr, ar_prior = pr_ar,
      ma_lb = ma_lb, ma_ub = ma_ub, ma_transform = ma_tr, ma_prior = pr_ma
    ),
    constants = NULL,
    re = NULL,
    data = list(N = N_obs, X = X, Y = Y,
                trials = NULL, offsets = offsets, weights = weights,
                means_X = means_X, Xc = Xc,
                obs_d = NULL, obs_i = obs_i, aux_d = NULL, aux_i = NULL)
  )
  ir$structure_hash <- .brmscuda_hash_string(.brmscuda_structure_string(ir))
  ir
}
