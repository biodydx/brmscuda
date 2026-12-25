# Prior parsing for the brmscuda general GPU backend (plan section 3.2).
#
# Source of truth: the RESOLVED prior table from `prior_summary(brm(empty = TRUE))`.
# That is the only table containing user overrides AND data-dependent defaults
# (e.g. the Intercept prior student_t(3, round(median(link(Y)), 1), ...) for
# continuous families). `brms::get_prior()` returns DEFAULTS ONLY and ignores
# the user's `prior` argument (verified 2026-12-10
# probe_prior_summary.out) — never use it here.
#
# Semantics mirrored from brms 2.23.0 source:
#
# - Base prior of a class (stan_base_prior, R/stan-prior.R): the class-level
#   row (coef == "") with a non-empty prior string.
# - Per-coefficient resolution (stan-prior.R, coef loop): an explicit
#   non-empty coef row wins; otherwise the base prior; empty base = flat
#   (no lprior term). An explicit empty coef row ALSO falls back to the base
#   (brms: `if (!nzchar(coef_prior)) coef_prior <- base_prior`).
# - Bounds are class-level only: brms errors with "Prior argument 'coef' may
#   not be specified when using boundaries" (probe_ir_semantics2.out
#   case 12). The lb/ub columns of class-level rows carry them; sigma rows
#   additionally carry the natural bound lb = 0.
# - Parameter declaration bounds: brms turns class-level prior bounds into
#   Stan parameter bounds (`vector<lower=0>[Kc] b` etc.), verified by probes.
# - Truncation constants (stan_target_prior, R/stan-prior.R): emitted when
#   the parameter's Stan-declared bound is STRICTLY inside the prior
#   distribution's natural support (prior_bounds, R/priors.R:1629):
#     lb only: -ncoef * lccdf(lb | args)
#     ub only: -ncoef * lcdf(ub | args)
#     both:    -ncoef * log_diff_exp(lcdf(ub), lcdf(lb))
#   with ncoef = max(1, number of coefficients in the parameter).
#   Constants are computed HERE with R's p*() functions (agreement with Stan's
#   C++ lcdf/lccdf ~1e-15, far inside the G2 1e-8 gate); codegen bakes them
#   into the generated .cu as literals. This mirrors the engine-header design
#   decision (inst/cuda/engine/brmscuda_engine.cuh).
#
# Bug classes fixed relative to the legacy parser (plan section 2.1):
# - B1: every supported distribution is applied exactly (no Normal-only path).
# - B2: flat is flat (empty prior string contributes 0; no Normal(0, 5)).
# - B6: unparseable / unsupported priors are ERRORS here; brmscuda_check()
#   converts them into a Stan fallback instead of a silent substitution.
# - B8: prior lb/ub bounds are honoured (parameter transform + constants).

# Engine prior type codes — must match inst/cuda/engine/brmscuda_engine.cuh
.BRMSCUDA_PRIOR_TYPE_CODES <- c(
  normal = 1L,
  student_t = 2L,
  cauchy = 3L,
  double_exponential = 4L,
  exponential = 5L,
  gamma = 6L,
  uniform = 7L,
  inv_gamma = 8L,
  lognormal = 9L,
  beta = 10L,
  logistic = 11L
)
.BRMSCUDA_PRIOR_FLAT_CODE <- 0L

# Natural support of each prior distribution, from brms:::prior_bounds()
# (R/priors.R:1629). NOTE: brms keys this on the distribution NAME only, so
# `uniform` falls through to the default (-Inf, Inf); the uniform density's
# own support then does the work (verified: stancode emits plain
# `uniform_lpdf(b | 0, 1)` with no truncation constant).
.BRMSCUDA_PRIOR_SUPPORT <- list(
  normal = c(-Inf, Inf),
  student_t = c(-Inf, Inf),
  cauchy = c(-Inf, Inf),
  double_exponential = c(-Inf, Inf),
  exponential = c(0, Inf),
  gamma = c(0, Inf),
  uniform = c(-Inf, Inf),
  inv_gamma = c(0, Inf),
  lognormal = c(0, Inf),
  beta = c(0, 1),
  logistic = c(-Inf, Inf)
)

# Distributions whose brms name differs from the engine name
.BRMSCUDA_PRIOR_ALIASES <- c(
  gaussian = "normal",
  laplace = "double_exponential",
  students_t = "student_t"
)

.log_half <- log(0.5)

# ---- prior string parsing ---------------------------------------------------

# Parse one brms prior string, e.g. "normal(0, 2)", "student_t(3, 0.4, 2.5)".
# Returns list(dist = <canonical name>, args = <numeric vector>).
# Empty string and "(flat)" (print form) parse to dist = "flat".
.brmscuda_parse_prior_string <- function(s) {
  s <- trimws(as.character(s))
  if (!nzchar(s) || identical(s, "(flat)")) {
    return(list(dist = "flat", args = numeric(0)))
  }
  m <- regexec("^([A-Za-z_][A-Za-z0-9_.]*)\\s*\\((.*)\\)$", s, perl = TRUE)
  reg <- regmatches(s, m)[[1]]
  if (length(reg) < 3L) {
    stop("brmscuda: cannot parse prior string '", s, "'", call. = FALSE)
  }
  alias <- unname(.BRMSCUDA_PRIOR_ALIASES[reg[[2]]])
  dist <- if (length(alias) && !is.na(alias)) alias else reg[[2]]
  args <- .brmscuda_eval_prior_args(reg[[3]], s)
  list(dist = dist, args = args)
}

# Evaluate the argument list of a prior string as R expressions.
# Uses list() so nested parentheses/commas are handled by R's parser.
.brmscuda_eval_prior_args <- function(arg_str, orig) {
  arg_str <- trimws(arg_str)
  if (!nzchar(arg_str)) return(numeric(0))
  expr <- tryCatch(
    eval(parse(text = paste0("list(", arg_str, ")"), n = -1L),
         envir = new.env(parent = baseenv())),
    error = function(e) e
  )
  if (inherits(expr, "error")) {
    stop("brmscuda: cannot evaluate arguments of prior '", orig, "': ",
         conditionMessage(expr), call. = FALSE)
  }
  vals <- vapply(expr, function(x) {
    if (!is.numeric(x) || length(x) != 1L || is.na(x)) {
      stop("brmscuda: prior argument of '", orig,
           "' must be finite scalars", call. = FALSE)
    }
    as.double(x)
  }, numeric(1))
  if (any(!is.finite(vals))) {
    stop("brmscuda: non-finite prior argument in '", orig, "'", call. = FALSE)
  }
  vals
}

# ---- distribution cdf / ccdf (exact ports of Stan Math prim/prob) -----------

# log CDF. x, args interpreted per distribution. Mirrors Stan's branches
# (read from CmdStan 2.38 Stan Math: double_exponential_lcdf.hpp,
# exponential_lcdf.hpp; the rest are the standard closed forms).
.brmscuda_dist_lcdf <- function(dist, args, x) {
  switch(dist,
    normal = stats::pnorm(x, mean = args[1], sd = args[2], log.p = TRUE),
    student_t = {
      stats::pt((x - args[2]) / args[3], df = args[1], log.p = TRUE)
    },
    cauchy = stats::pcauchy(x, location = args[1], scale = args[2], log.p = TRUE),
    double_exponential = {
      sd <- (x - args[1]) / args[2]
      if (x < args[1]) .log_half + sd else log1p(-0.5 * exp(-sd))
    },
    exponential = log1p(-exp(-args[1] * x)),
    gamma = stats::pgamma(x, shape = args[1], rate = args[2], log.p = TRUE),
    inv_gamma = stats::pgamma(1 / x, shape = args[1], rate = args[2],
                              lower.tail = FALSE, log.p = TRUE),
    lognormal = stats::plnorm(x, meanlog = args[1], sdlog = args[2], log.p = TRUE),
    beta = stats::pbeta(x, shape1 = args[1], shape2 = args[2], log.p = TRUE),
    logistic = stats::plogis(x, location = args[1], scale = args[2], log.p = TRUE),
    uniform = stats::punif(x, min = args[1], max = args[2], log.p = TRUE),
    stop("brmscuda: no lcdf for distribution '", dist, "'", call. = FALSE)
  )
}

# log complementary CDF (Stan: prim/prob/*_lccdf.hpp).
.brmscuda_dist_lccdf <- function(dist, args, x) {
  switch(dist,
    normal = stats::pnorm(x, mean = args[1], sd = args[2],
                          lower.tail = FALSE, log.p = TRUE),
    student_t = {
      stats::pt((x - args[2]) / args[3], df = args[1],
                lower.tail = FALSE, log.p = TRUE)
    },
    cauchy = stats::pcauchy(x, location = args[1], scale = args[2],
                            lower.tail = FALSE, log.p = TRUE),
    double_exponential = {
      sd <- (x - args[1]) / args[2]
      if (x < args[1]) log1p(-0.5 * exp(sd)) else .log_half - sd
    },
    exponential = -args[1] * x,
    gamma = stats::pgamma(x, shape = args[1], rate = args[2],
                          lower.tail = FALSE, log.p = TRUE),
    inv_gamma = stats::pgamma(1 / x, shape = args[1], rate = args[2],
                              lower.tail = TRUE, log.p = TRUE),
    lognormal = stats::plnorm(x, meanlog = args[1], sdlog = args[2],
                              lower.tail = FALSE, log.p = TRUE),
    beta = stats::pbeta(x, shape1 = args[1], shape2 = args[2],
                        lower.tail = FALSE, log.p = TRUE),
    logistic = stats::plogis(x, location = args[1], scale = args[2],
                             lower.tail = FALSE, log.p = TRUE),
    uniform = stats::punif(x, min = args[1], max = args[2],
                           lower.tail = FALSE, log.p = TRUE),
    stop("brmscuda: no lccdf for distribution '", dist, "'", call. = FALSE)
  )
}

# Stan's log_diff_exp (prim/fun/log_diff_exp.hpp), exact branches.
.log_diff_exp <- function(a, b) {
  if (a < b) {
    diff <- b - a
    return(b + log1p(-exp(-diff)))
  }
  diff <- a - b
  a + log1p(-exp(-diff))
}

# ---- truncation normalising constants (brms stan_target_prior rule) ---------

# Per-coefficient truncation constant for one prior term.
# par_lb / par_ub: the parameter's Stan-DECLARED bounds (natural + class-level
# prior bounds merged). ncoef: 1 per emitted term (the vectorised `- ncoef *`
# factor of brms is distributed over per-element constants; the sum is the
# same). Returns the constant to ADD to the prior log-density (0 if none).
.brmscuda_trunc_const <- function(dist, args, par_lb, par_ub, ncoef = 1,
                                  what = "prior") {
  if (identical(dist, "flat")) return(0)
  supp <- .BRMSCUDA_PRIOR_SUPPORT[[dist]]
  if (is.null(supp)) {
    stop("brmscuda: no natural support known for distribution '", dist, "' (",
         what, ")", call. = FALSE)
  }
  trunc_lb <- par_lb > supp[1]
  trunc_ub <- par_ub < supp[2]
  if (!trunc_lb && !trunc_ub) return(0)
  out <- if (trunc_lb && !trunc_ub) {
    -ncoef * .brmscuda_dist_lccdf(dist, args, par_lb)
  } else if (!trunc_lb && trunc_ub) {
    -ncoef * .brmscuda_dist_lcdf(dist, args, par_ub)
  } else {
    -ncoef * .log_diff_exp(.brmscuda_dist_lcdf(dist, args, par_ub),
                           .brmscuda_dist_lcdf(dist, args, par_lb))
  }
  if (!is.finite(out)) {
    stop("brmscuda: degenerate truncation constant for ", what, " (", dist,
         ") at bounds [", par_lb, ", ", par_ub, "]", call. = FALSE)
  }
  out
}

# ---- prior table resolution --------------------------------------------------

# Resolve the raw prior_summary() table into per-parameter prior descriptors.
#
# ps          data.frame from prior_summary(brm(empty = TRUE)) with columns
#             prior, class, coef, group, resp, dpar, nlpar, lb, ub, tag, source
# coef_names  character vector of fixed-effect coefficient names (for class b)
# global_cls  the family's global dispersion/shape prior class (item 8:
#             "sigma" for gaussian, "shape" for gamma, ...); NULL when the
#             family has no global parameter
#
# Returns list per class ("b", "Intercept", global_cls, and — P3.7 — "sd"):
#   list(base       = descriptor | NULL,     # class-level prior
#        coefs      = list(<coef> = descriptor, ...),  # per-coef overrides
#        lb, ub     = class-level bounds (numeric, +/-Inf),
#        ncoef      = number of coefficients the class prior broadcasts over)
# For class "sd" (group-level sds) the shape differs (global/group/per-coef
# row structure): list(base, lb, ub, groups = list(<group> = list(base, coefs))).
#
# A descriptor is list(dist, args, type, support). Errors (never silent
# fallbacks — plan B6) on: unsupported distributions, non-empty tag/nlpar/
# resp/dpar columns (group is allowed for class "sd" only), coef-specific
# bounds, unparsable strings.
.brmscuda_resolve_priors <- function(ps, coef_names, global_cls = NULL,
                                     sds_coef_names = NULL,
                                     gp_sdgp_coefs = NULL,
                                     gp_lscale_coefs = NULL,
                                     sp_coef_names = NULL,
                                     allow_simo = FALSE,
                                     int_coef_names = NULL,
                                     cs_coef_names = NULL,
                                     me_coef_names = NULL) {
  stopifnot(all(c("prior", "class", "coef", "lb", "ub", "tag") %in% names(ps)))
  # class "sd" rows legitimately carry the grouping-factor name in the group
  # column (P3.7 RE: brms prior_re() emits them); every other class must keep
  # it empty.
  for (col in c("group", "resp", "dpar", "nlpar")) {
    if (col %in% names(ps) && any(nzchar(ps[[col]]))) {
      bad_col <- nzchar(ps[[col]]) & ps$class != "sd"
      if (any(bad_col)) {
        stop("brmscuda: prior table has non-empty '", col,
             "' column (unsupported feature)", call. = FALSE)
      }
    }
  }
  if (any(nzchar(ps$tag))) {
    stop("brmscuda: tagged priors (", paste(unique(ps$tag[nzchar(ps$tag)]),
         collapse = ", "), ") are not supported yet", call. = FALSE)
  }
  if (any(!nzchar(ps$coef) & !nzchar(ps$class))) {
    stop("brmscuda: prior rows without class are not supported", call. = FALSE)
  }

  parse_row <- function(i) {
    p <- .brmscuda_parse_prior_string(ps$prior[i])
    if (identical(p$dist, "constant")) {
      if (length(p$args) != 1L || !is.finite(p$args[1])) {
        stop("brmscuda: constant() prior requires a single finite scalar",
             call. = FALSE)
      }
      return(list(dist = "constant", args = p$args,
                  type = -1L, support = c(-Inf, Inf)))
    }
    if (!identical(p$dist, "flat") &&
        !(p$dist %in% names(.BRMSCUDA_PRIOR_TYPE_CODES))) {
      stop("brmscuda: prior distribution '", p$dist, "' (from '", ps$prior[i],
           "') is not supported yet", call. = FALSE)
    }
    if (identical(p$dist, "flat")) {
      list(dist = "flat", args = numeric(0),
           type = .BRMSCUDA_PRIOR_FLAT_CODE, support = c(-Inf, Inf))
    } else {
      list(dist = p$dist, args = p$args,
           type = unname(.BRMSCUDA_PRIOR_TYPE_CODES[[p$dist]]),
           support = .BRMSCUDA_PRIOR_SUPPORT[[p$dist]])
    }
  }

  # Item 8: the family's global dispersion/shape class (gaussian "sigma",
  # gamma "shape", ...) replaces the hardcoded "sigma"; NULL when the family
  # has no global parameter.
  known_classes <- c("b", "Intercept", global_cls,
                     if (!is.null(sds_coef_names)) "sds",
                     if (!is.null(gp_sdgp_coefs)) "sdgp",
                     if (!is.null(gp_lscale_coefs)) "lscale",
                     if (!is.null(me_coef_names)) c("meanme", "sdme"))
  # "sd" (group-level standard deviations, P3.7) is resolved by the dedicated
  # block below — it has global/group/per-coef row structure, unlike the
  # flat per-class layout of b/Intercept/sigma.
  bad <- setdiff(unique(ps$class), c(known_classes, "sd", if (allow_simo) "simo"))
  if (length(bad)) {
    stop("brmscuda: priors on class(es) ", paste(bad, collapse = ", "),
         " are not supported yet", call. = FALSE)
  }
  if (isTRUE(allow_simo) && "simo" %in% ps$class) {
    srows <- which(ps$class == "simo")
    if (any(nzchar(ps$lb[srows]) | nzchar(ps$ub[srows]))) {
      stop("brmscuda: bounds on class 'simo' are not supported", call. = FALSE)
    }
  }

  out <- list()
  for (cls in known_classes) {
    rows <- which(ps$class == cls)
    if (!length(rows)) next
    base_rows <- rows[!nzchar(ps$coef[rows])]
    coef_rows <- rows[nzchar(ps$coef[rows])]
    if (length(base_rows) > 1L) {
      stop("brmscuda: multiple class-level prior rows for '", cls, "'", call. = FALSE)
    }
    # class-level bounds (brms: bounds live on class-level rows only)
    lb <- -Inf
    ub <- Inf
    if (length(base_rows)) {
      r <- base_rows
      if (nzchar(ps$lb[r])) lb <- as.numeric(ps$lb[r])
      if (nzchar(ps$ub[r])) ub <- as.numeric(ps$ub[r])
      if (is.na(lb) || is.na(ub) || lb >= ub) {
        stop("brmscuda: invalid bounds [", lb, ", ", ub, "] for class '",
             cls, "'", call. = FALSE)
      }
    }
    if (!identical(cls, "sdme") &&
        any(nzchar(ps$lb[coef_rows]) | nzchar(ps$ub[coef_rows]))) {
      stop("brmscuda: coef-specific bounds for class '", cls,
           "' reached the IR; brms should have rejected them", call. = FALSE)
    }
    # base prior: class-level row with non-empty prior string
    base <- NULL
    if (length(base_rows)) {
      cand <- parse_row(base_rows)
      if (identical(cand$dist, "constant") && identical(cls, "b")) {
        stop("brmscuda: constant() prior on class 'b' is not supported yet",
             call. = FALSE)
      }
      if (!identical(cand$dist, "flat")) base <- cand
    }
    # per-coef overrides: explicit non-empty coef rows win over base
    coefs <- list()
    for (r in coef_rows) {
      cand <- parse_row(r)
      if (identical(cand$dist, "constant")) {
        stop("brmscuda: coef-specific constant() prior is not supported yet",
             call. = FALSE)
      }
      if (!identical(cand$dist, "flat")) {
        cn <- ps$coef[r]
        if (!is.null(coefs[[cn]])) {
          stop("brmscuda: duplicate coef-specific prior for '", cn, "'", call. = FALSE)
        }
        coefs[[cn]] <- cand
      }
    }
    valid_cn <- if (cls == "sds") sds_coef_names else
                if (cls == "sdgp") gp_sdgp_coefs else
                if (cls == "lscale") gp_lscale_coefs else
                if (cls == "Intercept") int_coef_names else
                if (cls %in% c("meanme", "sdme")) me_coef_names else
                if (cls == "b") c(coef_names, sp_coef_names, cs_coef_names) else coef_names
    unknown_coefs <- setdiff(names(coefs), valid_cn)
    if (length(unknown_coefs)) {
      stop("brmscuda: coef-specific prior(s) for unknown coefficient(s): ",
           paste(unknown_coefs, collapse = ", "), call. = FALSE)
    }
    out[[cls]] <- list(base = base, coefs = coefs, lb = lb, ub = ub,
                       ncoef = if (cls == "b") length(coef_names) else 1L)
  }

  # ---- class "sd" (P3.7 group-level standard deviations) -------------------
  # Table structure pinned by probe_sd_prior.R + development notes, item
  # (A): a GLOBAL row (coef == "", group == "") carries the default prior and
  # the class bound (lb = 0 for sd); one row per grouping factor (coef == "",
  # group = g) vectorizes it (empty prior string = inherits the global base);
  # optional per-coefficient rows (coef = c, group = g) override individual
  # group-level coefficients. Resolved shape:
  #   list(base = global descriptor | NULL, lb, ub,
  #        groups = list(<group> = list(base = effective descriptor | NULL,
  #                                     coefs = list(<coef> = descriptor))))
  if ("sd" %in% unique(ps$class)) {
    rows <- which(ps$class == "sd")
    is_coef <- nzchar(ps$coef[rows])
    is_group <- !is_coef & nzchar(ps$group[rows])
    is_global <- !is_coef & !is_group
    global_rows <- rows[is_global]
    group_rows <- rows[is_group]
    coef_rows <- rows[is_coef]
    if (length(global_rows) > 1L) {
      stop("brmscuda: multiple global sd prior rows", call. = FALSE)
    }
    if (!length(group_rows)) {
      stop("brmscuda: sd prior rows carry no group column", call. = FALSE)
    }
    # bounds: class-level only, on the global row (brms: lb = "0" for sd)
    lb <- -Inf
    ub <- Inf
    if (length(global_rows)) {
      r <- global_rows
      if (nzchar(ps$lb[r])) lb <- as.numeric(ps$lb[r])
      if (nzchar(ps$ub[r])) ub <- as.numeric(ps$ub[r])
      if (is.na(lb) || is.na(ub) || lb >= ub) {
        stop("brmscuda: invalid bounds [", lb, ", ", ub, "] for class 'sd'",
             call. = FALSE)
      }
    }
    if (any(nzchar(ps$lb[rows[!is_global]]) |
            nzchar(ps$ub[rows[!is_global]]))) {
      stop("brmscuda: non-global bounds for class 'sd' reached the IR; ",
           "brms should have rejected them", call. = FALSE)
    }
    # global base prior
    base <- NULL
    if (length(global_rows)) {
      cand <- parse_row(global_rows)
      if (identical(cand$dist, "constant")) {
        stop("brmscuda: constant() prior on class 'sd' is not supported yet",
             call. = FALSE)
      }
      if (!identical(cand$dist, "flat")) base <- cand
    }
    # per-group effective base: the group row's own prior string wins over the
    # global base (empty string = vectorized inheritance)
    groups <- list()
    for (r in group_rows) {
      g <- ps$group[r]
      if (g %in% names(groups)) {
        stop("brmscuda: multiple sd prior rows for group '", g, "'",
             call. = FALSE)
      }
      cand <- parse_row(r)
      if (identical(cand$dist, "constant")) {
        stop("brmscuda: constant() prior on class 'sd' is not supported yet",
             call. = FALSE)
      }
      groups[[g]] <- list(
        base = if (!identical(cand$dist, "flat")) cand else base,
        coefs = list()
      )
    }
    # per-coef overrides within groups
    for (r in coef_rows) {
      cand <- parse_row(r)
      if (!identical(cand$dist, "flat")) {
        g <- ps$group[r]
        cn <- ps$coef[r]
        if (!(g %in% names(groups))) {
          stop("brmscuda: coef-specific sd prior for unknown group '", g, "'",
               call. = FALSE)
        }
        if (!is.null(groups[[g]]$coefs[[cn]])) {
          stop("brmscuda: duplicate coef-specific sd prior for '", cn,
               "' (group '", g, "')", call. = FALSE)
        }
        groups[[g]]$coefs[[cn]] <- cand
      }
    }
    out[["sd"]] <- list(base = base, groups = groups, lb = lb, ub = ub)
  }
  out
}

# Expand the resolved priors of class "b" into per-element descriptors
# (base prior broadcast, per-coef overrides applied), each with its own
# truncation constant given the parameter bounds.
.brmscuda_expand_b_priors <- function(res_b, coef_names, par_lb, par_ub) {
  descs <- vector("list", length(coef_names))
  for (j in seq_along(coef_names)) {
    cn <- coef_names[j]
    d <- if (!is.null(res_b$coefs[[cn]])) res_b$coefs[[cn]] else res_b$base
    if (is.null(d) || identical(d$dist, "flat")) {
      descs[[j]] <- list(type = .BRMSCUDA_PRIOR_FLAT_CODE, args = numeric(0),
                         trunc = 0)
    } else {
      descs[[j]] <- list(
        type = d$type,
        args = d$args,
        trunc = .brmscuda_trunc_const(d$dist, d$args, par_lb, par_ub,
                                      ncoef = 1, what = paste0("b[", cn, "]"))
      )
    }
  }
  names(descs) <- coef_names
  descs
}

# Scalar prior descriptor for Intercept / sigma (or NULL when flat), with the
# truncation constant baked in.
.brmscuda_expand_scalar_prior <- function(res, par_lb, par_ub, what) {
  d <- res$base
  if (is.null(d) || identical(d$dist, "flat")) return(NULL)
  list(
    type = d$type,
    args = d$args,
    trunc = .brmscuda_trunc_const(d$dist, d$args, par_lb, par_ub,
                                  ncoef = 1, what = what)
  )
}