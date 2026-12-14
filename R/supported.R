# What brmscuda supports, and loud rejection of everything else ---------------

#' What brmscuda supports
#'
#' brmscuda runs one generic CUDA kernel that understands a fixed menu of
#' model components. Anything outside this menu is rejected with an error
#' (never silently changed). Use [brmscuda_check_model()] to test a model
#' before fitting.
#'
#' @return A tibble with one row per component: `area`, `supported`, and
#'   `notes`.
#' @export
#' @examples
#' brmscuda_supported()
brmscuda_supported <- function() {
  tibble::tribble(
    ~area,            ~supported,                                                     ~notes,
    "family",         "bernoulli(logit), binomial(logit) with y | trials(n), gaussian(identity), poisson(log)",
                      "Other families and links are rejected.",
    "fixed effects",  "y ~ 1 + x1 + x2 + I(x1^2) + x1:x2 + factor(...)",
                      "Columns are centred as in brms; b_Intercept is recovered after sampling. An intercept is required: 0 + ..., - 1 and 0 + Intercept are rejected.",
    "smooths",        "s(x, bs = 'tp' | 'cr' | 'ps' ...), s(x1, x2), t2(x1, x2, ...)",
                      "Exact brms/mgcv basis; up to 6 smoothing/group SDs in total.",
    "group-level",    "(1 | g), (1 + x || g)",
                      "Correlated effects (1 + x | g) are rejected.",
    "Gaussian process", "one gp(x1, ..., k = <int>, c = <num>), cov = exp_quad | matern32 | matern52 | exponential",
                      "Approximate (HSGP) only; exact GP, iso = FALSE, by =, and several gp() terms are rejected.",
    "prior: b",       "normal(mu, sigma), student_t(nu, mu, sigma)",
                      "brms's default flat prior on b is replaced by normal(0, 5); the message names the coefficients. options(brmscuda.flat_b = 'error') makes this an error instead. Other distributions and bounds are rejected.",
    "prior: Intercept", "normal(mu, sigma), student_t(nu, mu, sigma)",
                      "Applies to the centred intercept, as in brms.",
    "prior: sd, sds, sdgp, sigma, lscale", "normal(0, s) and student_t(nu, 0, s) (half), exponential(rate), lognormal(mu, s), inv_gamma(a, b)",
                      "One prior per class: term- or group-specific SD priors that differ are rejected.",
    "limits",         "N <= 1024 rows and M <= 700 coefficient columns per dataset",
                      "Shared-memory limits of the one-block-per-chain kernel.",
    "data",           "complete data (brm_cuda_batch); brm_cuda() drops incomplete rows as brms does",
                      "brm_cuda_batch() stops on missing values and on datasets whose design differs from dataset 1.",
    "not supported",  "distributional/non-linear/multivariate formulas, me(), mo(), mi(), cs(), autocorrelation, offsets, weights, censoring, truncation, se(), horseshoe(), R2D2(), lasso(), constant()",
                      "Rejected with an explanatory error."
  )
}

.POS_CLASSES <- c("sd", "sds", "sdgp", "sigma", "lscale")
.OK_CLASSES  <- c("b", "Intercept", .POS_CLASSES)
.KNOWN_DISTS <- c("normal", "student_t", "exponential", "lognormal", "inv_gamma")

.prior_fun <- function(p_str) {
  cl <- tryCatch(str2lang(p_str), error = function(e) NULL)
  if (is.call(cl) && is.symbol(cl[[1L]])) as.character(cl[[1L]]) else NA_character_
}

.prior_args <- function(p_str) {
  cl <- tryCatch(str2lang(p_str), error = function(e) NULL)
  if (!is.call(cl) || !is.null(names(cl))) return(NULL)
  # Accept numeric constants and arithmetic only. Do not evaluate arbitrary
  # R expressions from a prior or silently reorder named arguments.
  ops <- list("+" = `+`, "-" = `-`, "*" = `*`, "/" = `/`, "^" = `^`, "(" = identity,
              qlogis = stats::qlogis, plogis = stats::plogis, log = log, exp = exp, sqrt = sqrt)
  number <- function(x) {
    if (is.numeric(x) && length(x) == 1L) return(as.numeric(x))
    if (identical(x, quote(pi))) return(pi)
    if (!is.call(x) || !is.symbol(x[[1L]]) || !is.null(names(x))) stop("expected a numeric expression")
    op <- as.character(x[[1L]])
    n <- length(x) - 1L
    if (!op %in% names(ops) || !(if (op %in% c("+", "-")) n %in% 1:2 else
        if (op %in% c("*", "/", "^")) n == 2L else n == 1L)) stop("unsupported prior expression")
    do.call(ops[[op]], lapply(as.list(x)[-1L], number))
  }
  tryCatch(unname(vapply(as.list(cl)[-1L], number, numeric(1))), error = function(e) NULL)
}

# Returns a character vector of problems (empty when the prior table is fine).
.check_priors <- function(psum) {
  probs <- character(0)
  ps <- as.data.frame(psum)
  for (col in c("coef", "group", "resp", "dpar", "nlpar", "lb", "ub", "source")) {
    if (is.null(ps[[col]])) ps[[col]] <- ""
    ps[[col]][is.na(ps[[col]])] <- ""
  }
  set <- ps[nzchar(ps$prior) & ps$prior != "(flat)", , drop = FALSE]

  # L / cor belong to correlated group-level effects, which .check_formula() rejects
  bad_cls <- setdiff(unique(set$class), c(.OK_CLASSES, "L", "cor"))
  if (length(bad_cls)) {
    probs <- c(probs, sprintf("prior class '%s' is not supported (supported classes: %s)",
                              bad_cls, paste(.OK_CLASSES, collapse = ", ")))
  }
  for (i in seq_len(nrow(set))) {
    r <- set[i, ]
    if (!r$class %in% .OK_CLASSES) next
    where <- paste0("class = ", r$class, if (nzchar(r$coef)) paste0(", coef = ", r$coef),
                    if (nzchar(r$group)) paste0(", group = ", r$group))
    fn <- .prior_fun(r$prior)
    args <- .prior_args(r$prior)
    if (is.na(fn) || !fn %in% .KNOWN_DISTS || is.null(args) || !all(is.finite(args))) {
      allowed <- if (r$class %in% c("b", "Intercept")) "normal(), student_t()" else
        "normal(0, s), student_t(nu, 0, s), exponential(), lognormal(), inv_gamma()"
      probs <- c(probs, sprintf("prior '%s' (%s) is not supported; use %s with numeric arguments",
                                r$prior, where, allowed))
      next
    }
    nargs <- c(normal = 2L, student_t = 3L, exponential = 1L, lognormal = 2L, inv_gamma = 2L)[[fn]]
    if (length(args) != nargs) {
      probs <- c(probs, sprintf("prior '%s' (%s) needs %d arguments", r$prior, where, nargs))
      next
    }
    dom <- .prior_domain_problem(fn, args)
    if (!is.null(dom)) {
      probs <- c(probs, sprintf("prior '%s' (%s): %s", r$prior, where, dom))
      next
    }
    if (r$class == "b" && !fn %in% c("normal", "student_t")) {
      probs <- c(probs, sprintf("prior '%s' on b (%s): only normal() or student_t() priors are supported for b", r$prior, where))
    }
    if (r$class == "Intercept" && !fn %in% c("normal", "student_t")) {
      probs <- c(probs, sprintf("prior '%s' on Intercept: only normal() or student_t() are supported", r$prior))
    }
    if (r$class %in% .POS_CLASSES) {
      if (fn == "normal" && args[1L] != 0) {
        probs <- c(probs, sprintf("prior '%s' (%s): half-normal priors must have mean 0", r$prior, where))
      }
      if (fn == "student_t" && args[2L] != 0) {
        probs <- c(probs, sprintf("prior '%s' (%s): half-student_t priors must have location 0", r$prior, where))
      }
    }
    lb_ok <- !nzchar(r$lb) || (r$class %in% .POS_CLASSES && r$lb %in% c("0", "0.0"))
    if (!lb_ok || nzchar(r$ub)) {
      probs <- c(probs, sprintf("bounds on prior (%s, lb = '%s', ub = '%s') are not supported", where, r$lb, r$ub))
    }
  }
  # one prior per SD class: term/group-specific SD priors must all agree
  for (cls in c("sds", "sd")) {
    u <- unique(set$prior[set$class == cls])
    if (length(u) > 1L) {
      probs <- c(probs, sprintf("different priors within class '%s' (%s): brmscuda uses one prior per class",
                                cls, paste(u, collapse = " vs ")))
    }
  }
  # coef-specific b priors are supported; group-specific/dpar-specific are not
  dp <- set[nzchar(set$dpar) | nzchar(set$nlpar) | nzchar(set$resp), , drop = FALSE]
  if (nrow(dp)) probs <- c(probs, "priors on distributional, non-linear or multivariate parameters are not supported")
  unique(probs)
}

.check_formula <- function(skel, sdata) {
  probs <- character(0)
  f <- skel$formula
  if (inherits(f, "mvbrmsformula")) return("multivariate models are not supported")
  if (isTRUE(attr(f$formula, "nl"))) probs <- c(probs, "non-linear formulas (nl = TRUE) are not supported")
  extra_dpars <- setdiff(names(f$pforms), character(0))
  if (length(extra_dpars)) {
    probs <- c(probs, sprintf("predictors on distributional parameters (%s) are not supported",
                              paste(extra_dpars, collapse = ", ")))
  }
  # The kernel samples a centred intercept; every column of sdata[["X"]] after the first is
  # a coefficient. Without brms's centred intercept (0 + ..., - 1, 0 + Intercept,
  # center = FALSE) the first column would be a predictor and be dropped.
  x_nms <- colnames(sdata[["X"]])
  if (is.null(sdata[["Kc"]]) || !length(x_nms) || x_nms[1L] != "Intercept") {
    probs <- c(probs, paste0("models without brms's centred intercept (y ~ 0 + ..., y ~ ... - 1, ",
                             "0 + Intercept or center = FALSE) are not supported; keep the intercept"))
  }
  nms <- names(sdata)
  pat <- c(
    "^weights$" = "weights (y | weights())",
    "^cens$" = "censoring (y | cens())",
    "^lb$|^ub$" = "truncation (y | trunc())",
    "^se$" = "known standard errors (y | se())",
    "^offsets?$" = "offset()",
    "^Ksp$|^Xmo_|^Xme_|^Jme_|^Imo$" = "special terms me(), mo() or mi()",
    "^Kcs$|^Xcs$" = "category-specific effects cs()",
    "^Kar$|^Kma$|^Mlags$|^Kcosy$|^Nloclev$|^Kfcor$" = "autocorrelation terms (ar(), arma(), car(), cosy(), sar(), fcor())",
    "^Lcov_" = "group-level effects with a known covariance matrix (gr(..., cov = ))",
    "^Igp_|^Cgp_" = "gp(..., by = ) terms"
  )
  for (p in names(pat)) if (any(grepl(p, nms))) probs <- c(probs, paste(pat[[p]], "is not supported"))
  if (any(grepl("^NBgp_2$|^Dgp_2$", nms))) probs <- c(probs, "more than one gp() term is not supported")
  if (!is.null(sdata[["Dgp_1"]]) && is.null(sdata[["NBgp_1"]])) {
    probs <- c(probs, "exact gp() (without k = ) is not supported; use gp(..., k = <int>, c = <num>)")
  }
  # Correlated group-level blocks, counted on brms's resolved coefficients (a single
  # term such as (0 + factor(a) | g) can give several correlated coefficients).
  probs <- c(probs, .correlated_re(skel))
  probs
}

#' Check whether a model can run on brmscuda
#'
#' Builds the model skeleton with brms (no Stan compilation) and runs the same
#' validation as [brmscuda_parse_model()] (family, formula terms, priors and
#' their parameter domains, GP settings, size limits, finite design matrices),
#' so a model reported as supported is one the parser builds. Problems found
#' are reported together; a problem that prevents further checks (such as an
#' unsupported family) ends the check.
#'
#' @inheritParams brmscuda_parse_model
#' @param error If `TRUE` (default), stop with all problems listed; if
#'   `FALSE`, return them.
#' @return Invisibly, a character vector of problems (empty if supported).
#' @export
brmscuda_check_model <- function(formula, data, family = NULL, prior = NULL,
                                 error = TRUE) {
  probs <- .build_plan(formula, data, family = family, prior = prior, collect = TRUE)$problems
  if (length(probs) && isTRUE(error)) .stop_unsupported(probs)
  invisible(probs)
}

.stop_unsupported <- function(probs) {
  stop("This model is not supported by brmscuda:\n",
       paste0("  - ", unique(probs), collapse = "\n"),
       "\nSee brmscuda_supported() for what is supported; fit it with brms::brm() instead.",
       call. = FALSE)
}
