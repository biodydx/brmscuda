# What the package fits on the GPU -----------------------------------------------

#' What brmscuda supports
#'
#' Models outside this list are fitted with Stan by [brm_cuda()] (or rejected, with
#' `fallback = "error"`). Use [brmscuda_check_model()] to test a model before fitting.
#'
#' @return A tibble with one row per component: `area`, `supported`, and `notes`.
#' @seealso [brmscuda_check()], which also returns the parsed model.
#' @export
#' @examples
#' brmscuda_supported()
brmscuda_supported <- function() {
  tibble::tribble(
    ~area, ~supported, ~notes,
    "GPU", "NVIDIA (CUDA), AMD (ROCm on Linux)", "See cuda_devices().",
    "family: continuous", "gaussian, student, skew_normal, lognormal, shifted_lognormal, Gamma, exponential, weibull, frechet, inverse.gaussian, Beta, exgaussian, asym_laplace, von_mises",
      "With the links that brms offers.",
    "family: discrete", "bernoulli, binomial, beta_binomial, poisson, geometric, negbinomial, negbinomial2, discrete_weibull", "",
    "family: ordinal and categorical", "cumulative, sratio, cratio, acat, categorical", "categorical: logit link.",
    "family: hurdle and zero-inflated", "hurdle_poisson, hurdle_negbinomial, hurdle_gamma, hurdle_lognormal, zero_inflated_poisson, zero_inflated_negbinomial, zero_inflated_binomial, zero_inflated_beta_binomial, zero_inflated_beta, zero_inflated_asym_laplace, zero_one_inflated_beta", "",
    "population-level terms", "any formula, with or without intercept, offset(), mo(), cs(), me(), mi()", "",
    "smooths", "s(), t2()", "All mgcv bases.",
    "group-level terms", "(1 | g), (1 + x || g), (1 + x | g), (1 | a/b), (1 | ID | g), gr(by = ), mm()", "Correlated blocks of up to 8 coefficients.",
    "Gaussian processes", "gp() exact and approximate (k = , c = ), by =, iso = FALSE; exp_quad, matern32, matern52, exponential", "Exact GPs for small data only.",
    "distributional parameters", "sigma ~, phi ~, shape ~, nu ~, hu ~, zi ~, ...", "",
    "response terms", "weights(), trials(), rate(), subset(), cens(), trunc(), se()", "",
    "model structures", "multivariate, non-linear (nl = TRUE), mixture(), ar(), ma(), arma()", "",
    "priors", "normal, student_t, cauchy, double_exponential, exponential, gamma, uniform, inv_gamma, lognormal, beta, logistic, lkj, dirichlet, horseshoe(), R2D2(), constant(), flat; bounds lb and ub",
      "Flat priors stay flat, as in brms.",
    "fitted with Stan", "stanvars, custom families, car(), sar(), cosy(), fcor(), lasso(), known group covariances",
      "brmscuda_check_model() gives the reason for any model."
  )
}

#' Check whether a model can run on the GPU
#'
#' Builds the model with brms, without compiling anything, and lists what the GPU
#' engines do not support.
#'
#' @inheritParams brmscuda_log_prob
#' @param error If `TRUE` (default), stop if there are problems; if `FALSE`, return them.
#' @return Invisibly, a character vector of problems (empty if the model is supported).
#' @seealso [brmscuda_supported()], [brmscuda_check()]
#' @export
#' @examples
#' d <- data.frame(x = rnorm(20), y = rbinom(20, 1, 0.5))
#' brmscuda_check_model(y ~ x, d)
brmscuda_check_model <- function(formula, data, family = NULL, prior = NULL, error = TRUE) {
  error <- .validate_flag(error, "error")
  data <- .plain_data(data)
  chk <- brmscuda_check(formula, data, .model_family(formula, data, family, "brmscuda_check_model"), prior)
  probs <- if (isTRUE(chk$supported)) character(0) else
    vapply(chk$reasons, .fallback_reasons, "", USE.NAMES = FALSE)
  if (length(probs) && error) .stop_unsupported(probs)
  invisible(probs)
}

.stop_unsupported <- function(probs) {
  stop("This model is not supported by brmscuda:\n",
       paste0("  - ", unique(probs), collapse = "\n"),
       "\nSee brmscuda_supported() for what is supported; brm_cuda() fits it with Stan instead.",
       call. = FALSE)
}

# Prior and formula checks of the 0.1 kernel (engine = "legacy") -------------------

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
