# Log density, parameter names and the comparison with Stan ----------------------

# Names of the elements of the unconstrained vector, in the order of the engine
# (which is Stan's), and the order in which brmscuda_param_names() lists them.
.q_names <- function(ir) {
  coefs <- function(p) {
    if (p$name == "b" && length(ir$coef_names) == p$size) return(paste0("b_", ir$coef_names))
    paste0(p$name, "_", seq_len(p$size))
  }
  one <- function(p) {
    if (p$size == 0L) return(character(0))
    n <- p$name
    if (n %in% c("b", "bs") && p$transform == 0L) return(coefs(p))
    if (p$transform == 1L && p$lb == 0) {
      single_gp <- grepl("^(sdgp|lscale)_1$", n) && p$size == 1L && length(ir$gp$terms) == 1L
      if (single_gp) return(paste0("log_", sub("_1$", "", n)))
      return(paste0("log_", n, if (.brmscuda_param_is_vector(p)) paste0("_", seq_len(p$size))))
    }
    if (p$transform != 0L) {
      return(paste0("free_", n, if (.brmscuda_param_is_vector(p)) paste0("[", seq_len(p$size), "]")))
    }
    if (!.brmscuda_param_is_vector(p)) return(n)
    if (n == "zgp_1" && length(ir$gp$terms) == 1L) return(paste0("zgp[", seq_len(p$size), "]"))
    if (grepl("^z_[0-9]+$", n)) {                       # group-level effects, one block per coefficient
      m <- (p$dim %||% p$csv_dim)[1L]
      l <- p$size %/% m
      at <- if (is.null(p$dim)) list(rep(seq_len(m), l), rep(seq_len(l), each = m)) else
        list(rep(seq_len(m), each = l), rep(seq_len(l), m))
      return(sprintf("r_%s_%d[%d]", sub("^z_", "", n), at[[1L]], at[[2L]]))
    }
    paste0(n, "[", seq_len(p$size), "]")
  }
  nm <- unlist(lapply(ir$params, one))
  owner <- rep(vapply(ir$params, `[[`, "", "name"), vapply(ir$params, function(p) as.integer(p$size), 1L))
  scale <- grepl("^log_", nm)
  # Intercept, scales (smooths, groups, GP, family), then coefficients in design order
  rank <- ifelse(nm == "Intercept", 0, ifelse(scale,
    1 + (match(sub("_.*", "", owner), c("sds", "sd", "sdgp", "lscale"), nomatch = 5L)) / 10,
    2 + (match(sub("_.*", "", owner), c("b", "bs", "zs", "z", "zgp"), nomatch = 6L)) / 10))
  list(names = nm, order = order(rank, seq_along(nm)))
}

.density_ir <- function(formula, data, family, prior, fp32 = FALSE) {
  data <- .plain_data(data)
  chk <- brmscuda_check(formula, data, .model_family(formula, data, family, "brmscuda"), prior,
                        fp32_gemv = fp32)
  if (!isTRUE(chk$supported)) .stop_unsupported(.fallback_reasons(chk$reasons))
  chk$ir
}

#' Log density and gradient of a brmscuda model at given parameter values
#'
#' Evaluates the log posterior density that the GPU samples, and its gradient, at one
#' or more points on the unconstrained scale. Use it to check brmscuda against Stan: at
#' the same parameter values, `lp` differs from Stan's `log_prob(jacobian = TRUE)` only
#' by a constant, and `grad` is the same. Works for every model that [brm_cuda()] fits
#' on the GPU.
#'
#' The columns of `q` follow [brmscuda_param_names()]: the centred `Intercept`, then the
#' logarithm of each scale (SDs, `sdgp`, `lscale`, `sigma`, ...), then the coefficients:
#' fixed effects `b_*` on their own scale; smooth, group-level and GP coefficients as
#' standard-normal `z`, as in brms. Other bounded parameters are listed as `free_*`, on
#' Stan's unconstrained scale.
#'
#' @param formula,data,prior As in [brm_cuda()].
#' @param family Model family. `NULL` (default) uses the family in a `brms::bf()`
#'   formula, else `bernoulli()` for a binary response and `gaussian()` for others.
#' @param q Numeric matrix with one row per point and one column per parameter (a
#'   vector is one point).
#' @param fp32 Precision of the matrix-vector products: `FALSE` or `"fp64"` (default),
#'   `TRUE` or `"fp32"`, or `"mixed"` (density in double, gradient in single precision).
#' @param device Integer 0-based GPU index, see [cuda_devices()].
#' @return A list with `lp` (one value per row of `q`) and `grad` (a matrix like `q`).
#' @examples
#' \dontrun{
#' d <- data.frame(x = rnorm(50)); d$y <- rbinom(50, 1, plogis(d$x))
#' brmscuda_param_names(y ~ x, d)
#' brmscuda_log_prob(y ~ x, d, q = c(0, 0.5))
#' }
#' @export
brmscuda_log_prob <- function(formula, data, family = NULL, prior = NULL, q, fp32 = FALSE, device = 0L) {
  mode <- .precision_code(fp32)
  device <- .validate_devices(device, single = TRUE)
  if (is.null(device)) stop("`device` must be one 0-based GPU id.", call. = FALSE)
  q <- if (is.null(dim(q))) matrix(q, nrow = 1L) else as.matrix(q)
  if (!is.numeric(q) || !nrow(q) || any(!is.finite(q))) stop("`q` must contain finite numeric points.", call. = FALSE)
  ir <- .density_ir(formula, data, family, prior, fp32 = mode == 1L)
  .log_prob_ir(ir, q, device, if (mode == 2L) .density_ir(formula, data, family, prior, fp32 = TRUE))
}

# `ir_grad`: take the gradient from this model instead.
.log_prob_ir <- function(ir, q, device = 0L, ir_grad = NULL) {
  qn <- .q_names(ir)
  D <- length(qn$names)
  if (ncol(q) != D) {
    stop(sprintf("`q` must have %d columns (see brmscuda_param_names()); it has %d.", D, ncol(q)), call. = FALSE)
  }
  u <- q
  u[, qn$order] <- q
  dimnames(u) <- NULL
  r <- brmscuda_eval_logp_grad(ir, u, device = device, quiet = TRUE)
  g <- if (is.null(ir_grad)) r$grad else brmscuda_eval_logp_grad(ir_grad, u, device = device, quiet = TRUE)$grad
  g <- matrix(g, nrow(q), D)[, qn$order, drop = FALSE]
  dimnames(g) <- list(NULL, qn$names[qn$order])
  list(lp = as.numeric(r$lp), grad = g)
}

#' Names of the unconstrained parameters brmscuda samples
#'
#' @inheritParams brmscuda_log_prob
#' @return Character vector, in the order used by [brmscuda_log_prob()].
#' @export
brmscuda_param_names <- function(formula, data, family = NULL, prior = NULL) {
  qn <- .q_names(.density_ir(formula, data, family, prior))
  qn$names[qn$order]
}

#' Compare brmscuda and Stan at the same parameter values
#'
#' Compiles the Stan code that brms generates for the model, and compares its log
#' density and gradient with those of the GPU at the same unconstrained points. Nothing
#' is sampled. Needs cmdstanr and CmdStan; the first call for a model takes a minute or
#' two to compile.
#'
#' @inheritParams brmscuda_log_prob
#' @param q Numeric matrix with at least two distinct rows, in the order of
#'   [brmscuda_param_names()]. Defaults to 25 reproducible random points.
#' @param include_fp32 Also report the errors of single precision.
#' @return A data frame with one row: `params`, the number of parameters; `lp_offset`
#'   and `lp_offset_sd`, the mean and SD of Stan's minus brmscuda's log density;
#'   `grad_max_abs_diff` and `grad_max_rel_diff`, the largest absolute and scaled
#'   gradient errors (scaled by the larger of 1 and Stan's gradient); and `pass`, `TRUE`
#'   if the gradients, and the log densities up to the constant, agree to a relative error of 1e-8.
#' @examples
#' \dontrun{
#' d <- data.frame(x = rnorm(50)); d$y <- rbinom(50, 1, plogis(d$x))
#' brmscuda_check_density(y ~ x, d, prior = brms::prior(normal(0, 2), class = b))
#' }
#' @export
brmscuda_check_density <- function(formula, data, family = NULL, prior = NULL, q = NULL, include_fp32 = FALSE) {
  if (!requireNamespace("cmdstanr", quietly = TRUE)) {
    stop("Install cmdstanr and CmdStan to check densities.", call. = FALSE)
  }
  include_fp32 <- .validate_flag(include_fp32, "include_fp32")
  data <- .plain_data(data)
  family <- .model_family(formula, data, family, "brmscuda")
  ir <- .density_ir(formula, data, family, prior)
  qn <- .q_names(ir)
  pn <- qn$names[qn$order]
  D <- length(pn)
  if (is.null(q)) {
    q <- withr::with_seed(424242L, matrix(stats::rnorm(25L * D, sd = 0.7), 25L, D))
  }
  if (!is.matrix(q) || !is.numeric(q) || ncol(q) != D || any(!is.finite(q)) || nrow(unique(q)) < 2L) {
    stop("Provide at least two distinct finite rows with ", D, " columns.", call. = FALSE)
  }
  if (!is.null(colnames(q)) && !identical(colnames(q), pn)) {
    stop("Column names must follow brmscuda_param_names().", call. = FALSE)
  }
  gpu <- .log_prob_ir(ir, q)

  skel <- suppressWarnings(.brms_empty(formula, data = data, family = family, prior = prior))
  # Built apart from other models and without the flags of the user's make/local, which
  # can break the model methods on Windows.
  build_dir <- tempfile("brmscuda_density_")
  dir.create(build_dir)
  on.exit(unlink(build_dir, recursive = TRUE), add = TRUE)
  mod <- cmdstanr::cmdstan_model(
    cmdstanr::write_stan_file(brms::stancode(skel), dir = build_dir),
    compile_model_methods = TRUE, force_recompile = TRUE, quiet = TRUE,
    cpp_options = list(CXXFLAGS_OPTIM = "-O2", STAN_CPP_OPTIMS = "false"))
  fit <- mod$sample(data = unclass(brms::standata(skel)), chains = 1, iter_sampling = 1, fixed_param = TRUE,
                    refresh = 0, show_messages = FALSE, init = 0, seed = 123L, output_dir = build_dir)
  if (any(fit$return_codes() != 0)) stop("Stan could not initialise the model.", call. = FALSE)
  fit$init_model_methods()

  lp <- numeric(nrow(q))
  g <- matrix(0, nrow(q), D)
  for (i in seq_len(nrow(q))) {
    u <- numeric(D)
    u[qn$order] <- q[i, ]
    lp[i] <- fit$log_prob(u, jacobian = TRUE)
    g[i, ] <- as.numeric(fit$grad_log_prob(u, jacobian = TRUE))[qn$order]
  }
  scaled <- function(x) max(abs(g - x) / pmax(1, abs(g)))
  out <- data.frame(params = D, lp_offset = mean(lp - gpu$lp), lp_offset_sd = stats::sd(lp - gpu$lp),
                    grad_max_abs_diff = max(abs(g - gpu$grad)), grad_max_rel_diff = scaled(gpu$grad))
  if (include_fp32) {
    s <- .log_prob_ir(.density_ir(formula, data, family, prior, fp32 = TRUE), q)
    out$fp32_lp_sd <- stats::sd(lp - s$lp)
    out$fp32_grad_max_rel <- scaled(s$grad)
  }
  off <- lp - gpu$lp
  off <- max(abs(off - stats::median(off)) / pmax(1, abs(lp)))
  out$pass <- isTRUE(off < 1e-8 && out$grad_max_rel_diff < 1e-8)
  out
}
