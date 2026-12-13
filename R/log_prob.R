#' Log density and gradient of a brmscuda model at given parameter values
#'
#' Evaluates the exact log posterior density (up to an additive constant) and
#' its gradient that the CUDA sampler uses, at one or more points on the
#' unconstrained scale. Use it to check brmscuda against Stan: at the same
#' parameter values, `lp` differs from Stan's `log_prob(jacobian = TRUE)` only
#' by a constant (dropped normalising constants), and `grad` is identical.
#'
#' Coordinates (columns of `q`) follow [brmscuda_param_names()]: the centred
#' `Intercept`, then `log()` of each SD / `sdgp` / `lscale` / `sigma`, then one
#' coefficient per design column (fixed effects `b_*` on their own scale;
#' smooth, group-level and GP columns as standard-normal `z`, non-centred as
#' in brms).
#'
#' @inheritParams brmscuda_parse_model
#' @param q Numeric matrix with one row per point and
#'   `length(brmscuda_param_names(...))` columns (a vector is one point).
#' @param fp32 Precision, as `fp32_gemv` in [brm_cuda()]: `FALSE`/`"fp64"`
#'   (default), `TRUE`/`"fp32"` or `"mixed"`.
#' @param device Integer 0-based CUDA device.
#' @return A list with `lp` (length `nrow(q)`) and `grad` (matrix like `q`).
#' @export
brmscuda_log_prob <- function(formula, data, family = NULL, prior = NULL, q,
                              fp32 = FALSE, device = 0L) {
  p <- brmscuda_parse_model(formula, data = data, family = family, prior = prior)
  nm <- .param_names(p)
  q <- if (is.null(dim(q))) matrix(q, nrow = 1L) else as.matrix(q)
  if (ncol(q) != p$D) {
    stop(sprintf("`q` must have %d columns (see brmscuda_param_names()); it has %d.", p$D, ncol(q)), call. = FALSE)
  }
  if (!is.numeric(q) || !nrow(q) || any(!is.finite(q))) stop("`q` must contain finite numeric points.")
  device <- .validate_devices(device, single = TRUE)
  if (is.null(device)) stop("`device` must be one 0-based CUDA device id.")
  brmscuda_compile(quiet = TRUE)
  .resolve_devices(device, .BRMSCUDA_ENV$devices_df)
  res <- do.call(".Call", list(
    .BRMSCUDA_ENV$sym_logp,
    as.integer(p$spec_ints),
    as.integer(c(p$N, p$M, p$D, nrow(q))),
    if (p$M > 0L) as.numeric(t(p$X)) else numeric(0),
    as.numeric(p$Y),
    if (is.null(p$trials)) NULL else as.integer(p$trials),
    as.integer(p$col_group),
    if (p$spec_ints[3L] == 1L) as.numeric(p$col_aux) else NULL,
    .native_fixed(p$fixed_priors, p$M),
    as.numeric(p$hyper_priors),
    as.numeric(t(q)),
    as.integer(c(.precision_code(fp32), device))
  ))
  grad <- matrix(res[[2L]], nrow = nrow(q), byrow = TRUE, dimnames = list(NULL, nm))
  list(lp = res[[1L]], grad = grad)
}

#' Names of the unconstrained parameters brmscuda samples
#'
#' @inheritParams brmscuda_parse_model
#' @return Character vector, in the order used by [brmscuda_log_prob()].
#' @export
brmscuda_param_names <- function(formula, data, family = NULL, prior = NULL) {
  .param_names(brmscuda_parse_model(formula, data = data, family = family, prior = prior))
}

.param_names <- function(p) {
  sc <- p$scalar_names
  c(sc[1L], if (length(sc) > 1L) paste0("log_", sc[-1L]), p$col_names)
}
