.two_arm_table <- function(G, lim, n, s_prior, counts = 0:n) {
  g <- seq(-lim, lim, length.out = G)
  # brms puts the Intercept prior on the *centred* intercept, a + b * mean(arm) = (a + c) / 2,
  # so the prior density of (a, c) is N((a + c) / 2; 0, s^2) * N(c - a; 0, s^2) (constant Jacobian).
  P <- outer(g, g, function(a, c) stats::dnorm((a + c) / 2, 0, s_prior) * stats::dnorm(c - a, 0, s_prior))
  up <- outer(g, g, function(a, c) (c > a) + 0.5 * (c == a))  # b > 0; half weight on b = 0 (midpoint rule)
  ll <- function(y) y * g - n * log1p(exp(g))
  L <- t(vapply(counts, function(y) { l <- ll(y); exp(l - max(l)) }, numeric(G)))
  den <- L %*% P %*% t(L)                            # [y0, y1]
  num <- L %*% (P * up) %*% t(L)
  rate1 <- L %*% P %*% t(sweep(L, 2L, stats::plogis(g), `*`))
  rate0 <- sweep(L, 2L, stats::plogis(g), `*`) %*% P %*% t(L)
  list(pr_benefit = num / den, rate_treat = rate1 / den, rate_control = rate0 / den)
}
#' Numerical reference for balanced two-arm binary trials
#'
#' Integrates a Bernoulli logit model with arm coded 0 and 1 and independent
#' normal(0, 2.5) priors on the centred intercept and arm coefficient.
#' No GPU, Stan or sampling is needed. Use the same data and priors in your fit.
#' @param y0,y1 Equal-length vectors of control and treatment responder counts.
#' @param n Number of observations in each arm, from 1 to 512.
#' @return One row per trial with posterior probability of a positive arm
#'   effect, posterior mean response rates, and the largest absolute change
#'   across these three summaries between two integration grids. This change
#'   is a stability diagnostic, not an error bound.
#' @examples
#' brmscuda_quadrature(26, 51)
#' @export
brmscuda_quadrature <- function(y0, y1, n = 100L) {
  if (!.is_whole(n) || n < 1 || n > 512) stop("n must be an integer in 1..512.")
  valid <- function(x) is.numeric(x) && is.null(dim(x)) && length(x) > 0 &&
    all(is.finite(x) & x == floor(x) & x >= 0 & x <= n)
  if (!valid(y0) || !valid(y1) || length(y0) != length(y1))
    stop("Supply equal-length vectors of integer responder counts in 0..n.")
  counts <- sort(unique(c(y0, y1)))
  idx <- cbind(match(y0, counts), match(y1, counts))
  integrate_grid <- function(G, lim) {
    tab <- .two_arm_table(G, lim, n, 2.5, counts)
    as.data.frame(lapply(tab, function(x) x[idx]))
  }
  coarse <- integrate_grid(2401L, 12)
  fine <- integrate_grid(3201L, 14)
  change <- do.call(pmax, abs(fine - coarse))
  data.frame(y0, y1, n, fine, max_grid_change = change)
}
