# ==============================================================================
# g2_mirrors.R — THIN SHIM over the package's canonical mirrors
# (R/mirrors.R: .brmscuda_constrain1, .brmscuda_logj1, .brmscuda_unconstrain1,
# .brmscuda_constrain_q, .brmscuda_prior_dens, .brmscuda_lprior,
# .brmscuda_skel_names). Single source of truth shared with the as_brmsfit
# converter; the .g2_* names below are kept for the validation scripts.
#
# Requires the package to be loaded (pkgload::load_all) — run_g2.R and
# run_g3_short.R do that before sourcing this file.
# ==============================================================================

.g2_constrain1 <- function(transform, lb, ub, q)
  brmscuda:::.brmscuda_constrain1(transform, lb, ub, q)

.g2_logj1 <- function(transform, lb, ub, q)
  brmscuda:::.brmscuda_logj1(transform, lb, ub, q)

.g2_unconstrain1 <- function(transform, lb, ub, x)
  brmscuda:::.brmscuda_unconstrain1(transform, lb, ub, x)

.g2_constrain_q <- function(ir, q_row)
  brmscuda:::.brmscuda_constrain_q(ir, q_row)

.g2_prior_dens <- function(type, x, args)
  brmscuda:::.brmscuda_prior_dens(type, x, args)

.g2_lprior <- function(ir, x)
  brmscuda:::.brmscuda_lprior(ir, x)

.g2_skel_names <- function(x)
  brmscuda:::.brmscuda_skel_names(x)