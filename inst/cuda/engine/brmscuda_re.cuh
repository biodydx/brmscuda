// ============================================================================
// brmscuda_re.cuh — group-level (random-effect) primitives for the brmscuda
// general GPU backend (P3.7 + item 4). Current scope (R/ir.R
// .brmscuda_a0_check): up to two group-level terms, each with M_t in 1..2
// DIAGONAL (uncorrelated) coefficients — random intercepts (M_t == 1, items
// 1-3) and (1+x||g)-style slope terms (M_t == 2, item 4) — for the
// gaussian/bernoulli/poisson/binomial families. Correlated forms (class-L
// prior row) are rejected until item 5.
//
// Exact Stan Math ports (CmdStan 2.38, pinned 2026-12-11):
//   prim/prob/std_normal_lpdf.hpp:
//     logp = -dot_self(y)/2 + NEG_LOG_SQRT_TWO_PI * size(y);  partials = -y
//   prim/fun/constants.hpp:
//     NEG_LOG_SQRT_TWO_PI = -std::log(SQRT_TWO_PI)
//       = -0.91893853320467267   (SQRT_TWO_PI = 2.5066282746310002)
//
// Term t's group-level effect enters the linear predictor by INDEX GATHER
// over the M_t diagonal coefficients (Stan's diagonal branch,
// stancode_slope_uncorr.txt):
//   Stan:  r_t_m = sd_t[m] .* z_t[m];   // transformed parameter, per m
//          mu[n] += sum_m r_t_m[J_t[n]] * Z_t_m[n];
//          target += std_normal_lpdf(z_t[m]);   // MODEL block, per m
// The dense-indicator form is algebraically identical; the gather avoids
// forming the N x N_t indicator matrix. Z_t_m is brms standata's m-th
// group-level design column (vector[N]; all 1 for an intercept).
// ============================================================================

#ifndef BRMSCUDA_RE_HPP_
#define BRMSCUDA_RE_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace re {

// Stan Math: NEG_LOG_SQRT_TWO_PI = -std::log(SQRT_TWO_PI)
static constexpr double kNegLogSqrtTwoPi = -0.91893853320467267;

// Scalar std_normal_lpdf + partial. Stan's vector form
//   std_normal_lpdf(vector y) = -dot_self(y)/2 + NEG_LOG_SQRT_TWO_PI * size
// sums this per element, so the per-element form is exact (same branches:
// there are none — no cutoffs in std_normal).
//   lp  = -0.5 * z^2 + kNegLogSqrtTwoPi
//   dlp = -z
__host__ __device__ __forceinline__ double
std_normal_lpdf1(double z, double* dz) {
  if (dz != nullptr) *dz = -z;
  return -0.5 * z * z + kNegLogSqrtTwoPi;
}

// One observation's contribution of diagonal coefficient m:
//   r = sd * z * Z          (sd constrained value, z = q-scale group-level
//                            effect z_t[m, J_t[n]], Z = design value Z_t_m[n])
// Chain rule into the unconstrained q (used by the generated model):
//   dr/dq_sd = z * Z * dx_sd/dq_sd     (sd enters via its constraint
//                                       transform — LB for sd_t)
//   dr/dq_z  = sd * Z                  (z_t is identity-transformed)
__host__ __device__ __forceinline__ double
re_effect(double x_sd, double zj, double Zv) {
  return x_sd * zj * Zv;
}

// ============================================================================
// item 5 — CORRELATED (1+x|g) primitives. Exact Stan Math ports
// (CmdStan 2.38, pinned 2026-12-11), specialised to K = M_t = 2 (the only
// in-scope correlated size; R/ir.R .brmscuda_a0_check admits a single
// (1+x|g) term with M_1 == 2).
//
//   prim/constraint/corr_constrain.hpp:  corr_constrain(x) = tanh(x);
//       log-Jacobian sum(log(1 - tanh(x)^2)).
//   prim/constraint/cholesky_corr_constrain.hpp: for K = 2 the inner
//       normalization loop is EMPTY, so the whole transform is
//       L = [[1, 0], [t, s]],  t = tanh(qL),  s = sqrt(1 - t^2),
//       logJ = log(1 - t^2),  dlogJ/dqL = -2 t.
//   (brms scale_r_cor, stancode_re_corr5.txt):
//       r_1 = transpose(diag_pre_multiply(SD, L) * z_1);  per observation
//       re = sd0*z0*Z1 + sd1*(t*z0 + s*z1)*Z2, with z0 = z_1[0, group],
//       z1 = z_1[1, group] (z_1 is matrix[M,N], COLUMN-major in q), Z1/Z2
//       the intercept/slope design columns.
// ============================================================================

// cholesky_factor_corr[2] constrain from one free q value. Sets
//   *t = L[1][0] = tanh(qL),  *s = L[1][1] = sqrt(1 - t^2)  (L[0][0] = 1,
//   L[0][1] = 0),  *logJ = log(1 - t^2)  (transform log-Jacobian),
//   *dlogj_dqL = -2 t  (its derivative w.r.t. qL). Any pointer may be NULL.
__host__ __device__ __forceinline__ void
chol_corr_constrain_K2(double qL, double* t, double* s, double* logJ,
                       double* dlogj_dqL) {
  double tt = tanh(qL);
  double t2 = tt * tt;
  if (t != nullptr) *t = tt;
  if (s != nullptr) *s = sqrt(1.0 - t2);
  if (logJ != nullptr) *logJ = log1p(-t2);
  if (dlogj_dqL != nullptr) *dlogj_dqL = -2.0 * tt;
}

// One observation's scale_r_cor contribution to the linear predictor (K = 2):
//   re = x_sd0 * z0 * Z1 + x_sd1 * (t * z0 + s * z1) * Z2
// where x_sd0/x_sd1 are the constrained sd_1 entries, z0/z1 the two z_1
// entries for this observation's group (column-major z_1), t/s the cholesky
// factor entries, Z1/Z2 the intercept/slope design values.
__host__ __device__ __forceinline__ double
scale_r_cor_effect_K2(double x_sd0, double x_sd1, double z0, double z1,
                      double t, double s, double Z1, double Z2) {
  return x_sd0 * z0 * Z1 + x_sd1 * (t * z0 + s * z1) * Z2;
}

}  // namespace re
}  // namespace brmscuda

#endif  // BRMSCUDA_RE_HPP_