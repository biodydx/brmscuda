// ============================================================================
// brmscuda_mv.cuh — Multivariate response mvbind() with/without set_rescor()
// for gaussian(identity) and student(identity) (Item 33).
//
// Exact ports of Stan Math 2.38 multi_normal_cholesky_lpdf and
// multi_student_t_lpdf using diag_pre_multiply(sigma, Lrescor), with O(R^2)
// triangular forward/back-substitution and exact analytical gradients.
//
// Included ONLY by generated mvbind() models, keeping all univariate models'
// generated .cuh files byte-identical.
// ============================================================================

#ifndef BRMSCUDA_MV_HPP_
#define BRMSCUDA_MV_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_families.cuh"
#include "brmscuda_re_cor.cuh"

namespace brmscuda {
namespace mv {

using namespace brmscuda::engine;
using namespace brmscuda::families;

// Multivariate normal with Cholesky factor LSigma = diag(sigma) * Lrescor.
// y, mu, sigma have length R (2 <= R <= 8); L is R x R row-major lower-tri.
// Outputs: dmu[R], dsigma[R], and accumulates into gL[R * R] (lower-tri).
__host__ __device__ __forceinline__ double
mv_normal_chol_lpdf(int R, const double* y, const double* mu,
                    const double* sigma, const double* L,
                    double* dmu, double* dsigma, double* gL) {
  double w[8], u[8], p[8];
  double log_det = 0.0;
  for (int i = 0; i < R; ++i) {
    if (!(sigma[i] > 0.0 && sigma[i] < kInf) || !(L[i * R + i] > 0.0)) {
      for (int k = 0; k < R; ++k) { dmu[k] = 0.0; dsigma[k] = 0.0; }
      return -kInf;
    }
    w[i] = (y[i] - mu[i]) / sigma[i];
    log_det += log(sigma[i]) + log(L[i * R + i]);
  }
  // Forward solve L * u = w
  double q2 = 0.0;
  for (int i = 0; i < R; ++i) {
    double s = w[i];
    for (int j = 0; j < i; ++j) s -= L[i * R + j] * u[j];
    u[i] = s / L[i * R + i];
    q2 += u[i] * u[i];
  }
  // Back solve L^T * p = u
  for (int i = R - 1; i >= 0; --i) {
    double s = u[i];
    for (int k = i + 1; k < R; ++k) s -= L[k * R + i] * p[k];
    p[i] = s / L[i * R + i];
  }
  for (int i = 0; i < R; ++i) {
    const double inv_s = 1.0 / sigma[i];
    dmu[i] = p[i] * inv_s;
    dsigma[i] = (p[i] * w[i] - 1.0) * inv_s;
    for (int j = 0; j < i; ++j) {
      gL[i * R + j] += p[i] * u[j];
    }
    gL[i * R + i] += p[i] * u[i] - 1.0 / L[i * R + i];
  }
  return -0.5 * (double)R * kLog2Pi - log_det - 0.5 * q2;
}

// Multivariate Student-t with Sigma = LSigma * LSigma^T, LSigma = diag(sigma)*L.
// Exact Stan Math 2.38 multi_student_t_lpdf + exact analytical gradients.
__host__ __device__ __forceinline__ double
mv_student_t_chol_lpdf(int R, double nu, const double* y, const double* mu,
                       const double* sigma, const double* L,
                       double* dnu, double* dmu, double* dsigma, double* gL) {
  if (!(nu > 0.0 && nu < kInf)) {
    *dnu = 0.0;
    for (int k = 0; k < R; ++k) { dmu[k] = 0.0; dsigma[k] = 0.0; }
    return -kInf;
  }
  double w[8], u[8], p[8];
  double log_det = 0.0;
  for (int i = 0; i < R; ++i) {
    if (!(sigma[i] > 0.0 && sigma[i] < kInf) || !(L[i * R + i] > 0.0)) {
      *dnu = 0.0;
      for (int k = 0; k < R; ++k) { dmu[k] = 0.0; dsigma[k] = 0.0; }
      return -kInf;
    }
    w[i] = (y[i] - mu[i]) / sigma[i];
    log_det += log(sigma[i]) + log(L[i * R + i]);
  }
  double q2 = 0.0;
  for (int i = 0; i < R; ++i) {
    double s = w[i];
    for (int j = 0; j < i; ++j) s -= L[i * R + j] * u[j];
    u[i] = s / L[i * R + i];
    q2 += u[i] * u[i];
  }
  for (int i = R - 1; i >= 0; --i) {
    double s = u[i];
    for (int k = i + 1; k < R; ++k) s -= L[k * R + i] * p[k];
    p[i] = s / L[i * R + i];
  }
  const double half_nu = 0.5 * nu;
  const double half_nu_R = 0.5 * (nu + (double)R);
  const double scale = (nu + (double)R) / (nu + q2);
  const double l1p = log1p(q2 / nu);
  for (int i = 0; i < R; ++i) {
    const double inv_s = 1.0 / sigma[i];
    dmu[i] = scale * p[i] * inv_s;
    dsigma[i] = (scale * p[i] * w[i] - 1.0) * inv_s;
    for (int j = 0; j < i; ++j) {
      gL[i * R + j] += scale * p[i] * u[j];
    }
    gL[i * R + i] += scale * p[i] * u[i] - 1.0 / L[i * R + i];
  }
  *dnu = 0.5 * eng_digamma(half_nu_R) - 0.5 * eng_digamma(half_nu)
         - 0.5 * (double)R / nu - 0.5 * l1p
         + half_nu_R * q2 / (nu * (nu + q2));
  return eng_lgamma(half_nu_R) - eng_lgamma(half_nu)
         - 0.5 * (double)R * log(nu * kPi) - log_det
         - half_nu_R * l1p;
}

}  // namespace mv
}  // namespace brmscuda

#endif  // BRMSCUDA_MV_HPP_
