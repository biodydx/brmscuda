// ============================================================================
// brmscuda_shrinkage.cuh — Global-local shrinkage priors (Item 27):
//   - horseshoe() (Piironen & Vehtari 2017 regularized horseshoe, with optional
//     autoscale coupling to residual sigma)
//   - R2D2() (Zhang et al. 2020 R2-D2 prior with ILR simplex R2D2_phi and
//     Dirichlet concentration vector R2D2_cons_D2, with optional autoscale
//     coupling to sigma^2)
//
// Included ONLY by generated models with horseshoe() or R2D2() priors, so all
// earlier models' generated .cuh files remain byte-identical.
// ============================================================================

#ifndef BRMSCUDA_SHRINKAGE_HPP_
#define BRMSCUDA_SHRINKAGE_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_special.cuh"

namespace brmscuda {
namespace shrinkage {

using namespace brmscuda::engine;

static constexpr double kLogHalf = -0.69314718055994530942;  // log(0.5)

__host__ __device__ __forceinline__ double
std_normal_lpdf1(double z, double* dz) {
  if (dz != nullptr) *dz = -z;
  return -0.5 * z * z - 0.5 * kLog2Pi;
}

// Half-Student-t(x | nu, 0, scale) = student_t_lpdf(x | nu, 0, scale) - log(0.5)
// with exact derivatives w.r.t. BOTH x and scale (for horseshoe autoscale = TRUE
// where scale = hs_scale_global * sigma).
__host__ __device__ __forceinline__ double
half_student_t_lpdf_dscale(double x, double nu, double scale,
                           double* dx, double* dscale) {
  const double inv_s = 1.0 / scale;
  const double z = x * inv_s;
  const double z2 = z * z;
  const double lp = eng_lgamma(0.5 * (nu + 1.0)) - eng_lgamma(0.5 * nu)
                    - 0.5 * log(nu * kPi) - log(scale)
                    - 0.5 * (nu + 1.0) * log1p(z2 / nu) - kLogHalf;
  const double denom = nu + z2;
  if (dx != nullptr) {
    *dx = -(nu + 1.0) * z * inv_s / denom;
  }
  if (dscale != nullptr) {
    *dscale = ((nu + 1.0) * z2 / denom - 1.0) * inv_s;
  }
  return lp;
}

// ---- Horseshoe forward & backward ------------------------------------------
// scales[j] = tau * sqrt(c2 * lam[j]^2 / (c2 + tau^2 * lam[j]^2))
// b[j]      = zb[j] * scales[j]
// where c2 = hs_scale_slab^2 * hs_slab.
__host__ __device__ __forceinline__ void
horseshoe_forward(int K, const double* zb, const double* lam,
                  double tau, double slab, double scale_slab,
                  double* x_b, double* sdb) {
  const double c2 = scale_slab * scale_slab * slab;
  const double tau2 = tau * tau;
  for (int j = 0; j < K; ++j) {
    const double l2 = lam[j] * lam[j];
    const double denom = c2 + tau2 * l2;
    const double s = tau * sqrt(c2 * l2 / denom);
    sdb[j] = s;
    x_b[j] = zb[j] * s;
  }
}

__host__ __device__ __forceinline__ void
horseshoe_backward(int K, const double* zb, const double* lam,
                   double tau, double slab, double scale_slab,
                   const double* sdb, const double* g_b,
                   const double* dx_lam, double dx_tau, double dx_slab,
                   double* g_zb, double* g_lam,
                   double* g_tau, double* g_slab) {
  const double c2 = scale_slab * scale_slab * slab;
  const double tau2 = tau * tau;
  double acc_tau = 0.0;
  double acc_slab = 0.0;
  for (int j = 0; j < K; ++j) {
    const double s = sdb[j];
    g_zb[j] += g_b[j] * s;
    const double g_s = g_b[j] * zb[j];
    const double l = lam[j];
    const double l2 = l * l;
    const double denom = c2 + tau2 * l2;
    const double inv_denom = 1.0 / denom;
    const double ds_dtau = s * c2 * inv_denom / tau;
    const double ds_dlam = s * c2 * inv_denom / l;
    const double ds_dslab = 0.5 * s * tau2 * l2 * inv_denom / slab;
    acc_tau += g_s * ds_dtau;
    g_lam[j] += g_s * ds_dlam * dx_lam[j];
    acc_slab += g_s * ds_dslab;
  }
  *g_tau += acc_tau * dx_tau;
  *g_slab += acc_slab * dx_slab;
}

// ---- R2D2 forward & backward -----------------------------------------------
// tau2 = (autoscale ? sigma^2 : 1) * R2 / (1 - R2)
// sdb[j] = sqrt(phi[j] * tau2)
// b[j]   = zb[j] * sdb[j]
// Singularity-free gradient through ILR simplex R2D2_phi and LUB R2D2_R2:
//   h[j] = 0.5 * g_b[j] * x_b[j],  sum_h = sum_j h[j]
//   g_u[k] = h[k] - phi[k] * sum_h  (zero 1/phi division!)
//   d(loglik)/d(q_R2) = sum_h       (exact: R2/(1-R2) = exp(q_R2))
//   d(loglik)/d(q_sigma) = (2 * sum_h / sigma) * dx_sigma (when autoscale)
__host__ __device__ __forceinline__ void
r2d2_forward(int K, const double* zb, const double* phi, double R2,
             bool autoscale, double sigma, double* x_b, double* sdb) {
  const double base = autoscale ? (sigma * sigma) : 1.0;
  const double tau2 = base * R2 / (1.0 - R2);
  for (int j = 0; j < K; ++j) {
    const double s = sqrt(phi[j] * tau2);
    sdb[j] = s;
    x_b[j] = zb[j] * s;
  }
}

__host__ __device__ __forceinline__ void
r2d2_backward(int K, const double* phi, const double* x_b, const double* sdb,
              const double* g_b, bool autoscale, double sigma, double dx_sigma,
              double* g_zb, double* g_q_phi, double* g_q_R2, double* g_q_sigma) {
  double sum_h = 0.0;
  for (int j = 0; j < K; ++j) {
    g_zb[j] += g_b[j] * sdb[j];
    sum_h += 0.5 * g_b[j] * x_b[j];
  }
  // Exact ILR sum-to-zero transpose: g_u[k] = h[k] - phi[k] * sum_h
  double cum_u = 0.0;
  for (int i = 0; i < K - 1; ++i) {
    const double gu_i = 0.5 * g_b[i] * x_b[i] - phi[i] * sum_h;
    const double gu_ip1 = 0.5 * g_b[i + 1] * x_b[i + 1] - phi[i + 1] * sum_h;
    cum_u += gu_i;
    const double n = (double)(i + 1);
    g_q_phi[i] += (cum_u - n * gu_ip1) / sqrt(n * (n + 1.0));
  }
  *g_q_R2 += sum_h;
  if (autoscale && g_q_sigma != nullptr) {
    *g_q_sigma += (2.0 * sum_h / sigma) * dx_sigma;
  }
}

}  // namespace shrinkage
}  // namespace brmscuda

#endif  // BRMSCUDA_SHRINKAGE_HPP_
