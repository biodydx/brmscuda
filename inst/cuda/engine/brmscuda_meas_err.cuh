// ============================================================================
// brmscuda_meas_err.cuh — Measurement error (se(), me()) and missing response
// imputation (mi()) helpers (Item 30).
//
// Included ONLY by generated models using se(), me(), or mi(), so all earlier
// models' generated .cuh files remain byte-identical.
// ============================================================================

#ifndef BRMSCUDA_MEAS_ERR_HPP_
#define BRMSCUDA_MEAS_ERR_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_families.cuh"

namespace brmscuda {
namespace measerr {

using namespace brmscuda::engine;
using namespace brmscuda::families;

// se(se_y, sigma = FALSE / TRUE) likelihood + exact chain rule through
// sigma_eff = sqrt(sigma^2 + se^2) (or se when sigma = FALSE).
// Supports gaussian(identity) [fam=2], student(identity) [fam=12],
// skew_normal(identity) [fam=13].
__host__ __device__ __forceinline__ double
se_eval_lpdf(int fam, bool has_sigma,
             double y, double eta, double sigma, double x_g2, double se_n,
             double* deta, double* dsigma, double* dg2) {
  if (dg2 != nullptr) *dg2 = 0.0;
  double sig_eff = se_n;
  if (has_sigma) {
    sig_eff = sqrt(sigma * sigma + se_n * se_n);
  }
  double ll = -kInf;
  double de = 0.0, dse = 0.0, d2 = 0.0;
  if (fam == 2) {
    ll = normal_lpdf(y, eta, sig_eff, &de, &dse);
  } else if (fam == 12) {
    ll = student_t_lik_lpdf(y, eta, sig_eff, x_g2, &de, &dse, &d2);
  } else if (fam == 13) {
    ll = skew_normal_lik_lpdf(y, eta, sig_eff, x_g2, &de, &dse, &d2);
  }
  if (deta != nullptr) *deta = de;
  if (dsigma != nullptr) {
    *dsigma = (has_sigma && sig_eff > 0.0) ? (dse * (sigma / sig_eff)) : 0.0;
  }
  if (dg2 != nullptr) *dg2 = d2;
  return ll;
}

// mi() likelihood + exact derivative dy = d(ll)/dy for missing response Ymi.
// Supports gaussian(identity) [fam=2], lognormal(identity) [fam=7],
// student(identity) [fam=12], skew_normal(identity) [fam=13].
__host__ __device__ __forceinline__ double
mi_eval_lpdf_dy(int fam, double y, double eta, double x_g, double x_g2,
                double* deta, double* dg, double* dg2, double* dy) {
  if (dg2 != nullptr) *dg2 = 0.0;
  double ll = -kInf;
  double de = 0.0, ds = 0.0, d2 = 0.0, dy_v = 0.0;
  if (fam == 2) {
    ll = normal_lpdf(y, eta, x_g, &de, &ds);
    dy_v = -de;
  } else if (fam == 7) {
    ll = lognormal_id_lpdf(y, eta, x_g, &de, &ds);
    // lognormal_lpdf = -log(y) - log(s) - 0.5*log(2*pi) - 0.5*((log(y)-eta)/s)^2
    // d/deta = (log(y) - eta)/s^2 => d/dy = (-d/deta - 1) / y
    dy_v = (y > 0.0) ? ((-de - 1.0) / y) : 0.0;
  } else if (fam == 12) {
    ll = student_t_lik_lpdf(y, eta, x_g, x_g2, &de, &ds, &d2);
    dy_v = -de;
  } else if (fam == 13) {
    ll = skew_normal_lik_lpdf(y, eta, x_g, x_g2, &de, &ds, &d2);
    dy_v = -de;
  }
  if (deta != nullptr) *deta = de;
  if (dg != nullptr) *dg = ds;
  if (dg2 != nullptr) *dg2 = d2;
  if (dy != nullptr) *dy = dy_v;
  return ll;
}

// Measurement-error observation model: normal_lpdf(xn | xme, noise) +
// std_normal_lpdf(zme), returning total log-density and d/dxme of normal_lpdf.
__host__ __device__ __forceinline__ double
me_obs_lpdf(double xn, double xme, double noise, double zme, double* dxme) {
  const double inv_n = 1.0 / noise;
  const double r = (xn - xme) * inv_n;
  const double lp_obs = -0.5 * kLog2Pi - log(noise) - 0.5 * r * r;
  const double lp_z = -0.5 * kLog2Pi - 0.5 * zme * zme;
  if (dxme != nullptr) *dxme = r * inv_n;
  return lp_obs + lp_z;
}

}  // namespace measerr
}  // namespace brmscuda

#endif  // BRMSCUDA_MEAS_ERR_HPP_
