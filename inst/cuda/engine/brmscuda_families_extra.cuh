#pragma once
// ============================================================================
// brmscuda_families_extra.cuh — Tier D extra families (Item 37):
//   asym_laplace(identity), frechet(log), inverse.gaussian(log),
//   beta_binomial(logit), exgaussian(identity)
// Included ONLY by models using these families (non-extra .cuh files stay
// byte-identical).
// ============================================================================

#include "brmscuda_engine.cuh"
#include "brmscuda_families.cuh"

namespace brmscuda {
namespace families_extra {

using namespace brmscuda::engine;

// ---- 1. asym_laplace(identity): params (mu, sigma > 0, quantile in (0,1)) ---
// brms 2.23.0:
//   ll = log(q*(1-q)) - log(sigma) - rho_q((y - mu)/sigma)
//   rho_q(u) = (u < 0) ? u*(q - 1) : u*q
__host__ __device__ __forceinline__ double
asym_laplace_id_lpdf(double y, double mu, double sigma, double q,
                     double* dmu, double* dsigma, double* dq) {
  if (sigma <= 0.0 || q <= 0.0 || q >= 1.0) {
    *dmu = 0.0; *dsigma = 0.0; *dq = 0.0;
    return -kInf;
  }
  const double inv_s = 1.0 / sigma;
  const double diff = y - mu;
  const double u = diff * inv_s;
  const double c = (u < 0.0) ? (q - 1.0) : q;
  const double ll = log(q * (1.0 - q)) - log(sigma) - u * c;
  *dmu = c * inv_s;
  *dsigma = (u * c - 1.0) * inv_s;
  *dq = (1.0 - 2.0 * q) / (q * (1.0 - q)) - u;
  return ll;
}

// ---- 2. frechet(log): params (eta = log(mu), nu > 1) ------------------------
// brms 2.23.0:
//   mu = exp(eta); scale s = mu / tgamma(1 - 1/nu)
//   log_s = eta - lgamma(1 - 1/nu)
//   frechet_lpdf(y | nu, s) = log(nu) + nu*log_s - (nu + 1)*log(y) - (s/y)^nu
__host__ __device__ __forceinline__ double
frechet_log_lpdf(double y, double eta, double nu,
                 double* deta, double* dnu) {
  if (y <= 0.0 || nu <= 1.0) {
    *deta = 0.0; *dnu = 0.0;
    return -kInf;
  }
  const double a = 1.0 - 1.0 / nu;
  const double lg_a = lgamma(a);
  const double psi_a = eng_digamma(a);
  const double log_s = eta - lg_a;
  const double log_y = log(y);
  const double log_ratio = log_s - log_y;
  const double t = exp(nu * log_ratio);
  const double ll = log(nu) + nu * log_s - (nu + 1.0) * log_y - t;
  // d(log_s)/d(eta) = 1; d(log_s)/d(nu) = -psi(a) / nu^2
  const double dlogs_dnu = -psi_a / (nu * nu);
  *deta = nu * (1.0 - t);
  *dnu = 1.0 / nu + log_s + nu * dlogs_dnu - log_y
         - t * (log_ratio + nu * dlogs_dnu);
  return ll;
}

// ---- 3. inverse.gaussian(log): params (eta = log(mu), shape > 0) ------------
// brms 2.23.0:
//   mu = exp(eta)
//   ll = 0.5*log(shape / (2*pi)) - 1.5*log(y) - 0.5*shape * ((y - mu)/(mu*sqrt(y)))^2
__host__ __device__ __forceinline__ double
inv_gaussian_log_lpdf(double y, double eta, double shape,
                      double* deta, double* dshape) {
  static constexpr double kLog2Pi = 1.83787706640934548356;
  if (y <= 0.0 || shape <= 0.0) {
    *deta = 0.0; *dshape = 0.0;
    return -kInf;
  }
  const double mu = exp(eta);
  const double inv_mu = exp(-eta);
  const double r = (y - mu) * inv_mu;      // y/mu - 1
  const double quad = (r * r) / y;         // ((y - mu) / (mu * sqrt(y)))^2
  const double ll = 0.5 * (log(shape) - kLog2Pi) - 1.5 * log(y) - 0.5 * shape * quad;
  // dr/deta = -y/mu = -(r + 1)
  *deta = shape * r * (y * inv_mu) / y;    // = shape * (y/mu - 1) / mu
  *dshape = 0.5 / shape - 0.5 * quad;
  return ll;
}

// ---- 4. beta_binomial(logit): params (y, n, eta = logit(mu), phi > 0) -------
// brms 2.23.0:
//   mu = inv_logit(eta), a = mu * phi, b = (1 - mu) * phi
//   beta_binomial_lpmf(y | n, a, b)
__host__ __device__ __forceinline__ double
beta_binomial_logit_lpmf(double y, double n, double eta, double phi,
                         double* deta, double* dphi) {
  if (phi <= 0.0 || y < 0.0 || y > n) {
    *deta = 0.0; *dphi = 0.0;
    return -kInf;
  }
  double mu = 0.0;
  if (eta >= 0.0) {
    const double e = exp(-eta);
    mu = 1.0 / (1.0 + e);
  } else {
    const double e = exp(eta);
    mu = e / (1.0 + e);
  }
  const double om = 1.0 - mu;
  const double a = mu * phi;
  const double b = om * phi;
  if (a <= 0.0 || b <= 0.0) {
    *deta = 0.0; *dphi = 0.0;
    return -kInf;
  }
  const double ny = n - y;
  const double ll = lgamma(n + 1.0) - lgamma(y + 1.0) - lgamma(ny + 1.0)
                  + lgamma(y + a) + lgamma(ny + b) - lgamma(n + phi)
                  - lgamma(a) - lgamma(b) + lgamma(phi);
  const double da = eng_digamma(y + a) - eng_digamma(a);
  const double db = eng_digamma(ny + b) - eng_digamma(b);
  const double dphi_common = eng_digamma(phi) - eng_digamma(n + phi);
  const double dmu_deta = mu * om;
  *deta = (da - db) * phi * dmu_deta;
  *dphi = da * mu + db * om + dphi_common;
  return ll;
}

// ---- 5. exgaussian(identity): params (mu, sigma > 0, beta > 0) --------------
// brms 2.23.0:
//   exp_mod_normal_lpdf(y | mu - beta, sigma, 1 / beta)
__host__ __device__ __forceinline__ double
exgaussian_id_lpdf(double y, double mu, double sigma, double beta,
                   double* dmu, double* dsigma, double* dbeta) {
  static constexpr double kLog2 = 0.69314718055994530942;
  static constexpr double kInvSqrt2 = 0.70710678118654752440;
  static constexpr double kSqrt2 = 1.41421356237309504880;
  static constexpr double kTwoOverSqrtPi = 1.12837916709551257390;
  static constexpr double kHalfLogPi = 0.57236494292470008707;
  if (sigma <= 0.0 || beta <= 0.0) {
    *dmu = 0.0; *dsigma = 0.0; *dbeta = 0.0;
    return -kInf;
  }
  const double inv_beta = 1.0 / beta;
  const double inv_sig = 1.0 / sigma;
  const double mu0 = mu - beta;
  const double diff = mu0 - y;
  const double s_over_b = sigma * inv_beta;
  const double z = (diff + sigma * s_over_b) * (kInvSqrt2 * inv_sig);

  double ll = 0.0;
  double r_z = 0.0;  // -d/dz log(erfc(z)) = (2/sqrt(pi)) * exp(-z^2) / erfc(z)
  if (z < 20.0) {
    const double erfc_z = erfc(z);
    const double exp_arg = diff * inv_beta + 0.5 * s_over_b * s_over_b;
    ll = -kLog2 - log(beta) + exp_arg + log(erfc_z);
    r_z = kTwoOverSqrtPi * exp(-z * z) / erfc_z;
  } else {
    // Asymptotic expansion of erfcx(z) = exp(z^2)*erfc(z) = 1/(sqrt(pi)*z) * S(z)
    // and identity exp_arg - z^2 = -0.5 * ((y - mu0) / sigma)^2
    const double inv_z = 1.0 / z;
    const double inv_2z2 = 0.5 * inv_z * inv_z;
    const double S = 1.0 - inv_2z2 * (1.0 - 3.0 * inv_2z2 * (1.0 - 5.0 * inv_2z2 *
                     (1.0 - 7.0 * inv_2z2 * (1.0 - 9.0 * inv_2z2))));
    const double u = (y - mu0) * inv_sig;
    ll = -kLog2 - log(beta) - 0.5 * u * u - kHalfLogPi - log(z) + log(S);
    r_z = 2.0 * z / S;
  }

  const double inv_s2_sig = kInvSqrt2 * inv_sig;
  *dmu = inv_beta - r_z * inv_s2_sig;
  *dsigma = s_over_b * inv_beta - r_z * (kSqrt2 * inv_beta - z * inv_sig);
  *dbeta = -inv_beta - (mu - y) * (inv_beta * inv_beta)
           - (sigma * sigma) * (inv_beta * inv_beta * inv_beta)
           + r_z * (1.0 + s_over_b * s_over_b) * inv_s2_sig;
  return ll;
}

}  // namespace families_extra
}  // namespace brmscuda
