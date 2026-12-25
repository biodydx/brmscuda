// ============================================================================
// brmscuda_zihurdle.cuh — Zero-inflated and hurdle family log-densities
// (Item 25: hurdle_poisson, hurdle_negbinomial, hurdle_gamma,
//  hurdle_lognormal, zero_inflated_poisson, zero_inflated_negbinomial,
//  zero_inflated_beta, zero_one_inflated_beta).
//
// Included ONLY by generated models whose family is one of these 8, so all
// earlier models' generated .cuh remains byte-identical.
//
// Every formula mirrors brms 2.23.0 stancode() and CmdStan 2.38 Stan Math
// exactly (both scalar probability parameter in (0, 1) and logit-linked
// distributional linear predictor).
// ============================================================================

#ifndef BRMSCUDA_ZIHURDLE_HPP_
#define BRMSCUDA_ZIHURDLE_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_families.cuh"

namespace brmscuda {
namespace zihurdle {

using namespace brmscuda::engine;
using namespace brmscuda::families;

// ---- Helpers ---------------------------------------------------------------

// log1m_exp(a) for a < 0: log(1 - exp(a)), exact Stan Math prim/fun/log1m_exp.hpp
__host__ __device__ __forceinline__ double eng_log1m_exp(double a) {
  if (a >= 0.0) return -kInf;
  if (a > -0.69314718055994530942) {  // -log(2)
    return log(-expm1(a));
  }
  return log1p(-exp(a));
}

// -log(1 - exp(-pos)) and its derivative d/d(pos) = -1 / expm1(pos) for pos > 0
__host__ __device__ __forceinline__ double
neg_log1m_exp_neg(double pos, double* dpos) {
  if (!(pos > 0.0)) {
    if (dpos != nullptr) *dpos = 0.0;
    return kInf;
  }
  const double lp = -eng_log1m_exp(-pos);
  if (dpos != nullptr) {
    if (pos > 50.0) {
      *dpos = -exp(-pos);
    } else {
      *dpos = -1.0 / expm1(pos);
    }
  }
  return lp;
}

// log_sum_exp(a, b) with weights w_a = exp(a - lse), w_b = exp(b - lse)
__host__ __device__ __forceinline__ double
lse2_weights(double a, double b, double* wa, double* wb) {
  if (a == -kInf && b == -kInf) {
    if (wa != nullptr) *wa = 0.0;
    if (wb != nullptr) *wb = 0.0;
    return -kInf;
  }
  const double m = (a > b) ? a : b;
  const double diff = fabs(a - b);
  const double lse = m + log1p(exp(-diff));
  if (wa != nullptr) *wa = exp(a - lse);
  if (wb != nullptr) *wb = exp(b - lse);
  return lse;
}

// ---- 1. hurdle_poisson(log) ------------------------------------------------
// y == 0: bernoulli(1 | hu)
// y >  0: bernoulli(0 | hu) + poisson_log(y | eta) - log1m_exp(-exp(eta))
__host__ __device__ __forceinline__ double
hurdle_poisson_log_lpdf(double y, double eta, double hu,
                        double* deta, double* dhu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    return bernoulli_lpdf(1.0, hu, dhu);
  }
  double lp_hu = bernoulli_lpdf(0.0, hu, dhu);
  double de_p = 0.0;
  double lp_p = poisson_log_lpdf(y, eta, &de_p);
  const double lam = exp(eta);
  double dneg = 0.0;
  double lp_tr = neg_log1m_exp_neg(lam, &dneg);
  if (deta != nullptr) *deta = de_p + dneg * lam;
  return lp_hu + lp_p + lp_tr;
}

__host__ __device__ __forceinline__ double
hurdle_poisson_log_logit_lpdf(double y, double eta, double eta_hu,
                              double* deta, double* deta_hu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    return bernoulli_logit_lpdf(1.0, eta_hu, deta_hu);
  }
  double lp_hu = bernoulli_logit_lpdf(0.0, eta_hu, deta_hu);
  double de_p = 0.0;
  double lp_p = poisson_log_lpdf(y, eta, &de_p);
  const double lam = exp(eta);
  double dneg = 0.0;
  double lp_tr = neg_log1m_exp_neg(lam, &dneg);
  if (deta != nullptr) *deta = de_p + dneg * lam;
  return lp_hu + lp_p + lp_tr;
}

// ---- 2. hurdle_negbinomial(log) --------------------------------------------
// y == 0: bernoulli(1 | hu)
// y >  0: bernoulli(0 | hu) + neg_binomial_2_log(y | eta, phi)
//         - log1m((phi / (exp(eta) + phi))^phi)
// Note: (phi / (exp(eta) + phi))^phi = exp(-pos), pos = phi * log1p_exp(eta - log(phi)).
__host__ __device__ __forceinline__ double
hurdle_nb_trunc_term(double eta, double phi, double* deta, double* dphi) {
  const double d = eta - log(phi);
  const double l1pe = log1p_exp(d);
  const double pos = phi * l1pe;
  double dpos = 0.0;
  const double lp_tr = neg_log1m_exp_neg(pos, &dpos);
  const double p_eta = inv_logit(d);
  if (deta != nullptr) *deta = dpos * (phi * p_eta);
  if (dphi != nullptr) *dphi = dpos * (l1pe - p_eta);
  return lp_tr;
}

__host__ __device__ __forceinline__ double
hurdle_negbinomial_log_lpdf(double y, double eta, double phi, double hu,
                            double* deta, double* dphi, double* dhu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dphi != nullptr) *dphi = 0.0;
    return bernoulli_lpdf(1.0, hu, dhu);
  }
  double lp_hu = bernoulli_lpdf(0.0, hu, dhu);
  double de_nb = 0.0, dp_nb = 0.0;
  double lp_nb = negbinomial_log_lpdf(y, eta, phi, &de_nb, &dp_nb);
  double de_tr = 0.0, dp_tr = 0.0;
  double lp_tr = hurdle_nb_trunc_term(eta, phi, &de_tr, &dp_tr);
  if (deta != nullptr) *deta = de_nb + de_tr;
  if (dphi != nullptr) *dphi = dp_nb + dp_tr;
  return lp_hu + lp_nb + lp_tr;
}

__host__ __device__ __forceinline__ double
hurdle_negbinomial_log_logit_lpdf(double y, double eta, double phi, double eta_hu,
                                  double* deta, double* dphi, double* deta_hu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dphi != nullptr) *dphi = 0.0;
    return bernoulli_logit_lpdf(1.0, eta_hu, deta_hu);
  }
  double lp_hu = bernoulli_logit_lpdf(0.0, eta_hu, deta_hu);
  double de_nb = 0.0, dp_nb = 0.0;
  double lp_nb = negbinomial_log_lpdf(y, eta, phi, &de_nb, &dp_nb);
  double de_tr = 0.0, dp_tr = 0.0;
  double lp_tr = hurdle_nb_trunc_term(eta, phi, &de_tr, &dp_tr);
  if (deta != nullptr) *deta = de_nb + de_tr;
  if (dphi != nullptr) *dphi = dp_nb + dp_tr;
  return lp_hu + lp_nb + lp_tr;
}

// ---- 3. hurdle_gamma(log) --------------------------------------------------
__host__ __device__ __forceinline__ double
hurdle_gamma_log_lpdf(double y, double eta, double shape, double hu,
                      double* deta, double* dshape, double* dhu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dshape != nullptr) *dshape = 0.0;
    return bernoulli_lpdf(1.0, hu, dhu);
  }
  double lp_hu = bernoulli_lpdf(0.0, hu, dhu);
  double lp_g = gamma_log_lpdf(y, eta, shape, deta, dshape);
  return lp_hu + lp_g;
}

__host__ __device__ __forceinline__ double
hurdle_gamma_log_logit_lpdf(double y, double eta, double shape, double eta_hu,
                            double* deta, double* dshape, double* deta_hu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dshape != nullptr) *dshape = 0.0;
    return bernoulli_logit_lpdf(1.0, eta_hu, deta_hu);
  }
  double lp_hu = bernoulli_logit_lpdf(0.0, eta_hu, deta_hu);
  double lp_g = gamma_log_lpdf(y, eta, shape, deta, dshape);
  return lp_hu + lp_g;
}

// ---- 4. hurdle_lognormal(identity) -----------------------------------------
__host__ __device__ __forceinline__ double
hurdle_lognormal_id_lpdf(double y, double eta, double sigma, double hu,
                         double* deta, double* dsigma, double* dhu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return bernoulli_lpdf(1.0, hu, dhu);
  }
  double lp_hu = bernoulli_lpdf(0.0, hu, dhu);
  double lp_ln = lognormal_id_lpdf(y, eta, sigma, deta, dsigma);
  return lp_hu + lp_ln;
}

__host__ __device__ __forceinline__ double
hurdle_lognormal_id_logit_lpdf(double y, double eta, double sigma, double eta_hu,
                               double* deta, double* dsigma, double* deta_hu) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return bernoulli_logit_lpdf(1.0, eta_hu, deta_hu);
  }
  double lp_hu = bernoulli_logit_lpdf(0.0, eta_hu, deta_hu);
  double lp_ln = lognormal_id_lpdf(y, eta, sigma, deta, dsigma);
  return lp_hu + lp_ln;
}

// ---- 5. zero_inflated_poisson(log) -----------------------------------------
__host__ __device__ __forceinline__ double
zero_inflated_poisson_log_lpdf(double y, double eta, double zi,
                               double* deta, double* dzi) {
  if (y == 0.0) {
    double d1 = 0.0, d0 = 0.0, de0 = 0.0;
    const double lp1 = bernoulli_lpdf(1.0, zi, &d1);
    const double lp0 = bernoulli_lpdf(0.0, zi, &d0);
    const double lp_p0 = poisson_log_lpdf(0.0, eta, &de0);
    double wa = 0.0, wb = 0.0;
    const double lp = lse2_weights(lp1, lp0 + lp_p0, &wa, &wb);
    if (deta != nullptr) *deta = wb * de0;
    if (dzi != nullptr) *dzi = wa * d1 + wb * d0;
    return lp;
  }
  double lp_zi = bernoulli_lpdf(0.0, zi, dzi);
  double lp_p = poisson_log_lpdf(y, eta, deta);
  return lp_zi + lp_p;
}

__host__ __device__ __forceinline__ double
zero_inflated_poisson_log_logit_lpdf(double y, double eta, double eta_zi,
                                     double* deta, double* deta_zi) {
  if (y == 0.0) {
    double d1 = 0.0, d0 = 0.0, de0 = 0.0;
    const double lp1 = bernoulli_logit_lpdf(1.0, eta_zi, &d1);
    const double lp0 = bernoulli_logit_lpdf(0.0, eta_zi, &d0);
    const double lp_p0 = poisson_log_lpdf(0.0, eta, &de0);
    double wa = 0.0, wb = 0.0;
    const double lp = lse2_weights(lp1, lp0 + lp_p0, &wa, &wb);
    if (deta != nullptr) *deta = wb * de0;
    if (deta_zi != nullptr) *deta_zi = wa * d1 + wb * d0;
    return lp;
  }
  double lp_zi = bernoulli_logit_lpdf(0.0, eta_zi, deta_zi);
  double lp_p = poisson_log_lpdf(y, eta, deta);
  return lp_zi + lp_p;
}

// ---- 6. zero_inflated_negbinomial(log) -------------------------------------
__host__ __device__ __forceinline__ double
zero_inflated_negbinomial_log_lpdf(double y, double eta, double phi, double zi,
                                   double* deta, double* dphi, double* dzi) {
  if (y == 0.0) {
    double d1 = 0.0, d0 = 0.0, de0 = 0.0, dp0 = 0.0;
    const double lp1 = bernoulli_lpdf(1.0, zi, &d1);
    const double lp0 = bernoulli_lpdf(0.0, zi, &d0);
    const double lp_nb0 = negbinomial_log_lpdf(0.0, eta, phi, &de0, &dp0);
    double wa = 0.0, wb = 0.0;
    const double lp = lse2_weights(lp1, lp0 + lp_nb0, &wa, &wb);
    if (deta != nullptr) *deta = wb * de0;
    if (dphi != nullptr) *dphi = wb * dp0;
    if (dzi != nullptr) *dzi = wa * d1 + wb * d0;
    return lp;
  }
  double lp_zi = bernoulli_lpdf(0.0, zi, dzi);
  double lp_nb = negbinomial_log_lpdf(y, eta, phi, deta, dphi);
  return lp_zi + lp_nb;
}

__host__ __device__ __forceinline__ double
zero_inflated_negbinomial_log_logit_lpdf(double y, double eta, double phi,
                                         double eta_zi, double* deta,
                                         double* dphi, double* deta_zi) {
  if (y == 0.0) {
    double d1 = 0.0, d0 = 0.0, de0 = 0.0, dp0 = 0.0;
    const double lp1 = bernoulli_logit_lpdf(1.0, eta_zi, &d1);
    const double lp0 = bernoulli_logit_lpdf(0.0, eta_zi, &d0);
    const double lp_nb0 = negbinomial_log_lpdf(0.0, eta, phi, &de0, &dp0);
    double wa = 0.0, wb = 0.0;
    const double lp = lse2_weights(lp1, lp0 + lp_nb0, &wa, &wb);
    if (deta != nullptr) *deta = wb * de0;
    if (dphi != nullptr) *dphi = wb * dp0;
    if (deta_zi != nullptr) *deta_zi = wa * d1 + wb * d0;
    return lp;
  }
  double lp_zi = bernoulli_logit_lpdf(0.0, eta_zi, deta_zi);
  double lp_nb = negbinomial_log_lpdf(y, eta, phi, deta, dphi);
  return lp_zi + lp_nb;
}

// ---- 7. zero_inflated_beta(logit) ------------------------------------------
__host__ __device__ __forceinline__ double
zero_inflated_beta_logit_lpdf(double y, double eta, double phi, double zi,
                              double* deta, double* dphi, double* dzi) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dphi != nullptr) *dphi = 0.0;
    return bernoulli_lpdf(1.0, zi, dzi);
  }
  double lp_zi = bernoulli_lpdf(0.0, zi, dzi);
  double lp_b = beta_logit_lpdf(y, eta, phi, deta, dphi);
  return lp_zi + lp_b;
}

__host__ __device__ __forceinline__ double
zero_inflated_beta_logit_logit_lpdf(double y, double eta, double phi,
                                    double eta_zi, double* deta,
                                    double* dphi, double* deta_zi) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dphi != nullptr) *dphi = 0.0;
    return bernoulli_logit_lpdf(1.0, eta_zi, deta_zi);
  }
  double lp_zi = bernoulli_logit_lpdf(0.0, eta_zi, deta_zi);
  double lp_b = beta_logit_lpdf(y, eta, phi, deta, dphi);
  return lp_zi + lp_b;
}

// ---- 8. zero_one_inflated_beta(logit) --------------------------------------
// Exact mirror of brms zero_one_inflated_beta_lpdf(y | mu, phi, zoi, coi):
//   y == 0: bernoulli_lpmf(1 | zoi) + bernoulli_lpmf(0 | coi)
//   y == 1: bernoulli_lpmf(1 | zoi) + bernoulli_lpmf(1 | coi)
//   else:   bernoulli_lpmf(0 | zoi) + beta_lpdf(y | mu*phi, (1-mu)*phi)
__host__ __device__ __forceinline__ double
zero_one_inflated_beta_logit_lpdf(double y, double eta, double phi,
                                  double zoi, double coi,
                                  double* deta, double* dphi,
                                  double* dzoi, double* dcoi) {
  if (y == 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dphi != nullptr) *dphi = 0.0;
    return bernoulli_lpdf(1.0, zoi, dzoi) + bernoulli_lpdf(0.0, coi, dcoi);
  }
  if (y == 1.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dphi != nullptr) *dphi = 0.0;
    return bernoulli_lpdf(1.0, zoi, dzoi) + bernoulli_lpdf(1.0, coi, dcoi);
  }
  if (dcoi != nullptr) *dcoi = 0.0;
  double lp_zoi = bernoulli_lpdf(0.0, zoi, dzoi);
  double lp_b = beta_logit_lpdf(y, eta, phi, deta, dphi);
  return lp_zoi + lp_b;
}

}  // namespace zihurdle
}  // namespace brmscuda

#endif  // BRMSCUDA_ZIHURDLE_HPP_
