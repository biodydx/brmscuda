// ============================================================================
// brmscuda_families.cuh — Tier A family log-densities (Item 9).
//
// Shared __host__ __device__ likelihoods + exact partials w.r.t. the linear
// predictor `eta` and family global dispersion/shape parameters. Included ONLY
// by generated models whose family is in Item 9, so all earlier models'
// generated .cuh stays byte-identical.
//
// Every formula mirrors Stan Math (CmdStan 2.38 prim/prob/*_lpdf.hpp) and
// brms 2.23.0 stancode() parameterizations exactly.
// ============================================================================

#ifndef BRMSCUDA_FAMILIES_HPP_
#define BRMSCUDA_FAMILIES_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace families {

using namespace brmscuda::engine;

static constexpr double kLogSqrtPi = 0.57236494292470008707;          // 0.5*log(pi)
static constexpr double kSqrtTwoOverSqrtPi = 0.79788456080286535588;  // sqrt(2/pi)

// exponential(log): brms emits mu = exp(eta); exponential_lpdf(Y | inv(mu)).
// rate = exp(-eta), log(rate) = -eta.
// ll = -eta - y * exp(-eta);  d/deta = -1 + y * exp(-eta).
__host__ __device__ __forceinline__ double
exponential_log_lpdf(double y, double eta, double* deta) {
  const double rate = exp(-eta);
  const double lp = -eta - rate * y;
  if (deta != nullptr) *deta = -1.0 + rate * y;
  return lp;
}

// geometric(log): brms emits neg_binomial_2_log_lpmf(Y | eta, 1).
// With phi = 1: log(phi) = 0, binom_coeff(y, y) = 0,
// ll = y * eta - (y + 1) * log1p_exp(eta);
// d/deta = y - (y + 1) * inv_logit(eta).
__host__ __device__ __forceinline__ double
geometric_log_lpdf(double y, double eta, double* deta) {
  const double l1pe = log1p_exp(eta);
  const double lp = y * eta - (y + 1.0) * l1pe;
  if (deta != nullptr) *deta = y - (y + 1.0) * inv_logit(eta);
  return lp;
}

// lognormal(identity): brms emits lognormal_lpdf(Y | eta, sigma).
// ll = -0.5 * ((log(y) - eta)/sigma)^2 - log(sigma) - 0.5*log(2*pi) - log(y).
__host__ __device__ __forceinline__ double
lognormal_id_lpdf(double y, double eta, double sigma,
                  double* deta, double* dsigma) {
  const double log_y = log(y);
  const double z = (log_y - eta) / sigma;
  const double lp = -0.5 * z * z - log(sigma) - 0.5 * kLog2Pi - log_y;
  if (deta != nullptr) *deta = z / sigma;
  if (dsigma != nullptr) *dsigma = (z * z - 1.0) / sigma;
  return lp;
}

// weibull(log): brms emits mu = exp(eta);
// weibull_lpdf(Y | shape, mu / tgamma(1 + 1/shape)).
// log_s = eta - lgamma(1 + 1/shape); u = shape * (log(y) - log_s); eu = exp(u).
__host__ __device__ __forceinline__ double
weibull_log_lpdf(double y, double eta, double shape,
                 double* deta, double* dshape) {
  const double inv_a = 1.0 / shape;
  const double lg1 = eng_lgamma(1.0 + inv_a);
  const double log_y = log(y);
  const double diff = log_y - eta + lg1;
  const double u = shape * diff;
  const double eu = exp(u);
  const double lp = log(shape) + u - log_y - eu;
  if (deta != nullptr) *deta = shape * (eu - 1.0);
  if (dshape != nullptr) {
    const double dg1 = eng_digamma(1.0 + inv_a);
    *dshape = inv_a + (1.0 - eu) * (diff - dg1 * inv_a);
  }
  return lp;
}

// negbinomial(log): brms emits neg_binomial_2_log_glm_lpmf(Y | Xc, I, b, shape).
// Exact scalar equivalent of Stan Math neg_binomial_2_log_lpmf(y | eta, phi).
__host__ __device__ __forceinline__ double
negbinomial_log_lpdf(double y, double eta, double phi,
                     double* deta, double* dphi) {
  const double log_phi = log(phi);
  const double d = eta - log_phi;
  const double l1pe = log1p_exp(d);
  const double n_plus_phi = y + phi;
  const double lp = lchoose(n_plus_phi - 1.0, y) + y * eta
                    - phi * l1pe - y * (log_phi + l1pe);
  const double p_eta = inv_logit(d);
  if (deta != nullptr) *deta = y - n_plus_phi * p_eta;
  if (dphi != nullptr) {
    const double p_phi = inv_logit(-d);
    *dphi = p_eta - (y / phi) * p_phi - l1pe
            - (eng_digamma(phi) - eng_digamma(n_plus_phi));
  }
  return lp;
}

// negbinomial2(log): brms emits neg_binomial_2_log_glm_lpmf(..., inv(sigma)).
__host__ __device__ __forceinline__ double
negbinomial2_log_lpdf(double y, double eta, double sigma,
                      double* deta, double* dsigma) {
  const double phi = 1.0 / sigma;
  double dphi = 0.0;
  const double lp = negbinomial_log_lpdf(y, eta, phi, deta,
                                         (dsigma != nullptr) ? &dphi : nullptr);
  if (dsigma != nullptr) *dsigma = -dphi * phi * phi;
  return lp;
}

// beta(logit): brms emits mu = inv_logit(eta);
// beta_lpdf(Y | mu * phi, (1 - mu) * phi).
__host__ __device__ __forceinline__ double
beta_logit_lpdf(double y, double eta, double phi,
                double* deta, double* dphi) {
  const double mu = inv_logit(eta);
  const double om_mu = inv_logit(-eta);
  const double a = mu * phi;
  const double b = om_mu * phi;
  const double log_y = log(y);
  const double log1m_y = log1p(-y);
  const double lp = eng_lgamma(phi) - eng_lgamma(a) - eng_lgamma(b)
                    + (a - 1.0) * log_y + (b - 1.0) * log1m_y;
  if (deta != nullptr || dphi != nullptr) {
    const double da = -eng_digamma(a) + log_y;
    const double db = -eng_digamma(b) + log1m_y;
    if (deta != nullptr) *deta = phi * mu * om_mu * (da - db);
    if (dphi != nullptr) *dphi = eng_digamma(phi) + mu * da + om_mu * db;
  }
  return lp;
}

// student(identity): brms emits student_t_lpdf(Y | nu, eta, sigma).
// Exact scalar port of Stan Math prim/prob/student_t_lpdf.hpp.
__host__ __device__ __forceinline__ double
student_t_lik_lpdf(double y, double eta, double sigma, double nu,
                   double* deta, double* dsigma, double* dnu) {
  const double half_nu = 0.5 * nu;
  const double inv_sigma = 1.0 / sigma;
  const double z = (y - eta) * inv_sigma;
  const double z2 = z * z;
  const double z2_over_nu = z2 / nu;
  const double log1p_val = log1p(z2_over_nu);
  const double lp = eng_lgamma(half_nu + 0.5) - eng_lgamma(half_nu)
                    - kLogSqrtPi - 0.5 * log(nu) - log(sigma)
                    - (half_nu + 0.5) * log1p_val;
  if (deta != nullptr || dsigma != nullptr || dnu != nullptr) {
    const double denom = nu + z2;
    if (deta != nullptr) {
      *deta = (nu + 1.0) * z * inv_sigma / denom;
    }
    const double rep_deriv = (nu + 1.0) * z2 / denom - 1.0;
    if (dsigma != nullptr) {
      *dsigma = rep_deriv * inv_sigma;
    }
    if (dnu != nullptr) {
      *dnu = 0.5 * (eng_digamma(half_nu + 0.5) - eng_digamma(half_nu)
                    - log1p_val + rep_deriv / nu);
    }
  }
  return lp;
}

// skew_normal(identity): brms emits
//   delta = alpha / sqrt(1 + alpha^2);
//   omega = sigma / sqrt(1 - (2/pi) * delta^2);
//   xi    = eta - omega * delta * sqrt(2/pi);
//   target += skew_normal_lpdf(Y | xi, omega, alpha);
// Exact scalar port of Stan Math prim/prob/skew_normal_lpdf.hpp + chain rule
// through brms's mean/sd reparameterization.
__host__ __device__ __forceinline__ double
skew_normal_lik_lpdf(double y, double eta, double sigma, double alpha,
                     double* deta, double* dsigma, double* dalpha) {
  constexpr double c = kSqrtTwoOverSqrtPi;  // sqrt(2 / pi)
  constexpr double c2 = 2.0 / kPi;          // 2 / pi
  const double one_p_a2 = 1.0 + alpha * alpha;
  const double inv_sqrt_1pa2 = 1.0 / sqrt(one_p_a2);
  const double delta = alpha * inv_sqrt_1pa2;
  const double v = 1.0 - c2 * delta * delta;
  const double inv_sqrt_v = 1.0 / sqrt(v);
  const double omega = sigma * inv_sqrt_v;
  const double inv_omega = 1.0 / omega;
  const double xi = eta - c * omega * delta;
  const double z = (y - xi) * inv_omega;
  const double log_erfc_az = log(erfc(-alpha * z * kInvSqrtTwo));
  const double lp = log_erfc_az - 0.5 * kLog2Pi - log(omega) - 0.5 * z * z;
  if (deta != nullptr || dsigma != nullptr || dalpha != nullptr) {
    const double az = alpha * z * kInvSqrtTwo;
    const double deriv_logerf = c * exp(-az * az - log_erfc_az);
    const double dxi = (z - deriv_logerf * alpha) * inv_omega;
    if (deta != nullptr) *deta = dxi;
    if (dsigma != nullptr || dalpha != nullptr) {
      const double domega = ((z - deriv_logerf * alpha) * z - 1.0) * inv_omega;
      if (dsigma != nullptr) {
        *dsigma = inv_sqrt_v * (domega - c * delta * dxi);
      }
      if (dalpha != nullptr) {
        const double ddelta_dalpha = inv_sqrt_1pa2 / one_p_a2;
        const double dalpha_lik = deriv_logerf * z;
        *dalpha = dalpha_lik
                  + (c * omega * ddelta_dalpha / v) * (c * delta * domega - dxi);
      }
    }
  }
  return lp;
}

// gamma(inverse): brms emits mu = inv(eta); gamma_lpdf(Y | shape, shape ./ mu).
// So rate = shape * eta. Domain: eta > 0 (returns -kInf when eta <= 0 to match
// Stan Math gamma_lpdf's check_positive_finite on beta = rate).
__host__ __device__ __forceinline__ double
gamma_inv_lpdf(double y, double eta, double shape,
               double* deta, double* dshape) {
  if (!(eta > 0.0)) {
    if (deta != nullptr) *deta = 0.0;
    if (dshape != nullptr) *dshape = 0.0;
    return -kInf;
  }
  const double rate = shape * eta;
  const double lp = shape * log(rate) - eng_lgamma(shape)
                    + (shape - 1.0) * log(y) - rate * y;
  if (deta != nullptr) *deta = shape * (1.0 / eta - y);
  if (dshape != nullptr) {
    *dshape = log(rate) + 1.0 - eng_digamma(shape) + log(y) - eta * y;
  }
  return lp;
}

// gamma(identity): brms emits mu = eta; gamma_lpdf(Y | shape, shape ./ eta).
// Domain: eta > 0 (returns -kInf when eta <= 0 to match Stan Math domain check).
__host__ __device__ __forceinline__ double
gamma_id_lpdf(double y, double eta, double shape,
              double* deta, double* dshape) {
  if (!(eta > 0.0)) {
    if (deta != nullptr) *deta = 0.0;
    if (dshape != nullptr) *dshape = 0.0;
    return -kInf;
  }
  const double inv_eta = 1.0 / eta;
  const double rate = shape * inv_eta;
  const double lp = shape * log(rate) - eng_lgamma(shape)
                    + (shape - 1.0) * log(y) - rate * y;
  if (deta != nullptr) *deta = shape * (y * inv_eta - 1.0) * inv_eta;
  if (dshape != nullptr) {
    *dshape = log(rate) + 1.0 - eng_digamma(shape) + log(y) - y * inv_eta;
  }
  return lp;
}

// poisson(identity): brms emits target += poisson_lpmf(Y | eta).
// Exact scalar port of Stan Math prim/prob/poisson_lpmf.hpp.
// Domain: eta >= 0 (returns -kInf when eta < 0 or (eta == 0 && y != 0)).
__host__ __device__ __forceinline__ double
poisson_id_lpdf(double y, double eta, double* deta) {
  if (!(eta >= 0.0 && eta < kInf)) {
    if (deta != nullptr) *deta = 0.0;
    return -kInf;
  }
  if (eta == 0.0) {
    if (y != 0.0) {
      if (deta != nullptr) *deta = 0.0;
      return -kInf;
    }
    if (deta != nullptr) *deta = -1.0;
    return 0.0;
  }
  const double lp = (y == 0.0 ? 0.0 : y * log(eta)) - eta - eng_lgamma(y + 1.0);
  if (deta != nullptr) *deta = y / eta - 1.0;
  return lp;
}

// poisson(sqrt): brms emits mu = square(eta); target += poisson_lpmf(Y | mu).
// Exact scalar port of Stan Math poisson_lpmf(y | eta^2).
__host__ __device__ __forceinline__ double
poisson_sqrt_lpdf(double y, double eta, double* deta) {
  const double lambda = eta * eta;
  if (!(lambda >= 0.0 && lambda < kInf)) {
    if (deta != nullptr) *deta = 0.0;
    return -kInf;
  }
  if (lambda == 0.0) {
    if (y != 0.0) {
      if (deta != nullptr) *deta = 0.0;
      return -kInf;
    }
    if (deta != nullptr) *deta = 0.0;
    return 0.0;
  }
  const double lp = (y == 0.0 ? 0.0 : y * log(lambda)) - lambda - eng_lgamma(y + 1.0);
  if (deta != nullptr) *deta = 2.0 * (y / eta - eta);
  return lp;
}

}  // namespace families
}  // namespace brmscuda

#endif  // BRMSCUDA_FAMILIES_HPP_
