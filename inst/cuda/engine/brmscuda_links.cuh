// ============================================================================
// brmscuda_links.cuh -- non-canonical mu links, plus the families that brms
// supports outside the original engine headers.
//
// canon() maps the linear predictor eta of any brms mean link to the scale a
// family density is written on (identity, log or logit) together with its
// derivative. It returns NaN when mu is outside the family's domain; the
// generated code then rejects the point, as Stan does when a distribution
// argument is invalid.
// ============================================================================

#ifndef BRMSCUDA_LINKS_HPP_
#define BRMSCUDA_LINKS_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_families.cuh"
#include "brmscuda_families_extra.cuh"
#include "brmscuda_zihurdle.cuh"

namespace brmscuda {
namespace links {

using namespace brmscuda::engine;

enum : int {
  L_IDENTITY = 0, L_LOG = 1, L_INVERSE = 2, L_SQRT = 3, L_SOFTPLUS = 4,
  L_SQUAREPLUS = 5, L_INVSQ = 6, L_LOGIT = 7, L_PROBIT = 8,
  L_PROBIT_APPROX = 9, L_CLOGLOG = 10, L_CAUCHIT = 11, L_SOFTIT = 12,
  L_TAN_HALF = 13
};
enum : int { C_IDENTITY = 0, C_LOG = 1, C_LOGIT = 2 };

static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
static constexpr double kPi = 3.14159265358979323846;

__host__ __device__ __forceinline__ double log1p_exp_(double x) {
  return x > 0.0 ? x + log1p(exp(-x)) : log1p(exp(x));
}

// mu = g^{-1}(eta) and dmu/deta, following brms inv_link().
__host__ __device__ __forceinline__ double
inv_link(int link, double eta, double* d) {
  switch (link) {
    case L_LOG: { const double v = exp(eta); *d = v; return v; }
    case L_INVERSE: { const double v = 1.0 / eta; *d = -v * v; return v; }
    case L_SQRT: *d = 2.0 * eta; return eta * eta;
    case L_SOFTPLUS: *d = inv_logit(eta); return log1p_exp_(eta);
    case L_SQUAREPLUS: {
      const double r = sqrt(eta * eta + 4.0);
      // (eta + r) / 2, written without cancellation for negative eta
      const double v = eta >= 0.0 ? 0.5 * (eta + r) : 2.0 / (r - eta);
      *d = v / r;
      return v;
    }
    case L_INVSQ: {
      if (!(eta > 0.0)) { *d = 0.0; return kNaN; }
      const double v = 1.0 / sqrt(eta);
      *d = -0.5 * v / eta;
      return v;
    }
    case L_LOGIT: { const double v = inv_logit(eta); *d = v * (1.0 - v); return v; }
    case L_PROBIT: return link_probit(eta, d);
    case L_PROBIT_APPROX: {
      const double v = inv_logit(0.07056 * eta * eta * eta + 1.5976 * eta);
      *d = v * (1.0 - v) * (0.21168 * eta * eta + 1.5976);
      return v;
    }
    case L_CLOGLOG: return link_cloglog(eta, d);
    case L_CAUCHIT: *d = 1.0 / (kPi * (1.0 + eta * eta)); return atan(eta) / kPi + 0.5;
    case L_SOFTIT: {
      const double y = log1p_exp_(eta);
      const double o = 1.0 / (1.0 + y);
      *d = inv_logit(eta) * o * o;
      return y * o;
    }
    case L_TAN_HALF: *d = 2.0 / (1.0 + eta * eta); return 2.0 * atan(eta);
    default: *d = 1.0; return eta;
  }
}

__host__ __device__ __forceinline__ double
canon(int target, int link, double eta, double* d) {
  // Log-odds in closed form, so that mu near 1 keeps full precision.
  if (target == C_LOGIT) {
    if (link == L_PROBIT_APPROX) {
      *d = 0.21168 * eta * eta + 1.5976;
      return 0.07056 * eta * eta * eta + 1.5976 * eta;
    }
    if (link == L_SOFTIT) {
      const double y = log1p_exp_(eta);
      if (!(y > 0.0)) { *d = 0.0; return kNaN; }
      *d = inv_logit(eta) / y;
      return log(y);
    }
  }
  if (target == C_LOG && link == L_LOGIT) {
    *d = inv_logit(-eta);
    return -log1p_exp_(-eta);
  }
  double dm = 0.0;
  const double mu = inv_link(link, eta, &dm);
  if (target == C_IDENTITY) {
    *d = dm;
    return (mu > -kInf && mu < kInf) ? mu : kNaN;
  }
  if (!(mu > 0.0 && mu < kInf)) { *d = 0.0; return kNaN; }
  if (target == C_LOG) { *d = dm / mu; return log(mu); }
  if (!(mu < 1.0)) { *d = 0.0; return kNaN; }
  *d = dm / (mu * (1.0 - mu));
  return log(mu) - log1p(-mu);
}

// ---- zero inflation ---------------------------------------------------------
// ZL = true: `z` is the logit of the zero-inflation probability.
template <bool ZL>
__host__ __device__ __forceinline__ double zi_lp(double k, double z, double* dz) {
  return ZL ? bernoulli_logit_lpdf(k, z, dz) : bernoulli_lpdf(k, z, dz);
}

// Mixes a count density evaluated at y with a point mass at zero. lp and its
// partials (scaled in place by the component weight) come from the caller.
template <bool ZL>
__host__ __device__ __forceinline__ double
zi_mix(double y, double lp, double z, double* w, double* dz) {
  double d0 = 0.0, d1 = 0.0;
  const double lp0 = zi_lp<ZL>(0.0, z, &d0);
  if (y > 0.0) { *w = 1.0; *dz = d0; return lp0 + lp; }
  const double lp1 = zi_lp<ZL>(1.0, z, &d1);
  double w1 = 0.0, w0 = 0.0;
  const double out = zihurdle::lse2_weights(lp1, lp0 + lp, &w1, &w0);
  *w = w0;
  *dz = w1 * d1 + w0 * d0;
  return out;
}

template <bool ZL>
__host__ __device__ __forceinline__ double
zi_binomial_lpmf(double y, double n, double eta, double z, double* deta, double* dz) {
  double w = 0.0;
  const double lp = binomial_logit_lpdf(y, n, eta, deta);
  const double out = zi_mix<ZL>(y, lp, z, &w, dz);
  *deta *= w;
  return out;
}

template <bool ZL>
__host__ __device__ __forceinline__ double
zi_beta_binomial_lpmf(double y, double n, double eta, double phi, double z,
                      double* deta, double* dphi, double* dz) {
  double w = 0.0;
  const double lp = families_extra::beta_binomial_logit_lpmf(y, n, eta, phi, deta, dphi);
  const double out = zi_mix<ZL>(y, lp, z, &w, dz);
  *deta *= w;
  *dphi *= w;
  return out;
}

template <bool ZL>
__host__ __device__ __forceinline__ double
zi_asym_laplace_lpdf(double y, double mu, double sigma, double q, double z,
                     double* dmu, double* dsigma, double* dq, double* dz) {
  *dmu = 0.0; *dsigma = 0.0; *dq = 0.0;
  if (y == 0.0) return zi_lp<ZL>(1.0, z, dz);
  const double lp0 = zi_lp<ZL>(0.0, z, dz);
  return lp0 + families_extra::asym_laplace_id_lpdf(y, mu, sigma, q, dmu, dsigma, dq);
}

// ---- shifted_lognormal: lognormal_lpdf(y - ndt | mu, sigma) -----------------
__host__ __device__ __forceinline__ double
shifted_lognormal_lpdf(double y, double mu, double sigma, double ndt,
                       double* dmu, double* dsigma, double* dndt) {
  const double t = y - ndt;
  *dmu = 0.0; *dsigma = 0.0; *dndt = 0.0;
  if (!(t > 0.0) || !(sigma > 0.0 && sigma < kInf)) return -kInf;
  const double lp = families::lognormal_id_lpdf(t, mu, sigma, dmu, dsigma);
  // d/dt = -(1 + (log t - mu) / sigma^2) / t and dt/dndt = -1; the lognormal
  // score in mu is (log t - mu) / sigma^2.
  *dndt = (1.0 + *dmu) / t;
  return lp;
}

// ---- von_mises --------------------------------------------------------------
// log I0(k) and I1(k) / I0(k): power series up to 20, asymptotic series above.
__host__ __device__ __forceinline__ double log_i0(double k, double* ratio) {
  if (k <= 20.0) {
    const double q = 0.25 * k * k;
    double t0 = 1.0, s0 = 1.0, t1 = 1.0, s1 = 1.0;
    for (int m = 1; m < 80; ++m) {
      t0 *= q / ((double)m * m);
      t1 *= q / ((double)m * (m + 1.0));
      s0 += t0;
      s1 += t1;
      if (t0 < 1e-17 * s0) break;
    }
    *ratio = 0.5 * k * s1 / s0;
    return log(s0);
  }
  double t0 = 1.0, s0 = 1.0, t1 = 1.0, s1 = 1.0;
  const double e = 1.0 / (8.0 * k);
  for (int m = 1; m <= 24; ++m) {
    const double o = 2.0 * m - 1.0;
    t0 *= o * o * e / m;
    t1 *= -(4.0 - o * o) * e / m;
    s0 += t0;
    s1 += t1;
    if (fabs(t0) < 1e-17) break;
  }
  *ratio = s1 / s0;
  return k - 0.5 * log(2.0 * kPi * k) + log(s0);
}

__host__ __device__ __forceinline__ double
von_mises_lpdf(double y, double mu, double kappa, double* dmu, double* dkappa) {
  *dmu = 0.0; *dkappa = 0.0;
  if (!(kappa > 0.0 && kappa < kInf)) return -kInf;
  double r = 0.0;
  const double li0 = log_i0(kappa, &r);
  const double c = cos(y - mu);
  *dmu = kappa * sin(y - mu);
  *dkappa = c - r;
  return kappa * c - log(2.0 * kPi) - li0;
}

// ---- discrete_weibull: log(mu^(y^shape) - mu^((y + 1)^shape)) ---------------
// lmu = log(mu) < 0.
__host__ __device__ __forceinline__ double
discrete_weibull_lpmf(double y, double lmu, double shape, double* dlmu, double* dshape) {
  *dlmu = 0.0; *dshape = 0.0;
  if (!(lmu < 0.0) || !(shape > 0.0 && shape < kInf)) return -kInf;
  const double a = y > 0.0 ? pow(y, shape) : 0.0;
  const double b = pow(y + 1.0, shape);
  const double da = y > 0.0 ? a * log(y) : 0.0;
  const double db = b * log1p(y);
  const double u = (a - b) * lmu;  // > 0
  if (!(u > 0.0 && b < kInf)) return -kInf;
  const double g = 1.0 / expm1(u);  // d/du log(1 - exp(-u))
  *dlmu = a + (a - b) * g;
  *dshape = da * lmu + (da - db) * lmu * g;
  return a * lmu + zihurdle::eng_log1m_exp(-u);
}

}  // namespace links
}  // namespace brmscuda

#endif  // BRMSCUDA_LINKS_HPP_
