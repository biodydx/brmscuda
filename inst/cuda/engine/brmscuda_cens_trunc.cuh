// ============================================================================
// brmscuda_cens_trunc.cuh — Censored (cens()) and truncated (trunc())
// likelihoods (Item 29).
//
// Supports gaussian(identity), lognormal(identity), exponential(log),
// weibull(log), and poisson(log) for:
//   - right censoring  (cens ==  1 -> lccdf(y))
//   - left censoring   (cens == -1 -> lcdf(y))
//   - interval cens    (cens ==  2 -> log_diff_exp(lcdf(rcens), lcdf(y)))
//   - lower / upper / two-sided truncation (trunc(lb=, ub=))
//   - combined cens() + trunc()
//
// Included ONLY by generated models using cens() or trunc(), so all earlier
// models' generated .cuh files remain byte-identical.
// ============================================================================

#ifndef BRMSCUDA_CENS_TRUNC_HPP_
#define BRMSCUDA_CENS_TRUNC_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_families.cuh"

namespace brmscuda {
namespace censtrunc {

using namespace brmscuda::engine;
using namespace brmscuda::families;

// log1m_exp(a) for a < 0: log(1 - exp(a))
__host__ __device__ __forceinline__ double ct_log1m_exp(double a) {
  if (a >= 0.0) return -kInf;
  if (a > -0.69314718055994530942) return log(-expm1(a));
  return log1p(-exp(a));
}

// Standard normal log-CDF log(Phi(z)) and d/d(sd) log(Phi(z)) where
// sd = z / sqrt(2). Mirrors CmdStan 2.38 normal_lcdf.hpp exactly so fp64
// values, gradients, and finite/overflow patterns match Stan to machine eps.
__host__ __device__ __forceinline__ double
std_norm_lcdf(double z, double* dsd_out) {
  const double sd = z * kInvSqrtTwo;
  const double x2 = sd * sd;
  double lp;
  if (sd > 0.0) {
    lp = log1p(-0.5 * erfc(sd));
    if (!eng_isfinite(lp)) lp = 0.0;
  } else if (sd > -20.0) {
    lp = log(erfc(-sd)) - 0.69314718055994530942;
  } else if (10.0 * log(fabs(sd)) < 709.782712893384) {
    const double x4 = x2 * x2;
    const double x6 = x4 * x2;
    const double x8 = x4 * x4;
    const double x10 = x8 * x2;
    const double temp_p =
        0.000658749161529837803157 + 0.0160837851487422766278 / x2 +
        0.125781726111229246204 / x4 + 0.360344899949804439429 / x6 +
        0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
    const double temp_q =
        -0.00233520497626869185443 - 0.0605183413124413191178 / x2 -
        0.527905102951428412248 / x4 - 1.87295284992346047209 / x6 -
        2.56852019228982242072 / x8 - 1.0 / x10;
    constexpr double kInvSqrtPi = 0.56418958354775628695;
    lp = -0.69314718055994530942 + log(kInvSqrtPi + (temp_p / temp_q) / x2)
         - log(-sd) - x2;
  } else {
    lp = -kInf;
  }

  if (dsd_out != nullptr) {
    constexpr double kSqrtPi = 1.77245385090551602730;
    double dncdf_log = 0.0;
    if (sd > 2.9) {
      const double t = 1.0 / (1.0 + 0.3275911 * sd);
      const double t2 = t * t;
      const double t4 = t2 * t2;
      dncdf_log = 1.0 / (kSqrtPi * (exp(x2) - 0.254829592 + 0.284496736 * t
          - 1.421413741 * t2 + 1.453152027 * t2 * t - 1.061405429 * t4));
    } else if (sd > 2.5) {
      const double t = sd - 2.7;
      const double t2 = t * t;
      const double t4 = t2 * t2;
      dncdf_log = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
          - 0.008029540137 * t2 * t + 0.008232190507 * t4
          - 0.005692364250 * t4 * t + 0.002399496363 * t4 * t2;
    } else if (sd > 2.1) {
      const double t = sd - 2.3;
      const double t2 = t * t;
      const double t4 = t2 * t2;
      dncdf_log = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
          - 0.03326906904 * t2 * t + 0.02482478940 * t4
          - 0.009883071924 * t4 * t - 0.0002771362254 * t4 * t2;
    } else if (sd > 1.5) {
      const double t = sd - 1.85;
      const double t2 = t * t;
      const double t4 = t2 * t2;
      dncdf_log = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
          - 0.09274533184 * t2 * t + 0.03543327418 * t4
          + 0.005644855518 * t4 * t - 0.01111434424 * t4 * t2;
    } else if (sd > 0.8) {
      const double t = sd - 1.15;
      const double t2 = t * t;
      const double t4 = t2 * t2;
      dncdf_log = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
          - 0.09748053605 * t2 * t - 0.04347986191 * t4
          + 0.02182506378 * t4 * t + 0.01074751427 * t4 * t2;
    } else if (sd > 0.1) {
      const double t = sd - 0.45;
      const double t2 = t * t;
      const double t4 = t2 * t2;
      dncdf_log = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
          + 0.04700850676 * t2 * t - 0.03478651979 * t4
          - 0.01772675404 * t4 * t + 0.0006577254811 * t4 * t2;
    } else if (10.0 * log(fabs(sd)) < 709.782712893384) {
      const double t = 1.0 / (1.0 - 0.3275911 * sd);
      const double t2 = t * t;
      const double t4 = t2 * t2;
      dncdf_log = 2.0 / (kSqrtPi * (0.254829592 * t - 0.284496736 * t2
          + 1.421413741 * t2 * t - 1.453152027 * t4 + 1.061405429 * t4 * t));
      if (sd < -29.0) {
        dncdf_log += 0.0015065154280332 * x2 - 0.3993154819705530 * sd
            - 4.2919418242931700;
      } else if (sd < -17.0) {
        dncdf_log += 0.0001263257217272 * x2 * sd + 0.0123586859488623 * x2
            - 0.0860505264736028 * sd - 1.252783383752970;
      } else if (sd < -7.0) {
        dncdf_log += 0.000471585349920831 * x2 * sd + 0.0296839305424034 * x2
            + 0.207402143352332 * sd + 0.425316974683324;
      } else if (sd < -3.9) {
        dncdf_log += -0.0006972280656443 * x2 * sd + 0.0068218494628567 * x2
            + 0.0585761964460277 * sd + 0.1034397670201370;
      } else if (sd < -2.1) {
        dncdf_log += -0.0018742199480885 * x2 * sd - 0.0097119598291202 * x2
            - 0.0170137970924080 * sd - 0.0100428567412041;
      }
    } else {
      dncdf_log = kInf;
    }
    *dsd_out = dncdf_log;
  }
  return lp;
}

// ---- Gaussian(identity) lcdf / lccdf ---------------------------------------
__host__ __device__ __forceinline__ double
ct_normal_lcdf(double y, double mu, double sigma, double* dmu, double* dsigma) {
  if (!(sigma > 0.0 && sigma < kInf)) {
    if (dmu != nullptr) *dmu = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return -kInf;
  }
  const double inv_s = 1.0 / sigma;
  const double z = (y - mu) * inv_s;
  double dsd = 0.0;
  const double lp = std_norm_lcdf(z, &dsd);
  const double gz = dsd * kInvSqrtTwo;
  if (dmu != nullptr) *dmu = -gz * inv_s;
  if (dsigma != nullptr) *dsigma = -gz * z * inv_s;
  return lp;
}

// Mirrors CmdStan 2.38 normal_lccdf.hpp (including 1.0 - erf(sd) and z > 8.25 -> -Inf).
__host__ __device__ __forceinline__ double
ct_normal_lccdf(double y, double mu, double sigma, double* dmu, double* dsigma) {
  if (!(sigma > 0.0 && sigma < kInf)) {
    if (dmu != nullptr) *dmu = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return -kInf;
  }
  const double inv_s = 1.0 / sigma;
  const double z = (y - mu) * inv_s;
  const double sd = z * kInvSqrtTwo;
  double one_m_erf;
  if (sd < -37.5 * kInvSqrtTwo) {
    one_m_erf = 2.0;
  } else if (sd < -5.0 * kInvSqrtTwo) {
    one_m_erf = 2.0 - erfc(-sd);
  } else if (sd > 8.25 * kInvSqrtTwo) {
    if (dmu != nullptr) *dmu = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return -kInf;
  } else {
#ifdef __CUDA_ARCH__
    // CUDA erf(sd) has ~2 ULP error near 1.0 which amplifies in 1.0 - erf(sd)
    // near z = 8.2; compute the exact nearest-rounded erf(sd) via 1.0 - erfc(sd)
    // using IEEE round-to-nearest intrinsic so GPU matches glibc 1.0 - erf(sd).
    one_m_erf = (sd > 0.5)
        ? __dsub_rn(1.0, __dsub_rn(1.0, erfc(sd)))
        : (1.0 - erf(sd));
#else
    one_m_erf = 1.0 - erf(sd);
#endif
  }
  const double lp = -0.69314718055994530942 + log(one_m_erf);
  constexpr double kSqrtTwoOverSqrtPi = 0.79788456080286535588;
  const double rep_deriv_div_sigma =
      kSqrtTwoOverSqrtPi * exp(-sd * sd) / one_m_erf * inv_s;
  if (dmu != nullptr) *dmu = rep_deriv_div_sigma;
  if (dsigma != nullptr) *dsigma = rep_deriv_div_sigma * z;
  return lp;
}

// ---- Lognormal(identity) lcdf / lccdf (mirrors Stan lognormal_l[c]cdf.hpp) -
__host__ __device__ __forceinline__ double
ct_lognormal_lcdf(double y, double mu, double sigma, double* dmu, double* dsigma) {
  if (y <= 0.0 || !(sigma > 0.0 && sigma < kInf)) {
    if (dmu != nullptr) *dmu = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return -kInf;
  }
  const double inv_s = 1.0 / sigma;
  const double z = (log(y) - mu) * inv_s;
  const double sd = z * kInvSqrtTwo;
  const double erfc_calc = erfc(-sd);
  const double lp = -0.69314718055994530942 + log(erfc_calc);
  constexpr double kSqrtTwoOverSqrtPi = 0.79788456080286535588;
  const double rep_deriv = -kSqrtTwoOverSqrtPi * exp(-sd * sd) / (sigma * erfc_calc);
  if (dmu != nullptr) *dmu = rep_deriv;
  if (dsigma != nullptr) *dsigma = rep_deriv * z;
  return lp;
}

__host__ __device__ __forceinline__ double
ct_lognormal_lccdf(double y, double mu, double sigma, double* dmu, double* dsigma) {
  if (y <= 0.0) {
    if (dmu != nullptr) *dmu = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return 0.0;
  }
  if (!(sigma > 0.0 && sigma < kInf)) {
    if (dmu != nullptr) *dmu = 0.0;
    if (dsigma != nullptr) *dsigma = 0.0;
    return -kInf;
  }
  const double inv_s = 1.0 / sigma;
  const double z = (log(y) - mu) * inv_s;
  const double sd = z * kInvSqrtTwo;
  const double erfc_calc = erfc(sd);
  const double lp = -0.69314718055994530942 + log(erfc_calc);
  constexpr double kSqrtTwoOverSqrtPi = 0.79788456080286535588;
  const double rep_deriv = kSqrtTwoOverSqrtPi * exp(-sd * sd) / (sigma * erfc_calc);
  if (dmu != nullptr) *dmu = rep_deriv;
  if (dsigma != nullptr) *dsigma = rep_deriv * z;
  return lp;
}

// ---- Exponential(log) lcdf / lccdf -----------------------------------------
// rate = exp(-eta)
__host__ __device__ __forceinline__ double
ct_exponential_lccdf(double y, double eta, double* deta) {
  if (y <= 0.0) {
    if (deta != nullptr) *deta = 0.0;
    return 0.0;
  }
  const double ry = y * exp(-eta);
  if (deta != nullptr) *deta = ry;
  return -ry;
}

__host__ __device__ __forceinline__ double
ct_exponential_lcdf(double y, double eta, double* deta) {
  if (y <= 0.0) {
    if (deta != nullptr) *deta = 0.0;
    return -kInf;
  }
  const double ry = y * exp(-eta);
  const double lp = ct_log1m_exp(-ry);
  if (deta != nullptr) {
    *deta = (ry > 50.0) ? (-ry * exp(-ry)) : (-ry / expm1(ry));
  }
  return lp;
}

// ---- Weibull(log) lcdf / lccdf ---------------------------------------------
// scale = exp(eta) / tgamma(1 + 1/shape); u = shape*(log(y) - eta + lgamma(1 + 1/shape))
__host__ __device__ __forceinline__ double
ct_weibull_lccdf(double y, double eta, double shape, double* deta, double* dshape) {
  if (y <= 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dshape != nullptr) *dshape = 0.0;
    return 0.0;
  }
  const double inv_a = 1.0 / shape;
  const double lg1 = eng_lgamma(1.0 + inv_a);
  const double diff = log(y) - eta + lg1;
  const double eu = exp(shape * diff);
  if (deta != nullptr) *deta = shape * eu;
  if (dshape != nullptr) {
    const double dg1 = eng_digamma(1.0 + inv_a);
    *dshape = -eu * (diff - dg1 * inv_a);
  }
  return -eu;
}

__host__ __device__ __forceinline__ double
ct_weibull_lcdf(double y, double eta, double shape, double* deta, double* dshape) {
  if (y <= 0.0) {
    if (deta != nullptr) *deta = 0.0;
    if (dshape != nullptr) *dshape = 0.0;
    return -kInf;
  }
  const double inv_a = 1.0 / shape;
  const double lg1 = eng_lgamma(1.0 + inv_a);
  const double diff = log(y) - eta + lg1;
  const double eu = exp(shape * diff);
  const double lp = ct_log1m_exp(-eu);
  const double du = (eu > 50.0) ? (eu * exp(-eu)) : (eu / expm1(eu));
  if (deta != nullptr) *deta = -shape * du;
  if (dshape != nullptr) {
    const double dg1 = eng_digamma(1.0 + inv_a);
    *dshape = du * (diff - dg1 * inv_a);
  }
  return lp;
}

// ---- Regularized incomplete gamma log P(a, x) and log Q(a, x) --------------
// Used for exact poisson_lcdf(k | lambda) = log Q(k+1, lambda) and
// poisson_lccdf(k | lambda) = log P(k+1, lambda).
__host__ __device__ __forceinline__ void
reg_gamma_log_pq(double a, double x, double* log_p, double* log_q) {
  if (x <= 0.0) {
    *log_p = -kInf;
    *log_q = 0.0;
    return;
  }
  const double log_pref = a * log(x) - x - eng_lgamma(a);
  if (x < a + 1.0) {
    // Series for P(a, x): exp(log_pref) * sum_{n>=0} x^n / (a*(a+1)*...*(a+n))
    double term = 1.0 / a;
    double sum = term;
    for (int n = 1; n <= 400; ++n) {
      term *= x / (a + (double)n);
      sum += term;
      if (fabs(term) <= fabs(sum) * 1e-15) break;
    }
    const double lp = log_pref + log(sum);
    *log_p = lp;
    // Match Stan poisson_lcdf: log(gamma_q(a, x)) rounds gamma_q to 1.0 when P < 1e-16
    const double q_val = 1.0 - exp(lp);
    *log_q = (q_val <= 0.0) ? -kInf : log(q_val);
  } else {
    // Modified Lentz continued fraction for Q(a, x)
    constexpr double kTiny = 1e-30;
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 400; ++i) {
      const double an = -(double)i * ((double)i - a);
      b += 2.0;
      d = an * d + b;
      if (fabs(d) < kTiny) d = kTiny;
      c = b + an / c;
      if (fabs(c) < kTiny) c = kTiny;
      d = 1.0 / d;
      const double del = d * c;
      h *= del;
      if (fabs(del - 1.0) < 1e-15) break;
    }
    const double lq = log_pref + log(h);
    // Match Stan log(boost::math::gamma_q(a, x)): underflows to 0.0 -> -Inf
    // when gamma_q < DBL_MIN (lq < -708.3964).
    const double q_val = exp(lq);
    *log_q = (q_val <= 0.0) ? -kInf : lq;
    *log_p = (q_val <= 0.0) ? 0.0 : ct_log1m_exp(lq);
  }
}

__host__ __device__ __forceinline__ double
ct_poisson_lcdf(double y, double eta, double* deta) {
  if (y < 0.0) {
    if (deta != nullptr) *deta = 0.0;
    return -kInf;
  }
  const double k = floor(y);
  const double lam = exp(eta);
  double lp = 0.0, lq = 0.0;
  reg_gamma_log_pq(k + 1.0, lam, &lp, &lq);
  if (deta != nullptr) {
    const double lpmf_k = k * eta - lam - eng_lgamma(k + 1.0);
    *deta = -lam * exp(lpmf_k - lq);
  }
  return lq;
}

__host__ __device__ __forceinline__ double
ct_poisson_lccdf(double y, double eta, double* deta) {
  if (y < 0.0) {
    if (deta != nullptr) *deta = 0.0;
    return 0.0;
  }
  const double k = floor(y);
  const double lam = exp(eta);
  double lp = 0.0, lq = 0.0;
  reg_gamma_log_pq(k + 1.0, lam, &lp, &lq);
  if (deta != nullptr) {
    const double lpmf_k = k * eta - lam - eng_lgamma(k + 1.0);
    *deta = lam * exp(lpmf_k - lp);
  }
  return lp;
}

// ---- Generic dispatch for lpdf / lcdf / lccdf ------------------------------
__host__ __device__ __forceinline__ double
ct_eval_mode(int fam, int mode, double y, double eta, double x_g,
             double* deta, double* dg) {
  // mode: 0 = lpdf, 1 = lccdf, -1 = lcdf
  if (dg != nullptr) *dg = 0.0;
  switch (fam) {
    case 2:  // gaussian(identity)
      if (mode == 0) return normal_lpdf(y, eta, x_g, deta, dg);
      if (mode == 1) return ct_normal_lccdf(y, eta, x_g, deta, dg);
      return ct_normal_lcdf(y, eta, x_g, deta, dg);
    case 7:  // lognormal(identity)
      if (mode == 0) return lognormal_id_lpdf(y, eta, x_g, deta, dg);
      if (mode == 1) return ct_lognormal_lccdf(y, eta, x_g, deta, dg);
      return ct_lognormal_lcdf(y, eta, x_g, deta, dg);
    case 5:  // exponential(log)
      if (mode == 0) return exponential_log_lpdf(y, eta, deta);
      if (mode == 1) return ct_exponential_lccdf(y, eta, deta);
      return ct_exponential_lcdf(y, eta, deta);
    case 8:  // weibull(log)
      if (mode == 0) return weibull_log_lpdf(y, eta, x_g, deta, dg);
      if (mode == 1) return ct_weibull_lccdf(y, eta, x_g, deta, dg);
      return ct_weibull_lcdf(y, eta, x_g, deta, dg);
    case 3:  // poisson(log)
      if (mode == 0) return poisson_log_lpdf(y, eta, deta);
      if (mode == 1) return ct_poisson_lccdf(y, eta, deta);
      return ct_poisson_lcdf(y, eta, deta);
    default:
      if (deta != nullptr) *deta = 0.0;
      return -kInf;
  }
}

// log_diff_exp(a, b) with exact gradients for a > b
__host__ __device__ __forceinline__ double
ct_log_diff_exp_grad(double a, double b,
                     double da_e, double db_e,
                     double da_g, double db_g,
                     double* out_e, double* out_g) {
  if (a <= b) {
    if (out_e != nullptr) *out_e = 0.0;
    if (out_g != nullptr) *out_g = 0.0;
    return -kInf;
  }
  const double d = b - a;  // < 0
  const double w = exp(d);
  const double ld = a + ct_log1m_exp(d);
  const double inv_1mw = -1.0 / expm1(d);  // = 1 / (1 - exp(d))
  if (out_e != nullptr) *out_e = (da_e - w * db_e) * inv_1mw;
  if (out_g != nullptr) *out_g = (da_g - w * db_g) * inv_1mw;
  return ld;
}

// Full observation likelihood with optional censoring (cens in {-1, 0, 1, 2})
// and optional truncation ([lb, ub], finite or +/-Inf).
__host__ __device__ __forceinline__ double
cens_trunc_lpdf(int fam, bool is_discrete,
                double y, int cens_code, double rcens_y,
                bool has_trunc, double lb, double ub,
                double eta, double x_g,
                double* deta, double* dg) {
  double ll = 0.0, de = 0.0, d_g = 0.0;
  if (cens_code == 0 || cens_code == 1 || cens_code == -1) {
    ll = ct_eval_mode(fam, cens_code, y, eta, x_g, &de, &d_g);
  } else if (cens_code == 2) {
    double de_u = 0.0, dg_u = 0.0, de_l = 0.0, dg_l = 0.0;
    const double lu = ct_eval_mode(fam, -1, rcens_y, eta, x_g, &de_u, &dg_u);
    const double ll_ = ct_eval_mode(fam, -1, y, eta, x_g, &de_l, &dg_l);
    ll = ct_log_diff_exp_grad(lu, ll_, de_u, de_l, dg_u, dg_l, &de, &d_g);
  } else {
    ll = -kInf;
  }

  if (has_trunc && eng_isfinite(ll)) {
    const bool has_lb = eng_isfinite(lb) && (lb > -1e300);
    const bool has_ub = eng_isfinite(ub) && (ub < 1e300);
    const double lb_eff = is_discrete ? (lb - 1.0) : lb;
    if (has_lb && !has_ub) {
      double dt_e = 0.0, dt_g = 0.0;
      const double lt = ct_eval_mode(fam, 1, lb_eff, eta, x_g, &dt_e, &dt_g);
      ll -= lt; de -= dt_e; d_g -= dt_g;
    } else if (!has_lb && has_ub) {
      double dt_e = 0.0, dt_g = 0.0;
      const double lt = ct_eval_mode(fam, -1, ub, eta, x_g, &dt_e, &dt_g);
      ll -= lt; de -= dt_e; d_g -= dt_g;
    } else if (has_lb && has_ub) {
      double de_u = 0.0, dg_u = 0.0, de_l = 0.0, dg_l = 0.0;
      const double lu = ct_eval_mode(fam, -1, ub, eta, x_g, &de_u, &dg_u);
      const double ll_ = ct_eval_mode(fam, -1, lb_eff, eta, x_g, &de_l, &dg_l);
      double dt_e = 0.0, dt_g = 0.0;
      const double lt = ct_log_diff_exp_grad(lu, ll_, de_u, de_l, dg_u, dg_l, &dt_e, &dt_g);
      ll -= lt; de -= dt_e; d_g -= dt_g;
    }
  }
  if (deta != nullptr) *deta = de;
  if (dg != nullptr) *dg = d_g;
  return ll;
}

}  // namespace censtrunc
}  // namespace brmscuda

#endif  // BRMSCUDA_CENS_TRUNC_HPP_
