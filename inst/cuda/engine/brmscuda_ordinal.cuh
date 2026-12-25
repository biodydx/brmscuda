// ============================================================================
// brmscuda_ordinal.cuh — Ordinal families (cumulative, sratio, cratio, acat)
//                        x (logit, probit, cloglog) + ordered[M] + cs() (Item 23)
//
// Included ONLY by ordinal models (keeping non-ordinal model_<hash>.cuh files
// byte-identical).
// ============================================================================

#ifndef BRMSCUDA_ORDINAL_HPP_
#define BRMSCUDA_ORDINAL_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace ordinal {

enum : int {
  ORD_LINK_LOGIT   = 0,
  ORD_LINK_PROBIT  = 1,
  ORD_LINK_CLOGLOG = 2,
  ORD_LINK_PROBIT_APPROX = 3,
  ORD_LINK_CAUCHIT = 4
};

// Exact Stan Math ordered_constrain:
//   x[0] = q[0];  x[k] = x[k-1] + exp(q[k]) for k >= 1;  lp_jac = sum_{k>=1} q[k]
__host__ __device__ __forceinline__ void
ordered_constrain(int M, const double* q, double* x, double* lp_jac_out) {
  x[0] = q[0];
  double lpj = 0.0;
  for (int k = 1; k < M; ++k) {
    x[k] = x[k - 1] + exp(q[k]);
    lpj += q[k];
  }
  *lp_jac_out = lpj;
}

// Reverse-mode adjoint of ordered_constrain (including d(lp_jac)/dq[k] = 1 for k >= 1).
// Given total constrained gradient g_x[0..M-1] = d(prior + lik)/d(x),
// adds d(prior + lik + lp_jac)/d(q) into g_q[0..M-1].
__host__ __device__ __forceinline__ void
ordered_backward_qgrad(int M, const double* q, const double* g_x, double* g_q) {
  double s = 0.0;
  for (int k = M - 1; k >= 1; --k) {
    s += g_x[k];
    g_q[k] += exp(q[k]) * s + 1.0;
  }
  s += g_x[0];
  g_q[0] += s;
}

// Numerically stable log(1 - exp(x)) for x < 0.
__host__ __device__ __forceinline__ double
log1m_exp_safe(double x) {
  if (x >= 0.0) return -engine::kInf;
  if (x > -0.69314718055994530942) {
    return log(-expm1(x));
  }
  return log1p(-exp(x));
}

// Numerically stable std_normal_lcdf(z) and its derivative d/dz = phi(z) / Phi(z).
__host__ __device__ __forceinline__ double
probit_logF(double z, double* dlogF) {
  static constexpr double kInvSqrt2   = 0.70710678118654752440;
  static constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  static constexpr double kHalfLog2Pi = 0.91893853320467274178;
  if (z > -26.0) {
    const double F = 0.5 * erfc(-z * kInvSqrt2);
    const double f = kInvSqrt2Pi * exp(-0.5 * z * z);
    if (dlogF != nullptr) *dlogF = (F > 0.0) ? (f / F) : 0.0;
    return log(F);
  }
  // Asymptotic expansion for z <= -8: Phi(z) = phi(z) / (-z) * (1 - 1/z^2 + 3/z^4 - 15/z^6 + 105/z^8)
  const double inv_z = 1.0 / z;
  const double inv_z2 = inv_z * inv_z;
  const double series = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - 105.0 * inv_z2)));
  const double lF = -0.5 * z * z - kHalfLog2Pi - log(-z) + log(series);
  if (dlogF != nullptr) *dlogF = (-z) / series;
  return lF;
}

__host__ __device__ __forceinline__ double logit_logF(double z, double* dlogF) {
  if (z >= 0.0) {
    const double e = exp(-z);
    if (dlogF != nullptr) *dlogF = e / (1.0 + e);
    return -log1p(e);
  }
  const double e = exp(z);
  if (dlogF != nullptr) *dlogF = 1.0 / (1.0 + e);
  return z - log1p(e);
}
// probit_approx: Phi_approx(z) = inv_logit(0.07056 z^3 + 1.5976 z)
__host__ __device__ __forceinline__ double phi_approx_arg(double z, double* d) {
  if (d != nullptr) *d = 0.21168 * z * z + 1.5976;
  return (0.07056 * z * z + 1.5976) * z;
}
// log of the standard Cauchy cdf, accurate in the left tail
__host__ __device__ __forceinline__ double cauchit_logF(double z, double* dlogF) {
  static constexpr double kInvPi = 0.31830988618379067154;
  const double p = z < 0.0 ? atan(-1.0 / z) * kInvPi : 0.5 + atan(z) * kInvPi;
  if (dlogF != nullptr) *dlogF = kInvPi / ((1.0 + z * z) * p);
  return log(p);
}

__host__ __device__ __forceinline__ double
ord_logF(int link, double z, double* dlogF) {
  if (link == ORD_LINK_CAUCHIT) return cauchit_logF(z, dlogF);
  if (link == ORD_LINK_PROBIT_APPROX) {
    double d = 0.0, g = 0.0;
    const double l = logit_logF(phi_approx_arg(z, &d), &g);
    if (dlogF != nullptr) *dlogF = g * d;
    return l;
  }
  if (link == ORD_LINK_LOGIT) return logit_logF(z, dlogF);
  if (link == ORD_LINK_PROBIT) {
    return probit_logF(z, dlogF);
  }
  // ORD_LINK_CLOGLOG: F(z) = 1 - exp(-exp(z))
  const double ez = exp(z);
  if (ez < 1e-8) {
    // 1 - exp(-ez) = ez * (1 - ez/2 + ez^2/6)
    const double lf = z + log1p(-0.5 * ez + (ez * ez) / 6.0);
    if (dlogF != nullptr) *dlogF = 1.0 - 0.5 * ez + (ez * ez) / 12.0;
    return lf;
  }
  const double lf = log1m_exp_safe(-ez);
  if (dlogF != nullptr) {
    if (ez > 40.0) *dlogF = 0.0;
    else *dlogF = ez / expm1(ez);
  }
  return lf;
}

__host__ __device__ __forceinline__ double
ord_log1mF(int link, double z, double* dlog1mF) {
  if (link == ORD_LINK_CAUCHIT || link == ORD_LINK_PROBIT_APPROX) {  // symmetric
    double d = 0.0;
    const double l1m = ord_logF(link, -z, &d);
    if (dlog1mF != nullptr) *dlog1mF = -d;
    return l1m;
  }
  if (link == ORD_LINK_LOGIT) {
    double l1m;
    if (z >= 0.0) {
      const double e = exp(-z);
      l1m = -z - log1p(e);
      if (dlog1mF != nullptr) *dlog1mF = -1.0 / (1.0 + e);
    } else {
      const double e = exp(z);
      l1m = -log1p(e);
      if (dlog1mF != nullptr) *dlog1mF = -e / (1.0 + e);
    }
    return l1m;
  }
  if (link == ORD_LINK_PROBIT) {
    double d = 0.0;
    const double l1m = probit_logF(-z, &d);
    if (dlog1mF != nullptr) *dlog1mF = -d;
    return l1m;
  }
  // ORD_LINK_CLOGLOG: 1 - F(z) = exp(-exp(z))
  const double ez = exp(z);
  if (dlog1mF != nullptr) *dlog1mF = -ez;
  return -ez;
}

__host__ __device__ __forceinline__ double
ord_log_pdf(int link, double z) {
  static constexpr double kHalfLog2Pi = 0.91893853320467274178;
  if (link == ORD_LINK_LOGIT) {
    const double az = fabs(z);
    return -az - 2.0 * log1p(exp(-az));
  }
  if (link == ORD_LINK_PROBIT) {
    return -0.5 * z * z - kHalfLog2Pi;
  }
  if (link == ORD_LINK_CAUCHIT) return -1.1447298858494001741 - log1p(z * z);
  if (link == ORD_LINK_PROBIT_APPROX) {
    double d = 0.0;
    const double a = fabs(phi_approx_arg(z, &d));
    return -a - 2.0 * log1p(exp(-a)) + log(d);
  }
  // ORD_LINK_CLOGLOG: f(z) = exp(z - exp(z))
  return z - exp(z);
}

// ============================================================================
// 1. cumulative(logit / probit / cloglog), disc = 1
// ============================================================================
__host__ __device__ __forceinline__ double
cumulative_lpmf(int link, int y, double mu, int nthres, const double* thres,
                double* dmu, double* dthres) {
  for (int k = 0; k < nthres; ++k) dthres[k] = 0.0;
  if (link == ORD_LINK_CLOGLOG) {
    // Match brms cumulative_cloglog_lpmf exact inv_cloglog(z) = 1 - exp(-exp(z))
    if (y == 1) {
      const double z1 = thres[0] - mu;
      const double ez1 = exp(z1);
      const double p = 1.0 - exp(-ez1);
      if (!(p > 0.0)) { *dmu = 0.0; return -engine::kInf; }
      const double dz1 = exp(z1 - ez1) / p;
      *dmu = -dz1;
      dthres[0] = dz1;
      return log(p);
    }
    if (y == nthres + 1) {
      const double z0 = thres[nthres - 1] - mu;
      const double ez0 = exp(z0);
      const double p = 1.0 - (1.0 - exp(-ez0));
      if (!(p > 0.0)) { *dmu = 0.0; return -engine::kInf; }
      const double dz0 = -exp(z0 - ez0) / p;
      *dmu = -dz0;
      dthres[nthres - 1] = dz0;
      return log(p);
    }
    const double z1 = thres[y - 1] - mu;
    const double z0 = thres[y - 2] - mu;
    const double ez1 = exp(z1), ez0 = exp(z0);
    const double p = (1.0 - exp(-ez1)) - (1.0 - exp(-ez0));
    if (!(p > 0.0)) { *dmu = 0.0; return -engine::kInf; }
    const double dz1 = exp(z1 - ez1) / p;
    const double dz0 = -exp(z0 - ez0) / p;
    *dmu = -(dz1 + dz0);
    dthres[y - 1] = dz1;
    dthres[y - 2] = dz0;
    return log(p);
  }
  if (y == 1) {
    const double z1 = thres[0] - mu;
    double dz1 = 0.0;
    const double ll = ord_logF(link, z1, &dz1);
    *dmu = -dz1;
    dthres[0] = dz1;
    return ll;
  }
  if (y == nthres + 1) {
    const double z0 = thres[nthres - 1] - mu;
    double dz0 = 0.0;
    const double ll = ord_log1mF(link, z0, &dz0);
    *dmu = -dz0;
    dthres[nthres - 1] = dz0;
    return ll;
  }
  // 2 <= y <= nthres: log(F(z1) - F(z0)) with z1 = thres[y-1] - mu > z0 = thres[y-2] - mu
  const double z1 = thres[y - 1] - mu;
  const double z0 = thres[y - 2] - mu;
  double ll;
  if (link == ORD_LINK_CLOGLOG) {
    // F(z1) - F(z0) = exp(-exp(z0)) - exp(-exp(z1))
    const double a = -exp(z0);
    const double b = -exp(z1);
    ll = a + log1m_exp_safe(b - a);
  } else if (z0 > 0.0) {
    // Right tail: (1 - F(z0)) - (1 - F(z1)) avoids cancellation
    const double a = ord_log1mF(link, z0, nullptr);
    const double b = ord_log1mF(link, z1, nullptr);
    ll = a + log1m_exp_safe(b - a);
  } else {
    const double a = ord_logF(link, z1, nullptr);
    const double b = ord_logF(link, z0, nullptr);
    ll = a + log1m_exp_safe(b - a);
  }
  const double dz1 = exp(ord_log_pdf(link, z1) - ll);
  const double dz0 = -exp(ord_log_pdf(link, z0) - ll);
  *dmu = -(dz1 + dz0);
  dthres[y - 1] = dz1;
  dthres[y - 2] = dz0;
  return ll;
}

// ============================================================================
// 2. sratio(logit / probit / cloglog), disc = 1
//    y = 1..nthres: sum_{k < y-1} log(1 - F(thres[k] - mu)) + log F(thres[y-1] - mu)
//    y = nthres+1:  sum_{k=0..nthres-1} log(1 - F(thres[k] - mu))
// ============================================================================
__host__ __device__ __forceinline__ double
sratio_lpmf(int link, int y, double mu, int nthres, const double* thres,
            double* dmu, double* dthres) {
  for (int k = 0; k < nthres; ++k) dthres[k] = 0.0;
  double ll = 0.0;
  double dm = 0.0;
  const int n_cont = (y <= nthres) ? (y - 1) : nthres;
  for (int k = 0; k < n_cont; ++k) {
    double dz = 0.0;
    ll += ord_log1mF(link, thres[k] - mu, &dz);
    dthres[k] = dz;
    dm -= dz;
  }
  if (y <= nthres) {
    double dz = 0.0;
    ll += ord_logF(link, thres[y - 1] - mu, &dz);
    dthres[y - 1] = dz;
    dm -= dz;
  }
  *dmu = dm;
  return ll;
}

// ============================================================================
// 3. cratio(logit / probit / cloglog), disc = 1
//    y = 1..nthres: sum_{k < y-1} log F(mu - thres[k]) + log(1 - F(mu - thres[y-1]))
//    y = nthres+1:  sum_{k=0..nthres-1} log F(mu - thres[k])
// ============================================================================
__host__ __device__ __forceinline__ double
cratio_lpmf(int link, int y, double mu, int nthres, const double* thres,
            double* dmu, double* dthres) {
  for (int k = 0; k < nthres; ++k) dthres[k] = 0.0;
  double ll = 0.0;
  double dm = 0.0;
  const int n_cont = (y <= nthres) ? (y - 1) : nthres;
  for (int k = 0; k < n_cont; ++k) {
    double dz = 0.0;
    ll += ord_logF(link, mu - thres[k], &dz);
    dthres[k] = -dz;
    dm += dz;
  }
  if (y <= nthres) {
    double dz = 0.0;
    ll += ord_log1mF(link, mu - thres[y - 1], &dz);
    dthres[y - 1] = -dz;
    dm += dz;
  }
  *dmu = dm;
  return ll;
}

// ============================================================================
// 4. acat(logit / probit / cloglog), disc = 1
//    lp_cat[k] = sum_{j < k} logF(z_j) + sum_{j >= k} log1mF(z_j),  z_j = mu - thres[j]
//    ll = lp_cat[y - 1] - log_sum_exp(lp_cat)
// ============================================================================
__host__ __device__ __forceinline__ double
acat_lpmf(int link, int y, double mu, int nthres, const double* thres,
          double* dmu, double* dthres) {
  double lF[64], l1mF[64], dlF[64], dl1mF[64];
  double lp_cat[65];
  if (link == ORD_LINK_LOGIT) {
    // Fast exact form: lp_cat[0] = 0, lp_cat[k] = sum_{j < k} (mu - thres[j])
    lp_cat[0] = 0.0;
    double max_lp = 0.0;
    for (int j = 0; j < nthres; ++j) {
      lp_cat[j + 1] = lp_cat[j] + (mu - thres[j]);
      if (lp_cat[j + 1] > max_lp) max_lp = lp_cat[j + 1];
    }
    double sum_e = 0.0;
    for (int k = 0; k <= nthres; ++k) sum_e += exp(lp_cat[k] - max_lp);
    const double lse = max_lp + log(sum_e);
    const double ll = lp_cat[y - 1] - lse;
    double tail_prob = 0.0;
    double dm = 0.0;
    for (int j = nthres - 1; j >= 0; --j) {
      tail_prob += exp(lp_cat[j + 1] - lse);
      const double dz = ((y - 1 > j) ? 1.0 : 0.0) - tail_prob;
      dthres[j] = -dz;
      dm += dz;
    }
    *dmu = dm;
    return ll;
  }
  if (link == ORD_LINK_CLOGLOG) {
    // Match brms acat_cloglog_lpmf exact inv_cloglog(z) = 1 - exp(-exp(z))
    double q[64], dq[64], p[65];
    for (int j = 0; j < nthres; ++j) {
      const double zj = mu - thres[j];
      const double ez = exp(zj);
      q[j] = 1.0 - exp(-ez);
      dq[j] = exp(zj - ez);
    }
    double sum_p = 0.0;
    for (int k = 0; k <= nthres; ++k) {
      double pk = 1.0;
      for (int kk = 0; kk < k; ++kk) pk *= q[kk];
      for (int kk = k; kk < nthres; ++kk) pk *= (1.0 - q[kk]);
      p[k] = pk;
      sum_p += pk;
    }
    if (!(p[y - 1] > 0.0) || !(sum_p > 0.0)) {
      for (int j = 0; j < nthres; ++j) dthres[j] = 0.0;
      *dmu = 0.0;
      return -engine::kInf;
    }
    double tail_prob = 0.0;
    double dm = 0.0;
    for (int j = nthres - 1; j >= 0; --j) {
      tail_prob += p[j + 1] / sum_p;
      const double w_gt = ((y - 1 > j) ? 1.0 : 0.0) - tail_prob;
      const double qj = q[j];
      const double omq = 1.0 - qj;
      const double dz = (qj > 0.0 && omq > 0.0) ? (w_gt * dq[j] / (qj * omq)) : 0.0;
      dthres[j] = -dz;
      dm += dz;
    }
    *dmu = dm;
    return log(p[y - 1]) - log(sum_p);
  }
  double sum_l1m = 0.0;
  for (int j = 0; j < nthres; ++j) {
    const double zj = mu - thres[j];
    lF[j] = ord_logF(link, zj, &dlF[j]);
    l1mF[j] = ord_log1mF(link, zj, &dl1mF[j]);
    sum_l1m += l1mF[j];
  }
  lp_cat[0] = sum_l1m;
  double max_lp = lp_cat[0];
  for (int j = 0; j < nthres; ++j) {
    lp_cat[j + 1] = lp_cat[j] + (lF[j] - l1mF[j]);
    if (lp_cat[j + 1] > max_lp) max_lp = lp_cat[j + 1];
  }
  double sum_e = 0.0;
  for (int k = 0; k <= nthres; ++k) sum_e += exp(lp_cat[k] - max_lp);
  const double lse = max_lp + log(sum_e);
  const double ll = lp_cat[y - 1] - lse;
  double tail_prob = 0.0;
  double dm = 0.0;
  for (int j = nthres - 1; j >= 0; --j) {
    tail_prob += exp(lp_cat[j + 1] - lse);
    const double w_gt = ((y - 1 > j) ? 1.0 : 0.0) - tail_prob;
    const double dz = w_gt * (dlF[j] - dl1mF[j]);
    dthres[j] = -dz;
    dm += dz;
  }
  *dmu = dm;
  return ll;
}

}  // namespace ordinal
}  // namespace brmscuda

#endif  // BRMSCUDA_ORDINAL_HPP_
