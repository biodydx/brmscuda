// ============================================================================
// brmscuda_re_cor.cuh — General K x K correlated random effects (K <= 8) and
// cross-formula / cross-dpar (1 | ID | g) support (Item 32).
//
// Exact port of Stan Math 2.38 cholesky_corr_constrain.hpp and
// lkj_corr_cholesky_lpdf.hpp with singularity-free reverse-mode adjoint.
//
// Included ONLY by generated models with general correlated RE (M_t >= 3 or
// multiple correlated RE terms) or cross-dpar RE, keeping all earlier models'
// generated .cuh files byte-identical.
// ============================================================================

#ifndef BRMSCUDA_RE_COR_HPP_
#define BRMSCUDA_RE_COR_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_re.cuh"

namespace brmscuda {
namespace recor {

using namespace brmscuda::engine;

// General K x K Stan Math do_lkj_constant(eta, K) (lkj_corr_lpdf.hpp).
__host__ __device__ __forceinline__ double
do_lkj_constant_K(double eta, int K) {
  const int Km1 = K - 1;
  if (eta == 1.0) {
    double c = 0.0;
    const int nden = Km1 / 2;
    for (int k = 1; k <= nden; ++k) c -= eng_lgamma(2.0 * (double)k);
    if ((K & 1) == 1) {
      c -= 0.25 * (double)(K * K - 1) * log(kPi);
      c += 0.25 * (double)(Km1 * Km1) * 0.69314718055994530942;
      c += (double)Km1 * eng_lgamma(0.5 * (double)(K + 1));
    } else {
      c -= 0.25 * (double)(K * (K - 2)) * log(kPi);
      c -= 0.25 * (double)(3 * K * K - 4 * K) * 0.69314718055994530942;
      c -= (double)K * eng_lgamma(0.5 * (double)K);
      c += (double)Km1 * eng_lgamma((double)K);
    }
    return c;
  }
  double c = (double)Km1 * eng_lgamma(eta + 0.5 * (double)Km1);
  for (int k = 1; k <= Km1; ++k) {
    c -= 0.5 * (double)k * log(kPi);
    c -= eng_lgamma(eta + 0.5 * (double)(Km1 - k));
  }
  return c;
}

// General K x K cholesky_corr_constrain (Stan Math 2.38 exact port).
// q has K*(K-1)/2 unconstrained elements; L is K*K row-major lower-triangular.
__host__ __device__ __forceinline__ void
chol_corr_constrain_K(int K, const double* q, double* L, double* lp) {
  for (int i = 0; i < K * K; ++i) L[i] = 0.0;
  L[0] = 1.0;
  double logj = 0.0;
#ifdef BRMSCUDA_FP32
  // Same factor written with sech(q) = sqrt(1 - tanh(q)^2), which keeps its
  // relative precision for correlations near one.
  int kq = 0;
  for (int i = 1; i < K; ++i) {
    double lrem = 0.0;
    for (int j = 0; j < i; ++j) {
      const double qj = q[kq++], a = fabs(qj);
      const double lsech = 0.69314718055994530942 - a - log1p(exp(-2.0 * a));
      L[i * K + j] = tanh(qj) * exp(lrem);
      logj += 2.0 * lsech + (j > 0 ? lrem : 0.0);
      lrem += lsech;
    }
    L[i * K + i] = exp(lrem);
  }
  *lp += logj;
  return;
#endif
  int k = 0;
  for (int i = 1; i < K; ++i) {
    const double z0 = tanh(q[k++]);
    logj += log1p(-z0 * z0);
    L[i * K + 0] = z0;
    double sum_sqs = z0 * z0;
    for (int j = 1; j < i; ++j) {
      double rem = 1.0 - sum_sqs;
      if (rem < 1e-300) rem = 1e-300;
      logj += 0.5 * log(rem);
      const double zj = tanh(q[k++]);
      logj += log1p(-zj * zj);
      const double lij = zj * sqrt(rem);
      L[i * K + j] = lij;
      sum_sqs += lij * lij;
    }
    double rem_d = 1.0 - sum_sqs;
    if (rem_d < 1e-300) rem_d = 1e-300;
    L[i * K + i] = sqrt(rem_d);
  }
  *lp += logj;
}

// General K x K lkj_corr_cholesky_lpdf(L | eta).
__host__ __device__ __forceinline__ double
lkj_corr_cholesky_lpdf_K(int K, const double* L, double eta) {
  double lp = do_lkj_constant_K(eta, K);
  for (int i = 1; i < K; ++i) {
    const double coef = (double)(K - 1 - i) + (2.0 * eta - 2.0);
    if (coef != 0.0) {
      lp += coef * log(L[i * K + i]);
    }
  }
  return lp;
}

// Exact singularity-free reverse-mode adjoint of (chol_corr_constrain_K +
// lkj_corr_cholesky_lpdf_K + likelihood gradient gL[K*K]).
// Accumulates into grad_q[0 .. K*(K-1)/2 - 1] (which should be zeroed first).
__host__ __device__ __forceinline__ void
chol_corr_backward_K(int K, const double* q, const double* L,
                     const double* gL, double eta, double* grad_q) {
  for (int i = 1; i < K; ++i) {
    const int row_off = (i * (i - 1)) / 2;
    double s_prev[8];
    s_prev[0] = 1.0;
    double sum_sqs = L[i * K + 0] * L[i * K + 0];
    for (int j = 1; j < i; ++j) {
      double rem = 1.0 - sum_sqs;
      if (rem < 1e-300) rem = 1e-300;
      s_prev[j] = sqrt(rem);
      sum_sqs += L[i * K + j] * L[i * K + j];
    }
    double acc = gL[i * K + i] * L[i * K + i];
    for (int l = i - 1; l >= 0; --l) {
      const double zl = tanh(q[row_off + l]);
      const double c2 = 1.0 - zl * zl;
      const double d_lik = gL[i * K + l] * s_prev[l] * c2 - acc * zl;
      const double alpha = (double)(K - 2 - l) + 2.0 * eta;
      grad_q[row_off + l] += d_lik - alpha * zl;
      acc += gL[i * K + l] * L[i * K + l];
    }
  }
}

}  // namespace recor
}  // namespace brmscuda

#endif  // BRMSCUDA_RE_COR_HPP_
