// ============================================================================
// brmscuda_special.cuh — Stan Math 2.38 ILR Simplex, Dirichlet, and mo() (Item 22)
//
// Included ONLY by models with monotonic effects (mo()) or simplex parameters
// (keeping non-mo generated model_<hash>.cuh files byte-identical).
// ============================================================================

#ifndef BRMSCUDA_SPECIAL_HPP_
#define BRMSCUDA_SPECIAL_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace special {

// Exact Stan Math 2.38 ILR simplex_constrain:
//   q[0..K-2] -> u = sum_to_zero_constrain(q) -> x = softmax(u) [0..K-1]
// Writes x[0..K-1], log_x[0..K-1], and *lp_jac_out = -K*lse + 0.5*log(K).
__host__ __device__ __forceinline__ void
simplex_constrain(int K, const double* q, double* x,
                  double* log_x_out, double* lp_jac_out) {
  double u[64];
  for (int i = 0; i < K; ++i) u[i] = 0.0;
  double sum_w = 0.0;
  for (int i = K - 1; i > 0; --i) {
    const double n = (double)i;
    const double w = q[i - 1] / sqrt(n * (n + 1.0));
    sum_w += w;
    u[i - 1] += sum_w;
    u[i] -= w * n;
  }
  double max_val = u[0];
  for (int i = 1; i < K; ++i) {
    if (u[i] > max_val) max_val = u[i];
  }
  double d = 0.0;
  for (int i = 0; i < K; ++i) d += exp(u[i] - max_val);
  const double lse = max_val + log(d);
  for (int i = 0; i < K; ++i) {
    const double lx = u[i] - lse;
    log_x_out[i] = lx;
    x[i] = exp(lx);
  }
  *lp_jac_out = -(double)K * lse + 0.5 * log((double)K);
}

// Backprop through sum_to_zero_constrain: g_u[0..K-1] -> g_q[0..K-2].
__host__ __device__ __forceinline__ void
sum_to_zero_backprop(int K, const double* g_u, double* g_q) {
  double sum_u_adj = 0.0;
  for (int i = 0; i < K - 1; ++i) {
    const double n = (double)(i + 1);
    sum_u_adj += g_u[i];
    const double w_adj = sum_u_adj - g_u[i + 1] * n;
    g_q[i] += w_adj / sqrt(n * (n + 1.0));
  }
}

// Dirichlet log-density + exact unconstrained q-gradient (combining both the
// Dirichlet prior gradient and the ILR simplex log-Jacobian derivative in u-space:
//   d(dirichlet_lpdf + lp_jac)/du[k] = alpha[k] - sum(alpha) * x[k],
// with zero 1/x_k division so it stays exact even when x_k -> 0).
__host__ __device__ __forceinline__ double
dirichlet_lpdf_and_qgrad(int K, const double* x, const double* log_x,
                         const double* alpha, double* g_q) {
  double sum_a = 0.0;
  double lp = 0.0;
  for (int k = 0; k < K; ++k) {
    const double ak = alpha[k];
    sum_a += ak;
    lp -= lgamma(ak);
    if (ak != 1.0) lp += (ak - 1.0) * log_x[k];
  }
  lp += lgamma(sum_a);

  double g_u[64];
  for (int k = 0; k < K; ++k) {
    g_u[k] = alpha[k] - sum_a * x[k];
  }
  sum_to_zero_backprop(K, g_u, g_q);
  return lp;
}

// Reverse-mode adjoint of ILR simplex_constrain: given constrained gradient
// g_x[0..K-1] = d(lik)/d(x), accumulate into g_q[0..K-2] = d(lik)/d(q).
__host__ __device__ __forceinline__ void
simplex_backward_qgrad(int K, const double* x, const double* g_x, double* g_q) {
  double dot = 0.0;
  for (int k = 0; k < K; ++k) dot += g_x[k] * x[k];
  double g_u[64];
  for (int k = 0; k < K; ++k) g_u[k] = x[k] * (g_x[k] - dot);
  sum_to_zero_backprop(K, g_u, g_q);
}

// Precompute brms mo(scale, i) lookup table for i = 0..K:
//   cum_out[0] = 0, cum_out[i] = K * sum_{j=0}^{i-1} x[j].
__host__ __device__ __forceinline__ void
mo_build_cum(int K, const double* x, double* cum_out) {
  cum_out[0] = 0.0;
  double s = 0.0;
  const double Kd = (double)K;
  for (int j = 0; j < K; ++j) {
    s += x[j];
    cum_out[j + 1] = Kd * s;
  }
}

// Convert accumulated d(lp)/d(cum_out[i + 1]) (for i = 0..K-1) into
// d(lp)/d(x[j]) (for j = 0..K-1).
__host__ __device__ __forceinline__ void
mo_idx_grad_to_xgrad(int K, const double* g_idx, double* g_x) {
  const double Kd = (double)K;
  double acc = 0.0;
  for (int j = K - 1; j >= 0; --j) {
    acc += g_idx[j];
    g_x[j] = Kd * acc;
  }
}

}  // namespace special
}  // namespace brmscuda

#endif  // BRMSCUDA_SPECIAL_HPP_
