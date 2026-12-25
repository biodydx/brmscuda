#pragma once
// ============================================================================
// brmscuda_mixture.cuh — Finite mixture models (mixture(), Item 35)
// Included ONLY for mixture() models; non-mixture model_<hash>.cuh files stay
// byte-identical.
// ============================================================================

#include "brmscuda_engine.cuh"
#include "brmscuda_special.cuh"
#include "brmscuda_ordinal.cuh"
#include "brmscuda_families.cuh"

namespace brmscuda {
namespace mixture {

__host__ __device__ __forceinline__ bool mix_isfinite(double x) {
  return engine::eng_isfinite(x);
}

// Overflow-safe log_sum_exp over K components and posterior responsibilities
// w_out[k] = exp(ps[k] - lse). Handles -Inf component log-densities cleanly.
__host__ __device__ __forceinline__ double
log_sum_exp_resp(int K, const double* ps, double* w_out) {
  double m = ps[0];
  for (int k = 1; k < K; ++k) {
    if (ps[k] > m) m = ps[k];
  }
  if (!mix_isfinite(m)) {
    for (int k = 0; k < K; ++k) w_out[k] = 0.0;
    return -engine::kInf;
  }
  double s = 0.0;
  for (int k = 0; k < K; ++k) {
    double e = mix_isfinite(ps[k]) ? exp(ps[k] - m) : 0.0;
    w_out[k] = e;
    s += e;
  }
  double inv_s = 1.0 / s;
  for (int k = 0; k < K; ++k) w_out[k] *= inv_s;
  return m + log(s);
}

// Singularity-free reverse-mode adjoint of sum_k W_sum[k] * log(theta[k])
// through ILR simplex_constrain (theta = softmax(sum_to_zero_constrain(q))):
//   d/du[k] = W_sum[k] - (sum_j W_sum[j]) * theta[k],
// with zero 1/theta[k] division even when theta[k] -> 0.
__host__ __device__ __forceinline__ void
theta_logw_qgrad(int K, const double* theta, const double* W_sum, double* g_q) {
  double W_tot = 0.0;
  for (int k = 0; k < K; ++k) W_tot += W_sum[k];
  double g_u[16];
  for (int k = 0; k < K; ++k) g_u[k] = W_sum[k] - W_tot * theta[k];
  brmscuda::special::sum_to_zero_backprop(K, g_u, g_q);
}

}  // namespace mixture
}  // namespace brmscuda
