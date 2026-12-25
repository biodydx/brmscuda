// ============================================================================
// brmscuda_categorical.cuh — Categorical (softmax) log-PMF + grad (Item 24)
//
// Included ONLY by categorical models (keeping non-categorical model_<hash>.cuh
// files byte-identical).
// ============================================================================

#ifndef BRMSCUDA_CATEGORICAL_HPP_
#define BRMSCUDA_CATEGORICAL_HPP_

#include "brmscuda_engine.cuh"

namespace brmscuda {
namespace categorical {

// Exact Stan categorical_logit_lpmf(y | eta[0..ncat-1]) with 1-based y in 1..ncat.
// Writes exact gradient deta[c] = I(c == y - 1) - softmax(eta)[c].
__host__ __device__ __forceinline__ double
categorical_logit_lpmf(int ncat, int y, const double* eta, double* deta) {
  double max_e = eta[0];
  for (int c = 1; c < ncat; ++c) {
    if (eta[c] > max_e) max_e = eta[c];
  }
  double sum_e = 0.0;
  for (int c = 0; c < ncat; ++c) {
    sum_e += exp(eta[c] - max_e);
  }
  const double lse = max_e + log(sum_e);
  for (int c = 0; c < ncat; ++c) {
    deta[c] = ((c == y - 1) ? 1.0 : 0.0) - exp(eta[c] - lse);
  }
  return eta[y - 1] - lse;
}

}  // namespace categorical
}  // namespace brmscuda

#endif  // BRMSCUDA_CATEGORICAL_HPP_
