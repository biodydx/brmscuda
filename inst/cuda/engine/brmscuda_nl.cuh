#pragma once
// ============================================================================
// brmscuda_nl.cuh — Non-linear formula (nl = TRUE) helper ops (Item 34)
// Included ONLY for nl = TRUE models; non-nl model_<hash>.cuh files stay
// byte-identical.
// ============================================================================

#include <math.h>

__host__ __device__ static inline double nl_inv_logit(double x) {
  if (x >= 0.0) {
    double e = exp(-x);
    return 1.0 / (1.0 + e);
  } else {
    double e = exp(x);
    return e / (1.0 + e);
  }
}

__host__ __device__ static inline bool nl_is_finite(double x) {
  return isfinite(x);
}
