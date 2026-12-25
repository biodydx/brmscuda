// ==============================================================================
// brmscuda_map_prior.cuh -- prior log densities for the mapped engine
//
// Up to their constants, with the derivative in `d`. The codes are those of
// brmscuda_engine.cuh; the working type is a template argument, because the host
// fits in double and the sampler runs in float.
// ==============================================================================
#ifndef BRMSCUDA_MAP_PRIOR_CUH_
#define BRMSCUDA_MAP_PRIOR_CUH_

#include <cuda_runtime.h>
#include <cmath>

namespace brmscuda_map {

template <class T>
__host__ __device__ __forceinline__ T prior(int type, T x, T a, T b, T c, T& d) {
  using std::fabs; using std::log; using std::log1p; using std::exp;
  switch (type) {
    case 1: {  // normal(a, b)
      const T i = T(1) / b, z = (x - a) * i;
      d = -z * i;
      return T(-0.5) * z * z;
    }
    case 2: {  // student_t(a, b, c)
      const T u = x - b, i = T(1) / (a * c * c), t = u * u * i;
      d = -(a + T(1)) * u * i / (T(1) + t);
      return T(-0.5) * (a + T(1)) * log1p(t);
    }
    case 3: {  // cauchy(a, b)
      const T i = T(1) / b, y = (x - a) * i, t = y * y;
      d = T(-2) * y * i / (T(1) + t);
      return -log1p(t);
    }
    case 4:  // double_exponential(a, b)
      d = x < a ? T(1) / b : T(-1) / b;
      return -fabs(x - a) / b;
    case 5:  // exponential(a)
      d = -a;
      return -a * x;
    case 6:  // gamma(a, b)
      d = (a - T(1)) / x - b;
      return (a - T(1)) * log(x) - b * x;
    case 8: {  // inv_gamma(a, b)
      const T i = T(1) / x;
      d = (b * i - (a + T(1))) * i;
      return -(a + T(1)) * log(x) - b * i;
    }
    case 9: {  // lognormal(a, b)
      const T l = log(x), i = T(1) / b, z = (l - a) * i;
      d = -(z * i + T(1)) / x;
      return T(-0.5) * z * z - l;
    }
    case 11: {  // logistic(a, b)
      const T i = T(1) / b, z = (x - a) * i, e = exp(-fabs(z)), t = (T(1) - e) / (T(1) + e);
      d = z < T(0) ? t * i : -t * i;
      return -fabs(z) - T(2) * log1p(e);
    }
    default:  // flat
      d = T(0);
      return T(0);
  }
}

}  // namespace brmscuda_map
#endif
