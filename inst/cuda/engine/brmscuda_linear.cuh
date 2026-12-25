// ============================================================================
// brmscuda_linear.cuh -- building blocks of the fast engine for models of the
// form eta = A * theta (population-level, spline, HSGP and group-level terms).
//
// Gaussian models with one residual sd use the sufficient statistics A'A, A'y
// in double precision, so a gradient costs P^2 operations whatever N is. Other
// families evaluate the per-observation part in single precision: consumer GPUs
// run double precision at 1/64 of the single precision rate. Priors, transforms,
// normalising constants and all parameter-only terms stay in double precision,
// and densities are written as deviations from the saturated fit or from a
// least-squares reference so that no large numbers cancel.
//
// Every density returns ll without its data-only constant and writes the
// derivative with respect to eta (and, where present, to the family parameter).
// ============================================================================

#ifndef BRMSCUDA_LINEAR_HPP_
#define BRMSCUDA_LINEAR_HPP_

#include "brmscuda_engine.cuh"
#include "brmscuda_dpar.cuh"

#ifdef __CUDACC__
#define LM_SHARED __shared__
#define LM_SYNC() __syncthreads()
#else
#define LM_SHARED
#define LM_SYNC() ((void)0)
#endif

namespace brmscuda {
namespace linear {

using namespace brmscuda::engine;

// ---- reductions --------------------------------------------------------------
// Sum over the block, available on thread 0 after the following LM_SYNC().
// Float sums are combined in double across warps.
template <typename T>
__device__ __forceinline__ void put_sum(T v, double* slot) {
#ifdef __CUDACC__
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) slot[threadIdx.x >> 5] = (double)v;
#if BRMSCUDA_NUTS_BLOCK_THREADS < 128
  if (threadIdx.x == 0) for (int w = 3; w >= BRMSCUDA_NUTS_BLOCK_THREADS / 32; --w) slot[w] = 0.0;
#endif
#else
  slot[0] = (double)v; slot[1] = slot[2] = slot[3] = 0.0;
#endif
}
__host__ __device__ __forceinline__ double get_sum(const double* s) {
  return (s[0] + s[1]) + (s[2] + s[3]);
}

// ---- exact Gaussian processes: S(lscale) from its table ------------------------
// w: six interpolation weights, their derivatives with respect to lscale, and
// the first node. Lagrange polynomials through nodes i .. i + 5.
__device__ __forceinline__ bool gp_root_setup(double sd, double ls, double D, double u0, double h,
                                              int nodes, double* w) {
  if (!(sd > 0.0 && sd < kInf && ls > 0.0 && ls < kInf)) return false;
  const double v = D / (u0 * ls);
  double x = asinh(v) / h;
  // x changes by dx when lscale does; the last nodes are all alike
  double dx = -v / (ls * sqrt(1.0 + v * v) * h);
  if (!(v < 1e8)) dx = 0.0;
  if (!(x < nodes - 1.0)) { x = nodes - 1.0; dx = 0.0; }
  int i = (int)x - 2;
  if (i > nodes - 6) i = nodes - 6;
  if (i < 0) i = 0;
  const double t = x - i;
  const double den[6] = {-120.0, 24.0, -12.0, 12.0, -24.0, 120.0};
  for (int a = 0; a < 6; ++a) {
    double p = 1.0, dp = 0.0;
    for (int b = 0; b < 6; ++b) {
      if (b == a) continue;
      dp = dp * (t - b) + p;
      p *= t - b;
    }
    w[a] = p / den[a];
    w[6 + a] = dp / den[a] * dx;
  }
  w[12] = i;
  return true;
}
// S and dS/dlscale, packed by rows of the lower triangle.
__device__ __forceinline__ void gp_root_table(const double* tab, int tri, const double* w,
                                              double* S, double* dS, int tid, int nthreads) {
  const double* t = tab + (size_t)((int)w[12]) * tri;
  for (int k = tid; k < tri; k += nthreads) {
    double s = 0.0, d = 0.0;
    for (int a = 0; a < 6; ++a) {
      const double v = t[(size_t)a * tri + k];
      s += w[a] * v;
      d += w[6 + a] * v;
    }
    S[k] = s;
    dS[k] = d;
  }
}
// Row m of the symmetric products S z and dS z.
__device__ __forceinline__ void gp_root_row(int M, int m, const double* S, const double* dS,
                                            const double* z, double* f, double* df) {
  double a = 0.0, b = 0.0;
  int k = m * (m + 1) / 2;
  for (int j = 0; j < M; ++j) {
    a += S[k] * z[j];
    b += dS[k] * z[j];
    k += j < m ? 1 : j + 1;
  }
  *f = a;
  *df = b;
}
__device__ __forceinline__ void gp_root_row1(int M, int m, const double* S, const double* z, double* f) {
  double a = 0.0;
  int k = m * (m + 1) / 2;
  for (int j = 0; j < M; ++j) {
    a += S[k] * z[j];
    k += j < m ? 1 : j + 1;
  }
  *f = a;
}

// ---- single precision helpers ------------------------------------------------
__host__ __device__ __forceinline__ float inv_logitf(float x) {
  const float e = expf(-fabsf(x));
  return (x >= 0.0f ? 1.0f : e) / (1.0f + e);
}
__host__ __device__ __forceinline__ float log1p_expf(float x) {
  return (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
}
// r(x) = lgamma(x) - (x - 1/2) log(x) + x - log(2 pi) / 2 and its derivative, for x > 0.
// The densities below use r in place of lgamma: for large x the rest of the log-gamma terms
// is large and cancels, which is done on paper because single precision cannot do it (the
// sum over the data would be wrong by whole units). r(x) - r(x + 1) = (x + 1/2) log(1 + 1/x) - 1.
__host__ __device__ __forceinline__ float stirling_restf(float x, float* d) {
  float r = 0.0f, g = 0.0f;
  while (x < 4.0f) {
    const float i = 1.0f / x, l = log1pf(i);
    r += (x + 0.5f) * l - 1.0f;
    g += l - (x + 0.5f) * i / (x + 1.0f);
    x += 1.0f;
  }
  const float i = 1.0f / x, u = i * i;
  *d = g - u * (0.083333333f - u * (0.0083333333f - u * (0.0039682540f - u * 0.0041666667f)));
  return r + i * (0.083333333f - u * (0.0027777778f - u * (0.00079365079f - u * 0.00059523810f)));
}
// The same in working precision, for terms of the family parameter alone.
__host__ __device__ __forceinline__ double stirling_rest(double x, double* d) {
  double r = 0.0, g = 0.0;
  while (x < 10.0) {
    const double i = 1.0 / x, l = log1p(i);
    r += (x + 0.5) * l - 1.0;
    g += l - (x + 0.5) * i / (x + 1.0);
    x += 1.0;
  }
  const double i = 1.0 / x, u = i * i;
  *d = g - u * (1.0 / 12.0 - u * (1.0 / 120.0 - u * (1.0 / 252.0 - u * (1.0 / 240.0 - u * (1.0 / 132.0 - u * (691.0 / 32760.0))))));
  return r + i * (1.0 / 12.0 - u * (1.0 / 360.0 - u * (1.0 / 1260.0 - u * (1.0 / 1680.0 - u * (1.0 / 1188.0 - u * (691.0 / 360360.0))))));
}
__host__ __device__ __forceinline__ float dpar_linkf(int code, float e, float* d) {
  switch (code) {
    case dpar::DPAR_LINK_LOG: { const float v = expf(e); *d = v; return v; }
    case dpar::DPAR_LINK_SOFTPLUS: *d = inv_logitf(e); return log1p_expf(e);
    case dpar::DPAR_LINK_SQUAREPLUS: {
      const float r = sqrtf(e * e + 4.0f);
      const float v = e >= 0.0f ? 0.5f * (e + r) : 2.0f / (r - e);
      *d = v / r;
      return v;
    }
    default: *d = 1.0f; return e;
  }
}

// ---- densities ---------------------------------------------------------------
// y - eta are residuals from the reference fit; the constant is -log(2 pi) / 2.
__host__ __device__ __forceinline__ float
gaussian_ll(float y, float eta, float sigma, float* de, float* ds) {
  if (!(sigma > 0.0f)) { *de = 0.0f; *ds = 0.0f; return -INFINITY; }
  const float is = 1.0f / sigma, z = (y - eta) * is;
  *de = z * is;
  *ds = (z * z - 1.0f) * is;
  return -logf(sigma) - 0.5f * z * z;
}
// Global part (per unit weight): lgamma((nu+1)/2) - lgamma(nu/2) - log(nu pi)/2 - log(sigma)
__host__ __device__ __forceinline__ float
student_ll(float y, float eta, float is, float nu, float* de, float* ds, float* dn) {
  const float z = (y - eta) * is, q = z * z / nu, l = log1pf(q), w = (nu + 1.0f) / (nu * (1.0f + q));
  *de = w * z * is;
  *ds = w * z * z * is;
  *dn = 0.5f * (w * q - l);
  return -0.5f * (nu + 1.0f) * l;
}
__host__ __device__ __forceinline__ float
bernoulli_ll(float y, float eta, float* de) {
  *de = y - inv_logitf(eta);
  return y * eta - log1p_expf(eta);
}
// lo = logit(y / n) (unused at y = 0 and y = n). Constant: the density of the fit p = y / n.
__host__ __device__ __forceinline__ float
binomial_ll(float y, float n, float lo, float eta, float* de) {
  if (y == 0.0f) { *de = -n * inv_logitf(eta); return -n * log1p_expf(eta); }
  if (y == n) { *de = n * inv_logitf(-eta); return -n * log1p_expf(-eta); }
  // written for eta < lo; the other side exchanges successes (a) and failures
  const float d = eta - lo, t = -fabsf(d), a = d > 0.0f ? n - y : y;
  const float e = a / n * expm1f(t), g = (a - n) * (e / (1.0f + e));
  *de = d > 0.0f ? -g : g;
  return a * t - n * log1pf(e);
}
// ly = log(y) (unused at y = 0). Constant: y log y - y - lgamma(y + 1).
__host__ __device__ __forceinline__ float
poisson_ll(float y, float ly, float eta, float* de) {
  if (y == 0.0f) { const float m = expf(eta); *de = -m; return -m; }
  const float dl = eta - ly, e = expm1f(dl);
  *de = -y * e;
  return -y * (e - dl);
}
// ly = log(y) (unused at y = 0), r and dr: stirling_restf(phi). Constant as for poisson,
// the limit for large phi.
__host__ __device__ __forceinline__ float
negbinomial_ll(float y, float ly, float eta, float phi, float r, float dr, float* de, float* dphi) {
  const float mu = expf(eta), m = mu + phi;
  if (y == 0.0f) {
    const float l = log1pf(mu / phi);
    *de = -phi * (mu / m);
    *dphi = mu / m - l;
    return -phi * l;
  }
  const float s = y + phi, ye = y * expm1f(eta - ly), l = log1pf(ye / s);  // ye = mu - y
  float d;
  const float q = stirling_restf(s, &d);
  *de = -ye * (phi / m);
  *dphi = ye / m - l + 0.5f * y / (phi * s) + (d - dr);
  return y * log1pf(phi / m * (ye / y)) - phi * l + 0.5f * logf(phi / s) + (q - r);
}
// Gamma with mean exp(eta). Per unit weight the global part is
// a log a - lgamma(a) - a = log(a / (2 pi)) / 2 - r(a), plus -log(y).
__host__ __device__ __forceinline__ float
gamma_ll(float ly, float eta, float a, float* de, float* da) {
  const float dl = ly - eta, e = expm1f(dl), dev = e - dl;
  *de = a * e;
  *da = -dev;
  return -a * dev;
}
// Weibull with mean exp(eta); lgk = lgamma(1 + 1/k), dlgk its derivative in k.
// Global part: log k; constant -log(y).
__host__ __device__ __forceinline__ float
weibull_ll(float ly, float eta, float k, float lgk, float dlgk, float* de, float* dk) {
  const float z = ly - eta + lgk, e = expf(k * z);
  *de = k * (e - 1.0f);
  *dk = (1.0f - e) * (z + k * dlgk);
  return k * z - e;
}
// Beta with mean inv_logit(eta). Global part: log(phi / (2 pi)) / 2 + r(phi); constant
// -log(y) - log(1 - y).
__host__ __device__ __forceinline__ float
beta_ll(float ly, float l1y, float eta, float phi, float* de, float* dphi) {
  const float m = inv_logitf(eta), o = inv_logitf(-eta), a = m * phi, b = o * phi;
  if (!(a > 0.0f && b > 0.0f)) { *de = 0.0f; *dphi = 0.0f; return -INFINITY; }
  const float lm = -log1p_expf(-eta), lo = -log1p_expf(eta), ka = lm - ly, kb = lo - l1y;
  float da, db;
  const float sa = stirling_restf(a, &da), sb = stirling_restf(b, &db);
  *de = phi * m * o * ((kb + db) - (ka + da)) + 0.5f * (o - m);
  *dphi = -(m * (ka + da) + o * (kb + db));
  return 0.5f * (lm + lo) - (a * ka + b * kb) - sa - sb;
}

// ---- censoring: cc = 0 observed, 1 right censored, -1 left censored ------------
// log Phi(z) and its derivative. Far in the lower tail, where erfc runs out of
// range, phi / Phi comes from its continued fraction t + 1/(t + 2/(t + ...)).
__host__ __device__ __forceinline__ float log_phif(float z, float* d) {
  if (z < -5.0f) {
    const float t = -z;
    float m = t;
    for (int k = 10; k > 0; --k) m = t + (float)k / m;
    *d = m;
    return -0.5f * z * z - 0.91893853f - logf(m);
  }
  const float u = 0.5f * erfcf(fabsf(z) * 0.70710678f), p = z > 0.0f ? 1.0f - u : u;
  *d = 0.39894228f * expf(-0.5f * z * z) / p;
  return z > 0.0f ? log1pf(-u) : logf(u);
}
__host__ __device__ __forceinline__ float
gaussian_cens_ll(int cc, float y, float eta, float sigma, float* de, float* ds) {
  if (cc == 0 || !(sigma > 0.0f)) return gaussian_ll(y, eta, sigma, de, ds);
  const float s = (float)cc, is = 1.0f / sigma, z = s * (eta - y) * is;
  float d;
  const float l = log_phif(z, &d);
  *de = s * d * is;
  *ds = -z * d * is;
  return l;
}
// weibull_ll with censoring; the survival function is exp(-e)
__host__ __device__ __forceinline__ float
weibull_cens_ll(int cc, float ly, float eta, float k, float lgk, float dlgk, float* de, float* dk) {
  if (cc == 0) return weibull_ll(ly, eta, k, lgk, dlgk, de, dk);
  const float z = ly - eta + lgk, e = expf(k * z), dz = z + k * dlgk;
  if (cc > 0) { *de = k * e; *dk = -e * dz; return -e; }
  // log(1 - exp(-e)); r = e / (exp(e) - 1), with limits 1 and 0
  const float r = e < 1e-30f ? 1.0f : (e > 80.0f ? 0.0f : e / expm1f(e));
  *de = -k * r; *dk = r * dz;
  return e < 1e-30f ? k * z : (e < 0.69f ? logf(-expm1f(-e)) : log1pf(-expf(-e)));
}
// Categorical logit. e[k] belong to the non-reference categories; y = 0 is the
// reference category, y = k + 1 the k-th of the others.
template <int C>
__host__ __device__ __forceinline__ float
categorical_ll(int y, const float* e, float* d) {
  float m = 0.0f;
  for (int k = 0; k < C; ++k) m = fmaxf(m, e[k]);
  float sum = expf(-m);
  for (int k = 0; k < C; ++k) { d[k] = expf(e[k] - m); sum += d[k]; }
  for (int k = 0; k < C; ++k) d[k] = (y == k + 1 ? 1.0f : 0.0f) - d[k] / sum;
  return (y > 0 ? e[y - 1] : 0.0f) - m - logf(sum);
}

// ---- ordinal families, logit link ---------------------------------------------
// `t` are the nt thresholds, y = 1..nt + 1. g[k] += w * d ll / d t[k].
// cumulative: F(z1) - F(z0) = F(z1) (1 - F(z0)) (1 - exp(z0 - z1)). The last
// factor depends on the thresholds only and is added in double precision by the
// caller, so nothing cancels here.
__host__ __device__ __forceinline__ float
cumulative_ll(int y, float eta, int nt, const float* t, float w, float* g, float* deta) {
  float ll = 0.0f, d = 0.0f;
  if (y <= nt) {
    const float z = t[y - 1] - eta;
    const float a = inv_logitf(-z);
    ll -= log1p_expf(-z); g[y - 1] += w * a; d -= a;
  }
  if (y >= 2) {
    const float z = t[y - 2] - eta;
    const float a = inv_logitf(z);
    ll -= log1p_expf(z); g[y - 2] -= w * a; d += a;
  }
  *deta = d;
  return ll;
}
// sratio and cratio coincide for a symmetric link
__host__ __device__ __forceinline__ float
sratio_ll(int y, float eta, int nt, const float* t, float w, float* g, float* deta) {
  float ll = 0.0f, d = 0.0f;
  for (int k = 0; k < nt && k < y; ++k) {
    const float s = (k == y - 1) ? -1.0f : 1.0f;  // stop here, or continue
    const float z = s * (t[k] - eta);
    const float a = s * inv_logitf(z);
    ll -= log1p_expf(z); g[k] -= w * a; d += a;
  }
  *deta = d;
  return ll;
}
template <int NT>
__host__ __device__ __forceinline__ float
acat_ll(int y, float eta, const float* t, float w, float* g, float* deta) {
  float s[NT + 1], m = 0.0f, sum = 0.0f, tail = 0.0f, d = 0.0f;
  s[0] = 0.0f;
  for (int j = 0; j < NT; ++j) { s[j + 1] = s[j] + (eta - t[j]); m = fmaxf(m, s[j + 1]); }
  const float ref = s[y - 1];
  for (int j = 0; j <= NT; ++j) { s[j] = expf(s[j] - m); sum += s[j]; }
  for (int j = NT - 1; j >= 0; --j) {
    tail += s[j + 1] / sum;
    const float a = (y - 1 > j ? 1.0f : 0.0f) - tail;
    g[j] -= w * a; d += a;
  }
  *deta = d;
  return (ref - m) - logf(sum);
}

}  // namespace linear
}  // namespace brmscuda

#endif  // BRMSCUDA_LINEAR_HPP_
