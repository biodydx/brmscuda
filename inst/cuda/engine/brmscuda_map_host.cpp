// See brmscuda_map_host.hpp.
#include "brmscuda_map_host.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

#if defined(_M_X64) || defined(__x86_64__)
#define MAP_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define MAP_AVX2
#else
#define MAP_AVX2 __attribute__((target("avx2,fma")))
#endif
#endif

namespace brmscuda_map {
using std::vector;

// ==== small linear algebra ======================================================

#ifdef MAP_X86
static bool cpu_has_avx2() {
#if defined(_MSC_VER)
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuid(r, 1);
  const bool fma = r[2] & (1 << 12), os = r[2] & (1 << 27), avx = r[2] & (1 << 28);
  if (!fma || !os || !avx || (_xgetbv(0) & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return r[1] & (1 << 5);
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
static const bool kAvx2 = cpu_has_avx2();

MAP_AVX2 static double dot_avx2(const double* a, const double* b, int n) {
  __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
    s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8), s2);
    s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12), s3);
  }
  for (; i + 4 <= n; i += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
  double t[4];
  _mm256_storeu_pd(t, _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
  double s = t[0] + t[1] + t[2] + t[3];
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}
MAP_AVX2 static void axpy_avx2(double k, const double* a, double* b, int n) {
  const __m256d K = _mm256_set1_pd(k);
  int i = 0;
  for (; i + 4 <= n; i += 4) _mm256_storeu_pd(b + i, _mm256_fmadd_pd(K, _mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i)));
  for (; i < n; ++i) b[i] += k * a[i];
}
#endif

static inline double dot(const double* a, const double* b, int n) {
#ifdef MAP_X86
  if (kAvx2 && n >= 4) return dot_avx2(a, b, n);
#endif
  double s = 0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
static inline void axpy(double k, const double* a, double* b, int n) {   // b += k a
#ifdef MAP_X86
  if (kAvx2 && n >= 4) { axpy_avx2(k, a, b, n); return; }
#endif
  for (int i = 0; i < n; ++i) b[i] += k * a[i];
}

// Lower Cholesky factor in place, row by row; false if A is not positive definite.
static bool cholesky(double* A, int n) {
  for (int i = 0; i < n; ++i) {
    double* Ai = A + (size_t)i * n;
    for (int j = 0; j < i; ++j) Ai[j] = (Ai[j] - dot(Ai, A + (size_t)j * n, j)) / A[(size_t)j * n + j];
    const double d = Ai[i] - dot(Ai, Ai, i);
    if (!(d > 0) || !std::isfinite(d)) return false;
    Ai[i] = std::sqrt(d);
  }
  return true;
}
static void cholesky_solve(const double* L, int n, double* b) {
  for (int i = 0; i < n; ++i) b[i] = (b[i] - dot(L + (size_t)i * n, b, i)) / L[(size_t)i * n + i];
  for (int i = n - 1; i >= 0; --i) {
    b[i] /= L[(size_t)i * n + i];
    axpy(-b[i], L + (size_t)i * n, b, i);
  }
}

// The rotation (c, s) that makes two directions with products app, aqq, apq orthogonal.
static inline void jacobi_angle(double app, double aqq, double apq, double& c, double& s) {
  const double th = (aqq - app) / (2 * apq), t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
  c = 1 / std::sqrt(t * t + 1);
  s = t * c;
}
static inline void rotate(double* a, double* b, int n, int step, double c, double s) {
  for (int i = 0; i < n; ++i) {
    const double u = a[(size_t)i * step], v = b[(size_t)i * step];
    a[(size_t)i * step] = c * u - s * v;
    b[(size_t)i * step] = s * u + c * v;
  }
}
// Eigenvalues w and eigenvectors (columns of V) of a symmetric matrix, which is destroyed.
static void eigen(double* A, double* V, double* w, int n) {
  std::fill(V, V + n * n, 0.0);
  double tr = 0;
  for (int i = 0; i < n; ++i) { V[i * n + i] = 1; tr += std::fabs(A[i * n + i]); }
  for (int sweep = 0; sweep < 30; ++sweep) {
    double off = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) off += A[i * n + j] * A[i * n + j];
    if (off <= 1e-26 * tr * tr) break;
    for (int p = 0; p < n - 1; ++p) for (int q = p + 1; q < n; ++q) {
      if (std::fabs(A[p * n + q]) <= 1e-18 * tr) continue;
      double c, s;
      jacobi_angle(A[p * n + p], A[q * n + q], A[p * n + q], c, s);
      rotate(A + p * n, A + q * n, n, 1, c, s);
      rotate(A + p, A + q, n, n, c, s);
      rotate(V + p, V + q, n, n, c, s);
    }
  }
  for (int i = 0; i < n; ++i) w[i] = A[i * n + i];
}

void parallel(int n, int threads, const std::function<void(int)>& f) {
  int nt = threads > 0 ? threads : std::max(1, (int)std::thread::hardware_concurrency() / 2);
  nt = std::min(nt, n);
  std::atomic<int> next(0);
  auto work = [&] { for (int i; (i = next++) < n;) f(i); };
  vector<std::thread> t;
  for (int k = 1; k < nt; ++k) {
    try { t.emplace_back(work); } catch (...) { break; }   // no more threads: go on with these
  }
  work();
  for (auto& x : t) x.join();
}

// ==== maps of the log scales ====================================================

// Second derivatives of the natural cubic spline through (x, y).
static void natural_spline(const double* x, const double* y, int n, double* m) {
  vector<double> c(n, 0.0), d(n, 0.0);
  m[0] = m[n - 1] = 0;
  for (int i = 1; i < n - 1; ++i) {
    const double h0 = x[i] - x[i - 1], h1 = x[i + 1] - x[i];
    const double r = 6 * ((y[i + 1] - y[i]) / h1 - (y[i] - y[i - 1]) / h0), b = 2 * (h0 + h1) - h0 * c[i - 1];
    c[i] = h1 / b;
    d[i] = (r - h0 * d[i - 1]) / b;
  }
  for (int i = n - 2; i > 0; --i) m[i] = d[i] - c[i] * m[i + 1];
}
static double normal_cdf(double x) { return 0.5 * std::erfc(-x / 1.4142135623730951); }

static void linear_map(double centre, double slope, double* seg) {
  for (int k = 0; k < MAP_SEGMENTS; ++k) {
    seg[4 * k] = centre + slope * (-6.0 + 12.0 * k / MAP_SEGMENTS);
    seg[4 * k + 1] = slope;
    seg[4 * k + 2] = seg[4 * k + 3] = 0;
  }
}
// The monotone map t -> tau that turns N(0, 1) into the density exp(lp) on the
// grid tau, as cubic pieces; false if it would not be monotone.
static bool quantile_map(const double* tau, const double* lp, int n, double* seg) {
  constexpr int SUB = 24, NODES = MAP_SEGMENTS + 1;
  const int nf = (n - 1) * SUB + 1;
  vector<double> m(n), g(nf), p(nf), left(nf), right(nf);
  natural_spline(tau, lp, n, m.data());
  const double top = *std::max_element(lp, lp + n);
  for (int i = 0; i < nf; ++i) {
    const int k = std::min(i / SUB, n - 2);
    const double h = tau[k + 1] - tau[k], b = (double)(i - k * SUB) / SUB, a = 1 - b;
    g[i] = tau[k] + b * h;
    p[i] = std::exp(a * lp[k] + b * lp[k + 1] + ((a * a * a - a) * m[k] + (b * b * b - b) * m[k + 1]) * h * h / 6 - top);
  }
  // exponential tails beyond the grid
  const double sl = std::max((lp[1] - lp[0]) / (tau[1] - tau[0]), 0.3);
  const double sr = std::max((lp[n - 2] - lp[n - 1]) / (tau[n - 1] - tau[n - 2]), 0.3);
  left[0] = p[0] / sl;
  for (int i = 1; i < nf; ++i) left[i] = left[i - 1] + 0.5 * (p[i] + p[i - 1]) * (g[i] - g[i - 1]);
  right[nf - 1] = p[nf - 1] / sr;
  for (int i = nf - 2; i >= 0; --i) right[i] = right[i + 1] + 0.5 * (p[i] + p[i + 1]) * (g[i + 1] - g[i]);
  const double total = left[nf - 1] + right[nf - 1];
  if (!(total > 0) || !std::isfinite(total)) return false;
  double x[NODES], y[NODES], mm[NODES];
  for (int k = 0; k < NODES; ++k) {
    const double t = x[k] = -6.0 + 12.0 * k / MAP_SEGMENTS, c = normal_cdf(t <= 0 ? t : -t) * total;
    if (t <= 0) {   // from the left
      const int i = (int)(std::upper_bound(left.begin(), left.end(), c) - left.begin());
      if (i == 0) y[k] = g[0] + std::log(c / left[0]) / sl;
      else if (i >= nf) y[k] = g[nf - 1];
      else y[k] = g[i - 1] + (g[i] - g[i - 1]) * (c - left[i - 1]) / std::max(left[i] - left[i - 1], 1e-300);
    } else if (c <= right[nf - 1]) {
      y[k] = g[nf - 1] - std::log(c / right[nf - 1]) / sr;
    } else {
      int a = 0, b = nf - 1;
      while (b - a > 1) { const int q = (a + b) / 2; (right[q] > c ? a : b) = q; }
      y[k] = g[a] + (g[b] - g[a]) * (right[a] - c) / std::max(right[a] - right[b], 1e-300);
    }
  }
  natural_spline(x, y, NODES, mm);
  const double h = 12.0 / MAP_SEGMENTS;
  for (int k = 0; k < MAP_SEGMENTS; ++k) {
    double* s = seg + 4 * k;
    s[0] = y[k];
    s[1] = (y[k + 1] - y[k]) / h - h * (2 * mm[k] + mm[k + 1]) / 6;
    s[2] = mm[k] / 2;
    s[3] = (mm[k + 1] - mm[k]) / (6 * h);
    for (int j = 0; j <= 4; ++j) {
      const double d = h * j / 4;
      if (!(s[1] + d * (2 * s[2] + 3 * d * s[3]) > 1e-4)) return false;
    }
  }
  return true;
}

// Sum over e of the log marginal likelihood of N(t_e; 0, ..) terms: the part of
// log p(y | s) that depends on s when coefficient e has curvature d_e and score t_e.
struct LogDet {   // -0.5 log prod (1 + a), without a log per term
  double l = 0, p = 1;
  void add(double v) { p *= v; if (p > 1e200) { l -= 0.5 * std::log(p); p = 1; } }
  double get() const { return l - 0.5 * std::log(p); }
};

// ==== models that are linear in their coefficients ==============================

constexpr int NG = 33;   // grid of a log scale
static double grid_at(int i) { return -5 + 0.25 * i; }

static double start_eta(const double* y, int N) {
  double m = 0;
  for (int n = 0; n < N; ++n) m += y[n];
  m = (m / N + 0.02) / 1.04;
  return std::log(m / (1 - m));
}

namespace {
struct LinearFit {
  const LinearProblem& q;
  LinearMap& o;
  const int N, P, M, Q, F;
  vector<int> at;                         // first coefficient of every block
  vector<double> prec;                    // working prior precision of the effects
  vector<double> eta, W, r, x0;           // linear predictor, weights, working residual, X m
  vector<double> tau, z, beta, s, t;      // scales, mode of z and beta, scores
  vector<double> prof;                    // log marginals of the log scales on the grid
  vector<vector<double>> gram;            // Z_k Z_k' and X X' / prec, for few rows

  LinearFit(const LinearProblem& q_, LinearMap& o_)
      : q(q_), o(o_), N(q_.N), P(q_.P), M(q_.M), Q(q_.Q), F(q_.P + q_.M), at(q_.Q + 1, 0), prec(q_.P),
        eta(q_.N, start_eta(q_.y, q_.N)), W(q_.N), r(q_.N), x0(q_.N), tau(q_.Q, -0.7), z(q_.M), beta(q_.P), s(q_.Q),
        t(q_.M), prof((size_t)q_.Q * NG) {
    int nv = 0;
    for (int k = 0; k < Q; ++k) { at[k + 1] = at[k] + q.block[k]; nv += q.block[k] * q.block[k]; }
    o.d.assign(M, 0); o.g.assign(M, 0); o.C.assign((size_t)P * M, 0); o.A.assign(P * P, 0); o.m0.assign(q.pm, q.pm + P);
    o.V.assign(q.rotate ? nv : 0, 0); o.seg.assign((size_t)Q * MAP_SEGMENTS * 4, 0);
    for (int i = 0; i < P; ++i) prec[i] = q.ps[i] > 0 ? 1 / (q.ps[i] * q.ps[i]) : 1e-4;
    for (int n = 0; n < N; ++n) x0[n] = dot(q.X + (size_t)n * P, q.pm, P);
  }
  const double* X(int n) const { return q.X + (size_t)n * P; }
  const double* Z(int n) const { return q.Z + (size_t)n * M; }

  void identity() {   // without a fit: coordinates of the prior
    std::fill(o.d.begin(), o.d.end(), 0); std::fill(o.g.begin(), o.g.end(), 0);
    std::fill(o.C.begin(), o.C.end(), 0); std::fill(o.A.begin(), o.A.end(), 0);
    o.m0.assign(q.pm, q.pm + P);
    for (int i = 0; i < P; ++i) o.A[i * P + i] = q.ps[i] > 0 ? q.ps[i] : 1;
    for (int k = 0; k < Q; ++k) linear_map(0, 1, &o.seg[(size_t)k * MAP_SEGMENTS * 4]);
    if (q.rotate) for (int k = 0, v = 0; k < Q; v += q.block[k] * q.block[k], ++k)
      for (int i = 0; i < q.block[k]; ++i) for (int j = 0; j < q.block[k]; ++j) o.V[v + i * q.block[k] + j] = i == j;
    o.ok = false;
  }

  // Mode of (beta, z) of the weighted least squares problem, from the normal
  // equations of the coefficients or of the rows, whichever are fewer.
  bool solve_primal(vector<double>& e2) {
    vector<double> B((size_t)N * F), H((size_t)F * F, 0), rhs(F, 0);
    for (int n = 0; n < N; ++n) {
      double* b = &B[(size_t)n * F];
      std::copy(X(n), X(n) + P, b);
      for (int k = 0; k < Q; ++k) for (int e = at[k]; e < at[k + 1]; ++e) b[P + e] = s[k] * Z(n)[e];
      axpy(r[n], b, rhs.data(), F);
      for (int i = 0; i < F; ++i) axpy(W[n] * b[i], b, &H[(size_t)i * F], i + 1);
    }
    for (int i = 0; i < F; ++i) H[(size_t)i * F + i] += i < P ? prec[i] : 1.0;
    if (!cholesky(H.data(), F)) return false;
    cholesky_solve(H.data(), F, rhs.data());
    for (int i = 0; i < P; ++i) beta[i] = q.pm[i] + rhs[i];
    std::copy(rhs.begin() + P, rhs.end(), z.begin());
    for (int n = 0; n < N; ++n) e2[n] = x0[n] + dot(&B[(size_t)n * F], rhs.data(), F);
    return true;
  }
  bool solve_dual(vector<double>& e2) {
    vector<double> K((size_t)N * N, 0), H((size_t)N * N), rhs(N), w(N), al(N);
    for (int k = 0; k <= Q; ++k) axpy(k < Q ? s[k] * s[k] : 1.0, gram[k].data(), K.data(), N * N);
    for (int n = 0; n < N; ++n) w[n] = std::sqrt(W[n]);
    for (int a = 0; a < N; ++a) {
      rhs[a] = w[a] * dot(&K[(size_t)a * N], r.data(), N);
      for (int b = 0; b <= a; ++b) H[(size_t)a * N + b] = (a == b) + w[a] * K[(size_t)a * N + b] * w[b];
    }
    if (!cholesky(H.data(), N)) return false;
    cholesky_solve(H.data(), N, rhs.data());
    for (int n = 0; n < N; ++n) al[n] = r[n] - w[n] * rhs[n];
    for (int n = 0; n < N; ++n) e2[n] = x0[n] + dot(&K[(size_t)n * N], al.data(), N);
    std::fill(z.begin(), z.end(), 0); std::fill(beta.begin(), beta.end(), 0);
    for (int n = 0; n < N; ++n) { axpy(al[n], Z(n), z.data(), M); axpy(al[n], X(n), beta.data(), P); }
    for (int k = 0; k < Q; ++k) for (int e = at[k]; e < at[k + 1]; ++e) z[e] *= s[k];
    for (int i = 0; i < P; ++i) beta[i] = q.pm[i] + beta[i] / prec[i];
    return true;
  }
  void make_gram() {
    gram.resize(Q + 1);
    for (int k = 0; k <= Q; ++k) {
      gram[k].resize((size_t)N * N);
      for (int a = 0; a < N; ++a) for (int b = 0; b <= a; ++b) {
        double v = 0;
        if (k < Q) v = dot(Z(a) + at[k], Z(b) + at[k], q.block[k]);
        else for (int i = 0; i < P; ++i) v += X(a)[i] * X(b)[i] / prec[i];
        gram[k][(size_t)a * N + b] = gram[k][(size_t)b * N + a] = v;
      }
    }
  }

  // The effects given the smooth part, beta = m0 + A b - C T: C is the regression
  // of Z on X with the current weights, A A' the conditional covariance.
  bool regress() {
    vector<double> H(P * P, 0), L, I(P * P);
    std::fill(o.C.begin(), o.C.end(), 0);
    for (int n = 0; n < N; ++n) for (int i = 0; i < P; ++i) {
      const double wx = W[n] * X(n)[i];
      for (int j = 0; j < P; ++j) H[i * P + j] += wx * X(n)[j];
      if (M) axpy(wx, Z(n), &o.C[(size_t)i * M], M);
    }
    for (int i = 0; i < P; ++i) H[i * P + i] += prec[i];
    L = H;
    if (!cholesky(L.data(), P)) return false;
    for (int j = 0; j < P; ++j) {
      vector<double> u(P, 0);
      u[j] = 1;
      cholesky_solve(L.data(), P, u.data());
      for (int i = 0; i < P; ++i) I[i * P + j] = u[i];
    }
    if (M) {
      vector<double> C2((size_t)P * M, 0);
      for (int i = 0; i < P; ++i) for (int j = 0; j < P; ++j) axpy(I[i * P + j], &o.C[(size_t)j * M], &C2[(size_t)i * M], M);
      o.C.swap(C2);
    }
    o.A = I;
    if (!cholesky(o.A.data(), P)) return false;
    for (int i = 0; i < P; ++i) for (int j = i + 1; j < P; ++j) o.A[i * P + j] = 0;
    return true;
  }

  // Curvature d_e of the likelihood in every smooth coefficient after the
  // regression on X; with `rotate` along the principal axes of each block, in
  // which z, C and later T are then expressed.
  void curvature() {
    vector<double> R(q.Z, q.Z + (size_t)N * M);
    for (int n = 0; n < N; ++n) for (int i = 0; i < P; ++i) axpy(-X(n)[i], &o.C[(size_t)i * M], &R[(size_t)n * M], M);
    if (!q.rotate) {
      std::fill(o.d.begin(), o.d.end(), 0);
      for (int n = 0; n < N; ++n) { const double *z1 = &R[(size_t)n * M], w = W[n]; for (int e = 0; e < M; ++e) o.d[e] += w * z1[e] * z1[e]; }
      for (int l = 0; l < P; ++l) for (int e = 0; e < M; ++e) o.d[e] += prec[l] * o.C[(size_t)l * M + e] * o.C[(size_t)l * M + e];
      return;
    }
    for (int k = 0, v0 = 0; k < Q; v0 += q.block[k] * q.block[k], ++k) {
      const int m = q.block[k], a = at[k];
      vector<double> G(m * m, 0), V(m * m), w(m), u(m);
      for (int n = 0; n < N; ++n) { const double* z1 = &R[(size_t)n * M + a]; for (int i = 0; i < m; ++i) axpy(W[n] * z1[i], z1, &G[i * m], m); }
      for (int l = 0; l < P; ++l) { const double* c = &o.C[(size_t)l * M + a]; for (int i = 0; i < m; ++i) axpy(prec[l] * c[i], c, &G[i * m], m); }
      eigen(G.data(), V.data(), w.data(), m);
      auto turn = [&](double* x) {   // x <- V' x
        for (int j = 0; j < m; ++j) { u[j] = 0; for (int i = 0; i < m; ++i) u[j] += V[i * m + j] * x[i]; }
        std::copy(u.begin(), u.end(), x);
      };
      for (int e = 0; e < m; ++e) o.d[a + e] = std::max(w[e], 0.0);
      turn(&z[a]);
      for (int l = 0; l < P; ++l) turn(&o.C[(size_t)l * M + a]);
      std::copy(V.begin(), V.end(), o.V.begin() + v0);
    }
  }

  // Marginal of every log scale with the weights fixed, in closed form; moves tau
  // to the modes and returns the largest change.
  double update_scales(bool keep) {
    double change = 0;
    for (int k = 0; k < Q; ++k) {
      double* f = &prof[(size_t)k * NG];
      int best = 0;
      for (int i = 0; i < NG; ++i) {
        const double s2 = std::exp(2 * grid_at(i));
        double l = 0;
        LogDet det;
        for (int e = at[k]; e < at[k + 1]; ++e) { const double v = 1 + s2 * o.d[e]; det.add(v); l += 0.5 * t[e] * t[e] * s2 / v; }
        f[i] = l + det.get() + q.log_prior(k, grid_at(i));
        if (f[i] > f[best]) best = i;
      }
      double nt = grid_at(best);
      if (best > 0 && best < NG - 1) {
        const double a = f[best - 1] - 2 * f[best] + f[best + 1];
        if (a < 0) nt += 0.25 * 0.5 * (f[best - 1] - f[best + 1]) / a;
      }
      change = std::max(change, std::fabs(nt - tau[k]));
      if (!keep) tau[k] = nt;
    }
    return change;
  }

  bool run() {
    constexpr int ROUNDS = 12;
    const bool dual = M > 0 && (double)N * N * N / 6 < 0.5 * (double)F * F * N + (double)F * F * F / 6;
    if (dual) make_gram();
    vector<double> e2(N);
    for (int it = 0; it < ROUNDS; ++it) {
      o.rounds = it + 1;
      for (int k = 0; k < Q; ++k) s[k] = std::exp(tau[k]);
      for (int n = 0; n < N; ++n) {
        const double p = 1 / (1 + std::exp(-eta[n]));
        W[n] = std::max(p * (1 - p), 1e-10);
        r[n] = W[n] * (eta[n] - x0[n]) + q.y[n] - p;
      }
      if (!(dual ? solve_dual(e2) : solve_primal(e2))) return false;
      double de = 0;
      for (int n = 0; n < N; ++n) de = std::max(de, std::fabs(e2[n] - eta[n]));
      if (!std::isfinite(de)) return false;
      const double step = de > 6 ? 6 / de : 1;
      for (int n = 0; n < N; ++n) eta[n] += step * (e2[n] - eta[n]);
      if (!regress()) return false;
      o.m0 = beta;
      double change = 0;
      if (M) {
        curvature();
        for (int k = 0; k < Q; ++k) for (int e = at[k]; e < at[k + 1]; ++e) {
          t[e] = z[e] * (1 + s[k] * s[k] * o.d[e]) / s[k];
          for (int l = 0; l < P; ++l) o.m0[l] += o.C[(size_t)l * M + e] * s[k] * z[e];
        }
        change = update_scales(it == ROUNDS - 1);
      }
      if (it >= 2 && de < 1e-2 && change < 0.05) break;
    }
    for (int e = 0; e < M; ++e) o.g[e] = o.d[e] > 1e-12 ? t[e] / std::sqrt(o.d[e]) : 0;
    double tg[NG];
    for (int i = 0; i < NG; ++i) tg[i] = grid_at(i);
    for (int k = 0; k < Q; ++k) {
      double* seg = &o.seg[(size_t)k * MAP_SEGMENTS * 4];
      if (!quantile_map(tg, &prof[(size_t)k * NG], NG, seg)) linear_map(tau[k], 1, seg);
    }
    auto finite = [](const vector<double>& v) { return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }); };
    return finite(o.d) && finite(o.g) && finite(o.C) && finite(o.A) && finite(o.m0) && finite(o.seg);
  }
};
}  // namespace

void fit_linear(const LinearProblem& p, LinearMap& out) {
  LinearFit f(p, out);
  if (p.N > 0 && f.run()) out.ok = true; else f.identity();
}

// ==== GP ========================================================================

// Polynomials in x that are orthonormal with the weights w: a stable basis for the
// smooth functions of one covariate. P[n][K]; zero columns once x has no more
// distinct values.
static void orthonormal_polynomials(const double* x, const double* w, int N, int K, double* P) {
  vector<double> a(N), c(N);
  double s = 0;
  for (int n = 0; n < N; ++n) s += w[n];
  for (int n = 0; n < N; ++n) a[n] = 1 / std::sqrt(s);
  for (int k = 0; k < K; ++k) {
    for (int n = 0; n < N; ++n) P[(size_t)n * K + k] = a[n];
    if (k == K - 1) break;
    double q0 = 0, q = 0;
    for (int n = 0; n < N; ++n) { c[n] = x[n] * a[n]; q0 += w[n] * c[n] * c[n]; }
    for (int rep = 0; rep < 2; ++rep) for (int j = k; j >= 0; --j) {
      double d = 0;
      for (int n = 0; n < N; ++n) d += w[n] * c[n] * P[(size_t)n * K + j];
      for (int n = 0; n < N; ++n) c[n] -= d * P[(size_t)n * K + j];
    }
    for (int n = 0; n < N; ++n) q += w[n] * c[n] * c[n];
    q = q > 1e-24 * q0 && q > 1e-280 ? 1 / std::sqrt(q) : 0;
    for (int n = 0; n < N; ++n) a[n] = c[n] * q;
  }
}
// One-sided Jacobi on the rows of X (m x n): afterwards E' X_old has orthogonal
// rows. Starting from the E of a neighbour keeps the axes continuous.
static void orthogonalise_rows(double* X, double* E, int m, int n, double floor) {
  for (int sweep = 0; sweep < 40; ++sweep) {
    double worst = 0;
    for (int p = 0; p < m - 1; ++p) for (int q = p + 1; q < m; ++q) {
      double *a = X + p * n, *b = X + q * n;
      const double pp = dot(a, a, n), qq = dot(b, b, n), pq = dot(a, b, n), size = std::sqrt(pp * qq);
      if (pp <= floor || qq <= floor || std::fabs(pq) <= 1e-15 * size) continue;
      worst = std::max(worst, std::fabs(pq) / size);
      double c, s;
      jacobi_angle(pp, qq, pq, c, s);
      rotate(a, b, n, 1, c, s);
      rotate(E + p, E + q, m, m, c, s);
    }
    if (worst < 1e-12) break;
  }
}

// The covariate behind a row of sines sin(j theta): cos(theta) = u_2 / (2 u_1).
// Centred at its mean, or at the centre of the box, where theta = pi / 2.
static void covariate(const double* F, const double* f2, int N, int K, vector<double>& x, bool box = false) {
  double m = 0, s = 0;
  for (int n = 0; n < N; ++n) {
    const double u1 = F[(size_t)n * K], u2 = F[(size_t)n * K + 1], c = u1 != 0 ? u2 / (2 * u1) : 0;
    x[n] = std::acos(std::max(-1.0, std::min(1.0, c))) / std::sqrt(f2[0]);
    m += x[n] / N;
  }
  if (box) m = 1.5707963267948966 / std::sqrt(f2[0]);
  for (double& v : x) { v -= m; s = std::max(s, std::fabs(v)); }
  for (double& v : x) v /= s > 0 ? s : 1;
}

namespace {
struct Axis {   // the sines of one covariate, reduced to R columns
  int N, K, R;
  const double *F, *f2;       // F[N][K], squared frequencies
  vector<double> Q, B;        // F ~ Q B, Q[N][R] orthonormal in the weights
  double cut = 0;

  // The R directions that matter most when the sines have the sizes `shape`.
  void reduce(const double* x, const double* w, const double* shape) {
    const int np = std::max(24, R + 1);
    vector<double> Pm((size_t)N * np), C(np * K, 0), E(np * np, 0), size(np);
    orthonormal_polynomials(x, w, N, np, Pm.data());
    for (int n = 0; n < N; ++n) for (int a = 0; a < np; ++a) axpy(w[n] * Pm[(size_t)n * np + a], F + (size_t)n * K, &C[a * K], K);
    vector<double> X(C);
    double total = 0;
    for (int a = 0; a < np; ++a) { E[a * np + a] = 1; for (int j = 0; j < K; ++j) { double& v = X[a * K + j]; v *= shape[j]; total += v * v; } }
    orthogonalise_rows(X.data(), E.data(), np, K, 1e-30 * total);
    vector<int> o(np);
    for (int a = 0; a < np; ++a) { o[a] = a; size[a] = dot(&X[a * K], &X[a * K], K); }
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return size[a] > size[b]; });
    cut = std::sqrt(size[o[R]] / size[o[0]]);
    Q.assign((size_t)N * R, 0);
    B.assign(R * K, 0);
    for (int r = 0; r < R; ++r) for (int a = 0; a < np; ++a) {
      const double e = E[a * np + o[r]];
      for (int n = 0; n < N; ++n) Q[(size_t)n * R + r] += Pm[(size_t)n * np + a] * e;
      axpy(e, &C[a * K], &B[r * K], K);
    }
  }
  // The same with R / 2 even functions of x, the distance from the centre of the box, and
  // then R / 2 odd ones. The sines are even and odd in turn, so each uses its own half.
  void reduce_split(const double* x, const double* w, const double* shape) {
    const int H = R / 2, np = std::max(16, H + 4);
    vector<double> Pm((size_t)N * np), C(np * K), E(np * np), size(np), u(N), v(N), X;
    for (int n = 0; n < N; ++n) u[n] = x[n] * x[n];
    Q.assign((size_t)N * R, 0);
    B.assign(R * K, 0);
    for (int odd = 0; odd < 2; ++odd) {
      for (int n = 0; n < N; ++n) v[n] = odd ? w[n] * u[n] : w[n];
      orthonormal_polynomials(u.data(), v.data(), N, np, Pm.data());
      if (odd) for (int n = 0; n < N; ++n) for (int a = 0; a < np; ++a) Pm[(size_t)n * np + a] *= x[n];
      std::fill(C.begin(), C.end(), 0); std::fill(E.begin(), E.end(), 0);
      for (int n = 0; n < N; ++n) for (int a = 0; a < np; ++a) axpy(w[n] * Pm[(size_t)n * np + a], F + (size_t)n * K, &C[a * K], K);
      double total = 0;
      for (int a = 0; a < np; ++a) for (int j = 1 - odd; j < K; j += 2) C[a * K + j] = 0;
      X = C;
      for (int a = 0; a < np; ++a) { E[a * np + a] = 1; for (int j = 0; j < K; ++j) { double& y = X[a * K + j]; y *= shape[j]; total += y * y; } }
      orthogonalise_rows(X.data(), E.data(), np, K, 1e-30 * total);
      vector<int> o(np);
      for (int a = 0; a < np; ++a) { o[a] = a; size[a] = dot(&X[a * K], &X[a * K], K); }
      std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return size[a] > size[b]; });
      for (int r = 0; r < H; ++r) for (int a = 0; a < np; ++a) {
        const double e = E[a * np + o[r]];
        for (int n = 0; n < N; ++n) Q[(size_t)n * R + odd * H + r] += Pm[(size_t)n * np + a] * e;
        axpy(e, &C[a * K], &B[(odd * H + r) * K], K);
      }
    }
  }
  // On a grid of log l: principal axes E[g][a][i] of B S(l), their sizes D[g][i]
  // and the matching unit vectors O[g][i][K] among the sines.
  void frames(const vector<double>& gr, vector<double>& E, vector<double>& D, vector<double>& O) const {
    const int G = (int)gr.size();
    E.assign((size_t)G * R * R, 0); D.assign((size_t)G * R, 0); O.assign((size_t)G * R * K, 0);
    vector<double> e(R * R, 0), X(R * K), S(K);
    for (int i = 0; i < R; ++i) e[i * R + i] = 1;
    for (int g = 0; g < G; ++g) {
      const double l2 = std::exp(2 * gr[g]) / 4;
      for (int j = 0; j < K; ++j) S[j] = std::exp(-l2 * f2[j]);
      std::fill(X.begin(), X.end(), 0);
      for (int a = 0; a < R; ++a) for (int i = 0; i < R; ++i) axpy(e[a * R + i], &B[a * K], &X[i * K], K);
      double total = 0;
      for (int i = 0; i < R; ++i) for (int j = 0; j < K; ++j) { double& v = X[i * K + j]; v *= S[j]; total += v * v; }
      orthogonalise_rows(X.data(), e.data(), R, K, 1e-26 * total);
      const double lim = 1e-11 * std::sqrt(total);
      double* Og = &O[(size_t)g * R * K];
      vector<char> tiny(R, 0);
      for (int i = 0; i < R; ++i) {
        const double d = std::sqrt(dot(&X[i * K], &X[i * K], K));
        D[(size_t)g * R + i] = std::max(d, lim);
        tiny[i] = !(d > lim);
        if (!tiny[i]) for (int j = 0; j < K; ++j) Og[i * K + j] = X[i * K + j] / d;
        else if (g) std::copy(Og + i * K - (ptrdiff_t)R * K, Og + (i + 1) * K - (ptrdiff_t)R * K, Og + i * K);
      }
      // axes that have vanished keep their direction, made orthogonal to the others
      for (int i = 0; i < R; ++i) if (tiny[i] && g) {
        double* oi = Og + i * K;
        for (int r = 0; r < R; ++r) if (r != i) axpy(-dot(oi, Og + r * K, K), Og + r * K, oi, K);
        const double size = std::sqrt(dot(oi, oi, K));
        if (size > 1e-6) for (int j = 0; j < K; ++j) oi[j] /= size;
      }
      std::copy(e.begin(), e.end(), E.begin() + (size_t)g * R * R);
    }
  }
};

struct GpFit {
  static constexpr double C0 = 2.5066282746310002;   // sqrt(2 pi)
  const GpProblem& q;
  GpMap& o;
  const int N, R, RR;
  int L;
  vector<int> pi, pj;                               // sampled pairs
  vector<double> U, V, x1, x2;                      // scaled sines, covariates
  vector<double> eta, W, w, c1, score;              // c1 = Q1' W Q2 / sum W: means of the products
  double kap = 0, p0;                               // sum of the weights, prior precision of the intercept
  Axis a1, a2;
  vector<double> E1, D1, O1, E2, D2, O2, cgr, prof;
  double log_sd = -0.5, log_ls;

  GpFit(const GpProblem& q_, GpMap& o_) : q(q_), o(o_), N(q_.N), R(q_.R), RR(q_.R * q_.R), U(q_.U, q_.U + (size_t)q_.N * q_.K),
      V(q_.V, q_.V + (size_t)q_.N * q_.K), x1(q_.N), x2(q_.N), eta(q_.N, start_eta(q_.y, q_.N)), W(q_.N), w(q_.N), c1(RR), score(RR), cgr(36) {
    for (int j = 0; j < R; ++j) for (int i = 0; i < q.count[j]; ++i) { pi.push_back(i); pj.push_back(j); }
    L = (int)pi.size();
    p0 = q.ps > 0 ? 1 / (q.ps * q.ps) : 1e-4;
    log_ls = std::min(std::max(-0.7, q.lo), q.hi);
    for (size_t i = 0; i < cgr.size(); ++i) cgr[i] = q.lo + (q.hi - q.lo) * i / (cgr.size() - 1);
    covariate(U.data(), q.f1, N, q.K, x1);
    covariate(V.data(), q.f2, N, q.K, x2);
    a1.N = a2.N = N; a1.K = a2.K = q.K; a1.R = a2.R = R; a1.F = U.data(); a2.F = V.data(); a1.f2 = q.f1; a2.f2 = q.f2;
  }
  // In the frames e1, e2: the score t and the curvature d of every coefficient,
  // after the intercept has been projected out.
  void rotate_scores(const double* e1, const double* e2, vector<double>& t, vector<double>& d) const {
    vector<double> a(RR, 0), b(RR, 0);
    t.assign(RR, 0); d.assign(RR, 0);
    for (int s = 0; s < R; ++s) for (int i = 0; i < R; ++i) { axpy(e1[s * R + i], &score[s * R], &a[i * R], R); axpy(e1[s * R + i], &c1[s * R], &b[i * R], R); }
    for (int i = 0; i < R; ++i) for (int s = 0; s < R; ++s) { axpy(a[i * R + s], e2 + s * R, &t[i * R], R); axpy(b[i * R + s], e2 + s * R, &d[i * R], R); }
    for (double& v : d) { const double c2 = std::min(v * v, 1.0); v = kap * (1 - c2) + p0 * c2; }
  }
  // log p(y | sd, l) + priors at node g for all sd of the grid
  void marginal(const vector<double>& gr, int g, const vector<double>& t, const vector<double>& d, double* f) const {
    vector<double> l2(L);
    for (int e = 0; e < L; ++e) { const double v = D1[(size_t)g * R + pi[e]] * D2[(size_t)g * R + pj[e]]; l2[e] = v * v; }
    const double lpl = q.log_prior_ls(gr[g]);
    for (int k = 0; k < NG; ++k) {
      const double s2 = std::exp(2 * (std::log(C0) + gr[g] + grid_at(k)));
      double l = 0;
      LogDet det;
      for (int e = 0; e < L; ++e) {
        const int m = pi[e] * R + pj[e];
        const double a = s2 * l2[e], v = 1 + a * d[m];
        det.add(v);
        l += 0.5 * t[m] * t[m] * a / v;
      }
      f[k] = l + det.get() + q.log_prior_sd(grid_at(k)) + lpl;
    }
  }

  // One round: weights, reduced bases, mode at the current scales, scores, scales.
  // Returns the change, or a negative number if the solve fails.
  double round(double& de) {
    const int F = L + 1, NC = (int)cgr.size();
    const double shortest = std::exp(2 * q.lo) / 4;
    kap = 0;
    for (int n = 0; n < N; ++n) { const double p = 1 / (1 + std::exp(-eta[n])); W[n] = std::max(p * (1 - p), 1e-10); kap += W[n]; }
    for (int n = 0; n < N; ++n) w[n] = W[n] / kap;
    vector<double> s1(q.K), s2(q.K);
    for (int j = 0; j < q.K; ++j) { s1[j] = std::exp(-shortest * q.f1[j]); s2[j] = std::exp(-shortest * q.f2[j]); }
    a1.reduce(x1.data(), w.data(), s1.data());
    a2.reduce(x2.data(), w.data(), s2.data());
    a1.frames(cgr, E1, D1, O1);
    a2.frames(cgr, E2, D2, O2);
    std::fill(c1.begin(), c1.end(), 0);
    for (int n = 0; n < N; ++n) for (int a = 0; a < R; ++a) axpy(w[n] * a1.Q[(size_t)n * R + a], &a2.Q[(size_t)n * R], &c1[a * R], R);

    int g = 0;
    for (int i = 1; i < NC; ++i) if (std::fabs(cgr[i] - log_ls) < std::fabs(cgr[g] - log_ls)) g = i;
    const double *e1 = &E1[(size_t)g * RR], *e2 = &E2[(size_t)g * RR], amp = C0 * std::exp(cgr[g] + log_sd);
    vector<double> lam(L), A((size_t)N * F), H((size_t)F * F, 0), rhs(F, 0), f1(R), f2(R), e2n(N), t, d;
    for (int e = 0; e < L; ++e) lam[e] = amp * D1[(size_t)g * R + pi[e]] * D2[(size_t)g * R + pj[e]];
    for (int n = 0; n < N; ++n) {
      double* a = &A[(size_t)n * F];
      std::fill(f1.begin(), f1.end(), 0); std::fill(f2.begin(), f2.end(), 0);
      for (int s = 0; s < R; ++s) { axpy(a1.Q[(size_t)n * R + s], e1 + s * R, f1.data(), R); axpy(a2.Q[(size_t)n * R + s], e2 + s * R, f2.data(), R); }
      a[0] = 1;
      for (int e = 0; e < L; ++e) a[1 + e] = lam[e] * f1[pi[e]] * f2[pj[e]];
      const double p = 1 / (1 + std::exp(-eta[n]));
      axpy(W[n] * (eta[n] - q.pm) + q.y[n] - p, a, rhs.data(), F);
      for (int i = 0; i < F; ++i) axpy(W[n] * a[i], a, &H[(size_t)i * F], i + 1);
    }
    for (int i = 0; i < F; ++i) H[(size_t)i * F + i] += i ? 1.0 : p0;
    if (!cholesky(H.data(), F)) return -1;
    cholesky_solve(H.data(), F, rhs.data());
    de = 0;
    for (int n = 0; n < N; ++n) { e2n[n] = q.pm + dot(&A[(size_t)n * F], rhs.data(), F); de = std::max(de, std::fabs(e2n[n] - eta[n])); }
    if (!std::isfinite(de)) return -1;
    const double step = de > 6 ? 6 / de : 1;
    const vector<double> old(eta);
    for (int n = 0; n < N; ++n) eta[n] += step * (e2n[n] - eta[n]);

    // Score of the working model on the fixed bases: residuals plus curvature, so
    // that the diagonal model has the same mode.
    rotate_scores(e1, e2, t, d);
    vector<double> G(RR, 0), tmp(RR, 0), T(RR, 0);
    for (int e = 0; e < L; ++e) G[pi[e] * R + pj[e]] = d[pi[e] * R + pj[e]] * lam[e] * rhs[1 + e];
    for (int s = 0; s < R; ++s) for (int i = 0; i < R; ++i) axpy(e1[s * R + i], &G[i * R], &tmp[s * R], R);
    for (int a = 0; a < R; ++a) for (int s = 0; s < R; ++s) T[a * R + s] = dot(&tmp[a * R], e2 + s * R, R);
    for (int n = 0; n < N; ++n) {
      const double p = 1 / (1 + std::exp(-old[n])), res = q.y[n] - p - W[n] * (e2n[n] - old[n]);
      for (int a = 0; a < R; ++a) axpy(res * a1.Q[(size_t)n * R + a], &a2.Q[(size_t)n * R], &T[a * R], R);
    }
    score = T;
    // intercept at the mode + <c1, T> = weighted mean of the linear predictor
    std::fill(G.begin(), G.end(), 0);
    for (int e = 0; e < L; ++e) G[pi[e] * R + pj[e]] = lam[e] * rhs[1 + e];
    std::fill(tmp.begin(), tmp.end(), 0);
    for (int s = 0; s < R; ++s) for (int i = 0; i < R; ++i) axpy(e1[s * R + i], &G[i * R], &tmp[s * R], R);
    double m = q.pm + rhs[0];
    for (int a = 0; a < R; ++a) for (int b = 0; b < R; ++b) m += c1[a * R + b] * dot(&tmp[a * R], e2 + b * R, R);
    o.m0 = m;
    o.A = 1 / std::sqrt(kap + p0);

    prof.assign((size_t)NC * NG, 0);
    for (int i = 0; i < NC; ++i) { rotate_scores(&E1[(size_t)i * RR], &E2[(size_t)i * RR], t, d); marginal(cgr, i, t, d, &prof[(size_t)i * NG]); }
    const int best = (int)(std::max_element(prof.begin(), prof.end()) - prof.begin());
    const double nl = cgr[best / NG], ns = grid_at(best % NG), change = std::fabs(nl - log_ls) + std::fabs(ns - log_sd);
    log_ls = nl;
    log_sd = ns;
    return change;
  }

  // Map of one log scale from its marginal density on a grid. Values that are too
  // unlikely to matter are left out: their logs are noise.
  static void scale_map_of(const vector<double>& x, const vector<double>& p, int stride_to, double centre, double slope, double* seg) {
    const double top = *std::max_element(p.begin(), p.end());
    int a = 0, b = (int)x.size() - 1;
    while (a < b - 7 && p[a] < 1e-15 * top) ++a;
    while (b > a + 7 && p[b] < 1e-15 * top) --b;
    vector<double> gx, lp;
    const int step = std::max(1, (b - a) / stride_to);
    for (int i = a; i <= b; i += step) { gx.push_back(x[i]); lp.push_back(std::log(std::max(p[i], 1e-300))); }
    if (!quantile_map(gx.data(), lp.data(), (int)gx.size(), seg)) linear_map(centre, slope, seg);
  }

  void tables() {
    const int G = q.nodes, K = q.K, ne = 4 * RR + 2 * R + 2 * R * K;
    vector<double> gr(G), v((size_t)G * ne), t, d;
    for (int i = 0; i < G; ++i) gr[i] = q.lo + (q.hi - q.lo) * i / (G - 1);
    a1.frames(gr, E1, D1, O1);
    a2.frames(gr, E2, D2, O2);
    prof.assign((size_t)G * NG, 0);
    for (int g = 0; g < G; ++g) {
      const double *e1 = &E1[(size_t)g * RR], *e2 = &E2[(size_t)g * RR];
      rotate_scores(e1, e2, t, d);
      marginal(gr, g, t, d, &prof[(size_t)g * NG]);
      double* x = &v[(size_t)g * ne];
      for (int i = 0; i < R; ++i) for (int a = 0; a < R; ++a) {
        const int m = i * R + a;
        x[m] = e1[a * R + i]; x[RR + m] = e2[a * R + i]; x[2 * RR + m] = t[m]; x[3 * RR + m] = d[m];
      }
      for (int i = 0; i < R; ++i) { x[4 * RR + i] = std::log(D1[(size_t)g * R + i]); x[4 * RR + R + i] = std::log(D2[(size_t)g * R + i]); }
      std::copy(&O1[(size_t)g * R * K], &O1[(size_t)g * R * K] + R * K, x + 4 * RR + 2 * R);
      std::copy(&O2[(size_t)g * R * K], &O2[(size_t)g * R * K] + R * K, x + 4 * RR + 2 * R + R * K);
    }
    // slopes at the nodes of the natural cubic splines through all entries
    vector<double> cp(G, 0.0), m((size_t)G * ne, 0);
    for (int g = 1; g < G - 1; ++g) {
      cp[g] = 1 / (4 - cp[g - 1]);
      const double *v0 = &v[(size_t)(g - 1) * ne], *v1 = v0 + ne, *v2 = v1 + ne, *m0 = &m[(size_t)(g - 1) * ne];
      double* m1 = &m[(size_t)g * ne];
      for (int e = 0; e < ne; ++e) m1[e] = (6 * (v2[e] - 2 * v1[e] + v0[e]) - m0[e]) * cp[g];
    }
    for (int g = G - 3; g > 0; --g) axpy(-cp[g], &m[(size_t)(g + 1) * ne], &m[(size_t)g * ne], ne);
    o.tab.resize((size_t)G * ne * 2);
    for (int g = 0; g < G; ++g) {
      const int h = std::min(g, G - 2);   // the last slope is the one at the end of the last piece
      const double *v0 = &v[(size_t)h * ne], *v1 = v0 + ne, *m0 = &m[(size_t)h * ne], *m1 = m0 + ne, *y = &v[(size_t)g * ne];
      float* out = &o.tab[(size_t)g * ne * 2];
      for (int e = 0; e < ne; ++e) {
        out[2 * e] = (float)y[e];
        out[2 * e + 1] = (float)(v1[e] - v0[e] + (g == h ? -(2 * m0[e] + m1[e]) : m0[e] + 2 * m1[e]) / 6);
      }
    }
    const double top = *std::max_element(prof.begin(), prof.end());
    vector<double> ml(G, 0), ms(NG, 0), sg(NG);
    for (int g = 0; g < G; ++g) for (int k = 0; k < NG; ++k) { const double p = std::exp(prof[(size_t)g * NG + k] - top); ml[g] += p; ms[k] += p; }
    for (int k = 0; k < NG; ++k) sg[k] = grid_at(k);
    o.seg.assign(2 * MAP_SEGMENTS * 4, 0);
    scale_map_of(sg, ms, NG, log_sd, 1, o.seg.data());
    scale_map_of(gr, ml, 40, log_ls, 0.5, &o.seg[MAP_SEGMENTS * 4]);
  }

  bool run() {
    for (int it = 0; it < 10; ++it) {
      double de;
      const vector<double> keep(eta);
      const double change = round(de);
      if (change < 0) {   // go on with the last round that worked
        if (it == 0) return false;
        eta = keep;
        break;
      }
      o.rounds = it + 1;
      if (it >= 2 && de < 2e-2 && change < 0.3) break;
    }
    tables();
    o.Q1 = a1.Q; o.Q2 = a2.Q; o.c1 = c1;
    o.cut = std::max(a1.cut, a2.cut);
    auto finite = [](const vector<double>& v) { return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }); };
    return finite(o.Q1) && finite(o.Q2) && finite(o.c1) && finite(o.seg) && std::isfinite(o.m0) &&
      std::all_of(o.tab.begin(), o.tab.end(), [](float x) { return std::isfinite(x); });
  }
};
}  // namespace

void fit_gp(const GpProblem& p, GpMap& out) {
  GpFit f(p, out);
  out.ok = f.run();
}

// ==== GP of any kernel ==========================================================

// Householder: the symmetric matrix A becomes tridiagonal, with diagonal d and off-diagonal
// e, and t is rotated with it. A is destroyed.
static void tridiagonal(double* A, double* t, int n, double* d, double* e) {
  vector<double> v(n), p(n);
  for (int k = 0; k < n; ++k) {
    d[k] = A[(size_t)k * n + k];
    if (k == n - 1) break;
    const int m = n - k - 1;
    const double *x = A + (size_t)k * n + k + 1, size = dot(x, x, m);
    if (m == 1 || !(size > 1e-300)) { e[k] = x[0]; continue; }
    e[k] = x[0] > 0 ? -std::sqrt(size) : std::sqrt(size);
    const double b = 1 / (size - e[k] * x[0]);
    std::copy(x, x + m, v.begin());
    v[0] -= e[k];
    double* B = A + (size_t)(k + 1) * n + k + 1;
    for (int i = 0; i < m; ++i) p[i] = b * dot(B + (size_t)i * n, v.data(), m);
    axpy(-0.5 * b * dot(v.data(), p.data(), m), v.data(), p.data(), m);
    for (int i = 0; i < m; ++i) { axpy(-v[i], p.data(), B + (size_t)i * n, m); axpy(-p[i], v.data(), B + (size_t)i * n, m); }
    axpy(-b * dot(v.data(), t + k + 1, m), v.data(), t + k + 1, m);
  }
}
// Slopes at the nodes, per step, of the natural cubic splines through v[e], v[step + e],
// .. (n nodes) for the entries e < m.
static void spline_slopes(const double* v, int n, size_t step, int m, double* s) {
  vector<double> c(n);
  c[0] = 0.5;
  for (int e = 0; e < m; ++e) s[e] = 1.5 * (v[step + e] - v[e]);
  for (int i = 1; i < n; ++i) {
    const int next = std::min(i + 1, n - 1);
    const double *v0 = v + (i - 1) * step, *v1 = v + next * step, *before = s + (i - 1) * step;
    double* t = s + i * step;
    c[i] = 1 / ((i == n - 1 ? 2 : 4) - c[i - 1]);
    for (int e = 0; e < m; ++e) t[e] = (3 * (v1[e] - v0[e]) - before[e]) * c[i];
  }
  for (int i = n - 2; i >= 0; --i) axpy(-c[i], s + (i + 1) * step, s + i * step, m);
}

namespace {
// f = phi T with P products phi of the reduced bases, T = a L x, x ~ N(0, I), where a and
// L L' = cov(T / a) depend on the scales; see brmscuda_map_hsgp.cuh.
struct HsgpFit {
  const HsgpProblem& q;
  HsgpMap& o;
  const int N, K, R, P, BL, PB, G;
  vector<double> x1, x2, eta, W, w, phi;     // covariates, linear predictor, weights, products [N][P]
  vector<double> pp1, pp2;                   // products of the rows of B1 and of B2, [R (R + 1) / 2][K]
  vector<double> H, h, r;                    // curvature and score of T, the intercept integrated out; sum W phi
  double kap = 0, rb = 0, p0;                // sums of W and of the working residuals, prior precision of the intercept
  Axis a1, a2;
  vector<vector<double>> chol;               // L at the nodes that have been needed
  vector<double> M, X, t, prof;              // L' H L, L' r; log marginals [G][NG]
  vector<int> act;                           // coordinates the data say something about

  HsgpFit(const HsgpProblem& q_, HsgpMap& o_) : q(q_), o(o_), N(q_.N), K(q_.K), R(q_.R), P(q_.P), BL(q_.BL), PB(q_.P / q_.BL), G(q_.nodes[0] * q_.nodes[1]),
      x1(q_.N), x2(q_.N), eta(q_.N, start_eta(q_.y, q_.N)), W(q_.N), w(q_.N), phi((size_t)q_.N * q_.P), H((size_t)P * P), h(P), r(P),
      M((size_t)P * P), X((size_t)P * P), t(P) {
    p0 = q.ps > 0 ? 1 / (q.ps * q.ps) : 1e-4;
    covariate(q.U, q.f1, N, K, x1, BL == 4);
    covariate(q.V, q.f2, N, K, x2, BL == 4);
    a1.N = a2.N = N; a1.K = a2.K = K; a1.R = a2.R = R; a1.F = q.U; a2.F = q.V; a1.f2 = q.f1; a2.f2 = q.f2;
  }
  static int tri(int a, int b) { return a >= b ? a * (a + 1) / 2 + b : b * (b + 1) / 2 + a; }
  double log_l(int s, int i) const { return q.lo[s] + (q.hi[s] - q.lo[s]) * i / (q.nodes[s] - 1); }
  void scales(int g, double& l1, double& l2) const {
    l1 = log_l(0, g / q.nodes[1]);
    l2 = q.LS == 2 ? log_l(1, g % q.nodes[1]) : l1;
  }
  // Spectral density relative to its largest value, [sine of covariate 2][sine of covariate 1].
  void spectrum(double l1, double l2, double* s) const {
    const double e1 = std::exp(2 * l1), e2 = std::exp(2 * l2), q0 = e1 * q.f1[0] + e2 * q.f2[0];
    for (int l = 0; l < K; ++l) for (int k = 0; k < K; ++k) {
      const double x = e1 * q.f1[k] + e2 * q.f2[l];
      double v;
      if (q.nu2 == 0) v = std::exp(0.5 * (q0 - x));
      else {   // to the power 1 + nu
        const double b = (q.nu2 + q0) / (q.nu2 + x);
        v = std::sqrt(b);
        for (int i = 0; i < q.nu2 + 1; i += 2) v *= b;
      }
      s[l * K + k] = v;
    }
  }
  double log_amplitude(int g) const {   // log(a / sd)
    double l1, l2;
    scales(g, l1, l2);
    const double q0 = std::exp(2 * l1) * q.f1[0] + std::exp(2 * l2) * q.f2[0];
    return q.log_c0 + 0.5 * (l1 + l2) - (q.nu2 ? 0.25 * (2 + q.nu2) * std::log(q.nu2 + q0) : 0.25 * q0);
  }

  void weights() {
    kap = 0;
    for (int n = 0; n < N; ++n) { const double p = 1 / (1 + std::exp(-eta[n])); W[n] = std::max(p * (1 - p), 1e-10); kap += W[n]; }
    for (int n = 0; n < N; ++n) w[n] = W[n] / kap;
  }
  // Both reduced bases and the P products that matter most at a length-scale of 0.1, the
  // largest first: then the columns of L are close to the principal axes.
  void basis() {
    vector<double> s(K * K), s1(K, 0), s2(K, 0), va(R * R, 0);
    spectrum(std::log(0.1), std::log(0.1), s.data());
    for (int l = 0; l < K; ++l) for (int k = 0; k < K; ++k) { s1[k] += s[l * K + k]; s2[l] += s[l * K + k]; }
    for (int k = 0; k < K; ++k) { s1[k] = std::sqrt(s1[k]); s2[k] = std::sqrt(s2[k]); }
    if (BL == 4) { a1.reduce_split(x1.data(), w.data(), s1.data()); a2.reduce_split(x2.data(), w.data(), s2.data()); }
    else { a1.reduce(x1.data(), w.data(), s1.data()); a2.reduce(x2.data(), w.data(), s2.data()); }
    auto products = [&](const vector<double>& B, vector<double>& pp) {
      pp.resize((size_t)R * (R + 1) / 2 * K);
      for (int a = 0; a < R; ++a) for (int b = 0; b <= a; ++b) for (int k = 0; k < K; ++k) pp[tri(a, b) * K + k] = B[a * K + k] * B[b * K + k];
    };
    products(a1.B, pp1);
    products(a2.B, pp2);
    for (int a = 0; a < R; ++a) for (int b = 0; b < R; ++b) for (int l = 0; l < K; ++l)
      va[a * R + b] += pp2[tri(b, b) * K + l] * dot(&pp1[tri(a, a) * K], &s[l * K], K);
    vector<int> order(R * R);
    for (int i = 0; i < R * R; ++i) order[i] = i;
    // block of a product: whether its functions of covariate 1 and of covariate 2 are odd
    auto block = [&](int i) { return BL == 1 ? 0 : i / R / (R / 2) + 2 * (i % R / (R / 2)); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return block(a) != block(b) ? block(a) < block(b) : va[a] > va[b]; });
    for (int b = 1; b < BL; ++b) for (int e = 0; e < PB; ++e) order[b * PB + e] = order[b * (R * R / 4) + e];
    if (BL == 4) {
      double all = 0, kept = 0;
      std::fill(s1.begin(), s1.end(), 0); std::fill(s2.begin(), s2.end(), 0);
      for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) {
        const double u = q.U[(size_t)n * K + k], v = q.V[(size_t)n * K + k];
        s1[k] += w[n] * u * u; s2[k] += w[n] * v * v;
      }
      for (int l = 0; l < K; ++l) all += s2[l] * dot(s1.data(), &s[l * K], K);
      for (int e = 0; e < P; ++e) kept += va[order[e]];
      o.left = std::sqrt(std::max(0.0, 1 - kept / all));
    }
    o.pi.resize(P); o.pj.resize(P);
    double size = 0;
    for (int e = 0; e < P; ++e) {
      o.pi[e] = order[e] / R; o.pj[e] = order[e] % R;
      double u = 0, v = 0;
      for (int k = 0; k < K; ++k) { u += pp1[tri(o.pi[e], o.pi[e]) * K + k]; v += pp2[tri(o.pj[e], o.pj[e]) * K + k]; }
      size += u * v;
    }
    o.delta = (float)(3e-6 * std::sqrt(size));
    for (int n = 0; n < N; ++n) for (int e = 0; e < P; ++e) phi[(size_t)n * P + e] = a1.Q[(size_t)n * R + o.pi[e]] * a2.Q[(size_t)n * R + o.pj[e]];
    chol.assign(G, vector<double>());
  }
  void system() {
    std::fill(H.begin(), H.end(), 0); std::fill(h.begin(), h.end(), 0); std::fill(r.begin(), r.end(), 0);
    rb = 0;
    for (int n = 0; n < N; ++n) {
      const double *f = &phi[(size_t)n * P], g = W[n] * (eta[n] - q.pm) + q.y[n] - 1 / (1 + std::exp(-eta[n]));
      rb += g;
      axpy(W[n], f, h.data(), P);
      axpy(g, f, r.data(), P);
      for (int i = 0; i < P; ++i) axpy(W[n] * f[i], f, &H[(size_t)i * P], i + 1);
    }
    for (int i = 0; i < P; ++i) axpy(-h[i] / (kap + p0), h.data(), &H[(size_t)i * P], i + 1);
    for (int i = 0; i < P; ++i) for (int j = 0; j < i; ++j) H[(size_t)j * P + i] = H[(size_t)i * P + j];
    axpy(-rb / (kap + p0), h.data(), r.data(), P);
  }
  const double* factor(int g) {   // the blocks of L at a node, [PB][PB] each; nullptr if it cannot be computed
    vector<double>& L = chol[g];
    if (L.empty()) {
      double l1, l2;
      scales(g, l1, l2);
      vector<double> s(K * K), m((size_t)R * (R + 1) / 2 * K);
      spectrum(l1, l2, s.data());
      for (int a = 0; a < R * (R + 1) / 2; ++a) for (int l = 0; l < K; ++l) m[a * K + l] = dot(&pp1[a * K], &s[l * K], K);
      L.assign((size_t)P * PB, 0);
      for (int b = 0; b < BL; ++b) {
        double* Lb = &L[(size_t)b * PB * PB];
        const int *i = &o.pi[b * PB], *j = &o.pj[b * PB];
        for (int e = 0; e < PB; ++e) {
          for (int f = 0; f <= e; ++f) Lb[(size_t)e * PB + f] = dot(&m[tri(i[e], i[f]) * K], &pp2[tri(j[e], j[f]) * K], K);
          Lb[(size_t)e * PB + e] += o.delta * o.delta;
        }
        if (!cholesky(Lb, PB)) { L.clear(); return nullptr; }
      }
    }
    return L.data();
  }
  bool project(int g) {   // M = L' H L, t = L' r
    const double* L = factor(g);
    if (!L) return false;
    std::fill(X.begin(), X.end(), 0); std::fill(M.begin(), M.end(), 0); std::fill(t.begin(), t.end(), 0);
    for (int i = 0; i < P; ++i) for (int m = 0; m < P; ++m) axpy(H[(size_t)i * P + m], L + (size_t)m * PB, &X[(size_t)i * P + m / PB * PB], m % PB + 1);
    for (int m = 0; m < P; ++m) for (int i = m / PB * PB; i <= m; ++i) axpy(L[(size_t)m * PB + i % PB], &X[(size_t)m * P], &M[(size_t)i * P], i + 1);
    for (int i = 0; i < P; ++i) for (int j = 0; j < i; ++j) M[(size_t)j * P + i] = M[(size_t)i * P + j];
    for (int i = 0; i < P; ++i) axpy(r[i], L + (size_t)i * PB, &t[i / PB * PB], i % PB + 1);
    act.clear();
    const double a2 = std::exp(2 * (2.5 + log_amplitude(g)));   // for sd = 12
    for (int i = 0; i < P; ++i) if (BL == 1 || a2 * M[(size_t)i * P + i] > 1e-4) act.push_back(i);
    return true;
  }
  // log p(y | sd, l) + priors at node g for all sd of the grid, after project(g)
  void marginal(int g, double* f) {
    const int n = std::max(1, (int)act.size());
    vector<double> A((size_t)n * n, 0), u(n, 0), d(n), e(n);
    active(A.data(), u.data());
    tridiagonal(A.data(), u.data(), n, d.data(), e.data());
    double l1, l2;
    scales(g, l1, l2);
    const double la = log_amplitude(g), lp = q.log_prior_ls(0, l1) + (q.LS == 2 ? q.log_prior_ls(1, l2) : 0);
    for (int k = 0; k < NG; ++k) {
      const double a2 = std::exp(2 * (grid_at(k) + la));
      double v = 1 + a2 * d[0], x = u[0], quad = x * x / v;
      LogDet det;
      det.add(v);
      for (int i = 1; i < n; ++i) {
        const double c = a2 * e[i - 1] / v;
        v = 1 + a2 * d[i] - c * a2 * e[i - 1];
        x = u[i] - c * x;
        quad += x * x / v;
        det.add(v);
      }
      f[k] = 0.5 * a2 * quad + det.get() + q.log_prior_sd(grid_at(k)) + lp;
    }
  }
  void active(double* A, double* u) const {   // the parts of M and t for the coordinates in act
    const int n = (int)act.size();
    for (int i = 0; i < n; ++i) { u[i] = t[act[i]]; for (int j = 0; j < n; ++j) A[(size_t)i * n + j] = M[(size_t)act[i] * P + act[j]]; }
  }
  bool mode(double a, vector<double>& z) const {   // of x / a, after project()
    const int n = (int)act.size();
    vector<double> A((size_t)n * n), u(n);
    active(A.data(), u.data());
    for (double& v : A) v *= a * a;
    for (int i = 0; i < n; ++i) A[(size_t)i * n + i] += 1;
    if (!cholesky(A.data(), n)) return false;
    cholesky_solve(A.data(), n, u.data());
    z = t;
    for (int i = 0; i < n; ++i) z[act[i]] = u[i];
    return true;
  }

  // Scales with the largest marginal among every second node (4 blocks: every fourth one,
  // later upwards from the last), then the linear predictor at the mode for these scales.
  bool round(double& de, int& best) {
    vector<double> f(NG), z, T(P, 0), e2(N);
    double top = -INFINITY;
    int node = 0, k = 0;
    vector<char> seen(G, 0);
    auto look = [&](int i, int j) {
      if (i < 0 || j < 0 || i >= q.nodes[0] || j >= q.nodes[1]) return true;
      const int g = i * q.nodes[1] + j;
      if (seen[g]) return true;
      seen[g] = 1;
      if (!project(g)) return false;
      marginal(g, f.data());
      for (int m = 0; m < NG; ++m) if (f[m] > top) { top = f[m]; node = g; k = m; }
      return true;
    };
    if (BL == 1 || best < 0) {
      const int step = BL == 1 ? 2 : 4;
      for (int i = 0; i < q.nodes[0]; i += step) for (int j = 0; j < q.nodes[1]; j += step) if (!look(i, j)) return false;
    } else {
      if (!look(best / NG / q.nodes[1], best / NG % q.nodes[1])) return false;
      for (int from = -1; from != node;) {
        from = node;
        const int i = from / q.nodes[1], j = from % q.nodes[1];
        if (!look(i - 2, j) || !look(i + 2, j) || !look(i, j - 2) || !look(i, j + 2)) return false;
      }
    }
    best = node * NG + k;
    const double a = std::exp(grid_at(k) + log_amplitude(node));
    if (!std::isfinite(top) || !project(node) || !mode(a, z)) return false;
    const double* L = factor(node);
    for (int i = 0; i < P; ++i) T[i] = a * a * dot(L + (size_t)i * PB, &z[i / PB * PB], i % PB + 1);
    const double b = q.pm + (rb - dot(h.data(), T.data(), P)) / (kap + p0);
    de = 0;
    for (int n = 0; n < N; ++n) { e2[n] = b + dot(&phi[(size_t)n * P], T.data(), P); de = std::max(de, std::fabs(e2[n] - eta[n])); }
    if (!std::isfinite(de)) return false;
    const double step = de > 6 ? 6 / de : 1;
    for (int n = 0; n < N; ++n) eta[n] += step * (e2[n] - eta[n]);
    return true;
  }

  bool tables() {
    const int E = P * (PB + 1) / 2, ne = E + 2 * P, n1 = q.nodes[0], n2 = q.nodes[1], NC = q.LS == 2 ? 4 : 2;
    vector<double> v((size_t)G * ne), s1(v.size()), s2, s12, z;
    prof.assign((size_t)G * NG, 0);
    for (int g = 0; g < G; ++g) {
      if (!project(g)) return false;
      double *f = &prof[(size_t)g * NG], *x = &v[(size_t)g * ne], sum = 0, mean = 0;
      marginal(g, f);
      const double* L = factor(g);
      for (int i = 0, e = 0; i < P; ++i) for (int j = 0; j <= i % PB; ++j) x[e++] = L[(size_t)i * PB + j];
      // scores for which the model of independent coordinates has the mode of the
      // Laplace approximation at the mean of log sd for these length-scales
      const double top = *std::max_element(f, f + NG);
      for (int k = 0; k < NG; ++k) { const double p = std::exp(f[k] - top); sum += p; mean += p * grid_at(k); }
      const double a = std::exp(mean / sum + log_amplitude(g));
      if (!mode(a, z)) return false;
      for (int e = 0; e < P; ++e) {
        const double d = std::max(M[(size_t)e * P + e], 0.0);
        x[E + 2 * e] = std::sqrt(d);
        x[E + 2 * e + 1] = z[e] * (1 + a * a * d);
      }
    }
    spline_slopes(v.data(), n1, (size_t)n2 * ne, n2 * ne, s1.data());
    if (q.LS == 2) {
      s2.resize(v.size()); s12.resize(v.size());
      for (int g = 0; g < n1; ++g) spline_slopes(&v[(size_t)g * n2 * ne], n2, ne, ne, &s2[(size_t)g * n2 * ne]);
      spline_slopes(s2.data(), n1, (size_t)n2 * ne, n2 * ne, s12.data());
    }
    bool finite = true;
    for (int g = 0; g < G; ++g) for (int e = 0; e < ne; ++e) {
      const size_t m = (size_t)g * ne + e;
      float* to = q.out + g * q.stride + q.at[e];
      to[0] = (float)v[m]; to[1] = (float)s1[m];
      if (NC == 4) { to[2] = (float)s2[m]; to[3] = (float)s12[m]; }
      for (int c = 0; c < NC; ++c) finite = finite && std::isfinite(to[c]);
      if (q.again && e < E) std::copy(to, to + NC, q.out + g * q.stride + q.again[e]);
    }
    const double top = *std::max_element(prof.begin(), prof.end());
    vector<double> ms(NG, 0), sg(NG), ml[2];
    ml[0].assign(n1, 0); ml[1].assign(n2, 0);
    for (int g = 0; g < G; ++g) for (int k = 0; k < NG; ++k) {
      const double p = std::exp(prof[(size_t)g * NG + k] - top);
      ms[k] += p; ml[0][g / n2] += p; ml[1][g % n2] += p;
    }
    for (int k = 0; k < NG; ++k) sg[k] = grid_at(k);
    o.seg.assign((size_t)(1 + q.LS) * MAP_SEGMENTS * 4, 0);
    auto at_top = [](const vector<double>& p) { return (int)(std::max_element(p.begin(), p.end()) - p.begin()); };
    GpFit::scale_map_of(sg, ms, NG, sg[at_top(ms)], 1, o.seg.data());
    for (int s = 0; s < q.LS; ++s) {
      vector<double> gr(q.nodes[s]);
      for (int i = 0; i < q.nodes[s]; ++i) gr[i] = log_l(s, i);
      GpFit::scale_map_of(gr, ml[s], 40, gr[at_top(ml[s])], 0.5, &o.seg[(size_t)(1 + s) * MAP_SEGMENTS * 4]);
    }
    return finite;
  }

  bool run() {
    int last = -1;
    for (int it = 0; it < 10; ++it) {
      double de;
      int best = last;
      const vector<double> keep(eta);
      weights();
      if (it == 0 || it == 2) basis();
      system();
      if (!round(de, best)) {   // go on with the last round that worked
        if (it == 0) return false;
        eta = keep;
        break;
      }
      o.rounds = it + 1;
      if (it >= 2 && de < 2e-2 && best == last) break;
      last = best;
    }
    weights();
    system();
    if (!tables()) return false;
    o.Q1 = a1.Q; o.Q2 = a2.Q; o.B1 = a1.B; o.B2 = a2.B;
    o.A = 1 / std::sqrt(kap + p0);
    o.m0 = q.pm + rb / (kap + p0);
    o.c1 = h;
    for (double& v : o.c1) v /= kap + p0;
    auto finite = [](const vector<double>& v) { return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }); };
    return finite(o.Q1) && finite(o.Q2) && finite(o.B1) && finite(o.B2) && finite(o.c1) && finite(o.seg) && std::isfinite(o.m0);
  }
};
}  // namespace

void fit_hsgp(const HsgpProblem& p, HsgpMap& out) {
  HsgpFit f(p, out);
  out.ok = f.run();
}

// ==== rows of a t2() smooth as products =========================================

// Row n as u v': from the pivot of its range x range part, then the null spaces.
static bool factor_row(int n, int K1, int K2, const double* const* col, double* u, double* v) {
  const int R1 = K1 - 2, R2 = K2 - 2;
  const double* const *z1 = col + 3, *const *z2 = z1 + R1 * R2, *const *z3 = z2 + 2 * R1;
  int pi = 0, pj = 0;
  double top = 0;
  for (int j = 0; j < R2; ++j) for (int i = 0; i < R1; ++i) {
    const double a = std::fabs(z1[j * R1 + i][n]);
    if (a > top) { top = a; pi = i; pj = j; }
  }
  if (!(top > 0) || !std::isfinite(top)) return false;
  const double p = z1[pj * R1 + pi][n], s = std::sqrt(top);
  for (int i = 0; i < R1; ++i) u[i] = z1[pj * R1 + i][n] / s;
  for (int j = 0; j < R2; ++j) v[j] = z1[j * R1 + pi][n] * s / p;
  for (int l = 0; l < 2; ++l) {
    u[R1 + l] = z3[pj * 2 + l][n] / v[pj];
    v[R2 + l] = z2[l * R1 + pi][n] / u[pi];
  }
  return true;
}
// Largest difference between row n and its products, relative to `size`.
static double row_error(int n, int K1, int K2, const double* const* col, const double* u, const double* v) {
  const int R1 = K1 - 2, R2 = K2 - 2;
  const double* const *z1 = col + 3, *const *z2 = z1 + R1 * R2, *const *z3 = z2 + 2 * R1;
  double e = 0, size = 1e-300;
  auto look = [&](double x, double y) { e = std::max(e, std::fabs(x - y)); size = std::max(size, std::fabs(x)); };
  for (int j = 0; j < R2; ++j) for (int i = 0; i < R1; ++i) look(z1[j * R1 + i][n], u[i] * v[j]);
  for (int l = 0; l < 2; ++l) {
    for (int i = 0; i < R1; ++i) look(z2[l * R1 + i][n], u[i] * v[R2 + l]);
    for (int j = 0; j < R2; ++j) look(z3[j * 2 + l][n], u[R1 + l] * v[j]);
  }
  return e / size;
}
constexpr double ROW_TOL = 1e-7;

static bool fixed_part_ok(int n, int K1, int K2, const double* const* col, const double* u, const double* v, const double* A) {
  for (int l = 0; l < 3; ++l) {
    double x = 0, size = 0;
    for (int m = 0; m < 4; ++m) { const double a = A[3 * m + l] * u[K1 - 2 + (m & 1)] * v[K2 - 2 + (m >> 1)]; x += a; size += std::fabs(a); }
    if (!(std::fabs(x - col[l][n]) <= ROW_TOL * std::max(size, 1.0))) return false;
  }
  return true;
}

bool factor_rows(int N, int K1, int K2, const double* const* col, TensorRows& out, const double* A) {
  out.u.resize((size_t)N * K1);
  out.v.resize((size_t)N * K2);
  for (int n = 0; n < N; ++n) {
    double *u = &out.u[(size_t)n * K1], *v = &out.v[(size_t)n * K2];
    if (!factor_row(n, K1, K2, col, u, v) || !(row_error(n, K1, K2, col, u, v) <= ROW_TOL)) return false;
  }
  auto check = [&] {
    for (int n = 0; n < N; ++n) if (!fixed_part_ok(n, K1, K2, col, &out.u[(size_t)n * K1], &out.v[(size_t)n * K2], out.A)) return false;
    return true;
  };
  if (A) { std::copy(A, A + 12, out.A); return check(); }
  // Xs = products A by least squares, with iterative refinement
  vector<double> H(16, 0), X((size_t)N * 4);
  for (int n = 0; n < N; ++n) {
    double* x = &X[(size_t)n * 4];
    for (int m = 0; m < 4; ++m) x[m] = out.u[(size_t)n * K1 + K1 - 2 + (m & 1)] * out.v[(size_t)n * K2 + K2 - 2 + (m >> 1)];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) H[i * 4 + j] += x[i] * x[j];
  }
  if (!cholesky(H.data(), 4)) return false;
  for (int l = 0; l < 3; ++l) {
    double a[4] = {0, 0, 0, 0};
    for (int rep = 0; rep < 3; ++rep) {
      double b[4] = {0, 0, 0, 0};
      for (int n = 0; n < N; ++n) { const double* x = &X[(size_t)n * 4]; axpy(col[l][n] - (a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3]), x, b, 4); }
      cholesky_solve(H.data(), 4, b);
      for (int m = 0; m < 4; ++m) a[m] += b[m];
    }
    for (int m = 0; m < 4; ++m) out.A[3 * m + l] = a[m];
  }
  return check();
}

void tensor_columns(int N, int K1, int K2, const TensorRows& r, double* X, double* Z) {
  const int R1 = K1 - 2, R2 = K2 - 2;
  for (int n = 0; n < N; ++n) {
    const double *u = &r.u[(size_t)n * K1], *v = &r.v[(size_t)n * K2];
    *X++ = 1;
    for (int l = 0; l < 3; ++l) {
      *X = 0;
      for (int m = 0; m < 4; ++m) *X += r.A[3 * m + l] * u[R1 + (m & 1)] * v[R2 + (m >> 1)];
      ++X;
    }
    for (int j = 0; j < K2; ++j) for (int i = 0; i < R1; ++i) *Z++ = u[i] * v[j];
    for (int j = 0; j < R2; ++j) for (int l = 0; l < 2; ++l) *Z++ = u[R1 + l] * v[j];
  }
}

bool factor_grid(int g1, int g2, int K1, int K2, int checks, const int* at, const double* const* col,
                 const double* A, TensorRows& out) {
  const int R1 = K1 - 2, R2 = K2 - 2;
  const double* const *z1 = col + 3, *const *z2 = z1 + R1 * R2, *const *z3 = z2 + 2 * R1;
  out.u.assign((size_t)g1 * K1, 0);
  out.v.assign((size_t)g2 * K2, 0);
  // Pivot (i, j) with a large value at b* for all of a_1 .. and at a* for all of b_1 ..
  int pi = 0, pj = 0;
  double b1 = -1, b2 = -1;
  for (int j = 0; j < R2; ++j) { double s = 0; for (int r = 0; r < g1; ++r) for (int i = 0; i < R1; ++i) s = std::max(s, std::fabs(z1[j * R1 + i][r])); if (s > b1) { b1 = s; pj = j; } }
  for (int i = 0; i < R1; ++i) { double s = 0; for (int r = 0; r < g2; ++r) for (int j = 0; j < R2; ++j) s = std::max(s, std::fabs(z1[j * R1 + i][g1 + r])); if (s > b2) { b2 = s; pi = i; } }
  // u(a) v_pj(b*) and u_pi(a*) v(b); their product carries the factor u_pi(a*) v_pj(b*),
  // which the check rows give: row c is the point (a_at[2c], b_at[2c+1]).
  for (int r = 0; r < g1; ++r) {
    double* u = &out.u[(size_t)r * K1];
    for (int i = 0; i < R1; ++i) u[i] = z1[pj * R1 + i][r];
    for (int l = 0; l < 2; ++l) u[R1 + l] = z3[pj * 2 + l][r];
  }
  for (int r = 0; r < g2; ++r) {
    double* v = &out.v[(size_t)r * K2];
    for (int j = 0; j < R2; ++j) v[j] = z1[j * R1 + pi][g1 + r];
    for (int l = 0; l < 2; ++l) v[R2 + l] = z2[l * R1 + pi][g1 + r];
  }
  if (checks < 1) return false;
  double num = 0, den = 0;
  for (int c = 0; c < checks; ++c) {
    const int n = g1 + g2 + c;
    const double *u = &out.u[(size_t)at[2 * c] * K1], *v = &out.v[(size_t)at[2 * c + 1] * K2];
    for (int j = 0; j < R2; ++j) for (int i = 0; i < R1; ++i) { const double x = u[i] * v[j]; num += x * z1[j * R1 + i][n]; den += x * x; }
  }
  const double f = num / den;
  if (!std::isfinite(f)) return false;
  for (double& x : out.v) x *= f;
  for (int c = 0; c < checks; ++c) {
    const int n = g1 + g2 + c;
    const double *u = &out.u[(size_t)at[2 * c] * K1], *v = &out.v[(size_t)at[2 * c + 1] * K2];
    if (!(row_error(n, K1, K2, col, u, v) <= ROW_TOL) || !fixed_part_ok(n, K1, K2, col, u, v, A)) return false;
  }
  return true;
}

}  // namespace brmscuda_map
