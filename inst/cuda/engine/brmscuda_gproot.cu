// ==============================================================================
// brmscuda_gproot.cu -- host helpers for exact Gaussian processes
//
// The fast engine writes an exact GP as f = sdgp * S(lscale) z, where S is the
// symmetric square root of the correlation matrix R + 1e-12 I. For fixed x, S is
// a smooth function of one number, the length-scale, so it is tabulated here in
// double precision and interpolated on the GPU. brms uses the Cholesky factor
// instead: f = L z'. Both z are standard normal and z' = L^-1 S z is a rotation,
// applied to the draws afterwards.
//
// The coordinate is s = asinh(D / (u0 l)), with D the largest distance:
// s = 0 is an infinite length-scale; for large s the matrix is the identity.
// ==============================================================================
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

#ifdef _WIN32
#define GPROOT_EXPORT extern "C" __declspec(dllexport)
#else
#define GPROOT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

// Eigenvalues d and eigenvectors (columns of V) of a symmetric n x n matrix
// given in V: Householder tridiagonalisation and the implicit QL method.
void sym_eigen(int n, std::vector<double>& V, std::vector<double>& d, std::vector<double>& e) {
  auto v = [&](int i, int j) -> double& { return V[(size_t)i * n + j]; };
  for (int i = n - 1; i > 0; --i) {
    const int l = i - 1;
    double h = 0.0, scale = 0.0;
    if (l > 0) {
      for (int k = 0; k <= l; ++k) scale += std::fabs(v(i, k));
      if (scale == 0.0) {
        e[i] = v(i, l);
      } else {
        for (int k = 0; k <= l; ++k) { v(i, k) /= scale; h += v(i, k) * v(i, k); }
        double f = v(i, l);
        double g = f >= 0.0 ? -std::sqrt(h) : std::sqrt(h);
        e[i] = scale * g;
        h -= f * g;
        v(i, l) = f - g;
        f = 0.0;
        for (int j = 0; j <= l; ++j) {
          v(j, i) = v(i, j) / h;
          g = 0.0;
          for (int k = 0; k <= j; ++k) g += v(j, k) * v(i, k);
          for (int k = j + 1; k <= l; ++k) g += v(k, j) * v(i, k);
          e[j] = g / h;
          f += e[j] * v(i, j);
        }
        const double hh = f / (h + h);
        for (int j = 0; j <= l; ++j) {
          const double fj = v(i, j);
          const double gj = e[j] = e[j] - hh * fj;
          for (int k = 0; k <= j; ++k) v(j, k) -= fj * e[k] + gj * v(i, k);
        }
      }
    } else {
      e[i] = v(i, l);
    }
    d[i] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;
  for (int i = 0; i < n; ++i) {
    if (d[i] != 0.0) {
      for (int j = 0; j < i; ++j) {
        double g = 0.0;
        for (int k = 0; k < i; ++k) g += v(i, k) * v(k, j);
        for (int k = 0; k < i; ++k) v(k, j) -= g * v(k, i);
      }
    }
    d[i] = v(i, i);
    v(i, i) = 1.0;
    for (int j = 0; j < i; ++j) v(j, i) = v(i, j) = 0.0;
  }
  for (int i = 1; i < n; ++i) e[i - 1] = e[i];
  e[n - 1] = 0.0;
  for (int l = 0; l < n; ++l) {
    for (int iter = 0; iter < 60; ++iter) {
      int m = l;
      for (; m < n - 1; ++m) {
        const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
        if (std::fabs(e[m]) + dd == dd) break;
      }
      if (m == l) break;
      double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      double r = std::hypot(g, 1.0);
      g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
      double s = 1.0, c = 1.0, p = 0.0;
      int i = m - 1;
      for (; i >= l; --i) {
        double f = s * e[i];
        const double b = c * e[i];
        e[i + 1] = r = std::hypot(f, g);
        if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        d[i + 1] = g + (p = s * r);
        g = c * r - b;
        for (int k = 0; k < n; ++k) {
          f = v(k, i + 1);
          v(k, i + 1) = s * v(k, i) + c * f;
          v(k, i) = c * v(k, i) - s * f;
        }
      }
      if (r == 0.0 && i >= l) continue;
      d[l] -= p;
      e[l] = g;
      e[m] = 0.0;
    }
  }
}

template <class F>
void parallel_for(int n, int threads, F f) {
  threads = std::max(1, std::min(threads, n));
  std::atomic<int> next(0);
  auto work = [&]() { for (int i; (i = next.fetch_add(1)) < n;) f(i); };
  std::vector<std::thread> th;
  for (int t = 1; t < threads; ++t) th.emplace_back(work);
  work();
  for (auto& t : th) t.join();
}

constexpr double kJitter = 1e-12;  // as in the Stan code of brms

}  // namespace

// Table of S for nd designs of M points: out[design][node][packed i >= j],
// nodes s = 0, h, 2h, ...; d2: squared distances, D: largest distance.
GPROOT_EXPORT void brmscuda_gproot_table(int* M_, int* nd_, double* d2, double* D, double* u0,
                                         int* nodes_, double* h, double* out, int* threads) {
  const int M = *M_, nodes = *nodes_;
  const size_t tri = (size_t)M * (M + 1) / 2;
  parallel_for(*nd_ * nodes, *threads, [&](int task) {
    const int b = task / nodes, a = task % nodes;
    const double* dd = d2 + (size_t)b * M * M;
    double* o = out + ((size_t)b * nodes + a) * tri;
    const double il = *u0 * std::sinh(a * *h) / D[b];
    std::vector<double> V((size_t)M * M), w(M), e(M);
    for (int i = 0; i < M * M; ++i) V[i] = std::exp(-0.5 * dd[i] * il * il);
    sym_eigen(M, V, w, e);
    for (int k = 0; k < M; ++k) w[k] = std::sqrt(std::max(w[k], 0.0) + kJitter);
    for (int i = 0; i < M; ++i) for (int j = 0; j <= i; ++j) {
      double s = 0.0;
      for (int k = 0; k < M; ++k) s += V[(size_t)i * M + k] * w[k] * V[(size_t)j * M + k];
      o[(size_t)i * (i + 1) / 2 + j] = s;
    }
  });
}

// Rotate n vectors z (columns, M x n) in place. dir 0: engine -> brms,
// L^-1 S z; dir 1: brms -> engine, S^-1 L z. K = sd^2 R + jitter I, with the
// jitter of exact_gp_jitter() in brmscuda_gp.cuh: 1e-12 as in brms for sd <= 10.
// Vectors with unusable hyperparameters become NaN.
GPROOT_EXPORT void brmscuda_gproot_rotate(int* M_, int* n_, double* d2, double* sd, double* ls,
                                          double* z, int* dir, int* threads) {
  const int M = *M_;
  parallel_for(*n_, *threads, [&](int t) {
    const double sd2 = sd[t] * sd[t], il = 1.0 / ls[t];
    double* x = z + (size_t)t * M;
    if (!(sd2 > 0.0) || !std::isfinite(sd2) || !(il > 0.0) || !std::isfinite(il)) {
      std::fill(x, x + M, std::nan(""));
      return;
    }
    std::vector<double> K((size_t)M * M), w(M), e(M), y(M);
    for (int i = 0; i < M * M; ++i) K[i] = sd2 * std::exp(-0.5 * d2[i] * il * il);
    double jitter = kJitter * std::max(1.0, std::min(sd2, 1e-4 * sd2 * sd2));
    std::vector<double> L;
    for (bool ok = false; !ok; jitter *= 10.0) {
      if (!(jitter < 1e-6 * std::max(1.0, sd2))) { std::fill(x, x + M, std::nan("")); return; }
      for (int i = 0; i < M; ++i) K[(size_t)i * M + i] = sd2 + jitter;
      L = K;
      ok = true;
      for (int i = 0; i < M && ok; ++i) for (int j = 0; j <= i; ++j) {
        double s = L[(size_t)i * M + j];
        for (int k = 0; k < j; ++k) s -= L[(size_t)i * M + k] * L[(size_t)j * M + k];
        if (i == j) {
          ok = s > 0.0;
          L[(size_t)i * M + i] = std::sqrt(s);
        } else {
          L[(size_t)i * M + j] = s / L[(size_t)j * M + j];
        }
      }
    }
    jitter /= 10.0;
    std::vector<double> V(K);
    sym_eigen(M, V, w, e);
    for (int k = 0; k < M; ++k) w[k] = std::sqrt(std::max(w[k], jitter));
    auto root = [&](const double* in, double* o, bool inverse) {
      std::vector<double> c(M, 0.0);
      for (int i = 0; i < M; ++i) for (int k = 0; k < M; ++k) c[k] += V[(size_t)i * M + k] * in[i];
      for (int k = 0; k < M; ++k) c[k] = inverse ? c[k] / w[k] : c[k] * w[k];
      for (int i = 0; i < M; ++i) {
        double s = 0.0;
        for (int k = 0; k < M; ++k) s += V[(size_t)i * M + k] * c[k];
        o[i] = s;
      }
    };
    if (*dir == 0) {
      root(x, y.data(), false);
      for (int i = 0; i < M; ++i) {
        double s = y[i];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * M + k] * x[k];
        x[i] = s / L[(size_t)i * M + i];
      }
    } else {
      for (int i = 0; i < M; ++i) {
        double s = 0.0;
        for (int k = 0; k <= i; ++k) s += L[(size_t)i * M + k] * x[k];
        y[i] = s;
      }
      root(y.data(), x, true);
    }
  });
}
