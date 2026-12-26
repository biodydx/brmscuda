// ==============================================================================
// brmscuda_map_host.hpp -- host side of the mapped engine
//
// A Laplace fit per dataset gives the constants of the change of variables in
// brmscuda_map_linear.cuh, brmscuda_map_gp.cuh and brmscuda_map_hsgp.cuh. The sampler
// targets the exact posterior for any constants; they only decide how close to N(0, I) it is in the
// new coordinates.
// ==============================================================================
#ifndef BRMSCUDA_MAP_HOST_HPP_
#define BRMSCUDA_MAP_HOST_HPP_

#include <functional>
#include <vector>

namespace brmscuda_map {

constexpr int MAP_SEGMENTS = 96;   // = MAP_SEG on the device: cubic pieces of a scale map

// Runs f(0) .. f(n - 1), in this order, on `threads` threads (0: half of the
// logical processors).
void parallel(int n, int threads, const std::function<void(int)>& f);

// ---- models that are linear in their coefficients ------------------------------
struct LinearProblem {
  int N, P, M, Q;             // rows, population-level effects (first: intercept), smooth coefficients, scales
  const double *y, *X, *Z;    // y[N], X[N][P], Z[N][M], in rows
  const int* block;           // coefficients per scale
  const double *pm, *ps;      // location and scale of the priors of the effects (scale 0: flat)
  std::function<double(int, double)> log_prior;   // of log s_k, up to a constant
  bool rotate;                // may the coefficients be rotated within their blocks?
};
struct LinearMap {
  std::vector<double> d, g, C, A, m0;   // d[M], g[M], C[P][M], A[P][P], m0[P]
  std::vector<double> V;                // rotations, block after block: z = V z'
  std::vector<double> seg;              // maps of the log scales, [Q][MAP_SEGMENTS][4]
  bool ok = false;                      // false: the identity for the prior, still valid
  int rounds = 0;
};
void fit_linear(const LinearProblem& p, LinearMap& out);

// ---- two-dimensional Hilbert space GP ------------------------------------------
struct GpProblem {
  int N, K, R;                // rows, sines per covariate, columns kept
  const int* count;           // sampled products of the columns i and j: i < count[j]
  const double *y, *U, *V;    // U[N][K], V[N][K]
  const double *f1, *f2;      // squared frequencies
  double pm, ps;              // prior of the intercept
  std::function<double(double)> log_prior_sd, log_prior_ls;   // of log sd and log l
  double lo, hi;              // range of the tables in log l
  int nodes;
};
struct GpMap {
  std::vector<double> Q1, Q2;   // reduced bases, [N][R]
  std::vector<double> c1;       // [R][R]
  double m0 = 0, A = 1;
  std::vector<double> seg;      // maps of log sd and log l
  // (value, slope) of every table entry at every node: E1, E2, t, d [R][R] each, log D1, log D2 [R], O1, O2 [R][K]
  std::vector<float> tab;
  double cut = 0;               // relative size of the first column that was dropped
  bool ok = false;
  int rounds = 0;
};
void fit_gp(const GpProblem& p, GpMap& out);

// ---- the same with any kernel and one or two length-scales ----------------------
struct HsgpProblem {
  int N, K, R, P, BL, LS;     // rows, sines per covariate, columns kept, products kept, their blocks, length-scales
  const double *y, *U, *V;    // U[N][K], V[N][K]
  const double *f1, *f2;      // squared frequencies
  double pm, ps;              // prior of the intercept
  int nu2;                    // 2 nu of a Matern kernel, 0: squared exponential
  double log_c0;              // log of the constant of the square root of the spectral density
  std::function<double(double)> log_prior_sd;        // of log sd
  std::function<double(int, double)> log_prior_ls;   // of log l_h
  double lo[2], hi[2];        // range of the tables in log l
  int nodes[2];               // nodes[1] = 1 with one length-scale
  // The table: node (g1, g2) begins at out + (g1 nodes[1] + g2) stride. The entries of L
  // go to at[0], at[1], .. (block by block, lower triangles in rows), then r_e and t_e in turn: value and slope per step, or value, slopes in log l_1 and log l_2, cross derivative.
  float* out;
  size_t stride;
  const int* at;
  const int* again;           // where the entries of L go a second time, or nullptr
};
struct HsgpMap {
  std::vector<double> Q1, Q2, B1, B2;   // reduced bases, [N][R], and the sines in them, [R][K]
  std::vector<int> pi, pj;              // the products
  std::vector<double> c1;               // [P]
  double m0 = 0, A = 1, delta = 0;
  double left = 0;                      // part of the amplitude of the GP that is left out (4 blocks)
  std::vector<double> seg;              // maps of log sd and every log l
  bool ok = false;
  int rounds = 0;
};
void fit_hsgp(const HsgpProblem& p, HsgpMap& out);

// ---- rows of a t2() smooth as products -----------------------------------------
// Columns as in brms: Xs (3), range x range (R1 * R2), null of margin 2 x range of
// margin 1 (2 * R1), null of margin 1 x range of margin 2 (2 * R2); K = R + 2.
// Row n becomes u[K1], v[K2] with the null space at the end; Xs = products A.
struct TensorRows { std::vector<double> u, v; double A[12]; };
// A is fitted if `A` is nullptr, otherwise checked. false: the rows are not products.
bool factor_rows(int N, int K1, int K2, const double* const* col, TensorRows& out, const double* A);
// The intercept with Xs (X, 4 columns) and the other columns (Z), in rows.
void tensor_columns(int N, int K1, int K2, const TensorRows& r, double* X, double* Z);
// factor_rows() for the points of a grid, from rows (a_1, b*), .., (a_g1, b*), (a*, b_1),
// .., (a*, b_g2) followed by any number of check rows with grid indices `at`.
bool factor_grid(int g1, int g2, int K1, int K2, int checks, const int* at, const double* const* col,
                 const double* A, TensorRows& out);

}  // namespace brmscuda_map
#endif
