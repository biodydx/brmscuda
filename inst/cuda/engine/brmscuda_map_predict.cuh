// ==============================================================================
// brmscuda_map_predict.cuh -- what is computed from the mapped draws on the GPU:
// natural parameters, split R-hat, and expected values for new rows
//
// The design of a row is dense (W2 = 0: eta = w0 + a' w) or a product (eta = w0 +
// a' W b, where column j of W has the coefficients of b_j).
// Every sum over draws or rows is formed by the same threads in the same order, so
// the results do not depend on the device or on the size of a launch.
// ==============================================================================
#ifndef BRMSCUDA_MAP_PREDICT_CUH_
#define BRMSCUDA_MAP_PREDICT_CUH_

#include "brmscuda_map_linear.cuh"

namespace brmscuda_map {

MAP_HD constexpr int up4(int n) { return (n + 3) / 4 * 4; }
template <class M> struct Strides {
  static constexpr int Q = (M::D + WARP - 1) / WARP * WARP;                      // of the mapped draws
  static constexpr int W = W_AT + (M::W2 ? M::W2 * up4(M::W1) : up4(M::W1));     // of the weights
  static constexpr int O = M::NATURAL + 1;                                       // of the natural draws, see output()
};

struct Kept {              // the draws of a part of the batch on a device
  const float *q, *aux, *tab;
  const uint64_t* seed;    // per dataset
  int slots;               // chains per dataset, with the unused ones
  int draws, warmup, thin;
};

// Natural parameters (o) and weights (w) of the draws `use` (nullptr: all S) of
// the datasets ds[0], .. A block takes `per` draws of one dataset.
template <class M>
__global__ void __launch_bounds__(WARP) expand_kernel(Kept k, const int* ds, const int* use, int S, int per, float* o, float* w) {
  __shared__ float hq[Strides<M>::Q];
  __shared__ typename M::Shared sh;
  extern __shared__ double work[];
  const int lane = threadIdx.x, parts = (S + per - 1) / per, i = blockIdx.x / parts, b = ds[i];
  const int s0 = blockIdx.x % parts * per, s1 = s0 + per < S ? s0 + per : S;
  const typename M::Data d{0, nullptr, k.aux + (size_t)b * M::AUX, k.tab + (size_t)b * M::TAB};
  M::init(sh, lane);
  for (int s = s0; s < s1; ++s) {
    const int g = use ? use[s] : s, chain = g / k.draws, n = g % k.draws;
    const size_t at = (size_t)i * S + s;
    const float* q = k.q + (((size_t)b * k.slots + chain) * k.draws + n) * Strides<M>::Q;
    for (int e = lane; e < M::D; e += WARP) hq[e] = q[e];
    __syncwarp();
    M::output(d, hq, sh, lane, chain_seed(k.seed[b], chain), k.warmup + n * k.thin + 1,
              o ? o + at * Strides<M>::O : nullptr, w ? w + at * Strides<M>::W : nullptr, work);
    __syncwarp();
  }
}

template <class M> static void launch_expand(int blocks, Kept k, const int* ds, const int* use, int S, int per, float* o, float* w) {
  if (M::WORK) MAP_CK(cudaFuncSetAttribute(expand_kernel<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, M::WORK));
  expand_kernel<M><<<blocks, WARP, M::WORK>>>(k, ds, use, S, per, o, w);
}

// Split R-hat of every natural parameter; NaN if a draw is not finite.
template <class M>
__global__ void __launch_bounds__(128) rhat_kernel(const float* o, int chains, int draws, float* out) {
  constexpr int D = M::NATURAL, SO = Strides<M>::O;
  const int parts = (D + 127) / 128, i = blockIdx.x / parts, p = blockIdx.x % parts * 128 + threadIdx.x;
  if (p >= D) return;
  const float* x = o + (size_t)i * chains * draws * SO + p;
  const int h = draws / 2, m = 2 * chains;
  double mean = 0, m2 = 0, within = 0;
  bool ok = h >= 2;
  for (int j = 0; j < m; ++j) {
    const float* y = x + (size_t)(j / 2 * draws + (j % 2 ? draws - h : 0)) * SO;
    const float a = y[0];   // differences from the first draw keep the digits
    float s = 0.0f, ss = 0.0f;
    for (int n = 0; n < h; ++n) { const float v = y[(size_t)n * SO] - a; s += v; ss = fmaf(v, v, ss); }
    ok = ok && isfinite(ss);
    const double mj = (double)a + (double)s / h, d = mj - mean;
    within += ((double)ss - (double)s * s / h) / (h - 1) / m;
    mean += d / (j + 1);
    m2 += d * (mj - mean);
  }
  const double between = m2 / (m - 1);
  const double r = within > 0 ? sqrt(((h - 1.0) / h * within + between) / within) : between > 0 ? INFINITY : 1.0;
  out[(size_t)i * D + p] = ok ? (float)fmax(r, 1.0) : NAN;
}

MAP_FI float inv_logit(float x) {
  const float e = __expf(-fabsf(x)), r = __fdividef(1.0f, 1.0f + e);
  return x >= 0.0f ? r : e * r;
}

template <class M> struct Row {
  static constexpr int W1 = M::W1, W2 = M::W2, LDW = up4(W1);
  float a[W1], b[W2 ? W2 : 1];
  // row r of a column-major design with n rows
  MAP_FI void load(const float* Z, int n, int r) {
    MAP_UNROLL for (int i = 0; i < W1; ++i) a[i] = Z[(size_t)i * n + r];
    MAP_UNROLL for (int j = 0; j < W2; ++j) b[j] = Z[(size_t)(W1 + j) * n + r];
  }
  // Thin-plate spline of (x1, x2): radial functions of the distance to nk knots,
  // then 1, x1, x2, times the coefficients L (in rows of up4(W1)).
  MAP_FI void thin_plate(float x1, float x2, const float* knots, int nk, const float* L) {
    float l[W1];
    MAP_UNROLL for (int i = 0; i < W1; ++i) a[i] = 0.0f;
    for (int k = 0; k < nk + 3; ++k) {
      float f = k == nk ? 1.0f : k == nk + 1 ? x1 : x2;
      if (k < nk) {
        const float2 c = reinterpret_cast<const float2*>(knots)[k];
        const float d1 = x1 - c.x, d2 = x2 - c.y, r2 = fmaf(d1, d1, d2 * d2);
        f = r2 > 0.0f ? r2 * logf(r2) * 0.019894367886486918f : 0.0f;   // r^2 log(r) / (8 pi)
      }
      load_vec<W1>(L + (size_t)k * LDW, l);
      MAP_UNROLL for (int i = 0; i < W1; ++i) a[i] = fmaf(f, l[i], a[i]);
    }
  }
  MAP_FI float eta(const float* w) const {
    float e = w[0], c[W1];
    if (W2 == 0) {
      load_vec<W1>(w + W_AT, c);
      MAP_UNROLL for (int i = 0; i < W1; ++i) e = fmaf(a[i], c[i], e);
    } else {
      MAP_UNROLL for (int j = 0; j < W2; ++j) {
        load_vec<W1>(w + W_AT + j * LDW, c);
        float s = 0.0f;
        MAP_UNROLL for (int i = 0; i < W1; ++i) s = fmaf(a[i], c[i], s);
        e = fmaf(s, b[j], e);
      }
    }
    return e;
  }
};

struct RowTask { size_t z, knots, lin, out; int i, n, nk; };   // offsets; dataset within the launch, rows, knots
struct RowBlock { int task, first; };

// Mean of the expected value and number of draws with eta >= cut, one thread per row.
constexpr int ROWS_PER_BLOCK = 256;
template <class M>
__global__ void __launch_bounds__(ROWS_PER_BLOCK) rows_kernel(const RowTask* tasks, const RowBlock* blocks, const float* Z,
                                                              const float* W, int S, float cut, float* mean, float* n_above) {
  const RowBlock bl = blocks[blockIdx.x];
  const RowTask t = tasks[bl.task];
  const int r = bl.first + threadIdx.x;
  if (r >= t.n) return;
  Row<M> row;
  if (t.nk) row.thin_plate(Z[t.z + r], Z[t.z + t.n + r], Z + t.knots, t.nk, Z + t.lin);
  else row.load(Z + t.z, t.n, r);
  float sum = 0.0f, part = 0.0f;
  int count = 0;
  const float* w = W + (size_t)t.i * S * Strides<M>::W;
  for (int s = 0; s < S; ++s, w += Strides<M>::W) {
    const float e = row.eta(w);
    part += inv_logit(e);
    count += e >= cut;
    if ((s & 15) == 15 || s == S - 1) { sum += part; part = 0.0f; }
  }
  mean[t.out + r] = sum / S;
  n_above[t.out + r] = (float)count;
}

// The same on a product grid (u fastest) for product designs.
// Threads: g1 points of the first axis x `m` parts of up to GRID_COLS columns.
constexpr int GRID_COLS = 20;
struct GridTask { size_t u, v, out; int i, j0, nj; };   // columns j0 .. j0 + nj - 1 of the second axis
template <class M> struct GridShape {
  static constexpr int L1 = up4(M::W1), L2 = up4(M::W2), BATCH = M::W1 * M::W2 <= 100 ? 16 : 8;   // draws at a time
  static size_t shared(int g1, int m) { return ((size_t)BATCH * Strides<M>::W + (size_t)BATCH * m * GRID_COLS * L1 + (size_t)g1 * L1 + (size_t)m * GRID_COLS * L2) * 4; }
};
template <class M>
__global__ void MAP_MAX_BLOCK(1024) grid_kernel(const GridTask* tasks, int g1, int m, const float* Z, const float* W, int S, float cut, float* mean, float* n_above) {
  using G = GridShape<M>;
  constexpr int K1 = M::W1, K2 = M::W2, L1 = G::L1, L2 = G::L2, BATCH = G::BATCH, SW = Strides<M>::W;
  extern __shared__ float4 sm4[];   // aligned for wide loads
  float* sm = reinterpret_cast<float*>(sm4);
  const GridTask k = tasks[blockIdx.x];
  const int tid = threadIdx.x, T = blockDim.x, i = tid % g1, part = tid / g1;
  float *w = sm, *t = w + BATCH * SW, *U = t + BATCH * m * GRID_COLS * L1, *V = U + g1 * L1;
  for (int e = tid; e < g1 * L1; e += T) U[e] = Z[k.u + e];
  for (int e = tid; e < k.nj * L2; e += T) V[e] = Z[k.v + (size_t)k.j0 * L2 + e];
  __syncthreads();
  float u[K1], sum[GRID_COLS];
  int count[GRID_COLS];
  load_vec<K1>(U + i * L1, u);
  MAP_UNROLL for (int c = 0; c < GRID_COLS; ++c) { sum[c] = 0.0f; count[c] = 0; }
  const float* W0 = W + (size_t)k.i * S * SW;
  for (int s0 = 0; s0 < S; s0 += BATCH, W0 += BATCH * SW) {
    const int n = S - s0 < BATCH ? S - s0 : BATCH;
    for (int e = tid; e < n * SW / 4; e += T) reinterpret_cast<float4*>(w)[e] = reinterpret_cast<const float4*>(W0)[e];
    __syncthreads();
    // t[d][j] = W_d v_j, four elements at a time
    for (int e = tid; e < n * k.nj * (L1 / 4); e += T) {
      const int q = e % (L1 / 4), dj = e / (L1 / 4), j = dj % k.nj, d = dj / k.nj;
      const float4* wd = reinterpret_cast<const float4*>(w + d * SW + W_AT) + q;
      float v[K2];
      load_vec<K2>(V + j * L2, v);
      float4 a = {0.0f, 0.0f, 0.0f, 0.0f};
      MAP_UNROLL for (int c = 0; c < K2; ++c) {
        const float4 x = wd[c * (L1 / 4)];
        a.x = fmaf(x.x, v[c], a.x); a.y = fmaf(x.y, v[c], a.y); a.z = fmaf(x.z, v[c], a.z); a.w = fmaf(x.w, v[c], a.w);
      }
      reinterpret_cast<float4*>(t)[(d * m * GRID_COLS + j) * (L1 / 4) + q] = a;
    }
    __syncthreads();
    MAP_UNROLL for (int c = 0; c < GRID_COLS; ++c) {
      const int j = part * GRID_COLS + c;
      if (j >= k.nj) break;
      float p = 0.0f;
      int above = 0;
      for (int d = 0; d < n; ++d) {
        float x[K1], e = w[d * SW];
        load_vec<K1>(t + (d * m * GRID_COLS + j) * L1, x);
        MAP_UNROLL for (int a = 0; a < K1; ++a) e = fmaf(u[a], x[a], e);
        p += inv_logit(e);
        above += e >= cut;
      }
      sum[c] += p;
      count[c] += above;
    }
    __syncthreads();
  }
  MAP_UNROLL for (int c = 0; c < GRID_COLS; ++c) {
    const int j = part * GRID_COLS + c;
    if (j >= k.nj) break;
    const size_t at = k.out + (size_t)(k.j0 + j) * g1 + i;
    mean[at] = sum[c] / S;
    n_above[at] = (float)count[c];
  }
}

// Sums of the expected value over the rows of up to four groups, for every draw:
// out[dataset][draw][4]. group[r] is the group of row r, or outside g0 .. g0 + 3.
struct GroupTask { size_t z, group; int i, n; };
template <class M>
__global__ void __launch_bounds__(WARP) group_kernel(const GroupTask* tasks, const float* Z, const int* group, const float* W, int S,
                                                   int per, int g0, float* out) {
  const int lane = threadIdx.x, parts = (S + per - 1) / per;
  const GroupTask t = tasks[blockIdx.x / parts];
  const int s0 = blockIdx.x % parts * per, s1 = s0 + per < S ? s0 + per : S;
  for (int s = s0; s < s1; ++s) {
    const float* w = W + ((size_t)t.i * S + s) * Strides<M>::W;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = lane; r < t.n; r += WARP) {
      const int g = group[t.group + r] - g0;
      if (g < 0 || g > 3) continue;
      Row<M> row;
      row.load(Z + t.z, t.n, r);
      const float mu = inv_logit(row.eta(w));
      MAP_UNROLL for (int j = 0; j < 4; ++j) if (g == j) sum[j] += mu;
    }
    warp_sum(sum);
    if (lane < 4) out[((size_t)t.i * S + s) * 4 + lane] = sum[lane];
  }
}

}  // namespace brmscuda_map
#endif
