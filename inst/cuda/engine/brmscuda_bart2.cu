// ==============================================================================
// brmscuda_bart2.cu -- BART for many datasets with one or two predictors
//
// The model, the priors and the moves are those of brmscuda_bart.cu, which fits
// everything else. Three things make this engine faster:
//  * The rows of a leaf are a bit mask. The mask of "predictor v is not above cut
//    q" is computed once per dataset, so the leaves of a tree take a few ANDs.
//  * Apart from the residuals, a proposal depends on its own tree only. So the
//    lanes prepare the proposals of 32 trees at once, and only the sums over the
//    rows, the decision and the new leaf values are left to do tree after tree.
//  * A sum of trees is constant between the cut points. Predictions are made for
//    the table of all these cells at once, from the corners of the leaves, and
//    looked up there.
//
// One chain is one warp; a block holds chains of one dataset. Compile with
// BART_K = rows per lane and BART_PROBIT = 0 (gaussian) or 1.
// ==============================================================================
#include "brmscuda_host.cuh"

#ifdef BRMSCUDA_HIP
// Two chains share a wave of 64 lanes on AMD GPUs. Lanes are exchanged within each
// half only, and nothing here asks which lanes are active, so the halves can go
// different ways.
#undef __shfl_xor_sync
#define __shfl_xor_sync(mask, v, o) __shfl_xor(v, o, 32)
#define __shfl_up_sync(mask, v, o) __shfl_up(v, o, 32)
#define __shfl_sync(mask, v, l) __shfl(v, l, 32)
#define MAX_BLOCK(threads) __launch_bounds__(threads)
#define RARE __forceinline__   // a call would reserve registers for all of the kernel
#ifdef BART_VGPR
#define REGS __attribute__((amdgpu_num_vgpr(BART_VGPR)))
#else
#define REGS
#endif
#else
#define MAX_BLOCK(threads)
#define REGS
#define RARE __noinline__
#endif

#ifndef BART_K
#define BART_K 10
#endif
#ifndef BART_PROBIT
#define BART_PROBIT 1
#endif

namespace {
using namespace brmscuda_host;

constexpr int K = BART_K, LANES = 32, ROWS = K * LANES, DEPTH = 4, MAXL = 1 << DEPTH, ROLES = 6, STRIP = 16;
constexpr bool PROBIT = BART_PROBIT;
constexpr uint32_t ALL = 0xffffffffu;
// The table adds up integers, so its sums are exact and do not depend on the order of the
// draws or the length of the launches: leaf values in units of 1 / FIXED, and expected
// outcomes x and x^2 as the last digits of x + SHIFT1 and x^2 + SHIFT2, |x| <= MOST.
constexpr float FIXED = 16777216.0f, MOST = PROBIT ? 1.0f : 7.9f, SHIFT1 = PROBIT ? 2.0f : 24.0f, SHIFT2 = PROBIT ? 2.0f : 192.0f;
constexpr double UNIT1 = PROBIT ? 0x1p-22 : 0x1p-19, UNIT2 = PROBIT ? 0x1p-22 : 0x1p-16;
using Mask = std::conditional<(K <= 32), uint32_t, uint64_t>::type;
using Bits = std::conditional<(K <= 16), uint16_t, Mask>::type;
static_assert(K >= 1 && K <= 64, "BART_K");

// A tree is a list of leaves; leaf j > 0 was made by a split. Its rule & 15 is the leaf
// that was divided, of the tree made by the splits before it: rows up to the cut stayed
// there, the others became leaf j. rule >> 5 is a row of the table of masks: predictor *
// n_cut + cut, or 2 n_cut = all rows, which marks a leaf that does not exist, or
// 2 n_cut + 1 = no rows.
struct alignas(8) Rec { float mu; uint16_t n, rule; };
struct alignas(32) Tree { Rec leaf[MAXL]; };

// A leaf with n rows whose residuals sum to s has the log marginal likelihood
// h s^2 - a, and its value has mean c s and standard deviation d.
struct alignas(16) Leaf { float a, h, c, d; };

struct Par {
  int B, chains, per_block, m, n_cut, n_warm, n_post, thin, min_leaf, has_thr, table, cap, max_draws, nb0, nb1;
  float tau;            // prior variance of a leaf value
  float nu;             // sigma^2 ~ nu * lambda / chi^2(nu)
  float lp[DEPTH + 1], l1p[DEPTH + 1];   // log p_split, log(1 - p_split) by depth
};

struct Dev {
  const int* N;         // [B]
  const uint8_t* nc;    // [B][2] number of cut points
  const Bits* bits;     // [B][2 n_cut + 2][LANES]
  const Mask* one;      // probit: rows with outcome 1, [B][LANES]
  const float* y;       // gaussian: scaled outcome, [B][ROWS]
  const float *lambda, *thr;   // [B]
  const Leaf* leaf;     // probit: by number of rows
  Tree* tree;           // [C][m]
  float *R, *z;         // [C][ROWS]
  uint32_t* rng;        // [C][4][LANES]
  float* s2;            // [C]
  int *it, *wait;       // [C] iterations done; leaves of a draw that waits for space in the buffer
  float *acc, *exc;     // rows: [C][2][ROWS][2] sums and sums of squares by half; [C][ROWS]
  float* sig;           // [C][n_post]
  float* keep;          // [C][n_post][ROWS] or null
  uint32_t* moves;      // [C][2] accepted moves, leaves summed over updates
  uint32_t* rect;       // [C][cap] cells of a leaf: first and last bin of both predictors
  int* val;             // [C][cap] its value
  int *n_draw, *first;  // [C], [C][max_draws + 1] draws in the buffer
  int* left;            // number of chains that have not reached the last iteration
  long long* tacc;      // the same as acc and exc for the cells of the table, acc in units of the last
  float* texc;          // digit of SHIFT1 and SHIFT2
};

__constant__ Par p;
__constant__ Dev D;

struct Rng {  // xoshiro128++
  uint32_t s[4];
  __device__ void load(int c, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = D.rng[((size_t)c * 4 + i) * LANES + lane];
  }
  __device__ void store(int c, int lane) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) D.rng[((size_t)c * 4 + i) * LANES + lane] = s[i];
  }
  __device__ static uint32_t rotl(uint32_t x, int k) { return (x << k) | (x >> (32 - k)); }
  __device__ uint32_t next() {
    const uint32_t r = rotl(s[0] + s[3], 7) + s[0], t = s[1] << 9;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 11);
    return r;
  }
  // (0, 1): never 0, and at most 1 - 2^-24
  __device__ float unif() { return ((float)(next() >> 9) + 0.5f) * 1.1920928955078125e-7f; }
  __device__ int below(int n) { return (int)(((uint64_t)next() * (uint32_t)n) >> 32); }
  __device__ void normals(float& a, float& b) {
    const float r = sqrtf(-2.0f * logf(unif()));
    float s, c;
    sincospif(2.0f * unif(), &s, &c);
    a = r * c; b = r * s;
  }
  // Marsaglia & Tsang; a >= 1
  __device__ float gamma(float a) {
    const float d = a - 1.0f / 3.0f, c = 1.0f / sqrtf(9.0f * d);
    for (int k = 0; k < 64; ++k) {
      float x, y;
      normals(x, y);
      const float w = 1.0f + c * x;
      if (w <= 0.0f) continue;
      const float v = w * w * w;
      if (logf(unif()) < 0.5f * x * x + d * (1.0f - v + 3.0f * log1pf(c * x))) return d * v;
    }
    return d;
  }
};

__device__ __forceinline__ int popc(uint32_t x) { return __popc(x); }
__device__ __forceinline__ int popc(uint64_t x) { return __popcll(x); }
// ---- sums over rows and lanes --------------------------------------------------
// R[k] for the rows of m in this lane, summed; and d added to them.
__device__ __forceinline__ float pick(const float* R, Mask m) {
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < K; ++k) if ((m >> k) & 1u) s += R[k];
  return s;
}
__device__ __forceinline__ void shift(float* R, Mask m, float d) {
#pragma unroll
  for (int k = 0; k < K; ++k) if ((m >> k) & 1u) R[k] += d;
}
__device__ __forceinline__ float all_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(ALL, v, o);
  return v;
}
// Four sums at once: that of the i-th value ends up in the lanes with lane % 4 == i.
__device__ __forceinline__ float sum4(float a0, float a1, float a2, float a3, int lane) {
  const bool odd = lane & 1, high = lane & 2;
  const float x = (odd ? a1 : a0) + __shfl_xor_sync(ALL, odd ? a0 : a1, 1);
  const float y = (odd ? a3 : a2) + __shfl_xor_sync(ALL, odd ? a2 : a3, 1);
  float v = (high ? y : x) + __shfl_xor_sync(ALL, high ? x : y, 2);
  v += __shfl_xor_sync(ALL, v, 4);
  v += __shfl_xor_sync(ALL, v, 8);
  return v + __shfl_xor_sync(ALL, v, 16);
}

__device__ __forceinline__ float phi(float x) { return 0.5f + 0.5f * erff(x * 0.70710678118f); }
// Standard normal draw beyond a.
__device__ __forceinline__ float tail_normal(float a, float u) {
  if (a > 10.0f) return a - logf(u) / a;
  return 1.41421356237f * erfcinvf(u * erfcf(a * 0.70710678118f));
}

// ---- splits of one tree --------------------------------------------------------
struct Rules {
  uint32_t w[4];        // rows and rules of leaves 0 to 3; the others stay in memory
  Tree* T;
  int L;                // number of leaves
  __device__ __forceinline__ void load(Tree* t) {
    const int n_cut = p.n_cut;
    T = t;
    const uint4 x = *(const uint4*)&t->leaf[0], y = *(const uint4*)&t->leaf[2];
    w[0] = x.y; w[1] = x.w; w[2] = y.y; w[3] = y.w;
    const uint32_t none = (uint32_t)(2 * n_cut) << 21;
    L = 1 + (w[1] < none) + (w[2] < none) + (w[3] < none);
    if (L == 4) {
#pragma unroll 1
      while (L < MAXL && (t->leaf[L].rule >> 5) < 2 * n_cut) ++L;
    }
  }
  __device__ __forceinline__ uint32_t get(int j) const {
    return j < 4 ? (j < 2 ? w[1] : j == 2 ? w[2] : w[3]) >> 16 : (uint32_t)T->leaf[j].rule;
  }
};

// Splits, except `skip`, whose two parts are both leaves, as bits.
__device__ __forceinline__ uint32_t twins(const Rules& r, int skip) {
  uint32_t later = 0u, out = 0u;       // later: leaves that a later split divides
#pragma unroll 1
  for (int j = r.L - 1; j > 0; --j) {
    if (j == skip) continue;
    const uint32_t p = r.get(j) & 15u;
    if (!(((later >> j) | (later >> p)) & 1u)) out |= 1u << j;
    later |= 1u << p;
  }
  return out;
}

// The bins [lo, hi] of both predictors in leaf `leaf` of the tree made by the splits
// before `end`, its depth and the last split above it (0: none).
struct Region { int lo0, hi0, lo1, hi1, depth, above; };
__device__ __forceinline__ Region region_of(const Rules& r, int leaf, int end, int nc0, int nc1) {
  const int n_cut = p.n_cut;
  Region g{0, nc0, 0, nc1, 0, 0};
#pragma unroll 1
  for (int j = end - 1; j > 0; --j) {
    const uint32_t u = r.get(j);
    const int p = u & 15u;
    if (j != leaf && p != leaf) continue;
    if (g.depth++ == 0) g.above = j;
    int q = u >> 5;
    const bool second = q >= n_cut, right = j == leaf;
    if (second) q -= n_cut;
    if (right) {
      if (second) g.lo1 = max(g.lo1, q + 1); else g.lo0 = max(g.lo0, q + 1);
      leaf = p;
    } else {
      if (second) g.hi1 = min(g.hi1, q); else g.hi0 = min(g.hi0, q);
    }
  }
  return g;
}

// Masks of the leaves of any tree in this lane.
__device__ __forceinline__ void leaf_masks(const Bits* bits, Mask all, int L, const Tree* T, Mask* m) {
  m[0] = all;
#pragma unroll 1
  for (int j = 1; j < L; ++j) {
    const uint32_t u = T->leaf[j].rule;
    const Mask x = bits[u & 0xffe0u], q = m[u & 15u];
    m[j] = q & ~x;
    m[u & 15u] = q & x;
  }
}

// ---- proposals -----------------------------------------------------------------
// The move for one tree. The node that gets, loses or changes its rule is leaf a, or
// leaf a and the last one if it is split now ("pair"): a split that is not the last
// one is moved to the end of the list. The proposal has the parts of the node in leaf
// a and leaf `last`, and is accepted if the log likelihood ratio exceeds `need`.
//
// While a tree is updated each of its leaves has a lane. Small trees, those with up to
// 4 leaves: the last one has lane 3, the others lanes 0 to 2. Lanes 16 and 17 take the
// two parts of the node in the proposal.
struct alignas(16) Order {
  uint32_t w0;   // bits 0-3: lanes of the leaves outside the node, 4-7: lanes of all leaves (small trees), 8: pair,
                 // 9: the node gets a new rule, 10-14: leaves, 15: leaf that split 2 divides, 16-17: ones,
                 // 18-19: 1 + change of the number of leaves, 20-31: rows of the node
  uint32_t w1;   // bits 0-4: lane of leaf a, 5-15: split 1, 16-20: last, 21-31: split 2 (all rows if absent or the last split)
  uint32_t w2;   // bits 0-1: leaf that the last split divides, 3-4: leaves - 1, 5-15: last split (small trees),
                 // 16-31: rule of leaf `last` in the proposal, with a as the leaf that was divided
  float need;
};
__device__ __forceinline__ Order propose(Rng& u, Tree* T, int nc0, int nc1) {
  Rules r;
  r.load(T);
  const int L = r.L;
  uint32_t grow = (1u << L) - 1u;      // leaves that may split
  if (L > DEPTH) {
    uint64_t d = 0;                    // depths, 4 bits per leaf
#pragma unroll 1
    for (int j = 1; j < L; ++j) {
      const int q = r.get(j) & 15u;
      const uint64_t v = ((d >> (4 * q)) & 15u) + 1u;
      d = (d & ~((uint64_t)15 << (4 * q))) | (v << (4 * q)) | (v << (4 * j));
    }
#pragma unroll 1
    for (int k = 0; k < L; ++k) if (((d >> (4 * k)) & 15u) >= DEPTH) grow &= ~(1u << k);
  }
  const uint32_t nog = twins(r, 0);
  const int n_nog = popc(nog), n_grow = popc(grow);
  bool pair = false, split = true;     // birth: 0 1, death: 1 0, change: 1 1
  if (n_nog > 0) {
    const float w = u.unif();
    pair = w >= 0.25f || n_grow == 0;
    split = w >= 0.5f || !pair;
  }
  // the k-th leaf that may grow, or split without splits below it
  uint32_t among = pair ? nog : grow;
#pragma unroll 1
  for (int k = u.below(pair ? n_nog : n_grow); k > 0; --k) among &= among - 1u;
  const int at = pair ? __ffs(among) - 1 : L, a = pair ? r.get(at) & 15u : __ffs(among) - 1;
  const Region g = region_of(r, a, at, nc0, nc1);
  const bool can0 = g.hi0 > g.lo0, can1 = g.hi1 > g.lo1, two = can0 && can1;
  // log prior of the two parts being leaves, given the rule (a leaf without any
  // available cut point is a leaf with probability 1)
  auto parts = [&](bool second, int q) {
    const int lo = second ? g.lo1 : g.lo0, hi = second ? g.hi1 : g.hi0;
    return (float)((two || q > lo) + (two || q < hi - 1)) * p.l1p[g.depth + 1];
  };
  int row = 2 * p.n_cut;               // the whole node
  float prior = 0.0f;                  // log prior ratio
  bool none = false;
  if (split) {
    const uint32_t w = u.next();
    const bool second = two ? (w >> 31) != 0u : can1;
    const int lo = second ? g.lo1 : g.lo0, hi = second ? g.hi1 : g.hi0, q = lo + u.below(hi - lo);
    none = !can0 && !can1;
    if (!none) {
      row = q + (second ? p.n_cut : 0);
      prior = parts(second, q);
    }
  }
  const float here = p.lp[g.depth] - p.l1p[g.depth];
  if (pair) {
    const int old = r.get(at) >> 5;
    prior -= parts(old >= p.n_cut, old >= p.n_cut ? old - p.n_cut : old);
    if (!split) prior -= here;
  } else prior += here;
  float ratio = 1.0f;                  // probability of this proposal / of the way back
  if (pair != split) {
    // the smaller of the two trees: leaves that may split, nodes with two leaves
    const int deeper = g.depth + 1 < DEPTH ? 2 : 0;
    const int g0 = pair ? n_grow + 1 - deeper : n_grow, g1 = pair ? n_grow : n_grow - 1 + deeper;
    const int n0 = pair ? popc(twins(r, at)) : n_nog;
    const int n1 = pair ? n_nog : n_nog + 1 - (g.above ? (int)((nog >> g.above) & 1u) : 0);
    const float birth = (n0 == 0 ? 1.0f : 0.25f) * (float)n1, death = (g1 == 0 ? 0.5f : 0.25f) * (float)g0;
    ratio = pair ? death / birth : birth / death;
  }
  if (pair && at < L - 1) {            // make it the last split; its leaf becomes the last one
    const Rec own = T->leaf[at];
#pragma unroll 1
    for (int j = at; j < L - 1; ++j) {
      Rec v = T->leaf[j + 1];
      if ((v.rule & 15) > at) v.rule -= 1;
      T->leaf[j] = v;
    }
    T->leaf[L - 1] = own;
    r.load(T);
  }
  const uint32_t rows = T->leaf[a].n + (pair ? T->leaf[L - 1].n : 0u), whole = (uint32_t)(2 * p.n_cut) << 5;
  const int last = L - pair;
  const uint32_t lane_a = L <= 4 && a == L - 1 ? 3 : a, lanes = ((1u << (L - 1)) - 1u) | 8u;
  Order o;
  o.w0 = (lanes & ~(1u << lane_a) & (pair ? 7u : 15u)) | (lanes & 15u) << 4 | (uint32_t)pair << 8 | (uint32_t)split << 9 |
         (uint32_t)L << 10 | (L > 3 ? (r.w[2] >> 16 & 1u) << 15 : 0u) | 3u << 16 | (pair == split ? 1u : pair ? 0u : 2u) << 18 | rows << 20;
  o.w1 = lane_a | (L > 2 ? r.w[1] >> 16 & 0xffe0u : whole) | (uint32_t)last << 16 | (L > 3 ? r.w[2] >> 16 & 0xffe0u : whole) << 16;
  o.w2 = (L > 1 ? r.get(L - 1) & 0xffe3u : whole + 32u) | ((uint32_t)(L - 1) & 3u) << 3 | ((uint32_t)row << 5 | (uint32_t)a) << 16;
  o.need = none ? INFINITY : logf(u.unif() * ratio) - prior;
  return o;
}

// ---- update of one tree ----------------------------------------------------------
struct Chain {            // the state of a chain and constants of the lane, in registers
  float R[K];             // residuals of the rows of this lane
  float sum;              // lane 0: sum of all residuals
  float s2;
  const Bits* bits;       // masks of the dataset for this lane
  Mask all;               // rows of this lane
  int lane;
  uint32_t own, last;     // small trees: bytes from the tree to the leaf of this lane; bits of w2 to add
};
__device__ __forceinline__ Leaf leaf_of(const Chain& h, int n) {
  if (PROBIT) return D.leaf[n];
  Leaf l;
  const float v = h.s2 + (float)n * p.tau;
  l.c = p.tau / v;
  l.h = 0.5f * l.c / h.s2;
  l.d = sqrtf(l.c * h.s2);
  l.a = 0.5f * logf(v / h.s2);
  return l;
}
// Rows of this lane, as bits.
__device__ __forceinline__ Mask rows_of(int N, int lane) {
  const int n = lane < N ? (N - 1 - lane) / LANES + 1 : 0;
  return n >= (int)sizeof(Mask) * 8 ? ~(Mask)0 : ((Mask)1 << n) - 1;
}

// The decision about proposal `o`, new values for all leaves of T, and the residuals.
// z: standard normal draw of this lane.
template <bool SMALL> __device__ __forceinline__ bool update(Chain& h, Tree* T, const Order& o, float z) {
  const int lane = h.lane, L = (o.w0 >> 10) & 31u, qb = SMALL ? 3 : L - 1;
  const bool pair = o.w0 & 256u;
  // ---- the leaf of this lane: old value, number of rows
  const uint32_t at = SMALL ? h.own | (o.w2 & h.last) : 8u * min(lane, MAXL - 1);
  const uint2 rec = *(const uint2*)((const char*)T + at);
  const float mu = __uint_as_float(rec.x), mua = __shfl_sync(ALL, mu, o.w1), mub = __shfl_sync(ALL, mu, qb);

  // ---- rows of the leaves
  Mask ma, mb, A = 0, B = 0, C = 0, Z = 0, big[MAXL];
  if (SMALL) {                         // lanes 0 to 3
    const Mask x1 = h.bits[o.w1 & 0x3fe0u], x2 = h.bits[(o.w1 >> 16) & 0x3fe0u], x3 = h.bits[o.w2 & 0x3fe0u];
    A = h.all & x1;
    B = h.all & ~x1;
    C = (o.w0 & 0x8000u ? B : A) & ~x2;
    A &= ~C; B &= ~C;
    Z = (o.w2 & 2u ? C : o.w2 & 1u ? B : A) & ~x3;
    A &= ~Z; B &= ~Z; C &= ~Z;
    ma = o.w1 & 2u ? (o.w1 & 1u ? Z : C) : (o.w1 & 1u ? B : A);
    mb = pair ? Z : 0;
  } else {
    leaf_masks(h.bits, h.all, L, T, big);
    ma = big[o.w1 & 15u];
    mb = pair ? big[qb] : 0;
  }
  const Mask x4 = h.bits[(o.w2 >> 16) & 0x3fe0u], left = (ma | mb) & x4;

  // ---- sums over the leaves; over the left part of the new rule without old values
  const float fa = (float)popc((Mask)(ma & x4)), fb = (float)popc((Mask)(mb & x4));
  const float v = sum4(fmaf(fb, mub, fmaf(fa, mua, pick(h.R, left))), pick(h.R, B), fa + fb, pick(h.R, Z), lane);
  float s = v, rest = h.sum;
  if (SMALL) {
    rest = rest - __shfl_sync(ALL, v, 1) - __shfl_sync(ALL, v, 3);
    if (o.w0 & 64u) { // 4 leaves
      const float x = all_sum(pick(h.R, C));
      rest -= x;
      s = lane == 2 ? x : s;
    }
  } else {
#pragma unroll 1
    for (int k = 1; k < L; ++k) {
      const float x = all_sum(pick(h.R, big[k]));
      rest -= x;
      s = lane == k ? x : s;
    }
  }
  s = lane == 0 ? rest : s;

  // ---- the leaves without their old values, and the two parts in the proposal:
  // log likelihood and new value
  const int n0 = rec.y & 0xffffu, rows = o.w0 >> 20;
  const float P0 = fmaf((float)n0, mu, s), Pa = __shfl_sync(ALL, P0, o.w1), Pb = __shfl_sync(ALL, P0, qb);
  const float S1 = __shfl_sync(ALL, v, 0), S2 = Pa + (pair ? Pb : 0.0f) - S1;
  const int n1 = (int)__shfl_sync(ALL, v, 2), n2 = rows - n1;
  const bool odd = lane & 1, late = lane & 16;
  const float P = late ? (odd ? S2 : S1) : P0;
  const int n = late ? (odd ? n2 : n1) : n0;
  const Leaf l = leaf_of(h, n);
  const float ll = fmaf(l.h * P, P, -l.a), m = fmaf(l.c, P, l.d * z);
  const float lla = __shfl_sync(ALL, ll, o.w1), llb = __shfl_sync(ALL, ll, qb);
  const float gain = __shfl_sync(ALL, ll, 16) + __shfl_sync(ALL, ll, 17) - lla - (pair ? llb : 0.0f);
  const int least = o.w0 & 512u ? p.min_leaf : 0;
  const bool acc = o.need < gain & min(n1, n2) >= least;

  // ---- residuals: old values out, new ones in. All rows get what the second part of
  // the node gets, the others the difference.
  const float e1 = __shfl_sync(ALL, m, acc ? 16u : o.w1), e2 = __shfl_sync(ALL, m, acc ? 17 : qb), base = mub - e2;
  const uint32_t rec_a = __shfl_sync(ALL, rec.y, o.w1);
#pragma unroll
  for (int k = 0; k < K; ++k) h.R[k] += base;
  shift(h.R, ma, mua - mub);
  shift(h.R, acc ? left : ma, e2 - e1);
  uint32_t others = SMALL ? o.w0 & 15u : ((1u << (L - pair)) - 1u) & ~(1u << (o.w1 & 15u));
  const float d = mu - m;
#pragma unroll 1
  while (others) {
    const int k = __ffs(others) - 1;
    others &= others - 1u;
    const Mask q = SMALL ? (k & 2 ? (k & 1 ? Z : C) : (k & 1 ? B : A)) : big[k];
    shift(h.R, q, __shfl_sync(ALL, d, k) - base);
  }

  // ---- the new tree
  bool live;
  if (SMALL) live = ((acc ? o.w0 & 0x3000fu : (o.w0 >> 4) & 15u) >> lane) & 1u;
  else live = late ? acc && lane < 18 : lane < L && !(acc && (lane == (int)(o.w1 & 15u) || (pair && lane == qb)));
  const uint32_t to = late ? ((odd ? o.w1 : o.w2) >> 13) & 0x78u : at, word = late ? ((odd ? o.w2 : rec_a) & 0xffff0000u) | n : rec.y;
  if (live) *(uint2*)((char*)T + to) = make_uint2(__float_as_uint(m), word);
  float rs = live ? fmaf(-(float)n, m, P) : 0.0f;   // sum of the residuals of the leaf
  rs += __shfl_xor_sync(ALL, rs, 16);
  if (!SMALL) {
    rs += __shfl_xor_sync(ALL, rs, 8);
    rs += __shfl_xor_sync(ALL, rs, 4);
  }
  rs += __shfl_xor_sync(ALL, rs, 2);
  h.sum = rs + __shfl_xor_sync(ALL, rs, 1);
  return acc;
}

// ---- the sampler -----------------------------------------------------------------
// Between the steps of an iteration the state of a chain is in device memory. The steps
// are functions of their own to keep the registers of one free of what others need.
struct Work {             // shared memory of a chain
  Order order[LANES];
  float z[LANES * ROLES]; // normal random numbers, ROLES per tree
};

// Residuals from the trees, so rounding does not build up over long runs.
__device__ RARE void rebuild(int c, int b, int lane) {
  float* const R = D.R + (size_t)c * ROWS + lane;
  const float* const goal = PROBIT ? D.z + (size_t)c * ROWS + lane : D.y + (size_t)b * ROWS + lane;
  const Bits* const bits = D.bits + (size_t)b * (2 * p.n_cut + 2) * LANES + lane;
  const Mask all = rows_of(D.N[b], lane);
#pragma unroll 1
  for (int k = 0; k < K; ++k) R[k * LANES] = goal[k * LANES];
#pragma unroll 1
  for (int t = 0; t < p.m; ++t) {
    Rules q;
    q.load(D.tree + (size_t)c * p.m + t);
    Mask m[MAXL];
    leaf_masks(bits, all, q.L, q.T, m);
#pragma unroll 1
    for (int k = 0; k < q.L; ++k) {
      const float mu = q.T->leaf[k].mu;
#pragma unroll 1
      for (Mask x = m[k]; x; x &= x - 1) R[(__ffsll((long long)x) - 1) * LANES] -= mu;
    }
  }
}

// Latent outcomes of the probit model.
__device__ RARE void latent(int c, int b, int lane) {
  float *const R = D.R + (size_t)c * ROWS + lane, *const z = D.z + (size_t)c * ROWS + lane;
  const Mask one = D.one[(size_t)b * LANES + lane];
  Rng r;
  r.load(c, lane);
#pragma unroll 1
  for (int k = 0; lane + k * LANES < D.N[b]; ++k) {
    const float f = z[k * LANES] - R[k * LANES], sign = ((one >> k) & 1u) ? 1.0f : -1.0f;
    const float e = sign * tail_normal(-sign * f, r.unif());
    z[k * LANES] = f + e;
    R[k * LANES] = e;
  }
  r.store(c, lane);
}

// Residual variance of the gaussian model.
__device__ RARE void variance(int c, int b, int lane) {
  const float* const R = D.R + (size_t)c * ROWS + lane;
  float s = 0.0f, g = 0.0f;
#pragma unroll 1
  for (int k = 0; lane + k * LANES < D.N[b]; ++k) s += R[k * LANES] * R[k * LANES];
  s = all_sum(s);
  if (lane == 0) {
    Rng r;
    r.load(c, lane);
    g = r.gamma(0.5f * (p.nu + (float)D.N[b]));
    r.store(c, lane);
    D.s2[c] = 0.5f * (p.nu * D.lambda[b] + s) / g;
  }
  __syncwarp();
}

// Updates all trees; returns their number of leaves.
__device__ RARE int sweep(Work* work, int c, int b, int lane, int count) {
  Chain h;
  {
    const float* const R = D.R + (size_t)c * ROWS + lane;
#pragma unroll
    for (int k = 0; k < K; ++k) h.R[k] = R[k * LANES];
  }
  h.s2 = PROBIT ? 1.0f : D.s2[c];
  h.bits = D.bits + (size_t)b * (2 * p.n_cut + 2) * LANES + lane;
  h.all = rows_of(D.N[b], lane);
  h.lane = lane;
  h.own = lane < 3 ? 8u * lane : 0u;
  h.last = lane == 3 ? 0x18u : 0u;
  h.sum = all_sum(pick(h.R, h.all));
  Rng r;
  r.load(c, lane);
  Tree* T = D.tree + (size_t)c * p.m;
  int n_leaf = 0, n_acc = 0;
#pragma unroll 1
  for (int left = p.m; left > 0; left -= LANES) {
    // ---- every lane prepares one tree, and normal random numbers for all
    if (lane < left) work->order[lane] = propose(r, T + lane, D.nc[2 * b], D.nc[2 * b + 1]);
#pragma unroll 1
    for (int i = 0; i < ROLES; i += 2) r.normals(work->z[i * LANES + lane], work->z[(i + 1) * LANES + lane]);
    __syncwarp();
    const float* z = work->z + (lane < 4 ? lane : lane == 16 ? 4 : 5);
    const Order* o = work->order;
    const Order* const end = o + min(LANES, left);
    uint32_t taken = 0u;               // accepted proposals, the last one in bit 0
#pragma unroll 1
    for (; o < end; ++o, ++T, z += ROLES) {
      const Order w = *o;
      bool acc;
      if ((w.w0 & 0x7c00u) <= 0x1000u) acc = update<true>(h, T, w, *z);
      else {
        float x, y;
        r.normals(x, y);
        acc = update<false>(h, T, w, x);
      }
      taken = 2u * taken + (acc ? 1u : 0u);
    }
    if (lane < left) {
      const uint32_t w0 = work->order[lane].w0;
      n_leaf += (w0 >> 10) & 31u;
      if ((taken >> (min(LANES, left) - 1 - lane)) & 1u) { n_leaf += (int)((w0 >> 18) & 3u) - 1; ++n_acc; }
    }
  }
  {
    float* const R = D.R + (size_t)c * ROWS + lane;
#pragma unroll
    for (int k = 0; k < K; ++k) R[k * LANES] = h.R[k];
  }
  r.store(c, lane);
  n_leaf = (int)all_sum((float)n_leaf);
  n_acc = (int)all_sum((float)n_acc);
  if (lane == 0 && count) { D.moves[2 * c] += n_acc; D.moves[2 * c + 1] += n_leaf; }
  return n_leaf;
}

// Puts the leaves of all trees into the buffer; false if they do not fit.
__device__ RARE bool put_leaves(int c, int b, int lane, int total) {
  int* const first = D.first + (size_t)c * (p.max_draws + 1);
  const int n = D.n_draw[c];
  int pos = first[n];
  if (n >= p.max_draws || pos + total + 3 > p.cap) return false;
  uint32_t* const rect = D.rect + (size_t)c * p.cap;
  int* const val = D.val + (size_t)c * p.cap;
#pragma unroll 1
  for (int t0 = 0; t0 < p.m; t0 += LANES) {
    Rules q;
    q.L = 0;
    if (t0 + lane < p.m) q.load(D.tree + (size_t)c * p.m + t0 + lane);
    int end = q.L;
#pragma unroll 1
    for (int o = 1; o < LANES; o <<= 1) {
      const int v = __shfl_up_sync(ALL, end, o);
      if (lane >= o) end += v;
    }
#pragma unroll 1
    for (int k = 0; k < q.L; ++k) {
      const Region g = region_of(q, k, q.L, D.nc[2 * b], D.nc[2 * b + 1]);
      rect[pos + end - q.L + k] = (uint32_t)g.lo0 | (uint32_t)g.hi0 << 8 | (uint32_t)g.lo1 << 16 | (uint32_t)g.hi1 << 24;
      val[pos + end - q.L + k] = __float2int_rn(q.T->leaf[k].mu * FIXED);
    }
    pos += __shfl_sync(ALL, end, 31);
  }
  const int next = (pos + 3) & ~3;     // table_kernel reads 4 leaves at once
  if (pos + lane < next) rect[pos + lane] = val[pos + lane] = 0;
  if (lane == 0) { first[n + 1] = next; D.n_draw[c] = n + 1; }
  __syncwarp();
  return true;
}

// Adds draw `s` of the expected outcomes of the rows to the sums.
__device__ RARE void put_rows(int c, int b, int lane, int s) {
  const float* const R = D.R + (size_t)c * ROWS + lane;
  const float* const goal = PROBIT ? D.z + (size_t)c * ROWS + lane : D.y + (size_t)b * ROWS + lane;
  const float thr = p.has_thr ? D.thr[b] : INFINITY;
  float* const acc = D.acc + (((size_t)c * 2 + (s >= p.n_post / 2)) * ROWS + lane) * 2;
  float* const exc = D.exc + (size_t)c * ROWS + lane;
  float* const keep = D.keep ? D.keep + ((size_t)c * p.n_post + s) * ROWS + lane : nullptr;
#pragma unroll 1
  for (int k = 0; lane + k * LANES < D.N[b]; ++k) {
    const float f = goal[k * LANES] - R[k * LANES], x = PROBIT ? phi(f) : f;
    acc[2 * k * LANES] += x;
    acc[2 * k * LANES + 1] += x * x;
    if (f >= thr) exc[k * LANES] += 1.0f;
    if (keep) keep[k * LANES] = x;
  }
  if (lane == 0) D.sig[(size_t)c * p.n_post + s] = PROBIT ? 1.0f : sqrtf(D.s2[c]);
}

// Runs every chain up to iteration it1, or until its leaves do not fit into the buffer.
__global__ void MAX_BLOCK(256) REGS sample_kernel(int it1) {
  extern __shared__ Work s_work[];
  const int lane = threadIdx.x % LANES, w = threadIdx.x / LANES;
  const int c = blockIdx.x * p.per_block + w, b = c / p.chains;
  int it = D.it[c], waiting = D.wait[c];   // waiting: number of leaves of a draw that is not in the buffer
#pragma unroll 1
  for (; it < it1; ++it) {
    int total = waiting;
    if (!waiting) {
      if (it % 64 == 0 && it > 0) rebuild(c, b, lane);
      if (PROBIT) latent(c, b, lane);
      __syncwarp();
      total = sweep(s_work + w, c, b, lane, it >= p.n_warm);
      if (!PROBIT) variance(c, b, lane);
    }
    const int s = it - p.n_warm;
    if (s < 0 || s % p.thin != 0 || s / p.thin >= p.n_post) continue;
    waiting = 0;
    if (p.table && !put_leaves(c, b, lane, total)) { waiting = total; break; }
    put_rows(c, b, lane, s / p.thin);
    __syncwarp();
  }
  if (lane == 0) {
    D.it[c] = it;
    D.wait[c] = waiting;
    if (it < it1) atomicAdd(D.left, 1);
  }
}

// ---- the table of cells ------------------------------------------------------------
// Draws of a chain that has done `it` iterations, without the n that are in the buffer.
__device__ __forceinline__ int draws_before(int it, int n) {
  const int k = it - p.n_warm;
  return min(p.n_post, k <= 0 ? 0 : (k + p.thin - 1) / p.thin) - n;
}

// Adds the draws in the buffer to the sums of all rows and STRIP columns of the cells of
// one chain; a lane has one row. A leaf adds its value at two corners and takes it back
// at the others, clipped to these columns; running sums in both directions give the sum
// of trees.
__global__ void MAX_BLOCK(512) table_kernel(int n_across) {
  extern __shared__ __align__(16) int s_mem[];
  const int t = threadIdx.x, T = blockDim.x, lane = t % LANES, w = t / LANES;
  const int c = blockIdx.x / n_across, b = c / p.chains, c0 = (blockIdx.x % n_across) * STRIP;
  int* const s_d = s_mem;              // [STRIP][T] changes from cell to cell
  int* const s_carry = s_mem + STRIP * T + w * STRIP;   // [warps + 1][STRIP] sums of the rows of the warps above
  const uint4* const rect = (const uint4*)(D.rect + (size_t)c * p.cap);
  const int4* const val = (const int4*)(D.val + (size_t)c * p.cap);
  const int* const first = D.first + (size_t)c * (p.max_draws + 1);
  const int n = D.n_draw[c];
  const float thr = p.has_thr ? D.thr[b] : INFINITY;
  const int done = draws_before(D.it[c], n);
  uint32_t s1[STRIP], sq[STRIP];
  uint32_t ex[STRIP / 4];              // 4 numbers of draws, at most max_draws each
  int from[5];                         // 1 if the lane adds what comes from 1, 2, 4, 8, 16 lanes above
#pragma unroll
  for (int i = 0; i < 5; ++i) from[i] = lane >= (1 << i);
#pragma unroll
  for (int q = 0; q < STRIP; ++q) { s1[q] = sq[q] = 0u; ex[q / 4] = 0u; s_d[q * T + t] = 0; }
  auto flush = [&](int half, int m) {  // adds the last m draws to the sums
    if (t >= p.nb0) return;
    const size_t cells = (size_t)p.nb0 * p.nb1, cell = (size_t)t * p.nb1 + c0;
    long long* const o = D.tacc + (((size_t)c * 2 + half) * cells + cell) * 2;
    float* const e = D.texc + (size_t)c * cells + cell;
    const uint32_t z1 = m * __float_as_uint(SHIFT1), z2 = m * __float_as_uint(SHIFT2);
#pragma unroll
    for (int q = 0; q < STRIP; ++q) if (c0 + q < p.nb1) {
      o[2 * q] += (int)(s1[q] - z1);
      o[2 * q + 1] += (int)(sq[q] - z2);
      e[q] += (float)((ex[q / 4] >> (8 * (q % 4))) & 255u);
      s1[q] = sq[q] = 0u;
    }
#pragma unroll
    for (int q = 0; q < STRIP / 4; ++q) ex[q] = 0u;
  };
  auto add = [&](uint32_t g, int v) {
    const int b0 = max((int)((g >> 16) & 255u) - c0, 0), b1 = (int)(g >> 24) + 1 - c0;
    if (b1 <= 0 || b0 >= STRIP) return;
    const int a0 = g & 255u, a1 = ((g >> 8) & 255u) + 1u;   // a1 < T, see the call
    atomicAdd(s_d + b0 * T + a0, v);
    atomicAdd(s_d + b0 * T + a1, -v);
    if (b1 < STRIP) {
      atomicAdd(s_d + b1 * T + a0, -v);
      atomicAdd(s_d + b1 * T + a1, v);
    }
  };
  const int half = p.n_post / 2 - done;   // draws of the first half
#pragma unroll 1
  for (int d = 0; d < n; ++d) {
    if (d > 0 && d == half) flush(0, d);
#pragma unroll 1
    for (int i = first[d] / 4 + t; i < first[d + 1] / 4; i += T) {
      const uint4 g = rect[i];
      const int4 v = val[i];
      add(g.x, v.x); add(g.y, v.y); add(g.z, v.z); add(g.w, v.w);
    }
    __syncthreads();
    int g = 0, f[STRIP];
#pragma unroll
    for (int q = 0; q < STRIP; ++q) {
      g += s_d[q * T + t];
      s_d[q * T + t] = 0;
      int x = g;
#pragma unroll
      for (int i = 0; i < 5; ++i) x += from[i] * __shfl_up_sync(ALL, x, 1 << i);
      if (lane == LANES - 1) s_carry[STRIP + q] = x;
      f[q] = x;
    }
    __syncthreads();
#pragma unroll 1
    for (const int* above = s_carry; above > s_mem + STRIP * T; above -= STRIP) {
#pragma unroll
      for (int q = 0; q < STRIP; q += 4) {
        const int4 v = *(const int4*)(above + q);
        f[q] += v.x; f[q + 1] += v.y; f[q + 2] += v.z; f[q + 3] += v.w;
      }
    }
#pragma unroll
    for (int q = 0; q < STRIP; ++q) {
      const float x = (float)f[q] * (1.0f / FIXED), y = PROBIT ? phi(x) : fminf(fmaxf(x, -MOST), MOST);
      s1[q] += __float_as_uint(y + SHIFT1);
      sq[q] += __float_as_uint(y * y + SHIFT2);
      if (x >= thr) ex[q / 4] += 1u << (8 * (q % 4));
    }
  }
  if (n > 0) flush(n > half, half > 0 && half < n ? n - half : n);
}

// Mean, sd, split R-hat and number of draws above the threshold of the entries
// idx[b][.] (null: all) of sums over [C][2][M], which are in units of u1 and u2.
template <class T>
__global__ void MAX_BLOCK(256) stats_kernel(int B, int chains, int n_post, int M, int G, const T* acc, double u1, double u2, const float* exc, const int* idx, float* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)B * G) return;
  const int b = (int)(i / G), j = idx ? idx[i] : (int)(i % G);
  const int h1 = n_post / 2, h2 = n_post - h1, S = n_post * chains;
  double t1 = 0, t2 = 0, e = 0, mm = 0, mv = 0, m2 = 0;
  int k = 0;
  for (int c = 0; c < chains; ++c) {
    const size_t cc = (size_t)b * chains + c;
    e += exc[cc * M + j];
    for (int q = 0; q < 2; ++q) {
      const int n = q ? h2 : h1;
      if (n < 1) continue;
      const T* a = acc + ((cc * 2 + q) * M + j) * 2;
      const double x = u1 * a[0], y = u2 * a[1];
      t1 += x; t2 += y;
      if (n > 1) { const double m = x / n; mm += m; m2 += m * m; mv += max(0.0, (y - n * m * m) / (n - 1)); ++k; }
    }
  }
  const double m = t1 / S;
  float* o = out + 4 * i;
  o[0] = (float)m;
  o[1] = S > 1 ? (float)sqrt(max(0.0, (t2 - S * m * m) / (S - 1))) : NAN;
  o[2] = NAN;
  o[3] = (float)e;
  if (k > 1 && mv > 0) {
    const double w = mv / k, bb = max(0.0, (m2 - mm * mm / k) / (k - 1)), n = 0.5 * n_post;
    o[2] = (float)sqrt((n - 1) / n + bb / w);
  }
}

// The draws in the buffer for the new rows, given by their cells: [C][n_post][G].
__global__ void rows_kernel(int G, const int* idx, float* out) {
  const int per = (G + LANES - 1) / LANES, c = blockIdx.x / per, g = (blockIdx.x % per) * LANES + threadIdx.x;
  if (g >= G) return;
  const int j = idx[(size_t)(c / p.chains) * G + g], u = j / p.nb1, v = j % p.nb1;
  const uint32_t* const rect = D.rect + (size_t)c * p.cap;
  const int* const val = D.val + (size_t)c * p.cap;
  const int* const first = D.first + (size_t)c * (p.max_draws + 1);
  const int n = D.n_draw[c], done = draws_before(D.it[c], n);
  for (int d = 0; d < n; ++d) {
    int f = 0;
    for (int i = first[d]; i < first[d + 1]; ++i) {
      const uint32_t r = rect[i];
      if (u >= (int)(r & 255u) && u <= (int)((r >> 8) & 255u) && v >= (int)((r >> 16) & 255u) && v <= (int)(r >> 24)) f += val[i];
    }
    const float x = (float)f * (1.0f / FIXED);
    out[((size_t)c * p.n_post + done + d) * G + g] = PROBIT ? phi(x) : x;
  }
}

// Sums of the kept draws over the rows of groups g0 to g0 + 3, [n][S][4].
__global__ void group_kernel(int chains, int n_post, int S, int per, int g0, const float* keep, const int* ds, const int* use,
                             const int* code, float* out) {
  const int lane = threadIdx.x, per_set = (S + per - 1) / per, i = blockIdx.x / per_set, b = ds[i];
  int g[K];
#pragma unroll
  for (int k = 0; k < K; ++k) g[k] = code[(size_t)i * ROWS + k * LANES + lane] - g0;
  for (int s = (blockIdx.x % per_set) * per; s < min(S, (int)(blockIdx.x % per_set + 1) * per); ++s) {
    const int d = use ? use[s] : s;
    const float* x = keep + ((size_t)b * chains * n_post + d) * ROWS + lane;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const float v = x[k * LANES];
#pragma unroll
      for (int q = 0; q < 4; ++q) if (g[k] == q) a[q] += v;
    }
    const float v = sum4(a[0], a[1], a[2], a[3], lane);
    if (lane < 4) out[((size_t)i * S + s) * 4 + lane] = v;
  }
}

// ==== host =========================================================================
// n_cut equally spaced cut points between the smallest and the largest value, as in
// dbarts. Values up to a cut point go left: bin(x) = number of cut points below x.
struct Cuts {
  double lo = 0, step = 0;
  int n = 0;
  Cuts() {}
  Cuts(const double* x, int len, int n_cut) {
    double hi = lo = x[0];
    for (int i = 1; i < len; ++i) { lo = std::min(lo, x[i]); hi = std::max(hi, x[i]); }
    if (hi > lo) { n = n_cut; step = hi - lo; }
  }
  double at(int i) const { return lo + step * (i + 1) / (n + 1.0); }
  int bin(double v) const {
    if (n == 0) return 0;
    int i = (int)std::min((double)n, std::max(0.0, (v - lo) / step * (n + 1.0)));
    while (i > 0 && at(i - 1) >= v) --i;
    while (i < n && at(i) < v) ++i;
    return i;
  }
};

struct Part {             // datasets [b0, b1) on one device
  int dev = 0, b0 = 0, b1 = 0;
  Buffer<float> keep;     // [C][n_post][ROWS] expected outcomes of the rows
};
struct Fit {
  int B = 0, chains = 0, n_post = 0, nb1 = 1;
  size_t cells = 0;
  vector<double> loc, scl;
  vector<int> N;
  vector<Cuts> cuts;      // [B][2]
  vector<float> table;    // [B][cells][2] posterior mean and number of draws above the threshold
  vector<Part> parts;
  ~Fit() { for (auto& p : parts) { cudaSetDevice(p.dev); p.keep = Buffer<float>(); } }
};
std::mutex& g_mutex = *new std::mutex;
std::map<int, std::shared_ptr<Fit>>& g_fits = *new std::map<int, std::shared_ptr<Fit>>;
int g_next = 1;

struct Job {
  Par p;
  int P = 0, NM = 0, G = 0;
  const int* N;
  vector<const double*> x[2], xg[2];   // predictors of the rows and of the new rows
  const double *y, *loc, *scl, *lambda, *s2, *thr;   // y: [B][NM]
  const int* seed;
  double *mean, *sd, *exc, *rhat, *sig, *info, *draws;   // draws: null or [B][S][NM + G]
  double launch_ms = 100;
  Fit* fit = nullptr;                  // keeps what later calls need, or null
};

template <class F> void in_parallel(size_t n, F f) {
  const int nt = (int)std::max<size_t>(1, std::min<size_t>(std::min(8u, std::thread::hardware_concurrency()), n / 16));
  if (nt < 2) { for (size_t i = 0; i < n; ++i) f(i); return; }
  vector<std::thread> th;
  for (int w = 0; w < nt; ++w) th.emplace_back([&, w] { for (size_t i = w; i < n; i += nt) f(i); });
  for (auto& t : th) t.join();
}

uint64_t mix(uint64_t& k) {   // splitmix64
  k += 0x9E3779B97F4A7C15ULL;
  uint64_t x = k;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

void run_part(const Job& h, int dev, int b0, int b1, Part& part) {
  Par p = h.p;                         // these two hide the copies in device memory
  p.B = b1 - b0;
  const size_t B = p.B, C = B * p.chains, G = h.G, cells = (size_t)p.nb0 * p.nb1, row_bits = (size_t)(2 * p.n_cut + 2) * LANES;
  // ---- what the kernels read
  vector<uint8_t> nc(2 * B);
  vector<Bits> bits(B * row_bits);
  vector<Mask> one(PROBIT ? B * LANES : 0);
  vector<float> y(PROBIT ? 0 : B * ROWS), lam(B), thr(B), s2(C);
  vector<uint32_t> rng(C * 4 * LANES);
  vector<Tree> tree(C * p.m);
  vector<int> idx(B * G);
  in_parallel(B, [&](size_t i) {
    const int b = b0 + (int)i, N = h.N[b];
    Mask at[LANES];
    vector<vector<int>> rows(p.n_cut + 1);
    for (int v = 0; v < h.P; ++v) {
      const Cuts q(h.x[v][b], N, p.n_cut);
      if (h.fit) h.fit->cuts[2 * (size_t)b + v] = q;
      nc[2 * i + v] = (uint8_t)q.n;
      for (auto& r : rows) r.clear();
      for (int k = 0; k < N; ++k) rows[q.bin(h.x[v][b][k])].push_back(k);
      std::fill(at, at + LANES, (Mask)0);
      for (int u = 0; u < p.n_cut; ++u) {
        for (int k : rows[u]) at[k % LANES] |= (Mask)1 << (k / LANES);
        for (int l = 0; l < LANES; ++l) bits[i * row_bits + ((size_t)v * p.n_cut + u) * LANES + l] = (Bits)at[l];
      }
      if (G) for (size_t g = 0; g < G; ++g) idx[i * G + g] = v == 0 ? q.bin(h.xg[0][b][g]) * p.nb1 : idx[i * G + g] + q.bin(h.xg[1][b][g]);
    }
    std::fill_n(&bits[(i + 1) * row_bits - 2 * LANES], LANES, (Bits)~(Bits)0);
    for (int k = 0; k < N; ++k) {
      if (!PROBIT) y[i * ROWS + k] = (float)h.y[(size_t)b * h.NM + k];
      else if (h.y[(size_t)b * h.NM + k] > 0.5) one[i * LANES + k % LANES] |= (Mask)1 << (k / LANES);
    }
    lam[i] = (float)h.lambda[b];
    thr[i] = (float)h.thr[b];
    for (int c = 0; c < p.chains; ++c) {
      const size_t cc = i * p.chains + c;
      s2[cc] = (float)h.s2[b];
      uint64_t k = ((uint64_t)(uint32_t)h.seed[b] << 20) + (uint64_t)c;
      for (int l = 0; l < LANES; ++l) for (int q = 0; q < 2; ++q) {
        const uint64_t x = mix(k);
        rng[(cc * 4 + 2 * q) * LANES + l] = (uint32_t)x;
        rng[(cc * 4 + 2 * q + 1) * LANES + l] = (uint32_t)(x >> 32);
      }
      for (int t = 0; t < p.m; ++t) {
        Tree& T = tree[cc * p.m + t];
        for (Rec& l : T.leaf) l = Rec{0.0f, 0, (uint16_t)((2 * p.n_cut) << 5)};
        T.leaf[0].n = (uint16_t)N;
      }
    }
  });
  int N_max = 0;
  for (int b = b0; b < b1; ++b) N_max = std::max(N_max, h.N[b]);
  vector<Leaf> leaf(PROBIT ? N_max + 1 : 1);
  for (size_t n = 0; n < leaf.size(); ++n) {
    const double v = p.tau / (1.0 + (double)n * p.tau);
    leaf[n] = Leaf{(float)(0.5 * std::log1p((double)n * p.tau)), (float)(0.5 * v), (float)v, (float)std::sqrt(v)};
  }

  Dev D;
  std::memset(&D, 0, sizeof D);
  Buffer<int> dN(dev, h.N + b0, B), dit(dev, C), dwait(dev, C), dnd(dev, C), dleft(dev, 1);
  Buffer<uint8_t> dnc(dev, nc);
  Buffer<Bits> dbits(dev, bits);
  Buffer<Mask> done(dev, one);
  Buffer<float> dy(dev, y), dlam(dev, lam), dthr(dev, thr), ds2(dev, s2), dR(dev, C * ROWS), dz(dev, PROBIT ? C * ROWS : 1),
      dacc(dev, C * 4 * ROWS), dexc(dev, C * ROWS), dsig(dev, C * p.n_post);
  Buffer<Leaf> dleaf(dev, leaf);
  Buffer<Tree> dtree(dev, tree);
  Buffer<uint32_t> drng(dev, rng), dmoves(dev, C * 2);
  auto zero = [](auto& buf, size_t n) { MAP_CK(cudaMemset(buf.get(), 0, n * sizeof(*buf.get()))); };
  zero(dit, C); zero(dwait, C); zero(dnd, C); zero(dacc, C * 4 * ROWS); zero(dexc, C * ROWS); zero(dmoves, C * 2); zero(dR, C * ROWS);
  if (PROBIT) zero(dz, C * ROWS);
  else {
    vector<float> r0(C * ROWS);
    for (size_t c = 0; c < C; ++c) std::copy(&y[c / p.chains * ROWS], &y[c / p.chains * ROWS] + ROWS, &r0[c * ROWS]);
    MAP_CK(cudaMemcpy(dR.get(), r0.data(), r0.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  D.N = dN.get(); D.nc = dnc.get(); D.bits = dbits.get(); D.one = done.get(); D.y = dy.get(); D.lambda = dlam.get(); D.thr = dthr.get();
  D.leaf = dleaf.get(); D.tree = dtree.get(); D.R = dR.get(); D.z = dz.get(); D.rng = drng.get(); D.s2 = ds2.get(); D.it = dit.get();
  D.wait = dwait.get(); D.acc = dacc.get(); D.exc = dexc.get(); D.sig = dsig.get(); D.moves = dmoves.get(); D.n_draw = dnd.get(); D.left = dleft.get();
  if (h.fit || h.draws) { part.keep = Buffer<float>(dev, C * p.n_post * ROWS); D.keep = part.keep.get(); }
  Buffer<uint32_t> drect;
  Buffer<int> dval, dfirst, didx;
  Buffer<long long> dtacc;
  Buffer<float> dtexc, dnew;
  if (G) didx = Buffer<int>(dev, idx);
  if (G && h.draws) dnew = Buffer<float>(dev, C * p.n_post * G);
  if (p.table) {
    // room for some draws of every chain; a chain that runs out of space waits
    p.max_draws = std::min(p.n_post, 32);
    p.cap = (p.m * (3 * p.max_draws + 16) + 3) & ~3;
    drect = Buffer<uint32_t>(dev, C * p.cap); dval = Buffer<int>(dev, C * p.cap); dfirst = Buffer<int>(dev, C * (p.max_draws + 1));
    dtacc = Buffer<long long>(dev, C * 4 * cells); dtexc = Buffer<float>(dev, C * cells);
    zero(dfirst, C * (p.max_draws + 1)); zero(dtacc, C * 4 * cells); zero(dtexc, C * cells);
    D.rect = drect.get(); D.val = dval.get(); D.first = dfirst.get(); D.tacc = dtacc.get(); D.texc = dtexc.get();
  }

  MAP_CK(cudaMemcpyToSymbol(::p, &p, sizeof p));
  MAP_CK(cudaMemcpyToSymbol(::D, &D, sizeof D));

  // ---- short launches keep the display responsive; results do not depend on them
  const int total = p.n_warm + p.n_post * p.thin, down = p.nb0 / LANES + 1, across = (p.nb1 + STRIP - 1) / STRIP;   // more lanes than rows
  double step = 4;
  for (int it = 0; it < total;) {
    int k = std::min(total - it, std::max(1, (int)step));
    if (it < p.n_warm) k = std::min(k, p.n_warm - it);
    else if (p.table) k = std::min(k, p.max_draws * p.thin);
    const auto t0 = Clock::now();
    int waiting = 1;
    while (waiting) {
      zero(dleft, 1);
      sample_kernel<<<(unsigned)(C / p.per_block), LANES * p.per_block, (size_t)p.per_block * sizeof(Work)>>>(it + k);
      MAP_CK(cudaGetLastError());
      if (p.table && it + k > p.n_warm) {
        table_kernel<<<(unsigned)(C * across), LANES * down, (size_t)(LANES * down + down + 1) * STRIP * sizeof(int)>>>(across);
        MAP_CK(cudaGetLastError());
        if (dnew.get()) {
          rows_kernel<<<(unsigned)(C * ((G + LANES - 1) / LANES)), LANES>>>((int)G, didx.get(), dnew.get());
          MAP_CK(cudaGetLastError());
        }
        MAP_CK(cudaDeviceSynchronize());
        zero(dnd, C);
      }
      dleft.read(&waiting, 1);
    }
    const double ms = ms_since(t0);
    it += k;
    step = std::min(4.0 * step + 1, std::max(1.0, k * h.launch_ms / std::max(ms, 0.01)));
  }

  // ---- results
  auto stats = [&](const auto* acc, double u1, double u2, const float* exc, size_t M, size_t n, const int* pick, vector<float>& out) {
    out.resize(B * n * 4);
    Buffer<float> o(dev, out.size());
    stats_kernel<<<(unsigned)((B * n + 255) / 256), 256>>>((int)B, p.chains, p.n_post, (int)M, (int)n, acc, u1, u2, exc, pick, o.get());
    MAP_CK(cudaGetLastError());
    o.read(out.data(), out.size());
  };
  vector<float> sr, sg, st, dr, dg;
  stats(D.acc, 1.0, 1.0, D.exc, ROWS, ROWS, nullptr, sr);
  if (G) stats(D.tacc, UNIT1, UNIT2, D.texc, cells, G, didx.get(), sg);
  if (h.fit) stats(D.tacc, UNIT1, UNIT2, D.texc, cells, cells, nullptr, st);
  if (h.draws) {
    dr.resize(C * p.n_post * ROWS);
    part.keep.read(dr.data(), dr.size());
    dg.resize(dnew.get() ? C * p.n_post * G : 0);
    dnew.read(dg.data(), dg.size());
  }
  vector<float> sigma(C * p.n_post);
  vector<uint32_t> moves(C * 2);
  dsig.read(sigma.data(), sigma.size());
  dmoves.read(moves.data(), moves.size());
  const size_t W = (size_t)h.NM + G;
  in_parallel(B, [&](size_t i) {
    const size_t b = b0 + i;
    const double lo = h.loc[b], sc = h.scl[b], S = (double)p.chains * p.n_post;
    auto put = [&](size_t o, const float* v) { h.mean[o] = lo + sc * v[0]; h.sd[o] = sc * v[1]; h.rhat[o] = v[2]; h.exc[o] = v[3] / S; };
    for (int k = 0; k < h.NM; ++k) {
      const size_t o = b * W + k;
      if (k < h.N[b]) put(o, &sr[(i * ROWS + k) * 4]);
      else h.mean[o] = h.sd[o] = h.rhat[o] = h.exc[o] = NAN;
    }
    for (size_t g = 0; g < G; ++g) put(b * W + h.NM + g, &sg[(i * G + g) * 4]);
    if (h.fit) for (size_t j = 0; j < cells; ++j) {
      h.fit->table[(b * cells + j) * 2] = st[(i * cells + j) * 4];
      h.fit->table[(b * cells + j) * 2 + 1] = st[(i * cells + j) * 4 + 3];
    }
    if (h.draws) for (size_t s = 0; s < (size_t)p.chains * p.n_post; ++s) {
      double* const o = h.draws + (b * p.chains * p.n_post + s) * W;
      const size_t d = i * p.chains * p.n_post + s;
      for (int k = 0; k < h.NM; ++k) o[k] = k < h.N[b] ? lo + sc * dr[d * ROWS + k] : NAN;
      for (size_t g = 0; g < G; ++g) o[h.NM + g] = lo + sc * dg[d * G + g];
    }
    double a = 0, l = 0;
    for (int c = 0; c < p.chains; ++c) {
      const size_t cc = i * p.chains + c;
      a += moves[2 * cc]; l += moves[2 * cc + 1];
      for (int s = 0; s < p.n_post; ++s) h.sig[(b * p.chains + c) * p.n_post + s] = PROBIT ? 1.0 : sigma[cc * p.n_post + s] * sc;
    }
    const double nu = (double)p.chains * p.n_post * p.thin * p.m;
    h.info[2 * b] = a / nu;
    h.info[2 * b + 1] = l / nu;
  });
}

// Datasets [b0, b1) on one device, in parts that fit into its memory.
void run_device(const Job& h, int dev, int b0, int b1, vector<Part>* parts) {   // parts: kept with the fit
  MAP_CK(cudaSetDevice(dev));
  const Par& p = h.p;
  size_t fr = 0, tot = 0;
  MAP_CK(cudaMemGetInfo(&fr, &tot));
  const double cells = (double)p.nb0 * p.nb1, draws = std::min(p.n_post, 32);
  const double per = p.chains * ((double)p.m * sizeof(Tree) + 40.0 * ROWS + 1000.0 + 4.0 * p.n_post + (h.fit || h.draws ? 4.0 * ROWS * p.n_post : 0.0) + (h.draws ? 4.0 * h.G * p.n_post : 0.0) +
                                 (p.table ? 36.0 * cells + 8.0 * p.m * (3 * draws + 16) : 0.0)) + (2.0 * p.n_cut + 2) * LANES * sizeof(Bits) + 24.0 * h.G + 16.0 * cells;
  int k = std::max(1, (int)std::min(1e6, 0.7 * (double)fr / per));
  for (int b = b0; b < b1;) {
    const int e = std::min(b1, b + k);
    Part part;
    part.dev = dev; part.b0 = b; part.b1 = e;
    try { run_part(h, dev, b, e, part); }
    catch (const OutOfMemory&) {
      part.keep = Buffer<float>();
      pool(dev).trim();
      if (k == 1) throw;
      k = std::max(1, (e - b) / 2);
      continue;
    }
    if (h.fit) parts->push_back(std::move(part));
    b = e;
  }
}
}  // namespace

// opt: chains, N_max, new rows, trees, n_cut, warmup, draws, thin, min_leaf, has_theta,
//      keep (what later calls need), chains per block
// num: prior sd of a leaf value, nu, base, power, longest launch in ms
// X, XG: one list per predictor with a vector per dataset; y: [B][N_max], padded
// Results: mean, sd, exceed, rhat [B][N_max + new rows], sigma [B][S], info [B][2],
//          draws [B][S][N_max + new rows] or empty, ms [1 + devices], id of the fit
BRMSCUDA_EXPORT SEXP brmscuda_bart2_fit(SEXP opt, SEXP num, SEXP N, SEXP X, SEXP XG, SEXP y, SEXP loc, SEXP scl, SEXP lambda, SEXP s2, SEXP thr,
                                        SEXP seeds, SEXP devs, SEXP weight, SEXP mean, SEXP sd, SEXP exc, SEXP rhat, SEXP sigma, SEXP info,
                                        SEXP draws, SEXP ms, SEXP id, SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    const auto t0 = Clock::now();
    const int* o = R.INTEGER(opt);
    const double* q = R.REAL(num);
    Job h;
    Par& p = h.p;
    std::memset(&p, 0, sizeof p);
    p.B = R.LENGTH(N); p.chains = o[0]; h.NM = o[1]; h.G = o[2]; p.m = o[3]; p.n_cut = o[4]; p.n_warm = o[5]; p.n_post = o[6]; p.thin = o[7];
    p.min_leaf = o[8]; p.has_thr = o[9]; p.per_block = o[11];
    h.P = R.LENGTH(X);
    if (h.NM > ROWS || h.P < 1 || h.P > 2 || p.n_cut > 254 || p.chains % p.per_block) throw std::runtime_error("not a model for this library");
    p.tau = (float)(q[0] * q[0]); p.nu = (float)q[1];
    for (int d = 0; d <= DEPTH; ++d) {
      const double x = d < DEPTH ? q[2] * std::pow(1.0 + d, -q[3]) : 0.0;
      p.lp[d] = x > 0 ? (float)std::log(x) : -INFINITY;
      p.l1p[d] = (float)std::log1p(-x);
    }
    h.launch_ms = q[4];
    p.nb0 = p.n_cut + 1; p.nb1 = h.P > 1 ? p.n_cut + 1 : 1;
    p.table = h.G > 0 || o[10];
    h.N = R.INTEGER(N);
    for (int v = 0; v < h.P; ++v) for (int b = 0; b < p.B; ++b) {
      h.x[v].push_back(R.REAL(item(item(X, v), b)));
      if (h.G) h.xg[v].push_back(R.REAL(item(item(XG, v), b)));
    }
    h.y = R.REAL(y); h.loc = R.REAL(loc); h.scl = R.REAL(scl); h.lambda = R.REAL(lambda); h.s2 = R.REAL(s2); h.thr = R.REAL(thr); h.seed = R.INTEGER(seeds);
    h.mean = R.REAL(mean); h.sd = R.REAL(sd); h.exc = R.REAL(exc); h.rhat = R.REAL(rhat); h.sig = R.REAL(sigma); h.info = R.REAL(info);
    h.draws = R.LENGTH(draws) ? R.REAL(draws) : nullptr;
    const vector<int> dv = ints(devs);
    const int nd = (int)dv.size(), B = p.B;
    std::shared_ptr<Fit> fit;
    if (o[10]) {
      fit = std::make_shared<Fit>();
      fit->B = B; fit->chains = p.chains; fit->n_post = p.n_post; fit->nb1 = p.nb1; fit->cells = (size_t)p.nb0 * p.nb1;
      fit->N.assign(h.N, h.N + B); fit->loc.assign(h.loc, h.loc + B); fit->scl.assign(h.scl, h.scl + B);
      fit->cuts.resize(2 * (size_t)B); fit->table.resize((size_t)B * fit->cells * 2);
      h.fit = fit.get();
    }
    vector<int> cut(nd + 1, 0);
    double tot = 0, sum = 0;
    for (int d = 0; d < nd; ++d) tot += R.REAL(weight)[d];
    for (int d = 0; d < nd; ++d) { sum += R.REAL(weight)[d]; cut[d + 1] = d == nd - 1 ? B : (int)std::lround(B * sum / tot); }
    vector<vector<Part>> parts(nd);
    vector<std::string> err(nd);
    vector<std::thread> th;
    double* t = R.REAL(ms);
    for (int d = 0; d < nd; ++d) th.emplace_back([&, d] {
      if (cut[d + 1] <= cut[d]) return;
      const auto t1 = Clock::now();
      try { run_device(h, dv[d], cut[d], cut[d + 1], &parts[d]); }
      catch (const std::exception& e) { err[d] = "GPU " + std::to_string(dv[d]) + ": " + e.what(); }
      t[1 + d] = ms_since(t1);
    });
    for (auto& x : th) x.join();
    if (fit) for (auto& v : parts) for (auto& x : v) fit->parts.push_back(std::move(x));
    for (auto& e : err) if (!e.empty()) throw std::runtime_error(e);
    if (fit) {
      std::lock_guard<std::mutex> l(g_mutex);
      R.INTEGER(id)[0] = g_next;
      g_fits[g_next++] = fit;
    }
    t[0] = ms_since(t0);
  });
  return status;
}

static std::shared_ptr<Fit> fit_of(SEXP id) {
  std::lock_guard<std::mutex> l(g_mutex);
  auto it = g_fits.find(r_api().INTEGER(id)[0]);
  if (it == g_fits.end()) throw std::runtime_error("the draws are no longer on the GPU");
  return it->second;
}

// Posterior mean of the expected outcome of new rows, and share of draws above the
// threshold of the fit. X: as above, empty vectors for datasets without new rows.
BRMSCUDA_EXPORT SEXP brmscuda_bart2_predict(SEXP id, SEXP X, SEXP mean, SEXP exc, SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    const std::shared_ptr<Fit> f = fit_of(id);
    const int P = R.LENGTH(X);
    const double S = (double)f->chains * f->n_post;
    for (int b = 0; b < f->B; ++b) {
      const int n = R.LENGTH(item(mean, b));
      const double *x0 = R.REAL(item(item(X, 0), b)), *x1 = P > 1 ? R.REAL(item(item(X, 1), b)) : nullptr;
      double *m = R.REAL(item(mean, b)), *e = R.REAL(item(exc, b));
      const float* t = &f->table[(size_t)b * f->cells * 2];
      const Cuts* q = &f->cuts[2 * (size_t)b];
      for (int i = 0; i < n; ++i) {
        const int j = q[0].bin(x0[i]) * f->nb1 + (x1 ? q[1].bin(x1[i]) : 0);
        m[i] = f->loc[b] + f->scl[b] * t[2 * j];
        e[i] = t[2 * j + 1] / S;
      }
    }
  });
  return status;
}

// Average expected outcome by group of rows (codes from 0, -1 = none) for the draws
// `use` (from 0) of every dataset; out[[b]]: draws x groups, NA where a group is empty.
BRMSCUDA_EXPORT SEXP brmscuda_bart2_groups(SEXP id, SEXP use_, SEXP group, SEXP n_groups, SEXP out, SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    const std::shared_ptr<Fit> f = fit_of(id);
    const vector<int> use = ints(use_);
    const int S = (int)use.size(), ng = R.INTEGER(n_groups)[0], PER = 64;
    for (const Part& pt : f->parts) {
      MAP_CK(cudaSetDevice(pt.dev));
      const int n = pt.b1 - pt.b0;
      vector<int> code((size_t)n * ROWS, -1), ds(n);
      vector<vector<int>> rows(n, vector<int>(ng, 0));
      for (int i = 0; i < n; ++i) {
        SEXP g = item(group, pt.b0 + i);
        if (R.LENGTH(g) != f->N[pt.b0 + i]) throw std::runtime_error("one group per row is needed");
        ds[i] = i;
        for (int k = 0; k < R.LENGTH(g); ++k) {
          const int v = R.INTEGER(g)[k];
          code[(size_t)i * ROWS + k] = v;
          if (v >= 0 && v < ng) ++rows[i][v];
        }
      }
      Buffer<int> dcode(pt.dev, code), dds(pt.dev, ds), duse(pt.dev, use);
      Buffer<float> dout(pt.dev, (size_t)n * S * 4);
      vector<float> h((size_t)n * S * 4);
      for (int g0 = 0; g0 < ng; g0 += 4) {
        group_kernel<<<(unsigned)(n * ((S + PER - 1) / PER)), LANES>>>(f->chains, f->n_post, S, PER, g0, pt.keep.get(), dds.get(), duse.get(), dcode.get(), dout.get());
        MAP_CK(cudaGetLastError());
        dout.read(h.data(), h.size());
        for (int i = 0; i < n; ++i) for (int g = g0; g < std::min(ng, g0 + 4); ++g) {
          const int b = pt.b0 + i;
          if (!rows[i][g]) continue;
          double* o = R.REAL(item(out, b)) + (size_t)g * S;
          for (int s = 0; s < S; ++s) o[s] = f->loc[b] + f->scl[b] * ((double)h[((size_t)i * S + s) * 4 + g - g0] / rows[i][g]);
        }
      }
    }
  });
  return status;
}

// Releases the draws of a fit; id 0: the memory that is kept for later calls.
BRMSCUDA_EXPORT SEXP brmscuda_bart2_free(SEXP id) {
  std::shared_ptr<Fit> f;
  if (r_api().INTEGER(id)[0] == 0) {
    trim_pools();
  } else {
    std::lock_guard<std::mutex> l(g_mutex);
    auto it = g_fits.find(r_api().INTEGER(id)[0]);
    if (it != g_fits.end()) { f = it->second; g_fits.erase(it); }
  }
  return id;
}
