// ==============================================================================
// brmscuda_map_hsgp.cuh -- Bernoulli-logit model with one two-dimensional Hilbert
// space GP of any kernel, with one length-scale or one per covariate
//
// f = U (sd S(l) o z) V' with the K sines of each covariate in U and V. The square
// root S of a Matern spectrum is no product over the covariates, so the frames of
// brmscuda_map_gp.cuh do not apply. Here both bases are reduced to R orthonormal
// columns, U = Q1 B1 and V = Q2 B2, and P products of them are kept:
//   f = sum_e Q1_i(e) Q2_j(e) T_e,   T = a(l) L(l) x,   x ~ N(0, I)
// with a = sd times the largest value of S(l) and L L' = the covariance of T / a.
// L comes from a table in log l (one or two dimensions). Sampled are
//   x_e = c xi_e + m,  c^2 = 1 / (1 + a^2 r_e(l)^2),  m = a t_e(l) c^2,
// the intercept as m0 + A b - <c1, T>, and log sd and log l through monotone maps.
// output() draws the directions of z that T does not depend on from their prior.
//
// Constants of a dataset
//   aux: m0, A, lo1, 1 / h1, lo2, 1 / h2, freq1_1^2, freq2_1^2 | pairs | c1 | maps
//   tab: freq1^2, freq2^2, delta | B1, B2 as sums of two floats
//        | per node L (see at()) and r, t of every coordinate
// Table entries are (value, slope), or with two length-scales (value, slope 1,
// slope 2, cross derivative), for cubic Hermite interpolation.
// ==============================================================================
#ifndef BRMSCUDA_MAP_HSGP_CUH_
#define BRMSCUDA_MAP_HSGP_CUH_

#include "brmscuda_map_linear.cuh"

namespace brmscuda_map {

// Config: R, KB (sines per covariate), J, OBS, P (products), LS (length-scales),
//   NODES1, NODES2 (1 if LS = 1), LO1, HI1, LO2, HI2 (range of the table in log l),
//   NU2 (2 nu; 0: squared exponential), LOG_C0,
//   prior_b(i, x, d), prior_sd(x, d), prior_ls(h, x, d), OUT_B, OUT_SD, OUT_LS, OUT_Z, D
template <class C_> struct HsgpModel {
  using C = C_;
  static constexpr int R = C::R, KB = C::KB, P = C::P, LS = C::LS, LD = (R + 3) / 4 * 4, DIM = 2;
  using S = brmscuda_map::Shape<R, R, C::J, LD>;
  static constexpr int N = P + P % 2, H = N / 2, E = (N + 1) * H;   // L has N rows, the last one may be empty
  static constexpr int D = P + 2 + LS, KP = (P + WARP - 1) / WARP, KE = (E + WARP - 1) / WARP;
  static constexpr bool KEEP = KE <= 16;   // slopes of L in registers, or read again
  static constexpr int AUX_C1 = 8 + (P + 3) / 4 * 4, AUX_MAP = AUX_C1 + (P + 3) / 4 * 4, AUX = AUX_MAP + (1 + LS) * MAP_SEG * 4;
  static constexpr int NC = LS == 2 ? 4 : 2, NODE_X = (E * NC + 3) / 4 * 4, NODE = NODE_X + 2 * NC * P;
  static constexpr int TAB_B = (2 * KB + 1 + 3) / 4 * 4, THEAD = TAB_B + 4 * R * KB, TAB = THEAD + C::NODES1 * C::NODES2 * NODE;
  static constexpr int NATURAL = C::D, W1 = KB, W2 = KB, LDW = (KB + 3) / 4 * 4;

  struct Data { int n; const float *F, *aux, *tab; };
  struct Shared { float L[E], T[R * LD], G[R * LD], z[N], g[N], y[1 + LS]; };

  // Place of L[i][j], j <= i: the triangle as a rectangle of N + 1 rows and N / 2 columns.
  MAP_HD static constexpr int at(int i, int j) { return j < H ? j * (N + 1) + i + 1 : (i - H) * (N + 1) + j - H; }
  MAP_HD static void entry(int e, int& i, int& j) {
    const int c = e / (N + 1), r = e % (N + 1);
    i = r > c ? r - 1 : H + c;
    j = r > c ? c : H + r;
  }
  static MAP_FI void init(Shared& S, int lane) {
    for (int i = lane; i < R * LD; i += WARP) S.T[i] = 0.0f;
    if (lane == 0) S.z[N - 1] = S.g[N - 1] = 0.0f;
  }
  static MAP_FI int pair(const Data& d, int e) { return reinterpret_cast<const int*>(d.aux + 8)[e]; }

  // ---- the table ----
  struct Node { int i; float a[4], b[4]; };   // value = a . (y0, s0, y1, s1); b: d / d log l
  static MAP_FI Node node(float lo, float ih, int nodes, float ll) {
    Node n;
    const float x = (ll - lo) * ih;
    int i = (int)floorf(x);
    i = i < 0 ? 0 : i > nodes - 2 ? nodes - 2 : i;
    float u = x - i;
    const float k = u >= 0.0f && u <= 1.0f ? ih : 0.0f;   // constant outside the table
    u = u < 0.0f ? 0.0f : u > 1.0f ? 1.0f : u;
    const float v = 1.0f - u;
    n.i = i;
    n.a[0] = v * v * (1.0f + 2.0f * u); n.a[1] = u * v * v; n.a[2] = u * u * (1.0f + 2.0f * v); n.a[3] = -u * u * v;
    n.b[0] = -6.0f * u * v * k; n.b[2] = -n.b[0]; n.b[1] = v * (v - 2.0f * u) * k; n.b[3] = u * (u - 2.0f * v) * k;
    return n;
  }
  struct Place { const float* t; Node n[LS]; };
  static MAP_FI Place place(const Data& d, const float* ll) {
    Place p;
    p.n[0] = node(d.aux[2], d.aux[3], C::NODES1, ll[0]);
    if (LS == 2) p.n[LS - 1] = node(d.aux[4], d.aux[5], C::NODES2, ll[LS - 1]);
    p.t = d.tab + THEAD + (size_t)(LS == 2 ? p.n[0].i * C::NODES2 + p.n[LS - 1].i : p.n[0].i) * NODE;
    return p;
  }
  struct Value { float x, d[LS]; };
  static MAP_FI float mix(const float* w, float a, float b, float c, float d) { return fmaf(w[0], a, fmaf(w[1], b, fmaf(w[2], c, w[3] * d))); }
  static MAP_FI Value value(const Place& p, int e) {   // e: number of the entry in units of NC floats
    Value v;
    if (LS == 1) {
      const float2 a = reinterpret_cast<const float2*>(p.t)[e], b = reinterpret_cast<const float2*>(p.t + NODE)[e];
      v.x = mix(p.n[0].a, a.x, a.y, b.x, b.y);
      v.d[0] = mix(p.n[0].b, a.x, a.y, b.x, b.y);
    } else {
      const float4 a = reinterpret_cast<const float4*>(p.t)[e], b = reinterpret_cast<const float4*>(p.t + NODE)[e];
      const float* u = p.t + (size_t)C::NODES2 * NODE;
      const float4 c = reinterpret_cast<const float4*>(u)[e], f = reinterpret_cast<const float4*>(u + NODE)[e];
      const Node& n = p.n[LS - 1];
      const float v0 = mix(n.a, a.x, a.z, b.x, b.z), s0 = mix(n.a, a.y, a.w, b.y, b.w), v1 = mix(n.a, c.x, c.z, f.x, f.z), s1 = mix(n.a, c.y, c.w, f.y, f.w);
      v.x = mix(p.n[0].a, v0, s0, v1, s1);
      v.d[0] = mix(p.n[0].b, v0, s0, v1, s1);
      v.d[LS - 1] = mix(p.n[0].a, mix(n.b, a.x, a.z, b.x, b.z), mix(n.b, a.y, a.w, b.y, b.w), mix(n.b, c.x, c.z, f.x, f.z), mix(n.b, c.y, c.w, f.y, f.w));
    }
    return v;
  }

  // ---- scales ----
  struct Scale { float dy, r2, dl; };
  static MAP_FI Scale scale(const float* map, float t, int h, float& y, float& lp, float& lj) {   // h = -1: sd
    Scale r;
    float d2, dp;
    scale_map(map, t, y, r.dy, d2);
    const float s = expf(y);
    lp += (h < 0 ? C::prior_sd(s, dp) : C::prior_ls(h, s, dp)) + y;
    lj += logf(r.dy);
    r.dl = fmaf(dp, s, 1.0f);
    r.r2 = d2 / r.dy;
    return r;
  }
  static MAP_FI Scale scales(const Data& d, const float* q, Shared& S, int lane, float& lp, float& lj) {
    Scale r = {0, 0, 0};
    MAP_UNROLL for (int h = 0; h <= LS; ++h) {
      if (lane == (P + 1 + h) % WARP) r = scale(d.aux + AUX_MAP + h * MAP_SEG * 4, q[P + 1 + h], h - 1, S.y[h], lp, lj);
    }
    return r;
  }
  struct Amplitude { float l, d[LS]; };   // log a and d log a / d log l
  static MAP_FI Amplitude amplitude(const Data& d, const float* y) {
    const float l1 = y[1], l2 = y[LS], q1 = expf(2.0f * l1) * d.aux[6], q2 = expf(2.0f * l2) * d.aux[7], q = q1 + q2;
    constexpr float NU2 = (float)C::NU2, X = 0.25f * (DIM + NU2);
    Amplitude a;
    a.l = y[0] + (float)C::LOG_C0 + 0.5f * (l1 + l2) - (C::NU2 ? X * logf(NU2 + q) : 0.25f * q);
    const float k = C::NU2 ? 2.0f * X / (NU2 + q) : 0.5f;
    a.d[0] = LS == 2 ? 0.5f - k * q1 : 1.0f - k * q;
    if (LS == 2) a.d[LS - 1] = 0.5f - k * q2;
    return a;
  }

  // ---- coordinates ----
  struct Coord { float c, z, dzs, hs, dz[LS], h[LS]; };   // hs, h: derivatives of log c
  static MAP_FI Coord coord(const Place& p, int e, float xi, float a) {
    Coord w;
    const Value r = value(p, NODE_X / NC + 2 * e), t = value(p, NODE_X / NC + 2 * e + 1);
    const float ar = a * r.x, A = ar * ar, c2 = __frcp_rn(1.0f + A), hh = A * c2, m = a * t.x * c2;
    w.c = sqrtf(c2);
    const float cx = w.c * xi;
    w.z = cx + m;
    w.hs = -hh;
    w.dzs = fmaf(m, 1.0f - 2.0f * hh, -(hh * cx));
    MAP_UNROLL for (int h = 0; h < LS; ++h) {
      w.h[h] = -(ar * a * r.d[h] * c2);
      w.dz[h] = fmaf(w.h[h], cx, fmaf(2.0f * w.h[h], m, a * t.d[h] * c2));
    }
    return w;
  }
  // T / a = L z for row i. All loops have a fixed length: the loads do not wait for each other.
  static MAP_FI float row(const float* L, const float* z, int i) {
    const float *p = L + i + 1, *q = L + (i < H ? 0 : (i - H) * (N + 1));
    float l[P], x[P], s = 0.0f;
    MAP_UNROLL for (int j = 0; j < P; ++j) { l[j] = j < H ? p[j <= i ? j * (N + 1) : 0] : q[j <= i ? j - H : 0]; x[j] = z[j]; }
    MAP_UNROLL for (int j = 0; j < P; ++j) s = fmaf(j <= i ? l[j] : 0.0f, x[j], s);
    return s;
  }
  static MAP_FI float column(const float* L, const float* g, int j) {   // (L' g)_j
    const int step = j < H ? 1 : N + 1;
    const float* p = L + (j < H ? j * (N + 1) + 1 : j - H - H * (N + 1));
    float l[P], x[P], s = 0.0f;
    MAP_UNROLL for (int i = 0; i < P; ++i) { l[i] = p[(i < j ? j : i) * step]; x[i] = g[i]; }
    MAP_UNROLL for (int i = 0; i < P; ++i) s = fmaf(i < j ? 0.0f : l[i], x[i], s);
    return s;
  }

  static MAP_FI float logp_grad(const Data& d, const float* q, float* g, Shared& S, int lane, float& ljac) {
    float lp = 0.0f, lj = 0.0f, loc = 0.0f;
    const Scale sc = scales(d, q, S, lane, lp, lj);
    __syncwarp();
    const Amplitude am = amplitude(d, S.y);
    const float a = expf(am.l);
    const Place pl = place(d, S.y + 1);
    float dl[KEEP ? KE : 1][LS];
    for (int k = 0; k < KE; ++k) {
      const int e = lane + WARP * k;
      if (e >= E) break;
      const Value v = value(pl, e);
      S.L[e] = v.x;
      if (KEEP) { MAP_UNROLL for (int h = 0; h < LS; ++h) dl[k][h] = v.d[h]; }
    }
    Coord w[KP];
    MAP_UNROLL for (int k = 0; k < KP; ++k) {
      const int e = lane + WARP * k;
      if (e >= P) break;
      w[k] = coord(pl, e, q[e], a);
      S.z[e] = w[k].z;
      loc = fmaf(-0.5f * w[k].z, w[k].z, loc);
      lj += logf(w[k].c);
    }
    __syncwarp();
    const float* c1 = d.aux + AUX_C1;
    float be = lane == P % WARP ? fmaf(d.aux[1], q[P], d.aux[0]) : 0.0f;
    MAP_UNROLL for (int k = 0; k < KP; ++k) {
      const int i = lane + WARP * k;
      if (i >= P) break;
      const float t = a * row(S.L, S.z, i);
      const int ij = pair(d, i);
      S.T[(ij >> 8) * LD + (ij & 255)] = t;
      be = fmaf(-c1[i], t, be);
    }
    be = warp_sum1(be);
    __syncwarp();
    float lk, ds, gb;
    lik_pass<HsgpModel::S, C::OBS>(d.F, d.n, lane, S.T, be, lk, ds, S.G);
    ds = warp_sum1(ds);
    __syncwarp();
    const float lpb = C::prior_b(0, be, gb);
    gb += ds;
    MAP_UNROLL for (int k = 0; k < KP; ++k) {
      const int i = lane + WARP * k;
      if (i >= P) break;
      const int ij = pair(d, i);
      S.g[i] = fmaf(-c1[i], gb, S.G[(ij >> 8) * LD + (ij & 255)]);
    }
    __syncwarp();
    float r[3 + LS];   // log density, log Jacobian, d / d log a, d / d log l at a fixed a
    MAP_UNROLL for (int m = 0; m < 3 + LS; ++m) r[m] = 0.0f;
    MAP_UNROLL for (int k = 0; k < (D + WARP - 1) / WARP; ++k) g[k] = 0.0f;
    for (int k = 0; k < KE; ++k) {
      const int e = lane + WARP * k;
      if (e >= E) break;
      int i, j;
      entry(e, i, j);
      const float zg = a * S.g[i] * S.z[j];
      if (KEEP) { MAP_UNROLL for (int h = 0; h < LS; ++h) r[3 + h] = fmaf(dl[k][h], zg, r[3 + h]); }
      else { const Value v = value(pl, e); MAP_UNROLL for (int h = 0; h < LS; ++h) r[3 + h] = fmaf(v.d[h], zg, r[3 + h]); }
    }
    MAP_UNROLL for (int k = 0; k < KP; ++k) {
      const int e = lane + WARP * k;
      if (e >= P) break;
      const float v = a * column(S.L, S.g, e), ze = v - w[k].z;
      g[k] = w[k].c * ze;
      r[2] += fmaf(v, w[k].z, fmaf(ze, w[k].dzs, w[k].hs));
      MAP_UNROLL for (int h = 0; h < LS; ++h) r[3 + h] += fmaf(ze, w[k].dz[h], w[k].h[h]);
    }
    r[0] = lk + loc + lp;
    r[1] = lj;
    warp_sum(r);
    ljac = r[1];
    if (lane == P % WARP) g[P / WARP] = gb * d.aux[1];
    MAP_UNROLL for (int h = 0; h <= LS; ++h) {
      if (lane != (P + 1 + h) % WARP) continue;
      const float x = h ? fmaf(am.d[h - 1 < 0 ? 0 : h - 1], r[2], r[2 + (h ? h : 1)]) : r[2];
      g[(P + 1 + h) / WARP] = fmaf(x + sc.dl, sc.dy, sc.r2);
    }
    return r[0] + r[1] + lpb;
  }

  // Natural parameters and the weights of the sines, w[0] = intercept. With G =
  // L^-1 (B1 x B2) S, whose rows are orthonormal, z = eps + G' (x - G eps) for prior
  // noise eps. The rows are nearly dependent, so L is computed again, in double.
  // For blocks of one warp: the work arrays exist once per block.
  MAP_HD static constexpr int tri(int a, int b) { return a >= b ? a * (a + 1) / 2 + b : b * (b + 1) / 2 + a; }
  static MAP_FI void output(const Data& d, const float* q, Shared& S, int lane, uint64_t seed, uint32_t it, float* o, float* w) {
    constexpr int RR = R * (R + 1) / 2, EE = P * (P + 1) / 2;
    __shared__ double A[EE], M[RR * KB], h[P], X[R * KB], B1[R * KB], B2[R * KB], Y[R * R];
    __shared__ float eps[KB * KB], s[KB * KB];
    float lp = 0.0f, lj = 0.0f;
    scales(d, q, S, lane, lp, lj);
    __syncwarp();
    const Amplitude am = amplitude(d, S.y);
    const float a = expf(am.l);
    const Place pl = place(d, S.y + 1);
    const float delta = d.tab[2 * KB];
    for (int e = lane; e < E; e += WARP) S.L[e] = value(pl, e).x;
    float rest = 0.0f;   // log density of the directions that are not sampled
    for (int e = lane; e < P; e += WARP) { S.z[e] = coord(pl, e, q[e], a).z; rest = fmaf(0.5f * S.z[e], S.z[e], rest); }
    for (int m = lane; m < R * KB; m += WARP) {
      const float4 x = reinterpret_cast<const float4*>(d.tab + TAB_B)[m / 2], y = reinterpret_cast<const float4*>(d.tab + TAB_B)[(R * KB + m) / 2];
      B1[m] = m & 1 ? (double)x.z + (double)x.w : (double)x.x + (double)x.y;
      B2[m] = (R * KB + m) & 1 ? (double)y.z + (double)y.w : (double)y.x + (double)y.y;
    }
    {
      const float l1 = expf(2.0f * S.y[1]), l2 = expf(2.0f * S.y[LS]), q0 = l1 * d.aux[6] + l2 * d.aux[7];
      for (int m = lane; m < KB * KB; m += WARP) {
        const float r = l1 * d.tab[m % KB] + l2 * d.tab[KB + m / KB];
        s[m] = C::NU2 ? expf(-0.25f * (DIM + C::NU2) * logf(((float)C::NU2 + r) / ((float)C::NU2 + q0))) : expf(0.25f * (q0 - r));
        eps[m] = gauss(seed, it, 0x40000000u + m);
      }
    }
    __syncwarp();
    float be = lane == P % WARP ? fmaf(d.aux[1], q[P], d.aux[0]) : 0.0f;
    for (int i = lane; i < P; i += WARP) be = fmaf(-d.aux[AUX_C1 + i], a * row(S.L, S.z, i), be);
    be = warp_sum1(be);
    // covariance of T / a, lower triangle in rows
    for (int m = lane; m < RR * KB; m += WARP) {
      const int l = m % KB;
      int y = m / KB, x = 0;
      while (y > x) y -= ++x;
      double v = 0.0;
      MAP_UNROLL for (int k = 0; k < KB; ++k) { const double t = s[l * KB + k]; v += B1[x * KB + k] * B1[y * KB + k] * (t * t); }
      M[m] = v;
    }
    __syncwarp();
    for (int e = lane; e < EE; e += WARP) {
      int j = e, i = 0;
      while (j > i) j -= ++i;
      const int u = pair(d, i), v = pair(d, j);
      const double *m = M + tri(u & 255, v & 255) * KB, *b1 = B2 + (u >> 8) * KB, *b2 = B2 + (v >> 8) * KB;
      double t = i == j ? (double)delta * delta : 0.0;
      MAP_UNROLL for (int l = 0; l < KB; ++l) t += m[l] * (b1[l] * b2[l]);
      A[e] = t;
    }
    __syncwarp();
    for (int j = 0; j < P; ++j) {   // Cholesky factor, column by column, with 1 / its diagonal
      const int first = j + ((lane - j) % WARP + WARP) % WARP;
      const double* aj = A + tri(j, 0);
      double t[(P + WARP - 1) / WARP];
      for (int i = first, n = 0; i < P; i += WARP, ++n) {
        const double* ai = A + tri(i, 0);
        double v = ai[j];
        int m = 0;
        for (; m + 4 <= j; m += 4) v -= (ai[m] * aj[m] + ai[m + 1] * aj[m + 1]) + (ai[m + 2] * aj[m + 2] + ai[m + 3] * aj[m + 3]);
        for (; m < j; ++m) v -= ai[m] * aj[m];
        t[n] = v;
      }
      if (lane == j % WARP) A[tri(j, j)] = 1.0 / sqrt(t[0]);
      __syncwarp();
      const double r = aj[j];
      for (int i = first, n = 0; i < P; i += WARP, ++n) if (i > j) A[tri(i, 0) + j] = t[n] * r;
      __syncwarp();
    }
    // h = x - L^-1 (B1 (s o eps) B2' + delta noise), then L'^-1 h
    for (int m = lane; m < R * KB; m += WARP) {
      const int r = m / KB, l = m % KB;
      double v = 0.0;
      MAP_UNROLL for (int k = 0; k < KB; ++k) v += B1[r * KB + k] * (double)(s[l * KB + k] * eps[l * KB + k]);
      X[m] = v;
    }
    __syncwarp();
    for (int e = lane; e < P; e += WARP) {
      const int u = pair(d, e);
      double v = delta * gauss(seed, it, 0x40000000u + KB * KB + e);
      MAP_UNROLL for (int l = 0; l < KB; ++l) v += X[(u & 255) * KB + l] * B2[(u >> 8) * KB + l];
      h[e] = v;
    }
    for (int m = lane; m < R * R; m += WARP) Y[m] = 0.0;
    __syncwarp();
    for (int j = 0; j < P; ++j) {
      if (lane == j % WARP) h[j] *= A[tri(j, j)];
      __syncwarp();
      const double x = h[j];
      for (int i = lane; i < P; i += WARP) if (i > j) h[i] -= A[tri(i, 0) + j] * x;
      __syncwarp();
    }
    for (int e = lane; e < P; e += WARP) h[e] = (double)S.z[e] - h[e];
    __syncwarp();
    for (int j = P - 1; j >= 0; --j) {
      if (lane == j % WARP) h[j] *= A[tri(j, j)];
      __syncwarp();
      const double x = h[j];
      for (int i = lane; i < j; i += WARP) h[i] -= A[tri(j, 0) + i] * x;
      __syncwarp();
    }
    for (int e = lane; e < P; e += WARP) { const int u = pair(d, e); Y[(u & 255) * R + (u >> 8)] = h[e]; }
    __syncwarp();
    for (int m = lane; m < R * KB; m += WARP) {
      const int r = m / KB, l = m % KB;
      double v = 0.0;
      MAP_UNROLL for (int j = 0; j < R; ++j) v += Y[r * R + j] * B2[j * KB + l];
      X[m] = v;
    }
    __syncwarp();
    if (lane == 0) {
      if (o) { o[C::OUT_B] = be; o[C::OUT_SD] = S.y[0]; for (int k = 0; k < LS; ++k) o[C::OUT_LS + k] = S.y[1 + k]; }
      if (w) w[0] = be;
    }
    for (int m = lane; m < KB * KB; m += WARP) {
      const int k = m % KB, l = m / KB;
      double v = 0.0;
      MAP_UNROLL for (int r = 0; r < R; ++r) v += B1[r * KB + k] * X[r * KB + l];
      const float z = (float)(eps[m] + (double)s[m] * v);
      if (o) o[C::OUT_Z + m] = z;
      rest = fmaf(-0.5f * z, z, rest);
      if (w) w[W_AT + l * LDW + k] = a * s[m] * z;
    }
    rest = warp_sum1(rest);
    if (o && lane == 0) o[NATURAL] = rest;
    __syncwarp();
  }
};

}  // namespace brmscuda_map
#endif
