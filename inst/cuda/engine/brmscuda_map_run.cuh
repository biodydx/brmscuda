// ==============================================================================
// brmscuda_map_run.cuh -- driver of the mapped engine, called from R with .Call()
//
// The generated file (R/mapped.R) defines `Config` and `Model` and includes this
// one last. A fit runs in this process: a thread pool prepares the datasets in
// order while one thread per GPU samples the datasets that are ready. The draws
// stay on the GPUs, in the coordinates of the sampler, until map_free(); natural
// parameters, weights and predictions are computed from them there.
// ==============================================================================
#ifndef BRMSCUDA_MAP_RUN_CUH_
#define BRMSCUDA_MAP_RUN_CUH_

#include "brmscuda_host.cuh"
#include "brmscuda_map_host.hpp"
#include "brmscuda_map_predict.cuh"

namespace brmscuda_map {
using namespace brmscuda_host;

// A numeric matrix with n rows: an R matrix, or a list with one vector per column.
struct Matrix {
  vector<const double*> col;
  Matrix() {}
  Matrix(SEXP x, int n) {
    const RApi& R = r_api();
    if (R.TYPEOF(x) == 19) {
      for (int j = 0; j < R.LENGTH(x); ++j) {
        SEXP c = R.VECTOR_ELT(x, j);
        if (R.TYPEOF(c) != 14 || R.LENGTH(c) != n) throw std::runtime_error("a column is not a double vector of the right length");
        col.push_back(R.REAL(c));
      }
    } else if (R.TYPEOF(x) == 14 && n > 0) {
      const double* d = R.REAL(x);
      for (int j = 0; j < R.LENGTH(x) / n; ++j) col.push_back(d + (size_t)j * n);
    }
  }
  void append(const Matrix& m) { col.insert(col.end(), m.col.begin(), m.col.end()); }
  int cols() const { return (int)col.size(); }
};

// ==== one dataset on the host ====================================================
using M = Model;
constexpr int ROW = M::S::ROW, PAD = WARP / M::S::J * Config::OBS;   // rows the likelihood pass takes at a time
static int padded(int n) { return (n + PAD - 1) / PAD * PAD; }

struct Dataset {   // inputs, pointers into R
  int n = 0;
  const double* y = nullptr;
  Matrix X;        // population-level columns, then the columns of the smooths (GP: sines of both covariates)
  const double* aux = nullptr;   // GP: squared frequencies of both covariates. t2(): A, then X = [u v], see factor_rows()
  uint64_t seed = 0;
};
struct Prepared { bool ok = false; double A[12]; };   // A: see factor_rows()

// Row n of the design: s u | s | v, with s = 2 y - 1.
static void write_row(float* f, double y, const double* u, const double* v) {
  using S = M::S;
  const double s = 2 * y - 1;
  for (int i = 0; i < S::K1; ++i) f[i] = (float)(s * u[i]);
  f[S::K1] = (float)s;
  if (v) for (int j = 0; j < Config::V_COLS; ++j) f[S::v_at(j)] = (float)v[j];
}

static void columns_as_rows(const Matrix& X, int first, int k, int n, vector<double>& out) {
  out.resize((size_t)n * k);
  for (int j = 0; j < k; ++j) for (int i = 0; i < n; ++i) out[(size_t)i * k + j] = X.col[first + j][i];
}

template <class C> struct Dense;     // the generated file includes the header of its own model only
template <class C> struct Tensor;
template <class L> struct LinearModel;
template <class C> struct GpModel;
template <class C> struct HsgpModel;
template <class T> struct Kind;      // how a model is prepared

template <class L> static double log_prior_scale(int k, double t) {
  double d;
  return L::C::prior_s(k, std::exp(t), d) + t;
}
// Constants of the linear models from their fit; `coef` gives the coefficient
// behind a position of T, or -1.
template <class Mod, class F> static void write_linear_aux(const LinearMap& m, F coef, float* aux) {
  using L = typename Mod::L;
  constexpr int P = Mod::P;
  for (int l = 0; l < P; ++l) aux[l] = (float)m.m0[l];
  int fixed = 0;
  for (int e = 0; e < Mod::E; ++e) {
    float* r = aux + L::HEAD + (size_t)e * Mod::REC;
    const int c = coef(e);
    if (c >= 0) {
      r[0] = (float)m.d[c];
      r[1] = (float)m.g[c];
      for (int l = 0; l < P; ++l) r[2 + l] = (float)m.C[(size_t)l * Mod::M + c];
    } else {
      for (int l = 0; l < P; ++l) r[2 + l] = -(float)m.A[l * P + fixed];
      ++fixed;
    }
  }
  float* s = aux + L::HEAD + (size_t)Mod::E * Mod::REC;
  for (size_t i = 0; i < m.seg.size(); ++i) s[i] = (float)m.seg[i];
  for (size_t i = 0; i < m.V.size(); ++i) aux[Mod::AUX_V + i] = (float)m.V[i];
}
template <class Mod> static LinearMap fit_design(const Dataset& d, const vector<double>& X, const vector<double>& Z, bool rotate) {
  using C = typename Mod::C;
  double pm[Mod::P], ps[Mod::P];
  int block[Mod::Q ? Mod::Q : 1];
  for (int i = 0; i < Mod::P; ++i) C::prior_scale(i, pm[i], ps[i]);
  for (int k = 0; k < Mod::Q; ++k) block[k] = C::block_size(k);
  LinearProblem p{d.n, Mod::P, Mod::M, Mod::Q, d.y, X.data(), Z.data(), block, pm, ps, log_prior_scale<typename Mod::L>, rotate};
  LinearMap m;
  fit_linear(p, m);
  return m;
}

template <class C> struct Kind<LinearModel<Dense<C>>> {
  using Mod = LinearModel<Dense<C>>;
  static constexpr int COLS = Mod::P - 1 + Mod::M;
  static void prepare(const Dataset& d, float* F, float* aux, float*, Prepared& out) {
    constexpr int P = Mod::P, Mm = Mod::M;
    vector<double> X((size_t)d.n * P), Z((size_t)d.n * Mm + 1);
    for (int n = 0; n < d.n; ++n) {
      X[(size_t)n * P] = 1;
      for (int j = 1; j < P; ++j) X[(size_t)n * P + j] = d.X.col[j - 1][n];
      for (int e = 0; e < Mm; ++e) Z[(size_t)n * Mm + e] = d.X.col[P - 1 + e][n];
    }
    const LinearMap m = fit_design<Mod>(d, X, Z, true);
    write_linear_aux<Mod>(m, [](int e) { return e < Mod::M ? e : -1; }, aux);
    double u[COLS + 1];
    for (int n = 0; n < d.n; ++n) {
      const double* z = &Z[(size_t)n * Mm];
      for (int k = 0, v0 = 0; k < Mod::Q; ++k) {
        const int a = C::block_at(k), b = C::block_size(k);
        for (int j = 0; j < b; ++j) { u[a + j] = 0; for (int i = 0; i < b; ++i) u[a + j] += z[a + i] * m.V[v0 + i * b + j]; }
        v0 += b * b;
      }
      for (int j = 1; j < P; ++j) u[Mm + j - 1] = X[(size_t)n * P + j];
      write_row(F + (size_t)n * ROW, d.y[n], u, nullptr);
    }
    out.ok = m.ok;
  }
};

template <class C> struct Kind<LinearModel<Tensor<C>>> {
  using Mod = LinearModel<Tensor<C>>;
  using L = Tensor<C>;
  static constexpr int COLS = 3 + Mod::M;
  static void prepare(const Dataset& d, float* F, float* aux, float*, Prepared& out) {
    constexpr int Mm = Mod::M;
    TensorRows r;
    if (d.aux) {
      columns_as_rows(d.X, 0, L::K1, d.n, r.u);
      columns_as_rows(d.X, L::K1, L::K2, d.n, r.v);
      std::copy(d.aux, d.aux + 12, r.A);
    } else if (!factor_rows(d.n, L::K1, L::K2, d.X.col.data(), r, nullptr)) {
      throw std::runtime_error("the columns of the t2() smooth are not products");
    }
    std::copy(r.A, r.A + 12, out.A);
    vector<double> X((size_t)d.n * 4), Z((size_t)d.n * Mm);
    tensor_columns(d.n, L::K1, L::K2, r, X.data(), Z.data());
    const LinearMap m = fit_design<Mod>(d, X, Z, false);
    write_linear_aux<Mod>(m, [](int e) { return L::block(e) >= 0 ? L::index(e) : -1; }, aux);
    for (int i = 0; i < 12; ++i) aux[4 + i] = (float)r.A[i];
    for (int n = 0; n < d.n; ++n) write_row(F + (size_t)n * ROW, d.y[n], &r.u[(size_t)n * L::K1], &r.v[(size_t)n * L::K2]);
    out.ok = m.ok;
  }
};

template <class C> struct Kind<GpModel<C>> {
  using Mod = GpModel<C>;
  static constexpr int COLS = 2 * Mod::KB;
  static void prepare(const Dataset& d, float* F, float* aux, float* tab, Prepared& out) {
    constexpr int K = Mod::KB, R = Mod::R, RR = R * R, Lp = Mod::L;
    vector<double> U((size_t)d.n * K), V((size_t)d.n * K);
    for (int n = 0; n < d.n; ++n) for (int k = 0; k < K; ++k) { U[(size_t)n * K + k] = d.X.col[k][n]; V[(size_t)n * K + k] = d.X.col[K + k][n]; }
    double pm, ps;
    C::prior_scale(0, pm, ps);
    int count[R];
    for (int j = 0; j < R; ++j) count[j] = Mod::count(j);
    GpProblem p{d.n, K, R, count, d.y, U.data(), V.data(), d.aux, d.aux + K, pm, ps,
                [](double t) { double g; return C::prior_sd(std::exp(t), g) + t; },
                [](double t) { double g; return C::prior_ls(std::exp(t), g) + t; }, C::LO, C::HI, Mod::NODES};
    GpMap m;
    fit_gp(p, m);
    if (!m.ok) throw std::runtime_error("the reduced GP basis could not be computed");
    aux[0] = (float)m.m0; aux[1] = (float)m.A; aux[2] = (float)C::LO; aux[3] = (float)((Mod::NODES - 1) / (C::HI - C::LO));
    int pi[Lp], pj[Lp], e = 0;
    for (int j = 0; j < R; ++j) for (int i = 0; i < Mod::count(j); ++i) { pi[e] = i; pj[e] = j; reinterpret_cast<int*>(aux + 4)[e++] = i | j << 8; }
    for (int b = 0; b < R; ++b) for (int a = 0; a < R; ++a) aux[Mod::AUX_C1 + b * Mod::LD + a] = (float)m.c1[a * R + b];
    for (size_t i = 0; i < m.seg.size(); ++i) aux[Mod::AUX_MAP + i] = (float)m.seg[i];
    for (int n = 0; n < d.n; ++n) write_row(F + (size_t)n * ROW, d.y[n], &m.Q1[(size_t)n * R], &m.Q2[(size_t)n * R]);
    for (int k = 0; k < 2 * K; ++k) tab[k] = (float)d.aux[k];
    const size_t ne = 4 * RR + 2 * R + 2 * R * K;
    for (int g = 0; g < Mod::NODES; ++g) {
      const float *v = &m.tab[g * ne * 2], *t = v + 4 * RR, *dd = v + 6 * RR, *d1 = v + 8 * RR, *d2 = d1 + 2 * R;
      float *to = tab + Mod::THEAD + (size_t)g * Mod::NODE, *p4 = to + 4 * RR, *p2 = p4 + 4 * Lp;
      memcpy(to, v, 4 * RR * sizeof(float));
      for (int e = 0; e < Lp; ++e) {
        const int i = pi[e], j = pj[e], ij = i * R + j;
        p4[4 * e] = t[2 * ij]; p4[4 * e + 1] = t[2 * ij + 1]; p4[4 * e + 2] = dd[2 * ij]; p4[4 * e + 3] = dd[2 * ij + 1];
        p2[2 * e] = d1[2 * i] + d2[2 * j]; p2[2 * e + 1] = d1[2 * i + 1] + d2[2 * j + 1];
      }
      memcpy(tab + Mod::TAB_O + (size_t)g * Mod::ONODE, d2 + 2 * R, Mod::ONODE * sizeof(float));
    }
    out.ok = true;
  }
};

template <class C> struct Kind<HsgpModel<C>> {
  using Mod = HsgpModel<C>;
  static constexpr int COLS = 2 * Mod::KB;
  static void prepare(const Dataset& d, float* F, float* aux, float* tab, Prepared& out) {
    constexpr int K = Mod::KB, R = Mod::R, P = Mod::P, LS = Mod::LS, NC = Mod::NC, PB = Mod::PB, EB = PB * (PB + 1) / 2, E = Mod::BL * EB;
    vector<double> U((size_t)d.n * K), V((size_t)d.n * K);
    for (int n = 0; n < d.n; ++n) for (int k = 0; k < K; ++k) { U[(size_t)n * K + k] = d.X.col[k][n]; V[(size_t)n * K + k] = d.X.col[K + k][n]; }
    vector<int> at(E + 2 * P), again;
    if (Mod::BL == 4) {   // both copies of L
      again.resize(E);
      for (int t = 0; t < Mod::PAIRS; ++t) for (int s = 0; s < Mod::SLOTS; ++s) for (int c = 0; c < 2; ++c) {
        const typename Mod::Pair o(t, c);
        const int own = s < o.n ? o.one : o.two, other = o.other(s, c), i = c ? other : own, j = c ? own : other;
        (c ? again : at)[o.first / PB * EB + i * (i + 1) / 2 + j] = NC * Mod::slot(t, s, c);
      }
    }
    for (int i = 0; i < P; ++i) {
      if (Mod::BL == 1) for (int j = 0; j <= i; ++j) at[i * (i + 1) / 2 + j] = NC * Mod::at(i, j);
      for (int m = 0; m < 2; ++m) at[E + 2 * i + m] = Mod::NODE_X + NC * (2 * i + m);
    }
    HsgpProblem p{d.n, K, R, P, Mod::BL, LS, d.y, U.data(), V.data(), d.aux, d.aux + K, 0, 0, C::NU2, C::LOG_C0,
                  [](double t) { double g; return C::prior_sd(std::exp(t), g) + t; },
                  [](int h, double t) { double g; return C::prior_ls(h, std::exp(t), g) + t; },
                  {C::LO1, C::LO2}, {C::HI1, C::HI2}, {C::NODES1, C::NODES2}, tab + Mod::THEAD, (size_t)Mod::NODE, at.data(), again.empty() ? nullptr : again.data()};
    C::prior_scale(0, p.pm, p.ps);
    std::fill(tab, tab + Mod::TAB, 0.0f);
    HsgpMap m;
    fit_hsgp(p, m);
    if (m.left > 0.01) throw std::runtime_error("the covariates are too skewed for the reduced GP basis");
    if (!m.ok) throw std::runtime_error("the reduced GP basis could not be computed");
    aux[0] = (float)m.m0; aux[1] = (float)m.A;
    for (int h = 0; h < LS; ++h) { aux[2 + 2 * h] = (float)p.lo[h]; aux[3 + 2 * h] = (float)((p.nodes[h] - 1) / (p.hi[h] - p.lo[h])); }
    aux[6] = (float)d.aux[0]; aux[7] = (float)d.aux[K];
    for (int e = 0; e < P; ++e) {
      reinterpret_cast<int*>(aux + 8)[e] = m.pi[e] | m.pj[e] << 8;
      aux[Mod::AUX_C1 + e] = (float)m.c1[e];
    }
    for (size_t i = 0; i < m.seg.size(); ++i) aux[Mod::AUX_MAP + i] = (float)m.seg[i];
    for (int n = 0; n < d.n; ++n) write_row(F + (size_t)n * ROW, d.y[n], &m.Q1[(size_t)n * R], &m.Q2[(size_t)n * R]);
    for (int k = 0; k < 2 * K; ++k) tab[k] = (float)d.aux[k];
    tab[2 * K] = (float)m.delta;
    for (int i = 0; i < 2 * R * K; ++i) {
      const double v = i < R * K ? m.B1[i] : m.B2[i - R * K];
      tab[Mod::TAB_B + 2 * i] = (float)v;
      tab[Mod::TAB_B + 2 * i + 1] = (float)(v - (float)v);
    }
    out.ok = true;
  }
};

// ==== sampling ===================================================================
constexpr int CH = Config::CHAINS;   // chains per block
template <class Mod>
__global__ void __launch_bounds__(WARP * CH, Config::MINB) MAP_REGS
sample_kernel(Settings c, int chains, int per, const int* N, const int* at, const float* F, const float* aux, const float* tab,
              const uint64_t* seeds, float* work, Output o) {
  extern __shared__ float4 sm4[];
  float* sm = reinterpret_cast<float*>(sm4);
  const int b = blockIdx.x / per, warp = threadIdx.x / WARP, chain = blockIdx.x % per * CH + warp, n = N[b], T = WARP * CH;
  const float *f = F + (size_t)at[b] * ROW, *a = aux + (size_t)b * Mod::AUX;
  for (int i = threadIdx.x; i < Mod::AUX; i += T) sm[i] = a[i];
  if (Config::SHARED_DESIGN) for (int i = threadIdx.x; i < n * ROW; i += T) sm[Mod::AUX + i] = f[i];
  __syncthreads();
  if (chain >= chains) return;
  const typename Mod::Data d{n, Config::SHARED_DESIGN ? sm + Mod::AUX : f, sm, tab + (size_t)b * Mod::TAB};
  run_chain<Mod, CH>(c, d, blockIdx.x * CH + warp, chain, seeds[b], work, o);
}

struct Part {   // the draws of datasets b0 .. b0 + n - 1 on one device
  int dev, b0, n;
  Buffer<float> q, aux, tab;
  Buffer<uint64_t> seed;
};
struct Fit {
  int B, chains, slots, warmup, draws, thin;
  vector<Part> parts;
  vector<double> lp_const;          // per dataset
  vector<Prepared> prep;
  vector<float> lp, eps, energy, accept;   // [B][chains][draws]
  vector<int> divergent, depth, leapfrogs, status;
  int S() const { return chains * draws; }
  Kept kept(const Part& p) const { return Kept{p.q.get(), p.aux.get(), p.tab.get(), p.seed.get(), slots, draws, warmup, thin}; }
  ~Fit() { for (Part& p : parts) { cudaSetDevice(p.dev); p.q = Buffer<float>(); p.aux = Buffer<float>(); p.tab = Buffer<float>(); p.seed = Buffer<uint64_t>(); } }
};
static std::mutex g_mutex;
static std::map<int, std::shared_ptr<Fit>>& g_fits = *new std::map<int, std::shared_ptr<Fit>>;
static int g_next = 1;
static std::shared_ptr<Fit> find_fit(int id) {
  std::lock_guard<std::mutex> l(g_mutex);
  auto it = g_fits.find(id);
  if (it == g_fits.end()) throw std::runtime_error("the draws of this fit are no longer on the GPU");
  return it->second;
}

// Runs f(thread) for the given devices at once and passes the first error on.
template <class F> static void on_devices(const vector<int>& devs, F f) {
  vector<std::thread> t;
  std::exception_ptr err;
  std::mutex m;
  auto work = [&](int i) {
    try { MAP_CK(cudaSetDevice(devs[i])); f(i); }
    catch (...) { std::lock_guard<std::mutex> l(m); if (!err) err = std::current_exception(); }
  };
  for (size_t i = 1; i < devs.size(); ++i) t.emplace_back(work, (int)i);
  work(0);
  for (auto& x : t) x.join();
  if (err) std::rethrow_exception(err);
}

constexpr int EXPAND_PER = 64;   // draws per block
// Largest split R-hat over the natural parameters of the datasets of a part.
static void part_rhat(const Fit& f, const Part& p, double* out) {
  constexpr int D = M::NATURAL;
  const size_t one = (size_t)f.S() * Strides<M>::O * sizeof(float);
  const int chunk = (int)std::max((size_t)1, ((size_t)256 << 20) / one);
  for (int b0 = 0; b0 < p.n; b0 += chunk) {
    const int n = std::min(chunk, p.n - b0), parts = (f.S() + EXPAND_PER - 1) / EXPAND_PER;
    vector<int> ds(n);
    for (int i = 0; i < n; ++i) ds[i] = b0 + i;
    Buffer<int> dds(p.dev, ds);
    Buffer<float> o(p.dev, (size_t)n * f.S() * Strides<M>::O), r(p.dev, (size_t)n * D);
    launch_expand<M>(n * parts, f.kept(p), dds.get(), nullptr, f.S(), EXPAND_PER, o.get(), nullptr);
    rhat_kernel<M><<<n * ((D + 127) / 128), 128>>>(o.get(), f.chains, f.draws, r.get());
    MAP_CK(cudaGetLastError());
    vector<float> h((size_t)n * D);
    r.read(h.data(), h.size());
    for (int i = 0; i < n; ++i) {
      double w = 1;
      bool ok = true;   // NaN: a draw is not finite
      for (int e = 0; e < D; ++e) { const double x = h[(size_t)i * D + e]; ok = ok && x == x; w = std::max(w, x); }
      out[p.b0 + b0 + i] = ok ? w : NAN;
    }
  }
}

struct Job {
  Settings set;
  int chains;
  vector<Dataset> data;
  vector<int> devs;
  vector<double> weight;   // relative speeds of the devices
  int threads;             // for the fits; 0 = automatic
  double launch_ms;        // aimed length of a launch: long ones freeze the display
};
// Kept between calls: the staging area, and what a launch costs on every device (ms
// per row and iteration of the datasets that run at the same time).
struct Staging { vector<float> F, aux, tab; };
static Staging g_staging;
static std::map<int, double> g_cost;

// Fits the datasets in order on the thread pool, while the devices sample those
// that are ready.
class Preparation {
  std::mutex m_;
  std::condition_variable cv_;
  vector<char> done_;
  std::string error_;
  std::thread runner_;
 public:
  double ms = 0;
  Preparation(const Job& job, const vector<int>& N, const vector<int>& at, Staging& st, Fit& f) : done_(job.data.size(), 0) {
    runner_ = std::thread([&, this] {
      const auto t0 = Clock::now();
      parallel((int)job.data.size(), job.threads, [&](int b) {
        std::string err;
        try {
          float *F = &st.F[(size_t)at[b] * ROW], *aux = &st.aux[(size_t)b * M::AUX];
          std::fill(F, F + (size_t)N[b] * ROW, 0.0f);
          std::fill(aux, aux + M::AUX, 0.0f);
          Kind<M>::prepare(job.data[b], F, aux, st.tab.data() + (size_t)b * M::TAB, f.prep[b]);
        } catch (const std::exception& e) { err = "dataset " + std::to_string(b + 1) + ": " + e.what(); }
        std::lock_guard<std::mutex> l(m_);
        done_[b] = 1;
        if (!err.empty() && error_.empty()) error_ = err;
        cv_.notify_all();
      });
      ms = ms_since(t0);
    });
  }
  void wait(int b0, int n) {
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { return !error_.empty() || std::all_of(done_.begin() + b0, done_.begin() + b0 + n, [](char c) { return c != 0; }); });
    if (!error_.empty()) throw std::runtime_error(error_);
  }
  void join() { if (runner_.joinable()) runner_.join(); }
  ~Preparation() { join(); }
};

static size_t shared_bytes(int rows) { return ((size_t)M::AUX + (Config::SHARED_DESIGN ? (size_t)rows * ROW : 0)) * sizeof(float); }
static Part sample_part(Fit& f, const Job& job, int dev, int b0, int n, const vector<int>& N, const vector<int>& at, const Staging& st) {
  Part p{dev, b0, n, {}, {}, {}, {}};
  const int per = f.slots / CH, C = n * f.slots;
  const size_t nd = (size_t)C * f.draws;
  vector<int> at0(n);
  vector<uint64_t> seed(n);
  int rows = 0;
  for (int i = 0; i < n; ++i) { at0[i] = at[b0 + i] - at[b0]; seed[i] = job.data[b0 + i].seed; rows = std::max(rows, N[b0 + i]); }
  Buffer<int> dN(dev, &N[b0], n), dAt(dev, at0);
  Buffer<float> dF(dev, &st.F[(size_t)at[b0] * ROW], (size_t)(at[b0 + n] - at[b0]) * ROW);
  p.aux = Buffer<float>(dev, &st.aux[(size_t)b0 * M::AUX], (size_t)n * M::AUX);
  p.tab = Buffer<float>(dev, st.tab.data() + (size_t)b0 * M::TAB, (size_t)n * M::TAB);
  p.seed = Buffer<uint64_t>(dev, seed);
  p.q = Buffer<float>(dev, nd * Strides<M>::Q);
  Buffer<float> work(dev, (size_t)C * WORK_SLOTS * Strides<M>::Q), fl(dev, nd * 4);
  Buffer<int> in(dev, nd * 3 + C);
  const Output o{p.q.get(), fl.get(), fl.get() + nd, fl.get() + 2 * nd, fl.get() + 3 * nd,
                 in.get(), in.get() + nd, in.get() + 2 * nd, in.get() + 3 * nd};
  const size_t shared = shared_bytes(rows);
  MAP_CK(cudaFuncSetAttribute(sample_kernel<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
  sample_kernel<M><<<n * per, WARP * CH, shared>>>(job.set, f.chains, per, dN.get(), dAt.get(), dF.get(), p.aux.get(), p.tab.get(),
                                                p.seed.get(), work.get(), o);
  MAP_CK(cudaGetLastError());
  MAP_CK(cudaDeviceSynchronize());
  vector<float> hf(nd * 4);
  vector<int> hi(nd * 3 + C);
  fl.read(hf.data(), hf.size());
  in.read(hi.data(), hi.size());
  for (int i = 0; i < n; ++i) for (int c = 0; c < f.chains; ++c) {
    const size_t from = (size_t)(i * f.slots + c) * f.draws, to = ((size_t)(b0 + i) * f.chains + c) * f.draws;
    float* const fd[] = {f.lp.data(), f.eps.data(), f.energy.data(), f.accept.data()};
    int* const id[] = {f.divergent.data(), f.depth.data(), f.leapfrogs.data()};
    for (int k = 0; k < 4; ++k) std::copy_n(&hf[k * nd + from], f.draws, fd[k] + to);
    for (int k = 0; k < 3; ++k) std::copy_n(&hi[k * nd + from], f.draws, id[k] + to);
    f.status[(size_t)(b0 + i) * f.chains + c] = hi[3 * nd + i * f.slots + c];
  }
  return p;
}

// rhat: largest split R-hat per dataset, or nullptr. busy: ms per device.
static std::shared_ptr<Fit> sample(const Job& job, double* rhat, double* busy, double& fit_ms) {
  const int B = (int)job.data.size();
  auto fit = std::make_shared<Fit>();
  Fit& f = *fit;
  f.B = B; f.chains = job.chains; f.slots = (job.chains + CH - 1) / CH * CH;
  f.warmup = job.set.warmup; f.draws = job.set.draws; f.thin = job.set.thin;
  const size_t nd = (size_t)B * f.S();
  for (auto* v : {&f.lp, &f.eps, &f.energy, &f.accept}) v->assign(nd, NAN);
  for (auto* v : {&f.divergent, &f.depth, &f.leapfrogs}) v->assign(nd, 0);
  f.status.assign((size_t)B * f.chains, 1);
  f.prep.resize(B);
  f.lp_const.resize(B);
  vector<int> N(B), at(B + 1, 0);
  for (int b = 0; b < B; ++b) {
    N[b] = padded(job.data[b].n);
    at[b + 1] = at[b] + N[b];
    f.lp_const[b] = Config::LP_CONST + (N[b] - job.data[b].n) * std::log(2.0);   // rows of zeros add log(1/2) each
  }
  Staging& st = g_staging;
  st.F.resize(std::max(st.F.size(), (size_t)at[B] * ROW));
  st.aux.resize(std::max(st.aux.size(), (size_t)B * M::AUX));
  st.tab.resize(std::max(st.tab.size(), (size_t)B * M::TAB));
  Preparation prep(job, N, at, st, f);

  const int nd_ = (int)job.devs.size();
  double total = 0;
  for (double w : job.weight) total += w;
  std::mutex m;
  int next = 0;
  on_devices(job.devs, [&](int i) {
    const int dev = job.devs[i];
    int sms = 1, blocks = 1;
    MAP_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    MAP_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, sample_kernel<M>, WARP * CH, shared_bytes(*std::max_element(N.begin(), N.end()))));
    const int round = std::max(1, sms * std::max(blocks, 1) / (f.slots / CH));   // datasets that run at the same time
    const double iters = job.set.warmup + (double)job.set.draws * job.set.thin, share = nd_ > 1 ? job.weight[i] / total : 1;
    for (bool first = true;; first = false) {
      int b0, n;
      {
        std::lock_guard<std::mutex> l(m);
        const int left = B - next;
        if (!left) break;
        const auto c = g_cost.find(dev);
        const int limit = c == g_cost.end() ? round : (int)std::min(1e6, std::max(1.0, std::floor(job.launch_ms / (c->second * N[next] * iters)))) * round;
        n = std::min({left, limit, std::max(1, (int)std::ceil((first ? B : left) * share))});
        b0 = next;
        next += n;
      }
      prep.wait(b0, n);
      const auto t0 = Clock::now();
      vector<Part> got;
      for (int a = 0, k = n; a < n;) {   // in smaller pieces if the memory is not enough
        k = std::min(k, n - a);
        try { got.push_back(sample_part(f, job, dev, b0 + a, k, N, at, st)); a += k; }
        catch (const OutOfMemory&) { pool(dev).trim(); if (k == 1) throw; k = (k + 1) / 2; }
      }
      const double ms = ms_since(t0);
      if (rhat) for (const Part& p : got) part_rhat(f, p, rhat);
      std::lock_guard<std::mutex> l(m);
      if (2 * n >= round) g_cost[dev] = ms / std::ceil((double)n / round) / ((double)(at[b0 + n] - at[b0]) / n * iters);
      busy[i] += ms_since(t0);
      for (Part& p : got) f.parts.push_back(std::move(p));
    }
  });
  prep.join();
  fit_ms = prep.ms;
  return fit;
}

// ==== natural draws ==============================================================
// Draws `use` (none: all) of the datasets `ds`, in columns: q[ds x use][NATURAL],
// and stats with lp__, step size, energy, acceptance, divergence, tree depth, steps.
static void natural_draws(const Fit& f, const vector<int>& ds, const vector<int>& use, int threads, double* q, double* stats) {
  constexpr int D = M::NATURAL, SO = Strides<M>::O;
  const int S = use.empty() ? f.S() : (int)use.size(), parts = (S + EXPAND_PER - 1) / EXPAND_PER;
  const size_t rows = ds.size() * (size_t)S;
  for (const Part& p : f.parts) {
    vector<int> in, at;   // datasets of this part, and their places in ds
    for (size_t i = 0; i < ds.size(); ++i) if (ds[i] >= p.b0 && ds[i] < p.b0 + p.n) { in.push_back(ds[i] - p.b0); at.push_back((int)i); }
    if (in.empty()) continue;
    MAP_CK(cudaSetDevice(p.dev));
    const size_t chunk = std::max((size_t)1, ((size_t)512 << 20) / ((size_t)S * SO * sizeof(float)));
    Buffer<int> duse(p.dev, use);
    for (size_t a = 0; a < in.size(); a += chunk) {
      const int n = (int)std::min(chunk, in.size() - a);
      Buffer<int> dds(p.dev, &in[a], n);
      Buffer<float> o(p.dev, (size_t)n * S * SO);
      launch_expand<M>(n * parts, f.kept(p), dds.get(), use.empty() ? nullptr : duse.get(), S, EXPAND_PER, o.get(), nullptr);
      MAP_CK(cudaGetLastError());
      vector<float> h((size_t)n * S * SO);
      o.read(h.data(), h.size());
      parallel(n, threads, [&](int i) {
        const int to = at[a + i], b = ds[to];
        for (int s = 0; s < S; ++s) {
          const float* x = &h[((size_t)i * S + s) * SO];
          const size_t r = (size_t)to * S + s, g = (size_t)b * f.S() + (use.empty() ? s : use[s]);
          for (int e = 0; e < D; ++e) q[(size_t)e * rows + r] = x[e];
          const double v[7] = {(double)f.lp[g] + x[D] + f.lp_const[b], f.eps[g], f.energy[g], f.accept[g],
                               (double)f.divergent[g], (double)f.depth[g], (double)f.leapfrogs[g]};
          for (int e = 0; e < 7; ++e) stats[(size_t)e * rows + r] = v[e];
        }
      });
    }
  }
}

// ==== predictions ================================================================
enum { ROWS = 0, THIN_PLATE = 1, GRID = 2 };
struct Request {               // new rows for one dataset
  int b = 0, n = 0;
  int g1 = 0, g2 = 0;          // GRID: values of u and of v. For a t2(), u belongs to the second covariate
  bool v_first = false;        // GRID: the results are wanted with v running fastest, not u
  Matrix Z, Z2;                // design or covariates; GRID: rows of u and of v
  const double* centre = nullptr;   // subtracted from the columns
  const double *knots = nullptr, *lin = nullptr;
  int nk = 0, checks = 0;
  const int* at = nullptr;     // GRID of a t2(): grid points of the check rows
  const int* group = nullptr;
  double *mean = nullptr, *exceed = nullptr;
};
static constexpr bool kTensor = std::is_same<typename std::conditional<M::W2 != 0, int, char>::type, int>::value && M::TAB == 0;

static size_t design_floats(const Request& r, int kind) {
  if (kind == THIN_PLATE) return up4(2 * r.n) + up4(2 * r.nk) + (size_t)(r.nk + 3) * up4(M::W1);
  if (kind == GRID) return (size_t)r.g1 * up4(M::W1) + (size_t)r.g2 * up4(M::W2);
  return up4(r.n * (M::W1 + M::W2));
}
// The design of a request in the layout of the kernels.
static void write_design(const Fit& f, const Request& r, int kind, float* z) {
  constexpr int W1 = M::W1, W2 = M::W2;
  auto value = [&](int j, int n) { return r.Z.col[j][n] - (r.centre ? r.centre[j] : 0.0); };
  auto product = [] { throw std::runtime_error("the new rows of the t2() smooth are not products"); };
  if (kind == THIN_PLATE) {
    for (int j = 0; j < 2; ++j) for (int n = 0; n < r.n; ++n) z[j * r.n + n] = (float)value(j, n);
    float *k = z + up4(2 * r.n), *l = k + up4(2 * r.nk);
    for (int n = 0; n < r.nk; ++n) { k[2 * n] = (float)r.knots[n]; k[2 * n + 1] = (float)r.knots[r.nk + n]; }
    for (int n = 0; n < r.nk + 3; ++n) for (int j = 0; j < up4(W1); ++j) l[n * up4(W1) + j] = j < W1 ? (float)r.lin[(size_t)j * (r.nk + 3) + n] : 0.0f;
    return;
  }
  TensorRows t;
  const bool factor = kTensor && r.Z.cols() == Kind<M>::COLS;   // rows of the t2() itself, not of its margins
  if (kind == GRID) {
    if (factor && !factor_grid(r.g1, r.g2, W1, W2, r.checks, r.at, r.Z.col.data(), f.prep[r.b].A, t)) product();
    float* v = z + (size_t)r.g1 * up4(W1);
    for (int n = 0; n < r.g1; ++n) for (int j = 0; j < up4(W1); ++j) z[n * up4(W1) + j] = j >= W1 ? 0.0f : (float)(factor ? t.u[(size_t)n * W1 + j] : r.Z.col[j][n]);
    for (int n = 0; n < r.g2; ++n) for (int j = 0; j < up4(W2); ++j) v[n * up4(W2) + j] = j >= W2 ? 0.0f : (float)(factor ? t.v[(size_t)n * W2 + j] : r.Z2.col[j][n]);
    return;
  }
  if (factor && !factor_rows(r.n, W1, W2, r.Z.col.data(), t, f.prep[r.b].A)) product();
  for (int j = 0; j < W1 + W2; ++j) for (int n = 0; n < r.n; ++n)
    z[(size_t)j * r.n + n] = (float)(!factor ? value(j, n) : j < W1 ? t.u[(size_t)n * W1 + j] : t.v[(size_t)n * W2 + j - W1]);
}

// Calls run(part, requests, S, weights, designs, offsets) for pieces of the
// requests whose weights fit into the memory, on the devices that have the draws.
template <class F>
static void for_weights(const Fit& f, const vector<Request>& req, int kind, const vector<int>& use, int threads, F run) {
  vector<int> devs;
  vector<vector<std::pair<const Part*, vector<const Request*>>>> work;
  for (const Part& p : f.parts) {
    vector<const Request*> mine;
    for (const Request& r : req) if (r.b >= p.b0 && r.b < p.b0 + p.n) mine.push_back(&r);
    if (mine.empty()) continue;
    size_t d = std::find(devs.begin(), devs.end(), p.dev) - devs.begin();
    if (d == devs.size()) { devs.push_back(p.dev); work.emplace_back(); }
    work[d].emplace_back(&p, mine);
  }
  if (devs.empty()) return;
  const int S = use.empty() ? f.S() : (int)use.size();
  on_devices(devs, [&](int d) {
    for (auto& w : work[d]) {
      const Part& p = *w.first;
      const size_t one = (size_t)S * Strides<M>::W * sizeof(float);
      const int chunk = (int)std::max((size_t)1, ((size_t)512 << 20) / one);
      for (size_t a = 0; a < w.second.size(); a += chunk) {
        const vector<const Request*> rs(w.second.begin() + a, w.second.begin() + std::min(w.second.size(), a + chunk));
        const int n = (int)rs.size(), parts = (S + EXPAND_PER - 1) / EXPAND_PER;
        vector<size_t> at(n + 1, 0);
        vector<int> ds(n);
        for (int i = 0; i < n; ++i) { at[i + 1] = at[i] + design_floats(*rs[i], kind); ds[i] = rs[i]->b - p.b0; }
        vector<float> Z(at[n]);
        std::mutex m;
        std::string err;
        parallel(n, threads, [&](int i) {
          try { write_design(f, *rs[i], kind, &Z[at[i]]); }
          catch (const std::exception& e) { std::lock_guard<std::mutex> l(m); err = e.what(); }
        });
        if (!err.empty()) throw std::runtime_error(err);
        Buffer<int> dds(p.dev, ds), duse(p.dev, use);
        Buffer<float> W(p.dev, (size_t)n * S * Strides<M>::W), dZ(p.dev, Z);
        launch_expand<M>(n * parts, f.kept(p), dds.get(), use.empty() ? nullptr : duse.get(), S, EXPAND_PER, nullptr, W.get());
        MAP_CK(cudaGetLastError());
        run(p.dev, rs, S, W.get(), dZ.get(), at);
      }
    }
  });
}

template <class Mod, bool PRODUCT> struct Grids {   // only product designs have a grid kernel
  static void run(int, const vector<const Request*>&, int, const float*, const float*, const vector<size_t>&, const vector<size_t>&, float, float*, float*) {
    throw std::runtime_error("this model has no product design");
  }
};
template <class Mod> struct Grids<Mod, true> {
  static void run(int dev, const vector<const Request*>& rs, int S, const float* W, const float* Z, const vector<size_t>& at,
                  const vector<size_t>& out, float cut, float* mean, float* n_above) {
    std::map<std::pair<int, int>, vector<int>> shapes;   // a launch has one block size
    for (size_t i = 0; i < rs.size(); ++i) shapes[{rs[i]->g1, rs[i]->g2}].push_back((int)i);
    for (auto& sh : shapes) {
      const int g1 = sh.first.first, g2 = sh.first.second;
      int parts = std::max(1, std::min((g2 + GRID_COLS - 1) / GRID_COLS, 512 / g1));
      while (parts > 1 && GridShape<Mod>::shared(g1, parts) > MAP_SHARED_MAX) --parts;
      const size_t shared = GridShape<Mod>::shared(g1, parts);
      vector<GridTask> tasks;
      for (int i : sh.second) for (int j = 0; j < g2; j += parts * GRID_COLS)
        tasks.push_back(GridTask{at[i], at[i] + (size_t)g1 * up4(Mod::W1), out[i], i, j, std::min(parts * GRID_COLS, g2 - j)});
      Buffer<GridTask> dt(dev, tasks);
      MAP_CK(cudaFuncSetAttribute(grid_kernel<Mod>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
      grid_kernel<Mod><<<(unsigned)tasks.size(), g1 * parts, shared>>>(dt.get(), g1, parts, Z, W, S, cut, mean, n_above);
      MAP_CK(cudaGetLastError());
      MAP_CK(cudaDeviceSynchronize());
    }
  }
};

static void predict(const Fit& f, const vector<Request>& req, int kind, const vector<int>& use, double theta, int threads) {
  const float cut = theta <= 0 ? -INFINITY : theta >= 1 ? INFINITY : (float)std::log(theta / (1 - theta));
  for_weights(f, req, kind, use, threads, [&](int dev, const vector<const Request*>& rs, int S, const float* W, const float* Z, const vector<size_t>& at) {
    vector<size_t> out(rs.size() + 1, 0);
    for (size_t i = 0; i < rs.size(); ++i) out[i + 1] = out[i] + rs[i]->n;
    const size_t n = out.back();
    Buffer<float> r(dev, 2 * n);
    if (kind == GRID) {
      Grids<M, M::W2 != 0>::run(dev, rs, S, W, Z, at, out, cut, r.get(), r.get() + n);
    } else {
      vector<RowTask> tasks;
      vector<RowBlock> blocks;
      for (size_t i = 0; i < rs.size(); ++i) {
        const Request& q = *rs[i];
        const size_t k = at[i] + up4(2 * q.n);
        tasks.push_back(RowTask{at[i], k, k + up4(2 * q.nk), out[i], (int)i, q.n, q.nk});
        for (int a = 0; a < q.n; a += ROWS_PER_BLOCK) blocks.push_back(RowBlock{(int)i, a});
      }
      Buffer<RowTask> dt(dev, tasks);
      Buffer<RowBlock> db(dev, blocks);
      rows_kernel<M><<<(unsigned)blocks.size(), ROWS_PER_BLOCK>>>(dt.get(), db.get(), Z, W, S, cut, r.get(), r.get() + n);
      MAP_CK(cudaGetLastError());
      MAP_CK(cudaDeviceSynchronize());
    }
    vector<float> h(2 * n);
    r.read(h.data(), 2 * n);
    for (size_t i = 0; i < rs.size(); ++i) for (int k = 0; k < rs[i]->n; ++k) {
      const int to = rs[i]->v_first ? k / rs[i]->g1 + k % rs[i]->g1 * rs[i]->g2 : k;
      rs[i]->mean[to] = h[out[i] + k];
      rs[i]->exceed[to] = (double)h[n + out[i] + k] / S;   // in double: 0.35 must not end up below 0.35
    }
  });
}

// Averages over the rows of every group, S x groups; NA for groups without rows.
static void group_means(const Fit& f, const vector<Request>& req, int groups, const vector<int>& use, int threads) {
  constexpr int PER = 16;
  for_weights(f, req, ROWS, use, threads, [&](int dev, const vector<const Request*>& rs, int S, const float* W, const float* Z, const vector<size_t>& at) {
    const int n = (int)rs.size();
    vector<GroupTask> tasks;
    vector<int> group;
    for (int i = 0; i < n; ++i) {
      tasks.push_back(GroupTask{at[i], group.size(), i, rs[i]->n});
      group.insert(group.end(), rs[i]->group, rs[i]->group + rs[i]->n);
    }
    Buffer<GroupTask> dt(dev, tasks);
    Buffer<int> dg(dev, group);
    Buffer<float> out(dev, (size_t)n * S * 4);
    vector<float> h((size_t)n * S * 4);
    for (int g0 = 0; g0 < groups; g0 += 4) {
      group_kernel<M><<<n * ((S + PER - 1) / PER), WARP>>>(dt.get(), Z, dg.get(), W, S, PER, g0, out.get());
      MAP_CK(cudaGetLastError());
      out.read(h.data(), h.size());
      for (int i = 0; i < n; ++i) for (int g = g0; g < std::min(groups, g0 + 4); ++g) {
        const int rows = (int)std::count(rs[i]->group, rs[i]->group + rs[i]->n, g);
        if (!rows) continue;   // stays NA
        for (int s = 0; s < S; ++s) rs[i]->mean[(size_t)g * S + s] = (double)h[((size_t)i * S + s) * 4 + g - g0] / rows;
      }
    }
  });
}

// ==== interface ==================================================================
static vector<Dataset> datasets(SEXP y, SEXP X1, SEXP X2, SEXP aux, SEXP seeds) {
  const RApi& R = r_api();
  vector<Dataset> d(R.LENGTH(y));
  for (size_t b = 0; b < d.size(); ++b) {
    d[b].n = R.LENGTH(item(y, (int)b));
    d[b].y = R.REAL(item(y, (int)b));
    if (R.LENGTH(X1)) d[b].X = Matrix(item(X1, (int)b), d[b].n);
    if (R.LENGTH(X2)) d[b].X.append(Matrix(item(X2, (int)b), d[b].n));
    d[b].aux = reals(aux, (int)b);
    if (d[b].X.cols() != (kTensor && d[b].aux ? M::W1 + M::W2 : Kind<M>::COLS)) throw std::runtime_error("a dataset has a wrong number of columns: " + std::to_string(d[b].X.cols()));
    d[b].seed = (uint32_t)R.INTEGER(seeds)[b];
  }
  return d;
}
}  // namespace brmscuda_map

using namespace brmscuda_map;

// opt: chains, warmup, draws, thin, max_depth, threads, R-hat?; num: delta, launch_ms.
// Results: id of the fit; diag[B][4] = max R-hat, divergent draws, mean leapfrog
// steps, chains without a starting point; info = ms of the fits, number of
// datasets without one, then the busy ms of every device.
BRMSCUDA_EXPORT SEXP brmscuda_map_fit(SEXP opt, SEXP num, SEXP y, SEXP X1, SEXP X2, SEXP aux, SEXP seeds, SEXP devs, SEXP weight,
                                 SEXP id, SEXP diag, SEXP info, SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    const int* o = R.INTEGER(opt);
    Job job;
    job.chains = o[0];
    job.set = Settings{o[1], o[2], o[3], std::min(o[4], DEPTH_MAX), (float)R.REAL(num)[0]};
    job.threads = o[5];
    job.launch_ms = R.REAL(num)[1];
    job.data = datasets(y, X1, X2, aux, seeds);
    job.devs = ints(devs);
    job.weight.assign(R.REAL(weight), R.REAL(weight) + R.LENGTH(weight));
    const int B = (int)job.data.size();
    vector<double> rhat(B, NAN), busy(job.devs.size(), 0.0);
    double fit_ms = 0;
    auto fit = sample(job, o[6] ? rhat.data() : nullptr, busy.data(), fit_ms);
    double* d = R.REAL(diag);
    int bad = 0;
    for (int b = 0; b < B; ++b) {
      const size_t a = (size_t)b * fit->S();
      double div = 0, lf = 0;
      int fail = 0;
      for (int s = 0; s < fit->S(); ++s) { div += fit->divergent[a + s]; lf += fit->leapfrogs[a + s]; }
      for (int c = 0; c < fit->chains; ++c) fail += fit->status[(size_t)b * fit->chains + c] != 0;
      d[b] = fail ? NAN : rhat[b]; d[B + b] = div; d[2 * B + b] = lf / fit->S(); d[3 * B + b] = fail;
      bad += !fit->prep[b].ok;
    }
    R.REAL(info)[0] = fit_ms;
    R.REAL(info)[1] = bad;
    std::copy(busy.begin(), busy.end(), R.REAL(info) + 2);
    std::lock_guard<std::mutex> l(g_mutex);
    R.INTEGER(id)[0] = g_next;
    g_fits[g_next++] = fit;
  });
  return status;
}

// Natural draws and statistics of the datasets ds (from 0) and the draws `use` (from
// 0; none = all): matrices with a row per draw, see natural_draws().
BRMSCUDA_EXPORT SEXP brmscuda_map_draws(SEXP id, SEXP ds, SEXP use, SEXP threads, SEXP q, SEXP stats, SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    natural_draws(*find_fit(R.INTEGER(id)[0]), ints(ds), ints(use), R.INTEGER(threads)[0], R.REAL(q), R.REAL(stats));
  });
  return status;
}

// Columns that a design of n rows must have. That of a t2() may be given as u and v.
static int design_columns(SEXP Z, int n) {
  const int k = M::W1 + M::W2;
  return kTensor && r_api().LENGTH(Z) != n * k ? Kind<M>::COLS : k;
}

// kind: ROWS, THIN_PLATE or GRID. ds: datasets (from 0), use: draws (from 0; none = all).
// Lists with one element per dataset in ds: Z = design (ROWS), covariates
// (THIN_PLATE), axis rows (GRID); a1 = centre of the columns, or rows of the second
// axis (GRID; for a t2() both in one, if there are check rows); a2 = knots, or grid points of the check rows; a3 = coefficients
// of the thin-plate basis. dims[3][.] = rows (and 0, 0), or g1, g2 and v_first.
BRMSCUDA_EXPORT SEXP brmscuda_map_predict(SEXP id, SEXP kind_, SEXP ds, SEXP use, SEXP theta, SEXP threads, SEXP Z, SEXP a1, SEXP a2, SEXP a3,
                                     SEXP dims, SEXP mean, SEXP exceed, SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    auto f = find_fit(R.INTEGER(id)[0]);
    const int kind = R.INTEGER(kind_)[0], n = R.LENGTH(ds);
    vector<Request> req(n);
    for (int i = 0; i < n; ++i) {
      Request& r = req[i];
      const int d1 = R.INTEGER(dims)[3 * i], d2 = R.INTEGER(dims)[3 * i + 1];
      r.b = R.INTEGER(ds)[i];
      r.mean = R.REAL(item(mean, i));
      r.exceed = R.REAL(item(exceed, i));
      int cols = design_columns(item(Z, i), d1);
      if (kind == GRID) {
        r.g1 = d1; r.g2 = d2; r.n = d1 * d2;
        r.v_first = R.INTEGER(dims)[3 * i + 2] != 0;
        if (kTensor && R.LENGTH(item(a2, i))) {
          cols = Kind<M>::COLS;
          r.checks = R.LENGTH(item(a2, i)) / 2;
          r.at = R.INTEGER(item(a2, i));
          r.Z = Matrix(item(Z, i), d1 + d2 + r.checks);
        } else {
          r.Z = Matrix(item(Z, i), d1);
          r.Z2 = Matrix(item(a1, i), d2);
          cols = M::W1;
          if (r.Z2.cols() != M::W2) throw std::runtime_error("wrong number of columns in a design");
        }
      } else {
        r.n = d1;
        r.Z = Matrix(item(Z, i), d1);
        r.centre = reals(a1, i);
        if (kind == THIN_PLATE) {
          if (M::W2) throw std::runtime_error("this model has no thin-plate design");
          cols = 2;
          r.nk = R.LENGTH(item(a2, i)) / 2;
          r.knots = R.REAL(item(a2, i));
          r.lin = R.REAL(item(a3, i));
          if (R.LENGTH(item(a3, i)) != (r.nk + 3) * M::W1) throw std::runtime_error("wrong size of a thin-plate basis");
        }
      }
      if (r.Z.cols() != cols) throw std::runtime_error("wrong number of columns in a design");
    }
    predict(*f, req, kind, ints(use), R.REAL(theta)[0], R.INTEGER(threads)[0]);
  });
  return status;
}

// Average expected value by group (codes from 0, -1 = none) for every draw in
// `use`; out[[i]]: draws x groups, filled with NA before the call.
BRMSCUDA_EXPORT SEXP brmscuda_map_groups(SEXP id, SEXP ds, SEXP use, SEXP threads, SEXP Z, SEXP centre, SEXP group, SEXP n_groups, SEXP out,
                                    SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    auto f = find_fit(R.INTEGER(id)[0]);
    vector<Request> req(R.LENGTH(ds));
    for (size_t i = 0; i < req.size(); ++i) {
      Request& r = req[i];
      r.b = R.INTEGER(ds)[i];
      r.n = R.LENGTH(item(group, (int)i));
      r.group = R.INTEGER(item(group, (int)i));
      r.Z = Matrix(item(Z, (int)i), r.n);
      r.centre = reals(centre, (int)i);
      r.mean = R.REAL(item(out, (int)i));
      if (r.Z.cols() != design_columns(item(Z, (int)i), r.n)) throw std::runtime_error("wrong number of columns in a design");
    }
    group_means(*f, req, R.INTEGER(n_groups)[0], ints(use), R.INTEGER(threads)[0]);
  });
  return status;
}

// Releases the draws of a fit; id 0: the memory that is kept for later calls.
BRMSCUDA_EXPORT SEXP brmscuda_map_free(SEXP id) {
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

#ifdef BRMSCUDA_MAP_TEST
// Log density, log Jacobian and gradient at given mapped coordinates, and the
// natural parameters there. For the tests.
template <class Mod>
__global__ void __launch_bounds__(WARP) density_kernel(int n, const float* F, const float* aux, const float* tab, const float* q, uint64_t seed,
                                                     float* lp, float* lj, float* g, float* o, float* w) {
  __shared__ float hq[Strides<Mod>::Q];
  __shared__ typename Mod::Shared sh;
  extern __shared__ double work[];
  constexpr int K = (Mod::D + WARP - 1) / WARP;
  const int lane = threadIdx.x, i = blockIdx.x;
  float hg[K], l2 = 0.0f;
  const typename Mod::Data d{n, F, aux, tab};
  Mod::init(sh, lane);
  for (int e = lane; e < Strides<Mod>::Q; e += WARP) hq[e] = e < Mod::D ? q[(size_t)i * Mod::D + e] : 0.0f;
  __syncwarp();
  const float l = Mod::logp_grad(d, hq, hg, sh, lane, l2);
  __syncwarp();
  for (int e = lane; e < Mod::D; e += WARP) g[(size_t)i * Mod::D + e] = hg[e / WARP];
  if (lane == 0) { lp[i] = l; lj[i] = l2; }
  Mod::output(d, hq, sh, lane, seed, 1, o + (size_t)i * Strides<Mod>::O, w + (size_t)i * Strides<Mod>::W, work);
}
// identity: 1 = without the fit. q: D x points.
BRMSCUDA_EXPORT SEXP brmscuda_map_density(SEXP dev, SEXP identity, SEXP y, SEXP X1, SEXP X2, SEXP aux, SEXP q, SEXP lp, SEXP lj, SEXP grad,
                                     SEXP natural, SEXP rest, SEXP status, SEXP msg) {
  const RApi& R = r_api();
  R.INTEGER(status)[0] = guarded(msg, [&] {
    MAP_CK(cudaSetDevice(R.INTEGER(dev)[0]));
    const int dv = R.INTEGER(dev)[0], n = R.LENGTH(q) / M::D, D = M::NATURAL;
    vector<Dataset> data(1);
    data[0].n = R.LENGTH(item(y, 0));
    data[0].y = R.REAL(item(y, 0));
    if (R.LENGTH(X1)) data[0].X = Matrix(item(X1, 0), data[0].n);
    if (R.LENGTH(X2)) data[0].X.append(Matrix(item(X2, 0), data[0].n));
    data[0].aux = reals(aux, 0);
    const int N = padded(data[0].n);
    vector<float> F((size_t)N * ROW, 0.0f), a(M::AUX, 0.0f), t(M::TAB + 1, 0.0f), qf(R.REAL(q), R.REAL(q) + (size_t)n * M::D);
    Prepared pr;
    Kind<M>::prepare(data[0], F.data(), a.data(), t.data(), pr);
    if (!pr.ok && !R.INTEGER(identity)[0]) throw std::runtime_error("no fit");
    Buffer<float> dF(dv, F), dA(dv, a), dT(dv, t), dq(dv, qf), r(dv, (size_t)n * (2 + M::D)), o(dv, (size_t)n * Strides<M>::O), w(dv, (size_t)n * Strides<M>::W);
    if (M::WORK) MAP_CK(cudaFuncSetAttribute(density_kernel<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, M::WORK));
    density_kernel<M><<<n, WARP, M::WORK>>>(N, dF.get(), dA.get(), dT.get(), dq.get(), 1, r.get(), r.get() + n, r.get() + 2 * n, o.get(), w.get());
    MAP_CK(cudaGetLastError());
    vector<float> h((size_t)n * (2 + M::D)), ho((size_t)n * Strides<M>::O);
    r.read(h.data(), h.size());
    o.read(ho.data(), ho.size());
    for (int i = 0; i < n; ++i) {
      R.REAL(lp)[i] = (double)h[i] + Config::LP_CONST + (N - data[0].n) * std::log(2.0);
      R.REAL(lj)[i] = h[n + i];
      for (int e = 0; e < M::D; ++e) R.REAL(grad)[(size_t)i * M::D + e] = h[2 * n + (size_t)i * M::D + e];
      for (int e = 0; e < D; ++e) R.REAL(natural)[(size_t)i * D + e] = ho[(size_t)i * Strides<M>::O + e];
      R.REAL(rest)[i] = ho[(size_t)i * Strides<M>::O + D];
    }
  });
  return status;
}
#endif

#endif
