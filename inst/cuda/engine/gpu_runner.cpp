// ============================================================================
// gpu_runner.cpp — generic GPU runner for the brmscuda general backend
// (Phase 2: G2 logp/grad parity + full NUTS sampling). Compiled ONCE per
// toolchain with nvcc (host code only); the model-specific engine DLL is
// loaded at RUNTIME via LoadLibrary/GetProcAddress, so one runner serves
// every model structure.
//
// Usage:
//   gpu_runner.exe <engine.dll> <datafile> <qfile> <outfile> [device]
//       — one-shot logp/grad evaluation (see formats below)
//   gpu_runner.exe sample <engine.dll> <configfile> <outfile> [device]
//       — full NUTS sampling via C_engine_run (one block per chain)
//   gpu_runner.exe batch|batch_summary <engine.dll> <configfile> <outfile>
//                  [dev0,dev1,...] [weight0,weight1,...]
//       — B datasets x n_chains, scheduled dynamically over the given devices
//   gpu_runner.exe devices
//       — list CUDA devices (runtime API order)
//
// File formats (native little-endian, written/read by R via writeBin/readBin):
//   datafile: int32 N | int32 KC | int32 n_q | int32 has_trials |
//             float64 Xc_row[N*KC] (row-major) | float64 Y[N] |
//             int32 trials[N]  (only when has_trials == 1) |
//             int32 has_re | int32 T | per-term blocks
//               (only when has_re == 1; optional RE block, P3.7 + item 4.
//               Each term block is int32 N_t | int32 M_t | int32 J_t[N] |
//               float64 Z_t[M_t * N] — flat, the M_t design columns
//               concatenated column-major; term-2 block only when T == 2))
//   qfile:    float64 q[n_q * D]   (D queried from the DLL)
//   outfile:  float64 lp[n_q] | float64 grad[n_q * D]
//
//   sample configfile:
//             int32 n_chains | int32 N | int32 KC | int32 n_warmup |
//             int32 n_post | int32 thin | int32 has_trials |
//             int32 max_treedepth | float64 adapt_delta |
//             int32 seeds[n_chains] |
//             float64 Xc_row[N*KC] | float64 Y[N] |
//             int32 trials[N]  (only when has_trials == 1) |
//             int32 has_re | int32 T | per-term blocks
//               (only when has_re == 1; optional RE block, P3.7 + item 4.
//               Each term block is int32 N_t | int32 M_t | int32 J_t[N] |
//               float64 Z_t[M_t * N] — flat, the M_t design columns
//               concatenated column-major; term-2 block only when T == 2))
//   sample outfile:
//             float64 draws[n_chains * n_post * D] (chain-major:
//                     idx = chain * n_post + draw) |
//             float64 lp[] | float64 stepsize__[] | float64 energy__[] |
//             float64 accept_stat__[] | int32 divergent__[] |
//             int32 treedepth__[] | int32 n_leapfrog__[] |
//             int32 init_fail[n_chains]
//             (all per-draw arrays sized n_chains * n_post, chain-major)
//
// The DLL must export (see generated run_<hash>.cu). Per-term J_t/Z_t are
// nullptr and N_t/M_t are 0 for every term beyond T (T = 0 when the model
// has no RE terms at all). Z_t is flat: the M_t per-observation design
// columns (each of length N, mirroring Stan's vector[N] Z_t_m data)
// concatenated column-major — column m at offset m * N, length M_t * N:
//   int  C_engine_dims()
//   void C_engine_logp_grad(int device, const double* Xc_row, const double* Y,
//                           const int* trials, const int* J_1,
//                           const double* Z_1, int N_1, int M_1,
//                           const int* J_2, const double* Z_2, int N_2,
//                           int M_2,
//                           int N, int KC, const double* q,
//                           double* lp_out, double* grad_out)
//   int  C_engine_run(int device, int n_chains, int N, int KC,
//                     const double* Xc_row, const double* Y, const int* trials,
//                     const int* J_1, const double* Z_1, int N_1, int M_1,
//                     const int* J_2, const double* Z_2, int N_2, int M_2,
//                     int n_warmup, int n_post, int thin, double adapt_delta,
//                     int max_treedepth, const int* seeds,
//                     double* draws_out, double* lp_out, int* div_out,
//                     double* eps_out, int* td_out, int* nlf_out,
//                     double* energy_out, double* acc_out, int* init_fail_out)
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cstdint>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef int (*fn_dims_t)();
typedef void (*fn_logp_grad_t)(int, const double*, const double*, const int*,
                               const int*, const double*, int, int,
                               const int*,
                               const int*, const double*, int, int,
                               const int*,
                               const double*, const double*,
                               const double*, int, const int*, int,
                               const double*, int, const int*, int,
                               int, int, const double*, double*, double*);
typedef int (*fn_engine_run_t)(int, int, int, int, const double*, const double*,
                               const int*, const int*, const double*, int, int,
                               const int*,
                               const int*, const double*, int, int,
                               const int*,
                               const double*, const double*,
                               const double*, int, const int*, int,
                               const double*, int, const int*, int,
                               int, int, int, double, int,
                               const int*, double*, double*, int*, double*,
                               int*, int*, double*, double*, int*);
typedef int (*fn_engine_run_batch_t)(
    int, int, int, const int*, const int*, int, int,
    const double*, const double*, const int*,
    const int*, const double*, int, int, const int*,
    const int*, const double*, int, int, const int*,
    const double*, const double*,
    const double*, int, const int*, int,
    const double*, int, const int*, int,
    int, int, int, double, int,
    const int*, double*, double*, int*, double*,
    int*, int*, double*, double*, int*);

static bool read_file(const char* path, std::vector<uint8_t>& buf) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "gpu_runner: cannot open %s\n", path);
    return false;
  }
#ifdef _WIN32
  _fseeki64(f, 0, SEEK_END);
  long long n = _ftelli64(f);
  _fseeki64(f, 0, SEEK_SET);
#else
  fseeko(f, 0, SEEK_END);
  long long n = (long long)ftello(f);
  fseeko(f, 0, SEEK_SET);
#endif
  if (n < 0) { fclose(f); return false; }
  buf.resize((size_t)n);
  size_t rd = (n > 0) ? fread(buf.data(), 1, (size_t)n, f) : 0;
  fclose(f);
  return rd == (size_t)n;
}

static bool write_file(const char* path, const void* data, size_t bytes) {
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "gpu_runner: cannot open %s for writing\n", path);
    return false;
  }
  size_t wr = fwrite(data, 1, bytes, f);
  fclose(f);
  return wr == bytes;
}

// ---- CUDA driver queries (no CUDA link dependency; same device order as the
// runtime API used by the engine libraries, unlike nvidia-smi) ---------------
struct DeviceInfo {
  int id; std::string name; double vram_mb; int cc_major, cc_minor, sm_count;
};

static std::vector<DeviceInfo> query_devices() {
  std::vector<DeviceInfo> out;
#ifdef _WIN32
  HMODULE drv = LoadLibraryA("nvcuda.dll");
  if (!drv) return out;
#define BRMSCUDA_DRV_SYM(name) (void*)GetProcAddress(drv, name)
#else
  void* drv = dlopen("libcuda.so.1", RTLD_NOW);
  if (!drv) drv = dlopen("libcuda.so", RTLD_NOW);
  if (!drv) return out;
#define BRMSCUDA_DRV_SYM(name) dlsym(drv, name)
#endif
  typedef int (*f_init)(unsigned int);
  typedef int (*f_count)(int*);
  typedef int (*f_get)(int*, int);
  typedef int (*f_name)(char*, int, int);
  typedef int (*f_mem)(size_t*, int);
  typedef int (*f_attr)(int*, int, int);
  f_init init = (f_init)BRMSCUDA_DRV_SYM("cuInit");
  f_count count = (f_count)BRMSCUDA_DRV_SYM("cuDeviceGetCount");
  f_get get = (f_get)BRMSCUDA_DRV_SYM("cuDeviceGet");
  f_name name = (f_name)BRMSCUDA_DRV_SYM("cuDeviceGetName");
  f_mem mem = (f_mem)BRMSCUDA_DRV_SYM("cuDeviceTotalMem_v2");
  f_attr attr = (f_attr)BRMSCUDA_DRV_SYM("cuDeviceGetAttribute");
  if (!init || !count || !get || !name || !mem || !attr) return out;
  int n = 0;
  if (init(0) != 0 || count(&n) != 0) return out;
  for (int i = 0; i < n; ++i) {
    int dev = 0;
    if (get(&dev, i) != 0) continue;
    char nm[256] = {0};
    size_t bytes = 0;
    DeviceInfo di;
    di.id = i; di.cc_major = di.cc_minor = di.sm_count = 0;
    name(nm, 255, dev);
    mem(&bytes, dev);
    attr(&di.sm_count, 16, dev);   // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    attr(&di.cc_major, 75, dev);   // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
    attr(&di.cc_minor, 76, dev);   // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
    di.name = nm;
    di.vram_mb = (double)bytes / (1024.0 * 1024.0);
    out.push_back(di);
  }
  return out;
}

// Max split R-hat over all D coordinates of one dataset (NaN when any draw is
// non-finite, so failed datasets can never look converged).
static double max_split_rhat(const double* draws, int D, int n_chains, int n_post) {
  const int half = n_post / 2;
  const int m = 2 * n_chains;
  if (half < 2) return std::nan("");
  std::vector<double> mean((size_t)m), var((size_t)m);
  double mr = 1.0;
  for (int d = 0; d < D; ++d) {
    for (int c = 0; c < n_chains; ++c) {
      for (int h = 0; h < 2; ++h) {
        const size_t row0 = (size_t)c * (size_t)n_post
                          + (size_t)(h == 0 ? 0 : n_post - half);
        double mu = 0.0, ss = 0.0;
        for (int i = 0; i < half; ++i) mu += draws[(row0 + (size_t)i) * (size_t)D + (size_t)d];
        if (!std::isfinite(mu)) return std::nan("");
        mu /= (double)half;
        for (int i = 0; i < half; ++i) {
          const double e = draws[(row0 + (size_t)i) * (size_t)D + (size_t)d] - mu;
          ss += e * e;
        }
        mean[(size_t)(2 * c + h)] = mu;
        var[(size_t)(2 * c + h)] = ss / (double)(half - 1);
      }
    }
    double W = 0.0, gm = 0.0, Bv = 0.0;
    for (int k = 0; k < m; ++k) { W += var[(size_t)k]; gm += mean[(size_t)k]; }
    W /= (double)m; gm /= (double)m;
    for (int k = 0; k < m; ++k) Bv += (mean[(size_t)k] - gm) * (mean[(size_t)k] - gm);
    Bv /= (double)(m - 1);
    double rh;
    if (W > 0.0) rh = std::sqrt((((double)(half - 1) / (double)half) * W + Bv) / W);
    else rh = (Bv > 0.0) ? INFINITY : 1.0;  // all chains stuck at different points
    if (rh > mr) mr = rh;
  }
  return mr;
}

static std::vector<double> parse_list(const char* s) {
  std::vector<double> v;
  while (*s) {
    char* e = nullptr;
    double x = strtod(s, &e);
    if (e == s) break;
    v.push_back(x);
    s = (*e == ',') ? e + 1 : e;
  }
  return v;
}

int main(int argc, char** argv) {
  // ---- "devices": one tab-separated line per CUDA device --------------------
  if (argc == 2 && strcmp(argv[1], "devices") == 0) {
    for (const DeviceInfo& d : query_devices())
      printf("%d\t%s\t%.0f\t%d.%d\t%d\n", d.id, d.name.c_str(), d.vram_mb,
             d.cc_major, d.cc_minor, d.sm_count);
    return 0;
  }
  // ---- dispatch: "batch" subcommand (Item 16: B datasets x n_chains) -------
  if (argc >= 5 && (strcmp(argv[1], "batch") == 0 || strcmp(argv[1], "batch_summary") == 0)) {
    const bool summary_only = (strcmp(argv[1], "batch_summary") == 0);
    const char* dll_path = argv[2];
    const char* cfg_path = argv[3];
    const char* out_path = argv[4];
    std::vector<double> dev_list = parse_list((argc >= 6) ? argv[5] : "0");
    std::vector<double> dev_wt = parse_list((argc >= 7) ? argv[6] : "");
    if (dev_list.empty()) dev_list.push_back(0.0);
    if (dev_wt.size() != dev_list.size()) dev_wt.assign(dev_list.size(), 1.0);

#ifdef _WIN32
    HMODULE lib = LoadLibraryA(dll_path);
    if (!lib) {
      fprintf(stderr, "gpu_runner: LoadLibrary failed (%lu)\n", GetLastError());
      return 3;
    }
    fn_dims_t fn_dims = (fn_dims_t)GetProcAddress(lib, "C_engine_dims");
    fn_engine_run_batch_t fn_batch =
        (fn_engine_run_batch_t)GetProcAddress(lib, "C_engine_run_batch");
#else
    void* lib = dlopen(dll_path, RTLD_NOW);
    if (!lib) {
      fprintf(stderr, "gpu_runner: dlopen failed: %s\n", dlerror());
      return 3;
    }
    fn_dims_t fn_dims = (fn_dims_t)dlsym(lib, "C_engine_dims");
    fn_engine_run_batch_t fn_batch =
        (fn_engine_run_batch_t)dlsym(lib, "C_engine_run_batch");
#endif
    if (!fn_dims || !fn_batch) {
      fprintf(stderr, "gpu_runner: DLL missing C_engine_dims/C_engine_run_batch\n");
      return 4;
    }
    const int D = fn_dims();
    if (D <= 0) {
      fprintf(stderr, "gpu_runner: bad D=%d from engine\n", D);
      return 5;
    }

    std::vector<uint8_t> buf;
    if (!read_file(cfg_path, buf)) return 6;
    // Fixed header: 8 x int32 + 1 x float64 = 40 bytes:
    //   B | n_chains | KC | n_warmup | n_post | thin | has_trials | max_td | adapt_delta
    if (buf.size() < 40) {
      fprintf(stderr, "gpu_runner: batch config header too small\n");
      return 7;
    }
    auto i32_at = [&](size_t o) -> int32_t {
      int32_t v; memcpy(&v, buf.data() + o, 4); return v;
    };
    const int32_t B = i32_at(0);
    const int32_t n_chains = i32_at(4);
    const int32_t KC = i32_at(8);
    const int32_t n_warmup = i32_at(12);
    const int32_t n_post = i32_at(16);
    const int32_t thin = i32_at(20);
    const int32_t has_trials = i32_at(24);
    const int32_t max_td = i32_at(28);
    double adapt_delta = 0.0;
    memcpy(&adapt_delta, buf.data() + 32, 8);
    if (B <= 0 || n_chains <= 0 || KC < 0 || n_post <= 0 || thin <= 0) {
      fprintf(stderr, "gpu_runner: bad batch dims (B=%d chains=%d KC=%d post=%d thin=%d)\n",
              (int)B, (int)n_chains, (int)KC, (int)n_post, (int)thin);
      return 7;
    }
    size_t off = 40;
    if (buf.size() < off + (size_t)B * 4 + (size_t)B * n_chains * 4) {
      fprintf(stderr, "gpu_runner: batch config truncated (N_vec/seeds)\n");
      return 7;
    }
    const int* N_vec = reinterpret_cast<const int*>(buf.data() + off);
    off += (size_t)B * 4;
    std::vector<int> obs_offsets((size_t)B);
    int64_t N_tot64 = 0;
    for (int b = 0; b < B; ++b) {
      if (N_vec[b] <= 0) {
        fprintf(stderr, "gpu_runner: bad N_vec[%d]=%d\n", b, N_vec[b]);
        return 7;
      }
      obs_offsets[(size_t)b] = (int)N_tot64;
      N_tot64 += N_vec[b];
    }
    const int N_tot = (int)N_tot64;
    const int* seeds = reinterpret_cast<const int*>(buf.data() + off);
    off += (size_t)B * n_chains * 4;

    const size_t data_need = (size_t)N_tot * KC * 8 + (size_t)N_tot * 8
                           + (has_trials ? (size_t)N_tot * 4 : 0) + 4;
    if (buf.size() < off + data_need) {
      fprintf(stderr, "gpu_runner: batch config truncated (data)\n");
      return 7;
    }
    const double* Xc_row = (KC > 0) ? reinterpret_cast<const double*>(buf.data() + off) : nullptr;
    off += (size_t)N_tot * KC * 8;
    const double* Y = reinterpret_cast<const double*>(buf.data() + off);
    off += (size_t)N_tot * 8;
    const int* trials = nullptr;
    if (has_trials) {
      trials = reinterpret_cast<const int*>(buf.data() + off);
      off += (size_t)N_tot * 4;
    }

    const int32_t has_re = i32_at(off); off += 4;
    int32_t T_re = 0;
    int32_t Nt[3] = {0, 0, 0}, Mt[3] = {0, 0, 0};
    const int* Jt[3] = {nullptr, nullptr, nullptr};
    const double* Zt[3] = {nullptr, nullptr, nullptr};
    const int* Jbyt[3] = {nullptr, nullptr, nullptr};
    if (has_re) {
      if (buf.size() < off + 4) return 7;
      T_re = i32_at(off); off += 4;
      if (T_re < 1 || T_re > 2) return 7;
      for (int t = 0; t < T_re; ++t) {
        if (buf.size() < off + 8) return 7;
        Nt[t] = i32_at(off); off += 4;
        Mt[t] = i32_at(off); off += 4;
        if (buf.size() < off + (size_t)N_tot * 4 + (size_t)Mt[t] * N_tot * 8 + 4) return 7;
        Jt[t] = reinterpret_cast<const int*>(buf.data() + off);
        off += (size_t)N_tot * 4;
        Zt[t] = reinterpret_cast<const double*>(buf.data() + off);
        off += (size_t)Mt[t] * N_tot * 8;
        int32_t Nby_t = i32_at(off); off += 4;
        if (Nby_t >= 1) {
          if (buf.size() < off + (size_t)B * Nt[t] * 4) return 7;
          Jbyt[t] = reinterpret_cast<const int*>(buf.data() + off);
          off += (size_t)B * Nt[t] * 4;
        }
      }
    }
    const double* offsets = nullptr;
    const double* weights = nullptr;
    if (off + 4 <= buf.size()) {
      int32_t has_offsets = i32_at(off); off += 4;
      if (has_offsets) {
        if (buf.size() < off + (size_t)N_tot * 8) return 7;
        offsets = reinterpret_cast<const double*>(buf.data() + off);
        off += (size_t)N_tot * 8;
      }
    }
    if (off + 4 <= buf.size()) {
      int32_t has_weights = i32_at(off); off += 4;
      if (has_weights) {
        if (buf.size() < off + (size_t)N_tot * 8) return 7;
        weights = reinterpret_cast<const double*>(buf.data() + off);
        off += (size_t)N_tot * 8;
      }
    }
    const double* obs_d = nullptr; int32_t n_obs_d_cols = 0;
    const int* obs_i = nullptr;    int32_t n_obs_i_cols = 0;
    const double* aux_d = nullptr; int32_t n_aux_d = 0;
    const int* aux_i = nullptr;    int32_t n_aux_i = 0;
    if (off + 16 <= buf.size()) {
      n_obs_d_cols = i32_at(off); off += 4;
      n_obs_i_cols = i32_at(off); off += 4;
      n_aux_d = i32_at(off); off += 4;
      n_aux_i = i32_at(off); off += 4;
      if (n_obs_d_cols > 0) {
        size_t nb = (size_t)N_tot * (size_t)n_obs_d_cols * 8;
        if (buf.size() < off + nb) return 7;
        obs_d = reinterpret_cast<const double*>(buf.data() + off);
        off += nb;
      }
      if (n_obs_i_cols > 0) {
        size_t nb = (size_t)N_tot * (size_t)n_obs_i_cols * 4;
        if (buf.size() < off + nb) return 7;
        obs_i = reinterpret_cast<const int*>(buf.data() + off);
        off += nb;
      }
      if (n_aux_d > 0) {
        size_t nb = (size_t)B * (size_t)n_aux_d * 8;
        if (buf.size() < off + nb) return 7;
        aux_d = reinterpret_cast<const double*>(buf.data() + off);
        off += nb;
      }
      if (n_aux_i > 0) {
        size_t nb = (size_t)B * (size_t)n_aux_i * 4;
        if (buf.size() < off + nb) return 7;
        aux_i = reinterpret_cast<const int*>(buf.data() + off);
        off += nb;
      }
    }

    // ---- dynamic scheduling: one thread per device pulls contiguous dataset
    // ranges. Draws depend only on (dataset seed, chain index), never on the
    // range or device a dataset lands on.
    const size_t S_tot = (size_t)n_chains * (size_t)n_post;
    const size_t total_chains = (size_t)B * (size_t)n_chains;
    const size_t n_out = summary_only ? 0 : total_chains * (size_t)n_post;
    std::vector<double> draws(n_out * (size_t)D);
    std::vector<double> lp(n_out), eps(n_out), energy(n_out), acc(n_out);
    std::vector<int> div(n_out), td(n_out), nlf(n_out);
    std::vector<int> init_fail(summary_only ? 0 : total_chains);
    std::vector<double> max_rhat((size_t)B, 1.0), mean_lf((size_t)B, 0.0);
    std::vector<int32_t> n_div_b((size_t)B, 0), init_fail_b((size_t)B, 0);

    // Device-memory estimate per dataset (workspace + draws; data is smaller).
    const bool dense = ((max_td >> 8) & 1) != 0;
    const double ws_dbl = 50.0 * D + (dense ? 3.0 * D * D : 0.0);
    const double data_dbl = ((double)N_tot / B) * (KC + 4.0 + n_obs_d_cols
                                                   + 0.5 * n_obs_i_cols + Mt[0] + Mt[1]);
    const double bytes_ds = (double)n_chains * (ws_dbl + (double)n_post * (D + 7.0)) * 8.0
                          + data_dbl * 8.0;
    const std::vector<DeviceInfo> dinfo = query_devices();
    double wt_sum = 0.0;
    for (double w : dev_wt) wt_sum += w;

    std::mutex mtx;
    int next_b = 0;
    int first_rc = 0;
    const size_t n_dev = dev_list.size();
    std::vector<double> dev_ms(n_dev, 0.0);
    std::vector<int32_t> dev_count(n_dev, 0);

    auto worker = [&](size_t k) {
      const int device = (int)dev_list[k];
      double vram = 4e9;
      for (const DeviceInfo& di : dinfo)
        if (di.id == device && di.vram_mb > 0) vram = di.vram_mb * 1048576.0;
      int mem_chunk = (int)std::max(1.0, std::min(1e6, 0.5 * vram / std::max(bytes_ds, 1.0)));
      const int min_chunk = std::max(1, (256 + n_chains - 1) / n_chains);
      std::vector<double> c_draws, c_lp, c_eps, c_energy, c_acc;
      std::vector<int> c_div, c_td, c_nlf, c_init, c_off;
      auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        int b0, nb;
        {
          std::lock_guard<std::mutex> g(mtx);
          const int left = B - next_b;
          if (left <= 0 || first_rc != 0) break;
          nb = left;
          if (n_dev > 1)  // guided self-scheduling: big chunks first, small last
            nb = std::max(min_chunk, (int)(0.6 * left * dev_wt[k] / wt_sum));
          nb = std::min(std::min(nb, mem_chunk), left);
          b0 = next_b;
          next_b += nb;
        }
        int done = 0;
        while (done < nb) {
          const int s0 = b0 + done;
          const int sb = std::min(mem_chunk, nb - done);
          const size_t o0 = (size_t)obs_offsets[(size_t)s0];
          c_off.assign((size_t)sb, 0);
          int c_N = 0;
          for (int b = 0; b < sb; ++b) { c_off[(size_t)b] = c_N; c_N += N_vec[s0 + b]; }
          const size_t c_out = (size_t)sb * S_tot;
          c_draws.resize(c_out * (size_t)D);
          c_lp.resize(c_out); c_eps.resize(c_out); c_energy.resize(c_out); c_acc.resize(c_out);
          c_div.resize(c_out); c_td.resize(c_out); c_nlf.resize(c_out);
          c_init.resize((size_t)sb * n_chains);
#define BRMSCUDA_AT(ptr, o) ((ptr) != nullptr ? (ptr) + (o) : nullptr)
          int rc = fn_batch(device, sb, (int)n_chains, N_vec + s0, c_off.data(),
                            c_N, (int)KC, BRMSCUDA_AT(Xc_row, o0 * KC), Y + o0,
                            BRMSCUDA_AT(trials, o0),
                            BRMSCUDA_AT(Jt[0], o0), BRMSCUDA_AT(Zt[0], o0 * Mt[0]),
                            (int)Nt[0], (int)Mt[0], BRMSCUDA_AT(Jbyt[0], (size_t)s0 * Nt[0]),
                            BRMSCUDA_AT(Jt[1], o0), BRMSCUDA_AT(Zt[1], o0 * Mt[1]),
                            (int)Nt[1], (int)Mt[1], BRMSCUDA_AT(Jbyt[1], (size_t)s0 * Nt[1]),
                            BRMSCUDA_AT(offsets, o0), BRMSCUDA_AT(weights, o0),
                            BRMSCUDA_AT(obs_d, o0 * n_obs_d_cols), (int)n_obs_d_cols,
                            BRMSCUDA_AT(obs_i, o0 * n_obs_i_cols), (int)n_obs_i_cols,
                            BRMSCUDA_AT(aux_d, (size_t)s0 * n_aux_d), (int)n_aux_d,
                            BRMSCUDA_AT(aux_i, (size_t)s0 * n_aux_i), (int)n_aux_i,
                            (int)n_warmup, (int)n_post, (int)thin, adapt_delta,
                            (int)max_td, seeds + (size_t)s0 * n_chains,
                            c_draws.data(), c_lp.data(), c_div.data(), c_eps.data(),
                            c_td.data(), c_nlf.data(), c_energy.data(), c_acc.data(),
                            c_init.data());
#undef BRMSCUDA_AT
          if (rc != 0) {
            if (sb > 1) {  // most likely out of device memory: halve and retry
              mem_chunk = std::max(1, sb / 2);
              fprintf(stderr, "gpu_runner: device %d: retrying with %d datasets per launch\n",
                      device, mem_chunk);
              continue;
            }
            std::lock_guard<std::mutex> g(mtx);
            if (first_rc == 0) first_rc = rc;
            fprintf(stderr, "gpu_runner: C_engine_run_batch returned %d on device %d "
                            "(dataset %d)\n", rc, device, s0 + 1);
            return;
          }
          if (summary_only) {
            for (int b = 0; b < sb; ++b) {
              const size_t r0 = (size_t)b * S_tot;
              int32_t nd = 0, nf = 0; double sl = 0.0;
              for (size_t s = 0; s < S_tot; ++s) { nd += c_div[r0 + s]; sl += c_nlf[r0 + s]; }
              bool coarse = false;  // a chain asked for double precision: reported as -1
              for (int c = 0; c < n_chains; ++c) {
                nf += c_init[(size_t)b * n_chains + c] != 0;
                coarse |= c_init[(size_t)b * n_chains + c] == 2;
              }
              if (coarse) nf = -1;
              n_div_b[(size_t)(s0 + b)] = nd;
              mean_lf[(size_t)(s0 + b)] = sl / (double)S_tot;
              init_fail_b[(size_t)(s0 + b)] = nf;
              max_rhat[(size_t)(s0 + b)] =
                  max_split_rhat(c_draws.data() + r0 * (size_t)D, D, n_chains, n_post);
            }
          } else {
            const size_t r0 = (size_t)s0 * S_tot;
            std::copy(c_draws.begin(), c_draws.end(), draws.begin() + r0 * (size_t)D);
            std::copy(c_lp.begin(), c_lp.end(), lp.begin() + r0);
            std::copy(c_eps.begin(), c_eps.end(), eps.begin() + r0);
            std::copy(c_energy.begin(), c_energy.end(), energy.begin() + r0);
            std::copy(c_acc.begin(), c_acc.end(), acc.begin() + r0);
            std::copy(c_div.begin(), c_div.end(), div.begin() + r0);
            std::copy(c_td.begin(), c_td.end(), td.begin() + r0);
            std::copy(c_nlf.begin(), c_nlf.end(), nlf.begin() + r0);
            std::copy(c_init.begin(), c_init.end(), init_fail.begin() + (size_t)s0 * n_chains);
          }
          done += sb;
        }
        dev_count[k] += nb;
        dev_ms[k] = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
      }
    };
    if (n_dev == 1) {
      worker(0);
    } else {
      std::vector<std::thread> th;
      for (size_t k = 0; k < n_dev; ++k) th.emplace_back(worker, k);
      for (std::thread& t : th) t.join();
    }
    if (first_rc != 0) return 8;

    FILE* f = fopen(out_path, "wb");
    if (!f) return 9;
    bool ok = true;
    // header: per-device wall ms and dataset counts
    ok &= fwrite(dev_ms.data(), sizeof(double), n_dev, f) == n_dev;
    ok &= fwrite(dev_count.data(), sizeof(int32_t), n_dev, f) == n_dev;
    if (summary_only) {
      ok &= fwrite(max_rhat.data(), sizeof(double), max_rhat.size(), f) == max_rhat.size();
      ok &= fwrite(mean_lf.data(), sizeof(double), mean_lf.size(), f) == mean_lf.size();
      ok &= fwrite(n_div_b.data(), sizeof(int32_t), n_div_b.size(), f) == n_div_b.size();
      ok &= fwrite(init_fail_b.data(), sizeof(int32_t), init_fail_b.size(), f) == init_fail_b.size();
    } else {
      ok &= fwrite(draws.data(), sizeof(double), draws.size(), f) == draws.size();
      ok &= fwrite(lp.data(), sizeof(double), lp.size(), f) == lp.size();
      ok &= fwrite(eps.data(), sizeof(double), eps.size(), f) == eps.size();
      ok &= fwrite(energy.data(), sizeof(double), energy.size(), f) == energy.size();
      ok &= fwrite(acc.data(), sizeof(double), acc.size(), f) == acc.size();
      ok &= fwrite(div.data(), sizeof(int), div.size(), f) == div.size();
      ok &= fwrite(td.data(), sizeof(int), td.size(), f) == td.size();
      ok &= fwrite(nlf.data(), sizeof(int), nlf.size(), f) == nlf.size();
      ok &= fwrite(init_fail.data(), sizeof(int), init_fail.size(), f) == init_fail.size();
    }
    fclose(f);
    if (!ok) return 10;

    fprintf(stderr, "gpu_runner: batch OK (B=%d, D=%d, chains=%d, warmup=%d, post=%d, "
            "N_tot=%d, KC=%d)\n",
            (int)B, D, (int)n_chains, (int)n_warmup, (int)n_post, N_tot, (int)KC);
    return 0;
  }

  // ---- dispatch: "sample" subcommand ---------------------------------------
  // (argc >= 5 guaranteed by the dispatch condition: argv[1..4] present)
  if (argc >= 5 && strcmp(argv[1], "sample") == 0) {
    const char* dll_path = argv[2];
    const char* cfg_path = argv[3];
    const char* out_path = argv[4];
    int device = (argc >= 6) ? atoi(argv[5]) : 0;

#ifdef _WIN32
    HMODULE lib = LoadLibraryA(dll_path);
    if (!lib) {
      fprintf(stderr, "gpu_runner: LoadLibrary failed (%lu)\n", GetLastError());
      return 3;
    }
    fn_dims_t fn_dims = (fn_dims_t)GetProcAddress(lib, "C_engine_dims");
    fn_engine_run_t fn_run = (fn_engine_run_t)GetProcAddress(lib, "C_engine_run");
#else
    void* lib = dlopen(dll_path, RTLD_NOW);
    if (!lib) {
      fprintf(stderr, "gpu_runner: dlopen failed: %s\n", dlerror());
      return 3;
    }
    fn_dims_t fn_dims = (fn_dims_t)dlsym(lib, "C_engine_dims");
    fn_engine_run_t fn_run = (fn_engine_run_t)dlsym(lib, "C_engine_run");
#endif
    if (!fn_dims || !fn_run) {
      fprintf(stderr, "gpu_runner: DLL missing C_engine_dims/C_engine_run\n");
      return 4;
    }
    const int D = fn_dims();
    if (D <= 0) {
      fprintf(stderr, "gpu_runner: bad D=%d from engine\n", D);
      return 5;
    }

    std::vector<uint8_t> buf;
    if (!read_file(cfg_path, buf)) return 6;
    // Fixed header: 8 x int32 + 1 x float64 = 40 bytes, then seeds, Xc, Y,
    // (trials). Bounds-check before every read (a truncated file must not
    // cause out-of-bounds memcpy).
    if (buf.size() < 40) {
      fprintf(stderr, "gpu_runner: config header too small\n");
      return 7;
    }
    auto i32_at = [&](size_t o) -> int32_t {
      int32_t v; memcpy(&v, buf.data() + o, 4); return v;
    };
    const size_t hdr_end = 40;
    const int32_t n_chains = i32_at(0);
    const int32_t N = i32_at(4);
    const int32_t KC = i32_at(8);
    const int32_t n_warmup = i32_at(12);
    const int32_t n_post = i32_at(16);
    const int32_t thin = i32_at(20);
    const int32_t has_trials = i32_at(24);
    const int32_t max_td = i32_at(28);
    double adapt_delta = 0.0;
    memcpy(&adapt_delta, buf.data() + 32, 8);
    if (n_chains <= 0 || N <= 0 || KC < 0 || n_post <= 0 || thin <= 0) {
      fprintf(stderr, "gpu_runner: bad config dims (chains=%d N=%d KC=%d "
                      "post=%d thin=%d)\n", (int)n_chains, (int)N, (int)KC,
              (int)n_post, (int)thin);
      return 7;
    }
    // +4 bytes for the trailing has_re flag (RE block sized below if set).
    const size_t need = hdr_end + (size_t)n_chains * 4
                      + (size_t)N * KC * 8 + (size_t)N * 8
                      + (has_trials ? (size_t)N * 4 : 0) + 4;
    if (buf.size() < need) {
      fprintf(stderr, "gpu_runner: config truncated (need %zu bytes, have "
                      "%zu)\n", need, buf.size());
      return 7;
    }
    size_t off = hdr_end;
    const int* seeds = reinterpret_cast<const int*>(buf.data() + off);
    off += (size_t)n_chains * 4;
    const double* Xc_row = reinterpret_cast<const double*>(buf.data() + off);
    off += (size_t)N * KC * sizeof(double);
    const double* Y = reinterpret_cast<const double*>(buf.data() + off);
    off += (size_t)N * sizeof(double);
    const int* trials = nullptr;
    if (has_trials) {
      trials = reinterpret_cast<const int*>(buf.data() + off);
      off += (size_t)N * 4;
    }
    // Optional RE block (P3.7 + item 4): int32 has_re | int32 T | per term t:
    // int32 N_t | int32 M_t | int32 J_t[N] | float64 Z_t[M_t * N] (flat,
    // column-major, one length-N column per coefficient). nullptr/0 for
    // terms beyond T (T <= 2; the scope gate rejects more).
    const int32_t has_re = i32_at(off);
    off += 4;
    int32_t T_re = 0;
    int32_t Nt[3] = {0, 0, 0}, Mt[3] = {0, 0, 0};
    const int* Jt[3] = {nullptr, nullptr, nullptr};
    const double* Zt[3] = {nullptr, nullptr, nullptr};
    const int* Jbyt[3] = {nullptr, nullptr, nullptr};
    if (has_re) {
      if (buf.size() < off + 4) {
        fprintf(stderr, "gpu_runner: RE block truncated (T flag)\n");
        return 7;
      }
      T_re = i32_at(off); off += 4;
      if (T_re < 1 || T_re > 2) {
        fprintf(stderr, "gpu_runner: bad RE term count T=%d\n", (int)T_re);
        return 7;
      }
      for (int t = 0; t < T_re; ++t) {
        if (buf.size() < off + 8) {
          fprintf(stderr, "gpu_runner: RE block truncated (term %d dims)\n",
                  t + 1);
          return 7;
        }
        Nt[t] = i32_at(off); off += 4;
        Mt[t] = i32_at(off); off += 4;
        if (Nt[t] <= 0 || Mt[t] <= 0) {
          fprintf(stderr, "gpu_runner: bad RE dims (N_%d=%d M_%d=%d)\n",
                  t + 1, (int)Nt[t], t + 1, (int)Mt[t]);
          return 7;
        }
        if (buf.size() < off + (size_t)N * 4 + (size_t)Mt[t] * N * 8) {
          fprintf(stderr, "gpu_runner: RE block truncated (term %d)\n",
                  t + 1);
          return 7;
        }
        Jt[t] = reinterpret_cast<const int*>(buf.data() + off);
        off += (size_t)N * 4;
        Zt[t] = reinterpret_cast<const double*>(buf.data() + off);
        off += (size_t)Mt[t] * N * 8;
        // item 6 by block: int32 Nby_t; if >= 1, int32 Jby_t[N_t].
        if (buf.size() < off + 4) {
          fprintf(stderr, "gpu_runner: RE block truncated (by flag)\n");
          return 7;
        }
        int32_t Nby_t = i32_at(off); off += 4;
        if (Nby_t >= 1) {
          if (buf.size() < off + (size_t)Nt[t] * 4) {
            fprintf(stderr, "gpu_runner: RE block truncated (Jby_%d)\n",
                    t + 1);
            return 7;
          }
          Jbyt[t] = reinterpret_cast<const int*>(buf.data() + off);
          off += (size_t)Nt[t] * 4;
        }
      }
    }
    // Item 11: optional offsets & weights blocks: int32 has_offsets (+ f64[N]),
    // int32 has_weights (+ f64[N]).
    const double* offsets = nullptr;
    const double* weights = nullptr;
    if (off + 4 <= buf.size()) {
      int32_t has_offsets = i32_at(off); off += 4;
      if (has_offsets) {
        if (buf.size() < off + (size_t)N * 8) {
          fprintf(stderr, "gpu_runner: offsets block truncated\n");
          return 7;
        }
        offsets = reinterpret_cast<const double*>(buf.data() + off);
        off += (size_t)N * 8;
      }
    }
    if (off + 4 <= buf.size()) {
      int32_t has_weights = i32_at(off); off += 4;
      if (has_weights) {
        if (buf.size() < off + (size_t)N * 8) {
          fprintf(stderr, "gpu_runner: weights block truncated\n");
          return 7;
        }
        weights = reinterpret_cast<const double*>(buf.data() + off);
        off += (size_t)N * 8;
      }
    }
    const double* obs_d = nullptr; int32_t n_obs_d_cols = 0;
    const int* obs_i = nullptr;    int32_t n_obs_i_cols = 0;
    const double* aux_d = nullptr; int32_t n_aux_d = 0;
    const int* aux_i = nullptr;    int32_t n_aux_i = 0;
    if (off + 16 <= buf.size()) {
      n_obs_d_cols = i32_at(off); off += 4;
      n_obs_i_cols = i32_at(off); off += 4;
      n_aux_d = i32_at(off); off += 4;
      n_aux_i = i32_at(off); off += 4;
      if (n_obs_d_cols > 0) {
        size_t nb = (size_t)N * (size_t)n_obs_d_cols * 8;
        if (buf.size() < off + nb) return 7;
        obs_d = reinterpret_cast<const double*>(buf.data() + off);
        off += nb;
      }
      if (n_obs_i_cols > 0) {
        size_t nb = (size_t)N * (size_t)n_obs_i_cols * 4;
        if (buf.size() < off + nb) return 7;
        obs_i = reinterpret_cast<const int*>(buf.data() + off);
        off += nb;
      }
      if (n_aux_d > 0) {
        size_t nb = (size_t)n_aux_d * 8;
        if (buf.size() < off + nb) return 7;
        aux_d = reinterpret_cast<const double*>(buf.data() + off);
        off += nb;
      }
      if (n_aux_i > 0) {
        size_t nb = (size_t)n_aux_i * 4;
        if (buf.size() < off + nb) return 7;
        aux_i = reinterpret_cast<const int*>(buf.data() + off);
        off += nb;
      }
    }

    const size_t n_out = (size_t)n_chains * (size_t)n_post;
    std::vector<double> draws(n_out * (size_t)D);
    std::vector<double> lp(n_out), eps(n_out), energy(n_out), acc(n_out);
    std::vector<int> div(n_out), td(n_out), nlf(n_out);
    std::vector<int> init_fail((size_t)n_chains);
    int rc = fn_run(device, (int)n_chains, (int)N, (int)KC, Xc_row, Y, trials,
                    Jt[0], Zt[0], (int)Nt[0], (int)Mt[0], Jbyt[0],
                    Jt[1], Zt[1], (int)Nt[1], (int)Mt[1], Jbyt[1],
                    offsets, weights,
                    obs_d, (int)n_obs_d_cols, obs_i, (int)n_obs_i_cols,
                    aux_d, (int)n_aux_d, aux_i, (int)n_aux_i,
                    (int)n_warmup, (int)n_post, (int)thin, adapt_delta,
                    (int)max_td, seeds, draws.data(), lp.data(), div.data(),
                    eps.data(), td.data(), nlf.data(), energy.data(), acc.data(),
                    init_fail.data());
    if (rc != 0) {
      fprintf(stderr, "gpu_runner: C_engine_run returned %d\n", rc);
      return 8;
    }

    // write output: draws | lp | stepsize | energy | accept | div | td | nlf |
    // init_fail (float64 blocks then int32 blocks; see header)
    FILE* f = fopen(out_path, "wb");
    if (!f) {
      fprintf(stderr, "gpu_runner: cannot open %s for writing\n", out_path);
      return 9;
    }
    // fwrite returns the number of ITEMS written; verify each block.
    bool ok = true;
    ok &= fwrite(draws.data(), sizeof(double), draws.size(), f) == draws.size();
    ok &= fwrite(lp.data(), sizeof(double), lp.size(), f) == lp.size();
    ok &= fwrite(eps.data(), sizeof(double), eps.size(), f) == eps.size();
    ok &= fwrite(energy.data(), sizeof(double), energy.size(), f) == energy.size();
    ok &= fwrite(acc.data(), sizeof(double), acc.size(), f) == acc.size();
    ok &= fwrite(div.data(), sizeof(int), div.size(), f) == div.size();
    ok &= fwrite(td.data(), sizeof(int), td.size(), f) == td.size();
    ok &= fwrite(nlf.data(), sizeof(int), nlf.size(), f) == nlf.size();
    ok &= fwrite(init_fail.data(), sizeof(int), init_fail.size(), f) == init_fail.size();
    fclose(f);
    if (!ok) {
      fprintf(stderr, "gpu_runner: short write to %s\n", out_path);
      return 10;
    }

    int n_init_fail = 0;
    for (size_t i = 0; i < init_fail.size(); ++i) n_init_fail += init_fail[i] != 0;
    fprintf(stderr,
            "gpu_runner: sample OK (D=%d, chains=%d, warmup=%d, post=%d, "
            "N=%d, KC=%d, init_fail=%d)\n",
            D, (int)n_chains, (int)n_warmup, (int)n_post, (int)N, (int)KC,
            n_init_fail);
    return 0;
  }

  // ---- eval mode (default) --------------------------------------------------
  if (argc < 5) {
    fprintf(stderr,
            "usage: gpu_runner.exe <engine.dll> <datafile> <qfile> <outfile> "
            "[device]\n"
            "       gpu_runner.exe sample <engine.dll> <configfile> <outfile> "
            "[device]\n");
    return 2;
  }
  const char* dll_path = argv[1];
  const char* data_path = argv[2];
  const char* q_path = argv[3];
  const char* out_path = argv[4];
  int device = (argc >= 6) ? atoi(argv[5]) : 0;

  // ---- load the engine DLL --------------------------------------------------
#ifdef _WIN32
  HMODULE lib = LoadLibraryA(dll_path);
  if (!lib) {
    fprintf(stderr, "gpu_runner: LoadLibrary failed (%lu)\n", GetLastError());
    return 3;
  }
  fn_dims_t fn_dims = (fn_dims_t)GetProcAddress(lib, "C_engine_dims");
  fn_logp_grad_t fn_lg =
      (fn_logp_grad_t)GetProcAddress(lib, "C_engine_logp_grad");
#else
  void* lib = dlopen(dll_path, RTLD_NOW);
  if (!lib) {
    fprintf(stderr, "gpu_runner: dlopen failed: %s\n", dlerror());
    return 3;
  }
  fn_dims_t fn_dims = (fn_dims_t)dlsym(lib, "C_engine_dims");
  fn_logp_grad_t fn_lg = (fn_logp_grad_t)dlsym(lib, "C_engine_logp_grad");
#endif
  if (!fn_dims || !fn_lg) {
    fprintf(stderr, "gpu_runner: DLL missing C_engine_dims/C_engine_logp_grad\n");
    return 4;
  }
  const int D = fn_dims();
  if (D <= 0) {
    fprintf(stderr, "gpu_runner: bad D=%d from engine\n", D);
    return 5;
  }

  // ---- read data file -------------------------------------------------------
  std::vector<uint8_t> dbuf;
  if (!read_file(data_path, dbuf)) return 6;
  size_t off = 0;
  auto take_i32 = [&]() -> int32_t {
    int32_t v; memcpy(&v, dbuf.data() + off, 4); off += 4; return v;
  };
  auto take_f64 = [&](size_t n) -> const double* {
    const double* p = reinterpret_cast<const double*>(dbuf.data() + off);
    off += n * sizeof(double);
    return p;
  };
  if (dbuf.size() < 16) {
    fprintf(stderr, "gpu_runner: data file too small\n");
    return 7;
  }
  const int32_t N = take_i32();
  const int32_t KC = take_i32();
  const int32_t n_q = take_i32();
  const int32_t has_trials = take_i32();
  const double* Xc_row = take_f64((size_t)N * KC);
  const double* Y = take_f64((size_t)N);
  const int* trials = nullptr;
  if (has_trials) {
    const int32_t* t = reinterpret_cast<const int32_t*>(dbuf.data() + off);
    trials = reinterpret_cast<const int*>(t);
    off += (size_t)N * 4;
  }
  // Optional RE block (P3.7 + item 4): int32 has_re | int32 T | per term t:
  // int32 N_t | int32 M_t | int32 J_t[N] | float64 Z_t[M_t * N] (flat,
  // column-major, one length-N column per coefficient). nullptr/0 for
  // terms beyond T (T <= 2; the scope gate rejects more).
  if (off + 4 > dbuf.size()) {
    fprintf(stderr, "gpu_runner: data file truncated (has_re flag)\n");
    return 7;
  }
  const int32_t has_re = take_i32();
  int32_t T_re = 0;
  int32_t Nt[3] = {0, 0, 0}, Mt[3] = {0, 0, 0};
  const int* Jt[3] = {nullptr, nullptr, nullptr};
  const double* Zt[3] = {nullptr, nullptr, nullptr};
  const int* Jbyt[3] = {nullptr, nullptr, nullptr};
  if (has_re) {
    if (off + 4 > dbuf.size()) {
      fprintf(stderr, "gpu_runner: RE block truncated (T flag)\n");
      return 7;
    }
    T_re = take_i32();
    if (T_re < 1 || T_re > 2) {
      fprintf(stderr, "gpu_runner: bad RE term count T=%d\n", (int)T_re);
      return 7;
    }
    for (int t = 0; t < T_re; ++t) {
      if (dbuf.size() < off + 8) {
        fprintf(stderr, "gpu_runner: RE block truncated (term %d dims)\n", t + 1);
        return 7;
      }
      Nt[t] = take_i32();
      Mt[t] = take_i32();
      if (Nt[t] <= 0 || Mt[t] <= 0) {
        fprintf(stderr, "gpu_runner: bad RE dims (N_%d=%d M_%d=%d)\n",
                t + 1, (int)Nt[t], t + 1, (int)Mt[t]);
        return 7;
      }
      if (dbuf.size() < off + (size_t)N * 4 + (size_t)Mt[t] * N * 8) {
        fprintf(stderr, "gpu_runner: RE block truncated (term %d)\n", t + 1);
        return 7;
      }
      const int32_t* j = reinterpret_cast<const int32_t*>(dbuf.data() + off);
      Jt[t] = reinterpret_cast<const int*>(j);
      off += (size_t)N * 4;
      Zt[t] = take_f64((size_t)Mt[t] * N);
      // item 6 by block: int32 Nby_t; if >= 1, int32 Jby_t[N_t].
      if (dbuf.size() < off + 4) {
        fprintf(stderr, "gpu_runner: RE block truncated (by flag)\n");
        return 7;
      }
      int32_t Nby_t = take_i32();
      if (Nby_t >= 1) {
        if (dbuf.size() < off + (size_t)Nt[t] * 4) {
          fprintf(stderr, "gpu_runner: RE block truncated (Jby_%d)\n", t + 1);
          return 7;
        }
        const int32_t* jb = reinterpret_cast<const int32_t*>(dbuf.data() + off);
        Jbyt[t] = reinterpret_cast<const int*>(jb);
        off += (size_t)Nt[t] * 4;
      }
    }
  }
  // Item 11: optional offsets & weights blocks.
  const double* offsets = nullptr;
  const double* weights = nullptr;
  if (off + 4 <= dbuf.size()) {
    int32_t has_offsets = take_i32();
    if (has_offsets) {
      if (dbuf.size() < off + (size_t)N * 8) {
        fprintf(stderr, "gpu_runner: offsets block truncated\n");
        return 7;
      }
      offsets = take_f64((size_t)N);
    }
  }
  if (off + 4 <= dbuf.size()) {
    int32_t has_weights = take_i32();
    if (has_weights) {
      if (dbuf.size() < off + (size_t)N * 8) {
        fprintf(stderr, "gpu_runner: weights block truncated\n");
        return 7;
      }
      weights = take_f64((size_t)N);
    }
  }
  const double* obs_d = nullptr; int32_t n_obs_d_cols = 0;
  const int* obs_i = nullptr;    int32_t n_obs_i_cols = 0;
  const double* aux_d = nullptr; int32_t n_aux_d = 0;
  const int* aux_i = nullptr;    int32_t n_aux_i = 0;
  if (off + 16 <= dbuf.size()) {
    n_obs_d_cols = take_i32();
    n_obs_i_cols = take_i32();
    n_aux_d = take_i32();
    n_aux_i = take_i32();
    if (n_obs_d_cols > 0) {
      if (dbuf.size() < off + (size_t)N * (size_t)n_obs_d_cols * 8) return 7;
      obs_d = take_f64((size_t)N * (size_t)n_obs_d_cols);
    }
    if (n_obs_i_cols > 0) {
      size_t nb = (size_t)N * (size_t)n_obs_i_cols * 4;
      if (dbuf.size() < off + nb) return 7;
      obs_i = reinterpret_cast<const int*>(dbuf.data() + off);
      off += nb;
    }
    if (n_aux_d > 0) {
      if (dbuf.size() < off + (size_t)n_aux_d * 8) return 7;
      aux_d = take_f64((size_t)n_aux_d);
    }
    if (n_aux_i > 0) {
      size_t nb = (size_t)n_aux_i * 4;
      if (dbuf.size() < off + nb) return 7;
      aux_i = reinterpret_cast<const int*>(dbuf.data() + off);
      off += nb;
    }
  }

  // ---- read q file ----------------------------------------------------------
  std::vector<uint8_t> qbuf;
  if (!read_file(q_path, qbuf)) return 8;
  if (qbuf.size() < (size_t)n_q * D * sizeof(double)) {
    fprintf(stderr, "gpu_runner: q file too small (need %d x %d doubles)\n",
            n_q, D);
    return 9;
  }
  const double* q = reinterpret_cast<const double*>(qbuf.data());

  // ---- evaluate ---------------------------------------------------------------
  // The engine does not report CUDA errors here: a result that was never written
  // keeps this mark (a NaN with its own payload).
  const uint64_t mark = 0x7ff8b7a5c0debad1ULL;
  double unset;
  memcpy(&unset, &mark, sizeof unset);
  std::vector<double> lp((size_t)n_q, unset);
  std::vector<double> grad((size_t)n_q * D, unset);
  for (int i = 0; i < n_q; ++i) {
    fn_lg(device, Xc_row, Y, trials, Jt[0], Zt[0], (int)Nt[0], (int)Mt[0],
          Jbyt[0],
          Jt[1], Zt[1], (int)Nt[1], (int)Mt[1],
          Jbyt[1],
          offsets, weights,
          obs_d, (int)n_obs_d_cols, obs_i, (int)n_obs_i_cols,
          aux_d, (int)n_aux_d, aux_i, (int)n_aux_i,
          (int)N, (int)KC, q + (size_t)i * D,
          &lp[(size_t)i], &grad[(size_t)i * D]);
    if (!memcmp(&lp[(size_t)i], &mark, sizeof mark) ||
        !memcmp(&grad[(size_t)i * D], &mark, sizeof mark)) {
      fprintf(stderr, "gpu_runner: device %d returned no result (no such GPU, or out of memory)\n", device);
      return 11;
    }
  }

  // ---- write output -----------------------------------------------------------
  std::vector<double> out;
  out.resize((size_t)n_q + (size_t)n_q * D);
  for (int i = 0; i < n_q; ++i) out[(size_t)i] = lp[(size_t)i];
  for (size_t i = 0; i < (size_t)n_q * D; ++i) {
    out[(size_t)n_q + i] = grad[i];
  }
  if (!write_file(out_path, out.data(), out.size() * sizeof(double))) return 10;

  fprintf(stderr, "gpu_runner: OK (D=%d, n_q=%d, N=%d, KC=%d)\n", D, n_q,
          (int)N, (int)KC);
  return 0;
}