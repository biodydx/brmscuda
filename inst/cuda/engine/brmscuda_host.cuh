// ==============================================================================
// brmscuda_host.cuh -- what the engines that are called with .Call() share: access
// to R's vectors, device memory and errors.
// ==============================================================================
#ifndef BRMSCUDA_HOST_CUH_
#define BRMSCUDA_HOST_CUH_

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define BRMSCUDA_EXPORT extern "C" __declspec(dllexport)
#else
#include <dlfcn.h>
#define BRMSCUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace brmscuda_host {
using std::vector;
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// ==== R ==========================================================================
// The few functions of R's C interface that are needed, looked up in the running
// process, because the library is built without R's headers.
typedef void* SEXP;
struct RApi {
  double* (*REAL)(SEXP);
  int* (*INTEGER)(SEXP);
  unsigned char* (*RAW)(SEXP);
  int (*LENGTH)(SEXP);
  int (*TYPEOF)(SEXP);
  SEXP (*VECTOR_ELT)(SEXP, ptrdiff_t);
  RApi() {
    auto get = [](const char* n) -> void* {
#if defined(_WIN32)
      HMODULE h = GetModuleHandleA("R.dll");
      return h ? (void*)GetProcAddress(h, n) : nullptr;
#else
      return dlsym(RTLD_DEFAULT, n);
#endif
    };
    REAL = (double* (*)(SEXP))get("REAL");
    INTEGER = (int* (*)(SEXP))get("INTEGER");
    RAW = (unsigned char* (*)(SEXP))get("RAW");
    LENGTH = (int (*)(SEXP))get("LENGTH");
    TYPEOF = (int (*)(SEXP))get("TYPEOF");
    VECTOR_ELT = (SEXP (*)(SEXP, ptrdiff_t))get("VECTOR_ELT");
  }
};
static const RApi& r_api() { static RApi a; return a; }

// ==== devices ====================================================================
struct OutOfMemory : std::runtime_error { OutOfMemory() : std::runtime_error("out of GPU memory") {} };
static void check(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  if (e == cudaErrorMemoryAllocation) { cudaGetLastError(); throw OutOfMemory(); }
  throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define MAP_CK(call) check((call), #call)

// Device memory is kept for the next call: allocating is slow.
class Pool {
  std::mutex m_;
  std::multimap<size_t, void*> free_;
  size_t cached_ = 0;
  static constexpr size_t KEEP = (size_t)1 << 30;
  void trim_locked() { for (auto& f : free_) cudaFree(f.second); free_.clear(); cached_ = 0; }
 public:
  void* get(size_t bytes, size_t& got) {
    bytes = (std::max(bytes, (size_t)1) + 65535) / 65536 * 65536;
    std::lock_guard<std::mutex> l(m_);
    auto it = free_.lower_bound(bytes);
    if (it != free_.end() && it->first <= bytes + bytes / 2) {
      void* p = it->second;
      got = it->first; cached_ -= got; free_.erase(it);
      return p;
    }
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e == cudaErrorMemoryAllocation && !free_.empty()) { cudaGetLastError(); trim_locked(); e = cudaMalloc(&p, bytes); }
    check(e, "cudaMalloc");
    got = bytes;
    return p;
  }
  void put(void* p, size_t bytes) {
    std::lock_guard<std::mutex> l(m_);
    if (cached_ + bytes > KEEP) { cudaFree(p); return; }
    free_.emplace(bytes, p);
    cached_ += bytes;
  }
  void trim() { std::lock_guard<std::mutex> l(m_); trim_locked(); }
};
// This and the table of fits are never destroyed: when the process ends the CUDA
// runtime may be gone before them.
struct Pools { std::mutex m; std::map<int, Pool*> of; };
static Pools& pools() { static Pools& p = *new Pools; return p; }
static Pool& pool(int dev) {
  Pools& a = pools();
  std::lock_guard<std::mutex> l(a.m);
  Pool*& p = a.of[dev];
  if (!p) p = new Pool;
  return *p;
}
static void trim_pools() {
  Pools& a = pools();
  std::lock_guard<std::mutex> l(a.m);
  for (auto& p : a.of) { cudaSetDevice(p.first); p.second->trim(); }
}
// Must be created and destroyed while its device is the current one.
template <class T> class Buffer {
  int dev_ = -1;
  size_t bytes_ = 0;
  T* p_ = nullptr;
 public:
  Buffer() {}
  Buffer(int dev, size_t n) : dev_(dev) { p_ = (T*)pool(dev).get(n * sizeof(T), bytes_); }
  Buffer(int dev, const T* h, size_t n) : Buffer(dev, n) { if (n) MAP_CK(cudaMemcpy(p_, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
  Buffer(int dev, const vector<T>& v) : Buffer(dev, v.data(), v.size()) {}
  Buffer(Buffer&& o) noexcept { *this = std::move(o); }
  Buffer& operator=(Buffer&& o) noexcept { std::swap(dev_, o.dev_); std::swap(bytes_, o.bytes_); std::swap(p_, o.p_); return *this; }
  ~Buffer() { if (p_) pool(dev_).put(p_, bytes_); }
  T* get() const { return p_; }
  void read(T* h, size_t n) const { if (n) MAP_CK(cudaMemcpy(h, p_, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

// ==== interface ==================================================================
template <class F> static int guarded(SEXP msg, F f) {   // errors go into the raw vector msg
  char* m = (char*)r_api().RAW(msg);
  const size_t n = r_api().LENGTH(msg);
  try { f(); return 0; }
  catch (const std::exception& e) { snprintf(m, n, "%s", e.what()); }
  catch (...) { snprintf(m, n, "unknown error"); }
  return 1;
}
static vector<int> ints(SEXP x) { return vector<int>(r_api().INTEGER(x), r_api().INTEGER(x) + r_api().LENGTH(x)); }
static SEXP item(SEXP list, int i) { return r_api().VECTOR_ELT(list, i); }
static const double* reals(SEXP list, int i) { SEXP x = r_api().LENGTH(list) ? item(list, i) : nullptr; return x && r_api().LENGTH(x) ? r_api().REAL(x) : nullptr; }
}  // namespace brmscuda_host
#endif
