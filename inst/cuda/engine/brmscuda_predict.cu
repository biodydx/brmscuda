// ==============================================================================
// brmscuda_predict.cu -- posterior predictions for a batch of datasets
//
// For every dataset b and new row g: the mean over the draws s of
// mu = invlink(sum_p W_b[s, p] Z_b[g, p]) and the share of draws with
// mu >= theta. W_b are the weight draws, Z_b the design of the new rows.
// Column p of Z is stored, or the product of two stored columns c1[p], c2[p]
// (c2[p] >= 0). Called from R/predict.R through .C().
//
// One block takes kG rows of one dataset. Each lane owns a row and works on kS
// draws at a time, whose weights are staged in shared memory.
// ==============================================================================
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define PRED_EXPORT extern "C" __declspec(dllexport)
#else
#define PRED_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kG = 128, kS = 32, kP = 64;

struct Task { int b, g0; };

__device__ __forceinline__ float inv_link(int link, float e) {
  switch (link) {
    case 1: return 1.0f / (1.0f + expf(-e));
    case 2: return expf(e);
    case 3: return 0.5f * erfcf(-0.70710678f * e);
    case 4: return -expm1f(-expf(e));
    case 5: return 1.0f / e;
    case 6: return e * e;
    default: return e;
  }
}

__global__ void predict_kernel(const Task* tasks, int S, int P, const int* c1, const int* c2, int link, float theta, const int* G,
                               const size_t* z_off, const float* W, const float* Z, double* mean, double* exc,
                               const size_t* o_off) {
  __shared__ float4 w[kP][kS / 4];
  const Task t = tasks[blockIdx.x];
  const int tid = threadIdx.x, Gb = G[t.b], g = t.g0 + tid;
  const bool on = g < Gb;
  const float* Wb = W + (size_t)t.b * S * P;
  const float* Zb = Z + z_off[t.b];
  double sum = 0.0;
  int cnt = 0;
  for (int s0 = 0; s0 < S; s0 += kS) {
    float eta[kS];
#pragma unroll
    for (int k = 0; k < kS; ++k) eta[k] = 0.0f;
    for (int p0 = 0; p0 < P; p0 += kP) {
      const int np = min(kP, P - p0);
      __syncthreads();
      for (int i = tid; i < np * kS; i += kG) {
        const int s = s0 + i % kS;
        ((float*)w[i / kS])[i % kS] = s < S ? Wb[(size_t)(p0 + i / kS) * S + s] : 0.0f;
      }
      __syncthreads();
      if (on) {
        for (int p = 0; p < np; ++p) {
          float z = Zb[(size_t)c1[p0 + p] * Gb + g];
          if (c2[p0 + p] >= 0) z *= Zb[(size_t)c2[p0 + p] * Gb + g];
#pragma unroll
          for (int k = 0; k < kS / 4; ++k) {
            const float4 v = w[p][k];
            eta[4 * k] += z * v.x;
            eta[4 * k + 1] += z * v.y;
            eta[4 * k + 2] += z * v.z;
            eta[4 * k + 3] += z * v.w;
          }
        }
      }
    }
    if (on) {
      const int n = min(kS, S - s0);
      double part = 0.0;
#pragma unroll
      for (int k = 0; k < kS; ++k) {
        if (k < n) {
          const float mu = inv_link(link, eta[k]);
          part += mu;
          cnt += mu >= theta;
        }
      }
      sum += part;
    }
  }
  if (on) {
    mean[o_off[t.b] + g] = sum / S;
    exc[o_off[t.b] + g] = (double)cnt / S;
  }
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { err = cudaGetErrorString(e_); return false; } } while (0)

struct Pool {  // frees everything on every path
  std::vector<void*> v;
  ~Pool() { for (void* q : v) cudaFree(q); }
};

struct Host {
  int S, P, link, nc;
  const int *c1, *c2;
  double theta;
  const int* G;
  const double* W;
  const float* Z;
  std::vector<size_t> z_off, o_off;  // [B + 1]
  double *mean, *exc;
};

// Datasets [b0, b1) on one GPU.
bool run_device(const Host& h, int dev, int b0, int b1, std::string& err) {
  CK(cudaSetDevice(dev));
  const int B = b1 - b0;
  const size_t SP = (size_t)h.S * h.P, zb = h.z_off[b0];
  const size_t nz = h.z_off[b1] - zb, no = h.o_off[b1] - h.o_off[b0];
  Pool pool;
  float *W, *Z; int *G, *c1, *c2; size_t *zo, *oo; double *m, *x; Task* T;
#define NEW(ptr, Ty, n) do { void* q_ = nullptr; CK(cudaMalloc(&q_, std::max<size_t>(1, (n)) * sizeof(Ty))); pool.v.push_back(q_); ptr = (Ty*)q_; } while (0)
  NEW(W, float, SP * B); NEW(Z, float, nz); NEW(G, int, B); NEW(zo, size_t, B); NEW(oo, size_t, B);
  NEW(c1, int, h.P); NEW(c2, int, h.P); NEW(m, double, no); NEW(x, double, no);
  std::vector<size_t> hz(B), ho(B);
  std::vector<Task> tasks;
  for (int b = 0; b < B; ++b) {
    hz[b] = h.z_off[b0 + b] - zb;
    ho[b] = h.o_off[b0 + b] - h.o_off[b0];
    for (int g = 0; g < h.G[b0 + b]; g += kG) tasks.push_back({b, g});
  }
  NEW(T, Task, tasks.size());
  std::vector<float> buf(SP);
  for (int b = 0; b < B; ++b) {
    const double* s = h.W + (size_t)(b0 + b) * SP;
    for (size_t i = 0; i < SP; ++i) buf[i] = (float)s[i];
    CK(cudaMemcpy(W + b * SP, buf.data(), SP * sizeof(float), cudaMemcpyHostToDevice));
  }
  CK(cudaMemcpy(Z, h.Z + zb, nz * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(c1, h.c1, h.P * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(c2, h.c2, h.P * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(G, h.G + b0, B * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(zo, hz.data(), B * sizeof(size_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(oo, ho.data(), B * sizeof(size_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(T, tasks.data(), tasks.size() * sizeof(Task), cudaMemcpyHostToDevice));
  // short launches: a display GPU may not be busy for seconds at a time
  const double per = (double)SP * kG;
  const size_t step = (size_t)std::max(256.0, std::min(1e6, 2e11 / per));
  for (size_t t = 0; t < tasks.size(); t += step) {
    predict_kernel<<<(unsigned)std::min(step, tasks.size() - t), kG>>>(
        T + t, h.S, h.P, c1, c2, h.link, (float)h.theta, G, zo, W, Z, m, x, oo);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
  }
  CK(cudaMemcpy(h.mean + h.o_off[b0], m, no * sizeof(double), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h.exc + h.o_off[b0], x, no * sizeof(double), cudaMemcpyDeviceToHost));
  return true;
}

}  // namespace

// ip: B, S, P, link, n_devices, stored columns nc
// W: S x P per dataset; Z: single precision G_b x nc per dataset
PRED_EXPORT void brmscuda_predict_run(const int* ip, const int* c1, const int* c2, const double* theta, const int* G, const double* W,
                                      const unsigned char* Z, const int* devices, const double* weights,
                                      double* mean, double* exc, int* status, char** msg) {
  Host h;
  const int B = ip[0], n_dev = ip[4];
  h.S = ip[1]; h.P = ip[2]; h.link = ip[3]; h.nc = ip[5]; h.c1 = c1; h.c2 = c2;
  h.theta = theta[0]; h.G = G; h.W = W; h.Z = reinterpret_cast<const float*>(Z); h.mean = mean; h.exc = exc;
  h.z_off.assign(B + 1, 0); h.o_off.assign(B + 1, 0);
  for (int b = 0; b < B; ++b) {
    h.z_off[b + 1] = h.z_off[b] + (size_t)G[b] * h.nc;
    h.o_off[b + 1] = h.o_off[b] + (size_t)G[b];
  }
  std::vector<int> cut(n_dev + 1, 0), ok(n_dev, 1);
  double tot = 0, acc = 0;
  for (int d = 0; d < n_dev; ++d) tot += weights[d];
  for (int d = 0; d < n_dev; ++d) { acc += weights[d]; cut[d + 1] = d == n_dev - 1 ? B : (int)std::lround(B * acc / tot); }
  std::vector<std::string> err(n_dev);
  std::vector<std::thread> th;
  for (int d = 0; d < n_dev; ++d) th.emplace_back([&, d]() {
    if (cut[d + 1] <= cut[d]) return;
    try { ok[d] = run_device(h, devices[d], cut[d], cut[d + 1], err[d]); }
    catch (const std::exception& e) { ok[d] = 0; err[d] = e.what(); }
  });
  for (auto& t : th) t.join();
  *status = 0;
  for (int d = 0; d < n_dev; ++d) if (!ok[d]) { *status = 1; std::snprintf(msg[0], 250, "%s", err[d].c_str()); }
}
