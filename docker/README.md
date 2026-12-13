# brmscuda in Docker

The host needs only the NVIDIA driver (CUDA 12.9 capable, R575 or newer) and
the NVIDIA Container Toolkit (on Windows, Docker Desktop with the WSL2 backend
provides GPU access). Nothing else: CUDA, R, brms and brmscuda are in the image.

```sh
docker build -t brmscuda https://github.com/biodydx/brmscuda.git#v0.0.1:docker
docker volume create brmscuda-cache
docker run --rm --gpus all -v brmscuda-cache:/cache brmscuda            # smoke test
docker run --rm -it --gpus all -v brmscuda-cache:/cache brmscuda R      # use it
```

The smoke test checks the GPU, compiles the CUDA kernels (about 2 minutes, the
first time only; the volume keeps them), fits a few brms models with
`brm_cuda()` and `brm_cuda_batch()`, and runs post-processing (`summary()`,
`loo()`, `posterior_epred()`, `conditional_effects()`) and ends with
`10 / 10 checks passed`.
