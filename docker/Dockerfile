# brmscuda image for NVIDIA GPUs: CUDA toolkit + R + brms + brmscuda (from GitHub).
# Build straight from GitHub (the build context is this docker/ folder):
#   docker build -t brmscuda https://github.com/biodydx/brmscuda.git#v0.2.0:docker
# Run (host needs the NVIDIA driver + NVIDIA Container Toolkit):
#   docker run --rm --gpus all -v brmscuda-cache:/cache brmscuda          # smoke test
#   docker run --rm -it --gpus all -v brmscuda-cache:/cache brmscuda R    # use it
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive TZ=UTC LANG=C.UTF-8
# R + CRAN packages as Ubuntu binaries (r2u)
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && curl -fsSL https://raw.githubusercontent.com/eddelbuettel/r2u/master/inst/scripts/add_cranapt_noble.sh | bash \
 && apt-get install -y --no-install-recommends r-base-core r-base-dev && rm -rf /var/lib/apt/lists/*
RUN apt-get update && Rscript -e 'install.packages("remotes"); remotes::install_github("biodydx/brmscuda@v0.2.0", upgrade = "never"); library(brmscuda)' \
 && rm -rf /var/lib/apt/lists/*
COPY smoke_test.R /opt/brmscuda/smoke_test.R
# CUDA kernels compile for your GPU on first use and are cached here (keep with a volume).
ENV R_USER_CACHE_DIR=/cache
VOLUME /cache
WORKDIR /opt/brmscuda
CMD ["Rscript", "/opt/brmscuda/smoke_test.R"]
