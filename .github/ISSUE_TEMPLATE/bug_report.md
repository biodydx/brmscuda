---
name: Bug or model disagreement report
about: Report a crash, unsupported-feature leak, or posterior disagreement with brms
title: ""
labels: bug
---

## Summary

Describe the bug, unexpected error, or posterior disagreement with `brms::brm()`.

## Minimal reproducible example

```r
library(brms)
library(brmscuda)

set.seed(1)
# Paste formula, data simulation, priors, and brm_cuda()/brm_cuda_batch() call
```

## Density / Stan comparison (if available)

```r
# Optional: output of brmscuda_check_density(formula, data, family, prior)
```

## Environment

- OS:
- R version:
- `brmscuda` version:
- `brms` version:
- GPU(s) (`cuda_devices()`):
- CUDA Toolkit (`nvcc --version`) or ROCm (`hipcc --version`):
