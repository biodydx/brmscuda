# Toolchain Discovery, Compilation & Multi-GPU Device Management ---------------

.BRMSCUDA_ENV <- new.env(parent = emptyenv())
.BRMSCUDA_ENV$loaded <- FALSE
.BRMSCUDA_ENV$gpu_info <- NULL
.BRMSCUDA_ENV$devices_df <- NULL
.BRMSCUDA_ENV$kernel_dll <- NULL
.BRMSCUDA_ENV$bridge_dll <- NULL

#' Return the cache directory for compiled CUDA shared libraries
#'
#' Defaults to `tools::R_user_dir("brmscuda", "cache")`, and can be overridden
#' via `options(brmscuda.cache_dir = "/custom/path")` or the
#' `BRMSCUDA_CACHE_DIR` environment variable.
#'
#' @return Character scalar path to the cache directory.
#' @export
brmscuda_cache_dir <- function() {
  env_dir <- Sys.getenv("BRMSCUDA_CACHE_DIR", unset = "")
  if (nzchar(env_dir)) return(env_dir)
  getOption("brmscuda.cache_dir", tools::R_user_dir("brmscuda", "cache"))
}

.find_nvcc <- function() {
  opt <- getOption("brmscuda.nvcc", Sys.getenv("NVCC", unset = ""))
  if (nzchar(opt) && file.exists(opt)) return(normalizePath(opt, winslash = "/"))

  w <- Sys.which("nvcc")
  if (nzchar(w) && file.exists(w)) return(normalizePath(w, winslash = "/"))

  cuda_path <- Sys.getenv("CUDA_PATH", unset = "")
  exe <- if (.Platform$OS.type == "windows") "nvcc.exe" else "nvcc"
  if (nzchar(cuda_path)) {
    cand <- file.path(cuda_path, "bin", exe)
    if (file.exists(cand)) return(normalizePath(cand, winslash = "/"))
  }

  if (.Platform$OS.type == "windows") {
    root <- "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA"
    if (dir.exists(root)) {
      vers <- sort(list.dirs(root, full.names = TRUE, recursive = FALSE), decreasing = TRUE)
      for (v in vers) {
        cand <- file.path(v, "bin", "nvcc.exe")
        if (file.exists(cand)) return(normalizePath(cand, winslash = "/"))
      }
    }
  } else {
    for (p in c("/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc")) {
      if (file.exists(p)) return(p)
    }
  }
  ""
}

.find_vcvars64 <- function() {
  if (.Platform$OS.type != "windows") return("")
  opt <- getOption("brmscuda.vcvars64", Sys.getenv("BRMSCUDA_VCVARS64", unset = ""))
  if (nzchar(opt) && file.exists(opt)) return(normalizePath(opt, winslash = "\\"))

  vswhere <- "C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
  if (file.exists(vswhere)) {
    inst <- tryCatch(
      system2(vswhere, c("-latest", "-products", "*", "-requires",
                         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                         "-property", "installationPath"),
              stdout = TRUE, stderr = FALSE),
      error = function(e) character()
    )
    if (length(inst) >= 1L && nzchar(inst[1L])) {
      cand <- file.path(inst[1L], "VC", "Auxiliary", "Build", "vcvars64.bat")
      if (file.exists(cand)) return(normalizePath(cand, winslash = "\\"))
    }
  }

  editions <- c("BuildTools", "Community", "Professional", "Enterprise")
  years <- c("2022", "2019")
  roots <- c("C:/Program Files/Microsoft Visual Studio",
             "C:/Program Files (x86)/Microsoft Visual Studio")
  for (r in roots) {
    for (y in years) {
      for (ed in editions) {
        cand <- file.path(r, y, ed, "VC", "Auxiliary", "Build", "vcvars64.bat")
        if (file.exists(cand)) return(normalizePath(cand, winslash = "\\"))
      }
    }
  }
  ""
}

.detect_sm_archs <- function() {
  opt <- getOption("brmscuda.sm_archs", NULL)
  if (!is.null(opt) && length(opt) > 0L) return(unique(as.character(opt)))

  smi <- Sys.which("nvidia-smi")
  if (!nzchar(smi) && .Platform$OS.type == "windows") {
    cand <- "C:/Windows/System32/nvidia-smi.exe"
    if (file.exists(cand)) smi <- cand
  }
  if (nzchar(smi)) {
    caps <- tryCatch(
      system2(smi, c("--query-gpu=compute_cap", "--format=csv,noheader"),
              stdout = TRUE, stderr = FALSE),
      error = function(e) character()
    )
    caps <- gsub("[^0-9.]", "", trimws(caps))
    caps <- caps[nzchar(caps)]
    if (length(caps) > 0L) {
      archs <- unique(gsub("\\.", "", caps))
      return(as.character(sort(as.integer(archs))))
    }
  }
  c("86", "89", "120")
}

.ensure_cuda_path_env <- function(nvcc_path = .find_nvcc()) {
  if (.Platform$OS.type == "windows" && nzchar(nvcc_path)) {
    cuda_bin <- normalizePath(dirname(nvcc_path), winslash = "\\", mustWork = FALSE)
    cur_path <- Sys.getenv("PATH")
    if (!grepl(cuda_bin, cur_path, fixed = TRUE)) {
      Sys.setenv(PATH = paste(cuda_bin, cur_path, sep = ";"))
    }
  }
}

# Extra nvcc flags, e.g. options(brmscuda.lineinfo = TRUE) for source lines in
# compute-sanitizer / Nsight reports. Part of the cache key.
.extra_nvcc_flags <- function() if (isTRUE(getOption("brmscuda.lineinfo"))) "-lineinfo" else character(0)

.source_hash <- function(cu_file, bridge_file, archs) {
  files <- c(cu_file, bridge_file)
  h <- tools::md5sum(files)
  raw_str <- paste(c(h, archs, R.version$arch, .Platform$OS.type, .extra_nvcc_flags()), collapse = "|")
  tf <- tempfile("brmscuda_hash_")
  on.exit(unlink(tf), add = TRUE)
  writeLines(raw_str, tf)
  substr(unname(tools::md5sum(tf)), 1L, 12L)
}

#' Check whether CUDA hardware and the `brmscuda` toolchain are available
#'
#' @param compile Logical; if `TRUE`, also compiles and loads the native CUDA
#'   shared library if not already cached. Defaults to `FALSE` for fast
#'   non-blocking capability checks.
#' @return Logical scalar (`TRUE` if an NVIDIA GPU + compiled or compilable
#'   CUDA backend are available, `FALSE` otherwise).
#' @export
cuda_available <- function(compile = FALSE) {
  if (isTRUE(.BRMSCUDA_ENV$loaded)) return(TRUE)
  if (isTRUE(compile)) {
    ok <- tryCatch({
      brmscuda_compile(quiet = TRUE)
      TRUE
    }, error = function(e) FALSE)
    return(ok)
  }

  nvcc <- .find_nvcc()
  if (!nzchar(nvcc)) return(FALSE)
  if (.Platform$OS.type == "windows" && !nzchar(.find_vcvars64())) {
    # Still OK if cached binaries already exist
    cu_file <- system.file("cuda", "brmscuda.cu", package = "brmscuda")
    br_file <- system.file("cuda", "brmscuda_bridge.c", package = "brmscuda")
    if (nzchar(cu_file) && nzchar(br_file)) {
      h <- .source_hash(cu_file, br_file, .detect_sm_archs())
      ext <- .Platform$dynlib.ext
      k_dll <- file.path(brmscuda_cache_dir(), paste0("brmscuda_", h, ext))
      b_dll <- file.path(brmscuda_cache_dir(), paste0("brmscuda_bridge_", h, ext))
      if (!file.exists(k_dll) || !file.exists(b_dll)) return(FALSE)
    } else {
      return(FALSE)
    }
  }

  smi <- Sys.which("nvidia-smi")
  if (!nzchar(smi) && .Platform$OS.type == "windows" &&
      file.exists("C:/Windows/System32/nvidia-smi.exe")) {
    smi <- "C:/Windows/System32/nvidia-smi.exe"
  }
  if (!nzchar(smi)) return(FALSE)
  res <- suppressWarnings(tryCatch(
    system2(smi, "-L", stdout = TRUE, stderr = FALSE),
    error = function(e) character()
  ))
  any(grepl("^GPU [0-9]+:", res))
}

#' Compile and load the native `brmscuda` CUDA shared libraries
#'
#' Compiles `inst/cuda/brmscuda.cu` with `nvcc` (targeting the installed GPU
#' compute capabilities) and `inst/cuda/brmscuda_bridge.c` with `R CMD SHLIB`
#' into [brmscuda_cache_dir()], then dynamically loads both into R. Subsequent
#' sessions reuse the MD5-keyed cached binaries in milliseconds without
#' invoking the compiler unless `force = TRUE` or package sources change.
#'
#' @param force Logical; force recompilation even when cached binaries exist.
#' @param quiet Logical; suppress build progress messages.
#' @return Invisibly returns a character vector of paths to the compiled kernel
#'   and R bridge shared libraries.
#' @export
brmscuda_compile <- function(force = FALSE, quiet = FALSE) {
  if (isTRUE(.BRMSCUDA_ENV$loaded) && !isTRUE(force)) {
    return(invisible(c(kernel = .BRMSCUDA_ENV$kernel_dll,
                       bridge = .BRMSCUDA_ENV$bridge_dll)))
  }

  cu_file <- system.file("cuda", "brmscuda.cu", package = "brmscuda")
  br_file <- system.file("cuda", "brmscuda_bridge.c", package = "brmscuda")
  if (!nzchar(cu_file) || !file.exists(cu_file)) {
    stop("Cannot locate inst/cuda/brmscuda.cu in installed 'brmscuda' package.", call. = FALSE)
  }

  archs <- .detect_sm_archs()
  h <- .source_hash(cu_file, br_file, archs)
  cache_dir <- brmscuda_cache_dir()
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)

  ext <- .Platform$dynlib.ext
  kernel_dll <- file.path(cache_dir, paste0("brmscuda_", h, ext))
  bridge_dll <- file.path(cache_dir, paste0("brmscuda_bridge_", h, ext))

  nvcc <- .find_nvcc()
  .ensure_cuda_path_env(nvcc)

  need_kernel <- isTRUE(force) || !file.exists(kernel_dll)
  need_bridge <- isTRUE(force) || !file.exists(bridge_dll)
  if (need_kernel) {
    if (!nzchar(nvcc)) {
      stop("CUDA compiler 'nvcc' not found. Install the NVIDIA CUDA Toolkit or set options(brmscuda.nvcc = ...).",
           call. = FALSE)
    }
    if (!quiet) {
      message("Compiling brmscuda CUDA kernels (SM archs: ", paste0("sm_", archs, collapse = ", "), ")...")
    }

    gencodes <- unlist(lapply(archs, function(a) {
      paste0("-gencode=arch=compute_", a, ",code=sm_", a)
    }))
    max_arch <- archs[length(archs)]
    gencodes <- c(gencodes, paste0("-gencode=arch=compute_", max_arch, ",code=compute_", max_arch))

    if (.Platform$OS.type == "windows") {
      vcvars <- .find_vcvars64()
      if (!nzchar(vcvars)) {
        stop("Visual Studio C++ x64 build tools (vcvars64.bat) not found; required by nvcc on Windows.",
             call. = FALSE)
      }
      cu_win <- normalizePath(cu_file, winslash = "\\", mustWork = TRUE)
      out_win <- gsub("/", "\\\\", kernel_dll)
      nvcc_win <- normalizePath(nvcc, winslash = "\\", mustWork = TRUE)
      bat_file <- tempfile("brmscuda_nvcc_", fileext = ".bat")
      on.exit(unlink(bat_file), add = TRUE)
      nvcc_cmd <- paste(
        c(shQuote(nvcc_win, type = "cmd"), "-O3", "-std=c++17", "--shared", .extra_nvcc_flags(),
          gencodes, "-Xcompiler", "\"/MD /EHsc /O2\"",
          shQuote(cu_win, type = "cmd"), "-o", shQuote(out_win, type = "cmd"), "-lcudart"),
        collapse = " "
      )
      writeLines(c(
        "@echo off",
        paste0("call ", shQuote(vcvars, type = "cmd"), " >nul"),
        "if errorlevel 1 exit /b 1",
        nvcc_cmd
      ), bat_file)
      out_log <- system2("cmd.exe", c("/c", shQuote(bat_file, type = "cmd")),
                         stdout = TRUE, stderr = TRUE)
      status <- attr(out_log, "status") %||% 0L
      if (status != 0L || !file.exists(kernel_dll)) {
        stop("nvcc compilation failed:\n", paste(out_log, collapse = "\n"), call. = FALSE)
      }
    } else {
      args <- c("-O3", "-std=c++17", "--shared", .extra_nvcc_flags(), gencodes,
                "-Xcompiler", "-fPIC", shQuote(cu_file), "-o", shQuote(kernel_dll), "-lcudart")
      out_log <- system2(nvcc, args, stdout = TRUE, stderr = TRUE)
      status <- attr(out_log, "status") %||% 0L
      if (status != 0L || !file.exists(kernel_dll)) {
        stop("nvcc compilation failed:\n", paste(out_log, collapse = "\n"), call. = FALSE)
      }
    }
  }

  if (need_bridge) {
    # Compile R .Call bridge via R CMD SHLIB in a clean temporary build dir
    tmp_bdir <- tempfile("brmscuda_shlib_")
    dir.create(tmp_bdir, recursive = TRUE)
    on.exit(unlink(tmp_bdir, recursive = TRUE), add = TRUE)
    tmp_c <- gsub("\\\\", "/", file.path(tmp_bdir, "brmscuda_bridge.c"))
    file.copy(br_file, tmp_c, overwrite = TRUE)
    bridge_fwd <- gsub("\\\\", "/", bridge_dll)
    r_exe <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "R.exe" else "R")
    sh_out <- system2(r_exe, c("CMD", "SHLIB", "-o", shQuote(bridge_fwd), shQuote(tmp_c)),
                      stdout = TRUE, stderr = TRUE)
    sh_stat <- attr(sh_out, "status") %||% 0L
    if (sh_stat != 0L || !file.exists(bridge_dll)) {
      stop("R CMD SHLIB failed for brmscuda_bridge.c:\n", paste(sh_out, collapse = "\n"), call. = FALSE)
    }
    if (!quiet) message("brmscuda compiled successfully -> ", cache_dir)
  }

  bridge_norm <- normalizePath(bridge_dll, winslash = "/", mustWork = TRUE)
  kernel_norm <- normalizePath(
    kernel_dll,
    winslash = if (.Platform$OS.type == "windows") "\\" else "/",
    mustWork = TRUE
  )

  if (isTRUE(.BRMSCUDA_ENV$loaded) && !is.null(.BRMSCUDA_ENV$bridge_dll)) {
    try(dyn.unload(.BRMSCUDA_ENV$bridge_dll), silent = TRUE)
  }
  dll_info <- dyn.load(bridge_norm)
  .BRMSCUDA_ENV$sym_load       <- getNativeSymbolInfo("C_brmscuda_load", dll_info)$address
  .BRMSCUDA_ENV$sym_run        <- getNativeSymbolInfo("C_brmscuda_run_batch", dll_info)$address
  .BRMSCUDA_ENV$sym_group_epred      <- getNativeSymbolInfo("C_brmscuda_group_epred", dll_info)$address
  .BRMSCUDA_ENV$sym_logp       <- getNativeSymbolInfo("C_brmscuda_log_prob", dll_info)$address
  .BRMSCUDA_ENV$sym_set_variant <- getNativeSymbolInfo("C_brmscuda_set_nuts_variant", dll_info)$address
  .BRMSCUDA_ENV$sym_occupancy  <- getNativeSymbolInfo("C_brmscuda_nuts_occupancy", dll_info)$address
  .BRMSCUDA_ENV$sym_set_capture <- getNativeSymbolInfo("C_brmscuda_set_state_capture", dll_info)$address
  .BRMSCUDA_ENV$sym_get_state  <- getNativeSymbolInfo("C_brmscuda_get_state", dll_info)$address
  .BRMSCUDA_ENV$sym_rhat       <- getNativeSymbolInfo("C_brmscuda_rhat", dll_info)$address
  .BRMSCUDA_ENV$sym_state_rows <- getNativeSymbolInfo("C_brmscuda_get_state_rows", dll_info)$address
  info <- do.call(".Call", list(.BRMSCUDA_ENV$sym_load, kernel_norm))

  .BRMSCUDA_ENV$loaded <- TRUE
  .BRMSCUDA_ENV$gpu_info <- info
  .BRMSCUDA_ENV$kernel_dll <- kernel_norm
  .BRMSCUDA_ENV$bridge_dll <- bridge_norm
  .BRMSCUDA_ENV$devices_df <- .parse_device_info(info)

  invisible(c(kernel = kernel_norm, bridge = bridge_norm))
}

.parse_device_info <- function(info_str) {
  lines <- strsplit(info_str %||% "", "\n", fixed = TRUE)[[1L]]
  lines <- trimws(lines)
  lines <- lines[grepl("^GPU [0-9]+:", lines)]
  if (!length(lines)) {
    return(tibble::tibble(
      device_id = integer(),
      name = character(),
      vram_mb = integer(),
      sm_arch = character(),
      sm_count = integer(),
      suggested_weight = numeric()
    ))
  }

  rows <- lapply(lines, function(ln) {
    # Format: "GPU 0: NVIDIA GeForce RTX 5060 Ti | 16283 MB | SM 12.0 (36 SMs)"
    m <- regexec("^GPU ([0-9]+): ([^|]+)\\| ([0-9]+) MB \\| SM ([0-9.]+) \\(([0-9]+) SMs\\)$", ln)
    reg <- regmatches(ln, m)[[1L]]
    if (length(reg) < 6L) return(NULL)
    sm_num <- as.numeric(reg[5L])
    sm_cnt <- as.integer(reg[6L])
    # Architectural per-SM relative throughput factor (Blackwell/Ada vs Ampere/Turing)
    arch_mult <- if (sm_num >= 12.0) 2.5 else if (sm_num >= 8.9) 1.7 else if (sm_num >= 8.0) 1.0 else 0.75
    tibble::tibble(
      device_id = as.integer(reg[2L]),
      name = trimws(reg[3L]),
      vram_mb = as.integer(reg[4L]),
      sm_arch = reg[5L],
      sm_count = sm_cnt,
      raw_group_epred = sm_cnt * arch_mult
    )
  })
  df <- do.call(rbind, Filter(Negate(is.null), rows))
  tot <- sum(df$raw_group_epred)
  df$suggested_weight <- if (tot > 0) round(df$raw_group_epred / tot, 4L) else rep(1 / nrow(df), nrow(df))
  df$raw_group_epred <- NULL
  df
}

#' Query available CUDA GPUs and suggested multi-GPU sharding weights
#'
#' Compiles and loads the `brmscuda` runtime if needed, then queries the CUDA
#' runtime API (`cudaGetDeviceProperties`) for device ordering, VRAM capacity,
#' streaming multiprocessor count, and suggested initial batch-sharding weights.
#'
#' @return A [tibble::tibble] with columns `device_id`, `name`, `vram_mb`,
#'   `sm_arch`, `sm_count`, and `suggested_weight`.
#' @export
cuda_devices <- function() {
  brmscuda_compile(quiet = TRUE)
  .BRMSCUDA_ENV$devices_df
}
