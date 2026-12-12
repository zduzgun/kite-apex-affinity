//! Dynamic CUDA Driver (`nvcuda`/`libcuda`) + cuBLAS (`cublas64_12`/`libcublas.so.12`) loader.
//! Zero build-time CUDA SDK or `nvcc` dependency; compiles with plain `cargo build --release`
//! on both Windows x86-64 and Linux x86-64.

use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::env;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;
pub type CUresult = c_int;

pub type CublasHandle = *mut c_void;
pub type CublasStatus = c_int;

pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;

pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

struct DriverFns {
    _lib: Library,
    cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cu_ctx_create: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    cu_ctx_destroy: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    cu_memcpy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cu_memcpy_dtod: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    cu_memset_d8: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    cu_module_get_function: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
}

struct CublasFns {
    _preload: Vec<Library>,
    _lib: Library,
    create: unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus,
    destroy: unsafe extern "C" fn(CublasHandle) -> CublasStatus,
    gemm_ex: unsafe extern "C" fn(
        CublasHandle,
        c_int, c_int,
        c_int, c_int, c_int,
        *const c_void,
        *const c_void, c_int, c_int,
        *const c_void, c_int, c_int,
        *const c_void,
        *mut c_void, c_int, c_int,
        c_int,
        c_int,
    ) -> CublasStatus,
    gemm_strided_batched_ex: unsafe extern "C" fn(
        CublasHandle,
        c_int, c_int,
        c_int, c_int, c_int,
        *const c_void,
        *const c_void, c_int, c_int, i64,
        *const c_void, c_int, c_int, i64,
        *const c_void,
        *mut c_void, c_int, c_int, i64,
        c_int,
        c_int,
        c_int,
    ) -> CublasStatus,
}

fn check_cu(res: CUresult, op: &str) -> Result<(), String> {
    if res == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {res} in {op}"))
    }
}

fn check_blas(res: CublasStatus, op: &str) -> Result<(), String> {
    if res == 0 {
        Ok(())
    } else {
        Err(format!("cuBLAS error {res} in {op}"))
    }
}

fn candidate_cuda_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = env::var_os("KITE_CUDA_RUNTIME_DIR") {
        let p = PathBuf::from(d);
        dirs.push(p.clone());
        dirs.push(p.join("nvidia/cublas/lib"));
        dirs.push(p.join("nvidia/cuda_runtime/lib"));
    }
    #[cfg(windows)]
    {
        if let Some(local) = env::var_os("LOCALAPPDATA") {
            dirs.push(PathBuf::from(local).join("KITE").join("runtime").join("cuda"));
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(home) = env::var_os("HOME") {
            let base = PathBuf::from(&home).join(".local/share/kite-runtime/cuda");
            dirs.push(base.join("nvidia/cublas/lib"));
            dirs.push(base.join("nvidia/cuda_runtime/lib"));
            dirs.push(base);
            let venv_nv = PathBuf::from(&home).join("kite2_wsl/boltz_venv/lib/python3.11/site-packages/nvidia/cublas/lib");
            dirs.push(venv_nv);
        }
        dirs.push(PathBuf::from("/usr/lib/wsl/lib"));
        dirs.push(PathBuf::from("/usr/local/cuda/lib64"));
    }
    dirs
}

pub struct CudaContext {
    drv: DriverFns,
    blas: CublasFns,
    ctx: CUcontext,
    pub blas_handle: CublasHandle,
    module: CUmodule,
    kernels: HashMap<String, CUfunction>,
    pub device_name: String,
    current_bytes: AtomicUsize,
    peak_bytes: AtomicUsize,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(ptx_source: &str, kernel_names: &[&str]) -> Result<Arc<Self>, String> {
        let driver_names = if cfg!(windows) {
            vec!["nvcuda.dll".to_string()]
        } else {
            vec![
                "/usr/lib/wsl/lib/libcuda.so.1".to_string(),
                "libcuda.so.1".to_string(),
                "libcuda.so".to_string(),
            ]
        };

        let drv_lib = driver_names
            .iter()
            .find_map(|n| unsafe { Library::new(n).ok() })
            .ok_or_else(|| "Could not load NVIDIA CUDA driver library (nvcuda.dll / libcuda.so.1)".to_string())?;

        let drv = unsafe {
            let cu_init = *drv_lib.get::<unsafe extern "C" fn(c_uint) -> CUresult>(b"cuInit\0").map_err(|e| e.to_string())?;
            let cu_device_get = *drv_lib.get(b"cuDeviceGet\0").map_err(|e| e.to_string())?;
            let cu_device_get_name = *drv_lib.get(b"cuDeviceGetName\0").map_err(|e| e.to_string())?;
            let cu_ctx_create = *drv_lib.get(b"cuCtxCreate_v2\0").map_err(|e| e.to_string())?;
            let cu_ctx_destroy = *drv_lib.get(b"cuCtxDestroy_v2\0").map_err(|e| e.to_string())?;
            let cu_ctx_synchronize = *drv_lib.get(b"cuCtxSynchronize\0").map_err(|e| e.to_string())?;
            let cu_mem_alloc = *drv_lib.get(b"cuMemAlloc_v2\0").map_err(|e| e.to_string())?;
            let cu_mem_free = *drv_lib.get(b"cuMemFree_v2\0").map_err(|e| e.to_string())?;
            let cu_mem_get_info = *drv_lib.get(b"cuMemGetInfo_v2\0").map_err(|e| e.to_string())?;
            let cu_memcpy_htod = *drv_lib.get(b"cuMemcpyHtoD_v2\0").map_err(|e| e.to_string())?;
            let cu_memcpy_dtoh = *drv_lib.get(b"cuMemcpyDtoH_v2\0").map_err(|e| e.to_string())?;
            let cu_memcpy_dtod = *drv_lib.get(b"cuMemcpyDtoD_v2\0").map_err(|e| e.to_string())?;
            let cu_memset_d8 = *drv_lib.get(b"cuMemsetD8_v2\0").map_err(|e| e.to_string())?;
            let cu_module_load_data = *drv_lib.get(b"cuModuleLoadData\0").map_err(|e| e.to_string())?;
            let cu_module_get_function = *drv_lib.get(b"cuModuleGetFunction\0").map_err(|e| e.to_string())?;
            let cu_launch_kernel = *drv_lib.get(b"cuLaunchKernel\0").map_err(|e| e.to_string())?;
            DriverFns {
                _lib: drv_lib,
                cu_init,
                cu_device_get,
                cu_device_get_name,
                cu_ctx_create,
                cu_ctx_destroy,
                cu_ctx_synchronize,
                cu_mem_alloc,
                cu_mem_free,
                cu_mem_get_info,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memcpy_dtod,
                cu_memset_d8,
                cu_module_load_data,
                cu_module_get_function,
                cu_launch_kernel,
            }
        };

        unsafe {
            check_cu((drv.cu_init)(0), "cuInit")?;
            let mut dev: CUdevice = 0;
            check_cu((drv.cu_device_get)(&mut dev, 0), "cuDeviceGet")?;
            let mut name_buf = [0u8; 256];
            check_cu((drv.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 256, dev), "cuDeviceGetName")?;
            let nul_pos = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
            let device_name = String::from_utf8_lossy(&name_buf[..nul_pos]).into_owned();

            let mut ctx: CUcontext = ptr::null_mut();
            check_cu((drv.cu_ctx_create)(&mut ctx, 0, dev), "cuCtxCreate_v2")?;

            // Preload cublasLt + cudart when loading from KITE runtime folder so cublas resolves symbols cleanly
            let dirs = candidate_cuda_dirs();
            let mut preload = Vec::new();
            let preload_names = if cfg!(windows) {
                vec!["cudart64_12.dll", "cublasLt64_12.dll"]
            } else {
                vec!["libcudart.so.12", "libcublasLt.so.12"]
            };
            for d in &dirs {
                for pn in &preload_names {
                    let p = d.join(pn);
                    if p.is_file() {
                        if let Ok(l) = Library::new(&p) {
                            preload.push(l);
                        }
                    }
                }
            }

            let cublas_file = if cfg!(windows) { "cublas64_12.dll" } else { "libcublas.so.12" };
            let mut cublas_candidates: Vec<PathBuf> = dirs
                .iter()
                .map(|d| d.join(cublas_file))
                .filter(|p| p.is_file())
                .collect();
            cublas_candidates.push(PathBuf::from(cublas_file));

            let blas_lib = cublas_candidates
                .iter()
                .find_map(|p| Library::new(p).ok())
                .ok_or_else(|| format!("Could not load {cublas_file}; check KITE_CUDA_RUNTIME_DIR"))?;

            let create: Symbol<unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus> =
                blas_lib.get(b"cublasCreate_v2\0").map_err(|e| e.to_string())?;
            let destroy = *blas_lib.get(b"cublasDestroy_v2\0").map_err(|e| e.to_string())?;
            let gemm_ex = *blas_lib.get(b"cublasGemmEx\0").map_err(|e| e.to_string())?;
            let gemm_strided_batched_ex = *blas_lib.get(b"cublasGemmStridedBatchedEx\0").map_err(|e| e.to_string())?;
            let create = *create;

            let mut blas_handle: CublasHandle = ptr::null_mut();
            check_blas(create(&mut blas_handle), "cublasCreate_v2")?;

            let blas = CublasFns {
                _preload: preload,
                _lib: blas_lib,
                create,
                destroy,
                gemm_ex,
                gemm_strided_batched_ex,
            };

            let ptx_c = CString::new(ptx_source).map_err(|e| e.to_string())?;
            let mut module: CUmodule = ptr::null_mut();
            check_cu((drv.cu_module_load_data)(&mut module, ptx_c.as_ptr() as *const c_void), "cuModuleLoadData")?;

            let mut kernels = HashMap::new();
            for &kname in kernel_names {
                let kc = CString::new(kname).map_err(|e| e.to_string())?;
                let mut func: CUfunction = ptr::null_mut();
                check_cu(
                    (drv.cu_module_get_function)(&mut func, module, kc.as_ptr()),
                    &format!("cuModuleGetFunction({kname})"),
                )?;
                kernels.insert(kname.to_string(), func);
            }

            Ok(Arc::new(Self {
                drv,
                blas,
                ctx,
                blas_handle,
                module,
                kernels,
                device_name,
                current_bytes: AtomicUsize::new(0),
                peak_bytes: AtomicUsize::new(0),
            }))
        }
    }

    pub fn synchronize(&self) -> Result<(), String> {
        unsafe { check_cu((self.drv.cu_ctx_synchronize)(), "cuCtxSynchronize") }
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe {
            check_cu((self.drv.cu_mem_get_info)(&mut free, &mut total), "cuMemGetInfo_v2")?;
        }
        Ok((free, total))
    }

    pub fn reset_peak_stats(&self) {
        let cur = self.current_bytes.load(Ordering::Relaxed);
        self.peak_bytes.store(cur, Ordering::Relaxed);
    }

    pub fn current_allocated_bytes(&self) -> usize {
        self.current_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_allocated_bytes(&self) -> usize {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    pub fn alloc(self: &Arc<Self>, bytes: usize) -> Result<GpuBuf, String> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            check_cu((self.drv.cu_mem_alloc)(&mut ptr, alloc_bytes), &format!("cuMemAlloc({alloc_bytes})"))?;
        }
        let prev = self.current_bytes.fetch_add(alloc_bytes, Ordering::Relaxed);
        let new_cur = prev + alloc_bytes;
        let mut cur_peak = self.peak_bytes.load(Ordering::Relaxed);
        while new_cur > cur_peak {
            match self.peak_bytes.compare_exchange_weak(cur_peak, new_cur, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur_peak = actual,
            }
        }
        Ok(GpuBuf {
            ctx: Arc::clone(self),
            ptr,
            bytes: alloc_bytes,
        })
    }

    pub fn alloc_zeroed(self: &Arc<Self>, bytes: usize) -> Result<GpuBuf, String> {
        let buf = self.alloc(bytes)?;
        self.memset_zero(&buf, bytes)?;
        Ok(buf)
    }

    pub fn upload_bytes(self: &Arc<Self>, data: &[u8]) -> Result<GpuBuf, String> {
        let buf = self.alloc(data.len())?;
        if !data.is_empty() {
            unsafe {
                check_cu(
                    (self.drv.cu_memcpy_htod)(buf.ptr, data.as_ptr() as *const c_void, data.len()),
                    "cuMemcpyHtoD",
                )?;
            }
        }
        Ok(buf)
    }

    pub fn upload_f32(self: &Arc<Self>, data: &[f32]) -> Result<GpuBuf, String> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        self.upload_bytes(bytes)
    }

    pub fn copy_htod(&self, dst: CUdeviceptr, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            check_cu(
                (self.drv.cu_memcpy_htod)(dst, data.as_ptr() as *const c_void, data.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    pub fn copy_dtod(&self, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { check_cu((self.drv.cu_memcpy_dtod)(dst, src, bytes), "cuMemcpyDtoD") }
    }

    pub fn memset_zero(&self, dst: &GpuBuf, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        unsafe { check_cu((self.drv.cu_memset_d8)(dst.ptr, 0, bytes), "cuMemsetD8") }
    }

    pub fn download_f32(&self, src: CUdeviceptr, count: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; count];
        if count > 0 {
            unsafe {
                check_cu(
                    (self.drv.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, src, count * 4),
                    "cuMemcpyDtoH",
                )?;
            }
        }
        Ok(out)
    }

    pub unsafe fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let func = *self.kernels.get(name).ok_or_else(|| format!("missing kernel {name}"))?;
        check_cu(
            (self.drv.cu_launch_kernel)(
                func,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                shared_bytes,
                ptr::null_mut(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            ),
            name,
        )
    }

    /// Row-major Linear: Y[m_rows, n_out] = X[m_rows, k_in] @ W[n_out, k_in]^T + beta * Y
    /// All pointers are BF16 (`CUDA_R_16BF`) with FP32 Tensor Core accumulation.
    pub fn linear_bf16(
        &self,
        x_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m_rows: usize,
        k_in: usize,
        n_out: usize,
        beta: f32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        unsafe {
            check_blas(
                (self.blas.gemm_ex)(
                    self.blas_handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_out as c_int,
                    m_rows as c_int,
                    k_in as c_int,
                    &alpha as *const f32 as *const c_void,
                    w_ptr as *const c_void,
                    CUDA_R_16BF,
                    k_in as c_int,
                    x_ptr as *const c_void,
                    CUDA_R_16BF,
                    k_in as c_int,
                    &beta as *const f32 as *const c_void,
                    y_ptr as *mut c_void,
                    CUDA_R_16BF,
                    n_out as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
                "linear_bf16",
            )
        }
    }

    /// Row-major Linear outputting FP32 from BF16 inputs/weights: Y_f32[m_rows, n_out] = X_bf16 @ W_bf16^T + beta * Y_f32
    pub fn linear_bf16_to_f32(
        &self,
        x_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m_rows: usize,
        k_in: usize,
        n_out: usize,
        beta: f32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        unsafe {
            check_blas(
                (self.blas.gemm_ex)(
                    self.blas_handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_out as c_int,
                    m_rows as c_int,
                    k_in as c_int,
                    &alpha as *const f32 as *const c_void,
                    w_ptr as *const c_void,
                    CUDA_R_16BF,
                    k_in as c_int,
                    x_ptr as *const c_void,
                    CUDA_R_16BF,
                    k_in as c_int,
                    &beta as *const f32 as *const c_void,
                    y_ptr as *mut c_void,
                    CUDA_R_32F,
                    n_out as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
                "linear_bf16_to_f32",
            )
        }
    }

    /// Row-major FP32 Linear: Y[m_rows, n_out] = X[m_rows, k_in] @ W[n_out, k_in]^T + beta * Y
    pub fn linear_f32(
        &self,
        x_ptr: CUdeviceptr,
        w_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m_rows: usize,
        k_in: usize,
        n_out: usize,
        beta: f32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        unsafe {
            check_blas(
                (self.blas.gemm_ex)(
                    self.blas_handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_out as c_int,
                    m_rows as c_int,
                    k_in as c_int,
                    &alpha as *const f32 as *const c_void,
                    w_ptr as *const c_void,
                    CUDA_R_32F,
                    k_in as c_int,
                    x_ptr as *const c_void,
                    CUDA_R_32F,
                    k_in as c_int,
                    &beta as *const f32 as *const c_void,
                    y_ptr as *mut c_void,
                    CUDA_R_32F,
                    n_out as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                ),
                "linear_f32",
            )
        }
    }

    /// Row-major FP32 MatMul: C[m, n] = A[m, k] @ B[k, n]
    pub fn matmul_nn_f32(
        &self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        m: usize,
        k: usize,
        n: usize,
        beta: f32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        unsafe {
            check_blas(
                (self.blas.gemm_ex)(
                    self.blas_handle,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    CUDA_R_32F,
                    n as c_int,
                    a_ptr as *const c_void,
                    CUDA_R_32F,
                    k as c_int,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    CUDA_R_32F,
                    n as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                ),
                "matmul_nn_f32",
            )
        }
    }

    /// Row-major FP32 MatMul: C[m, n] = A[k, m]^T @ B[k, n]
    pub fn matmul_tn_f32(
        &self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        m: usize,
        k: usize,
        n: usize,
        beta: f32,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        unsafe {
            check_blas(
                (self.blas.gemm_ex)(
                    self.blas_handle,
                    CUBLAS_OP_N,
                    CUBLAS_OP_T,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    CUDA_R_32F,
                    n as c_int,
                    a_ptr as *const c_void,
                    CUDA_R_32F,
                    m as c_int,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    CUDA_R_32F,
                    n as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                ),
                "matmul_tn_f32",
            )
        }
    }

    /// Strided batched FP32 MatMul: C_b[n, n] = A_b[n, n] @ B_b[n, n]^T for b in 0..batch
    pub fn batched_matmul_nt_f32(
        &self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        n: usize,
        batch: usize,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let stride = (n * n) as i64;
        unsafe {
            check_blas(
                (self.blas.gemm_strided_batched_ex)(
                    self.blas_handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as c_int,
                    n as c_int,
                    n as c_int,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    CUDA_R_32F,
                    n as c_int,
                    stride,
                    a_ptr as *const c_void,
                    CUDA_R_32F,
                    n as c_int,
                    stride,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    CUDA_R_32F,
                    n as c_int,
                    stride,
                    batch as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                ),
                "batched_matmul_nt_f32",
            )
        }
    }

    /// Strided batched BF16->BF16 NT MatMul: C_b[m, n] (BF16) = A_b[m, k] (BF16) @ B_b[n, k]^T (BF16)
    pub fn batched_matmul_nt_bf16(
        &self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        unsafe {
            check_blas(
                (self.blas.gemm_strided_batched_ex)(
                    self.blas_handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    CUDA_R_16BF,
                    k as c_int,
                    (n * k) as i64,
                    a_ptr as *const c_void,
                    CUDA_R_16BF,
                    k as c_int,
                    (m * k) as i64,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    CUDA_R_16BF,
                    n as c_int,
                    (m * n) as i64,
                    batch as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
                "batched_matmul_nt_bf16",
            )
        }
    }

    /// Strided batched BF16->FP32 NT MatMul: C_b[m, n] (FP32) = A_b[m, k] (BF16) @ B_b[n, k]^T (BF16)
    pub fn batched_matmul_nt_bf16_to_f32(
        &self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        unsafe {
            check_blas(
                (self.blas.gemm_strided_batched_ex)(
                    self.blas_handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    CUDA_R_16BF,
                    k as c_int,
                    (n * k) as i64,
                    a_ptr as *const c_void,
                    CUDA_R_16BF,
                    k as c_int,
                    (m * k) as i64,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    CUDA_R_32F,
                    n as c_int,
                    (m * n) as i64,
                    batch as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
                "batched_matmul_nt_bf16_to_f32",
            )
        }
    }

    /// Strided batched BF16 MatMul: C_b[m, n] = A_b[m, k] @ B_b[k, n] for b in 0..batch
    pub fn batched_matmul_nn_bf16(
        &self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        c_ptr: CUdeviceptr,
        m: usize,
        k: usize,
        n: usize,
        batch: usize,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        unsafe {
            check_blas(
                (self.blas.gemm_strided_batched_ex)(
                    self.blas_handle,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    CUDA_R_16BF,
                    n as c_int,
                    (k * n) as i64,
                    a_ptr as *const c_void,
                    CUDA_R_16BF,
                    k as c_int,
                    (m * k) as i64,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    CUDA_R_16BF,
                    n as c_int,
                    (m * n) as i64,
                    batch as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
                "batched_matmul_nn_bf16",
            )
        }
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.blas.destroy)(self.blas_handle);
            let _ = (self.drv.cu_ctx_destroy)(self.ctx);
        }
    }
}

pub struct GpuBuf {
    ctx: Arc<CudaContext>,
    pub ptr: CUdeviceptr,
    pub bytes: usize,
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.ctx.drv.cu_mem_free)(self.ptr);
            }
            self.ctx.current_bytes.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}
