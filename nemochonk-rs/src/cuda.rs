//! Minimal zero-overhead CUDA Driver API + NVRTC SM120 dynamic FFI layer.

#![allow(non_camel_case_types, dead_code)]

use anyhow::{anyhow, bail, Context, Result};
use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

static CUDA_CTX_POISONED: AtomicBool = AtomicBool::new(false);
static CUDA_POISON_CODE: AtomicI32 = AtomicI32::new(0);

/// Returns `true` for sticky/fatal CUDA driver errors that permanently poison the active
/// `CUcontext` (e.g. OCuLink PCIe link drop, Windows TDR GPU reset, illegal address 700,
/// launch failed 719, unknown 999, device lost 100/46). Once triggered, the process MUST
/// exit so the watchdog/tray can initialize a fresh CUDA context when the GPU returns.
#[inline]
pub fn is_fatal_cu_result(res: CUresult) -> bool {
    matches!(
        res,
        3   // CUDA_ERROR_NOT_INITIALIZED
        | 4 // CUDA_ERROR_DEINITIALIZED
        | 46 // CUDA_ERROR_DEVICES_UNAVAILABLE
        | 100 // CUDA_ERROR_NO_DEVICE
        | 201 // CUDA_ERROR_INVALID_CONTEXT
        | 214 // CUDA_ERROR_ECC_UNCORRECTABLE
        | 219 // CUDA_ERROR_SYSTEM_DRIVER_MISMATCH
        | 700 // CUDA_ERROR_ILLEGAL_ADDRESS
        | 701 // CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES
        | 702 // CUDA_ERROR_LAUNCH_TIMEOUT (Windows TDR!)
        | 704 // CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED / fatal
        | 709 // CUDA_ERROR_CONTEXT_IS_DESTROYED
        | 710 // CUDA_ERROR_ASSERT
        | 714 // CUDA_ERROR_HARDWARE_STACK_ERROR
        | 715 // CUDA_ERROR_ILLEGAL_INSTRUCTION
        | 716 // CUDA_ERROR_MISALIGNED_ADDRESS
        | 717 // CUDA_ERROR_INVALID_ADDRESS_SPACE
        | 718 // CUDA_ERROR_INVALID_PC
        | 719 // CUDA_ERROR_LAUNCH_FAILED
        | 800 // CUDA_ERROR_NOT_PERMITTED
        | 804 // CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE
        | 999 // CUDA_ERROR_UNKNOWN (common on eGPU/OCuLink disconnect)
    )
}

#[inline]
pub fn is_ctx_poisoned() -> bool {
    CUDA_CTX_POISONED.load(Ordering::Acquire)
}

#[inline]
pub fn poison_code() -> i32 {
    CUDA_POISON_CODE.load(Ordering::Acquire)
}

pub fn is_fatal_cuda_error(err: &anyhow::Error) -> bool {
    if is_ctx_poisoned() {
        return true;
    }
    let msg = format!("{:#}", err);
    if let Some(idx) = msg.find("CUDA Driver error ") {
        let rest = &msg[idx + "CUDA Driver error ".len()..];
        let code_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(code) = code_str.parse::<CUresult>() {
            if is_fatal_cu_result(code) {
                CUDA_POISON_CODE.store(code, Ordering::Release);
                CUDA_CTX_POISONED.store(true, Ordering::Release);
                return true;
            }
        }
    }
    false
}

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;

pub type nvrtcResult = c_int;
pub type nvrtcProgram = *mut c_void;

const CU_CTX_SCHED_SPIN: c_uint = 0x1;
const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 0x1;

#[inline]
fn cu_check(res: CUresult, op: &str) -> Result<()> {
    if res == 0 {
        Ok(())
    } else {
        if is_fatal_cu_result(res) {
            CUDA_POISON_CODE.store(res, Ordering::Release);
            CUDA_CTX_POISONED.store(true, Ordering::Release);
        }
        bail!("CUDA Driver error {} in {}", res, op)
    }
}

#[inline]
fn nvrtc_check(res: nvrtcResult, op: &str) -> Result<()> {
    if res == 0 {
        Ok(())
    } else {
        bail!("NVRTC error {} in {}", res, op)
    }
}

pub struct CudaDriverApi {
    _lib: Library,
    pub cu_init: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cu_device_get: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cu_ctx_create: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    pub cu_ctx_get_stream_priority_range: Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> CUresult>,
    pub cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult,
    pub cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cu_mem_alloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> CUresult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cu_memset_d8_async: unsafe extern "C" fn(CUdeviceptr, u8, usize, CUstream) -> CUresult,
    pub cu_memcpy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cu_memcpy_htod_async: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtoh_async: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_memcpy_dtod_async: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cu_stream_create: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cu_stream_create_with_priority: Option<unsafe extern "C" fn(*mut CUstream, c_uint, c_int) -> CUresult>,
    pub cu_stream_destroy: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cu_stream_wait_event: unsafe extern "C" fn(CUstream, CUevent, c_uint) -> CUresult,
    pub cu_event_create: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cu_event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cu_event_query: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_event_synchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cu_module_load_data: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cu_module_get_function: unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cu_stream_begin_capture: unsafe extern "C" fn(CUstream, c_uint) -> CUresult,
    pub cu_stream_end_capture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cu_graph_instantiate_with_flags: unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cu_graph_upload: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_launch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cu_graph_destroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cu_graph_exec_destroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
}

unsafe impl Send for CudaDriverApi {}
unsafe impl Sync for CudaDriverApi {}

impl CudaDriverApi {
    pub fn load() -> Result<Arc<Self>> {
        let lib_name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
        let lib = unsafe { Library::new(lib_name) }
            .with_context(|| format!("Failed to load CUDA driver library '{}'", lib_name))?;

        unsafe {
            macro_rules! sym {
                ($name:expr) => {{
                    let s: Symbol<*const c_void> = lib
                        .get($name)
                        .with_context(|| format!("Missing CUDA symbol {:?}", std::str::from_utf8($name)))?;
                    std::mem::transmute(*s)
                }};
            }

            macro_rules! opt_sym {
                ($name:expr) => {{
                    lib.get::<*const c_void>($name)
                        .ok()
                        .map(|s| std::mem::transmute(*s))
                }};
            }

            let api = Self {
                cu_init: sym!(b"cuInit\0"),
                cu_device_get: sym!(b"cuDeviceGet\0"),
                cu_device_get_name: sym!(b"cuDeviceGetName\0"),
                cu_device_get_attribute: sym!(b"cuDeviceGetAttribute\0"),
                cu_ctx_create: sym!(b"cuCtxCreate_v2\0"),
                cu_ctx_set_current: sym!(b"cuCtxSetCurrent\0"),
                cu_ctx_synchronize: sym!(b"cuCtxSynchronize\0"),
                cu_ctx_get_stream_priority_range: opt_sym!(b"cuCtxGetStreamPriorityRange\0"),
                cu_mem_get_info: sym!(b"cuMemGetInfo_v2\0"),
                cu_mem_alloc: sym!(b"cuMemAlloc_v2\0"),
                cu_mem_free: sym!(b"cuMemFree_v2\0"),
                cu_mem_alloc_host: sym!(b"cuMemAllocHost_v2\0"),
                cu_mem_free_host: sym!(b"cuMemFreeHost\0"),
                cu_memset_d8_async: sym!(b"cuMemsetD8Async\0"),
                cu_memcpy_htod: sym!(b"cuMemcpyHtoD_v2\0"),
                cu_memcpy_dtoh: sym!(b"cuMemcpyDtoH_v2\0"),
                cu_memcpy_htod_async: sym!(b"cuMemcpyHtoDAsync_v2\0"),
                cu_memcpy_dtoh_async: sym!(b"cuMemcpyDtoHAsync_v2\0"),
                cu_memcpy_dtod_async: sym!(b"cuMemcpyDtoDAsync_v2\0"),
                cu_stream_create: sym!(b"cuStreamCreate\0"),
                cu_stream_create_with_priority: opt_sym!(b"cuStreamCreateWithPriority\0"),
                cu_stream_destroy: sym!(b"cuStreamDestroy_v2\0"),
                cu_stream_synchronize: sym!(b"cuStreamSynchronize\0"),
                cu_stream_wait_event: sym!(b"cuStreamWaitEvent\0"),
                cu_event_create: sym!(b"cuEventCreate\0"),
                cu_event_destroy: sym!(b"cuEventDestroy_v2\0"),
                cu_event_record: sym!(b"cuEventRecord\0"),
                cu_event_query: sym!(b"cuEventQuery\0"),
                cu_event_synchronize: sym!(b"cuEventSynchronize\0"),
                cu_module_load_data: sym!(b"cuModuleLoadData\0"),
                cu_module_get_function: sym!(b"cuModuleGetFunction\0"),
                cu_launch_kernel: sym!(b"cuLaunchKernel\0"),
                cu_stream_begin_capture: sym!(b"cuStreamBeginCapture_v2\0"),
                cu_stream_end_capture: sym!(b"cuStreamEndCapture\0"),
                cu_graph_instantiate_with_flags: sym!(b"cuGraphInstantiateWithFlags\0"),
                cu_graph_upload: sym!(b"cuGraphUpload\0"),
                cu_graph_launch: sym!(b"cuGraphLaunch\0"),
                cu_graph_destroy: sym!(b"cuGraphDestroy\0"),
                cu_graph_exec_destroy: sym!(b"cuGraphExecDestroy\0"),
                _lib: lib,
            };
            Ok(Arc::new(api))
        }
    }
}

pub struct CudaContext {
    pub api: Arc<CudaDriverApi>,
    pub device: CUdevice,
    pub ctx: CUcontext,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub stream_priority: i32,
    pub compute_stream: CUstream,
    pub transfer_stream: CUstream,
    pub d2h_stream: CUstream,
    pub k: Kernels,
    module: CUmodule,
    funcs: HashMap<String, CUfunction>,
}

/// Direct cached CUfunction table — ZERO HashMap lookups per kernel launch!
#[derive(Clone, Copy)]
pub struct Kernels {
    pub mxfp8_gemv: CUfunction,
    pub mxfp8_gemm_prefill: CUfunction,
    pub mxfp4_moe_w1: CUfunction,
    pub mxfp4_moe_w2: CUfunction,
    pub reduce_10x768_rmsnorm: CUfunction,
    pub mxfp4_prefill_w1: CUfunction,
    pub mxfp4_prefill_w2: CUfunction,
    pub gdp_conv1d_decode: CUfunction,
    pub gdp_conv1d_prefill: CUfunction,
    pub gdp_step_decode: CUfunction,
    pub gdp_step_prefill: CUfunction,
    pub mqa_attn_decode: CUfunction,
    pub mqa_attn_decode_dpos: CUfunction,
    pub mqa_attn_prefill: CUfunction,
    pub mqa_attn_verify_dpos: CUfunction,
    pub wide_read_rmsnorm: CUfunction,
    pub wide_read_rmsnorm_project: CUfunction,
    pub wide_write: CUfunction,
    pub add_wide_write: CUfunction,
    pub wide_steer_add: CUfunction,
    pub rms_norm_bf16: CUfunction,
    pub router_topk32: CUfunction,
    pub router_topk16_la: CUfunction,
    pub router_topk10_batch: CUfunction,
    pub vocab_argmax_s1: CUfunction,
    pub vocab_argmax_s2: CUfunction,
    pub mtp_fuse_norm: CUfunction,
    pub rms_norm_bf16_in: CUfunction,
    pub mtp_residual_norm: CUfunction,
    pub mqa_kv_write_only: CUfunction,
    pub router_topk32_batch: CUfunction,
    pub mxfp4_verify_w1: CUfunction,
    pub mxfp4_verify_w2: CUfunction,
    pub vocab_top2_s1: CUfunction,
    pub vocab_top2_s2: CUfunction,
    pub add_bf16: CUfunction,
    pub mxfp8_gemm_tc32_l2: CUfunction,
    pub mxfp4_verify_w1_v3: CUfunction,
    pub mxfp4_verify_w2_v3: CUfunction,
    pub gdp_conv1d_verify: CUfunction,
    pub gdp_multi_step_verify: CUfunction,
    pub gdp_prefill_recur_split4: CUfunction,
    pub gdp_onorm_batch: CUfunction,
    pub mqa_attn_tiled_prefill: CUfunction,
    pub mqa_attn_tiled_dpos: CUfunction,
    pub router_topk16_la_batch_v2: CUfunction,
    pub huff_mxfp8_gemm: CUfunction,
    pub e8p_verify_w1: CUfunction,
    pub e8p_verify_w2: CUfunction,
    pub evict_mxfp4_to_q3: CUfunction,
    pub q3_verify_w1: CUfunction,
    pub q3_verify_w2: CUfunction,
    pub mqa_kv_write_ring: CUfunction,
    pub mqa_attn_tiled_ring_dpos: CUfunction,
    pub mqa_kv_append_fp8v: CUfunction,
    pub mqa_kv_move_tok: CUfunction,
    pub mqa_attn_tiled_fp8v_prefill: CUfunction,
    pub mqa_attn_tiled_fp8v_dpos: CUfunction,
    pub mqa_attn_sparse_fp8v: CUfunction,
    pub mqa_attn_sparse_fp8v_splitk: CUfunction,
    pub mqa_attn_sparse_fp8kv: CUfunction,
    pub mqa_attn_sparse_fp8kv_splitk: CUfunction,
    pub mqa_attn_sparse_splitk_reduce: CUfunction,
    pub scatter_sparse_kv: CUfunction,
    pub scatter_sparse_kv_fp8k: CUfunction,
    pub layer_norm_bf16: CUfunction,
    pub dsa_knorm_quant_fp8: CUfunction,
    pub dsa_knorm_quant_fp8_dpos: CUfunction,
    pub dsa_knorm_quant_i4: CUfunction,
    pub dsa_knorm_quant_i4_dpos: CUfunction,
    pub dsa_wproj_bf16: CUfunction,
    pub dsa_score_fp8: CUfunction,
    pub dsa_score_fp8_tiled: CUfunction,
    pub dsa_score_i4_tiled: CUfunction,
    pub dsa_topk2048: CUfunction,
    pub dsa_topk_zero: CUfunction,
    pub dsa_topk_hist1: CUfunction,
    pub dsa_topk_hist2: CUfunction,
    pub dsa_topk_compact: CUfunction,
    pub dsa_vram_cutoff: CUfunction,
    pub dsa_coarse_score_i8: CUfunction,
    pub dsa_score_fp8_blocks: CUfunction,
    pub dsa_score_i4_blocks: CUfunction,
    pub vision_patch_conv: CUfunction,
    pub vision_rope2d: CUfunction,
    pub vision_attn_full: CUfunction,
    pub vision_swiglu: CUfunction,
    pub vision_patch_merge_unfold: CUfunction,
    pub vision_gelu_tanh: CUfunction,
    pub transpose_mxfp4_w2: CUfunction,
    pub mxfp4_verify_w2_sparse: CUfunction,
    pub evict_mxfp4_to_q3q2: CUfunction,
    pub q3q2_verify_w2: CUfunction,
    pub evict_mxfp4_to_q3d28: CUfunction,
    pub q3d28_verify_w2: CUfunction,
    pub mxfp4_prefill_w1_tc16: CUfunction,
    pub q3_prefill_w1_tc16: CUfunction,
    pub mxfp4_prefill_w2_sparse16: CUfunction,
    pub q3_prefill_w2_sparse16: CUfunction,
    pub q3q2_prefill_w2_sparse16: CUfunction,
    pub q3d28_prefill_w2_sparse16: CUfunction,
    pub gdp_prefill_prep: CUfunction,
    pub gdp_prefill_scan8: CUfunction,
    pub bf16_to_f16_scaled: CUfunction,
    pub mxfp8_nosync_m1: CUfunction,
    pub mxfp8_nosync_m4: CUfunction,
    pub mxfp8_nosync: CUfunction,
    pub e3flip_nosync_m1: CUfunction,
    pub e3flip_nosync_m4: CUfunction,
    pub e3flip_nosync: CUfunction,
    pub e3flip_decomp_strip: CUfunction,
    pub mxfp8_gemm_tc32_strip: CUfunction,
    pub mxfp8_gemm_prefill_strip: CUfunction,
    pub wide_read_f32: CUfunction,
    pub wide_read_rmsnorm_caet: CUfunction,
    pub caet_router_bias: CUfunction,
    pub router_topk10_batch_caet: CUfunction,
    pub router_topk32_batch_caet: CUfunction,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(device_idx: i32, kernel_cu_src: &str, cache_dir: &Path) -> Result<Arc<Self>> {
        CUDA_CTX_POISONED.store(false, Ordering::Release);
        CUDA_POISON_CODE.store(0, Ordering::Release);
        let api = CudaDriverApi::load()?;
        unsafe {
            cu_check((api.cu_init)(0), "cuInit")?;
            let mut device: CUdevice = 0;
            cu_check((api.cu_device_get)(&mut device, device_idx), "cuDeviceGet")?;

            let mut name_buf = [0i8; 256];
            cu_check(
                (api.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as c_int, device),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();

            let mut cc_major: c_int = 0;
            let mut cc_minor: c_int = 0;
            cu_check((api.cu_device_get_attribute)(&mut cc_major, 75, device), "cc_major")?;
            cu_check((api.cu_device_get_attribute)(&mut cc_minor, 76, device), "cc_minor")?;

            let mut ctx: CUcontext = std::ptr::null_mut();
            cu_check((api.cu_ctx_create)(&mut ctx, CU_CTX_SCHED_SPIN, device), "cuCtxCreate")?;

            let mut stream_priority: c_int = 0;
            let mut compute_stream: CUstream = std::ptr::null_mut();
            let mut transfer_stream: CUstream = std::ptr::null_mut();
            let mut d2h_stream: CUstream = std::ptr::null_mut();
            let mut used_high_prio = false;
            if let (Some(get_range), Some(create_prio)) = (
                api.cu_ctx_get_stream_priority_range,
                api.cu_stream_create_with_priority,
            ) {
                let mut least: c_int = 0;
                let mut greatest: c_int = 0;
                if get_range(&mut least, &mut greatest) == 0 && greatest < least {
                    if create_prio(&mut compute_stream, CU_STREAM_NON_BLOCKING, greatest) == 0
                        && create_prio(&mut transfer_stream, CU_STREAM_NON_BLOCKING, greatest) == 0
                        && create_prio(&mut d2h_stream, CU_STREAM_NON_BLOCKING, greatest) == 0
                    {
                        stream_priority = greatest;
                        used_high_prio = true;
                    }
                }
            }
            if !used_high_prio {
                cu_check((api.cu_stream_create)(&mut compute_stream, CU_STREAM_NON_BLOCKING), "compute_stream")?;
                cu_check((api.cu_stream_create)(&mut transfer_stream, CU_STREAM_NON_BLOCKING), "transfer_stream")?;
                cu_check((api.cu_stream_create)(&mut d2h_stream, CU_STREAM_NON_BLOCKING), "d2h_stream")?;
            }

            let ptx_or_cubin = compile_or_load_kernels(kernel_cu_src, cc_major, cc_minor, cache_dir)?;
            let mut module: CUmodule = std::ptr::null_mut();
            cu_check(
                (api.cu_module_load_data)(&mut module, ptx_or_cubin.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;

            let kernel_names = [
                "mxfp8_gemv_sm120",
                "mxfp8_gemm_prefill_sm120",
                "mxfp4_moe_w1_relu2_sm120",
                "mxfp4_moe_w2_reduce_sm120",
                "reduce_10x768_rmsnorm_sm120",
                "mxfp4_prefill_expert_w1_sm120",
                "mxfp4_prefill_expert_w2_sm120",
                "gdp_conv1d_silu_decode_sm120",
                "gdp_conv1d_silu_prefill_sm120",
                "gdp_full_step_decode_sm120",
                "gdp_prefill_step_sm120",
                "mqa_attn_decode_sm120",
                "mqa_attn_decode_dpos_sm120",
                "mqa_attn_prefill_sm120",
                "mqa_attn_verify_dpos_sm120",
                "wide_read_rmsnorm_sm120",
                "wide_read_rmsnorm_project_sm120",
                "wide_write_sm120",
                "add_wide_write_sm120",
                "wide_steer_add_sm120",
                "rms_norm_bf16_sm120",
                "add_bf16_sm120",
                "router_topk32_sm120",
                "router_topk16_la_sm120",
                "router_topk10_batch_sm120",
                "vocab_argmax_stage1_sm120",
                "vocab_argmax_stage2_sm120",
                "mtp_fuse_norm_sm120",
                "rms_norm_bf16_in_sm120",
                "mtp_residual_norm_sm120",
                "mqa_kv_write_only_sm120",
                "router_topk32_batch_sm120",
                "mxfp4_verify_w1_sm120",
                "mxfp4_verify_w2_sm120",
                "vocab_top2_stage1_sm120",
                "vocab_top2_stage2_sm120",
                "mxfp8_gemm_tc32_l2_sm120",
                "mxfp4_verify_w1_v3_8t_sm120",
                "mxfp4_verify_w2_v3_sm120",
                "gdp_conv1d_verify_sm120",
                "gdp_multi_step_verify_sm120",
                "gdp_prefill_recur_split4_sm120",
                "gdp_onorm_batch_sm120",
                "mqa_attn_tiled_prefill_sm120",
                "mqa_attn_tiled_dpos_sm120",
                "router_topk16_la_batch_v2_sm120",
                "huff_mxfp8_gemm_sm120",
                "e8p_verify_w1_sm120",
                "e8p_verify_w2_sm120",
                "evict_mxfp4_to_q3_h32_g128_sm120",
                "q3_verify_w1_sm120",
                "q3_verify_w2_sm120",
                "mqa_kv_write_ring_sm120",
                "mqa_attn_tiled_ring_dpos_sm120",
                "mqa_kv_append_fp8v_sm120",
                "mqa_kv_move_tok_sm120",
                "mqa_attn_tiled_fp8v_prefill_sm120",
                "mqa_attn_tiled_fp8v_dpos_sm120",
                "mqa_attn_sparse_fp8v_sm120",
                "mqa_attn_sparse_fp8v_splitk_sm120",
                "mqa_attn_sparse_fp8kv_sm120",
                "mqa_attn_sparse_fp8kv_splitk_sm120",
                "mqa_attn_sparse_splitk_reduce_sm120",
                "scatter_sparse_kv_sm120",
                "scatter_sparse_kv_fp8k_sm120",
                "layer_norm_bf16_sm120",
                "dsa_knorm_quant_fp8_sm120",
                "dsa_knorm_quant_fp8_dpos_sm120",
                "dsa_knorm_quant_i4_sm120",
                "dsa_knorm_quant_i4_dpos_sm120",
                "dsa_wproj_bf16_sm120",
                "dsa_score_fp8_sm120",
                "dsa_score_fp8_tiled_sm120",
                "dsa_score_i4_tiled_sm120",
                "dsa_topk2048_sm120",
                "dsa_topk_zero_sm120",
                "dsa_topk_hist1_sm120",
                "dsa_topk_hist2_sm120",
                "dsa_topk_compact_sm120",
                "dsa_vram_cutoff_sm120",
                "dsa_coarse_score_i8_sm120",
                "dsa_score_fp8_blocks_sm120",
                "dsa_score_i4_blocks_sm120",
                "vision_patch_conv_sm120",
                "vision_rope2d_sm120",
                "vision_attn_full_sm120",
                "vision_swiglu_sm120",
                "vision_patch_merge_unfold_sm120",
                "vision_gelu_tanh_sm120",
                "transpose_mxfp4_w2_sm120",
                "mxfp4_verify_w2_sparse_sm120",
                "evict_mxfp4_to_q3q2_sm120",
                "q3q2_verify_w2_sm120",
                "evict_mxfp4_to_q3d28_sm120",
                "q3d28_verify_w2_sm120",
                "mxfp4_prefill_w1_tc16_sm120",
                "q3_prefill_w1_tc16_sm120",
                "mxfp4_prefill_w2_sparse16_sm120",
                "q3_prefill_w2_sparse16_sm120",
                "q3q2_prefill_w2_sparse16_sm120",
                "q3d28_prefill_w2_sparse16_sm120",
                "gdp_prefill_prep_sm120",
                "gdp_prefill_scan8_sm120",
                "bf16_to_f16_scaled_sm120",
                "mxfp8_nosync_m1_sm120",
                "mxfp8_nosync_m4_sm120",
                "mxfp8_nosync_sm120",
                "e3flip_nosync_m1_sm120",
                "e3flip_nosync_m4_sm120",
                "e3flip_nosync_sm120",
                "e3flip_decomp_strip_sm120",
                "mxfp8_gemm_tc32_strip_sm120",
                "mxfp8_gemm_prefill_strip_sm120",
                "wide_read_f32_sm120",
                "wide_read_rmsnorm_caet_sm120",
                "caet_router_bias_sm120",
                "router_topk10_batch_caet_sm120",
                "router_topk32_batch_caet_sm120",
            ];

            let mut funcs = HashMap::new();
            for name in kernel_names {
                let cname = CString::new(name)?;
                let mut f: CUfunction = std::ptr::null_mut();
                cu_check(
                    (api.cu_module_get_function)(&mut f, module, cname.as_ptr()),
                    &format!("cuModuleGetFunction({})", name),
                )?;
                funcs.insert(name.to_string(), f);
            }

            let k = Kernels {
                mxfp8_gemv: funcs["mxfp8_gemv_sm120"],
                mxfp8_gemm_prefill: funcs["mxfp8_gemm_prefill_sm120"],
                mxfp4_moe_w1: funcs["mxfp4_moe_w1_relu2_sm120"],
                mxfp4_moe_w2: funcs["mxfp4_moe_w2_reduce_sm120"],
                reduce_10x768_rmsnorm: funcs["reduce_10x768_rmsnorm_sm120"],
                mxfp4_prefill_w1: funcs["mxfp4_prefill_expert_w1_sm120"],
                mxfp4_prefill_w2: funcs["mxfp4_prefill_expert_w2_sm120"],
                gdp_conv1d_decode: funcs["gdp_conv1d_silu_decode_sm120"],
                gdp_conv1d_prefill: funcs["gdp_conv1d_silu_prefill_sm120"],
                gdp_step_decode: funcs["gdp_full_step_decode_sm120"],
                gdp_step_prefill: funcs["gdp_prefill_step_sm120"],
                mqa_attn_decode: funcs["mqa_attn_decode_sm120"],
                mqa_attn_decode_dpos: funcs["mqa_attn_decode_dpos_sm120"],
                mqa_attn_prefill: funcs["mqa_attn_prefill_sm120"],
                mqa_attn_verify_dpos: funcs["mqa_attn_verify_dpos_sm120"],
                wide_read_rmsnorm: funcs["wide_read_rmsnorm_sm120"],
                wide_read_rmsnorm_project: funcs["wide_read_rmsnorm_project_sm120"],
                wide_write: funcs["wide_write_sm120"],
                add_wide_write: funcs["add_wide_write_sm120"],
                wide_steer_add: funcs["wide_steer_add_sm120"],
                rms_norm_bf16: funcs["rms_norm_bf16_sm120"],
                router_topk32: funcs["router_topk32_sm120"],
                router_topk16_la: funcs["router_topk16_la_sm120"],
                router_topk10_batch: funcs["router_topk10_batch_sm120"],
                vocab_argmax_s1: funcs["vocab_argmax_stage1_sm120"],
                vocab_argmax_s2: funcs["vocab_argmax_stage2_sm120"],
                mtp_fuse_norm: funcs["mtp_fuse_norm_sm120"],
                rms_norm_bf16_in: funcs["rms_norm_bf16_in_sm120"],
                mtp_residual_norm: funcs["mtp_residual_norm_sm120"],
                mqa_kv_write_only: funcs["mqa_kv_write_only_sm120"],
                router_topk32_batch: funcs["router_topk32_batch_sm120"],
                mxfp4_verify_w1: funcs["mxfp4_verify_w1_sm120"],
                mxfp4_verify_w2: funcs["mxfp4_verify_w2_sm120"],
                vocab_top2_s1: funcs["vocab_top2_stage1_sm120"],
                vocab_top2_s2: funcs["vocab_top2_stage2_sm120"],
                add_bf16: funcs["add_bf16_sm120"],
                mxfp8_gemm_tc32_l2: funcs["mxfp8_gemm_tc32_l2_sm120"],
                mxfp4_verify_w1_v3: funcs["mxfp4_verify_w1_v3_8t_sm120"],
                mxfp4_verify_w2_v3: funcs["mxfp4_verify_w2_v3_sm120"],
                gdp_conv1d_verify: funcs["gdp_conv1d_verify_sm120"],
                gdp_multi_step_verify: funcs["gdp_multi_step_verify_sm120"],
                gdp_prefill_recur_split4: funcs["gdp_prefill_recur_split4_sm120"],
                gdp_onorm_batch: funcs["gdp_onorm_batch_sm120"],
                mqa_attn_tiled_prefill: funcs["mqa_attn_tiled_prefill_sm120"],
                mqa_attn_tiled_dpos: funcs["mqa_attn_tiled_dpos_sm120"],
                router_topk16_la_batch_v2: funcs["router_topk16_la_batch_v2_sm120"],
                huff_mxfp8_gemm: funcs["huff_mxfp8_gemm_sm120"],
                e8p_verify_w1: funcs["e8p_verify_w1_sm120"],
                e8p_verify_w2: funcs["e8p_verify_w2_sm120"],
                evict_mxfp4_to_q3: funcs["evict_mxfp4_to_q3_h32_g128_sm120"],
                q3_verify_w1: funcs["q3_verify_w1_sm120"],
                q3_verify_w2: funcs["q3_verify_w2_sm120"],
                mqa_kv_write_ring: funcs["mqa_kv_write_ring_sm120"],
                mqa_attn_tiled_ring_dpos: funcs["mqa_attn_tiled_ring_dpos_sm120"],
                mqa_kv_append_fp8v: funcs["mqa_kv_append_fp8v_sm120"],
                mqa_kv_move_tok: funcs["mqa_kv_move_tok_sm120"],
                mqa_attn_tiled_fp8v_prefill: funcs["mqa_attn_tiled_fp8v_prefill_sm120"],
                mqa_attn_tiled_fp8v_dpos: funcs["mqa_attn_tiled_fp8v_dpos_sm120"],
                mqa_attn_sparse_fp8v: funcs["mqa_attn_sparse_fp8v_sm120"],
                mqa_attn_sparse_fp8v_splitk: funcs["mqa_attn_sparse_fp8v_splitk_sm120"],
                mqa_attn_sparse_fp8kv: funcs["mqa_attn_sparse_fp8kv_sm120"],
                mqa_attn_sparse_fp8kv_splitk: funcs["mqa_attn_sparse_fp8kv_splitk_sm120"],
                mqa_attn_sparse_splitk_reduce: funcs["mqa_attn_sparse_splitk_reduce_sm120"],
                scatter_sparse_kv: funcs["scatter_sparse_kv_sm120"],
                scatter_sparse_kv_fp8k: funcs["scatter_sparse_kv_fp8k_sm120"],
                layer_norm_bf16: funcs["layer_norm_bf16_sm120"],
                dsa_knorm_quant_fp8: funcs["dsa_knorm_quant_fp8_sm120"],
                dsa_knorm_quant_fp8_dpos: funcs["dsa_knorm_quant_fp8_dpos_sm120"],
                dsa_knorm_quant_i4: funcs["dsa_knorm_quant_i4_sm120"],
                dsa_knorm_quant_i4_dpos: funcs["dsa_knorm_quant_i4_dpos_sm120"],
                dsa_wproj_bf16: funcs["dsa_wproj_bf16_sm120"],
                dsa_score_fp8: funcs["dsa_score_fp8_sm120"],
                dsa_score_fp8_tiled: funcs["dsa_score_fp8_tiled_sm120"],
                dsa_score_i4_tiled: funcs["dsa_score_i4_tiled_sm120"],
                dsa_topk2048: funcs["dsa_topk2048_sm120"],
                dsa_topk_zero: funcs["dsa_topk_zero_sm120"],
                dsa_topk_hist1: funcs["dsa_topk_hist1_sm120"],
                dsa_topk_hist2: funcs["dsa_topk_hist2_sm120"],
                dsa_topk_compact: funcs["dsa_topk_compact_sm120"],
                dsa_vram_cutoff: funcs["dsa_vram_cutoff_sm120"],
                dsa_coarse_score_i8: funcs["dsa_coarse_score_i8_sm120"],
                dsa_score_fp8_blocks: funcs["dsa_score_fp8_blocks_sm120"],
                dsa_score_i4_blocks: funcs["dsa_score_i4_blocks_sm120"],
                vision_patch_conv: funcs["vision_patch_conv_sm120"],
                vision_rope2d: funcs["vision_rope2d_sm120"],
                vision_attn_full: funcs["vision_attn_full_sm120"],
                vision_swiglu: funcs["vision_swiglu_sm120"],
                vision_patch_merge_unfold: funcs["vision_patch_merge_unfold_sm120"],
                vision_gelu_tanh: funcs["vision_gelu_tanh_sm120"],
                transpose_mxfp4_w2: funcs["transpose_mxfp4_w2_sm120"],
                mxfp4_verify_w2_sparse: funcs["mxfp4_verify_w2_sparse_sm120"],
                evict_mxfp4_to_q3q2: funcs["evict_mxfp4_to_q3q2_sm120"],
                q3q2_verify_w2: funcs["q3q2_verify_w2_sm120"],
                evict_mxfp4_to_q3d28: funcs["evict_mxfp4_to_q3d28_sm120"],
                q3d28_verify_w2: funcs["q3d28_verify_w2_sm120"],
                mxfp4_prefill_w1_tc16: funcs["mxfp4_prefill_w1_tc16_sm120"],
                q3_prefill_w1_tc16: funcs["q3_prefill_w1_tc16_sm120"],
                mxfp4_prefill_w2_sparse16: funcs["mxfp4_prefill_w2_sparse16_sm120"],
                q3_prefill_w2_sparse16: funcs["q3_prefill_w2_sparse16_sm120"],
                q3q2_prefill_w2_sparse16: funcs["q3q2_prefill_w2_sparse16_sm120"],
                q3d28_prefill_w2_sparse16: funcs["q3d28_prefill_w2_sparse16_sm120"],
                gdp_prefill_prep: funcs["gdp_prefill_prep_sm120"],
                gdp_prefill_scan8: funcs["gdp_prefill_scan8_sm120"],
                bf16_to_f16_scaled: funcs["bf16_to_f16_scaled_sm120"],
                mxfp8_nosync_m1: funcs["mxfp8_nosync_m1_sm120"],
                mxfp8_nosync_m4: funcs["mxfp8_nosync_m4_sm120"],
                mxfp8_nosync: funcs["mxfp8_nosync_sm120"],
                e3flip_nosync_m1: funcs["e3flip_nosync_m1_sm120"],
                e3flip_nosync_m4: funcs["e3flip_nosync_m4_sm120"],
                e3flip_nosync: funcs["e3flip_nosync_sm120"],
                e3flip_decomp_strip: funcs["e3flip_decomp_strip_sm120"],
                mxfp8_gemm_tc32_strip: funcs["mxfp8_gemm_tc32_strip_sm120"],
                mxfp8_gemm_prefill_strip: funcs["mxfp8_gemm_prefill_strip_sm120"],
                wide_read_f32: funcs["wide_read_f32_sm120"],
                wide_read_rmsnorm_caet: funcs["wide_read_rmsnorm_caet_sm120"],
                caet_router_bias: funcs["caet_router_bias_sm120"],
                router_topk10_batch_caet: funcs["router_topk10_batch_caet_sm120"],
                router_topk32_batch_caet: funcs["router_topk32_batch_caet_sm120"],
            };

            Ok(Arc::new(Self {
                api,
                device,
                ctx,
                device_name,
                cc_major,
                cc_minor,
                stream_priority,
                compute_stream,
                transfer_stream,
                d2h_stream,
                k,
                module,
                funcs,
            }))
        }
    }

    #[inline]
    pub fn func(&self, name: &str) -> CUfunction {
        *self.funcs.get(name).unwrap_or_else(|| panic!("Unknown CUDA kernel: {}", name))
    }

    pub fn set_current(&self) -> Result<()> {
        unsafe { cu_check((self.api.cu_ctx_set_current)(self.ctx), "cuCtxSetCurrent") }
    }

    pub fn mem_get_info(&self) -> Result<(usize, usize)> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        unsafe {
            cu_check((self.api.cu_mem_get_info)(&mut free, &mut total), "cuMemGetInfo")?;
        }
        Ok((free, total))
    }

    pub fn sync_compute(&self) -> Result<()> {
        unsafe { cu_check((self.api.cu_stream_synchronize)(self.compute_stream), "sync_compute") }
    }

    pub fn sync_transfer(&self) -> Result<()> {
        unsafe { cu_check((self.api.cu_stream_synchronize)(self.transfer_stream), "sync_transfer") }
    }

    pub fn sync_d2h(&self) -> Result<()> {
        unsafe { cu_check((self.api.cu_stream_synchronize)(self.d2h_stream), "sync_d2h") }
    }

    pub fn alloc(&self, bytes: usize) -> Result<DeviceBuf> {
        let n = bytes.max(16);
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            cu_check((self.api.cu_mem_alloc)(&mut ptr, n), "cuMemAlloc")?;
        }
        Ok(DeviceBuf {
            api: self.api.clone(),
            ptr,
            len: n,
        })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<DeviceBuf> {
        let buf = self.alloc(bytes)?;
        buf.zero_async(self.compute_stream)?;
        Ok(buf)
    }

    pub fn alloc_pinned(&self, bytes: usize) -> Result<PinnedBuf> {
        let n = bytes.max(16);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            cu_check((self.api.cu_mem_alloc_host)(&mut ptr, n), "cuMemAllocHost")?;
        }
        Ok(PinnedBuf {
            api: self.api.clone(),
            ptr: ptr as *mut u8,
            len: n,
        })
    }

    pub fn create_event(&self) -> Result<CudaEvent> {
        let mut ev: CUevent = std::ptr::null_mut();
        unsafe {
            cu_check((self.api.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING), "cuEventCreate")?;
        }
        Ok(CudaEvent {
            api: self.api.clone(),
            ev,
        })
    }

    #[inline]
    pub unsafe fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        cu_check(
            (self.api.cu_launch_kernel)(
                func,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ),
            "cuLaunchKernel",
        )
    }

    /// Capture a thread-local CUDA Graph on `stream` (isolated from background transfer_stream H2D!),
    /// instantiate it, pre-upload it to the GPU, and return an RAII `CudaGraphExec`.
    /// Note: capture records without executing — caller should invoke `.launch(stream)` immediately!
    pub fn capture_graph<F>(&self, stream: CUstream, record_fn: F) -> Result<CudaGraphExec>
    where
        F: FnOnce() -> Result<()>,
    {
        unsafe {
            cu_check(
                (self.api.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture_v2",
            )?;
            let res = record_fn();
            let mut graph: CUgraph = std::ptr::null_mut();
            let end_rc = (self.api.cu_stream_end_capture)(stream, &mut graph);
            if let Err(e) = res {
                if !graph.is_null() {
                    let _ = (self.api.cu_graph_destroy)(graph);
                }
                return Err(e);
            }
            cu_check(end_rc, "cuStreamEndCapture")?;

            let mut exec: CUgraphExec = std::ptr::null_mut();
            let inst_rc = (self.api.cu_graph_instantiate_with_flags)(&mut exec, graph, 0);
            let _ = (self.api.cu_graph_destroy)(graph);
            cu_check(inst_rc, "cuGraphInstantiateWithFlags")?;

            // Pre-upload graph nodes to device memory so first launch has zero upload stall
            let _ = (self.api.cu_graph_upload)(exec, stream);

            Ok(CudaGraphExec {
                api: self.api.clone(),
                exec,
            })
        }
    }
}

pub struct CudaGraphExec {
    api: Arc<CudaDriverApi>,
    exec: CUgraphExec,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    #[inline]
    pub fn launch(&self, stream: CUstream) -> Result<()> {
        unsafe { cu_check((self.api.cu_graph_launch)(self.exec, stream), "cuGraphLaunch") }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.api.cu_graph_exec_destroy)(self.exec);
            }
        }
    }
}

pub struct DeviceBuf {
    api: Arc<CudaDriverApi>,
    pub ptr: CUdeviceptr,
    pub len: usize,
}

unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

impl DeviceBuf {
    pub fn empty(ctx: &CudaContext) -> Self {
        Self {
            api: ctx.api.clone(),
            ptr: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn byte_ptr(&self, offset: usize) -> CUdeviceptr {
        self.ptr + offset as u64
    }

    pub fn zero_async(&self, stream: CUstream) -> Result<()> {
        unsafe { cu_check((self.api.cu_memset_d8_async)(self.ptr, 0, self.len, stream), "cuMemsetD8Async") }
    }

    pub fn copy_from_host(&self, data: &[u8]) -> Result<()> {
        debug_assert!(data.len() <= self.len);
        unsafe {
            cu_check(
                (self.api.cu_memcpy_htod)(self.ptr, data.as_ptr() as *const c_void, data.len()),
                "cuMemcpyHtoD",
            )?;
            // On WDDM/Blackwell, cuMemcpyHtoD stages buffers even >64KB (256KB-1MB+) into
            // stream 0 pinned staging and returns early to CPU. Always sync stream 0 so
            // CU_STREAM_NON_BLOCKING (`compute_stream`, `transfer_stream`) never races!
            cu_check((self.api.cu_stream_synchronize)(std::ptr::null_mut()), "cuStreamSynchronize(0)")?;
            Ok(())
        }
    }

    pub fn copy_from_host_at(&self, dst_offset: usize, data: &[u8]) -> Result<()> {
        debug_assert!(dst_offset + data.len() <= self.len);
        unsafe {
            cu_check(
                (self.api.cu_memcpy_htod)(
                    self.ptr + dst_offset as u64,
                    data.as_ptr() as *const c_void,
                    data.len(),
                ),
                "cuMemcpyHtoD_at",
            )?;
            cu_check((self.api.cu_stream_synchronize)(std::ptr::null_mut()), "cuStreamSynchronize(0)")?;
            Ok(())
        }
    }

    pub fn copy_from_host_async_at(&self, dst_offset: usize, src: *const u8, bytes: usize, stream: CUstream) -> Result<()> {
        unsafe {
            cu_check(
                (self.api.cu_memcpy_htod_async)(self.ptr + dst_offset as u64, src as *const c_void, bytes, stream),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    pub fn copy_to_host_async_at(&self, src_offset: usize, dst: *mut u8, bytes: usize, stream: CUstream) -> Result<()> {
        unsafe {
            cu_check(
                (self.api.cu_memcpy_dtoh_async)(dst as *mut c_void, self.ptr + src_offset as u64, bytes, stream),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        debug_assert!(dst.len() <= self.len);
        unsafe {
            cu_check(
                (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()),
                "cuMemcpyDtoH",
            )
        }
    }

    pub fn copy_to_host_at(&self, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        debug_assert!(src_offset + dst.len() <= self.len);
        unsafe {
            cu_check(
                (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, self.ptr + src_offset as u64, dst.len()),
                "cuMemcpyDtoH_at",
            )
        }
    }

    pub fn copy_dtod_async(&self, dst_offset: usize, src_ptr: CUdeviceptr, bytes: usize, stream: CUstream) -> Result<()> {
        unsafe {
            cu_check(
                (self.api.cu_memcpy_dtod_async)(self.ptr + dst_offset as u64, src_ptr, bytes, stream),
                "cuMemcpyDtoDAsync",
            )
        }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.api.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

pub struct PinnedBuf {
    api: Arc<CudaDriverApi>,
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.cu_mem_free_host)(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct CudaEvent {
    api: Arc<CudaDriverApi>,
    pub ev: CUevent,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn record(&self, stream: CUstream) -> Result<()> {
        unsafe { cu_check((self.api.cu_event_record)(self.ev, stream), "cuEventRecord") }
    }

    pub fn query_done(&self) -> bool {
        unsafe { (self.api.cu_event_query)(self.ev) == 0 }
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe { cu_check((self.api.cu_event_synchronize)(self.ev), "cuEventSynchronize") }
    }

    pub fn stream_wait(&self, stream: CUstream) -> Result<()> {
        unsafe { cu_check((self.api.cu_stream_wait_event)(stream, self.ev, 0), "cuStreamWaitEvent") }
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.ev.is_null() {
            unsafe {
                let _ = (self.api.cu_event_destroy)(self.ev);
            }
            self.ev = std::ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// NVRTC Runtime Compilation + On-Disk Cubin/PTX Cache
// ---------------------------------------------------------------------------
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn find_nvrtc_lib() -> Result<Library> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("nvrtc64_130_0.dll"));
            candidates.push(dir.join("nvrtc64_120_0.dll"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(".venv").join("Lib").join("site-packages").join("torch").join("lib").join("nvrtc64_130_0.dll"));
        candidates.push(cwd.join("..").join(".venv").join("Lib").join("site-packages").join("torch").join("lib").join("nvrtc64_130_0.dll"));
    }
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        candidates.push(PathBuf::from(&cuda_path).join("bin").join("nvrtc64_130_0.dll"));
        candidates.push(PathBuf::from(&cuda_path).join("bin").join("nvrtc64_120_0.dll"));
    }
    candidates.push(PathBuf::from("nvrtc64_130_0.dll"));
    candidates.push(PathBuf::from("nvrtc64_120_0.dll"));

    for p in &candidates {
        if p.exists() {
            #[cfg(windows)]
            if let Some(dir) = p.parent() {
                use std::os::windows::ffi::OsStrExt;
                #[link(name = "kernel32")]
                extern "system" {
                    fn SetDllDirectoryW(lpPathName: *const u16) -> i32;
                }
                let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
                unsafe { SetDllDirectoryW(wide.as_ptr()); }
            }
        }
        if let Ok(lib) = unsafe { Library::new(p) } {
            return Ok(lib);
        }
    }
    bail!(
        "Could not locate nvrtc64_130_0.dll (searched {:?}). Ensure .venv/Lib/site-packages/torch/lib or CUDA bin is available.",
        candidates
    )
}

fn compile_or_load_kernels(src: &str, cc_major: i32, cc_minor: i32, cache_dir: &Path) -> Result<Vec<u8>> {
    std::fs::create_dir_all(cache_dir)?;
    let arch = if cc_major >= 10 {
        format!("sm_{}{}a", cc_major, cc_minor)
    } else {
        format!("sm_{}{}", cc_major, cc_minor)
    };
    let hash = fnv1a_64(src.as_bytes());
    let cache_path = cache_dir.join(format!("sm120_kernels_{}_{:016x}.cubin", arch, hash));
    if let Ok(bytes) = std::fs::read(&cache_path) {
        if !bytes.is_empty() {
            return Ok(bytes);
        }
    }

    let lib = find_nvrtc_lib()?;
    unsafe {
        let create: Symbol<unsafe extern "C" fn(*mut nvrtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> nvrtcResult> =
            lib.get(b"nvrtcCreateProgram\0")?;
        let compile: Symbol<unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult> =
            lib.get(b"nvrtcCompileProgram\0")?;
        let get_log_size: Symbol<unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult> =
            lib.get(b"nvrtcGetProgramLogSize\0")?;
        let get_log: Symbol<unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult> =
            lib.get(b"nvrtcGetProgramLog\0")?;
        let get_cubin_size: Symbol<unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult> =
            lib.get(b"nvrtcGetCUBINSize\0")?;
        let get_cubin: Symbol<unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult> =
            lib.get(b"nvrtcGetCUBIN\0")?;
        let destroy: Symbol<unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult> =
            lib.get(b"nvrtcDestroyProgram\0")?;

        let c_src = CString::new(src)?;
        let c_name = CString::new("sm120_kernels.cu")?;
        let mut prog: nvrtcProgram = std::ptr::null_mut();
        nvrtc_check(
            create(&mut prog, c_src.as_ptr(), c_name.as_ptr(), 0, std::ptr::null(), std::ptr::null()),
            "nvrtcCreateProgram",
        )?;

        let opt_arch = CString::new(format!("--gpu-architecture={}", arch))?;
        let opt_fast = CString::new("--use_fast_math")?;
        let opt_std = CString::new("--std=c++17")?;
        let opts = [opt_arch.as_ptr(), opt_fast.as_ptr(), opt_std.as_ptr()];

        let rc = compile(prog, opts.len() as c_int, opts.as_ptr());
        let mut log_sz: usize = 0;
        let _ = get_log_size(prog, &mut log_sz);
        if log_sz > 1 {
            let mut log_buf = vec![0u8; log_sz];
            let _ = get_log(prog, log_buf.as_mut_ptr() as *mut c_char);
            let log_str = CStr::from_bytes_until_nul(&log_buf)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default();
            if rc != 0 {
                let _ = destroy(&mut prog);
                return Err(anyhow!("NVRTC compile failed ({}):\n{}", rc, log_str));
            }
        }
        nvrtc_check(rc, "nvrtcCompileProgram")?;

        let mut cubin_sz: usize = 0;
        nvrtc_check(get_cubin_size(prog, &mut cubin_sz), "nvrtcGetCUBINSize")?;
        let mut cubin = vec![0u8; cubin_sz];
        nvrtc_check(get_cubin(prog, cubin.as_mut_ptr() as *mut c_char), "nvrtcGetCUBIN")?;
        let _ = destroy(&mut prog);

        let _ = std::fs::write(&cache_path, &cubin);
        Ok(cubin)
    }
}
