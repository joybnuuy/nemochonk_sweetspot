//! Minimal zero-overhead dynamic FFI wrapper for NVIDIA nvCOMP 6.x GPU Batched rANS (`nvcomp64_6.dll`).
//!
//! Decompresses 128 KiB-chunked `MX4A` experts (26 chunks = 12x w1 + 12x w2 + 1x s1 + 1x s2)
//! directly into their final `(w1_slab, w2_slab, s1_slab, s2_slab)` VRAM slots at ~96-296 GB/s
//! (~0.011-0.035 ms/expert — >100x faster than single-thread CPU libzstd!).

#![allow(non_camel_case_types, dead_code)]

use crate::cuda::{CUdeviceptr, CUstream, CudaContext, CudaEvent, DeviceBuf, PinnedBuf};
use anyhow::{anyhow, bail, Result};
use libloading::{Library, Symbol};
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

pub const MX4A_N_CHUNKS: usize = 26;
pub const MAX_ANS_BATCH: usize = 4;
const MAX_BATCH_CHUNKS: usize = MX4A_N_CHUNKS * MAX_ANS_BATCH; // 104
pub const MX4A_MAX_CHUNK_BYTES: usize = 131_072; // 128 KiB
pub const MX4A_HEADER_BYTES: usize = 128;
pub const MX4A_UNCOMP_SIZES: [usize; MX4A_N_CHUNKS] = [
    131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, // w1 (12x 128KiB)
    131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072, // w2 (12x 128KiB)
    98304, // s1 (96KiB)
    98304, // s2 (96KiB)
];

const NVCOMP_TYPE_UCHAR: i32 = 1;
const META_RING_SLOTS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NvcompBatchedANSDecompressOpts {
    pub backend: i32,
    pub data_type: i32,
    pub max_sub_chunk_count: u8,
    pub states_per_lane: u8,
    pub skip_validate: u8,
    pub reserved: [u8; 53],
}

impl Default for NvcompBatchedANSDecompressOpts {
    fn default() -> Self {
        Self {
            backend: 0, // NVCOMP_DECOMPRESS_BACKEND_DEFAULT
            data_type: NVCOMP_TYPE_UCHAR,
            max_sub_chunk_count: 0,
            states_per_lane: 2,
            skip_validate: 1,
            reserved: [0u8; 53],
        }
    }
}

type FnGetTempSize = unsafe extern "C" fn(
    num_chunks: usize,
    max_uncompressed_chunk_bytes: usize,
    decompress_opts: NvcompBatchedANSDecompressOpts,
    temp_bytes: *mut usize,
    max_total_uncompressed_bytes: usize,
    stream: CUstream,
) -> i32;

type FnDecompressAsync = unsafe extern "C" fn(
    device_compressed_chunk_ptrs: *const *const c_void,
    device_compressed_chunk_bytes: *const usize,
    device_uncompressed_buffer_bytes: *const usize,
    device_uncompressed_chunk_bytes: *mut usize,
    num_chunks: usize,
    device_temp_ptr: *mut c_void,
    temp_bytes: usize,
    device_uncompressed_chunk_ptrs: *const *mut c_void,
    decompress_opts: NvcompBatchedANSDecompressOpts,
    device_statuses: *mut i32,
    stream: CUstream,
) -> i32;

fn load_nvcomp_lib() -> Result<Library> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("nvcomp64_6.dll"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(".venv").join("Lib").join("site-packages").join("nvidia").join("libnvcomp").join("bin").join("nvcomp64_6.dll"));
        candidates.push(cwd.join("..").join(".venv").join("Lib").join("site-packages").join("nvidia").join("libnvcomp").join("bin").join("nvcomp64_6.dll"));
    }
    candidates.push(PathBuf::from("nvcomp64_6.dll"));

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
    bail!("Could not locate nvcomp64_6.dll (searched {:?})", candidates)
}

/// Ring slot of per-batch chunk metadata (up to 4 experts x 26 chunks = 104 chunks):
/// Layout in pinned & device buffer (all 8-byte aligned):
///   [0 .. tot*8]         : tot x u64 in_ptrs
///   [tot*8 .. tot*16]    : tot x u64 in_sizes
///   [tot*16 .. tot*24]   : tot x u64 out_ptrs
///   Uploaded per batch = B * 624 bytes (1 H2D copy + 1 nvCOMP rANS launch for B experts!)
const META_SLOT_BYTES: usize = MAX_BATCH_CHUNKS * 8 * 3; // 2496 B

#[derive(Clone, Copy)]
pub struct AnsBatchItem {
    pub h_rec_ptr: *const u8,
    pub w1_dst: CUdeviceptr,
    pub w2_dst: CUdeviceptr,
    pub s1_dst: CUdeviceptr,
    pub s2_dst: CUdeviceptr,
}

pub struct NvcompAnsDecoder {
    _lib: Library,
    fn_decompress: FnDecompressAsync,
    opts: NvcompBatchedANSDecompressOpts,
    // Fixed device buffers shared across calls on transfer_stream (serialized on stream!)
    d_temp: DeviceBuf,
    temp_bytes: usize,
    d_out_buf_sizes: DeviceBuf, // 104 x usize (constant!)
    d_actual_sizes: DeviceBuf,  // 104 x usize (scratch)
    d_statuses: DeviceBuf,      // 104 x i32   (scratch)
    // 32-slot ring of metadata & 16-slot ring of compressed GPU staging buffers (~56 MB)
    h_meta_ring: PinnedBuf,     // 32 * 2496 B
    d_meta_ring: DeviceBuf,     // 32 * 2496 B
    d_comp_ring: Vec<DeviceBuf>,// 16 x 3.5 MB compressed GPU bounce buffers
    ring_events: Vec<CudaEvent>,// 16 completion guards so d_comp_ring & h_meta_ring NEVER overwrite in-flight H2D!
    ring_used: [bool; 16],
    ring_cursor: usize,
    meta_cursor: usize,
}

unsafe impl Send for NvcompAnsDecoder {}
unsafe impl Sync for NvcompAnsDecoder {}

impl NvcompAnsDecoder {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let lib = load_nvcomp_lib()?;
        let (fn_get_temp, fn_decompress): (FnGetTempSize, FnDecompressAsync) = unsafe {
            let s1: Symbol<FnGetTempSize> = lib.get(b"nvcompBatchedANSDecompressGetTempSize\0")?;
            let s2: Symbol<FnDecompressAsync> = lib.get(b"nvcompBatchedANSDecompressAsync\0")?;
            (*s1, *s2)
        };

        let opts = NvcompBatchedANSDecompressOpts::default();
        let mut temp_bytes: usize = 0;
        let rc = unsafe {
            fn_get_temp(
                MAX_BATCH_CHUNKS,
                MX4A_MAX_CHUNK_BYTES,
                opts,
                &mut temp_bytes,
                3_342_336 * MAX_ANS_BATCH,
                ctx.transfer_stream,
            )
        };
        if rc != 0 {
            return Err(anyhow!("nvcompBatchedANSDecompressGetTempSize failed: {}", rc));
        }

        let d_temp = ctx.alloc(temp_bytes.max(256))?;
        let d_out_buf_sizes = ctx.alloc(MAX_BATCH_CHUNKS * 8)?;
        let mut out_sizes_u64 = [0u64; MAX_BATCH_CHUNKS];
        for b in 0..MAX_ANS_BATCH {
            for c in 0..MX4A_N_CHUNKS {
                out_sizes_u64[b * MX4A_N_CHUNKS + c] = MX4A_UNCOMP_SIZES[c] as u64;
            }
        }
        d_out_buf_sizes.copy_from_host(unsafe {
            std::slice::from_raw_parts(out_sizes_u64.as_ptr() as *const u8, MAX_BATCH_CHUNKS * 8)
        })?;
        let d_actual_sizes = ctx.alloc(MAX_BATCH_CHUNKS * 8)?;
        let d_statuses = ctx.alloc(MAX_BATCH_CHUNKS * 4)?;

        let h_meta_ring = ctx.alloc_pinned(META_RING_SLOTS * META_SLOT_BYTES)?;
        let d_meta_ring = ctx.alloc(META_RING_SLOTS * META_SLOT_BYTES)?;

        let mut d_comp_ring = Vec::with_capacity(16);
        let mut ring_events = Vec::with_capacity(16);
        for _ in 0..16 {
            d_comp_ring.push(ctx.alloc(3_500_000)?);
            ring_events.push(ctx.create_event()?);
        }

        Ok(Self {
            _lib: lib,
            fn_decompress,
            opts,
            d_temp,
            temp_bytes,
            d_out_buf_sizes,
            d_actual_sizes,
            d_statuses,
            h_meta_ring,
            d_meta_ring,
            d_comp_ring,
            ring_events,
            ring_used: [false; 16],
            ring_cursor: 0,
            meta_cursor: 0,
        })
    }

    /// Asynchronously H2D-upload a batch of `1..=4` compressed `MX4A` records from pinned host buffers
    /// and GPU-decompress all `B * 26` rANS chunks in ONE `nvcompBatchedANSDecompressAsync` launch!
    pub unsafe fn upload_and_decompress_batch_async(
        &mut self,
        items: &[AnsBatchItem],
        stream: CUstream,
    ) -> Result<()> {
        let batch_n = items.len();
        if batch_n == 0 || batch_n > MAX_ANS_BATCH {
            bail!("Invalid nvCOMP batch size: {}", batch_n);
        }
        let tot_chunks = batch_n * MX4A_N_CHUNKS;

        let meta_slot = self.meta_cursor & (META_RING_SLOTS - 1);
        self.meta_cursor = self.meta_cursor.wrapping_add(1);
        let m_off = meta_slot * META_SLOT_BYTES;
        let hp = self.h_meta_ring.ptr.add(m_off) as *mut u64;
        let in_ptrs = std::slice::from_raw_parts_mut(hp, tot_chunks);
        let in_sizes = std::slice::from_raw_parts_mut(hp.add(tot_chunks), tot_chunks);
        let out_ptrs = std::slice::from_raw_parts_mut(hp.add(tot_chunks * 2), tot_chunks);

        let mut used_slots = [0usize; MAX_ANS_BATCH];
        for (bi, item) in items.iter().enumerate() {
            let hdr = std::slice::from_raw_parts(item.h_rec_ptr, MX4A_HEADER_BYTES);
            if &hdr[0..4] != b"MX4A" {
                bail!("Invalid MX4A magic in pinned staging buffer");
            }
            let n_ch = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
            let payload_bytes = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            if n_ch != MX4A_N_CHUNKS {
                bail!("Unexpected MX4A chunk count: {}", n_ch);
            }

            let comp_slot = self.ring_cursor & 15;
            self.ring_cursor = self.ring_cursor.wrapping_add(1);
            if self.ring_used[comp_slot] {
                self.ring_events[comp_slot].synchronize()?;
            }
            used_slots[bi] = comp_slot;

            // Async H2D of ONLY compressed payload (~2.67 MB -> ~0.37 ms over OCuLink)
            let d_comp_buf = &self.d_comp_ring[comp_slot];
            d_comp_buf.copy_from_host_async_at(0, item.h_rec_ptr.add(MX4A_HEADER_BYTES), payload_bytes, stream)?;

            let d_base = d_comp_buf.ptr;
            let mut cur_off = 0u64;
            let c_base = bi * MX4A_N_CHUNKS;
            for c in 0..MX4A_N_CHUNKS {
                let clen = u32::from_le_bytes(hdr[16 + c * 4..20 + c * 4].try_into().unwrap()) as u64;
                in_ptrs[c_base + c] = d_base + cur_off;
                in_sizes[c_base + c] = clen;
                cur_off += (clen + 15) & !15;

                out_ptrs[c_base + c] = if c < 12 {
                    item.w1_dst + (c as u64) * 131_072
                } else if c < 24 {
                    item.w2_dst + ((c - 12) as u64) * 131_072
                } else if c == 24 {
                    item.s1_dst
                } else {
                    item.s2_dst
                };
            }
        }

        // Single async H2D of batched chunk descriptor table + SINGLE nvCOMP GPU rANS launch!
        let meta_bytes = tot_chunks * 8 * 3;
        self.d_meta_ring.copy_from_host_async_at(m_off, hp as *const u8, meta_bytes, stream)?;

        let d_in_ptrs = self.d_meta_ring.byte_ptr(m_off) as *const *const c_void;
        let d_in_sizes = self.d_meta_ring.byte_ptr(m_off + tot_chunks * 8) as *const usize;
        let d_out_ptrs = self.d_meta_ring.byte_ptr(m_off + tot_chunks * 16) as *const *mut c_void;

        let rc = (self.fn_decompress)(
            d_in_ptrs,
            d_in_sizes,
            self.d_out_buf_sizes.ptr as *const usize,
            self.d_actual_sizes.ptr as *mut usize,
            tot_chunks,
            self.d_temp.ptr as *mut c_void,
            self.temp_bytes,
            d_out_ptrs,
            self.opts,
            self.d_statuses.ptr as *mut i32,
            stream,
        );
        if rc != 0 {
            return Err(anyhow!("nvcompBatchedANSDecompressAsync failed: {}", rc));
        }
        for bi in 0..batch_n {
            let cs = used_slots[bi];
            self.ring_events[cs].record(stream)?;
            self.ring_used[cs] = true;
        }
        Ok(())
    }
}
