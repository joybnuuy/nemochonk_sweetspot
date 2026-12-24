//! Loader for nemochonk_sweetspot_v1 packed binaries + Windows unbuffered direct NVMe reader.

#![allow(dead_code)]

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const ALIGN_BYTES: usize = 4096;
pub const W1_DATA_BYTES: usize = 4096 * 384;   // 1,572,864
pub const W2_DATA_BYTES: usize = 768 * 2048;   // 1,572,864
pub const W1_SCALE_BYTES: usize = 4096 * 24;   // 98,304
pub const W2_SCALE_BYTES: usize = 768 * 128;   // 98,304
pub const TOTAL_W_BYTES: usize = W1_DATA_BYTES + W2_DATA_BYTES;
pub const TOTAL_S_BYTES: usize = W1_SCALE_BYTES + W2_SCALE_BYTES;
pub const EXPERT_UNPACKED_BYTES: usize = TOTAL_W_BYTES + TOTAL_S_BYTES; // 3,342,336

// Fixed-width 4KB-aligned 2.01 bpw E8P-512 + H32 companion expert pack constants
pub const E8P_HEADER_BYTES: usize = 12_288;
pub const E8P_RECORD_BYTES: usize = 1_585_152; // 387 * 4096
pub const E8P_W1_BYTES: usize = 786_432;       // (4096, 96) u16
pub const E8P_W2_BYTES: usize = 786_432;       // (768, 512) u16
pub const E8P_S1_BYTES: usize = 8_192;         // (4096,) f16
pub const E8P_S2_BYTES: usize = 1_536;         // (768,) f16
pub const E8P_PAYLOAD_BYTES: usize = E8P_W1_BYTES + E8P_W2_BYTES + E8P_S1_BYTES + E8P_S2_BYTES; // 1,582,592

#[derive(Clone, Debug)]
pub struct E8pPackMeta {
    pub path: PathBuf,
    pub cb_f16_bytes: Vec<u8>,
    pub layer_to_slot: HashMap<u16, usize>,
}

impl E8pPackMeta {
    pub fn try_open(model_dir: &Path) -> Result<Option<Self>> {
        let path = model_dir.join("main_experts_e8p.bin");
        if !path.exists() {
            return Ok(None);
        }
        let mut f = File::open(&path)?;
        let mut hdr = vec![0u8; E8P_HEADER_BYTES];
        f.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"E8P2" {
            bail!("Invalid E8P2 magic in {}", path.display());
        }
        let n_layers = u32::from_le_bytes(hdr[8..12].try_into()?) as usize;
        let rec_bytes = u32::from_le_bytes(hdr[16..20].try_into()?) as usize;
        if rec_bytes != E8P_RECORD_BYTES || n_layers != 28 {
            bail!("Unexpected E8P2 layout: n_layers={} rec_bytes={}", n_layers, rec_bytes);
        }
        let mut layer_to_slot = HashMap::with_capacity(n_layers);
        for i in 0..n_layers {
            let lid = u16::from_le_bytes(hdr[24 + i * 2..26 + i * 2].try_into()?);
            layer_to_slot.insert(lid, i);
        }
        let cb_f16_bytes = hdr[4096..4096 + 8192].to_vec();
        Ok(Some(Self {
            path,
            cb_f16_bytes,
            layer_to_slot,
        }))
    }

    #[inline]
    pub fn record_offset(&self, layer_idx: u16, eid: u16) -> Option<u64> {
        let &slot = self.layer_to_slot.get(&layer_idx)?;
        Some(E8P_HEADER_BYTES as u64 + ((slot * 512 + eid as usize) as u64) * (E8P_RECORD_BYTES as u64))
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct ManifestFiles {
    pub trunk: String,
    pub vision: String,
    pub main_experts: String,
    pub mtp_experts: String,
}

#[derive(Deserialize, Debug, Clone)]
pub struct TrunkTensorMeta {
    pub offset: u64,
    pub comp_len: usize,
    pub codec: String,
    pub shape: Vec<usize>,
    pub orig_dtype: String,
    #[serde(default)]
    pub fp8_comp_len: usize,
    #[serde(default)]
    pub scale_comp_len: usize,
    #[serde(default)]
    pub raw_len: usize,
}

#[derive(Deserialize, Debug, Clone)]
pub struct MainExpertMeta {
    pub offset: u64,
    pub comp_len: usize,
    pub aligned_len: usize,
    pub w_comp_len: usize,
    pub s_comp_len: usize,
}

#[derive(Deserialize, Debug, Clone)]
pub struct MtpExpertMeta {
    pub offset: u64,
    pub w1_len: usize,
    pub w2_len: usize,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Manifest {
    pub files: ManifestFiles,
    pub trunk: HashMap<String, TrunkTensorMeta>,
    pub vision: HashMap<String, TrunkTensorMeta>,
    pub main_experts: HashMap<String, MainExpertMeta>,
    #[serde(default)]
    pub mtp_experts: HashMap<String, MtpExpertMeta>,
}

pub enum DecodedTrunkTensor {
    Raw {
        dtype: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    },
    MxFp8 {
        rows: usize,
        cols: usize,
        data: Vec<u8>,   // rows * cols (float8_e4m3fn)
        scales: Vec<u8>, // rows * (cols / 32) (E8M0)
    },
}

pub struct SweetSpotPack {
    pub model_dir: PathBuf,
    pub manifest: Manifest,
    pub trunk_path: PathBuf,
    pub vision_path: PathBuf,
    pub main_experts_path: PathBuf,
    pub mtp_experts_path: PathBuf,
    pub is_ans_pack: bool,
    pub e8p: Option<E8pPackMeta>,
    /// O(1) index: (layer_idx, expert_id) -> (offset, aligned_len, comp_len)
    pub expert_index: HashMap<(u16, u16), (u64, usize, usize)>,
    /// O(1) index: expert_id (0..512) -> (offset, w1_len, w2_len)
    pub mtp_expert_index: Vec<(u64, usize, usize)>,
}

impl SweetSpotPack {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let ans_mpath = model_dir.join("manifest_ans.json");
        let ans_bpath = model_dir.join("main_experts_ans.bin");
        let (mpath, is_ans_pack) = if ans_mpath.exists() && ans_bpath.exists() {
            (ans_mpath, true)
        } else {
            (model_dir.join("manifest.json"), false)
        };
        let raw = std::fs::read(&mpath)
            .with_context(|| format!("Failed to read {}", mpath.display()))?;
        let manifest: Manifest = serde_json::from_slice(&raw)?;

        let mut expert_index = HashMap::with_capacity(manifest.main_experts.len());
        for (k, v) in &manifest.main_experts {
            let parts: Vec<&str> = k.split('.').collect();
            if parts.len() == 4 && parts[0] == "layers" && parts[2] == "experts" {
                let lid: u16 = parts[1].parse()?;
                let eid: u16 = parts[3].parse()?;
                expert_index.insert((lid, eid), (v.offset, v.aligned_len, v.comp_len));
            }
        }

        let mut mtp_expert_index = vec![(0u64, 0usize, 0usize); 512];
        for (k, v) in &manifest.mtp_experts {
            let parts: Vec<&str> = k.split('.').collect();
            if parts.len() == 4 && parts[0] == "mtp_layers" && parts[2] == "experts" {
                let eid: usize = parts[3].parse()?;
                if eid < 512 {
                    mtp_expert_index[eid] = (v.offset, v.w1_len, v.w2_len);
                }
            }
        }

        let trunk_path = model_dir.join(&manifest.files.trunk);
        let vision_path = model_dir.join(&manifest.files.vision);
        let main_experts_path = model_dir.join(&manifest.files.main_experts);
        let mtp_experts_path = model_dir.join(&manifest.files.mtp_experts);
        let e8p = E8pPackMeta::try_open(model_dir)?;
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            manifest,
            trunk_path,
            vision_path,
            main_experts_path,
            mtp_experts_path,
            is_ans_pack,
            e8p,
            expert_index,
            mtp_expert_index,
        })
    }

    pub fn decode_trunk_all(&self, include_mtp: bool, skip_tok_emb: bool) -> Result<HashMap<String, DecodedTrunkTensor>> {
        let mut items: Vec<(u64, String, TrunkTensorMeta)> = self
            .manifest
            .trunk
            .iter()
            .filter(|(k, _)| {
                (include_mtp || !k.starts_with("mtp_"))
                    && (!skip_tok_emb || k.as_str() != "tok_embeddings.weight")
            })
            .map(|(k, v)| (v.offset, k.clone(), v.clone()))
            .collect();
        items.sort_by_key(|x| x.0);

        // Read sequential batches from disk and decompress in parallel with Rayon + native libzstd!
        let mut fp = File::open(&self.trunk_path)?;
        let mut out: HashMap<String, DecodedTrunkTensor> = HashMap::with_capacity(items.len());

        let mut i = 0;
        while i < items.len() {
            let mut batch: Vec<(String, TrunkTensorMeta, Vec<u8>)> = Vec::with_capacity(24);
            let mut batch_bytes = 0usize;
            while i < items.len() && batch.len() < 24 && (batch_bytes < 256_000_000 || batch.is_empty()) {
                let (off, name, meta) = &items[i];
                fp.seek(SeekFrom::Start(*off))?;
                let mut blob = vec![0u8; meta.comp_len];
                fp.read_exact(&mut blob)?;
                batch_bytes += meta.comp_len;
                batch.push((name.clone(), meta.clone(), blob));
                i += 1;
            }

            let decoded: Result<Vec<(String, DecodedTrunkTensor)>> = batch
                .into_par_iter()
                .map(|(name, meta, blob)| {
                    let t = decode_trunk_blob(&meta, &blob)
                        .with_context(|| format!("Decoding trunk tensor {}", name))?;
                    Ok((name, t))
                })
                .collect();

            for (name, tensor) in decoded? {
                out.insert(name, tensor);
            }
        }
        Ok(out)
    }

    pub fn verify_pack(&self) -> Result<()> {
        println!("[Verify] Checking packed files in {}...", self.model_dir.display());
        for (label, fname) in [
            ("trunk", &self.manifest.files.trunk),
            ("vision", &self.manifest.files.vision),
            ("main_experts", &self.manifest.files.main_experts),
            ("mtp_experts", &self.manifest.files.mtp_experts),
        ] {
            let sz = std::fs::metadata(self.model_dir.join(fname))?.len();
            println!("  file:{:<20} OK ({:.3} GB)", label, sz as f64 / 1e9);
        }

        // Spot-check all 3 trunk codecs
        let mut fp = File::open(&self.trunk_path)?;
        for key in [
            "norm.weight",
            "layers.36.shared_experts.w1.weight",
            "tok_embeddings.weight",
            "output.weight",
        ] {
            let meta = self.manifest.trunk.get(key).context("Missing trunk key")?;
            fp.seek(SeekFrom::Start(meta.offset))?;
            let mut blob = vec![0u8; meta.comp_len];
            fp.read_exact(&mut blob)?;
            let _ = decode_trunk_blob(meta, &blob)?;
            println!("  trunk:{:<18} OK {} {:?}", meta.codec, key, meta.shape);
        }

        // Direct Win32 unbuffered NVMe read check
        let mut reader = DirectThreadReader::open(&self.main_experts_path, true)?;
        let (off, alen, clen) = *self.expert_index.get(&(36, 0)).context("Missing L36.E0")?;
        if self.is_ans_pack {
            let mut raw = vec![0u8; alen.max(clen)];
            unsafe {
                reader.read_raw_record(off, alen, clen, raw.as_mut_ptr(), raw.len())?;
            }
            if &raw[0..4] != b"MX4A" {
                bail!("Invalid MX4A magic");
            }
            println!(
                "  main_experts:direct_io   OK (L36.E0 MX4A GPU-rANS, unbuffered={}, comp={}B)",
                reader.is_unbuffered(),
                clen
            );
        } else {
            let mut w12 = vec![0u8; TOTAL_W_BYTES];
            let mut s12 = vec![0u8; TOTAL_S_BYTES];
            reader.read_and_decode_mx4s_direct(off, alen, clen, &mut w12, &mut s12)?;
            println!(
                "  main_experts:direct_io   OK (L36.E0 MX4S Zstd, unbuffered={}, comp={}B)",
                reader.is_unbuffered(),
                clen
            );
        }
        println!("[Verify] ALL NATIVE RUST CHECKS PASSED!");
        Ok(())
    }
}

pub fn decode_trunk_blob(meta: &TrunkTensorMeta, blob: &[u8]) -> Result<DecodedTrunkTensor> {
    match meta.codec.as_str() {
        "raw_zstd" => {
            let bytes = zstd::bulk::decompress(blob, meta.raw_len + 64)?;
            Ok(DecodedTrunkTensor::Raw {
                dtype: meta.orig_dtype.clone(),
                shape: meta.shape.clone(),
                bytes,
            })
        }
        "mxfp8_zstd" => {
            let rows = meta.shape[0];
            let cols = meta.shape[1];
            let fl = meta.fp8_comp_len;
            let data = zstd::bulk::decompress(&blob[..fl], rows * cols)?;
            let scales = zstd::bulk::decompress(&blob[fl..], rows * (cols / 32))?;
            Ok(DecodedTrunkTensor::MxFp8 { rows, cols, data, scales })
        }
        "mxfp8_zstd_chunked" => {
            let rows = meta.shape[0];
            let cols = meta.shape[1];
            let n_chunks = u32::from_le_bytes(blob[0..4].try_into()?) as usize;
            let mut pos = 4usize;
            let mut lens = Vec::with_capacity(n_chunks);
            for _ in 0..n_chunks {
                let lf = u32::from_le_bytes(blob[pos..pos + 4].try_into()?) as usize;
                let ls = u32::from_le_bytes(blob[pos + 4..pos + 8].try_into()?) as usize;
                pos += 8;
                lens.push((lf, ls));
            }
            let mut data = vec![0u8; rows * cols];
            let mut scales = vec![0u8; rows * (cols / 32)];
            let mut dctx = zstd::bulk::Decompressor::new()?;
            let mut d_off = 0usize;
            let mut s_off = 0usize;
            for (lf, ls) in lens {
                let n_d = dctx.decompress_to_buffer(&blob[pos..pos + lf], &mut data[d_off..])?;
                pos += lf;
                let n_s = dctx.decompress_to_buffer(&blob[pos..pos + ls], &mut scales[s_off..])?;
                pos += ls;
                d_off += n_d;
                s_off += n_s;
            }
            Ok(DecodedTrunkTensor::MxFp8 { rows, cols, data, scales })
        }
        other => bail!("Unknown trunk codec: {}", other),
    }
}

// ---------------------------------------------------------------------------
// Per-Thread Native Win32 FILE_FLAG_NO_BUFFERING Direct NVMe Reader + libzstd
// ---------------------------------------------------------------------------
pub struct DirectThreadReader {
    #[cfg(windows)]
    handle: windows_sys::Win32::Foundation::HANDLE,
    #[cfg(windows)]
    aligned_buf: *mut u8,
    #[cfg(windows)]
    aligned_cap: usize,
    fallback: Option<File>,
    dctx: zstd::bulk::Decompressor<'static>,
    fallback_buf: Vec<u8>,
}

unsafe impl Send for DirectThreadReader {}

impl DirectThreadReader {
    pub fn open(path: &Path, unbuffered: bool) -> Result<Self> {
        let dctx = zstd::bulk::Decompressor::new()?;
        let fallback_buf = Vec::new();

        #[cfg(windows)]
        if unbuffered {
            use std::os::windows::ffi::OsStrExt;
            use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
            use windows_sys::Win32::Storage::FileSystem::{
                FILE_FLAG_NO_BUFFERING, FILE_FLAG_RANDOM_ACCESS, FILE_SHARE_READ, OPEN_EXISTING,
            };
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE,
            };
            #[link(name = "kernel32")]
            extern "system" {
                fn CreateFileW(
                    lpFileName: *const u16,
                    dwDesiredAccess: u32,
                    dwShareMode: u32,
                    lpSecurityAttributes: *const std::ffi::c_void,
                    dwCreationDisposition: u32,
                    dwFlagsAndAttributes: u32,
                    hTemplateFile: HANDLE,
                ) -> HANDLE;
            }
            const GENERIC_READ: u32 = 0x8000_0000;

            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
            let h = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS,
                    std::ptr::null_mut(),
                )
            };
            if h != INVALID_HANDLE_VALUE && !h.is_null() {
                let cap = 3 * 1024 * 1024;
                let buf = unsafe {
                    VirtualAlloc(std::ptr::null(), cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                } as *mut u8;
                if !buf.is_null() {
                    return Ok(Self {
                        handle: h,
                        aligned_buf: buf,
                        aligned_cap: cap,
                        fallback: None,
                        dctx,
                        fallback_buf,
                    });
                }
            }
        }

        let fp = File::open(path)?;
        Ok(Self {
            #[cfg(windows)]
            handle: std::ptr::null_mut(),
            #[cfg(windows)]
            aligned_buf: std::ptr::null_mut(),
            #[cfg(windows)]
            aligned_cap: 0,
            fallback: Some(fp),
            dctx,
            fallback_buf,
        })
    }

    pub fn is_unbuffered(&self) -> bool {
        self.fallback.is_none()
    }

    /// Zero-copy decode directly into contiguous [w1|w2] (3,145,728 B) and [s1|s2] (196,608 B)!
    pub fn read_and_decode_mx4s_direct(
        &mut self,
        offset: u64,
        aligned_len: usize,
        comp_len: usize,
        dst_w12: &mut [u8],
        dst_s12: &mut [u8],
    ) -> Result<()> {
        let rec: &[u8];

        #[cfg(windows)]
        if self.fallback.is_none() {
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::Storage::FileSystem::{SetFilePointerEx, FILE_BEGIN};
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
            };
            #[link(name = "kernel32")]
            extern "system" {
                fn ReadFile(
                    hFile: HANDLE,
                    lpBuffer: *mut u8,
                    nNumberOfBytesToRead: u32,
                    lpNumberOfBytesRead: *mut u32,
                    lpOverlapped: *mut std::ffi::c_void,
                ) -> i32;
            }

            if aligned_len > self.aligned_cap {
                let new_cap = ((aligned_len + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
                unsafe {
                    VirtualFree(self.aligned_buf as _, 0, MEM_RELEASE);
                    self.aligned_buf =
                        VirtualAlloc(std::ptr::null(), new_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                            as *mut u8;
                    self.aligned_cap = new_cap;
                }
            }

            let mut new_pos: i64 = 0;
            let mut bytes_read: u32 = 0;
            unsafe {
                if SetFilePointerEx(self.handle, offset as i64, &mut new_pos, FILE_BEGIN) == 0 {
                    bail!("SetFilePointerEx failed at offset {}", offset);
                }
                if ReadFile(
                    self.handle,
                    self.aligned_buf,
                    aligned_len as u32,
                    &mut bytes_read,
                    std::ptr::null_mut(),
                ) == 0
                    || (bytes_read as usize) < comp_len
                {
                    bail!("ReadFile failed at offset {} ({}/{})", offset, bytes_read, aligned_len);
                }
                rec = std::slice::from_raw_parts(self.aligned_buf, comp_len);
            }
        } else {
            let fp = self.fallback.as_mut().unwrap();
            fp.seek(SeekFrom::Start(offset))?;
            self.fallback_buf.resize(comp_len, 0);
            fp.read_exact(&mut self.fallback_buf)?;
            rec = &self.fallback_buf;
        }

        #[cfg(not(windows))]
        {
            let fp = self.fallback.as_mut().unwrap();
            fp.seek(SeekFrom::Start(offset))?;
            self.fallback_buf.resize(comp_len, 0);
            fp.read_exact(&mut self.fallback_buf)?;
            rec = &self.fallback_buf;
        }

        if &rec[0..4] != b"MX4S" {
            bail!("Invalid MX4S magic at offset {}", offset);
        }
        let lcw = u32::from_le_bytes(rec[4..8].try_into()?) as usize;
        let lcs = u32::from_le_bytes(rec[8..12].try_into()?) as usize;

        let nw = self.dctx.decompress_to_buffer(&rec[16..16 + lcw], dst_w12)?;
        let ns = self.dctx.decompress_to_buffer(&rec[16 + lcw..16 + lcw + lcs], dst_s12)?;
        if nw != TOTAL_W_BYTES || ns != TOTAL_S_BYTES {
            bail!("Unexpected MX4S decompressed sizes: w={} s={}", nw, ns);
        }
        Ok(())
    }

    /// Zero-copy direct NVMe read of raw compressed `MX4A` record straight into pinned host memory!
    /// Performs ZERO CPU decompression and ZERO memcpy when `dst_ptr` is 4 KB page-aligned!
    pub unsafe fn read_raw_record(
        &mut self,
        offset: u64,
        aligned_len: usize,
        comp_len: usize,
        dst_ptr: *mut u8,
        dst_cap: usize,
    ) -> Result<()> {
        #[cfg(windows)]
        if self.fallback.is_none() {
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::Storage::FileSystem::{SetFilePointerEx, FILE_BEGIN};
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
            };
            #[link(name = "kernel32")]
            extern "system" {
                fn ReadFile(
                    hFile: HANDLE,
                    lpBuffer: *mut u8,
                    nNumberOfBytesToRead: u32,
                    lpNumberOfBytesRead: *mut u32,
                    lpOverlapped: *mut std::ffi::c_void,
                ) -> i32;
            }

            let mut new_pos: i64 = 0;
            let mut bytes_read: u32 = 0;
            if SetFilePointerEx(self.handle, offset as i64, &mut new_pos, FILE_BEGIN) == 0 {
                bail!("SetFilePointerEx failed at offset {}", offset);
            }

            // Fast path: cuMemAllocHost is 4096-byte aligned -> DMA straight into pinned staging!
            if (dst_ptr as usize) % ALIGN_BYTES == 0 && aligned_len <= dst_cap {
                if ReadFile(self.handle, dst_ptr, aligned_len as u32, &mut bytes_read, std::ptr::null_mut()) == 0
                    || (bytes_read as usize) < comp_len
                {
                    bail!("Direct ReadFile failed at offset {} ({}/{})", offset, bytes_read, aligned_len);
                }
                return Ok(());
            }

            if aligned_len > self.aligned_cap {
                let new_cap = ((aligned_len + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
                VirtualFree(self.aligned_buf as _, 0, MEM_RELEASE);
                self.aligned_buf =
                    VirtualAlloc(std::ptr::null(), new_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
                self.aligned_cap = new_cap;
            }
            if ReadFile(self.handle, self.aligned_buf, aligned_len as u32, &mut bytes_read, std::ptr::null_mut()) == 0
                || (bytes_read as usize) < comp_len
            {
                bail!("ReadFile failed at offset {} ({}/{})", offset, bytes_read, aligned_len);
            }
            std::ptr::copy_nonoverlapping(self.aligned_buf, dst_ptr, comp_len);
            return Ok(());
        }

        let fp = self.fallback.as_mut().unwrap();
        fp.seek(SeekFrom::Start(offset))?;
        let dst = std::slice::from_raw_parts_mut(dst_ptr, comp_len);
        fp.read_exact(dst)?;
        Ok(())
    }
}

impl Drop for DirectThreadReader {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.fallback.is_none() {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
            unsafe {
                if !self.handle.is_null() {
                    CloseHandle(self.handle);
                }
                if !self.aligned_buf.is_null() {
                    VirtualFree(self.aligned_buf as _, 0, MEM_RELEASE);
                }
            }
        }
    }
}
