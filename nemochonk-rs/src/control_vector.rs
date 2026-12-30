//! Runtime Control Vector (Activation Steering) loader & GPU state for NemoChonk-Nano-95B.
//!
//! Natively supports BOTH:
//! 1. **GGUF v2/v3 Control Vectors (`.gguf`)** — including `llama.cpp` / `captain-vector` GLP v3
//!    multi-rank projective vectors (`direction.{L}`, `direction.{L}.1`, `direction.{L}.2`, ...)
//!    with `mode = "project"` or `"add"` and automatic 40-layer GGUF -> 44-physical-block mapping!
//! 2. **Hugging Face Safetensors (`.safetensors`)** — per-block (`layers.{i}`, `blocks.{i}`,
//!    `direction.{i}`) or stacked (`directions`, `vectors`, `control_vector`) in `F32`/`BF16`/`F16`.
//!
//! Two steering modes:
//! - **`SteerMode::Project`:** Symmetric rank-$R$ orthogonal projection directly on NemoChonk's
//!   learned wide-residual read *before* RMSNorm (`m <- m - scale * sum_k alpha_k <m, u_k> u_k`),
//!   leaving the 3-stream hyperstream & MTP untouched (exact match to GLP v3 spec!).
//! - **`SteerMode::Add`:** Additive steering on the 3-stream Wide Residual at block exit.
//!
//! Both modes are **100% CUDA-Graph safe**: per-block scales live in a tiny device buffer updated
//! asynchronously on the fly whenever the runtime control knob changes!

use crate::cuda::{CUstream, CudaContext, DeviceBuf, PinnedBuf};
use anyhow::{anyhow, bail, Context, Result};
use half::f16;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const STEER_DIM: usize = 3072;
pub const STEER_STREAMS: usize = 3;
pub const MAX_PROJ_RANK: usize = 8;
pub const UNCONDITIONAL_TAU: f32 = -1e9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteerMode {
    Add,
    Project,
}

impl SteerMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SteerMode::Add => "add",
            SteerMode::Project => "project",
        }
    }
}

#[derive(Deserialize)]
struct StTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Parsed host-side control vector ready to upload to GPU (or inspect in unit tests).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct ParsedControlVector {
    pub num_blocks: usize,
    pub mode: SteerMode,
    /// For `SteerMode::Add`: flattened `(num_blocks, 3, 3072)` f32.
    pub add_f32: Vec<f32>,
    /// For `SteerMode::Project`: max rank across blocks (`1..=MAX_PROJ_RANK`),
    /// unit directions `(num_blocks, max_rank, 3072)` f32, and baked alphas `(num_blocks, max_rank)` f32.
    pub proj_rank_per_block: Vec<usize>,
    pub proj_max_rank: usize,
    pub proj_u_f32: Vec<f32>,
    pub proj_alpha_f32: Vec<f32>,
    /// Per-physical-block baked cosine diode gate threshold `tau_c` (`<= -1e8` = unconditional GLP v3).
    pub proj_tau_f32: Vec<f32>,
    /// True for each physical block `0..num_blocks` that has an active steering vector.
    pub has_block: Vec<bool>,
    /// Logical layer index (0..39 for 40-layer GGUF, or 0..43 for 44-block safetensors) per physical block.
    pub block_to_logical_layer: Vec<usize>,
    pub metadata: HashMap<String, String>,
}

impl ParsedControlVector {
    /// Load either a `.gguf` or `.safetensors` control vector from disk.
    /// `block_to_gguf_layer` maps each physical block `bi ∈ 0..num_blocks` to its fused GGUF layer `0..39`.
    pub fn from_file(path: &Path, block_to_gguf_layer: &[usize]) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read control vector file {}", path.display()))?;
        if bytes.len() >= 4 && &bytes[0..4] == b"GGUF" {
            Self::from_gguf_bytes(&bytes, block_to_gguf_layer)
                .with_context(|| format!("Invalid GGUF control vector: {}", path.display()))
        } else {
            Self::from_safetensors_bytes(&bytes, block_to_gguf_layer)
                .with_context(|| format!("Invalid safetensors control vector: {}", path.display()))
        }
    }

    /// Native zero-dependency GGUF v2/v3 control vector parser (`F32`, `F16`, `BF16`, rank 1..=8!).
    pub fn from_gguf_bytes(bytes: &[u8], block_to_gguf_layer: &[usize]) -> Result<Self> {
        let num_blocks = block_to_gguf_layer.len();
        if bytes.len() < 24 || &bytes[0..4] != b"GGUF" {
            bail!("Missing GGUF magic header");
        }
        let mut cur = 4usize;
        let version = read_u32(bytes, &mut cur)?;
        if version < 2 || version > 3 {
            bail!("Unsupported GGUF version {} (expected 2 or 3)", version);
        }
        let n_tensors = read_u64(bytes, &mut cur)? as usize;
        let n_kv = read_u64(bytes, &mut cur)? as usize;

        let mut metadata = HashMap::new();
        let mut alignment: usize = 32;
        for _ in 0..n_kv {
            let key = read_gguf_str(bytes, &mut cur)?;
            let vtype = read_u32(bytes, &mut cur)?;
            let val_str = read_gguf_val_as_string(bytes, &mut cur, vtype)?;
            if key == "general.alignment" {
                if let Ok(a) = val_str.parse::<usize>() {
                    alignment = a.max(1);
                }
            }
            metadata.insert(key, val_str);
        }

        struct GgufTensor {
            name: String,
            dims: Vec<usize>,
            ggml_type: u32,
            offset: usize,
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_gguf_str(bytes, &mut cur)?;
            let nd = read_u32(bytes, &mut cur)? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(read_u64(bytes, &mut cur)? as usize);
            }
            let ggml_type = read_u32(bytes, &mut cur)?;
            let offset = read_u64(bytes, &mut cur)? as usize;
            tensors.push(GgufTensor {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let data_base = ((cur + alignment - 1) / alignment) * alignment;
        if data_base > bytes.len() {
            bail!("GGUF data offset {} exceeds file size {}", data_base, bytes.len());
        }
        let payload = &bytes[data_base..];

        // Determine mode: `glp.mode` or `controlvector.mode_hint` == "project" -> Project, else Add
        let mode_str = metadata
            .get("glp.mode")
            .or_else(|| metadata.get("controlvector.mode_hint"))
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "add".to_string());
        let mode = if mode_str == "project" {
            SteerMode::Project
        } else {
            SteerMode::Add
        };

        // Parse optional `glp.dir_scales` (e.g. "1,1,1")
        let dir_scales: Vec<f32> = metadata
            .get("glp.dir_scales")
            .map(|s| {
                s.split(',')
                    .filter_map(|p| p.trim().parse::<f32>().ok())
                    .collect()
            })
            .unwrap_or_default();

        // Collect (gguf_layer -> Vec<(rank_idx, Vec<f32>)>)
        // Supports 1D `[3072]` as well as stacked 2D GGML `[3072, R]` and `[R, 3072]` tensors!
        let mut layer_vecs: HashMap<usize, Vec<(usize, Vec<f32>)>> = HashMap::new();
        for t in &tensors {
            let Some((lidx, ridx)) = parse_gguf_direction_name(&t.name) else {
                continue;
            };
            let n_elems: usize = t.dims.iter().product();
            if n_elems == STEER_DIM {
                let vals = decode_ggml_tensor_f32(payload, t.offset, n_elems, t.ggml_type)
                    .with_context(|| format!("Decoding GGUF tensor '{}'", t.name))?;
                if vals.iter().any(|&v| v != 0.0) {
                    layer_vecs.entry(lidx).or_default().push((ridx, vals));
                }
            } else if t.dims.len() == 2 && t.dims[0] == STEER_DIM && t.dims[1] >= 1 && t.dims[1] <= MAX_PROJ_RANK {
                // Contiguous [3072, R] (GGML ne0=3072, ne1=R): rank k is slice [k*3072..(k+1)*3072]
                let r = t.dims[1];
                let vals = decode_ggml_tensor_f32(payload, t.offset, n_elems, t.ggml_type)
                    .with_context(|| format!("Decoding 2D GGUF tensor '{}'", t.name))?;
                for k in 0..r {
                    let slice = vals[k * STEER_DIM..(k + 1) * STEER_DIM].to_vec();
                    if slice.iter().any(|&v| v != 0.0) {
                        layer_vecs.entry(lidx).or_default().push((ridx + k, slice));
                    }
                }
            } else if t.dims.len() == 2 && t.dims[1] == STEER_DIM && t.dims[0] >= 1 && t.dims[0] <= MAX_PROJ_RANK {
                // Transposed [R, 3072] (GGML ne0=R, ne1=3072): rank k is strided vals[d*R + k]
                let r = t.dims[0];
                let vals = decode_ggml_tensor_f32(payload, t.offset, n_elems, t.ggml_type)
                    .with_context(|| format!("Decoding 2D GGUF tensor '{}'", t.name))?;
                for k in 0..r {
                    let mut slice = vec![0.0f32; STEER_DIM];
                    for d in 0..STEER_DIM {
                        slice[d] = vals[d * r + k];
                    }
                    if slice.iter().any(|&v| v != 0.0) {
                        layer_vecs.entry(lidx).or_default().push((ridx + k, slice));
                    }
                }
            } else {
                bail!(
                    "Unsupported GGUF tensor '{}' dims {:?} (expected [{}], [{}, R], or [R, {}])",
                    t.name,
                    t.dims,
                    STEER_DIM,
                    STEER_DIM,
                    STEER_DIM
                );
            }
        }

        if layer_vecs.is_empty() {
            bail!("No non-zero direction.* tensors found in GGUF control vector");
        }

        // Determine whether layer IDs are explicit physical block indices, 40-layer GGUF indices, or 44-block indices
        let explicit_physical = metadata
            .get("glp.indexing")
            .map(|s| s.eq_ignore_ascii_case("physical_blocks"))
            .unwrap_or(false);
        let max_lid = *layer_vecs.keys().max().unwrap_or(&0);
        let max_gguf = block_to_gguf_layer.iter().copied().max().unwrap_or(39);
        let use_gguf_map = !explicit_physical && max_lid <= max_gguf;

        // Parse optional per-block cosine diode thresholds (`glp.block_taus`, e.g. "0.05,0.11,..." or "10:0.05,22:0.11")
        let mut proj_tau_f32 = vec![UNCONDITIONAL_TAU; num_blocks];
        if let Some(raw_taus) = metadata.get("glp.block_taus") {
            let parts: Vec<&str> = raw_taus.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            if parts.iter().any(|p| p.contains(':')) {
                for p in parts {
                    if let Some((ks, vs)) = p.split_once(':') {
                        if let (Ok(bi), Ok(tv)) = (ks.trim().parse::<usize>(), vs.trim().parse::<f32>()) {
                            if bi < num_blocks {
                                proj_tau_f32[bi] = tv;
                            }
                        }
                    }
                }
            } else if parts.len() == num_blocks {
                for (bi, p) in parts.iter().enumerate() {
                    if let Ok(tv) = p.parse::<f32>() {
                        proj_tau_f32[bi] = tv;
                    }
                }
            } else {
                let mut sorted_lids: Vec<usize> = layer_vecs.keys().copied().collect();
                sorted_lids.sort_unstable();
                if parts.len() == sorted_lids.len() {
                    for (lid, p) in sorted_lids.iter().zip(parts.iter()) {
                        if let Ok(tv) = p.parse::<f32>() {
                            for bi in 0..num_blocks {
                                let mapped = if use_gguf_map { block_to_gguf_layer[bi] } else { bi };
                                if mapped == *lid {
                                    proj_tau_f32[bi] = tv;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut has_block = vec![false; num_blocks];
        let block_to_logical_layer: Vec<usize> = if use_gguf_map {
            block_to_gguf_layer.to_vec()
        } else {
            (0..num_blocks).collect()
        };

        if mode == SteerMode::Project {
            let mut proj_rank_per_block = vec![0usize; num_blocks];
            let mut max_rank = 1usize;
            for v in layer_vecs.values_mut() {
                v.sort_by_key(|x| x.0);
                if v.len() > MAX_PROJ_RANK {
                    v.truncate(MAX_PROJ_RANK);
                }
                max_rank = max_rank.max(v.len());
            }

            let mut proj_u_f32 = vec![0.0f32; num_blocks * max_rank * STEER_DIM];
            let mut proj_alpha_f32 = vec![0.0f32; num_blocks * max_rank];

            for bi in 0..num_blocks {
                let lid = block_to_logical_layer[bi];
                if let Some(ranks) = layer_vecs.get(&lid) {
                    proj_rank_per_block[bi] = ranks.len();
                    has_block[bi] = true;
                    for (k, (_, vec_f)) in ranks.iter().enumerate() {
                        let norm = vec_f.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
                        if norm > 1e-8 {
                            let inv = 1.0f32 / norm;
                            let off = (bi * max_rank + k) * STEER_DIM;
                            for d in 0..STEER_DIM {
                                proj_u_f32[off + d] = vec_f[d] * inv;
                            }
                            let ds = dir_scales.get(k).copied().unwrap_or(1.0f32);
                            // Preserve baked vector norm (e.g. a1.5 -> ||v||=1.5, a1 -> ||v||=1.0) * dir_scale
                            proj_alpha_f32[bi * max_rank + k] = norm * ds;
                        }
                    }
                }
            }

            Ok(Self {
                num_blocks,
                mode,
                add_f32: Vec::new(),
                proj_rank_per_block,
                proj_max_rank: max_rank,
                proj_u_f32,
                proj_alpha_f32,
                proj_tau_f32,
                has_block,
                block_to_logical_layer,
                metadata,
            })
        } else {
            let mut add_f32 = vec![0.0f32; num_blocks * STEER_STREAMS * STEER_DIM];
            for bi in 0..num_blocks {
                let lid = block_to_logical_layer[bi];
                if let Some(ranks) = layer_vecs.get(&lid) {
                    let mut sum = vec![0.0f32; STEER_DIM];
                    for (k, (_, vec_f)) in ranks.iter().enumerate() {
                        let ds = dir_scales.get(k).copied().unwrap_or(1.0f32);
                        for d in 0..STEER_DIM {
                            sum[d] += vec_f[d] * ds;
                        }
                    }
                    write_broadcast_block(&mut add_f32, bi, &sum);
                    has_block[bi] = true;
                }
            }
            Ok(Self {
                num_blocks,
                mode,
                add_f32,
                proj_rank_per_block: vec![0; num_blocks],
                proj_max_rank: 0,
                proj_u_f32: Vec::new(),
                proj_alpha_f32: Vec::new(),
                proj_tau_f32: vec![UNCONDITIONAL_TAU; num_blocks],
                has_block,
                block_to_logical_layer,
                metadata,
            })
        }
    }

    pub fn from_safetensors_bytes(bytes: &[u8], block_to_gguf_layer: &[usize]) -> Result<Self> {
        let num_blocks = block_to_gguf_layer.len();
        if bytes.len() < 8 {
            bail!("File too short for safetensors header ({} B)", bytes.len());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow!("Safetensors header length overflow"))?;
        if data_start > bytes.len() {
            bail!("Safetensors header_len ({}) exceeds file size ({})", header_len, bytes.len());
        }
        let header_str = std::str::from_utf8(&bytes[8..data_start])
            .context("Safetensors header is not valid UTF-8")?;
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_str(header_str).context("Failed to parse safetensors JSON header")?;

        let mut metadata = HashMap::new();
        let mut tensors: HashMap<String, StTensorEntry> = HashMap::new();
        for (k, v) in raw_map {
            if k == "__metadata__" {
                if let Some(obj) = v.as_object() {
                    for (mk, mv) in obj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
            } else {
                let entry: StTensorEntry = serde_json::from_value(v)
                    .with_context(|| format!("Malformed safetensors entry '{}'", k))?;
                tensors.insert(k, entry);
            }
        }

        let payload = &bytes[data_start..];
        let mut add_f32 = vec![0.0f32; num_blocks * STEER_STREAMS * STEER_DIM];
        let mut has_block = vec![false; num_blocks];
        let mut loaded_any = false;

        for stacked_key in ["directions", "vectors", "control_vector", "steering_vectors"] {
            if let Some(entry) = tensors.get(stacked_key) {
                let vals = decode_tensor_f32(payload, entry)?;
                match entry.shape.as_slice() {
                    [nb, d] if *d == STEER_DIM => {
                        let copy_n = (*nb).min(num_blocks);
                        for bi in 0..copy_n {
                            let src = &vals[bi * STEER_DIM..(bi + 1) * STEER_DIM];
                            if src.iter().any(|&v| v != 0.0) {
                                write_broadcast_block(&mut add_f32, bi, src);
                                has_block[bi] = true;
                                loaded_any = true;
                            }
                        }
                    }
                    [nb, s, d] if *s == STEER_STREAMS && *d == STEER_DIM => {
                        let copy_n = (*nb).min(num_blocks);
                        for bi in 0..copy_n {
                            let off = bi * STEER_STREAMS * STEER_DIM;
                            let src = &vals[off..off + STEER_STREAMS * STEER_DIM];
                            if src.iter().any(|&v| v != 0.0) {
                                add_f32[off..off + STEER_STREAMS * STEER_DIM].copy_from_slice(src);
                                has_block[bi] = true;
                                loaded_any = true;
                            }
                        }
                    }
                    other => {
                        bail!(
                            "Unsupported shape {:?} for stacked tensor '{}' (expected [N, {}] or [N, {}, {}])",
                            other,
                            stacked_key,
                            STEER_DIM,
                            STEER_STREAMS,
                            STEER_DIM
                        );
                    }
                }
            }
        }

        for (name, entry) in &tensors {
            if let Some(bi) = parse_block_index(name) {
                if bi >= num_blocks {
                    continue;
                }
                let vals = decode_tensor_f32(payload, entry)?;
                match entry.shape.as_slice() {
                    [d] if *d == STEER_DIM => {
                        if vals.iter().any(|&v| v != 0.0) {
                            write_broadcast_block(&mut add_f32, bi, &vals);
                            has_block[bi] = true;
                            loaded_any = true;
                        }
                    }
                    [s, d] if *s == STEER_STREAMS && *d == STEER_DIM => {
                        if vals.iter().any(|&v| v != 0.0) {
                            let off = bi * STEER_STREAMS * STEER_DIM;
                            add_f32[off..off + STEER_STREAMS * STEER_DIM].copy_from_slice(&vals);
                            has_block[bi] = true;
                            loaded_any = true;
                        }
                    }
                    other => {
                        bail!(
                            "Unsupported shape {:?} for tensor '{}' (expected [{}] or [{}, {}])",
                            other,
                            name,
                            STEER_DIM,
                            STEER_STREAMS,
                            STEER_DIM
                        );
                    }
                }
            }
        }

        if !loaded_any {
            bail!(
                "No non-zero steering tensors found (expected 'directions' or 'layers.<i>'/'blocks.<i>'/'direction.<i>' of dim {})",
                STEER_DIM
            );
        }

        Ok(Self {
            num_blocks,
            mode: SteerMode::Add,
            add_f32,
            proj_rank_per_block: vec![0; num_blocks],
            proj_max_rank: 0,
            proj_u_f32: Vec::new(),
            proj_alpha_f32: Vec::new(),
            proj_tau_f32: vec![UNCONDITIONAL_TAU; num_blocks],
            has_block,
            block_to_logical_layer: (0..num_blocks).collect(),
            metadata,
        })
    }

    pub fn active_block_count(&self) -> usize {
        self.has_block.iter().filter(|&&b| b).count()
    }
}

fn write_broadcast_block(dst: &mut [f32], bi: usize, vec_d: &[f32]) {
    let base = bi * STEER_STREAMS * STEER_DIM;
    for s in 0..STEER_STREAMS {
        let off = base + s * STEER_DIM;
        dst[off..off + STEER_DIM].copy_from_slice(vec_d);
    }
}

/// Parses `direction.10` -> `(10, 0)`, `direction.10.1` -> `(10, 1)`, `direction.10.2` -> `(10, 2)`, etc.
fn parse_gguf_direction_name(name: &str) -> Option<(usize, usize)> {
    for prefix in ["direction.", "layers.", "blocks.", "blk."] {
        if let Some(rest) = name.strip_prefix(prefix) {
            let mut it = rest.split('.');
            let lidx = it.next()?.parse::<usize>().ok()?;
            let ridx = match it.next() {
                None => 0usize,
                Some(r) => r.parse::<usize>().ok()?,
            };
            return Some((lidx, ridx));
        }
    }
    None
}

fn parse_block_index(name: &str) -> Option<usize> {
    for prefix in [
        "layers.",
        "blocks.",
        "direction.",
        "directions.",
        "layer_",
        "block_",
        "direction_",
    ] {
        if let Some(rest) = name.strip_prefix(prefix) {
            let num_part = rest.split('.').next().unwrap_or(rest);
            if let Ok(idx) = num_part.parse::<usize>() {
                return Some(idx);
            }
        }
    }
    None
}

fn read_u8(b: &[u8], cur: &mut usize) -> Result<u8> {
    if *cur + 1 > b.len() { bail!("Unexpected EOF in GGUF"); }
    let v = b[*cur];
    *cur += 1;
    Ok(v)
}
fn read_u16(b: &[u8], cur: &mut usize) -> Result<u16> {
    if *cur + 2 > b.len() { bail!("Unexpected EOF in GGUF"); }
    let v = u16::from_le_bytes(b[*cur..*cur + 2].try_into().unwrap());
    *cur += 2;
    Ok(v)
}
fn read_u32(b: &[u8], cur: &mut usize) -> Result<u32> {
    if *cur + 4 > b.len() { bail!("Unexpected EOF in GGUF"); }
    let v = u32::from_le_bytes(b[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}
fn read_u64(b: &[u8], cur: &mut usize) -> Result<u64> {
    if *cur + 8 > b.len() { bail!("Unexpected EOF in GGUF"); }
    let v = u64::from_le_bytes(b[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}
fn read_gguf_str(b: &[u8], cur: &mut usize) -> Result<String> {
    let len = read_u64(b, cur)? as usize;
    if *cur + len > b.len() { bail!("Unexpected EOF reading GGUF string"); }
    let s = String::from_utf8_lossy(&b[*cur..*cur + len]).into_owned();
    *cur += len;
    Ok(s)
}
fn read_gguf_val_as_string(b: &[u8], cur: &mut usize, vt: u32) -> Result<String> {
    match vt {
        0 => Ok(read_u8(b, cur)?.to_string()),
        1 => Ok((read_u8(b, cur)? as i8).to_string()),
        2 => Ok(read_u16(b, cur)?.to_string()),
        3 => Ok((read_u16(b, cur)? as i16).to_string()),
        4 => Ok(read_u32(b, cur)?.to_string()),
        5 => Ok((read_u32(b, cur)? as i32).to_string()),
        6 => Ok(f32::from_bits(read_u32(b, cur)?).to_string()),
        7 => Ok((read_u8(b, cur)? != 0).to_string()),
        8 => read_gguf_str(b, cur),
        9 => {
            let et = read_u32(b, cur)?;
            let cnt = read_u64(b, cur)? as usize;
            let mut parts = Vec::with_capacity(cnt.min(16));
            for i in 0..cnt {
                let s = read_gguf_val_as_string(b, cur, et)?;
                if i < 16 {
                    parts.push(s);
                }
            }
            Ok(parts.join(","))
        }
        10 => Ok(read_u64(b, cur)?.to_string()),
        11 => Ok((read_u64(b, cur)? as i64).to_string()),
        12 => Ok(f64::from_bits(read_u64(b, cur)?).to_string()),
        other => bail!("Unsupported GGUF metadata value type {}", other),
    }
}

fn decode_ggml_tensor_f32(payload: &[u8], offset: usize, n_elems: usize, ggml_type: u32) -> Result<Vec<f32>> {
    match ggml_type {
        0 => {
            // GGML_TYPE_F32
            let end = offset + n_elems * 4;
            if end > payload.len() { bail!("GGUF F32 tensor out of bounds"); }
            Ok(payload[offset..end]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        1 => {
            // GGML_TYPE_F16
            let end = offset + n_elems * 2;
            if end > payload.len() { bail!("GGUF F16 tensor out of bounds"); }
            Ok(payload[offset..end]
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        }
        30 => {
            // GGML_TYPE_BF16
            let end = offset + n_elems * 2;
            if end > payload.len() { bail!("GGUF BF16 tensor out of bounds"); }
            Ok(payload[offset..end]
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect())
        }
        other => bail!("Unsupported GGML tensor type {} (expected F32=0, F16=1, BF16=30)", other),
    }
}

fn decode_tensor_f32(payload: &[u8], entry: &StTensorEntry) -> Result<Vec<f32>> {
    let [s, e] = entry.data_offsets;
    if s > e || e > payload.len() {
        bail!("Invalid safetensors byte range [{}..{}] (payload {} B)", s, e, payload.len());
    }
    let raw = &payload[s..e];
    let n_elems: usize = entry.shape.iter().product();
    match entry.dtype.as_str() {
        "F32" => {
            if raw.len() != n_elems * 4 {
                bail!("F32 tensor byte size mismatch: {} vs {}", raw.len(), n_elems * 4);
            }
            Ok(raw
                .chunks_exact(4)
                .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                .collect())
        }
        "BF16" => {
            if raw.len() != n_elems * 2 {
                bail!("BF16 tensor byte size mismatch: {} vs {}", raw.len(), n_elems * 2);
            }
            Ok(raw
                .chunks_exact(2)
                .map(|ch| f32::from_bits((u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16))
                .collect())
        }
        "F16" => {
            if raw.len() != n_elems * 2 {
                bail!("F16 tensor byte size mismatch: {} vs {}", raw.len(), n_elems * 2);
            }
            Ok(raw
                .chunks_exact(2)
                .map(|ch| f16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32())
                .collect())
        }
        other => bail!("Unsupported control vector dtype '{}' (use F32, BF16, or F16)", other),
    }
}

/// Parse CLI `--control-vector-layers "10:36"` (inclusive logical layer range) or `"15"`.
pub fn parse_layer_range(spec: &str, max_layers: usize) -> Result<(usize, usize)> {
    let s = spec.trim();
    if s.is_empty() {
        return Ok((0, max_layers.saturating_sub(1)));
    }
    if let Some((a, b)) = s.split_once(':').or_else(|| s.split_once("..=")).or_else(|| s.split_once('-')) {
        let lo = if a.trim().is_empty() { 0 } else { a.trim().parse::<usize>()? };
        let hi = if b.trim().is_empty() {
            max_layers.saturating_sub(1)
        } else {
            b.trim().parse::<usize>()?
        };
        if lo > hi {
            bail!("Invalid control vector layer range '{}': start {} > end {}", spec, lo, hi);
        }
        Ok((lo.min(max_layers.saturating_sub(1)), hi.min(max_layers.saturating_sub(1))))
    } else {
        let idx = s.parse::<usize>()?.min(max_layers.saturating_sub(1));
        Ok((idx, idx))
    }
}

/// GPU-resident Runtime Control Vector with CUDA-Graph-safe dynamic per-block scale buffer.
pub struct RuntimeControlVector {
    pub path: PathBuf,
    pub mode: SteerMode,
    pub num_blocks: usize,
    pub scale: f32,
    /// Temporary runtime multiplier (e.g. `0.0` during `LoopGuard` escape or PI damping) without mutating `scale`.
    pub temp_scale_mult: f32,
    /// Optional global override for the cosine diode gate threshold `tau_c` (`None` = use baked `proj_tau_f32`).
    pub threshold_override: Option<f32>,
    pub layer_start: usize,
    pub layer_end: usize,
    pub has_block: Vec<bool>,
    pub block_to_logical_layer: Vec<usize>,
    pub proj_rank_per_block: Vec<usize>,
    pub proj_max_rank: usize,
    pub proj_tau_f32: Vec<f32>,
    pub metadata: HashMap<String, String>,
    /// For `Add`: `(num_blocks, 3, 3072)` f32. For `Project`: `(num_blocks, proj_max_rank, 3072)` f32 unit vecs.
    pub d_vecs: DeviceBuf,
    /// For `Project`: `(num_blocks, proj_max_rank)` f32 baked per-rank alphas.
    pub d_proj_alphas: Option<DeviceBuf>,
    /// `(num_blocks,)` f32 per-block effective live scale on GPU (`176 B`, CUDA-Graph safe!).
    pub d_scales: DeviceBuf,
    h_scales_pin: PinnedBuf,
    /// `(num_blocks,)` f32 per-block live cosine diode threshold on GPU (`176 B`, CUDA-Graph safe!).
    pub d_taus: DeviceBuf,
    h_taus_pin: PinnedBuf,
}

impl RuntimeControlVector {
    pub fn load(
        ctx: &Arc<CudaContext>,
        path: &Path,
        block_to_gguf_layer: &[usize],
        scale: f32,
        layer_range: Option<(usize, usize)>,
        threshold_override: Option<f32>,
    ) -> Result<Self> {
        let parsed = ParsedControlVector::from_file(path, block_to_gguf_layer)?;
        let num_blocks = parsed.num_blocks;
        let max_logical = parsed.block_to_logical_layer.iter().copied().max().unwrap_or(num_blocks.saturating_sub(1));
        let (layer_start, layer_end) = layer_range.unwrap_or((0, max_logical));

        let (d_vecs, d_proj_alphas) = match parsed.mode {
            SteerMode::Add => {
                let dv = ctx.alloc(parsed.add_f32.len() * 4)?;
                unsafe {
                    let raw = std::slice::from_raw_parts(
                        parsed.add_f32.as_ptr() as *const u8,
                        parsed.add_f32.len() * 4,
                    );
                    dv.copy_from_host(raw)?;
                }
                (dv, None)
            }
            SteerMode::Project => {
                let dv = ctx.alloc(parsed.proj_u_f32.len() * 4)?;
                let da = ctx.alloc(parsed.proj_alpha_f32.len() * 4)?;
                unsafe {
                    let raw_u = std::slice::from_raw_parts(
                        parsed.proj_u_f32.as_ptr() as *const u8,
                        parsed.proj_u_f32.len() * 4,
                    );
                    let raw_a = std::slice::from_raw_parts(
                        parsed.proj_alpha_f32.as_ptr() as *const u8,
                        parsed.proj_alpha_f32.len() * 4,
                    );
                    dv.copy_from_host(raw_u)?;
                    da.copy_from_host(raw_a)?;
                }
                (dv, Some(da))
            }
        };

        let d_scales = ctx.alloc(num_blocks * 4)?;
        let h_scales_pin = ctx.alloc_pinned(num_blocks * 4)?;
        let d_taus = ctx.alloc(num_blocks * 4)?;
        let h_taus_pin = ctx.alloc_pinned(num_blocks * 4)?;

        let mut cv = Self {
            path: path.to_path_buf(),
            mode: parsed.mode,
            num_blocks,
            scale,
            temp_scale_mult: 1.0,
            threshold_override,
            layer_start,
            layer_end,
            has_block: parsed.has_block,
            block_to_logical_layer: parsed.block_to_logical_layer,
            proj_rank_per_block: parsed.proj_rank_per_block,
            proj_max_rank: parsed.proj_max_rank,
            proj_tau_f32: parsed.proj_tau_f32,
            metadata: parsed.metadata,
            d_vecs,
            d_proj_alphas,
            d_scales,
            h_scales_pin,
            d_taus,
            h_taus_pin,
        };
        cv.sync_scales(ctx.compute_stream)?;
        cv.sync_taus(ctx.compute_stream)?;
        Ok(cv)
    }

    pub fn update_knob(
        &mut self,
        scale: f32,
        layer_range: Option<(usize, usize)>,
        threshold_override: Option<Option<f32>>,
        st: CUstream,
    ) -> Result<()> {
        self.scale = scale;
        if let Some((lo, hi)) = layer_range {
            let max_l = self.block_to_logical_layer.iter().copied().max().unwrap_or(self.num_blocks.saturating_sub(1));
            self.layer_start = lo.min(max_l);
            self.layer_end = hi.min(max_l).max(self.layer_start);
        }
        self.sync_scales(st)?;
        if let Some(new_tau) = threshold_override {
            self.threshold_override = new_tau;
            self.sync_taus(st)?;
        }
        Ok(())
    }

    /// CUDA-Graph-safe temporary scale multiplier (`176 B` async H2D write, zero KV invalidation!).
    /// Used by `LoopGuard` escape bursts and PI-coupled steering damping.
    pub fn set_temp_scale_mult(&mut self, mult: f32, st: CUstream) -> Result<()> {
        let clamped = mult.clamp(0.0, 2.0);
        if (clamped - self.temp_scale_mult).abs() <= 1e-6 {
            return Ok(());
        }
        self.temp_scale_mult = clamped;
        self.sync_scales(st)
    }

    fn sync_scales(&mut self, st: CUstream) -> Result<()> {
        let eff = self.scale * self.temp_scale_mult;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.h_scales_pin.ptr as *mut f32, self.num_blocks);
            for bi in 0..self.num_blocks {
                let lid = self.block_to_logical_layer[bi];
                let in_range = lid >= self.layer_start && lid <= self.layer_end;
                dst[bi] = if self.has_block[bi] && in_range {
                    eff
                } else {
                    0.0f32
                };
            }
        }
        self.d_scales
            .copy_from_host_async_at(0, self.h_scales_pin.ptr, self.num_blocks * 4, st)
    }

    fn sync_taus(&mut self, st: CUstream) -> Result<()> {
        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.h_taus_pin.ptr as *mut f32, self.num_blocks);
            for bi in 0..self.num_blocks {
                dst[bi] = self.threshold_override.unwrap_or_else(|| {
                    self.proj_tau_f32.get(bi).copied().unwrap_or(UNCONDITIONAL_TAU)
                });
            }
        }
        self.d_taus
            .copy_from_host_async_at(0, self.h_taus_pin.ptr, self.num_blocks * 4, st)
    }

    #[inline]
    pub fn add_vec_ptr_for_block(&self, bi: usize) -> u64 {
        self.d_vecs.byte_ptr(bi * STEER_STREAMS * STEER_DIM * 4)
    }

    #[inline]
    pub fn proj_u_ptr_for_block(&self, bi: usize) -> u64 {
        self.d_vecs.byte_ptr(bi * self.proj_max_rank * STEER_DIM * 4)
    }

    #[inline]
    pub fn proj_alpha_ptr_for_block(&self, bi: usize) -> u64 {
        self.d_proj_alphas
            .as_ref()
            .unwrap()
            .byte_ptr(bi * self.proj_max_rank * 4)
    }

    #[inline]
    pub fn scale_ptr_for_block(&self, bi: usize) -> u64 {
        self.d_scales.byte_ptr(bi * 4)
    }

    #[inline]
    pub fn tau_ptr_for_block(&self, bi: usize) -> u64 {
        self.d_taus.byte_ptr(bi * 4)
    }

    pub fn effective_threshold_summary(&self) -> Option<f32> {
        if let Some(t) = self.threshold_override {
            return Some(t);
        }
        let active_taus: Vec<f32> = (0..self.num_blocks)
            .filter(|&bi| self.has_block[bi])
            .map(|bi| self.proj_tau_f32.get(bi).copied().unwrap_or(UNCONDITIONAL_TAU))
            .filter(|&t| t > -1e8)
            .collect();
        if active_taus.is_empty() {
            None
        } else {
            Some(active_taus.iter().sum::<f32>() / active_taus.len() as f32)
        }
    }

    pub fn active_blocks_in_range(&self) -> usize {
        (0..self.num_blocks)
            .filter(|&bi| {
                let lid = self.block_to_logical_layer[bi];
                self.has_block[bi] && lid >= self.layer_start && lid <= self.layer_end
            })
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nemochonk_gguf_map() -> Vec<usize> {
        // Exact 44 physical blocks -> 40 GGUF fused layers (bi=1,3,41,43 are standalone Dense FFN blocks!)
        let mut m = Vec::with_capacity(44);
        let mut cur = 0usize;
        for bi in 0..44 {
            let is_standalone_ffn = matches!(bi, 1 | 3 | 41 | 43);
            if bi > 0 && !is_standalone_ffn {
                cur += 1;
            }
            m.push(cur);
        }
        assert_eq!(cur, 39);
        m
    }

    fn build_test_safetensors(header_json: &str, raw_bytes: &[u8]) -> Vec<u8> {
        let hb = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len() + raw_bytes.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        out.extend_from_slice(raw_bytes);
        out
    }

    #[test]
    fn parse_per_layer_bf16_and_f32_control_vectors() {
        let gmap = nemochonk_gguf_map();
        let mut raw_bf16 = Vec::with_capacity(STEER_DIM * 2);
        for d in 0..STEER_DIM {
            let v = if d == 0 { 1.5f32 } else if d == 3071 { -0.5f32 } else { 0.0f32 };
            let b = ((v.to_bits()) >> 16) as u16;
            raw_bf16.extend_from_slice(&b.to_le_bytes());
        }
        let hdr = format!(
            r#"{{"__metadata__":{{"name":"concise","license":"Mistral 5 Ecosystem Open-Weight License"}},"layers.12":{{"dtype":"BF16","shape":[3072],"data_offsets":[0,{}]}}}}"#,
            raw_bf16.len()
        );
        let blob = build_test_safetensors(&hdr, &raw_bf16);
        let parsed = ParsedControlVector::from_safetensors_bytes(&blob, &gmap).unwrap();
        assert_eq!(parsed.mode, SteerMode::Add);
        assert_eq!(parsed.active_block_count(), 1);
        assert!(parsed.has_block[12]);
        for s in 0..3 {
            let off = (12 * 3 + s) * STEER_DIM;
            assert!((parsed.add_f32[off] - 1.5).abs() < 1e-3);
            assert!((parsed.add_f32[off + 3071] + 0.5).abs() < 1e-3);
        }
        assert_eq!(parse_layer_range("10:36", 40).unwrap(), (10, 36));
        assert_eq!(parse_layer_range("18", 40).unwrap(), (18, 18));
    }

    #[test]
    fn parse_2d_gguf_and_physical_block_taus_roundtrip() {
        let gmap = nemochonk_gguf_map();
        // Build a minimal GGUF v3 with 2D [3072, 2] direction tensor + glp.indexing=physical_blocks + glp.block_taus
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_tensors = 1
        buf.extend_from_slice(&3u64.to_le_bytes()); // n_kv = 3
        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        for (k, v) in [
            ("glp.mode", "project"),
            ("glp.indexing", "physical_blocks"),
            ("glp.block_taus", "22:0.11"),
        ] {
            write_str(&mut buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
            write_str(&mut buf, v);
        }
        // Tensor: direction.22, dims = [3072, 2], F32, offset = 0
        write_str(&mut buf, "direction.22");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(STEER_DIM as u64).to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for d in 0..STEER_DIM {
            let v = if d == 0 { 1.0f32 } else { 0.0f32 };
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for d in 0..STEER_DIM {
            let v = if d == 1 { 1.5f32 } else { 0.0f32 };
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let parsed = ParsedControlVector::from_gguf_bytes(&buf, &gmap).unwrap();
        assert_eq!(parsed.mode, SteerMode::Project);
        assert_eq!(parsed.proj_max_rank, 2);
        assert_eq!(parsed.active_block_count(), 1);
        assert!(parsed.has_block[22]);
        assert!((parsed.proj_tau_f32[22] - 0.11).abs() < 1e-6);
        assert!((parsed.proj_alpha_f32[22 * 2] - 1.0).abs() < 1e-5);
        assert!((parsed.proj_alpha_f32[22 * 2 + 1] - 1.5).abs() < 1e-5);
    }

    #[test]
    fn parse_real_gguf_if_present() {
        let gmap = nemochonk_gguf_map();
        let vec_dir = Path::new("../vectors");
        if let Ok(entries) = std::fs::read_dir(vec_dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    let parsed = ParsedControlVector::from_file(&p, &gmap).unwrap();
                    assert_eq!(parsed.mode, SteerMode::Project);
                    assert!(parsed.active_block_count() >= 27);
                    assert!(parsed.proj_max_rank >= 1 && parsed.proj_max_rank <= 3);
                    println!(
                        "[GGUF Test] {} -> mode={:?}, active_blocks={}/44, max_rank={}",
                        p.file_name().unwrap().to_string_lossy(),
                        parsed.mode,
                        parsed.active_block_count(),
                        parsed.proj_max_rank
                    );
                }
            }
        }
    }
}
