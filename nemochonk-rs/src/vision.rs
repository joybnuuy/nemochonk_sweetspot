//! On-Demand Streaming Pixtral / Mistral 5 Vision Encoder (`vision_mxfp8.zstpack`).
//!
//! Design:
//! - Zero idle VRAM (`0 MB`) and negligible idle RAM (`~40 KB` manifest metadata) during text-only inference.
//! - When images arrive (OpenAI `image_url` data URI / local path or CLI `--image`), streams all 30 ViT layers
//!   from `vision_mxfp8.zstpack` one layer at a time through a single reusable `~56 MB` GPU weight buffer,
//!   overlapped with background Zstd decompression on Rayon.
//! - Runs exact Mistral 5 / Pixtral math:
//!   - Bicubic resize preserving aspect ratio, rounded to multiples of `patch_size * spatial_merge_size = 28`
//!     (clamped to `[28, 1540]`), CLIP RGB mean/std normalization
//!   - `patch_conv` (`[2048, 3, 14, 14]`) -> `ln_pre` RMSNorm (`eps = 1e-5`)
//!   - 30 ViT layers: RMSNorm -> `wq/wk/wv` (MXFP8) -> Native Mistral 2D interleaved complex RoPE ->
//!     Flash-tiled bidirectional self-attention (0 extra `N^2` VRAM) -> `wo` -> residual ->
//!     RMSNorm -> SwiGLU (`w1/w3/w2`, MXFP8) -> residual
//!   - Projector: `pre_mm_projector_norm` -> `Mistral3PatchMerger` (`2x2` `F.unfold` `(c, dh, dw)` -> `[2048, 8192]`) ->
//!     `vision_language_adapter.w_in` `[3072, 2048]` -> `GELU(tanh)` -> `vision_language_adapter.w_out` `[3072, 3072]`
//! - Frees every GPU & host vision buffer immediately on return so the LLM's 16 GB VRAM budget is untouched.

use crate::cuda::{CudaContext, DeviceBuf};
use crate::loader::{decode_trunk_blob, DecodedTrunkTensor, SweetSpotPack, TrunkTensorMeta};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use crossbeam_channel::bounded;
use image::imageops::FilterType;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

pub const VISION_DIM: usize = 2048;
pub const VISION_INTER: usize = 6144;
pub const VISION_LAYERS: usize = 30;
pub const VISION_HEADS: usize = 16;
pub const VISION_HEAD_DIM: usize = 128;
pub const VISION_PATCH_SIZE: usize = 14;
pub const VISION_MERGE_SIZE: usize = 2;
pub const VISION_MAX_IMAGE_SIZE: usize = 1540;
pub const VISION_ROPE_THETA: f32 = 10000.0;
pub const VISION_LLM_DIM: usize = 3072;

// OpenAI CLIP RGB normalization statistics used by Pixtral / Mistral 3 / Mistral 5
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Zero-VRAM handle kept on `NemoChonkEngine` for on-demand vision encoding.
#[derive(Clone)]
pub struct VisionSpec {
    pub vision_path: PathBuf,
    pub tensors: Arc<HashMap<String, TrunkTensorMeta>>,
    pub max_image_size: usize,
}

impl VisionSpec {
    pub fn from_pack(pack: &SweetSpotPack) -> Option<Self> {
        if pack.manifest.vision.is_empty() || !pack.vision_path.exists() {
            return None;
        }
        Some(Self {
            vision_path: pack.vision_path.clone(),
            tensors: Arc::new(pack.manifest.vision.clone()),
            max_image_size: VISION_MAX_IMAGE_SIZE,
        })
    }
}

/// Raw image source (base64 data URL, file path, or raw image bytes).
#[derive(Clone, Debug)]
pub enum ImageInput {
    Bytes(Vec<u8>),
    Path(PathBuf),
}

impl ImageInput {
    /// Parse an OpenAI `image_url` string (`data:image/...;base64,...`, `file:///...`, or local path).
    pub fn from_url_or_path(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if let Some(rest) = trimmed.strip_prefix("data:") {
            let comma = rest
                .find(',')
                .ok_or_else(|| anyhow!("Malformed data: image URL (missing comma)"))?;
            let meta = &rest[..comma];
            let payload = &rest[comma + 1..];
            if !meta.to_ascii_lowercase().contains(";base64") {
                bail!("Only base64-encoded data: image URLs are supported");
            }
            let cleaned: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&cleaned)
                .context("Failed to base64-decode image data URL")?;
            return Ok(Self::Bytes(bytes));
        }
        if let Some(rest) = trimmed.strip_prefix("file://") {
            let path_str = if cfg!(windows) {
                rest.trim_start_matches('/')
            } else {
                rest
            };
            let decoded = percent_decode_simple(path_str);
            return Ok(Self::Path(PathBuf::from(decoded)));
        }
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            bail!(
                "Remote HTTP(S) image URLs are not fetched directly by the offline server; pass a data:image/...;base64,... URI or local file path."
            );
        }
        Ok(Self::Path(PathBuf::from(trimmed)))
    }

    pub fn load_bytes(&self) -> Result<Vec<u8>> {
        match self {
            Self::Bytes(b) => Ok(b.clone()),
            Self::Path(p) => {
                std::fs::read(p).with_context(|| format!("Failed to read image file {}", p.display()))
            }
        }
    }
}

fn percent_decode_simple(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// CPU-decoded & patchified image ready for ViT encoding.
pub struct PreprocessedImage {
    pub orig_w: usize,
    pub orig_h: usize,
    pub resized_w: usize,
    pub resized_h: usize,
    pub h_p: usize,       // resized_h / 14
    pub w_p: usize,       // resized_w / 14
    pub grid_h: usize,    // h_p / 2 (merged rows)
    pub grid_w: usize,    // w_p / 2 (merged cols)
    pub hash64: u64,      // content hash for KV prefix-reuse safety
    pub patches: Vec<f32>, // (h_p * w_p, 3 * 14 * 14 = 588) in (c, py, px) order
}

impl PreprocessedImage {
    pub fn num_patches(&self) -> usize {
        self.h_p * self.w_p
    }
    pub fn num_merged_tokens(&self) -> usize {
        self.grid_h * self.grid_w
    }
}

/// Encoded image embeddings in LLM hidden space (`[grid_h * grid_w, 3072]` BF16).
#[derive(Clone)]
pub struct EncodedImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub hash64: u64,
    /// Row-major `(grid_h * grid_w, 3072)` BF16 embeddings corresponding 1-to-1 with `[IMG]` tokens.
    pub embeds_bf16: Vec<u16>,
}

/// Compute resized dimensions `(new_w, new_h)` matching Pixtral / Mistral 3/5 rules:
/// - Preserve aspect ratio if `max(w, h) > max_edge`
/// - Round up to a multiple of `patch_size * spatial_merge_size = 28`, clamped to `[28, max_edge]`.
pub fn compute_vision_dims(orig_w: usize, orig_h: usize, max_edge: usize) -> (usize, usize) {
    let div = VISION_PATCH_SIZE * VISION_MERGE_SIZE; // 28
    let cap = (max_edge / div).max(1) * div;
    let mut tw = orig_w.max(1);
    let mut th = orig_h.max(1);
    if tw > cap || th > cap {
        let scale = (cap as f64) / (tw.max(th) as f64);
        tw = ((tw as f64) * scale).round().max(1.0) as usize;
        th = ((th as f64) * scale).round().max(1.0) as usize;
    }
    let new_w = (((tw + div - 1) / div) * div).clamp(div, cap);
    let new_h = (((th + div - 1) / div) * div).clamp(div, cap);
    (new_w, new_h)
}

/// Decode raw image bytes (PNG/JPEG/WebP/BMP/GIF), resize, CLIP-normalize, and patchify.
pub fn preprocess_image_bytes(raw_bytes: &[u8], max_edge: usize) -> Result<PreprocessedImage> {
    let hash64 = fnv1a_64_bytes(raw_bytes);
    let dyn_img = image::load_from_memory(raw_bytes).context("Failed to decode image bytes")?;
    let rgb = dyn_img.to_rgb8();
    let orig_w = rgb.width() as usize;
    let orig_h = rgb.height() as usize;
    let (new_w, new_h) = compute_vision_dims(orig_w, orig_h, max_edge);

    let resized = if new_w != orig_w || new_h != orig_h {
        image::imageops::resize(&rgb, new_w as u32, new_h as u32, FilterType::CatmullRom)
    } else {
        rgb
    };
    let raw_rgb = resized.as_raw();

    let h_p = new_h / VISION_PATCH_SIZE;
    let w_p = new_w / VISION_PATCH_SIZE;
    let n_p = h_p * w_p;
    let patch_dim = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE; // 588
    let mut patches = vec![0.0f32; n_p * patch_dim];

    patches
        .par_chunks_mut(patch_dim)
        .enumerate()
        .for_each(|(p_idx, dst)| {
            let py0 = (p_idx / w_p) * VISION_PATCH_SIZE;
            let px0 = (p_idx % w_p) * VISION_PATCH_SIZE;
            for c in 0..3usize {
                let mean = CLIP_MEAN[c];
                let inv_std = 1.0f32 / CLIP_STD[c];
                let c_off = c * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
                for dy in 0..VISION_PATCH_SIZE {
                    let row_base = ((py0 + dy) * new_w + px0) * 3 + c;
                    let d_row = c_off + dy * VISION_PATCH_SIZE;
                    for dx in 0..VISION_PATCH_SIZE {
                        let px = raw_rgb[row_base + dx * 3] as f32 * (1.0f32 / 255.0f32);
                        dst[d_row + dx] = (px - mean) * inv_std;
                    }
                }
            }
        });

    Ok(PreprocessedImage {
        orig_w,
        orig_h,
        resized_w: new_w,
        resized_h: new_h,
        h_p,
        w_p,
        grid_h: h_p / VISION_MERGE_SIZE,
        grid_w: w_p / VISION_MERGE_SIZE,
        hash64,
        patches,
    })
}

// ---------------------------------------------------------------------------
// Streamed Host-Decoded Vision Layer Bundle (freed right after GPU upload!)
// ---------------------------------------------------------------------------
struct HostMxFp8 {
    rows: usize,
    cols: usize,
    data: Vec<u8>,
    scales: Vec<u8>,
}

struct HostVisionLayer {
    attn_norm: Vec<u8>, // (2048,) bf16
    wq: HostMxFp8,      // (2048, 2048)
    wk: HostMxFp8,      // (2048, 2048)
    wv: HostMxFp8,      // (2048, 2048)
    wo: HostMxFp8,      // (2048, 2048)
    ffn_norm: Vec<u8>,  // (2048,) bf16
    w1: HostMxFp8,      // (6144, 2048)
    w2: HostMxFp8,      // (2048, 6144)
    w3: HostMxFp8,      // (6144, 2048)
}

struct HostVisionProjector {
    pre_norm: Vec<u8>,    // (2048,) bf16
    merge_w: HostMxFp8,   // (2048, 8192)
    w_in: HostMxFp8,      // (3072, 2048)
    w_out: HostMxFp8,     // (3072, 3072)
}

fn read_raw_blobs(
    fp: &mut File,
    manifest: &HashMap<String, TrunkTensorMeta>,
    names: &[String],
) -> Result<Vec<(String, TrunkTensorMeta, Vec<u8>)>> {
    let mut items: Vec<(u64, String, TrunkTensorMeta)> = Vec::with_capacity(names.len());
    for n in names {
        let meta = manifest
            .get(n)
            .ok_or_else(|| anyhow!("Missing vision tensor '{}' in manifest", n))?
            .clone();
        items.push((meta.offset, n.clone(), meta));
    }
    items.sort_by_key(|x| x.0);
    let mut out = Vec::with_capacity(items.len());
    for (off, n, meta) in items {
        fp.seek(SeekFrom::Start(off))?;
        let mut blob = vec![0u8; meta.comp_len];
        fp.read_exact(&mut blob)?;
        out.push((n, meta, blob));
    }
    Ok(out)
}

fn decode_batch_parallel(
    blobs: Vec<(String, TrunkTensorMeta, Vec<u8>)>,
) -> Result<HashMap<String, DecodedTrunkTensor>> {
    let decoded: Result<Vec<(String, DecodedTrunkTensor)>> = blobs
        .into_par_iter()
        .map(|(n, meta, blob)| {
            let t = decode_trunk_blob(&meta, &blob)
                .with_context(|| format!("Decoding vision tensor {}", n))?;
            Ok((n, t))
        })
        .collect();
    let mut map = HashMap::new();
    for (k, v) in decoded? {
        map.insert(k, v);
    }
    Ok(map)
}

fn take_raw(map: &mut HashMap<String, DecodedTrunkTensor>, name: &str) -> Result<Vec<u8>> {
    match map
        .remove(name)
        .ok_or_else(|| anyhow!("Missing decoded vision tensor {}", name))?
    {
        DecodedTrunkTensor::Raw { bytes, .. } => Ok(bytes),
        _ => bail!("Expected Raw tensor for {}", name),
    }
}

fn take_mx(map: &mut HashMap<String, DecodedTrunkTensor>, name: &str) -> Result<HostMxFp8> {
    match map
        .remove(name)
        .ok_or_else(|| anyhow!("Missing decoded vision tensor {}", name))?
    {
        DecodedTrunkTensor::MxFp8 {
            rows,
            cols,
            data,
            scales,
        } => Ok(HostMxFp8 {
            rows,
            cols,
            data,
            scales,
        }),
        _ => bail!("Expected MxFp8 tensor for {}", name),
    }
}

/// Helper to launch `mxfp8_gemm_tc32_l2_sm120` on arbitrary `(M, N, K)` (requires `K % 64 == 0`).
fn launch_vision_mxfp8(
    ctx: &CudaContext,
    x_ptr: u64,
    w_d_ptr: u64,
    w_s_ptr: u64,
    out_ptr: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let st = ctx.compute_stream;
    let f = ctx.k.mxfp8_gemm_tc32_l2;
    let mut xp = x_ptr;
    let mut wp = w_d_ptr;
    let mut sp = w_s_ptr;
    let mut op = out_ptr;
    let mut m_i = m as i32;
    let mut n_i = n as i32;
    let mut k_i = k as i32;
    let mut relu2 = 0i32;
    let mut args: [*mut c_void; 8] = [
        &mut xp as *mut _ as *mut c_void,
        &mut wp as *mut _ as *mut c_void,
        &mut sp as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut m_i as *mut _ as *mut c_void,
        &mut n_i as *mut _ as *mut c_void,
        &mut k_i as *mut _ as *mut c_void,
        &mut relu2 as *mut _ as *mut c_void,
    ];
    let gx = ((m + 31) / 32) as u32;
    let gy = ((n + 63) / 64) as u32;
    unsafe { ctx.launch(f, (gx, gy, 1), (128, 1, 1), 0, st, &mut args) }
}

fn launch_vision_rmsnorm(
    ctx: &CudaContext,
    x_ptr: u64,
    w_ptr: u64,
    out_ptr: u64,
    t: usize,
    d: usize,
) -> Result<()> {
    let st = ctx.compute_stream;
    let f = ctx.k.rms_norm_bf16_in;
    let mut xp = x_ptr;
    let mut wp = w_ptr;
    let mut op = out_ptr;
    let mut d_i = d as i32;
    let mut args: [*mut c_void; 4] = [
        &mut xp as *mut _ as *mut c_void,
        &mut wp as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut d_i as *mut _ as *mut c_void,
    ];
    unsafe { ctx.launch(f, (t as u32, 1, 1), (256, 1, 1), 0, st, &mut args) }
}

fn launch_vision_add(ctx: &CudaContext, a_ptr: u64, b_ptr: u64, out_ptr: u64, n: usize) -> Result<()> {
    let st = ctx.compute_stream;
    let f = ctx.k.add_bf16;
    let mut ap = a_ptr;
    let mut bp = b_ptr;
    let mut op = out_ptr;
    let mut n_i = n as i32;
    let mut args: [*mut c_void; 4] = [
        &mut ap as *mut _ as *mut c_void,
        &mut bp as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut n_i as *mut _ as *mut c_void,
    ];
    let gx = ((n + 255) / 256) as u32;
    unsafe { ctx.launch(f, (gx, 1, 1), (256, 1, 1), 0, st, &mut args) }
}

/// Encode 1 or more preprocessed images on demand in a single streamed pass through `vision_mxfp8.zstpack`.
/// All temporary GPU & host vision buffers are freed before returning (0 MB retained VRAM!).
pub fn encode_preprocessed_on_demand(
    ctx: &CudaContext,
    spec: &VisionSpec,
    imgs: &[PreprocessedImage],
) -> Result<Vec<EncodedImage>> {
    if imgs.is_empty() {
        return Ok(Vec::new());
    }
    let t0 = Instant::now();
    let st = ctx.compute_stream;

    // 1. Load stem (`patch_conv` + `ln_pre`) synchronously, then launch background streaming thread
    //    that reads & Rayon-decompresses layers 0..30 + projector ahead of the GPU!
    let mut fp = File::open(&spec.vision_path)
        .with_context(|| format!("Failed to open vision pack {}", spec.vision_path.display()))?;
    let stem_names = vec![
        "vision_encoder.patch_conv.weight".to_string(),
        "vision_encoder.ln_pre.weight".to_string(),
    ];
    let stem_blobs = read_raw_blobs(&mut fp, &spec.tensors, &stem_names)?;
    let mut stem_map = decode_batch_parallel(stem_blobs)?;
    let patch_conv_w = take_raw(&mut stem_map, "vision_encoder.patch_conv.weight")?;
    let ln_pre_w = take_raw(&mut stem_map, "vision_encoder.ln_pre.weight")?;
    drop(stem_map);

    enum StreamMsg {
        Layer(usize, HostVisionLayer),
        Projector(HostVisionProjector),
        Err(String),
    }
    let (tx, rx) = bounded::<StreamMsg>(1);
    let bg_path = spec.vision_path.clone();
    let bg_tensors = spec.tensors.clone();
    let loader_thread = thread::spawn(move || {
        let res: Result<()> = (|| {
            let mut f = File::open(&bg_path)?;
            for l in 0..VISION_LAYERS {
                let p = format!("vision_encoder.transformer.layers.{}", l);
                let names = vec![
                    format!("{}.attention_norm.weight", p),
                    format!("{}.attention.wq.weight", p),
                    format!("{}.attention.wk.weight", p),
                    format!("{}.attention.wv.weight", p),
                    format!("{}.attention.wo.weight", p),
                    format!("{}.ffn_norm.weight", p),
                    format!("{}.feed_forward.w1.weight", p),
                    format!("{}.feed_forward.w2.weight", p),
                    format!("{}.feed_forward.w3.weight", p),
                ];
                let blobs = read_raw_blobs(&mut f, &bg_tensors, &names)?;
                let mut m = decode_batch_parallel(blobs)?;
                let layer = HostVisionLayer {
                    attn_norm: take_raw(&mut m, &names[0])?,
                    wq: take_mx(&mut m, &names[1])?,
                    wk: take_mx(&mut m, &names[2])?,
                    wv: take_mx(&mut m, &names[3])?,
                    wo: take_mx(&mut m, &names[4])?,
                    ffn_norm: take_raw(&mut m, &names[5])?,
                    w1: take_mx(&mut m, &names[6])?,
                    w2: take_mx(&mut m, &names[7])?,
                    w3: take_mx(&mut m, &names[8])?,
                };
                if tx.send(StreamMsg::Layer(l, layer)).is_err() {
                    return Ok(());
                }
            }
            let pnames = vec![
                "pre_mm_projector_norm.weight".to_string(),
                "patch_merger.merging_layer.weight".to_string(),
                "vision_language_adapter.w_in.weight".to_string(),
                "vision_language_adapter.w_out.weight".to_string(),
            ];
            let pblobs = read_raw_blobs(&mut f, &bg_tensors, &pnames)?;
            let mut pm = decode_batch_parallel(pblobs)?;
            let proj = HostVisionProjector {
                pre_norm: take_raw(&mut pm, &pnames[0])?,
                merge_w: take_mx(&mut pm, &pnames[1])?,
                w_in: take_mx(&mut pm, &pnames[2])?,
                w_out: take_mx(&mut pm, &pnames[3])?,
            };
            let _ = tx.send(StreamMsg::Projector(proj));
            Ok(())
        })();
        if let Err(e) = res {
            let _ = tx.send(StreamMsg::Err(format!("{:#}", e)));
        }
    });

    // 2. Run stem (`patch_conv` + `ln_pre`) for each image and store per-image `x` in VRAM
    //    (at 560x560, 1 image `x` is only 6.5 MB; even 1540x1540 is 49 MB!).
    let max_np = imgs.iter().map(|im| im.num_patches()).max().unwrap_or(1);
    let mut d_xs: Vec<DeviceBuf> = Vec::with_capacity(imgs.len());
    {
        let d_conv_w = ctx.alloc(patch_conv_w.len())?;
        d_conv_w.copy_from_host(&patch_conv_w)?;
        let d_ln_pre = ctx.alloc(ln_pre_w.len())?;
        d_ln_pre.copy_from_host(&ln_pre_w)?;
        let d_patches = ctx.alloc(max_np * 588 * 4)?;
        let d_tmp_conv = ctx.alloc(max_np * VISION_DIM * 2)?;

        for im in imgs {
            let n_p = im.num_patches();
            let p_bytes = unsafe {
                std::slice::from_raw_parts(im.patches.as_ptr() as *const u8, im.patches.len() * 4)
            };
            d_patches.copy_from_host_async_at(0, p_bytes.as_ptr(), p_bytes.len(), st)?;

            let f_conv = ctx.k.vision_patch_conv;
            let mut pp = d_patches.ptr;
            let mut wp = d_conv_w.ptr;
            let mut op = d_tmp_conv.ptr;
            let mut np_i = n_p as i32;
            let mut od_i = VISION_DIM as i32;
            let mut id_i = (3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE) as i32;
            let mut args: [*mut c_void; 6] = [
                &mut pp as *mut _ as *mut c_void,
                &mut wp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut od_i as *mut _ as *mut c_void,
                &mut id_i as *mut _ as *mut c_void,
            ];
            let gx = ((VISION_DIM + 7) / 8) as u32;
            unsafe { ctx.launch(f_conv, (gx, n_p as u32, 1), (256, 1, 1), 0, st, &mut args)?; }

            let d_x = ctx.alloc(n_p * VISION_DIM * 2)?;
            launch_vision_rmsnorm(ctx, d_tmp_conv.ptr, d_ln_pre.ptr, d_x.ptr, n_p, VISION_DIM)?;
            d_xs.push(d_x);
        }
        ctx.sync_compute()?;
        // d_conv_w, d_ln_pre, d_patches, d_tmp_conv freed here!
    }

    // 3. Allocate ONE reusable streamed layer buffer (~56 MB) + aliased activation scratch:
    //    `d_buf_a` holds (Q | K | V) during attention AND `gate` (6144) during FFN!
    //    `d_buf_b` holds `up` (6144) during FFN AND `(normed | attn_out | proj_out)` during attention!
    let proj_host: HostVisionProjector;
    {
        let d_norm_w = ctx.alloc(VISION_DIM * 2)?;
        let d_qkv_d = ctx.alloc(VISION_DIM * VISION_DIM)?;         // 4 MB reusable (2048x2048)
        let d_qkv_s = ctx.alloc(VISION_DIM * (VISION_DIM / 32))?;  // 128 KB
        let d_wk_d = ctx.alloc(VISION_DIM * VISION_DIM)?;
        let d_wk_s = ctx.alloc(VISION_DIM * (VISION_DIM / 32))?;
        let d_wv_d = ctx.alloc(VISION_DIM * VISION_DIM)?;
        let d_wv_s = ctx.alloc(VISION_DIM * (VISION_DIM / 32))?;
        let d_wo_d = ctx.alloc(VISION_DIM * VISION_DIM)?;
        let d_wo_s = ctx.alloc(VISION_DIM * (VISION_DIM / 32))?;
        let d_w1_d = ctx.alloc(VISION_INTER * VISION_DIM)?;        // 12 MB
        let d_w1_s = ctx.alloc(VISION_INTER * (VISION_DIM / 32))?; // 384 KB
        let d_w2_d = ctx.alloc(VISION_DIM * VISION_INTER)?;        // 12 MB
        let d_w2_s = ctx.alloc(VISION_DIM * (VISION_INTER / 32))?; // 384 KB
        let d_w3_d = ctx.alloc(VISION_INTER * VISION_DIM)?;        // 12 MB
        let d_w3_s = ctx.alloc(VISION_INTER * (VISION_DIM / 32))?; // 384 KB
        let d_ffn_nw = ctx.alloc(VISION_DIM * 2)?;

        let d_normed = ctx.alloc(max_np * VISION_DIM * 2)?;   // (max_np, 2048) bf16
        let d_buf_a = ctx.alloc(max_np * VISION_INTER * 2)?;  // (max_np, 6144) -> Q|K|V or gate
        let d_buf_b = ctx.alloc(max_np * VISION_INTER * 2)?;  // (max_np, 6144) -> attn_out|sub_out or up

        for expected_l in 0..VISION_LAYERS {
            let layer = match rx.recv().context("Vision loader channel closed early")? {
                StreamMsg::Layer(l, lay) => {
                    if l != expected_l {
                        bail!("Out-of-order vision layer {} != {}", l, expected_l);
                    }
                    lay
                }
                StreamMsg::Err(e) => bail!("Vision loader thread failed: {}", e),
                StreamMsg::Projector(_) => bail!("Unexpected projector before layer {}", expected_l),
            };

            // Upload layer weights asynchronously onto compute_stream
            d_norm_w.copy_from_host_async_at(0, layer.attn_norm.as_ptr(), layer.attn_norm.len(), st)?;
            d_qkv_d.copy_from_host_async_at(0, layer.wq.data.as_ptr(), layer.wq.data.len(), st)?;
            d_qkv_s.copy_from_host_async_at(0, layer.wq.scales.as_ptr(), layer.wq.scales.len(), st)?;
            d_wk_d.copy_from_host_async_at(0, layer.wk.data.as_ptr(), layer.wk.data.len(), st)?;
            d_wk_s.copy_from_host_async_at(0, layer.wk.scales.as_ptr(), layer.wk.scales.len(), st)?;
            d_wv_d.copy_from_host_async_at(0, layer.wv.data.as_ptr(), layer.wv.data.len(), st)?;
            d_wv_s.copy_from_host_async_at(0, layer.wv.scales.as_ptr(), layer.wv.scales.len(), st)?;
            d_wo_d.copy_from_host_async_at(0, layer.wo.data.as_ptr(), layer.wo.data.len(), st)?;
            d_wo_s.copy_from_host_async_at(0, layer.wo.scales.as_ptr(), layer.wo.scales.len(), st)?;
            d_ffn_nw.copy_from_host_async_at(0, layer.ffn_norm.as_ptr(), layer.ffn_norm.len(), st)?;
            d_w1_d.copy_from_host_async_at(0, layer.w1.data.as_ptr(), layer.w1.data.len(), st)?;
            d_w1_s.copy_from_host_async_at(0, layer.w1.scales.as_ptr(), layer.w1.scales.len(), st)?;
            d_w2_d.copy_from_host_async_at(0, layer.w2.data.as_ptr(), layer.w2.data.len(), st)?;
            d_w2_s.copy_from_host_async_at(0, layer.w2.scales.as_ptr(), layer.w2.scales.len(), st)?;
            d_w3_d.copy_from_host_async_at(0, layer.w3.data.as_ptr(), layer.w3.data.len(), st)?;
            d_w3_s.copy_from_host_async_at(0, layer.w3.scales.as_ptr(), layer.w3.scales.len(), st)?;

            for (im_idx, im) in imgs.iter().enumerate() {
                let n_p = im.num_patches();
                let x_ptr = d_xs[im_idx].ptr;
                let slice_bytes = n_p * VISION_DIM * 2;
                let q_ptr = d_buf_a.byte_ptr(0);
                let k_ptr = d_buf_a.byte_ptr(slice_bytes);
                let v_ptr = d_buf_a.byte_ptr(slice_bytes * 2);
                let attn_o_ptr = d_buf_b.byte_ptr(0);
                let sub_out_ptr = d_buf_b.byte_ptr(slice_bytes);

                // Attention block
                launch_vision_rmsnorm(ctx, x_ptr, d_norm_w.ptr, d_normed.ptr, n_p, VISION_DIM)?;
                launch_vision_mxfp8(ctx, d_normed.ptr, d_qkv_d.ptr, d_qkv_s.ptr, q_ptr, n_p, VISION_DIM, VISION_DIM)?;
                launch_vision_mxfp8(ctx, d_normed.ptr, d_wk_d.ptr, d_wk_s.ptr, k_ptr, n_p, VISION_DIM, VISION_DIM)?;
                launch_vision_mxfp8(ctx, d_normed.ptr, d_wv_d.ptr, d_wv_s.ptr, v_ptr, n_p, VISION_DIM, VISION_DIM)?;

                // Native Mistral 2D interleaved RoPE in-place on Q, K
                {
                    let f_rope = ctx.k.vision_rope2d;
                    let mut qp = q_ptr;
                    let mut kp = k_ptr;
                    let mut wp_i = im.w_p as i32;
                    let mut nh_i = VISION_HEADS as i32;
                    let mut hd_i = VISION_HEAD_DIM as i32;
                    let mut th_f = VISION_ROPE_THETA;
                    let mut args: [*mut c_void; 6] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut kp as *mut _ as *mut c_void,
                        &mut wp_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                    ];
                    unsafe { ctx.launch(f_rope, (n_p as u32, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
                }

                // Tiled bidirectional multi-head self-attention (head_dim=128)
                {
                    let f_attn = ctx.k.vision_attn_full;
                    let mut qp = q_ptr;
                    let mut kp = k_ptr;
                    let mut vp = v_ptr;
                    let mut op = attn_o_ptr;
                    let mut np_i = n_p as i32;
                    let mut nh_i = VISION_HEADS as i32;
                    let mut sc_f = 1.0f32 / (VISION_HEAD_DIM as f32).sqrt();
                    let mut args: [*mut c_void; 7] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut kp as *mut _ as *mut c_void,
                        &mut vp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut np_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut sc_f as *mut _ as *mut c_void,
                    ];
                    let gx = ((n_p + 3) / 4) as u32;
                    unsafe {
                        ctx.launch(f_attn, (gx, VISION_HEADS as u32, 1), (128, 1, 1), 0, st, &mut args)?;
                    }
                }

                launch_vision_mxfp8(ctx, attn_o_ptr, d_wo_d.ptr, d_wo_s.ptr, sub_out_ptr, n_p, VISION_DIM, VISION_DIM)?;
                launch_vision_add(ctx, x_ptr, sub_out_ptr, x_ptr, n_p * VISION_DIM)?;

                // FFN block (SwiGLU: w2(silu(w1(normed)) * w3(normed)))
                launch_vision_rmsnorm(ctx, x_ptr, d_ffn_nw.ptr, d_normed.ptr, n_p, VISION_DIM)?;
                launch_vision_mxfp8(ctx, d_normed.ptr, d_w1_d.ptr, d_w1_s.ptr, d_buf_a.ptr, n_p, VISION_INTER, VISION_DIM)?;
                launch_vision_mxfp8(ctx, d_normed.ptr, d_w3_d.ptr, d_w3_s.ptr, d_buf_b.ptr, n_p, VISION_INTER, VISION_DIM)?;
                {
                    let f_swi = ctx.k.vision_swiglu;
                    let n_el = n_p * VISION_INTER;
                    let mut gp = d_buf_a.ptr;
                    let mut up = d_buf_b.ptr;
                    let mut op = d_buf_a.ptr;
                    let mut n_i = n_el as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut gp as *mut _ as *mut c_void,
                        &mut up as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    let gx = ((n_el + 255) / 256) as u32;
                    unsafe { ctx.launch(f_swi, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
                }
                launch_vision_mxfp8(ctx, d_buf_a.ptr, d_w2_d.ptr, d_w2_s.ptr, d_normed.ptr, n_p, VISION_DIM, VISION_INTER)?;
                launch_vision_add(ctx, x_ptr, d_normed.ptr, x_ptr, n_p * VISION_DIM)?;
            }
            ctx.sync_compute()?;
        }

        proj_host = match rx.recv().context("Vision loader channel closed before projector")? {
            StreamMsg::Projector(p) => p,
            StreamMsg::Err(e) => bail!("Vision loader thread failed on projector: {}", e),
            StreamMsg::Layer(l, _) => bail!("Unexpected extra vision layer {}", l),
        };
        // All reusable layer weight & FFN activation buffers drop & cuMemFree here!
    }

    let _ = loader_thread.join();
    let proj = proj_host;

    // 4. Multimodal Projector (`pre_mm_projector_norm` -> `Mistral3PatchMerger` -> `w_in` -> `GELU(tanh)` -> `w_out`)
    let mut encoded = Vec::with_capacity(imgs.len());
    {
        let max_nm = imgs.iter().map(|im| im.num_merged_tokens()).max().unwrap_or(1);
        let d_pre_nw = ctx.alloc(proj.pre_norm.len())?;
        d_pre_nw.copy_from_host(&proj.pre_norm)?;
        let d_merge_d = ctx.alloc(proj.merge_w.data.len())?;
        let d_merge_s = ctx.alloc(proj.merge_w.scales.len())?;
        d_merge_d.copy_from_host(&proj.merge_w.data)?;
        d_merge_s.copy_from_host(&proj.merge_w.scales)?;
        let d_win_d = ctx.alloc(proj.w_in.data.len())?;
        let d_win_s = ctx.alloc(proj.w_in.scales.len())?;
        d_win_d.copy_from_host(&proj.w_in.data)?;
        d_win_s.copy_from_host(&proj.w_in.scales)?;
        let d_wout_d = ctx.alloc(proj.w_out.data.len())?;
        let d_wout_s = ctx.alloc(proj.w_out.scales.len())?;
        d_wout_d.copy_from_host(&proj.w_out.data)?;
        d_wout_s.copy_from_host(&proj.w_out.scales)?;

        let d_normed = ctx.alloc(max_np * VISION_DIM * 2)?;
        let d_merged_in = ctx.alloc(max_nm * (VISION_DIM * 4) * 2)?;
        let d_merged_out = ctx.alloc(max_nm * VISION_DIM * 2)?;
        let d_proj_h = ctx.alloc(max_nm * VISION_LLM_DIM * 2)?;
        let d_proj_out = ctx.alloc(max_nm * VISION_LLM_DIM * 2)?;

        for (im_idx, im) in imgs.iter().enumerate() {
            let n_p = im.num_patches();
            let n_m = im.num_merged_tokens();
            launch_vision_rmsnorm(ctx, d_xs[im_idx].ptr, d_pre_nw.ptr, d_normed.ptr, n_p, VISION_DIM)?;

            {
                let f_unfold = ctx.k.vision_patch_merge_unfold;
                let mut xp = d_normed.ptr;
                let mut op = d_merged_in.ptr;
                let mut hp_i = im.h_p as i32;
                let mut wp_i = im.w_p as i32;
                let mut d_i = VISION_DIM as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut hp_i as *mut _ as *mut c_void,
                    &mut wp_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                unsafe { ctx.launch(f_unfold, (n_m as u32, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
            }

            launch_vision_mxfp8(ctx, d_merged_in.ptr, d_merge_d.ptr, d_merge_s.ptr, d_merged_out.ptr, n_m, VISION_DIM, VISION_DIM * 4)?;
            launch_vision_mxfp8(ctx, d_merged_out.ptr, d_win_d.ptr, d_win_s.ptr, d_proj_h.ptr, n_m, VISION_LLM_DIM, VISION_DIM)?;

            {
                let f_gelu = ctx.k.vision_gelu_tanh;
                let n_el = n_m * VISION_LLM_DIM;
                let mut xp = d_proj_h.ptr;
                let mut n_i = n_el as i32;
                let mut args: [*mut c_void; 2] = [
                    &mut xp as *mut _ as *mut c_void,
                    &mut n_i as *mut _ as *mut c_void,
                ];
                let gx = ((n_el + 255) / 256) as u32;
                unsafe { ctx.launch(f_gelu, (gx, 1, 1), (256, 1, 1), 0, st, &mut args)?; }
            }

            launch_vision_mxfp8(ctx, d_proj_h.ptr, d_wout_d.ptr, d_wout_s.ptr, d_proj_out.ptr, n_m, VISION_LLM_DIM, VISION_LLM_DIM)?;
            ctx.sync_compute()?;

            let mut embeds_bf16 = vec![0u16; n_m * VISION_LLM_DIM];
            d_proj_out.copy_to_host(unsafe {
                std::slice::from_raw_parts_mut(embeds_bf16.as_mut_ptr() as *mut u8, embeds_bf16.len() * 2)
            })?;
            encoded.push(EncodedImage {
                grid_h: im.grid_h,
                grid_w: im.grid_w,
                hash64: im.hash64,
                embeds_bf16,
            });
        }
        // All projector GPU buffers & `d_xs` drop & cuMemFree here -> 0 MB retained VRAM!
    }
    drop(d_xs);

    let total_toks: usize = encoded.iter().map(|e| e.grid_h * e.grid_w).sum();
    let dims_desc: Vec<String> = imgs
        .iter()
        .map(|im| format!("{}x{}->{}x{} ({}x{}={})", im.orig_w, im.orig_h, im.resized_w, im.resized_h, im.grid_w, im.grid_h, im.num_merged_tokens()))
        .collect();
    println!(
        "[Vision] On-demand encoded {} image(s) [{}] -> {} img tokens in {:.2}s (all vision VRAM freed)",
        imgs.len(),
        dims_desc.join(", "),
        total_toks,
        t0.elapsed().as_secs_f64(),
    );
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_dims_rounding_and_cap() {
        assert_eq!(compute_vision_dims(10, 10, 1540), (28, 28));
        assert_eq!(compute_vision_dims(280, 560, 1540), (280, 560));
        assert_eq!(compute_vision_dims(300, 400, 1540), (308, 420));
        let (w, h) = compute_vision_dims(3080, 1540, 1540);
        assert_eq!(w, 1540);
        assert_eq!(h % 28, 0);
        assert!(h <= 1540 && h >= 756);
    }

    #[test]
    fn data_url_decode_and_preprocess_tiny_png() {
        // Create a valid 56x28 solid red RGB PNG in memory
        let img = image::RgbImage::from_pixel(56, 28, image::Rgb([255, 0, 0]));
        let mut png_bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png_bytes, image::ImageFormat::Png).unwrap();
        let raw = png_bytes.into_inner();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw);
        let url = format!("data:image/png;base64,{}", b64);

        let inp = ImageInput::from_url_or_path(&url).unwrap();
        let loaded = inp.load_bytes().unwrap();
        assert_eq!(loaded, raw);

        let pp = preprocess_image_bytes(&loaded, VISION_MAX_IMAGE_SIZE).unwrap();
        assert_eq!((pp.resized_w, pp.resized_h), (56, 28));
        assert_eq!((pp.h_p, pp.w_p), (2, 4));
        assert_eq!((pp.grid_h, pp.grid_w), (1, 2));
        assert_eq!(pp.patches.len(), 8 * 588);
        // Channel 0 (R=1.0) should be (1.0 - 0.48145466) / 0.26862954 ~= 1.9303
        assert!((pp.patches[0] - 1.930336).abs() < 1e-3);
        // Channel 1 (G=0.0) should be (0.0 - 0.4578275) / 0.26130258 ~= -1.7521
        assert!((pp.patches[196] - (-1.752097)).abs() < 1e-3);
    }
}
