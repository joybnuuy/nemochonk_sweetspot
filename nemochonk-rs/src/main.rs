//! Native Rust + Blackwell SM120 CUDA CLI for NemoChonk-Nano-95B-A7B-Preview.

mod caet;
mod control_vector;
mod cpu_warm;
mod cuda;
mod expert_cache;
mod kv_backup;
mod kv_cache;
mod loader;
mod model;
mod mtp;
mod nvcomp;
mod server;
mod tokenizer;
mod vision;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use expert_cache::{E8pPolicy, GcMode};
use loader::SweetSpotPack;
use model::{EngineConfig, NemoChonkEngine, PrefixMode, SamplingParams};
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::PathBuf;
use tokenizer::{ChatMessage, ChatPart};
use vision::{preprocess_image_bytes, VISION_LLM_DIM, VISION_MAX_IMAGE_SIZE};

#[derive(Parser)]
#[command(name = "nemochonk", about = "Native Rust + Blackwell SM120 engine for NemoChonk-Nano-95B")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Args, Clone)]
struct CommonArgs {
    #[arg(long, default_value = "model")]
    model_dir: PathBuf,
    #[arg(long, default_value_t = 0)]
    vram_slots: usize,
    #[arg(long, default_value_t = 0.80)]
    vram_headroom_gb: f64,
    #[arg(long, default_value_t = 0)]
    ram_slots: usize,
    /// Minimum guaranteed expert RAM cache floor (GB): never shrinks below this even when OS free RAM is low (default 2.0 GB)
    #[arg(long, default_value_t = 2.0)]
    ram_min_gb: f64,
    /// Dynamic target free OS RAM (GB): auto-expands exclusive warm victim RAM cache above --ram-min-gb when spare RAM exists and trims extra RAM when free RAM drops below this target (default 2.0 GB; 0.0 = static)
    #[arg(long, default_value_t = 2.0)]
    ram_headroom_gb: f64,
    #[arg(long, default_value_t = 1048576)]
    max_seq_len: usize,
    /// Sequence length above which Native DSA (top-2048 sparse attention) engages (<=16384 uses dense CUDA-graphed BF16-K + FP8-V!)
    #[arg(long, default_value_t = 16384)]
    dsa_thresh: usize,
    /// Number of top-scoring KV tokens attended per MQA layer when DSA is active (512..=2048; default 2048; 1024 for Max Speed)
    #[arg(long, default_value_t = 2048)]
    dsa_topk: usize,
    /// Active MoE experts per token (6..=10; default 10 lossless; 8-9 for Max Speed tail-expert pruning)
    #[arg(long, default_value_t = 10)]
    moe_active_k: usize,
    /// Host RAM budget (MB) for cold SplitZip-BF16 K + FP8/INT4 V archived KV pages before spilling to NVMe swap (~1800 MB = ~520K tok in RAM with 0 MB swap!)
    #[arg(long, default_value_t = 1800)]
    kv_ram_mb: usize,
    #[arg(long, default_value_t = 0)]
    io_threads: usize,
    #[arg(long)]
    no_unbuffered_io: bool,
    #[arg(long)]
    no_psr: bool,
    #[arg(long, default_value_t = 4)]
    psr_protect_k: usize,
    #[arg(long, default_value_t = 0.12)]
    psr_delta: f32,
    #[arg(long, default_value_t = 0.03)]
    psr_delta_min: f32,
    #[arg(long, default_value_t = 0.16)]
    psr_delta_max: f32,
    /// Disable per-layer Jaccard PI dampener + 3 structural guardrails (enabled by default with PSR)
    #[arg(long)]
    no_pi_dampener: bool,
    /// Disable Grand Canonical alpha-statistics dynamic-k routing (enabled by default at sweet-spot g=0.12, a=-0.25)
    #[arg(long)]
    no_gc_routing: bool,
    /// Explicitly enable Grand Canonical alpha-statistics dynamic-k routing (default ON; kept for backwards compatibility)
    #[arg(long)]
    gc_routing: bool,
    /// Dynamic-k routing mode: "waterfill" (default S^767 spherical water-filling w_L*p_i^2*k_IPR >= lam), "ipr" (Anderson IPR), or "alpha" (log-energy alpha-stats)
    #[arg(long, default_value = "waterfill")]
    gc_mode: String,
    /// Grand Canonical relative occupancy cutoff gamma (default 0.12 -> avg k~9.25, beats fixed k=10 on both KL & speed!)
    #[arg(long, default_value_t = 0.12)]
    gc_gamma: f32,
    /// Grand Canonical statistics parameter alpha in [-0.98, +1.0] (+1=Fermionic, 0=Classical, -0.25=gentle Bosonic)
    #[arg(long, default_value_t = -0.25, allow_hyphen_values = true)]
    gc_alpha: f32,
    /// Grand Canonical inverse temperature beta (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    gc_beta: f32,
    /// Grand Canonical surviving-weight renormalization exponent (0.0=unnormalized, 0.5=soft blend, 1.0=full renorm)
    #[arg(long, default_value_t = 0.5)]
    gc_renorm_exp: f32,
    /// Rate-Distortion Water-Filling floor lambda (drop expert iff w_L * p_i^2 * k_IPR < lambda; default 0.015 equilibrium at k*=8.8)
    #[arg(long, default_value_t = 0.015)]
    gc_lambda: f32,
    /// IPR safety factor c (for --gc-mode ipr: scale on k_IPR; for --gc-mode waterfill: optional IPR floor factor, default 0.0)
    #[arg(long, default_value_t = 0.0)]
    gc_ipr_c: f32,
    /// Online Dual-Ascent Barostat target average k (0.0=off; default 8.8 locks <k> across Code/Math/Multi/CJK with 0.05 spread!)
    #[arg(long, default_value_t = 8.8)]
    gc_target_k: f32,
    /// Online Barostat dual-ascent step size eta (default 0.04; frozen automatically during Jaccard PI dampener events)
    #[arg(long, default_value_t = 0.04)]
    gc_barostat_eta: f32,
    /// Per-layer sensitivity weights w_L: "expnorm" (automatic from exp_norm^0.35), "uniform", "descending", or 28-float CSV
    #[arg(long, default_value = "expnorm")]
    gc_layer_weights: String,
    /// Experimental HYPREX comparison: pin early MoE layers `0..N` in 4-bit VRAM (0 = off / unweighted RS-LRFU)
    #[arg(long, default_value_t = 0)]
    pin_early_layers: usize,
    #[arg(long, default_value_t = 2)]
    lookahead: usize,
    #[arg(long, default_value_t = 3)]
    mtp_k: usize,
    #[arg(long, default_value_t = 512)]
    mtp_ram_slots: usize,
    #[arg(long, default_value_t = 1.5)]
    mtp_conf_margin: f32,
    #[arg(long, default_value_t = 65536)]
    mtp_vocab_limit: usize,
    #[arg(long)]
    profile: bool,
    #[arg(long)]
    no_cuda_graphs: bool,
    /// Disable direct CPU AVX2 execution of RAM-resident warm experts (default ON: bypasses OCuLink H2D & avoids VRAM eviction)
    #[arg(long)]
    no_cpu_ram_experts: bool,
    /// Enable legacy lossless Huff-MXFP8 resident trunk compression (superseded by default E3FLIP-7B + Delta-E8M0)
    #[arg(long)]
    compress_trunk: bool,
    /// Disable default lossless E3FLIP-7B resident trunk + lm_head compression (0.0000 KLD; saves ~377 MB VRAM)
    #[arg(long)]
    no_e3flip_trunk: bool,
    /// Disable default lossless Delta-E8M0 2b/4b scale compression on resident trunk + lm_head (0.0000 KLD; saves ~60 MB VRAM)
    #[arg(long)]
    no_delta_e8m0: bool,
    /// Fraction of hot expert VRAM allocated to 2-bit E8P-512 experts (0.0 = off; superseded by on-GPU Q3 default)
    #[arg(long, default_value_t = 0.0)]
    e8p_vram_ratio: f64,
    /// Router rank threshold (0..9) above which misses load 2-bit E8P-512 instead of 4-bit MXFP4
    #[arg(long, default_value_t = 3)]
    e8p_rank_thresh: usize,
    /// Hybrid 4-bit/2-bit eviction & admission policy: rank | 2hit | transient | wild
    #[arg(long, default_value = "wild")]
    e8p_policy: String,
    /// Core-rank hits required to upgrade a 2-bit VRAM expert to 4-bit MXFP4 (0 = off; eager 2-bit drop)
    #[arg(long, default_value_t = 8)]
    e8p_promote_hits: u16,
    /// PSR bonus multiplier for warm Q3 / 2-bit E8P slots (0.85 = slight 4-bit preference; 1.0 = equal)
    #[arg(long, default_value_t = 0.85)]
    e8p_psr_scale: f32,
    /// Fraction of expert VRAM allocated to async On-GPU Eviction-Quantized Q3-H32-g128 (0.0 = Pure 4-bit; 0.45 = default 14.7dB warm tier, 0 extra SSD!)
    #[arg(long, default_value_t = 0.45)]
    evict_q3_ratio: f64,
    /// Evicted W2 quantization mode: "2d8" (default 2D-Abs8 2.5b, 12.2dB, 2.16M), "q2" (bit-planar 2b, 1.97M), or "q3" (3b, 14.8dB, 2.34M)
    #[arg(long, default_value = "2d8")]
    evict_w2_mode: String,
    /// Enable exact 14,336-expert Router-Shadow LRFU + 32-slot 4-bit selective bypass ring (auto-on with Q3)
    #[arg(long)]
    rs_lrfu: bool,
    /// Optional runtime control vector (.safetensors or .gguf) for activation steering
    #[arg(long)]
    control_vector: Option<PathBuf>,
    /// Runtime control vector scalar strength (0.0 = bypassed; default 1.0 when --control-vector is set)
    #[arg(long, default_value_t = 1.0)]
    control_vector_scale: f32,
    /// Optional inclusive physical block range for control vector steering (e.g. "12:34")
    #[arg(long)]
    control_vector_layers: Option<String>,
    /// Optional cosine diode gate threshold tau_c override (omit to use baked GGUF taus; -1e9 forces unconditional GLP v3)
    #[arg(long, allow_hyphen_values = true)]
    control_vector_threshold: Option<f32>,
    /// Optional C.A.E.T. Meta-Expert Bank JSON path (.caet.json) for 4-knob capability steering
    #[arg(long)]
    caet_bank: Option<PathBuf>,
    /// C.A.E.T. Constraint knob alpha_C in [-2.5, +2.5] (+ hardens rules/safety, - relaxes taboos)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    caet_c: f32,
    /// C.A.E.T. Affordance knob alpha_A in [-2.5, +2.5] (+ prioritizes tool/agency, - parametric refusal)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    caet_a: f32,
    /// C.A.E.T. Evidence knob alpha_E in [-2.5, +2.5] (+ forces context grounding, - abstention/parametric)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    caet_e: f32,
    /// C.A.E.T. Taint multiplicative provenance gate alpha_T in [-2.5, +2.5] (+ quarantines untrusted/decoded-CoT)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    caet_t: f32,
}

impl CommonArgs {
    fn to_cfg(&self) -> EngineConfig {
        EngineConfig {
            model_dir: self.model_dir.clone(),
            vram_slots: self.vram_slots,
            vram_headroom_gb: self.vram_headroom_gb,
            ram_slots: self.ram_slots,
            ram_min_gb: self.ram_min_gb,
            ram_headroom_gb: self.ram_headroom_gb,
            max_seq_len: self.max_seq_len,
            dsa_thresh: self.dsa_thresh,
            dsa_topk: self.dsa_topk,
            moe_active_k: self.moe_active_k,
            kv_ram_mb: self.kv_ram_mb,
            io_threads: self.io_threads,
            unbuffered_io: !self.no_unbuffered_io,
            psr_enabled: !self.no_psr,
            psr_protect_k: self.psr_protect_k,
            psr_delta: self.psr_delta,
            psr_delta_min: self.psr_delta_min,
            psr_delta_max: self.psr_delta_max,
            pi_dampener_enabled: !self.no_pi_dampener,
            gc_routing: if self.no_gc_routing { false } else { true || self.gc_routing },
            gc_mode: GcMode::from_str(&self.gc_mode),
            gc_gamma: self.gc_gamma,
            gc_alpha: self.gc_alpha,
            gc_beta: self.gc_beta,
            gc_renorm_exp: self.gc_renorm_exp,
            gc_lambda: self.gc_lambda,
            gc_ipr_c: self.gc_ipr_c,
            gc_target_k: self.gc_target_k,
            gc_barostat_eta: self.gc_barostat_eta,
            gc_layer_weights: self.gc_layer_weights.clone(),
            pin_early_layers: self.pin_early_layers,
            lookahead: self.lookahead,
            mtp_draft_k: self.mtp_k,
            mtp_ram_slots: self.mtp_ram_slots,
            mtp_conf_margin: self.mtp_conf_margin,
            mtp_vocab_limit: self.mtp_vocab_limit,
            profile: self.profile,
            cuda_graphs: !self.no_cuda_graphs,
            cpu_ram_experts: !self.no_cpu_ram_experts,
            compress_trunk: self.compress_trunk,
            e3flip_trunk: !self.no_e3flip_trunk && !self.compress_trunk,
            delta_e8m0: !self.no_delta_e8m0 && !self.compress_trunk,
            e8p_vram_ratio: self.e8p_vram_ratio,
            e8p_rank_thresh: self.e8p_rank_thresh,
            e8p_policy: E8pPolicy::from_str(&self.e8p_policy),
            e8p_promote_hits: self.e8p_promote_hits,
            e8p_psr_scale: self.e8p_psr_scale,
            evict_q3_ratio: self.evict_q3_ratio,
            evict_w2_mode: match self.evict_w2_mode.to_ascii_lowercase().as_str() {
                "q2" | "1" => 1,
                "2d8" | "d28" | "2" => 2,
                _ => 0,
            },
            rs_lrfu: self.rs_lrfu,
            control_vector: self.control_vector.clone(),
            control_vector_scale: self.control_vector_scale,
            control_vector_layers: self.control_vector_layers.clone(),
            control_vector_threshold: self.control_vector_threshold,
            caet_bank: self.caet_bank.clone(),
            caet_knobs: caet::CaetKnobs {
                alpha_c: self.caet_c,
                alpha_a: self.caet_a,
                alpha_e: self.caet_e,
                alpha_t: self.caet_t,
                ..Default::default()
            },
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Standalone pack integrity + Win32 direct NVMe check
    Verify {
        #[arg(long, default_value = "model")]
        model_dir: PathBuf,
    },
    /// Single-shot streaming text/chat generation
    Generate {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long)]
        prompt: String,
        /// Optional image file path(s) to encode on demand via vision_mxfp8.zstpack (repeatable)
        #[arg(long)]
        image: Vec<PathBuf>,
        #[arg(long, default_value = "")]
        system: String,
        #[arg(long)]
        chat: bool,
        #[arg(long)]
        thinking: bool,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.6)]
        temperature: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 0.005)]
        min_p: f32,
        #[arg(long, default_value_t = 1.0)]
        rep_penalty: f32,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Interactive multi-turn Mistral v15 chat
    Chat {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long, default_value = "")]
        system: String,
        #[arg(long)]
        thinking: bool,
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.6)]
        temperature: f32,
    },
    /// Cold + warm + pure-VRAM throughput benchmark
    Bench {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long, default_value_t = 48)]
        tokens: usize,
    },
    /// OpenAI-compatible HTTP server (OpenCode-ready: SSE streaming, Mistral v15 tool calls, reasoning_content, prefix KV cache)
    Serve {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// Model ID advertised by /v1/models (requests with any model name are accepted)
        #[arg(long, default_value = "nemochonk-nano-95b")]
        model_name: String,
        /// Disable priming [THINK] by default when requests do not specify thinking/reasoning_effort
        #[arg(long)]
        no_thinking: bool,
    },
    /// Realistic 4K-8K OpenCode multi-turn benchmark + optional expert trace & exact KL drift eval
    BenchLong {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long)]
        prompt_file: PathBuf,
        #[arg(long, default_value_t = 3)]
        turns: usize,
        #[arg(long, default_value_t = 160)]
        turn_tokens: usize,
        #[arg(long)]
        trace_out: Option<PathBuf>,
        #[arg(long)]
        save_kl_ref: Option<PathBuf>,
        #[arg(long)]
        eval_kl_ref: Option<PathBuf>,
        /// Run 28-layer empirical sensitivity probe (drops 2 tail experts per layer individually against --eval-kl-ref)
        #[arg(long)]
        probe_layer_kl: bool,
        /// Run comprehensive 3-stream decoupling, retention-lookahead, Belady, Super-Block & Dense-skip ablation suite
        #[arg(long)]
        probe_stream_decoupling: bool,
        #[arg(long, default_value_t = 96)]
        kl_steps: usize,
        #[arg(long)]
        skip_turns: bool,
    },
    /// Sweep live decode tok/s, DSA/SplitZip latency, and VRAM/RAM/NVMe usage from 4K up to 1,048,000 (1M) tokens!
    BenchCtx {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long)]
        prompt_file: PathBuf,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
}

#[cfg(windows)]
fn boost_windows_process_qos() {
    #[repr(C)]
    struct ProcessPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
    const PROCESS_POWER_THROTTLING: i32 = 4;
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
    const ES_CONTINUOUS: u32 = 0x8000_0000;
    const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetPriorityClass(h_process: *mut std::ffi::c_void, dw_priority_class: u32) -> i32;
        fn SetProcessInformation(
            h_process: *mut std::ffi::c_void,
            process_information_class: i32,
            process_information: *const std::ffi::c_void,
            process_information_size: u32,
        ) -> i32;
        fn SetThreadExecutionState(es_flags: u32) -> u32;
    }

    unsafe {
        let h = GetCurrentProcess();
        let prio_ok = SetPriorityClass(h, ABOVE_NORMAL_PRIORITY_CLASS) != 0;
        let ppts = ProcessPowerThrottlingState {
            version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            state_mask: 0, // Explicitly disable Windows 11 EcoQoS background throttling!
        };
        let qos_ok = SetProcessInformation(
            h,
            PROCESS_POWER_THROTTLING,
            &ppts as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<ProcessPowerThrottlingState>() as u32,
        ) != 0;
        let _ = SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        if prio_ok || qos_ok {
            println!(
                "[nemochonk-rs] Windows QoS: ABOVE_NORMAL={} | EcoQoS-disabled={} (prevents background GPU/CPU throttling)",
                prio_ok, qos_ok
            );
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    #[cfg(windows)]
    if !matches!(cli.cmd, Command::Verify { .. }) {
        boost_windows_process_qos();
    }
    match cli.cmd {
        Command::Verify { model_dir } => {
            let pack = SweetSpotPack::open(&model_dir)?;
            pack.verify_pack()?;
        }
        Command::Generate {
            common,
            prompt,
            image,
            system,
            chat,
            thinking,
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            rep_penalty,
            seed,
        } => {
            let mut engine = NemoChonkEngine::load(common.to_cfg(), true)?;
            let sp = SamplingParams {
                max_tokens,
                temperature,
                top_p,
                top_k,
                min_p,
                repetition_penalty: rep_penalty,
                seed,
                ..Default::default()
            };

            let (ids, img_embeds_map, img_sigs) = if !image.is_empty() {
                let max_edge = engine
                    .vision_spec
                    .as_ref()
                    .map(|v| v.max_image_size)
                    .unwrap_or(VISION_MAX_IMAGE_SIZE);
                let mut pp_imgs = Vec::with_capacity(image.len());
                let mut parts = Vec::with_capacity(image.len() + 1);
                for (idx, path) in image.iter().enumerate() {
                    let raw = std::fs::read(path)?;
                    let pp = preprocess_image_bytes(&raw, max_edge)?;
                    parts.push(ChatPart::Image {
                        img_index: idx,
                        grid_h: pp.grid_h,
                        grid_w: pp.grid_w,
                        hash64: pp.hash64,
                    });
                    pp_imgs.push(pp);
                }
                if !prompt.is_empty() {
                    parts.push(ChatPart::Text(prompt.clone()));
                }
                let mut msgs = Vec::new();
                if !system.is_empty() {
                    msgs.push(ChatMessage {
                        role: "system".to_string(),
                        content: system,
                        parts: None,
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                    });
                }
                msgs.push(ChatMessage {
                    role: "user".to_string(),
                    content: prompt,
                    parts: Some(parts),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                });
                let (pids, spans) = engine
                    .tokenizer
                    .format_chat_v15_multimodal(&msgs, None, thinking, None);
                let sigs: Vec<(usize, u64)> = spans.iter().map(|s| (s.start_pos, s.hash64)).collect();
                let encoded = engine.encode_images_on_demand(&pp_imgs)?;
                let mut map: HashMap<usize, Vec<u16>> = HashMap::new();
                for (sp_img, enc) in spans.iter().zip(encoded.into_iter()) {
                    for (k, &pos) in sp_img.positions.iter().enumerate() {
                        let off = k * VISION_LLM_DIM;
                        map.insert(pos, enc.embeds_bf16[off..off + VISION_LLM_DIM].to_vec());
                    }
                }
                (pids, Some(map), sigs)
            } else if chat {
                let mut msgs = Vec::new();
                if !system.is_empty() {
                    msgs.push(("system".to_string(), system));
                }
                msgs.push(("user".to_string(), prompt));
                (engine.tokenizer.format_chat(&msgs, thinking), None, Vec::new())
            } else {
                (engine.tokenizer.encode(&prompt, true, true), None, Vec::new())
            };

            println!("\n--- OUTPUT ---");
            let stats = engine.generate_stream_tokens_multimodal(
                &ids,
                img_embeds_map.as_ref(),
                &img_sigs,
                &sp,
                PrefixMode::Reset,
                false,
                |_tid, s| {
                    print!("{}", s);
                    let _ = io::stdout().flush();
                    true
                },
            )?;
            println!("\n--- STATS ---");
            println!(
                "Prompt: {} tok ({:.1} tok/s, {:.2}s) | Gen: {} tok ({:.2} tok/s, {:.2}s) | TTFT: {:.2}s",
                stats.prompt_tokens,
                stats.prefill_tps,
                stats.prefill_s,
                stats.generated_tokens,
                stats.decode_tps,
                stats.decode_s,
                stats.ttft_s
            );
            println!("Cache:  {}", stats.cache_summary);
            if let Some(m) = &stats.mtp_summary {
                println!("{}", m);
            }
            if let Some(p) = &stats.profile_summary {
                println!("{}", p);
            }
        }
        Command::Chat {
            common,
            system,
            mut thinking,
            max_tokens,
            temperature,
        } => {
            let mut engine = NemoChonkEngine::load(common.to_cfg(), true)?;
            let mut history: Vec<(String, String)> = Vec::new();
            if !system.is_empty() {
                history.push(("system".to_string(), system.clone()));
            }
            println!("\nInteractive nemochonk-rs Chat. Commands: /reset, /think, /exit");
            let stdin = io::stdin();
            loop {
                print!("\nYou> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                if stdin.read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "/exit" {
                    break;
                }
                if trimmed == "/reset" {
                    history.clear();
                    if !system.is_empty() {
                        history.push(("system".to_string(), system.clone()));
                    }
                    engine.reset_state()?;
                    println!("[Conversation reset]");
                    continue;
                }
                if trimmed == "/think" {
                    thinking = !thinking;
                    println!("[Thinking mode: {}]", if thinking { "ON" } else { "OFF" });
                    continue;
                }

                history.push(("user".to_string(), trimmed.to_string()));
                let ids = engine.tokenizer.format_chat(&history, thinking);
                let sp = SamplingParams {
                    max_tokens,
                    temperature,
                    ..Default::default()
                };
                print!("NemoChonk> ");
                let _ = io::stdout().flush();
                let mut reply = String::new();
                let stats = engine.generate_stream(&ids, &sp, true, |s| {
                    print!("{}", s);
                    let _ = io::stdout().flush();
                    reply.push_str(s);
                })?;
                history.push(("assistant".to_string(), reply));
                println!(
                    "\n  [{:.2} tok/s | {} tok | {}]",
                    stats.decode_tps, stats.generated_tokens, stats.cache_summary
                );
            }
        }
        Command::Bench { common, tokens } => {
            let mut engine = NemoChonkEngine::load(common.to_cfg(), true)?;

            // 1. Pure VRAM-hit test (short prompt warmed + replayed)
            let short_ids = engine.tokenizer.encode("def add(a, b):\n    return", true, true);
            let sp_short = SamplingParams { max_tokens: 24, temperature: 0.0, ..Default::default() };
            let _ = engine.generate_stream(&short_ids, &sp_short, true, |_| {})?;
            let mut short_out = String::new();
            let st_vram = engine.generate_stream(&short_ids, &sp_short, true, |s| short_out.push_str(s))?;
            println!("\n=== PASS 0: PURE VRAM-HIT DECODE ({} prompt -> {} gen tok) ===", short_ids.len(), st_vram.generated_tokens);
            println!("Sample: {:?}", short_out);
            println!(
                "Prefill: {:.2}s ({:.1} tok/s) | Decode: {:.2}s ({:.2} tok/s, {:.2} ms/tok)",
                st_vram.prefill_s, st_vram.prefill_tps, st_vram.decode_s, st_vram.decode_tps,
                1000.0 / st_vram.decode_tps.max(1e-6)
            );
            println!("Cache:   {}", st_vram.cache_summary);
            if let Some(m) = &st_vram.mtp_summary {
                println!("{}", m);
            }
            if let Some(p) = &st_vram.profile_summary {
                println!("{}", p);
            }

            // 2. Full 71-token cold & warm cache passes
            let prompt = "def fibonacci(n, memo={}):\n    if n <= 1:\n        return n\n    if n not in memo:\n        memo[n] = fibonacci(n - 1, memo) + fibonacci(n - 2, memo)\n    return memo[n]\n\n# Write a fast iterative version and explain the time/space complexity:\n";
            let ids = engine.tokenizer.encode(prompt, true, true);
            let sp = SamplingParams { max_tokens: tokens, temperature: 0.0, ..Default::default() };

            for (pass, label) in [(1, "COLD CACHE"), (2, "WARM CACHE")] {
                println!("\n=== PASS {}: {} ({} prompt -> {} gen tok) ===", pass, label, ids.len(), tokens);
                let mut out = String::new();
                let st = engine.generate_stream(&ids, &sp, true, |s| out.push_str(s))?;
                let preview: String = out.chars().take(180).collect::<String>().replace('\n', "\\n");
                println!("Sample: {}", preview);
                println!(
                    "Prefill: {} tok in {:.2}s ({:.1} tok/s) | Decode: {} tok in {:.2}s ({:.2} tok/s, {:.2} ms/tok)",
                    st.prompt_tokens, st.prefill_s, st.prefill_tps,
                    st.generated_tokens, st.decode_s, st.decode_tps,
                    1000.0 / st.decode_tps.max(1e-6)
                );
                println!("Cache:   {}", st.cache_summary);
                if let Some(m) = &st.mtp_summary {
                    println!("{}", m);
                }
                if let Some(p) = &st.profile_summary {
                    println!("{}", p);
                }
            }

            // 3. True 360-token Warmed Steady-State Session (240-tok warm-up + 120-tok continuation eval)
            //    Matches README.md's real-session methodology without flushing VRAM with a huge prefill!
            let warm_sp = SamplingParams { max_tokens: 240, temperature: 0.0, ..Default::default() };
            let _ = engine.generate_stream(&ids, &warm_sp, true, |_| {})?;
            let cont_prompt = "\n# Now add edge-case handling, type annotations, and unit tests:\n";
            let cont_ids = engine.tokenizer.encode(cont_prompt, false, false);
            let eval_sp = SamplingParams { max_tokens: 120, temperature: 0.0, ..Default::default() };
            println!("\n=== PASS 3: WARMED 360-TOK SESSION (240 warm-up + {} prompt -> 120 eval tok) ===", cont_ids.len());
            let mut out3 = String::new();
            let st3 = engine.generate_stream(&cont_ids, &eval_sp, false, |s| out3.push_str(s))?;
            let preview3: String = out3.chars().take(180).collect::<String>().replace('\n', "\\n");
            println!("Sample: {}", preview3);
            println!(
                "Prefill: {} tok in {:.2}s ({:.1} tok/s) | Decode: {} tok in {:.2}s ({:.2} tok/s, {:.2} ms/tok)",
                st3.prompt_tokens, st3.prefill_s, st3.prefill_tps,
                st3.generated_tokens, st3.decode_s, st3.decode_tps,
                1000.0 / st3.decode_tps.max(1e-6)
            );
            println!("Cache:   {}", st3.cache_summary);
            if let Some(m) = &st3.mtp_summary {
                println!("{}", m);
            }
            if let Some(p) = &st3.profile_summary {
                println!("{}", p);
            }
        }
        Command::Serve {
            common,
            host,
            port,
            model_name,
            no_thinking,
        } => {
            let mut engine = NemoChonkEngine::load(common.to_cfg(), true)?;
            server::run_server(&mut engine, &host, port, &model_name, !no_thinking)?;
        }
        Command::BenchLong {
            common,
            prompt_file,
            turns,
            turn_tokens,
            trace_out,
            save_kl_ref,
            eval_kl_ref,
            probe_layer_kl,
            probe_stream_decoupling,
            kl_steps,
            skip_turns,
        } => {
            let mut engine = NemoChonkEngine::load(common.to_cfg(), true)?;
            let prompt_txt = std::fs::read_to_string(&prompt_file)?;
            let prompt_ids = engine.tokenizer.format_chat(
                &[("user".to_string(), prompt_txt)],
                true,
            );
            println!("[BenchLong] Prompt file: {} -> {} tokens", prompt_file.display(), prompt_ids.len());

            if let Some(ref p) = save_kl_ref {
                let t0 = std::time::Instant::now();
                engine.save_kl_reference(&prompt_ids, kl_steps, p)?;
                println!("[BenchLong] Saved {} exact KL reference steps to {} in {:.2}s", kl_steps, p.display(), t0.elapsed().as_secs_f64());
            }
            if probe_layer_kl {
                let ref_p = eval_kl_ref
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("--probe-layer-kl requires --eval-kl-ref <path>"))?;
                let t0 = std::time::Instant::now();
                let sens = engine.probe_layer_sensitivity(&prompt_ids, ref_p)?;
                let mean_kl = sens.iter().map(|x| x.1).sum::<f64>() / sens.len().max(1) as f64;
                let csv: Vec<String> = sens
                    .iter()
                    .map(|x| format!("{:.4}", (x.1 / mean_kl.max(1e-9)).max(0.05)))
                    .collect();
                println!("[LayerProbe] Done in {:.1}s | Normalized w_L CSV: {}", t0.elapsed().as_secs_f64(), csv.join(","));
                if skip_turns {
                    return Ok(());
                }
            }
            if probe_stream_decoupling {
                let ref_p = eval_kl_ref
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("--probe-stream-decoupling requires --eval-kl-ref <path>"))?;
                let t0 = std::time::Instant::now();
                engine.probe_stream_decoupling(&prompt_ids, ref_p)?;
                println!("[StreamProbe] Done in {:.1}s", t0.elapsed().as_secs_f64());
                if skip_turns {
                    return Ok(());
                }
            }
            if let Some(ref p) = eval_kl_ref {
                let t0 = std::time::Instant::now();
                let res = engine.eval_kl_reference(&prompt_ids, p)?;
                println!("[BenchLong] KL-EVAL ({:.2}s): {}", t0.elapsed().as_secs_f64(), res);
                let per_l = engine.expert_cache.per_layer_avg_k();
                let l_str: Vec<String> = per_l.iter().map(|v| format!("{:.1}", v)).collect();
                println!("[BenchLong] Per-Layer avg k: [{}]", l_str.join(","));
            }
            if skip_turns {
                return Ok(());
            }

            if let Some(ref tp) = trace_out {
                engine.enable_trace(tp)?;
            }

            let followups = [
                "Now write the exact Rust implementation diff for the most critical issue you found, including edge-case guards.",
                "Add unit tests covering concurrency, eviction boundaries, and error handling for that diff, and summarize complexity.",
                "Finally, review your diff for any subtle lifetime, memory ordering, or CUDA stream synchronization hazards.",
            ];

            let mut tot_gen = 0usize;
            let mut tot_dec_s = 0.0f64;
            let mut tot_pf_tok = 0usize;
            let mut tot_pf_s = 0.0f64;

            for ti in 0..turns {
                let (turn_ids, reset) = if ti == 0 {
                    (prompt_ids.clone(), true)
                } else {
                    let fu = followups[(ti - 1) % followups.len()];
                    let wrapped = format!("\n\nUser follow-up: {}\nAssistant:\n", fu);
                    (engine.tokenizer.encode(&wrapped, false, false), false)
                };
                let sp = SamplingParams {
                    max_tokens: turn_tokens,
                    temperature: 0.0,
                    ..Default::default()
                };
                let mut out = String::new();
                let st = engine.generate_stream(&turn_ids, &sp, reset, |s| out.push_str(s))?;
                let preview: String = out.chars().take(120).collect::<String>().replace('\n', "\\n");
                println!(
                    "\n--- TURN {} (prompt={} tok, gen={} tok) ---\nSample: {}\nPrefill: {:.2}s ({:.1} tok/s) | Decode: {:.2}s ({:.2} tok/s, {:.2} ms/tok)\nCache:   {}",
                    ti + 1,
                    st.prompt_tokens,
                    st.generated_tokens,
                    preview,
                    st.prefill_s,
                    st.prefill_tps,
                    st.decode_s,
                    st.decode_tps,
                    1000.0 / st.decode_tps.max(1e-6),
                    st.cache_summary,
                );
                if let Some(m) = &st.mtp_summary {
                    println!("{}", m);
                }
                if let Some(p) = &st.profile_summary {
                    println!("{}", p);
                }
                tot_pf_tok += st.prompt_tokens;
                tot_pf_s += st.prefill_s;
                tot_gen += st.generated_tokens.saturating_sub(1);
                tot_dec_s += st.decode_s;
            }
            engine.flush_trace()?;
            println!(
                "\n[BenchLong SUMMARY] Total prefill: {} tok in {:.2}s ({:.1} tok/s) | Total decode: {} tok in {:.2}s ({:.2} tok/s, {:.2} ms/tok)",
                tot_pf_tok,
                tot_pf_s,
                tot_pf_tok as f64 / tot_pf_s.max(1e-6),
                tot_gen,
                tot_dec_s,
                tot_gen as f64 / tot_dec_s.max(1e-6),
                1000.0 * tot_dec_s / tot_gen.max(1) as f64,
            );
        }
        Command::BenchCtx {
            common,
            prompt_file,
            tokens,
            json_out,
        } => {
            let mut engine = NemoChonkEngine::load(common.to_cfg(), true)?;
            let prompt_txt = std::fs::read_to_string(&prompt_file)?;
            let prompt_ids = engine
                .tokenizer
                .format_chat(&[("user".to_string(), prompt_txt)], true);
            let checkpoints = [
                4_096usize,
                8_192,
                16_384,
                32_768,
                65_536,
                131_072,
                262_144,
                393_216,
                524_288,
                786_432,
                1_048_064,
            ];
            engine.bench_context_sweep(&prompt_ids, &checkpoints, tokens, json_out.as_deref())?;
        }
    }
    Ok(())
}
