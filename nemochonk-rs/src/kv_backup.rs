//! Multi-slot NVMe KV + GDP + MTP Session Stash (`.kv_backups/*.nckv`).
//!
//! Solves two real-world OpenCode / agent bottlenecks with one mechanism:
//! 1. **Subagent KV thrashing:** Right before `reset_state()` wipes a long Main-Agent session when a
//!    short subagent prompt arrives, the engine stashes Main-Agent's KV+GDP state to NVMe (~50-120 ms).
//!    When Main-Agent resumes, `find_best_prefix_match()` locates it in RAM in <10 us and revives it
//!    in ~60-150 ms instead of a 60-180s cold re-prefill!
//! 2. **10-minute / idle / pre-unload revive:** Periodically persists dirty sessions (0 bytes written
//!    when clean/idle) and flushes before tray auto-unload so reopening OpenCode revives immediately.

use crate::kv_cache::{HotSlotSnap, MqaLayerSnapshot, RamPageSnap};
use crate::mtp::MtpSnapshot;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 4] = b"NCKV";
const VERSION: u32 = 3;
const SHARD_MAGIC: &[u8; 4] = b"NCSH";
const SHARD_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionHeader {
    pub id: String,
    pub created_unix: u64,
    pub updated_unix: u64,
    pub cur_pos: usize,
    /// Optional pre-[THINK] turn boundary token count inside `tokens` (0 if none).
    /// Enables NVMe auto-revive even when OpenCode strips `[THINK]...[/THINK]` from history!
    #[serde(default)]
    pub rewind_pos: usize,
    pub preview: String,
    pub img_sigs: Vec<(usize, u64)>,
    pub tokens: Vec<u32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StashSlotInfo {
    pub id: String,
    pub created_unix: u64,
    pub updated_unix: u64,
    pub tokens: usize,
    pub file_bytes: u64,
    pub preview: String,
    pub num_images: usize,
}

/// Optional pre-[THINK] turn-boundary GDP + MTP checkpoint stored alongside the full snapshot.
pub struct RewindCheckpointSnap {
    pub rewind_pos: usize,
    pub gdp_states: Vec<(Vec<u8>, Vec<u8>)>,
    pub mtp_h_prev: Vec<u8>,
    pub mtp_pos: usize,
}

pub struct FullSessionSnapshot {
    pub header: SessionHeader,
    pub gdp_states: Vec<(Vec<u8>, Vec<u8>)>, // (state_s, conv_buf) per GDP layer
    pub mqa_layers: Vec<MqaLayerSnapshot>,
    pub mtp: Option<MtpSnapshot>,
    pub rewind_ckpt: Option<RewindCheckpointSnap>,
}

struct CachedSlot {
    header: SessionHeader,
    path: PathBuf,
    file_bytes: u64,
}

pub struct KvBackupStore {
    pub dir: PathBuf,
    pub max_slots: usize,
    pub max_total_bytes: u64,
    pub max_age_secs: u64,
    slots: Vec<CachedSlot>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn fnv1a_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn img_sigs_match_prefix(cached: &[(usize, u64)], incoming: &[(usize, u64)], prefix_len: usize) -> bool {
    let mut c_iter = cached.iter().filter(|(pos, _)| *pos < prefix_len);
    let mut i_iter = incoming.iter().filter(|(pos, _)| *pos < prefix_len);
    loop {
        match (c_iter.next(), i_iter.next()) {
            (None, None) => return true,
            (Some(a), Some(b)) if a == b => continue,
            _ => return false,
        }
    }
}

impl KvBackupStore {
    pub fn open(dir: PathBuf, max_slots: usize, max_total_mb: usize, max_age_hours: u64) -> Self {
        let mut store = Self {
            dir,
            max_slots: max_slots.max(1),
            max_total_bytes: (max_total_mb.max(256) as u64) * 1024 * 1024,
            max_age_secs: max_age_hours.max(1) * 3600,
            slots: Vec::new(),
        };
        store.reload_index();
        store.prune();
        store
    }

    pub fn reload_index(&mut self) {
        self.slots.clear();
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("nckv") {
                continue;
            }
            if let Ok(file_bytes) = entry.metadata().map(|m| m.len()) {
                if let Ok(header) = read_header_only(&path) {
                    self.slots.push(CachedSlot {
                        header,
                        path,
                        file_bytes,
                    });
                }
            }
        }
        self.slots.sort_by(|a, b| b.header.updated_unix.cmp(&a.header.updated_unix));
    }

    pub fn list_slots(&self) -> Vec<StashSlotInfo> {
        self.slots
            .iter()
            .map(|s| StashSlotInfo {
                id: s.header.id.clone(),
                created_unix: s.header.created_unix,
                updated_unix: s.header.updated_unix,
                tokens: s.header.cur_pos,
                file_bytes: s.file_bytes,
                preview: s.header.preview.clone(),
                num_images: s.header.img_sigs.len(),
            })
            .collect()
    }

    pub fn total_bytes(&self) -> u64 {
        self.slots.iter().map(|s| s.file_bytes).sum()
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Find the longest stashed session whose tokens + image signatures are a strict prefix
    /// of the incoming `prompt_ids` (0 disk I/O — scans in-memory slot headers in <10 us!).
    /// Checks BOTH full `header.tokens` AND the pre-`[THINK]` turn boundary (`rewind_pos`),
    /// returning `(slot_id, matched_prefix_len, use_rewind)`.
    pub fn find_best_prefix_match(
        &self,
        prompt_ids: &[u32],
        img_sigs: &[(usize, u64)],
    ) -> Option<(String, usize, bool)> {
        let now = now_unix();
        let mut best: Option<(String, usize, bool)> = None;
        for s in &self.slots {
            if now.saturating_sub(s.header.updated_unix) > self.max_age_secs {
                continue;
            }
            let n = s.header.tokens.len();
            if n >= 16
                && prompt_ids.len() > n
                && prompt_ids.starts_with(&s.header.tokens)
                && img_sigs_match_prefix(&s.header.img_sigs, img_sigs, n)
            {
                if best.as_ref().map_or(true, |(_, bn, _)| n > *bn) {
                    best = Some((s.header.id.clone(), n, false));
                }
                continue;
            }
            let rn = s.header.rewind_pos;
            if rn >= 16
                && rn < n
                && prompt_ids.len() > rn
                && prompt_ids.starts_with(&s.header.tokens[..rn])
                && img_sigs_match_prefix(&s.header.img_sigs, img_sigs, rn)
            {
                if best.as_ref().map_or(true, |(_, bn, _)| rn > *bn) {
                    best = Some((s.header.id.clone(), rn, true));
                }
            }
        }
        best
    }

    /// Latest non-expired snapshot ID (for manual/startup restore).
    pub fn latest_id(&self) -> Option<String> {
        let now = now_unix();
        self.slots
            .iter()
            .find(|s| now.saturating_sub(s.header.updated_unix) <= self.max_age_secs)
            .map(|s| s.header.id.clone())
    }

    /// Stream a snapshot atomically into `.kv_backups/` with ~0 MB transient RAM spike
    /// (no intermediate multi-GB `Vec<u8>` buffer), deduplicating growing sessions in place!
    pub fn save_streaming<F>(&mut self, mut header: SessionHeader, write_body: F) -> Result<StashSlotInfo>
    where
        F: FnOnce(&mut dyn Write) -> Result<()>,
    {
        fs::create_dir_all(&self.dir)
            .with_context(|| format!("Failed to create KV backup dir {}", self.dir.display()))?;
        let now = now_unix();
        let toks = &header.tokens;
        let anchor_len = toks.len().min(64);
        let existing_idx = self.slots.iter().position(|s| {
            let st = &s.header.tokens;
            let cmp = anchor_len.min(st.len());
            cmp >= 16 && st[..cmp] == toks[..cmp]
                && img_sigs_match_prefix(&s.header.img_sigs, &header.img_sigs, cmp)
        });

        let (id, created_unix) = if let Some(idx) = existing_idx {
            let old = &self.slots[idx];
            (old.header.id.clone(), old.header.created_unix)
        } else {
            let sig = fnv1a_tokens(&toks[..anchor_len]);
            (format!("sess_{:012x}_{}", sig & 0xFFFF_FFFF_FFFF, now), now)
        };
        header.id = id.clone();
        header.created_unix = created_unix;
        header.updated_unix = now;

        let path = self.dir.join(format!("{}.nckv", id));
        let tmp_path = self.dir.join(format!("{}.nckv.tmp", id));
        let file_bytes = write_snapshot_streaming(&tmp_path, &header, write_body)?;
        fs::rename(&tmp_path, &path)
            .with_context(|| format!("Failed to commit KV snapshot {}", path.display()))?;

        let info = StashSlotInfo {
            id: id.clone(),
            created_unix,
            updated_unix: now,
            tokens: header.cur_pos,
            file_bytes,
            preview: header.preview.clone(),
            num_images: header.img_sigs.len(),
        };

        if let Some(idx) = existing_idx {
            self.slots[idx] = CachedSlot {
                header,
                path,
                file_bytes,
            };
        } else {
            self.slots.push(CachedSlot {
                header,
                path,
                file_bytes,
            });
        }
        self.slots.sort_by(|a, b| b.header.updated_unix.cmp(&a.header.updated_unix));
        self.prune();
        Ok(info)
    }

    /// Save snapshot atomically, replacing any existing slot that belongs to the same conversation
    /// (matching first 64 tokens or strict prefix/extension) so one growing thread doesn't fill all slots!
    pub fn save(&mut self, snap: FullSessionSnapshot) -> Result<StashSlotInfo> {
        let header = snap.header;
        let gdp_states = snap.gdp_states;
        let mqa_layers = snap.mqa_layers;
        let mtp = snap.mtp;
        let rewind_ckpt = snap.rewind_ckpt;
        self.save_streaming(header, |w| {
            write_u32(w, gdp_states.len() as u32)?;
            for (s, c) in &gdp_states {
                write_bytes(w, s)?;
                write_bytes(w, c)?;
            }
            write_u32(w, mqa_layers.len() as u32)?;
            for m in &mqa_layers {
                write_u32(w, m.hot_slots.len() as u32)?;
                for hs in &m.hot_slots {
                    write_u16(w, hs.slot)?;
                    write_i32(w, hs.pid)?;
                    write_bytes(w, &hs.k_bf16)?;
                    write_bytes(w, &hs.v_fp8)?;
                    write_bytes(w, &hs.v_sc)?;
                }
                write_u32(w, m.ram_pages.len() as u32)?;
                for rp in &m.ram_pages {
                    write_u32(w, rp.pid)?;
                    let flags = (if rp.is_fp8 { 1u8 } else { 0u8 }) | (if rp.v_is_i4 { 2u8 } else { 0u8 });
                    write_u8(w, flags)?;
                    write_bytes(w, &rp.k_bytes)?;
                    write_bytes(w, &rp.v_fp8)?;
                    write_bytes(w, &rp.v_sc)?;
                }
                write_u32(w, m.k_idx_vram_len)?;
                write_bytes(w, &m.k_idx_vram_fp8)?;
                write_bytes(w, &m.k_idx_vram_sc)?;
                write_bytes(w, &m.k_idx_ram_fp8)?;
                write_bytes(w, &m.k_idx_ram_sc)?;
            }
            if let Some(ref mtp) = mtp {
                write_u8(w, 1)?;
                write_u64(w, mtp.mtp_pos as u64)?;
                write_bytes(w, &mtp.h_prev)?;
                write_bytes(w, &mtp.k_bytes)?;
                write_bytes(w, &mtp.v_bytes)?;
            } else {
                write_u8(w, 0)?;
            }
            if let Some(ref rc) = rewind_ckpt {
                write_u8(w, 1)?;
                write_u64(w, rc.rewind_pos as u64)?;
                write_u32(w, rc.gdp_states.len() as u32)?;
                for (s, c) in &rc.gdp_states {
                    write_bytes(w, s)?;
                    write_bytes(w, c)?;
                }
                write_bytes(w, &rc.mtp_h_prev)?;
                write_u64(w, rc.mtp_pos as u64)?;
            } else {
                write_u8(w, 0)?;
            }
            Ok(())
        })
    }

    pub fn load(&self, id: &str) -> Result<FullSessionSnapshot> {
        let slot = self
            .slots
            .iter()
            .find(|s| s.header.id == id)
            .ok_or_else(|| anyhow!("KV snapshot '{}' not found", id))?;
        read_snapshot_file(&slot.path)
    }

    pub fn clear_all(&mut self) -> usize {
        let n = self.slots.len();
        for s in self.slots.drain(..) {
            let _ = fs::remove_file(&s.path);
        }
        n
    }

    fn prune(&mut self) {
        let now = now_unix();
        // 1. Remove expired snapshots
        let mut keep = Vec::with_capacity(self.slots.len());
        for s in self.slots.drain(..) {
            if now.saturating_sub(s.header.updated_unix) > self.max_age_secs {
                let _ = fs::remove_file(&s.path);
            } else {
                keep.push(s);
            }
        }
        self.slots = keep;

        // 2. Enforce max_slots + max_total_bytes (oldest first, always keep newest 1 if <= 2x cap)
        while self.slots.len() > self.max_slots
            || (self.slots.len() > 1 && self.total_bytes() > self.max_total_bytes)
        {
            if let Some(old) = self.slots.pop() {
                let _ = fs::remove_file(&old.path);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast Streaming Binary Serialization (`NCKV` v2 + Zstd-L1, ~0 MB RAM overhead!)
// ---------------------------------------------------------------------------
pub fn write_u8(w: &mut dyn Write, v: u8) -> Result<()> {
    w.write_all(&[v])?;
    Ok(())
}
pub fn write_u16(w: &mut dyn Write, v: u16) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
pub fn write_i32(w: &mut dyn Write, v: i32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
pub fn write_u32(w: &mut dyn Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
pub fn write_u64(w: &mut dyn Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
pub fn write_bytes(w: &mut dyn Write, b: &[u8]) -> Result<()> {
    write_u32(w, b.len() as u32)?;
    w.write_all(b)?;
    Ok(())
}

fn get_u8(r: &mut Cursor<&[u8]>) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn get_u16(r: &mut Cursor<&[u8]>) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn get_i32(r: &mut Cursor<&[u8]>) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn get_u32(r: &mut Cursor<&[u8]>) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn get_u64(r: &mut Cursor<&[u8]>) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn get_bytes(r: &mut Cursor<&[u8]>) -> Result<Vec<u8>> {
    let len = get_u32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn write_snapshot_streaming<F>(path: &Path, header: &SessionHeader, write_body: F) -> Result<u64>
where
    F: FnOnce(&mut dyn Write) -> Result<()>,
{
    let hdr_json = serde_json::to_vec(header)?;
    let mut f = File::create(path)?;
    f.write_all(MAGIC)?;
    f.write_all(&VERSION.to_le_bytes())?;
    f.write_all(&(hdr_json.len() as u32).to_le_bytes())?;
    f.write_all(&hdr_json)?;
    let mut enc = zstd::stream::write::Encoder::new(f, 1)?;
    {
        let mut bw = BufWriter::with_capacity(256 * 1024, &mut enc);
        write_body(&mut bw)?;
        bw.flush()?;
    }
    let mut f = enc.finish()?;
    f.flush()?;
    Ok(f.metadata()?.len())
}

fn read_header_only(path: &Path) -> Result<SessionHeader> {
    let mut f = File::open(path)?;
    let mut prefix = [0u8; 12];
    f.read_exact(&mut prefix)?;
    if &prefix[0..4] != MAGIC {
        bail!("Invalid NCKV magic in {}", path.display());
    }
    let ver = u32::from_le_bytes(prefix[4..8].try_into()?);
    if ver != VERSION {
        bail!("Unsupported NCKV version {} in {}", ver, path.display());
    }
    let hlen = u32::from_le_bytes(prefix[8..12].try_into()?) as usize;
    let mut hdr_buf = vec![0u8; hlen];
    f.read_exact(&mut hdr_buf)?;
    let hdr: SessionHeader = serde_json::from_slice(&hdr_buf)?;
    Ok(hdr)
}

fn read_snapshot_file(path: &Path) -> Result<FullSessionSnapshot> {
    let mut f = File::open(path)?;
    let mut prefix = [0u8; 12];
    f.read_exact(&mut prefix)?;
    if &prefix[0..4] != MAGIC {
        bail!("Invalid NCKV magic in {}", path.display());
    }
    let ver = u32::from_le_bytes(prefix[4..8].try_into()?);
    if ver != VERSION {
        bail!("Unsupported NCKV version {}", ver);
    }
    let hlen = u32::from_le_bytes(prefix[8..12].try_into()?) as usize;
    let mut hdr_buf = vec![0u8; hlen];
    f.read_exact(&mut hdr_buf)?;
    let header: SessionHeader = serde_json::from_slice(&hdr_buf)?;

    let mut dec = zstd::stream::read::Decoder::new(f)?;
    let mut raw = Vec::new();
    dec.read_to_end(&mut raw)?;
    let mut cur = Cursor::new(raw.as_slice());

    let n_gdp = get_u32(&mut cur)? as usize;
    let mut gdp_states = Vec::with_capacity(n_gdp);
    for _ in 0..n_gdp {
        let s = get_bytes(&mut cur)?;
        let c = get_bytes(&mut cur)?;
        gdp_states.push((s, c));
    }

    let n_mqa = get_u32(&mut cur)? as usize;
    let mut mqa_layers = Vec::with_capacity(n_mqa);
    for _ in 0..n_mqa {
        let n_hot = get_u32(&mut cur)? as usize;
        let mut hot_slots = Vec::with_capacity(n_hot);
        for _ in 0..n_hot {
            let slot = get_u16(&mut cur)?;
            let pid = get_i32(&mut cur)?;
            let k_bf16 = get_bytes(&mut cur)?;
            let v_fp8 = get_bytes(&mut cur)?;
            let v_sc = get_bytes(&mut cur)?;
            hot_slots.push(HotSlotSnap {
                slot,
                pid,
                k_bf16,
                v_fp8,
                v_sc,
            });
        }
        let n_ram = get_u32(&mut cur)? as usize;
        let mut ram_pages = Vec::with_capacity(n_ram);
        for _ in 0..n_ram {
            let pid = get_u32(&mut cur)?;
            let flags = get_u8(&mut cur)?;
            let is_fp8 = (flags & 1) != 0;
            let v_is_i4 = (flags & 2) != 0;
            let k_bytes = get_bytes(&mut cur)?;
            let v_fp8 = get_bytes(&mut cur)?;
            let v_sc = get_bytes(&mut cur)?;
            ram_pages.push(RamPageSnap {
                pid,
                is_fp8,
                v_is_i4,
                k_bytes,
                v_fp8,
                v_sc,
            });
        }
        let k_idx_vram_len = get_u32(&mut cur)?;
        let k_idx_vram_fp8 = get_bytes(&mut cur)?;
        let k_idx_vram_sc = get_bytes(&mut cur)?;
        let k_idx_ram_fp8 = get_bytes(&mut cur)?;
        let k_idx_ram_sc = get_bytes(&mut cur)?;
        mqa_layers.push(MqaLayerSnapshot {
            hot_slots,
            ram_pages,
            k_idx_vram_len,
            k_idx_vram_fp8,
            k_idx_vram_sc,
            k_idx_ram_fp8,
            k_idx_ram_sc,
        });
    }

    let has_mtp = get_u8(&mut cur)? != 0;
    let mtp = if has_mtp {
        let mtp_pos = get_u64(&mut cur)? as usize;
        let h_prev = get_bytes(&mut cur)?;
        let k_bytes = get_bytes(&mut cur)?;
        let v_bytes = get_bytes(&mut cur)?;
        Some(MtpSnapshot {
            mtp_pos,
            h_prev,
            k_bytes,
            v_bytes,
        })
    } else {
        None
    };

    let has_rewind = get_u8(&mut cur)? != 0;
    let rewind_ckpt = if has_rewind {
        let rewind_pos = get_u64(&mut cur)? as usize;
        let rn_gdp = get_u32(&mut cur)? as usize;
        let mut r_gdp = Vec::with_capacity(rn_gdp);
        for _ in 0..rn_gdp {
            let s = get_bytes(&mut cur)?;
            let c = get_bytes(&mut cur)?;
            r_gdp.push((s, c));
        }
        let mtp_h_prev = get_bytes(&mut cur)?;
        let mtp_pos = get_u64(&mut cur)? as usize;
        Some(RewindCheckpointSnap {
            rewind_pos,
            gdp_states: r_gdp,
            mtp_h_prev,
            mtp_pos,
        })
    } else {
        None
    };

    Ok(FullSessionSnapshot {
        header,
        gdp_states,
        mqa_layers,
        mtp,
        rewind_ckpt,
    })
}

// ===========================================================================
// Content-Addressed Incremental KV + Status-Matrix (S) Sharding (`NCSH` v1)
//
// Each shard covers a token delta `[start_pos .. end_pos)` chained off `parent_id`:
//   [System prompt] (KV+S) -> [Sys+Tools] (KV+S) -> [10K #1] (KV+S) -> [10K #2] (KV+S) -> ...
//
// Two-frame Zstd-1 layout on disk (`.kv_backups/shards/sh_<hash>.ncsh`):
//   [12B: "NCSH" + ver=1 + hdr_len] + [uncompressed JSON ShardHeader]
//   + [4B: state_zst_len] + [Zstd Frame 1: 32 GDP (state_s, conv_buf) + optional MTP at end_pos]
//   + [4B: kv_zst_len]    + [Zstd Frame 2: 10 MQA layers' delta KV pages + delta k_idx]
//
// Why two separate frames?
// - In-VRAM history reversal: rewind MQA KV in-place (0.1 ms) and read ONLY Frame 1 (S, ~30 ms)!
// - Cold / cross-session chain restore `[S0, S1, ..., Sk]`: `seek()` past Frame 1 on intermediate
//   shards `0..k-1` (load only KV delta Frame 2), and load BOTH Frame 1 (S) + Frame 2 on final `Sk`!
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardHeader {
    pub id: String,
    pub parent_id: Option<String>,
    pub kind: String, // "sys" | "sys_tools" | "chunk10k" | "tail"
    pub start_pos: usize,
    pub end_pos: usize,
    pub created_unix: u64,
    pub updated_unix: u64,
    pub delta_tokens: Vec<u32>,
    pub delta_img_sigs: Vec<(usize, u64)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ShardInfo {
    pub id: String,
    pub parent_id: Option<String>,
    pub kind: String,
    pub start_pos: usize,
    pub end_pos: usize,
    pub updated_unix: u64,
    pub file_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ShardChainMatch {
    pub chain: Vec<String>,
    pub end_pos: usize,
}

pub struct ShardStatePayload {
    pub gdp_states: Vec<(Vec<u8>, Vec<u8>)>,
    pub mtp: Option<MtpSnapshot>,
}

struct CachedShard {
    header: ShardHeader,
    path: PathBuf,
    file_bytes: u64,
    hdr_end_offset: u64,
}

pub struct KvShardStore {
    pub dir: PathBuf,
    pub max_total_bytes: u64,
    pub max_age_secs: u64,
    shards: HashMap<String, CachedShard>,
    children_by_parent: HashMap<Option<String>, Vec<String>>,
}

fn compute_shard_id(
    parent_id: Option<&str>,
    start_pos: usize,
    end_pos: usize,
    delta_tokens: &[u32],
    delta_img_sigs: &[(usize, u64)],
) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 ^= (b as u64).wrapping_add(0x9e3779b97f4a7c15);
            h2 = h2.wrapping_mul(0x00000100000001b3).rotate_left(7);
        }
    };
    if let Some(pid) = parent_id {
        mix(pid.as_bytes());
    }
    mix(&[0xFF]);
    mix(&(start_pos as u64).to_le_bytes());
    mix(&(end_pos as u64).to_le_bytes());
    for &t in delta_tokens {
        mix(&t.to_le_bytes());
    }
    mix(&[0xFE]);
    for &(pos, sig) in delta_img_sigs {
        mix(&(pos as u64).to_le_bytes());
        mix(&sig.to_le_bytes());
    }
    format!("sh_{:016x}{:08x}", h1, (h2 >> 32) as u32)
}

fn img_sigs_match_range(
    shard_sigs: &[(usize, u64)],
    incoming: &[(usize, u64)],
    start_pos: usize,
    end_pos: usize,
) -> bool {
    let mut s_iter = shard_sigs.iter();
    let mut i_iter = incoming
        .iter()
        .filter(|(pos, _)| *pos >= start_pos && *pos < end_pos);
    loop {
        match (s_iter.next(), i_iter.next()) {
            (None, None) => return true,
            (Some(a), Some(b)) if a == b => continue,
            _ => return false,
        }
    }
}

fn read_shard_header_only(path: &Path) -> Result<(ShardHeader, u64)> {
    let mut f = File::open(path)?;
    let mut prefix = [0u8; 12];
    f.read_exact(&mut prefix)?;
    if &prefix[0..4] != SHARD_MAGIC {
        bail!("Invalid NCSH magic in {}", path.display());
    }
    let ver = u32::from_le_bytes(prefix[4..8].try_into()?);
    if ver != SHARD_VERSION {
        bail!("Unsupported NCSH version {} in {}", ver, path.display());
    }
    let hlen = u32::from_le_bytes(prefix[8..12].try_into()?) as usize;
    let mut hdr_buf = vec![0u8; hlen];
    f.read_exact(&mut hdr_buf)?;
    let hdr: ShardHeader = serde_json::from_slice(&hdr_buf)?;
    Ok((hdr, 12u64 + hlen as u64))
}

fn write_shard_two_frame_streaming<FS, FK>(
    path: &Path,
    header: &ShardHeader,
    write_state: FS,
    write_kv: FK,
) -> Result<(u64, u64)>
where
    FS: FnOnce(&mut dyn Write) -> Result<()>,
    FK: FnOnce(&mut dyn Write) -> Result<()>,
{
    let hdr_json = serde_json::to_vec(header)?;
    let mut f = File::create(path)?;
    f.write_all(SHARD_MAGIC)?;
    f.write_all(&SHARD_VERSION.to_le_bytes())?;
    f.write_all(&(hdr_json.len() as u32).to_le_bytes())?;
    f.write_all(&hdr_json)?;
    let hdr_end_offset = 12u64 + hdr_json.len() as u64;

    // Frame 1: GDP recurrent state (S + conv_buf) + optional MTP
    let pos_state_len = f.stream_position()?;
    f.write_all(&0u32.to_le_bytes())?;
    let pos_state_start = f.stream_position()?;
    {
        let mut enc = zstd::stream::write::Encoder::new(&mut f, 1)?;
        {
            let mut bw = BufWriter::with_capacity(256 * 1024, &mut enc);
            write_state(&mut bw)?;
            bw.flush()?;
        }
        let _ = enc.finish()?;
    }
    let pos_state_end = f.stream_position()?;
    let state_zst_len = (pos_state_end - pos_state_start) as u32;

    // Frame 2: MQA delta KV pages + delta DSA k_idx
    let pos_kv_len = f.stream_position()?;
    f.write_all(&0u32.to_le_bytes())?;
    let pos_kv_start = f.stream_position()?;
    {
        let mut enc = zstd::stream::write::Encoder::new(&mut f, 1)?;
        {
            let mut bw = BufWriter::with_capacity(256 * 1024, &mut enc);
            write_kv(&mut bw)?;
            bw.flush()?;
        }
        let _ = enc.finish()?;
    }
    let pos_kv_end = f.stream_position()?;
    let kv_zst_len = (pos_kv_end - pos_kv_start) as u32;

    // Patch both frame lengths cleanly in-place
    f.seek(SeekFrom::Start(pos_state_len))?;
    f.write_all(&state_zst_len.to_le_bytes())?;
    f.seek(SeekFrom::Start(pos_kv_len))?;
    f.write_all(&kv_zst_len.to_le_bytes())?;
    f.flush()?;

    Ok((pos_kv_end, hdr_end_offset))
}

impl KvShardStore {
    pub fn open(dir: PathBuf, max_total_mb: usize, max_age_hours: u64) -> Self {
        let mut store = Self {
            dir,
            max_total_bytes: (max_total_mb.max(512) as u64) * 1024 * 1024,
            max_age_secs: max_age_hours.max(1) * 3600,
            shards: HashMap::new(),
            children_by_parent: HashMap::new(),
        };
        store.reload_index();
        store.prune();
        store
    }

    pub fn reload_index(&mut self) {
        self.shards.clear();
        self.children_by_parent.clear();
        let Ok(rd) = fs::read_dir(&self.dir) else {
            return;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("ncsh") {
                continue;
            }
            if let Ok(file_bytes) = entry.metadata().map(|m| m.len()) {
                if let Ok((header, hdr_end_offset)) = read_shard_header_only(&path) {
                    let id = header.id.clone();
                    self.shards.insert(
                        id,
                        CachedShard {
                            header,
                            path,
                            file_bytes,
                            hdr_end_offset,
                        },
                    );
                }
            }
        }
        // Garbage-collect any orphaned shards whose parent is missing on disk
        loop {
            let orphans: Vec<String> = self
                .shards
                .iter()
                .filter_map(|(id, sh)| {
                    if let Some(ref pid) = sh.header.parent_id {
                        if !self.shards.contains_key(pid) {
                            return Some(id.clone());
                        }
                    }
                    None
                })
                .collect();
            if orphans.is_empty() {
                break;
            }
            for oid in orphans {
                if let Some(sh) = self.shards.remove(&oid) {
                    let _ = fs::remove_file(&sh.path);
                }
            }
        }
        self.rebuild_children_index();
    }

    fn rebuild_children_index(&mut self) {
        self.children_by_parent.clear();
        for (id, sh) in &self.shards {
            self.children_by_parent
                .entry(sh.header.parent_id.clone())
                .or_default()
                .push(id.clone());
        }
    }

    pub fn shard_id_for(
        parent_id: Option<&str>,
        start_pos: usize,
        end_pos: usize,
        delta_tokens: &[u32],
        delta_img_sigs: &[(usize, u64)],
    ) -> String {
        compute_shard_id(parent_id, start_pos, end_pos, delta_tokens, delta_img_sigs)
    }

    pub fn has_shard(&self, id: &str) -> bool {
        self.shards.contains_key(id)
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.shards.values().map(|s| s.file_bytes).sum()
    }

    pub fn get_header(&self, id: &str) -> Option<&ShardHeader> {
        self.shards.get(id).map(|s| &s.header)
    }

    pub fn get_file_bytes(&self, id: &str) -> Option<u64> {
        self.shards.get(id).map(|s| s.file_bytes)
    }

    /// Reconstruct the root-to-leaf shard chain `[root, ..., id]` for a given shard ID.
    pub fn chain_to(&self, id: &str) -> Option<Vec<String>> {
        let mut rev = Vec::new();
        let mut cur = Some(id.to_string());
        let mut seen = HashSet::new();
        while let Some(cid) = cur {
            if !seen.insert(cid.clone()) {
                return None;
            }
            let sh = self.shards.get(&cid)?;
            rev.push(cid);
            cur = sh.header.parent_id.clone();
        }
        rev.reverse();
        Some(rev)
    }

    /// Return the shard chain ending at the most recently updated shard.
    pub fn latest_chain(&self) -> Option<(Vec<String>, u64)> {
        let (best_id, ts) = self
            .shards
            .values()
            .max_by_key(|s| (s.header.updated_unix, s.header.end_pos))
            .map(|s| (s.header.id.clone(), s.header.updated_unix))?;
        let chain = self.chain_to(&best_id)?;
        Some((chain, ts))
    }

    pub fn list_shards(&self) -> Vec<ShardInfo> {
        let mut out: Vec<ShardInfo> = self
            .shards
            .values()
            .map(|s| ShardInfo {
                id: s.header.id.clone(),
                parent_id: s.header.parent_id.clone(),
                kind: s.header.kind.clone(),
                start_pos: s.header.start_pos,
                end_pos: s.header.end_pos,
                updated_unix: s.header.updated_unix,
                file_bytes: s.file_bytes,
            })
            .collect();
        out.sort_by(|a, b| b.updated_unix.cmp(&a.updated_unix).then_with(|| a.start_pos.cmp(&b.start_pos)));
        out
    }

    /// Touch `updated_unix` in memory for an entire chain so active root/intermediate shards
    /// never get evicted by LRU pruning.
    pub fn touch_chain(&mut self, chain: &[String]) {
        let now = now_unix();
        for id in chain {
            if let Some(sh) = self.shards.get_mut(id) {
                sh.header.updated_unix = now;
            }
        }
    }

    /// Touch a shard and all its ancestors up to the root.
    pub fn touch_ancestors(&mut self, id: &str) {
        let now = now_unix();
        let mut cur = Some(id.to_string());
        while let Some(cid) = cur {
            if let Some(sh) = self.shards.get_mut(&cid) {
                sh.header.updated_unix = now;
                cur = sh.header.parent_id.clone();
            } else {
                break;
            }
        }
    }

    /// Walk the in-memory Merkle shard tree (<20 us, 0 disk I/O) to find the strictly longest
    /// matching shard chain `[root, ..., leaf]` whose tokens + image signatures are a strict
    /// prefix of `prompt_ids` (`end_pos < prompt_ids.len()`).
    /// When `max_end_pos` is `Some(cap)`, only chains with `end_pos <= cap` are considered
    /// (used to find the longest shard eligible for instant in-VRAM S-only rewind!).
    pub fn find_longest_chain(
        &self,
        prompt_ids: &[u32],
        img_sigs: &[(usize, u64)],
        max_end_pos: Option<usize>,
    ) -> Option<ShardChainMatch> {
        let limit = match max_end_pos {
            Some(cap) => cap.min(prompt_ids.len().saturating_sub(1)),
            None => prompt_ids.len().saturating_sub(1),
        };
        self.find_longest_chain_with_limit(prompt_ids, img_sigs, limit)
    }

    /// Same as `find_longest_chain`, but allows an exact match (`end_pos == tokens.len()`)
    /// so the engine can re-anchor `last_shard_id / last_shard_pos` after a checkpoint or snapshot restore.
    pub fn find_exact_or_prefix_chain(
        &self,
        tokens: &[u32],
        img_sigs: &[(usize, u64)],
    ) -> Option<ShardChainMatch> {
        self.find_longest_chain_with_limit(tokens, img_sigs, tokens.len())
    }

    fn find_longest_chain_with_limit(
        &self,
        prompt_ids: &[u32],
        img_sigs: &[(usize, u64)],
        limit: usize,
    ) -> Option<ShardChainMatch> {
        if limit < 16 {
            return None;
        }
        let mut best: Option<ShardChainMatch> = None;
        let mut cur_chain: Vec<String> = Vec::with_capacity(32);

        fn dfs(
            store: &KvShardStore,
            parent_key: Option<String>,
            expected_pos: usize,
            prompt_ids: &[u32],
            img_sigs: &[(usize, u64)],
            limit: usize,
            cur_chain: &mut Vec<String>,
            best: &mut Option<ShardChainMatch>,
        ) {
            let Some(children) = store.children_by_parent.get(&parent_key) else {
                return;
            };
            for cid in children {
                let Some(sh) = store.shards.get(cid) else {
                    continue;
                };
                let h = &sh.header;
                if h.start_pos != expected_pos || h.end_pos <= h.start_pos || h.end_pos > limit {
                    continue;
                }
                if h.delta_tokens.len() != h.end_pos - h.start_pos {
                    continue;
                }
                if &prompt_ids[h.start_pos..h.end_pos] != h.delta_tokens.as_slice() {
                    continue;
                }
                if !img_sigs_match_range(&h.delta_img_sigs, img_sigs, h.start_pos, h.end_pos) {
                    continue;
                }
                cur_chain.push(cid.clone());
                if best.as_ref().map_or(true, |b| h.end_pos > b.end_pos) {
                    *best = Some(ShardChainMatch {
                        chain: cur_chain.clone(),
                        end_pos: h.end_pos,
                    });
                }
                dfs(
                    store,
                    Some(cid.clone()),
                    h.end_pos,
                    prompt_ids,
                    img_sigs,
                    limit,
                    cur_chain,
                    best,
                );
                cur_chain.pop();
            }
        }

        dfs(self, None, 0, prompt_ids, img_sigs, limit, &mut cur_chain, &mut best);
        best
    }

    /// Reconstruct the full `(tokens, img_sigs)` vector represented by a matched shard chain.
    pub fn reconstruct_chain_meta(&self, chain: &[String]) -> Result<(Vec<u32>, Vec<(usize, u64)>)> {
        let mut tokens = Vec::new();
        let mut img_sigs = Vec::new();
        for id in chain {
            let sh = self
                .shards
                .get(id)
                .ok_or_else(|| anyhow!("Shard '{}' missing from index", id))?;
            tokens.extend_from_slice(&sh.header.delta_tokens);
            img_sigs.extend_from_slice(&sh.header.delta_img_sigs);
        }
        Ok((tokens, img_sigs))
    }

    /// Atomically save a two-frame `NCSH` v1 shard if not already present (O(1) deduplication!).
    pub fn save_shard_streaming<FS, FK>(
        &mut self,
        parent_id: Option<String>,
        kind: &str,
        start_pos: usize,
        end_pos: usize,
        delta_tokens: Vec<u32>,
        delta_img_sigs: Vec<(usize, u64)>,
        write_state: FS,
        write_kv: FK,
    ) -> Result<(ShardInfo, bool)>
    where
        FS: FnOnce(&mut dyn Write) -> Result<()>,
        FK: FnOnce(&mut dyn Write) -> Result<()>,
    {
        if end_pos <= start_pos || delta_tokens.len() != end_pos - start_pos {
            bail!(
                "Invalid shard token delta range {}..{} (len {})",
                start_pos,
                end_pos,
                delta_tokens.len()
            );
        }
        let id = compute_shard_id(
            parent_id.as_deref(),
            start_pos,
            end_pos,
            &delta_tokens,
            &delta_img_sigs,
        );
        if self.shards.contains_key(&id) {
            self.touch_ancestors(&id);
            let sh = &self.shards[&id];
            return Ok((
                ShardInfo {
                    id: sh.header.id.clone(),
                    parent_id: sh.header.parent_id.clone(),
                    kind: sh.header.kind.clone(),
                    start_pos: sh.header.start_pos,
                    end_pos: sh.header.end_pos,
                    updated_unix: sh.header.updated_unix,
                    file_bytes: sh.file_bytes,
                },
                false,
            ));
        }

        fs::create_dir_all(&self.dir)
            .with_context(|| format!("Failed to create KV shard dir {}", self.dir.display()))?;
        let now = now_unix();
        let header = ShardHeader {
            id: id.clone(),
            parent_id: parent_id.clone(),
            kind: kind.to_string(),
            start_pos,
            end_pos,
            created_unix: now,
            updated_unix: now,
            delta_tokens,
            delta_img_sigs,
        };

        let path = self.dir.join(format!("{}.ncsh", id));
        let tmp_path = self.dir.join(format!("{}.ncsh.tmp", id));
        let (file_bytes, hdr_end_offset) =
            write_shard_two_frame_streaming(&tmp_path, &header, write_state, write_kv)?;
        fs::rename(&tmp_path, &path)
            .with_context(|| format!("Failed to commit KV shard {}", path.display()))?;

        let info = ShardInfo {
            id: id.clone(),
            parent_id: parent_id.clone(),
            kind: header.kind.clone(),
            start_pos,
            end_pos,
            updated_unix: now,
            file_bytes,
        };
        self.shards.insert(
            id.clone(),
            CachedShard {
                header,
                path,
                file_bytes,
                hdr_end_offset,
            },
        );
        self.children_by_parent
            .entry(parent_id)
            .or_default()
            .push(id.clone());
        self.touch_ancestors(&id);
        self.prune_protecting(Some(&id));
        Ok((info, true))
    }

    /// Load ONLY Frame 1 (32 GDP `state_s` + `conv_buf` + optional MTP) from a shard (~25-35 ms).
    /// Frame 2 (KV delta) is never read or decompressed!
    pub fn load_shard_state_only(&self, id: &str) -> Result<ShardStatePayload> {
        let sh = self
            .shards
            .get(id)
            .ok_or_else(|| anyhow!("KV shard '{}' not found", id))?;
        let mut f = File::open(&sh.path)?;
        f.seek(SeekFrom::Start(sh.hdr_end_offset))?;
        let mut len_buf = [0u8; 4];
        f.read_exact(&mut len_buf)?;
        let state_zst_len = u32::from_le_bytes(len_buf) as u64;

        let limited = f.take(state_zst_len);
        let mut dec = zstd::stream::read::Decoder::new(limited)?;
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw)?;
        let mut cur = Cursor::new(raw.as_slice());

        let n_gdp = get_u32(&mut cur)? as usize;
        let mut gdp_states = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            let s = get_bytes(&mut cur)?;
            let c = get_bytes(&mut cur)?;
            gdp_states.push((s, c));
        }
        let has_mtp = get_u8(&mut cur)? != 0;
        let mtp = if has_mtp {
            let mtp_pos = get_u64(&mut cur)? as usize;
            let h_prev = get_bytes(&mut cur)?;
            let k_bytes = get_bytes(&mut cur)?;
            let v_bytes = get_bytes(&mut cur)?;
            Some(MtpSnapshot {
                mtp_pos,
                h_prev,
                k_bytes,
                v_bytes,
            })
        } else {
            None
        };
        Ok(ShardStatePayload { gdp_states, mtp })
    }

    /// Stream ONLY Frame 2 (MQA delta KV pages + delta DSA `k_idx`) directly into `import_fn`,
    /// seeking right past Frame 1 (`state_zst_len` bytes) with zero decompression of GDP state!
    pub fn stream_shard_kv_delta<F>(&self, id: &str, import_fn: F) -> Result<()>
    where
        F: FnOnce(&mut dyn Read) -> Result<()>,
    {
        let sh = self
            .shards
            .get(id)
            .ok_or_else(|| anyhow!("KV shard '{}' not found", id))?;
        let mut f = File::open(&sh.path)?;
        f.seek(SeekFrom::Start(sh.hdr_end_offset))?;
        let mut len_buf = [0u8; 4];
        f.read_exact(&mut len_buf)?;
        let state_zst_len = u32::from_le_bytes(len_buf) as i64;
        f.seek(SeekFrom::Current(state_zst_len))?;
        f.read_exact(&mut len_buf)?;
        let kv_zst_len = u32::from_le_bytes(len_buf) as u64;

        let limited = f.take(kv_zst_len);
        let mut dec = zstd::stream::read::Decoder::new(limited)?;
        import_fn(&mut dec)
    }

    pub fn clear_all(&mut self) -> usize {
        let n = self.shards.len();
        for (_, sh) in self.shards.drain() {
            let _ = fs::remove_file(&sh.path);
        }
        self.children_by_parent.clear();
        n
    }

    pub fn prune(&mut self) {
        self.prune_protecting(None);
    }

    /// Tree-preserving shard pruning:
    /// 1. At most ONE partial (`"tail"`) leaf per parent branch (replaces older sibling `"tail"`
    ///    leaves from rerolls/regenerations while keeping all full-shard leaves `"sys"` / `"sys_tools"`
    ///    / `"chunk10k"` and any `"tail"` that has children!).
    /// 2. TTL expiry (`max_age_secs`) applies only to stale partial `"tail"` leaves; full shard
    ///    branches stay reusable indefinitely until the total size cap needs space.
    /// 3. Over-budget (`max_total_bytes`) pruning evicts unprotected `"tail"` leaves first, then
    ///    peels back the stalest unused full-shard branch bottom-up (never deleting any parent with
    ///    live children or anything on the active protected chain).
    fn prune_protecting(&mut self, protect_leaf: Option<&str>) {
        let mut protected: HashSet<String> = HashSet::new();
        if let Some(leaf) = protect_leaf {
            let mut cur = Some(leaf.to_string());
            while let Some(cid) = cur {
                if let Some(sh) = self.shards.get(&cid) {
                    protected.insert(cid);
                    cur = sh.header.parent_id.clone();
                } else {
                    break;
                }
            }
        }

        let now = now_unix();
        let mut removed_any = false;

        // 1. Keep at most ONE partial ("tail") leaf per parent branch!
        {
            let mut child_counts: HashMap<String, usize> = HashMap::new();
            for sh in self.shards.values() {
                if let Some(ref pid) = sh.header.parent_id {
                    *child_counts.entry(pid.clone()).or_insert(0) += 1;
                }
            }
            let mut tail_leaves_by_parent: HashMap<Option<String>, Vec<String>> = HashMap::new();
            for (id, sh) in &self.shards {
                if sh.header.kind == "tail" && child_counts.get(id).copied().unwrap_or(0) == 0 {
                    tail_leaves_by_parent
                        .entry(sh.header.parent_id.clone())
                        .or_default()
                        .push(id.clone());
                }
            }
            for (_, mut leaves) in tail_leaves_by_parent {
                if leaves.len() <= 1 {
                    continue;
                }
                // Keep the protected leaf (if any), else the most recently updated (tie-break by longest end_pos)
                leaves.sort_by_key(|id| {
                    let sh = &self.shards[id];
                    let is_prot = if protected.contains(id) { 1u8 } else { 0u8 };
                    (is_prot, sh.header.updated_unix, sh.header.end_pos)
                });
                let _keep = leaves.pop();
                for stale_id in leaves {
                    if !protected.contains(&stale_id) {
                        if let Some(sh) = self.shards.remove(&stale_id) {
                            let _ = fs::remove_file(&sh.path);
                            removed_any = true;
                        }
                    }
                }
            }
        }

        // 2. TTL expiry of old partial ("tail") leaves only (full shard branches stay warm!)
        {
            let mut child_counts: HashMap<String, usize> = HashMap::new();
            for sh in self.shards.values() {
                if let Some(ref pid) = sh.header.parent_id {
                    *child_counts.entry(pid.clone()).or_insert(0) += 1;
                }
            }
            let expired_tails: Vec<String> = self
                .shards
                .iter()
                .filter_map(|(id, sh)| {
                    if !protected.contains(id)
                        && sh.header.kind == "tail"
                        && child_counts.get(id).copied().unwrap_or(0) == 0
                        && now.saturating_sub(sh.header.updated_unix) > self.max_age_secs
                    {
                        Some(id.clone())
                    } else {
                        None
                    }
                })
                .collect();
            for id in expired_tails {
                if let Some(sh) = self.shards.remove(&id) {
                    let _ = fs::remove_file(&sh.path);
                    removed_any = true;
                }
            }
        }

        // 3. Over-budget LRU pruning: evict partial ("tail") leaves first, then oldest full-shard branch leaves
        while self.total_bytes() > self.max_total_bytes && self.shards.len() > 1 {
            let mut child_counts: HashMap<String, usize> = HashMap::new();
            for sh in self.shards.values() {
                if let Some(ref pid) = sh.header.parent_id {
                    *child_counts.entry(pid.clone()).or_insert(0) += 1;
                }
            }
            let victim = self
                .shards
                .iter()
                .filter(|(id, _)| {
                    !protected.contains(*id) && child_counts.get(*id).copied().unwrap_or(0) == 0
                })
                .min_by_key(|(_, sh)| {
                    let tier = if sh.header.kind == "tail" { 0u8 } else { 1u8 };
                    (tier, sh.header.updated_unix, sh.header.end_pos)
                })
                .map(|(id, _)| id.clone());
            let Some(vid) = victim else {
                break;
            };
            if let Some(sh) = self.shards.remove(&vid) {
                let _ = fs::remove_file(&sh.path);
                removed_any = true;
            }
        }

        if removed_any {
            self.rebuild_children_index();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snap(tokens: Vec<u32>, img_sigs: Vec<(usize, u64)>, rewind_pos: usize) -> FullSessionSnapshot {
        let cur_pos = tokens.len();
        let rewind_ckpt = if rewind_pos > 0 && rewind_pos < cur_pos {
            Some(RewindCheckpointSnap {
                rewind_pos,
                gdp_states: vec![(vec![9, 8, 7, 6], vec![5, 4])],
                mtp_h_prev: vec![77; 16],
                mtp_pos: rewind_pos.saturating_sub(1),
            })
        } else {
            None
        };
        FullSessionSnapshot {
            header: SessionHeader {
                id: String::new(),
                created_unix: 0,
                updated_unix: 0,
                cur_pos,
                rewind_pos,
                preview: "test session".to_string(),
                img_sigs,
                tokens,
            },
            gdp_states: vec![(vec![1, 2, 3, 4], vec![5, 6])],
            mqa_layers: vec![MqaLayerSnapshot {
                hot_slots: vec![HotSlotSnap {
                    slot: 0,
                    pid: 0,
                    k_bf16: vec![7; 16],
                    v_fp8: vec![8; 8],
                    v_sc: vec![9; 4],
                }],
                ram_pages: vec![],
                k_idx_vram_len: 2,
                k_idx_vram_fp8: vec![11; 256],
                k_idx_vram_sc: vec![12; 8],
                k_idx_ram_fp8: vec![],
                k_idx_ram_sc: vec![],
            }],
            mtp: Some(MtpSnapshot {
                mtp_pos: cur_pos.saturating_sub(1),
                h_prev: vec![42; 16],
                k_bytes: vec![1; 32],
                v_bytes: vec![2; 32],
            }),
            rewind_ckpt,
        }
    }

    #[test]
    fn kv_stash_roundtrip_dedup_and_subagent_match() {
        let dir = std::env::temp_dir().join(format!("nemochonk_kv_backup_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store = KvBackupStore::open(dir.clone(), 4, 512, 24);

        // Save Main-Agent session (32 tokens)
        let main_t1: Vec<u32> = (100..132).collect();
        let i1 = store.save(dummy_snap(main_t1.clone(), vec![(10, 0xABCD)], 0)).unwrap();
        assert_eq!(store.slot_count(), 1);

        // Grow Main-Agent session (48 tokens, with pre-[THINK] turn boundary at 36) -> updates SAME slot in place!
        let main_t2: Vec<u32> = (100..148).collect();
        let i2 = store.save(dummy_snap(main_t2.clone(), vec![(10, 0xABCD)], 36)).unwrap();
        assert_eq!(i1.id, i2.id);
        assert_eq!(store.slot_count(), 1);

        // Subagent with different system prompt -> gets its own slot without evicting Main-Agent!
        let sub_t: Vec<u32> = (500..532).collect();
        let _ = store.save(dummy_snap(sub_t, vec![], 0)).unwrap();
        assert_eq!(store.slot_count(), 2);

        // Incoming Turn 3 (full history preserved) -> exact 48-tok match (use_rewind=false)!
        let main_t3: Vec<u32> = (100..160).collect();
        let hit = store.find_best_prefix_match(&main_t3, &[(10, 0xABCD)]);
        assert_eq!(hit, Some((i2.id.clone(), 48, false)));
        assert_eq!(store.find_best_prefix_match(&main_t3, &[(10, 0x9999)]), None);

        // Incoming Turn 3 with [THINK] stripped after pos 36 -> matches pre-[THINK] rewind boundary (36 tok, use_rewind=true)!
        let mut main_t3_stripped: Vec<u32> = (100..136).collect();
        main_t3_stripped.extend(900..920);
        let hit_rw = store.find_best_prefix_match(&main_t3_stripped, &[(10, 0xABCD)]);
        assert_eq!(hit_rw, Some((i2.id.clone(), 36, true)));

        // Full binary reload verifies bit-exact GDP + MQA + MTP + RewindCheckpoint payloads!
        let reloaded = store.load(&i2.id).unwrap();
        assert_eq!(reloaded.header.tokens, main_t2);
        assert_eq!(reloaded.header.rewind_pos, 36);
        assert_eq!(reloaded.gdp_states[0].0, vec![1, 2, 3, 4]);
        assert_eq!(reloaded.rewind_ckpt.as_ref().unwrap().gdp_states[0].0, vec![9, 8, 7, 6]);
        assert_eq!(reloaded.mqa_layers[0].hot_slots[0].k_bf16, vec![7; 16]);
        assert_eq!(reloaded.mtp.as_ref().unwrap().h_prev, vec![42; 16]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kv_shard_two_frame_chain_rollback_and_leaf_safe_prune() {
        let dir = std::env::temp_dir().join(format!("nemochonk_kv_shard_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store = KvShardStore::open(dir.clone(), 512, 72);

        let write_dummy_state = |tag: u8, pos: usize| {
            move |w: &mut dyn Write| -> Result<()> {
                write_u32(w, 2)?; // 2 GDP layers
                write_bytes(w, &[tag; 16])?;
                write_bytes(w, &[tag.wrapping_add(1); 8])?;
                write_bytes(w, &[tag.wrapping_add(2); 16])?;
                write_bytes(w, &[tag.wrapping_add(3); 8])?;
                write_u8(w, 1)?; // has MTP
                write_u64(w, pos as u64)?;
                write_bytes(w, &[tag; 12])?;
                write_bytes(w, &[tag; 10])?;
                write_bytes(w, &[tag; 10])?;
                Ok(())
            }
        };
        let write_dummy_kv = |payload: Vec<u8>| {
            move |w: &mut dyn Write| -> Result<()> {
                w.write_all(&payload)?;
                Ok(())
            }
        };

        // 1. Save [Sys] root shard (0..300)
        let sys_toks: Vec<u32> = (1..301).collect();
        let (sh_sys, created0) = store
            .save_shard_streaming(
                None,
                "sys",
                0,
                300,
                sys_toks.clone(),
                vec![],
                write_dummy_state(0x10, 300),
                write_dummy_kv(b"KV_DELTA_SYS".to_vec()),
            )
            .unwrap();
        assert!(created0);

        // Deduplication check: identical [Sys] skips disk write!
        let (sh_sys_dup, created_dup) = store
            .save_shard_streaming(
                None,
                "sys",
                0,
                300,
                sys_toks.clone(),
                vec![],
                write_dummy_state(0xFF, 300),
                write_dummy_kv(b"SHOULD_NOT_OVERWRITE".to_vec()),
            )
            .unwrap();
        assert!(!created_dup);
        assert_eq!(sh_sys.id, sh_sys_dup.id);

        // 2. Save [Chunk 1] (300..1300) with an image signature at pos 500
        let c1_toks: Vec<u32> = (1000..2000).collect();
        let (sh_c1, _) = store
            .save_shard_streaming(
                Some(sh_sys.id.clone()),
                "chunk10k",
                300,
                1300,
                c1_toks.clone(),
                vec![(500, 0xCAFE_BABE)],
                write_dummy_state(0x20, 1300),
                write_dummy_kv(b"KV_DELTA_C1".to_vec()),
            )
            .unwrap();

        // 3. Save [Chunk 2] (1300..2300)
        let c2_toks: Vec<u32> = (2000..3000).collect();
        let (sh_c2, _) = store
            .save_shard_streaming(
                Some(sh_c1.id.clone()),
                "chunk10k",
                1300,
                2300,
                c2_toks.clone(),
                vec![],
                write_dummy_state(0x30, 2300),
                write_dummy_kv(b"KV_DELTA_C2".to_vec()),
            )
            .unwrap();
        assert_eq!(store.shard_count(), 3);

        // Reload index from disk to verify header-only scanning & Merkle tree rebuild!
        let store2 = KvShardStore::open(dir.clone(), 512, 72);
        assert_eq!(store2.shard_count(), 3);

        // A. Full session continuation (2500 tok) -> matches [Sys, C1, C2] (end_pos = 2300)
        let mut p_full = Vec::new();
        p_full.extend_from_slice(&sys_toks);
        p_full.extend_from_slice(&c1_toks);
        p_full.extend_from_slice(&c2_toks);
        p_full.extend(9000..9200);
        let m_full = store2
            .find_longest_chain(&p_full, &[(500, 0xCAFE_BABE)], None)
            .unwrap();
        assert_eq!(m_full.end_pos, 2300);
        assert_eq!(m_full.chain, vec![sh_sys.id.clone(), sh_c1.id.clone(), sh_c2.id.clone()]);

        // B. History reversal (edited at pos 1500, inside C2!) -> rolls back cleanly to [Sys, C1] (1300)!
        let mut p_rev = Vec::new();
        p_rev.extend_from_slice(&sys_toks);
        p_rev.extend_from_slice(&c1_toks);
        p_rev.extend(7000..7300);
        let m_rev = store2
            .find_longest_chain(&p_rev, &[(500, 0xCAFE_BABE)], None)
            .unwrap();
        assert_eq!(m_rev.end_pos, 1300);
        assert_eq!(m_rev.chain, vec![sh_sys.id.clone(), sh_c1.id.clone()]);

        // C. max_end_pos cap (e.g. VRAM only has up to 1400) -> matches [Sys, C1] (1300)!
        let m_cap = store2
            .find_longest_chain(&p_full, &[(500, 0xCAFE_BABE)], Some(1400))
            .unwrap();
        assert_eq!(m_cap.end_pos, 1300);

        // D. Different user prompt sharing ONLY the same [System prompt] -> reuses [Sys] (300)!
        let mut p_sub = sys_toks.clone();
        p_sub.extend(8000..8200);
        let m_sub = store2.find_longest_chain(&p_sub, &[], None).unwrap();
        assert_eq!(m_sub.end_pos, 300);
        assert_eq!(m_sub.chain, vec![sh_sys.id.clone()]);

        // E. Image signature mismatch at pos 500 -> rolls back to [Sys] instead of broken C1!
        let m_img_miss = store2
            .find_longest_chain(&p_full, &[(500, 0xDEAD_BEEF)], None)
            .unwrap();
        assert_eq!(m_img_miss.end_pos, 300);

        // F. Two-frame independent reads: Frame 1 (S only) & Frame 2 (KV delta only, skipping Frame 1!)
        let st_c1 = store2.load_shard_state_only(&sh_c1.id).unwrap();
        assert_eq!(st_c1.gdp_states.len(), 2);
        assert_eq!(st_c1.gdp_states[0].0, vec![0x20; 16]);
        assert_eq!(st_c1.mtp.as_ref().unwrap().mtp_pos, 1300);

        let mut kv_buf = Vec::new();
        store2
            .stream_shard_kv_delta(&sh_c2.id, |r| {
                r.read_to_end(&mut kv_buf)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(kv_buf, b"KV_DELTA_C2");

        // G. Partial ("tail") leaf policy:
        //    - Keep ONLY 1 "tail" leaf per parent branch (reroll replaces previous sibling tail leaf!)
        //    - Keep ALL full-shard ("chunk10k") sibling leaves!
        //    - Never delete a "tail" shard that already has a child!
        let mut store3 = store2;
        let (sh_c2_alt, _) = store3
            .save_shard_streaming(
                Some(sh_c1.id.clone()),
                "chunk10k",
                1300,
                2300,
                (3000..4000).collect(),
                vec![],
                write_dummy_state(0x31, 2300),
                write_dummy_kv(b"KV_DELTA_C2_ALT".to_vec()),
            )
            .unwrap();
        // Both full-shard sibling leaves exist under sh_c1!
        assert!(store3.has_shard(&sh_c2.id));
        assert!(store3.has_shard(&sh_c2_alt.id));

        // Save tail_a under sh_c1, then reroll tail_b under sh_c1 -> tail_a replaced, tail_b kept!
        let (sh_tail_a, _) = store3
            .save_shard_streaming(
                Some(sh_c1.id.clone()),
                "tail",
                1300,
                1600,
                (4000..4300).collect(),
                vec![],
                write_dummy_state(0x40, 1600),
                write_dummy_kv(b"TAIL_A".to_vec()),
            )
            .unwrap();
        assert!(store3.has_shard(&sh_tail_a.id));

        let (sh_tail_b, _) = store3
            .save_shard_streaming(
                Some(sh_c1.id.clone()),
                "tail",
                1300,
                1650,
                (5000..5350).collect(),
                vec![],
                write_dummy_state(0x41, 1650),
                write_dummy_kv(b"TAIL_B".to_vec()),
            )
            .unwrap();
        assert!(!store3.has_shard(&sh_tail_a.id), "Older sibling tail leaf should be replaced!");
        assert!(store3.has_shard(&sh_tail_b.id));
        // Full-shard sibling leaves remain completely untouched!
        assert!(store3.has_shard(&sh_c2.id));
        assert!(store3.has_shard(&sh_c2_alt.id));

        // Promote sh_tail_b into an interior node by adding a child chunk10k, then add sibling sh_tail_c:
        // sh_tail_b MUST survive because it has a child!
        let (sh_tail_b_child, _) = store3
            .save_shard_streaming(
                Some(sh_tail_b.id.clone()),
                "chunk10k",
                1650,
                2650,
                (6000..7000).collect(),
                vec![],
                write_dummy_state(0x42, 2650),
                write_dummy_kv(b"CHILD_OF_TAIL_B".to_vec()),
            )
            .unwrap();
        let (sh_tail_c, _) = store3
            .save_shard_streaming(
                Some(sh_c1.id.clone()),
                "tail",
                1300,
                1700,
                (7000..7400).collect(),
                vec![],
                write_dummy_state(0x43, 1700),
                write_dummy_kv(b"TAIL_C".to_vec()),
            )
            .unwrap();
        assert!(store3.has_shard(&sh_tail_b.id), "Tail with child must NOT be deleted!");
        assert!(store3.has_shard(&sh_tail_b_child.id));
        assert!(store3.has_shard(&sh_tail_c.id));

        // H. Tail-first over-budget branch prune: cap budget just below total so ONLY sh_tail_c is evicted first!
        let cur_total = store3.total_bytes();
        let tail_c_sz = store3.get_file_bytes(&sh_tail_c.id).unwrap();
        store3.max_total_bytes = cur_total - 1;
        store3.prune_protecting(Some(&sh_c1.id));
        assert!(!store3.has_shard(&sh_tail_c.id), "Over-budget prune should evict tail leaf before full shards!");
        assert!(store3.has_shard(&sh_c2.id));
        assert!(store3.has_shard(&sh_c2_alt.id));
        assert_eq!(store3.total_bytes(), cur_total - tail_c_sz);

        // Extreme budget cap while protecting sh_c1 -> prunes all unprotected branches bottom-up, never sh_sys/sh_c1!
        store3.max_total_bytes = 1;
        store3.prune_protecting(Some(&sh_c1.id));
        assert!(store3.has_shard(&sh_sys.id));
        assert!(store3.has_shard(&sh_c1.id));
        assert!(!store3.has_shard(&sh_c2.id));
        assert!(!store3.has_shard(&sh_c2_alt.id));
        assert!(!store3.has_shard(&sh_tail_b_child.id));

        let _ = fs::remove_dir_all(&dir);
    }
}
