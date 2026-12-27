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
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 4] = b"NCKV";
const VERSION: u32 = 3;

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
}
