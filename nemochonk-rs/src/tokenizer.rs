//! Authentic Tekken v15 BPE tokenizer & Mistral v15 chat-template formatter.

use anyhow::{Context, Result};
use base64::Engine as _;
use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Deserialize)]
struct TekkenJson {
    config: TekkenConfig,
    vocab: Vec<VocabEntry>,
    special_tokens: Vec<SpecialEntry>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct VocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct SpecialEntry {
    rank: usize,
    token_str: String,
}

pub struct TekkenTokenizer {
    pub num_special: usize,
    pub vocab_size: usize,
    pattern: Regex,
    special_to_id: HashMap<String, u32>,
    named_specials: Vec<(String, u32)>,
    id_to_bytes: Vec<Vec<u8>>,
    mergeable_ranks: HashMap<Vec<u8>, usize>,
}

impl TekkenTokenizer {
    pub const BOS_ID: u32 = 1;
    pub const EOS_ID: u32 = 2;
    pub const INST_START_ID: u32 = 3;
    pub const INST_END_ID: u32 = 4;
    pub const AVAILABLE_TOOLS_START_ID: u32 = 5;
    pub const AVAILABLE_TOOLS_END_ID: u32 = 6;
    pub const TOOL_RESULTS_START_ID: u32 = 7;
    pub const TOOL_RESULTS_END_ID: u32 = 8;
    pub const TOOL_CALLS_ID: u32 = 9;
    pub const IMG_ID: u32 = 10;
    pub const IMG_BREAK_ID: u32 = 12;
    pub const IMG_END_ID: u32 = 13;
    pub const SYS_START_ID: u32 = 17;
    pub const SYS_END_ID: u32 = 18;
    pub const TOOL_CONTENT_ID: u32 = 19;
    pub const ARGS_ID: u32 = 32;
    pub const CALL_ID_ID: u32 = 33;
    pub const THINK_START_ID: u32 = 34;
    pub const THINK_END_ID: u32 = 35;

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path)
            .with_context(|| format!("Failed to read tokenizer {}", path.display()))?;
        let data: TekkenJson = serde_json::from_slice(&raw)?;

        let num_special = data.config.default_num_special_tokens;
        let vocab_size = data.config.default_vocab_size;
        let pattern = Regex::new(&data.config.pattern)
            .context("Failed to compile Tekken v15 regex pattern")?;

        let mut special_to_id = HashMap::with_capacity(data.special_tokens.len());
        let mut named_specials = Vec::new();
        let mut id_to_bytes = vec![Vec::new(); vocab_size];

        for sp in data.special_tokens {
            let tid = sp.rank as u32;
            if (tid as usize) < vocab_size {
                id_to_bytes[tid as usize] = sp.token_str.as_bytes().to_vec();
            }
            if !sp.token_str.starts_with("<SPECIAL_") {
                named_specials.push((sp.token_str.clone(), tid));
            }
            special_to_id.insert(sp.token_str, tid);
        }
        named_specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut mergeable_ranks = HashMap::with_capacity(data.vocab.len());
        for v in data.vocab {
            let bytes = b64.decode(&v.token_bytes)?;
            let tid = v.rank + num_special;
            if tid < vocab_size {
                id_to_bytes[tid] = bytes.clone();
            }
            mergeable_ranks.entry(bytes).or_insert(v.rank);
        }

        Ok(Self {
            num_special,
            vocab_size,
            pattern,
            special_to_id,
            named_specials,
            id_to_bytes,
            mergeable_ranks,
        })
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&rank) = self.mergeable_ranks.get(piece) {
            out.push((rank + self.num_special) as u32);
            return;
        }
        if piece.len() <= 1 {
            if let Some(&rank) = self.mergeable_ranks.get(piece) {
                out.push((rank + self.num_special) as u32);
            }
            return;
        }

        let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
        let mut pair_buf = Vec::with_capacity(64);
        while parts.len() > 1 {
            let mut best_rank: Option<usize> = None;
            let mut best_idx: usize = usize::MAX;
            for i in 0..parts.len() - 1 {
                pair_buf.clear();
                pair_buf.extend_from_slice(&parts[i]);
                pair_buf.extend_from_slice(&parts[i + 1]);
                if let Some(&r) = self.mergeable_ranks.get(&pair_buf) {
                    if best_rank.map_or(true, |br| r < br) {
                        best_rank = Some(r);
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let next = parts.remove(best_idx + 1);
            parts[best_idx].extend_from_slice(&next);
        }

        for p in parts {
            if let Some(&r) = self.mergeable_ranks.get(&p) {
                out.push((r + self.num_special) as u32);
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut start = 0usize;
        while start < text.len() {
            match self.pattern.find_from_pos(text, start) {
                Ok(Some(m)) => {
                    if m.start() > start {
                        self.bpe_encode_piece(&text.as_bytes()[start..m.start()], out);
                    }
                    self.bpe_encode_piece(m.as_str().as_bytes(), out);
                    start = m.end();
                }
                _ => {
                    self.bpe_encode_piece(&text.as_bytes()[start..], out);
                    break;
                }
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool, allow_special: bool) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        if add_bos {
            ids.push(Self::BOS_ID);
        }
        if text.is_empty() {
            return ids;
        }
        if !allow_special {
            self.encode_plain(text, &mut ids);
            return ids;
        }

        let mut pos = 0usize;
        while pos < text.len() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            let rest = &text[pos..];
            for (sp, tid) in &self.named_specials {
                if let Some(found) = rest.find(sp.as_str()) {
                    let abs = pos + found;
                    if earliest.map_or(true, |(ea, _, _)| abs < ea) {
                        earliest = Some((abs, sp.len(), *tid));
                    }
                }
            }
            match earliest {
                Some((abs, len, tid)) => {
                    if abs > pos {
                        self.encode_plain(&text[pos..abs], &mut ids);
                    }
                    ids.push(tid);
                    pos = abs + len;
                }
                None => {
                    self.encode_plain(&text[pos..], &mut ids);
                    break;
                }
            }
        }
        ids
    }

    pub fn format_chat(&self, messages: &[(String, String)], thinking: bool) -> Vec<u32> {
        let mut ids = vec![Self::BOS_ID];
        for (role, content) in messages {
            match role.as_str() {
                "system" => {
                    ids.push(Self::SYS_START_ID);
                    ids.extend(self.encode(content, false, false));
                    ids.push(Self::SYS_END_ID);
                }
                "user" => {
                    ids.push(Self::INST_START_ID);
                    ids.extend(self.encode(content, false, false));
                    ids.push(Self::INST_END_ID);
                }
                "assistant" => {
                    ids.extend(self.encode(content, false, true));
                    ids.push(Self::EOS_ID);
                }
                _ => {
                    ids.push(Self::INST_START_ID);
                    ids.extend(self.encode(content, false, false));
                    ids.push(Self::INST_END_ID);
                }
            }
        }
        if thinking {
            ids.push(Self::THINK_START_ID);
        }
        ids
    }

    /// Append Mistral/Pixtral 2D image token grid: `grid_h` rows of `grid_w` `[IMG]` tokens,
    /// separated by `[IMG_BREAK]` and terminated by `[IMG_END]`. Returns prompt indices of every `[IMG]` token.
    pub fn push_image_grid(ids: &mut Vec<u32>, grid_h: usize, grid_w: usize) -> Vec<usize> {
        let mut img_positions = Vec::with_capacity(grid_h * grid_w);
        for r in 0..grid_h {
            for _ in 0..grid_w {
                img_positions.push(ids.len());
                ids.push(Self::IMG_ID);
            }
            if r + 1 < grid_h {
                ids.push(Self::IMG_BREAK_ID);
            } else {
                ids.push(Self::IMG_END_ID);
            }
        }
        img_positions
    }

    /// Full Mistral v15 (Tekken v15) multimodal chat formatter returning:
    /// - `prompt_ids`: token sequence including `[IMG]`, `[IMG_BREAK]`, `[IMG_END]`
    /// - `image_spans`: per-image `(img_index, img_token_positions, start_pos, hash64)`
    pub fn format_chat_v15_multimodal(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        thinking: bool,
        forced_tool_name: Option<&str>,
    ) -> (Vec<u32>, Vec<ImageTokenSpan>) {
        let mut ids = vec![Self::BOS_ID];
        let mut spans: Vec<ImageTokenSpan> = Vec::new();

        // 1. Merge leading system/developer messages into one [SYSTEM_PROMPT] block
        let mut idx = 0usize;
        let mut sys_parts: Vec<&str> = Vec::new();
        while idx < messages.len()
            && (messages[idx].role == "system" || messages[idx].role == "developer")
        {
            if !messages[idx].content.is_empty() {
                sys_parts.push(messages[idx].content.as_str());
            }
            idx += 1;
        }
        if !sys_parts.is_empty() {
            let merged = sys_parts.join("\n\n");
            ids.push(Self::SYS_START_ID);
            ids.extend(self.encode(&merged, false, false));
            ids.push(Self::SYS_END_ID);
        }

        // 2. Inject [AVAILABLE_TOOLS] right before the first user turn (Mistral v13/v15 spec)
        if let Some(tj) = tools_json {
            if !tj.is_empty() {
                ids.push(Self::AVAILABLE_TOOLS_START_ID);
                ids.extend(self.encode(tj, false, false));
                ids.push(Self::AVAILABLE_TOOLS_END_ID);
            }
        }

        // 3. Format conversation turns (preserving exact inline order of text & images!)
        for m in &messages[idx..] {
            match m.role.as_str() {
                "system" | "developer" => {
                    if !m.content.is_empty() {
                        ids.push(Self::SYS_START_ID);
                        ids.extend(self.encode(&m.content, false, false));
                        ids.push(Self::SYS_END_ID);
                    }
                }
                "user" => {
                    ids.push(Self::INST_START_ID);
                    if let Some(ref parts) = m.parts {
                        for part in parts {
                            match part {
                                ChatPart::Text(txt) => {
                                    if !txt.is_empty() {
                                        ids.extend(self.encode(txt, false, false));
                                    }
                                }
                                ChatPart::Image {
                                    img_index,
                                    grid_h,
                                    grid_w,
                                    hash64,
                                } => {
                                    let start_pos = ids.len();
                                    let positions = Self::push_image_grid(&mut ids, *grid_h, *grid_w);
                                    spans.push(ImageTokenSpan {
                                        img_index: *img_index,
                                        start_pos,
                                        hash64: *hash64,
                                        positions,
                                    });
                                }
                            }
                        }
                    } else if !m.content.is_empty() {
                        ids.extend(self.encode(&m.content, false, false));
                    }
                    ids.push(Self::INST_END_ID);
                }
                "assistant" => {
                    if let Some(ref r) = m.reasoning_content {
                        if !r.is_empty() {
                            ids.push(Self::THINK_START_ID);
                            ids.extend(self.encode(r, false, false));
                            ids.push(Self::THINK_END_ID);
                        }
                    }
                    if !m.content.is_empty() {
                        ids.extend(self.encode(&m.content, false, false));
                    }
                    for tc in &m.tool_calls {
                        ids.push(Self::TOOL_CALLS_ID);
                        ids.extend(self.encode(&tc.name, false, false));
                        ids.push(Self::ARGS_ID);
                        let args_s = if tc.arguments.is_empty() { "{}" } else { tc.arguments.as_str() };
                        ids.extend(self.encode(args_s, false, false));
                    }
                    ids.push(Self::EOS_ID);
                }
                "tool" => {
                    ids.push(Self::TOOL_RESULTS_START_ID);
                    if let Some(ref parts) = m.parts {
                        for part in parts {
                            match part {
                                ChatPart::Text(txt) => {
                                    if !txt.is_empty() {
                                        ids.extend(self.encode(txt, false, false));
                                    }
                                }
                                ChatPart::Image {
                                    img_index,
                                    grid_h,
                                    grid_w,
                                    hash64,
                                } => {
                                    let start_pos = ids.len();
                                    let positions = Self::push_image_grid(&mut ids, *grid_h, *grid_w);
                                    spans.push(ImageTokenSpan {
                                        img_index: *img_index,
                                        start_pos,
                                        hash64: *hash64,
                                        positions,
                                    });
                                }
                            }
                        }
                    } else if !m.content.is_empty() {
                        ids.extend(self.encode(&m.content, false, false));
                    }
                    ids.push(Self::TOOL_RESULTS_END_ID);
                }
                _ => {
                    ids.push(Self::INST_START_ID);
                    ids.extend(self.encode(&m.content, false, false));
                    ids.push(Self::INST_END_ID);
                }
            }
        }

        // 4. Optional assistant turn priming
        if let Some(fn_name) = forced_tool_name {
            ids.push(Self::TOOL_CALLS_ID);
            ids.extend(self.encode(fn_name, false, false));
            ids.push(Self::ARGS_ID);
        } else if thinking {
            ids.push(Self::THINK_START_ID);
        }
        (ids, spans)
    }

    /// Full Mistral v15 (Tekken v15) chat formatter supporting system/developer prompts,
    /// `[AVAILABLE_TOOLS]`, `[THINK]...[/THINK]` history, `[TOOL_CALLS]name[ARGS]{...}`,
    /// `[TOOL_RESULTS]...[/TOOL_RESULTS]`, and optional forced tool prefix!
    pub fn format_chat_v15(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        thinking: bool,
        forced_tool_name: Option<&str>,
    ) -> Vec<u32> {
        self.format_chat_v15_multimodal(messages, tools_json, thinking, forced_tool_name)
            .0
    }

    pub fn token_bytes(&self, tid: u32, skip_special: bool) -> &[u8] {
        let idx = tid as usize;
        if skip_special && idx < self.num_special {
            if tid != Self::THINK_START_ID && tid != Self::THINK_END_ID {
                return &[];
            }
        }
        if idx < self.vocab_size {
            &self.id_to_bytes[idx]
        } else {
            &[]
        }
    }

    pub fn token_bytes_content_only(&self, tid: u32) -> &[u8] {
        let idx = tid as usize;
        if idx < self.num_special || idx >= self.vocab_size {
            return &[];
        }
        &self.id_to_bytes[idx]
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut buf = Vec::new();
        for &tid in ids {
            buf.extend_from_slice(self.token_bytes(tid, skip_special));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

pub enum ChatPart {
    Text(String),
    Image {
        img_index: usize,
        grid_h: usize,
        grid_w: usize,
        hash64: u64,
    },
}

#[derive(Clone, Debug)]
pub struct ImageTokenSpan {
    pub img_index: usize,
    pub start_pos: usize,
    pub hash64: u64,
    pub positions: Vec<usize>,
}

pub struct ChatToolCall {
    pub name: String,
    pub arguments: String,
}

pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub parts: Option<Vec<ChatPart>>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
}

pub struct StreamDecoder {
    pending: Vec<u8>,
    skip_special: bool,
    suppress_all_special: bool,
}

impl StreamDecoder {
    pub fn new(skip_special: bool) -> Self {
        Self {
            pending: Vec::with_capacity(64),
            skip_special,
            suppress_all_special: false,
        }
    }

    pub fn new_content_only() -> Self {
        Self {
            pending: Vec::with_capacity(64),
            skip_special: true,
            suppress_all_special: true,
        }
    }

    pub fn push(&mut self, tok: &TekkenTokenizer, tid: u32) -> String {
        let b = if self.suppress_all_special {
            tok.token_bytes_content_only(tid)
        } else {
            tok.token_bytes(tid, self.skip_special)
        };
        self.push_bytes(b)
    }

    /// UTF-8-resilient incremental byte decoder using `Utf8Error::valid_up_to()` + `error_len()`.
    /// Valid incomplete multi-byte tails (<= 3 B) remain buffered for the next token; any genuine
    /// invalid byte sequence emits `\u{FFFD}` and drains immediately so `pending` can never wedge.
    pub fn push_bytes(&mut self, b: &[u8]) -> String {
        if b.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(b);
        let mut out = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    if good > 0 {
                        // Safety: `from_utf8` verified `..good` is valid UTF-8.
                        let valid = unsafe { std::str::from_utf8_unchecked(&self.pending[..good]) };
                        out.push_str(valid);
                        self.pending.drain(..good);
                    }
                    if let Some(bad_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        let drop_n = bad_len.min(self.pending.len()).max(1);
                        self.pending.drain(..drop_n);
                    } else {
                        // Genuinely incomplete trailing UTF-8 sequence (1..=3 bytes): wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod stream_decoder_tests {
    use super::*;

    #[test]
    fn stream_decoder_never_wedges_on_invalid_utf8() {
        let mut dec = StreamDecoder::new(true);
        // 1) Split em-dash (U+2014 = E2 80 94) across 3 chunks
        assert_eq!(dec.push_bytes(&[0xE2]), "");
        assert_eq!(dec.push_bytes(&[0x80]), "");
        assert_eq!(dec.push_bytes(&[0x94]), "\u{2014}");

        // 2) Stray invalid lead byte 0xC3 followed by ASCII must NOT wedge!
        assert_eq!(dec.push_bytes(&[0xC3]), "");
        assert_eq!(dec.push_bytes(b"abc"), "\u{FFFD}abc");

        // 3) Invalid 0xFF followed by split Korean UTF-8 ("한" = ED 95 9C)
        assert_eq!(dec.push_bytes(&[0xFF, 0xED]), "\u{FFFD}");
        assert_eq!(dec.push_bytes(&[0x95, 0x9C]), "한");
        assert!(dec.pending.is_empty());
    }
}
