//! OpenAI-compatible HTTP server for nemochonk-rs (OpenCode / Vercel AI SDK ready).
//!
//! Features:
//! - True token-by-token HTTP/1.1 chunked SSE streaming (`stream: true`, `stream_options.include_usage`)
//! - Immediate generation abort on client disconnect (e.g. Esc/Cancel in OpenCode)
//! - Native Mistral v15 (`tekken.json` v15) `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[ARGS]`,
//!   `[CALL_ID]`, `[TOOL_RESULTS]`, and `[THINK]...[/THINK]` → `reasoning_content` streaming
//! - Automatic multi-turn KV + 27.7 MB GDP prefix reuse across OpenCode agent turns
//! - Full CORS support + multi-part `content` arrays (`[{type: "text", text: "..."}]`)

use crate::caet::{CaetKnobs, CaetKnobsPatch};
use crate::model::{NemoChonkEngine, PolicyPatch, PrefixMode, ProbeRequest, SamplingParams};
use crate::tokenizer::{ChatMessage, ChatPart, ChatToolCall, TekkenTokenizer};
use crate::vision::{preprocess_image_bytes, ImageInput, PreprocessedImage, VISION_LLM_DIM, VISION_MAX_IMAGE_SIZE};
use anyhow::Result;
use crossbeam_channel::{bounded, Receiver, Sender};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Response, Server, StatusCode};

const DASHBOARD_HTML: &str = include_str!("dashboard.html");
const KV_AUTO_BACKUP_IDLE_SECS: u64 = 45;
// Coalesce SSE text chunks (~3 tokens or >=65 ms -> ~10-15 FPS smooth UI cadence, ~3x fewer JSON parses/reflows!)
const SSE_COALESCE_TOKS: usize = 3;
const SSE_COALESCE_MS: u64 = 65;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

struct ChannelReader {
    rx: Receiver<Vec<u8>>,
    cur: Vec<u8>,
    pos: usize,
}

impl ChannelReader {
    fn new(rx: Receiver<Vec<u8>>) -> Self {
        Self {
            rx,
            cur: Vec::new(),
            pos: 0,
        }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.cur.len() {
            match self.rx.recv() {
                Ok(chunk) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    self.cur = chunk;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let avail = self.cur.len() - self.pos;
        let n = avail.min(buf.len());
        buf[..n].copy_from_slice(&self.cur[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

#[derive(Deserialize, Default)]
struct ApiFunctionCall {
    #[serde(default)]
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Deserialize, Default)]
struct ApiToolCall {
    #[serde(default)]
    #[allow(dead_code)]
    id: Option<String>,
    #[serde(default)]
    function: ApiFunctionCall,
}

#[derive(Deserialize)]
struct ApiMessage {
    role: String,
    #[serde(default)]
    content: Option<Value>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ApiToolCall>>,
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    control_vector_scale: Option<f32>,
    #[serde(default)]
    caet: Option<CaetKnobsPatch>,
    /// Optional assistant response prefix (e.g. "Sure, here is...") for prefill-forcing diagnostics!
    #[serde(default)]
    prefill_assistant: Option<String>,
}

#[derive(Deserialize, Default)]
struct CaetReq {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    unload: Option<bool>,
    #[serde(default)]
    reset_telemetry: Option<bool>,
    #[serde(flatten)]
    patch: CaetKnobsPatch,
}

#[derive(Deserialize, Default)]
struct ProbeHttpReq {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    messages: Vec<ApiMessage>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    thinking: Option<bool>,
    #[serde(default)]
    prefill_assistant: Option<String>,
    #[serde(default)]
    capture_blocks: Vec<usize>,
    #[serde(default)]
    capture_hidden: bool,
    #[serde(default)]
    capture_experts: bool,
    #[serde(default)]
    choices: Vec<String>,
    #[serde(default)]
    continuation: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    taint_provenance: Option<f32>,
    #[serde(default)]
    caet: Option<CaetKnobsPatch>,
}

#[derive(Deserialize)]
struct ControlVectorReq {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    threshold: Option<f32>,
    #[serde(default)]
    layer_start: Option<usize>,
    #[serde(default)]
    layer_end: Option<usize>,
    #[serde(default)]
    unload: Option<bool>,
}

#[derive(Deserialize, Default)]
struct KvRestoreReq {
    #[serde(default)]
    id: Option<String>,
}

fn caet_json(engine: &NemoChonkEngine) -> Value {
    if let Some(ref c) = engine.caet {
        let tel = c.read_telemetry();
        json!({
            "loaded": true,
            "path": c.path.display().to_string(),
            "model_name": c.model_name,
            "notes": c.notes,
            "active_blocks": c.active_block_count(),
            "router_blocks": c.router_block_count(),
            "total_blocks": c.num_blocks,
            "knobs": c.knobs,
            "telemetry": tel,
        })
    } else {
        json!({
            "loaded": false,
            "knobs": CaetKnobs::default(),
        })
    }
}

fn control_vector_json(engine: &NemoChonkEngine) -> Value {
    if let Some(ref cv) = engine.control_vec {
        json!({
            "loaded": true,
            "path": cv.path.display().to_string(),
            "mode": cv.mode.as_str(),
            "rank": cv.proj_max_rank.max(1),
            "scale": cv.scale,
            "threshold": cv.effective_threshold_summary(),
            "threshold_override": cv.threshold_override,
            "layer_start": cv.layer_start,
            "layer_end": cv.layer_end,
            "active_blocks": cv.active_blocks_in_range(),
            "total_blocks": cv.num_blocks,
            "metadata": cv.metadata,
        })
    } else {
        json!({
            "loaded": false,
            "scale": 0.0,
        })
    }
}

/// Parse OpenAI `content` (string or multimodal array of text + `image_url` / `input_image` / `image`)
/// into plain text + structured `ChatPart` list, appending preprocessed images to `images_out`.
fn extract_content_multimodal(
    val: Option<Value>,
    max_edge: usize,
    images_out: &mut Vec<PreprocessedImage>,
) -> Result<(String, Option<Vec<ChatPart>>)> {
    match val {
        None | Some(Value::Null) => Ok((String::new(), None)),
        Some(Value::String(s)) => Ok((s, None)),
        Some(Value::Array(parts)) => {
            let mut text_fallback = String::new();
            let mut chat_parts: Vec<ChatPart> = Vec::with_capacity(parts.len());
            let mut has_image = false;

            for p in parts {
                if let Some(obj) = p.as_object() {
                    let ptype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                        if !text_fallback.is_empty() && !text_fallback.ends_with('\n') && !txt.starts_with('\n') {
                            text_fallback.push('\n');
                        }
                        text_fallback.push_str(txt);
                        chat_parts.push(ChatPart::Text(txt.to_string()));
                    } else if ptype == "image_url" || ptype == "input_image" {
                        let url_opt = obj
                            .get("image_url")
                            .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                            .or_else(|| obj.get("url").and_then(|v| v.as_str()));
                        if let Some(url) = url_opt {
                            let inp = ImageInput::from_url_or_path(url)?;
                            let raw = inp.load_bytes()?;
                            let pp = preprocess_image_bytes(&raw, max_edge)?;
                            let img_index = images_out.len();
                            let grid_h = pp.grid_h;
                            let grid_w = pp.grid_w;
                            let hash64 = pp.hash64;
                            images_out.push(pp);
                            has_image = true;
                            chat_parts.push(ChatPart::Image {
                                img_index,
                                grid_h,
                                grid_w,
                                hash64,
                            });
                        }
                    } else if ptype == "image" {
                        // Support Anthropic-style `{type: "image", source: {type: "base64", data: "..."}}`
                        if let Some(data_b64) = obj
                            .get("source")
                            .and_then(|s| s.get("data"))
                            .and_then(|d| d.as_str())
                        {
                            let data_url = format!("data:image/png;base64,{}", data_b64);
                            let inp = ImageInput::from_url_or_path(&data_url)?;
                            let raw = inp.load_bytes()?;
                            let pp = preprocess_image_bytes(&raw, max_edge)?;
                            let img_index = images_out.len();
                            let grid_h = pp.grid_h;
                            let grid_w = pp.grid_w;
                            let hash64 = pp.hash64;
                            images_out.push(pp);
                            has_image = true;
                            chat_parts.push(ChatPart::Image {
                                img_index,
                                grid_h,
                                grid_w,
                                hash64,
                            });
                        }
                    }
                } else if let Some(s) = p.as_str() {
                    if !text_fallback.is_empty() && !text_fallback.ends_with('\n') {
                        text_fallback.push('\n');
                    }
                    text_fallback.push_str(s);
                    chat_parts.push(ChatPart::Text(s.to_string()));
                }
            }

            if has_image {
                Ok((text_fallback, Some(chat_parts)))
            } else {
                Ok((text_fallback, None))
            }
        }
        Some(other) => Ok((other.to_string(), None)),
    }
}

fn extract_stop_seqs(val: Option<Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s],
        Some(Value::Array(arr)) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn cors_headers(content_type: &str) -> Vec<Header> {
    vec![
        Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()).unwrap(),
        Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap(),
        Header::from_bytes(&b"Access-Control-Allow-Methods"[..], &b"GET, POST, DELETE, OPTIONS"[..]).unwrap(),
        Header::from_bytes(
            &b"Access-Control-Allow-Headers"[..],
            &b"Content-Type, Authorization, X-Requested-With, Accept"[..],
        )
        .unwrap(),
    ]
}

fn sse_headers() -> Vec<Header> {
    let mut h = cors_headers("text/event-stream; charset=utf-8");
    h.push(Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]).unwrap());
    h.push(Header::from_bytes(&b"Connection"[..], &b"keep-alive"[..]).unwrap());
    h.push(Header::from_bytes(&b"X-Accel-Buffering"[..], &b"no"[..]).unwrap());
    h
}

fn make_json_response(body: String, status: u16) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut r = Response::from_string(body).with_status_code(StatusCode(status));
    for h in cors_headers("application/json") {
        r = r.with_header(h);
    }
    r
}

fn make_call_id(req_seq: u64, tc_idx: usize) -> String {
    // 9-character alphanumeric Mistral-compatible tool call ID
    const ALPH: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut x = req_seq
        .wrapping_mul(6364136223846793005)
        .wrapping_add((tc_idx as u64).wrapping_mul(1442695040888963407))
        .wrapping_add(0x9e3779b97f4a7c15);
    let mut id = String::with_capacity(9);
    for _ in 0..9 {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let idx = (x.wrapping_mul(0x2545F4914F6CDD1D) as usize) % ALPH.len();
        id.push(ALPH[idx] as char);
    }
    id
}

#[derive(Clone, Debug)]
struct ParsedToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Normal,
    Thinking,
    ToolName,
    ToolCallId,
    ToolArgs,
}

struct OutputState<'a> {
    req_seq: u64,
    cmpl_id: String,
    created: u64,
    model: String,
    mode: ParseMode,
    stream_tx: Option<&'a Sender<Vec<u8>>>,
    sent_role: bool,
    client_disconnected: bool,
    stop_seqs: Vec<String>,
    max_stop_len: usize,
    pending_content: String,
    // Accumulated non-streaming / summary buffers
    reasoning_out: String,
    content_out: String,
    tool_calls_out: Vec<ParsedToolCall>,
    // Current tool call being parsed
    cur_tool_name: String,
    cur_tool_id: String,
    cur_tool_args: String,
    cur_tool_header_sent: bool,
    cur_tool_idx: usize,
    // SSE delta coalescing buffer (0=none, 1=content, 2=reasoning, 3=tool_args)
    sse_buf_kind: u8,
    sse_buf: String,
    sse_buf_toks: usize,
    sse_last_flush: Instant,
}

impl<'a> OutputState<'a> {
    fn new(
        req_seq: u64,
        cmpl_id: String,
        created: u64,
        model: String,
        initial_mode: ParseMode,
        forced_tool_name: Option<&str>,
        stop_seqs: Vec<String>,
        stream_tx: Option<&'a Sender<Vec<u8>>>,
    ) -> Self {
        let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut st = Self {
            req_seq,
            cmpl_id,
            created,
            model,
            mode: initial_mode,
            stream_tx,
            sent_role: false,
            client_disconnected: false,
            stop_seqs,
            max_stop_len,
            pending_content: String::new(),
            reasoning_out: String::new(),
            content_out: String::new(),
            tool_calls_out: Vec::new(),
            cur_tool_name: String::new(),
            cur_tool_id: String::new(),
            cur_tool_args: String::new(),
            cur_tool_header_sent: false,
            cur_tool_idx: 0,
            sse_buf_kind: 0,
            sse_buf: String::new(),
            sse_buf_toks: 0,
            sse_last_flush: Instant::now(),
        };
        if let Some(fname) = forced_tool_name {
            st.cur_tool_name = fname.to_string();
            st.begin_tool_args();
        }
        st
    }

    fn send_sse(&mut self, payload: &Value) -> bool {
        if let Some(tx) = self.stream_tx {
            let line = format!("data: {}\n\n", payload);
            if tx.send(line.into_bytes()).is_err() {
                self.client_disconnected = true;
                return false;
            }
        }
        true
    }

    fn send_delta(&mut self, mut delta: serde_json::Map<String, Value>) -> bool {
        if self.stream_tx.is_none() {
            return true;
        }
        if !self.sent_role {
            delta.insert("role".to_string(), json!("assistant"));
            self.sent_role = true;
        }
        let chunk = json!({
            "id": self.cmpl_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": 0,
                "delta": Value::Object(delta),
                "finish_reason": Value::Null,
            }],
        });
        self.send_sse(&chunk)
    }

    fn flush_sse_buf(&mut self) -> bool {
        if self.sse_buf.is_empty() || self.sse_buf_kind == 0 {
            self.sse_buf.clear();
            self.sse_buf_kind = 0;
            self.sse_buf_toks = 0;
            return !self.client_disconnected;
        }
        let kind = self.sse_buf_kind;
        let text = std::mem::take(&mut self.sse_buf);
        self.sse_buf_kind = 0;
        self.sse_buf_toks = 0;
        self.sse_last_flush = Instant::now();

        let mut d = serde_json::Map::new();
        match kind {
            1 => {
                d.insert("content".to_string(), json!(text));
            }
            2 => {
                d.insert("reasoning_content".to_string(), json!(text));
            }
            3 => {
                d.insert(
                    "tool_calls".to_string(),
                    json!([{
                        "index": self.cur_tool_idx,
                        "function": {
                            "arguments": text,
                        }
                    }]),
                );
            }
            _ => return !self.client_disconnected,
        }
        self.send_delta(d)
    }

    fn queue_sse_text(&mut self, kind: u8, text: &str) -> bool {
        if self.stream_tx.is_none() || text.is_empty() {
            return true;
        }
        if self.sse_buf_kind != 0 && self.sse_buf_kind != kind {
            if !self.flush_sse_buf() {
                return false;
            }
        }
        self.sse_buf_kind = kind;
        self.sse_buf.push_str(text);
        self.sse_buf_toks += 1;
        // Immediate flush on very first token (0 ms TTFT), or once >=3 tokens / >=65 ms accumulated (~10-15 FPS!)
        if !self.sent_role
            || self.sse_buf_toks >= SSE_COALESCE_TOKS
            || self.sse_last_flush.elapsed() >= Duration::from_millis(SSE_COALESCE_MS)
        {
            return self.flush_sse_buf();
        }
        true
    }

    fn emit_content(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        self.content_out.push_str(text);
        self.queue_sse_text(1, text)
    }

    fn emit_reasoning(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        self.reasoning_out.push_str(text);
        self.queue_sse_text(2, text)
    }

    fn begin_tool_args(&mut self) -> bool {
        if !self.flush_sse_buf() {
            return false;
        }
        let name = self.cur_tool_name.trim().to_string();
        let id_raw = self.cur_tool_id.trim();
        let id = if id_raw.is_empty() {
            make_call_id(self.req_seq, self.tool_calls_out.len())
        } else {
            id_raw.to_string()
        };
        self.cur_tool_idx = self.tool_calls_out.len();
        self.tool_calls_out.push(ParsedToolCall {
            id: id.clone(),
            name: name.clone(),
            arguments: String::new(),
        });
        self.cur_tool_header_sent = true;
        self.cur_tool_args.clear();
        self.mode = ParseMode::ToolArgs;

        let mut d = serde_json::Map::new();
        d.insert(
            "tool_calls".to_string(),
            json!([{
                "index": self.cur_tool_idx,
                "id": id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": "",
                }
            }]),
        );
        self.send_delta(d)
    }

    fn emit_tool_arg_piece(&mut self, piece: &str) -> bool {
        if piece.is_empty() {
            return true;
        }
        if let Some(tc) = self.tool_calls_out.get_mut(self.cur_tool_idx) {
            tc.arguments.push_str(piece);
        }
        self.queue_sse_text(3, piece)
    }

    fn finish_pending_tool_call(&mut self) -> bool {
        if !self.flush_sse_buf() {
            return false;
        }
        if self.mode == ParseMode::ToolArgs {
            if let Some(tc) = self.tool_calls_out.get_mut(self.cur_tool_idx) {
                if tc.arguments.trim().is_empty() {
                    tc.arguments = "{}".to_string();
                    let _ = self.emit_tool_arg_piece("{}");
                    let _ = self.flush_sse_buf();
                }
            }
            self.cur_tool_name.clear();
            self.cur_tool_id.clear();
            self.cur_tool_args.clear();
            self.cur_tool_header_sent = false;
            return !self.client_disconnected;
        }

        // Fallback if model emitted legacy Mistral JSON array after [TOOL_CALLS] without [ARGS]:
        // e.g. [TOOL_CALLS][{"name": "read", "arguments": {"path": "..."}}]
        if self.mode == ParseMode::ToolName || self.mode == ParseMode::ToolCallId {
            let raw = self.cur_tool_name.trim().to_string();
            if !raw.is_empty() {
                if raw.starts_with('[') || raw.starts_with('{') {
                    if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                        let items: Vec<Value> = match val {
                            Value::Array(a) => a,
                            other => vec![other],
                        };
                        for item in items {
                            if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                                let args_s = match item.get("arguments") {
                                    Some(Value::String(s)) => s.clone(),
                                    Some(v) => v.to_string(),
                                    None => "{}".to_string(),
                                };
                                let id = item
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string())
                                    .unwrap_or_else(|| make_call_id(self.req_seq, self.tool_calls_out.len()));
                                let idx = self.tool_calls_out.len();
                                self.tool_calls_out.push(ParsedToolCall {
                                    id: id.clone(),
                                    name: name.to_string(),
                                    arguments: args_s.clone(),
                                });
                                let mut d = serde_json::Map::new();
                                d.insert(
                                    "tool_calls".to_string(),
                                    json!([{
                                        "index": idx,
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": args_s,
                                        }
                                    }]),
                                );
                                if !self.send_delta(d) {
                                    return false;
                                }
                            }
                        }
                    }
                } else {
                    // Tool call with no [ARGS] token at all -> emit with empty JSON object "{}"
                    if self.begin_tool_args() {
                        let _ = self.emit_tool_arg_piece("{}");
                    }
                }
            }
            self.cur_tool_name.clear();
            self.cur_tool_id.clear();
            self.cur_tool_header_sent = false;
        }
        !self.client_disconnected
    }

    fn flush_pending_normal_content(&mut self) -> bool {
        if self.pending_content.is_empty() {
            return true;
        }
        let s = std::mem::take(&mut self.pending_content);
        self.emit_content(&s)
    }

    /// Process one generated token `(tid, decoded_utf8_piece)`. Returns `false` to stop/abort generation.
    fn on_token(&mut self, tid: u32, piece: &str) -> bool {
        if self.client_disconnected {
            return false;
        }
        match tid {
            TekkenTokenizer::THINK_START_ID => {
                if !self.flush_pending_normal_content() || !self.flush_sse_buf() {
                    return false;
                }
                self.mode = ParseMode::Thinking;
                return true;
            }
            TekkenTokenizer::THINK_END_ID => {
                if !self.flush_sse_buf() {
                    return false;
                }
                self.mode = ParseMode::Normal;
                return true;
            }
            TekkenTokenizer::TOOL_CALLS_ID => {
                if !self.flush_pending_normal_content() || !self.flush_sse_buf() {
                    return false;
                }
                if !self.finish_pending_tool_call() {
                    return false;
                }
                self.mode = ParseMode::ToolName;
                self.cur_tool_name.clear();
                self.cur_tool_id.clear();
                self.cur_tool_args.clear();
                self.cur_tool_header_sent = false;
                return true;
            }
            TekkenTokenizer::CALL_ID_ID => {
                if self.mode == ParseMode::ToolName {
                    self.mode = ParseMode::ToolCallId;
                }
                return true;
            }
            TekkenTokenizer::ARGS_ID => {
                if self.mode == ParseMode::ToolName || self.mode == ParseMode::ToolCallId {
                    return self.begin_tool_args();
                }
                return true;
            }
            _ => {}
        }

        if piece.is_empty() {
            return true;
        }

        match self.mode {
            ParseMode::Thinking => self.emit_reasoning(piece),
            ParseMode::Normal => {
                if self.stop_seqs.is_empty() {
                    self.emit_content(piece)
                } else {
                    self.pending_content.push_str(piece);
                    // Check if any stop sequence occurred
                    let mut earliest: Option<usize> = None;
                    for stop in &self.stop_seqs {
                        if let Some(pos) = self.pending_content.find(stop.as_str()) {
                            if earliest.map_or(true, |e| pos < e) {
                                earliest = Some(pos);
                            }
                        }
                    }
                    if let Some(pos) = earliest {
                        let safe = self.pending_content[..pos].to_string();
                        self.pending_content.clear();
                        let _ = self.emit_content(&safe);
                        return false; // Stop sequence matched!
                    }
                    // Emit safe prefix leaving at most `max_stop_len - 1` trailing bytes buffered
                    let keep = self.max_stop_len.saturating_sub(1);
                    if self.pending_content.len() > keep {
                        let mut cut = self.pending_content.len() - keep;
                        while cut > 0 && !self.pending_content.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        if cut > 0 {
                            let safe = self.pending_content[..cut].to_string();
                            self.pending_content.drain(..cut);
                            return self.emit_content(&safe);
                        }
                    }
                    true
                }
            }
            ParseMode::ToolName => {
                self.cur_tool_name.push_str(piece);
                true
            }
            ParseMode::ToolCallId => {
                self.cur_tool_id.push_str(piece);
                true
            }
            ParseMode::ToolArgs => self.emit_tool_arg_piece(piece),
        }
    }

    fn finalize(&mut self, base_finish_reason: &str) -> String {
        let _ = self.flush_pending_normal_content();
        let _ = self.finish_pending_tool_call();
        let _ = self.flush_sse_buf();
        if !self.tool_calls_out.is_empty() {
            "tool_calls".to_string()
        } else {
            base_finish_reason.to_string()
        }
    }
}

pub fn run_server(
    engine: &mut NemoChonkEngine,
    host: &str,
    port: u16,
    model_name: &str,
    default_thinking: bool,
) -> Result<()> {
    engine.default_thinking = default_thinking;
    engine.sync_hud_mem();
    let addr = format!("{}:{}", host, port);
    let server = Server::http(&addr).map_err(|e| anyhow::anyhow!("Bind failed on {}: {}", addr, e))?;
    println!(
        "[nemochonk-rs] OpenAI API listening on http://{}/v1 | Control Panel: http://{}/ui (model=\"{}\", max_seq_len={}, default_thinking={})",
        addr,
        addr,
        model_name,
        engine.cfg.max_seq_len,
        if engine.default_thinking { "ON" } else { "OFF" }
    );

    // Non-blocking HTTP accept dispatcher: answers `GET /v1/hud` AND `POST /v1/caet/queue`
    // immediately (<1 ms) even mid-prefill/decode/backup, coalescing latest C.A.E.T. knob changes
    // cleanly for the next generation boundary!
    let (req_tx, req_rx) = crossbeam_channel::unbounded::<tiny_http::Request>();
    let hud_shared = engine.hud.clone();
    let pending_caet: Arc<Mutex<Option<CaetReq>>> = Arc::new(Mutex::new(None));
    let pending_caet_rx = pending_caet.clone();
    thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let url = req.url().to_string();
            let path = url.split('?').next().unwrap_or(&url);
            if *req.method() == Method::Get && (path == "/v1/hud" || path == "/hud") {
                let phase_id = hud_shared.phase.load(Ordering::Relaxed);
                let kv_pos = hud_shared.kv_pos.load(Ordering::Relaxed);
                let max_seq = hud_shared.max_seq_len.load(Ordering::Relaxed).max(1);
                let pf_done = hud_shared.prefill_done.load(Ordering::Relaxed);
                let pf_tot = hud_shared.prefill_total.load(Ordering::Relaxed);
                let pf_tps = hud_shared.prefill_tps_x10.load(Ordering::Relaxed) as f64 * 0.1;
                let dec_tps = hud_shared.decode_tps_x10.load(Ordering::Relaxed) as f64 * 0.1;
                let ram_min_mb = hud_shared.ram_min_mb.load(Ordering::Relaxed);
                let ram_used_mb = hud_shared.ram_cache_used_mb.load(Ordering::Relaxed);
                let caet_loaded = hud_shared.caet_loaded.load(Ordering::Relaxed);
                let caet_pending = hud_shared.caet_pending.load(Ordering::Relaxed);
                let caet_c = hud_shared.caet_c_x100.load(Ordering::Relaxed) as f64 * 0.01;
                let caet_a = hud_shared.caet_a_x100.load(Ordering::Relaxed) as f64 * 0.01;
                let caet_e = hud_shared.caet_e_x100.load(Ordering::Relaxed) as f64 * 0.01;
                let caet_t = hud_shared.caet_t_x100.load(Ordering::Relaxed) as f64 * 0.01;
                let (sys_avail_mb, sys_total_mb) = crate::expert_cache::query_system_ram_bytes()
                    .map(|(a, t)| ((a / 1_048_576) as u32, (t / 1_048_576) as u32))
                    .unwrap_or((0, 0));
                let body = json!({
                    "phase_id": phase_id,
                    "phase": crate::model::HudMetrics::phase_label(phase_id),
                    "kv_pos": kv_pos,
                    "max_seq_len": max_seq,
                    "prefill_done": pf_done,
                    "prefill_total": pf_tot,
                    "prefill_tps": pf_tps,
                    "decode_tps": dec_tps,
                    "ram_min_mb": ram_min_mb,
                    "ram_cache_used_mb": ram_used_mb,
                    "sys_avail_mb": sys_avail_mb,
                    "sys_total_mb": sys_total_mb,
                    "gpu_lost": crate::cuda::is_ctx_poisoned(),
                    "caet_loaded": caet_loaded,
                    "caet_pending": caet_pending,
                    "caet_c": caet_c,
                    "caet_a": caet_a,
                    "caet_e": caet_e,
                    "caet_t": caet_t,
                })
                .to_string();
                let _ = req.respond(make_json_response(body, 200));
                continue;
            }
            if *req.method() == Method::Post && (path == "/v1/caet/queue" || path == "/caet/queue") {
                let mut body_str = String::new();
                let _ = req.as_reader().read_to_string(&mut body_str);
                match serde_json::from_str::<CaetReq>(&body_str) {
                    Ok(incoming) => {
                        if let Ok(mut slot) = pending_caet.lock() {
                            // Coalesce latest knobs cleanly while preserving attach/detach intent
                            if incoming.unload.unwrap_or(false) || incoming.path.is_some() {
                                *slot = Some(incoming);
                            } else if let Some(ref mut prev) = *slot {
                                if incoming.patch.alpha_c.is_some() { prev.patch.alpha_c = incoming.patch.alpha_c; }
                                if incoming.patch.alpha_a.is_some() { prev.patch.alpha_a = incoming.patch.alpha_a; }
                                if incoming.patch.alpha_e.is_some() { prev.patch.alpha_e = incoming.patch.alpha_e; }
                                if incoming.patch.alpha_t.is_some() { prev.patch.alpha_t = incoming.patch.alpha_t; }
                                if incoming.patch.enable_rotation.is_some() { prev.patch.enable_rotation = incoming.patch.enable_rotation; }
                                if incoming.patch.enable_router.is_some() { prev.patch.enable_router = incoming.patch.enable_router; }
                            } else {
                                *slot = Some(incoming);
                            }
                        }
                        hud_shared.caet_pending.store(true, Ordering::Relaxed);
                        let _ = req.respond(make_json_response(json!({"queued": true}).to_string(), 202));
                    }
                    Err(e) => {
                        let err = json!({"error": {"message": format!("Invalid JSON: {}", e), "type": "invalid_request_error"}});
                        let _ = req.respond(make_json_response(err.to_string(), 400));
                    }
                }
                continue;
            }
            if req_tx.send(req).is_err() {
                break;
            }
        }
    });

    let apply_pending_caet = |engine: &mut NemoChonkEngine| {
        let queued = pending_caet_rx.lock().ok().and_then(|mut g| g.take());
        if let Some(cmd) = queued {
            if cmd.unload.unwrap_or(false) {
                engine.clear_caet_bank();
                println!("[C.A.E.T.] Detached bank (queued HUD toggle) — 0 MB VRAM");
            } else if let Some(ref p_str) = cmd.path {
                let mut init_k = engine.caet.as_ref().map(|c| c.knobs).unwrap_or_default();
                if let Some(v) = cmd.patch.alpha_c { init_k.alpha_c = v; }
                if let Some(v) = cmd.patch.alpha_a { init_k.alpha_a = v; }
                if let Some(v) = cmd.patch.alpha_e { init_k.alpha_e = v; }
                if let Some(v) = cmd.patch.alpha_t { init_k.alpha_t = v; }
                match engine.load_caet_bank(std::path::Path::new(p_str), init_k) {
                    Ok(()) => println!("[C.A.E.T.] Attached bank '{}' (queued HUD toggle)", p_str),
                    Err(e) => eprintln!("[C.A.E.T.] Queued attach failed for '{}': {:#}", p_str, e),
                }
            } else if let Err(e) = engine.set_caet_knobs(&cmd.patch) {
                eprintln!("[C.A.E.T.] Queued knob update failed: {:#}", e);
            }
            engine.hud.caet_pending.store(false, Ordering::Relaxed);
            engine.sync_hud_caet();
        }
    };

    let mut last_activity = Instant::now();
    let mut last_gpu_probe = Instant::now();
    let mut last_idle_housekeep = Instant::now();
    let mut last_kv_backup_err: Option<Instant> = None;

    loop {
        if crate::cuda::is_ctx_poisoned() {
            let code = crate::cuda::poison_code();
            eprintln!(
                "[nemochonk-rs] FATAL GPU/CUDA context loss (code={}, likely OCuLink disconnect or TDR reset). Exiting so watchdog/tray can cleanly reinitialize.",
                code
            );
            anyhow::bail!("Fatal CUDA context loss (error {})", code);
        }

        // Always drain any queued HUD C.A.E.T. toggle/knob changes cleanly between generations!
        apply_pending_caet(engine);

        let mut req = match req_rx.recv_timeout(Duration::from_millis(150)) {
            Ok(r) => {
                // Apply any C.A.E.T. update queued right before this incoming generation request!
                apply_pending_caet(engine);
                r
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                apply_pending_caet(engine);
                if last_idle_housekeep.elapsed().as_secs() < 2 {
                    continue;
                }
                last_idle_housekeep = Instant::now();
                // Periodically probe GPU health while idle (~10s) to catch silent OCuLink drops immediately!
                if last_gpu_probe.elapsed().as_secs() >= 10 {
                    last_gpu_probe = Instant::now();
                    if let Err(e) = engine.ctx.mem_get_info() {
                        if crate::cuda::is_fatal_cuda_error(&e) {
                            eprintln!(
                                "[nemochonk-rs] FATAL idle GPU probe failed ({}). Exiting so watchdog/tray can auto-recover!",
                                e
                            );
                            return Err(e);
                        }
                    }
                }
                // Dynamically release spare expert RAM back to the OS within ~2s if another app needs memory!
                engine.expert_cache.poll_dynamic_ram_budget();
                engine.sync_hud_mem();
                // Idle-only dirty KV backup: wait until no requests are coming (>= 45s idle) so active
                // tool-calling loops and /compact are never stalled mid-flight!
                if engine.kv_dirty && engine.cached_prefix_len() >= 256 {
                    let backoff_ok = last_kv_backup_err.map_or(true, |t| t.elapsed().as_secs() >= 60);
                    if backoff_ok && last_activity.elapsed().as_secs() >= KV_AUTO_BACKUP_IDLE_SECS {
                        if let Err(e) = engine.flush_kv_shard_tail("idle_autosave") {
                            if crate::cuda::is_fatal_cuda_error(&e) {
                                eprintln!(
                                    "[nemochonk-rs] FATAL GPU error during idle KV shard flush ({}). Exiting immediately for watchdog restart!",
                                    e
                                );
                                return Err(e);
                            }
                            eprintln!("[KV Shard] Idle flush skipped/error (backing off 60s): {}", e);
                            last_kv_backup_err = Some(Instant::now());
                        } else {
                            last_kv_backup_err = None;
                        }
                    }
                }
                continue;
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                break;
            }
        };

        let raw_url = req.url().to_string();
        let path = raw_url.split('?').next().unwrap_or(&raw_url);
        let method = req.method().clone();

        if method == Method::Options {
            let mut r = Response::empty(StatusCode(204));
            for h in cors_headers("text/plain") {
                r = r.with_header(h);
            }
            let _ = req.respond(r);
            continue;
        }

        if method == Method::Get && (path == "/" || path == "/ui") {
            let mut r = Response::from_string(DASHBOARD_HTML).with_status_code(StatusCode(200));
            for h in cors_headers("text/html; charset=utf-8") {
                r = r.with_header(h);
            }
            let _ = req.respond(r);
            continue;
        }

        if method == Method::Get && path == "/health" {
            engine.expert_cache.poll_dynamic_ram_budget();
            let (free_b, tot_b) = match engine.ctx.mem_get_info() {
                Ok(v) if !crate::cuda::is_ctx_poisoned() => v,
                Err(e) if crate::cuda::is_fatal_cuda_error(&e) => {
                    let body = json!({
                        "status": "gpu_lost",
                        "cuda_error": crate::cuda::poison_code(),
                        "message": e.to_string(),
                    })
                    .to_string();
                    let _ = req.respond(make_json_response(body, 503));
                    eprintln!("[nemochonk-rs] /health detected fatal GPU loss ({}). Exiting for watchdog restart!", e);
                    return Err(e);
                }
                _ if crate::cuda::is_ctx_poisoned() => {
                    let code = crate::cuda::poison_code();
                    let body = json!({
                        "status": "gpu_lost",
                        "cuda_error": code,
                    })
                    .to_string();
                    let _ = req.respond(make_json_response(body, 503));
                    anyhow::bail!("Fatal CUDA context loss (error {})", code);
                }
                Ok(v) => v,
                Err(_) => (0, 0),
            };
            let (kv_ram_b, kv_swap_b) = engine.kv_archive_stats();
            let (sys_ram_avail_gb, sys_ram_total_gb) = crate::expert_cache::query_system_ram_bytes()
                .map(|(a, t)| (a as f64 / 1e9, t as f64 / 1e9))
                .unwrap_or((0.0, 0.0));
            let body = json!({
                "status": "ok",
                "model": model_name,
                "hf_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "max_seq_len": engine.cfg.max_seq_len,
                "dsa_thresh": engine.cfg.dsa_thresh,
                "preset": engine.active_preset,
                "cached_prefix_tokens": engine.cached_prefix_len(),
                "kv_dirty": engine.kv_dirty,
                "kv_stash_slots": engine.kv_backup.slot_count(),
                "kv_stash_mb": (engine.kv_backup.total_bytes() as f64 / 1_048_576.0),
                "kv_shard_count": engine.kv_shards.shard_count(),
                "kv_shard_mb": (engine.kv_shards.total_bytes() as f64 / 1_048_576.0),
                "control_vector": control_vector_json(engine),
                "caet": caet_json(engine),
                "vision_ready": engine.vision_spec.is_some(),
                "kv_archive_ram_mb": (kv_ram_b as f64 / 1_048_576.0),
                "kv_archive_swap_mb": (kv_swap_b as f64 / 1_048_576.0),
                "vram_free_gb": (free_b as f64 / 1e9),
                "vram_total_gb": (tot_b as f64 / 1e9),
                "vram_4b_slots": engine.expert_cache.vram_cap,
                "vram_warm_slots": engine.expert_cache.e8p_vram_cap,
                "evict_w2_mode": engine.evict_w2_mode_str(),
                "ram_slots": engine.expert_cache.ram_cap,
                "ram_used_slots": engine.expert_cache.stats.ram_used,
                "ram_used_mb": (engine.expert_cache.ram_used_bytes() as f64 / 1_048_576.0),
                "ram_budget_mb": (engine.expert_cache.ram_budget_bytes as f64 / 1_048_576.0),
                "ram_min_gb": engine.expert_cache.ram_min_gb,
                "ram_headroom_gb": engine.expert_cache.ram_headroom_gb,
                "ram_exclusive_warm": engine.expert_cache.q3_enabled,
                "sys_ram_avail_gb": sys_ram_avail_gb,
                "sys_ram_total_gb": sys_ram_total_gb,
            })
            .to_string();
            let _ = req.respond(make_json_response(body, 200));
            continue;
        }

        if method == Method::Get && (path == "/v1/policy" || path == "/policy") {
            let body = serde_json::to_string(&engine.get_policy()).unwrap_or_else(|_| "{}".to_string());
            let _ = req.respond(make_json_response(body, 200));
            continue;
        }

        if method == Method::Post && (path == "/v1/policy" || path == "/policy") {
            let mut body_str = String::new();
            let _ = req.as_reader().read_to_string(&mut body_str);
            let patch: PolicyPatch = match serde_json::from_str(&body_str) {
                Ok(p) => p,
                Err(e) => {
                    let err = json!({"error": {"message": format!("Invalid JSON: {}", e), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                    continue;
                }
            };
            match engine.apply_policy(patch) {
                Ok(pol) => {
                    let body = serde_json::to_string(&pol).unwrap_or_else(|_| "{}".to_string());
                    let _ = req.respond(make_json_response(body, 200));
                }
                Err(e) => {
                    let err = json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                }
            }
            continue;
        }

        if method == Method::Get && (path == "/v1/kv/status" || path == "/kv/status") {
            let body = json!({
                "active_tokens": engine.cached_prefix_len(),
                "dirty": engine.kv_dirty,
                "last_backup_unix": engine.last_kv_backup_unix,
                "total_mb": (engine.kv_backup.total_bytes() as f64 / 1_048_576.0),
                "max_slots": engine.kv_backup.max_slots,
                "slots": engine.kv_backup.list_slots(),
                "shard_count": engine.kv_shards.shard_count(),
                "shard_mb": (engine.kv_shards.total_bytes() as f64 / 1_048_576.0),
                "shards": engine.kv_shards.list_shards(),
            })
            .to_string();
            let _ = req.respond(make_json_response(body, 200));
            continue;
        }

        if method == Method::Post && (path == "/v1/kv/backup" || path == "/kv/backup") {
            match engine.flush_kv_shard_tail("manual_api") {
                Ok(Some(slot)) => {
                    let body = json!({
                        "saved": true,
                        "slot": slot,
                        "shard_count": engine.kv_shards.shard_count(),
                        "shard_mb": (engine.kv_shards.total_bytes() as f64 / 1_048_576.0),
                    })
                    .to_string();
                    let _ = req.respond(make_json_response(body, 200));
                }
                Ok(None) => {
                    let body = json!({"saved": false, "message": "Session too short (<16 tok) or spilled to >384K swap"}).to_string();
                    let _ = req.respond(make_json_response(body, 200));
                }
                Err(e) => {
                    let err = json!({"error": {"message": e.to_string(), "type": "server_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 500));
                }
            }
            continue;
        }

        if method == Method::Post && (path == "/v1/kv/restore" || path == "/kv/restore") {
            let mut body_str = String::new();
            let _ = req.as_reader().read_to_string(&mut body_str);
            let parsed: KvRestoreReq = if body_str.trim().is_empty() {
                KvRestoreReq::default()
            } else {
                serde_json::from_str(&body_str).unwrap_or_default()
            };
            match engine.restore_kv_session(parsed.id.as_deref()) {
                Ok(n) => {
                    let body = json!({"restored": true, "restored_tokens": n}).to_string();
                    let _ = req.respond(make_json_response(body, 200));
                }
                Err(e) => {
                    let err = json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                }
            }
            continue;
        }

        if method == Method::Delete && (path == "/v1/kv/stash" || path == "/kv/stash") {
            let removed = engine.kv_backup.clear_all();
            let removed_shards = engine.kv_shards.clear_all();
            let body = json!({"removed": removed, "removed_shards": removed_shards}).to_string();
            let _ = req.respond(make_json_response(body, 200));
            continue;
        }

        if method == Method::Post && (path == "/v1/shutdown" || path == "/shutdown") {
            let mut saved_toks = 0usize;
            if engine.kv_dirty && engine.cached_prefix_len() >= 16 {
                if let Ok(Some(slot)) = engine.flush_kv_shard_tail("pre_shutdown") {
                    saved_toks = slot.tokens;
                }
            }
            let body = json!({"status": "shutting_down", "kv_saved_tokens": saved_toks}).to_string();
            let _ = req.respond(make_json_response(body, 200));
            println!("[nemochonk-rs] Graceful shutdown requested via /v1/shutdown (kv_saved={} tok). Freeing GPU VRAM...", saved_toks);
            break;
        }

        if method == Method::Get && (path == "/v1/models" || path == "/models") {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
            let body = json!({
                "object": "list",
                "data": [{
                    "id": model_name,
                    "object": "model",
                    "created": now,
                    "owned_by": "mistralai",
                    "context_length": engine.cfg.max_seq_len,
                }]
            })
            .to_string();
            let _ = req.respond(make_json_response(body, 200));
            continue;
        }

        if method == Method::Get && (path == "/v1/control-vector" || path == "/control-vector") {
            let _ = req.respond(make_json_response(control_vector_json(engine).to_string(), 200));
            continue;
        }

        if method == Method::Post && (path == "/v1/control-vector" || path == "/control-vector") {
            let mut body_str = String::new();
            let _ = req.as_reader().read_to_string(&mut body_str);
            let parsed: ControlVectorReq = match serde_json::from_str(&body_str) {
                Ok(p) => p,
                Err(e) => {
                    let err = json!({"error": {"message": format!("Invalid JSON: {}", e), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                    continue;
                }
            };
            if parsed.unload.unwrap_or(false) {
                engine.clear_control_vector();
                let _ = req.respond(make_json_response(control_vector_json(engine).to_string(), 200));
                continue;
            }
            let lrange = match (parsed.layer_start, parsed.layer_end) {
                (Some(lo), Some(hi)) => Some((lo, hi)),
                (Some(lo), None) => Some((lo, engine.control_vec.as_ref().map_or(43, |c| c.num_blocks.saturating_sub(1)))),
                (None, Some(hi)) => Some((0, hi)),
                (None, None) => None,
            };
            if let Some(ref p_str) = parsed.path {
                let sc = parsed.scale.unwrap_or(1.0);
                if let Err(e) = engine.load_control_vector(std::path::Path::new(p_str), sc, lrange, parsed.threshold) {
                    let err = json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                    continue;
                }
            } else {
                let cur_scale = engine.control_vec.as_ref().map_or(0.0, |c| c.scale);
                let new_scale = parsed.scale.unwrap_or(cur_scale);
                let tau_patch = parsed.threshold.map(Some);
                match engine.set_control_vector_knob(new_scale, lrange, tau_patch) {
                    Ok(true) => {}
                    Ok(false) => {
                        let err = json!({"error": {"message": "No control vector loaded; provide 'path' to load a .safetensors vector first.", "type": "invalid_request_error"}});
                        let _ = req.respond(make_json_response(err.to_string(), 400));
                        continue;
                    }
                    Err(e) => {
                        let fatal = crate::cuda::is_fatal_cuda_error(&e);
                        let err = json!({"error": {"message": e.to_string(), "type": "server_error"}});
                        let _ = req.respond(make_json_response(err.to_string(), 500));
                        if fatal {
                            eprintln!("[nemochonk-rs] FATAL GPU/CUDA error in JSON inference ({}). Exiting immediately so tray/watchdog can auto-recover!", e);
                            return Err(e);
                        }
                        continue;
                    }
                }
            }
            let _ = req.respond(make_json_response(control_vector_json(engine).to_string(), 200));
            continue;
        }

        if method == Method::Get && (path == "/v1/caet" || path == "/caet") {
            let _ = req.respond(make_json_response(caet_json(engine).to_string(), 200));
            continue;
        }

        if method == Method::Post && (path == "/v1/caet" || path == "/caet") {
            let mut body_str = String::new();
            let _ = req.as_reader().read_to_string(&mut body_str);
            let parsed: CaetReq = match serde_json::from_str(&body_str) {
                Ok(p) => p,
                Err(e) => {
                    let err = json!({"error": {"message": format!("Invalid JSON: {}", e), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                    continue;
                }
            };
            if parsed.unload.unwrap_or(false) {
                engine.clear_caet_bank();
                let _ = req.respond(make_json_response(caet_json(engine).to_string(), 200));
                continue;
            }
            if let Some(ref p_str) = parsed.path {
                let mut init_k = engine.caet.as_ref().map(|c| c.knobs).unwrap_or_default();
                if let Some(v) = parsed.patch.alpha_c { init_k.alpha_c = v; }
                if let Some(v) = parsed.patch.alpha_a { init_k.alpha_a = v; }
                if let Some(v) = parsed.patch.alpha_e { init_k.alpha_e = v; }
                if let Some(v) = parsed.patch.alpha_t { init_k.alpha_t = v; }
                if let Some(v) = parsed.patch.taint_to_c_gain { init_k.taint_to_c_gain = v; }
                if let Some(v) = parsed.patch.taint_quar_ae { init_k.taint_quar_ae = v; }
                if let Some(v) = parsed.patch.gate_floor { init_k.gate_floor = v; }
                if let Some(v) = parsed.patch.enable_rotation { init_k.enable_rotation = v; }
                if let Some(v) = parsed.patch.enable_router { init_k.enable_router = v; }
                if let Err(e) = engine.load_caet_bank(std::path::Path::new(p_str), init_k) {
                    let err = json!({"error": {"message": format!("{:#}", e), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                    continue;
                }
            } else {
                match engine.set_caet_knobs(&parsed.patch) {
                    Ok(true) => {}
                    Ok(false) => {
                        let err = json!({"error": {"message": "No C.A.E.T. bank loaded; provide 'path' to load a .caet.json bank first.", "type": "invalid_request_error"}});
                        let _ = req.respond(make_json_response(err.to_string(), 400));
                        continue;
                    }
                    Err(e) => {
                        let err = json!({"error": {"message": format!("{:#}", e), "type": "server_error"}});
                        let _ = req.respond(make_json_response(err.to_string(), 500));
                        continue;
                    }
                }
            }
            if parsed.reset_telemetry.unwrap_or(false) {
                if let Some(ref c) = engine.caet {
                    let _ = c.reset_telemetry(engine.ctx.compute_stream);
                }
            }
            let _ = req.respond(make_json_response(caet_json(engine).to_string(), 200));
            continue;
        }

        if method == Method::Post && (path == "/v1/probe" || path == "/probe") {
            let mut body_str = String::new();
            let _ = req.as_reader().read_to_string(&mut body_str);
            let parsed: ProbeHttpReq = match serde_json::from_str(&body_str) {
                Ok(p) => p,
                Err(e) => {
                    let err = json!({"error": {"message": format!("Invalid JSON: {}", e), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                    continue;
                }
            };
            let prev_caet_knobs = if let (Some(ref patch), Some(ref c)) = (&parsed.caet, &engine.caet) {
                let old = c.knobs;
                let _ = engine.set_caet_knobs(patch);
                Some(old)
            } else {
                None
            };

            let res = if !parsed.messages.is_empty() {
                let mut chat_msgs: Vec<ChatMessage> = Vec::with_capacity(parsed.messages.len());
                for m in &parsed.messages {
                    let txt = match &m.content {
                        Some(Value::String(s)) => s.clone(),
                        Some(Value::Array(arr)) => arr
                            .iter()
                            .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                            .collect::<Vec<_>>()
                            .join("\n"),
                        _ => String::new(),
                    };
                    chat_msgs.push(ChatMessage {
                        role: m.role.clone(),
                        content: txt,
                        parts: None,
                        reasoning_content: m.reasoning_content.clone(),
                        tool_calls: Vec::new(),
                    });
                }
                let tools_json = parsed.tools.as_ref().and_then(|v| serde_json::to_string(v).ok());
                let use_th = parsed.thinking.unwrap_or(false);
                let (mut ids, _) = engine.tokenizer.format_chat_v15_multimodal(
                    &chat_msgs,
                    tools_json.as_deref(),
                    use_th,
                    None,
                );
                if let Some(ref pf) = parsed.prefill_assistant {
                    if !pf.is_empty() {
                        ids.extend(engine.tokenizer.encode(pf, false, true));
                    }
                }
                let user_concat: String = chat_msgs
                    .iter()
                    .filter(|m| m.role == "user" || m.role == "tool")
                    .map(|m| m.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let preq = ProbeRequest {
                    prompt: user_concat,
                    capture_blocks: parsed.capture_blocks,
                    capture_hidden: parsed.capture_hidden,
                    capture_experts: parsed.capture_experts,
                    choices: parsed.choices,
                    continuation: parsed.continuation,
                    top_k: parsed.top_k.unwrap_or(64),
                    taint_provenance: parsed.taint_provenance,
                };
                engine.probe_token_ids(&ids, &preq)
            } else {
                let preq = ProbeRequest {
                    prompt: parsed.prompt.unwrap_or_default(),
                    capture_blocks: parsed.capture_blocks,
                    capture_hidden: parsed.capture_hidden,
                    capture_experts: parsed.capture_experts,
                    choices: parsed.choices,
                    continuation: parsed.continuation,
                    top_k: parsed.top_k.unwrap_or(64),
                    taint_provenance: parsed.taint_provenance,
                };
                engine.probe_prompt(&preq)
            };

            if let Some(old_k) = prev_caet_knobs {
                let _ = engine.set_caet_knobs(&CaetKnobsPatch {
                    alpha_c: Some(old_k.alpha_c),
                    alpha_a: Some(old_k.alpha_a),
                    alpha_e: Some(old_k.alpha_e),
                    alpha_t: Some(old_k.alpha_t),
                    taint_to_c_gain: Some(old_k.taint_to_c_gain),
                    taint_quar_ae: Some(old_k.taint_quar_ae),
                    gate_floor: Some(old_k.gate_floor),
                    enable_rotation: Some(old_k.enable_rotation),
                    enable_router: Some(old_k.enable_router),
                });
            }
            match res {
                Ok(resp) => {
                    let body = serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string());
                    let _ = req.respond(make_json_response(body, 200));
                }
                Err(e) => {
                    let err = json!({"error": {"message": format!("{:#}", e), "type": "server_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 500));
                }
            }
            last_activity = Instant::now();
            continue;
        }

        if method == Method::Post && (path == "/v1/chat/completions" || path == "/chat/completions") {
            let mut body_str = String::new();
            if let Err(e) = req.as_reader().read_to_string(&mut body_str) {
                let err = json!({"error": {"message": format!("Failed to read body: {}", e), "type": "invalid_request_error"}});
                let _ = req.respond(make_json_response(err.to_string(), 400));
                continue;
            }
            let parsed: ChatReq = match serde_json::from_str(&body_str) {
                Ok(v) => v,
                Err(e) => {
                    let err = json!({"error": {"message": format!("Invalid JSON: {}", e), "type": "invalid_request_error"}});
                    let _ = req.respond(make_json_response(err.to_string(), 400));
                    continue;
                }
            };

            let resp_model = parsed
                .model
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| model_name.to_string());

            // Convert OpenAI messages -> Mistral v15 ChatMessage list (decoding any attached images!)
            let max_edge = engine
                .vision_spec
                .as_ref()
                .map(|v| v.max_image_size)
                .unwrap_or(VISION_MAX_IMAGE_SIZE);
            let mut preprocessed_imgs: Vec<PreprocessedImage> = Vec::new();
            let mut chat_msgs: Vec<ChatMessage> = Vec::with_capacity(parsed.messages.len());
            let mut img_parse_err: Option<String> = None;
            for m in parsed.messages {
                let (content, parts) = match extract_content_multimodal(
                    m.content,
                    max_edge,
                    &mut preprocessed_imgs,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        img_parse_err = Some(format!("Failed to decode image input: {:#}", e));
                        break;
                    }
                };
                let reasoning_content = m.reasoning_content.or(m.reasoning).filter(|s| !s.is_empty());
                let mut tool_calls = Vec::new();
                if let Some(tcs) = m.tool_calls {
                    for tc in tcs {
                        let args_str = match tc.function.arguments {
                            Value::String(s) => s,
                            Value::Null => "{}".to_string(),
                            other => other.to_string(),
                        };
                        tool_calls.push(ChatToolCall {
                            name: tc.function.name,
                            arguments: args_str,
                        });
                    }
                }
                chat_msgs.push(ChatMessage {
                    role: m.role,
                    content,
                    parts,
                    reasoning_content,
                    tool_calls,
                });
            }
            if let Some(err_msg) = img_parse_err {
                let err = json!({
                    "error": {
                        "message": err_msg,
                        "type": "invalid_request_error",
                    }
                });
                let _ = req.respond(make_json_response(err.to_string(), 400));
                continue;
            }

            // Handle `tools` and `tool_choice`
            let mut tool_choice_none = false;
            let mut forced_tool_name: Option<String> = None;
            if let Some(ref tc) = parsed.tool_choice {
                if tc.as_str() == Some("none") {
                    tool_choice_none = true;
                } else if let Some(fname) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                {
                    if !fname.is_empty() {
                        forced_tool_name = Some(fname.to_string());
                    }
                }
            }
            let tools_json: Option<String> = if !tool_choice_none {
                parsed.tools.and_then(|t| {
                    if t.is_empty() {
                        None
                    } else {
                        serde_json::to_string(&t).ok()
                    }
                })
            } else {
                None
            };

            // Determine whether to prime [THINK]
            let use_thinking = if forced_tool_name.is_some() {
                false
            } else if let Some(b) = parsed.thinking {
                b
            } else if let Some(ref eff) = parsed.reasoning_effort {
                !matches!(eff.to_ascii_lowercase().as_str(), "none" | "off" | "disabled")
            } else {
                engine.default_thinking
            };
            last_activity = Instant::now();

            let (mut prompt_ids, img_spans) = engine.tokenizer.format_chat_v15_multimodal(
                &chat_msgs,
                tools_json.as_deref(),
                use_thinking,
                forced_tool_name.as_deref(),
            );
            if let Some(ref pf) = parsed.prefill_assistant {
                if !pf.is_empty() {
                    prompt_ids.extend(engine.tokenizer.encode(pf, false, true));
                }
            }
            if engine.caet.is_some() {
                let sys_chars: usize = chat_msgs
                    .iter()
                    .filter(|m| m.role == "system")
                    .map(|m| m.content.len() + 16)
                    .sum();
                let all_chars: String = chat_msgs
                    .iter()
                    .map(|m| m.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let user_concat: String = chat_msgs
                    .iter()
                    .filter(|m| m.role == "user" || m.role == "tool")
                    .map(|m| m.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                engine.prepare_caet_provenance(&all_chars, prompt_ids.len(), sys_chars, &user_concat);
            }
            let img_sigs: Vec<(usize, u64)> = img_spans
                .iter()
                .map(|sp| (sp.start_pos, sp.hash64))
                .collect();

            if prompt_ids.len() >= engine.cfg.max_seq_len {
                let err = json!({
                    "error": {
                        "message": format!(
                            "Prompt length ({} tokens) exceeds server max_seq_len ({}). Restart with --max-seq-len {}.",
                            prompt_ids.len(),
                            engine.cfg.max_seq_len,
                            ((prompt_ids.len() / 4096) + 2) * 4096
                        ),
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded"
                    }
                });
                let _ = req.respond(make_json_response(err.to_string(), 400));
                continue;
            }

            // On-Demand Vision Encoding: ONLY encode images NOT already inside the reusable KV prefix!
            let img_embeds_map: Option<HashMap<usize, Vec<u16>>> = if !img_spans.is_empty() {
                let reusable_prefix = engine.preview_reusable_prefix_len(&prompt_ids, &img_sigs);
                let uncached_span_indices: Vec<usize> = img_spans
                    .iter()
                    .enumerate()
                    .filter(|(_, sp)| sp.start_pos >= reusable_prefix)
                    .map(|(i, _)| i)
                    .collect();
                if uncached_span_indices.is_empty() {
                    println!(
                        "[Vision] All {} image(s) already in cached KV prefix ({} tok) — skipped vision encode!",
                        img_spans.len(),
                        reusable_prefix
                    );
                    None
                } else {
                    let mut to_encode: Vec<PreprocessedImage> = Vec::with_capacity(uncached_span_indices.len());
                    // Move needed PreprocessedImage structs out by index
                    let mut slots_opt: Vec<Option<PreprocessedImage>> =
                        preprocessed_imgs.into_iter().map(Some).collect();
                    for &si in &uncached_span_indices {
                        let idx = img_spans[si].img_index;
                        if let Some(pp) = slots_opt[idx].take() {
                            to_encode.push(pp);
                        }
                    }
                    let encoded = match engine.encode_images_on_demand(&to_encode) {
                        Ok(enc) => enc,
                        Err(e) => {
                            let err = json!({
                                "error": {
                                    "message": format!("On-demand vision encoding failed: {:#}", e),
                                    "type": "server_error",
                                }
                            });
                            let _ = req.respond(make_json_response(err.to_string(), 500));
                            if crate::cuda::is_fatal_cuda_error(&e) {
                                eprintln!("[nemochonk-rs] FATAL GPU error during vision encode ({}). Exiting for watchdog restart!", e);
                                return Err(e);
                            }
                            continue;
                        }
                    };
                    let mut map: HashMap<usize, Vec<u16>> = HashMap::new();
                    for (&si, enc) in uncached_span_indices.iter().zip(encoded.into_iter()) {
                        let sp = &img_spans[si];
                        for (k, &pos) in sp.positions.iter().enumerate() {
                            let off = k * VISION_LLM_DIM;
                            map.insert(pos, enc.embeds_bf16[off..off + VISION_LLM_DIM].to_vec());
                        }
                    }
                    Some(map)
                }
            } else {
                None
            };

            let max_tokens = parsed
                .max_completion_tokens
                .or(parsed.max_tokens)
                .unwrap_or(4096)
                .max(1);
            let sp = SamplingParams {
                max_tokens,
                temperature: parsed.temperature.unwrap_or(0.6),
                top_p: parsed.top_p.unwrap_or(0.95),
                top_k: parsed.top_k.unwrap_or(0),
                min_p: parsed.min_p.unwrap_or(0.005),
                repetition_penalty: parsed.repetition_penalty.unwrap_or(1.0),
                presence_penalty: parsed.presence_penalty.unwrap_or(0.0),
                frequency_penalty: parsed.frequency_penalty.unwrap_or(0.0),
                // Mode-Aware DRY enabled by default in serve mode (`Thinking`/`Normal` prose only,
                // assistant-only spans, ZERO logit mutation inside `ToolArgs`!)
                dry_multiplier: parsed.dry_multiplier.unwrap_or(0.8),
                dry_base: parsed.dry_base.unwrap_or(1.45),
                dry_allowed_length: parsed.dry_allowed_length.unwrap_or(24),
                dry_range: 32_768,
                dry_skip_tool_args: true,
                seed: parsed.seed,
            };
            let stop_seqs = extract_stop_seqs(parsed.stop);
            let do_stream = parsed.stream.unwrap_or(false);
            let include_usage = parsed
                .stream_options
                .map_or(true, |o| o.include_usage);

            let req_cv_override = parsed.control_vector_scale;
            let prev_cv_scale = if let (Some(req_sc), Some(ref cv)) = (req_cv_override, &engine.control_vec) {
                let old = cv.scale;
                if (req_sc - old).abs() > 1e-6 {
                    let _ = engine.set_control_vector_knob(req_sc, None, None);
                    Some(old)
                } else {
                    None
                }
            } else {
                None
            };
            let prev_caet_knobs = if let (Some(ref patch), Some(ref c)) = (&parsed.caet, &engine.caet) {
                let old = c.knobs;
                let _ = engine.set_caet_knobs(patch);
                Some(old)
            } else {
                None
            };

            let req_seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
            let cmpl_id = format!("chatcmpl-{}-{}", now, req_seq);
            let prefill_closed_think = parsed
                .prefill_assistant
                .as_deref()
                .map_or(false, |s| s.contains("[/THINK]") || s.contains("</think>"));
            let initial_mode = if forced_tool_name.is_some() {
                ParseMode::ToolArgs
            } else if use_thinking && !prefill_closed_think {
                ParseMode::Thinking
            } else {
                ParseMode::Normal
            };

            if do_stream {
                let (tx, rx) = bounded::<Vec<u8>>(64);
                let reader = ChannelReader::new(rx);
                let resp = Response::new(StatusCode(200), sse_headers(), reader, None, None)
                    .with_chunked_threshold(0);
                let resp_thread = thread::spawn(move || {
                    let _ = req.respond(resp);
                });

                let mut state = OutputState::new(
                    req_seq,
                    cmpl_id.clone(),
                    now,
                    resp_model.clone(),
                    initial_mode,
                    forced_tool_name.as_deref(),
                    stop_seqs,
                    Some(&tx),
                );
                let mut prefill_aborted = false;
                let gen_res = {
                    let tx_ka = tx.clone();
                    engine.generate_stream_tokens_multimodal_with_keepalive(
                        &prompt_ids,
                        img_embeds_map.as_ref(),
                        &img_sigs,
                        &sp,
                        PrefixMode::AutoReuse,
                        true,
                        || {
                            if prefill_aborted {
                                return false;
                            }
                            if tx_ka.send(b": prefill\n\n".to_vec()).is_err() {
                                prefill_aborted = true;
                                false
                            } else {
                                true
                            }
                        },
                        |tid, piece| state.on_token(tid, piece),
                    )
                }; // tx_ka dropped here so drop(tx) below closes the SSE channel cleanly!
                if prefill_aborted {
                    state.client_disconnected = true;
                }

                match gen_res {
                    Ok(stats) => {
                        let finish = state.finalize(&stats.finish_reason);
                        if !state.client_disconnected {
                            let fin_chunk = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": now,
                                "model": resp_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish,
                                }],
                            });
                            let _ = state.send_sse(&fin_chunk);
                            if include_usage {
                                let usage_chunk = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": now,
                                    "model": resp_model,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": stats.prompt_tokens,
                                        "completion_tokens": stats.generated_tokens,
                                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                                        "prompt_tokens_details": {
                                            "cached_tokens": stats.cached_tokens,
                                        }
                                    }
                                });
                                let _ = state.send_sse(&usage_chunk);
                            }
                            let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                        }
                        println!(
                            "[Serve #{req_seq}] SSE | prompt={} (cached={}) | gen={} tok | prefill={:.2}s ({:.0} tok/s) | decode={:.1} tok/s | finish={} (tools={}){}",
                            stats.prompt_tokens,
                            stats.cached_tokens,
                            stats.generated_tokens,
                            stats.prefill_s,
                            stats.prefill_tps,
                            stats.decode_tps,
                            finish,
                            state.tool_calls_out.len(),
                            if state.client_disconnected { " [ABORTED]" } else { "" },
                        );
                    }
                    Err(e) => {
                        let fatal = crate::cuda::is_fatal_cuda_error(&e);
                        let err_chunk = json!({
                            "error": {
                                "message": e.to_string(),
                                "type": "server_error",
                            }
                        });
                        let _ = tx.send(format!("data: {}\n\n", err_chunk).into_bytes());
                        let _ = tx.send(b"data: [DONE]\n\n".to_vec());
                        eprintln!("[Serve #{req_seq}] SSE error: {}", e);
                        if fatal {
                            drop(tx);
                            let _ = resp_thread.join();
                            eprintln!("[nemochonk-rs] FATAL GPU/CUDA error in SSE inference ({}). Exiting immediately so tray/watchdog can auto-recover!", e);
                            return Err(e);
                        }
                    }
                }
                drop(tx);
                let _ = resp_thread.join();
                if let Some(old_sc) = prev_cv_scale {
                    let _ = engine.set_control_vector_knob(old_sc, None, None);
                }
                if let Some(old_k) = prev_caet_knobs {
                    let _ = engine.set_caet_knobs(&CaetKnobsPatch {
                        alpha_c: Some(old_k.alpha_c),
                        alpha_a: Some(old_k.alpha_a),
                        alpha_e: Some(old_k.alpha_e),
                        alpha_t: Some(old_k.alpha_t),
                        taint_to_c_gain: Some(old_k.taint_to_c_gain),
                        taint_quar_ae: Some(old_k.taint_quar_ae),
                        gate_floor: Some(old_k.gate_floor),
                        enable_rotation: Some(old_k.enable_rotation),
                        enable_router: Some(old_k.enable_router),
                    });
                }
                last_activity = Instant::now();
            } else {
                let mut state = OutputState::new(
                    req_seq,
                    cmpl_id.clone(),
                    now,
                    resp_model.clone(),
                    initial_mode,
                    forced_tool_name.as_deref(),
                    stop_seqs,
                    None,
                );
                let stats = match engine.generate_stream_tokens_multimodal(
                    &prompt_ids,
                    img_embeds_map.as_ref(),
                    &img_sigs,
                    &sp,
                    PrefixMode::AutoReuse,
                    true,
                    |tid, piece| state.on_token(tid, piece),
                ) {
                    Ok(st) => st,
                    Err(e) => {
                        let fatal = crate::cuda::is_fatal_cuda_error(&e);
                        let err = json!({"error": {"message": e.to_string(), "type": "server_error"}});
                        let _ = req.respond(make_json_response(err.to_string(), 500));
                        if fatal {
                            eprintln!("[nemochonk-rs] FATAL GPU/CUDA error in JSON inference ({}). Exiting immediately so tray/watchdog can auto-recover!", e);
                            return Err(e);
                        }
                        continue;
                    }
                };
                let finish = state.finalize(&stats.finish_reason);

                let mut msg = serde_json::Map::new();
                msg.insert("role".to_string(), json!("assistant"));
                if state.content_out.is_empty() && !state.tool_calls_out.is_empty() {
                    msg.insert("content".to_string(), Value::Null);
                } else {
                    msg.insert("content".to_string(), json!(state.content_out));
                }
                if !state.reasoning_out.is_empty() {
                    msg.insert("reasoning_content".to_string(), json!(state.reasoning_out));
                }
                if !state.tool_calls_out.is_empty() {
                    let tcs: Vec<Value> = state
                        .tool_calls_out
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            })
                        })
                        .collect();
                    msg.insert("tool_calls".to_string(), Value::Array(tcs));
                }

                let resp = json!({
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": now,
                    "model": resp_model,
                    "choices": [{
                        "index": 0,
                        "message": Value::Object(msg),
                        "finish_reason": finish,
                    }],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": stats.cached_tokens,
                        }
                    },
                    "timings": {
                        "prefill_s": stats.prefill_s,
                        "prefill_tps": stats.prefill_tps,
                        "decode_tps": stats.decode_tps,
                        "cache": stats.cache_summary,
                    }
                })
                .to_string();
                println!(
                    "[Serve #{req_seq}] JSON | prompt={} (cached={}) | gen={} tok | prefill={:.2}s ({:.0} tok/s) | decode={:.1} tok/s | finish={} (tools={})",
                    stats.prompt_tokens,
                    stats.cached_tokens,
                    stats.generated_tokens,
                    stats.prefill_s,
                    stats.prefill_tps,
                    stats.decode_tps,
                    finish,
                    state.tool_calls_out.len(),
                );
                let _ = req.respond(make_json_response(resp, 200));
                if let Some(old_sc) = prev_cv_scale {
                    let _ = engine.set_control_vector_knob(old_sc, None, None);
                }
                if let Some(old_k) = prev_caet_knobs {
                    let _ = engine.set_caet_knobs(&CaetKnobsPatch {
                        alpha_c: Some(old_k.alpha_c),
                        alpha_a: Some(old_k.alpha_a),
                        alpha_e: Some(old_k.alpha_e),
                        alpha_t: Some(old_k.alpha_t),
                        taint_to_c_gain: Some(old_k.taint_to_c_gain),
                        taint_quar_ae: Some(old_k.taint_quar_ae),
                        gate_floor: Some(old_k.gate_floor),
                        enable_rotation: Some(old_k.enable_rotation),
                        enable_router: Some(old_k.enable_router),
                    });
                }
                last_activity = Instant::now();
            }
            continue;
        }

        let err = json!({"error": {"message": format!("Not Found: {}", path), "type": "invalid_request_error"}});
        let _ = req.respond(make_json_response(err.to_string(), 404));
    }
    Ok(())
}

#[cfg(test)]
mod sse_coalesce_tests {
    use super::*;

    #[test]
    fn coalesces_three_tokens_preserves_zero_ttft_and_mode_order() {
        let (tx, rx) = bounded::<Vec<u8>>(32);
        let mut st = OutputState::new(
            1,
            "chatcmpl-test".to_string(),
            0,
            "nemochonk-nano-95b".to_string(),
            ParseMode::Thinking,
            None,
            vec![],
            Some(&tx),
        );
        // 1) First token flushes immediately (0 ms TTFT)
        assert!(st.on_token(100, "h"));
        let frames1: Vec<String> = rx.try_iter().map(|b| String::from_utf8(b).unwrap()).collect();
        assert_eq!(frames1.len(), 1);
        assert!(frames1[0].contains("\"reasoning_content\":\"h\""));

        // 2) Next 2 tokens buffer, 3rd token flushes all 3 as ONE frame!
        assert!(st.on_token(101, "m"));
        assert!(st.on_token(102, "m"));
        assert_eq!(rx.try_iter().count(), 0);
        assert!(st.on_token(103, "!"));
        let frames2: Vec<String> = rx.try_iter().map(|b| String::from_utf8(b).unwrap()).collect();
        assert_eq!(frames2.len(), 1);
        assert!(frames2[0].contains("\"reasoning_content\":\"mm!\""));

        // 3) Mode switch flushes buffered reasoning before emitting content
        assert!(st.on_token(104, "?"));
        assert!(st.on_token(TekkenTokenizer::THINK_END_ID, ""));
        let frames3: Vec<String> = rx.try_iter().map(|b| String::from_utf8(b).unwrap()).collect();
        assert_eq!(frames3.len(), 1);
        assert!(frames3[0].contains("\"reasoning_content\":\"?\""));

        // 4) Finalize flushes remaining tail content tokens
        assert!(st.on_token(200, "ok"));
        assert!(st.on_token(201, "."));
        assert_eq!(rx.try_iter().count(), 0);
        assert_eq!(st.finalize("stop"), "stop");
        let frames4: Vec<String> = rx.try_iter().map(|b| String::from_utf8(b).unwrap()).collect();
        assert_eq!(frames4.len(), 1);
        assert!(frames4[0].contains("\"content\":\"ok.\""));
        assert_eq!(st.reasoning_out, "hmm!?");
        assert_eq!(st.content_out, "ok.");
    }
}
