//! Native Windows System Tray Watchdog & Control Addon (`nemochonk-tray.exe`).
//!
//! Features:
//! - Zero external GUI dependencies (pure Win32 via `windows-sys`, ~2 MB RAM, no console window).
//! - Watches target apps (default: OpenCode Desktop / CLI); auto-loads `nemochonk.exe serve` when
//!   any watched app starts, and after a configurable grace cooldown (default 180s) flushes dirty
//!   KV+GDP sessions to `.kv_backups/` via `POST /v1/shutdown` and unloads to free all 16 GB VRAM.
//! - Right-click menu for live 1-click presets (`Balanced`, `Max Speed`, `Ultra-Fidelity`, `Bit-Exact`),
//!   lifecycle mode (`Auto`, `Pin Loaded`, `Unload Now`), manual `Backup KV Now`, and left-click to
//!   open the built-in `/ui` live policy & KV stash web control panel.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(windows)]
#[path = "../hud_window.rs"]
mod hud_window;

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrayConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_model_name")]
    pub model_name: String,
    #[serde(default = "default_watch_processes")]
    pub watch_processes: Vec<String>,
    #[serde(default = "default_grace")]
    pub grace_cooldown_secs: u64,
    #[serde(default = "default_poll")]
    pub poll_interval_secs: u64,
    #[serde(default = "default_preset")]
    pub default_preset: String,
    #[serde(default = "default_evict_w2_mode")]
    pub evict_w2_mode: String,
    #[serde(default = "default_max_seq")]
    pub max_seq_len: usize,
    #[serde(default = "default_dsa")]
    pub dsa_thresh: usize,
    #[serde(default = "default_kv_ram")]
    pub kv_ram_mb: usize,
    #[serde(default = "default_ram_min_gb")]
    pub ram_min_gb: f64,
    #[serde(default = "default_ram_headroom_gb")]
    pub ram_headroom_gb: f64,
    #[serde(default)]
    pub control_vector: String,
    #[serde(default = "default_cv_scale")]
    pub control_vector_scale: f32,
    #[serde(default)]
    pub control_vector_threshold: Option<f32>,
    #[serde(default = "default_show_hud")]
    pub show_hud: bool,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

fn default_host() -> String { "127.0.0.1".to_string() }
fn default_port() -> u16 { 8000 }
fn default_model_name() -> String { "nemochonk-nano-95b".to_string() }
fn default_watch_processes() -> Vec<String> {
    vec![
        "opencode.exe".to_string(),
        "opencode-desktop.exe".to_string(),
        "OpenCode.exe".to_string(),
    ]
}
fn default_grace() -> u64 { 180 }
fn default_poll() -> u64 { 3 }
fn default_preset() -> String { "balanced".to_string() }
fn default_evict_w2_mode() -> String { "2d8".to_string() }
fn default_max_seq() -> usize { 1_048_576 }
fn default_dsa() -> usize { 16_384 }
fn default_kv_ram() -> usize { 1800 }
fn default_ram_min_gb() -> f64 { 2.0 }
fn default_ram_headroom_gb() -> f64 { 2.0 }
fn default_cv_scale() -> f32 { 1.0 }
fn default_show_hud() -> bool { true }

impl Default for TrayConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            model_name: default_model_name(),
            watch_processes: default_watch_processes(),
            grace_cooldown_secs: default_grace(),
            poll_interval_secs: default_poll(),
            default_preset: default_preset(),
            evict_w2_mode: default_evict_w2_mode(),
            max_seq_len: default_max_seq(),
            dsa_thresh: default_dsa(),
            kv_ram_mb: default_kv_ram(),
            ram_min_gb: default_ram_min_gb(),
            ram_headroom_gb: default_ram_headroom_gb(),
            control_vector: String::new(),
            control_vector_scale: default_cv_scale(),
            control_vector_threshold: None,
            show_hud: default_show_hud(),
            extra_args: Vec::new(),
        }
    }
}

pub fn matches_watched_process(proc_name: &str, watchlist: &[String]) -> bool {
    let lower = proc_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    watchlist.iter().any(|w| {
        let wl = w.trim().to_ascii_lowercase();
        !wl.is_empty() && (lower == wl || lower == format!("{}.exe", wl))
    })
}

fn is_valid_repo_root(d: &Path) -> bool {
    let m = d.join("model");
    m.join("manifest.json").is_file()
        || m.join("manifest_ans.json").is_file()
        || m.join("params.json").is_file()
}

fn find_repo_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..6 {
            if let Some(ref d) = cur {
                if is_valid_repo_root(d) {
                    return d.clone();
                }
                cur = d.parent().map(|p| p.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd.clone());
        for _ in 0..4 {
            if let Some(ref d) = cur {
                if is_valid_repo_root(d) {
                    return d.clone();
                }
                cur = d.parent().map(|p| p.to_path_buf());
            }
        }
        return cwd;
    }
    PathBuf::from(".")
}

fn find_nemochonk_exe(root: &Path) -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("nemochonk.exe");
            if sibling.exists() {
                return sibling;
            }
        }
    }
    root.join("nemochonk-rs")
        .join("target")
        .join("release")
        .join("nemochonk.exe")
}

fn load_or_create_config(path: &Path) -> TrayConfig {
    if let Ok(raw) = fs::read_to_string(path) {
        if let Ok(cfg) = serde_json::from_str::<TrayConfig>(&raw) {
            return cfg;
        }
    }
    let cfg = TrayConfig::default();
    if let Ok(pretty) = serde_json::to_string_pretty(&cfg) {
        let _ = fs::write(path, format!("{}\n", pretty));
    }
    cfg
}

enum HealthProbe {
    Down,
    Busy,
    GpuLost,
    Ok(String),
}

fn probe_health(host: &str, port: u16, timeout_ms: u64) -> HealthProbe {
    let Ok(addr) = format!("{}:{}", host, port).parse::<SocketAddr>() else {
        return HealthProbe::Down;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms)) else {
        return HealthProbe::Down;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(timeout_ms)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(timeout_ms)));
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: {}:{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        host, port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return HealthProbe::Busy;
    }
    let mut resp = String::new();
    match stream.read_to_string(&mut resp) {
        Ok(_) if !resp.is_empty() => {
            let mut parts = resp.splitn(2, "\r\n\r\n");
            let head = parts.next().unwrap_or("");
            let body_out = parts.next().unwrap_or("").to_string();
            let code = head
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|c| c.parse::<u16>().ok())
                .unwrap_or(0);
            if code == 200 {
                HealthProbe::Ok(body_out)
            } else if code == 503 {
                HealthProbe::GpuLost
            } else {
                HealthProbe::Busy
            }
        }
        // TCP connected, read timed out -> server is alive and actively prefilling/decoding!
        _ => HealthProbe::Busy,
    }
}

fn http_request(host: &str, port: u16, method: &str, path: &str, body: Option<&str>, timeout_ms: u64) -> Option<(u16, String)> {
    let addr: SocketAddr = format!("{}:{}", host, port).parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(timeout_ms)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(timeout_ms)));

    let req = if let Some(b) = body {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method, path, host, port, b.len(), b
        )
    } else {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            method, path, host, port
        )
    };
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    let mut parts = resp.splitn(2, "\r\n\r\n");
    let head = parts.next()?;
    let body_out = parts.next().unwrap_or("").to_string();
    let code = head
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()?;
    Some((code, body_out))
}

#[cfg(windows)]
mod win_tray {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::process::CommandExt;
    use windows_sys::Win32::Foundation::{CloseHandle, HWND, LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
    use windows_sys::Win32::UI::Shell::{
        ShellExecuteW, Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE,
        NIM_MODIFY, NOTIFYICONDATAW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
        DestroyIcon, DestroyMenu, DispatchMessageW, GetCursorPos, GetMessageW, PostQuitMessage,
        RegisterClassW, RegisterWindowMessageW, SetForegroundWindow, SetTimer, TrackPopupMenu,
        TranslateMessage, HICON, HMENU, ICONINFO, MF_CHECKED, MF_GRAYED, MF_SEPARATOR, MF_STRING,
        MSG, SW_SHOWNORMAL, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RETURNCMD, WM_COMMAND, WM_DESTROY,
        WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_RBUTTONUP, WM_TIMER, WM_USER, WNDCLASSW,
    };

    const WM_TRAY: u32 = WM_USER + 1;
    const TIMER_ID: usize = 1;

    const IDM_TOGGLE_HUD: usize = 1000;
    const IDM_OPEN_UI: usize = 1001;
    const IDM_MODE_AUTO: usize = 1002;
    const IDM_MODE_PIN: usize = 1003;
    const IDM_UNLOAD_NOW: usize = 1004;
    const IDM_PRESET_BALANCED: usize = 1010;
    const IDM_PRESET_SPEED: usize = 1011;
    const IDM_PRESET_FIDELITY: usize = 1012;
    const IDM_PRESET_EXACT: usize = 1013;
    const IDM_W2_2D8: usize = 1014;
    const IDM_W2_Q2: usize = 1015;
    const IDM_W2_Q3: usize = 1016;
    const IDM_BACKUP_KV: usize = 1020;
    const IDM_OPEN_LOG: usize = 1021;
    const IDM_EDIT_CFG: usize = 1022;
    const IDM_RELOAD_CFG: usize = 1023;
    const IDM_QUIT: usize = 1099;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum WatchMode {
        Auto,
        PinLoaded,
        ManualOff,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum EngineState {
        Unloaded,
        Loading,
        Ready,
        Cooldown,
    }

    struct TrayApp {
        hwnd: HWND,
        root: PathBuf,
        cfg_path: PathBuf,
        log_path: PathBuf,
        cfg: TrayConfig,
        mode: WatchMode,
        state: EngineState,
        child: Option<Child>,
        last_start_attempt: Option<Instant>,
        start_backoff_until: Option<Instant>,
        cooldown_start: Option<Instant>,
        applied_default_preset: bool,
        last_preset: String,
        last_w2_mode: String,
        last_tokens: usize,
        last_vram_free: f64,
        gpu_recovering: bool,
        start_failed: bool,
        icon_gray: HICON,
        icon_amber: HICON,
        icon_green: HICON,
        icon_red: HICON,
        cur_icon: HICON,
        last_tip: String,
    }

    thread_local! {
        static APP: RefCell<Option<TrayApp>> = RefCell::new(None);
        static MENU_OPEN: Cell<bool> = Cell::new(false);
        static WM_TASKBAR_CREATED: Cell<u32> = Cell::new(0);
    }

    fn to_wide(s: &str) -> Vec<u16> {
        std::ffi::OsStr::new(s).encode_wide().chain(Some(0)).collect()
    }

    fn make_circle_icon(r: u8, g: u8, b: u8) -> HICON {
        // 16x16 BGRA antialiased circle with subtle dark ring
        let mut pixels = vec![0u8; 16 * 16 * 4];
        for y in 0..16 {
            for x in 0..16 {
                let dx = (x as f32) - 7.5;
                let dy = (y as f32) - 7.5;
                let dist = (dx * dx + dy * dy).sqrt();
                let idx = (y * 16 + x) * 4;
                if dist <= 6.2 {
                    pixels[idx] = b;
                    pixels[idx + 1] = g;
                    pixels[idx + 2] = r;
                    pixels[idx + 3] = 255;
                } else if dist <= 7.2 {
                    pixels[idx] = b / 3;
                    pixels[idx + 1] = g / 3;
                    pixels[idx + 2] = r / 3;
                    pixels[idx + 3] = 255;
                }
            }
        }
        let mask = vec![0u8; 16 * 2]; // 1-bit mask (alpha channel controls visibility)
        unsafe {
            let h_color = CreateBitmap(16, 16, 1, 32, pixels.as_ptr() as *const _);
            let h_mask = CreateBitmap(16, 16, 1, 1, mask.as_ptr() as *const _);
            let ii = ICONINFO {
                fIcon: 1,
                xHotspot: 0,
                yHotspot: 0,
                hbmMask: h_mask,
                hbmColor: h_color,
            };
            let hicon = CreateIconIndirect(&ii);
            DeleteObject(h_color);
            DeleteObject(h_mask);
            hicon
        }
    }

    fn any_watched_process_running(watchlist: &[String]) -> bool {
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || snap as isize == -1 {
                return false;
            }
            let mut pe: PROCESSENTRY32W = std::mem::zeroed();
            pe.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut found = false;
            if Process32FirstW(snap, &mut pe) != 0 {
                loop {
                    let end = pe.szExeFile.iter().position(|&c| c == 0).unwrap_or(pe.szExeFile.len());
                    let name = String::from_utf16_lossy(&pe.szExeFile[..end]);
                    if matches_watched_process(&name, watchlist) {
                        found = true;
                        break;
                    }
                    if Process32NextW(snap, &mut pe) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
            found
        }
    }

    fn shell_open(target: &str) {
        let op = to_wide("open");
        let tgt = to_wide(target);
        unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                op.as_ptr(),
                tgt.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            );
        }
    }

    impl TrayApp {
        fn update_tray_icon(&mut self, add: bool) {
            let icon = match self.state {
                EngineState::Unloaded if self.gpu_recovering || self.start_failed => self.icon_red,
                EngineState::Unloaded => self.icon_gray,
                EngineState::Loading | EngineState::Cooldown => self.icon_amber,
                EngineState::Ready => self.icon_green,
            };
            let tip = match self.state {
                EngineState::Unloaded if self.gpu_recovering => {
                    "NemoChonk: GPU lost (OCuLink/TDR) — auto-recovering when eGPU returns...".to_string()
                }
                EngineState::Unloaded if self.start_failed => {
                    "NemoChonk: Engine failed to start — retrying (check Open Engine Log)".to_string()
                }
                EngineState::Unloaded => format!(
                    "NemoChonk: Unloaded ({}) — 0 MB VRAM",
                    match self.mode {
                        WatchMode::Auto => "Auto-Watch",
                        WatchMode::PinLoaded => "Pinned",
                        WatchMode::ManualOff => "Manual Off",
                    }
                ),
                EngineState::Loading => "NemoChonk: Loading 95B model into VRAM...".to_string(),
                EngineState::Ready => format!(
                    "NemoChonk: READY | {} tok | {} | {:.1}GB free",
                    self.last_tokens, self.last_preset, self.last_vram_free
                ),
                EngineState::Cooldown => {
                    let rem = self
                        .cooldown_start
                        .map(|t| self.cfg.grace_cooldown_secs.saturating_sub(t.elapsed().as_secs()))
                        .unwrap_or(0);
                    format!("NemoChonk: Cooldown — flushing KV & unloading in {}s", rem)
                }
            };
            let hud_fb = match self.state {
                EngineState::Unloaded if self.gpu_recovering => "GPU Recovery...",
                EngineState::Unloaded if self.start_failed => "Start failed (see log)",
                EngineState::Unloaded => "Idle (unloaded)",
                EngineState::Loading => "Starting...",
                EngineState::Cooldown => "Cooldown...",
                EngineState::Ready => "Idle",
            };
            super::hud_window::set_fallback_status(hud_fb);
            if !add && icon == self.cur_icon && tip == self.last_tip {
                return;
            }
            self.cur_icon = icon;
            self.last_tip = tip.clone();

            unsafe {
                let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
                nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
                nid.hWnd = self.hwnd;
                nid.uID = 1;
                nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
                nid.uCallbackMessage = WM_TRAY;
                nid.hIcon = icon;
                let wtip: Vec<u16> = tip.encode_utf16().take(127).collect();
                for (i, &ch) in wtip.iter().enumerate() {
                    nid.szTip[i] = ch;
                }
                Shell_NotifyIconW(if add { NIM_ADD } else { NIM_MODIFY }, &nid);
            }
        }

        fn start_engine(&mut self) {
            if self.child.is_some() {
                return;
            }
            let exe = find_nemochonk_exe(&self.root);
            if !exe.exists() {
                return;
            }
            let log_out = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.log_path);
            let (stdout_cfg, stderr_cfg) = match log_out {
                Ok(f) => {
                    let f2 = f.try_clone().ok();
                    (
                        Stdio::from(f),
                        f2.map(Stdio::from).unwrap_or_else(Stdio::null),
                    )
                }
                Err(_) => (Stdio::null(), Stdio::null()),
            };

            let mut cmd = Command::new(&exe);
            cmd.current_dir(&self.root)
                .args([
                    "serve",
                    "--host",
                    &self.cfg.host,
                    "--port",
                    &self.cfg.port.to_string(),
                    "--model-name",
                    &self.cfg.model_name,
                    "--max-seq-len",
                    &self.cfg.max_seq_len.to_string(),
                    "--dsa-thresh",
                    &self.cfg.dsa_thresh.to_string(),
                    "--kv-ram-mb",
                    &self.cfg.kv_ram_mb.to_string(),
                    "--ram-min-gb",
                    &self.cfg.ram_min_gb.to_string(),
                    "--ram-headroom-gb",
                    &self.cfg.ram_headroom_gb.to_string(),
                    "--evict-w2-mode",
                    self.cfg.evict_w2_mode.trim(),
                ])
                .stdout(stdout_cfg)
                .stderr(stderr_cfg)
                .creation_flags(CREATE_NO_WINDOW);

            if !self.cfg.control_vector.trim().is_empty() {
                cmd.args([
                    "--control-vector",
                    self.cfg.control_vector.trim(),
                    "--control-vector-scale",
                    &self.cfg.control_vector_scale.to_string(),
                ]);
                if let Some(tau) = self.cfg.control_vector_threshold {
                    cmd.args(["--control-vector-threshold", &tau.to_string()]);
                }
            }
            for extra in &self.cfg.extra_args {
                cmd.arg(extra);
            }

            if let Ok(child) = cmd.spawn() {
                self.child = Some(child);
                self.last_start_attempt = Some(Instant::now());
                self.start_backoff_until = None;
                self.state = EngineState::Loading;
                self.cooldown_start = None;
                self.applied_default_preset = false;
                self.update_tray_icon(false);
            }
        }

        fn stop_engine_gracefully(&mut self) {
            // Ask engine to flush dirty KV backup & exit cleanly via /v1/shutdown!
            let _ = http_request(&self.cfg.host, self.cfg.port, "POST", "/v1/shutdown", None, 4000);
            if let Some(mut child) = self.child.take() {
                let start = Instant::now();
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => break,
                        Ok(None) if start.elapsed() < Duration::from_secs(12) => {
                            std::thread::sleep(Duration::from_millis(150));
                        }
                        _ => {
                            let _ = child.kill();
                            let _ = child.wait();
                            break;
                        }
                    }
                }
            }
            self.state = EngineState::Unloaded;
            self.cooldown_start = None;
            self.last_tokens = 0;
            self.update_tray_icon(false);
        }

        fn poll_health(&mut self) -> HealthProbe {
            match probe_health(&self.cfg.host, self.cfg.port, 450) {
                HealthProbe::Down => HealthProbe::Down,
                HealthProbe::Busy => HealthProbe::Busy,
                HealthProbe::GpuLost => HealthProbe::GpuLost,
                HealthProbe::Ok(body) => {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&body) {
                        self.last_tokens = v.get("cached_prefix_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                        self.last_vram_free = v.get("vram_free_gb").and_then(|x| x.as_f64()).unwrap_or(0.0);
                        if let Some(p) = v.get("preset").and_then(|x| x.as_str()) {
                            self.last_preset = p.to_string();
                        }
                        if let Some(wm) = v.get("evict_w2_mode").and_then(|x| x.as_str()) {
                            self.last_w2_mode = wm.to_string();
                        }
                    }
                    HealthProbe::Ok(body)
                }
            }
        }

        fn log_tray_event(&self, msg: &str) {
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&self.log_path) {
                let _ = writeln!(f, "[nemochonk-tray] {}", msg);
            }
        }

        fn on_tick(&mut self) {
            // Check if child exited unexpectedly (e.g. self-exit on CUDA 700/999 OCuLink drop!)
            if let Some(ref mut ch) = self.child {
                if let Ok(Some(status)) = ch.try_wait() {
                    let was_ready = matches!(self.state, EngineState::Ready | EngineState::Cooldown);
                    self.child = None;
                    self.state = EngineState::Unloaded;
                    self.cooldown_start = None;
                    if was_ready || !status.success() {
                        let fast_fail = self
                            .last_start_attempt
                            .map_or(false, |t| t.elapsed() < Duration::from_secs(6));
                        if was_ready {
                            self.gpu_recovering = true;
                            self.start_failed = false;
                        } else {
                            self.gpu_recovering = false;
                            self.start_failed = true;
                        }
                        let backoff_s = if fast_fail {
                            // Fast startup failure (e.g. missing file or eGPU still re-attaching): back off 12s
                            12
                        } else {
                            // Runtime GPU crash (e.g. TDR / OCuLink drop): quick 5s recovery attempt
                            5
                        };
                        self.log_tray_event(&format!(
                            "Engine exited (status={}) — scheduling auto-restart in {}s",
                            status, backoff_s
                        ));
                        self.start_backoff_until = Some(Instant::now() + Duration::from_secs(backoff_s));
                    }
                }
            }

            let target_active = match self.mode {
                WatchMode::PinLoaded => true,
                WatchMode::ManualOff => false,
                WatchMode::Auto => any_watched_process_running(&self.cfg.watch_processes),
            };

            let probe = self.poll_health();
            if matches!(probe, HealthProbe::GpuLost) {
                self.log_tray_event("Server reported HTTP 503 gpu_lost — killing poisoned process and scheduling restart in 5s");
                if let Some(mut ch) = self.child.take() {
                    let _ = ch.kill();
                    let _ = ch.wait();
                }
                self.state = EngineState::Unloaded;
                self.cooldown_start = None;
                self.gpu_recovering = true;
                self.start_failed = false;
                self.start_backoff_until = Some(Instant::now() + Duration::from_secs(5));
                self.update_tray_icon(false);
                return;
            }
            let healthy = matches!(probe, HealthProbe::Ok(_) | HealthProbe::Busy);

            match self.state {
                EngineState::Unloaded => {
                    if healthy {
                        // An external nemochonk server is already running on this port!
                        self.state = EngineState::Ready;
                        self.gpu_recovering = false;
                        self.start_failed = false;
                        self.start_backoff_until = None;
                    } else if target_active {
                        let in_backoff = self
                            .start_backoff_until
                            .map_or(false, |until| Instant::now() < until);
                        if !in_backoff {
                            self.start_engine();
                        }
                    } else {
                        self.gpu_recovering = false;
                        self.start_failed = false;
                    }
                }
                EngineState::Loading => {
                    if healthy {
                        self.state = EngineState::Ready;
                        self.gpu_recovering = false;
                        self.start_failed = false;
                        if !self.applied_default_preset && self.cfg.default_preset != "balanced" {
                            let body = format!("{{\"preset\":\"{}\"}}", self.cfg.default_preset);
                            let _ = http_request(
                                &self.cfg.host,
                                self.cfg.port,
                                "POST",
                                "/v1/policy",
                                Some(&body),
                                2000,
                            );
                            self.applied_default_preset = true;
                        }
                    } else if self.child.is_none() {
                        self.state = EngineState::Unloaded;
                    }
                }
                EngineState::Ready => {
                    if !healthy && self.child.is_none() {
                        self.state = EngineState::Unloaded;
                    } else if !target_active {
                        if self.mode == WatchMode::ManualOff {
                            self.stop_engine_gracefully();
                        } else {
                            self.state = EngineState::Cooldown;
                            self.cooldown_start = Some(Instant::now());
                        }
                    }
                }
                EngineState::Cooldown => {
                    if !healthy && self.child.is_none() {
                        self.state = EngineState::Unloaded;
                        self.cooldown_start = None;
                    } else if target_active {
                        self.state = EngineState::Ready;
                        self.cooldown_start = None;
                    } else if let Some(cs) = self.cooldown_start {
                        if cs.elapsed().as_secs() >= self.cfg.grace_cooldown_secs {
                            self.stop_engine_gracefully();
                        }
                    }
                }
            }
            self.update_tray_icon(false);
        }

        /// Build the popup HMENU while briefly borrowing `TrayApp`.
        /// IMPORTANT: `TrackPopupMenu` MUST be called AFTER dropping the `RefCell` borrow,
        /// because Win32 runs a nested modal message loop (firing `WM_TIMER` / `WM_COMMAND`
        /// re-entrantly!) which would otherwise panic with `BorrowMutError`!
        fn build_context_menu(&self) -> HMENU {
            unsafe {
                let menu = CreatePopupMenu();
                let header = match self.state {
                    EngineState::Ready => format!(
                        "NemoChonk: READY ({} tok · {})",
                        self.last_tokens, self.last_preset
                    ),
                    EngineState::Loading => "NemoChonk: Loading 95B...".to_string(),
                    EngineState::Cooldown => {
                        let rem = self
                            .cooldown_start
                            .map(|t| self.cfg.grace_cooldown_secs.saturating_sub(t.elapsed().as_secs()))
                            .unwrap_or(0);
                        format!("NemoChonk: Unloading in {}s...", rem)
                    }
                    EngineState::Unloaded => "NemoChonk: Unloaded (0 MB VRAM)".to_string(),
                };
                let add_item = |id: usize, text: &str, flags: u32| {
                    let w = to_wide(text);
                    AppendMenuW(menu, flags, id, w.as_ptr());
                };
                let add_sep = || {
                    AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
                };

                add_item(0, &header, MF_STRING | MF_GRAYED);
                add_item(
                    IDM_TOGGLE_HUD,
                    if super::hud_window::is_visible() {
                        "Hide Floating Status HUD"
                    } else {
                        "Show Floating Status HUD"
                    },
                    MF_STRING | if super::hud_window::is_visible() { MF_CHECKED } else { 0 },
                );
                add_item(
                    IDM_OPEN_UI,
                    "Open Control Panel (/ui)",
                    if matches!(self.state, EngineState::Ready | EngineState::Cooldown) {
                        MF_STRING
                    } else {
                        MF_STRING | MF_GRAYED
                    },
                );
                add_sep();
                add_item(
                    IDM_MODE_AUTO,
                    "Mode: Auto (Watch Target Apps)",
                    MF_STRING | if self.mode == WatchMode::Auto { MF_CHECKED } else { 0 },
                );
                add_item(
                    IDM_MODE_PIN,
                    "Mode: Pin Loaded (Always On)",
                    MF_STRING | if self.mode == WatchMode::PinLoaded { MF_CHECKED } else { 0 },
                );
                add_item(IDM_UNLOAD_NOW, "Unload Now (Flush KV & Free VRAM)", MF_STRING);
                add_sep();
                let p_en = if matches!(self.state, EngineState::Ready | EngineState::Cooldown) {
                    MF_STRING
                } else {
                    MF_STRING | MF_GRAYED
                };
                add_item(
                    IDM_PRESET_BALANCED,
                    "Preset: Balanced (2D-Abs8, r=0.45)",
                    p_en | if self.last_preset == "balanced" { MF_CHECKED } else { 0 },
                );
                add_item(
                    IDM_PRESET_SPEED,
                    "Preset: Max Speed (Q2, r=0.50, Eager FP8-K)",
                    p_en | if self.last_preset == "max_speed" { MF_CHECKED } else { 0 },
                );
                add_item(
                    IDM_PRESET_FIDELITY,
                    "Preset: Ultra-Fidelity (Pure 4-bit)",
                    p_en | if self.last_preset == "ultra_fidelity" { MF_CHECKED } else { 0 },
                );
                add_item(
                    IDM_PRESET_EXACT,
                    "Preset: Bit-Exact (Pure 4-bit, No PSR)",
                    p_en | if self.last_preset == "bit_exact" { MF_CHECKED } else { 0 },
                );
                add_sep();
                add_item(
                    IDM_W2_2D8,
                    "Evict W2: 2D-Abs8 (2.5b, Best KL/Slot)",
                    p_en | if self.last_w2_mode == "2d8" { MF_CHECKED } else { 0 },
                );
                add_item(
                    IDM_W2_Q2,
                    "Evict W2: Q2 Bit-Planar (2.0b, Max Speed)",
                    p_en | if self.last_w2_mode == "q2" { MF_CHECKED } else { 0 },
                );
                add_item(
                    IDM_W2_Q3,
                    "Evict W2: Q3-LM (3.0b, Highest W2 SQNR)",
                    p_en | if self.last_w2_mode == "q3" { MF_CHECKED } else { 0 },
                );
                add_sep();
                add_item(IDM_BACKUP_KV, "Backup KV Session Now", p_en);
                add_item(IDM_OPEN_LOG, "Open Tray Server Log", MF_STRING);
                add_item(IDM_EDIT_CFG, "Edit Watchlist / Config (tray_config.json)", MF_STRING);
                add_item(IDM_RELOAD_CFG, "Reload Config", MF_STRING);
                add_sep();
                add_item(IDM_QUIT, "Quit Tray & Unload", MF_STRING);
                menu
            }
        }

        fn handle_command(&mut self, id: usize) {
            match id {
                IDM_TOGGLE_HUD => {
                    let vis = super::hud_window::is_visible();
                    super::hud_window::set_visible(!vis);
                }
                IDM_OPEN_UI => {
                    shell_open(&format!("http://{}:{}/ui", self.cfg.host, self.cfg.port));
                }
                IDM_MODE_AUTO => {
                    self.mode = WatchMode::Auto;
                    self.on_tick();
                }
                IDM_MODE_PIN => {
                    self.mode = WatchMode::PinLoaded;
                    self.on_tick();
                }
                IDM_UNLOAD_NOW => {
                    self.mode = WatchMode::ManualOff;
                    self.stop_engine_gracefully();
                }
                IDM_PRESET_BALANCED | IDM_PRESET_SPEED | IDM_PRESET_FIDELITY | IDM_PRESET_EXACT => {
                    let pname = match id {
                        IDM_PRESET_SPEED => "max_speed",
                        IDM_PRESET_FIDELITY => "ultra_fidelity",
                        IDM_PRESET_EXACT => "bit_exact",
                        _ => "balanced",
                    };
                    let body = format!("{{\"preset\":\"{}\"}}", pname);
                    if http_request(&self.cfg.host, self.cfg.port, "POST", "/v1/policy", Some(&body), 4000).is_some() {
                        self.last_preset = pname.to_string();
                        if id == IDM_PRESET_SPEED {
                            self.last_w2_mode = "q2".to_string();
                        } else if id == IDM_PRESET_BALANCED {
                            self.last_w2_mode = "2d8".to_string();
                        }
                        self.update_tray_icon(false);
                    }
                }
                IDM_W2_2D8 | IDM_W2_Q2 | IDM_W2_Q3 => {
                    let wm = match id {
                        IDM_W2_Q2 => "q2",
                        IDM_W2_Q3 => "q3",
                        _ => "2d8",
                    };
                    let body = format!("{{\"evict_w2_mode\":\"{}\"}}", wm);
                    if http_request(&self.cfg.host, self.cfg.port, "POST", "/v1/policy", Some(&body), 4000).is_some() {
                        self.last_w2_mode = wm.to_string();
                        self.last_preset = "custom".to_string();
                        self.update_tray_icon(false);
                    }
                }
                IDM_BACKUP_KV => {
                    let _ = http_request(&self.cfg.host, self.cfg.port, "POST", "/v1/kv/backup", None, 4000);
                }
                IDM_OPEN_LOG => {
                    if !self.log_path.exists() {
                        let _ = fs::write(&self.log_path, "");
                    }
                    shell_open(&self.log_path.display().to_string());
                }
                IDM_EDIT_CFG => {
                    shell_open(&self.cfg_path.display().to_string());
                }
                IDM_RELOAD_CFG => {
                    self.cfg = load_or_create_config(&self.cfg_path);
                    self.on_tick();
                }
                IDM_QUIT => {
                    super::hud_window::shutdown();
                    self.stop_engine_gracefully();
                    unsafe {
                        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
                        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
                        nid.hWnd = self.hwnd;
                        nid.uID = 1;
                        Shell_NotifyIconW(NIM_DELETE, &nid);
                        DestroyIcon(self.icon_gray);
                        DestroyIcon(self.icon_amber);
                        DestroyIcon(self.icon_green);
                        DestroyIcon(self.icon_red);
                        PostQuitMessage(0);
                    }
                }
                _ => {}
            }
        }
    }

    fn show_popup_menu_safe(hwnd: HWND) {
        let already = MENU_OPEN.with(|m| m.replace(true));
        if already {
            return;
        }
        // 1) Build menu inside a short borrow, then DROP the borrow before entering TrackPopupMenu!
        let menu_opt: Option<HMENU> = APP.with(|cell| {
            cell.try_borrow()
                .ok()
                .and_then(|g| g.as_ref().map(|app| app.build_context_menu()))
        });
        let Some(menu) = menu_opt else {
            MENU_OPEN.with(|m| m.set(false));
            return;
        };

        // 2) Run modal Win32 menu loop with ZERO RefCell borrows held (`TPM_RETURNCMD` returns chosen ID directly!)
        let chosen: usize = unsafe {
            let mut pt = POINT { x: 0, y: 0 };
            GetCursorPos(&mut pt);
            SetForegroundWindow(hwnd);
            let cmd = TrackPopupMenu(
                menu,
                TPM_RETURNCMD | TPM_BOTTOMALIGN | TPM_LEFTALIGN,
                pt.x,
                pt.y,
                0,
                hwnd,
                std::ptr::null(),
            );
            DestroyMenu(menu);
            if cmd > 0 { cmd as usize } else { 0 }
        };
        MENU_OPEN.with(|m| m.set(false));

        // 3) Dispatch selected command safely after modal loop exits
        if chosen != 0 {
            APP.with(|cell| {
                if let Ok(mut g) = cell.try_borrow_mut() {
                    if let Some(ref mut app) = *g {
                        app.handle_command(chosen);
                    }
                }
            });
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        let tb_msg = WM_TASKBAR_CREATED.with(|c| c.get());
        if tb_msg != 0 && msg == tb_msg {
            APP.with(|cell| {
                if let Ok(mut g) = cell.try_borrow_mut() {
                    if let Some(ref mut app) = *g {
                        app.update_tray_icon(true);
                    }
                }
            });
            return 0;
        }
        match msg {
            WM_TIMER => {
                APP.with(|cell| {
                    if let Ok(mut g) = cell.try_borrow_mut() {
                        if let Some(ref mut app) = *g {
                            app.on_tick();
                        }
                    }
                });
                0
            }
            WM_TRAY => {
                let ev = (lparam as u32) & 0xFFFF;
                if ev == WM_RBUTTONUP {
                    show_popup_menu_safe(hwnd);
                } else if ev == WM_LBUTTONUP || ev == WM_LBUTTONDBLCLK {
                    if !super::hud_window::is_visible() {
                        super::hud_window::set_visible(true);
                    } else {
                        let open_ui = APP.with(|cell| {
                            cell.try_borrow().ok().map_or(false, |g| {
                                g.as_ref().map_or(false, |app| {
                                    matches!(app.state, EngineState::Ready | EngineState::Cooldown)
                                })
                            })
                        });
                        if open_ui {
                            APP.with(|cell| {
                                if let Ok(mut g) = cell.try_borrow_mut() {
                                    if let Some(ref mut app) = *g {
                                        app.handle_command(IDM_OPEN_UI);
                                    }
                                }
                            });
                        } else {
                            show_popup_menu_safe(hwnd);
                        }
                    }
                }
                0
            }
            WM_COMMAND => {
                let id = wparam & 0xFFFF;
                APP.with(|cell| {
                    if let Ok(mut g) = cell.try_borrow_mut() {
                        if let Some(ref mut app) = *g {
                            app.handle_command(id);
                        }
                    }
                });
                0
            }
            WM_DESTROY => {
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    pub fn run() {
        let root = find_repo_root();
        let cfg_path = root.join("tray_config.json");
        let log_path = root.join("nemochonk_tray.log");
        let panic_log = log_path.clone();
        std::panic::set_hook(Box::new(move |info| {
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&panic_log) {
                let _ = writeln!(f, "[nemochonk-tray PANIC] {}", info);
            }
        }));
        let cfg = load_or_create_config(&cfg_path);
        let poll_ms = (cfg.poll_interval_secs.max(1) * 1000) as u32;

        unsafe {
            let tb = RegisterWindowMessageW(to_wide("TaskbarCreated").as_ptr());
            WM_TASKBAR_CREATED.with(|c| c.set(tb));
            let hinst = GetModuleHandleW(std::ptr::null());
            let class_name = to_wide("NemoChonkTrayClass");
            let wc = WNDCLASSW {
                style: 0,
                lpfnWndProc: Some(wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: std::ptr::null_mut(),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: class_name.as_ptr(),
            };
            RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                0,
                class_name.as_ptr(),
                to_wide("NemoChonk Tray").as_ptr(),
                0,
                0,
                0,
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );

            let icon_gray = make_circle_icon(140, 146, 165);
            let icon_amber = make_circle_icon(245, 185, 66);
            let icon_green = make_circle_icon(61, 214, 140);
            let icon_red = make_circle_icon(235, 87, 87);

            let mut app = TrayApp {
                hwnd,
                root,
                cfg_path,
                log_path,
                cfg,
                mode: WatchMode::Auto,
                state: EngineState::Unloaded,
                child: None,
                last_start_attempt: None,
                start_backoff_until: None,
                cooldown_start: None,
                applied_default_preset: false,
                last_preset: "balanced".to_string(),
                last_w2_mode: "2d8".to_string(),
                last_tokens: 0,
                last_vram_free: 0.0,
                gpu_recovering: false,
                start_failed: false,
                icon_gray,
                icon_amber,
                icon_green,
                icon_red,
                cur_icon: icon_gray,
                last_tip: String::new(),
            };
            app.update_tray_icon(true);
            app.on_tick();
            super::hud_window::init(&app.cfg.host, app.cfg.port, app.cfg.ram_min_gb, app.cfg.show_hud);

            APP.with(|cell| {
                *cell.borrow_mut() = Some(app);
            });

            SetTimer(hwnd, TIMER_ID, poll_ms, None);

            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}

fn main() {
    #[cfg(windows)]
    win_tray::run();
    #[cfg(not(windows))]
    {
        eprintln!("nemochonk-tray is a Windows system tray utility.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_watchlist_case_insensitive_matching() {
        let wl = default_watch_processes();
        assert!(matches_watched_process("OpenCode.exe", &wl));
        assert!(matches_watched_process("opencode.exe", &wl));
        assert!(matches_watched_process("OPENCODE-DESKTOP.EXE", &wl));
        assert!(!matches_watched_process("chrome.exe", &wl));
    }

    #[test]
    fn tray_config_json_roundtrip() {
        let cfg = TrayConfig::default();
        assert_eq!(cfg.grace_cooldown_secs, 180);
        let s = serde_json::to_string(&cfg).unwrap();
        let back: TrayConfig = serde_json::from_str(&s).unwrap();
        assert_eq!(back.port, 8000);
        assert_eq!(back.grace_cooldown_secs, 180);
        assert_eq!(back.evict_w2_mode, "2d8");
        assert_eq!(back.watch_processes.len(), 3);
    }
}
