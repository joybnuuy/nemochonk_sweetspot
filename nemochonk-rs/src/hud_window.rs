//! Native Win32 Per-Pixel-Alpha Parabolic Floating Status HUD (`nemochonk-tray.exe`).
//!
//! Aesthetic & Geometry:
//! - Navy-purple flat/tonal surfaces with ZERO drawn border lines anywhere.
//! - Every rectangle, card well, progress bar, and button is drawn with true quadratic-parabola
//!   edges (`W(v) = hw + b*(1 - v^2)`) and parabolic polynomial corner fillets (`smax_parab`),
//!   keeping all 4 corners pinned in place while edges bulge slightly convex ("inflated") at rest
//!   and pull inward concave ("deflated") when buttons are pressed or the window is grabbed, then
//!   smoothly springing back to inflated.
//! - Ring gauges (`% KV / 1M` and 4-segment System RAM: Fixed Min / Dynamic Cache / System / Free)
//!   use a subtle 4-lobe parabolic contour to match the window silhouette.
//! - Ultra-low idle cost: dedicated 2 Hz (500 ms) async background telemetry poller (lock-free
//!   `/v1/hud`), dedicated HUD Win32 UI thread (isolated from tray process/health polling), cached
//!   static inner layer for sub-millisecond spring animations, and 60 Hz timer runs ONLY during
//!   ~250ms hover/press/drag spring transitions.

use std::cell::RefCell;
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::windows::ffi::OsStrExt;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DeleteDC, DeleteObject, DrawTextW,
    GetDC, ReleaseDC, SelectObject, SetBkMode, SetTextColor, AC_SRC_ALPHA, AC_SRC_OVER,
    ANTIALIASED_QUALITY, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, CLIP_DEFAULT_PRECIS,
    DEFAULT_CHARSET, DEFAULT_PITCH, DIB_RGB_COLORS, DT_CENTER, DT_LEFT, DT_NOPREFIX, DT_RIGHT,
    DT_SINGLELINE, DT_VCENTER, FF_SWISS, HBITMAP, HDC, HFONT, OUT_DEFAULT_PRECIS, TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Shell::ShellExecuteW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW,
    GetWindowRect, KillTimer, LoadCursorW, PostMessageW, PostQuitMessage, RegisterClassW,
    SetTimer, SetWindowPos, ShowWindow, SystemParametersInfoW, TranslateMessage,
    UpdateLayeredWindow, HWND_TOPMOST, IDC_ARROW, IDC_HAND, MSG, SPI_GETWORKAREA, SWP_NOACTIVATE,
    SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_MOUSEMOVE, WM_TIMER, WM_USER, WNDCLASSW, WS_EX_LAYERED, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_POPUP,
};

#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[link(name = "kernel32")]
extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
}

#[link(name = "user32")]
extern "system" {
    fn SetCapture(hwnd: HWND) -> HWND;
    fn ReleaseCapture() -> i32;
}

const HUD_W_FULL: i32 = 316;
const HUD_H_FULL: i32 = 362;
const HUD_H_EXPANDED: i32 = 516;
const HUD_W_MINI: i32 = 258;
const HUD_H_MINI: i32 = 54;
const DEFAULT_CAET_BANK: &str = "vectors/caet_mistral5_nano.caet.json";
const CAET_SLIDER_MIN: f32 = -1.5;
const CAET_SLIDER_MAX: f32 = 1.5;

const TIMER_HUD_ANIM: usize = 202;
const POLL_INTERVAL_MS: u64 = 500; // Gentle 2 Hz async background poller (0 ms UI thread blocking!)
const ANIM_MS: u32 = 16;

const WM_HUD_DATA: u32 = WM_USER + 40;
const WM_HUD_SET_VIS: u32 = WM_USER + 41;
const WM_HUD_QUIT: u32 = WM_USER + 42;

struct HudShared {
    hwnd: AtomicIsize,
    visible: AtomicBool,
    stop: AtomicBool,
    fallback_status: Mutex<String>,
    latest_data: Mutex<HudData>,
}

static HUD_SHARED: OnceLock<Arc<HudShared>> = OnceLock::new();

// -----------------------------------------------------------------------------
// Live Telemetry Snapshot
// -----------------------------------------------------------------------------
#[derive(Clone, Debug, PartialEq)]
pub struct HudData {
    pub online: bool,
    pub phase_id: u8,
    pub phase: String,
    pub kv_pos: u32,
    pub max_seq_len: u32,
    pub prefill_done: u32,
    pub prefill_total: u32,
    pub prefill_tps: f32,
    pub decode_tps: f32,
    pub ram_min_mb: u32,
    pub ram_cache_used_mb: u32,
    pub sys_avail_mb: u32,
    pub sys_total_mb: u32,
    pub gpu_lost: bool,
    pub caet_loaded: bool,
    pub caet_pending: bool,
    pub caet_c: f32,
    pub caet_a: f32,
    pub caet_e: f32,
    pub caet_t: f32,
}

impl Default for HudData {
    fn default() -> Self {
        let (avail, total) = query_sys_ram_mb();
        Self {
            online: false,
            phase_id: 0,
            phase: "Idle".to_string(),
            kv_pos: 0,
            max_seq_len: 1_048_576,
            prefill_done: 0,
            prefill_total: 0,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            ram_min_mb: 2048,
            ram_cache_used_mb: 0,
            sys_avail_mb: avail,
            sys_total_mb: total.max(1),
            gpu_lost: false,
            caet_loaded: false,
            caet_pending: false,
            caet_c: 0.0,
            caet_a: 0.0,
            caet_e: 0.0,
            caet_t: 0.0,
        }
    }
}

fn query_sys_ram_mb() -> (u32, u32) {
    unsafe {
        let mut ms: MemoryStatusEx = std::mem::zeroed();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 && ms.ull_total_phys > 0 {
            (
                (ms.ull_avail_phys / 1_048_576) as u32,
                (ms.ull_total_phys / 1_048_576) as u32,
            )
        } else {
            (0, 16384)
        }
    }
}

fn fetch_hud_json(host: &str, port: u16, fallback_status: &str, ram_min_gb: f64) -> HudData {
    let (avail_mb, total_mb) = query_sys_ram_mb();
    let mut data = HudData {
        online: false,
        phase_id: 0,
        phase: fallback_status.to_string(),
        kv_pos: 0,
        max_seq_len: 1_048_576,
        prefill_done: 0,
        prefill_total: 0,
        prefill_tps: 0.0,
        decode_tps: 0.0,
        ram_min_mb: (ram_min_gb.max(0.0) * 1024.0) as u32,
        ram_cache_used_mb: 0,
        sys_avail_mb: avail_mb,
        sys_total_mb: total_mb.max(1),
        gpu_lost: false,
        caet_loaded: false,
        caet_pending: false,
        caet_c: 0.0,
        caet_a: 0.0,
        caet_e: 0.0,
        caet_t: 0.0,
    };

    let Ok(addr) = format!("{}:{}", host, port).parse::<SocketAddr>() else {
        return data;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(120)) else {
        return data;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(120)));
    let req = format!(
        "GET /v1/hud HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
        host, port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return data;
    }
    let mut resp = String::new();
    if stream.read_to_string(&mut resp).is_err() || resp.is_empty() {
        return data;
    }
    let Some((_, body)) = resp.split_once("\r\n\r\n") else {
        return data;
    };
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        data.online = true;
        data.phase_id = v.get("phase_id").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
        data.phase = v
            .get("phase")
            .and_then(|x| x.as_str())
            .unwrap_or("Idle")
            .to_string();
        data.kv_pos = v.get("kv_pos").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        data.max_seq_len = v
            .get("max_seq_len")
            .and_then(|x| x.as_u64())
            .unwrap_or(1_048_576)
            .max(1) as u32;
        data.prefill_done = v.get("prefill_done").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        data.prefill_total = v.get("prefill_total").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        data.prefill_tps = v.get("prefill_tps").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        data.decode_tps = v.get("decode_tps").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        data.ram_min_mb = v
            .get("ram_min_mb")
            .and_then(|x| x.as_u64())
            .unwrap_or(data.ram_min_mb as u64) as u32;
        data.ram_cache_used_mb = v
            .get("ram_cache_used_mb")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as u32;
        if let Some(a) = v.get("sys_avail_mb").and_then(|x| x.as_u64()) {
            if a > 0 {
                data.sys_avail_mb = a as u32;
            }
        }
        if let Some(t) = v.get("sys_total_mb").and_then(|x| x.as_u64()) {
            if t > 0 {
                data.sys_total_mb = t as u32;
            }
        }
        data.gpu_lost = v.get("gpu_lost").and_then(|x| x.as_bool()).unwrap_or(false);
        data.caet_loaded = v.get("caet_loaded").and_then(|x| x.as_bool()).unwrap_or(false);
        data.caet_pending = v.get("caet_pending").and_then(|x| x.as_bool()).unwrap_or(false);
        data.caet_c = v.get("caet_c").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        data.caet_a = v.get("caet_a").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        data.caet_e = v.get("caet_e").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        data.caet_t = v.get("caet_t").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        if data.gpu_lost {
            data.phase = "GPU Recovery...".to_string();
        }
    }
    data
}

fn post_caet_queue_async(host: String, port: u16, json_body: String) {
    thread::spawn(move || {
        let Ok(addr) = format!("{}:{}", host, port).parse::<SocketAddr>() else {
            return;
        };
        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(400)) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
            let req = format!(
                "POST /v1/caet/queue HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                host, port, json_body.len(), json_body
            );
            let _ = stream.write_all(req.as_bytes());
            let mut sink = [0u8; 256];
            let _ = stream.read(&mut sink);
        }
    });
}

fn post_kv_backup_async(host: String, port: u16) {
    thread::spawn(move || {
        let Ok(addr) = format!("{}:{}", host, port).parse::<SocketAddr>() else {
            return;
        };
        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
            let req = format!(
                "POST /v1/kv/backup HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
                host, port
            );
            let _ = stream.write_all(req.as_bytes());
            let mut sink = [0u8; 256];
            let _ = stream.read(&mut sink);
        }
    });
}

fn open_url(url: &str) {
    let w_op = to_wide("open");
    let w_url = to_wide(url);
    unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            w_op.as_ptr(),
            w_url.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            1,
        );
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(Some(0)).collect()
}

// -----------------------------------------------------------------------------
// Spring Physics & Parabolic Software Rasterizer (Zero Border Lines!)
// -----------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct Spring {
    pos: f32, // +1.0 = inflated resting cushion; -1.0 = deflated concave pressed state!
    vel: f32,
    target: f32,
}

impl Spring {
    fn new(v: f32) -> Self {
        Self { pos: v, vel: 0.0, target: v }
    }

    fn step(&mut self, dt: f32) -> bool {
        let k = 420.0f32;
        let d = 24.0f32;
        let acc = -k * (self.pos - self.target) - d * self.vel;
        self.vel += acc * dt;
        self.pos += self.vel * dt;
        if (self.pos - self.target).abs() < 0.008 && self.vel.abs() < 0.04 {
            self.pos = self.target;
            self.vel = 0.0;
            false
        } else {
            true
        }
    }
}

#[derive(Clone, Copy)]
struct Rgba {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

impl Rgba {
    const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

    #[inline]
    fn lerp(self, other: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            r: self.r + (other.r - self.r) * t,
            g: self.g + (other.g - self.g) * t,
            b: self.b + (other.b - self.b) * t,
            a: self.a + (other.a - self.a) * t,
        }
    }
}

#[derive(Clone, Copy)]
struct FRect {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

impl FRect {
    const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }
    #[inline]
    fn contains(self, x: f32, y: f32) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }
    #[inline]
    fn cx(self) -> f32 { 0.5 * (self.x0 + self.x1) }
    #[inline]
    fn cy(self) -> f32 { 0.5 * (self.y0 + self.y1) }
    #[inline]
    fn hw(self) -> f32 { 0.5 * (self.x1 - self.x0) }
    #[inline]
    fn hh(self) -> f32 { 0.5 * (self.y1 - self.y0) }
}

/// Premultiplied BGRA alpha-over blend onto a `u32` DIB pixel (`0xAARRGGBB` little-endian = BGRA).
#[inline]
fn blend_pixel(dst: &mut u32, col: Rgba, cov: f32) {
    let sa = (col.a * cov).clamp(0.0, 1.0);
    if sa <= 0.001 {
        return;
    }
    let d = *dst;
    if d == 0 {
        *dst = ((col.b * sa * 255.0 + 0.5) as u32)
            | (((col.g * sa * 255.0 + 0.5) as u32) << 8)
            | (((col.r * sa * 255.0 + 0.5) as u32) << 16)
            | (((sa * 255.0 + 0.5) as u32) << 24);
        return;
    }
    let db = (d & 0xFF) as f32 / 255.0;
    let dg = ((d >> 8) & 0xFF) as f32 / 255.0;
    let dr = ((d >> 16) & 0xFF) as f32 / 255.0;
    let da = ((d >> 24) & 0xFF) as f32 / 255.0;

    let inv = 1.0 - sa;
    let out_a = (sa + da * inv).clamp(0.0, 1.0);
    let out_r = (col.r * sa + dr * inv).clamp(0.0, out_a);
    let out_g = (col.g * sa + dg * inv).clamp(0.0, out_a);
    let out_b = (col.b * sa + db * inv).clamp(0.0, out_a);

    *dst = ((out_b * 255.0 + 0.5) as u32)
        | (((out_g * 255.0 + 0.5) as u32) << 8)
        | (((out_r * 255.0 + 0.5) as u32) << 16)
        | (((out_a * 255.0 + 0.5) as u32) << 24);
}

/// Fast premultiplied BGRA src-over composite (`src` over `dst`) for cached inner UI layers.
fn blit_premul_over(dst: &mut [u32], src: &[u32], full_w: i32, w: i32, h: i32) {
    let uw = w as usize;
    for py in 0..h {
        let row = (py * full_w) as usize;
        let drow = &mut dst[row..row + uw];
        let srow = &src[row..row + uw];
        for i in 0..uw {
            let s = srow[i];
            if s == 0 {
                continue;
            }
            let sa = s >> 24;
            if sa == 255 {
                drow[i] = s;
                continue;
            }
            let inv = 255 - sa;
            let d = drow[i];
            let sb = s & 0xFF;
            let sg = (s >> 8) & 0xFF;
            let sr = (s >> 16) & 0xFF;
            let db = d & 0xFF;
            let dg = (d >> 8) & 0xFF;
            let dr = (d >> 16) & 0xFF;
            let da = d >> 24;
            let ob = (sb + ((db * inv + 127) / 255)).min(255);
            let og = (sg + ((dg * inv + 127) / 255)).min(255);
            let or = (sr + ((dr * inv + 127) / 255)).min(255);
            let oa = (sa + ((da * inv + 127) / 255)).min(255);
            drow[i] = ob | (og << 8) | (or << 16) | (oa << 24);
        }
    }
}

/// Exact parabolic pillow SDF:
/// - 4 corners stay PINNED at `(cx +- hw, cy +- hh)` for ANY `bx, by` (convex OR concave!).
/// - `bx > 0, by > 0`: edges bow OUTWARD along a quadratic parabola ("inflated").
/// - `bx < 0, by < 0`: edges bow INWARD along a quadratic parabola ("deflated concave").
/// - Corners use a quadratic-parabola polynomial fillet (`k/4 * h^2`), NOT circular arcs!
#[inline]
fn parabolic_pillow_sdf(
    x: f32,
    y: f32,
    cx: f32,
    cy: f32,
    hw: f32,
    hh: f32,
    bx: f32,
    by: f32,
    corner_k: f32,
) -> f32 {
    let u = ((x - cx) / hw.max(1.0)).clamp(-1.5, 1.5);
    let v = ((y - cy) / hh.max(1.0)).clamp(-1.5, 1.5);
    let wx = hw + bx * (1.0 - v * v).max(0.0);
    let hy = hh + by * (1.0 - u * u).max(0.0);
    let dx = (x - cx).abs() - wx;
    let dy = (y - cy).abs() - hy;
    let k = corner_k.max(0.5);
    let h = (k - (dx - dy).abs()).max(0.0) / k;
    dx.max(dy) + 0.25 * k * h * h
}

/// Fill an inflated/deflated parabolic rectangle (ZERO border lines) with vertical gradient + 2x2 AA.
fn draw_parabolic_pillow(
    buf: &mut [u32],
    w: i32,
    h: i32,
    r: FRect,
    bx: f32,
    by: f32,
    corner_k: f32,
    col_top: Rgba,
    col_bot: Rgba,
) {
    let pad_x = bx.abs() + 2.5;
    let pad_y = by.abs() + 2.5;
    let ix0 = ((r.x0 - pad_x).floor() as i32).max(0);
    let ix1 = ((r.x1 + pad_x).ceil() as i32).min(w - 1);
    let iy0 = ((r.y0 - pad_y).floor() as i32).max(0);
    let iy1 = ((r.y1 + pad_y).ceil() as i32).min(h - 1);
    let cx = r.cx();
    let cy = r.cy();
    let hw = r.hw();
    let hh = r.hh();
    let inv_h = 1.0 / (r.y1 - r.y0).max(1.0);

    for py in iy0..=iy1 {
        let row_off = (py * w) as usize;
        let grad_t = ((py as f32 + 0.5 - r.y0) * inv_h).clamp(0.0, 1.0);
        let col = col_top.lerp(col_bot, grad_t);
        for px in ix0..=ix1 {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;
            let d0 = parabolic_pillow_sdf(x, y, cx, cy, hw, hh, bx, by, corner_k);
            let cov = if d0 < -1.2 {
                1.0
            } else if d0 > 1.2 {
                0.0
            } else {
                // 2x2 subpixel supersampling on the parabolic edge
                let mut acc = 0.0f32;
                for sy in [-0.25f32, 0.25f32] {
                    for sx in [-0.25f32, 0.25f32] {
                        let ds = parabolic_pillow_sdf(x + sx, y + sy, cx, cy, hw, hh, bx, by, corner_k);
                        acc += (0.5 - ds).clamp(0.0, 1.0);
                    }
                }
                acc * 0.25
            };
            if cov > 0.001 {
                blend_pixel(&mut buf[row_off + px as usize], col, cov);
            }
        }
    }
}

/// Soft translucent parabolic drop-shadow underneath the floating main window.
fn draw_parabolic_shadow(
    buf: &mut [u32],
    w: i32,
    h: i32,
    r: FRect,
    bx: f32,
    by: f32,
    corner_k: f32,
    blur: f32,
    col: Rgba,
) {
    let pad_x = bx.abs() + blur + 2.0;
    let pad_y = by.abs() + blur + 2.0;
    let ix0 = ((r.x0 - pad_x).floor() as i32).max(0);
    let ix1 = ((r.x1 + pad_x).ceil() as i32).min(w - 1);
    let iy0 = ((r.y0 - pad_y).floor() as i32).max(0);
    let iy1 = ((r.y1 + pad_y).ceil() as i32).min(h - 1);
    let cx = r.cx();
    let cy = r.cy();
    let hw = r.hw();
    let hh = r.hh();
    // Skip evaluating shadow inside the opaque body interior (cuts shadow raster cost by ~85%!)
    let inner_x0 = (r.x0 + corner_k + bx.abs() + 2.0).ceil() as i32;
    let inner_x1 = (r.x1 - corner_k - bx.abs() - 2.0).floor() as i32;
    let inner_y0 = (r.y0 + corner_k + by.abs() + 2.0).ceil() as i32;
    let inner_y1 = (r.y1 - corner_k - by.abs() - 2.0).floor() as i32;

    for py in iy0..=iy1 {
        let row_off = (py * w) as usize;
        let in_y_mid = py >= inner_y0 && py <= inner_y1 && inner_x1 > inner_x0;
        let mut px = ix0;
        while px <= ix1 {
            if in_y_mid && px == inner_x0 {
                px = inner_x1 + 1;
                continue;
            }
            let d = parabolic_pillow_sdf(px as f32 + 0.5, py as f32 + 0.5, cx, cy, hw, hh, bx, by, corner_k);
            if d < blur {
                let t = (1.0 - (d.max(0.0) / blur)).clamp(0.0, 1.0);
                // Quadratic parabolic falloff!
                let cov = t * t;
                if cov > 0.002 {
                    blend_pixel(&mut buf[row_off + px as usize], col, cov);
                }
            }
            px += 1;
        }
    }
}

/// Horizontal parabolic progress/meter bar (recessed track + inflated fill, ZERO borders).
fn draw_parabolic_bar(
    buf: &mut [u32],
    w: i32,
    h: i32,
    r: FRect,
    frac: f32,
    track_col: Rgba,
    fill_left: Rgba,
    fill_right: Rgba,
) {
    let hh = r.hh();
    draw_parabolic_pillow(buf, w, h, r, 1.4, 1.1, hh * 1.15, track_col, track_col);
    let f = frac.clamp(0.0, 1.0);
    let fw = (r.x1 - r.x0) * f;
    if fw < 3.0 {
        return;
    }
    let fr = FRect::new(r.x0, r.y0, r.x0 + fw, r.y1);
    let pad = 2.5;
    let ix0 = ((fr.x0 - pad).floor() as i32).max(0);
    let ix1 = ((fr.x1 + pad).ceil() as i32).min(w - 1);
    let iy0 = ((fr.y0 - pad).floor() as i32).max(0);
    let iy1 = ((fr.y1 + pad).ceil() as i32).min(h - 1);
    let cx = fr.cx();
    let cy = fr.cy();
    let fhw = fr.hw();
    let fhh = fr.hh();
    let inv_w = 1.0 / (r.x1 - r.x0).max(1.0);
    let bx = (1.4f32).min(fhw * 0.25);

    for py in iy0..=iy1 {
        let row_off = (py * w) as usize;
        for px in ix0..=ix1 {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;
            let d = parabolic_pillow_sdf(x, y, cx, cy, fhw, fhh, bx, 1.25, fhh * 1.15);
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov > 0.001 {
                let col = fill_left.lerp(fill_right, (x - r.x0) * inv_w);
                blend_pixel(&mut buf[row_off + px as usize], col, cov);
            }
        }
    }
}

/// Parabolic 4-lobe ring gauge (`% KV` or 4-segment `Memory`), sweeping clockwise from 12 o'clock.
/// Uses a subtle parabolic-squircle contour (`R(theta) = r0 * (1 + 0.036 * cos(4*theta))`) so it
/// belongs to the same non-circular parabolic visual family as the window and buttons!
fn draw_parabolic_ring(
    buf: &mut [u32],
    w: i32,
    h: i32,
    cx: f32,
    cy: f32,
    r_mid: f32,
    thick: f32,
    track_col: Rgba,
    slices: &[(f32, Rgba)],
) {
    let half_t = thick * 0.5;
    let r_max = r_mid * 1.045 + half_t + 2.0;
    let ix0 = ((cx - r_max).floor() as i32).max(0);
    let ix1 = ((cx + r_max).ceil() as i32).min(w - 1);
    let iy0 = ((cy - r_max).floor() as i32).max(0);
    let iy1 = ((cy + r_max).ceil() as i32).min(h - 1);
    let two_pi = std::f32::consts::TAU;
    let half_pi = std::f32::consts::FRAC_PI_2;

    // Precompute cumulative normalized [0..1] slice ranges
    let mut ranges: [(f32, f32, Rgba); 6] = [(0.0, 0.0, track_col); 6];
    let mut n_r = 0usize;
    let mut cur = 0.0f32;
    for &(frac, col) in slices.iter().take(6) {
        let f = frac.clamp(0.0, 1.0 - cur);
        if f > 0.001 {
            ranges[n_r] = (cur, cur + f, col);
            n_r += 1;
            cur += f;
        }
    }

    for py in iy0..=iy1 {
        let row_off = (py * w) as usize;
        for px in ix0..=ix1 {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;
            let dx = x - cx;
            let dy = y - cy;
            let r_approx = (dx * dx + dy * dy).sqrt();
            if r_approx < r_mid * 0.90 - half_t - 2.0 || r_approx > r_mid * 1.08 + half_t + 2.0 {
                continue;
            }
            // 2x2 subpixel AA on ring contour & slice boundaries
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut acc_a = 0.0f32;
            for sy in [-0.25f32, 0.25f32] {
                for sx in [-0.25f32, 0.25f32] {
                    let rx = dx + sx;
                    let ry = dy + sy;
                    let dist = (rx * rx + ry * ry).sqrt().max(1e-4);
                    let ang = ry.atan2(rx); // -pi..pi
                    let r_target = r_mid * (1.0 + 0.036 * (4.0 * ang).cos());
                    let sd = (dist - r_target).abs() - half_t;
                    let cov = (0.5 - sd).clamp(0.0, 1.0);
                    if cov <= 0.001 {
                        continue;
                    }
                    // Clockwise normalized angle starting at 12 o'clock (-pi/2)
                    let mut norm = (ang + half_pi) / two_pi;
                    if norm < 0.0 {
                        norm += 1.0;
                    }
                    let mut c = track_col;
                    for i in 0..n_r {
                        let (s0, s1, sc) = ranges[i];
                        if norm >= s0 && norm <= s1 {
                            c = sc;
                            break;
                        }
                    }
                    let a = c.a * cov;
                    acc_r += c.r * a;
                    acc_g += c.g * a;
                    acc_b += c.b * a;
                    acc_a += a;
                }
            }
            if acc_a > 0.002 {
                let sa = (acc_a * 0.25).clamp(0.0, 1.0);
                let col = Rgba {
                    r: (acc_r / acc_a).clamp(0.0, 1.0),
                    g: (acc_g / acc_a).clamp(0.0, 1.0),
                    b: (acc_b / acc_a).clamp(0.0, 1.0),
                    a: 1.0,
                };
                blend_pixel(&mut buf[row_off + px as usize], col, sa);
            }
        }
    }
}

/// Draw an antialiased parabolic-capsule line segment (for `-`, `+`, and `x` glyphs!).
fn draw_parabolic_stroke(
    buf: &mut [u32],
    w: i32,
    h: i32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    col: Rgba,
) {
    let min_x = (x0.min(x1) - radius - 2.0).floor() as i32;
    let max_x = (x0.max(x1) + radius + 2.0).ceil() as i32;
    let min_y = (y0.min(y1) - radius - 2.0).floor() as i32;
    let max_y = (y0.max(y1) + radius + 2.0).ceil() as i32;
    let vx = x1 - x0;
    let vy = y1 - y0;
    let len2 = (vx * vx + vy * vy).max(1e-4);

    for py in min_y.max(0)..=max_y.min(h - 1) {
        let row_off = (py * w) as usize;
        for px in min_x.max(0)..=max_x.min(w - 1) {
            let x = px as f32 + 0.5;
            let y = py as f32 + 0.5;
            let t = (((x - x0) * vx + (y - y0) * vy) / len2).clamp(0.0, 1.0);
            // Parabolic taper: slightly plump in the middle!
            let r_local = radius * (1.0 + 0.22 * (1.0 - (2.0 * t - 1.0).powi(2)));
            let dx = x - (x0 + vx * t);
            let dy = y - (y0 + vy * t);
            let d = (dx * dx + dy * dy).sqrt() - r_local;
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov > 0.001 {
                blend_pixel(&mut buf[row_off + px as usize], col, cov);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Clean Offscreen Antialiased Font Compositor (Zero Alpha-Channel Bugs!)
// -----------------------------------------------------------------------------
struct TextSurface {
    hdc: HDC,
    hbmp: HBITMAP,
    bits: *mut u32,
    w: i32,
    h: i32,
    font_title: HFONT,
    font_big: HFONT,
    font_med: HFONT,
    font_small: HFONT,
}

impl TextSurface {
    unsafe fn new(w: i32, h: i32) -> Self {
        let scr = GetDC(std::ptr::null_mut());
        let hdc = CreateCompatibleDC(scr);
        ReleaseDC(std::ptr::null_mut(), scr);

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed()],
        };
        let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hbmp = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &mut bits_ptr, std::ptr::null_mut(), 0);
        SelectObject(hdc, hbmp);
        SetBkMode(hdc, TRANSPARENT as i32);
        SetTextColor(hdc, 0x00FFFFFF);

        let face = to_wide("Segoe UI");
        let mk_font = |height: i32, weight: i32| -> HFONT {
            CreateFontW(
                -height,
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET as u32,
                OUT_DEFAULT_PRECIS as u32,
                CLIP_DEFAULT_PRECIS as u32,
                ANTIALIASED_QUALITY as u32,
                (DEFAULT_PITCH | FF_SWISS) as u32,
                face.as_ptr(),
            )
        };
        Self {
            hdc,
            hbmp,
            bits: bits_ptr as *mut u32,
            w,
            h,
            font_title: mk_font(14, 600),
            font_big: mk_font(17, 700),
            font_med: mk_font(13, 600),
            font_small: mk_font(11, 400),
        }
    }

    unsafe fn draw_text(
        &self,
        dst: &mut [u32],
        dst_w: i32,
        dst_h: i32,
        text: &str,
        r: FRect,
        font: HFONT,
        align: u32,
        col: Rgba,
    ) {
        let x0 = (r.x0.floor() as i32).max(0).min(self.w - 1);
        let y0 = (r.y0.floor() as i32).max(0).min(self.h - 1);
        let x1 = (r.x1.ceil() as i32).max(x0 + 1).min(self.w);
        let y1 = (r.y1.ceil() as i32).max(y0 + 1).min(self.h);

        // Clear only the glyph bounding box to opaque black
        let scratch = std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize);
        for py in y0..y1 {
            let row = (py * self.w) as usize;
            for px in x0..x1 {
                scratch[row + px as usize] = 0;
            }
        }

        SelectObject(self.hdc, font);
        let wide: Vec<u16> = OsStr::new(text).encode_wide().collect();
        let mut rc = RECT { left: x0, top: y0, right: x1, bottom: y1 };
        DrawTextW(
            self.hdc,
            wide.as_ptr(),
            wide.len() as i32,
            &mut rc,
            align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX,
        );

        let cy1 = y1.min(dst_h);
        let cx1 = x1.min(dst_w);
        for py in y0..cy1 {
            let s_row = (py * self.w) as usize;
            let d_row = (py * dst_w) as usize;
            for px in x0..cx1 {
                let p = scratch[s_row + px as usize];
                let cov_u8 = (p & 0xFF).max((p >> 8) & 0xFF).max((p >> 16) & 0xFF);
                if cov_u8 > 0 {
                    blend_pixel(&mut dst[d_row + px as usize], col, cov_u8 as f32 / 255.0);
                }
            }
        }
    }
}

impl Drop for TextSurface {
    fn drop(&mut self) {
        unsafe {
            DeleteObject(self.font_title);
            DeleteObject(self.font_big);
            DeleteObject(self.font_med);
            DeleteObject(self.font_small);
            DeleteObject(self.hbmp);
            DeleteDC(self.hdc);
        }
    }
}

// -----------------------------------------------------------------------------
// HUD Window State & Interactive Hit Testing
// -----------------------------------------------------------------------------
#[derive(Clone, Copy, PartialEq, Eq)]
enum HitTarget {
    None,
    Body,
    BtnMin,
    BtnClose,
    BtnSave,
    BtnWebUi,
    BtnCaetToggle,
    BtnCaetAttach,
    BtnCaetZero,
    SliderCaet(usize),
}

struct HudState {
    hwnd: HWND,
    host: String,
    port: u16,
    visible: bool,
    minimized: bool,
    caet_expanded: bool,
    data: HudData,

    // Local interactive C.A.E.T. slider state (optimistically updated on drag, synced when idle!)
    caet_loaded: bool,
    caet_pending: bool,
    caet_vals: [f32; 4], // [C, A, E, T] in [-1.5, +1.5]
    drag_slider: Option<usize>,
    last_local_caet_edit: Option<Instant>,

    // Canvas DIB for UpdateLayeredWindow (reused across frames, zero allocs!)
    hdc_mem: HDC,
    hbmp: HBITMAP,
    bits: *mut u32,
    text: TextSurface,
    // Pre-rendered static inner content (wells + 2x2 AA rings + bars + text), rebuilt only on data/mode change!
    cached_inner: Vec<u32>,
    inner_dirty: bool,

    // Springs (+1.0 inflated resting <-> -1.0 deflated concave pressed/grabbed!)
    sp_body: Spring,
    sp_min: Spring,
    sp_close: Spring,
    sp_save: Spring,
    sp_webui: Spring,
    sp_caet_toggle: Spring,
    sp_caet_attach: Spring,
    sp_caet_zero: Spring,
    anim_active: bool,

    hover: HitTarget,
    pressed: HitTarget,
    dragging: bool,
    drag_start_cursor: POINT,
    drag_start_win: POINT,
    last_win_pos: POINT,
}

impl HudState {
    fn cur_size(&self) -> (i32, i32) {
        if self.minimized {
            (HUD_W_MINI, HUD_H_MINI)
        } else if self.caet_expanded {
            (HUD_W_FULL, HUD_H_EXPANDED)
        } else {
            (HUD_W_FULL, HUD_H_FULL)
        }
    }

    fn slider_track_rect(idx: usize) -> FRect {
        let ry = 382.0 + (idx as f32) * 27.0 + 11.0;
        FRect::new(104.0, ry - 4.0, 240.0, ry + 4.0)
    }

    fn slider_hit_rect(idx: usize) -> FRect {
        let ry = 382.0 + (idx as f32) * 27.0 + 11.0;
        FRect::new(98.0, ry - 11.0, 246.0, ry + 11.0)
    }

    fn caet_rects(&self) -> (FRect, FRect, FRect, FRect) {
        let b_toggle = FRect::new(26.0, 312.0, 290.0, 336.0);
        let drawer_well = FRect::new(24.0, 344.0, 292.0, 490.0);
        let b_attach = FRect::new(34.0, 351.0, 122.0, 373.0);
        let b_zero = FRect::new(131.0, 351.0, 185.0, 373.0);
        (b_toggle, drawer_well, b_attach, b_zero)
    }

    fn rects(&self) -> (FRect, FRect, FRect, FRect, FRect) {
        if self.minimized {
            let body = FRect::new(10.0, 9.0, (HUD_W_MINI - 10) as f32, (HUD_H_MINI - 11) as f32);
            let b_min = FRect::new(182.0, 14.0, 206.0, 36.0);
            let b_cls = FRect::new(214.0, 14.0, 238.0, 36.0);
            let empty = FRect::new(-10.0, -10.0, -10.0, -10.0);
            (body, b_min, b_cls, empty, empty)
        } else {
            let (_, cur_h) = self.cur_size();
            let body = FRect::new(14.0, 12.0, (HUD_W_FULL - 14) as f32, (cur_h - 16) as f32);
            let b_min = FRect::new(225.0, 22.0, 253.0, 45.0);
            let b_cls = FRect::new(262.0, 22.0, 290.0, 45.0);
            let b_save = FRect::new(26.0, 274.0, 151.0, 302.0);
            let b_web = FRect::new(165.0, 274.0, 290.0, 302.0);
            (body, b_min, b_cls, b_save, b_web)
        }
    }

    fn hit_test(&self, x: f32, y: f32) -> HitTarget {
        let (body, b_min, b_cls, b_save, b_web) = self.rects();
        let (b_toggle, _, b_attach, b_zero) = self.caet_rects();
        if b_cls.contains(x, y) {
            HitTarget::BtnClose
        } else if b_min.contains(x, y) {
            HitTarget::BtnMin
        } else if !self.minimized && b_save.contains(x, y) {
            HitTarget::BtnSave
        } else if !self.minimized && b_web.contains(x, y) {
            HitTarget::BtnWebUi
        } else if !self.minimized && b_toggle.contains(x, y) {
            HitTarget::BtnCaetToggle
        } else if !self.minimized && self.caet_expanded && b_attach.contains(x, y) {
            HitTarget::BtnCaetAttach
        } else if !self.minimized && self.caet_expanded && b_zero.contains(x, y) {
            HitTarget::BtnCaetZero
        } else if !self.minimized && self.caet_expanded {
            for i in 0..4 {
                if Self::slider_hit_rect(i).contains(x, y) {
                    return HitTarget::SliderCaet(i);
                }
            }
            if body.contains(x, y) { HitTarget::Body } else { HitTarget::None }
        } else if body.contains(x, y) {
            HitTarget::Body
        } else {
            HitTarget::None
        }
    }

    fn set_slider_from_x(&mut self, idx: usize, x: f32) -> bool {
        let tr = Self::slider_track_rect(idx);
        let t = ((x - tr.x0) / (tr.x1 - tr.x0).max(1.0)).clamp(0.0, 1.0);
        let raw = CAET_SLIDER_MIN + t * (CAET_SLIDER_MAX - CAET_SLIDER_MIN);
        // Quantize to crisp 0.05 steps with gentle snap-to-zero within +-0.04
        let q = if raw.abs() < 0.04 {
            0.0
        } else {
            (raw * 20.0).round() / 20.0
        };
        if (self.caet_vals[idx] - q).abs() > 1e-4 {
            self.caet_vals[idx] = q;
            true
        } else {
            false
        }
    }

    fn queue_caet_knobs_to_server(&mut self) {
        if !self.data.online || !self.caet_loaded {
            return;
        }
        self.caet_pending = true;
        self.last_local_caet_edit = Some(Instant::now());
        let body = format!(
            "{{\"alpha_c\":{:.2},\"alpha_a\":{:.2},\"alpha_e\":{:.2},\"alpha_t\":{:.2}}}",
            self.caet_vals[0], self.caet_vals[1], self.caet_vals[2], self.caet_vals[3]
        );
        post_caet_queue_async(self.host.clone(), self.port, body);
    }

    fn ensure_anim(&mut self) {
        if !self.anim_active {
            self.anim_active = true;
            unsafe {
                SetTimer(self.hwnd, TIMER_HUD_ANIM, ANIM_MS, None);
            }
        }
    }

    fn update_spring_targets(&mut self) {
        self.sp_body.target = if self.dragging { -1.0 } else { 1.0 };
        self.sp_min.target = if self.pressed == HitTarget::BtnMin { -1.0 } else { 1.0 };
        self.sp_close.target = if self.pressed == HitTarget::BtnClose { -1.0 } else { 1.0 };
        self.sp_save.target = if self.pressed == HitTarget::BtnSave { -1.0 } else { 1.0 };
        self.sp_webui.target = if self.pressed == HitTarget::BtnWebUi { -1.0 } else { 1.0 };
        self.sp_caet_toggle.target = if self.pressed == HitTarget::BtnCaetToggle { -1.0 } else { 1.0 };
        self.sp_caet_attach.target = if self.pressed == HitTarget::BtnCaetAttach { -1.0 } else { 1.0 };
        self.sp_caet_zero.target = if self.pressed == HitTarget::BtnCaetZero { -1.0 } else { 1.0 };
        self.ensure_anim();
    }

    fn step_anim(&mut self) {
        let dt = ANIM_MS as f32 * 0.001;
        let mut moving = false;
        moving |= self.sp_body.step(dt);
        moving |= self.sp_min.step(dt);
        moving |= self.sp_close.step(dt);
        moving |= self.sp_save.step(dt);
        moving |= self.sp_webui.step(dt);
        moving |= self.sp_caet_toggle.step(dt);
        moving |= self.sp_caet_attach.step(dt);
        moving |= self.sp_caet_zero.step(dt);
        self.render();
        if !moving {
            self.anim_active = false;
            unsafe {
                KillTimer(self.hwnd, TIMER_HUD_ANIM);
            }
        }
    }

    fn sync_from_shared(&mut self) {
        if !self.visible {
            return;
        }
        if let Some(sh) = HUD_SHARED.get() {
            if let Ok(d) = sh.latest_data.lock() {
                if *d != self.data {
                    self.data = d.clone();
                    self.inner_dirty = true;
                    // Sync C.A.E.T. state from server only when user is not actively dragging a slider
                    // and the brief post-edit grace window has elapsed!
                    let in_grace = self
                        .last_local_caet_edit
                        .map_or(false, |t| t.elapsed() < Duration::from_millis(1200));
                    if self.drag_slider.is_none() && !in_grace {
                        self.caet_loaded = self.data.caet_loaded;
                        self.caet_pending = self.data.caet_pending;
                        if self.caet_loaded {
                            self.caet_vals = [self.data.caet_c, self.data.caet_a, self.data.caet_e, self.data.caet_t];
                        } else {
                            self.caet_vals = [0.0; 4];
                        }
                    } else if self.drag_slider.is_none() && !self.data.caet_pending {
                        // Server confirmed application of our queued change!
                        self.caet_pending = false;
                    }
                    // Never interrupt an active drag with a full redraw; redraw right on mouse-up!
                    if !self.dragging && self.drag_slider.is_none() {
                        self.render();
                    }
                }
            }
        }
    }

    fn rebuild_inner_cache(&mut self) {
        let full_w = HUD_W_FULL;
        let full_h = HUD_H_EXPANDED;
        let total = (full_w * full_h) as usize;
        if self.cached_inner.len() != total {
            self.cached_inner.resize(total, 0);
        } else {
            self.cached_inner.fill(0);
        }
        let buf = &mut self.cached_inner;

        let col_well_t = Rgba::new(37, 30, 74, 232);
        let col_well_b = Rgba::new(29, 23, 60, 236);
        let col_track = Rgba::new(21, 17, 46, 255);
        let col_txt_hi = Rgba::new(236, 232, 255, 255);
        let col_txt_mid = Rgba::new(186, 178, 224, 255);
        let col_txt_dim = Rgba::new(136, 128, 178, 255);

        let col_action_dot = if self.data.gpu_lost {
            Rgba::new(240, 92, 118, 255)
        } else if !self.data.online {
            Rgba::new(124, 118, 166, 255)
        } else {
            match self.data.phase_id {
                1 => Rgba::new(244, 182, 104, 255), // Changing session...
                2 => Rgba::new(104, 198, 255, 255), // Prefetching...
                3 => Rgba::new(192, 124, 255, 255), // Generating...
                4 => Rgba::new(112, 224, 198, 255), // Backing up...
                _ => Rgba::new(146, 136, 214, 255), // Idle
            }
        };

        if self.minimized {
            draw_parabolic_pillow(
                buf,
                full_w,
                full_h,
                FRect::new(22.0, 21.0, 30.0, 29.0),
                1.4,
                1.4,
                3.8,
                col_action_dot,
                col_action_dot,
            );
            let mini_txt = if !self.data.online {
                self.data.phase.clone()
            } else if self.data.phase_id == 2 && self.data.prefill_total > 0 {
                let pct = (self.data.prefill_done as f32 / self.data.prefill_total as f32 * 100.0).min(100.0);
                format!("Prefetch {:.0}%", pct)
            } else if self.data.phase_id == 3 && self.data.decode_tps > 0.1 {
                format!("Gen {:.1} tok/s", self.data.decode_tps)
            } else if self.data.decode_tps > 0.1 {
                format!("{} · {:.1} t/s", self.data.phase, self.data.decode_tps)
            } else {
                self.data.phase.clone()
            };
            unsafe {
                self.text.draw_text(
                    buf,
                    full_w,
                    full_h,
                    &mini_txt,
                    FRect::new(36.0, 12.0, 182.0, 38.0),
                    self.text.font_title,
                    DT_LEFT,
                    col_txt_hi,
                );
            }
        } else {
            // 1. Header: Parabolic action status dot + Action label
            draw_parabolic_pillow(
                buf,
                full_w,
                full_h,
                FRect::new(28.0, 29.0, 37.0, 38.0),
                1.6,
                1.6,
                4.2,
                col_action_dot,
                col_action_dot,
            );
            unsafe {
                self.text.draw_text(
                    buf,
                    full_w,
                    full_h,
                    &self.data.phase,
                    FRect::new(45.0, 22.0, 224.0, 45.0),
                    self.text.font_title,
                    DT_LEFT,
                    col_txt_hi,
                );
            }

            // 2. Two [% circles] Wells (borderless recessed parabolic tiles!)
            let w_kv = FRect::new(24.0, 54.0, 155.0, 174.0);
            let w_mem = FRect::new(161.0, 54.0, 292.0, 174.0);
            draw_parabolic_pillow(buf, full_w, full_h, w_kv, 2.0, 2.0, 11.0, col_well_t, col_well_b);
            draw_parabolic_pillow(buf, full_w, full_h, w_mem, 2.0, 2.0, 11.0, col_well_t, col_well_b);

            // 2A. % KV Cache (kv_pos / 1M)
            let kv_frac = (self.data.kv_pos as f32 / self.data.max_seq_len.max(1) as f32).clamp(0.0, 1.0);
            let kv_pct = kv_frac * 100.0;
            draw_parabolic_ring(
                buf,
                full_w,
                full_h,
                89.5,
                104.0,
                30.0,
                8.5,
                col_track,
                &[(kv_frac, Rgba::new(124, 156, 255, 255))],
            );
            let kv_pct_str = if kv_pct < 9.95 && kv_pct > 0.0 {
                format!("{:.1}%", kv_pct)
            } else {
                format!("{:.0}%", kv_pct)
            };
            let kv_sub = if self.data.kv_pos >= 1000 {
                format!("{:.1}K / 1M", self.data.kv_pos as f32 / 1000.0)
            } else {
                format!("{} / 1M", self.data.kv_pos)
            };
            unsafe {
                self.text.draw_text(buf, full_w, full_h, &kv_pct_str, FRect::new(52.0, 88.0, 127.0, 110.0), self.text.font_big, DT_CENTER, col_txt_hi);
                self.text.draw_text(buf, full_w, full_h, "KV", FRect::new(52.0, 108.0, 127.0, 122.0), self.text.font_small, DT_CENTER, col_txt_dim);
                self.text.draw_text(buf, full_w, full_h, &kv_sub, FRect::new(28.0, 150.0, 151.0, 168.0), self.text.font_small, DT_CENTER, col_txt_mid);
            }

            // 2B. Memory (4-segment System RAM: Fixed min cache | Dynamic cache | System RAM | Free)
            let tot = self.data.sys_total_mb.max(1) as f32;
            let avail = (self.data.sys_avail_mb as f32).min(tot);
            let sys_used = (tot - avail).max(0.0);
            let cache_used = if self.data.online {
                (self.data.ram_cache_used_mb as f32).min(sys_used)
            } else {
                0.0
            };
            let fixed_min = if self.data.online {
                (self.data.ram_min_mb as f32).min(cache_used)
            } else {
                0.0
            };
            let dyn_extra = (cache_used - fixed_min).max(0.0);
            let other_sys = (sys_used - cache_used).max(0.0);

            let c_fixed = Rgba::new(156, 106, 255, 255); // Vivid violet: Fixed min cache
            let c_dyn = Rgba::new(218, 134, 255, 255);   // Bright orchid: Dynamic cache
            let c_sys = Rgba::new(92, 124, 206, 255);    // Periwinkle slate: Other System RAM
            draw_parabolic_ring(
                buf,
                full_w,
                full_h,
                226.5,
                100.0,
                30.0,
                8.5,
                col_track,
                &[
                    (fixed_min / tot, c_fixed),
                    (dyn_extra / tot, c_dyn),
                    (other_sys / tot, c_sys),
                ],
            );
            let used_pct = (sys_used / tot * 100.0).clamp(0.0, 100.0);
            let mem_pct_str = format!("{:.0}%", used_pct);
            unsafe {
                self.text.draw_text(buf, full_w, full_h, &mem_pct_str, FRect::new(189.0, 84.0, 264.0, 106.0), self.text.font_big, DT_CENTER, col_txt_hi);
                self.text.draw_text(buf, full_w, full_h, "RAM", FRect::new(189.0, 104.0, 264.0, 118.0), self.text.font_small, DT_CENTER, col_txt_dim);
            }
            // Compact 4-color legend underneath the Memory ring (Min / Dyn / Sys / Free)
            let legend = [
                (165.0f32, 143.0f32, c_fixed, "Min"),
                (196.0f32, 143.0f32, c_dyn, "Dyn"),
                (227.0f32, 143.0f32, c_sys, "Sys"),
                (257.0f32, 143.0f32, col_track, "Free"),
            ];
            for (lx, ly, lc, lbl) in legend {
                draw_parabolic_pillow(buf, full_w, full_h, FRect::new(lx, ly + 4.0, lx + 5.5, ly + 9.5), 0.9, 0.9, 2.2, lc, lc);
                unsafe {
                    self.text.draw_text(buf, full_w, full_h, lbl, FRect::new(lx + 7.0, ly, lx + 35.0, ly + 14.0), self.text.font_small, DT_LEFT, col_txt_dim);
                }
            }
            let free_str = format!("{:.1}G free / {:.0}G", avail / 1024.0, tot / 1024.0);
            unsafe {
                self.text.draw_text(buf, full_w, full_h, &free_str, FRect::new(165.0, 158.0, 289.0, 172.0), self.text.font_small, DT_CENTER, col_txt_mid);
            }

            // 3. Three [Bars] Well (Prefill speed, Decode speed, Prefill status %)
            let w_bars = FRect::new(24.0, 181.0, 292.0, 266.0);
            draw_parabolic_pillow(buf, full_w, full_h, w_bars, 2.2, 2.0, 11.0, col_well_t, col_well_b);

            let pf_frac = (self.data.prefill_tps / 600.0).clamp(0.0, 1.0);
            let dec_frac = (self.data.decode_tps / 60.0).clamp(0.0, 1.0);
            let pf_pct_frac = if self.data.prefill_total > 0 {
                (self.data.prefill_done as f32 / self.data.prefill_total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let pf_val = if self.data.prefill_tps > 0.1 {
                format!("{:.0} tok/s", self.data.prefill_tps)
            } else {
                "—".to_string()
            };
            let dec_val = if self.data.decode_tps > 0.1 {
                format!("{:.1} tok/s", self.data.decode_tps)
            } else {
                "—".to_string()
            };
            let st_val = if self.data.prefill_total > 0 {
                format!("{:.0}%", pf_pct_frac * 100.0)
            } else {
                "0%".to_string()
            };

            unsafe {
                self.text.draw_text(buf, full_w, full_h, "Prefill speed", FRect::new(34.0, 186.0, 160.0, 200.0), self.text.font_small, DT_LEFT, col_txt_mid);
                self.text.draw_text(buf, full_w, full_h, &pf_val, FRect::new(165.0, 186.0, 282.0, 200.0), self.text.font_small, DT_RIGHT, col_txt_hi);

                self.text.draw_text(buf, full_w, full_h, "Decode speed", FRect::new(34.0, 213.0, 160.0, 227.0), self.text.font_small, DT_LEFT, col_txt_mid);
                self.text.draw_text(buf, full_w, full_h, &dec_val, FRect::new(165.0, 213.0, 282.0, 227.0), self.text.font_small, DT_RIGHT, col_txt_hi);

                self.text.draw_text(buf, full_w, full_h, "Prefill status", FRect::new(34.0, 240.0, 160.0, 254.0), self.text.font_small, DT_LEFT, col_txt_mid);
                self.text.draw_text(buf, full_w, full_h, &st_val, FRect::new(165.0, 240.0, 282.0, 254.0), self.text.font_small, DT_RIGHT, col_txt_hi);
            }

            draw_parabolic_bar(
                buf, full_w, full_h,
                FRect::new(34.0, 202.0, 282.0, 209.0),
                pf_frac,
                col_track,
                Rgba::new(112, 98, 245, 255),
                Rgba::new(166, 134, 255, 255),
            );
            draw_parabolic_bar(
                buf, full_w, full_h,
                FRect::new(34.0, 229.0, 282.0, 236.0),
                dec_frac,
                col_track,
                Rgba::new(158, 108, 255, 255),
                Rgba::new(224, 148, 255, 255),
            );
            draw_parabolic_bar(
                buf, full_w, full_h,
                FRect::new(34.0, 255.0, 282.0, 262.0),
                pf_pct_frac,
                col_track,
                Rgba::new(82, 144, 236, 255),
                Rgba::new(124, 212, 255, 255),
            );
        }
    }

    fn render(&mut self) {
        if !self.visible {
            return;
        }
        if self.inner_dirty && (!self.dragging || self.cached_inner.is_empty()) {
            self.rebuild_inner_cache();
            self.inner_dirty = false;
        }

        let (w, h) = self.cur_size();
        let full_w = HUD_W_FULL;
        let full_h = HUD_H_EXPANDED;
        let buf = unsafe { std::slice::from_raw_parts_mut(self.bits, (full_w * full_h) as usize) };
        // Clear active region to transparent
        for py in 0..h {
            let row = (py * full_w) as usize;
            buf[row..row + w as usize].fill(0);
        }

        // Color Palette: Midnight Navy-Purple (ZERO border lines anywhere!)
        let col_bg_top = Rgba::new(28, 22, 56, 245);
        let col_bg_bot = Rgba::new(17, 13, 38, 248);
        let col_shadow = Rgba::new(5, 3, 14, 108);
        let col_txt_hi = Rgba::new(236, 232, 255, 255);

        let (body, b_min, b_cls, b_save, b_web) = self.rects();

        // Main window subtle parabolic bulge (inflated +4.0px at rest, concave -4.6px when grabbed!)
        let body_bx = if self.sp_body.pos >= 0.0 {
            self.sp_body.pos * 4.2
        } else {
            self.sp_body.pos * 5.2
        };
        let body_by = if self.sp_body.pos >= 0.0 {
            self.sp_body.pos * 3.8
        } else {
            self.sp_body.pos * 4.8
        };
        let body_ck = if self.minimized { 11.0 } else { 16.0 };

        // Soft drop shadow shifted slightly downward
        let sh_r = FRect::new(body.x0, body.y0 + 3.0, body.x1, body.y1 + 3.0);
        draw_parabolic_shadow(buf, full_w, full_h, sh_r, body_bx, body_by, body_ck, 9.0, col_shadow);
        // Main inflated navy-purple body
        draw_parabolic_pillow(buf, full_w, full_h, body, body_bx, body_by, body_ck, col_bg_top, col_bg_bot);

        // Composite pre-rendered wells, rings, bars & text in ~0.05 ms!
        if !self.cached_inner.is_empty() {
            blit_premul_over(buf, &self.cached_inner, full_w, w, h);
        }

        // Top buttons: Minimize & Close (inflated square-pillows that deflate concave on press!)
        let draw_btn = |buf: &mut [u32],
                        rect: FRect,
                        sp: f32,
                        hovered: bool,
                        t_norm: Rgba,
                        b_norm: Rgba,
                        t_hov: Rgba,
                        b_hov: Rgba,
                        bulge_x: f32,
                        bulge_y: f32,
                        corner_k: f32| {
            let bx = sp * bulge_x;
            let by = sp * bulge_y;
            let (ct, cb) = if hovered { (t_hov, b_hov) } else { (t_norm, b_norm) };
            // Slightly darken bottom when deflated to sell the "pushed-in cushion" illusion!
            let dim = if sp < 0.0 { (-sp).min(1.0) * 0.16 } else { 0.0 };
            let ct = ct.lerp(Rgba::new(12, 9, 26, 255), dim);
            let cb = cb.lerp(Rgba::new(12, 9, 26, 255), dim);
            draw_parabolic_pillow(buf, full_w, full_h, rect, bx, by, corner_k, ct, cb);
        };

        draw_btn(
            buf,
            b_min,
            self.sp_min.pos,
            self.hover == HitTarget::BtnMin,
            Rgba::new(56, 46, 108, 255),
            Rgba::new(43, 35, 86, 255),
            Rgba::new(74, 62, 138, 255),
            Rgba::new(56, 46, 110, 255),
            2.4,
            2.4,
            5.0,
        );
        draw_btn(
            buf,
            b_cls,
            self.sp_close.pos,
            self.hover == HitTarget::BtnClose,
            Rgba::new(78, 42, 96, 255),
            Rgba::new(58, 30, 74, 255),
            Rgba::new(112, 54, 122, 255),
            Rgba::new(84, 38, 96, 255),
            2.4,
            2.4,
            5.0,
        );

        // Minimize (`-` or `+`) and Close (`x`) parabolic glyphs
        let glyph_col = Rgba::new(228, 222, 252, 245);
        let mcx = b_min.cx();
        let mcy = b_min.cy();
        draw_parabolic_stroke(buf, full_w, full_h, mcx - 4.2, mcy, mcx + 4.2, mcy, 1.05, glyph_col);
        if self.minimized {
            draw_parabolic_stroke(buf, full_w, full_h, mcx, mcy - 4.2, mcx, mcy + 4.2, 1.05, glyph_col);
        }
        let ccx = b_cls.cx();
        let ccy = b_cls.cy();
        draw_parabolic_stroke(buf, full_w, full_h, ccx - 3.6, ccy - 3.6, ccx + 3.6, ccy + 3.6, 1.05, glyph_col);
        draw_parabolic_stroke(buf, full_w, full_h, ccx + 3.6, ccy - 3.6, ccx - 3.6, ccy + 3.6, 1.05, glyph_col);

        if !self.minimized {
            // 4. Bottom Action Buttons: Save KV & Open Web UI (noticeably inflated parabolic cushions!)
            draw_btn(
                buf,
                b_save,
                self.sp_save.pos,
                self.hover == HitTarget::BtnSave,
                Rgba::new(66, 50, 128, 255),
                Rgba::new(48, 36, 98, 255),
                Rgba::new(88, 68, 162, 255),
                Rgba::new(64, 48, 126, 255),
                3.2,
                4.2,
                6.5,
            );
            draw_btn(
                buf,
                b_web,
                self.sp_webui.pos,
                self.hover == HitTarget::BtnWebUi,
                Rgba::new(50, 58, 128, 255),
                Rgba::new(36, 42, 98, 255),
                Rgba::new(68, 78, 162, 255),
                Rgba::new(50, 58, 126, 255),
                3.2,
                4.2,
                6.5,
            );
            let save_dy = if self.sp_save.pos < 0.0 { 1.0 } else { 0.0 };
            let web_dy = if self.sp_webui.pos < 0.0 { 1.0 } else { 0.0 };
            unsafe {
                self.text.draw_text(
                    buf, full_w, full_h, "Save KV",
                    FRect::new(b_save.x0, b_save.y0 + save_dy, b_save.x1, b_save.y1 + save_dy),
                    self.text.font_med, DT_CENTER, col_txt_hi,
                );
                self.text.draw_text(
                    buf, full_w, full_h, "Open Web UI",
                    FRect::new(b_web.x0, b_web.y0 + web_dy, b_web.x1, b_web.y1 + web_dy),
                    self.text.font_med, DT_CENTER, col_txt_hi,
                );
            }

            // 5. Optional Expandable C.A.E.T. Drawer Toggle Pill
            let (b_toggle, drawer_well, b_attach, b_zero) = self.caet_rects();
            let col_txt_mid = Rgba::new(186, 178, 224, 255);
            let col_txt_dim = Rgba::new(136, 128, 178, 255);
            let col_track = Rgba::new(21, 17, 46, 255);
            draw_btn(
                buf,
                b_toggle,
                self.sp_caet_toggle.pos,
                self.hover == HitTarget::BtnCaetToggle,
                Rgba::new(42, 34, 86, 240),
                Rgba::new(32, 25, 68, 244),
                Rgba::new(56, 46, 112, 250),
                Rgba::new(42, 34, 88, 250),
                2.2,
                2.2,
                6.0,
            );
            let caet_dot_col = if self.caet_pending {
                Rgba::new(244, 182, 104, 255) // Amber: queued for next gen
            } else if self.caet_loaded {
                Rgba::new(130, 226, 198, 255) // Mint: attached & live
            } else {
                Rgba::new(112, 104, 152, 255) // Dim: detached (0 MB)
            };
            draw_parabolic_pillow(
                buf, full_w, full_h,
                FRect::new(34.0, 320.5, 41.0, 327.5),
                1.2, 1.2, 3.2, caet_dot_col, caet_dot_col,
            );
            let state_badge = if self.caet_pending {
                if self.caet_expanded { "QUEUED  \u{25B4}" } else { "QUEUED  \u{25BE}" }
            } else if self.caet_loaded {
                if self.caet_expanded { "LIVE  \u{25B4}" } else { "LIVE  \u{25BE}" }
            } else if self.caet_expanded {
                "OFF  \u{25B4}"
            } else {
                "OFF  \u{25BE}"
            };
            unsafe {
                self.text.draw_text(
                    buf, full_w, full_h, "C.A.E.T. Steering",
                    FRect::new(47.0, 312.0, 195.0, 336.0),
                    self.text.font_small, DT_LEFT, col_txt_hi,
                );
                self.text.draw_text(
                    buf, full_w, full_h, state_badge,
                    FRect::new(195.0, 312.0, 282.0, 336.0),
                    self.text.font_small, DT_RIGHT,
                    if self.caet_loaded || self.caet_pending { caet_dot_col } else { col_txt_dim },
                );
            }

            // 6. Expanded C.A.E.T. Controls Drawer (recessed parabolic well + Attach/Detach + 4 sliders!)
            if self.caet_expanded {
                let col_well_t = Rgba::new(37, 30, 74, 232);
                let col_well_b = Rgba::new(29, 23, 60, 236);
                draw_parabolic_pillow(buf, full_w, full_h, drawer_well, 2.2, 2.0, 11.0, col_well_t, col_well_b);

                // Attach / Detach cushion button
                let (at_t, at_b, at_ht, at_hb, at_lbl) = if self.caet_loaded {
                    (
                        Rgba::new(98, 52, 136, 255),
                        Rgba::new(72, 36, 104, 255),
                        Rgba::new(122, 66, 166, 255),
                        Rgba::new(92, 48, 128, 255),
                        "Detach",
                    )
                } else {
                    (
                        Rgba::new(58, 72, 146, 255),
                        Rgba::new(42, 52, 112, 255),
                        Rgba::new(78, 96, 184, 255),
                        Rgba::new(56, 70, 142, 255),
                        "Attach",
                    )
                };
                draw_btn(
                    buf, b_attach, self.sp_caet_attach.pos,
                    self.hover == HitTarget::BtnCaetAttach,
                    at_t, at_b, at_ht, at_hb, 2.4, 2.8, 5.2,
                );
                draw_btn(
                    buf, b_zero, self.sp_caet_zero.pos,
                    self.hover == HitTarget::BtnCaetZero,
                    Rgba::new(52, 44, 98, 255),
                    Rgba::new(38, 32, 76, 255),
                    Rgba::new(70, 58, 128, 255),
                    Rgba::new(52, 44, 98, 255),
                    2.0, 2.4, 5.0,
                );
                let drawer_status = if !self.data.online {
                    "Offline"
                } else if self.caet_pending {
                    "Next gen..."
                } else if self.caet_loaded {
                    "Attached"
                } else {
                    "0 MB VRAM"
                };
                unsafe {
                    self.text.draw_text(buf, full_w, full_h, at_lbl, b_attach, self.text.font_small, DT_CENTER, col_txt_hi);
                    self.text.draw_text(buf, full_w, full_h, "Zero", b_zero, self.text.font_small, DT_CENTER, col_txt_mid);
                    self.text.draw_text(
                        buf, full_w, full_h, drawer_status,
                        FRect::new(190.0, 351.0, 284.0, 373.0),
                        self.text.font_small, DT_RIGHT,
                        if self.caet_pending { caet_dot_col } else { col_txt_dim },
                    );
                }

                // 4 Parabolic Sliders: C, A, E, T (-1.50 .. +1.50, centered at 0.00!)
                let specs = [
                    ("C · Rule",  Rgba::new(142, 118, 255, 255), Rgba::new(186, 152, 255, 255)),
                    ("A · Tool",  Rgba::new(88, 162, 255, 255),  Rgba::new(132, 212, 255, 255)),
                    ("E · Fact",  Rgba::new(86, 206, 186, 255),  Rgba::new(134, 238, 216, 255)),
                    ("T · Taint", Rgba::new(208, 116, 236, 255), Rgba::new(242, 156, 255, 255)),
                ];
                let enabled = self.caet_loaded;
                for i in 0..4 {
                    let (lbl, c_lo, c_hi) = specs[i];
                    let tr = Self::slider_track_rect(i);
                    let val = self.caet_vals[i].clamp(CAET_SLIDER_MIN, CAET_SLIDER_MAX);
                    let frac = (val - CAET_SLIDER_MIN) / (CAET_SLIDER_MAX - CAET_SLIDER_MIN);
                    let cx0 = 0.5 * (tr.x0 + tr.x1);
                    let thumb_x = tr.x0 + frac * (tr.x1 - tr.x0);
                    let ry = tr.cy();

                    // Recessed parabolic track
                    draw_parabolic_pillow(buf, full_w, full_h, tr, 1.2, 1.0, 4.0, col_track, col_track);

                    // Subtle center-zero pip
                    draw_parabolic_pillow(
                        buf, full_w, full_h,
                        FRect::new(cx0 - 1.2, ry - 5.0, cx0 + 1.2, ry + 5.0),
                        0.4, 0.5, 1.2,
                        Rgba::new(92, 82, 146, 200),
                        Rgba::new(92, 82, 146, 200),
                    );

                    // Signed parabolic fill from center (0.00) to thumb_x
                    let fx0 = cx0.min(thumb_x);
                    let fx1 = cx0.max(thumb_x);
                    if enabled && (fx1 - fx0) > 2.5 {
                        draw_parabolic_pillow(
                            buf, full_w, full_h,
                            FRect::new(fx0, tr.y0 + 0.5, fx1, tr.y1 - 0.5),
                            0.9, 1.0, 3.2, c_lo, c_hi,
                        );
                    }

                    // Parabolic cushion thumb (deflates concave when actively dragged!)
                    let is_drag = self.drag_slider == Some(i);
                    let is_hov = self.hover == HitTarget::SliderCaet(i);
                    let thumb_sp = if is_drag { -1.0f32 } else { 1.0f32 };
                    let (th_t, th_b) = if !enabled {
                        (Rgba::new(66, 58, 104, 220), Rgba::new(50, 44, 82, 220))
                    } else if is_drag || is_hov {
                        (Rgba::new(236, 232, 255, 255), c_hi)
                    } else {
                        (c_hi, c_lo)
                    };
                    draw_parabolic_pillow(
                        buf, full_w, full_h,
                        FRect::new(thumb_x - 5.5, ry - 6.5, thumb_x + 5.5, ry + 6.5),
                        thumb_sp * 2.0,
                        thumb_sp * 2.0,
                        3.6,
                        th_t,
                        th_b,
                    );

                    let val_str = if val.abs() < 0.005 {
                        "0.00".to_string()
                    } else {
                        format!("{:+.2}", val)
                    };
                    unsafe {
                        self.text.draw_text(
                            buf, full_w, full_h, lbl,
                            FRect::new(34.0, ry - 9.0, 100.0, ry + 9.0),
                            self.text.font_small, DT_LEFT,
                            if enabled { col_txt_mid } else { col_txt_dim },
                        );
                        self.text.draw_text(
                            buf, full_w, full_h, &val_str,
                            FRect::new(244.0, ry - 9.0, 286.0, ry + 9.0),
                            self.text.font_small, DT_RIGHT,
                            if enabled { col_txt_hi } else { col_txt_dim },
                        );
                    }
                }
            }
        }

        // Push premultiplied 32-bit BGRA bitmap directly to Win32 Layered Window!
        unsafe {
            let scr = GetDC(std::ptr::null_mut());
            let pt_src = POINT { x: 0, y: 0 };
            let sz = SIZE { cx: w, cy: h };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };
            UpdateLayeredWindow(
                self.hwnd,
                scr,
                std::ptr::null(),
                &sz,
                self.hdc_mem,
                &pt_src,
                0,
                &blend,
                ULW_ALPHA,
            );
            ReleaseDC(std::ptr::null_mut(), scr);
        }
    }
}

impl Drop for HudState {
    fn drop(&mut self) {
        unsafe {
            KillTimer(self.hwnd, TIMER_HUD_ANIM);
            DeleteObject(self.hbmp);
            DeleteDC(self.hdc_mem);
            DestroyWindow(self.hwnd);
        }
    }
}

thread_local! {
    static HUD: RefCell<Option<HudState>> = RefCell::new(None);
}

#[inline]
fn lparam_xy(lp: LPARAM) -> (f32, f32) {
    let x = (lp & 0xFFFF) as i16 as f32;
    let y = ((lp >> 16) & 0xFFFF) as i16 as f32;
    (x, y)
}

unsafe extern "system" fn hud_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_HUD_DATA => {
            HUD.with(|cell| {
                if let Ok(mut g) = cell.try_borrow_mut() {
                    if let Some(ref mut h) = *g {
                        h.sync_from_shared();
                    }
                }
            });
            0
        }
        WM_HUD_SET_VIS => {
            let show = wparam != 0;
            HUD.with(|cell| {
                if let Ok(mut g) = cell.try_borrow_mut() {
                    if let Some(ref mut h) = *g {
                        h.visible = show;
                        if show {
                            h.sp_body.pos = 0.2;
                            h.sync_from_shared();
                            h.update_spring_targets();
                            h.render();
                            ShowWindow(h.hwnd, SW_SHOWNOACTIVATE);
                            SetWindowPos(
                                h.hwnd,
                                HWND_TOPMOST,
                                0,
                                0,
                                0,
                                0,
                                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                            );
                        } else {
                            ShowWindow(h.hwnd, SW_HIDE);
                        }
                    }
                }
            });
            0
        }
        WM_HUD_QUIT => {
            HUD.with(|cell| {
                *cell.borrow_mut() = None;
            });
            PostQuitMessage(0);
            0
        }
        WM_TIMER => {
            if wparam == TIMER_HUD_ANIM {
                HUD.with(|cell| {
                    if let Ok(mut g) = cell.try_borrow_mut() {
                        if let Some(ref mut h) = *g {
                            h.step_anim();
                        }
                    }
                });
            }
            0
        }
        WM_MOUSEMOVE => {
            let (x, y) = lparam_xy(lparam);
            HUD.with(|cell| {
                if let Ok(mut g) = cell.try_borrow_mut() {
                    if let Some(ref mut h) = *g {
                        if let Some(si) = h.drag_slider {
                            if h.set_slider_from_x(si, x) {
                                h.render();
                            }
                        } else if h.dragging {
                            let mut cur = POINT { x: 0, y: 0 };
                            GetCursorPos(&mut cur);
                            let nx = h.drag_start_win.x + (cur.x - h.drag_start_cursor.x);
                            let ny = h.drag_start_win.y + (cur.y - h.drag_start_cursor.y);
                            if nx != h.last_win_pos.x || ny != h.last_win_pos.y {
                                h.last_win_pos = POINT { x: nx, y: ny };
                                SetWindowPos(
                                    hwnd,
                                    std::ptr::null_mut(),
                                    nx,
                                    ny,
                                    0,
                                    0,
                                    SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOZORDER,
                                );
                            }
                        } else {
                            let ht = h.hit_test(x, y);
                            if ht != h.hover {
                                h.hover = ht;
                                h.render();
                            }
                            let is_btn = matches!(
                                ht,
                                HitTarget::BtnMin
                                    | HitTarget::BtnClose
                                    | HitTarget::BtnSave
                                    | HitTarget::BtnWebUi
                                    | HitTarget::BtnCaetToggle
                                    | HitTarget::BtnCaetAttach
                                    | HitTarget::BtnCaetZero
                                    | HitTarget::SliderCaet(_)
                            );
                            let cur = LoadCursorW(std::ptr::null_mut(), if is_btn { IDC_HAND } else { IDC_ARROW });
                            windows_sys::Win32::UI::WindowsAndMessaging::SetCursor(cur);
                        }
                    }
                }
            });
            0
        }
        WM_LBUTTONDOWN => {
            let (x, y) = lparam_xy(lparam);
            HUD.with(|cell| {
                if let Ok(mut g) = cell.try_borrow_mut() {
                    if let Some(ref mut h) = *g {
                        let ht = h.hit_test(x, y);
                        h.pressed = ht;
                        if let HitTarget::SliderCaet(si) = ht {
                            if h.caet_loaded {
                                h.drag_slider = Some(si);
                                h.set_slider_from_x(si, x);
                                SetCapture(hwnd);
                                h.render();
                            }
                        } else if ht == HitTarget::Body {
                            h.dragging = true;
                            let mut cur = POINT { x: 0, y: 0 };
                            GetCursorPos(&mut cur);
                            let mut wr = RECT { left: 0, top: 0, right: 0, bottom: 0 };
                            GetWindowRect(hwnd, &mut wr);
                            h.drag_start_cursor = cur;
                            h.drag_start_win = POINT { x: wr.left, y: wr.top };
                            h.last_win_pos = h.drag_start_win;
                            SetCapture(hwnd);
                            h.update_spring_targets();
                        } else if ht != HitTarget::None {
                            SetCapture(hwnd);
                            h.update_spring_targets();
                        }
                    }
                }
            });
            0
        }
        WM_LBUTTONUP => {
            let (x, y) = lparam_xy(lparam);
            HUD.with(|cell| {
                if let Ok(mut g) = cell.try_borrow_mut() {
                    if let Some(ref mut h) = *g {
                        ReleaseCapture();
                        let was_slider = h.drag_slider.take();
                        let was_pressed = h.pressed;
                        h.pressed = HitTarget::None;
                        h.dragging = false;
                        let up_hit = h.hit_test(x, y);
                        h.hover = up_hit;
                        if was_slider.is_some() {
                            h.queue_caet_knobs_to_server();
                            h.render();
                            return;
                        }
                        h.update_spring_targets();

                        if was_pressed == up_hit {
                            match was_pressed {
                                HitTarget::BtnClose => {
                                    h.visible = false;
                                    if let Some(sh) = HUD_SHARED.get() {
                                        sh.visible.store(false, Ordering::Relaxed);
                                    }
                                    ShowWindow(hwnd, SW_HIDE);
                                }
                                HitTarget::BtnMin => {
                                    h.minimized = !h.minimized;
                                    h.inner_dirty = true;
                                    let (nw, nh) = h.cur_size();
                                    SetWindowPos(
                                        hwnd,
                                        HWND_TOPMOST,
                                        0,
                                        0,
                                        nw,
                                        nh,
                                        SWP_NOMOVE | SWP_NOACTIVATE,
                                    );
                                    h.sp_body.pos = 0.25; // cute re-inflate pop when toggling compact mode!
                                    h.update_spring_targets();
                                    h.render();
                                }
                                HitTarget::BtnSave => {
                                    if h.data.online {
                                        h.data.phase_id = 4;
                                        h.data.phase = "Backing up...".to_string();
                                        h.inner_dirty = true;
                                        h.render();
                                        post_kv_backup_async(h.host.clone(), h.port);
                                    }
                                }
                                HitTarget::BtnWebUi => {
                                    open_url(&format!("http://{}:{}/ui", h.host, h.port));
                                }
                                HitTarget::BtnCaetToggle => {
                                    h.caet_expanded = !h.caet_expanded;
                                    let (nw, nh) = h.cur_size();
                                    SetWindowPos(
                                        hwnd,
                                        HWND_TOPMOST,
                                        0,
                                        0,
                                        nw,
                                        nh,
                                        SWP_NOMOVE | SWP_NOACTIVATE,
                                    );
                                    h.sp_body.pos = 0.35;
                                    h.update_spring_targets();
                                    h.render();
                                }
                                HitTarget::BtnCaetAttach => {
                                    if h.data.online {
                                        h.last_local_caet_edit = Some(Instant::now());
                                        h.caet_pending = true;
                                        if h.caet_loaded {
                                            h.caet_loaded = false;
                                            h.caet_vals = [0.0; 4];
                                            post_caet_queue_async(
                                                h.host.clone(),
                                                h.port,
                                                "{\"unload\":true}".to_string(),
                                            );
                                        } else {
                                            h.caet_loaded = true;
                                            let body = format!(
                                                "{{\"path\":\"{}\",\"alpha_c\":{:.2},\"alpha_a\":{:.2},\"alpha_e\":{:.2},\"alpha_t\":{:.2}}}",
                                                DEFAULT_CAET_BANK,
                                                h.caet_vals[0], h.caet_vals[1], h.caet_vals[2], h.caet_vals[3]
                                            );
                                            post_caet_queue_async(h.host.clone(), h.port, body);
                                        }
                                        h.render();
                                    }
                                }
                                HitTarget::BtnCaetZero => {
                                    h.caet_vals = [0.0; 4];
                                    h.queue_caet_knobs_to_server();
                                    h.render();
                                }
                                _ => {}
                            }
                        }
                    }
                }
            });
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

// -----------------------------------------------------------------------------
// Public Tray Controller API (Runs HUD on its OWN dedicated UI thread + 2 Hz async poller!)
// -----------------------------------------------------------------------------
pub fn init(host: &str, port: u16, ram_min_gb: f64, initially_visible: bool) {
    let sh = Arc::new(HudShared {
        hwnd: AtomicIsize::new(0),
        visible: AtomicBool::new(initially_visible),
        stop: AtomicBool::new(false),
        fallback_status: Mutex::new("Idle".to_string()),
        latest_data: Mutex::new(HudData::default()),
    });
    let _ = HUD_SHARED.set(sh.clone());

    // Thread 1: Gentle 2 Hz (500 ms) asynchronous telemetry poller — NEVER touches the UI thread!
    let host_p = host.to_string();
    let sh_p = sh.clone();
    thread::spawn(move || {
        let mut prev = HudData::default();
        while !sh_p.stop.load(Ordering::Relaxed) {
            if sh_p.visible.load(Ordering::Relaxed) {
                let fb = sh_p
                    .fallback_status
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_else(|_| "Idle".to_string());
                let next = fetch_hud_json(&host_p, port, &fb, ram_min_gb);
                if next != prev {
                    prev = next.clone();
                    if let Ok(mut g) = sh_p.latest_data.lock() {
                        *g = next;
                    }
                    let hw = sh_p.hwnd.load(Ordering::Relaxed) as HWND;
                    if !hw.is_null() {
                        unsafe {
                            PostMessageW(hw, WM_HUD_DATA, 0, 0);
                        }
                    }
                }
            }
            thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
        }
    });

    // Thread 2: Dedicated Win32 UI thread for the floating HUD (100% isolated from TrayApp polling!)
    let host_u = host.to_string();
    let sh_u = sh;
    thread::spawn(move || unsafe {
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls_name = to_wide("NemoChonkParabolicHudClass");
        let wc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(hud_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: std::ptr::null_mut(),
            hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
            hbrBackground: std::ptr::null_mut(),
            lpszMenuName: std::ptr::null(),
            lpszClassName: cls_name.as_ptr(),
        };
        RegisterClassW(&wc);

        let mut wa = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut wa as *mut _ as *mut _, 0);
        let init_x = (wa.right - HUD_W_FULL - 18).max(wa.left + 10);
        let init_y = wa.top + 18;

        let hwnd = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
            cls_name.as_ptr(),
            to_wide("NemoChonk HUD").as_ptr(),
            WS_POPUP,
            init_x,
            init_y,
            HUD_W_FULL,
            HUD_H_FULL,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinst,
            std::ptr::null(),
        );
        sh_u.hwnd.store(hwnd as isize, Ordering::Relaxed);

        let scr = GetDC(std::ptr::null_mut());
        let hdc_mem = CreateCompatibleDC(scr);
        ReleaseDC(std::ptr::null_mut(), scr);

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: HUD_W_FULL,
                biHeight: -HUD_H_EXPANDED,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [std::mem::zeroed()],
        };
        let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hbmp = CreateDIBSection(hdc_mem, &bmi, DIB_RGB_COLORS, &mut bits_ptr, std::ptr::null_mut(), 0);
        SelectObject(hdc_mem, hbmp);

        let text = TextSurface::new(HUD_W_FULL, HUD_H_EXPANDED);
        let mut st = HudState {
            hwnd,
            host: host_u,
            port,
            visible: initially_visible,
            minimized: false,
            caet_expanded: false,
            data: HudData::default(),
            caet_loaded: false,
            caet_pending: false,
            caet_vals: [0.0; 4],
            drag_slider: None,
            last_local_caet_edit: None,
            hdc_mem,
            hbmp,
            bits: bits_ptr as *mut u32,
            text,
            cached_inner: Vec::new(),
            inner_dirty: true,
            sp_body: Spring::new(1.0),
            sp_min: Spring::new(1.0),
            sp_close: Spring::new(1.0),
            sp_save: Spring::new(1.0),
            sp_webui: Spring::new(1.0),
            sp_caet_toggle: Spring::new(1.0),
            sp_caet_attach: Spring::new(1.0),
            sp_caet_zero: Spring::new(1.0),
            anim_active: false,
            hover: HitTarget::None,
            pressed: HitTarget::None,
            dragging: false,
            drag_start_cursor: POINT { x: 0, y: 0 },
            drag_start_win: POINT { x: init_x, y: init_y },
            last_win_pos: POINT { x: init_x, y: init_y },
        };
        st.data.ram_min_mb = (ram_min_gb.max(0.0) * 1024.0) as u32;

        if initially_visible {
            st.render();
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
        }

        HUD.with(|cell| {
            *cell.borrow_mut() = Some(st);
        });

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    });
}

pub fn set_visible(show: bool) {
    if let Some(sh) = HUD_SHARED.get() {
        sh.visible.store(show, Ordering::Relaxed);
        let hw = sh.hwnd.load(Ordering::Relaxed) as HWND;
        if !hw.is_null() {
            unsafe {
                PostMessageW(hw, WM_HUD_SET_VIS, if show { 1 } else { 0 }, 0);
            }
        }
    }
}

pub fn is_visible() -> bool {
    HUD_SHARED
        .get()
        .map(|sh| sh.visible.load(Ordering::Relaxed))
        .unwrap_or(false)
}

pub fn set_fallback_status(status: &str) {
    if let Some(sh) = HUD_SHARED.get() {
        let changed = if let Ok(mut g) = sh.fallback_status.lock() {
            if *g != status {
                *g = status.to_string();
                true
            } else {
                false
            }
        } else {
            false
        };
        if changed {
            if let Ok(mut d) = sh.latest_data.lock() {
                if !d.online {
                    d.phase = status.to_string();
                }
            }
            let hw = sh.hwnd.load(Ordering::Relaxed) as HWND;
            if !hw.is_null() {
                unsafe {
                    PostMessageW(hw, WM_HUD_DATA, 0, 0);
                }
            }
        }
    }
}

pub fn shutdown() {
    if let Some(sh) = HUD_SHARED.get() {
        sh.stop.store(true, Ordering::Relaxed);
        let hw = sh.hwnd.load(Ordering::Relaxed) as HWND;
        if !hw.is_null() {
            unsafe {
                PostMessageW(hw, WM_HUD_QUIT, 0, 0);
            }
        }
    }
}

#[cfg(test)]
mod hud_visual_test {
    use super::*;

    #[test]
    fn render_hud_preview_png() {
        let out_dir = std::env::var("HUD_PREVIEW_OUT").unwrap_or_default();
        if out_dir.is_empty() {
            return;
        }
        unsafe {
            let scr = GetDC(std::ptr::null_mut());
            let hdc_mem = CreateCompatibleDC(scr);
            ReleaseDC(std::ptr::null_mut(), scr);
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: HUD_W_FULL,
                    biHeight: -HUD_H_EXPANDED,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [std::mem::zeroed()],
            };
            let mut bits_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let hbmp = CreateDIBSection(hdc_mem, &bmi, DIB_RGB_COLORS, &mut bits_ptr, std::ptr::null_mut(), 0);
            SelectObject(hdc_mem, hbmp);
            let text = TextSurface::new(HUD_W_FULL, HUD_H_EXPANDED);

            let mut st = HudState {
                hwnd: std::ptr::null_mut(),
                host: "127.0.0.1".to_string(),
                port: 8000,
                visible: true,
                minimized: false,
                caet_expanded: false,
                data: HudData {
                    online: true,
                    phase_id: 3,
                    phase: "Generating...".to_string(),
                    kv_pos: 65_484,
                    max_seq_len: 1_048_576,
                    prefill_done: 6497,
                    prefill_total: 6497,
                    prefill_tps: 441.4,
                    decode_tps: 41.8,
                    ram_min_mb: 2048,
                    ram_cache_used_mb: 3420,
                    sys_avail_mb: 3900,
                    sys_total_mb: 16384,
                    gpu_lost: false,
                    caet_loaded: false,
                    caet_pending: false,
                    caet_c: 0.0,
                    caet_a: 0.0,
                    caet_e: 0.0,
                    caet_t: 0.0,
                },
                caet_loaded: false,
                caet_pending: false,
                caet_vals: [0.0; 4],
                drag_slider: None,
                last_local_caet_edit: None,
                hdc_mem,
                hbmp,
                bits: bits_ptr as *mut u32,
                text,
                cached_inner: Vec::new(),
                inner_dirty: true,
                sp_body: Spring::new(1.0),
                sp_min: Spring::new(1.0),
                sp_close: Spring::new(1.0),
                sp_save: Spring::new(1.0),
                sp_webui: Spring::new(1.0),
                sp_caet_toggle: Spring::new(1.0),
                sp_caet_attach: Spring::new(1.0),
                sp_caet_zero: Spring::new(1.0),
                anim_active: false,
                hover: HitTarget::None,
                pressed: HitTarget::None,
                dragging: false,
                drag_start_cursor: POINT { x: 0, y: 0 },
                drag_start_win: POINT { x: 0, y: 0 },
                last_win_pos: POINT { x: 0, y: 0 },
            };

            let composite_panel = |st: &HudState, img: &mut image::RgbaImage, ox: u32, oy: u32| {
                let (w, h) = st.cur_size();
                let buf = std::slice::from_raw_parts(st.bits, (HUD_W_FULL * HUD_H_EXPANDED) as usize);
                for y in 0..h {
                    for x in 0..w {
                        let p = buf[(y * HUD_W_FULL + x) as usize];
                        let pb = (p & 0xFF) as f32;
                        let pg = ((p >> 8) & 0xFF) as f32;
                        let pr = ((p >> 16) & 0xFF) as f32;
                        let pa = ((p >> 24) & 0xFF) as f32 / 255.0;
                        let bg = img.get_pixel(ox + x as u32, oy + y as u32);
                        let inv = 1.0 - pa;
                        let r = (pr + bg[0] as f32 * inv).clamp(0.0, 255.0) as u8;
                        let g = (pg + bg[1] as f32 * inv).clamp(0.0, 255.0) as u8;
                        let b = (pb + bg[2] as f32 * inv).clamp(0.0, 255.0) as u8;
                        img.put_pixel(ox + x as u32, oy + y as u32, image::Rgba([r, g, b, 255]));
                    }
                }
            };

            let cw = (HUD_W_FULL * 2 + 48) as u32;
            let ch = (HUD_H_EXPANDED + 40) as u32;
            let mut canvas = image::RgbaImage::from_fn(cw, ch, |x, y| {
                let c = if ((x / 16) + (y / 16)) % 2 == 0 { 22u8 } else { 28u8 };
                image::Rgba([c, c + 2, c + 10, 255])
            });

            // 1. Resting Collapsed state (top-left) + benchmark
            let t0 = std::time::Instant::now();
            st.render();
            let full_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = std::time::Instant::now();
            for i in 0..20 {
                st.sp_body.pos = 1.0 - (i as f32 * 0.1);
                st.render();
            }
            let anim_ms = t1.elapsed().as_secs_f64() * 1000.0 / 20.0;
            eprintln!("[HUD bench] full render: {:.2} ms | cached anim frame: {:.2} ms", full_ms, anim_ms);
            st.sp_body.pos = 1.0;
            st.render();
            composite_panel(&st, &mut canvas, 16, 16);

            // 2. Minimized compact mini-pill (bottom-left below collapsed HUD)
            st.minimized = true;
            st.inner_dirty = true;
            st.render();
            composite_panel(&st, &mut canvas, 16, (HUD_H_FULL + 32) as u32);

            // 3. Expanded C.A.E.T. Drawer state (right: Attached + Live sliders + C thumb dragged concave!)
            st.minimized = false;
            st.caet_expanded = true;
            st.caet_loaded = true;
            st.caet_pending = false;
            st.caet_vals = [-0.75, 0.50, 1.00, 0.85];
            st.drag_slider = Some(0);
            st.data.phase_id = 2;
            st.data.phase = "Prefetching...".to_string();
            st.data.prefill_done = 4028;
            st.data.prefill_total = 6497;
            st.inner_dirty = true;
            st.render();
            composite_panel(&st, &mut canvas, (HUD_W_FULL + 32) as u32, 16);

            canvas.save(&out_dir).expect("save preview png");
            // Prevent Drop from calling DestroyWindow on null hwnd
            std::mem::forget(st);
            DeleteObject(hbmp);
            DeleteDC(hdc_mem);
        }
    }
}
