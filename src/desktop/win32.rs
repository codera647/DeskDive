//! Physical-pixel Win32 desktop. No window handles cross thread boundaries.

mod focus;
pub(crate) mod gdi;
mod input;
mod launcher;

use std::{
    io,
    ptr::{null, null_mut},
    sync::{Mutex, OnceLock},
};
use windows_sys::{
    Win32::{
        Foundation::{GetLastError, HWND, LPARAM, RECT, SetLastError},
        Graphics::Gdi::{EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFOEXW},
        UI::{
            HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI},
            Input::KeyboardAndMouse::{GetAsyncKeyState, IsWindowEnabled, VK_LBUTTON, VK_RBUTTON},
            WindowsAndMessaging::*,
        },
    },
    core::{PCWSTR, w},
};

use super::*;
use gdi::{Dib, PhysicalPixels};
pub(crate) use input::{is_own_input, take_overlay_press};

pub(crate) const PILL_PROPERTY: PCWSTR = w!("DeskDive.Pill");
// Back-to-back VK_PACKET bursts drop or repeat characters in Win11 Notepad; 5 ms still fails, 10 ms holds, 15 ms adds margin.
const TEXT_CHAR_GAP: std::time::Duration = std::time::Duration::from_millis(15);

#[derive(Clone)]
pub struct Win32Desktop {
    core: Arc<DesktopCore>,
    capabilities: Capabilities,
    keys: Arc<Mutex<input::Keys>>,
    launcher: Arc<launcher::Launcher>,
}

fn backend(error: io::Error) -> DesktopError {
    DesktopError::Backend(error.to_string())
}

impl Win32Desktop {
    pub fn new() -> Result<Self, DesktopError> {
        let monitoring = input::Hooks::install().is_ok();
        let desktop = Self {
            core: Arc::default(),
            capabilities: Capabilities {
                capture: true,
                capture_exclusion: probe_exclusion(),
                input_injection: true,
                physical_input_monitoring: monitoring,
                keyboard_confirmation: false,
                intervention: monitoring.then_some(crate::desktop::InterventionCapability {
                    source: crate::desktop::InterventionSource::Win32LowLevelHook,
                    relinquishment_bound: std::time::Duration::from_millis(100),
                }),
            },
            keys: Arc::default(),
            launcher: Arc::new(launcher::Launcher::discover()),
        };
        desktop.monitors()?;
        // Probe the actual input desktop. A service may have display metrics
        // but no permission to read pixels from the interactive session.
        Dib::capture(Rect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        })
        .map_err(|error| DesktopError::Unavailable(error.to_string()))?;
        Ok(desktop)
    }

    /// Start one local application without passing arguments to a shell.
    pub async fn launch_app(&self, target: &str) -> Result<(), DesktopError> {
        self.launcher.launch(target).await
    }

    /// Open one validated HTTP/HTTPS URL directly via `ShellExecuteExW`.
    pub async fn open_url(&self, target: &str) -> Result<(), DesktopError> {
        self.launcher.open_url(target).await
    }
}

static APP_LAUNCHER: OnceLock<launcher::Launcher> = OnceLock::new();

/// Start one local application on Windows using cached discovery and `ShellExecuteExW`.
pub async fn launch_app(target: &str) -> Result<(), DesktopError> {
    APP_LAUNCHER
        .get_or_init(launcher::Launcher::discover)
        .launch(target)
        .await
}

/// Open one validated HTTP/HTTPS URL on Windows directly via `ShellExecuteExW`.
pub async fn open_url(target: &str) -> Result<(), DesktopError> {
    APP_LAUNCHER
        .get_or_init(launcher::Launcher::discover)
        .open_url(target)
        .await
}

fn rect(raw: RECT) -> Rect {
    Rect {
        x: raw.left,
        y: raw.top,
        width: raw.right.abs_diff(raw.left),
        height: raw.bottom.abs_diff(raw.top),
    }
}

unsafe extern "system" fn collect_monitor(
    monitor: HMONITOR,
    _: HDC,
    _: *mut RECT,
    data: LPARAM,
) -> i32 {
    // EnumDisplayMonitors invokes the callback synchronously.
    unsafe { &mut *(data as *mut Vec<HMONITOR>) }.push(monitor);
    1
}

fn monitor_info(monitor: HMONITOR) -> Result<MonitorInfo, DesktopError> {
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    if unsafe { GetMonitorInfoW(monitor, (&raw mut info).cast()) } == 0 {
        return Err(backend(io::Error::last_os_error()));
    }
    let (mut dpi, mut vertical) = (0, 0);
    let result = unsafe { GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut dpi, &mut vertical) };
    if result < 0 || dpi == 0 {
        return Err(DesktopError::Backend(format!(
            "GetDpiForMonitor: {result:#x}"
        )));
    }
    let device = info
        .szDevice
        .split(|&ch| ch == 0)
        .next()
        .unwrap_or_default();
    Ok(MonitorInfo {
        id: String::from_utf16_lossy(device),
        bounds: rect(info.monitorInfo.rcMonitor),
        scale_factor: f64::from(dpi) / 96.0,
        primary: info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY != 0,
        work_area: Some(rect(info.monitorInfo.rcWork)),
    })
}

pub(crate) fn exclude_from_capture(hwnd: HWND) -> bool {
    let mut actual = WDA_NONE;
    unsafe {
        SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) != 0
            && GetWindowDisplayAffinity(hwnd, &mut actual) != 0
            && actual == WDA_EXCLUDEFROMCAPTURE
    }
}

fn probe_exclusion() -> bool {
    unsafe {
        let hwnd = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            w!("STATIC"),
            null(),
            WS_POPUP,
            0,
            0,
            1,
            1,
            null_mut(),
            null_mut(),
            null_mut(),
            null(),
        );
        if hwnd.is_null() {
            return false;
        }
        let excluded = exclude_from_capture(hwnd);
        DestroyWindow(hwnd);
        excluded
    }
}

fn window_class(hwnd: HWND) -> Option<String> {
    let mut class = [0; 256];
    let len = unsafe { GetClassNameW(hwnd, class.as_mut_ptr(), class.len() as i32) };
    (len > 0).then(|| String::from_utf16_lossy(&class[..len as usize]))
}

fn focused_editable(hwnd: HWND) -> Option<bool> {
    let mut gui = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    unsafe {
        if GetGUIThreadInfo(0, &mut gui) == 0 || gui.hwndActive != hwnd || gui.hwndFocus.is_null() {
            return None;
        }
        let focus = gui.hwndFocus;
        if gui.flags & (GUI_INMENUMODE | GUI_POPUPMENUMODE | GUI_SYSTEMMENUMODE | GUI_INMOVESIZE)
            != 0
            || IsWindowEnabled(focus) == 0
        {
            return Some(false);
        }
        let class = window_class(focus)?.to_ascii_lowercase();
        if class == "scintilla" {
            const SCI_GETREADONLY: u32 = 2140;
            let mut readonly = 0;
            let ok = SendMessageTimeoutW(
                focus,
                SCI_GETREADONLY,
                0,
                0,
                SMTO_ABORTIFHUNG,
                50,
                &mut readonly,
            );
            return (ok != 0).then_some(readonly == 0);
        }
        if class == "edit" || class.starts_with("richedit") {
            SetLastError(0);
            let style = GetWindowLongW(focus, GWL_STYLE);
            return win32_plan::edit_style_editable(style, GetLastError());
        }
        Some(false)
    }
}

pub(crate) fn enumerate_monitors() -> Result<Vec<MonitorInfo>, DesktopError> {
    let _pixels = PhysicalPixels::enter().map_err(backend)?;
    let mut handles: Vec<HMONITOR> = Vec::new();
    let ok = unsafe {
        EnumDisplayMonitors(
            null_mut(),
            null(),
            Some(collect_monitor),
            (&raw mut handles) as LPARAM,
        )
    };
    if ok == 0 || handles.is_empty() {
        return Err(DesktopError::Unavailable(format!(
            "EnumDisplayMonitors: {}",
            io::Error::last_os_error()
        )));
    }
    let mut monitors = handles
        .into_iter()
        .map(monitor_info)
        .collect::<Result<Vec<_>, _>>()?;
    // A change in enumeration order alone does not invalidate a frame.
    monitors.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(monitors)
}

impl Driver for Win32Desktop {
    fn core(&self) -> &DesktopCore {
        &self.core
    }

    fn monitors(&self) -> Result<Vec<MonitorInfo>, DesktopError> {
        enumerate_monitors()
    }

    fn capture(&self, bounds: Rect) -> Result<RgbaImage, DesktopError> {
        Dib::capture(bounds).map_err(backend)
    }

    fn active_window(&self) -> Result<Option<WindowInfo>, DesktopError> {
        let _pixels = PhysicalPixels::enter().map_err(backend)?;
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return Ok(None);
            }
            let mut title = vec![0; GetWindowTextLengthW(hwnd) as usize + 1];
            let length = GetWindowTextW(hwnd, title.as_mut_ptr(), title.len() as i32);
            let mut bounds = RECT::default();
            Ok(Some(WindowInfo {
                editable: focused_editable(hwnd),
                id: format!("{hwnd:p}"),
                title: String::from_utf16_lossy(&title[..length as usize]),
                app: window_class(hwnd),
                bounds: (GetWindowRect(hwnd, &mut bounds) != 0).then(|| rect(bounds)),
            }))
        }
    }

    fn pointer(&self) -> Result<Option<(i32, i32, bool, bool)>, DesktopError> {
        let pixels = PhysicalPixels::enter().map_err(backend)?;
        let point = pixels.cursor().map_err(backend)?;
        unsafe {
            Ok(Some((
                point.x,
                point.y,
                GetAsyncKeyState(VK_LBUTTON.into()) < 0,
                GetAsyncKeyState(VK_RBUTTON.into()) < 0,
            )))
        }
    }

    fn move_to(&self, x: i32, y: i32) -> Result<(), DesktopError> {
        input::move_to(x, y)
    }

    fn button(&self, button: MouseButton, pressed: bool) -> Result<(), DesktopError> {
        input::button(button, pressed)
    }

    fn click_count(&self, count: u8) {
        input::click_count(count)
    }

    fn wheel(&self, delta: i32) -> Result<(), DesktopError> {
        input::wheel(delta)
    }

    fn key(&self, key: &str, pressed: bool) -> Result<(), DesktopError> {
        self.keys.lock().unwrap().set(key, pressed)
    }

    fn key_needs_release(&self, key: &str) -> bool {
        self.keys.lock().unwrap().held(key)
    }

    async fn type_text(&self, text: &str) -> Result<(), DesktopError> {
        for (index, ch) in text.chars().enumerate() {
            if index > 0 {
                tokio::time::sleep(TEXT_CHAR_GAP).await;
            }
            input::type_char(ch)?;
        }
        Ok(())
    }

    fn input_events(&self) -> BoxStream<'static, Result<InputEvent, DesktopError>> {
        input::events()
    }

    fn caps(&self) -> Capabilities {
        self.capabilities
    }

    async fn list_windows(&self) -> Result<Option<Vec<FocusCandidate>>, DesktopError> {
        focus::list_windows().await
    }

    async fn focus_window_by_id(&self, id: &str) -> Result<bool, DesktopError> {
        focus::focus_window_by_id(id).await
    }
}
