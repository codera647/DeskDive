//! Resolve a literal application and let the Windows shell report launch status.
//! The optional PowerShell helper only enumerates registered Start entries.
use std::{
    collections::HashMap,
    env,
    ffi::{OsStr, OsString, c_void},
    io,
    os::windows::ffi::{OsStrExt, OsStringExt},
    path::{Path, PathBuf},
    process::Stdio,
    ptr::{null, null_mut},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use tokio::{process::Command, sync::OnceCell};
use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

use super::{
    DesktopError, backend, focus,
    win32_plan::{AppTarget, StartApp, app_target, executable, start_app, start_path},
};
use crate::desktop::focus::FocusCandidate;

const LAUNCH_FOREGROUND_TIMEOUT: Duration = Duration::from_millis(500);
const LAUNCH_FOREGROUND_POLL: Duration = Duration::from_millis(25);

pub(super) struct Launcher {
    search: Vec<PathBuf>,
    powershell: Option<PathBuf>,
    apps: OnceCell<Vec<StartApp>>,
}

enum Destination {
    File(PathBuf),
    Start(String),
    Url(String),
}

impl Launcher {
    pub(super) fn discover() -> Self {
        let search = env::split_paths(&env::var_os("PATH").unwrap_or_default()).collect();
        let mut buffer = [0; 260];
        let len = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32) } as usize;
        let powershell = (0 < len && len < buffer.len())
            .then(|| {
                PathBuf::from(OsString::from_wide(&buffer[..len]))
                    .join(r"WindowsPowerShell\v1.0\powershell.exe")
            })
            .filter(|path| path.is_file());
        Self {
            search,
            powershell,
            apps: OnceCell::new(),
        }
    }

    pub(super) async fn launch(&self, target: &str) -> Result<(), DesktopError> {
        let missing =
            || DesktopError::Unavailable(format!("Cannot resolve application {target:?}"));
        let destination = match app_target(target)? {
            AppTarget::Executable(path) => {
                if !Path::new(path).is_file() {
                    return Err(missing());
                }
                Destination::File(path.into())
            }
            AppTarget::Name(name) => {
                if let Some(path) = executable(name, &self.search, app_path) {
                    Destination::File(path)
                } else {
                    let helper = self.powershell.as_deref().ok_or_else(missing)?;
                    let apps = self.apps.get_or_try_init(|| start_apps(helper)).await?;
                    let id = start_app(name, apps).ok_or_else(missing)?;
                    Destination::Start(start_path(id))
                }
            }
        };
        self.execute_and_focus(destination).await
    }

    pub(super) async fn open_url(&self, url: &str) -> Result<(), DesktopError> {
        self.execute_and_focus(Destination::Url(url.to_owned()))
            .await
    }

    async fn execute_and_focus(&self, destination: Destination) -> Result<(), DesktopError> {
        // Shell extensions and DDE can block. Do not leave a queued launch
        // behind if the controller cancelled while waiting for a worker.
        struct CancelOnDrop(Arc<AtomicBool>);
        impl Drop for CancelOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        let _guard = CancelOnDrop(cancelled.clone());
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::task::spawn_blocking(move || {
            if !tx.is_closed() && !cancelled.load(Ordering::Acquire) {
                let _ = tx.send(shell_execute_and_focus(destination, &cancelled));
            }
        });
        let fallback_title = rx
            .await
            .map_err(|error| DesktopError::Backend(error.to_string()))?
            .map_err(backend)?;
        // If Windows 11 foreground lock refused `SetForegroundWindow` from a
        // background daemon, try the scoped `AppActivate` fallback on the exact
        // launched/updated window title (best-effort; never fail a launch that
        // ShellExecuteExW already accepted).
        if let (Some(title), Some(powershell)) = (fallback_title, self.powershell.as_deref()) {
            let _ = app_activate(powershell, &title).await;
        }
        Ok(())
    }
}

async fn app_activate(powershell: &Path, title: &str) -> Result<(), DesktopError> {
    let status = Command::new(powershell)
        .env_remove("PSModulePath")
        .env("DESKDIVE_FOCUS", title)
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "if (!(New-Object -ComObject WScript.Shell).AppActivate($env:DESKDIVE_FOCUS)) { exit 1 }",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .status()
        .await
        .map_err(backend)?;
    if !status.success() {
        return Err(DesktopError::Backend(format!("AppActivate: {status}")));
    }
    Ok(())
}

/// Pick the window most likely created or updated by a shell launch when
/// Windows foreground lock kept it behind the active window:
/// 1. Prefer a newly appeared visible top-level window.
/// 2. Otherwise prefer an existing non-foreground window whose title changed
///    (for example an already-running browser opening a new tab in the background).
fn detect_launched_window(
    before: &[FocusCandidate],
    after: &[FocusCandidate],
    before_foreground_id: Option<&str>,
) -> Option<FocusCandidate> {
    let before_titles: HashMap<&str, &str> = before
        .iter()
        .map(|window| (window.id.as_str(), window.title.as_str()))
        .collect();

    if let Some(created) = after
        .iter()
        .find(|window| !before_titles.contains_key(window.id.as_str()))
    {
        return Some(created.clone());
    }

    after
        .iter()
        .find(|window| {
            before_foreground_id.is_none_or(|fg| !window.id.eq_ignore_ascii_case(fg))
                && before_titles
                    .get(window.id.as_str())
                    .is_some_and(|prev| *prev != window.title)
        })
        .cloned()
}

fn shell_execute_and_focus(
    destination: Destination,
    cancelled: &AtomicBool,
) -> io::Result<Option<String>> {
    let before_fg = focus::foreground_window_id();
    let before_windows = focus::enumerate_visible_windows().unwrap_or_default();

    shell_execute(destination, cancelled)?;

    let deadline = Instant::now() + LAUNCH_FOREGROUND_TIMEOUT;
    let mut detected = None;
    loop {
        if cancelled.load(Ordering::Acquire) {
            return Ok(None);
        }
        let current_fg = focus::foreground_window_id();
        if current_fg.is_some() && current_fg != before_fg {
            return Ok(None);
        }
        if let Ok(after_windows) = focus::enumerate_visible_windows()
            && let Some(candidate) =
                detect_launched_window(&before_windows, &after_windows, before_fg.as_deref())
        {
            detected = Some(candidate);
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(LAUNCH_FOREGROUND_POLL);
    }

    let Some(candidate) = detected else {
        return Ok(None);
    };
    let Some(raw) = focus::parse_hwnd_id(&candidate.id) else {
        return Ok(None);
    };
    match focus::activate_hwnd(raw, &candidate.id, cancelled) {
        Ok(true) => Ok(None),
        Ok(false) => Ok(Some(candidate.title)),
        Err(_) => Ok(None),
    }
}

async fn start_apps(powershell: &Path) -> Result<Vec<StartApp>, DesktopError> {
    const LIST: &str = r#"$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
ConvertTo-Json -Compress -InputObject @(Get-StartApps | Select-Object Name,AppID)"#;
    let output = Command::new(powershell)
        .env_remove("PSModulePath")
        .args(["-NoProfile", "-NonInteractive", "-Command", LIST])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .map_err(backend)?;
    if !output.status.success() {
        return Err(DesktopError::Backend(format!(
            "Get-StartApps: {}",
            output.status
        )));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|err| DesktopError::Backend(format!("Get-StartApps: {err}")))
}

fn wide(value: impl AsRef<OsStr>) -> Vec<u16> {
    value.as_ref().encode_wide().chain([0]).collect()
}

fn app_path(exe: &str) -> Option<PathBuf> {
    const HKCU: isize = -2147483647;
    const HKLM: isize = -2147483646;
    // RegGetValue expands REG_EXPAND_SZ unless RRF_NOEXPAND is set.
    const STRINGS: u32 = 0x02 | 0x04;
    let key = wide(format!(
        r"Software\Microsoft\Windows\CurrentVersion\App Paths\{exe}"
    ));
    let mut value = vec![0u16; 32768];
    for hive in [HKCU, HKLM] {
        let mut bytes = (value.len() * size_of::<u16>()) as u32;
        let result = unsafe {
            RegGetValueW(
                hive as *mut _,
                key.as_ptr(),
                null(),
                STRINGS,
                null_mut(),
                value.as_mut_ptr().cast(),
                &mut bytes,
            )
        };
        if result == 0
            && let Ok(raw) = String::from_utf16(&value[..bytes as usize / 2])
            && let Ok(AppTarget::Executable(path)) = app_target(raw.trim_end_matches('\0'))
            && Path::new(path).is_file()
        {
            return Some(path.into());
        }
    }
    None
}

fn shell_execute(destination: Destination, cancelled: &AtomicBool) -> io::Result<()> {
    const COINIT_APARTMENTTHREADED: u32 = 2;
    const SEE_MASK_NOASYNC: u32 = 0x100;
    const SEE_MASK_FLAG_NO_UI: u32 = 0x400;
    const SEE_MASK_INVOKEIDLIST: u32 = 0x0c;
    let result = unsafe { CoInitializeEx(null(), COINIT_APARTMENTTHREADED) };
    if result < 0 {
        return Err(io::Error::other(format!("CoInitializeEx: {result:#x}")));
    }
    let mut info = ShellExecuteInfo {
        size: size_of::<ShellExecuteInfo>() as u32,
        mask: SEE_MASK_NOASYNC | SEE_MASK_FLAG_NO_UI,
        show: SW_SHOWNORMAL,
        ..Default::default()
    };
    let name = match destination {
        Destination::File(path) => {
            let name = wide(path);
            info.file = name.as_ptr();
            name
        }
        Destination::Url(url) => {
            let name = wide(url);
            info.file = name.as_ptr();
            name
        }
        Destination::Start(id) => {
            let name = wide(id);
            info.mask |= SEE_MASK_INVOKEIDLIST;
            let mut item = null_mut();
            let result =
                unsafe { SHParseDisplayName(name.as_ptr(), null_mut(), &mut item, 0, null_mut()) };
            if result < 0 || item.is_null() {
                unsafe { CoUninitialize() };
                return Err(io::Error::other(format!("SHParseDisplayName: {result:#x}")));
            }
            info.item = item;
            name
        }
    };
    if cancelled.load(Ordering::Acquire) {
        unsafe {
            CoTaskMemFree(info.item);
            CoUninitialize();
        }
        return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
    }
    // Do not request a process handle. A successful activation can reuse a
    // running process. The API's BOOL is authoritative even in that case.
    let ok = unsafe { ShellExecuteExW(&mut info) };
    let error = (ok == 0).then(io::Error::last_os_error);
    drop(name);
    unsafe {
        CoTaskMemFree(info.item);
        CoUninitialize();
    }
    error.map_or(Ok(()), Err)
}

// shellapi.h SHELLEXECUTEINFOW. The shell and registry bindings are not
// part of this crate's windows-sys feature set.
#[repr(C)]
#[cfg_attr(target_arch = "x86", repr(packed(1)))]
#[derive(Default)]
struct ShellExecuteInfo {
    size: u32,
    mask: u32,
    owner: *mut c_void,
    verb: *const u16,
    file: *const u16,
    parameters: *const u16,
    directory: *const u16,
    show: i32,
    instance: *mut c_void,
    item: *mut c_void,
    class: *const u16,
    class_key: *mut c_void,
    hot_key: u32,
    icon: *mut c_void,
    process: *mut c_void,
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteExW(info: *mut ShellExecuteInfo) -> i32;
    fn SHParseDisplayName(
        name: *const u16,
        context: *mut c_void,
        item: *mut *mut c_void,
        mask: u32,
        attrs: *mut u32,
    ) -> i32;
}

#[link(name = "ole32")]
unsafe extern "system" {
    fn CoInitializeEx(reserved: *const c_void, flags: u32) -> i32;
    fn CoUninitialize();
    fn CoTaskMemFree(ptr: *mut c_void);
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegGetValueW(
        hive: *mut c_void,
        key: *const u16,
        value: *const u16,
        flags: u32,
        kind: *mut u32,
        data: *mut c_void,
        bytes: *mut u32,
    ) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetSystemDirectoryW(buffer: *mut u16, capacity: u32) -> u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: &str, title: &str, app: &str) -> FocusCandidate {
        FocusCandidate {
            id: id.into(),
            title: title.into(),
            app: Some(app.into()),
            class: None,
        }
    }

    #[test]
    fn shell_reports_failed_activation_for_a_missing_executable() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("Missing Application.exe");
        let error = shell_execute(Destination::File(missing), &AtomicBool::new(false)).unwrap_err();
        assert!(error.raw_os_error().is_some(), "{error}");
    }

    #[test]
    fn detect_launched_window_prefers_new_hwnd_over_title_changes() {
        let before = vec![
            candidate("0x100", "Terminal", "WindowsTerminal.exe"),
            candidate("0x200", "New Tab - Google Chrome", "chrome.exe"),
        ];
        let after = vec![
            candidate("0x100", "Terminal", "WindowsTerminal.exe"),
            candidate("0x200", "YouTube - Google Chrome", "chrome.exe"),
            candidate("0x300", "Notepad", "notepad.exe"),
        ];
        let picked = detect_launched_window(&before, &after, Some("0x100")).unwrap();
        assert_eq!(picked.id, "0x300");
    }

    #[test]
    fn detect_launched_window_finds_background_browser_whose_title_changed() {
        let before = vec![
            candidate("0x100", "Terminal", "WindowsTerminal.exe"),
            candidate("0x200", "New Tab - Google Chrome", "chrome.exe"),
        ];
        let after = vec![
            candidate("0x100", "Terminal", "WindowsTerminal.exe"),
            candidate("0x200", "YouTube - Google Chrome", "chrome.exe"),
        ];
        let picked = detect_launched_window(&before, &after, Some("0x100")).unwrap();
        assert_eq!(picked.id, "0x200");
        assert_eq!(picked.title, "YouTube - Google Chrome");
    }

    #[test]
    fn detect_launched_window_ignores_foreground_title_change_and_unchanged_windows() {
        let before = vec![
            candidate("0x100", "Terminal", "WindowsTerminal.exe"),
            candidate("0x200", "New Tab - Google Chrome", "chrome.exe"),
        ];
        let after = vec![
            candidate("0x100", "Terminal - busy", "WindowsTerminal.exe"),
            candidate("0x200", "New Tab - Google Chrome", "chrome.exe"),
        ];
        assert!(detect_launched_window(&before, &after, Some("0x100")).is_none());
    }
}
