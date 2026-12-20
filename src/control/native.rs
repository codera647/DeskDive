//! Fixed native launchers only. Never pass model text to a command interpreter
//! or let a child inherit the MCP transport.
use std::process::Stdio;

use tokio::process::Command;
use url::Url;

use super::*;

pub(super) fn focused(observation: &Observation, target: &str) -> bool {
    let target = target.trim();
    if target.is_empty() {
        return false;
    }
    let needle = target.to_lowercase();
    observation.active_window.as_ref().is_some_and(|window| {
        window.id.eq_ignore_ascii_case(target)
            || window.title.trim().to_lowercase() == needle
            || window
                .app
                .as_deref()
                .is_some_and(|app| app.trim().to_lowercase() == needle)
    })
}

/// Validate a direct `focus_window` target (window title, app/class name, or
/// window ID). Subprocess fallback paths still enforce stricter CLI argument
/// checks inside [`launcher`].
pub(super) fn validate_focus_target(target: &str) -> Result<(), ControlError> {
    if target.trim().is_empty() || target.contains(|c: char| c.is_control() && c != '\t') {
        return Err(ControlError::InvalidRequest("Invalid native target".into()));
    }
    Ok(())
}

/// Verify that post-activation focus actually landed on the exact resolved
/// window ID, rejecting wrong windows even when their title matches or
/// contains the requested name.
pub(super) fn verify_focused_window_id(observation: &Observation, expected_id: &str) -> Verdict {
    match &observation.active_window {
        Some(window) if window.id.eq_ignore_ascii_case(expected_id) => Verdict::Confirmed {
            reason: "Window focused".into(),
        },
        Some(window) => Verdict::Contradicted {
            reason: format!(
                "Expected window {expected_id} to be focused, but active window is \"{}\" ({})",
                window.title, window.id
            ),
        },
        None => Verdict::Uncertain {
            reason: format!(
                "Expected window {expected_id} to be focused, but active window was unavailable"
            ),
        },
    }
}

fn validate_url(target: &str) -> Result<(), ControlError> {
    if target.trim().is_empty()
        || target.trim().starts_with('-')
        || target.contains(char::is_control)
    {
        return Err(ControlError::InvalidRequest("Invalid native target".into()));
    }
    if !Url::parse(target)
        .is_ok_and(|url| matches!(url.scheme(), "https" | "http") && url.has_host())
    {
        return Err(ControlError::InvalidRequest(
            "Expected an HTTP or HTTPS URL".into(),
        ));
    }
    Ok(())
}

pub(super) async fn launch(intent: &str, target: &str) -> Result<(), ControlError> {
    #[cfg(target_os = "windows")]
    if intent == "launch_app" {
        return crate::desktop::win32::launch_app(target)
            .await
            .map_err(|err| match err {
                DesktopError::InvalidInput(msg) => ControlError::InvalidRequest(msg),
                other => ControlError::from(other),
            });
    }
    #[cfg(target_os = "windows")]
    if intent == "open_url" {
        validate_url(target)?;
        return crate::desktop::win32::open_url(target)
            .await
            .map_err(|err| match err {
                DesktopError::InvalidInput(msg) => ControlError::InvalidRequest(msg),
                other => ControlError::from(other),
            });
    }
    let mut command = launcher(intent, target)?;
    let status = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .status()
        .await
        .map_err(|err| DesktopError::Unavailable(err.to_string()))?;
    if !status.success() {
        return Err(DesktopError::Backend(format!("{intent} failed: {status}")).into());
    }
    Ok(())
}

fn launcher(intent: &str, target: &str) -> Result<Command, ControlError> {
    if target.trim().is_empty()
        || target.trim().starts_with('-')
        || target.contains(char::is_control)
    {
        return Err(ControlError::InvalidRequest("Invalid native target".into()));
    }
    if intent == "open_url" {
        validate_url(target)?;
    }
    #[cfg(not(target_os = "windows"))]
    if intent == "launch_app" && target.contains(['/', '\\']) {
        return Err(ControlError::InvalidRequest(
            "Expected an application name".into(),
        ));
    }
    #[cfg(target_os = "windows")]
    if intent == "launch_app" {
        crate::desktop::win32_plan::app_target(target)
            .map_err(|e| ControlError::InvalidRequest(e.to_string()))?;
        return Err(ControlError::InvalidRequest(
            "Windows launch_app routes directly through desktop::win32::launch_app".into(),
        ));
    }
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    let mut command;
    #[cfg(target_os = "linux")]
    {
        command = match intent {
            "open_url" => Command::new("xdg-open"),
            "launch_app" => Command::new("gtk-launch"),
            "focus_window" => {
                let mut focus = Command::new("wmctrl");
                focus.arg("-a");
                focus
            }
            _ => return Err(ControlError::InvalidRequest("Unknown intent".into())),
        };
        command.arg(target);
    }
    #[cfg(target_os = "macos")]
    {
        command = Command::new("open");
        if intent != "open_url" {
            command.arg("-a");
        }
        command.arg(target);
    }
    #[cfg(target_os = "windows")]
    {
        if intent == "focus_window" {
            command = Command::new("powershell.exe");
            command.env_remove("PSModulePath");
            command.env("DESKDIVE_FOCUS", target).args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "if (!(New-Object -ComObject WScript.Shell).AppActivate($env:DESKDIVE_FOCUS)) { exit 1 }",
            ]);
        } else {
            return Err(ControlError::InvalidRequest(
                "Windows open_url routes directly through desktop::win32::open_url".into(),
            ));
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    return Err(DesktopError::Unavailable(format!("Unsupported intent: {intent}")).into());
    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    Ok(command)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desktop::WindowInfo;
    use image::RgbaImage;
    use tokio::time::Instant;

    fn observation_with_window(window: Option<WindowInfo>) -> Observation {
        Observation {
            observation_id: 1,
            captured_at: Instant::now(),
            bounds: Rect {
                x: 0,
                y: 0,
                width: 64,
                height: 48,
            },
            frame: Arc::new(RgbaImage::new(64, 48)),
            monitors: Vec::new(),
            active_window: window,
            pointer: None,
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn native_commands_keep_targets_in_one_argument() {
        for (intent, target, program, args) in [
            (
                "open_url",
                "https://example.org/?a=1&b=2",
                "xdg-open",
                vec!["https://example.org/?a=1&b=2"],
            ),
            (
                "launch_app",
                "org.example.Editor",
                "gtk-launch",
                vec!["org.example.Editor"],
            ),
            (
                "focus_window",
                "Draft & Notes",
                "wmctrl",
                vec!["-a", "Draft & Notes"],
            ),
        ] {
            let command = launcher(intent, target).unwrap();
            assert_eq!(command.as_std().get_program(), program);
            assert_eq!(command.as_std().get_args().collect::<Vec<_>>(), args);
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_focus_uses_powershell_and_open_url_routes_directly() {
        let focus = launcher("focus_window", "Notepad").unwrap();
        let focus_cmd = focus.as_std();
        assert_eq!(focus_cmd.get_program(), "powershell.exe");
        let focus_envs: Vec<_> = focus_cmd.get_envs().collect();
        assert!(focus_envs.contains(&(std::ffi::OsStr::new("PSModulePath"), None)));
        assert!(validate_url("https://example.org/search?a=1&b=2").is_ok());
        assert!(matches!(
            launcher("open_url", "https://example.org"),
            Err(ControlError::InvalidRequest(_))
        ));
        assert!(crate::desktop::win32_plan::app_target(r#""C:\Tools\My App.exe""#).is_ok());
    }

    #[test]
    fn invalid_targets_are_rejected_before_creating_a_native_command() {
        for (intent, target) in [
            ("open_url", "file:///tmp/document"),
            ("open_url", "text without a scheme"),
            ("launch_app", "/tmp/program"),
            ("launch_app", "-h"),
            ("launch_app", " -h"),
            ("focus_window", "  "),
            ("focus_window", "foo\nbar"),
        ] {
            assert!(matches!(
                launcher(intent, target),
                Err(ControlError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn verify_focused_window_id_rejects_wrong_instance_even_with_matching_title() {
        let exact = observation_with_window(Some(WindowInfo {
            id: "0x200".into(),
            title: "Editor".into(),
            app: Some("editor.exe".into()),
            editable: None,
            bounds: None,
        }));
        assert!(matches!(
            verify_focused_window_id(&exact, "0x200"),
            Verdict::Confirmed { .. }
        ));

        let same_title_other_id = observation_with_window(Some(WindowInfo {
            id: "0x100".into(),
            title: "Editor".into(),
            app: Some("editor.exe".into()),
            editable: None,
            bounds: None,
        }));
        assert!(matches!(
            verify_focused_window_id(&same_title_other_id, "0x200"),
            Verdict::Contradicted { .. }
        ));

        let substring_title_other_id = observation_with_window(Some(WindowInfo {
            id: "0x101".into(),
            title: "Editor tips".into(),
            app: Some("chrome.exe".into()),
            editable: None,
            bounds: None,
        }));
        assert!(matches!(
            verify_focused_window_id(&substring_title_other_id, "0x200"),
            Verdict::Contradicted { .. }
        ));

        let missing = observation_with_window(None);
        assert!(matches!(
            verify_focused_window_id(&missing, "0x200"),
            Verdict::Uncertain { .. }
        ));
    }

    #[test]
    fn validate_focus_target_allows_tabbed_titles_while_launcher_stays_strict() {
        assert!(validate_focus_target("Ubuntu   24.04\t[Running]").is_ok());
        assert!(validate_focus_target("- Notes").is_ok());
        for bad in ["  ", "foo\nbar", "foo\rbar", "foo\0bar"] {
            assert!(matches!(
                validate_focus_target(bad),
                Err(ControlError::InvalidRequest(_))
            ));
        }
        assert!(matches!(
            launcher("focus_window", "Ubuntu   24.04\t[Running]"),
            Err(ControlError::InvalidRequest(_))
        ));
    }
}
