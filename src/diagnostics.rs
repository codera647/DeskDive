//! Local checks, direct public probes and opt-in routed model diagnostics.
use crate::{
    desktop::DesktopBackend,
    overlay::{Overlay, OverlayError},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HudSelfCheck {
    pub captured: bool,
    pub hud_visible: bool,
    pub capture_excluded: bool,
    pub monitor_healthy: bool,
}

use crate::{
    config::{AppConfig, CredentialsStore, ProviderConfig, SecretValue},
    desktop::{CaptureRequest, NormPoint, platform_desktop},
    i18n::{I18nCatalog, MsgKey},
    models::{ModelError, routing},
    overlay::{
        CaptureStrategy, HudContext, HudOptions, OverlayShape, PillState, Scene,
        platform_overlay_with_options,
    },
};

pub async fn hud_self_check(
    desktop: &dyn DesktopBackend,
    overlay: &dyn Overlay,
) -> Result<HudSelfCheck, OverlayError> {
    check(
        desktop,
        overlay,
        I18nCatalog::detect(),
        CaptureRequest::default(),
    )
    .await
}

async fn check(
    desktop: &dyn DesktopBackend,
    overlay: &dyn Overlay,
    catalog: I18nCatalog,
    request: CaptureRequest,
) -> Result<HudSelfCheck, OverlayError> {
    let obs = desktop
        .observe(request.clone())
        .await
        .map_err(|e| OverlayError::Backend(e.to_string()))?;
    let to = NormPoint { x: 0.5, y: 0.45 };
    let mut scene = Scene {
        revision: 1,
        bounds: obs.bounds,
        pill: PillState::Ready,
        shapes: vec![
            OverlayShape::Arrow {
                from: NormPoint { x: 0.38, y: 0.58 },
                to,
            },
            OverlayShape::Label {
                at: to,
                text: catalog.text(MsgKey::Ready).into(),
            },
        ],
    };
    use futures::{FutureExt, StreamExt};
    let mut events = desktop.events();
    let monitor_stream_live = !matches!(
        events.next().now_or_never(),
        Some(None) | Some(Some(Err(_)))
    );
    drop(events);
    let shown = overlay
        .present_hud(scene.clone(), HudContext::default())
        .await;
    let mut captured = !obs.frame.is_empty();
    let capture_excluded = if shown.is_ok() {
        let hide_ok = overlay.hide_for_capture().await.is_ok();
        let strategy = overlay.hud_diagnostics().map(|(_, s)| s);
        let excluded = if hide_ok
            && matches!(
                strategy,
                Some(
                    CaptureStrategy::Native | CaptureStrategy::Hide | CaptureStrategy::Reconstruct
                )
            ) {
            if let Ok(post) = desktop.observe(request).await {
                captured &= !post.frame.is_empty();
                !post.frame.is_empty() && post.bounds == obs.bounds
            } else {
                false
            }
        } else {
            false
        };
        let _ = overlay.restore_after_capture().await;
        tokio::time::sleep(std::time::Duration::from_millis(750)).await;
        excluded
    } else {
        false
    };
    scene.shapes.clear();
    scene.revision += 1;
    overlay.present_hud(scene, HudContext::default()).await?;
    shown?;
    Ok(HudSelfCheck {
        captured,
        hud_visible: true,
        capture_excluded,
        monitor_healthy: desktop.capabilities().physical_input_monitoring && monitor_stream_live,
    })
}

#[cfg(target_os = "linux")]
fn unavailable_hud_message(outcome: &crate::session::Outcome) -> &'static str {
    if matches!(
        outcome,
        crate::session::Outcome::Ready { control, .. }
            if control.backend == crate::session::Session::Wayland
    ) {
        "native Wayland overlay requires zwlr_layer_shell_v1 (stock GNOME Wayland runs capture/terminal-only; --session x11 applies only on Xorg or unmasked XWayland windows)"
    } else {
        "native HUD unavailable"
    }
}

pub async fn run_local_self_check(
    config: &AppConfig,
    hud: HudOptions,
) -> Result<HudSelfCheck, Box<dyn std::error::Error + Send + Sync>> {
    let desktop = platform_desktop()?;
    desktop.configure_visibility(&config.privacy)?;
    desktop.configure_boundaries(&config.boundaries);
    let catalog = I18nCatalog::new(hud.locale);
    let overlay = platform_overlay_with_options(hud)?;
    // The platform factory also serves capture-only sessions with a no-op overlay.
    if !overlay.is_visible_surface() {
        #[cfg(target_os = "linux")]
        return Err(OverlayError::Unavailable(
            unavailable_hud_message(&crate::session::resolve()).into(),
        )
        .into());
        #[cfg(not(target_os = "linux"))]
        return Err(OverlayError::Unavailable("native HUD unavailable".into()).into());
    }
    Ok(check(
        desktop.as_ref(),
        overlay.as_ref(),
        catalog,
        CaptureRequest {
            monitor_id: config.control.monitor_id.clone(),
            ..Default::default()
        },
    )
    .await?)
}

use std::{io, time::Duration};
use tokio::time::timeout;
use url::Url;

pub const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Advertised device types only. A successful read grants no input permissions.
#[cfg(all(target_os = "linux", feature = "wayland"))]
pub async fn remote_desktop_device_types() -> Option<u32> {
    timeout(PROBE_TIMEOUT, async {
        let bus = zbus::Connection::session().await.ok()?;
        let reply = bus
            .call_method(
                Some("org.freedesktop.portal.Desktop"),
                "/org/freedesktop/portal/desktop",
                Some("org.freedesktop.DBus.Properties"),
                "Get",
                &(
                    "org.freedesktop.portal.RemoteDesktop",
                    "AvailableDeviceTypes",
                ),
            )
            .await
            .ok()?;
        match reply.body().deserialize().ok()? {
            zbus::Variant::U32(mask) => Some(mask),
            _ => None,
        }
    })
    .await
    .ok()
    .flatten()
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ProbeFailure {
    #[error("Invalid endpoint")]
    Endpoint,
    #[error("DNS lookup failed")]
    Dns,
    #[error("TCP connection failed")]
    Tcp,
    #[error("TLS handshake failed")]
    Tls,
    #[error("HTTP request failed")]
    Http,
    #[error("HTTP status {0}")]
    Status(u16),
    #[error("WS handshake failed")]
    WebSocket,
    #[error("WS handshake failed (HTTP status {0})")]
    WebSocketStatus(u16),
}

/// Retain protocol information while resolving an unauthenticated diagnostic URL.
pub fn public_probe_url(profile: &crate::models::ProfileConfig) -> Result<Url, ModelError> {
    let mut url = profile.probe_url()?;
    url.set_query(None);
    if profile.adapter == "ollama" {
        url = models_url(&url, Some("ollama"));
    }
    Ok(url)
}

fn ollama_catalog_url(url: &Url) -> Option<Url> {
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    let path = url.path().trim_end_matches('/');
    let ollama_path = ["/api/chat", "/api/tags"]
        .iter()
        .any(|suffix| path.ends_with(suffix))
        || (url.port() == Some(11434) && (path.is_empty() || path.ends_with("/api")));
    ollama_path.then(|| models_url(url, Some("ollama")))
}

// Resolve once and pin a single address. Neither redirects nor the HTTP client's
// protocol retries may turn a failed attempt into a successful diagnostic.
pub async fn probe(url: &Url) -> Result<(), ProbeFailure> {
    use ProbeFailure::*;
    use tokio::net::{TcpStream, lookup_host};
    use tokio_tungstenite::tungstenite::Error as WsError;
    if !matches!(url.scheme(), "http" | "https" | "ws" | "wss")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(Endpoint);
    }
    let catalog = ollama_catalog_url(url);
    let url = catalog.as_ref().unwrap_or(url);
    let host = url.host_str().ok_or(Endpoint)?.trim_matches(['[', ']']);
    let port = url.port_or_known_default().ok_or(Endpoint)?;
    let addr = timeout(PROBE_TIMEOUT, lookup_host((host, port)))
        .await
        .map_err(|_| Dns)?
        .map_err(|_| Dns)?
        .next()
        .ok_or(Dns)?;
    if matches!(url.scheme(), "ws" | "wss") {
        let stream = timeout(PROBE_TIMEOUT, TcpStream::connect(addr))
            .await
            .map_err(|_| Tcp)?
            .map_err(|_| Tcp)?;
        let handshake = tokio_tungstenite::client_async_tls(url.as_str(), stream);
        return match timeout(PROBE_TIMEOUT, handshake).await {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(WsError::Http(response))) => Err(WebSocketStatus(response.status().as_u16())),
            Ok(Err(WsError::Tls(_))) => Err(Tls),
            Ok(Err(WsError::Io(_))) | Err(_) if url.scheme() == "wss" => Err(Tls),
            _ => Err(WebSocket),
        };
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .resolve(host, addr)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(PROBE_TIMEOUT)
        .build()
        .map_err(|_| Http)?;
    let response = client
        .get(url.clone())
        .send()
        .await
        .map_err(|e| http_failure(url, e))?;
    let status = response.status();
    if catalog.is_some() {
        return if status.is_success() {
            Ok(())
        } else {
            Err(Status(status.as_u16()))
        };
    }
    if status.is_success()
        || status == reqwest::StatusCode::METHOD_NOT_ALLOWED
            && response
                .headers()
                .get_all(reqwest::header::ALLOW)
                .iter()
                .any(|v| {
                    v.to_str().is_ok_and(|methods| {
                        methods
                            .split(',')
                            .any(|m| m.trim().eq_ignore_ascii_case("POST"))
                    })
                })
    {
        return Ok(());
    }
    // Holo and VLX expose POST-only inference routes. Check liveness
    // without submitting a synthetic inference or resending credentials.
    if matches!(status.as_u16(), 404 | 405) {
        let sibling = (url.path() != "/").then(|| models_url(url, None));
        let mut health = url.clone();
        health.set_path("/healthz");
        for candidate in sibling
            .into_iter()
            .chain((health != *url).then_some(health))
            .filter(|candidate| candidate != url)
        {
            if client
                .get(candidate)
                .send()
                .await
                .map_err(|_| Http)?
                .status()
                .is_success()
            {
                return Ok(());
            }
        }
    }
    Err(Status(status.as_u16()))
}

fn http_failure(url: &Url, error: reqwest::Error) -> ProbeFailure {
    use ProbeFailure::*;
    if !error.is_connect() {
        return Http;
    }
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        if let Some(io) = cause.downcast_ref::<io::Error>() {
            return match io.kind() {
                io::ErrorKind::ConnectionRefused
                | io::ErrorKind::NetworkUnreachable
                | io::ErrorKind::HostUnreachable
                | io::ErrorKind::AddrNotAvailable => Tcp,
                _ if url.scheme() == "https" => Tls,
                _ => Tcp,
            };
        }
        source = cause.source();
    }
    // A rejected proxy CONNECT can fail before the TLS handshake starts.
    Http
}

/// A versioned base (including /v1beta/) is a directory, even without a
/// trailing slash. A complete inference path has a sibling catalog.
fn models_url(url: &Url, adapter: Option<&str>) -> Url {
    let path = url.path().trim_end_matches('/');
    let (parent, last) = path.rsplit_once('/').unwrap_or_default();
    let versioned = last
        .strip_prefix('v')
        .is_some_and(|v| v.starts_with(|c: char| c.is_ascii_digit()));
    let catalog = match adapter {
        Some("ollama") => {
            let base = path
                .strip_suffix("/api/chat")
                .or_else(|| path.strip_suffix("/api/tags"))
                .or_else(|| path.strip_suffix("/api"))
                .unwrap_or(path);
            format!("{base}/api/tags")
        }
        Some("gemini-http") if !versioned => match path.rsplit_once("/models/") {
            Some((prefix, method)) if method.ends_with(":generateContent") => {
                format!("{prefix}/models")
            }
            _ => format!("{path}/v1beta/models"),
        },
        // Never move a credential up from an arbitrary gateway prefix.
        Some(_) => {
            let base = [
                "/chat/completions",
                "/audio/transcriptions",
                "/responses",
                "/messages",
                "/decider",
                "/systemone",
                "/models",
            ]
            .iter()
            .find_map(|suffix| path.strip_suffix(suffix))
            .unwrap_or(path);
            format!("{base}/models")
        }
        None if versioned => format!("{path}/models"),
        _ => {
            let base = parent.strip_suffix("/chat").unwrap_or(parent);
            format!("{base}/models")
        }
    };
    let mut url = url.clone();
    url.set_path(&catalog);
    url
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelEvidence {
    Unknown,
    Listed,
    NotListed,
    SessionAccepted,
    SessionFailed,
}

/// A response proves reachability even if the request was rejected. Catalog
/// membership alone never establishes that a model can run a session.
#[derive(Debug, PartialEq, Eq)]
pub struct RoutedProbe {
    pub status: u16,
    /// None for keyless access or no conclusive authentication response.
    pub authenticated: Option<bool>,
    /// None when the protocol has no catalog check.
    pub catalog: Option<bool>,
    pub model: ModelEvidence,
}

#[derive(Debug, thiserror::Error)]
pub enum RoutedProbeError {
    #[error("Credentials unavailable")]
    Credentials,
    #[error(transparent)]
    Request(#[from] ProbeFailure),
}

/// Probe one active provider with its credentials. No inference, redirects,
/// retries, direct fallback, or provider-supplied strings in the result.
pub async fn probe_routed(
    provider: &ProviderConfig,
    store: &dyn CredentialsStore,
) -> Result<RoutedProbe, RoutedProbeError> {
    let provider = provider
        .resolved_access()
        .map_err(|_| ProbeFailure::Endpoint)?;
    let profile = provider.profile();
    let url = profile.probe_url().map_err(|_| ProbeFailure::Endpoint)?;
    let (key, _) = store
        .resolve(&provider)
        .map_err(|_| RoutedProbeError::Credentials)?;
    let key = key.as_ref().map(SecretValue::expose);
    let (status, catalog, model) = if matches!(url.scheme(), "ws" | "wss") {
        match routing::probe_socket(&profile, (&provider).into(), url, key, PROBE_TIMEOUT).await {
            Ok(accepted) => {
                let model = match accepted {
                    Some(true) => ModelEvidence::SessionAccepted,
                    Some(false) => ModelEvidence::SessionFailed,
                    None => ModelEvidence::Unknown,
                };
                (101, None, model)
            }
            Err(ModelError::Http { status, .. }) => (status, None, ModelEvidence::Unknown),
            Err(_) => return Err(ProbeFailure::WebSocket.into()),
        }
    } else {
        let catalog = models_url(&url, Some(&profile.adapter));
        let response = routing::Transport::catalog_request(
            &catalog,
            key,
            &profile.adapter,
            &provider.http_headers,
        )
        .map_err(|_| ProbeFailure::Http)?
        .timeout(PROBE_TIMEOUT)
        .send()
        .await
        .map_err(|e| http_failure(&url, e))?;
        let status = response.status();
        let evidence = if status.is_success() {
            catalog_evidence(response, crate::config::effective_model_id(&provider)).await
        } else {
            None
        };
        (
            status.as_u16(),
            Some(evidence.is_some()),
            evidence.unwrap_or(ModelEvidence::Unknown),
        )
    };
    let authenticated = match status {
        407 => return Err(ProbeFailure::Status(407).into()),
        401 | 403 => Some(false),
        _ if catalog == Some(true) || model == ModelEvidence::SessionAccepted => key.map(|_| true),
        _ => None,
    };
    Ok(RoutedProbe {
        status,
        authenticated,
        catalog,
        model,
    })
}

async fn catalog_evidence(
    mut response: reqwest::Response,
    model: Option<&str>,
) -> Option<ModelEvidence> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if body.len() + chunk.len() > 1024 * 1024 {
            return None;
        }
        body.extend_from_slice(&chunk);
    }
    let value: serde_json::Value = serde_json::from_slice(&body).ok()?;
    let entries = value
        .get("data")
        .or_else(|| value.get("models"))?
        .as_array()?;
    let Some(model) = model else {
        return Some(ModelEvidence::Unknown);
    };
    for item in entries {
        let id = item
            .get("id")
            .or_else(|| item.get("name"))
            .or_else(|| item.get("model"))?
            .as_str()?;
        if id == model || id.strip_prefix("models/") == Some(model) {
            return Some(ModelEvidence::Listed);
        }
    }
    Some(ModelEvidence::NotListed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        desktop::FakeDesktop,
        overlay::{Overlay, OverlayEvent, PresentationSlot},
    };
    use futures::{future::BoxFuture, stream::BoxStream};

    #[test]
    fn authenticated_catalog_preserves_the_gateway_prefix() {
        for (adapter, path, expected) in [
            ("openai-compat", "/tenant/team", "/tenant/team/models"),
            ("openai-compat", "/tenant/v1/", "/tenant/v1/models"),
            (
                "openai-compat",
                "/tenant/v1/chat/completions",
                "/tenant/v1/models",
            ),
            ("gemini-http", "/tenant/v1beta", "/tenant/v1beta/models"),
            ("ollama", "/tenant/api/chat", "/tenant/api/tags"),
        ] {
            let url = Url::parse(&format!("https://example.test{path}")).unwrap();
            assert_eq!(models_url(&url, Some(adapter)).path(), expected);
        }
    }

    #[tokio::test]
    async fn ollama_public_and_routed_probes_get_the_same_catalog_only_once() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let store = crate::config::EnvFileStore::new("unused");
        for (prefix, suffix) in [
            ("/tenant/team", ""),
            ("/tenant/team", "/"),
            ("/tenant/team", "/api"),
            ("/tenant/team", "/api/chat"),
            ("/tenant/team", "/api/tags/"),
            ("", "/api/tags"),
        ] {
            let provider = ProviderConfig {
                kind: "ollama".into(),
                endpoint: Some(format!(
                    "http://{}{prefix}{suffix}",
                    listener.local_addr().unwrap()
                )),
                model: Some("selected".into()),
                ..Default::default()
            };
            let serve = || async {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0; 2048];
                let n = socket.read(&mut request).await.unwrap();
                assert!(request[..n].starts_with(format!("GET {prefix}/api/tags ").as_bytes()));
                socket
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await
                    .unwrap();
            };
            let url = public_probe_url(&provider.profile()).unwrap();
            let ((), result) = tokio::join!(serve(), probe(&url));
            assert_eq!(result, Err(ProbeFailure::Status(404)));
            let ((), result) = tokio::join!(serve(), probe_routed(&provider, &store));
            assert_eq!(result.unwrap().status, 404);
        }
        assert!(
            timeout(std::time::Duration::from_millis(30), listener.accept())
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn non_ollama_api_prefix_does_not_probe_ollama_tags_and_uses_normal_fallbacks() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        for (ok_path, expected) in [
            ("/proxy/api/tags", Err(ProbeFailure::Status(404))),
            ("/proxy/api/", Ok(())),
            ("/proxy/models", Ok(())),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let provider = ProviderConfig {
                kind: "openai-compat".into(),
                endpoint: Some(format!(
                    "http://{}/proxy/api/",
                    listener.local_addr().unwrap()
                )),
                model: Some("selected".into()),
                ..Default::default()
            };
            let url = public_probe_url(&provider.profile()).unwrap();
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
            let server = tokio::spawn(async move {
                while let Ok((mut socket, _)) = listener.accept().await {
                    let mut buf = [0; 2048];
                    let Ok(n) = socket.read(&mut buf).await else {
                        break;
                    };
                    if n == 0 {
                        continue;
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or_default()
                        .to_owned();
                    let status = if path == ok_path {
                        "200 OK"
                    } else {
                        "404 Not Found"
                    };
                    let _ = tx.send(path);
                    let reply = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = socket.write_all(reply.as_bytes()).await;
                }
            });
            let result = probe(&url).await;
            server.abort();
            let mut seen = Vec::new();
            while let Ok(path) = rx.try_recv() {
                seen.push(path);
            }
            assert_eq!(result, expected, "ok_path={ok_path}, seen={seen:?}");
            assert!(
                !seen.iter().any(|p| p == "/proxy/api/tags"),
                "unexpected /api/tags probe for non-Ollama endpoint: {seen:?}"
            );
        }
    }

    #[test]
    fn ollama_catalog_heuristic_skips_non_ollama_routes_on_default_port() {
        for raw in [
            "http://127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/v1/chat/completions",
            "http://127.0.0.1:18761/proxy/api",
            "http://127.0.0.1:18761/proxy/api/",
        ] {
            let url = Url::parse(raw).unwrap();
            assert_eq!(ollama_catalog_url(&url), None, "{raw}");
        }
        for (raw, expected_path) in [
            ("http://127.0.0.1:11434", "/api/tags"),
            ("http://127.0.0.1:11434/", "/api/tags"),
            ("http://127.0.0.1:11434/api", "/api/tags"),
            ("http://127.0.0.1:11434/api/", "/api/tags"),
            ("http://127.0.0.1:18761/proxy/api/chat", "/proxy/api/tags"),
            ("http://127.0.0.1:18761/proxy/api/tags", "/proxy/api/tags"),
        ] {
            let url = Url::parse(raw).unwrap();
            assert_eq!(
                ollama_catalog_url(&url).as_ref().map(Url::path),
                Some(expected_path),
                "{raw}"
            );
        }
    }

    #[tokio::test]
    async fn routed_http_separates_response_auth_catalog_and_model_evidence() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let origin = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let provider = ProviderConfig {
            kind: "openai-compat".into(),
            endpoint: Some(format!(
                "http://{}/v1/chat/completions",
                origin.local_addr().unwrap()
            )),
            model: Some("chosen".into()),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            ..Default::default()
        };
        let store = crate::config::EnvFileStore::new("unused");
        for (status, body, authenticated, catalog, model) in [
            (
                401,
                "private response",
                Some(false),
                false,
                ModelEvidence::Unknown,
            ),
            (302, "", None, false, ModelEvidence::Unknown),
            (200, "not JSON", None, false, ModelEvidence::Unknown),
            (
                200,
                r#"{"data":[{"id":"chosen-other"}]}"#,
                Some(true),
                true,
                ModelEvidence::NotListed,
            ),
        ] {
            let serve = async {
                let (mut socket, _) = origin.accept().await.unwrap();
                let mut buf = [0; 2048];
                let n = socket.read(&mut buf).await.unwrap();
                assert!(buf[..n].starts_with(b"GET /v1/models "));
                let reply = format!(
                    "HTTP/1.1 {status} Test\r\nLocation: /other\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(reply.as_bytes()).await.unwrap();
            };
            let ((), result) = tokio::join!(serve, probe_routed(&provider, &store));
            assert_eq!(
                result.unwrap(),
                RoutedProbe {
                    status,
                    authenticated,
                    catalog: Some(catalog),
                    model
                }
            );
        }
    }

    #[tokio::test]
    async fn an_upgrade_alone_does_not_confirm_a_realtime_model() {
        use futures::SinkExt;
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let provider = ProviderConfig {
            kind: "gemini-live".into(),
            endpoint: Some(format!("ws://{}", origin.local_addr().unwrap())),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            ..Default::default()
        };
        let store = crate::config::EnvFileStore::new("unused");
        let serve = async {
            let (socket, _) = origin.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(socket).await.unwrap();
            ws.send(tokio_tungstenite::tungstenite::Message::text(
                r#"{"error":"private response"}"#,
            ))
            .await
            .unwrap();
        };
        let ((), result) = tokio::join!(serve, probe_routed(&provider, &store));
        let report = result.unwrap();
        assert_eq!(report.status, 101);
        assert_eq!(report.authenticated, None);
        assert_eq!(report.catalog, None);
        assert_eq!(report.model, ModelEvidence::SessionFailed);
    }

    struct StubOverlay {
        slot: PresentationSlot,
        strategy: Option<CaptureStrategy>,
        hide_ok: bool,
    }

    impl StubOverlay {
        fn new(strategy: Option<CaptureStrategy>, hide_ok: bool) -> Self {
            Self {
                slot: PresentationSlot::default(),
                strategy,
                hide_ok,
            }
        }
    }

    impl Overlay for StubOverlay {
        fn presentation_slot(&self) -> &PresentationSlot {
            &self.slot
        }

        fn hud_diagnostics(&self) -> Option<(f32, CaptureStrategy)> {
            self.strategy.map(|strategy| (1.0, strategy))
        }

        fn present(&self, _: Scene) -> BoxFuture<'_, Result<(), OverlayError>> {
            Box::pin(async { Ok(()) })
        }

        fn events(&self) -> BoxStream<'static, Result<OverlayEvent, OverlayError>> {
            Box::pin(futures::stream::pending())
        }

        fn hide_for_capture(&self) -> BoxFuture<'_, Result<(), OverlayError>> {
            let hide_ok = self.hide_ok;
            Box::pin(async move {
                if hide_ok {
                    Ok(())
                } else {
                    Err(OverlayError::Backend("hide failed".into()))
                }
            })
        }

        fn restore_after_capture(&self) -> BoxFuture<'_, Result<(), OverlayError>> {
            Box::pin(async { Ok(()) })
        }
    }

    #[tokio::test(start_paused = true)]
    async fn self_check_acknowledges_verified_hide_fallback_and_rejects_failed_hide_or_missing_diag()
     {
        let desktop = FakeDesktop::new();

        let hide_ok = hud_self_check(
            &desktop,
            &StubOverlay::new(Some(CaptureStrategy::Hide), true),
        )
        .await
        .unwrap();
        assert!(hide_ok.captured && hide_ok.hud_visible && hide_ok.capture_excluded);

        let native_ok = hud_self_check(
            &desktop,
            &StubOverlay::new(Some(CaptureStrategy::Native), true),
        )
        .await
        .unwrap();
        assert!(native_ok.captured && native_ok.hud_visible && native_ok.capture_excluded);

        let hide_failed = hud_self_check(
            &desktop,
            &StubOverlay::new(Some(CaptureStrategy::Hide), false),
        )
        .await
        .unwrap();
        assert!(!hide_failed.capture_excluded);

        let missing_diag = hud_self_check(&desktop, &StubOverlay::new(None, true))
            .await
            .unwrap();
        assert!(!missing_diag.capture_excluded);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wayland_unavailable_message_qualifies_x11_fallback() {
        use crate::session::{Control, How, Outcome, Session};
        let outcome = Outcome::Ready {
            session: Session::Wayland,
            how: How::Requested("--session"),
            control: Control {
                backend: Session::Wayland,
                note: None,
            },
        };
        let msg = unavailable_hud_message(&outcome);
        assert!(msg.contains("zwlr_layer_shell_v1"));
        assert!(msg.contains("unmasked XWayland"));
    }
}
