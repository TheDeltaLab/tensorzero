// Modified by Delta-AI under Apache 2.0
//! End-to-end tests for the OpenAI Realtime endpoint (`GET /v1/realtime`).
//!
//! Two layers:
//! - The HTTP / routing checks run against an in-process gateway with a small
//!   self-contained config, so they never reach an upstream provider.
//! - The live turn tests connect to a running gateway (the shared e2e gateway,
//!   or an in-process one) and only run when `GOOGLE_AI_STUDIO_API_KEY` is set.

#![expect(clippy::print_stdout)]

use std::time::Duration;

use futures::{SinkExt, Stream, StreamExt};
use googletest::prelude::*;
use reqwest::StatusCode;
use serde_json::{Value, json};
use tempfile::NamedTempFile;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use crate::common::get_gateway_endpoint;
use tensorzero_core::utils::gateway::start_openai_compatible_gateway;

/// A gateway config that only needs an environment variable for the Google key
/// (never verified at load time) and has a dummy model for the
/// "does not support realtime" branch.
const REALTIME_TEST_CONFIG: &str = r#"
[models."gemini-live-1"]
routing = ["google_ai_studio_gemini"]

[models."gemini-live-1".providers.google_ai_studio_gemini]
type = "google_ai_studio_gemini"
model_name = "gemini-live-1"
api_key_location = "env::GOOGLE_AI_STUDIO_API_KEY"

[models.echo]
routing = ["dummy"]

[models.echo.providers.dummy]
type = "dummy"
model_name = "echo"

[gateway.observability]
enabled = false
"#;

/// Starts an in-process gateway that serves the OpenAI-compatible routes
/// (`/v1/realtime` included) and returns its base URL.
async fn start_realtime_gateway() -> (String, tensorzero_core::utils::gateway::ShutdownHandle) {
    let config = NamedTempFile::new().expect("temp config");
    std::fs::write(config.path(), REALTIME_TEST_CONFIG).expect("write temp config");
    let (addr, shutdown) = start_openai_compatible_gateway(
        Some(config.path().to_string_lossy().to_string()),
        None,
        None,
        None,
    )
    .await
    .expect("in-process gateway should start");
    (format!("http://{addr}"), shutdown)
}

fn ws_url(http_base: &str, query: &str) -> String {
    format!(
        "{}/v1/realtime?{query}",
        http_base.replace("http://", "ws://")
    )
}

/// Reads the next server event of `event_type`, skipping everything else.
async fn wait_for_event<S>(stream: &mut S, event_type: &str, timeout: Duration) -> Value
where
    S: Stream<Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let frame = tokio::time::timeout(remaining, stream.next())
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for `{event_type}`"))
            .expect("websocket closed while waiting")
            .expect("websocket frame error");
        if let Message::Close(frame) = &frame {
            panic!("websocket closed before `{event_type}`: {frame:?}");
        }
        let Message::Text(text) = &frame else {
            continue;
        };
        let value: Value = serde_json::from_str(text).expect("server sends JSON");
        if value["type"] == event_type {
            return value;
        }
    }
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_realtime_preflight_rejections() {
    let (base, _shutdown) = start_realtime_gateway().await;
    let client = reqwest::Client::new();

    let cases = [
        ("/v1/realtime", StatusCode::BAD_REQUEST, "invalid_request"),
        (
            "/v1/realtime?model=does-not-exist",
            StatusCode::NOT_FOUND,
            "model_not_found",
        ),
        (
            "/v1/realtime?model=tensorzero%3A%3Afunction_name%3A%3Afoo",
            StatusCode::BAD_REQUEST,
            "invalid_request",
        ),
        (
            "/v1/realtime?model=echo",
            StatusCode::BAD_REQUEST,
            "model_not_supported",
        ),
        (
            "/openai/v1/realtime?model=echo",
            StatusCode::BAD_REQUEST,
            "model_not_supported",
        ),
    ];
    for (path, expected_status, expected_code) in cases {
        let response = client
            .get(format!("{base}{path}"))
            .send()
            .await
            .expect("request should be sent");
        expect_eq!(response.status(), expected_status, "status for {path}");
        let body: Value = response.json().await.expect("error body is JSON");
        expect_eq!(body["error"]["code"], expected_code, "code for {path}");
        expect_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty())
        );
    }
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_realtime_session_created_and_validation() {
    let (base, _shutdown) = start_realtime_gateway().await;
    let (mut socket, _response) =
        tokio_tungstenite::connect_async(ws_url(&base, "model=gemini-live-1"))
            .await
            .expect("websocket should connect");

    let created = wait_for_event(&mut socket, "session.created", Duration::from_secs(10)).await;
    expect_eq!(created["session"]["type"], "realtime");
    expect_eq!(created["session"]["model"], "gemini-live-1");
    let conversation =
        wait_for_event(&mut socket, "conversation.created", Duration::from_secs(10)).await;
    assert!(
        conversation["conversation"]["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("conv_"))
    );

    // Malformed frames come back as error events and keep the session open.
    socket
        .send(Message::text("not json"))
        .await
        .expect("send malformed frame");
    let error = wait_for_event(&mut socket, "error", Duration::from_secs(10)).await;
    expect_eq!(error["error"]["code"], "invalid_event");

    // g711 is rejected while the session stays usable.
    socket
        .send(Message::text(
            json!({"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcmu"}}}}})
                .to_string(),
        ))
        .await
        .expect("send session.update");
    let error = wait_for_event(&mut socket, "error", Duration::from_secs(10)).await;
    expect_eq!(error["error"]["code"], "unsupported_audio_format");

    socket.close(None).await.expect("close");
}

/// A live text turn through the real upstream. Only runs when the Google AI
/// Studio key is available to the gateway process.
#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_realtime_live_text_turn() {
    if std::env::var("GOOGLE_AI_STUDIO_API_KEY").is_err() {
        println!("skipping: GOOGLE_AI_STUDIO_API_KEY is not set");
        return;
    }
    let url = get_gateway_endpoint("/v1/realtime?model=gemini-live-1")
        .to_string()
        .replace("http://", "ws://");
    let (mut socket, _response) = tokio_tungstenite::connect_async(&url)
        .await
        .expect("websocket should connect");
    let _created = wait_for_event(&mut socket, "session.created", Duration::from_secs(10)).await;

    socket
        .send(Message::text(
            json!({"type": "session.update", "session": {"instructions": "Answer in one short word.", "output_modalities": ["text"]}})
                .to_string(),
        ))
        .await
        .expect("send session.update");
    let _updated = wait_for_event(&mut socket, "session.updated", Duration::from_secs(30)).await;

    socket
        .send(Message::text(
            json!({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say pong"}]}})
                .to_string(),
        ))
        .await
        .expect("send item");
    socket
        .send(Message::text(
            json!({"type": "response.create"}).to_string(),
        ))
        .await
        .expect("send response.create");

    let done = wait_for_event(&mut socket, "response.done", Duration::from_secs(60)).await;
    expect_eq!(done["response"]["status"], "completed");
    assert!(
        done["response"]["usage"]["input_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0)
    );
    assert!(
        done["response"]["usage"]["output_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0)
    );
    socket.close(None).await.expect("close");
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_realtime_client_secrets_issues_a_token() {
    let (base, _shutdown) = start_realtime_gateway().await;
    let client = reqwest::Client::new();

    let response = client
        .post(format!("{base}/v1/realtime/client_secrets"))
        .json(&json!({
            "session": {
                "type": "realtime",
                "model": "gemini-live-1",
                "instructions": "Be terse.",
                "output_modalities": ["text"],
            },
            "expires_after": {"anchor": "created_at", "seconds": 120},
        }))
        .send()
        .await
        .expect("request should be sent");
    expect_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await.expect("token response is JSON");
    let token = body["value"].as_str().expect("token has a value");
    assert!(token.starts_with("ek_"));
    let expires_at = body["expires_at"].as_i64().expect("expires_at is a number");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_secs() as i64;
    assert!((expires_at - now - 120).abs() <= 5);
    expect_eq!(body["session"]["model"], "gemini-live-1");
    expect_eq!(body["session"]["instructions"], "Be terse.");
    expect_eq!(body["session"]["output_modalities"], json!(["text"]));
    expect_eq!(body["session"]["expires_at"], expires_at);

    // The `/openai/v1` alias mints tokens too, with the default lifetime.
    let response = client
        .post(format!("{base}/openai/v1/realtime/client_secrets"))
        .json(&json!({"session": {"model": "gemini-live-1"}}))
        .send()
        .await
        .expect("request should be sent");
    expect_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await.expect("token response is JSON");
    let default_expires_at = body["expires_at"].as_i64().expect("expires_at is a number");
    assert!((default_expires_at - now - 1800).abs() <= 5);

    // Unknown models and models without a realtime provider are rejected.
    let response = client
        .post(format!("{base}/v1/realtime/client_secrets"))
        .json(&json!({"session": {"model": "does-not-exist"}}))
        .send()
        .await
        .expect("request should be sent");
    expect_eq!(response.status(), StatusCode::NOT_FOUND);
    let response = client
        .post(format!("{base}/v1/realtime/client_secrets"))
        .json(&json!({"session": {"model": "echo"}}))
        .send()
        .await
        .expect("request should be sent");
    expect_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: Value = response.json().await.expect("error body is JSON");
    expect_eq!(body["error"]["code"], "model_not_supported");

    // Out-of-range lifetimes and missing fields are bad requests.
    let response = client
        .post(format!("{base}/v1/realtime/client_secrets"))
        .json(&json!({"session": {"model": "gemini-live-1"}, "expires_after": {"seconds": 1}}))
        .send()
        .await
        .expect("request should be sent");
    expect_eq!(response.status(), StatusCode::BAD_REQUEST);
    let response = client
        .post(format!("{base}/v1/realtime/client_secrets"))
        .json(&json!({"expires_after": {"seconds": 60}}))
        .send()
        .await
        .expect("request should be sent");
    expect_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// With gateway auth disabled the auth middleware never runs, but an ephemeral
/// token presented on the WebSocket must still be validated and its locked
/// session applied.
#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_realtime_ephemeral_token_works_without_auth_middleware() {
    let (base, _shutdown) = start_realtime_gateway().await;
    let client = reqwest::Client::new();
    let response = client
        .post(format!("{base}/v1/realtime/client_secrets"))
        .json(&json!({
            "session": {
                "type": "realtime",
                "model": "gemini-live-1",
                "instructions": "Token instructions.",
                "output_modalities": ["text"],
            },
        }))
        .send()
        .await
        .expect("request should be sent");
    expect_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await.expect("token response is JSON");
    let token = body["value"]
        .as_str()
        .expect("token has a value")
        .to_string();

    // Connect with the token as the subprotocol, like a browser would.
    let mut request = ws_url(&base, "model=gemini-live-1")
        .into_client_request()
        .expect("client request");
    request.headers_mut().insert(
        "sec-websocket-protocol",
        format!("realtime, openai-insecure-api-key.{token}")
            .parse()
            .expect("header value"),
    );
    let (mut socket, upgrade) = tokio_tungstenite::connect_async(request)
        .await
        .expect("websocket should connect");
    expect_eq!(
        upgrade
            .headers()
            .get("sec-websocket-protocol")
            .and_then(|v| v.to_str().ok()),
        Some("realtime"),
        "server prefers the plain realtime subprotocol over echoing the token"
    );
    let created = wait_for_event(&mut socket, "session.created", Duration::from_secs(10)).await;
    expect_eq!(created["session"]["instructions"], "Token instructions.");
    expect_eq!(created["session"]["output_modalities"], json!(["text"]));

    // Locked fields cannot be overridden.
    socket
        .send(Message::text(
            json!({"type": "session.update", "session": {"instructions": "hijack"}}).to_string(),
        ))
        .await
        .expect("send session.update");
    let error = wait_for_event(&mut socket, "error", Duration::from_secs(10)).await;
    expect_eq!(error["error"]["code"], "locked_session_field");
    socket.close(None).await.expect("close");

    // An unknown token is rejected before the upgrade.
    let mut request = ws_url(&base, "model=gemini-live-1")
        .into_client_request()
        .expect("client request");
    request.headers_mut().insert(
        "sec-websocket-protocol",
        "realtime, openai-insecure-api-key.ek_unknown"
            .parse()
            .expect("header value"),
    );
    let error = tokio_tungstenite::connect_async(request)
        .await
        .expect_err("bad token should be rejected");
    let message = error.to_string();
    assert!(
        message.contains("401") || message.contains("Unauthorized"),
        "unexpected rejection: {message}"
    );
}
