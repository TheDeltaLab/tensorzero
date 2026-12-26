// Modified by Delta-AI under Apache 2.0
//! Realtime (Gemini Live) transports for the Google AI Studio provider.
//!
//! Both transports speak the neutral `RealtimeClientMessage` /
//! `RealtimeProviderEvent` vocabulary from `tensorzero_inference_types`, so the
//! gateway endpoint does not care which one is in use:
//! - Live Interactions (default): a REST `POST /interactions` creates the
//!   interaction, then a WebSocket at `/interactions/live` carries the events.
//! - BidiGenerateContent (fallback): a single WebSocket opened with a `setup`
//!   frame.
//!
//! Everything upstream is JSON. The only shared wire-level quirk is that Gemini
//! sends its events in *binary* WebSocket frames while accepting text frames
//! from us; [`GeminiSocket`] papers over that.

mod bidi_generate_content;
mod live_interactions;

use std::time::Duration;

use futures::{SinkExt, StreamExt};
use http::StatusCode;
use http::Uri;
use secrecy::ExposeSecret;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_tungstenite::MaybeTlsStream;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::connect_async_tls_with_config;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use super::{GoogleAIStudioGeminiProvider, PROVIDER_TYPE};
use tensorzero_error::{DisplayOrDebugGateway, Error, ErrorDetails};
use tensorzero_http::TensorzeroHttpClient;
use tensorzero_inference_types::realtime::{
    RealtimeAudioFormat, RealtimeClientMessage, RealtimeInferenceProvider, RealtimeProviderRequest,
    RealtimeSession,
};
use tensorzero_types::ApiType;
use tensorzero_types::inference_params::InferenceCredentials;

/// Which Gemini Live protocol carries realtime sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum GeminiRealtimeTransport {
    /// Live Interactions API (v1beta preview): REST create + WebSocket.
    #[default]
    LiveInteractions,
    /// `BidiGenerateContent` WebSocket (GA).
    BidiGenerateContent,
}

pub const GEMINI_LIVE_DUPLEX_1: &str = "gemini-live-duplex-1";

const LIVE_INTERACTIONS_HTTP_BASE: &str = "https://generativelanguage.googleapis.com/v1beta";
const LIVE_INTERACTIONS_WS_URL: &str =
    "wss://generativelanguage.googleapis.com/v1beta/interactions/live";
const BIDI_GENERATE_CONTENT_WS_URL: &str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

/// Upper bound on the WebSocket handshake (TCP + TLS + upgrade).
const WEBSOCKET_CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
/// Upper bound on the first upstream frame after connecting (`interaction.connected`,
/// `setupComplete`).
const SESSION_HELLO_TIMEOUT: Duration = Duration::from_secs(20);
/// Upstream drops (other than an explicit `go away`) we ride out per session.
const MAX_RECONNECTS: u32 = 5;

impl RealtimeInferenceProvider for GoogleAIStudioGeminiProvider {
    async fn connect_realtime<'a>(
        &'a self,
        request: RealtimeProviderRequest<'a>,
        client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
    ) -> Result<RealtimeSession, Error> {
        {
            let api_key = self
                .credentials
                .get_api_key(dynamic_api_keys)
                .map_err(|e| e.log())?
                .expose_secret();
            // The neutral config only ever carries PCM16; the match keeps a
            // future format from silently flowing through as raw PCM.
            match request.config.input_audio_format {
                RealtimeAudioFormat::Pcm16 { .. } => {}
            }
            // The request carries TensorZero's model name; upstream needs the
            // provider's own model id (they differ when the config renames it).
            let request = RealtimeProviderRequest {
                model_name: &self.model_name,
                ..request
            };
            match self.realtime_transport {
                GeminiRealtimeTransport::LiveInteractions => {
                    live_interactions::connect(
                        request,
                        client,
                        LIVE_INTERACTIONS_HTTP_BASE,
                        LIVE_INTERACTIONS_WS_URL,
                        api_key,
                    )
                    .await
                }
                GeminiRealtimeTransport::BidiGenerateContent => {
                    bidi_generate_content::connect(request, BIDI_GENERATE_CONTENT_WS_URL, api_key)
                        .await
                }
            }
        }
    }
}

// =============================================================================
// WebSocket plumbing
// =============================================================================

type TungsteniteError = tokio_tungstenite::tungstenite::Error;

/// A WebSocket connection to Gemini carrying JSON events in both directions.
pub(crate) struct GeminiSocket {
    inner: WebSocketStream<MaybeTlsStream<TcpStream>>,
    /// Status and reason of the close frame received from the peer, if any.
    close_reason: Option<String>,
}

impl GeminiSocket {
    /// Opens the connection with a bounded handshake. `url` must be absolute
    /// (`wss://…`): tungstenite takes the host and TLS mode from it and generates
    /// the handshake headers. `headers` are added to the handshake request.
    ///
    /// Error messages carry only the host and path, never the query (Bidi puts the
    /// API key there).
    pub(crate) async fn open(url: &str, headers: &[(&'static str, &str)]) -> Result<Self, Error> {
        let uri: Uri = url
            .parse()
            .map_err(|e| upstream_error(format!("Invalid Gemini Live WebSocket URL: {e}")))?;
        let host = uri.host().unwrap_or_default().to_string();
        let path = uri.path().to_string();
        let mut request = uri.into_client_request().map_err(|e| {
            upstream_error(format!(
                "Failed to build the Gemini Live WebSocket request: {e}"
            ))
        })?;
        for (name, value) in headers {
            let value = value.parse().map_err(|e| {
                upstream_error(format!(
                    "Invalid Gemini Live WebSocket header `{name}`: {e}"
                ))
            })?;
            request.headers_mut().append(*name, value);
        }
        let connect = connect_async_tls_with_config(request, None, true, None);
        let (inner, response) = match timeout(WEBSOCKET_CONNECT_TIMEOUT, connect).await {
            Err(_) => {
                return Err(upstream_error(format!(
                    "Timed out opening WebSocket to {host}{path} after {WEBSOCKET_CONNECT_TIMEOUT:?}"
                )));
            }
            Ok(Err(e)) => return Err(socket_error(&host, &path, "open WebSocket", &e)),
            Ok(Ok(connected)) => connected,
        };
        if response.status() != StatusCode::SWITCHING_PROTOCOLS {
            return Err(upstream_error(format!(
                "WebSocket handshake with {host}{path} returned status {}",
                response.status()
            )));
        }
        Ok(Self {
            inner,
            close_reason: None,
        })
    }

    /// Why the peer closed the connection, once [`Self::recv_json`] returned `None`.
    pub(crate) fn close_reason(&self) -> Option<&str> {
        self.close_reason.as_deref()
    }

    pub(crate) async fn send_json(&mut self, value: &Value) -> Result<(), Error> {
        let text = serde_json::to_string(value).map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!("Failed to serialize Gemini realtime event: {e}"),
            })
        })?;
        self.inner
            .send(Message::text(text))
            .await
            .map_err(|e| socket_error("", "", "send", &e))
    }

    /// Next JSON event from Gemini, or `None` once the peer closed the connection.
    ///
    /// Control frames are answered here and never surface to the caller.
    pub(crate) async fn recv_json(&mut self) -> Result<Option<Value>, Error> {
        loop {
            let payload = match self.inner.next().await {
                None => return Ok(None),
                Some(Ok(Message::Text(text))) => text.as_str().as_bytes().to_vec(),
                Some(Ok(Message::Binary(bytes))) => bytes.to_vec(),
                // tungstenite queues the pong itself; a flush is what puts it on the wire.
                Some(Ok(Message::Ping(_))) => {
                    let _ = self.inner.flush().await;
                    continue;
                }
                Some(Ok(Message::Pong(_))) | Some(Ok(Message::Frame(_))) => continue,
                Some(Ok(Message::Close(frame))) => {
                    self.close_reason = frame
                        .as_ref()
                        .map(|frame| format!("{} {}", u16::from(frame.code), frame.reason));
                    return Ok(None);
                }
                Some(Err(TungsteniteError::ConnectionClosed))
                | Some(Err(TungsteniteError::AlreadyClosed)) => return Ok(None),
                Some(Err(e)) => return Err(socket_error("", "", "read", &e)),
            };
            let event = serde_json::from_slice(&payload).map_err(|e| {
                upstream_error(format!(
                    "Gemini sent a WebSocket frame that is not JSON: {}",
                    DisplayOrDebugGateway::new(e)
                ))
            })?;
            return Ok(Some(event));
        }
    }
}

/// `host`/`path` are passed separately so that a URL carrying the API key as a
/// query parameter never reaches a log line.
fn socket_error(host: &str, path: &str, action: &str, e: &TungsteniteError) -> Error {
    upstream_error(format!(
        "Failed to {action} Gemini Live WebSocket{location}: {e}",
        location = if host.is_empty() {
            String::new()
        } else {
            format!(" (wss://{host}{path})")
        },
    ))
}

pub(crate) fn upstream_error(message: String) -> Error {
    Error::new(ErrorDetails::InferenceServer {
        message,
        provider_type: PROVIDER_TYPE.to_string(),
        api_type: ApiType::Other,
        raw_request: None,
        raw_response: None,
    })
}

// =============================================================================
// Shared configuration mapping
// =============================================================================

/// Maps an OpenAI Realtime voice name onto a Gemini prebuilt voice with a
/// similar disposition. Anything else (a Gemini voice such as `Kore`) passes
/// through untouched.
pub(crate) fn gemini_voice(voice: &str) -> &str {
    match voice {
        "alloy" => "Zephyr",
        "ash" => "Kore",
        "ballad" => "Leda",
        "coral" => "Aoede",
        "echo" => "Puck",
        "sage" => "Fenrir",
        "shimmer" => "Laomedeia",
        "verse" => "Charon",
        "marin" => "Callirrhoe",
        "cedar" => "Orus",
        other => other,
    }
}

/// Maps an OpenAI `reasoning.effort` onto the Gemini `thinking_level` with the
/// same name (lower-case, as Live Interactions spells it; Bidi upper-cases it).
/// Unknown values yield `None` so the model default applies instead of an upstream 400.
pub(crate) fn thinking_level(reasoning_effort: Option<&str>) -> Option<&'static str> {
    match reasoning_effort? {
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        // OpenAI's extra-high effort has no Gemini counterpart; "high" is the closest.
        "xhigh" => Some("high"),
        _ => None,
    }
}

/// Duration of the PCM that a realtime turn feeds upstream, used for silence
/// padding: Gemini's VAD only ends a turn once it has *received* audio past the
/// end of speech, and clients often stop appending the moment their own VAD
/// fires.
pub(crate) struct TrailingSilence {
    /// Bytes of one 100 ms chunk at the session's input rate (16-bit mono).
    chunk_len: usize,
    /// 100 ms chunks still to send before giving up.
    remaining: u32,
    /// Longest gap seen between two client audio chunks (jitter tolerance).
    max_gap: Duration,
    last_audio_at: Option<tokio::time::Instant>,
}

const SILENCE_CHUNKS: u32 = 15;
const SILENCE_CHUNK: Duration = Duration::from_millis(100);
const MIN_GAP_BEFORE_PADDING: Duration = Duration::from_millis(300);
/// Gaps longer than this are turns of silence (the model answered, the user
/// thought), not sender jitter, and must not stretch the padding delay forever.
const MAX_JITTER_GAP: Duration = Duration::from_secs(1);

/// Waits `duration`, returning `true` early if the gateway dropped its handle.
pub(crate) async fn sleep_while_open(
    receiver: &mut tokio::sync::mpsc::UnboundedReceiver<RealtimeClientMessage>,
    duration: Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + duration;
    loop {
        if receiver.is_closed() {
            return true;
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return false;
        }
        tokio::time::sleep((deadline - now).min(Duration::from_millis(50))).await;
    }
}

impl TrailingSilence {
    pub(crate) fn new(rate: u32) -> Self {
        Self {
            chunk_len: (rate / 10 * 2) as usize,
            remaining: 0,
            max_gap: Duration::ZERO,
            last_audio_at: None,
        }
    }

    /// Bytes of one 100 ms chunk of input audio.
    pub(crate) fn chunk_len(&self) -> usize {
        self.chunk_len
    }

    /// Forgets the current turn's padding state (new connection, model output).
    pub(crate) fn reset(&mut self) {
        self.remaining = 0;
        self.last_audio_at = None;
    }

    /// Records that the client appended audio.
    pub(crate) fn on_audio(&mut self) {
        let now = tokio::time::Instant::now();
        if let Some(last) = self.last_audio_at {
            let gap = now - last;
            // Only sender jitter within a turn informs the padding delay; a long
            // gap means a new turn started after the model spoke.
            if gap <= MAX_JITTER_GAP {
                self.max_gap = self.max_gap.max(gap);
            }
        }
        self.last_audio_at = Some(now);
        self.remaining = SILENCE_CHUNKS;
    }

    /// Next silence chunk to send, if the client has gone quiet without the
    /// turn having ended. `model_responding` suppresses padding while the model
    /// is producing output for the turn (nothing to detect there), and clears
    /// what is left of the padding budget.
    pub(crate) fn next_chunk(&mut self, model_responding: bool) -> Option<Vec<u8>> {
        if model_responding {
            self.remaining = 0;
            return None;
        }
        let last = self.last_audio_at?;
        if self.remaining == 0 {
            return None;
        }
        let quiet_for = tokio::time::Instant::now() - last;
        if quiet_for < MIN_GAP_BEFORE_PADDING.max(2 * self.max_gap) {
            return None;
        }
        self.remaining -= 1;
        Some(vec![0u8; self.chunk_len])
    }
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;

    use super::*;

    #[gtest]
    fn gemini_voice_maps_openai_names_and_passes_others_through() {
        expect_eq!(gemini_voice("alloy"), "Zephyr");
        expect_eq!(gemini_voice("cedar"), "Orus");
        expect_eq!(gemini_voice("Kore"), "Kore");
        expect_eq!(gemini_voice("my-cloned-voice"), "my-cloned-voice");
    }

    #[gtest]
    fn thinking_level_maps_openai_efforts() {
        expect_eq!(thinking_level(Some("minimal")), Some("minimal"));
        expect_eq!(thinking_level(Some("xhigh")), Some("high"));
        expect_eq!(thinking_level(Some("bogus")), None);
        expect_eq!(thinking_level(None), None);
    }

    #[gtest]
    fn trailing_silence_waits_for_a_real_gap_then_pads_a_little() {
        let mut silence = TrailingSilence::new(24_000);
        // No audio yet: nothing to pad.
        assert!(silence.next_chunk(false).is_none());

        silence.on_audio();
        // The client just sent audio: not quiet yet.
        assert!(silence.next_chunk(false).is_none());

        // Simulate 400 ms of quiet.
        silence.last_audio_at = Some(tokio::time::Instant::now() - Duration::from_millis(400));
        let first = silence.next_chunk(false).expect("should pad once quiet");
        // 100 ms of 16-bit mono at 24 kHz.
        expect_eq!(first.len(), 4_800);
        assert!(first.iter().all(|b| *b == 0));
        // Model output stops the padding for the rest of the turn: the remaining
        // budget is dropped rather than flushed after the reply.
        assert!(silence.next_chunk(true).is_none());
        silence.last_audio_at = Some(tokio::time::Instant::now() - Duration::from_secs(1));
        assert!(silence.next_chunk(false).is_none());

        // And it pads at most SILENCE_CHUNKS times.
        let mut silence = TrailingSilence::new(24_000);
        silence.on_audio();
        silence.last_audio_at = Some(tokio::time::Instant::now() - Duration::from_millis(400));
        let mut sent = 0;
        while silence.next_chunk(false).is_some() {
            sent += 1;
        }
        expect_eq!(sent, SILENCE_CHUNKS);

        // A long silence between turns does not stretch the jitter allowance
        // (the first chunk of a later turn still pads after MIN_GAP_BEFORE_PADDING).
        let mut silence = TrailingSilence::new(24_000);
        silence.on_audio();
        silence.last_audio_at = Some(tokio::time::Instant::now() - Duration::from_secs(30));
        silence.on_audio(); // a 30 s gap: not jitter
        silence.last_audio_at = Some(tokio::time::Instant::now() - Duration::from_millis(400));
        assert!(silence.next_chunk(false).is_some());
    }

    #[gtest]
    fn trailing_silence_tolerates_slow_client_chunking() {
        let mut silence = TrailingSilence::new(24_000);
        // A client that sends 300 ms chunks pauses 300 ms between appends;
        // that is not "quiet" and must not be padded with silence.
        let now = tokio::time::Instant::now();
        silence.last_audio_at = Some(now - Duration::from_millis(400));
        silence.on_audio();
        silence.last_audio_at = Some(tokio::time::Instant::now() - Duration::from_millis(350));
        assert!(silence.next_chunk(false).is_none());
    }
}

/// End-to-end tests of the transports against in-process mock upstreams. They
/// drive a real WebSocket server (tokio-tungstenite) and a stub HTTP server so
/// the handshakes, the reconnect path and the error mapping are exercised the
/// way the gateway exercises them.
#[cfg(test)]
mod mock_tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use base64::Engine;
    use futures::StreamExt;
    use googletest::prelude::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::Mutex;
    use tokio::task::JoinHandle;
    use tokio_tungstenite::accept_async;
    use tokio_tungstenite::tungstenite::Message as ServerMessage;

    use super::*;
    use tensorzero_inference_types::realtime::{
        RealtimeClientMessage, RealtimeProviderEvent, RealtimeProviderRequest,
        RealtimeSessionConfig, RealtimeUsage,
    };
    use uuid::Uuid;

    // A stub `POST /interactions` answering every request with one interaction id.
    #[expect(clippy::disallowed_methods)]
    async fn spawn_http_stub() -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 1024];
                    // Read headers and whatever body arrived with them.
                    let body = loop {
                        let Ok(n) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&buf[..pos]).to_string();
                            let content_length = headers
                                .lines()
                                .find_map(|line| {
                                    let (name, value) = line.split_once(':')?;
                                    name.eq_ignore_ascii_case("content-length")
                                        .then(|| value.trim().parse::<usize>().ok())?
                                })
                                .unwrap_or(0);
                            let body_start = pos + 4;
                            while buf.len() < body_start + content_length {
                                let Ok(n) = stream.read(&mut chunk).await else {
                                    return;
                                };
                                if n == 0 {
                                    break;
                                }
                                buf.extend_from_slice(&chunk[..n]);
                            }
                            break buf[body_start..].to_vec();
                        }
                    };
                    let _ = body;
                    let payload = br#"{"id":"interaction_1"}"#;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        payload.len(),
                        String::from_utf8_lossy(payload)
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                });
            }
        });
        (format!("http://{addr}"), handle)
    }

    /// Spawns a WebSocket server; `on_connection` runs for every accepted socket.
    #[expect(clippy::disallowed_methods)]
    async fn spawn_ws_server<F, Fut>(on_connection: F) -> (String, JoinHandle<()>)
    where
        F: Fn(WebSocketStream<TcpStream>, usize) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let on_connection = Arc::new(on_connection);
        let connections = Arc::new(AtomicUsize::new(0));
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let on_connection = on_connection.clone();
                let index = connections.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let Ok(ws) = accept_async(stream).await else {
                        return;
                    };
                    on_connection(ws, index).await;
                });
            }
        });
        (format!("ws://{addr}/live"), handle)
    }

    async fn next_event(
        events: &mut tensorzero_inference_types::realtime::RealtimeProviderEventStream,
    ) -> std::result::Result<RealtimeProviderEvent, Error> {
        let frame = tokio::time::timeout(Duration::from_secs(5), events.next())
            .await
            .expect("timed out waiting for a provider event");
        frame.expect("provider event stream ended")
    }

    fn session_config() -> RealtimeSessionConfig {
        RealtimeSessionConfig::default()
    }

    #[gtest]
    #[tokio::test]
    async fn bidi_handshake_forwards_events_and_answers_turns() {
        let received = Arc::new(Mutex::new(Vec::<Value>::new()));
        let server_received = received.clone();
        let (ws_url, _server) = spawn_ws_server(move |mut ws, _| {
            let server_received = server_received.clone();
            async move {
                let setup = ws.next().await.unwrap().unwrap();
                let setup: Value = serde_json::from_str(setup.to_text().unwrap()).unwrap();
                server_received.lock().await.push(setup);
                ws.send(ServerMessage::text(r#"{"setupComplete":{}}"#)).await.unwrap();
                // Ack the client's text turn with a short audio turn and usage.
                while let Some(frame) = ws.next().await {
                    let Ok(frame) = frame else { break };
                    if let Ok(text) = frame.to_text() {
                        let value: Value = serde_json::from_str(text).unwrap();
                        server_received.lock().await.push(value.clone());
                        if value.get("clientContent").is_some() {
                            let audio = base64::engine::general_purpose::STANDARD.encode([1u8, 2, 3]);
                            ws.send(ServerMessage::text(
                                json!({"serverContent":{"modelTurn":{"parts":[{"inlineData":{"data":audio}}]}}})
                                    .to_string(),
                            ))
                            .await
                            .unwrap();
                            ws.send(ServerMessage::text(
                                json!({"serverContent":{"outputTranscription":{"text":"hi"},"turnComplete":true},
                                       "usageMetadata":{"promptTokenCount":4,"responseTokenCount":2,"totalTokenCount":6}})
                                    .to_string(),
                            ))
                            .await
                            .unwrap();
                        }
                    }
                }
            }
        })
        .await;

        let config = session_config();
        let request = RealtimeProviderRequest {
            config: &config,
            model_name: "gemini-live-1",
            provider_name: "google_ai_studio_gemini",
            model_inference_id: Uuid::now_v7(),
        };
        let mut session = bidi_generate_content::connect(request, &ws_url, "test-key")
            .await
            .expect("connect should succeed");

        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::Ready
        );
        session
            .to_provider
            .send(RealtimeClientMessage::UserInput {
                text: Some("hello".to_string()),
                media: Vec::new(),
            })
            .unwrap();
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::OutputStarted
        );
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::AudioDelta(vec![1, 2, 3])
        );
        // Usage rides on the same frame as the transcription and is emitted first.
        let usage = next_event(&mut session.events).await.unwrap();
        expect_eq!(
            usage,
            RealtimeProviderEvent::Usage(tensorzero_inference_types::realtime::RealtimeUsage {
                input_text_tokens: 4,
                output_text_tokens: 2,
                ..Default::default()
            })
        );
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::OutputTranscriptionDelta("hi".to_string())
        );
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::TurnComplete
        );

        let received = received.lock().await;
        expect_eq!(received[0]["setup"]["model"], "models/gemini-live-1");
        expect_eq!(
            received[1]["clientContent"]["turns"][0]["parts"][0]["text"],
            "hello"
        );
    }

    #[gtest]
    #[tokio::test]
    async fn bidi_reconnects_with_the_resumption_handle_after_a_drop() {
        let setups = Arc::new(Mutex::new(Vec::<Value>::new()));
        let server_setups = setups.clone();
        let (ws_url, _server) = spawn_ws_server(move |mut ws, connection| {
            let server_setups = server_setups.clone();
            async move {
                let setup = ws.next().await.unwrap().unwrap();
                let setup: Value = serde_json::from_str(setup.to_text().unwrap()).unwrap();
                server_setups.lock().await.push(setup);
                ws.send(ServerMessage::text(r#"{"setupComplete":{}}"#))
                    .await
                    .unwrap();
                if connection == 0 {
                    ws.send(ServerMessage::text(
                        r#"{"sessionResumptionUpdate":{"newHandle":"handle-1","resumable":true}}"#,
                    ))
                    .await
                    .unwrap();
                    // Drop the socket without a close frame: the driver must reconnect.
                    ws.close(None).await.unwrap();
                } else {
                    // Stay open until the driver drops us.
                    while ws.next().await.is_some() {}
                }
            }
        })
        .await;

        let config = session_config();
        let request = RealtimeProviderRequest {
            config: &config,
            model_name: "gemini-live-1",
            provider_name: "google_ai_studio_gemini",
            model_inference_id: Uuid::now_v7(),
        };
        let mut session = bidi_generate_content::connect(request, &ws_url, "test-key")
            .await
            .expect("connect should succeed");
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::Ready
        );
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::Reconnected
        );
        let setups = setups.lock().await;
        expect_eq!(setups.len(), 2);
        expect_eq!(setups[0]["setup"]["sessionResumption"], json!({}));
        expect_eq!(
            setups[1]["setup"]["sessionResumption"]["handle"],
            "handle-1"
        );
    }

    #[gtest]
    #[tokio::test]
    async fn bidi_reports_an_error_when_the_setup_is_rejected() {
        let (ws_url, _server) = spawn_ws_server(|mut ws, _| async move {
            let _ = ws.next().await;
            ws.send(ServerMessage::text(r#"{"error":{"message":"bad setup"}}"#))
                .await
                .unwrap();
        })
        .await;
        let config = session_config();
        let request = RealtimeProviderRequest {
            config: &config,
            model_name: "gemini-live-1",
            provider_name: "google_ai_studio_gemini",
            model_inference_id: Uuid::now_v7(),
        };
        let error = bidi_generate_content::connect(request, &ws_url, "test-key")
            .await
            .expect_err("connect should fail");
        expect_that!(
            error.to_string(),
            contains_substring("Gemini Live rejected the setup frame: bad setup")
        );
    }

    #[gtest]
    #[tokio::test]
    async fn duplex_streams_during_output_and_drains_final_usage() {
        let (http_base, _http) = spawn_http_stub().await;
        let (ws_url, _server) = spawn_ws_server(|mut ws, _| async move {
            let _ = ws.next().await;
            for event in ["interaction.connected", "output.audio.start"] {
                ws.send(ServerMessage::text(
                    json!({"event_type": event}).to_string(),
                ))
                .await
                .expect("acknowledge duplex connection");
            }
            let mut heard_audio = false;
            while let Some(Ok(frame)) = ws.next().await {
                let event: Value = serde_json::from_slice(&frame.into_data()).expect("client JSON");
                if event["event_type"] == "interaction.complete" {
                    ws.send(ServerMessage::text(
                        json!({
                            "event_type": "interaction.completed",
                            "usage": {"total_audio_seconds": 12, "total_audio_video_seconds": 5}
                        })
                        .to_string(),
                    ))
                    .await
                    .expect("final snapshot");
                    break;
                }
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(event["data"].as_str().expect("audio append"))
                    .expect("PCM");
                if bytes == [1, 0, 3, 0] {
                    heard_audio = true;
                } else if heard_audio && bytes == vec![0; 3200] {
                    let update = json!({
                        "event_type": "interaction.status_update",
                        "status": "in_progress",
                        "usage": {"total_audio_seconds": 11.0, "total_audio_video_seconds": 4}
                    });
                    ws.send(ServerMessage::text(update.to_string()))
                        .await
                        .expect("periodic snapshot");
                    heard_audio = false;
                }
            }
        })
        .await;
        let config = RealtimeSessionConfig {
            reasoning_effort: Some("minimal".into()),
            ..session_config()
        };
        let request = RealtimeProviderRequest {
            config: &config,
            model_name: GEMINI_LIVE_DUPLEX_1,
            provider_name: PROVIDER_TYPE,
            model_inference_id: Uuid::now_v7(),
        };
        let http = TensorzeroHttpClient::new_testing().expect("http client");
        let mut session =
            live_interactions::connect(request, &http, &http_base, &ws_url, "test-key")
                .await
                .expect("Duplex connection");
        let body: Value = serde_json::from_str(&session.raw_request).expect("create body");
        expect_eq!(body["model"], GEMINI_LIVE_DUPLEX_1);
        expect_eq!(body["generation_config"]["thinking_level"], "low");
        expect_eq!(
            body["generation_config"]["audio_config"],
            json!({"input_stream": "audio/pcm;rate=16000"})
        );
        expect_that!(session.supports_session_update, eq(false));
        for expected in [
            RealtimeProviderEvent::Ready,
            RealtimeProviderEvent::OutputStarted,
        ] {
            expect_eq!(
                next_event(&mut session.events).await.expect("startup"),
                expected
            );
        }
        // One group of three samples split across client frames.
        for bytes in [vec![0, 0], vec![3, 0, 3, 0]] {
            session
                .to_provider
                .send(RealtimeClientMessage::AudioDelta(bytes))
                .expect("audio");
        }
        expect_eq!(
            next_event(&mut session.events)
                .await
                .expect("periodic usage"),
            RealtimeProviderEvent::Usage(RealtimeUsage {
                audio_seconds: 11,
                audio_video_seconds: 4,
                ..Default::default()
            })
        );
        session
            .to_provider
            .send(RealtimeClientMessage::Finish)
            .expect("finish");
        expect_eq!(
            next_event(&mut session.events).await.expect("final delta"),
            RealtimeProviderEvent::Usage(RealtimeUsage {
                audio_seconds: 1,
                audio_video_seconds: 1,
                ..Default::default()
            })
        );
        expect_eq!(
            next_event(&mut session.events).await.expect("complete"),
            RealtimeProviderEvent::TurnComplete
        );
    }

    #[gtest]
    #[tokio::test]
    async fn live_interactions_creates_attaches_and_relays_a_turn() {
        let (http_base, _http) = spawn_http_stub().await;
        let sent = Arc::new(Mutex::new(Vec::<Value>::new()));
        let server_sent = sent.clone();
        let (ws_url, _server) = spawn_ws_server(move |mut ws, _| {
            let server_sent = server_sent.clone();
            async move {
                let connect = ws.next().await.unwrap().unwrap();
                server_sent
                    .lock()
                    .await
                    .push(serde_json::from_str(connect.to_text().unwrap()).unwrap());
                ws.send(ServerMessage::text(r#"{"event_type":"interaction.connected"}"#))
                    .await
                    .unwrap();
                while let Some(frame) = ws.next().await {
                    let Ok(frame) = frame else { break };
                    let Ok(text) = frame.to_text() else { continue };
                    let value: Value = serde_json::from_str(text).unwrap();
                    server_sent.lock().await.push(value.clone());
                    if value["event_type"] == "input" {
                        let audio = base64::engine::general_purpose::STANDARD.encode([4u8, 5]);
                        for event in [
                            json!({"event_type":"output.audio.start"}),
                            json!({"event_type":"output.audio.append","data":audio}),
                            json!({"event_type":"output.transcript.start","transcript_id":"t1","source":"model"}),
                            json!({"event_type":"output.transcript.delta","transcript_id":"t1","text":"yo"}),
                            json!({"event_type":"interaction.status_update","status":"in_progress",
                                   "usage":{"total_input_tokens":3,"input_tokens_by_modality":[{"modality":"text","tokens":3}],
                                            "total_output_tokens":1,"output_tokens_by_modality":[{"modality":"audio","tokens":1}],
                                            "total_tokens":4}}),
                            json!({"event_type":"interaction.status_update","status":"idle"}),
                        ] {
                            ws.send(ServerMessage::text(event.to_string())).await.unwrap();
                        }
                    }
                }
            }
        })
        .await;

        let http_client = TensorzeroHttpClient::new_testing().expect("http client");
        let config = session_config();
        let request = RealtimeProviderRequest {
            config: &config,
            model_name: "gemini-live-1",
            provider_name: "google_ai_studio_gemini",
            model_inference_id: Uuid::now_v7(),
        };
        let mut session =
            live_interactions::connect(request, &http_client, &http_base, &ws_url, "test-key")
                .await
                .expect("connect should succeed");
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::Ready
        );
        session
            .to_provider
            .send(RealtimeClientMessage::UserInput {
                text: Some("hey".to_string()),
                media: Vec::new(),
            })
            .unwrap();
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::OutputStarted
        );
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::AudioDelta(vec![4, 5])
        );
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::OutputTranscriptionDelta("yo".to_string())
        );
        assert!(matches!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::Usage(_)
        ));
        expect_eq!(
            next_event(&mut session.events).await.unwrap(),
            RealtimeProviderEvent::TurnComplete
        );

        let sent = sent.lock().await;
        expect_eq!(sent[0]["event_type"], "interaction.connect");
        expect_eq!(sent[0]["id"], "interaction_1");
        expect_eq!(sent[1]["event_type"], "input");
        expect_eq!(sent[1]["content"][0]["text"], "hey");
    }

    #[gtest]
    #[tokio::test]
    #[expect(clippy::disallowed_methods)]
    async fn live_interactions_reports_an_error_when_creation_fails() {
        // A stub that answers 500: the provider must surface the status, not hang.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _stub = tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf).await;
                let body = "boom";
                let _ = stream
                    .write_all(
                        format!(
                            "HTTP/1.1 500 Internal Server Error\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                        .as_bytes(),
                    )
                    .await;
            }
        });
        let http_client = TensorzeroHttpClient::new_testing().expect("http client");
        let config = session_config();
        let request = RealtimeProviderRequest {
            config: &config,
            model_name: "gemini-live-1",
            provider_name: "google_ai_studio_gemini",
            model_inference_id: Uuid::now_v7(),
        };
        let error = live_interactions::connect(
            request,
            &http_client,
            &format!("http://{addr}"),
            "ws://127.0.0.1:1/unused",
            "test-key",
        )
        .await
        .expect_err("connect should fail");
        expect_that!(
            error.to_string(),
            contains_substring("creating the interaction")
        );
    }
}
