// Modified by Delta-AI under Apache 2.0
//! Live Interactions transport for Gemini Live (the default for the Google AI
//! Studio provider).
//!
//! Protocol (v1beta, preview):
//! 1. `POST /interactions` creates the interaction (`store: false`) with the model,
//!    system instruction, tools and generation config.
//! 2. A WebSocket at `/interactions/live` (API key header) carries the events;
//!    `interaction.connect { id }` attaches to that interaction. The interaction
//!    outlives the socket, so a dropped connection is resumed by attaching again
//!    to the same id and the conversation context is kept upstream.
//! 3. Turn flow: `input` / `input.audio.append` → `output.audio.*` and
//!    `output.transcript.*` → `interaction.status_update { status: "in_progress",
//!    usage }` (usage is cumulative for the interaction) →
//!    `interaction.status_update { status: "idle" }`. A function call surfaces as
//!    `function_call` followed by `requires_action`; `function_result` resumes.
//!
//! Duplex instead runs on a continuous 16 kHz input timeline. Keep sending
//! silence during pauses and collect cumulative usage through completion.
//! Both models produce audio, so text-only sessions relay the transcript.

use std::collections::HashMap;
use std::time::Duration;

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::{MissedTickBehavior, interval, timeout};
use tokio_stream::wrappers::ReceiverStream;

use super::{
    GEMINI_LIVE_DUPLEX_1, GeminiSocket, MAX_RECONNECTS, SESSION_HELLO_TIMEOUT, SILENCE_CHUNK,
    TrailingSilence, gemini_voice, sleep_while_open, thinking_level, upstream_error,
};
use tensorzero_error::{DisplayOrDebugGateway, Error, ErrorDetails};
use tensorzero_http::TensorzeroHttpClient;
use tensorzero_inference_types::realtime::{
    RealtimeClientMessage, RealtimeProviderEvent, RealtimeProviderRequest, RealtimeSession,
    RealtimeSessionConfig, RealtimeTurnDetection, RealtimeUsage,
};
use tensorzero_types::ApiType;

// =============================================================================
// Session creation
// =============================================================================

/// Body of the `POST /interactions` call that backs a realtime session.
#[derive(Debug, Serialize)]
struct CreateInteractionRequest {
    model: String,
    /// Turns are only ever streamed, so nothing needs to be stored upstream.
    store: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<String>,
    /// Live Interactions uses the same flat function-tool shape as OpenAI Realtime.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<Value>,
    generation_config: GenerationConfig,
}

#[derive(Debug, Serialize)]
struct GenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_level: Option<String>,
    /// The API only accepts the array form (`{"voice": ..}` directly is a 400).
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_config: Option<Vec<SpeechConfig>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    audio_config: AudioConfig,
}

#[derive(Debug, Serialize)]
struct SpeechConfig {
    voice: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<String>,
}

#[derive(Debug, Default, Serialize)]
struct AudioConfig {
    input_stream: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    vad_mode: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    start_of_speech_sensitivity: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    end_of_speech_sensitivity: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_padding_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    silence_duration_ms: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct Interaction {
    id: String,
}

/// Maps the OpenAI VAD `threshold` (0..1, higher means harder to trigger speech)
/// onto Gemini's sensitivity knobs, which only have two steps.
fn sensitivity(threshold: Option<f32>) -> Option<&'static str> {
    match threshold? {
        t if t < 0.4 => Some("high"),
        t if t > 0.7 => Some("low"),
        _ => None,
    }
}

/// Builds the interaction-creation body for a realtime session configuration.
fn build_create_request(
    config: &RealtimeSessionConfig,
    model_name: &str,
) -> CreateInteractionRequest {
    let RealtimeSessionConfig {
        instructions,
        voice,
        speech_language,
        input_audio_format:
            tensorzero_inference_types::realtime::RealtimeAudioFormat::Pcm16 { rate },
        turn_detection,
        tools,
        reasoning_effort,
        temperature,
        max_output_tokens,
        ..
    } = config;

    let duplex = model_name == GEMINI_LIVE_DUPLEX_1;
    let audio_config = match turn_detection {
        // Duplex has no configurable turn detection, even for automatic VAD.
        _ if duplex => AudioConfig {
            input_stream: "audio/pcm;rate=16000".to_string(),
            ..Default::default()
        },
        RealtimeTurnDetection::ServerVad {
            threshold,
            prefix_padding_ms,
            silence_duration_ms,
            ..
        } => AudioConfig {
            input_stream: format!("audio/pcm;rate={rate}"),
            vad_mode: Some("auto"),
            start_of_speech_sensitivity: sensitivity(*threshold),
            end_of_speech_sensitivity: sensitivity(*threshold),
            prefix_padding_ms: *prefix_padding_ms,
            silence_duration_ms: *silence_duration_ms,
        },
        RealtimeTurnDetection::Manual => AudioConfig {
            input_stream: format!("audio/pcm;rate={rate}"),
            vad_mode: Some("manual"),
            ..Default::default()
        },
    };

    CreateInteractionRequest {
        model: model_name.to_string(),
        store: false,
        system_instruction: instructions.clone(),
        tools: tools.clone(),
        generation_config: GenerationConfig {
            thinking_level: match thinking_level(reasoning_effort.as_deref()) {
                Some("minimal") if duplex => Some("low"),
                level => level,
            }
            .map(str::to_string),
            speech_config: (voice.is_some() || speech_language.is_some()).then(|| {
                vec![SpeechConfig {
                    // Without an OpenAI voice name the provider default applies.
                    voice: voice
                        .as_deref()
                        .map_or_else(|| "Zephyr".to_string(), |v| gemini_voice(v).to_string()),
                    language: speech_language.clone(),
                }]
            }),
            temperature: *temperature,
            max_output_tokens: *max_output_tokens,
            audio_config,
        },
    }
}

async fn create_interaction(
    http_client: &TensorzeroHttpClient,
    http_base: &str,
    api_key: &str,
    body: &CreateInteractionRequest,
    raw_request: &str,
) -> Result<Interaction, Error> {
    let builder = http_client
        .post(format!("{http_base}/interactions"))
        .header("x-goog-api-key", api_key)
        .json(body);
    let response = builder.send().await.map_err(|e| {
        upstream_error(format!(
            "Failed to create Gemini Live interaction: {}",
            DisplayOrDebugGateway::new(e)
        ))
    })?;
    let status = response.status();
    let raw_response = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(Error::new(ErrorDetails::InferenceClient {
            message: format!(
                "Gemini Live Interactions returned {status} creating the interaction: {raw_response}"
            ),
            status_code: Some(status),
            provider_type: super::PROVIDER_TYPE.to_string(),
            api_type: ApiType::Other,
            raw_request: Some(raw_request.to_string()),
            raw_response: Some(raw_response),
        }));
    }
    serde_json::from_str(&raw_response).map_err(|e| {
        upstream_error(format!(
            "Error parsing Gemini Live interaction response: {}",
            DisplayOrDebugGateway::new(e)
        ))
    })
}

/// Opens the live socket and attaches it to an existing interaction, waiting for
/// the upstream `interaction.connected` acknowledgement.
async fn attach_interaction(
    ws_url: &str,
    api_key: &str,
    interaction_id: &str,
) -> Result<GeminiSocket, Error> {
    let mut socket = GeminiSocket::open(ws_url, &[("x-goog-api-key", api_key)]).await?;
    socket
        .send_json(&json!({
            "event_type": "interaction.connect",
            "id": interaction_id,
        }))
        .await?;
    match timeout(SESSION_HELLO_TIMEOUT, socket.recv_json()).await {
        Err(_) => Err(upstream_error(format!(
            "Timed out after {SESSION_HELLO_TIMEOUT:?} waiting for interaction.connected from Gemini Live"
        ))),
        Ok(Err(e)) => Err(e),
        Ok(Ok(None)) => Err(upstream_error(
            "Gemini Live closed the WebSocket before acknowledging interaction.connect".to_string(),
        )),
        Ok(Ok(Some(event))) => {
            if event["event_type"] == "error" {
                return Err(upstream_error(format!(
                    "Gemini Live rejected interaction.connect: {}",
                    error_message(&event)
                )));
            }
            if event["event_type"] != "interaction.connected" {
                tracing::debug!(
                    "Gemini Live: expected interaction.connected, got {}",
                    event["event_type"]
                );
            }
            Ok(socket)
        }
    }
}

fn error_message(event: &Value) -> String {
    let error = &event["error"];
    match (error["code"].as_str(), error["message"].as_str()) {
        (Some(code), Some(message)) => format!("{code}: {message}"),
        (_, Some(message)) => message.to_string(),
        _ => event.to_string(),
    }
}

// =============================================================================
// Client messages -> Live Interactions events
// =============================================================================

/// Converts a gateway message into the upstream events that carry it.
///
/// Under manual turn detection, audio must be bracketed by
/// `input.audio.activity_start` / `activity_end`; `activity_open` tracks that
/// pairing so an `append` never arrives unbracketed.
pub(crate) fn build_client_events(
    message: &RealtimeClientMessage,
    manual_vad: bool,
    activity_open: &mut bool,
) -> Vec<Value> {
    match message {
        RealtimeClientMessage::UpdateSession {
            instructions,
            tools,
        } => {
            let mut event = json!({ "event_type": "interaction.update" });
            if let Some(instructions) = instructions {
                event["system_instruction"] = json!(instructions);
            }
            if let Some(tools) = tools {
                event["tools"] = json!(tools);
            }
            vec![event]
        }
        RealtimeClientMessage::AudioDelta(bytes) => {
            let mut events = Vec::new();
            if manual_vad && !*activity_open {
                *activity_open = true;
                events.push(json!({ "event_type": "input.audio.activity_start" }));
            }
            events.push(json!({
                "event_type": "input.audio.append",
                "data": base64::engine::general_purpose::STANDARD.encode(bytes),
            }));
            events
        }
        RealtimeClientMessage::AudioCommit => {
            if manual_vad && *activity_open {
                *activity_open = false;
                vec![json!({ "event_type": "input.audio.activity_end" })]
            } else {
                Vec::new()
            }
        }
        RealtimeClientMessage::UserInput { text, media } => {
            let mut content = Vec::new();
            for part in media {
                content.push(json!({
                    "type": "image",
                    "data": base64::engine::general_purpose::STANDARD.encode(&part.data),
                    "mime_type": part.mime_type,
                }));
            }
            if let Some(text) = text {
                content.push(json!({ "type": "text", "text": text }));
            }
            if content.is_empty() {
                return Vec::new();
            }
            // `content` must be an array; a bare string closes the socket with 1007.
            vec![json!({ "event_type": "input", "content": content })]
        }
        RealtimeClientMessage::ImageFrame { mime_type, data } => vec![json!({
            "event_type": "input.video.append",
            "mime_type": mime_type,
            "data": base64::engine::general_purpose::STANDARD.encode(data),
        })],
        RealtimeClientMessage::ToolResults(results) => results
            .iter()
            .map(|result| {
                json!({
                    "event_type": "function_result",
                    "call_id": result.call_id,
                    "name": result.name,
                    "is_error": result.is_error,
                    // Upstream wants an object; wrap scalar outputs.
                    "result": if result.output.is_object() {
                        result.output.clone()
                    } else {
                        json!({ "result": result.output })
                    },
                })
            })
            .collect(),
        // Live Interactions has no cancel: in automatic VAD mode the model's own
        // barge-in handling is the only interruption path.
        RealtimeClientMessage::Cancel => Vec::new(),
        RealtimeClientMessage::Finish => vec![json!({ "event_type": "interaction.complete" })],
    }
}

// =============================================================================
// Live Interactions events -> provider events
// =============================================================================

/// What the driver should do after handing it an upstream event.
#[derive(Debug, PartialEq, Eq)]
enum Flow {
    Continue,
    /// Upstream asked us to reconnect (`interaction.requires_reconnection`).
    Reconnect,
    /// The interaction is over; no reconnect can bring it back.
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TranscriptSource {
    User,
    Model,
}

/// Stateful translation from Live Interactions events to neutral provider events.
///
/// The state only exists because upstream deltas are keyed by stream id and
/// usage is reported cumulatively.
#[derive(Debug, Default)]
struct InteractionTranslator {
    duplex: bool,
    /// `transcript_id` → whose speech it transcribes (deltas carry no source).
    transcripts: HashMap<String, TranscriptSource>,
    /// Whether the current turn already produced output.
    output_started: bool,
    /// Cumulative usage as last reported upstream.
    usage_so_far: RealtimeUsage,
}

impl InteractionTranslator {
    fn translate(&mut self, event: &Value, out: &mut Vec<RealtimeProviderEvent>) -> Flow {
        let Some(event_type) = event["event_type"].as_str() else {
            if !event["error"].is_null() {
                out.push(RealtimeProviderEvent::Error(upstream_error(format!(
                    "Gemini Live error: {}",
                    error_message(event)
                ))));
                return Flow::End;
            }
            return Flow::Continue;
        };
        match event_type {
            "interaction.connected" => Flow::Continue,
            "interaction.status_update" => self.status_update(event, out),
            "output.audio.start" => {
                self.start_output(out);
                Flow::Continue
            }
            "output.audio.append" => {
                if let Some(bytes) = decode_audio(&event["data"]) {
                    self.start_output(out);
                    out.push(RealtimeProviderEvent::AudioDelta(bytes));
                }
                Flow::Continue
            }
            "output.audio.stop" if self.duplex && self.output_started => {
                // Duplex has no idle turn boundary. User speech can still be open.
                self.output_started = false;
                out.push(RealtimeProviderEvent::TurnComplete);
                Flow::Continue
            }
            "output.transcript.start" => {
                let source = if event["source"].as_str() == Some("user") {
                    out.push(RealtimeProviderEvent::SpeechStarted);
                    TranscriptSource::User
                } else {
                    self.start_output(out);
                    TranscriptSource::Model
                };
                if let Some(id) = event["transcript_id"].as_str() {
                    self.transcripts.insert(id.to_string(), source);
                }
                Flow::Continue
            }
            "output.transcript.delta" => {
                let Some(text) = event["text"].as_str() else {
                    return Flow::Continue;
                };
                match self
                    .transcripts
                    .get(event["transcript_id"].as_str().unwrap_or(""))
                {
                    Some(TranscriptSource::User) => out.push(
                        RealtimeProviderEvent::InputTranscriptionDelta(text.to_string()),
                    ),
                    _ => {
                        self.start_output(out);
                        out.push(RealtimeProviderEvent::OutputTranscriptionDelta(
                            text.to_string(),
                        ));
                    }
                }
                Flow::Continue
            }
            "output.transcript.stop" => {
                if self
                    .transcripts
                    .remove(event["transcript_id"].as_str().unwrap_or(""))
                    == Some(TranscriptSource::User)
                {
                    out.push(RealtimeProviderEvent::SpeechStopped);
                }
                Flow::Continue
            }
            "output.interrupted" => {
                self.output_started = false;
                out.push(RealtimeProviderEvent::Interrupted);
                Flow::Continue
            }
            "function_call" => {
                self.start_output(out);
                let call_id = event["call_id"].as_str().unwrap_or_default().to_string();
                let name = event["name"].as_str().unwrap_or_default().to_string();
                // `arguments` is an object upstream; tolerate a JSON string too.
                let arguments = match &event["arguments"] {
                    Value::String(raw) => serde_json::from_str(raw).unwrap_or(Value::Null),
                    other => other.clone(),
                };
                out.push(RealtimeProviderEvent::ToolCall {
                    call_id,
                    name,
                    arguments,
                });
                Flow::Continue
            }
            "interaction.requires_reconnection" => {
                out.push(RealtimeProviderEvent::GoAway);
                Flow::Reconnect
            }
            "interaction.completed" | "interaction.cancelled" => {
                self.push_usage_delta(&event["usage"], out);
                self.turn_done();
                out.push(RealtimeProviderEvent::TurnComplete);
                Flow::End
            }
            "error" => {
                out.push(RealtimeProviderEvent::Error(upstream_error(format!(
                    "Gemini Live error: {}",
                    error_message(event)
                ))));
                Flow::End
            }
            // `step.*` frames echo our own input (e.g. video frames) back; nothing to relay.
            _ => Flow::Continue,
        }
    }

    fn status_update(&mut self, event: &Value, out: &mut Vec<RealtimeProviderEvent>) -> Flow {
        // Duplex sends cumulative duration and thinking usage independently of turns.
        if self.duplex || event["status"] == "in_progress" {
            self.push_usage_delta(&event["usage"], out);
        }
        match event["status"].as_str() {
            Some("in_progress") => Flow::Continue,
            Some("idle") => {
                self.turn_done();
                out.push(RealtimeProviderEvent::TurnComplete);
                Flow::Continue
            }
            Some("requires_action") => {
                self.turn_done();
                out.push(RealtimeProviderEvent::RequiresAction);
                Flow::Continue
            }
            Some("cancelled") => {
                self.turn_done();
                out.push(RealtimeProviderEvent::Interrupted);
                out.push(RealtimeProviderEvent::TurnComplete);
                Flow::Continue
            }
            Some("failed") => {
                self.turn_done();
                out.push(RealtimeProviderEvent::Error(upstream_error(format!(
                    "Gemini Live interaction failed: {}",
                    event["error"]["message"]
                        .as_str()
                        .unwrap_or("unknown reason")
                ))));
                Flow::End
            }
            other => {
                tracing::debug!("Gemini Live: ignoring interaction status {other:?}");
                Flow::Continue
            }
        }
    }

    /// Turns a cumulative usage snapshot into the delta since the previous one.
    fn push_usage_delta(&mut self, snapshot: &Value, out: &mut Vec<RealtimeProviderEvent>) {
        let Some(snapshot) = usage_from_snapshot(snapshot) else {
            return;
        };
        let delta = snapshot.saturating_sub(self.usage_so_far);
        self.usage_so_far = snapshot;
        if !delta.is_zero() {
            out.push(RealtimeProviderEvent::Usage(delta));
        }
    }

    fn start_output(&mut self, out: &mut Vec<RealtimeProviderEvent>) {
        if !self.output_started {
            self.output_started = true;
            out.push(RealtimeProviderEvent::OutputStarted);
        }
    }

    fn turn_done(&mut self) {
        self.output_started = false;
        self.transcripts.clear();
    }

    fn model_responding(&self) -> bool {
        self.output_started
    }
}

/// `None` when the frame carries no usage block at all.
fn usage_from_snapshot(usage: &Value) -> Option<RealtimeUsage> {
    if !usage.is_object() {
        return None;
    }
    // Google bills disjoint whole seconds, also encoded as JSON floats.
    let mut result = RealtimeUsage {
        audio_seconds: usage["total_audio_seconds"].as_f64().unwrap_or_default() as u32,
        audio_video_seconds: usage["total_audio_video_seconds"]
            .as_f64()
            .unwrap_or_default() as u32,
        ..Default::default()
    };
    for entry in usage["input_tokens_by_modality"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let tokens = entry["tokens"].as_u64().unwrap_or(0) as u32;
        match entry["modality"].as_str().unwrap_or_default() {
            "audio" => result.input_audio_tokens += tokens,
            "image" => result.input_image_tokens += tokens,
            _ => result.input_text_tokens += tokens,
        }
    }
    // Without a modality breakdown, charge the totals as text.
    if result.input_tokens() == 0 {
        result.input_text_tokens = usage["total_input_tokens"].as_u64().unwrap_or(0) as u32;
    }
    // Cached prompt tokens are a subset of the input total; the API reports them
    // separately (`total_cached_tokens`, with `cached_tokens_by_modality` detail).
    result.cached_input_tokens = usage["total_cached_tokens"].as_u64().unwrap_or(0) as u32;
    for entry in usage["output_tokens_by_modality"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let tokens = entry["tokens"].as_u64().unwrap_or(0) as u32;
        match entry["modality"].as_str().unwrap_or_default() {
            "audio" => result.output_audio_tokens += tokens,
            _ => result.output_text_tokens += tokens,
        }
    }
    if result.output_tokens() == 0 {
        result.output_text_tokens = usage["total_output_tokens"].as_u64().unwrap_or(0) as u32;
    }
    result.reasoning_tokens = usage["total_thought_tokens"].as_u64().unwrap_or(0) as u32;
    Some(result)
}

fn decode_audio(data: &Value) -> Option<Vec<u8>> {
    base64::engine::general_purpose::STANDARD
        .decode(data.as_str()?)
        .ok()
}

// =============================================================================
// Session driver
// =============================================================================

/// What ended the inner read loop of a connection.
#[derive(Debug, PartialEq, Eq)]
enum Disconnect {
    /// The gateway went away (and we told upstream to complete the interaction).
    Finished,
    /// Upstream signalled the end of the interaction.
    Ended,
    /// The socket dropped unexpectedly.
    Lost,
    /// Upstream asked for a reconnect (`interaction.requires_reconnection`): a
    /// routine rotation, not a failure, so it does not consume retry budget.
    GoAway,
}

/// Convert the OpenAI 24 kHz PCM16 stream to 16 kHz. Each output covers
/// 1.5 input samples. Carry incomplete triples across WebSocket frames.
#[derive(Default)]
struct DuplexAudio {
    pending: Vec<u8>,
}

impl DuplexAudio {
    fn downsample(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.pending.extend_from_slice(bytes);
        let mut pcm = Vec::with_capacity(self.pending.len() / 6 * 4);
        let mut triples = self.pending.chunks_exact(6);
        for triple in &mut triples {
            let sample = |i: usize| i32::from(i16::from_le_bytes([triple[i], triple[i + 1]]));
            let (a, b, c) = (sample(0), sample(2), sample(4));
            pcm.extend_from_slice(&(((2 * a + b) / 3) as i16).to_le_bytes());
            pcm.extend_from_slice(&(((b + 2 * c) / 3) as i16).to_le_bytes());
        }
        self.pending
            .drain(..self.pending.len() - triples.remainder().len());
        pcm
    }
}

struct Driver {
    ws_url: String,
    api_key: String,
    interaction_id: String,
    manual_vad: bool,
    /// Ends the session once the gateway has dropped its handle.
    receiver: mpsc::UnboundedReceiver<RealtimeClientMessage>,
    events: mpsc::Sender<Result<RealtimeProviderEvent, Error>>,
    translator: InteractionTranslator,
    silence: TrailingSilence,
    duplex_audio: Option<DuplexAudio>,
    /// Whether a manual-VAD `activity_start` still awaits its `activity_end`.
    activity_open: bool,
}

/// Opens a Live Interactions session: creates the interaction, attaches the
/// socket and spawns the driver that relays both directions.
pub(crate) async fn connect(
    request: RealtimeProviderRequest<'_>,
    http_client: &TensorzeroHttpClient,
    http_base: &str,
    ws_url: &str,
    api_key: &str,
) -> Result<RealtimeSession, Error> {
    let RealtimeProviderRequest {
        config, model_name, ..
    } = request;
    let RealtimeSessionConfig {
        input_audio_format:
            tensorzero_inference_types::realtime::RealtimeAudioFormat::Pcm16 { rate },
        turn_detection,
        ..
    } = config;
    let duplex = model_name == GEMINI_LIVE_DUPLEX_1;
    let manual_vad = !duplex && matches!(turn_detection, RealtimeTurnDetection::Manual);

    let body = build_create_request(config, model_name);
    let raw_request = serde_json::to_string(&body).map_err(|e| {
        Error::new(ErrorDetails::Serialization {
            message: format!("Failed to serialize Gemini Live interaction request: {e}"),
        })
    })?;
    let interaction =
        create_interaction(http_client, http_base, api_key, &body, &raw_request).await?;
    let socket = attach_interaction(ws_url, api_key, &interaction.id).await?;

    let (to_provider, receiver) = mpsc::unbounded_channel();
    let (events, event_receiver) = mpsc::channel(256);
    // The gateway holds the other end, so this cannot fail; a closed channel just
    // means it gave up before we started.
    let _ = events.send(Ok(RealtimeProviderEvent::Ready)).await;

    let driver = Driver {
        ws_url: ws_url.to_string(),
        api_key: api_key.to_string(),
        interaction_id: interaction.id,
        manual_vad,
        receiver,
        events,
        translator: InteractionTranslator {
            duplex,
            ..Default::default()
        },
        silence: TrailingSilence::new(if duplex { 16_000 } else { *rate }),
        duplex_audio: duplex.then(DuplexAudio::default),
        activity_open: false,
    };
    // Deliberately untracked: the driver is bounded by the client connection.
    // When the gateway drops `to_provider`, the driver completes the interaction
    // and exits, so there is nothing to wait for at shutdown.
    #[expect(clippy::disallowed_methods)]
    tokio::spawn(driver.run(socket));

    Ok(RealtimeSession {
        to_provider,
        events: Box::pin(ReceiverStream::new(event_receiver)),
        raw_request,
        // Duplex fixes the system instruction at creation.
        supports_session_update: !duplex,
    })
}

impl Driver {
    async fn run(mut self, mut socket: GeminiSocket) {
        let mut reconnects_left = MAX_RECONNECTS;
        let mut backoff = Duration::from_millis(500);
        let mut pad_tick = interval(SILENCE_CHUNK);
        pad_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        // Cleared on first use so the session does not open with a silent chunk.
        pad_tick.reset();

        loop {
            let go_away = match self.relay(&mut socket, &mut pad_tick).await {
                Disconnect::Finished | Disconnect::Ended => return,
                Disconnect::GoAway => true,
                Disconnect::Lost => false,
            };
            if go_away {
                // A routine rotation: fresh retry budget, reattach promptly.
                reconnects_left = MAX_RECONNECTS;
                backoff = Duration::from_millis(200);
            }
            // Reattach in a loop: a failed attempt retries without touching the dead
            // socket again.
            let new_socket = loop {
                if reconnects_left == 0 {
                    let _ = self
                        .events
                        .send(Err(upstream_error(format!(
                            "Gemini Live connection lost and could not be re-established after {MAX_RECONNECTS} attempts"
                        ))))
                        .await;
                    return;
                }
                reconnects_left -= 1;
                if sleep_while_open(&mut self.receiver, backoff).await {
                    return; // The gateway dropped its handle while backing off.
                }
                backoff = (backoff * 2).min(Duration::from_secs(8));
                match attach_interaction(&self.ws_url, &self.api_key, &self.interaction_id).await {
                    Ok(new_socket) => break new_socket,
                    Err(e) => {
                        tracing::warn!(
                            "Gemini Live: failed to reattach interaction ({} attempts left): {e}",
                            reconnects_left
                        );
                    }
                }
            };
            socket = new_socket;
            // Transcript ids and the manual-VAD activity are per connection;
            // conversation state lives upstream.
            self.translator.turn_done();
            self.activity_open = false;
            self.silence.reset();
            if self
                .events
                .send(Ok(RealtimeProviderEvent::Reconnected))
                .await
                .is_err()
            {
                return;
            }
        }
    }

    /// Relays both directions over one connection until it ends for any reason.
    async fn relay(
        &mut self,
        socket: &mut GeminiSocket,
        pad_tick: &mut tokio::time::Interval,
    ) -> Disconnect {
        let mut finishing = false;
        loop {
            tokio::select! {
                message = self.receiver.recv() => {
                    let Some(mut message) = message else {
                        if finishing {
                            return Disconnect::Finished;
                        }
                        // The gateway dropped its handle: end the interaction cleanly.
                        let _ = socket
                            .send_json(&json!({ "event_type": "interaction.complete" }))
                            .await;
                        return Disconnect::Finished;
                    };
                    if let RealtimeClientMessage::AudioDelta(bytes) = &mut message {
                        if let Some(duplex) = &mut self.duplex_audio {
                            *bytes = duplex.downsample(bytes);
                            if bytes.is_empty() {
                                continue;
                            }
                            // Allow for jitter between the client's 100 ms frames.
                            pad_tick.reset_after(Duration::from_millis(200));
                        } else if !self.manual_vad {
                            self.silence.on_audio();
                        }
                    }
                    finishing = matches!(message, RealtimeClientMessage::Finish);
                    let events = build_client_events(&message, self.manual_vad, &mut self.activity_open);
                    for event in &events {
                        if socket.send_json(event).await.is_err() {
                            return Disconnect::Lost;
                        }
                    }
                    // Wait for the terminal usage snapshot on Duplex. The gateway
                    // bounds this wait by dropping its sender on timeout.
                    if finishing && !self.translator.duplex {
                        return Disconnect::Finished;
                    }
                }
                frame = socket.recv_json() => {
                    let event = match frame {
                        Ok(Some(event)) => event,
                        Ok(None) | Err(_) if finishing => return Disconnect::Finished,
                        Ok(None) => {
                            tracing::debug!(
                                "Gemini Live: socket closed by upstream{:?}",
                                socket.close_reason()
                            );
                            return Disconnect::Lost;
                        }
                        Err(e) => {
                            tracing::warn!("Gemini Live: socket read failed: {e}");
                            return Disconnect::Lost;
                        }
                    };
                    let mut out = Vec::new();
                    let flow = self.translator.translate(&event, &mut out);
                    for event in out {
                        if self.events.send(Ok(event)).await.is_err() {
                            return Disconnect::Finished;
                        }
                    }
                    match flow {
                        Flow::Continue => {}
                        Flow::Reconnect => return Disconnect::GoAway,
                        Flow::End => return Disconnect::Ended,
                    }
                }
                _ = pad_tick.tick(), if !self.manual_vad && !finishing => {
                    // Keep the Duplex timeline running even while the model speaks.
                    let chunk = if self.translator.duplex {
                        vec![0; self.silence.chunk_len()]
                    } else if let Some(chunk) = self.silence.next_chunk(self.translator.model_responding()) {
                        chunk
                    } else {
                        continue;
                    };
                    if socket
                        .send_json(&json!({
                            "event_type": "input.audio.append",
                            "data": base64::engine::general_purpose::STANDARD.encode(chunk),
                        }))
                        .await
                        .is_err()
                    {
                        return Disconnect::Lost;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;

    use super::*;

    const USAGE_SNAPSHOT: &str = r#"{
        "total_tokens": 356,
        "total_input_tokens": 125,
        "input_tokens_by_modality": [
            {"modality": "text", "tokens": 64},
            {"modality": "audio", "tokens": 61}
        ],
        "total_output_tokens": 176,
        "output_tokens_by_modality": [{"modality": "audio", "tokens": 176}],
        "total_thought_tokens": 55
    }"#;

    #[gtest]
    fn create_request_carries_audio_only_configuration() {
        let config = RealtimeSessionConfig {
            instructions: Some("You are terse.".to_string()),
            voice: Some("alloy".to_string()),
            speech_language: Some("zh-CN".to_string()),
            reasoning_effort: Some("minimal".to_string()),
            temperature: Some(0.3),
            max_output_tokens: Some(200),
            tools: vec![json!({"type": "function", "name": "get_weather"})],
            ..Default::default()
        };
        let body = build_create_request(&config, "gemini-live-1");
        let json = serde_json::to_value(&body).expect("should serialize");
        expect_eq!(json["model"], "gemini-live-1");
        expect_eq!(json["store"], false);
        expect_eq!(json["system_instruction"], "You are terse.");
        expect_eq!(json["tools"][0]["name"], "get_weather");
        expect_eq!(json["generation_config"]["thinking_level"], "minimal");
        expect_eq!(json["generation_config"]["temperature"], 0.3);
        expect_eq!(json["generation_config"]["max_output_tokens"], 200);
        expect_eq!(
            json["generation_config"]["speech_config"][0]["voice"],
            "Zephyr"
        );
        expect_eq!(
            json["generation_config"]["speech_config"][0]["language"],
            "zh-CN"
        );
        let audio = &json["generation_config"]["audio_config"];
        expect_eq!(audio["input_stream"], "audio/pcm;rate=24000");
        expect_eq!(audio["vad_mode"], "auto");
        // The model is audio-only upstream, so no response modality is ever requested.
        assert!(json.get("response_modalities").is_none());
    }

    #[gtest]
    fn create_request_maps_manual_vad_and_vad_thresholds() {
        let manual = build_create_request(
            &RealtimeSessionConfig {
                turn_detection: RealtimeTurnDetection::Manual,
                ..Default::default()
            },
            "gemini-live-1",
        );
        expect_eq!(
            manual.generation_config.audio_config.vad_mode,
            Some("manual")
        );
        assert!(manual.generation_config.speech_config.is_none());

        let twitchy = build_create_request(
            &RealtimeSessionConfig {
                turn_detection: RealtimeTurnDetection::ServerVad {
                    threshold: Some(0.2),
                    prefix_padding_ms: Some(300),
                    silence_duration_ms: Some(500),
                    create_response: true,
                    interrupt_response: true,
                },
                ..Default::default()
            },
            "gemini-live-1",
        );
        let audio = twitchy.generation_config.audio_config;
        expect_eq!(audio.vad_mode, Some("auto"));
        expect_eq!(audio.start_of_speech_sensitivity, Some("high"));
        expect_eq!(audio.end_of_speech_sensitivity, Some("high"));
        expect_eq!(audio.prefix_padding_ms, Some(300));
        expect_eq!(audio.silence_duration_ms, Some(500));
    }

    #[gtest]
    fn client_events_bracket_manual_vad_audio() {
        let mut activity_open = false;
        let audio = RealtimeClientMessage::AudioDelta(vec![1, 2, 3, 4]);
        // Automatic VAD: audio flows straight through.
        let events = build_client_events(&audio, false, &mut activity_open);
        expect_eq!(events.len(), 1);
        expect_eq!(events[0]["event_type"], "input.audio.append");
        expect_eq!(events[0]["data"], "AQIDBA==");
        expect_eq!(
            build_client_events(
                &RealtimeClientMessage::AudioCommit,
                false,
                &mut activity_open
            ),
            Vec::<Value>::new()
        );

        // Manual VAD: the first append opens an activity, the commit closes it.
        let events = build_client_events(&audio, true, &mut activity_open);
        expect_eq!(events.len(), 2);
        expect_eq!(events[0]["event_type"], "input.audio.activity_start");
        expect_eq!(events[1]["event_type"], "input.audio.append");
        assert!(activity_open);
        let events = build_client_events(&audio, true, &mut activity_open);
        expect_eq!(events.len(), 1);
        let events = build_client_events(
            &RealtimeClientMessage::AudioCommit,
            true,
            &mut activity_open,
        );
        expect_eq!(events.len(), 1);
        expect_eq!(events[0]["event_type"], "input.audio.activity_end");
        assert!(!activity_open);
        // A second commit without audio in between is a no-op (upstream closes on it).
        expect_eq!(
            build_client_events(
                &RealtimeClientMessage::AudioCommit,
                true,
                &mut activity_open
            ),
            Vec::<Value>::new()
        );
    }

    #[gtest]
    fn client_events_shape_text_tool_and_frame_inputs() {
        let mut activity_open = false;
        let events = build_client_events(
            &RealtimeClientMessage::UserInput {
                text: Some("What is in the image?".to_string()),
                media: vec![tensorzero_inference_types::realtime::RealtimeMedia {
                    mime_type: "image/jpeg".to_string(),
                    data: vec![0xff, 0xd8],
                }],
            },
            false,
            &mut activity_open,
        );
        expect_eq!(events.len(), 1);
        expect_eq!(events[0]["event_type"], "input");
        // `content` must be an array; a string closes the socket with 1007.
        let content = events[0]["content"].as_array().expect("array content");
        expect_eq!(content[0]["type"], "image");
        expect_eq!(content[0]["data"], "/9g=");
        expect_eq!(content[1]["text"], "What is in the image?");

        let events = build_client_events(
            &RealtimeClientMessage::ToolResults(vec![
                tensorzero_inference_types::realtime::RealtimeToolResult {
                    call_id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    output: json!({"temperature": 18}),
                    is_error: false,
                },
                tensorzero_inference_types::realtime::RealtimeToolResult {
                    call_id: "call_2".to_string(),
                    name: "lookup".to_string(),
                    output: Value::String("plain text".to_string()),
                    is_error: true,
                },
            ]),
            false,
            &mut activity_open,
        );
        expect_eq!(events.len(), 2);
        expect_eq!(events[0]["event_type"], "function_result");
        expect_eq!(events[0]["result"]["temperature"], 18);
        expect_eq!(events[1]["is_error"], true);
        // Scalar outputs are wrapped so upstream always sees an object.
        expect_eq!(events[1]["result"]["result"], "plain text");

        let events = build_client_events(
            &RealtimeClientMessage::ImageFrame {
                mime_type: "image/png".to_string(),
                data: vec![0x89],
            },
            false,
            &mut activity_open,
        );
        expect_eq!(events[0]["event_type"], "input.video.append");
        expect_eq!(events[0]["mime_type"], "image/png");

        let events = build_client_events(
            &RealtimeClientMessage::UpdateSession {
                instructions: Some("New instructions".to_string()),
                tools: None,
            },
            false,
            &mut activity_open,
        );
        expect_eq!(events[0]["event_type"], "interaction.update");
        expect_eq!(events[0]["system_instruction"], "New instructions");
        assert!(events[0].get("tools").is_none());
    }

    #[gtest]
    fn usage_snapshots_become_per_turn_deltas() {
        let snapshot: Value = serde_json::from_str(USAGE_SNAPSHOT).expect("valid json");
        let usage = usage_from_snapshot(&snapshot).expect("snapshot");
        expect_eq!(usage.input_text_tokens, 64);
        expect_eq!(usage.input_audio_tokens, 61);
        expect_eq!(usage.output_audio_tokens, 176);
        expect_eq!(usage.reasoning_tokens, 55);
        expect_eq!(usage.total_tokens(), 356);

        // A bare snapshot without a modality breakdown falls back to the totals.
        let bare = usage_from_snapshot(&json!({"total_input_tokens": 7, "total_output_tokens": 3}))
            .expect("snapshot");
        expect_eq!(bare.input_text_tokens, 7);
        expect_eq!(bare.output_text_tokens, 3);
        assert_eq!(usage_from_snapshot(&Value::Null), None);

        // Cached prompt tokens are a subset detail reported at the top level.
        let cached = usage_from_snapshot(&json!({
            "total_input_tokens": 100,
            "input_tokens_by_modality": [{"modality": "text", "tokens": 100}],
            "total_cached_tokens": 40,
            "total_output_tokens": 10,
        }))
        .expect("snapshot");
        expect_eq!(cached.cached_input_tokens, 40);
        // Not double counted in the input total.
        expect_eq!(cached.input_tokens(), 100);
    }

    #[gtest]
    fn cumulative_usage_snapshots_are_diffed_across_a_turn() {
        let mut translator = InteractionTranslator::default();
        let first: Value = serde_json::from_str(USAGE_SNAPSHOT).expect("valid json");
        let mut out = Vec::new();
        translator.translate(
            &json!({"event_type": "interaction.status_update", "status": "in_progress", "usage": first}),
            &mut out,
        );
        expect_eq!(out.len(), 1);
        expect_eq!(
            out[0],
            RealtimeProviderEvent::Usage(RealtimeUsage {
                input_text_tokens: 64,
                input_audio_tokens: 61,
                output_audio_tokens: 176,
                reasoning_tokens: 55,
                ..Default::default()
            })
        );

        // Next turn: upstream reports the running total again.
        let mut out = Vec::new();
        translator.translate(
            &json!({"event_type": "interaction.status_update", "status": "in_progress", "usage": {
                "total_input_tokens": 225, "total_output_tokens": 276, "total_thought_tokens": 75,
                "input_tokens_by_modality": [{"modality": "text", "tokens": 164}, {"modality": "audio", "tokens": 61}],
                "output_tokens_by_modality": [{"modality": "audio", "tokens": 276}],
            }}),
            &mut out,
        );
        expect_eq!(out.len(), 1);
        expect_eq!(
            out[0],
            RealtimeProviderEvent::Usage(RealtimeUsage {
                input_text_tokens: 100,
                output_audio_tokens: 100,
                reasoning_tokens: 20,
                ..Default::default()
            })
        );
    }

    #[gtest]
    fn upstream_turn_events_translate_to_provider_events() {
        let mut translator = InteractionTranslator::default();
        let mut out = Vec::new();
        // User barge-in style transcript events first.
        for event in [
            json!({"event_type": "output.transcript.start", "transcript_id": "tr_u", "source": "user"}),
            json!({"event_type": "output.transcript.delta", "transcript_id": "tr_u", "text": "Hello"}),
            json!({"event_type": "output.transcript.stop", "transcript_id": "tr_u"}),
            // A frame with no event_type and no error is ignored.
            json!({"interaction_id": "v1_abc"}),
        ] {
            expect_eq!(translator.translate(&event, &mut out), Flow::Continue);
        }
        expect_eq!(
            out,
            vec![
                RealtimeProviderEvent::SpeechStarted,
                RealtimeProviderEvent::InputTranscriptionDelta("Hello".to_string()),
                RealtimeProviderEvent::SpeechStopped,
            ]
        );

        // Model output: one OutputStarted per turn across audio and transcript.
        let mut out = Vec::new();
        for event in [
            json!({"event_type": "interaction.status_update", "status": "in_progress"}),
            json!({"event_type": "output.audio.start", "stream_id": "out_0"}),
            json!({"event_type": "output.audio.append", "stream_id": "out_0", "data": "AQID"}),
            json!({"event_type": "output.transcript.start", "transcript_id": "tr_m", "source": "model"}),
            json!({"event_type": "output.transcript.delta", "transcript_id": "tr_m", "text": "Hi"}),
            json!({"event_type": "output.audio.append", "stream_id": "out_0", "data": "not base64!"}),
            json!({"event_type": "step.delta", "delta": {"type": "image"}}),
        ] {
            expect_eq!(translator.translate(&event, &mut out), Flow::Continue);
        }
        expect_eq!(
            out,
            vec![
                RealtimeProviderEvent::OutputStarted,
                RealtimeProviderEvent::AudioDelta(vec![1, 2, 3]),
                RealtimeProviderEvent::OutputTranscriptionDelta("Hi".to_string()),
            ]
        );
        assert!(translator.model_responding());

        let mut out = Vec::new();
        expect_eq!(
            translator.translate(
                &json!({"event_type": "interaction.status_update", "status": "idle"}),
                &mut out
            ),
            Flow::Continue
        );
        expect_eq!(out, vec![RealtimeProviderEvent::TurnComplete]);
        assert!(!translator.model_responding());
    }

    #[gtest]
    fn function_calls_interruptions_and_reconnects_translate() {
        let mut translator = InteractionTranslator::default();
        let mut out = Vec::new();
        expect_eq!(
            translator.translate(
                &json!({"event_type": "function_call", "call_id": "call_9", "name": "get_weather", "arguments": {"city": "Paris"}}),
                &mut out
            ),
            Flow::Continue
        );
        expect_eq!(
            out,
            vec![
                RealtimeProviderEvent::OutputStarted,
                RealtimeProviderEvent::ToolCall {
                    call_id: "call_9".to_string(),
                    name: "get_weather".to_string(),
                    arguments: json!({"city": "Paris"}),
                },
            ]
        );
        let mut out = Vec::new();
        expect_eq!(
            translator.translate(
                &json!({"event_type": "interaction.status_update", "status": "requires_action"}),
                &mut out
            ),
            Flow::Continue
        );
        expect_eq!(out, vec![RealtimeProviderEvent::RequiresAction]);

        let mut out = Vec::new();
        translator.translate(
            &json!({"event_type": "output.audio.start", "stream_id": "out_1"}),
            &mut out,
        );
        let mut interrupted = Vec::new();
        translator.translate(
            &json!({"event_type": "output.interrupted"}),
            &mut interrupted,
        );
        expect_eq!(interrupted, vec![RealtimeProviderEvent::Interrupted]);
        assert!(!translator.model_responding());

        let mut out = Vec::new();
        expect_eq!(
            translator.translate(
                &json!({"event_type": "interaction.requires_reconnection"}),
                &mut out
            ),
            Flow::Reconnect
        );
        expect_eq!(out, vec![RealtimeProviderEvent::GoAway]);

        let mut out = Vec::new();
        expect_eq!(
            translator.translate(
                &json!({"event_type": "error", "error": {"code": "invalid_request", "message": "bad"}}),
                &mut out
            ),
            Flow::End
        );
        let error_message = match out.first() {
            Some(RealtimeProviderEvent::Error(error)) => error.to_string(),
            other => format!("expected an error event, got {other:?}"),
        };
        expect_that!(error_message, contains_substring("invalid_request: bad"));
    }

    #[gtest]
    fn speech_language_alone_keeps_a_speech_config() {
        let config = RealtimeSessionConfig {
            speech_language: Some("fr-FR".to_string()),
            ..Default::default()
        };
        let body = build_create_request(&config, "gemini-live-1");
        let json = serde_json::to_value(&body).expect("should serialize");
        expect_eq!(
            json["generation_config"]["speech_config"][0]["language"],
            "fr-FR"
        );
        expect_eq!(
            json["generation_config"]["speech_config"][0]["voice"],
            "Zephyr"
        );
    }

    #[gtest]
    fn audio_append_starts_output_and_failed_status_ends_the_interaction() {
        let mut translator = InteractionTranslator::default();
        let mut out = Vec::new();
        let flow = translator.translate(
            &json!({"event_type": "output.audio.append", "data": "AQID"}),
            &mut out,
        );
        expect_eq!(flow, Flow::Continue);
        expect_eq!(
            out,
            vec![
                RealtimeProviderEvent::OutputStarted,
                RealtimeProviderEvent::AudioDelta(vec![1, 2, 3]),
            ]
        );

        let mut out = Vec::new();
        let flow = translator.translate(
            &json!({"event_type": "interaction.status_update", "status": "failed", "error": {"message": "boom"}}),
            &mut out,
        );
        expect_eq!(flow, Flow::End);
        assert!(matches!(out.first(), Some(RealtimeProviderEvent::Error(_))));
    }
}
