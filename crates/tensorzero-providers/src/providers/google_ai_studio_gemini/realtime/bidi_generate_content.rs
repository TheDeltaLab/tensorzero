// Modified by Delta-AI under Apache 2.0
//! BidiGenerateContent transport for Gemini Live (the fallback for the Google AI
//! Studio provider).
//!
//! Protocol (GA):
//! 1. One WebSocket at `.../BidiGenerateContent?key=<api key>`; the first client
//!    frame is `setup` and the first server frame `setupComplete`.
//! 2. Discrete input goes as `clientContent { turns, turnComplete: true }`,
//!    streaming input as `realtimeInput { audio | video | activityStart |
//!    activityEnd }`. Output arrives as `serverContent { modelTurn,
//!    outputTranscription, inputTranscription, interrupted, turnComplete }`, and
//!    `usageMetadata` rides on the `turnComplete` frame, one block per turn.
//! 3. Function calls arrive as `toolCall { functionCalls }` followed by
//!    `turnComplete`; `toolResponse` makes the model continue.
//! 4. `goAway` precedes a forced disconnect; `sessionResumption.handle` re-attaches
//!    to the conversation on a new socket.
//!
//! Unlike Live Interactions, the conversation cannot be reconfigured once the
//! session is set up, so `UpdateSession` messages are dropped (the gateway tells
//! the client through [`RealtimeSession::supports_session_update`]).
//! `gemini-live-1` only produces audio on this transport too, so a text-only
//! session still runs upstream as audio and the gateway relays the transcript.

use std::time::Duration;

use base64::Engine;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::{Instant, MissedTickBehavior, interval, timeout};
use tokio_stream::wrappers::ReceiverStream;

use super::{
    GeminiSocket, MAX_RECONNECTS, SESSION_HELLO_TIMEOUT, SILENCE_CHUNK, TrailingSilence,
    gemini_voice, sleep_while_open, thinking_level, upstream_error,
};
use tensorzero_error::{Error, ErrorDetails};
use tensorzero_inference_types::realtime::{
    RealtimeAudioFormat, RealtimeClientMessage, RealtimeProviderEvent, RealtimeProviderRequest,
    RealtimeSession, RealtimeSessionConfig, RealtimeTurnDetection, RealtimeUsage,
};

// =============================================================================
// Setup frame
// =============================================================================

/// `{"audio": {}}`-style flags: present means enabled, there is nothing to configure.
#[derive(Clone, Debug, Serialize)]
struct Empty {}

#[derive(Clone, Debug, Serialize)]
struct SetupFrame {
    setup: Setup,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Setup {
    model: String,
    generation_config: GenerationConfig,
    realtime_input_config: RealtimeInputConfig,
    output_audio_transcription: Empty,
    input_audio_transcription: Empty,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<SystemInstruction>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<FunctionDeclarations>,
    session_resumption: SessionResumption,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig {
    response_modalities: &'static [&'static str],
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_config: Option<ThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speech_config: Option<BidiSpeechConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ThinkingConfig {
    thinking_level: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BidiSpeechConfig {
    voice_config: VoiceConfig,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct VoiceConfig {
    prebuilt_voice_config: PrebuiltVoiceConfig,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PrebuiltVoiceConfig {
    voice_name: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct RealtimeInputConfig {
    automatic_activity_detection: AutomaticActivityDetection,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AutomaticActivityDetection {
    #[serde(skip_serializing_if = "Option::is_none")]
    disabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    start_of_speech_sensitivity: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    end_of_speech_sensitivity: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_padding_ms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    silence_duration_ms: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct SystemInstruction {
    parts: Vec<SystemInstructionPart>,
}

#[derive(Clone, Debug, Serialize)]
struct SystemInstructionPart {
    text: String,
}

/// Bidi nests declarations one level deeper than OpenAI's flat tool shape.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FunctionDeclarations {
    function_declarations: Vec<Value>,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct SessionResumption {
    #[serde(skip_serializing_if = "Option::is_none")]
    handle: Option<String>,
}

/// Maps the OpenAI VAD `threshold` (0..1, higher means harder to trigger speech)
/// onto Gemini's sensitivity knobs, which only have two steps.
fn sensitivity(threshold: Option<f32>, end: bool) -> Option<&'static str> {
    match threshold? {
        t if t < 0.4 => Some(if end {
            "END_SENSITIVITY_HIGH"
        } else {
            "START_SENSITIVITY_HIGH"
        }),
        t if t > 0.7 => Some(if end {
            "END_SENSITIVITY_LOW"
        } else {
            "START_SENSITIVITY_LOW"
        }),
        _ => None,
    }
}

/// Converts OpenAI flat function tools into Bidi function declarations.
fn function_declarations(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .filter(|tool| tool["type"] == "function")
        .map(|tool| {
            let mut declaration = serde_json::Map::new();
            declaration.insert("name".to_string(), tool["name"].clone());
            if !tool["description"].is_null() {
                declaration.insert("description".to_string(), tool["description"].clone());
            }
            if !tool["parameters"].is_null() {
                declaration.insert("parameters".to_string(), tool["parameters"].clone());
            }
            Value::Object(declaration)
        })
        .collect()
}

/// Builds the `setup` frame for a realtime session configuration.
fn build_setup_frame(
    config: &RealtimeSessionConfig,
    model_name: &str,
    resumption_handle: Option<&str>,
) -> SetupFrame {
    let RealtimeSessionConfig {
        instructions,
        voice,
        speech_language: _,
        input_audio_format: RealtimeAudioFormat::Pcm16 { rate: _ },
        turn_detection,
        tools,
        reasoning_effort,
        temperature,
        max_output_tokens,
        ..
    } = config;

    let activity_detection = match turn_detection {
        RealtimeTurnDetection::ServerVad {
            threshold,
            prefix_padding_ms,
            silence_duration_ms,
            ..
        } => AutomaticActivityDetection {
            disabled: None,
            start_of_speech_sensitivity: sensitivity(*threshold, false),
            end_of_speech_sensitivity: sensitivity(*threshold, true),
            prefix_padding_ms: *prefix_padding_ms,
            silence_duration_ms: *silence_duration_ms,
        },
        RealtimeTurnDetection::Manual => AutomaticActivityDetection {
            disabled: Some(true),
            start_of_speech_sensitivity: None,
            end_of_speech_sensitivity: None,
            prefix_padding_ms: None,
            silence_duration_ms: None,
        },
    };

    SetupFrame {
        setup: Setup {
            model: format!("models/{model_name}"),
            // The model is audio-only upstream, whatever the client asked for.
            generation_config: GenerationConfig {
                response_modalities: &["AUDIO"],
                thinking_config: thinking_level(reasoning_effort.as_deref()).map(|level| {
                    ThinkingConfig {
                        thinking_level: level.to_uppercase(),
                    }
                }),
                speech_config: voice.as_ref().map(|voice| BidiSpeechConfig {
                    voice_config: VoiceConfig {
                        prebuilt_voice_config: PrebuiltVoiceConfig {
                            voice_name: gemini_voice(voice).to_string(),
                        },
                    },
                }),
                temperature: *temperature,
                max_output_tokens: *max_output_tokens,
            },
            realtime_input_config: RealtimeInputConfig {
                automatic_activity_detection: activity_detection,
            },
            output_audio_transcription: Empty {},
            input_audio_transcription: Empty {},
            system_instruction: instructions.as_ref().map(|text| SystemInstruction {
                parts: vec![SystemInstructionPart { text: text.clone() }],
            }),
            tools: {
                let declarations = function_declarations(tools);
                if declarations.is_empty() {
                    Vec::new()
                } else {
                    vec![FunctionDeclarations {
                        function_declarations: declarations,
                    }]
                }
            },
            session_resumption: SessionResumption {
                handle: resumption_handle.map(str::to_string),
            },
        },
    }
}

// =============================================================================
// Client messages -> BidiGenerateContent frames
// =============================================================================

/// Converts a gateway message into the upstream frames that carry it.
///
/// Under manual turn detection, audio must be bracketed by `activityStart` /
/// `activityEnd`; `activity_open` tracks that pairing because an unpaired
/// `activityEnd` closes the socket with 1007.
pub(crate) fn build_client_events(
    message: &RealtimeClientMessage,
    manual_vad: bool,
    input_mime_type: &str,
    activity_open: &mut bool,
) -> Vec<Value> {
    match message {
        // The conversation cannot be reconfigured after `setup` on this transport.
        RealtimeClientMessage::UpdateSession { .. } => Vec::new(),
        RealtimeClientMessage::AudioDelta(bytes) => {
            let mut frames = Vec::new();
            if manual_vad && !*activity_open {
                *activity_open = true;
                frames.push(json!({ "realtimeInput": { "activityStart": {} } }));
            }
            frames.push(json!({
                "realtimeInput": {
                    "audio": {
                        "mimeType": input_mime_type,
                        "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                    },
                },
            }));
            frames
        }
        RealtimeClientMessage::AudioCommit => {
            if manual_vad && *activity_open {
                *activity_open = false;
                vec![json!({ "realtimeInput": { "activityEnd": {} } })]
            } else {
                Vec::new()
            }
        }
        RealtimeClientMessage::UserInput { text, media } => {
            let mut parts = Vec::new();
            for part in media {
                parts.push(json!({
                    "inlineData": {
                        "mimeType": part.mime_type,
                        "data": base64::engine::general_purpose::STANDARD.encode(&part.data),
                    },
                }));
            }
            if let Some(text) = text {
                parts.push(json!({ "text": text }));
            }
            if parts.is_empty() {
                return Vec::new();
            }
            vec![json!({
                "clientContent": {
                    "turns": [{ "role": "user", "parts": parts }],
                    "turnComplete": true,
                },
            })]
        }
        RealtimeClientMessage::ImageFrame { mime_type, data } => vec![json!({
            "realtimeInput": {
                "video": {
                    "mimeType": mime_type,
                    "data": base64::engine::general_purpose::STANDARD.encode(data),
                },
            },
        })],
        RealtimeClientMessage::ToolResults(results) => vec![json!({
            "toolResponse": {
                "functionResponses": results
                    .iter()
                    .map(|result| {
                        json!({
                            "id": result.call_id,
                            "name": result.name,
                            // Upstream wants an object; wrap scalar outputs.
                            "response": if result.output.is_object() {
                                result.output.clone()
                            } else {
                                json!({ "result": result.output })
                            },
                        })
                    })
                    .collect::<Vec<_>>(),
            },
        })],
        // BidiGenerateContent has no cancel: the model's own barge-in handling is
        // the only interruption path.
        RealtimeClientMessage::Cancel => Vec::new(),
        // Closing the socket is all it takes; the driver does that.
        RealtimeClientMessage::Finish => Vec::new(),
    }
}

// =============================================================================
// BidiGenerateContent frames -> provider events
// =============================================================================

/// What the driver should do after handing it an upstream frame.
#[derive(Debug, PartialEq, Eq)]
enum Flow {
    Continue,
    /// Upstream asked us to reconnect (`goAway`).
    Reconnect,
    /// The session is over; no reconnect can bring it back.
    End,
}

/// Stateful translation from BidiGenerateContent frames to neutral provider events.
#[derive(Debug, Default)]
struct BidiTranslator {
    user_speaking: bool,
    /// Whether the current turn already produced output.
    output_started: bool,
    /// Function calls of the current turn that have not been answered yet.
    pending_calls: Vec<String>,
    /// Handle to resume the conversation on a new socket.
    resumption_handle: Option<String>,
}

impl BidiTranslator {
    fn translate(&mut self, event: &Value, out: &mut Vec<RealtimeProviderEvent>) -> Flow {
        if !event["error"].is_null() {
            out.push(RealtimeProviderEvent::Error(upstream_error(format!(
                "Gemini Live error: {}",
                event["error"]["message"]
                    .as_str()
                    .unwrap_or(&event.to_string())
            ))));
            return Flow::End;
        }
        // Usage is emitted first so that it lands before the turn end in the same frame.
        if let Some(usage) = usage_from_metadata(&event["usageMetadata"]) {
            out.push(RealtimeProviderEvent::Usage(usage));
        }
        if let Some(handle) = event["sessionResumptionUpdate"]["newHandle"].as_str() {
            self.resumption_handle = Some(handle.to_string());
        }
        if event["goAway"].is_object() {
            out.push(RealtimeProviderEvent::GoAway);
            return Flow::Reconnect;
        }
        if let Some(calls) = event["toolCall"]["functionCalls"].as_array() {
            self.start_output(out);
            for call in calls {
                let call_id = call["id"].as_str().unwrap_or_default().to_string();
                self.pending_calls.push(call_id.clone());
                out.push(RealtimeProviderEvent::ToolCall {
                    call_id,
                    name: call["name"].as_str().unwrap_or_default().to_string(),
                    arguments: match &call["args"] {
                        Value::String(raw) => serde_json::from_str(raw).unwrap_or(Value::Null),
                        other => other.clone(),
                    },
                });
            }
        }
        if event["toolCallCancellation"].is_object() {
            self.pending_calls.clear();
            if self.output_started {
                self.output_started = false;
                out.push(RealtimeProviderEvent::Interrupted);
            }
        }
        if let Some(content) = event.get("serverContent") {
            self.server_content(content, out);
        }
        if let Some(activity) = event["voiceActivity"]["type"].as_str() {
            self.voice_activity(activity, out);
        }
        Flow::Continue
    }

    fn server_content(&mut self, content: &Value, out: &mut Vec<RealtimeProviderEvent>) {
        // Upstream spells the barge-in flag `interrupted`; accept both spellings.
        if content["interrupted"].as_bool() == Some(true)
            || content["interruption"].as_bool() == Some(true)
        {
            self.output_started = false;
            self.pending_calls.clear();
            out.push(RealtimeProviderEvent::Interrupted);
        }
        for part in content["modelTurn"]["parts"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if let Some(bytes) = decode_audio(&part["inlineData"]["data"]) {
                self.start_output(out);
                out.push(RealtimeProviderEvent::AudioDelta(bytes));
            } else if let Some(text) = part["text"].as_str()
                && !text.is_empty()
            {
                self.start_output(out);
                out.push(RealtimeProviderEvent::TextDelta(text.to_string()));
            }
        }
        if let Some(text) = content["outputTranscription"]["text"].as_str() {
            self.start_output(out);
            out.push(RealtimeProviderEvent::OutputTranscriptionDelta(
                text.to_string(),
            ));
        }
        if let Some(transcription) = content.get("inputTranscription") {
            if let Some(text) = transcription["text"].as_str() {
                if !self.user_speaking {
                    self.user_speaking = true;
                    out.push(RealtimeProviderEvent::SpeechStarted);
                }
                out.push(RealtimeProviderEvent::InputTranscriptionDelta(
                    text.to_string(),
                ));
            }
            if transcription["finished"].as_bool() == Some(true) {
                self.stop_speech(out);
            }
        }
        if content["turnComplete"].as_bool() == Some(true) {
            self.output_started = false;
            let waiting_for_tools = !self.pending_calls.is_empty();
            self.pending_calls.clear();
            out.push(if waiting_for_tools {
                RealtimeProviderEvent::RequiresAction
            } else {
                RealtimeProviderEvent::TurnComplete
            });
        }
    }

    fn voice_activity(&mut self, activity: &str, out: &mut Vec<RealtimeProviderEvent>) {
        match activity {
            "ACTIVITY_START" if !self.user_speaking => {
                self.user_speaking = true;
                out.push(RealtimeProviderEvent::SpeechStarted);
            }
            "ACTIVITY_END" => self.stop_speech(out),
            _ => {}
        }
    }

    fn stop_speech(&mut self, out: &mut Vec<RealtimeProviderEvent>) {
        if self.user_speaking {
            self.user_speaking = false;
            out.push(RealtimeProviderEvent::SpeechStopped);
        }
    }

    fn start_output(&mut self, out: &mut Vec<RealtimeProviderEvent>) {
        if !self.output_started {
            self.output_started = true;
            out.push(RealtimeProviderEvent::OutputStarted);
        }
    }

    fn model_responding(&self) -> bool {
        self.output_started
    }
}

/// Bidi reports one usage block per turn (camelCase, modality names upper-cased).
/// `None` when the frame carries no usage block at all.
fn usage_from_metadata(metadata: &Value) -> Option<RealtimeUsage> {
    if !metadata.is_object() {
        return None;
    }
    let tokens = |value: &Value| value.as_u64().unwrap_or(0) as u32;
    let mut result = RealtimeUsage {
        cached_input_tokens: tokens(&metadata["cachedContentTokenCount"]),
        reasoning_tokens: tokens(&metadata["thoughtsTokenCount"]),
        ..Default::default()
    };
    for entry in metadata["promptTokensDetails"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let entry_tokens = tokens(&entry["tokenCount"]);
        match entry["modality"].as_str().unwrap_or_default() {
            "AUDIO" => result.input_audio_tokens += entry_tokens,
            "IMAGE" => result.input_image_tokens += entry_tokens,
            _ => result.input_text_tokens += entry_tokens,
        }
    }
    // Without modality details the whole prompt is unattributed; it is text by
    // default. `cachedContentTokenCount` is a detail of the prompt, not extra
    // input, so it must not hide a missing breakdown.
    if result.input_text_tokens + result.input_audio_tokens + result.input_image_tokens == 0 {
        result.input_text_tokens = tokens(&metadata["promptTokenCount"]);
    }
    for entry in metadata["responseTokensDetails"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let entry_tokens = tokens(&entry["tokenCount"]);
        match entry["modality"].as_str().unwrap_or_default() {
            "AUDIO" => result.output_audio_tokens += entry_tokens,
            _ => result.output_text_tokens += entry_tokens,
        }
    }
    if result.output_text_tokens + result.output_audio_tokens == 0 {
        result.output_text_tokens =
            tokens(&metadata["responseTokenCount"]).max(tokens(&metadata["candidatesTokenCount"]));
    }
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

/// What ended the read loop of a connection.
#[derive(Debug, PartialEq, Eq)]
enum Disconnect {
    /// The gateway went away.
    Finished,
    /// Upstream signalled the end of the session.
    Ended,
    /// The socket dropped unexpectedly.
    Lost,
    /// Upstream announced `goAway`: a routine rotation, not a failure, so it does
    /// not consume retry budget.
    GoAway,
}

struct Driver {
    ws_url: String,
    api_key: String,
    setup: Setup,
    manual_vad: bool,
    input_mime_type: String,
    /// Ends the session once the gateway has dropped its handle.
    receiver: mpsc::UnboundedReceiver<RealtimeClientMessage>,
    events: mpsc::Sender<Result<RealtimeProviderEvent, Error>>,
    translator: BidiTranslator,
    silence: TrailingSilence,
    /// Whether a manual-VAD `activityStart` still awaits its `activityEnd`.
    activity_open: bool,
}

/// Opens a BidiGenerateContent session: connects, sends `setup`, waits for
/// `setupComplete` and spawns the driver that relays both directions.
pub(crate) async fn connect(
    request: RealtimeProviderRequest<'_>,
    ws_url: &str,
    api_key: &str,
) -> Result<RealtimeSession, Error> {
    let RealtimeProviderRequest {
        config, model_name, ..
    } = request;
    let RealtimeSessionConfig {
        input_audio_format: RealtimeAudioFormat::Pcm16 { rate },
        turn_detection,
        ..
    } = config;
    let manual_vad = matches!(turn_detection, RealtimeTurnDetection::Manual);

    let setup = build_setup_frame(config, model_name, None);
    let raw_request = serde_json::to_string(&setup).map_err(|e| {
        Error::new(ErrorDetails::Serialization {
            message: format!("Failed to serialize Gemini Live setup frame: {e}"),
        })
    })?;
    let socket = attach(ws_url, api_key, &setup).await?;

    let (to_provider, receiver) = mpsc::unbounded_channel();
    let (events, event_receiver) = mpsc::channel(256);
    // The gateway holds the other end, so this cannot fail; a closed channel just
    // means it gave up before we started.
    let _ = events.send(Ok(RealtimeProviderEvent::Ready)).await;

    let driver = Driver {
        ws_url: ws_url.to_string(),
        api_key: api_key.to_string(),
        setup: setup.setup,
        manual_vad,
        input_mime_type: format!("audio/pcm;rate={rate}"),
        receiver,
        events,
        translator: BidiTranslator::default(),
        silence: TrailingSilence::new(*rate),
        activity_open: false,
    };
    // Deliberately untracked: the driver is bounded by the client connection.
    // When the gateway drops `to_provider`, the driver sends the closing frame
    // and exits, so there is nothing to wait for at shutdown.
    #[expect(clippy::disallowed_methods)]
    tokio::spawn(driver.run(socket));

    Ok(RealtimeSession {
        to_provider,
        events: Box::pin(ReceiverStream::new(event_receiver)),
        raw_request,
        supports_session_update: false,
    })
}

/// Opens the socket and performs the `setup` / `setupComplete` handshake.
async fn attach(ws_url: &str, api_key: &str, setup: &SetupFrame) -> Result<GeminiSocket, Error> {
    // The key travels as a query parameter on this protocol; it is therefore never
    // part of an error message (see `GeminiSocket::open`).
    let mut socket = GeminiSocket::open(&format!("{ws_url}?key={api_key}"), &[]).await?;
    socket
        .send_json(&serde_json::to_value(setup).unwrap_or(Value::Null))
        .await?;
    match timeout(SESSION_HELLO_TIMEOUT, socket.recv_json()).await {
        Err(_) => Err(upstream_error(format!(
            "Timed out after {SESSION_HELLO_TIMEOUT:?} waiting for setupComplete from Gemini Live"
        ))),
        Ok(Err(e)) => Err(e),
        Ok(Ok(None)) => Err(upstream_error(format!(
            "Gemini Live closed the WebSocket during setup{}",
            socket
                .close_reason()
                .map_or_else(String::new, |reason| format!(": {reason}"))
        ))),
        Ok(Ok(Some(frame))) => {
            if frame.get("setupComplete").is_none() {
                return Err(upstream_error(format!(
                    "Gemini Live rejected the setup frame: {}",
                    frame["error"]["message"]
                        .as_str()
                        .unwrap_or(&frame.to_string())
                )));
            }
            Ok(socket)
        }
    }
}

/// Bidi drops a session after two minutes without traffic in either direction,
/// and WebSocket pings do not count. A short silent chunk does.
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
const KEEPALIVE_CHUNK_MS: u32 = 20;

impl Driver {
    async fn run(mut self, mut socket: GeminiSocket) {
        let mut reconnects_left = MAX_RECONNECTS;
        let mut backoff = Duration::from_millis(500);
        let mut pad_tick = interval(SILENCE_CHUNK);
        pad_tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        pad_tick.reset();
        let mut last_activity = Instant::now();

        loop {
            let go_away = match self
                .relay(&mut socket, &mut pad_tick, &mut last_activity)
                .await
            {
                Disconnect::Finished | Disconnect::Ended => return,
                Disconnect::GoAway => true,
                Disconnect::Lost => false,
            };
            if go_away {
                // A routine rotation: fresh retry budget, resume promptly.
                reconnects_left = MAX_RECONNECTS;
                backoff = Duration::from_millis(200);
            }
            // `sessionResumption.handle` carries the conversation over to the new socket.
            let setup = SetupFrame {
                setup: Setup {
                    session_resumption: SessionResumption {
                        handle: self.translator.resumption_handle.clone(),
                    },
                    ..self.setup.clone()
                },
            };
            // A failed attach retries here without touching the dead socket again.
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
                match attach(&self.ws_url, &self.api_key, &setup).await {
                    Ok(new_socket) => break new_socket,
                    Err(e) => {
                        tracing::warn!(
                            "Gemini Live: failed to resume session ({} attempts left): {e}",
                            reconnects_left
                        );
                    }
                }
            };
            socket = new_socket;
            self.translator.output_started = false;
            self.translator.pending_calls.clear();
            self.translator.user_speaking = false;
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
        last_activity: &mut Instant,
    ) -> Disconnect {
        loop {
            tokio::select! {
                message = self.receiver.recv() => {
                    let Some(message) = message else {
                        // The gateway dropped its handle; closing the socket ends the session.
                        return Disconnect::Finished;
                    };
                    if matches!(message, RealtimeClientMessage::AudioDelta(_)) && !self.manual_vad {
                        self.silence.on_audio();
                    }
                    let frames = build_client_events(
                        &message,
                        self.manual_vad,
                        &self.input_mime_type,
                        &mut self.activity_open,
                    );
                    if matches!(message, RealtimeClientMessage::Finish) {
                        return Disconnect::Finished;
                    }
                    for frame in &frames {
                        if socket.send_json(frame).await.is_err() {
                            return Disconnect::Lost;
                        }
                    }
                    if !frames.is_empty() {
                        *last_activity = Instant::now();
                    }
                }
                frame = socket.recv_json() => {
                    let event = match frame {
                        Ok(Some(event)) => event,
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
                    *last_activity = Instant::now();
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
                _ = pad_tick.tick() => {
                    if self.manual_vad {
                        continue;
                    }
                    let now = Instant::now();
                    let idle = now.duration_since(*last_activity) >= KEEPALIVE_INTERVAL;
                    let frame = if idle {
                        *last_activity = now;
                        Some(self.audio_frame(vec![0u8; self.keepalive_len()]))
                    } else {
                        self.silence
                            .next_chunk(self.translator.model_responding())
                            .map(|chunk| self.audio_frame(chunk))
                    };
                    let Some(frame) = frame else {
                        continue;
                    };
                    if socket.send_json(&frame).await.is_err() {
                        return Disconnect::Lost;
                    }
                }
            }
        }
    }

    fn audio_frame(&self, bytes: Vec<u8>) -> Value {
        json!({
            "realtimeInput": {
                "audio": {
                    "mimeType": self.input_mime_type,
                    "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                },
            },
        })
    }

    fn keepalive_len(&self) -> usize {
        (self.silence.chunk_len() * KEEPALIVE_CHUNK_MS as usize) / 100
    }
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;

    use super::*;
    use tensorzero_inference_types::realtime::{RealtimeMedia, RealtimeToolResult};

    fn translate(
        translator: &mut BidiTranslator,
        frame: Value,
    ) -> (Flow, Vec<RealtimeProviderEvent>) {
        let mut out = Vec::new();
        let flow = translator.translate(&frame, &mut out);
        (flow, out)
    }

    #[gtest]
    fn setup_frame_carries_model_audio_only_configuration() {
        let config = RealtimeSessionConfig {
            instructions: Some("You are terse.".to_string()),
            voice: Some("alloy".to_string()),
            reasoning_effort: Some("minimal".to_string()),
            temperature: Some(0.2),
            max_output_tokens: Some(128),
            tools: vec![json!({
                "type": "function",
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            })],
            ..Default::default()
        };
        let frame = serde_json::to_value(build_setup_frame(&config, "gemini-live-1", None))
            .expect("should serialize");
        let setup = &frame["setup"];
        expect_eq!(setup["model"], "models/gemini-live-1");
        expect_eq!(setup["generationConfig"]["responseModalities"][0], "AUDIO");
        expect_eq!(
            setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
            "Zephyr"
        );
        expect_eq!(
            setup["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "MINIMAL"
        );
        expect_eq!(setup["generationConfig"]["temperature"], 0.2);
        expect_eq!(setup["generationConfig"]["maxOutputTokens"], 128);
        expect_eq!(
            setup["systemInstruction"]["parts"][0]["text"],
            "You are terse."
        );
        expect_eq!(
            setup["tools"][0]["functionDeclarations"][0]["name"],
            "get_weather"
        );
        expect_eq!(
            setup["realtimeInputConfig"]["automaticActivityDetection"],
            json!({})
        );
        expect_eq!(setup["outputAudioTranscription"], json!({}));
        expect_eq!(setup["inputAudioTranscription"], json!({}));
        expect_eq!(setup["sessionResumption"], json!({}));
    }

    #[gtest]
    fn function_declarations_omit_missing_fields_and_empty_tool_lists() {
        let config = RealtimeSessionConfig {
            tools: vec![json!({"type": "function", "name": "ping"})],
            ..Default::default()
        };
        let frame = serde_json::to_value(build_setup_frame(&config, "gemini-live-1", None))
            .expect("should serialize");
        let declaration = &frame["setup"]["tools"][0]["functionDeclarations"][0];
        expect_eq!(declaration["name"], "ping");
        assert!(declaration.get("description").is_none());
        assert!(declaration.get("parameters").is_none());

        // Tools that produce no declarations send no tools at all.
        let config = RealtimeSessionConfig {
            tools: vec![json!({"type": "web_search"})],
            ..Default::default()
        };
        let frame = serde_json::to_value(build_setup_frame(&config, "gemini-live-1", None))
            .expect("should serialize");
        assert!(frame["setup"].get("tools").is_none());
    }

    #[gtest]
    fn setup_frame_maps_vad_and_resumption() {
        let config = RealtimeSessionConfig {
            turn_detection: RealtimeTurnDetection::ServerVad {
                threshold: Some(0.2),
                prefix_padding_ms: Some(250),
                silence_duration_ms: Some(400),
                create_response: true,
                interrupt_response: true,
            },
            ..Default::default()
        };
        let frame = serde_json::to_value(build_setup_frame(&config, "gemini-live-1", Some("h-1")))
            .expect("should serialize");
        let vad = &frame["setup"]["realtimeInputConfig"]["automaticActivityDetection"];
        expect_eq!(vad["startOfSpeechSensitivity"], "START_SENSITIVITY_HIGH");
        expect_eq!(vad["endOfSpeechSensitivity"], "END_SENSITIVITY_HIGH");
        expect_eq!(vad["prefixPaddingMs"], 250);
        expect_eq!(vad["silenceDurationMs"], 400);
        expect_eq!(frame["setup"]["sessionResumption"]["handle"], "h-1");

        let manual = RealtimeSessionConfig {
            turn_detection: RealtimeTurnDetection::Manual,
            ..Default::default()
        };
        let frame = serde_json::to_value(build_setup_frame(&manual, "gemini-live-1", None))
            .expect("should serialize");
        expect_eq!(
            frame["setup"]["realtimeInputConfig"]["automaticActivityDetection"]["disabled"],
            true
        );
    }

    #[gtest]
    fn client_events_shape_audio_text_image_and_tools() {
        let mut activity_open = false;
        let audio = |bytes: Vec<u8>| RealtimeClientMessage::AudioDelta(bytes);

        // Automatic VAD sends audio directly.
        let frames = build_client_events(
            &audio(vec![1, 2]),
            false,
            "audio/pcm;rate=24000",
            &mut activity_open,
        );
        expect_eq!(frames.len(), 1);
        expect_eq!(
            frames[0]["realtimeInput"]["audio"]["mimeType"],
            "audio/pcm;rate=24000"
        );
        expect_eq!(frames[0]["realtimeInput"]["audio"]["data"], "AQI=");

        // Manual VAD brackets the stream with activityStart / activityEnd.
        let frames = build_client_events(
            &audio(vec![3]),
            true,
            "audio/pcm;rate=24000",
            &mut activity_open,
        );
        expect_eq!(frames.len(), 2);
        expect_eq!(frames[0]["realtimeInput"]["activityStart"], json!({}));
        expect_eq!(frames[1]["realtimeInput"]["audio"]["data"], "Aw==");
        let frames = build_client_events(
            &audio(vec![4]),
            true,
            "audio/pcm;rate=24000",
            &mut activity_open,
        );
        expect_eq!(frames.len(), 1);
        let frames = build_client_events(
            &RealtimeClientMessage::AudioCommit,
            true,
            "audio/pcm;rate=24000",
            &mut activity_open,
        );
        expect_eq!(frames, vec![json!({"realtimeInput": {"activityEnd": {}}})]);
        let frames = build_client_events(
            &RealtimeClientMessage::UserInput {
                text: Some("Describe".to_string()),
                media: vec![RealtimeMedia {
                    mime_type: "image/jpeg".to_string(),
                    data: vec![9],
                }],
            },
            false,
            "audio/pcm;rate=24000",
            &mut activity_open,
        );
        expect_eq!(frames.len(), 1);
        let turn = &frames[0]["clientContent"]["turns"][0];
        expect_eq!(turn["role"], "user");
        expect_eq!(turn["parts"][0]["inlineData"]["mimeType"], "image/jpeg");
        expect_eq!(turn["parts"][0]["inlineData"]["data"], "CQ==");
        expect_eq!(turn["parts"][1]["text"], "Describe");
        expect_eq!(frames[0]["clientContent"]["turnComplete"], true);

        let frames = build_client_events(
            &RealtimeClientMessage::ImageFrame {
                mime_type: "image/jpeg".to_string(),
                data: vec![7],
            },
            false,
            "audio/pcm;rate=24000",
            &mut activity_open,
        );
        expect_eq!(
            frames[0]["realtimeInput"]["video"]["mimeType"],
            "image/jpeg"
        );
        expect_eq!(frames[0]["realtimeInput"]["video"]["data"], "Bw==");

        let frames = build_client_events(
            &RealtimeClientMessage::ToolResults(vec![RealtimeToolResult {
                call_id: "call_1".to_string(),
                name: "get_weather".to_string(),
                output: json!({"temp_c": 18}),
                is_error: false,
            }]),
            false,
            "audio/pcm;rate=24000",
            &mut activity_open,
        );
        expect_eq!(
            frames[0]["toolResponse"]["functionResponses"][0]["id"],
            "call_1"
        );
        expect_eq!(
            frames[0]["toolResponse"]["functionResponses"][0]["response"]["temp_c"],
            18
        );

        // Session updates and cancels have no Bidi equivalent.
        assert!(
            build_client_events(
                &RealtimeClientMessage::UpdateSession {
                    instructions: Some("x".to_string()),
                    tools: None,
                },
                false,
                "audio/pcm;rate=24000",
                &mut activity_open,
            )
            .is_empty()
        );
        assert!(
            build_client_events(
                &RealtimeClientMessage::Cancel,
                false,
                "audio/pcm;rate=24000",
                &mut activity_open,
            )
            .is_empty()
        );
    }

    #[gtest]
    fn server_frames_translate_turns_transcription_and_usage() {
        let mut translator = BidiTranslator::default();

        // Voice activity -> speech events.
        let (flow, out) = translate(
            &mut translator,
            json!({"voiceActivity": {"type": "ACTIVITY_START"}}),
        );
        expect_eq!(flow, Flow::Continue);
        expect_eq!(out, vec![RealtimeProviderEvent::SpeechStarted]);

        let (_, out) = translate(
            &mut translator,
            json!({"serverContent": {"inputTranscription": {"text": "hello"}}}),
        );
        expect_eq!(
            out,
            vec![RealtimeProviderEvent::InputTranscriptionDelta(
                "hello".to_string()
            )]
        );

        let (_, out) = translate(
            &mut translator,
            json!({"voiceActivity": {"type": "ACTIVITY_END"}}),
        );
        expect_eq!(out, vec![RealtimeProviderEvent::SpeechStopped]);

        // Model audio starts a response, then output transcription and delta.
        let audio_b64 = base64::engine::general_purpose::STANDARD.encode([1u8, 2, 3]);
        let (_, out) = translate(
            &mut translator,
            json!({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": audio_b64}}]}}}),
        );
        expect_eq!(
            out,
            vec![
                RealtimeProviderEvent::OutputStarted,
                RealtimeProviderEvent::AudioDelta(vec![1, 2, 3]),
            ]
        );
        let (_, out) = translate(
            &mut translator,
            json!({"serverContent": {"outputTranscription": {"text": "hi"}}}),
        );
        expect_eq!(
            out,
            vec![RealtimeProviderEvent::OutputTranscriptionDelta(
                "hi".to_string()
            )]
        );

        // Usage rides on the turn-complete frame and is emitted before it.
        let (_, out) = translate(
            &mut translator,
            json!({
                "serverContent": {"turnComplete": true},
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "responseTokenCount": 20,
                    "totalTokenCount": 30,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 4},
                        {"modality": "AUDIO", "tokenCount": 6}
                    ],
                    "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 20}],
                    "thoughtsTokenCount": 5
                }
            }),
        );
        expect_eq!(
            out,
            vec![
                RealtimeProviderEvent::Usage(RealtimeUsage {
                    input_text_tokens: 4,
                    input_audio_tokens: 6,
                    output_audio_tokens: 20,
                    reasoning_tokens: 5,
                    ..Default::default()
                }),
                RealtimeProviderEvent::TurnComplete,
            ]
        );
    }

    #[gtest]
    fn interrupted_tool_calls_and_go_away_translate() {
        let mut translator = BidiTranslator::default();

        // `interrupted: true` is the barge-in flag upstream actually sends.
        let (_, out) = translate(
            &mut translator,
            json!({"serverContent": {"interrupted": true}}),
        );
        expect_eq!(out, vec![RealtimeProviderEvent::Interrupted]);

        // Tool calls start a response and end the turn with RequiresAction.
        let (_, out) = translate(
            &mut translator,
            json!({"toolCall": {"functionCalls": [{"id": "call_1", "name": "get_weather", "args": {"city": "Paris"}}]}}),
        );
        expect_eq!(
            out,
            vec![
                RealtimeProviderEvent::OutputStarted,
                RealtimeProviderEvent::ToolCall {
                    call_id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: json!({"city": "Paris"}),
                },
            ]
        );
        let (_, out) = translate(
            &mut translator,
            json!({"serverContent": {"turnComplete": true}}),
        );
        expect_eq!(out, vec![RealtimeProviderEvent::RequiresAction]);

        // goAway asks the driver to reconnect.
        let (flow, out) = translate(&mut translator, json!({"goAway": {"timeLeft": "10s"}}));
        expect_eq!(flow, Flow::Reconnect);
        expect_eq!(out, vec![RealtimeProviderEvent::GoAway]);

        // Error frames end the session.
        let (flow, out) = translate(&mut translator, json!({"error": {"message": "bad"}}));
        expect_eq!(flow, Flow::End);
        expect_eq!(out.len(), 1);
        assert!(matches!(out[0], RealtimeProviderEvent::Error(_)));
    }

    #[gtest]
    fn usage_falls_back_to_totals_without_modality_details() {
        let usage = usage_from_metadata(&json!({
            "promptTokenCount": 12,
            "candidatesTokenCount": 7,
            "cachedContentTokenCount": 3,
        }))
        .expect("usage block should parse");
        expect_eq!(usage.input_text_tokens, 12);
        expect_eq!(usage.cached_input_tokens, 3);
        expect_eq!(usage.output_text_tokens, 7);
        assert!(usage_from_metadata(&json!({})).is_some());
        assert!(usage_from_metadata(&Value::Null).is_none());
    }
}
