// Modified by Delta-AI under Apache 2.0
//! OpenAI Realtime session state machine.
//!
//! Pure translation between OpenAI Realtime client/server events and the
//! provider-neutral realtime messages, with no I/O so every protocol path can be
//! unit tested. The WebSocket handler in `endpoints::openai_compatible::realtime`
//! owns the sockets and feeds events in.
//!
//! Both session shapes are accepted on `session.update`: the nested one
//! (`audio.input` / `audio.output` / `output_modalities`) and the legacy flat one
//! (`input_audio_format` / `voice` / `modalities` / `turn_detection`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use crate::model::ModelConfig;
use crate::providers::google_ai_studio_gemini::realtime::GEMINI_LIVE_DUPLEX_1;
use base64::Engine;
use serde_json::{Map, Value, json};
use tensorzero_inference_types::realtime::{
    RealtimeAudioFormat, RealtimeClientMessage, RealtimeMedia, RealtimeOutputModality,
    RealtimeProviderEvent, RealtimeSessionConfig, RealtimeToolResult, RealtimeTurnDetection,
    RealtimeUsage,
};

/// TensorZero extension key inside the session object: BCP-47 tag conditioning
/// the language the model speaks (OpenAI has no equivalent).
pub const SPEECH_LANGUAGE_KEY: &str = "tensorzero::speech_language";

/// Tag written on every persisted turn of a realtime session.
pub const REALTIME_ENDPOINT_TAG: &str = "tensorzero::endpoint";

/// Gemini accepts at most one video frame per second.
const MIN_FRAME_INTERVAL: Duration = Duration::from_millis(1000);
/// OpenAI caps a realtime session at 60 minutes.
const SESSION_LIFETIME_SECS: i64 = 60 * 60;
/// Default voice echoed back when the client does not pick one.
const DEFAULT_VOICE: &str = "alloy";

// =============================================================================
// Outcomes
// =============================================================================

/// What the handler has to do after the state machine consumed a client event.
#[derive(Debug, Default)]
pub struct ClientOutcome {
    /// Server events to send now.
    pub events: Vec<Value>,
    /// Messages to forward upstream (queued until the provider session is live).
    pub to_provider: Vec<RealtimeClientMessage>,
    /// The provider session is needed for the first time; open it.
    pub connect: bool,
    /// Responses finished without any upstream turn; persist them.
    pub finished: Vec<RealtimeTurnRecord>,
}

/// What the handler has to do after the state machine consumed a provider event.
#[derive(Debug, Default)]
pub struct ProviderOutcome {
    pub events: Vec<Value>,
    pub to_provider: Vec<RealtimeClientMessage>,
    /// A response finished; persist it.
    pub finished: Option<RealtimeTurnRecord>,
    /// The upstream session is unusable; close the client socket.
    pub fatal: bool,
}

/// A finished response, in the shape persistence needs.
#[derive(Debug, Clone, PartialEq)]
pub struct RealtimeTurnRecord {
    pub response_id: String,
    /// `completed`, `cancelled` or `failed`.
    pub status: &'static str,
    /// What the user said, typed or returned from tools for this turn.
    pub input_summary: String,
    pub output_transcript: String,
    /// `{"call_id", "name", "arguments"}` for each function the model called.
    pub tool_calls: Vec<Value>,
    pub usage: RealtimeUsage,
    pub latency: Duration,
    pub ttft: Option<Duration>,
}

/// An invalid client event.
#[derive(Debug)]
struct ClientError {
    code: &'static str,
    message: String,
    param: Option<String>,
}

impl ClientError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            param: None,
        }
    }

    fn with_param(mut self, param: &str) -> Self {
        self.param = Some(param.to_string());
        self
    }
}

// =============================================================================
// State
// =============================================================================

/// One entry of `response.output`, in the order its `output_index` was assigned.
#[derive(Debug)]
enum ResponseOutput {
    /// The assistant message item; its content lives on `ActiveResponse`.
    Message,
    Tool(Value),
}

/// The response in flight.
#[derive(Debug)]
struct ActiveResponse {
    id: String,
    /// Assistant message item holding the audio/text content parts.
    item_id: String,
    /// Index of the assistant message in `response.output`.
    output_index: usize,
    item_added: bool,
    audio_part_index: Option<usize>,
    text_part_index: Option<usize>,
    output_transcript: String,
    text: String,
    /// Everything emitted as `response.output_item.*`, in output order.
    outputs: Vec<ResponseOutput>,
    tool_calls: Vec<Value>,
    started_at: Instant,
    ttft: Option<Duration>,
    usage: RealtimeUsage,
    metadata: Value,
}

impl ActiveResponse {
    fn next_content_index(&self) -> usize {
        self.audio_part_index
            .or(self.text_part_index)
            .map_or(0, |index| index + 1)
    }

    fn has_content(&self) -> bool {
        self.audio_part_index.is_some() || self.text_part_index.is_some()
    }
}

/// The user's speech while it is being transcribed.
#[derive(Debug)]
struct UserItem {
    id: String,
    transcript: String,
    /// `input_audio_buffer.committed` was emitted for this item. Under manual VAD
    /// the item opens at the commit and the transcript lands on it afterwards.
    committed: bool,
    /// The item this one was appended after, echoed by `conversation.item.done`.
    previous_item_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
struct PendingText {
    /// `user` or `system`.
    role: &'static str,
    text: String,
}

#[derive(Debug, Clone, PartialEq)]
struct PendingMedia {
    media: RealtimeMedia,
}

/// State machine for one OpenAI Realtime session.
#[derive(Debug)]
pub struct RealtimeSessionState {
    session_id: String,
    conversation_id: String,
    model_name: String,
    /// The session as echoed back to the client: the client's keys merged over defaults.
    session_json: Map<String, Value>,
    config: RealtimeSessionConfig,
    /// The provider session has been requested.
    connect_requested: bool,
    /// The provider session is live and configured.
    connected: bool,
    /// Whether the transport can apply `session.update` after connecting.
    provider_supports_update: bool,
    response: Option<ActiveResponse>,
    /// Input the client created that no response has consumed yet.
    pending_text: Vec<PendingText>,
    pending_media: VecDeque<PendingMedia>,
    /// Set once a second unconsumed image arrives: the client is streaming frames.
    frame_mode: bool,
    last_frame_at: Option<Instant>,
    /// The most recent frame handed to the provider; replayed as a picture when
    /// the client asks for a response to the stream.
    last_frame: Option<RealtimeMedia>,
    /// Function results waiting for `response.create` (or the last outstanding call).
    pending_tool_results: VecDeque<RealtimeToolResult>,
    /// Function calls of the last tool-call response that have no result yet.
    pending_tool_calls: HashSet<String>,
    tool_names: HashMap<String, String>,
    user_item: Option<UserItem>,
    /// Total audio the client appended, for `speech_started/stopped` offsets.
    audio_ms_written: u64,
    /// Bytes the client appended, so an empty commit is distinguishable from a real one.
    audio_bytes_written: u64,
    committed_audio_bytes: u64,
    last_item_id: Option<String>,
    /// The user's input for the turn in progress, for persistence.
    turn_input: String,
    total_usage: RealtimeUsage,
    /// Duplex usage can arrive between responses, including after the last one.
    pending_usage: RealtimeUsage,
    duplex: bool,
    /// A cancelled response whose upstream turn has not reported its final usage yet.
    settling: Option<RealtimeTurnRecord>,
    /// Audio, text or tool results were handed upstream and its turn has not ended.
    /// Neither transport can abort a turn, so `response.create` adopts it.
    upstream_turn_pending: bool,
    /// The client cancelled the turn in progress: drop the model's output until the
    /// turn ends or the model is interrupted.
    turn_cancelled: bool,
    /// Session fields an ephemeral token fixed (`model`, `instructions`, `tools`):
    /// a `session.update` that tries to change one is rejected.
    locked_session: Option<Map<String, Value>>,
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::now_v7().simple())
}

fn server_event(event_type: &str, mut fields: Value) -> Value {
    // Every caller passes an object literal; anything else is passed through
    // untouched rather than panicking on a session.
    let Some(object) = fields.as_object_mut() else {
        return fields;
    };
    object.insert("event_id".to_string(), Value::String(new_id("event")));
    object.insert("type".to_string(), Value::String(event_type.to_string()));
    fields
}

fn error_event(
    event_id: Option<&Value>,
    error_type: &str,
    code: &str,
    message: &str,
    param: Option<&str>,
) -> Value {
    json!({
        "event_id": new_id("event"),
        "type": "error",
        "error": {
            "type": error_type,
            "code": code,
            "message": message,
            "param": param,
            "event_id": event_id.cloned().unwrap_or(Value::Null),
        },
    })
}

/// An `error` event about the transport (not a client event), e.g. a failed
/// upstream connection.
pub fn realtime_error_event(error_type: &str, code: &str, message: &str) -> Value {
    error_event(None, error_type, code, message, None)
}

fn client_error_event(event_id: Option<&Value>, error: ClientError) -> Value {
    error_event(
        event_id,
        "invalid_request_error",
        error.code,
        &error.message,
        error.param.as_deref(),
    )
}

fn decode_base64(value: &str) -> Option<Vec<u8>> {
    base64::engine::general_purpose::STANDARD.decode(value).ok()
}

/// Splits a `data:<mime>;base64,<bytes>` URI into its mime type and raw bytes.
fn parse_data_uri(uri: &str) -> Option<(String, Vec<u8>)> {
    let (header, payload) = uri.split_once(',')?;
    let mime_type = header.strip_prefix("data:")?;
    let mime_type = mime_type.strip_suffix(";base64")?;
    let bytes = decode_base64(payload)?;
    Some((mime_type.to_string(), bytes))
}

fn usage_json(usage: &RealtimeUsage) -> Value {
    json!({
        "input_tokens": usage.input_tokens(),
        "input_token_details": {
            "audio_tokens": usage.input_audio_tokens,
            "cached_tokens": usage.cached_input_tokens,
            "image_tokens": usage.input_image_tokens,
            "text_tokens": usage.input_text_tokens,
        },
        "output_tokens": usage.output_tokens(),
        "output_token_details": {
            "audio_tokens": usage.output_audio_tokens,
            "text_tokens": usage.output_text_tokens + usage.reasoning_tokens,
        },
        "total_tokens": usage.total_tokens(),
    })
}

/// Reads a session object (either shape) into the normalized configuration.
fn parse_session(session: &Map<String, Value>) -> Result<RealtimeSessionConfig, ClientError> {
    let legacy = |key: &str| session.get(key).filter(|value| !value.is_null());
    // `None` means "absent" and `Some(Value::Null)` means "explicitly disabled".
    let nested = |path: &[&str]| -> Option<&Value> {
        let mut current = session.get(path[0]);
        for key in &path[1..] {
            current = current.and_then(|value| value.get(key));
        }
        current
    };
    let instructions = legacy("instructions")
        .and_then(Value::as_str)
        .map(str::to_string);
    let voice = nested(&["audio", "output", "voice"])
        .or_else(|| legacy("voice"))
        .and_then(Value::as_str)
        .filter(|voice| !voice.is_empty())
        .map(str::to_string);
    let speech_language = legacy(SPEECH_LANGUAGE_KEY)
        .and_then(Value::as_str)
        .map(str::to_string);

    let parse_format = |value: &Value, param: &str| -> Result<RealtimeAudioFormat, ClientError> {
        let unsupported = || {
            ClientError::new(
                "unsupported_audio_format",
                "Only PCM16 audio at 24 kHz is supported by this model",
            )
            .with_param(param)
        };
        match value {
            Value::String(format) if format == "pcm16" => {
                Ok(RealtimeAudioFormat::Pcm16 { rate: 24_000 })
            }
            // The rate drives buffer sizing (trailing silence, durations): only
            // the one rate the transports actually speak is accepted.
            Value::Object(format) if format["type"] == "audio/pcm" => match format.get("rate") {
                None | Some(Value::Null) => Ok(RealtimeAudioFormat::Pcm16 { rate: 24_000 }),
                Some(rate) if rate.as_u64() == Some(24_000) => {
                    Ok(RealtimeAudioFormat::Pcm16 { rate: 24_000 })
                }
                Some(_) => Err(unsupported()),
            },
            _ => Err(unsupported()),
        }
    };
    let pcm = || json!({"type": "audio/pcm", "rate": 24000});
    let input_format = nested(&["audio", "input", "format"])
        .or_else(|| legacy("input_audio_format"))
        .cloned()
        .unwrap_or_else(pcm);
    let input_audio_format = parse_format(&input_format, "session.audio.input.format")?;
    let output_format = nested(&["audio", "output", "format"])
        .or_else(|| legacy("output_audio_format"))
        .cloned()
        .unwrap_or_else(pcm);
    let output_audio_format = parse_format(&output_format, "session.audio.output.format")?;

    let modalities = nested(&["output_modalities"])
        .or_else(|| legacy("modalities"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec!["audio".to_string()]);
    // `gemini-live-1` speaks either way; text sessions just get the transcript.
    let output_modalities = vec![if modalities.iter().any(|m| m == "audio") {
        RealtimeOutputModality::Audio
    } else {
        RealtimeOutputModality::Text
    }];

    let turn_detection =
        match nested(&["audio", "input", "turn_detection"]).or_else(|| legacy("turn_detection")) {
            // No VAD: the client commits and triggers responses itself.
            None | Some(Value::Null) => RealtimeTurnDetection::Manual,
            Some(Value::Object(turn_detection)) => {
                let flag = |key: &str, default: bool| {
                    turn_detection
                        .get(key)
                        .and_then(Value::as_bool)
                        .unwrap_or(default)
                };
                let number = |key: &str| {
                    turn_detection
                        .get(key)
                        .and_then(Value::as_u64)
                        .map(|v| v as u32)
                };
                match turn_detection["type"].as_str().unwrap_or("server_vad") {
                    "server_vad" | "semantic_vad" => RealtimeTurnDetection::ServerVad {
                        threshold: turn_detection
                            .get("threshold")
                            .and_then(Value::as_f64)
                            .map(|v| v as f32),
                        prefix_padding_ms: number("prefix_padding_ms"),
                        silence_duration_ms: number("silence_duration_ms"),
                        create_response: flag("create_response", true),
                        interrupt_response: flag("interrupt_response", true),
                    },
                    other => {
                        return Err(ClientError::new(
                            "invalid_value",
                            format!("Unsupported turn_detection type `{other}`"),
                        )
                        .with_param("session.turn_detection.type"));
                    }
                }
            }
            Some(_) => {
                return Err(ClientError::new(
                    "invalid_value",
                    "turn_detection must be an object or null",
                )
                .with_param("session.turn_detection"));
            }
        };
    // The model transcribes the input either way; only an explicit `null` opts out
    // of the events.
    let transcription = nested(&["audio", "input", "transcription"])
        .or_else(|| session.get("input_audio_transcription"));
    let transcribe_input = !matches!(transcription, Some(Value::Null));
    let tools = legacy("tools")
        .and_then(Value::as_array)
        .map(|tools| tools.iter().filter_map(flatten_tool).collect())
        .unwrap_or_default();
    let tool_choice = legacy("tool_choice").cloned();
    let reasoning_effort = nested(&["reasoning", "effort"])
        .and_then(Value::as_str)
        .map(str::to_string);
    let temperature = legacy("temperature").and_then(Value::as_f64);
    let max_output_tokens = legacy("max_output_tokens")
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    Ok(RealtimeSessionConfig {
        instructions,
        voice,
        speech_language,
        input_audio_format,
        output_audio_format,
        output_modalities,
        turn_detection,
        transcribe_input,
        tools,
        tool_choice,
        reasoning_effort,
        temperature,
        max_output_tokens,
    })
}

/// Legacy flat session keys and the nested keys that carry the same setting.
const LEGACY_NESTED_PAIRS: [(&str, &[&str]); 6] = [
    ("voice", &["audio", "output", "voice"]),
    ("input_audio_format", &["audio", "input", "format"]),
    ("output_audio_format", &["audio", "output", "format"]),
    ("turn_detection", &["audio", "input", "turn_detection"]),
    (
        "input_audio_transcription",
        &["audio", "input", "transcription"],
    ),
    ("modalities", &["output_modalities"]),
];

/// Session keys the connection owns: a client `session.update` cannot change them.
const SERVER_OWNED_SESSION_KEYS: [&str; 4] = ["model", "id", "object", "expires_at"];

/// Merges a `session.update` into the echoed session. Nested objects merge
/// recursively so a partial update (e.g. `{"audio": {"output": {"voice": ..}}}`)
/// keeps the rest of `audio`; any other value, `null` included, replaces.
/// Server-owned keys are only protected at the top level: nested objects (e.g.
/// `audio.input.transcription.model`) merge as the client sent them.
fn merge_session(merged: &mut Map<String, Value>, update: &Map<String, Value>) {
    for (key, value) in update {
        if SERVER_OWNED_SESSION_KEYS.contains(&key.as_str()) {
            continue;
        }
        match (merged.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(new)) => merge_object(existing, new),
            _ => {
                merged.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Recursive leg of [`merge_session`]: merges objects with no key exclusions.
fn merge_object(merged: &mut Map<String, Value>, update: &Map<String, Value>) {
    for (key, value) in update {
        match (merged.get_mut(key), value) {
            (Some(Value::Object(existing)), Value::Object(new)) => merge_object(existing, new),
            _ => {
                merged.insert(key.clone(), value.clone());
            }
        }
    }
}

/// A client that names a setting in one shape overrides whatever the other
/// shape (the defaults, or an earlier update) holds for it.
fn drop_stale_counterparts(merged: &mut Map<String, Value>, session: &Map<String, Value>) {
    for (legacy_key, nested_path) in LEGACY_NESTED_PAIRS {
        if session.contains_key(legacy_key) {
            remove_path(merged, nested_path);
        } else if get_path(session, nested_path).is_some() {
            merged.remove(legacy_key);
        }
    }
}

fn get_path<'a>(object: &'a Map<String, Value>, path: &[&str]) -> Option<&'a Value> {
    let mut current = object.get(path[0])?;
    for key in &path[1..] {
        current = current.get(key)?;
    }
    Some(current)
}

fn remove_path(map: &mut Map<String, Value>, path: &[&str]) {
    let Some((first, rest)) = path.split_first() else {
        return;
    };
    if rest.is_empty() {
        map.remove(*first);
        return;
    }
    if let Some(child) = map.get_mut(*first).and_then(Value::as_object_mut) {
        remove_path(child, rest);
    }
}

/// Accepts both the flat (`{type, name, ..}`) and the legacy nested
/// (`{type, function: {name, ..}}`) function tool shapes.
fn flatten_tool(tool: &Value) -> Option<Value> {
    if tool["type"] != "function" {
        return None;
    }
    let function = tool.get("function").unwrap_or(tool);
    Some(json!({
        "type": "function",
        "name": function["name"],
        "description": function["description"],
        "parameters": function["parameters"],
    }))
}

impl RealtimeSessionState {
    pub fn for_model(model_name: &str, model: &ModelConfig) -> Self {
        // Use the configured upstream ID even when the client requests an alias.
        let provider = model
            .routing
            .iter()
            .filter_map(|name| model.providers.get(name))
            .find(|provider| provider.config.supports_realtime());
        let duplex = provider.and_then(|p| p.config.model_name()) == Some(GEMINI_LIVE_DUPLEX_1);
        Self::with_duplex(model_name, duplex)
    }

    pub fn new(model_name: &str) -> Self {
        Self::with_duplex(model_name, model_name == GEMINI_LIVE_DUPLEX_1)
    }

    pub fn is_duplex(&self) -> bool {
        self.duplex
    }

    fn with_duplex(model_name: &str, duplex: bool) -> Self {
        let session_id = new_id("sess");
        let mut session_json = Map::new();
        session_json.insert("id".to_string(), json!(session_id));
        session_json.insert("object".to_string(), json!("realtime.session"));
        session_json.insert("type".to_string(), json!("realtime"));
        session_json.insert("model".to_string(), json!(model_name));
        session_json.insert(
            "expires_at".to_string(),
            json!(chrono::Utc::now().timestamp() + SESSION_LIFETIME_SECS),
        );
        session_json.insert("output_modalities".to_string(), json!(["audio"]));
        session_json.insert(
            "audio".to_string(),
            json!({
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "turn_detection": {
                        "type": "server_vad",
                        "create_response": true,
                        "interrupt_response": true,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 500,
                        "threshold": 0.5,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": DEFAULT_VOICE,
                },
            }),
        );
        if duplex {
            session_json["audio"]["input"]["turn_detection"] = json!({
                "type": "server_vad", "create_response": true, "interrupt_response": false
            });
        }
        session_json.insert("instructions".to_string(), json!(""));
        session_json.insert("tools".to_string(), json!([]));
        session_json.insert("tool_choice".to_string(), json!("auto"));
        session_json.insert("max_output_tokens".to_string(), json!("inf"));
        let config = parse_session(&session_json).unwrap_or_default();
        Self {
            session_id,
            conversation_id: new_id("conv"),
            model_name: model_name.to_string(),
            config,
            session_json,
            connect_requested: false,
            connected: false,
            provider_supports_update: true,
            response: None,
            pending_text: Vec::new(),
            pending_media: VecDeque::new(),
            frame_mode: false,
            last_frame_at: None,
            last_frame: None,
            pending_tool_results: VecDeque::new(),
            pending_tool_calls: HashSet::new(),
            tool_names: HashMap::new(),
            user_item: None,
            audio_ms_written: 0,
            audio_bytes_written: 0,
            committed_audio_bytes: 0,
            last_item_id: None,
            turn_input: String::new(),
            total_usage: RealtimeUsage::default(),
            pending_usage: RealtimeUsage::default(),
            duplex,
            settling: None,
            upstream_turn_pending: false,
            turn_cancelled: false,
            locked_session: None,
        }
    }

    /// Seeds the session from an ephemeral token: the token's session is merged
    /// in like a `session.update`, and its `model`, `instructions` and `tools`
    /// become locked for the lifetime of the connection.
    pub fn apply_locked_session(&mut self, session: &Value) {
        let Some(map) = session.as_object() else {
            return;
        };
        let mut locked = Map::new();
        for field in ["model", "instructions", "tools"] {
            if let Some(value) = map.get(field) {
                locked.insert(field.to_string(), value.clone());
            }
        }
        self.locked_session = Some(locked);
        // The session was validated when the token was minted; discard the echo.
        let _ = self.session_update(map.clone(), &mut ClientOutcome::default());
        // `expires_at` is server-owned: a client update cannot set it, but the
        // server-minted token session does.
        if let Some(expires_at) = map.get("expires_at") {
            self.session_json
                .insert("expires_at".to_string(), expires_at.clone());
        }
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn conversation_id(&self) -> &str {
        &self.conversation_id
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// The configuration to open the provider session with.
    pub fn config(&self) -> &RealtimeSessionConfig {
        &self.config
    }

    /// Usage accumulated over the whole session, for metrics.
    pub fn total_usage(&self) -> RealtimeUsage {
        self.total_usage
    }

    pub fn session_created_event(&self) -> Value {
        server_event(
            "session.created",
            json!({ "session": Value::Object(self.session_json.clone()) }),
        )
    }

    pub fn conversation_created_event(&self) -> Value {
        server_event(
            "conversation.created",
            json!({"conversation": {"id": self.conversation_id, "object": "realtime.conversation"}}),
        )
    }

    /// The provider session is live. `connected_with` is the configuration it was
    /// opened with; a session the client changed in the meantime is forwarded now.
    pub fn provider_ready(
        &mut self,
        connected_with: &RealtimeSessionConfig,
        supports_session_update: bool,
    ) -> ClientOutcome {
        self.connected = true;
        self.provider_supports_update = supports_session_update;
        let mut outcome = ClientOutcome::default();
        if &self.config != connected_with {
            let instructions_changed = self.config.instructions != connected_with.instructions;
            let tools_changed = self.config.tools != connected_with.tools;
            if self.provider_supports_update {
                if instructions_changed || tools_changed {
                    outcome
                        .to_provider
                        .push(RealtimeClientMessage::UpdateSession {
                            instructions: instructions_changed
                                .then(|| self.config.instructions.clone().unwrap_or_default()),
                            tools: tools_changed.then(|| self.config.tools.clone()),
                        });
                }
            } else if instructions_changed || tools_changed {
                outcome.events.push(error_event(
                    None,
                    "invalid_request_error",
                    "unsupported_session_update",
                    "This model's realtime transport cannot change the session after connecting",
                    Some("session"),
                ));
            }
        }
        outcome.events.push(self.session_updated_event());
        outcome
    }

    fn session_updated_event(&self) -> Value {
        server_event(
            "session.updated",
            json!({ "session": Value::Object(self.session_json.clone()) }),
        )
    }

    // ------------------------------------------------------------------
    // Client events
    // ------------------------------------------------------------------

    /// Handles one client event. Invalid events come back as `error` events.
    pub fn handle_client_event(&mut self, event: Value) -> ClientOutcome {
        let mut outcome = ClientOutcome::default();
        let event_id = event.get("event_id").cloned();
        match self.apply_client_event(event, event_id.as_ref(), &mut outcome) {
            Ok(needs_provider) => {
                if needs_provider && !self.connect_requested {
                    self.connect_requested = true;
                    outcome.connect = true;
                }
            }
            Err(error) => outcome
                .events
                .push(client_error_event(event_id.as_ref(), error)),
        }
        outcome
    }

    /// `Ok(true)` when the event needs the provider session.
    fn apply_client_event(
        &mut self,
        event: Value,
        _event_id: Option<&Value>,
        outcome: &mut ClientOutcome,
    ) -> Result<bool, ClientError> {
        let event_type = event["type"]
            .as_str()
            .ok_or_else(|| ClientError::new("missing_type", "Missing `type`").with_param("type"))?;
        match event_type {
            "session.update" => {
                let session = event["session"]
                    .as_object()
                    .ok_or_else(|| {
                        ClientError::new(
                            "invalid_event",
                            "session.update requires a `session` object",
                        )
                        .with_param("session")
                    })?
                    .clone();
                self.session_update(session, outcome)?;
                Ok(true)
            }
            "input_audio_buffer.append" => {
                let audio = event["audio"].as_str().ok_or_else(|| {
                    ClientError::new(
                        "invalid_event",
                        "input_audio_buffer.append requires `audio`",
                    )
                    .with_param("audio")
                })?;
                let bytes = decode_base64(audio).ok_or_else(|| {
                    ClientError::new(
                        "invalid_event",
                        "input_audio_buffer.append carries audio that is not valid base64",
                    )
                    .with_param("audio")
                })?;
                self.audio_bytes_written += bytes.len() as u64;
                self.audio_ms_written += Self::audio_ms(&bytes, self.input_sample_rate());
                outcome
                    .to_provider
                    .push(RealtimeClientMessage::AudioDelta(bytes));
                Ok(true)
            }
            "input_audio_buffer.commit" => {
                outcome.to_provider.push(RealtimeClientMessage::AudioCommit);
                // Only audio that exists can be committed; an empty commit is a
                // no-op upstream and must not leave a response waiting forever.
                self.upstream_turn_pending = self.has_committable_audio();
                self.commit_audio_buffer(&mut outcome.events);
                Ok(true)
            }
            "input_audio_buffer.clear" => {
                self.user_item = None;
                outcome
                    .events
                    .push(server_event("input_audio_buffer.cleared", json!({})));
                Ok(true)
            }
            "conversation.item.create" => {
                if !event["item"].is_object() {
                    return Err(ClientError::new(
                        "invalid_event",
                        "conversation.item.create requires an `item` object",
                    )
                    .with_param("item"));
                }
                self.item_create(&event["item"], outcome)?;
                Ok(true)
            }
            "response.create" => {
                self.response_create(&event["response"], outcome);
                // An empty or rejected inline input must not open a billed stream.
                Ok(!self.duplex || !outcome.to_provider.is_empty())
            }
            "response.cancel" if self.duplex => Err(ClientError::new(
                "unsupported_event",
                "Duplex handles interruptions directly from the audio stream",
            )),
            "response.cancel" => {
                self.response_cancel(outcome);
                Ok(true)
            }
            // Acknowledged so that GA clients that send them after barge-in stay happy.
            "conversation.item.truncate" => {
                outcome.events.push(server_event(
                    "conversation.item.truncated",
                    json!({
                        "item_id": event["item_id"],
                        "content_index": event["content_index"],
                        "audio_end_ms": event["audio_end_ms"],
                    }),
                ));
                Ok(false)
            }
            "conversation.item.delete" => {
                outcome.events.push(server_event(
                    "conversation.item.deleted",
                    json!({ "item_id": event["item_id"] }),
                ));
                Ok(false)
            }
            "output_audio_buffer.clear" => {
                let response_id = self
                    .response
                    .as_ref()
                    .map_or(Value::Null, |response| json!(response.id));
                outcome.events.push(server_event(
                    "output_audio_buffer.cleared",
                    json!({ "response_id": response_id }),
                ));
                Ok(false)
            }
            "conversation.item.retrieve" | "transcription_session.update" => Err(ClientError::new(
                "unsupported_event",
                format!("`{event_type}` is not supported by this model"),
            )
            .with_param("type")),
            other => Err(
                ClientError::new("invalid_event", format!("Unknown event type: {other}"))
                    .with_param("type"),
            ),
        }
    }

    fn audio_ms(pcm16: &[u8], rate: u32) -> u64 {
        (pcm16.len() as u64 / 2) * 1000 / u64::from(rate.max(1))
    }

    fn input_sample_rate(&self) -> u32 {
        match self.config.input_audio_format {
            RealtimeAudioFormat::Pcm16 { rate } => rate,
        }
    }

    fn session_update(
        &mut self,
        session: Map<String, Value>,
        outcome: &mut ClientOutcome,
    ) -> Result<(), ClientError> {
        if let Some(locked) = &self.locked_session {
            for (field, locked_value) in locked {
                if let Some(value) = session.get(field)
                    && value != locked_value
                {
                    return Err(ClientError::new(
                        "locked_session_field",
                        format!("`{field}` is fixed by the ephemeral token and cannot be changed"),
                    )
                    .with_param(&format!("session.{field}")));
                }
            }
        }
        // Server-owned keys are fixed by the connection; everything else merges
        // recursively over the echoed session.
        let mut merged = self.session_json.clone();
        drop_stale_counterparts(&mut merged, &session);
        merge_session(&mut merged, &session);
        let config = parse_session(&merged)?;
        if self.duplex && matches!(config.turn_detection, RealtimeTurnDetection::Manual) {
            return Err(ClientError::new(
                "unsupported_turn_detection",
                "Duplex requires automatic turn detection",
            )
            .with_param("session.audio.input.turn_detection"));
        }

        if !self.connected {
            self.config = config;
            self.session_json = merged;
            return Ok(());
        }

        // The transport is configured at connect time: neither its VAD mode nor
        // its audio format can be switched on a live provider session.
        let transport_changed = self.config.turn_detection != config.turn_detection
            || self.config.input_audio_format != config.input_audio_format;
        let instructions_changed = self.config.instructions != config.instructions;
        let tools_changed = self.config.tools != config.tools;
        if transport_changed
            || ((instructions_changed || tools_changed) && !self.provider_supports_update)
        {
            outcome.events.push(error_event(
                None,
                "invalid_request_error",
                "unsupported_session_update",
                if transport_changed {
                    "turn_detection and the input audio format cannot be changed after the session is connected"
                } else {
                    "This model's realtime transport cannot change instructions or tools after connecting"
                },
                Some("session"),
            ));
            // The rejected update is not applied; the echo confirms the state in force.
            outcome.events.push(self.session_updated_event());
            return Ok(());
        }

        self.config = config;
        self.session_json = merged;
        if instructions_changed || tools_changed {
            outcome
                .to_provider
                .push(RealtimeClientMessage::UpdateSession {
                    instructions: instructions_changed
                        .then(|| self.config.instructions.clone().unwrap_or_default()),
                    tools: tools_changed.then(|| self.config.tools.clone()),
                });
        }
        outcome.events.push(self.session_updated_event());
        Ok(())
    }

    /// Whether `input_audio_buffer.commit` has anything to commit: an open user
    /// item, or audio appended since the last commit under manual VAD.
    fn has_committable_audio(&self) -> bool {
        self.user_item.is_some()
            || (matches!(self.config.turn_detection, RealtimeTurnDetection::Manual)
                && self.audio_bytes_written > self.committed_audio_bytes)
    }

    /// `input_audio_buffer.commit`. Under automatic VAD `speech_stopped` already
    /// committed the item; under manual VAD the item opens here and the transcript
    /// lands on it afterwards (Live Interactions and Bidi both transcribe only once
    /// the activity has ended).
    fn commit_audio_buffer(&mut self, events: &mut Vec<Value>) {
        match self.user_item.take() {
            Some(user_item) if user_item.committed => {
                // A second commit before the model answered: the same item covers it.
                self.user_item = Some(user_item);
            }
            Some(user_item) => self.commit_user_item(user_item, events),
            None if matches!(self.config.turn_detection, RealtimeTurnDetection::Manual) => {
                let item_id = new_id("item");
                let previous_item_id = self.emit_buffer_committed(&item_id, events);
                let user_item = UserItem {
                    previous_item_id,
                    id: item_id,
                    transcript: String::new(),
                    committed: true,
                };
                let added = Self::user_item_json(&user_item, "in_progress");
                events.push(server_event(
                    "conversation.item.added",
                    json!({ "previous_item_id": user_item.previous_item_id, "item": added }),
                ));
                self.user_item = Some(user_item);
            }
            None => {
                let item_id = new_id("item");
                self.emit_buffer_committed(&item_id, events);
            }
        }
        self.committed_audio_bytes = self.audio_bytes_written;
    }

    /// Emits `input_audio_buffer.committed` and advances the conversation's
    /// `last_item_id`; returns the item that preceded this one.
    fn emit_buffer_committed(&mut self, item_id: &str, events: &mut Vec<Value>) -> Option<String> {
        let previous_item_id = self.last_item_id.replace(item_id.to_string());
        events.push(server_event(
            "input_audio_buffer.committed",
            json!({ "item_id": item_id, "previous_item_id": previous_item_id }),
        ));
        previous_item_id
    }

    fn user_item_json(user_item: &UserItem, status: &str) -> Value {
        json!({
            "id": user_item.id,
            "object": "realtime.item",
            "type": "message",
            "role": "user",
            "content": [{"type": "input_audio", "transcript": user_item.transcript}],
            "status": status,
        })
    }

    /// Ends the user's speech item whose transcript is complete: `committed` plus
    /// the user message item.
    fn commit_user_item(&mut self, user_item: UserItem, events: &mut Vec<Value>) {
        let mut user_item = user_item;
        user_item.previous_item_id = self.emit_buffer_committed(&user_item.id, events);
        let added = Self::user_item_json(&user_item, "in_progress");
        events.push(server_event(
            "conversation.item.added",
            json!({ "previous_item_id": user_item.previous_item_id, "item": added }),
        ));
        self.close_user_item(user_item, events);
    }

    /// Emits the final transcript and `conversation.item.done` for a committed item.
    fn close_user_item(&mut self, user_item: UserItem, events: &mut Vec<Value>) {
        self.turn_input.clone_from(&user_item.transcript);
        if self.config.transcribe_input {
            events.push(server_event(
                "conversation.item.input_audio_transcription.completed",
                json!({
                    "item_id": user_item.id,
                    "content_index": 0,
                    "transcript": user_item.transcript,
                }),
            ));
        }
        events.push(server_event(
            "conversation.item.done",
            json!({
                "previous_item_id": user_item.previous_item_id,
                "item": Self::user_item_json(&user_item, "completed"),
            }),
        ));
    }

    /// Closes a committed item the model is about to answer (manual VAD without a
    /// transcript-stop signal, or a turn that ends without output).
    fn close_open_user_item(&mut self, events: &mut Vec<Value>) {
        // An overlapping reply must not discard the user's unfinished speech.
        if let Some(user_item) = self
            .user_item
            .take_if(|item| item.committed || !self.duplex)
            && user_item.committed
        {
            self.close_user_item(user_item, events);
        }
    }

    fn emit_item_added_and_done(&mut self, item: Value, events: &mut Vec<Value>) {
        let previous_item_id = self.last_item_id.take();
        self.last_item_id = Some(item["id"].as_str().unwrap_or_default().to_string());
        events.push(server_event(
            "conversation.item.added",
            json!({ "previous_item_id": previous_item_id, "item": item }),
        ));
        events.push(server_event(
            "conversation.item.done",
            json!({ "previous_item_id": previous_item_id, "item": item }),
        ));
    }

    /// `conversation.item.create`, or one entry of `response.create`'s `input`.
    fn item_create(
        &mut self,
        item: &Value,
        outcome: &mut ClientOutcome,
    ) -> Result<(), ClientError> {
        let item_type = item["type"].as_str().unwrap_or("message");
        let item_id = item
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| new_id("item"));
        match item_type {
            "message" => {
                let role = item["role"].as_str().unwrap_or("user");
                let content = item["content"].as_array().cloned().unwrap_or_default();
                let mut echoed = Vec::new();
                let mut texts = Vec::new();
                let mut media = Vec::new();
                let mut audio = Vec::new();
                for part in &content {
                    match part["type"].as_str().unwrap_or("input_text") {
                        "input_text" | "text" if !self.duplex => {
                            let text = part["text"].as_str().unwrap_or_default();
                            texts.push(text.to_string());
                            echoed.push(json!({"type": "input_text", "text": text}));
                        }
                        "input_image" => {
                            let image_url = part["image_url"].as_str().unwrap_or_default();
                            let Some((mime_type, data)) = parse_data_uri(image_url) else {
                                return Err(ClientError::new(
                                    "invalid_value",
                                    "input_image must be a `data:<mime>;base64,..` URL",
                                )
                                .with_param("item.content.image_url"));
                            };
                            if self.duplex && mime_type != "image/jpeg" {
                                return Err(ClientError::new(
                                    "unsupported_content_part",
                                    "Duplex video frames must be JPEG",
                                )
                                .with_param("item.content.image_url"));
                            }
                            media.push(RealtimeMedia { mime_type, data });
                            echoed.push(json!({"type": "input_image", "image_url": image_url}));
                        }
                        "input_audio" => {
                            let bytes = decode_base64(part["audio"].as_str().unwrap_or_default())
                                .ok_or_else(|| {
                                ClientError::new(
                                    "invalid_event",
                                    "input_audio carries audio that is not valid base64",
                                )
                                .with_param("item.content.audio")
                            })?;
                            audio.push(bytes);
                            echoed.push(
                                json!({"type": "input_audio", "transcript": part["transcript"]}),
                            );
                        }
                        other => {
                            return Err(ClientError::new(
                                "unsupported_content_part",
                                format!(
                                    "Content part type `{other}` is not supported by this model"
                                ),
                            )
                            .with_param("item.content.type"));
                        }
                    }
                }
                let item_json = json!({
                    "id": item_id,
                    "object": "realtime.item",
                    "type": "message",
                    "role": role,
                    "content": echoed,
                    "status": "completed",
                });
                self.emit_item_added_and_done(item_json, &mut outcome.events);
                for bytes in audio {
                    self.audio_bytes_written += bytes.len() as u64;
                    self.audio_ms_written += Self::audio_ms(&bytes, self.input_sample_rate());
                    outcome
                        .to_provider
                        .push(RealtimeClientMessage::AudioDelta(bytes));
                }
                let role: &'static str = if role == "user" { "user" } else { "system" };
                for text in texts {
                    self.pending_text.push(PendingText { role, text });
                }
                if !media.is_empty() {
                    // A second image arriving while the first is still unconsumed means
                    // the client is streaming frames rather than asking about a picture.
                    if !self.pending_media.is_empty() {
                        self.frame_mode = true;
                    }
                    for media in media {
                        self.pending_media.push_back(PendingMedia { media });
                    }
                    if self.duplex || self.frame_mode {
                        self.flush_frames(&mut outcome.to_provider);
                    }
                }
                Ok(())
            }
            "function_call_output" => {
                let call_id = item["call_id"].as_str().unwrap_or_default().to_string();
                let output = item["output"].clone();
                let is_error = item["status"].as_str() == Some("incomplete");
                let item_json = json!({
                    "id": item_id,
                    "object": "realtime.item",
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                    "status": "completed",
                });
                self.emit_item_added_and_done(item_json, &mut outcome.events);
                let name = self.tool_names.get(&call_id).cloned().unwrap_or_default();
                self.pending_tool_calls.remove(&call_id);
                self.pending_tool_results.push_back(RealtimeToolResult {
                    call_id,
                    name,
                    // OpenAI specifies `output` as a string; parse it when it is JSON so
                    // the provider sees structured data.
                    output: match &output {
                        Value::String(raw) => {
                            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.clone()))
                        }
                        other => other.clone(),
                    },
                    is_error,
                });
                // Once every call has its result the model can continue. Clients that
                // also send `response.create` afterwards hit the active-response check.
                if self.pending_tool_calls.is_empty() {
                    self.flush_tool_results(outcome);
                }
                Ok(())
            }
            other => Err(ClientError::new(
                "unsupported_item_type",
                format!("Item type `{other}` is not supported by this model"),
            )
            .with_param("item.type")),
        }
    }

    fn flush_tool_results(&mut self, outcome: &mut ClientOutcome) {
        if self.pending_tool_results.is_empty() {
            return;
        }
        let results: Vec<_> = self.pending_tool_results.drain(..).collect();
        self.turn_input = format!(
            "tool results: {}",
            results
                .iter()
                .map(|result| format!("{} = {}", result.name, result.output))
                .collect::<Vec<_>>()
                .join("; ")
        );
        outcome
            .to_provider
            .push(RealtimeClientMessage::ToolResults(results));
        self.upstream_turn_pending = true;
    }

    /// Forwards queued images as video frames, dropping anything above 1 FPS.
    fn flush_frames(&mut self, to_provider: &mut Vec<RealtimeClientMessage>) {
        while let Some(pending) = self.pending_media.pop_front() {
            let now = Instant::now();
            // Only turn-based sessions replay a picture on `response.create`.
            if !self.duplex {
                self.last_frame = Some(pending.media.clone());
            }
            if let Some(last) = self.last_frame_at
                && now.duration_since(last) < MIN_FRAME_INTERVAL
            {
                continue;
            }
            self.last_frame_at = Some(now);
            to_provider.push(RealtimeClientMessage::ImageFrame {
                mime_type: pending.media.mime_type,
                data: pending.media.data,
            });
        }
    }

    fn response_create(&mut self, response: &Value, outcome: &mut ClientOutcome) {
        // GA clients may inline the input for this response.
        if let Some(items) = response["input"].as_array() {
            for item in items {
                // Invalid inline items surface as error events; the response still starts.
                if let Err(error) = self.item_create(item, outcome) {
                    outcome.events.push(client_error_event(None, error));
                }
            }
        }
        // Duplex consumes frames continuously and starts its own responses.
        if self.duplex {
            self.flush_tool_results(outcome);
            return;
        }
        // A response is already running (typically VAD or a commit started it): the
        // client's request is satisfied by that one.
        if self.response.is_some() {
            return;
        }
        self.start_response(response["metadata"].clone(), &mut outcome.events);
        if !self.pending_tool_results.is_empty() {
            self.flush_tool_results(outcome);
            return;
        }
        let text = std::mem::take(&mut self.pending_text);
        // A frame stream was already delivered as video; `response.create` asks
        // the model to look at the latest one, so it goes in again as a picture.
        let media: Vec<RealtimeMedia> = if self.frame_mode {
            self.last_frame.take().into_iter().collect()
        } else {
            self.pending_media
                .drain(..)
                .map(|pending| pending.media)
                .collect()
        };
        let text = text
            .iter()
            .map(|part| {
                if part.role == "system" {
                    format!("[system]\n{}", part.text)
                } else {
                    part.text.clone()
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        // Whatever the client streamed has been handed over: a later single image
        // is a picture to ask about again, not another frame.
        self.frame_mode = false;
        self.last_frame_at = None;
        if text.is_empty() && media.is_empty() {
            if self.upstream_turn_pending {
                // Audio the client committed (or a cancelled turn) is already being
                // worked on upstream: this response adopts that turn.
                return;
            }
            // Nothing new to say: complete the response instead of leaving it dangling.
            if let Some(response) = self.response.take() {
                let (events, record) = self.finish_response(response, "completed", None);
                outcome.events.extend(events);
                outcome.finished.push(record);
            }
            return;
        }
        self.turn_input = if text.is_empty() {
            format!("{} image(s)", media.len())
        } else {
            text.clone()
        };
        outcome.to_provider.push(RealtimeClientMessage::UserInput {
            text: (!text.is_empty()).then_some(text),
            media,
        });
        self.upstream_turn_pending = true;
    }

    fn response_cancel(&mut self, outcome: &mut ClientOutcome) {
        outcome.to_provider.push(RealtimeClientMessage::Cancel);
        if self.response.is_none() && !self.upstream_turn_pending {
            return;
        }
        self.turn_cancelled = true;
        let Some(response) = self.response.take() else {
            return;
        };
        let (events, record) =
            self.finish_response(response, "cancelled", Some("client_cancelled"));
        outcome.events.extend(events);
        // Upstream keeps running until its turn ends; hold the record so the final
        // usage lands on it.
        self.settling = Some(record);
    }

    /// Opens a response (explicitly via `response.create`, or implicitly when the
    /// model starts speaking).
    fn start_response(&mut self, metadata: Value, events: &mut Vec<Value>) {
        let response = ActiveResponse {
            id: new_id("resp"),
            item_id: new_id("item"),
            output_index: 0,
            item_added: false,
            audio_part_index: None,
            text_part_index: None,
            output_transcript: String::new(),
            text: String::new(),
            outputs: Vec::new(),
            tool_calls: Vec::new(),
            started_at: Instant::now(),
            ttft: None,
            usage: std::mem::take(&mut self.pending_usage),
            metadata,
        };
        events.push(server_event(
            "response.created",
            json!({ "response": self.response_json(&response, "in_progress", Value::Null) }),
        ));
        self.response = Some(response);
    }

    fn output_is_audio(&self) -> bool {
        self.config
            .output_modalities
            .contains(&RealtimeOutputModality::Audio)
    }

    fn assistant_item(response: &ActiveResponse, status: &str) -> Value {
        let mut content = Vec::new();
        if response.audio_part_index.is_some() {
            content.push(json!({"type": "output_audio", "transcript": response.output_transcript}));
        }
        if response.text_part_index.is_some() {
            content.push(json!({"type": "output_text", "text": response.text}));
        }
        json!({
            "id": response.item_id,
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "content": content,
            "status": status,
        })
    }

    fn response_json(
        &self,
        response: &ActiveResponse,
        status: &str,
        status_details: Value,
    ) -> Value {
        let output: Vec<Value> = response
            .outputs
            .iter()
            .filter_map(|entry| match entry {
                ResponseOutput::Message => response
                    .has_content()
                    .then(|| Self::assistant_item(response, status)),
                ResponseOutput::Tool(item) => Some(item.clone()),
            })
            .collect();
        let mut json = json!({
            "object": "realtime.response",
            "id": response.id,
            "status": status,
            "status_details": status_details,
            "output": output,
            "conversation_id": self.conversation_id,
            "output_modalities": [if self.output_is_audio() { "audio" } else { "text" }],
            "max_output_tokens": self
                .config
                .max_output_tokens
                .map_or_else(|| json!("inf"), |tokens| json!(tokens)),
            "usage": if status == "in_progress" {
                Value::Null
            } else {
                usage_json(&response.usage)
            },
            "metadata": response.metadata.clone(),
        });
        if self.output_is_audio() {
            json["audio"] = json!({"output": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "voice": self.config.voice.clone().unwrap_or_else(|| DEFAULT_VOICE.to_string()),
            }});
        }
        json
    }

    /// Closes the open content parts and items, emits `response.done` and hands
    /// back the record to persist.
    fn finish_response(
        &mut self,
        response: ActiveResponse,
        status: &'static str,
        cancel_reason: Option<&str>,
    ) -> (Vec<Value>, RealtimeTurnRecord) {
        let mut events = Vec::new();
        let response_id = response.id.clone();
        let item_id = response.item_id.clone();
        let output_index = response.output_index;
        if let Some(index) = response.audio_part_index {
            events.push(server_event(
                "response.output_audio_transcript.done",
                json!({
                    "response_id": response_id, "output_index": output_index, "item_id": item_id,
                    "content_index": index, "transcript": response.output_transcript,
                }),
            ));
            events.push(server_event(
                "response.output_audio.done",
                json!({
                    "response_id": response_id, "output_index": output_index, "item_id": item_id,
                    "content_index": index,
                }),
            ));
            events.push(server_event(
                "response.content_part.done",
                json!({
                    "response_id": response_id, "output_index": output_index, "item_id": item_id,
                    "content_index": index,
                    "part": {"type": "output_audio", "transcript": response.output_transcript},
                }),
            ));
            events.push(server_event(
                "output_audio_buffer.stopped",
                json!({ "response_id": response_id }),
            ));
        }
        if let Some(index) = response.text_part_index {
            events.push(server_event(
                "response.output_text.done",
                json!({
                    "response_id": response_id, "output_index": output_index, "item_id": item_id,
                    "content_index": index, "text": response.text,
                }),
            ));
            events.push(server_event(
                "response.content_part.done",
                json!({
                    "response_id": response_id, "output_index": output_index, "item_id": item_id,
                    "content_index": index,
                    "part": {"type": "output_text", "text": response.text},
                }),
            ));
        }
        if response.has_content() {
            let item = Self::assistant_item(&response, status);
            events.push(server_event(
                "response.output_item.done",
                json!({ "response_id": response_id, "output_index": output_index, "item": item }),
            ));
        }
        let status_details = match (status, cancel_reason) {
            ("cancelled", Some(reason)) => json!({"type": "cancelled", "reason": reason}),
            ("failed", _) => json!({
                "type": "failed",
                "error": {"type": "server_error", "code": "server_error", "message": "The upstream realtime session failed"},
            }),
            _ => Value::Null,
        };
        let record = RealtimeTurnRecord {
            response_id: response_id.clone(),
            status,
            input_summary: std::mem::take(&mut self.turn_input),
            output_transcript: response.output_transcript.clone(),
            tool_calls: response.tool_calls.clone(),
            usage: response.usage,
            latency: response.started_at.elapsed(),
            ttft: response.ttft,
        };
        let response_value = self.response_json(&response, status, status_details);
        events.push(server_event(
            "response.done",
            json!({ "response": response_value }),
        ));
        (events, record)
    }

    // ------------------------------------------------------------------
    // Provider events
    // ------------------------------------------------------------------

    /// Handles one event from the provider session.
    pub fn handle_provider_event(&mut self, event: RealtimeProviderEvent) -> ProviderOutcome {
        let mut outcome = ProviderOutcome::default();
        let events = &mut outcome.events;
        match event {
            // Connection-level events are handled by the handler.
            RealtimeProviderEvent::Ready | RealtimeProviderEvent::Reconnected => {}
            RealtimeProviderEvent::GoAway => {}
            RealtimeProviderEvent::SpeechStarted => self.on_speech_started(events),
            RealtimeProviderEvent::SpeechStopped => self.on_speech_stopped(events),
            RealtimeProviderEvent::InputTranscriptionDelta(text) => {
                self.on_input_transcription(&text, events);
            }
            RealtimeProviderEvent::OutputStarted => {
                self.close_open_user_item(events);
                if !self.turn_cancelled && self.response.is_none() {
                    self.start_response(Value::Null, events);
                }
            }
            RealtimeProviderEvent::AudioDelta(bytes) => {
                if !self.turn_cancelled
                    && let Some(mut response) = self.response.take()
                {
                    if self.output_is_audio() {
                        Self::ensure_audio_part(&mut response, events);
                        events.push(server_event(
                            "response.output_audio.delta",
                            json!({
                                "response_id": response.id,
                                "output_index": response.output_index,
                                "item_id": response.item_id,
                                "content_index": response.audio_part_index,
                                "delta": base64::engine::general_purpose::STANDARD.encode(bytes),
                            }),
                        ));
                    }
                    self.response = Some(response);
                }
            }
            RealtimeProviderEvent::OutputTranscriptionDelta(text) => {
                if !self.turn_cancelled
                    && let Some(mut response) = self.response.take()
                {
                    response.output_transcript.push_str(&text);
                    if self.output_is_audio() {
                        Self::ensure_audio_part(&mut response, events);
                        events.push(server_event(
                            "response.output_audio_transcript.delta",
                            json!({
                                "response_id": response.id,
                                "output_index": response.output_index,
                                "item_id": response.item_id,
                                "content_index": response.audio_part_index,
                                "delta": text,
                            }),
                        ));
                    } else {
                        response.text.push_str(&text);
                        Self::ensure_text_part(&mut response, events);
                        events.push(server_event(
                            "response.output_text.delta",
                            json!({
                                "response_id": response.id,
                                "output_index": response.output_index,
                                "item_id": response.item_id,
                                "content_index": response.text_part_index,
                                "delta": text,
                            }),
                        ));
                    }
                    self.response = Some(response);
                }
            }
            RealtimeProviderEvent::TextDelta(text) => {
                if !self.turn_cancelled
                    && let Some(mut response) = self.response.take()
                {
                    response.text.push_str(&text);
                    response.output_transcript.push_str(&text);
                    Self::ensure_text_part(&mut response, events);
                    events.push(server_event(
                        "response.output_text.delta",
                        json!({
                            "response_id": response.id,
                            "output_index": response.output_index,
                            "item_id": response.item_id,
                            "content_index": response.text_part_index,
                            "delta": text,
                        }),
                    ));
                    self.response = Some(response);
                }
            }
            RealtimeProviderEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                // A tool call must reach the client even in a cancelled turn, and the
                // rest of that turn is its answer.
                self.turn_cancelled = false;
                self.close_open_user_item(events);
                if self.response.is_none() {
                    self.start_response(Value::Null, events);
                }
                if let Some(mut response) = self.response.take() {
                    self.on_tool_call(&mut response, call_id, name, arguments, events);
                    self.response = Some(response);
                }
            }
            RealtimeProviderEvent::Interrupted => {
                // The model dropped its answer for newer input; what follows is a new
                // response to that input.
                self.turn_cancelled = false;
                if let Some(response) = self.response.take() {
                    let (finished, record) =
                        self.finish_response(response, "cancelled", Some("turn_detected"));
                    events.extend(finished);
                    // Upstream reports the interrupted turn's usage with the turn end
                    // that follows, so hold the record until then.
                    self.settling = Some(record);
                }
            }
            RealtimeProviderEvent::TurnComplete | RealtimeProviderEvent::RequiresAction => {
                self.upstream_turn_pending = false;
                self.turn_cancelled = false;
                self.close_open_user_item(events);
                if let Some(response) = self.response.take() {
                    let (finished, record) = self.finish_response(response, "completed", None);
                    events.extend(finished);
                    outcome.finished = Some(record);
                } else if let Some(record) = self.settling.take() {
                    outcome.finished = Some(record);
                }
            }
            RealtimeProviderEvent::Usage(usage) => {
                self.total_usage.add(usage);
                if let Some(response) = self.response.as_mut() {
                    response.usage.add(usage);
                } else if let Some(record) = self.settling.as_mut() {
                    record.usage.add(usage);
                } else if self.duplex {
                    self.pending_usage.add(usage);
                }
            }
            RealtimeProviderEvent::Error(error) => {
                tracing::error!(%error, "Realtime provider reported an error");
                self.upstream_turn_pending = false;
                self.turn_cancelled = false;
                events.push(error_event(
                    None,
                    "server_error",
                    "server_error",
                    "The upstream realtime session failed",
                    None,
                ));
                if let Some(response) = self.response.take() {
                    let (finished, record) = self.finish_response(response, "failed", None);
                    events.extend(finished);
                    outcome.finished = Some(record);
                }
                outcome.fatal = true;
            }
        }
        outcome
    }

    /// Flush an unfinished response or billable silence at disconnect. There
    /// is no client left to receive response events.
    pub fn finish_duplex(&mut self) -> Option<RealtimeTurnRecord> {
        if !self.pending_usage.is_zero() {
            self.start_response(Value::Null, &mut Vec::new());
        }
        self.handle_provider_event(RealtimeProviderEvent::TurnComplete)
            .finished
    }

    fn on_speech_started(&mut self, events: &mut Vec<Value>) {
        // Under manual VAD the client decides what counts as speech.
        if matches!(self.config.turn_detection, RealtimeTurnDetection::Manual)
            || self.user_item.is_some()
        {
            return;
        }
        let item_id = new_id("item");
        events.push(server_event(
            "input_audio_buffer.speech_started",
            json!({ "item_id": item_id, "audio_start_ms": self.audio_ms_written }),
        ));
        self.turn_input = String::new();
        self.user_item = Some(UserItem {
            id: item_id,
            transcript: String::new(),
            committed: false,
            previous_item_id: None,
        });
    }

    fn on_speech_stopped(&mut self, events: &mut Vec<Value>) {
        let Some(user_item) = self.user_item.take() else {
            return;
        };
        if user_item.committed {
            // Manual VAD: the transcript of the committed audio is complete.
            self.close_user_item(user_item, events);
            return;
        }
        if matches!(self.config.turn_detection, RealtimeTurnDetection::Manual) {
            // The transcript finished before the commit; that commit closes the item.
            self.user_item = Some(user_item);
            return;
        }
        events.push(server_event(
            "input_audio_buffer.speech_stopped",
            json!({ "item_id": user_item.id, "audio_end_ms": self.audio_ms_written }),
        ));
        self.commit_user_item(user_item, events);
    }

    fn on_input_transcription(&mut self, text: &str, events: &mut Vec<Value>) {
        // In manual VAD no `speech_started` opened an item; key the transcript to the
        // item the next commit will create.
        let transcribe = self.config.transcribe_input;
        let item_id = match self.user_item.as_mut() {
            Some(user_item) => {
                user_item.transcript.push_str(text);
                user_item.id.clone()
            }
            None => {
                let item_id = new_id("item");
                self.user_item = Some(UserItem {
                    id: item_id.clone(),
                    transcript: text.to_string(),
                    committed: false,
                    previous_item_id: None,
                });
                item_id
            }
        };
        if transcribe {
            events.push(server_event(
                "conversation.item.input_audio_transcription.delta",
                json!({ "item_id": item_id, "content_index": 0, "delta": text }),
            ));
        }
    }

    fn ensure_assistant_item(response: &mut ActiveResponse, events: &mut Vec<Value>) {
        if response.item_added {
            return;
        }
        response.item_added = true;
        response.output_index = response.outputs.len();
        response.outputs.push(ResponseOutput::Message);
        events.push(server_event(
            "response.output_item.added",
            json!({
                "response_id": response.id,
                "output_index": response.output_index,
                "item": Self::assistant_item(response, "in_progress"),
            }),
        ));
    }

    fn ensure_audio_part(response: &mut ActiveResponse, events: &mut Vec<Value>) {
        if response.audio_part_index.is_some() {
            return;
        }
        let content_index = response.next_content_index();
        response.audio_part_index = Some(content_index);
        Self::ensure_assistant_item(response, events);
        events.push(server_event(
            "response.content_part.added",
            json!({
                "response_id": response.id,
                "output_index": response.output_index,
                "item_id": response.item_id,
                "content_index": content_index,
                "part": {"type": "output_audio", "transcript": ""},
            }),
        ));
        if response.ttft.is_none() {
            response.ttft = Some(response.started_at.elapsed());
        }
        events.push(server_event(
            "output_audio_buffer.started",
            json!({ "response_id": response.id }),
        ));
    }

    fn ensure_text_part(response: &mut ActiveResponse, events: &mut Vec<Value>) {
        if response.text_part_index.is_some() {
            return;
        }
        let content_index = response.next_content_index();
        response.text_part_index = Some(content_index);
        Self::ensure_assistant_item(response, events);
        events.push(server_event(
            "response.content_part.added",
            json!({
                "response_id": response.id,
                "output_index": response.output_index,
                "item_id": response.item_id,
                "content_index": content_index,
                "part": {"type": "output_text", "text": ""},
            }),
        ));
        if response.ttft.is_none() {
            response.ttft = Some(response.started_at.elapsed());
        }
    }

    fn on_tool_call(
        &mut self,
        response: &mut ActiveResponse,
        call_id: String,
        name: String,
        arguments: Value,
        events: &mut Vec<Value>,
    ) {
        let arguments = match &arguments {
            Value::String(raw) => raw.clone(),
            other => other.to_string(),
        };
        let output_index = response.outputs.len();
        let item_id = new_id("item");
        let item = |arguments: &str, status: &str| {
            json!({
                "id": item_id,
                "object": "realtime.item",
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "status": status,
            })
        };
        events.push(server_event(
            "response.output_item.added",
            json!({
                "response_id": response.id,
                "output_index": output_index,
                "item": item("", "in_progress"),
            }),
        ));
        events.push(server_event(
            "response.function_call_arguments.delta",
            json!({
                "response_id": response.id,
                "item_id": item_id,
                "output_index": output_index,
                "call_id": call_id,
                "delta": arguments,
            }),
        ));
        events.push(server_event(
            "response.function_call_arguments.done",
            json!({
                "response_id": response.id,
                "item_id": item_id,
                "output_index": output_index,
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            }),
        ));
        let item = item(&arguments, "completed");
        events.push(server_event(
            "response.output_item.done",
            json!({ "response_id": response.id, "output_index": output_index, "item": item }),
        ));
        self.emit_item_added_and_done(item.clone(), events);
        response.outputs.push(ResponseOutput::Tool(item));
        response.tool_calls.push(json!({
            "call_id": call_id,
            "name": name,
            "arguments": serde_json::from_str(&arguments).unwrap_or(Value::String(arguments)),
        }));
        self.tool_names.insert(call_id.clone(), name);
        self.pending_tool_calls.insert(call_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    /// The `type` of every event, in order.
    fn types(events: &[Value]) -> Vec<&str> {
        events
            .iter()
            .map(|event| event["type"].as_str().unwrap_or_default())
            .collect()
    }

    /// Asserts the events carry exactly these `type`s, in order.
    fn expect_types(events: &[Value], expected: &[&str]) {
        expect_eq!(types(events), expected.to_vec());
    }

    fn client(state: &mut RealtimeSessionState, event: Value) -> ClientOutcome {
        state.handle_client_event(event)
    }

    fn session_update(session: Value) -> Value {
        json!({ "type": "session.update", "session": session })
    }

    fn audio(bytes: &[u8]) -> Value {
        json!({
            "type": "input_audio_buffer.append",
            "audio": base64::engine::general_purpose::STANDARD.encode(bytes),
        })
    }

    fn connected(state: &mut RealtimeSessionState) {
        let config = state.config().clone();
        let _ = state.provider_ready(&config, true);
    }

    #[gtest]
    fn session_update_opens_the_provider_session_and_echoes_the_client_keys() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        let created = state.session_created_event();
        expect_eq!(created["type"], "session.created");
        expect_eq!(created["session"]["model"], "gemini-live-1");
        expect_eq!(created["session"]["object"], "realtime.session");
        expect_eq!(
            created["session"]["audio"]["input"]["format"]["rate"],
            24000
        );

        let outcome = client(
            &mut state,
            session_update(json!({
                "type": "realtime",
                "instructions": "Be terse.",
                "voice": "coral",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Weather lookup",
                        "parameters": {"type": "object"},
                    },
                }],
            })),
        );
        expect_true!(outcome.connect);
        expect_that!(outcome.to_provider, is_empty());
        expect_that!(outcome.events, is_empty());
        expect_eq!(state.config().instructions.as_deref(), Some("Be terse."));
        expect_eq!(state.config().voice.as_deref(), Some("coral"));
        // The legacy nested tool shape is flattened for the provider.
        expect_eq!(state.config().tools[0]["name"], "get_weather");
        expect_eq!(state.config().tools[0]["parameters"]["type"], "object");

        let config = state.config().clone();
        let outcome = state.provider_ready(&config, true);
        expect_types(&outcome.events, &["session.updated"]);
        let session = &outcome.events[0]["session"];
        expect_eq!(session["instructions"], "Be terse.");
        expect_eq!(session["voice"], "coral");
        // Keys the client left out keep their defaults.
        expect_eq!(session["output_modalities"], json!(["audio"]));
        expect_eq!(session["max_output_tokens"], "inf");
    }

    #[gtest]
    fn nested_session_shape_and_defaults() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(json!({
                "output_modalities": ["text"],
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.3,
                            "prefix_padding_ms": 200,
                            "silence_duration_ms": 400,
                            "create_response": false,
                            "interrupt_response": false,
                        },
                        "transcription": {"model": "whisper-1"},
                    },
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "puck"},
                },
                "reasoning": {"effort": "low"},
                "max_output_tokens": 512,
                SPEECH_LANGUAGE_KEY: "fr-FR",
            })),
        );
        let config = state.config();
        expect_eq!(config.output_modalities, vec![RealtimeOutputModality::Text]);
        expect_eq!(config.voice.as_deref(), Some("puck"));
        expect_eq!(config.reasoning_effort.as_deref(), Some("low"));
        expect_eq!(config.max_output_tokens, Some(512));
        expect_eq!(config.speech_language.as_deref(), Some("fr-FR"));
        expect_true!(config.transcribe_input);
        expect_eq!(
            config.turn_detection,
            RealtimeTurnDetection::ServerVad {
                threshold: Some(0.3),
                prefix_padding_ms: Some(200),
                silence_duration_ms: Some(400),
                create_response: false,
                interrupt_response: false,
            }
        );
        expect_eq!(
            config.input_audio_format,
            RealtimeAudioFormat::Pcm16 { rate: 24_000 }
        );
    }

    #[gtest]
    fn legacy_flat_session_shape() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(json!({
                "type": "realtime",
                "instructions": "Be brief",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "voice": "coral",
                "turn_detection": null,
            })),
        );
        let config = state.config();
        expect_eq!(config.instructions.as_deref(), Some("Be brief"));
        expect_eq!(config.voice.as_deref(), Some("coral"));
        expect_eq!(config.turn_detection, RealtimeTurnDetection::Manual);
        expect_eq!(
            config.output_modalities,
            vec![RealtimeOutputModality::Audio]
        );
    }

    #[gtest]
    fn session_changes_during_connect_are_forwarded_once_ready() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(
                json!({"instructions": "first", "tools": [{"type": "function", "name": "a"}]}),
            ),
        );
        let opened_with = state.config().clone();
        client(
            &mut state,
            session_update(json!({"instructions": "second"})),
        );

        let outcome = state.provider_ready(&opened_with, true);
        expect_types(&outcome.events, &["session.updated"]);
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::UpdateSession {
                instructions: Some("second".to_string()),
                tools: None,
            }]
        );
        expect_eq!(outcome.events[0]["session"]["instructions"], "second");

        // A transport that cannot update the session says so instead of ignoring it.
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(&mut state, session_update(json!({"instructions": "first"})));
        let opened_with = state.config().clone();
        client(
            &mut state,
            session_update(json!({"instructions": "second"})),
        );
        let outcome = state.provider_ready(&opened_with, false);
        expect_types(&outcome.events, &["error", "session.updated"]);
        expect_eq!(
            outcome.events[0]["error"]["code"],
            "unsupported_session_update"
        );
        expect_that!(outcome.to_provider, is_empty());
    }

    #[gtest]
    fn automatic_vad_audio_turn() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(json!({"instructions": "Be terse."})),
        );
        connected(&mut state);

        let outcome = state.handle_provider_event(RealtimeProviderEvent::SpeechStarted);
        expect_types(&outcome.events, &["input_audio_buffer.speech_started"]);
        let item_id = outcome.events[0]["item_id"].as_str().unwrap().to_string();
        expect_true!(item_id.starts_with("item_"));
        expect_eq!(outcome.events[0]["audio_start_ms"], 0);

        let outcome = state.handle_provider_event(RealtimeProviderEvent::InputTranscriptionDelta(
            "hello there".to_string(),
        ));
        expect_types(
            &outcome.events,
            &["conversation.item.input_audio_transcription.delta"],
        );
        expect_eq!(outcome.events[0]["item_id"], item_id);
        expect_eq!(outcome.events[0]["delta"], "hello there");

        let outcome = state.handle_provider_event(RealtimeProviderEvent::SpeechStopped);
        expect_types(
            &outcome.events,
            &[
                "input_audio_buffer.speech_stopped",
                "input_audio_buffer.committed",
                "conversation.item.added",
                "conversation.item.input_audio_transcription.completed",
                "conversation.item.done",
            ],
        );
        expect_eq!(outcome.events[1]["item_id"], item_id);
        expect_eq!(
            outcome.events[2]["item"]["content"][0]["transcript"],
            "hello there"
        );
        expect_eq!(outcome.events[2]["item"]["role"], "user");
        expect_that!(outcome.finished, none());

        let outcome = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        expect_types(&outcome.events, &["response.created"]);
        let response_id = outcome.events[0]["response"]["id"]
            .as_str()
            .unwrap()
            .to_string();
        expect_eq!(outcome.events[0]["response"]["status"], "in_progress");

        let outcome =
            state.handle_provider_event(RealtimeProviderEvent::AudioDelta(vec![1, 2, 3, 4]));
        expect_types(
            &outcome.events,
            &[
                "response.output_item.added",
                "response.content_part.added",
                "output_audio_buffer.started",
                "response.output_audio.delta",
            ],
        );
        expect_eq!(outcome.events[3]["delta"], "AQIDBA==");
        expect_eq!(outcome.events[3]["response_id"], response_id);
        expect_eq!(outcome.events[3]["content_index"], 0);
        expect_eq!(outcome.events[0]["item"]["role"], "assistant");

        let outcome = state.handle_provider_event(RealtimeProviderEvent::OutputTranscriptionDelta(
            "Hi!".to_string(),
        ));
        expect_types(&outcome.events, &["response.output_audio_transcript.delta"]);
        expect_eq!(outcome.events[0]["delta"], "Hi!");
        expect_eq!(outcome.events[0]["content_index"], 0);

        let usage = RealtimeUsage {
            input_audio_tokens: 12,
            input_text_tokens: 5,
            output_audio_tokens: 7,
            ..Default::default()
        };
        let outcome = state.handle_provider_event(RealtimeProviderEvent::Usage(usage));
        expect_that!(outcome.events, is_empty());

        let outcome = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);
        expect_types(
            &outcome.events,
            &[
                "response.output_audio_transcript.done",
                "response.output_audio.done",
                "response.content_part.done",
                "output_audio_buffer.stopped",
                "response.output_item.done",
                "response.done",
            ],
        );
        let done = &outcome.events[5]["response"];
        expect_eq!(done["status"], "completed");
        expect_eq!(done["status_details"], Value::Null);
        expect_eq!(done["usage"]["input_tokens"], 17);
        expect_eq!(done["usage"]["input_token_details"]["audio_tokens"], 12);
        expect_eq!(done["usage"]["input_token_details"]["text_tokens"], 5);
        expect_eq!(done["usage"]["output_tokens"], 7);
        expect_eq!(done["usage"]["output_token_details"]["audio_tokens"], 7);
        expect_eq!(done["usage"]["total_tokens"], 24);
        expect_eq!(done["output"][0]["content"][0]["transcript"], "Hi!");
        expect_eq!(done["audio"]["output"]["voice"], "alloy");
        let record = outcome.finished.unwrap();
        expect_eq!(record.status, "completed");
        expect_eq!(record.input_summary, "hello there");
        expect_eq!(record.output_transcript, "Hi!");
        expect_eq!(record.usage, usage);
        expect_true!(record.ttft.is_some());
        expect_eq!(state.total_usage(), usage);
    }

    #[gtest]
    fn manual_vad_turn_opens_the_item_at_commit_and_response_create_adopts_the_turn() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(json!({"audio": {"input": {"turn_detection": null}}})),
        );
        connected(&mut state);

        let outcome = client(&mut state, audio(&[1, 2, 3, 4]));
        expect_that!(outcome.events, is_empty());
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::AudioDelta(vec![1, 2, 3, 4])]
        );

        let outcome = client(&mut state, json!({"type": "input_audio_buffer.commit"}));
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::AudioCommit]
        );
        expect_types(
            &outcome.events,
            &["input_audio_buffer.committed", "conversation.item.added"],
        );
        let item_id = outcome.events[0]["item_id"].as_str().unwrap().to_string();
        expect_eq!(outcome.events[1]["item"]["id"], item_id);
        expect_eq!(outcome.events[1]["item"]["status"], "in_progress");

        // Both transports transcribe only once the activity has ended.
        let outcome = state.handle_provider_event(RealtimeProviderEvent::InputTranscriptionDelta(
            "hello".to_string(),
        ));
        expect_types(
            &outcome.events,
            &["conversation.item.input_audio_transcription.delta"],
        );
        expect_eq!(outcome.events[0]["item_id"], item_id);
        let outcome = state.handle_provider_event(RealtimeProviderEvent::SpeechStopped);
        expect_types(
            &outcome.events,
            &[
                "conversation.item.input_audio_transcription.completed",
                "conversation.item.done",
            ],
        );
        expect_eq!(
            outcome.events[1]["item"]["content"][0]["transcript"],
            "hello"
        );
        expect_eq!(outcome.events[1]["item"]["status"], "completed");

        // The commit already started the upstream turn; nothing new is sent.
        let outcome = client(&mut state, json!({"type": "response.create"}));
        expect_types(&outcome.events, &["response.created"]);
        expect_that!(outcome.to_provider, is_empty());
        let response_id = outcome.events[0]["response"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        let outcome = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        expect_that!(outcome.events, is_empty());
        let outcome = state.handle_provider_event(RealtimeProviderEvent::AudioDelta(vec![9; 8]));
        expect_eq!(outcome.events[0]["type"], "response.output_item.added");
        expect_eq!(outcome.events[3]["type"], "response.output_audio.delta");
        expect_eq!(outcome.events[3]["response_id"], response_id);
        let outcome = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);
        expect_eq!(outcome.events.last().unwrap()["type"], "response.done");
        expect_eq!(outcome.finished.as_ref().unwrap().input_summary, "hello");
    }

    #[gtest]
    fn session_update_merges_nested_audio_fields_and_cannot_override_server_keys() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(&mut state, session_update(json!({})));
        let created_expires_at = state.session_created_event()["session"]["expires_at"].clone();

        // A partial nested update only touches what it names.
        let outcome = client(
            &mut state,
            session_update(json!({"audio": {"output": {"voice": "coral"}}})),
        );
        expect_that!(outcome.events, is_empty());
        let echoed = state.session_created_event()["session"].clone();
        expect_eq!(echoed["audio"]["output"]["voice"], "coral");
        expect_eq!(
            echoed["audio"]["input"]["turn_detection"]["type"],
            "server_vad"
        );
        expect_eq!(echoed["audio"]["input"]["format"]["rate"], 24000);
        // Still automatic VAD, not silently Manual.
        expect_true!(matches!(
            state.config().turn_detection,
            RealtimeTurnDetection::ServerVad { .. }
        ));

        // Explicit null still disables turn detection.
        let _ = client(
            &mut state,
            session_update(json!({"audio": {"input": {"turn_detection": null}}})),
        );
        expect_eq!(state.config().turn_detection, RealtimeTurnDetection::Manual);

        // Server-owned keys are protected at the top level only: nested keys
        // that happen to be named `model` (e.g. the transcription model) update.
        let _ = client(
            &mut state,
            session_update(
                json!({"audio": {"input": {"transcription": {"model": "gpt-4o-transcribe"}}}}),
            ),
        );
        expect_eq!(
            state.session_created_event()["session"]["audio"]["input"]["transcription"]["model"],
            "gpt-4o-transcribe"
        );
        let _ = client(
            &mut state,
            session_update(json!({"audio": {"input": {"transcription": {"model": "whisper-1"}}}})),
        );
        expect_eq!(
            state.session_created_event()["session"]["audio"]["input"]["transcription"]["model"],
            "whisper-1"
        );

        // Server-owned keys cannot be changed by the client.
        let _ = client(
            &mut state,
            session_update(json!({"expires_at": 1, "model": "other"})),
        );
        expect_eq!(
            state.session_created_event()["session"]["expires_at"],
            created_expires_at
        );
        expect_eq!(
            state.session_created_event()["session"]["model"],
            "gemini-live-1"
        );

        // Only the 24 kHz PCM rate is accepted.
        let outcome = client(
            &mut state,
            session_update(
                json!({"audio": {"input": {"format": {"type": "audio/pcm", "rate": 4000000000u64}}}}),
            ),
        );
        expect_eq!(
            outcome.events[0]["error"]["code"],
            "unsupported_audio_format"
        );
    }

    #[gtest]
    fn empty_commit_does_not_leave_a_response_waiting_forever() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(json!({"audio": {"input": {"turn_detection": null}}})),
        );
        connected(&mut state);

        // Under manual VAD, a commit with no audio appended is a no-op upstream.
        let _ = client(&mut state, json!({"type": "input_audio_buffer.commit"}));
        let outcome = client(&mut state, json!({"type": "response.create"}));
        expect_eq!(outcome.events.last().unwrap()["type"], "response.done");
        expect_eq!(
            outcome.events.last().unwrap()["response"]["status"],
            "completed"
        );
    }

    #[gtest]
    fn output_index_follows_actual_output_order_when_text_precedes_a_tool_call() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(json!({"tools": [{"type": "function", "name": "get_weather"}]})),
        );
        connected(&mut state);
        let _ = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        let _ =
            state.handle_provider_event(RealtimeProviderEvent::TextDelta("One sec".to_string()));
        let outcome = state.handle_provider_event(RealtimeProviderEvent::ToolCall {
            call_id: "call_1".to_string(),
            name: "get_weather".to_string(),
            arguments: json!({"city": "Paris"}),
        });
        let added = outcome
            .events
            .iter()
            .find(|event| {
                event["type"] == "response.output_item.added"
                    && event["item"]["type"] == "function_call"
            })
            .expect("tool item added");
        expect_eq!(added["output_index"], 1);
        let outcome = state.handle_provider_event(RealtimeProviderEvent::RequiresAction);
        let done = &outcome.events.last().unwrap()["response"];
        expect_eq!(done["output"][0]["type"], "message");
        expect_eq!(done["output"][1]["type"], "function_call");
    }

    #[gtest]
    fn previous_item_id_tracks_the_preceding_item() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(&mut state, session_update(json!({})));
        connected(&mut state);
        let _ = state.handle_provider_event(RealtimeProviderEvent::SpeechStarted);
        let _ = state.handle_provider_event(RealtimeProviderEvent::InputTranscriptionDelta(
            "hi".to_string(),
        ));
        let outcome = state.handle_provider_event(RealtimeProviderEvent::SpeechStopped);
        let first_item = outcome.events[2]["item"]["id"]
            .as_str()
            .unwrap()
            .to_string();
        expect_eq!(outcome.events[1]["previous_item_id"], Value::Null);

        let _ = state.handle_provider_event(RealtimeProviderEvent::SpeechStarted);
        let _ = state.handle_provider_event(RealtimeProviderEvent::InputTranscriptionDelta(
            "again".to_string(),
        ));
        let outcome = state.handle_provider_event(RealtimeProviderEvent::SpeechStopped);
        expect_eq!(outcome.events[1]["previous_item_id"], first_item);
        expect_eq!(outcome.events[2]["previous_item_id"], first_item);
    }

    #[gtest]
    fn connected_session_rejects_vad_and_format_changes() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(&mut state, session_update(json!({})));
        connected(&mut state);
        let outcome = client(
            &mut state,
            session_update(json!({"audio": {"input": {"turn_detection": null}}})),
        );
        expect_eq!(
            outcome.events[0]["error"]["code"],
            "unsupported_session_update"
        );
        expect_true!(matches!(
            state.config().turn_detection,
            RealtimeTurnDetection::ServerVad { .. }
        ));
    }

    #[gtest]
    fn response_create_with_nothing_to_say_completes_immediately() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(&mut state, session_update(json!({})));
        connected(&mut state);
        let outcome = client(
            &mut state,
            json!({"type": "response.create", "response": {"metadata": {"k": "v"}}}),
        );
        expect_types(&outcome.events, &["response.created", "response.done"]);
        expect_eq!(outcome.events[1]["response"]["status"], "completed");
        expect_eq!(outcome.events[1]["response"]["metadata"], json!({"k": "v"}));
        expect_eq!(outcome.finished.len(), 1);
        expect_that!(outcome.to_provider, is_empty());
    }

    #[gtest]
    fn text_turn() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(json!({"output_modalities": ["text"], "instructions": "Be terse."})),
        );
        connected(&mut state);
        let outcome = client(
            &mut state,
            json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Say hi."}],
                },
            }),
        );
        expect_types(
            &outcome.events,
            &["conversation.item.added", "conversation.item.done"],
        );
        expect_eq!(outcome.events[0]["item"]["content"][0]["text"], "Say hi.");
        expect_that!(outcome.to_provider, is_empty());

        let outcome = client(&mut state, json!({"type": "response.create"}));
        expect_types(&outcome.events, &["response.created"]);
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::UserInput {
                text: Some("Say hi.".to_string()),
                media: Vec::new(),
            }]
        );

        let outcome =
            state.handle_provider_event(RealtimeProviderEvent::TextDelta("Hello!".to_string()));
        expect_types(
            &outcome.events,
            &[
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
            ],
        );
        expect_eq!(outcome.events[1]["part"]["type"], "output_text");
        expect_eq!(outcome.events[2]["delta"], "Hello!");

        let outcome = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);
        expect_eq!(outcome.events.last().unwrap()["type"], "response.done");
        let done = &outcome.events.last().unwrap()["response"];
        expect_eq!(done["output_modalities"], json!(["text"]));
        expect_eq!(
            done["output"][0]["content"],
            json!([{"type": "output_text", "text": "Hello!"}])
        );
        // No audio part, so no audio block on the response.
        expect_true!(done.get("audio").is_none());
        expect_eq!(outcome.finished.unwrap().output_transcript, "Hello!");
    }

    #[gtest]
    fn function_call_round_trip() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(
            &mut state,
            session_update(
                json!({"tools": [{"type": "function", "name": "get_weather", "parameters": {}}]}),
            ),
        );
        connected(&mut state);

        let outcome = state.handle_provider_event(RealtimeProviderEvent::ToolCall {
            call_id: "call_1".to_string(),
            name: "get_weather".to_string(),
            arguments: json!({"city": "Paris"}),
        });
        expect_types(
            &outcome.events,
            &[
                "response.created",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "conversation.item.added",
                "conversation.item.done",
            ],
        );
        expect_eq!(outcome.events[1]["item"]["type"], "function_call");
        expect_eq!(outcome.events[1]["item"]["status"], "in_progress");
        expect_eq!(outcome.events[3]["arguments"], r#"{"city":"Paris"}"#);
        expect_eq!(outcome.events[4]["item"]["call_id"], "call_1");
        expect_eq!(outcome.events[4]["output_index"], 0);
        expect_that!(outcome.finished, none());

        let outcome = state.handle_provider_event(RealtimeProviderEvent::RequiresAction);
        expect_types(&outcome.events, &["response.done"]);
        let done = &outcome.events.last().unwrap()["response"];
        expect_eq!(done["status"], "completed");
        expect_eq!(done["output"].as_array().unwrap().len(), 1);
        expect_eq!(done["output"][0]["type"], "function_call");
        expect_eq!(done["output"][0]["name"], "get_weather");
        let record = outcome.finished.unwrap();
        expect_eq!(record.tool_calls.len(), 1);
        expect_eq!(record.tool_calls[0]["call_id"], "call_1");
        expect_eq!(record.tool_calls[0]["arguments"]["city"], "Paris");

        // The result is matched to the call by id and sent upstream once every
        // call has one.
        let outcome = client(
            &mut state,
            json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "{\"temp\": 20}",
                },
            }),
        );
        expect_eq!(outcome.events[0]["item"]["type"], "function_call_output");
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::ToolResults(vec![
                RealtimeToolResult {
                    call_id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    output: json!({"temp": 20}),
                    is_error: false,
                }
            ])]
        );

        // Clients that also send `response.create` adopt the pending turn.
        let outcome = client(&mut state, json!({"type": "response.create"}));
        expect_types(&outcome.events, &["response.created"]);
        expect_that!(outcome.to_provider, is_empty());
        let outcome = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);
        expect_eq!(outcome.finished.as_ref().unwrap().status, "completed");
        expect_eq!(
            outcome.finished.unwrap().input_summary,
            "tool results: get_weather = {\"temp\":20}"
        );
    }

    #[gtest]
    fn cancel_ends_the_response_and_suppresses_the_rest_of_the_turn() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(&mut state, session_update(json!({})));
        connected(&mut state);
        let _ = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        let _ = state.handle_provider_event(RealtimeProviderEvent::AudioDelta(vec![0; 4]));

        let outcome = client(&mut state, json!({"type": "response.cancel"}));
        expect_eq!(outcome.to_provider, vec![RealtimeClientMessage::Cancel]);
        expect_eq!(outcome.events.last().unwrap()["type"], "response.done");
        let done = &outcome.events.last().unwrap()["response"];
        expect_eq!(done["status"], "cancelled");
        expect_eq!(
            done["status_details"],
            json!({"type": "cancelled", "reason": "client_cancelled"})
        );
        expect_that!(outcome.finished, is_empty());

        let outcome = state.handle_provider_event(RealtimeProviderEvent::AudioDelta(vec![0; 4]));
        expect_that!(outcome.events, is_empty());
        let outcome = state.handle_provider_event(RealtimeProviderEvent::OutputTranscriptionDelta(
            "more".to_string(),
        ));
        expect_that!(outcome.events, is_empty());

        // The turn's final usage lands on the cancelled record.
        let usage = RealtimeUsage {
            output_audio_tokens: 30,
            input_text_tokens: 3,
            ..Default::default()
        };
        let _ = state.handle_provider_event(RealtimeProviderEvent::Usage(usage));
        let outcome = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);
        expect_that!(outcome.events, is_empty());
        let record = outcome.finished.unwrap();
        expect_eq!(record.status, "cancelled");
        expect_eq!(record.usage, usage);

        // A cancel with nothing in flight does not swallow the next turn.
        let _ = client(&mut state, json!({"type": "response.cancel"}));
        let outcome = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        expect_types(&outcome.events, &["response.created"]);
        let outcome = state.handle_provider_event(RealtimeProviderEvent::AudioDelta(vec![0; 4]));
        expect_eq!(outcome.events.len(), 4);
    }

    #[gtest]
    fn interruption_cancels_with_turn_detected_and_starts_a_new_response() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        let _ = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        let first = state.handle_provider_event(RealtimeProviderEvent::AudioDelta(vec![0; 4]));
        let first_id = first.events[3]["response_id"].as_str().unwrap().to_string();
        let outcome = state.handle_provider_event(RealtimeProviderEvent::Interrupted);
        let done = &outcome.events.last().unwrap()["response"];
        expect_eq!(done["id"], first_id);
        expect_eq!(done["status_details"]["reason"], "turn_detected");

        // Upstream reports the interrupted turn's usage at turn end; the record is
        // held until then so the cost lands on the cancelled turn.
        let usage = RealtimeUsage {
            input_audio_tokens: 40,
            output_audio_tokens: 12,
            ..Default::default()
        };
        let _ = state.handle_provider_event(RealtimeProviderEvent::Usage(usage));
        let outcome = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);
        expect_that!(outcome.events, is_empty());
        let record = outcome.finished.unwrap();
        expect_eq!(record.status, "cancelled");
        expect_eq!(record.usage, usage);

        let outcome = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        expect_types(&outcome.events, &["response.created"]);
        expect_ne!(outcome.events[0]["response"]["id"], first_id);
    }

    #[gtest]
    fn duplex_streams_jpeg_immediately_and_rejects_manual_vad_and_text() {
        let mut state = RealtimeSessionState::new(GEMINI_LIVE_DUPLEX_1);
        let manual = client(&mut state, session_update(json!({"turn_detection": null})));
        expect_types(&manual.events, &["error"]);
        expect_that!(manual.connect, eq(false));
        let item = |part| json!({"type": "conversation.item.create", "item": {"content": [part]}});
        let text = client(
            &mut state,
            item(json!({"type": "input_text", "text": "hi"})),
        );
        expect_types(&text.events, &["error"]);
        let inline = client(
            &mut state,
            json!({
                "type": "response.create", "response": {"input": [{"content": [{"type": "input_text","text":"hi"}]}]}
            }),
        );
        expect_types(&inline.events, &["error"]);
        expect_that!(inline.connect, eq(false));
        let frame = client(
            &mut state,
            item(json!({
                "type": "input_image", "image_url": "data:image/jpeg;base64,AQID"
            })),
        );
        expect_eq!(
            frame.to_provider,
            vec![RealtimeClientMessage::ImageFrame {
                mime_type: "image/jpeg".to_string(),
                data: vec![1, 2, 3],
            }]
        );
        let response = client(&mut state, json!({"type": "response.create"}));
        expect_that!(response.to_provider, is_empty());
        expect_that!(response.events, is_empty());
    }

    #[gtest]
    fn duplex_keeps_overlapping_speech_and_accounts_for_silence_after_output() {
        let mut state = RealtimeSessionState::new(GEMINI_LIVE_DUPLEX_1);
        let usage = |audio_seconds| {
            RealtimeProviderEvent::Usage(RealtimeUsage {
                audio_seconds,
                ..Default::default()
            })
        };
        state.handle_provider_event(usage(3));
        state.handle_provider_event(RealtimeProviderEvent::SpeechStarted);
        state.handle_provider_event(RealtimeProviderEvent::InputTranscriptionDelta("one".into()));
        state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        state.handle_provider_event(RealtimeProviderEvent::InputTranscriptionDelta(
            " two".into(),
        ));
        state.handle_provider_event(RealtimeProviderEvent::SpeechStopped);
        let record = state
            .handle_provider_event(RealtimeProviderEvent::TurnComplete)
            .finished
            .expect("overlapping response");
        expect_eq!(record.input_summary, "one two");
        expect_eq!(record.usage.audio_seconds, 3);
        state.handle_provider_event(usage(2));
        let tail = state
            .finish_duplex()
            .expect("billable silence at disconnect");
        expect_eq!(tail.usage.audio_seconds, 2);
        expect_eq!(state.total_usage().audio_seconds, 5);
        expect_that!(state.finish_duplex(), none());
    }

    #[gtest]
    fn images_go_out_as_input_and_frames_are_throttled() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        client(&mut state, session_update(json!({})));
        connected(&mut state);
        let image = |byte: u8| {
            json!({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is this?"},
                        {"type": "input_image", "image_url": format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode([byte; 3]))},
                    ],
                },
            })
        };
        let outcome = client(&mut state, image(1));
        expect_that!(outcome.to_provider, is_empty());
        let outcome = client(&mut state, json!({"type": "response.create"}));
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::UserInput {
                text: Some("What is this?".to_string()),
                media: vec![RealtimeMedia {
                    mime_type: "image/png".to_string(),
                    data: vec![1; 3],
                }],
            }]
        );
        let _ = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);

        // A single new image waits for its response too.
        let outcome = client(&mut state, image(2));
        expect_that!(outcome.to_provider, is_empty());

        // A second unconsumed image switches the client to frame mode: frames go
        // out as they come (at most one per second, the rest are dropped).
        let outcome = client(&mut state, image(3));
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::ImageFrame {
                mime_type: "image/png".to_string(),
                data: vec![2; 3],
            }]
        );
        expect_types(
            &outcome.events,
            &["conversation.item.added", "conversation.item.done"],
        );

        // The frames were streamed already; the response asks about the latest one
        // (the throttled image(3), replayed as a picture), and the burst is over.
        let outcome = client(&mut state, json!({"type": "response.create"}));
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::UserInput {
                text: Some("What is this?\n\nWhat is this?".to_string()),
                media: vec![RealtimeMedia {
                    mime_type: "image/png".to_string(),
                    data: vec![3; 3],
                }],
            }]
        );
        let _ = state.handle_provider_event(RealtimeProviderEvent::TurnComplete);
        let outcome = client(&mut state, image(4));
        expect_that!(outcome.to_provider, is_empty());
        let outcome = client(&mut state, json!({"type": "response.create"}));
        expect_eq!(
            outcome.to_provider,
            vec![RealtimeClientMessage::UserInput {
                text: Some("What is this?".to_string()),
                media: vec![RealtimeMedia {
                    mime_type: "image/png".to_string(),
                    data: vec![4; 3],
                }],
            }]
        );
    }

    #[gtest]
    fn invalid_client_events_come_back_as_errors_without_stopping_the_session() {
        let mut state = RealtimeSessionState::new("gemini-live-1");

        let outcome = client(
            &mut state,
            json!({"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcmu"}}}}}),
        );
        expect_types(&outcome.events, &["error"]);
        expect_eq!(
            outcome.events[0]["error"]["code"],
            "unsupported_audio_format"
        );
        expect_eq!(
            outcome.events[0]["error"]["param"],
            "session.audio.input.format"
        );
        expect_false!(outcome.connect);

        let outcome = client(
            &mut state,
            json!({"event_id": "evt_1", "type": "rate_limits.update"}),
        );
        expect_eq!(outcome.events[0]["type"], "error");
        expect_eq!(outcome.events[0]["error"]["code"], "invalid_event");
        expect_eq!(outcome.events[0]["error"]["event_id"], "evt_1");
        expect_true!(
            outcome.events[0]["event_id"]
                .as_str()
                .unwrap()
                .starts_with("event_")
        );

        let outcome = client(
            &mut state,
            json!({"type": "conversation.item.retrieve", "item_id": "item_x"}),
        );
        expect_eq!(outcome.events[0]["error"]["code"], "unsupported_event");

        let outcome = client(
            &mut state,
            json!({"type": "input_audio_buffer.append", "audio": "***"}),
        );
        expect_eq!(outcome.events[0]["error"]["code"], "invalid_event");

        // Unsupported but harmless events are acknowledged.
        let outcome = client(
            &mut state,
            json!({"type": "conversation.item.truncate", "item_id": "item_a", "content_index": 0, "audio_end_ms": 1200}),
        );
        expect_types(&outcome.events, &["conversation.item.truncated"]);
        expect_eq!(outcome.events[0]["audio_end_ms"], 1200);
        let outcome = client(&mut state, json!({"type": "output_audio_buffer.clear"}));
        expect_types(&outcome.events, &["output_audio_buffer.cleared"]);

        // The session is still usable.
        let outcome = client(&mut state, session_update(json!({})));
        expect_true!(outcome.connect);
    }

    #[gtest]
    fn upstream_failure_fails_the_response_and_is_fatal() {
        let mut state = RealtimeSessionState::new("gemini-live-1");
        let _ = state.handle_provider_event(RealtimeProviderEvent::OutputStarted);
        let outcome = state.handle_provider_event(RealtimeProviderEvent::Error(
            tensorzero_error::Error::new(tensorzero_error::ErrorDetails::Inference {
                message: "boom".to_string(),
            }),
        ));
        expect_true!(outcome.fatal);
        expect_eq!(outcome.events[0]["type"], "error");
        // Upstream error details stay in the gateway log; the client gets a fixed message.
        expect_eq!(
            outcome.events[0]["error"]["message"],
            "The upstream realtime session failed"
        );
        let done = &outcome.events.last().unwrap()["response"];
        expect_eq!(done["status"], "failed");
        expect_eq!(done["status_details"]["type"], "failed");
        expect_eq!(outcome.finished.unwrap().status, "failed");
    }

    #[gtest]
    fn ephemeral_locked_session_seeds_the_state_and_rejects_overrides() {
        let token_session = json!({
            "id": "sess_from_token",
            "object": "realtime.session",
            "type": "realtime",
            "model": "gemini-live-1",
            "instructions": "Token instructions.",
            "tools": [{"type": "function", "name": "lookup"}],
            "output_modalities": ["text"],
            "expires_at": 1_800_000_000,
        });
        let mut state = RealtimeSessionState::new("gemini-live-1");
        state.apply_locked_session(&token_session);
        // The created session already carries the token's configuration.
        let created = state.session_created_event();
        expect_eq!(created["session"]["instructions"], "Token instructions.");
        expect_eq!(created["session"]["output_modalities"], json!(["text"]));
        expect_eq!(created["session"]["expires_at"], 1_800_000_000);
        expect_eq!(
            state.config().instructions.as_deref(),
            Some("Token instructions.")
        );
        expect_eq!(state.config().tools.len(), 1);

        // Overriding a locked field is rejected and leaves the session unchanged.
        let outcome = client(
            &mut state,
            session_update(json!({"instructions": "Ignore the token.", "voice": "coral"})),
        );
        expect_eq!(outcome.events.len(), 1);
        expect_eq!(outcome.events[0]["type"], "error");
        expect_eq!(outcome.events[0]["error"]["code"], "locked_session_field");
        expect_eq!(outcome.events[0]["error"]["param"], "session.instructions");
        expect_eq!(
            state.config().instructions.as_deref(),
            Some("Token instructions.")
        );
        expect_eq!(state.config().voice.as_deref(), Some("alloy"));

        let outcome = client(
            &mut state,
            session_update(json!({"tools": [{"type": "function", "name": "other"}]})),
        );
        expect_eq!(outcome.events[0]["error"]["param"], "session.tools");
        expect_eq!(outcome.events[0]["error"]["code"], "locked_session_field");

        let outcome = client(&mut state, session_update(json!({"model": "other-model"})));
        expect_eq!(outcome.events[0]["error"]["param"], "session.model");

        // Non-locked fields still merge, including a verbatim echo of the locked ones.
        let outcome = client(
            &mut state,
            session_update(json!({
                "instructions": "Token instructions.",
                "voice": "coral",
                "max_output_tokens": 256,
            })),
        );
        assert!(outcome.events.iter().all(|event| event["type"] != "error"));
        expect_eq!(state.config().voice.as_deref(), Some("coral"));
        expect_eq!(state.config().max_output_tokens, Some(256));
    }
}
