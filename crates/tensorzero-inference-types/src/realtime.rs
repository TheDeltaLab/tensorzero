// Modified by Delta-AI under Apache 2.0
//! Provider-agnostic realtime (bidirectional streaming) session types.
//!
//! A realtime session is a long-lived duplex channel: the gateway pushes
//! [`RealtimeClientMessage`]s and consumes [`RealtimeProviderEvent`]s, while the
//! provider translates both directions to and from its own wire protocol.
//! Keeping this layer neutral lets one gateway endpoint drive several upstream
//! transports (for Gemini: Live Interactions and BidiGenerateContent).

use std::future::Future;
use std::pin::Pin;

use futures::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tensorzero_error::Error;
use tensorzero_http::TensorzeroHttpClient;
use tensorzero_types::inference_params::InferenceCredentials;
use tokio::sync::mpsc;
use uuid::Uuid;

// =============================================================================
// Session configuration
// =============================================================================

/// Container format of the raw audio exchanged with the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealtimeAudioFormat {
    /// 16-bit signed little-endian PCM, mono.
    Pcm16 { rate: u32 },
}

/// What the model is allowed to produce for a response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealtimeOutputModality {
    Audio,
    Text,
}

/// Who decides that the user has finished speaking.
#[derive(Clone, Debug, PartialEq)]
pub enum RealtimeTurnDetection {
    /// The provider runs voice activity detection.
    ServerVad {
        threshold: Option<f32>,
        prefix_padding_ms: Option<u32>,
        silence_duration_ms: Option<u32>,
        /// Whether the end of user speech starts a response by itself.
        create_response: bool,
        /// Whether user speech cancels the response in flight.
        interrupt_response: bool,
    },
    /// The gateway says when a turn ends (push-to-talk style).
    Manual,
}

/// Normalized session configuration, derived from an OpenAI Realtime
/// `session.update` (legacy flat shape or the nested `audio`/`output_modalities`
/// shape).
#[derive(Clone, Debug, PartialEq)]
pub struct RealtimeSessionConfig {
    pub instructions: Option<String>,
    pub voice: Option<String>,
    /// BCP-47 tag conditioning the language the model speaks in.
    pub speech_language: Option<String>,
    pub input_audio_format: RealtimeAudioFormat,
    pub output_audio_format: RealtimeAudioFormat,
    pub output_modalities: Vec<RealtimeOutputModality>,
    pub turn_detection: RealtimeTurnDetection,
    /// Whether the user's speech should be transcribed for the client.
    pub transcribe_input: bool,
    /// OpenAI Realtime flat function tools (`{"type":"function","name",..}`).
    pub tools: Vec<Value>,
    pub tool_choice: Option<Value>,
    pub reasoning_effort: Option<String>,
    pub temperature: Option<f64>,
    pub max_output_tokens: Option<u32>,
}

impl Default for RealtimeSessionConfig {
    fn default() -> Self {
        Self {
            instructions: None,
            voice: None,
            speech_language: None,
            input_audio_format: RealtimeAudioFormat::Pcm16 { rate: 24_000 },
            output_audio_format: RealtimeAudioFormat::Pcm16 { rate: 24_000 },
            output_modalities: vec![RealtimeOutputModality::Audio],
            turn_detection: RealtimeTurnDetection::ServerVad {
                threshold: None,
                prefix_padding_ms: None,
                silence_duration_ms: None,
                create_response: true,
                interrupt_response: true,
            },
            transcribe_input: true,
            tools: Vec::new(),
            tool_choice: None,
            reasoning_effort: None,
            temperature: None,
            max_output_tokens: None,
        }
    }
}

// =============================================================================
// Gateway -> provider
// =============================================================================

/// An inline image attached to a user turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RealtimeMedia {
    pub mime_type: String,
    /// Raw (not base64) image bytes.
    pub data: Vec<u8>,
}

/// The result of a function call the model requested.
#[derive(Clone, Debug, PartialEq)]
pub struct RealtimeToolResult {
    pub call_id: String,
    pub name: String,
    pub output: Value,
    pub is_error: bool,
}

/// Messages the gateway sends to the provider over a realtime session.
#[derive(Clone, Debug, PartialEq)]
pub enum RealtimeClientMessage {
    /// Reconfigure the live session (instructions and/or tools).
    UpdateSession {
        instructions: Option<String>,
        tools: Option<Vec<Value>>,
    },
    /// Raw audio bytes in the session's input format.
    AudioDelta(Vec<u8>),
    /// The user finished speaking (manual turn detection only).
    AudioCommit,
    /// A complete user turn: discrete text and/or media for the model to respond to.
    UserInput {
        text: Option<String>,
        media: Vec<RealtimeMedia>,
    },
    /// A video frame used as visual context; it does not start a turn by itself.
    ImageFrame { mime_type: String, data: Vec<u8> },
    /// Results for function calls the model requested; the model resumes after them.
    ToolResults(Vec<RealtimeToolResult>),
    /// Best-effort cancellation of the response in flight.
    Cancel,
    /// End the session cleanly (the client went away).
    Finish,
}

// =============================================================================
// Provider -> gateway
// =============================================================================

/// Billable token counts and disjoint session durations, split by modality.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealtimeUsage {
    pub input_text_tokens: u32,
    pub input_audio_tokens: u32,
    pub input_image_tokens: u32,
    pub cached_input_tokens: u32,
    pub output_text_tokens: u32,
    pub output_audio_tokens: u32,
    pub reasoning_tokens: u32,
    #[serde(default)]
    pub audio_seconds: u32,
    #[serde(default)]
    pub audio_video_seconds: u32,
}

impl RealtimeUsage {
    /// Input tokens regardless of modality. `cached_input_tokens` is a subset of
    /// these (as it is for OpenAI and Google): it is a detail, not extra input.
    pub fn input_tokens(&self) -> u32 {
        self.input_text_tokens + self.input_audio_tokens + self.input_image_tokens
    }

    /// Output tokens regardless of modality, reasoning included.
    pub fn output_tokens(&self) -> u32 {
        self.output_text_tokens + self.output_audio_tokens + self.reasoning_tokens
    }

    pub fn total_tokens(&self) -> u32 {
        self.input_tokens() + self.output_tokens()
    }

    pub fn add(&mut self, other: Self) {
        self.input_text_tokens += other.input_text_tokens;
        self.input_audio_tokens += other.input_audio_tokens;
        self.input_image_tokens += other.input_image_tokens;
        self.cached_input_tokens += other.cached_input_tokens;
        self.output_text_tokens += other.output_text_tokens;
        self.output_audio_tokens += other.output_audio_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.audio_seconds += other.audio_seconds;
        self.audio_video_seconds += other.audio_video_seconds;
    }

    /// Component-wise difference, clamped at zero.
    pub fn saturating_sub(self, other: Self) -> Self {
        Self {
            input_text_tokens: self
                .input_text_tokens
                .saturating_sub(other.input_text_tokens),
            input_audio_tokens: self
                .input_audio_tokens
                .saturating_sub(other.input_audio_tokens),
            input_image_tokens: self
                .input_image_tokens
                .saturating_sub(other.input_image_tokens),
            cached_input_tokens: self
                .cached_input_tokens
                .saturating_sub(other.cached_input_tokens),
            output_text_tokens: self
                .output_text_tokens
                .saturating_sub(other.output_text_tokens),
            output_audio_tokens: self
                .output_audio_tokens
                .saturating_sub(other.output_audio_tokens),
            reasoning_tokens: self.reasoning_tokens.saturating_sub(other.reasoning_tokens),
            audio_seconds: self.audio_seconds.saturating_sub(other.audio_seconds),
            audio_video_seconds: self
                .audio_video_seconds
                .saturating_sub(other.audio_video_seconds),
        }
    }

    pub fn is_zero(&self) -> bool {
        *self == Self::default()
    }
}

/// Events the provider sends to the gateway over a realtime session.
#[derive(Clone, Debug)]
pub enum RealtimeProviderEvent {
    /// The upstream session is connected and configured.
    Ready,
    /// The upstream connection was re-established; conversation state is intact.
    Reconnected,
    SpeechStarted,
    SpeechStopped,
    /// Incremental transcript of the user's speech.
    InputTranscriptionDelta(String),
    /// The model started producing output for the current turn.
    OutputStarted,
    /// Raw audio bytes in the session's output format.
    AudioDelta(Vec<u8>),
    /// Incremental transcript of the model's speech.
    OutputTranscriptionDelta(String),
    /// Incremental text (text output modality).
    TextDelta(String),
    /// The model wants the client to run a function.
    ToolCall {
        call_id: String,
        name: String,
        arguments: Value,
    },
    /// The response in flight was cut short (barge-in); nothing more arrives for it.
    Interrupted,
    /// The model is done and the conversation is idle.
    TurnComplete,
    /// The model is waiting for function results for the calls already delivered.
    RequiresAction,
    /// Usage of the turn that just made progress.
    Usage(RealtimeUsage),
    /// The upstream will drop the connection soon.
    GoAway,
    /// Upstream reported an error; the session is unusable.
    Error(Error),
}

/// `Error` is not `PartialEq`; two error events compare equal when their
/// messages match, which is all tests need.
impl PartialEq for RealtimeProviderEvent {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Ready, Self::Ready)
            | (Self::Reconnected, Self::Reconnected)
            | (Self::SpeechStarted, Self::SpeechStarted)
            | (Self::SpeechStopped, Self::SpeechStopped)
            | (Self::OutputStarted, Self::OutputStarted)
            | (Self::Interrupted, Self::Interrupted)
            | (Self::TurnComplete, Self::TurnComplete)
            | (Self::RequiresAction, Self::RequiresAction)
            | (Self::GoAway, Self::GoAway) => true,
            (Self::InputTranscriptionDelta(a), Self::InputTranscriptionDelta(b))
            | (Self::OutputTranscriptionDelta(a), Self::OutputTranscriptionDelta(b))
            | (Self::TextDelta(a), Self::TextDelta(b)) => a == b,
            (Self::AudioDelta(a), Self::AudioDelta(b)) => a == b,
            (Self::Usage(a), Self::Usage(b)) => a == b,
            (
                Self::ToolCall {
                    call_id: a_id,
                    name: a_name,
                    arguments: a_args,
                },
                Self::ToolCall {
                    call_id: b_id,
                    name: b_name,
                    arguments: b_args,
                },
            ) => a_id == b_id && a_name == b_name && a_args == b_args,
            (Self::Error(a), Self::Error(b)) => a.to_string() == b.to_string(),
            _ => false,
        }
    }
}

// =============================================================================
// Session
// =============================================================================

pub type RealtimeProviderEventStream =
    Pin<Box<dyn Stream<Item = Result<RealtimeProviderEvent, Error>> + Send>>;

/// A live realtime session with a provider.
pub struct RealtimeSession {
    /// Channel for messages the provider should forward upstream. Unbounded so
    /// the gateway can always keep draining provider events while it writes.
    pub to_provider: mpsc::UnboundedSender<RealtimeClientMessage>,
    /// Stream of events translated from the upstream protocol.
    pub events: RealtimeProviderEventStream,
    /// The upstream setup request with secrets removed (for observability).
    pub raw_request: String,
    /// Whether [`RealtimeClientMessage::UpdateSession`] takes effect on an open
    /// session (some protocols fix the configuration at setup time).
    pub supports_session_update: bool,
}

impl std::fmt::Debug for RealtimeSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeSession")
            .field("raw_request", &self.raw_request)
            .field("supports_session_update", &self.supports_session_update)
            .finish()
    }
}

// =============================================================================
// Provider trait
// =============================================================================

/// Provider-facing request to open a realtime session.
#[derive(Debug)]
pub struct RealtimeProviderRequest<'request> {
    pub config: &'request RealtimeSessionConfig,
    pub model_name: &'request str,
    pub provider_name: &'request str,
    pub model_inference_id: Uuid,
}

/// Implemented by providers that can hold a bidirectional realtime session.
///
/// This is deliberately separate from [`super::provider_trait::InferenceProvider`]:
/// a request/response provider never gains a realtime method, and the gateway
/// resolves realtime sessions through [`super::provider_trait::InferenceProvider`]
/// implementors that additionally implement this trait.
pub trait RealtimeInferenceProvider {
    /// Opens a session: connects upstream, applies the configuration and returns
    /// the two channels. The first event on the stream should be
    /// [`RealtimeProviderEvent::Ready`].
    fn connect_realtime<'a>(
        &'a self,
        request: RealtimeProviderRequest<'a>,
        client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
    ) -> impl Future<Output = Result<RealtimeSession, Error>> + Send + 'a;
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;

    use super::*;

    #[gtest]
    fn realtime_usage_totals_follow_openai_semantics() {
        let usage = RealtimeUsage {
            input_text_tokens: 10,
            input_audio_tokens: 20,
            input_image_tokens: 3,
            cached_input_tokens: 2,
            output_text_tokens: 4,
            output_audio_tokens: 50,
            reasoning_tokens: 7,
            audio_seconds: 10,
            audio_video_seconds: 5,
        };
        // Cached tokens are a detail of the input total, not added to it.
        expect_eq!(usage.input_tokens(), 33);
        // Reasoning tokens are billed as output.
        expect_eq!(usage.output_tokens(), 61);
        expect_eq!(usage.total_tokens(), 94);
        expect_eq!(usage.saturating_sub(usage), RealtimeUsage::default());
        assert!(usage.saturating_sub(usage).is_zero());
    }

    #[gtest]
    fn realtime_usage_difference_is_clamped_per_component() {
        let later = RealtimeUsage {
            input_text_tokens: 5,
            output_audio_tokens: 10,
            ..Default::default()
        };
        let earlier = RealtimeUsage {
            input_text_tokens: 7,
            output_audio_tokens: 4,
            ..Default::default()
        };
        expect_eq!(
            later.saturating_sub(earlier),
            RealtimeUsage {
                output_audio_tokens: 6,
                ..Default::default()
            }
        );
    }

    #[gtest]
    fn realtime_usage_add_accumulates() {
        let mut total = RealtimeUsage::default();
        total.add(RealtimeUsage {
            input_audio_tokens: 3,
            audio_seconds: 3,
            ..Default::default()
        });
        total.add(RealtimeUsage {
            input_audio_tokens: 4,
            audio_seconds: 2,
            audio_video_seconds: 1,
            reasoning_tokens: 1,
            ..Default::default()
        });
        expect_eq!(total.audio_seconds, 5);
        expect_eq!(total.audio_video_seconds, 1);
        expect_eq!(total.input_tokens(), 7);
        expect_eq!(total.output_tokens(), 1);
    }

    #[gtest]
    fn realtime_usage_serializes_to_flat_cost_pointers() {
        let usage = RealtimeUsage {
            input_audio_tokens: 61,
            output_audio_tokens: 176,
            reasoning_tokens: 55,
            ..Default::default()
        };
        let json = serde_json::to_value(usage).expect("should serialize");
        expect_eq!(json["input_audio_tokens"], 61);
        expect_eq!(json["output_audio_tokens"], 176);
        expect_eq!(json["reasoning_tokens"], 55);
    }
}
