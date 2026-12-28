// Modified by Delta-AI under Apache 2.0
//! OpenAI Responses API (`POST /v1/responses`) types.
//!
//! This is an inbound adapter: we convert Responses `input` / `instructions`
//! into TensorZero chat inference and map the result back to a Responses
//! object. It is not an upstream pass-through.

use serde::{Deserialize, Serialize, de::Error as _};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use uuid::Uuid;

use rust_decimal::Decimal;
use tensorzero_types::Currency;

use crate::cache::CacheParamsOptions;
use crate::config::Namespace;
use crate::endpoints::inference::{InferenceCredentials, InferenceParams, InferenceResponse};
use crate::endpoints::openai_compatible::types::chat_completions::{
    ExtraContentBlock, JsonSchemaInfo, OpenAICompatibleAssistantMessage, OpenAICompatibleMessage,
    OpenAICompatibleParams, OpenAICompatibleResponseFormat, OpenAICompatibleStreamOptions,
    OpenAICompatibleSystemMessage, OpenAICompatibleUserMessage, has_base64_pictures,
    process_chat_content,
};
use crate::endpoints::openai_compatible::types::tool::{
    ChatCompletionToolChoiceOption, OpenAICompatibleFunctionCall, OpenAICompatibleFunctionTool,
    OpenAICompatibleTool, OpenAICompatibleToolCall, OpenAICompatibleToolMessage,
};
use crate::endpoints::openai_compatible::types::usage::OpenAICompatibleUsage;
use crate::error::{Error, ErrorDetails};
use crate::inference::types::chat_completion_inference_params::ServiceTier;
use crate::inference::types::current_timestamp;
use crate::inference::types::{Thought, ThoughtSummaryBlock, Usage};
use crate::tool::OpenAICustomTool;
use tensorzero_inference_types::PromptCacheBreakpoint;

/// Tool definition accepted by the OpenAI Responses API adapter.
///
/// The Responses API uses a flat tool shape
/// (`{"type": "function", "name": ..., "description": ..., "parameters": ..., "strict": ...}`),
/// unlike chat completions which wraps the definition in a `function` object. Both shapes are
/// accepted here so callers of either API style work against `/openai/v1/responses`.
#[derive(Clone, Debug, PartialEq)]
pub enum OpenAICompatibleResponsesTool {
    Flat(OpenAICompatibleResponsesFlatTool),
    Chat(OpenAICompatibleTool),
}

/// Flat Responses-API tool shape, tagged on `type`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAICompatibleResponsesFlatTool {
    Function(OpenAICompatibleResponsesFunctionTool),
    Custom(OpenAICustomTool),
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct OpenAICompatibleResponsesFunctionTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

impl<'de> Deserialize<'de> for OpenAICompatibleResponsesTool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        // The chat-completions shape wraps the definition under `function` / `custom`;
        // the Responses-API shape is flat. Pick the parser based on which is present.
        if value.get("function").is_some() || value.get("custom").is_some() {
            let tool: OpenAICompatibleTool =
                serde_json::from_value(value).map_err(D::Error::custom)?;
            Ok(OpenAICompatibleResponsesTool::Chat(tool))
        } else {
            let tool: OpenAICompatibleResponsesFlatTool =
                serde_json::from_value(value).map_err(D::Error::custom)?;
            Ok(OpenAICompatibleResponsesTool::Flat(tool))
        }
    }
}

impl From<OpenAICompatibleResponsesTool> for OpenAICompatibleTool {
    fn from(tool: OpenAICompatibleResponsesTool) -> Self {
        match tool {
            OpenAICompatibleResponsesTool::Chat(tool) => tool,
            OpenAICompatibleResponsesTool::Flat(OpenAICompatibleResponsesFlatTool::Function(
                function,
            )) => OpenAICompatibleTool::Function {
                function: OpenAICompatibleFunctionTool {
                    name: function.name,
                    description: function.description,
                    parameters: function.parameters.unwrap_or(Value::Null),
                    strict: function.strict.unwrap_or(false),
                },
            },
            OpenAICompatibleResponsesTool::Flat(OpenAICompatibleResponsesFlatTool::Custom(
                custom,
            )) => OpenAICompatibleTool::Custom { custom },
        }
    }
}

/// `text` config accepted by the OpenAI Responses API adapter.
///
/// The Responses API nests the structured-output format under `text.format`
/// (flat shape) and the output verbosity under `text.verbosity`, unlike chat
/// completions which uses a top-level `response_format` with a nested
/// `json_schema` object.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct OpenAICompatibleResponsesText {
    #[serde(default)]
    pub format: Option<OpenAICompatibleResponsesTextFormat>,
    #[serde(default)]
    pub verbosity: Option<String>,
}

/// Flat Responses-API text format shape, tagged on `type`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAICompatibleResponsesTextFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        schema: Option<Value>,
        #[serde(default)]
        strict: Option<bool>,
    },
}

impl From<OpenAICompatibleResponsesTextFormat> for OpenAICompatibleResponseFormat {
    fn from(format: OpenAICompatibleResponsesTextFormat) -> Self {
        match format {
            OpenAICompatibleResponsesTextFormat::Text => OpenAICompatibleResponseFormat::Text,
            OpenAICompatibleResponsesTextFormat::JsonObject => {
                OpenAICompatibleResponseFormat::JsonObject
            }
            OpenAICompatibleResponsesTextFormat::JsonSchema {
                name,
                description,
                schema,
                strict,
            } => OpenAICompatibleResponseFormat::JsonSchema {
                json_schema: JsonSchemaInfo {
                    name,
                    description,
                    schema,
                    strict: strict.unwrap_or(false),
                },
            },
        }
    }
}

/// `reasoning` config accepted by the OpenAI Responses API adapter.
/// Keys other than `effort` (e.g. `summary`) are ignored.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct OpenAICompatibleResponsesReasoning {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OpenAICompatibleResponsesParams {
    pub model: String,
    #[serde(default)]
    pub request_metadata: Value,
    pub input: Value,
    pub instructions: Option<String>,
    pub stream: Option<bool>,
    pub temperature: Option<f32>,
    pub max_output_tokens: Option<u32>,
    pub max_tokens: Option<u32>,
    pub top_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u32>,
    pub tools: Option<Vec<OpenAICompatibleResponsesTool>>,
    pub tool_choice: Option<ChatCompletionToolChoiceOption>,
    pub parallel_tool_calls: Option<bool>,
    pub stream_options: Option<OpenAICompatibleStreamOptions>,
    pub text: Option<OpenAICompatibleResponsesText>,
    pub reasoning: Option<OpenAICompatibleResponsesReasoning>,
    pub service_tier: Option<ServiceTier>,
    /// Accepted for Codex-style clients and intentionally ignored (see the
    /// matching fields on `OpenAICompatibleParams` for rationale).
    #[serde(default)]
    pub store: Option<bool>,
    /// Accepted for Codex-style clients and intentionally ignored (see the
    /// matching fields on `OpenAICompatibleParams` for rationale).
    #[serde(default)]
    pub include: Option<Vec<String>>,
    #[serde(rename = "tensorzero::dryrun")]
    pub tensorzero_dryrun: Option<bool>,
    #[serde(rename = "tensorzero::episode_id")]
    pub tensorzero_episode_id: Option<Uuid>,
    #[serde(rename = "tensorzero::namespace")]
    pub tensorzero_namespace: Option<Namespace>,
    #[serde(rename = "tensorzero::cache_options")]
    pub tensorzero_cache_options: Option<CacheParamsOptions>,
    #[serde(default, rename = "tensorzero::credentials")]
    pub tensorzero_credentials: InferenceCredentials,
    #[serde(default, rename = "tensorzero::params")]
    pub tensorzero_params: Option<InferenceParams>,
    #[serde(default, rename = "tensorzero::include_raw_usage")]
    pub tensorzero_include_raw_usage: bool,
    #[serde(default, rename = "tensorzero::include_original_response")]
    pub tensorzero_include_original_response: bool,
    #[serde(default, rename = "tensorzero::include_raw_response")]
    pub tensorzero_include_raw_response: bool,
    #[serde(flatten)]
    pub unknown_fields: HashMap<String, Value>,
}

impl OpenAICompatibleResponsesParams {
    pub fn into_chat_params(self) -> Result<OpenAICompatibleParams, Error> {
        let prompt_cache_breakpoints = prompt_cache_breakpoints(&self.input);
        let messages = responses_input_to_messages(self.input, self.instructions)?;
        let max_tokens = match (self.max_output_tokens, self.max_tokens) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let (response_format, verbosity) = match self.text {
            Some(text) => (text.format.map(Into::into), text.verbosity),
            None => (None, None),
        };
        let reasoning_effort = self.reasoning.and_then(|reasoning| reasoning.effort);
        Ok(OpenAICompatibleParams {
            messages,
            model: self.model,
            request_metadata: self.request_metadata,
            frequency_penalty: self.frequency_penalty,
            max_tokens,
            presence_penalty: self.presence_penalty,
            response_format,
            seed: self.seed,
            stream: self.stream,
            stream_options: self.stream_options,
            temperature: self.temperature,
            top_p: self.top_p,
            tools: self
                .tools
                .map(|tools| tools.into_iter().map(Into::into).collect()),
            tool_choice: self.tool_choice,
            parallel_tool_calls: self.parallel_tool_calls,
            reasoning_effort,
            service_tier: self.service_tier,
            verbosity,
            tensorzero_dryrun: self.tensorzero_dryrun,
            tensorzero_episode_id: self.tensorzero_episode_id,
            tensorzero_namespace: self.tensorzero_namespace,
            tensorzero_cache_options: self.tensorzero_cache_options,
            tensorzero_credentials: self.tensorzero_credentials,
            tensorzero_params: self.tensorzero_params,
            tensorzero_include_raw_usage: self.tensorzero_include_raw_usage,
            tensorzero_include_original_response: self.tensorzero_include_original_response,
            tensorzero_include_raw_response: self.tensorzero_include_raw_response,
            unknown_fields: self.unknown_fields,
            prompt_cache_breakpoints,
            ..Default::default()
        })
    }
}

/// Collects the user text parts that carry `prompt_cache_breakpoint`, so a
/// provider that supports the mark can put it back on the same text. Marks on
/// system, developer and assistant content are not kept.
fn prompt_cache_breakpoints(input: &Value) -> Vec<PromptCacheBreakpoint> {
    let Value::Array(items) = input else {
        return Vec::new();
    };
    items
        .iter()
        .filter(|item| {
            !matches!(
                item.get("role").and_then(Value::as_str),
                Some("system" | "developer" | "assistant")
            )
        })
        .filter_map(|item| item.get("content")?.as_array())
        .flatten()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("input_text"))
        .filter_map(|part| {
            Some(PromptCacheBreakpoint {
                text: part.get("text")?.as_str()?.to_string(),
                breakpoint: part.get("prompt_cache_breakpoint")?.clone(),
            })
        })
        .collect()
}

pub fn responses_input_to_messages(
    input: Value,
    instructions: Option<String>,
) -> Result<Vec<OpenAICompatibleMessage>, Error> {
    let mut messages = Vec::new();
    if let Some(instructions) = instructions.filter(|value| !value.is_empty()) {
        messages.push(OpenAICompatibleMessage::System(
            OpenAICompatibleSystemMessage {
                content: Value::String(instructions),
            },
        ));
    }
    match input {
        Value::String(text) => {
            messages.push(user_message(Value::String(text)));
        }
        Value::Array(items) => {
            // Correlate calls and outputs by call_id before parsing, so that
            // dropping an invalid `function_call` (empty `name`) also drops its
            // now-orphaned output instead of leaving it to fail later with
            // `tool call id not found` (chat-completions conversion) or a
            // provider-side rejection. Call ids that keep at least one named
            // call survive; duplicate outputs for the same call keep only the
            // last occurrence (agent loops record synchronous tool errors
            // before the real async result, so last-wins keeps the result).
            let mut named_call_ids: HashSet<String> = HashSet::new();
            let mut last_output_index: HashMap<String, usize> = HashMap::new();
            for (index, item) in items.iter().enumerate() {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                match obj.get("type").and_then(Value::as_str).unwrap_or("") {
                    "function_call" => {
                        let Some(call_id) = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(Value::as_str)
                        else {
                            continue;
                        };
                        let name = obj.get("name").and_then(Value::as_str).unwrap_or("");
                        if !name.is_empty() {
                            named_call_ids.insert(call_id.to_string());
                        }
                    }
                    "function_call_output" => {
                        if let Some(call_id) = obj.get("call_id").and_then(Value::as_str) {
                            last_output_index.insert(call_id.to_string(), index);
                        }
                    }
                    _ => {}
                }
            }
            for (index, item) in items.into_iter().enumerate() {
                if let Some(obj) = item.as_object()
                    && obj.get("type").and_then(Value::as_str) == Some("function_call_output")
                    && let Some(call_id) = obj.get("call_id").and_then(Value::as_str)
                {
                    if !named_call_ids.contains(call_id) {
                        tracing::warn!(
                            call_id,
                            "Dropping orphaned `function_call_output` input item: its call has no valid named `function_call` (dropped as invalid)"
                        );
                        continue;
                    }
                    if last_output_index.get(call_id) != Some(&index) {
                        tracing::warn!(
                            call_id,
                            "Dropping duplicate `function_call_output` input item: keeping only the last output per call_id"
                        );
                        continue;
                    }
                }
                if let Some(message) = parse_responses_input_item(item)? {
                    messages.push(message);
                }
            }
        }
        other => {
            return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
                message: format!(
                    "`input` must be a string or array, got {}",
                    value_kind(&other)
                ),
            }));
        }
    }
    if messages.is_empty() {
        return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: "`input` must not be empty".to_string(),
        }));
    }
    Ok(messages)
}

fn parse_responses_input_item(item: Value) -> Result<Option<OpenAICompatibleMessage>, Error> {
    if let Some(text) = item.as_str() {
        return Ok(Some(user_message(Value::String(text.to_string()))));
    }
    let obj = item.as_object().ok_or_else(|| {
        Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: "`input` array items must be strings or objects".to_string(),
        })
    })?;

    // Role-less Responses items (tool round-trips, replayed reasoning, references).
    // These used to fall through to the role match below and become empty user
    // messages, silently discarding tool calls and results from agent loops.
    match obj.get("type").and_then(Value::as_str).unwrap_or("") {
        "function_call" => return parse_responses_function_call(obj),
        "function_call_output" => {
            return Ok(Some(parse_responses_function_call_output(obj)?));
        }
        "reasoning" => return Ok(Some(parse_responses_reasoning(obj))),
        "item_reference" => {
            return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
                message: "`item_reference` input items point at server-side state that this gateway does not keep. Re-send the full item contents instead (OpenAI clients: set `store: false` so items are inlined)".to_string(),
            }));
        }
        _ => {}
    }

    let role = obj
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("user")
        .to_string();
    let content = normalize_responses_content(obj.get("content").cloned().unwrap_or(Value::Null));
    match role.as_str() {
        "system" | "developer" => Ok(Some(OpenAICompatibleMessage::System(
            OpenAICompatibleSystemMessage { content },
        ))),
        "assistant" => Ok(Some(OpenAICompatibleMessage::Assistant(
            OpenAICompatibleAssistantMessage {
                content: Some(content),
                tool_calls: None,
                reasoning_content: None,
                tensorzero_extra_content: None,
            },
        ))),
        _ => Ok(Some(user_message(content))),
    }
}

/// `{"type": "function_call", "call_id": ..., "name": ..., "arguments": ...}` —
/// an assistant tool call from a previous turn.
///
/// Items with a missing or empty `name` are dropped (with a warning) instead
/// of forwarded: no OpenAI-compatible Responses provider accepts them —
/// Volcengine Ark answers `400 MissingParameter: input.name` — so replaying
/// one poisons every subsequent agent-loop step of that conversation. This
/// also heals histories that were already poisoned before the gateway stopped
/// synthesizing such items.
fn parse_responses_function_call(
    obj: &serde_json::Map<String, Value>,
) -> Result<Option<OpenAICompatibleMessage>, Error> {
    let call_id = obj
        .get("call_id")
        .or_else(|| obj.get("id"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
                message: "`function_call` input item is missing `call_id`".to_string(),
            })
        })?;
    let Some(name) = obj.get("name").and_then(Value::as_str) else {
        tracing::warn!(
            call_id,
            "Dropping replayed `function_call` input item with missing `name`; forwarding it would be rejected by Responses providers"
        );
        return Ok(None);
    };
    if name.is_empty() {
        tracing::warn!(
            call_id,
            "Dropping replayed `function_call` input item with empty `name`; forwarding it would be rejected by Responses providers"
        );
        return Ok(None);
    }
    let arguments = obj.get("arguments").and_then(Value::as_str).unwrap_or("{}");
    Ok(Some(OpenAICompatibleMessage::Assistant(
        OpenAICompatibleAssistantMessage {
            content: None,
            tool_calls: Some(vec![OpenAICompatibleToolCall {
                id: call_id.to_string(),
                r#type: "function".to_string(),
                function: OpenAICompatibleFunctionCall {
                    name: name.to_string(),
                    arguments: arguments.to_string(),
                },
            }]),
            reasoning_content: None,
            tensorzero_extra_content: None,
        },
    )))
}

/// `{"type": "function_call_output", "call_id": ..., "output": ...}` — a tool
/// result. The chat-completions layer coalesces consecutive `Tool` messages
/// into one user message and resolves the tool name from the matching
/// `function_call` item, so callers must send the call before its output.
fn parse_responses_function_call_output(
    obj: &serde_json::Map<String, Value>,
) -> Result<OpenAICompatibleMessage, Error> {
    let call_id = obj.get("call_id").and_then(Value::as_str).ok_or_else(|| {
        Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: "`function_call_output` input item is missing `call_id`".to_string(),
        })
    })?;
    let output = obj.get("output").cloned().unwrap_or(Value::Null);
    let normalized = normalize_responses_content(output.clone());
    Ok(OpenAICompatibleMessage::Tool(OpenAICompatibleToolMessage {
        content: Some(if has_base64_pictures(&normalized) {
            normalized
        } else {
            output
        }),
        tool_call_id: call_id.to_string(),
    }))
}

/// `{"type": "reasoning", "content": [...], "encrypted_content": ..., "summary": [...]}` —
/// replayed reasoning from a previous turn. Preserved as a `Thought` block so
/// providers that accept reasoning items receive it back verbatim: the
/// reasoning text in `content` goes to `thought.text`, the encrypted payload
/// to `thought.signature`. DeepSeek's thinking mode requires the text — an
/// encrypted-only replay is rejected whenever the request also carries tool
/// call items.
fn parse_responses_reasoning(obj: &serde_json::Map<String, Value>) -> OpenAICompatibleMessage {
    let text = obj
        .get("content")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        })
        .filter(|text| !text.is_empty());
    let summary = obj.get("summary").and_then(Value::as_array).map(|parts| {
        parts
            .iter()
            .filter_map(|part| {
                part.get("text").and_then(Value::as_str).map(|text| {
                    ThoughtSummaryBlock::SummaryText {
                        text: text.to_string(),
                    }
                })
            })
            .collect::<Vec<_>>()
    });
    let thought = Thought {
        text,
        signature: obj
            .get("encrypted_content")
            .and_then(Value::as_str)
            .map(str::to_string),
        summary,
        provider_type: None,
        extra_data: None,
    };
    OpenAICompatibleMessage::Assistant(OpenAICompatibleAssistantMessage {
        content: None,
        tool_calls: None,
        reasoning_content: None,
        tensorzero_extra_content: Some(vec![ExtraContentBlock::Thought {
            insert_index: None,
            thought,
        }]),
    })
}

fn normalize_responses_content(content: Value) -> Value {
    match content {
        Value::Null => Value::String(String::new()),
        Value::Array(parts) => {
            let converted = parts
                .into_iter()
                .map(|part| {
                    let part_type = part.get("type").and_then(Value::as_str).unwrap_or("");
                    if part_type == "input_text" || part_type == "output_text" {
                        json!({
                            "type": "text",
                            "text": part.get("text").cloned().unwrap_or(Value::String(String::new())),
                        })
                    } else if part_type == "input_image" {
                        // The OpenAI Responses spelling carries the image as a
                        // bare `image_url` string (an https or data URL) with an
                        // optional sibling `detail`. The content-block parser
                        // only knows the chat-completions spelling, where
                        // `image_url` is an object — rewrite one into the other.
                        // An object `image_url` is already in parser vocabulary
                        // and passes through untouched, as does anything
                        // malformed (the parser reports it).
                        match part.get("image_url") {
                            Some(Value::String(url)) => {
                                let mut image_url = json!({ "url": url });
                                if let Some(detail) = part.get("detail") {
                                    image_url["detail"] = detail.clone();
                                }
                                json!({ "type": "image_url", "image_url": image_url })
                            }
                            _ => part,
                        }
                    } else {
                        part
                    }
                })
                .collect();
            Value::Array(converted)
        }
        other => other,
    }
}

fn user_message(content: Value) -> OpenAICompatibleMessage {
    OpenAICompatibleMessage::User(OpenAICompatibleUserMessage { content })
}

fn value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct OpenAICompatibleResponsesInputTokensDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct OpenAICompatibleResponsesUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens_details: Option<OpenAICompatibleResponsesInputTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensorzero_provider_cache_write_input_tokens: Option<u32>,
    #[serde(with = "rust_decimal::serde::float_option")]
    pub tensorzero_cost: Option<Decimal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensorzero_currency: Option<Currency>,
    /// Per-currency totals keyed by ISO 4217 code, filled from a `Usage` that
    /// carries a figure. A `Usage` already summed across currencies carries none
    /// and leaves the map empty; the split survives only where priced calls are
    /// summed one by one (`OpenAICompatibleUsage::sum_usage_strict`).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub tensorzero_costs: BTreeMap<String, f64>,
}

impl From<Usage> for OpenAICompatibleResponsesUsage {
    fn from(usage: Usage) -> Self {
        let chat = OpenAICompatibleUsage::from(usage);
        Self {
            input_tokens: chat.prompt_tokens,
            output_tokens: chat.completion_tokens,
            total_tokens: chat.total_tokens,
            input_tokens_details: chat.prompt_tokens_details.map(|details| {
                OpenAICompatibleResponsesInputTokensDetails {
                    cached_tokens: details.cached_tokens,
                }
            }),
            tensorzero_provider_cache_write_input_tokens: chat
                .tensorzero_provider_cache_write_input_tokens,
            tensorzero_cost: chat.tensorzero_cost,
            tensorzero_currency: chat.tensorzero_currency,
            tensorzero_costs: chat.tensorzero_costs,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct OpenAICompatibleResponsesResponse {
    pub id: String,
    pub object: String,
    pub created_at: u64,
    pub status: String,
    pub model: String,
    pub output: Vec<Value>,
    pub usage: OpenAICompatibleResponsesUsage,
}

impl From<(InferenceResponse, String)> for OpenAICompatibleResponsesResponse {
    fn from((inference_response, response_model_prefix): (InferenceResponse, String)) -> Self {
        match inference_response {
            InferenceResponse::Chat(response) => {
                let (content, tool_calls, extra) = process_chat_content(response.content);
                let model = format!("{response_model_prefix}{}", response.variant_name);
                let usage = OpenAICompatibleResponsesUsage::from(response.usage);
                OpenAICompatibleResponsesResponse {
                    id: format!("resp_{}", response.inference_id),
                    object: "response".to_string(),
                    created_at: current_timestamp(),
                    status: "completed".to_string(),
                    model,
                    output: responses_output_items(
                        &format!("msg_{}", response.inference_id),
                        content.as_deref(),
                        &tool_calls,
                        &extra,
                    ),
                    usage,
                }
            }
            InferenceResponse::Json(response) => {
                let model = format!("{response_model_prefix}{}", response.variant_name);
                let usage = OpenAICompatibleResponsesUsage::from(response.usage);
                OpenAICompatibleResponsesResponse {
                    id: format!("resp_{}", response.inference_id),
                    object: "response".to_string(),
                    created_at: current_timestamp(),
                    status: "completed".to_string(),
                    model,
                    output: responses_output_items(
                        &format!("msg_{}", response.inference_id),
                        response.output.raw.as_deref(),
                        &[],
                        &[],
                    ),
                    usage,
                }
            }
        }
    }
}

pub fn responses_output_items(
    message_id: &str,
    text: Option<&str>,
    tool_calls: &[OpenAICompatibleToolCall],
    extra_content: &[ExtraContentBlock],
) -> Vec<Value> {
    let mut output = Vec::new();
    // Thought blocks become reasoning output items so non-streaming clients can
    // replay them on the next agent-loop step: the `encrypted_content`
    // (signature) is what lets e.g. the Vercel AI SDK reconstruct a reasoning
    // part, and DeepSeek rejects tool-call replays without reasoning.
    for (index, block) in extra_content.iter().enumerate() {
        let ExtraContentBlock::Thought { thought, .. } = block else {
            continue;
        };
        let summary_from_blocks = thought.summary.as_ref().map(|summary| {
            summary
                .iter()
                .map(|block| match block {
                    ThoughtSummaryBlock::SummaryText { text } => text.as_str(),
                })
                .collect::<Vec<_>>()
                .join("")
        });
        let summary_text = summary_from_blocks
            .clone()
            .filter(|text| !text.is_empty())
            .or_else(|| thought.text.clone())
            .unwrap_or_default();
        // Prefer the full reasoning text. Clients such as pi-ai replay this
        // item unchanged; DeepSeek rejects the next tool-call turn unless
        // `content` carries `reasoning_text`, so a summary-only item is not
        // enough. Fall back to the summary text when that is all we have.
        let reasoning_text = thought
            .text
            .clone()
            .filter(|text| !text.is_empty())
            .or_else(|| summary_from_blocks.filter(|text| !text.is_empty()));
        let mut reasoning = json!({
            "id": format!("rs_{message_id}_{index}"),
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": summary_text}],
        });
        if let Some(object) = reasoning.as_object_mut() {
            if let Some(reasoning_text) = reasoning_text {
                object.insert(
                    "content".to_string(),
                    json!([{"type": "reasoning_text", "text": reasoning_text}]),
                );
            }
            if let Some(signature) = &thought.signature {
                object.insert("encrypted_content".to_string(), json!(signature));
            }
        }
        output.push(reasoning);
    }
    if let Some(text) = text.filter(|value| !value.is_empty()) {
        output.push(json!({
            "id": message_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }));
    }
    for tool_call in tool_calls {
        output.push(json!({
            "type": "function_call",
            "id": tool_call.id,
            "call_id": tool_call.id,
            "name": tool_call.function.name,
            "arguments": tool_call.function.arguments,
            "status": "completed",
        }));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ObjectStoreInfo;
    use crate::endpoints::inference::ChatInferenceResponse;
    use crate::endpoints::openai_compatible::types::chat_completions::openai_messages_to_input;
    use crate::http::TensorzeroHttpClient;
    use crate::inference::types::resolved_input::LazyResolvedInputMessageContent;
    use crate::inference::types::storage::StorageKind;
    use crate::inference::types::{
        FetchContext, File, InputMessageContent, InputMessageExt, StoredInputMessageContent,
    };
    use crate::tool::ToolResult;
    use googletest::prelude::*;
    use googletest_matchers::matches_json_literal;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use std::sync::Arc;

    #[test]
    fn test_string_input_with_instructions() {
        let messages =
            responses_input_to_messages(json!("Hello"), Some("You are helpful".into())).unwrap();
        assert_eq!(messages.len(), 2);
        match &messages[0] {
            OpenAICompatibleMessage::System(msg) => {
                assert_eq!(msg.content, Value::String("You are helpful".into()));
            }
            _ => panic!("expected system"),
        }
        match &messages[1] {
            OpenAICompatibleMessage::User(msg) => {
                assert_eq!(msg.content, Value::String("Hello".into()));
            }
            _ => panic!("expected user"),
        }
    }

    #[test]
    fn test_message_array_with_input_text_parts() {
        let messages = responses_input_to_messages(
            json!([
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hi"}]
                }
            ]),
            None,
        )
        .unwrap();
        match &messages[0] {
            OpenAICompatibleMessage::User(msg) => {
                assert_eq!(msg.content, json!([{"type": "text", "text": "Hi"}]));
            }
            _ => panic!("expected user"),
        }
    }

    #[gtest]
    fn test_prompt_cache_breakpoints_are_collected_and_text_stays_text() {
        let body = json!({
            "model": "gpt-5",
            "input": [
                {
                    "type": "message",
                    "role": "system",
                    "content": [{
                        "type": "input_text",
                        "text": "System prompt",
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    }]
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Stable context",
                            "prompt_cache_breakpoint": {"mode": "explicit"}
                        },
                        {"type": "input_text", "text": "This turn's question"}
                    ]
                }
            ]
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("body should deserialize");
        let chat_params = params
            .into_chat_params()
            .expect("into_chat_params should succeed");

        expect_that!(
            chat_params.prompt_cache_breakpoints,
            elements_are![eq(&PromptCacheBreakpoint {
                text: "Stable context".to_string(),
                breakpoint: json!({"mode": "explicit"}),
            })]
        );
        // The marked part is still ordinary text, so providers that know nothing
        // about the mark send it like any other text.
        let OpenAICompatibleMessage::User(user) = &chat_params.messages[1] else {
            panic!("expected the second message to be the user message");
        };
        expect_that!(
            user.content,
            eq(&json!([
                {"type": "text", "text": "Stable context"},
                {"type": "text", "text": "This turn's question"}
            ]))
        );
    }

    #[test]
    fn test_input_image_string_url_becomes_image_url_block() {
        // The OpenAI Responses spelling: `image_url` is a bare string with an
        // optional sibling `detail`. Must land in parser vocabulary as the
        // chat-completions object spelling before the content-block parse.
        let messages = responses_input_to_messages(
            json!([
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is in this image?"},
                        {"type": "input_image", "image_url": "https://example.com/cat.png", "detail": "low"}
                    ]
                }
            ]),
            None,
        )
        .unwrap();
        match &messages[0] {
            OpenAICompatibleMessage::User(msg) => {
                assert_eq!(
                    msg.content,
                    json!([
                        {"type": "text", "text": "What is in this image?"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png", "detail": "low"}}
                    ])
                );
            }
            _ => panic!("expected user"),
        }
    }

    #[test]
    fn test_input_image_data_url_without_detail() {
        let messages = responses_input_to_messages(
            json!([
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="}
                    ]
                }
            ]),
            None,
        )
        .unwrap();
        match &messages[0] {
            OpenAICompatibleMessage::User(msg) => {
                assert_eq!(
                    msg.content,
                    json!([
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
                    ])
                );
            }
            _ => panic!("expected user"),
        }
    }

    #[test]
    fn test_input_image_object_url_passes_through() {
        // An object `image_url` is already the chat-completions spelling —
        // the rewrite must leave it untouched.
        let messages = responses_input_to_messages(
            json!([
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": {"url": "https://example.com/cat.png", "detail": "high"}}
                    ]
                }
            ]),
            None,
        )
        .unwrap();
        match &messages[0] {
            OpenAICompatibleMessage::User(msg) => {
                assert_eq!(
                    msg.content,
                    json!([
                        {"type": "input_image", "image_url": {"url": "https://example.com/cat.png", "detail": "high"}}
                    ])
                );
            }
            _ => panic!("expected user"),
        }
    }

    #[test]
    fn test_empty_input_errors() {
        let err = responses_input_to_messages(json!([]), None).unwrap_err();
        assert!(err.to_string().contains("`input` must not be empty"));
    }

    #[gtest]
    fn test_function_call_and_output_items_round_trip() {
        // Regression test: role-less `function_call` / `function_call_output`
        // items used to be degraded to empty user messages, so providers never
        // saw the tool calls or results of previous agent-loop steps.
        let messages = responses_input_to_messages(
            json!([
                {"type": "message", "role": "user", "content": "What happened today?"},
                {"type": "function_call", "call_id": "call_00", "name": "memoryUse", "arguments": "{\"q\":\"today\"}"},
                {"type": "function_call_output", "call_id": "call_00", "output": "[{\"memory\":\"...\"}]"},
            ]),
            None,
        )
        .expect("tool round-trip input should parse");

        assert_eq!(
            messages.len(),
            3,
            "expected user, assistant tool call, and tool result messages"
        );
        let OpenAICompatibleMessage::Assistant(assistant) = &messages[1] else {
            panic!("function_call item must map to an assistant message");
        };
        assert!(assistant.content.is_none());
        let tool_calls = assistant.tool_calls.as_deref().unwrap_or_default();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "call_00");
        assert_eq!(tool_calls[0].function.name, "memoryUse");
        assert_eq!(tool_calls[0].function.arguments, "{\"q\":\"today\"}");

        // The tool result lands in a `Tool` message the chat-completions layer
        // coalesces into a user ToolResult block.
        let messages = responses_input_to_messages(
            json!([
                {"type": "function_call", "call_id": "call_00", "name": "memoryUse", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_00", "output": "result text"},
            ]),
            None,
        )
        .expect("tool result input should parse");
        let Some(OpenAICompatibleMessage::Tool(tool_message)) = messages.last() else {
            panic!("function_call_output item must map to a tool message");
        };
        assert_eq!(tool_message.tool_call_id, "call_00");
        assert_eq!(tool_message.content, Some(json!("result text")));
    }

    #[gtest]
    #[tokio::test]
    async fn test_picture_in_function_call_output_is_kept_as_a_file() {
        let messages = responses_input_to_messages(
            json!([
                {"type": "function_call", "call_id": "call_00", "name": "imageView", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_00", "output": [
                    {"type": "input_text", "text": "before"},
                    {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="},
                    {"type": "input_text", "text": "after"}
                ]},
            ]),
            None,
        )
        .expect("tool result input should parse");
        let mut input = openai_messages_to_input(messages).expect("messages should convert");

        let store = Arc::new(InMemory::new());
        let object_store_info = Some(ObjectStoreInfo {
            object_store: Some(store.clone()),
            kind: StorageKind::Filesystem {
                path: "unused".to_string(),
            },
        });
        let client = TensorzeroHttpClient::new_testing().expect("client should build");
        let lazy = input
            .messages
            .remove(1)
            .into_lazy_resolved_input_message(&FetchContext {
                client: &client,
                object_store_info: &object_store_info,
            })
            .expect("the picture should resolve");
        let LazyResolvedInputMessageContent::ToolResult(tool_result) = &lazy.content[0] else {
            panic!("expected a tool result");
        };
        expect_that!(tool_result.result, eq("before\nafter"));
        // The storage path has a content hash, so compare the parts without it.
        let mut parts = serde_json::to_value(&tool_result.parts).expect("parts should serialize");
        parts[1]
            .as_object_mut()
            .expect("a part should be an object")
            .remove("storage_path");
        expect_that!(
            parts,
            matches_json_literal!([
                {"type": "text", "text": "before"},
                {
                    "type": "file",
                    "file_type": "object_storage",
                    "source_url": null,
                    "mime_type": "image/png",
                    "data": "aGVsbG8="
                },
                {"type": "text", "text": "after"}
            ])
        );

        // The picture goes to the object store, and the database only gets a pointer to it.
        let stored = lazy
            .into_stored_input_message(&object_store_info)
            .await
            .expect("the tool result should be stored");
        let StoredInputMessageContent::ToolResult(tool_result) = &stored.content[0] else {
            panic!("expected a stored tool result");
        };
        let Some(File::ObjectStoragePointer(pointer)) = tool_result.files().next() else {
            panic!("expected a pointer to the picture");
        };
        let saved = store
            .get(&pointer.storage_path.path)
            .await
            .expect("the picture should be in the object store")
            .bytes()
            .await
            .expect("the picture should be readable");
        expect_that!(saved.as_ref(), eq(b"hello".as_slice()));
    }

    #[gtest]
    fn test_text_only_function_call_output_array_is_unchanged() {
        let output = json!([{"type": "input_text", "text": "hi"}]);
        let messages = responses_input_to_messages(
            json!([
                {"type": "function_call", "call_id": "call_00", "name": "memoryUse", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_00", "output": output},
            ]),
            None,
        )
        .expect("tool result input should parse");
        let input = openai_messages_to_input(messages).expect("messages should convert");
        expect_that!(
            input.messages[1].content[0],
            eq(&InputMessageContent::ToolResult(ToolResult {
                id: "call_00".to_string(),
                name: "memoryUse".to_string(),
                result: output.to_string(),
                parts: vec![],
            }))
        );
    }

    #[gtest]
    fn test_empty_name_function_call_items_are_dropped() {
        // Regression test: a `function_call` item with an empty (or missing)
        // `name` is invalid for every OpenAI-compatible Responses provider —
        // Volcengine Ark rejects the whole request with
        // `400 MissingParameter: input.name`. Agent histories poisoned by a
        // duplicate name-less call (same call_id as the real call) must have
        // the broken item dropped while the named call and its outputs are
        // kept, so the conversation can continue instead of failing forever.
        let messages = responses_input_to_messages(
            json!([
                {"type": "message", "role": "user", "content": "What happened today?"},
                {"type": "function_call", "call_id": "call_00", "name": "sourceSearch", "arguments": "{\"q\":\"today\"}"},
                {"type": "function_call", "call_id": "call_00", "name": "", "arguments": "{}"},
                {"type": "function_call", "call_id": "call_01"},
                {"type": "function_call_output", "call_id": "call_00", "output": "[]"},
            ]),
            None,
        )
        .expect("poisoned replay input should parse");

        let tool_call_messages: Vec<&OpenAICompatibleToolCall> = messages
            .iter()
            .filter_map(|message| match message {
                OpenAICompatibleMessage::Assistant(assistant) => {
                    assistant.tool_calls.as_deref().map(|calls| &calls[0])
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            tool_call_messages.len(),
            1,
            "empty-name and name-less function_call items must be dropped"
        );
        assert_eq!(tool_call_messages[0].id, "call_00");
        assert_eq!(tool_call_messages[0].function.name, "sourceSearch");
        // The paired output survives.
        assert!(
            messages.iter().any(
                |message| matches!(message, OpenAICompatibleMessage::Tool(tool)
                    if tool.tool_call_id == "call_00")
            ),
            "function_call_output for the named call must survive"
        );
    }

    #[gtest]
    fn test_orphaned_function_call_output_is_dropped() {
        // When EVERY call for a call_id is invalid (empty/missing name), the
        // outputs must go too: an output without a surviving call used to fail
        // the later conversion with `tool call id not found` (still a 400),
        // defeating the self-healing purpose of dropping invalid calls.
        let messages = responses_input_to_messages(
            json!([
                {"type": "message", "role": "user", "content": "Hi"},
                {"type": "function_call", "call_id": "call_bad", "name": "", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_bad", "output": "error text"},
            ]),
            None,
        )
        .expect("input with only invalid calls should parse, not 400");

        assert_eq!(
            messages.len(),
            1,
            "only the user message survives; orphaned call and output are dropped"
        );
        assert!(matches!(messages[0], OpenAICompatibleMessage::User(_)));
    }

    #[gtest]
    fn test_duplicate_outputs_keep_last_for_named_call() {
        // The incident shape: a named call, its name-less duplicate, and TWO
        // outputs for the same call_id — the synchronous client error result
        // (recorded first) and the real tool result (recorded last). The
        // replay must keep the named call and only the last output, so the
        // stale error result stops polluting the conversation context.
        let messages = responses_input_to_messages(
            json!([
                {"type": "message", "role": "user", "content": "What happened today?"},
                {"type": "function_call", "call_id": "call_00", "name": "sourceSearch", "arguments": "{\"q\":\"today\"}"},
                {"type": "function_call", "call_id": "call_00", "name": "", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_00", "output": "\"AI_NoSuchToolError: Model tried to call unavailable tool ''\""},
                {"type": "function_call_output", "call_id": "call_00", "output": "{\"found_count\":2}"},
            ]),
            None,
        )
        .expect("poisoned duplicate-output history should parse");

        assert_eq!(
            messages.len(),
            3,
            "expected user message, one named call, one output"
        );
        let OpenAICompatibleMessage::Assistant(assistant) = &messages[1] else {
            panic!("named function_call must map to an assistant message");
        };
        let tool_calls = assistant.tool_calls.as_deref().unwrap_or_default();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "sourceSearch");

        let tool_outputs: Vec<&OpenAICompatibleToolMessage> = messages
            .iter()
            .filter_map(|message| match message {
                OpenAICompatibleMessage::Tool(tool) => Some(tool),
                _ => None,
            })
            .collect();
        assert_eq!(tool_outputs.len(), 1, "duplicate outputs keep only one");
        assert_eq!(tool_outputs[0].tool_call_id, "call_00");
        assert_eq!(
            tool_outputs[0].content,
            Some(json!("{\"found_count\":2}")),
            "the last (real) result wins over the stale client error"
        );
    }

    #[gtest]
    fn test_reasoning_item_maps_to_thought_block() {
        // Regression test: replayed `reasoning` items used to become empty user
        // messages. They must be preserved as a Thought block so providers that
        // accept reasoning items get the encrypted payload back verbatim.
        let messages = responses_input_to_messages(
            json!([
                {"type": "reasoning", "id": "rs_1", "content": [{"type": "reasoning_text", "text": "thinking step"}], "encrypted_content": "enc-payload", "summary": [{"type": "summary_text", "text": "thinking..."}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Answer"}]},
            ]),
            None,
        )
        .expect("reasoning replay input should parse");

        assert_eq!(
            messages.len(),
            2,
            "expected one reasoning and one assistant message"
        );
        let OpenAICompatibleMessage::Assistant(assistant) = &messages[0] else {
            panic!("reasoning item must map to an assistant message");
        };
        assert!(assistant.content.is_none());
        assert!(assistant.tool_calls.is_none());
        let extra = assistant
            .tensorzero_extra_content
            .as_deref()
            .unwrap_or_default();
        assert_eq!(extra.len(), 1);
        let ExtraContentBlock::Thought {
            insert_index,
            thought,
        } = &extra[0]
        else {
            panic!("reasoning item must map to a Thought extra content block");
        };
        assert!(insert_index.is_none());
        assert_eq!(thought.signature.as_deref(), Some("enc-payload"));
        assert_eq!(
            thought.text.as_deref(),
            Some("thinking step"),
            "reasoning_text content must be preserved for DeepSeek thinking-mode replay"
        );
        let summary = thought.summary.as_deref().unwrap_or_default();
        assert_eq!(summary.len(), 1);
        assert_eq!(
            summary[0],
            ThoughtSummaryBlock::SummaryText {
                text: "thinking...".to_string()
            }
        );
    }

    #[gtest]
    fn test_responses_output_items_emits_reasoning_with_encrypted_content() {
        // Non-streaming parity with the streaming fix: Thought blocks in the
        // inference content must surface as reasoning output items carrying
        // `encrypted_content` so clients can replay them on the next
        // agent-loop step (DeepSeek rejects tool-call replays without it).
        let items = responses_output_items(
            "msg_test",
            Some("answer"),
            &[],
            &[ExtraContentBlock::Thought {
                insert_index: None,
                thought: Thought {
                    text: Some("thinking step".to_string()),
                    signature: Some("enc-payload".to_string()),
                    summary: None,
                    provider_type: None,
                    extra_data: None,
                },
            }],
        );

        assert_eq!(items.len(), 2, "expected reasoning then message items");
        assert_eq!(
            items[0],
            json!({
                "id": "rs_msg_test_0",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "thinking step"}],
                "content": [{"type": "reasoning_text", "text": "thinking step"}],
                "encrypted_content": "enc-payload",
            })
        );
    }

    #[gtest]
    fn test_responses_output_items_emits_reasoning_text_from_summary() {
        // A Thought that only has a summary (the shape produced when a client
        // replays a summary-only reasoning item) must still leave
        // `content[].reasoning_text` on the wire. DeepSeek rejects the next
        // tool-call turn without it.
        let items = responses_output_items(
            "msg_test",
            None,
            &[],
            &[ExtraContentBlock::Thought {
                insert_index: None,
                thought: Thought {
                    text: None,
                    signature: Some("enc-payload".to_string()),
                    summary: Some(vec![
                        ThoughtSummaryBlock::SummaryText {
                            text: "plan ".to_string(),
                        },
                        ThoughtSummaryBlock::SummaryText {
                            text: "the call".to_string(),
                        },
                    ]),
                    provider_type: None,
                    extra_data: None,
                },
            }],
        );

        assert_eq!(items.len(), 1, "expected a reasoning item");
        assert_eq!(
            items[0],
            json!({
                "id": "rs_msg_test_0",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "plan the call"}],
                "content": [{"type": "reasoning_text", "text": "plan the call"}],
                "encrypted_content": "enc-payload",
            })
        );
    }

    #[gtest]
    fn test_item_reference_input_errors() {
        // Regression test: `item_reference` items point at server-side state the
        // gateway does not keep. They must fail fast instead of silently
        // degrading to empty user messages.
        let err = responses_input_to_messages(
            json!([
                {"type": "message", "role": "user", "content": "Hi"},
                {"type": "item_reference", "id": "msg_123"},
            ]),
            None,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("`item_reference` input items point at server-side state")
        );
    }

    #[gtest]
    fn test_flat_responses_function_tool_deserializes() {
        // Regression test: the OpenAI Responses API sends tools in a flat shape
        // (`{"type": "function", "name": ...}`), which previously failed with
        // `tools[0]: missing field 'function'`.
        let body = json!({
            "model": "gpt-5",
            "input": "What's the weather in Paris?",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                },
                "strict": true
            }],
            "tool_choice": "auto"
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("flat Responses tool body should deserialize");
        let tools = params.tools.as_deref().expect("tools should be present");
        let [tool] = tools else {
            panic!("expected exactly one tool, got {tools:?}");
        };
        let OpenAICompatibleResponsesTool::Flat(OpenAICompatibleResponsesFlatTool::Function(
            function,
        )) = tool
        else {
            panic!("expected flat function tool, got {tool:?}");
        };
        expect_that!(&function.name, eq("get_weather"));
        expect_that!(
            function.description.as_deref(),
            some(eq("Get the current weather"))
        );
        expect_that!(function.strict, some(eq(true)));
        expect_that!(
            function.parameters.as_ref(),
            some(eq(&json!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                },
                "required": ["location"]
            })))
        );

        let chat_params = params
            .into_chat_params()
            .expect("into_chat_params should succeed");
        let chat_tools = chat_params.tools.expect("chat params should carry tools");
        let [chat_tool] = chat_tools.as_slice() else {
            panic!("expected exactly one chat tool, got {chat_tools:?}");
        };
        let OpenAICompatibleTool::Function { function } = chat_tool else {
            panic!("expected chat function tool, got {chat_tool:?}");
        };
        expect_that!(&function.name, eq("get_weather"));
        expect_that!(function.strict, eq(true));
    }

    #[gtest]
    fn test_nested_chat_tool_shape_still_accepted() {
        let body = json!({
            "model": "gpt-5",
            "input": "What's the weather in Paris?",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object"}
                }
            }]
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("nested chat tool body should deserialize");
        let tools = params.tools.as_deref().expect("tools should be present");
        let [tool] = tools else {
            panic!("expected exactly one tool, got {tools:?}");
        };
        let OpenAICompatibleResponsesTool::Chat(OpenAICompatibleTool::Function { function }) = tool
        else {
            panic!("expected nested chat function tool, got {tool:?}");
        };
        expect_that!(&function.name, eq("get_weather"));
    }

    #[gtest]
    fn test_flat_responses_custom_tool_deserializes() {
        let tool: OpenAICompatibleResponsesTool = serde_json::from_value(json!({
            "type": "custom",
            "name": "code_exec",
            "description": "Executes code"
        }))
        .expect("flat custom tool should deserialize");
        let OpenAICompatibleResponsesTool::Flat(OpenAICompatibleResponsesFlatTool::Custom(custom)) =
            &tool
        else {
            panic!("expected flat custom tool, got {tool:?}");
        };
        expect_that!(&custom.name, eq("code_exec"));

        let chat_tool: OpenAICompatibleTool = tool.into();
        let OpenAICompatibleTool::Custom { custom } = &chat_tool else {
            panic!("expected chat custom tool, got {chat_tool:?}");
        };
        expect_that!(&custom.name, eq("code_exec"));
    }

    #[gtest]
    fn test_flat_function_tool_without_parameters_or_strict() {
        // `parameters` and `strict` are optional in the Responses API.
        let tool: OpenAICompatibleResponsesTool = serde_json::from_value(json!({
            "type": "function",
            "name": "noop"
        }))
        .expect("flat tool without parameters/strict should deserialize");
        let chat_tool: OpenAICompatibleTool = tool.into();
        let OpenAICompatibleTool::Function { function } = &chat_tool else {
            panic!("expected chat function tool, got {chat_tool:?}");
        };
        expect_that!(&function.name, eq("noop"));
        expect_that!(function.strict, eq(false));
    }

    #[gtest]
    fn test_text_format_json_schema_maps_to_nested_response_format() {
        let body = json!({
            "model": "gpt-5",
            "input": "Give me a city",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "city",
                    "description": "A city",
                    "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
                    "strict": true
                },
                "verbosity": "low"
            }
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("body with text.format should deserialize");
        // Declared fields must not leak into `unknown_fields` (regression: they
        // used to trigger "Ignoring unknown fields" warnings and get dropped).
        expect_that!(params.unknown_fields.contains_key("text"), eq(false));

        let chat_params = params
            .into_chat_params()
            .expect("into_chat_params should succeed");
        let Some(OpenAICompatibleResponseFormat::JsonSchema { json_schema }) =
            chat_params.response_format
        else {
            panic!(
                "expected nested json_schema response format, got {:?}",
                chat_params.response_format
            );
        };
        expect_that!(&json_schema.name, eq("city"));
        expect_that!(json_schema.description.as_deref(), some(eq("A city")));
        expect_that!(
            json_schema.schema.as_ref(),
            some(eq(
                &json!({"type": "object", "properties": {"name": {"type": "string"}}})
            ))
        );
        expect_that!(json_schema.strict, eq(true));
        expect_that!(chat_params.verbosity.as_deref(), some(eq("low")));
    }

    #[gtest]
    fn test_text_format_text_and_json_object_shapes() {
        for (format, expected) in [
            (
                json!({"type": "text"}),
                OpenAICompatibleResponseFormat::Text,
            ),
            (
                json!({"type": "json_object"}),
                OpenAICompatibleResponseFormat::JsonObject,
            ),
        ] {
            let body = json!({
                "model": "gpt-5",
                "input": "hi",
                "text": {"format": format}
            });
            let params: OpenAICompatibleResponsesParams =
                serde_json::from_value(body).expect("body should deserialize");
            let chat_params = params
                .into_chat_params()
                .expect("into_chat_params should succeed");
            expect_that!(chat_params.response_format, some(eq(&expected)));
        }
    }

    #[gtest]
    fn test_json_schema_format_defaults_strict_and_optional_fields() {
        let body = json!({
            "model": "gpt-5",
            "input": "hi",
            "text": {"format": {"type": "json_schema", "name": "bare"}}
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("body should deserialize");
        let chat_params = params
            .into_chat_params()
            .expect("into_chat_params should succeed");
        let Some(OpenAICompatibleResponseFormat::JsonSchema { json_schema }) =
            chat_params.response_format
        else {
            panic!("expected json_schema response format");
        };
        expect_that!(&json_schema.name, eq("bare"));
        expect_that!(json_schema.description, none());
        expect_that!(json_schema.schema, none());
        expect_that!(json_schema.strict, eq(false));
    }

    #[gtest]
    fn test_reasoning_effort_and_service_tier_passthrough() {
        let body = json!({
            "model": "gpt-5",
            "input": "hi",
            "reasoning": {"effort": "high", "summary": "auto"},
            "service_tier": "priority"
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("body should deserialize");
        expect_that!(params.unknown_fields.contains_key("reasoning"), eq(false));
        expect_that!(
            params.unknown_fields.contains_key("service_tier"),
            eq(false)
        );

        let chat_params = params
            .into_chat_params()
            .expect("into_chat_params should succeed");
        expect_that!(chat_params.reasoning_effort.as_deref(), some(eq("high")));
        expect_that!(chat_params.service_tier, some(eq(&ServiceTier::Priority)));
    }

    #[gtest]
    fn test_codex_store_and_include_are_consumed_not_warned() {
        // Codex-style clients send `store: false` and `include:
        // ["reasoning.encrypted_content"]` on every request. Both are declared
        // fields, so they must not land in `unknown_fields` (they used to
        // trigger an "Ignoring unknown fields" warn per request) and must not
        // be forwarded upstream.
        let body = json!({
            "model": "gpt-5",
            "input": "hi",
            "store": false,
            "include": ["reasoning.encrypted_content"]
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("body should deserialize");
        expect_that!(params.unknown_fields.contains_key("store"), eq(false));
        expect_that!(params.unknown_fields.contains_key("include"), eq(false));
        expect_that!(params.store, some(eq(false)));
        assert_eq!(
            params.include,
            Some(vec!["reasoning.encrypted_content".to_string()])
        );

        let chat_params = params
            .into_chat_params()
            .expect("into_chat_params should succeed");
        expect_that!(chat_params.unknown_fields.is_empty(), eq(true));
    }

    #[gtest]
    fn test_responses_specific_fields_still_land_in_unknown_fields() {
        // Fields we deliberately don't map keep flowing into `unknown_fields`
        // so the "Ignoring unknown fields" warning keeps its early-warning role.
        let body = json!({
            "model": "gpt-5",
            "input": "hi",
            "background": true,
            "previous_response_id": "resp_123"
        });
        let params: OpenAICompatibleResponsesParams =
            serde_json::from_value(body).expect("body should deserialize");
        expect_that!(params.unknown_fields.contains_key("background"), eq(true));
        expect_that!(
            params.unknown_fields.contains_key("previous_response_id"),
            eq(true)
        );
    }

    #[gtest]
    fn test_responses_response_reports_cache_reads_and_gateway_cost() {
        let response = OpenAICompatibleResponsesResponse::from((
            InferenceResponse::Chat(ChatInferenceResponse {
                inference_id: Uuid::now_v7(),
                episode_id: Uuid::now_v7(),
                variant_name: "test_variant".to_string(),
                content: vec![],
                usage: Usage {
                    input_tokens: Some(100),
                    output_tokens: Some(20),
                    provider_cache_read_input_tokens: Some(80),
                    provider_cache_write_input_tokens: None,
                    cost: Some(Decimal::new(15, 1)),
                    currency: Some(Currency::CNY),
                },
                raw_usage: None,
                original_response: None,
                raw_response: None,
                finish_reason: None,
            }),
            "tensorzero::model_name::".to_string(),
        ));
        let body = serde_json::to_value(&response).expect("response serializes");
        expect_that!(
            body["usage"],
            matches_json_literal!({
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
                "input_tokens_details": {"cached_tokens": 80},
                "tensorzero_cost": 1.5,
                "tensorzero_currency": "CNY",
                "tensorzero_costs": {"CNY": 1.5}
            })
        );
    }

    #[gtest]
    fn test_responses_usage_leaves_out_details_without_cache_reads_or_cost() {
        let usage = OpenAICompatibleResponsesUsage::from(Usage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            ..Default::default()
        });
        let body = serde_json::to_value(&usage).expect("usage serializes");
        expect_that!(
            body,
            matches_json_literal!({
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "tensorzero_cost": null
            })
        );
    }

    #[gtest]
    fn test_responses_usage_of_a_sum_across_currencies_lists_no_split() {
        // Core sums a best-of-N across currencies into a `Usage` with no figure.
        // The per-currency split is not kept there, so none is reported here.
        let usage = OpenAICompatibleResponsesUsage::from(Usage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            cost: None,
            currency: None,
            ..Default::default()
        });
        let body = serde_json::to_value(&usage).expect("usage serializes");
        expect_that!(
            body,
            matches_json_literal!({
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "tensorzero_cost": null
            })
        );
    }
}
