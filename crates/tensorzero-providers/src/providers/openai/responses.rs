// Modified by Delta-AI under Apache 2.0
use std::borrow::Cow;
use std::time::Duration;

use tensorzero_inference_types::utils::warn_inference_parameter_not_supported;
use tensorzero_inference_types::{
    OpenAICustomTool, OpenAICustomToolFormat, OpenAIGrammarSyntax, PromptCacheBreakpoint,
    ProviderInferenceResponseStreamInner, ToolConfigRef,
};
use tensorzero_types::ThoughtSummaryBlock;
use tensorzero_types::inference_params::{ChatCompletionInferenceParamsV2, ServiceTier};

const PROVIDER_NAME: &str = "OpenAI Responses";
use crate::providers::deepseek::PROVIDER_TYPE as DEEPSEEK_PROVIDER_TYPE;
use crate::providers::helpers::convert_stream_error;
use futures::StreamExt;
use futures::{Stream, future::try_join_all};
use reqwest_sse_stream::Event;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensorzero_error::IMPOSSIBLE_ERROR_MESSAGE;
use tensorzero_inference_types::provider_trait::TensorZeroEventError;
use tokio::time::Instant;
use url::Url;

use crate::providers::openai::OpenAIContentBlock;
use crate::providers::openai::OpenAIFile;
use crate::providers::openai::OpenAIMessagesConfig;
use crate::providers::openai::OpenAITool;
use crate::providers::openai::PROVIDER_TYPE;
use crate::providers::openai::ReasoningFieldName;
use crate::providers::openai::SystemOrDeveloper;
use crate::providers::openai::lowest_effort_instead_of_none;
use crate::providers::openai::prepare_system_or_developer_message_helper;
use crate::providers::openai::{prepare_file_message, prepare_tool_result_parts};
use tensorzero_error::{Error, ErrorDetails, warn_discarded_thought_block};
use tensorzero_inference_types::raw_usage_entries_from_value;
use tensorzero_inference_types::{
    ContentBlock, ContentBlockChunk, ContentBlockOutput, FinishReason, FlattenUnknown, Latency,
    ModelInferenceRequest, ModelInferenceRequestJsonMode, ProviderBatchInferenceOutput,
    ProviderInferenceResponse, ProviderInferenceResponseArgs, ProviderInferenceResponseChunk,
    RequestMessage, TextChunk, ThoughtChunk, ToolCallChunk, UnknownChunk, Usage,
};
use tensorzero_types::{ApiType, Detail, Role, Text, Thought, ToolCall, ToolChoice, Unknown};
use uuid::Uuid;

#[derive(Serialize, Debug)]
pub struct OpenAIResponsesRequest<'a> {
    model: &'a str,
    input: Vec<OpenAIResponsesInput<'a>>,
    text: OpenAIResponsesTextConfig,
    tools: Vec<OpenAIResponsesTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<OpenAIResponsesToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    include: Option<Vec<OpenAIResponsesInclude>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<OpenAIResponsesReasoningConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<ServiceTier>,
    /// Always `false`: the gateway persists inference data itself, so there is
    /// no reason to retain outputs on OpenAI's side (`previous_response_id` is
    /// not supported by the gateway either). `extra_body` can still override
    /// this for models that genuinely need server-side storage.
    store: bool,
    stream: bool,
}

#[derive(Serialize, Debug, Clone)]
pub enum OpenAIResponsesInclude {
    #[serde(rename = "reasoning.encrypted_content")]
    ReasoningEncryptedContent,
}

#[derive(Serialize, Debug, Clone)]
pub struct OpenAIResponsesTextConfig {
    format: OpenAIResponsesTextConfigFormat,
    #[serde(skip_serializing_if = "Option::is_none")]
    verbosity: Option<String>,
}

#[derive(Serialize, Debug, Clone)]
pub struct OpenAIResponsesReasoningConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<String>,
}

#[derive(Serialize, Debug, Clone)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
pub enum OpenAIResponsesTextConfigFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: bool,
    },
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct OpenAIResponsesResponse<'a> {
    #[serde(borrow)]
    pub(super) output: Vec<OpenAIResponsesOutput<'a>>,
    pub(super) usage: Option<OpenAIResponsesUsage>,
    pub incomplete_details: Option<OpenAIResponsesIncompleteDetails>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct OpenAIResponsesIncompleteDetails {
    reason: String,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct OpenAIResponsesUsage {
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    #[serde(default)]
    pub input_tokens_details: Option<OpenAIResponsesInputTokensDetails>,
}

#[derive(Deserialize, Serialize, Debug, Clone, Default)]
pub struct OpenAIResponsesInputTokensDetails {
    pub cached_tokens: Option<u32>,
}

impl OpenAIResponsesUsage {
    fn into_usage(self) -> Usage {
        Usage {
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            provider_cache_read_input_tokens: self
                .input_tokens_details
                .and_then(|d| d.cached_tokens),
            provider_cache_write_input_tokens: None,
            cost: None,
            currency: None,
        }
    }
}

impl OpenAIResponsesResponse<'_> {
    #[expect(clippy::too_many_arguments)]
    pub fn into_provider_response(
        self,
        latency: Latency,
        raw_request: String,
        raw_response: String,
        generic_request: &ModelInferenceRequest<'_>,
        model_name: &str,
        provider_name: &str,
        model_inference_id: Uuid,
    ) -> Result<ProviderInferenceResponse, Error> {
        let output = openai_responses_output_to_content(
            self.output,
            &raw_request,
            &raw_response,
            model_name,
            provider_name,
        )?;

        let finish_reason = openai_responses_finish_reason(self.incomplete_details);

        let raw_usage = openai_responses_usage_from_raw_response(&raw_response).map(|usage| {
            raw_usage_entries_from_value(
                model_inference_id,
                PROVIDER_TYPE,
                ApiType::Responses,
                usage,
            )
        });
        let usage = self.usage.map(|u| u.into_usage()).unwrap_or_default();
        let input_messages = generic_request.messages.clone();
        Ok(ProviderInferenceResponse::new(
            ProviderInferenceResponseArgs {
                id: model_inference_id,
                output,
                system: generic_request.system.clone(),
                input_messages,
                raw_request,
                raw_response: raw_response.clone(),
                raw_usage,
                relay_raw_response: None,
                usage,
                provider_latency: latency,
                finish_reason,
            },
        ))
    }

    /// Converts a Responses API body from a batch output file row. Unlike
    /// `into_provider_response`, no live request context is available at batch
    /// poll time, so request-derived fields are left empty.
    pub(crate) fn into_batch_output(
        self,
        inference_id: Uuid,
        raw_response: String,
    ) -> Result<ProviderBatchInferenceOutput, Error> {
        let output = openai_responses_output_to_content(self.output, "", &raw_response, "", "")?;
        let finish_reason = openai_responses_finish_reason(self.incomplete_details);
        let usage = self.usage.map(|u| u.into_usage()).unwrap_or_default();
        Ok(ProviderBatchInferenceOutput {
            id: inference_id,
            output,
            raw_response,
            usage,
            finish_reason,
        })
    }
}

fn openai_responses_output_to_content(
    output_items: Vec<OpenAIResponsesOutput<'_>>,
    raw_request: &str,
    raw_response: &str,
    model_name: &str,
    provider_name: &str,
) -> Result<Vec<ContentBlockOutput>, Error> {
    let mut output = Vec::new();
    for message in output_items {
        match message {
            FlattenUnknown::Normal(OpenAIResponsesOutputInner::Message(message)) => {
                if message.role != "assistant" {
                    return Err(Error::new(ErrorDetails::InferenceServer {
                        message: "Only assistant messages are supported in responses API output"
                            .to_string(),
                        provider_type: PROVIDER_TYPE.to_string(),
                        api_type: ApiType::Responses,
                        raw_request: Some(raw_request.to_string()),
                        raw_response: Some(raw_response.to_string()),
                    }));
                }
                for block in message.content {
                    match block {
                        OpenAIResponsesInputMessageContent::OutputText { text } => {
                            output.push(ContentBlockOutput::Text(Text {
                                text: text.to_string(),
                            }));
                        }
                        _ => {
                            return Err(Error::new(ErrorDetails::InferenceServer {
                                message: "Only output text is supported in responses API output"
                                    .to_string(),
                                provider_type: PROVIDER_TYPE.to_string(),
                                api_type: ApiType::Responses,
                                raw_request: Some(raw_request.to_string()),
                                raw_response: Some(raw_response.to_string()),
                            }));
                        }
                    }
                }
            }
            FlattenUnknown::Normal(OpenAIResponsesOutputInner::FunctionCall(function_call)) => {
                output.push(ContentBlockOutput::ToolCall(ToolCall {
                    id: function_call.call_id.to_string(),
                    arguments: function_call.arguments.to_string(),
                    name: function_call.name.to_string(),
                }));
            }
            FlattenUnknown::Normal(OpenAIResponsesOutputInner::CustomToolCall(
                custom_tool_call,
            )) => {
                output.push(ContentBlockOutput::ToolCall(ToolCall {
                    id: custom_tool_call.call_id.to_string(),
                    arguments: custom_tool_call.input.to_string(),
                    name: custom_tool_call.name.to_string(),
                }));
            }

            FlattenUnknown::Normal(OpenAIResponsesOutputInner::Reasoning {
                encrypted_content,
                summary,
                content,
            }) => {
                let mut thought = Thought {
                    text: None,
                    signature: None,
                    provider_type: Some(PROVIDER_TYPE.to_string()),
                    summary: None,
                    extra_data: None,
                };

                if let Some(encrypted_content) = encrypted_content {
                    thought.signature = Some(encrypted_content);
                }

                let reasoning_text = content
                    .iter()
                    .map(|part| match part {
                        OpenAIResponsesReasoningContent::ReasoningText { text } => text.as_ref(),
                    })
                    .collect::<String>();
                if !reasoning_text.is_empty() {
                    thought.text = Some(reasoning_text);
                }

                let tensorzero_summary = summary
                    .into_iter()
                    .map(|summary| match summary {
                        OpenAIResponsesReasoningSummary::SummaryText { text } => {
                            ThoughtSummaryBlock::SummaryText {
                                text: text.to_string(),
                            }
                        }
                    })
                    .collect::<Vec<ThoughtSummaryBlock>>();
                thought.summary = Some(tensorzero_summary);
                output.push(ContentBlockOutput::Thought(thought));
            }
            FlattenUnknown::Unknown(data) => {
                output.push(ContentBlockOutput::Unknown(Unknown {
                    data: data.into_owned(),
                    model_name: Some(model_name.to_string()),
                    provider_name: Some(provider_name.to_string()),
                }));
            }
        }
    }
    Ok(output)
}

fn openai_responses_finish_reason(
    incomplete_details: Option<OpenAIResponsesIncompleteDetails>,
) -> Option<FinishReason> {
    match incomplete_details {
        // The contents of the `reason` field is undocumented,
        // but OpenAI appears to set it to `max_output_tokens` when the `max_output_tokens`
        // field is provided and the response is incomplete.
        Some(incomplete_details) if incomplete_details.reason == "max_output_tokens" => {
            Some(FinishReason::Length)
        }
        _ => None,
    }
}

fn openai_responses_usage_from_raw_response(raw_response: &str) -> Option<Value> {
    serde_json::from_str::<Value>(raw_response)
        .ok()
        .and_then(|value| value.get("usage").filter(|v| !v.is_null()).cloned())
}

pub(crate) fn get_responses_url(base_url: &Url) -> Result<Url, Error> {
    let mut url = base_url.clone();
    if !url.path().ends_with('/') {
        url.set_path(&format!("{}/", url.path()));
    }
    url.join("responses").map_err(|e| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: e.to_string(),
        })
    })
}

impl<'a> OpenAITool<'a> {
    pub fn into_openai_responses_tool(self) -> OpenAIResponsesTool<'a> {
        match self {
            OpenAITool::Function { function, strict } => {
                OpenAIResponsesTool::Function(OpenAIResponsesFunctionTool::new(
                    function.name,
                    function.description,
                    function.parameters,
                    strict,
                ))
            }
            OpenAITool::Custom {
                custom: custom_tool,
            } => OpenAIResponsesTool::Custom(custom_tool.into()),
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum OpenAIResponsesTool<'a> {
    Function(OpenAIResponsesFunctionTool<'a>),
    Custom(OpenAIResponsesCustomTool<'a>),
    Provider(&'a Value), // example: {"type": "web_search"}
}

#[derive(Serialize, Debug)]
pub struct OpenAIResponsesFunctionTool<'a> {
    r#type: &'static str, // must be "function"
    name: &'a str,
    description: Option<&'a str>,
    parameters: &'a Value,
    strict: bool,
}

impl<'a> OpenAIResponsesFunctionTool<'a> {
    pub fn new(
        name: &'a str,
        description: Option<&'a str>,
        parameters: &'a Value,
        strict: bool,
    ) -> Self {
        Self {
            r#type: "function",
            name,
            description,
            parameters,
            strict,
        }
    }
}

/// Custom tool format for the Responses API (flattened structure)
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesCustomToolFormat {
    Text,
    Grammar {
        syntax: OpenAIGrammarSyntax,
        definition: String,
    },
}

#[derive(Serialize, Debug)]
pub struct OpenAIResponsesCustomTool<'a> {
    r#type: &'static str, // must be "custom"
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<OpenAIResponsesCustomToolFormat>,
}

impl<'a> From<&'a OpenAICustomTool> for OpenAIResponsesCustomTool<'a> {
    fn from(tool: &'a OpenAICustomTool) -> Self {
        OpenAIResponsesCustomTool {
            r#type: "custom",
            name: &tool.name,
            description: tool.description.as_deref(),
            format: tool.format.as_ref().map(|f| match f {
                OpenAICustomToolFormat::Text => OpenAIResponsesCustomToolFormat::Text,
                OpenAICustomToolFormat::Grammar { grammar } => {
                    OpenAIResponsesCustomToolFormat::Grammar {
                        syntax: grammar.syntax.clone(),
                        definition: grammar.definition.clone(),
                    }
                }
            }),
        }
    }
}

#[derive(Serialize, Debug)]
#[serde(untagged)]
pub enum OpenAIResponsesToolChoice {
    String(OpenAIResponsesToolChoiceString),
    AllowedTools(OpenAIResponsesAllowedTools),
    Specific(OpenAIResponsesToolReference),
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "snake_case")]
pub enum OpenAIResponsesToolChoiceString {
    None,
    Auto,
    Required,
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "snake_case")]
pub enum OpenAIResponsesAllowedToolsMode {
    Auto,
    Required,
}

#[derive(Serialize, Debug)]
pub struct OpenAIResponsesAllowedTools {
    mode: OpenAIResponsesAllowedToolsMode,
    tools: Vec<OpenAIResponsesToolReference>,
    r#type: StaticTypeAllowedTools,
}

#[derive(Debug)]
struct StaticTypeAllowedTools;
impl Serialize for StaticTypeAllowedTools {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str("allowed_tools")
    }
}

#[derive(Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesToolReference {
    Function { name: String },
}

impl<'a> OpenAIResponsesRequest<'a> {
    pub async fn new(
        openai_model: &'a str,
        provider_type: &'a str,
        request: &'a ModelInferenceRequest<'_>,
        include_encrypted_reasoning: bool,
        provider_tools: &'a [Value],
        tensorzero_model_name: &str,
        tensorzero_model_provider_name: &str,
    ) -> Result<OpenAIResponsesRequest<'a>, Error> {
        let mut tools: Vec<OpenAIResponsesTool> = request
            .tool_config
            .as_ref()
            .map(|tool_config| {
                tool_config
                    .tools_available_with_openai_custom()
                    .map(|tool_ref| match tool_ref {
                        ToolConfigRef::Function(func) => {
                            OpenAITool::from(func).into_openai_responses_tool()
                        }
                        ToolConfigRef::OpenAICustom(custom) => {
                            OpenAIResponsesTool::Custom(custom.into())
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        // If we have `provider_tools` we should extend the list with them
        tools.extend(provider_tools.iter().map(OpenAIResponsesTool::Provider));
        if let Some(tc) = request.tool_config.as_ref() {
            let provider_tools =
                tc.get_scoped_provider_tools(tensorzero_model_name, tensorzero_model_provider_name);
            tools.extend(
                provider_tools
                    .iter()
                    .map(|t| OpenAIResponsesTool::Provider(&t.tool)),
            );
        }

        // Check if we have allowed_tools constraint
        let allowed_tools_list = request
            .tool_config
            .as_ref()
            .and_then(|tc| tc.allowed_tools.as_dynamic_allowed_tools());

        // For now, we don't allow selecting any provider tools
        let tool_choice = request.tool_config.as_ref().map(|tool_config| {
            // Preserve forced selection even when a dynamic tool allowlist is present.
            // Some Responses-compatible providers reject the `allowed_tools` format.
            if let ToolChoice::Specific(name) = &tool_config.tool_choice {
                return OpenAIResponsesToolChoice::Specific(
                    OpenAIResponsesToolReference::Function { name: name.clone() },
                );
            }
            // If we have allowed_tools, create an AllowedTools variant
            if let Some(allowed_tool_names) = &allowed_tools_list {
                let mode = match &tool_config.tool_choice {
                    ToolChoice::Required => OpenAIResponsesAllowedToolsMode::Required,
                    _ => OpenAIResponsesAllowedToolsMode::Auto,
                };

                let tool_refs = allowed_tool_names
                    .iter()
                    .map(|name| OpenAIResponsesToolReference::Function {
                        name: (*name).to_owned(),
                    })
                    .collect();

                OpenAIResponsesToolChoice::AllowedTools(OpenAIResponsesAllowedTools {
                    mode,
                    tools: tool_refs,
                    r#type: StaticTypeAllowedTools,
                })
            } else {
                // No allowed_tools constraint, use regular tool_choice
                match &tool_config.tool_choice {
                    ToolChoice::None => {
                        OpenAIResponsesToolChoice::String(OpenAIResponsesToolChoiceString::None)
                    }
                    ToolChoice::Auto => {
                        OpenAIResponsesToolChoice::String(OpenAIResponsesToolChoiceString::Auto)
                    }
                    ToolChoice::Required => {
                        OpenAIResponsesToolChoice::String(OpenAIResponsesToolChoiceString::Required)
                    }
                    ToolChoice::Specific(tool_name) => OpenAIResponsesToolChoice::Specific(
                        OpenAIResponsesToolReference::Function {
                            name: tool_name.clone(),
                        },
                    ),
                }
            }
        });

        let mut parallel_tool_calls = request
            .tool_config
            .as_ref()
            .and_then(|config| config.parallel_tool_calls);
        if openai_model.to_lowercase().starts_with("o1") && parallel_tool_calls == Some(false) {
            parallel_tool_calls = None;
        }

        if request.borrow_stop_sequences().is_some() {
            tracing::warn!("Stop sequences are not supported in the OpenAI Responses API");
        }

        let text_format = match request.json_mode {
            ModelInferenceRequestJsonMode::On => OpenAIResponsesTextConfigFormat::JsonObject,
            ModelInferenceRequestJsonMode::Off => OpenAIResponsesTextConfigFormat::Text,
            ModelInferenceRequestJsonMode::Strict => {
                if let Some(output_schema) = request.output_schema {
                    OpenAIResponsesTextConfigFormat::JsonSchema {
                        // TODO - should we allow users to customize this name?
                        name: "response_schema".to_string(),
                        schema: output_schema.clone(),
                        strict: true,
                    }
                } else {
                    OpenAIResponsesTextConfigFormat::JsonObject
                }
            }
        };

        let mut input = prepare_openai_responses_messages(
            request
                .system
                .as_deref()
                .map(|m| SystemOrDeveloper::System(Cow::Borrowed(m))),
            &request.messages,
            OpenAIMessagesConfig {
                json_mode: Some(&request.json_mode),
                provider_type,
                fetch_and_encode_input_files_before_inference: request
                    .fetch_and_encode_input_files_before_inference,
                content_type_overrides: None,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await?;
        mark_prompt_cache_breakpoints(&mut input, request.prompt_cache_breakpoints);

        let mut openai_responses_request = Self {
            model: openai_model,
            input,
            text: OpenAIResponsesTextConfig {
                format: text_format,
                verbosity: None, // handled below
            },
            tools,
            parallel_tool_calls,
            tool_choice,
            temperature: request.temperature,
            max_output_tokens: request.max_tokens,
            seed: request.seed,
            top_p: request.top_p,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            include: if include_encrypted_reasoning {
                Some(vec![OpenAIResponsesInclude::ReasoningEncryptedContent])
            } else {
                None
            },
            reasoning: None,    // handled below
            service_tier: None, // handled below
            stream: request.stream,
            store: false,
        };
        apply_inference_params(&mut openai_responses_request, &request.inference_params_v2);
        Ok(openai_responses_request)
    }
}

fn apply_inference_params(
    request: &mut OpenAIResponsesRequest,
    inference_params: &ChatCompletionInferenceParamsV2,
) {
    let ChatCompletionInferenceParamsV2 {
        reasoning_effort,
        service_tier,
        thinking_budget_tokens,
        verbosity,
    } = inference_params;

    if let Some(effort) = reasoning_effort {
        let effort = match lowest_effort_instead_of_none(request.model) {
            Some(lowest) if effort == "none" => lowest.to_string(),
            _ => effort.clone(),
        };
        request.reasoning = Some(OpenAIResponsesReasoningConfig {
            effort: Some(effort),
        });
    }

    if service_tier.is_some() {
        request.service_tier.clone_from(service_tier);
    }

    if thinking_budget_tokens.is_some() {
        warn_inference_parameter_not_supported(
            PROVIDER_NAME,
            "thinking_budget_tokens",
            Some("Tip: You might want to use `reasoning_effort` for this provider."),
        );
    }

    if verbosity.is_some() {
        request.text.verbosity.clone_from(verbosity);
    }
}

pub type OpenAIResponsesOutput<'a> = FlattenUnknown<'a, OpenAIResponsesOutputInner<'a>>;

#[derive(Clone, Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesOutputInner<'a> {
    #[serde(borrow)]
    Message(OpenAIResponsesInputMessage<'a>),
    #[serde(borrow)]
    FunctionCall(OpenAIResponsesFunctionCall<'a>),
    #[serde(borrow)]
    CustomToolCall(OpenAIResponsesCustomToolCall<'a>),
    Reasoning {
        #[serde(default)]
        encrypted_content: Option<String>,
        #[serde(default)]
        summary: Vec<OpenAIResponsesReasoningSummary<'a>>,
        /// DeepSeek returns the full thinking text in `content` parts of type
        /// `reasoning_text` (OpenAI only uses `summary`/`encrypted_content`).
        #[serde(default)]
        content: Vec<OpenAIResponsesReasoningContent<'a>>,
    },
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesReasoningContent<'a> {
    ReasoningText { text: Cow<'a, str> },
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesReasoningSummary<'a> {
    SummaryText { text: Cow<'a, str> },
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesInputInner<'a> {
    #[serde(borrow)]
    Message(OpenAIResponsesInputMessage<'a>),
    #[serde(borrow)]
    FunctionCallOutput(OpenAIResponsesFunctionCallOutput<'a>),
    #[serde(borrow)]
    FunctionCall(OpenAIResponsesFunctionCall<'a>),
    #[serde(borrow)]
    Reasoning(OpenAIResponsesReasoning<'a>),
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(untagged)]
pub enum OpenAIResponsesInput<'a> {
    #[serde(borrow)]
    Known(OpenAIResponsesInputInner<'a>),
    Unknown(Cow<'a, Value>),
}

impl OpenAIResponsesInput<'_> {
    pub fn content_contains_case_insensitive(&self, value: &str) -> bool {
        match self {
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Message(msg)) => {
                for block in &msg.content {
                    if let OpenAIResponsesInputMessageContent::InputText { text, .. } = block
                        && text.to_lowercase().contains(value)
                    {
                        return true;
                    }
                }
                false
            }
            // Don't consider the content of non-text blocks
            OpenAIResponsesInput::Known(
                OpenAIResponsesInputInner::FunctionCallOutput(_)
                | OpenAIResponsesInputInner::FunctionCall(_)
                | OpenAIResponsesInputInner::Reasoning(_),
            )
            | OpenAIResponsesInput::Unknown(_) => false,
        }
    }
}

#[derive(Clone, Deserialize, Serialize, Debug)]
pub struct OpenAIResponsesFunctionCallOutput<'a> {
    call_id: Cow<'a, str>,
    output: OpenAIResponsesToolOutput<'a>,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(untagged)]
pub enum OpenAIResponsesToolOutput<'a> {
    Text(Cow<'a, str>),
    /// A tool result that contains files
    Parts(Vec<OpenAIResponsesInputMessageContent<'a>>),
}

#[derive(Clone, Deserialize, Serialize, Debug)]
pub struct OpenAIResponsesFunctionCall<'a> {
    call_id: Cow<'a, str>,
    name: Cow<'a, str>,
    arguments: Cow<'a, str>,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
pub struct OpenAIResponsesCustomToolCall<'a> {
    id: Cow<'a, str>,
    call_id: Cow<'a, str>,
    name: Cow<'a, str>,
    input: Cow<'a, str>,
    status: Cow<'a, str>,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
pub struct OpenAIResponsesInputMessage<'a> {
    pub role: &'a str,
    pub id: Option<Cow<'a, str>>,
    pub content: Vec<OpenAIResponsesInputMessageContent<'a>>,
}

#[derive(Clone, Deserialize, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesInputMessageContent<'a> {
    InputText {
        text: Cow<'a, str>,
        /// The caller's prompt-cache mark for this text, forwarded as-is.
        #[serde(default)]
        prompt_cache_breakpoint: Option<Cow<'a, Value>>,
    },
    InputImage {
        image_url: Cow<'a, str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<Detail>,
    },
    InputFile {
        #[serde(flatten)]
        file: OpenAIFile<'a>,
    },
    OutputText {
        text: Cow<'a, str>,
    },
}

#[derive(Clone, Deserialize, Serialize, Debug)]
pub struct OpenAIResponsesReasoning<'a> {
    #[serde(skip_serializing_if = "Option::is_none", borrow)]
    encrypted_content: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none", borrow)]
    content: Option<Vec<OpenAIResponsesReasoningText<'a>>>,
    summary: Vec<OpenAIResponsesReasoningSummary<'a>>,
}

#[derive(Clone, Deserialize, Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAIResponsesReasoningText<'a> {
    ReasoningText { text: Cow<'a, str> },
}

impl Serialize for OpenAIResponsesInputMessageContent<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        #[derive(Serialize)]
        #[serde(tag = "type", rename_all = "snake_case")]
        enum Helper<'a> {
            InputText {
                text: &'a str,
                #[serde(skip_serializing_if = "Option::is_none")]
                prompt_cache_breakpoint: Option<&'a Value>,
            },
            InputImage {
                image_url: &'a str,
                #[serde(skip_serializing_if = "Option::is_none")]
                detail: Option<&'a Detail>,
            },
            InputFile {
                #[serde(flatten)]
                file: &'a OpenAIFile<'a>,
            },
            OutputText {
                text: &'a str,
            },
        }
        match self {
            OpenAIResponsesInputMessageContent::InputText {
                text,
                prompt_cache_breakpoint,
            } => Helper::InputText {
                text,
                prompt_cache_breakpoint: prompt_cache_breakpoint.as_deref(),
            }
            .serialize(serializer),
            OpenAIResponsesInputMessageContent::InputImage { image_url, detail } => {
                Helper::InputImage {
                    image_url,
                    detail: detail.as_ref(),
                }
                .serialize(serializer)
            }
            OpenAIResponsesInputMessageContent::InputFile { file } => {
                Helper::InputFile { file }.serialize(serializer)
            }
            OpenAIResponsesInputMessageContent::OutputText { text } => {
                Helper::OutputText { text }.serialize(serializer)
            }
        }
    }
}

/// Puts the caller's prompt-cache marks back on the user text they were sent with.
fn mark_prompt_cache_breakpoints<'a>(
    input: &mut [OpenAIResponsesInput<'a>],
    breakpoints: &'a [PromptCacheBreakpoint],
) {
    if breakpoints.is_empty() {
        return;
    }
    for item in input {
        let OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Message(message)) = item else {
            continue;
        };
        if message.role != "user" {
            continue;
        }
        for content in &mut message.content {
            let OpenAIResponsesInputMessageContent::InputText {
                text,
                prompt_cache_breakpoint,
            } = content
            else {
                continue;
            };
            if let Some(marked) = breakpoints.iter().find(|marked| marked.text == *text) {
                *prompt_cache_breakpoint = Some(Cow::Borrowed(&marked.breakpoint));
            }
        }
    }
}

fn should_add_json_instruction_responses(
    content: &str,
    messages: &[OpenAIResponsesInput<'_>],
) -> bool {
    !content.to_lowercase().contains("json")
        && !messages
            .iter()
            .any(|msg| msg.content_contains_case_insensitive("json"))
}

pub async fn prepare_openai_responses_messages<'a>(
    system_or_developer: Option<SystemOrDeveloper<'a>>,
    messages: &'a [RequestMessage],
    messages_config: OpenAIMessagesConfig<'a>,
) -> Result<Vec<OpenAIResponsesInput<'a>>, Error> {
    let mut openai_messages: Vec<_> = try_join_all(
        messages
            .iter()
            .map(|msg| tensorzero_to_openai_responses_messages(msg, messages_config)),
    )
    .await?
    .into_iter()
    .flatten()
    .collect();

    if messages_config.provider_type == DEEPSEEK_PROVIDER_TYPE {
        openai_messages = synthesize_reasoning_before_function_calls(openai_messages);
    }

    if let Some(system_msg) = prepare_system_or_developer_message_helper(
        system_or_developer,
        messages_config.json_mode,
        |content| should_add_json_instruction_responses(content, &openai_messages),
    ) {
        openai_messages.insert(0, system_msg.into_openai_responses_input());
    }

    Ok(openai_messages)
}

/// Plaintext DeepSeek accepts in place of a missing `reasoning_text`.
const SYNTHESIZED_REASONING_TEXT: &str = "Planning next steps.";

fn joined_thought_summary(summary: Option<&[ThoughtSummaryBlock]>) -> Option<String> {
    let summary = summary?;
    let joined = summary
        .iter()
        .map(|block| match block {
            ThoughtSummaryBlock::SummaryText { text } => text.as_str(),
        })
        .collect::<Vec<_>>()
        .join("");
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

/// A reasoning item only satisfies DeepSeek's thinking-mode check when it
/// carries non-empty `content` (`reasoning_text`). Summary and
/// `encrypted_content` alone are rejected.
fn reasoning_item_has_content(reasoning: &OpenAIResponsesReasoning<'_>) -> bool {
    reasoning.content.as_ref().is_some_and(|parts| {
        parts.iter().any(|part| match part {
            OpenAIResponsesReasoningText::ReasoningText { text } => !text.is_empty(),
        })
    })
}

fn should_replay_thought(
    provider_type: &str,
    signature: Option<&str>,
    text: Option<&str>,
    summary: Option<&[ThoughtSummaryBlock]>,
) -> bool {
    signature.is_some()
        || text.is_some()
        || (provider_type == DEEPSEEK_PROVIDER_TYPE && joined_thought_summary(summary).is_some())
}

/// Text to write into a replayed reasoning item's `content`.
///
/// DeepSeek rejects a tool-call replay unless that field is present. Clients
/// often store only `summary` + `encrypted_content` (what this gateway used to
/// emit), which comes back as a Thought with `text: None`. For DeepSeek, use
/// the thought text, else the summary, else a placeholder. Other providers
/// keep `content` unset when there is no thought text: OpenAI rejects
/// synthesized reasoning items.
fn replay_reasoning_text<'a>(
    provider_type: &str,
    text: Option<&'a str>,
    summary: Option<&[ThoughtSummaryBlock]>,
) -> Option<Cow<'a, str>> {
    if let Some(text) = text.filter(|text| !text.is_empty()) {
        return Some(Cow::Borrowed(text));
    }
    if provider_type != DEEPSEEK_PROVIDER_TYPE {
        return None;
    }
    if let Some(summary) = joined_thought_summary(summary) {
        return Some(Cow::Owned(summary));
    }
    Some(Cow::Owned(SYNTHESIZED_REASONING_TEXT.to_string()))
}

/// DeepSeek's Responses API (thinking mode) rejects a replayed assistant turn
/// when a `function_call` item is not preceded by a `reasoning` item that
/// carries `reasoning_text` (counting since the previous `function_call_output`
/// or the start of the input), answering 400 with "The reasoning_text in the
/// thinking mode must be passed back to the API". A reasoning item that only
/// has `summary` / `encrypted_content` does not count. The model does not
/// always emit reasoning for a turn (`reasoning_tokens == 0`), leaving nothing
/// to replay. DeepSeek only checks structure and position — any plaintext
/// `reasoning_text` is accepted — so insert a synthesized plaintext reasoning
/// item before each uncovered `function_call`. Note the reasoning item must
/// precede the whole assistant turn: verified against `api.deepseek.com`, a
/// reasoning item placed after the turn's assistant `message` item (but still
/// before the `function_call`) is still rejected, so the insert walks back
/// over the assistant `message` items that open the turn. This must stay gated
/// to DeepSeek: real OpenAI requires `rs_*` ids on replayed reasoning items
/// and would reject these.
fn synthesize_reasoning_before_function_calls<'a>(
    messages: Vec<OpenAIResponsesInput<'a>>,
) -> Vec<OpenAIResponsesInput<'a>> {
    let mut has_reasoning = false;
    let mut output: Vec<OpenAIResponsesInput<'_>> = Vec::with_capacity(messages.len());
    for message in messages {
        match &message {
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Reasoning(reasoning)) => {
                // Summary-only items do not satisfy DeepSeek. Leave the flag
                // false so a plaintext item is still inserted.
                if reasoning_item_has_content(reasoning) {
                    has_reasoning = true;
                }
            }
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCallOutput(_)) => {
                has_reasoning = false;
            }
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCall(_)) => {
                if !has_reasoning {
                    // Insert before the run of assistant `message` items that
                    // opens this turn, not directly before the `function_call`
                    // (see the doc comment).
                    let mut insert_at = output.len();
                    while insert_at > 0 {
                        match &output[insert_at - 1] {
                            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Message(
                                msg,
                            )) if msg.role == "assistant" => {
                                insert_at -= 1;
                            }
                            _ => break,
                        }
                    }
                    output.insert(
                        insert_at,
                        OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Reasoning(
                            OpenAIResponsesReasoning {
                                encrypted_content: None,
                                content: Some(vec![OpenAIResponsesReasoningText::ReasoningText {
                                    text: Cow::Owned(SYNTHESIZED_REASONING_TEXT.to_string()),
                                }]),
                                summary: Vec::new(),
                            },
                        )),
                    );
                }
                has_reasoning = true;
            }
            // `Unknown` items carry no positional meaning for DeepSeek's
            // check, and plain messages don't affect it either — leave the
            // flag untouched in both cases.
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Message(_))
            | OpenAIResponsesInput::Unknown(_) => {}
        }
        output.push(message);
    }
    output
}

pub(super) async fn tensorzero_to_openai_responses_messages<'a>(
    message: &'a RequestMessage,
    messages_config: OpenAIMessagesConfig<'_>,
) -> Result<Vec<OpenAIResponsesInput<'a>>, Error> {
    match message.role {
        Role::User => {
            tensorzero_to_openai_responses_user_messages(&message.content, messages_config).await
        }
        Role::Assistant => tensorzero_to_openai_responses_assistant_message(
            Cow::Borrowed(&message.content),
            messages_config.provider_type,
        ),
    }
}

/// Spells a text or file block from the Chat Completions types the Responses way.
fn to_responses_input_content(
    block: OpenAIContentBlock<'_>,
) -> Result<OpenAIResponsesInputMessageContent<'_>, Error> {
    match block {
        OpenAIContentBlock::Text { text } => Ok(OpenAIResponsesInputMessageContent::InputText {
            text,
            prompt_cache_breakpoint: None,
        }),
        OpenAIContentBlock::ImageUrl { image_url } => {
            Ok(OpenAIResponsesInputMessageContent::InputImage {
                image_url: Cow::Owned(image_url.url),
                detail: image_url.detail,
            })
        }
        OpenAIContentBlock::File { file } => {
            Ok(OpenAIResponsesInputMessageContent::InputFile { file })
        }
        OpenAIContentBlock::InputAudio { .. } | OpenAIContentBlock::Unknown { .. } => {
            Err(Error::new(ErrorDetails::InternalError {
                message: format!(
                    "`prepare_file_message` produced an unexpected content block. {IMPOSSIBLE_ERROR_MESSAGE}"
                ),
            }))
        }
    }
}

async fn tensorzero_to_openai_responses_user_messages<'a>(
    content_blocks: &'a [ContentBlock],
    messages_config: OpenAIMessagesConfig<'_>,
) -> Result<Vec<OpenAIResponsesInput<'a>>, Error> {
    // We need to separate the tool result messages from the user content blocks.

    let mut messages = Vec::new();

    for block in content_blocks {
        match block {
            ContentBlock::Text(Text { text }) => {
                messages.push(OpenAIResponsesInput::Known(
                    OpenAIResponsesInputInner::Message(OpenAIResponsesInputMessage {
                        id: None,
                        role: "user",
                        content: vec![OpenAIResponsesInputMessageContent::InputText {
                            text: Cow::Borrowed(text),
                            prompt_cache_breakpoint: None,
                        }],
                    }),
                ));
            }
            ContentBlock::ToolCall(_) => {
                return Err(Error::new(ErrorDetails::InvalidMessage {
                    message: "Tool calls are not supported in user messages".to_string(),
                }));
            }
            ContentBlock::ToolResult(tool_result) => {
                let output = if tool_result.parts.is_empty() {
                    OpenAIResponsesToolOutput::Text(Cow::Borrowed(&tool_result.result))
                } else {
                    OpenAIResponsesToolOutput::Parts(
                        prepare_tool_result_parts(tool_result, messages_config)
                            .await?
                            .into_iter()
                            .map(to_responses_input_content)
                            .collect::<Result<_, _>>()?,
                    )
                };
                messages.push(OpenAIResponsesInput::Known(
                    OpenAIResponsesInputInner::FunctionCallOutput(
                        OpenAIResponsesFunctionCallOutput {
                            output,
                            call_id: Cow::Borrowed(&tool_result.id),
                        },
                    ),
                ));
            }
            ContentBlock::File(file) => {
                let content_block = prepare_file_message(file, messages_config).await?;
                messages.push(OpenAIResponsesInput::Known(
                    OpenAIResponsesInputInner::Message(OpenAIResponsesInputMessage {
                        id: None,
                        role: "user",
                        content: vec![to_responses_input_content(content_block)?],
                    }),
                ));
            }
            ContentBlock::Thought(thought) => {
                warn_discarded_thought_block(messages_config.provider_type, thought);
            }
            ContentBlock::Unknown(Unknown { data, .. }) => {
                // The user included an 'unknown' content block inside of the user message,
                // so push a new user message that includes their custom JSON value
                messages.push(OpenAIResponsesInput::Unknown(Cow::Borrowed(data)));
            }
        };
    }

    Ok(messages)
}

pub fn tensorzero_to_openai_responses_assistant_message<'a>(
    content_blocks: Cow<'a, [ContentBlock]>,
    provider_type: &str,
) -> Result<Vec<OpenAIResponsesInput<'a>>, Error> {
    let mut output = Vec::new();
    let content_block_cows: Vec<Cow<'_, ContentBlock>> = match content_blocks {
        Cow::Borrowed(content_blocks) => content_blocks.iter().map(Cow::Borrowed).collect(),
        Cow::Owned(content_blocks) => content_blocks.into_iter().map(Cow::Owned).collect(),
    };

    for block in content_block_cows {
        match block {
            Cow::Borrowed(ContentBlock::Text(Text { text })) => {
                output.push(OpenAIResponsesInput::Known(
                    OpenAIResponsesInputInner::Message(OpenAIResponsesInputMessage {
                        id: None,
                        role: "assistant",
                        content: vec![OpenAIResponsesInputMessageContent::OutputText {
                            text: Cow::Borrowed(text),
                        }],
                    }),
                ));
            }
            Cow::Owned(ContentBlock::Text(Text { text })) => {
                output.push(OpenAIResponsesInput::Known(
                    OpenAIResponsesInputInner::Message(OpenAIResponsesInputMessage {
                        id: None,
                        role: "assistant",
                        content: vec![OpenAIResponsesInputMessageContent::OutputText {
                            text: Cow::Owned(text),
                        }],
                    }),
                ));
            }
            Cow::Borrowed(ContentBlock::ToolCall(tool_call)) => {
                output.push(OpenAIResponsesInput::Known(
                    OpenAIResponsesInputInner::FunctionCall(OpenAIResponsesFunctionCall {
                        call_id: Cow::Borrowed(&tool_call.id),
                        name: Cow::Borrowed(&tool_call.name),
                        arguments: Cow::Borrowed(&tool_call.arguments),
                    }),
                ));
            }
            Cow::Owned(ContentBlock::ToolCall(tool_call)) => {
                output.push(OpenAIResponsesInput::Known(
                    OpenAIResponsesInputInner::FunctionCall(OpenAIResponsesFunctionCall {
                        call_id: Cow::Owned(tool_call.id),
                        name: Cow::Owned(tool_call.name),
                        arguments: Cow::Owned(tool_call.arguments),
                    }),
                ));
            }
            Cow::Borrowed(ContentBlock::ToolResult(_))
            | Cow::Owned(ContentBlock::ToolResult(_)) => {
                return Err(Error::new(ErrorDetails::InvalidMessage {
                    message: "Tool results are not supported in assistant messages".to_string(),
                }));
            }
            Cow::Borrowed(ContentBlock::File(_)) | Cow::Owned(ContentBlock::File(_)) => {
                return Err(Error::new(ErrorDetails::InvalidMessage {
                    message: "Files are not supported in assistant messages".to_string(),
                }));
            }
            Cow::Borrowed(ContentBlock::Thought(thought)) => {
                // DeepSeek's thinking mode requires replayed reasoning to carry
                // the reasoning text in `content` alongside the encrypted
                // payload; an encrypted-only item is rejected with
                // "The `reasoning_text` in the thinking mode must be passed
                // back to the API." When the client replayed a summary-only
                // item, fill `content` from the summary (or a placeholder).
                if should_replay_thought(
                    provider_type,
                    thought.signature.as_deref(),
                    thought.text.as_deref(),
                    thought.summary.as_deref(),
                ) {
                    output.push(OpenAIResponsesInput::Known(
                        OpenAIResponsesInputInner::Reasoning(OpenAIResponsesReasoning {
                            encrypted_content: thought.signature.as_deref().map(Cow::Borrowed),
                            content: replay_reasoning_text(
                                provider_type,
                                thought.text.as_deref(),
                                thought.summary.as_deref(),
                            )
                            .map(|text| vec![OpenAIResponsesReasoningText::ReasoningText { text }]),
                            summary: thought
                                .summary
                                .as_ref()
                                .map(|summary| {
                                    summary
                                        .iter()
                                        .map(|block| match block {
                                            ThoughtSummaryBlock::SummaryText { text } => {
                                                OpenAIResponsesReasoningSummary::SummaryText {
                                                    text: Cow::Owned(text.to_string()),
                                                }
                                            }
                                        })
                                        .collect()
                                })
                                .unwrap_or_default(),
                        }),
                    ));
                }
            }
            Cow::Owned(ContentBlock::Thought(thought)) => {
                // See the Borrowed arm for why `content` is emitted.
                if should_replay_thought(
                    provider_type,
                    thought.signature.as_deref(),
                    thought.text.as_deref(),
                    thought.summary.as_deref(),
                ) {
                    let content = replay_reasoning_text(
                        provider_type,
                        thought.text.as_deref(),
                        thought.summary.as_deref(),
                    )
                    .map(|text| {
                        vec![OpenAIResponsesReasoningText::ReasoningText {
                            text: Cow::Owned(text.into_owned()),
                        }]
                    });
                    output.push(OpenAIResponsesInput::Known(
                        OpenAIResponsesInputInner::Reasoning(OpenAIResponsesReasoning {
                            encrypted_content: thought.signature.map(Cow::Owned),
                            content,
                            summary: thought
                                .summary
                                .map(|summary| {
                                    summary
                                        .into_iter()
                                        .map(|block| match block {
                                            ThoughtSummaryBlock::SummaryText { text } => {
                                                OpenAIResponsesReasoningSummary::SummaryText {
                                                    text: Cow::Owned(text),
                                                }
                                            }
                                        })
                                        .collect()
                                })
                                .unwrap_or_default(),
                        }),
                    ));
                }
            }

            Cow::Borrowed(ContentBlock::Unknown(Unknown { data, .. })) => {
                output.push(OpenAIResponsesInput::Unknown(Cow::Borrowed(data)));
            }
            Cow::Owned(ContentBlock::Unknown(Unknown { data, .. })) => {
                output.push(OpenAIResponsesInput::Unknown(Cow::Owned(data)));
            }
        }
    }

    Ok(output)
}

// Streaming types for OpenAI Responses API
// Based on: https://platform.openai.com/docs/api-reference/responses-streaming

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
#[expect(dead_code)]
pub(super) enum OpenAIResponsesStreamEvent {
    #[serde(rename = "response.created")]
    ResponseCreated { response: Value },
    #[serde(rename = "response.in_progress")]
    ResponseInProgress { response: Value },
    #[serde(rename = "response.completed")]
    ResponseCompleted { response: Value },
    #[serde(rename = "response.failed")]
    ResponseFailed { response: Value },
    #[serde(rename = "response.incomplete")]
    ResponseIncomplete { response: Value },
    #[serde(rename = "response.output_item.added")]
    ResponseOutputItemAdded { item: Value, output_index: u32 },
    #[serde(rename = "response.output_item.done")]
    ResponseOutputItemDone { item: Value, output_index: u32 },
    #[serde(rename = "response.content_part.added")]
    ResponseContentPartAdded {
        part: Value,
        item_id: String,
        output_index: u32,
        content_index: u32,
    },
    #[serde(rename = "response.content_part.done")]
    ResponseContentPartDone {
        part: Value,
        item_id: String,
        output_index: u32,
        content_index: u32,
    },
    #[serde(rename = "response.output_text.delta")]
    ResponseOutputTextDelta {
        delta: String,
        item_id: String,
        output_index: u32,
        content_index: u32,
    },
    #[serde(rename = "response.output_text.done")]
    ResponseOutputTextDone {
        text: String,
        item_id: String,
        output_index: u32,
        content_index: u32,
    },
    #[serde(rename = "response.refusal.delta")]
    ResponseRefusalDelta {
        delta: String,
        item_id: String,
        output_index: u32,
        content_index: u32,
    },
    #[serde(rename = "response.refusal.done")]
    ResponseRefusalDone {
        refusal: String,
        item_id: String,
        output_index: u32,
        content_index: u32,
    },
    #[serde(rename = "response.reasoning_summary_text.delta")]
    ResponseReasoningSummaryTextDelta {
        delta: String,
        item_id: String,
        output_index: u32,
        summary_index: u32,
    },
    #[serde(rename = "response.reasoning_summary_text.done")]
    ResponseReasoningSummaryTextDone {
        text: String,
        item_id: String,
        output_index: u32,
        summary_index: u32,
    },
    // DeepSeek's Responses API streams full thinking text as `reasoning_text`
    // events (not summaries). Index fields are optional for leniency.
    #[serde(rename = "response.reasoning_text.delta")]
    ResponseReasoningTextDelta {
        delta: String,
        #[serde(default)]
        item_id: String,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        content_index: u32,
    },
    #[serde(rename = "response.reasoning_text.done")]
    ResponseReasoningTextDone {
        text: String,
        #[serde(default)]
        item_id: String,
        #[serde(default)]
        output_index: u32,
        #[serde(default)]
        content_index: u32,
    },
    #[serde(rename = "response.function_call_arguments.delta")]
    ResponseFunctionCallArgumentsDelta {
        delta: String,
        item_id: String,
        output_index: u32,
    },
    #[serde(rename = "response.function_call_arguments.done")]
    ResponseFunctionCallArgumentsDone {
        arguments: String,
        item_id: String,
        output_index: u32,
    },
    #[serde(rename = "error")]
    Error { error: Value },
    #[serde(other)]
    Unknown,
}

/// Stream function for OpenAI Responses API
/// Similar to stream_openai but uses the Responses API streaming format
#[expect(clippy::too_many_arguments)]
pub fn stream_openai_responses(
    provider_type: String,
    model_inference_id: Uuid,
    event_source: impl Stream<Item = Result<Event, TensorZeroEventError>> + Send + 'static,
    start_time: Instant,
    discard_unknown_chunks: bool,
    model_name: &str,
    provider_name: &str,
    request_id: Option<String>,
    raw_request: &str,
) -> ProviderInferenceResponseStreamInner {
    let raw_request = raw_request.to_string();
    let mut current_tool_id: Option<String> = None;
    let mut current_tool_name: Option<String> = None;
    let model_name = model_name.to_string();
    let provider_name = provider_name.to_string();
    let mut saw_content_block = false;
    let mut encountered_error = false;

    Box::pin(async_stream::stream! {
        futures::pin_mut!(event_source);
        while let Some(ev) = event_source.next().await {
            match ev {
                Err(e) => {
                    let request_id_for_error = match &e {
                        TensorZeroEventError::TensorZero(_) => request_id.clone(),
                        TensorZeroEventError::EventSource(inner) => {
                            request_id.clone().or_else(|| super::request_id_from_event_source_error(inner))
                        }
                    };
                    match e {
                        TensorZeroEventError::TensorZero(e) => {
                            encountered_error = true;
                            yield Err(super::with_request_id(e, request_id_for_error.as_deref()));
                        }
                        TensorZeroEventError::EventSource(e) => {
                            encountered_error = true;
                            yield Err(convert_stream_error(raw_request.clone(), provider_type.clone(), ApiType::Responses, *e, request_id_for_error.as_deref()).await);
                        }
                    }
                }
                Ok(event) => match event {
                    Event::Open => continue,
                    Event::Message(message) => {
                        // OpenAI Responses API does not send [DONE] marker
                        // Instead, we check for terminal events: completed, failed, or incomplete
                        let data: Result<OpenAIResponsesStreamEvent, serde_json::Error> =
                            serde_json::from_str(&message.data);

                        // If we can't parse the event at all, log and skip it
                        let event = match data {
                            Ok(event) => event,
                            Err(e) => {
                                tracing::warn!(
                                    "Failed to parse OpenAI Responses stream event, skipping. Error: {}, Data: {}",
                                    e,
                                    message.data
                                );
                                continue;
                            }
                        };

                        // Check if this is a terminal event
                        let is_terminal = matches!(
                            &event,
                            OpenAIResponsesStreamEvent::ResponseCompleted { .. }
                                | OpenAIResponsesStreamEvent::ResponseIncomplete { .. }
                                | OpenAIResponsesStreamEvent::ResponseFailed { .. }
                        );

                        let latency = start_time.elapsed();
                        let stream_message = openai_responses_to_tensorzero_chunk(
                            message.data,
                            event,
                            latency,
                            &mut current_tool_id,
                            &mut current_tool_name,
                            discard_unknown_chunks,
                            &model_name,
                            &provider_name,
                            &raw_request,
                            model_inference_id,
                            &provider_type,
                        );

                        match stream_message {
                            Ok(Some(chunk)) => {
                                if !chunk.content.is_empty() {
                                    saw_content_block = true;
                                }
                                yield Ok(chunk);
                                // Break after yielding terminal events
                                if is_terminal {
                                    break;
                                }
                            }
                            Ok(None) => continue, // Skip lifecycle events
                            Err(e) => {
                                encountered_error = true;
                                yield Err(e);
                                // Break on error events too
                                break;
                            }
                        }
                    }
                },
            }
        }
        if !saw_content_block && !encountered_error {
            tracing::warn!(
                provider = %provider_type,
                request_id = request_id.as_deref(),
                "OpenAI Responses streaming response returned no content blocks"
            );
        }
    })
}

/// Maps an OpenAI Responses API stream event to a TensorZero chunk
/// Similar to anthropic_to_tensorzero_stream_message in anthropic.rs
/// Tool calls require tracking the current tool ID and name across chunks
#[expect(clippy::too_many_arguments)]
pub(super) fn openai_responses_to_tensorzero_chunk(
    raw_message: String,
    event: OpenAIResponsesStreamEvent,
    message_latency: Duration,
    current_tool_id: &mut Option<String>,
    current_tool_name: &mut Option<String>,
    discard_unknown_chunks: bool,
    model_name: &str,
    provider_name: &str,
    raw_request: &str,
    model_inference_id: Uuid,
    provider_type: &str,
) -> Result<Option<ProviderInferenceResponseChunk>, Error> {
    match event {
        // Text delta - the main content streaming event
        OpenAIResponsesStreamEvent::ResponseOutputTextDelta {
            delta,
            content_index,
            ..
        } => Ok(Some(ProviderInferenceResponseChunk::new(
            vec![ContentBlockChunk::Text(TextChunk {
                text: delta,
                id: content_index.to_string(),
            })],
            None,
            raw_message,
            message_latency,
            None,
        ))),

        // Reasoning (thought) delta
        OpenAIResponsesStreamEvent::ResponseReasoningSummaryTextDelta {
            delta,
            output_index,
            summary_index,
            ..
        } => Ok(Some(ProviderInferenceResponseChunk::new(
            vec![ContentBlockChunk::Thought(ThoughtChunk {
                text: None,
                signature: None,
                id: output_index.to_string(),
                summary_id: Some(summary_index.to_string()),
                summary_text: Some(delta),
                provider_type: Some(PROVIDER_TYPE.to_string()),
                extra_data: None,
            })],
            None,
            raw_message,
            message_latency,
            None,
        ))),

        // DeepSeek reasoning delta - full thinking text (not a summary),
        // mirroring the chat completions `reasoning_content` handling which
        // puts the text in `ThoughtChunk.text`.
        OpenAIResponsesStreamEvent::ResponseReasoningTextDelta {
            delta,
            output_index,
            ..
        } => Ok(Some(ProviderInferenceResponseChunk::new(
            vec![ContentBlockChunk::Thought(ThoughtChunk {
                text: Some(delta),
                signature: None,
                id: output_index.to_string(),
                summary_id: None,
                summary_text: None,
                provider_type: Some(PROVIDER_TYPE.to_string()),
                extra_data: None,
            })],
            None,
            raw_message,
            message_latency,
            None,
        ))),

        // Function call arguments delta
        OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            delta, item_id, ..
        } => {
            // Attribute by the event's own `item_id` — `current_tool_id` goes
            // stale whenever a provider groups the per-call lifecycle events
            // of parallel tool calls (e.g. Volcengine Ark emits both `added`
            // items before either call's deltas, and the `done` events after
            // both), which would silently merge one call's arguments into
            // another. Fall back to the tracked id for providers that leave
            // `item_id` empty.
            let tool_id = if item_id.is_empty() {
                current_tool_id.clone()
            } else {
                Some(item_id)
            };
            Ok(Some(ProviderInferenceResponseChunk::new(
                vec![ContentBlockChunk::ToolCall(ToolCallChunk {
                    id: tool_id.ok_or_else(|| {
                        Error::new(ErrorDetails::InferenceServer {
                            message: "Got function_call_arguments.delta without current tool id"
                                .to_string(),
                            provider_type: PROVIDER_TYPE.to_string(),
                            api_type: ApiType::Responses,
                            raw_request: Some(raw_request.to_string()),
                            raw_response: Some(raw_message.clone()),
                        })
                    })?,
                    raw_name: None, // Name already sent in the 'added' event
                    raw_arguments: delta,
                })],
                None,
                raw_message,
                message_latency,
                None,
            )))
        }

        // Function call done - marks the end of the function call arguments streaming
        // Don't send the name again (it was already sent in output_item.added)
        // Don't send the arguments (they were already sent via deltas)
        OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDone { item_id, .. } => {
            Ok(Some(ProviderInferenceResponseChunk::new(
                vec![ContentBlockChunk::ToolCall(ToolCallChunk {
                    id: item_id,
                    raw_name: None,
                    raw_arguments: String::new(),
                })],
                None,
                raw_message,
                message_latency,
                None,
            )))
        }

        // Output item added - captures tool metadata when it's a function_call
        // This is where we emit the tool name to the client
        OpenAIResponsesStreamEvent::ResponseOutputItemAdded { item, output_index } => {
            // Check if this is a function_call item
            if let Some(item_type) = item.get("type").and_then(|t| t.as_str()) {
                if item_type == "function_call" {
                    // Extract the tool name and ID
                    if let (Some(name), Some(id)) = (
                        item.get("name").and_then(|n| n.as_str()),
                        item.get("id").and_then(|i| i.as_str()),
                    ) {
                        *current_tool_id = Some(id.to_string());
                        *current_tool_name = Some(name.to_string());

                        // Emit a chunk with the tool name and ID
                        return Ok(Some(ProviderInferenceResponseChunk::new(
                            vec![ContentBlockChunk::ToolCall(ToolCallChunk {
                                id: id.to_string(),
                                raw_name: Some(name.to_string()),
                                raw_arguments: String::new(),
                            })],
                            None,
                            raw_message,
                            message_latency,
                            None,
                        )));
                    }
                } else if item_type == "message" {
                    // Skip message items - these are handled by other events
                    return Ok(None);
                } else if item_type == "reasoning" {
                    // Emit reasoning items as Unknown - final signature comes from response.completed
                    return Ok(Some(ProviderInferenceResponseChunk::new(
                        vec![ContentBlockChunk::Unknown(UnknownChunk {
                            id: output_index.to_string(),
                            data: item,
                            model_name: Some(model_name.to_string()),
                            provider_name: Some(provider_name.to_string()),
                        })],
                        None,
                        raw_message,
                        message_latency,
                        None,
                    )));
                } else {
                    // Unknown item type - return as unknown chunk
                    return Ok(Some(ProviderInferenceResponseChunk::new(
                        vec![ContentBlockChunk::Unknown(UnknownChunk {
                            id: output_index.to_string(),
                            data: item,
                            model_name: Some(model_name.to_string()),
                            provider_name: Some(provider_name.to_string()),
                        })],
                        None,
                        raw_message,
                        message_latency,
                        None,
                    )));
                }
            }
            // Don't emit a chunk if there's no type field
            Ok(None)
        }

        // Completed event - extract usage, finish reason, and final reasoning signature
        OpenAIResponsesStreamEvent::ResponseCompleted { response } => {
            // Filter out null values to avoid creating RawUsageEntry with null data
            let usage_value = response.get("usage").filter(|v| !v.is_null()).cloned();
            let usage = usage_value.as_ref().map(|u| {
                let input_tokens = match u.get("input_tokens") {
                    None => None,
                    Some(v) => v.as_u64().map(|v| v as u32),
                };

                let output_tokens = match u.get("output_tokens") {
                    None => None,
                    Some(v) => v.as_u64().map(|v| v as u32),
                };

                let provider_cache_read_input_tokens = u
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32);

                Usage {
                    input_tokens,
                    output_tokens,
                    provider_cache_read_input_tokens,
                    provider_cache_write_input_tokens: None,
                    cost: None,
                    currency: None,
                }
            });
            let raw_usage = usage_value.map(|usage| {
                raw_usage_entries_from_value(
                    model_inference_id,
                    provider_type,
                    ApiType::Responses,
                    usage,
                )
            });

            // The incomplete_details field indicates if response was cut short.
            // Some providers (e.g. DeepSeek) always include the field with a
            // `null` value on successful completion, so only a non-null value
            // means the response was truncated.
            let finish_reason = if response
                .get("incomplete_details")
                .is_some_and(|v| !v.is_null())
            {
                Some(FinishReason::Length)
            } else {
                Some(FinishReason::Stop)
            };

            // Extract final signature from reasoning items in output array
            // This is the authoritative signature for multi-turn conversations
            let mut content_blocks = vec![];
            if let Some(output) = response.get("output").and_then(|o| o.as_array()) {
                for (index, item) in output.iter().enumerate() {
                    if let Some(item_type) = item.get("type").and_then(|t| t.as_str())
                        && item_type == "reasoning"
                    {
                        let signature = item
                            .get("encrypted_content")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string());

                        content_blocks.push(ContentBlockChunk::Thought(ThoughtChunk {
                            id: index.to_string(),
                            text: None,
                            signature,
                            summary_id: None,
                            summary_text: None,
                            provider_type: Some(PROVIDER_TYPE.to_string()),
                            extra_data: None,
                        }));
                    }
                }
            }

            Ok(Some(match raw_usage {
                Some(entries) => ProviderInferenceResponseChunk::new_with_raw_usage(
                    content_blocks,
                    usage,
                    raw_message,
                    message_latency,
                    finish_reason,
                    Some(entries),
                ),
                None => ProviderInferenceResponseChunk::new(
                    content_blocks,
                    usage,
                    raw_message,
                    message_latency,
                    finish_reason,
                ),
            }))
        }

        // Failed event - return error
        OpenAIResponsesStreamEvent::ResponseFailed { response } => {
            let error_msg = response
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|m| m.as_str())
                .unwrap_or("Unknown error");
            Err(Error::new(ErrorDetails::InferenceServer {
                message: error_msg.to_string(),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::Responses,
                raw_request: Some(raw_request.to_string()),
                raw_response: Some(raw_message),
            }))
        }

        // Incomplete event - extract finish reason
        OpenAIResponsesStreamEvent::ResponseIncomplete { response } => {
            // Filter out null values to avoid creating RawUsageEntry with null data
            let usage_value = response.get("usage").filter(|v| !v.is_null()).cloned();
            let usage = usage_value.as_ref().map(|u| {
                let input_tokens = match u.get("input_tokens") {
                    None => None,
                    Some(v) => v.as_u64().map(|v| v as u32),
                };

                let output_tokens = match u.get("output_tokens") {
                    None => None,
                    Some(v) => v.as_u64().map(|v| v as u32),
                };

                let provider_cache_read_input_tokens = u
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as u32);

                Usage {
                    input_tokens,
                    output_tokens,
                    provider_cache_read_input_tokens,
                    provider_cache_write_input_tokens: None,
                    cost: None,
                    currency: None,
                }
            });

            let raw_usage = usage_value.map(|usage| {
                raw_usage_entries_from_value(
                    model_inference_id,
                    provider_type,
                    ApiType::Responses,
                    usage,
                )
            });

            Ok(Some(match raw_usage {
                Some(entries) => ProviderInferenceResponseChunk::new_with_raw_usage(
                    vec![],
                    usage,
                    raw_message,
                    message_latency,
                    Some(FinishReason::Length),
                    Some(entries),
                ),
                None => ProviderInferenceResponseChunk::new(
                    vec![],
                    usage,
                    raw_message,
                    message_latency,
                    Some(FinishReason::Length),
                ),
            }))
        }

        // Refusal - treat as an error
        OpenAIResponsesStreamEvent::ResponseRefusalDelta { delta, .. }
        | OpenAIResponsesStreamEvent::ResponseRefusalDone { refusal: delta, .. } => {
            Err(Error::new(ErrorDetails::InferenceServer {
                message: format!("Model refused to respond: {delta}"),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::Responses,
                raw_request: Some(raw_request.to_string()),
                raw_response: Some(raw_message),
            }))
        }

        // Error event
        OpenAIResponsesStreamEvent::Error { error } => {
            Err(Error::new(ErrorDetails::InferenceServer {
                message: error.to_string(),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::Responses,
                raw_request: Some(raw_request.to_string()),
                raw_response: Some(raw_message),
            }))
        }

        // Output item done - emit reasoning as Unknown, skip others
        // Final signature comes from response.completed
        OpenAIResponsesStreamEvent::ResponseOutputItemDone { item, output_index } => {
            if let Some(item_type) = item.get("type").and_then(|t| t.as_str())
                && item_type == "reasoning"
            {
                return Ok(Some(ProviderInferenceResponseChunk::new(
                    vec![ContentBlockChunk::Unknown(UnknownChunk {
                        id: output_index.to_string(),
                        data: item,
                        model_name: Some(model_name.to_string()),
                        provider_name: Some(provider_name.to_string()),
                    })],
                    None,
                    raw_message,
                    message_latency,
                    None,
                )));
            }
            Ok(None)
        }

        // Lifecycle and other events we don't need to process
        // (`reasoning_text.done` repeats the full thinking text already
        // delivered via deltas, so emitting it would double the content)
        OpenAIResponsesStreamEvent::ResponseCreated { .. }
        | OpenAIResponsesStreamEvent::ResponseInProgress { .. }
        | OpenAIResponsesStreamEvent::ResponseContentPartAdded { .. }
        | OpenAIResponsesStreamEvent::ResponseContentPartDone { .. }
        | OpenAIResponsesStreamEvent::ResponseOutputTextDone { .. }
        | OpenAIResponsesStreamEvent::ResponseReasoningTextDone { .. }
        | OpenAIResponsesStreamEvent::ResponseReasoningSummaryTextDone { .. } => Ok(None),

        // Unknown event type
        OpenAIResponsesStreamEvent::Unknown => {
            if discard_unknown_chunks {
                tracing::warn!(
                    "Received unknown event type in OpenAI Responses stream, skipping. Raw message: {}",
                    raw_message
                );
                return Ok(None);
            }
            // Parse the raw message as JSON to extract the data
            let data: Value = serde_json::from_str(&raw_message).unwrap_or_else(|_| {
                // If we can't parse the raw message, wrap it in a JSON object
                json!({ "raw": raw_message.clone() })
            });
            Ok(Some(ProviderInferenceResponseChunk::new(
                vec![ContentBlockChunk::Unknown(UnknownChunk {
                    id: "unknown".to_string(),
                    data,
                    model_name: Some(model_name.to_string()),
                    provider_name: Some(provider_name.to_string()),
                })],
                None,
                raw_message,
                message_latency,
                None,
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::test_helpers::{MULTI_TOOL_CONFIG, picture_tool_result_message};
    use googletest::assert_that;
    use googletest::expect_that;
    use googletest::gtest;
    use googletest::matchers::{container_eq, eq, none, some};
    use googletest_matchers::matches_json_literal;
    use std::time::Duration;
    use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice, ProviderToolCallConfig};
    use uuid::Uuid;

    use tensorzero_inference_types::{ModelInferenceRequest, RequestMessage};
    use tensorzero_types::{FunctionType, Role, ToolResult};

    fn responses_messages_config(provider_type: &str) -> OpenAIMessagesConfig<'_> {
        OpenAIMessagesConfig {
            json_mode: None,
            provider_type,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        }
    }

    fn input_type_name(item: &OpenAIResponsesInput<'_>) -> &'static str {
        match item {
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Message(_)) => "message",
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCall(_)) => {
                "function_call"
            }
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCallOutput(_)) => {
                "function_call_output"
            }
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Reasoning(_)) => "reasoning",
            OpenAIResponsesInput::Unknown(_) => "unknown",
        }
    }

    fn input_type_names(items: &[OpenAIResponsesInput<'_>]) -> Vec<&'static str> {
        items.iter().map(input_type_name).collect()
    }

    fn tool_call_block(id: &str) -> ContentBlock {
        ContentBlock::ToolCall(ToolCall {
            id: id.to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Paris"}"#.to_string(),
        })
    }

    fn tool_result_block(id: &str) -> ContentBlock {
        ContentBlock::ToolResult(ToolResult {
            name: "get_weather".to_string(),
            result: "sunny".to_string(),
            id: id.to_string(),
            parts: vec![],
        })
    }

    #[gtest]
    #[tokio::test]
    async fn test_tool_result_with_picture_is_sent_as_output_parts() {
        let message = picture_tool_result_message();
        let items = tensorzero_to_openai_responses_messages(
            &message,
            responses_messages_config(PROVIDER_TYPE),
        )
        .await
        .expect("a tool result with a picture should convert");
        expect_that!(
            serde_json::to_value(&items).expect("items should serialize"),
            matches_json_literal!([
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_text", "text": "before"},
                        {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="},
                        {"type": "input_text", "text": "after"}
                    ]
                }
            ])
        );
    }

    #[gtest]
    fn test_assistant_thought_emits_reasoning_content() {
        // DeepSeek's thinking mode requires replayed reasoning to carry the
        // reasoning text in `content`; encrypted-only items are rejected when
        // the request also has tool calls. A replayed Thought (from
        // `parse_responses_reasoning`) must therefore round-trip its text.
        let blocks = vec![ContentBlock::Thought(Thought {
            text: Some("thinking step".to_string()),
            signature: Some("enc-payload".to_string()),
            summary: Some(vec![ThoughtSummaryBlock::SummaryText {
                text: "thinking...".to_string(),
            }]),
            provider_type: None,
            extra_data: None,
        })];
        let items =
            tensorzero_to_openai_responses_assistant_message(Cow::Borrowed(&blocks), PROVIDER_TYPE)
                .expect("thought block should serialize");

        // Compare the serialized wire shape (Value equality — key order is
        // irrelevant) so the test also pins how the item lands on the wire.
        let wire = serde_json::to_value(&items).expect("items should serialize");
        assert_eq!(
            wire,
            serde_json::json!([{
                "type": "reasoning",
                "encrypted_content": "enc-payload",
                "content": [{ "type": "reasoning_text", "text": "thinking step" }],
                "summary": [{ "type": "summary_text", "text": "thinking..." }]
            }]),
            "replayed reasoning must carry both the encrypted payload and the reasoning text"
        );
    }

    #[gtest]
    fn test_deepseek_summary_only_thought_emits_reasoning_text() {
        // Clients replay the reasoning item this gateway previously emitted:
        // summary + encrypted_content, no `content`. That lands as a Thought
        // with text: None. DeepSeek still needs reasoning_text, taken from the
        // summary parts joined in order.
        let blocks = vec![ContentBlock::Thought(Thought {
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
        })];
        let items = tensorzero_to_openai_responses_assistant_message(
            Cow::Borrowed(&blocks),
            DEEPSEEK_PROVIDER_TYPE,
        )
        .expect("summary-only thought should serialize");

        let wire = serde_json::to_value(&items).expect("items should serialize");
        assert_eq!(
            wire,
            serde_json::json!([{
                "type": "reasoning",
                "encrypted_content": "enc-payload",
                "content": [{ "type": "reasoning_text", "text": "plan the call" }],
                "summary": [
                    { "type": "summary_text", "text": "plan " },
                    { "type": "summary_text", "text": "the call" }
                ]
            }]),
            "summary-only reasoning must still carry content.reasoning_text"
        );
    }

    #[gtest]
    fn test_openai_summary_only_thought_does_not_invent_reasoning_text() {
        let blocks = vec![ContentBlock::Thought(Thought {
            text: None,
            signature: Some("enc-payload".to_string()),
            summary: Some(vec![ThoughtSummaryBlock::SummaryText {
                text: "thinking...".to_string(),
            }]),
            provider_type: None,
            extra_data: None,
        })];
        let items =
            tensorzero_to_openai_responses_assistant_message(Cow::Borrowed(&blocks), PROVIDER_TYPE)
                .expect("thought block should serialize");
        let wire = serde_json::to_value(&items).expect("items should serialize");
        expect_that!(
            wire[0].get("content"),
            none(),
            "OpenAI replay must not invent reasoning_text from a summary"
        );
    }

    #[tokio::test]
    async fn test_deepseek_synthesizes_reasoning_before_function_call() {
        // A replayed assistant turn with text + tool call but no Thought
        // (the model emitted zero reasoning tokens) must get a synthesized
        // plaintext reasoning item before the whole turn (i.e. before the
        // assistant `message` item, not just before the `function_call`), or
        // DeepSeek's thinking mode rejects the request with a 400.
        let messages = vec![RequestMessage {
            role: Role::Assistant,
            content: vec![
                "Let me check that.".to_string().into(),
                tool_call_block("call_1"),
            ],
        }];
        let items = prepare_openai_responses_messages(
            None,
            &messages,
            responses_messages_config(DEEPSEEK_PROVIDER_TYPE),
        )
        .await
        .expect("messages should prepare");

        assert_that!(
            input_type_names(&items),
            container_eq(vec!["reasoning", "message", "function_call"]),
            "a synthesized reasoning item must open the assistant turn"
        );
        let wire = serde_json::to_value(&items[0]).expect("reasoning item should serialize");
        assert_eq!(
            wire,
            serde_json::json!({
                "type": "reasoning",
                "content": [{ "type": "reasoning_text", "text": "Planning next steps." }],
                "summary": []
            }),
            "synthesized reasoning must be a plaintext reasoning item without encrypted_content"
        );
    }

    #[tokio::test]
    async fn test_deepseek_synthesizes_reasoning_each_round_of_tool_loop() {
        // Every `function_call` needs its own preceding reasoning item,
        // counting since the previous `function_call_output`, and it must be
        // placed before the turn's assistant `message` item. Round 2 has a
        // real Thought (no synthesis needed); rounds 1 and 3 do not.
        let thought_block = ContentBlock::Thought(Thought {
            text: Some("real thinking".to_string()),
            signature: Some("sig".to_string()),
            summary: None,
            provider_type: None,
            extra_data: None,
        });
        let messages = vec![
            RequestMessage {
                role: Role::Assistant,
                content: vec![tool_call_block("call_1")],
            },
            RequestMessage {
                role: Role::User,
                content: vec![tool_result_block("call_1")],
            },
            RequestMessage {
                role: Role::Assistant,
                content: vec![thought_block, tool_call_block("call_2")],
            },
            RequestMessage {
                role: Role::User,
                content: vec![tool_result_block("call_2")],
            },
            RequestMessage {
                role: Role::Assistant,
                content: vec![
                    "Checking again.".to_string().into(),
                    tool_call_block("call_3"),
                ],
            },
        ];
        let items = prepare_openai_responses_messages(
            None,
            &messages,
            responses_messages_config(DEEPSEEK_PROVIDER_TYPE),
        )
        .await
        .expect("messages should prepare");

        assert_that!(
            input_type_names(&items),
            container_eq(vec![
                "reasoning",
                "function_call",
                "function_call_output",
                "reasoning",
                "function_call",
                "function_call_output",
                "reasoning",
                "message",
                "function_call",
            ]),
            "each function_call must be preceded by a reasoning item since the last function_call_output"
        );
        // The round-2 reasoning item must be the real replayed one, not a
        // synthesized duplicate.
        let wire = serde_json::to_value(&items[3]).expect("reasoning item should serialize");
        assert_eq!(
            wire["encrypted_content"],
            serde_json::json!("sig"),
            "an existing reasoning item must be kept as-is instead of duplicated"
        );
    }

    #[tokio::test]
    async fn test_deepseek_summary_only_thought_is_not_treated_as_missing() {
        // After the summary is copied into reasoning_text, the item counts as
        // reasoning. A second placeholder must not be inserted in front of it.
        let messages = vec![RequestMessage {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Thought(Thought {
                    text: None,
                    signature: Some("sig".to_string()),
                    summary: Some(vec![ThoughtSummaryBlock::SummaryText {
                        text: "from summary".to_string(),
                    }]),
                    provider_type: None,
                    extra_data: None,
                }),
                tool_call_block("call_1"),
            ],
        }];
        let items = prepare_openai_responses_messages(
            None,
            &messages,
            responses_messages_config(DEEPSEEK_PROVIDER_TYPE),
        )
        .await
        .expect("messages should prepare");

        assert_that!(
            input_type_names(&items),
            container_eq(vec!["reasoning", "function_call"]),
            "a summary-only thought already carries reasoning_text, so no extra item is inserted"
        );
        let wire = serde_json::to_value(&items[0]).expect("reasoning item should serialize");
        assert_eq!(
            wire["content"][0]["text"].as_str(),
            Some("from summary"),
            "summary text must be copied into reasoning_text"
        );
    }

    #[gtest]
    fn test_contentless_reasoning_still_synthesizes_before_function_call() {
        // A reasoning item with only summary / encrypted_content does not
        // satisfy DeepSeek. The placeholder must still be inserted.
        let reasoning = OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Reasoning(
            OpenAIResponsesReasoning {
                encrypted_content: Some(Cow::Owned("enc".to_string())),
                content: None,
                summary: vec![OpenAIResponsesReasoningSummary::SummaryText {
                    text: Cow::Owned("summary only".to_string()),
                }],
            },
        ));
        let function_call = OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCall(
            OpenAIResponsesFunctionCall {
                call_id: Cow::Owned("call_1".to_string()),
                name: Cow::Owned("get_weather".to_string()),
                arguments: Cow::Owned("{}".to_string()),
            },
        ));
        let result = synthesize_reasoning_before_function_calls(vec![reasoning, function_call]);
        assert_that!(
            input_type_names(&result),
            container_eq(vec!["reasoning", "reasoning", "function_call"]),
            "a content-less reasoning item must not suppress the synthesized one"
        );
        let wire = serde_json::to_value(&result[1]).expect("synthesized item should serialize");
        expect_that!(
            wire["content"][0]["text"].as_str(),
            some(eq("Planning next steps."))
        );
    }

    #[tokio::test]
    async fn test_openai_does_not_synthesize_reasoning() {
        // Real OpenAI requires `rs_*` ids on replayed reasoning items, so the
        // synthesis must stay gated to DeepSeek.
        let messages = vec![RequestMessage {
            role: Role::Assistant,
            content: vec![
                "Let me check that.".to_string().into(),
                tool_call_block("call_1"),
            ],
        }];
        let items = prepare_openai_responses_messages(
            None,
            &messages,
            responses_messages_config(PROVIDER_TYPE),
        )
        .await
        .expect("messages should prepare");

        assert_that!(
            input_type_names(&items),
            container_eq(vec!["message", "function_call"]),
            "no reasoning item may be synthesized for the OpenAI provider"
        );
    }

    #[gtest]
    fn test_unknown_items_do_not_reset_reasoning_tracking() {
        let reasoning_item = || {
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Reasoning(
                OpenAIResponsesReasoning {
                    encrypted_content: None,
                    content: Some(vec![OpenAIResponsesReasoningText::ReasoningText {
                        text: Cow::Owned("real thinking".to_string()),
                    }]),
                    summary: Vec::new(),
                },
            ))
        };
        let unknown_item = || OpenAIResponsesInput::Unknown(Cow::Owned(json!({"type": "custom"})));
        let function_call_item = || {
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCall(
                OpenAIResponsesFunctionCall {
                    call_id: Cow::Owned("call_1".to_string()),
                    name: Cow::Owned("get_weather".to_string()),
                    arguments: Cow::Owned("{}".to_string()),
                },
            ))
        };
        let function_call_output_item = || {
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCallOutput(
                OpenAIResponsesFunctionCallOutput {
                    call_id: Cow::Owned("call_1".to_string()),
                    output: OpenAIResponsesToolOutput::Text(Cow::Owned("sunny".to_string())),
                },
            ))
        };
        let items = vec![
            reasoning_item(),
            unknown_item(),
            function_call_item(),
            function_call_output_item(),
            unknown_item(),
            function_call_item(),
        ];
        let result = synthesize_reasoning_before_function_calls(items);
        assert_that!(
            input_type_names(&result),
            container_eq(vec![
                "reasoning",
                "unknown",
                "function_call",
                "function_call_output",
                "unknown",
                "reasoning",
                "function_call",
            ]),
            "unknown items must be passed through without affecting reasoning tracking"
        );
    }

    #[gtest]
    fn test_consecutive_function_calls_share_one_reasoning() {
        let function_call_item = || {
            OpenAIResponsesInput::Known(OpenAIResponsesInputInner::FunctionCall(
                OpenAIResponsesFunctionCall {
                    call_id: Cow::Owned("call_1".to_string()),
                    name: Cow::Owned("get_weather".to_string()),
                    arguments: Cow::Owned("{}".to_string()),
                },
            ))
        };
        let items = vec![function_call_item(), function_call_item()];
        let result = synthesize_reasoning_before_function_calls(items);
        assert_that!(
            input_type_names(&result),
            container_eq(vec!["reasoning", "function_call", "function_call"]),
            "one reasoning item covers a run of consecutive function_calls"
        );
    }

    #[test]
    fn test_deserialize_response_created() {
        let json = r#"{
            "type": "response.created",
            "response": {
                "id": "resp_123",
                "object": "response",
                "created_at": 1741487325,
                "status": "in_progress"
            },
            "sequence_number": 1
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        assert!(matches!(
            event,
            OpenAIResponsesStreamEvent::ResponseCreated { .. }
        ));
    }

    #[test]
    fn test_deserialize_response_output_item_added() {
        let json = r#"{
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "name": "get_weather",
                "id": "fc_abc123",
                "arguments": ""
            },
            "output_index": 0,
            "sequence_number": 4
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            OpenAIResponsesStreamEvent::ResponseOutputItemAdded { item, output_index } => {
                assert_eq!(output_index, 0);
                assert_eq!(item.get("type").unwrap().as_str().unwrap(), "function_call");
                assert_eq!(item.get("name").unwrap().as_str().unwrap(), "get_weather");
                assert_eq!(item.get("id").unwrap().as_str().unwrap(), "fc_abc123");
            }
            _ => panic!("Expected ResponseOutputItemAdded"),
        }
    }

    #[test]
    fn test_deserialize_response_output_text_delta() {
        let json = r#"{
            "type": "response.output_text.delta",
            "item_id": "msg_123",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello",
            "sequence_number": 5
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            OpenAIResponsesStreamEvent::ResponseOutputTextDelta {
                delta,
                content_index,
                ..
            } => {
                assert_eq!(delta, "Hello");
                assert_eq!(content_index, 0);
            }
            _ => panic!("Expected ResponseOutputTextDelta"),
        }
    }

    #[test]
    fn test_deserialize_response_reasoning_summary_text_delta() {
        let json = r#"{
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_123",
            "output_index": 0,
            "summary_index": 0,
            "delta": "Thinking about...",
            "sequence_number": 3
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            OpenAIResponsesStreamEvent::ResponseReasoningSummaryTextDelta {
                delta,
                summary_index,
                ..
            } => {
                assert_eq!(delta, "Thinking about...");
                assert_eq!(summary_index, 0);
            }
            _ => panic!("Expected ResponseReasoningSummaryTextDelta"),
        }
    }

    #[test]
    fn test_deserialize_function_call_arguments_delta() {
        let json = r#"{
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_123",
            "output_index": 0,
            "delta": "{\"location\":",
            "sequence_number": 7
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta { delta, .. } => {
                assert_eq!(delta, r#"{"location":"#);
            }
            _ => panic!("Expected ResponseFunctionCallArgumentsDelta"),
        }
    }

    #[test]
    fn test_deserialize_function_call_arguments_done() {
        let json = r#"{
            "type": "response.function_call_arguments.done",
            "item_id": "fc_123",
            "output_index": 0,
            "arguments": "{\"location\": \"San Francisco\"}",
            "sequence_number": 10
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
                arguments,
                item_id,
                ..
            } => {
                assert_eq!(arguments, r#"{"location": "San Francisco"}"#);
                assert_eq!(item_id, "fc_123");
            }
            _ => panic!("Expected ResponseFunctionCallArgumentsDone"),
        }
    }

    #[test]
    fn test_deserialize_response_completed() {
        let json = r#"{
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "status": "completed",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 20
                }
            },
            "sequence_number": 15
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        assert!(matches!(
            event,
            OpenAIResponsesStreamEvent::ResponseCompleted { .. }
        ));
    }

    #[test]
    fn test_deserialize_response_failed() {
        let json = r#"{
            "type": "response.failed",
            "response": {
                "id": "resp_123",
                "status": "failed",
                "error": {
                    "code": "server_error",
                    "message": "Internal error"
                }
            },
            "sequence_number": 5
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        assert!(matches!(
            event,
            OpenAIResponsesStreamEvent::ResponseFailed { .. }
        ));
    }

    #[test]
    fn test_deserialize_refusal_delta() {
        let json = r#"{
            "type": "response.refusal.delta",
            "item_id": "msg_123",
            "output_index": 0,
            "content_index": 0,
            "delta": "I cannot",
            "sequence_number": 3
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        match event {
            OpenAIResponsesStreamEvent::ResponseRefusalDelta { delta, .. } => {
                assert_eq!(delta, "I cannot");
            }
            _ => panic!("Expected ResponseRefusalDelta"),
        }
    }

    #[test]
    fn test_deserialize_error_event() {
        let json = r#"{
            "type": "error",
            "error": {
                "code": "invalid_request",
                "message": "Bad request"
            }
        }"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        assert!(matches!(event, OpenAIResponsesStreamEvent::Error { .. }));
    }

    #[test]
    fn test_text_delta_conversion() {
        let event = OpenAIResponsesStreamEvent::ResponseOutputTextDelta {
            delta: "Hello world".to_string(),
            item_id: "msg_1".to_string(),
            output_index: 0,
            content_index: 2,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(result.content.len(), 1);
        match &result.content[0] {
            ContentBlockChunk::Text(text_chunk) => {
                assert_eq!(text_chunk.text, "Hello world");
                assert_eq!(text_chunk.id, "2");
            }
            _ => panic!("Expected Text chunk"),
        }
    }

    #[test]
    fn test_function_call_arguments_delta_attributed_by_item_id() {
        // Regression test: parallel tool calls on Volcengine Ark arrive with
        // grouped lifecycle events (both `added` items, then both calls'
        // deltas, then both `done` events). A delta used to be attributed to
        // the *last* added call via `current_tool_id`, silently merging one
        // call's arguments into another; it must use its own `item_id`.
        let mut tool_id = Some("fc_b".to_string());
        let mut tool_name = Some("search".to_string());

        let event = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            delta: "{\"q\":".to_string(),
            item_id: "fc_a".to_string(),
            output_index: 0,
        };

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_a", "delta must attribute by item_id");
                assert_eq!(tool_call.raw_arguments, "{\"q\":");
            }
            _ => panic!("Expected ToolCall chunk"),
        }

        // Providers that omit `item_id` fall back to the tracked id.
        let event = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            delta: "1}".to_string(),
            item_id: String::new(),
            output_index: 0,
        };
        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();
        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(
                    tool_call.id, "fc_b",
                    "empty item_id falls back to tracked id"
                );
            }
            _ => panic!("Expected ToolCall chunk"),
        }
    }

    #[test]
    fn test_reasoning_delta_conversion() {
        let event = OpenAIResponsesStreamEvent::ResponseReasoningSummaryTextDelta {
            delta: "Let me think...".to_string(),
            item_id: "rs_1".to_string(),
            output_index: 0,
            summary_index: 3,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(result.content.len(), 1);
        match &result.content[0] {
            ContentBlockChunk::Thought(thought_chunk) => {
                assert_eq!(thought_chunk.text, None);
                assert_eq!(thought_chunk.id, "0");
                assert_eq!(thought_chunk.summary_id, Some("3".to_string()));
                assert_eq!(
                    thought_chunk.summary_text,
                    Some("Let me think...".to_string())
                );
                assert_eq!(thought_chunk.provider_type, Some(PROVIDER_TYPE.to_string()));
            }
            _ => panic!("Expected Thought chunk"),
        }
    }

    #[test]
    fn test_output_item_added_conversion() {
        let item_json = serde_json::json!({
            "type": "function_call",
            "name": "get_weather",
            "id": "fc_abc123",
            "arguments": ""
        });

        let event = OpenAIResponsesStreamEvent::ResponseOutputItemAdded {
            item: item_json,
            output_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should emit a chunk with tool name and ID
        assert_eq!(result.content.len(), 1);
        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_abc123");
                assert_eq!(tool_call.raw_name, Some("get_weather".to_string()));
                assert_eq!(tool_call.raw_arguments, "");
            }
            _ => panic!("Expected ToolCall chunk"),
        }

        // And should have captured tool ID and name in state
        assert_eq!(tool_id, Some("fc_abc123".to_string()));
        assert_eq!(tool_name, Some("get_weather".to_string()));
    }

    #[test]
    fn test_output_item_added_reasoning_emits_unknown() {
        // Reasoning items in .added event are emitted as Unknown
        // Final signature comes from response.completed
        let item_json = serde_json::json!({
            "type": "reasoning",
            "id": "rs_abc123",
            "encrypted_content": "encrypted_thought_signature_data",
            "summary": []
        });

        let event = OpenAIResponsesStreamEvent::ResponseOutputItemAdded {
            item: item_json.clone(),
            output_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should emit Unknown chunk
        assert_eq!(
            result.content.len(),
            1,
            "Expected exactly one content block"
        );
        match &result.content[0] {
            ContentBlockChunk::Unknown(unknown) => {
                assert_eq!(unknown.id, "0", "Expected output_index as id");
                assert_eq!(unknown.data, item_json, "Expected item data");
            }
            _ => panic!("Expected Unknown chunk"),
        }
    }

    #[test]
    fn test_output_item_done_reasoning_emits_unknown() {
        // Test that ResponseOutputItemDone with reasoning type emits Unknown
        // Final signature comes from response.completed
        let item_json = serde_json::json!({
            "type": "reasoning",
            "id": "rs_done_123",
            "encrypted_content": "encrypted_signature_from_done_event",
            "summary": [{"type": "summary_text", "text": "Some reasoning summary"}]
        });

        let event = OpenAIResponsesStreamEvent::ResponseOutputItemDone {
            item: item_json.clone(),
            output_index: 1,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should emit Unknown chunk
        assert_eq!(
            result.content.len(),
            1,
            "Expected exactly one content block"
        );
        match &result.content[0] {
            ContentBlockChunk::Unknown(unknown) => {
                assert_eq!(unknown.id, "1", "Expected output_index as id");
                assert_eq!(unknown.data, item_json, "Expected item data");
            }
            _ => panic!("Expected Unknown chunk, got {:?}", result.content[0]),
        }
    }

    #[test]
    fn test_output_item_done_reasoning_without_encrypted_content_emits_unknown() {
        // Test that ResponseOutputItemDone with reasoning but no encrypted_content emits Unknown
        let item_json = serde_json::json!({
            "type": "reasoning",
            "id": "rs_done_456",
            "summary": [{"type": "summary_text", "text": "Summary only"}]
        });

        let event = OpenAIResponsesStreamEvent::ResponseOutputItemDone {
            item: item_json.clone(),
            output_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should emit Unknown chunk even without encrypted_content
        assert_eq!(
            result.content.len(),
            1,
            "Expected exactly one content block"
        );
        match &result.content[0] {
            ContentBlockChunk::Unknown(unknown) => {
                assert_eq!(unknown.id, "0", "Expected output_index as id");
                assert_eq!(unknown.data, item_json, "Expected item data");
            }
            _ => panic!("Expected Unknown chunk"),
        }
    }

    #[test]
    fn test_output_item_done_non_reasoning_returns_none() {
        // Test that ResponseOutputItemDone with non-reasoning type returns None
        let item_json = serde_json::json!({
            "type": "function_call",
            "id": "fc_done_789",
            "name": "some_function",
            "arguments": "{}"
        });

        let event = OpenAIResponsesStreamEvent::ResponseOutputItemDone {
            item: item_json,
            output_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap();

        // Should return None for non-reasoning items
        assert!(
            result.is_none(),
            "Expected None for non-reasoning item.done event"
        );
    }

    #[test]
    fn test_function_call_done_conversion() {
        let event = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
            item_id: "fc_123".to_string(),
            arguments: r#"{"location": "NYC"}"#.to_string(),
            output_index: 0,
        };

        // Set up tool name from state (as it would be from output_item.added event)
        let mut tool_id = Some("fc_123".to_string());
        let mut tool_name = Some("get_weather".to_string());

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(result.content.len(), 1);
        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_123");
                // The done event doesn't send the raw_name (it was sent in output_item.added)
                assert_eq!(tool_call.raw_name, None);
                // The done event doesn't send arguments since they were already sent via deltas
                assert_eq!(tool_call.raw_arguments, "");
            }
            _ => panic!("Expected ToolCall chunk"),
        }
    }

    #[test]
    fn test_function_call_arguments_delta_conversion() {
        let event = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            delta: r#""value"}"#.to_string(),
            item_id: "fc_123".to_string(),
            output_index: 0,
        };

        // Set up the tool ID as it would be from a previous output_item.added event
        let mut tool_id = Some("fc_123".to_string());
        let mut tool_name = Some("my_function".to_string());

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(result.content.len(), 1);
        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_123");
                assert_eq!(tool_call.raw_name, None);
                assert_eq!(tool_call.raw_arguments, r#""value"}"#);
            }
            _ => panic!("Expected ToolCall chunk"),
        }
    }

    #[test]
    fn test_function_call_streaming_sequence() {
        // This test verifies the correct event sequence for tool call streaming:
        // 1. output_item.added - emits tool name and ID chunk
        // 2. function_call_arguments.delta - streams argument chunks
        // 3. function_call_arguments.done - marks the end (no name or arguments)

        let mut tool_id = None;
        let mut tool_name = None;

        // Step 1: output_item.added event
        let item_added_event = OpenAIResponsesStreamEvent::ResponseOutputItemAdded {
            item: serde_json::json!({
                "type": "function_call",
                "name": "get_weather",
                "id": "fc_xyz789",
                "arguments": ""
            }),
            output_index: 0,
        };

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json_1".to_string(),
            item_added_event,
            Duration::from_millis(10),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should emit a chunk with the tool name and ID
        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_xyz789");
                assert_eq!(tool_call.raw_name, Some("get_weather".to_string()));
                assert_eq!(tool_call.raw_arguments, "");
            }
            _ => panic!("Expected ToolCall chunk"),
        }
        // And should have captured metadata in state
        assert_eq!(tool_id, Some("fc_xyz789".to_string()));
        assert_eq!(tool_name, Some("get_weather".to_string()));

        // Step 2: function_call_arguments.delta event
        let delta_event = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            delta: r#"{"location": "#.to_string(),
            item_id: "fc_xyz789".to_string(),
            output_index: 0,
        };

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json_2".to_string(),
            delta_event,
            Duration::from_millis(20),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should emit a tool call chunk with the delta
        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_xyz789");
                assert_eq!(tool_call.raw_name, None);
                assert_eq!(tool_call.raw_arguments, r#"{"location": "#);
            }
            _ => panic!("Expected ToolCall chunk"),
        }

        // Step 3: Another delta
        let delta_event2 = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            delta: r#""San Francisco"}"#.to_string(),
            item_id: "fc_xyz789".to_string(),
            output_index: 0,
        };

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json_3".to_string(),
            delta_event2,
            Duration::from_millis(30),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_xyz789");
                assert_eq!(tool_call.raw_arguments, r#""San Francisco"}"#);
            }
            _ => panic!("Expected ToolCall chunk"),
        }

        // Step 4: function_call_arguments.done event
        let done_event = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDone {
            item_id: "fc_xyz789".to_string(),
            arguments: r#"{"location": "San Francisco"}"#.to_string(),
            output_index: 0,
        };

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json_4".to_string(),
            done_event,
            Duration::from_millis(40),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should emit a chunk marking the end of the function call
        // No name (already sent in output_item.added) and no arguments (already sent in deltas)
        match &result.content[0] {
            ContentBlockChunk::ToolCall(tool_call) => {
                assert_eq!(tool_call.id, "fc_xyz789");
                // No name - it was already sent in step 1
                assert_eq!(tool_call.raw_name, None);
                // No arguments - they were already sent in steps 2 and 3
                assert_eq!(tool_call.raw_arguments, "");
            }
            _ => panic!("Expected ToolCall chunk"),
        }
    }

    #[test]
    fn test_function_call_arguments_delta_without_tool_id() {
        // The delta must error only when it carries NO id at all: events that
        // provide `item_id` are attributed by it even without a preceding
        // `output_item.added` chunk (see the attribution regression test).
        let event = OpenAIResponsesStreamEvent::ResponseFunctionCallArgumentsDelta {
            delta: "delta".to_string(),
            item_id: String::new(),
            output_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        );

        assert!(result.is_err());
    }

    #[test]
    fn test_response_completed_conversion() {
        let usage_json = serde_json::json!({
            "input_tokens": 15,
            "output_tokens": 25
        });
        let response_json = serde_json::json!({
            "id": "resp_123",
            "status": "completed",
            "usage": usage_json
        });

        let event = OpenAIResponsesStreamEvent::ResponseCompleted {
            response: response_json,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let model_inference_id = Uuid::now_v7();
        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            model_inference_id,
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(result.content.len(), 0); // No content, just metadata
        assert_eq!(
            result.usage,
            Some(Usage {
                input_tokens: Some(15),
                output_tokens: Some(25),
                provider_cache_read_input_tokens: None,
                provider_cache_write_input_tokens: None,
                cost: None,
                currency: None,
            }),
            "expected usage to include provider raw_usage entries"
        );
        assert_eq!(
            result.raw_usage,
            Some(raw_usage_entries_from_value(
                model_inference_id,
                PROVIDER_TYPE,
                ApiType::Responses,
                usage_json,
            )),
            "expected raw_usage to include provider raw_usage entries"
        );
        assert_eq!(result.finish_reason, Some(FinishReason::Stop));
    }

    #[test]
    fn test_response_completed_with_null_incomplete_details_finishes_stop() {
        // DeepSeek includes `"incomplete_details": null` on successful
        // completion; the field being present must not be read as truncation.
        let usage_json = serde_json::json!({
            "input_tokens": 15,
            "output_tokens": 25
        });
        let response_json = serde_json::json!({
            "id": "resp_123",
            "status": "completed",
            "incomplete_details": null,
            "usage": usage_json
        });

        let event = OpenAIResponsesStreamEvent::ResponseCompleted {
            response: response_json,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(
            result.finish_reason,
            Some(FinishReason::Stop),
            "null incomplete_details on a completed response must not map to Length"
        );
    }

    #[test]
    fn test_response_completed_with_incomplete_details_object_finishes_length() {
        let usage_json = serde_json::json!({
            "input_tokens": 15,
            "output_tokens": 25
        });
        let response_json = serde_json::json!({
            "id": "resp_123",
            "status": "incomplete",
            "incomplete_details": { "reason": "max_output_tokens" },
            "usage": usage_json
        });

        let event = OpenAIResponsesStreamEvent::ResponseCompleted {
            response: response_json,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(
            result.finish_reason,
            Some(FinishReason::Length),
            "a non-null incomplete_details object must still map to Length"
        );
    }

    #[test]
    fn test_response_completed_with_reasoning_signature() {
        // Test that ResponseCompleted extracts final signature from reasoning items
        let usage_json = serde_json::json!({
            "input_tokens": 100,
            "output_tokens": 200
        });
        let response_json = serde_json::json!({
            "id": "resp_123",
            "status": "completed",
            "usage": usage_json,
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_final",
                    "encrypted_content": "final_authoritative_signature",
                    "summary": [{"type": "summary_text", "text": "Reasoning summary"}]
                },
                {
                    "type": "message",
                    "id": "msg_123",
                    "content": [{"type": "output_text", "text": "Hello"}]
                }
            ]
        });

        let event = OpenAIResponsesStreamEvent::ResponseCompleted {
            response: response_json,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let model_inference_id = Uuid::now_v7();
        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            model_inference_id,
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should have one ThoughtChunk with the final signature
        assert_eq!(
            result.content.len(),
            1,
            "Expected one content block for reasoning item"
        );
        match &result.content[0] {
            ContentBlockChunk::Thought(thought_chunk) => {
                assert_eq!(
                    thought_chunk.id, "0",
                    "Expected index 0 for first output item"
                );
                assert_eq!(
                    thought_chunk.signature,
                    Some("final_authoritative_signature".to_string()),
                    "Expected final signature from response.completed"
                );
                assert_eq!(thought_chunk.text, None);
                assert_eq!(thought_chunk.summary_text, None);
            }
            _ => panic!("Expected Thought chunk, got {:?}", result.content[0]),
        }

        // Should also have usage and finish_reason
        assert_eq!(
            result.usage,
            Some(Usage {
                input_tokens: Some(100),
                output_tokens: Some(200),
                provider_cache_read_input_tokens: None,
                provider_cache_write_input_tokens: None,
                cost: None,
                currency: None,
            })
        );
        assert_eq!(result.finish_reason, Some(FinishReason::Stop));
    }

    #[test]
    fn test_response_completed_reasoning_without_encrypted_content() {
        // Test that ResponseCompleted emits ThoughtChunk even without encrypted_content
        let response_json = serde_json::json!({
            "id": "resp_123",
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_no_sig",
                    "summary": [{"type": "summary_text", "text": "Summary only"}]
                }
            ]
        });

        let event = OpenAIResponsesStreamEvent::ResponseCompleted {
            response: response_json,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Should have ThoughtChunk with None signature
        assert_eq!(result.content.len(), 1);
        match &result.content[0] {
            ContentBlockChunk::Thought(thought_chunk) => {
                assert_eq!(
                    thought_chunk.signature, None,
                    "Expected None signature when encrypted_content is missing"
                );
            }
            _ => panic!("Expected Thought chunk"),
        }
    }

    #[test]
    fn test_response_incomplete_conversion() {
        let usage_json = serde_json::json!({
            "input_tokens": 10,
            "output_tokens": 100
        });
        let response_json = serde_json::json!({
            "id": "resp_123",
            "status": "incomplete",
            "incomplete_details": {
                "reason": "max_output_tokens"
            },
            "usage": usage_json
        });

        let event = OpenAIResponsesStreamEvent::ResponseIncomplete {
            response: response_json,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let model_inference_id = Uuid::now_v7();
        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            model_inference_id,
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        assert_eq!(result.finish_reason, Some(FinishReason::Length));
        assert_eq!(
            result.usage,
            Some(Usage {
                input_tokens: Some(10),
                output_tokens: Some(100),
                provider_cache_read_input_tokens: None,
                provider_cache_write_input_tokens: None,
                cost: None,
                currency: None,
            }),
            "expected usage to include provider raw_usage entries"
        );
        assert_eq!(
            result.raw_usage,
            Some(raw_usage_entries_from_value(
                model_inference_id,
                PROVIDER_TYPE,
                ApiType::Responses,
                usage_json,
            )),
            "expected raw_usage to include provider raw_usage entries"
        );
    }

    #[test]
    fn test_response_failed_conversion() {
        let response_json = serde_json::json!({
            "id": "resp_123",
            "status": "failed",
            "error": {
                "code": "server_error",
                "message": "Internal server error"
            }
        });

        let event = OpenAIResponsesStreamEvent::ResponseFailed {
            response: response_json,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        );

        assert!(result.is_err());
    }

    #[test]
    fn test_refusal_delta_conversion() {
        let event = OpenAIResponsesStreamEvent::ResponseRefusalDelta {
            delta: "I cannot help with that".to_string(),
            item_id: "msg_1".to_string(),
            output_index: 0,
            content_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        );

        assert!(result.is_err());
    }

    #[test]
    fn test_error_event_conversion() {
        let error_json = serde_json::json!({
            "code": "bad_request",
            "message": "Invalid parameters"
        });

        let event = OpenAIResponsesStreamEvent::Error { error: error_json };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        );

        assert!(result.is_err());
    }

    #[test]
    fn test_lifecycle_events_return_none() {
        let events = vec![
            OpenAIResponsesStreamEvent::ResponseCreated {
                response: serde_json::json!({}),
            },
            OpenAIResponsesStreamEvent::ResponseInProgress {
                response: serde_json::json!({}),
            },
            // Note: ResponseOutputItemAdded with function_call type now emits a chunk
            // so we test with a non-function_call item
            OpenAIResponsesStreamEvent::ResponseOutputItemAdded {
                item: serde_json::json!({"type": "message"}),
                output_index: 0,
            },
            OpenAIResponsesStreamEvent::ResponseOutputItemDone {
                item: serde_json::json!({}),
                output_index: 0,
            },
        ];

        let mut tool_id = None;
        let mut tool_name = None;

        for event in events {
            let result = openai_responses_to_tensorzero_chunk(
                "raw_json".to_string(),
                event,
                Duration::from_millis(100),
                &mut tool_id,
                &mut tool_name,
                false,
                "test_model",
                "test_provider",
                "",
                Uuid::now_v7(),
                PROVIDER_TYPE,
            )
            .unwrap();

            assert!(result.is_none(), "Lifecycle events should return None");
        }
    }

    #[test]
    fn test_unknown_event_type_with_discard_false() {
        // Test that unknown event types return Unknown chunks when discard_unknown_chunks=false
        let json = r#"{"type": "response.some_new_event", "data": "foo"}"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        assert!(matches!(event, OpenAIResponsesStreamEvent::Unknown));

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            json.to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap()
        .unwrap();

        // Unknown events should return an Unknown chunk
        assert_eq!(result.content.len(), 1);
        match &result.content[0] {
            ContentBlockChunk::Unknown(UnknownChunk { id, data, .. }) => {
                assert_eq!(id, "unknown");
                assert_eq!(
                    data.get("type").and_then(|v| v.as_str()),
                    Some("response.some_new_event")
                );
                assert_eq!(data.get("data").and_then(|v| v.as_str()), Some("foo"));
            }
            _ => panic!("Expected Unknown chunk"),
        }
    }

    #[test]
    fn test_unknown_event_type_with_discard_true() {
        // Test that unknown event types are skipped when discard_unknown_chunks=true
        let json = r#"{"type": "response.some_new_event", "data": "foo"}"#;

        let event: OpenAIResponsesStreamEvent = serde_json::from_str(json).unwrap();
        assert!(matches!(event, OpenAIResponsesStreamEvent::Unknown));

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            json.to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            true,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap();

        // Unknown events should return None when discarding
        assert!(
            result.is_none(),
            "Unknown events should be discarded when discard_unknown_chunks=true"
        );
    }

    #[test]
    fn test_malformed_json_in_stream() {
        // Test that completely malformed JSON doesn't parse but won't crash
        let json = r#"{"type": "response.created", "invalid json here"#;

        let result: Result<OpenAIResponsesStreamEvent, serde_json::Error> =
            serde_json::from_str(json);

        // Should fail to parse
        assert!(result.is_err());
    }

    #[test]
    fn test_deserialize_unknown_output_block() {
        // Test that unknown output block types (like web_search_call) are deserialized as FlattenUnknown::Unknown
        let json = r#"{
            "type": "web_search_call",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "test query"
            }
        }"#;

        let result: OpenAIResponsesOutput = serde_json::from_str(json).unwrap();

        match result {
            FlattenUnknown::Unknown(data) => {
                assert_eq!(
                    data.get("type").and_then(|v| v.as_str()),
                    Some("web_search_call")
                );
                assert_eq!(
                    data.get("status").and_then(|v| v.as_str()),
                    Some("completed")
                );
            }
            FlattenUnknown::Normal(_) => panic!("Expected FlattenUnknown::Unknown variant"),
        }
    }

    #[test]
    fn test_convert_unknown_block_to_content_block_output() {
        // Test that unknown blocks are converted to ContentBlockOutput::Unknown with proper model_provider_name
        let json = r#"{
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws_123",
                    "status": "completed"
                }
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 20
            }
        }"#;

        let response: OpenAIResponsesResponse = serde_json::from_str(json).unwrap();
        let generic_request = ModelInferenceRequest {
            inference_id: uuid::Uuid::now_v7(),
            messages: vec![],
            system: None,
            temperature: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stop_sequences: None,
            extra_body: Default::default(),
            extra_headers: Default::default(),
            fetch_and_encode_input_files_before_inference: false,
            extra_cache_key: None,
            ..Default::default()
        };

        let result = response.into_provider_response(
            Latency::NonStreaming {
                response_time: Duration::from_millis(100),
            },
            "test_request".to_string(),
            "test_response".to_string(),
            &generic_request,
            "test-model",
            "test-provider",
            Uuid::now_v7(),
        );

        assert!(result.is_ok());
        let provider_response = result.unwrap();
        assert_eq!(provider_response.output.len(), 1);

        match &provider_response.output[0] {
            ContentBlockOutput::Unknown(Unknown {
                data,
                model_name,
                provider_name,
            }) => {
                assert_eq!(
                    data.get("type").and_then(|v| v.as_str()),
                    Some("web_search_call")
                );
                assert_eq!(model_name.as_deref(), Some("test-model"));
                assert_eq!(provider_name.as_deref(), Some("test-provider"));
            }
            _ => panic!("Expected ContentBlockOutput::Unknown"),
        }
    }

    #[test]
    fn test_mixed_output_with_known_and_unknown_blocks() {
        // Test that responses with both known and unknown blocks are handled correctly
        let json = r#"{
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "msg_1",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Hello, world!"
                        }
                    ]
                },
                {
                    "type": "web_search_call",
                    "id": "ws_123",
                    "status": "completed",
                    "action": {
                        "type": "search",
                        "query": "test"
                    }
                },
                {
                    "type": "function_call",
                    "call_id": "fc_456",
                    "name": "get_weather",
                    "arguments": "{}"
                },
                {
                    "type": "another_unknown_type",
                    "custom_field": "custom_value"
                }
            ],
            "usage": {
                "input_tokens": 50,
                "output_tokens": 100
            }
        }"#;

        let response: OpenAIResponsesResponse = serde_json::from_str(json).unwrap();
        let generic_request = ModelInferenceRequest {
            inference_id: uuid::Uuid::now_v7(),
            messages: vec![],
            system: None,
            temperature: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stop_sequences: None,
            extra_body: Default::default(),
            extra_headers: Default::default(),
            fetch_and_encode_input_files_before_inference: false,
            extra_cache_key: None,
            ..Default::default()
        };

        let result = response.into_provider_response(
            Latency::NonStreaming {
                response_time: Duration::from_millis(100),
            },
            "test_request".to_string(),
            "test_response".to_string(),
            &generic_request,
            "gpt-5-nano",
            "openai",
            Uuid::now_v7(),
        );

        assert!(result.is_ok());
        let provider_response = result.unwrap();

        // Should have 4 output blocks: 1 text, 2 unknown, 1 tool call
        assert_eq!(provider_response.output.len(), 4);

        // First should be text
        match &provider_response.output[0] {
            ContentBlockOutput::Text(text) => {
                assert_eq!(text.text, "Hello, world!");
            }
            _ => panic!("Expected ContentBlockOutput::Text"),
        }

        // Second should be unknown (web_search_call)
        match &provider_response.output[1] {
            ContentBlockOutput::Unknown(Unknown { data, .. }) => {
                assert_eq!(
                    data.get("type").and_then(|v| v.as_str()),
                    Some("web_search_call")
                );
            }
            _ => panic!("Expected ContentBlockOutput::Unknown for web_search_call"),
        }

        // Third should be tool call
        match &provider_response.output[2] {
            ContentBlockOutput::ToolCall(tool_call) => {
                assert_eq!(tool_call.name, "get_weather");
                assert_eq!(tool_call.id, "fc_456");
            }
            _ => panic!("Expected ContentBlockOutput::ToolCall"),
        }

        // Fourth should be unknown (another_unknown_type)
        match &provider_response.output[3] {
            ContentBlockOutput::Unknown(Unknown {
                data,
                model_name,
                provider_name,
            }) => {
                assert_eq!(
                    data.get("type").and_then(|v| v.as_str()),
                    Some("another_unknown_type")
                );
                assert_eq!(
                    data.get("custom_field").and_then(|v| v.as_str()),
                    Some("custom_value")
                );
                assert_eq!(model_name.as_deref(), Some("gpt-5-nano"));
                assert_eq!(provider_name.as_deref(), Some("openai"));
            }
            _ => panic!("Expected ContentBlockOutput::Unknown for another_unknown_type"),
        }
    }

    #[gtest]
    #[tokio::test]
    async fn test_openai_responses_reasoning_effort_none_falls_back_to_lowest_supported() {
        let effort_sent_upstream = async |model: &str, effort: &str| {
            let request = ModelInferenceRequest {
                messages: vec![RequestMessage {
                    role: Role::User,
                    content: vec!["Test".to_string().into()],
                }],
                inference_params_v2: ChatCompletionInferenceParamsV2 {
                    reasoning_effort: Some(effort.to_string()),
                    ..Default::default()
                },
                ..Default::default()
            };
            let responses_request = OpenAIResponsesRequest::new(
                model,
                PROVIDER_TYPE,
                &request,
                false,
                &[],
                "test-model",
                "test-provider",
            )
            .await
            .expect("building the OpenAI Responses request should succeed");
            responses_request
                .reasoning
                .expect("`reasoning_effort` should set the Responses `reasoning` config")
                .effort
        };

        expect_that!(
            effort_sent_upstream("global.openai.gpt-6.2-sol", "none")
                .await
                .as_deref(),
            some(eq("low")),
            "`none` should become the lowest effort on the Responses API too"
        );
        expect_that!(
            effort_sent_upstream("global.openai.gpt-6.3-astra", "none")
                .await
                .as_deref(),
            some(eq("low")),
            "Bedrock GPT-6.3 Astra should fall back to `low` on the Responses API too"
        );
        expect_that!(
            effort_sent_upstream("global.openai.gpt-6.3-astra", "xhigh")
                .await
                .as_deref(),
            some(eq("xhigh")),
            "efforts other than `none` should pass through unchanged for GPT-6.3 Astra"
        );
        expect_that!(
            effort_sent_upstream("global.openai.gpt-6.2-sol", "medium")
                .await
                .as_deref(),
            some(eq("medium")),
            "efforts other than `none` should pass through unchanged"
        );
        expect_that!(
            effort_sent_upstream("gpt-5-nano", "none").await.as_deref(),
            some(eq("none")),
            "models outside the map should keep `none`"
        );
    }

    #[gtest]
    #[tokio::test]
    async fn test_prompt_cache_breakpoint_is_sent_on_the_marked_user_text() {
        let breakpoints = [PromptCacheBreakpoint {
            text: "Stable context".to_string(),
            breakpoint: serde_json::json!({"mode": "explicit"}),
        }];
        let request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            system: Some("Stable context".to_string()),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec![
                    "Stable context".to_string().into(),
                    "This turn's question".to_string().into(),
                ],
            }],
            function_type: FunctionType::Chat,
            prompt_cache_breakpoints: &breakpoints,
            ..Default::default()
        };

        let openai_responses_request = OpenAIResponsesRequest::new(
            "gpt-4o",
            PROVIDER_TYPE,
            &request,
            false,
            &[],
            "test-model",
            "test-provider",
        )
        .await
        .expect("request should build");
        let body =
            serde_json::to_value(&openai_responses_request).expect("request should serialize");

        // Only the user text the caller marked carries the mark: not the system
        // message with the same text, and not the unmarked user text.
        expect_that!(
            body["input"][0]["content"],
            eq(&serde_json::json!([{"type": "input_text", "text": "Stable context"}]))
        );
        expect_that!(
            body["input"][1]["content"],
            eq(&serde_json::json!([{
                "type": "input_text",
                "text": "Stable context",
                "prompt_cache_breakpoint": {"mode": "explicit"}
            }]))
        );
        expect_that!(
            body["input"][2]["content"],
            eq(&serde_json::json!([{"type": "input_text", "text": "This turn's question"}]))
        );
    }

    #[tokio::test]
    async fn test_openai_responses_apply_inference_params_called() {
        let logs_contain = crate::utils::testing::capture_logs();
        let request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["Test".to_string().into()],
            }],
            function_type: FunctionType::Chat,
            inference_params_v2: ChatCompletionInferenceParamsV2 {
                reasoning_effort: Some("high".to_string()),
                service_tier: None,
                thinking_budget_tokens: Some(1024),
                verbosity: Some("low".to_string()),
            },
            ..Default::default()
        };

        let openai_responses_request = OpenAIResponsesRequest::new(
            "gpt-4o",
            PROVIDER_TYPE,
            &request,
            false,
            &[],
            "test-model",
            "test-provider",
        )
        .await
        .expect("Failed to create OpenAI responses request");

        // `store` is always false on the wire: the gateway persists inference
        // data itself, so OpenAI-side storage is never wanted by default.
        assert!(!openai_responses_request.store);
        assert_eq!(
            serde_json::to_value(&openai_responses_request).unwrap()["store"],
            serde_json::json!(false)
        );

        // Verify that reasoning_effort is applied correctly
        assert!(openai_responses_request.reasoning.is_some());
        assert_eq!(
            openai_responses_request.reasoning.unwrap().effort,
            Some("high".to_string())
        );

        // Test that thinking_budget_tokens warns with tip about reasoning_effort
        assert!(logs_contain(
            "OpenAI Responses does not support the inference parameter `thinking_budget_tokens`, so it will be ignored. Tip: You might want to use `reasoning_effort` for this provider."
        ));

        // Verify that verbosity is applied correctly
        assert_eq!(
            openai_responses_request.text.verbosity,
            Some("low".to_string())
        );
    }

    #[test]
    fn test_input_image_serialization_with_detail() {
        use tensorzero_types::Detail;

        // Test serialization with detail: low
        let input_low = OpenAIResponsesInputMessageContent::InputImage {
            image_url: Cow::Borrowed("https://example.com/image.png"),
            detail: Some(Detail::Low),
        };
        let json_low = serde_json::to_value(&input_low).unwrap();
        assert_eq!(json_low["type"], "input_image");
        assert_eq!(json_low["image_url"], "https://example.com/image.png");
        assert_eq!(json_low["detail"], "low");

        // Test serialization with detail: high
        let input_high = OpenAIResponsesInputMessageContent::InputImage {
            image_url: Cow::Borrowed("https://example.com/image.png"),
            detail: Some(Detail::High),
        };
        let json_high = serde_json::to_value(&input_high).unwrap();
        assert_eq!(json_high["detail"], "high");

        // Test serialization with detail: auto
        let input_auto = OpenAIResponsesInputMessageContent::InputImage {
            image_url: Cow::Borrowed("https://example.com/image.png"),
            detail: Some(Detail::Auto),
        };
        let json_auto = serde_json::to_value(&input_auto).unwrap();
        assert_eq!(json_auto["detail"], "auto");

        // Test serialization with detail: None (should be omitted from JSON)
        let input_none = OpenAIResponsesInputMessageContent::InputImage {
            image_url: Cow::Borrowed("https://example.com/image.png"),
            detail: None,
        };
        let json_none = serde_json::to_value(&input_none).unwrap();
        assert_eq!(json_none["type"], "input_image");
        assert_eq!(json_none["image_url"], "https://example.com/image.png");
        assert!(json_none.get("detail").is_none());
    }

    #[tokio::test]
    async fn test_openai_responses_request_with_allowed_tools_auto() {
        use crate::providers::test_helpers::MULTI_TOOL_CONFIG;
        use std::borrow::Cow;
        use tensorzero_inference_types::ProviderToolCallConfig;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Create a tool config with explicit allowed_tools and auto tool choice
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.tool_choice = ToolChoice::Auto;
        tool_config.allowed_tools = AllowedTools {
            tools: vec!["get_temperature".to_string()],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["test".to_string().into()],
            }],
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let openai_responses_request = OpenAIResponsesRequest::new(
            "gpt-4o-2024-08-06",
            PROVIDER_TYPE,
            &request,
            false,
            &[],
            "test_model",
            "openai",
        )
        .await
        .unwrap();

        // Verify tool_choice is AllowedTools variant with Auto mode
        assert!(openai_responses_request.tool_choice.is_some());
        let tool_choice = openai_responses_request.tool_choice.unwrap();
        match tool_choice {
            OpenAIResponsesToolChoice::AllowedTools(allowed_tools) => {
                assert!(matches!(
                    allowed_tools.mode,
                    OpenAIResponsesAllowedToolsMode::Auto
                ));
                assert_eq!(allowed_tools.tools.len(), 1);
                match &allowed_tools.tools[0] {
                    OpenAIResponsesToolReference::Function { name } => {
                        assert_eq!(name, "get_temperature");
                    }
                }
            }
            _ => panic!("Expected AllowedTools variant"),
        }
    }

    #[tokio::test]
    async fn test_openai_responses_request_with_allowed_tools_required() {
        use crate::providers::test_helpers::MULTI_TOOL_CONFIG;
        use std::borrow::Cow;
        use tensorzero_inference_types::ProviderToolCallConfig;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Create a tool config with explicit allowed_tools and required tool choice
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.tool_choice = ToolChoice::Required;
        tool_config.allowed_tools = AllowedTools {
            tools: vec!["query_articles".to_string(), "get_temperature".to_string()],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["test".to_string().into()],
            }],
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let openai_responses_request = OpenAIResponsesRequest::new(
            "gpt-4o-2024-08-06",
            PROVIDER_TYPE,
            &request,
            false,
            &[],
            "test_model",
            "openai",
        )
        .await
        .unwrap();

        // Verify tool_choice is AllowedTools variant with Required mode
        assert!(openai_responses_request.tool_choice.is_some());
        let tool_choice = openai_responses_request.tool_choice.unwrap();
        match tool_choice {
            OpenAIResponsesToolChoice::AllowedTools(allowed_tools) => {
                assert!(matches!(
                    allowed_tools.mode,
                    OpenAIResponsesAllowedToolsMode::Required
                ));
                assert_eq!(allowed_tools.tools.len(), 2);
                let tool_names: Vec<String> = allowed_tools
                    .tools
                    .iter()
                    .map(|t| match t {
                        OpenAIResponsesToolReference::Function { name } => name.clone(),
                    })
                    .collect();
                assert!(tool_names.contains(&"query_articles".to_string()));
                assert!(tool_names.contains(&"get_temperature".to_string()));
            }
            _ => panic!("Expected AllowedTools variant"),
        }
    }

    #[tokio::test]
    async fn test_openai_responses_request_with_allowed_tools_none_tool_choice() {
        use crate::providers::test_helpers::MULTI_TOOL_CONFIG;
        use std::borrow::Cow;
        use tensorzero_inference_types::ProviderToolCallConfig;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Test that when tool_choice is None but allowed_tools is set,
        // we use AllowedTools variant with Auto mode
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.tool_choice = ToolChoice::None;
        tool_config.allowed_tools = AllowedTools {
            tools: vec!["get_temperature".to_string()],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["test".to_string().into()],
            }],
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let openai_responses_request = OpenAIResponsesRequest::new(
            "gpt-4o-2024-08-06",
            PROVIDER_TYPE,
            &request,
            false,
            &[],
            "test_model",
            "openai",
        )
        .await
        .unwrap();

        assert!(openai_responses_request.tool_choice.is_some());
        let tool_choice = openai_responses_request.tool_choice.unwrap();
        match tool_choice {
            OpenAIResponsesToolChoice::AllowedTools(allowed_tools) => {
                // ToolChoice::None with allowed_tools should map to Auto mode
                assert!(matches!(
                    allowed_tools.mode,
                    OpenAIResponsesAllowedToolsMode::Auto
                ));
            }
            _ => panic!("Expected AllowedTools variant"),
        }
    }

    #[tokio::test]
    async fn test_openai_responses_request_without_allowed_tools() {
        use crate::providers::test_helpers::MULTI_TOOL_CONFIG;
        use std::borrow::Cow;
        use tensorzero_inference_types::ProviderToolCallConfig;

        // Test that when allowed_tools is not set (FunctionDefault),
        // we use the regular tool_choice conversion
        let tool_config = MULTI_TOOL_CONFIG.clone();
        // MULTI_TOOL_CONFIG has ToolChoice::Required but no explicit allowed_tools

        let request = ModelInferenceRequest {
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["test".to_string().into()],
            }],
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let openai_responses_request = OpenAIResponsesRequest::new(
            "gpt-4o-2024-08-06",
            PROVIDER_TYPE,
            &request,
            false,
            &[],
            "test_model",
            "openai",
        )
        .await
        .unwrap();

        assert!(openai_responses_request.tool_choice.is_some());
        let tool_choice = openai_responses_request.tool_choice.unwrap();
        // Without allowed_tools, should use regular String variant
        match tool_choice {
            OpenAIResponsesToolChoice::String(OpenAIResponsesToolChoiceString::Required) => {
                // This is expected
            }
            _ => panic!("Expected String(Required) variant, got {tool_choice:?}"),
        }
    }

    #[gtest]
    #[tokio::test]
    async fn test_openai_responses_request_preserves_specific_tool_choice() {
        for explicit_allowed_tools in [false, true] {
            let mut tool_config = MULTI_TOOL_CONFIG.clone();
            tool_config.tool_choice = ToolChoice::Specific("get_temperature".to_owned());
            if explicit_allowed_tools {
                tool_config.allowed_tools = AllowedTools {
                    tools: vec!["get_temperature".to_owned()],
                    choice: AllowedToolsChoice::Explicit,
                };
            }
            let request = ModelInferenceRequest {
                tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
                ..Default::default()
            };
            let converted = OpenAIResponsesRequest::new(
                "deepseek-v4-flash",
                DEEPSEEK_PROVIDER_TYPE,
                &request,
                false,
                &[],
                "test_model",
                "deepseek",
            )
            .await
            .expect("specific tool request should convert");
            let serialized =
                serde_json::to_value(&converted).expect("provider request should serialize");
            expect_that!(
                serialized["tool_choice"],
                eq(&serde_json::json!({"type": "function", "name": "get_temperature"}))
            );
            expect_that!(converted.tools.len(), eq(2));
        }
    }

    #[tokio::test]
    async fn test_openai_responses_request_empty_allowed_tools_list() {
        use crate::providers::test_helpers::MULTI_TOOL_CONFIG;
        use std::borrow::Cow;
        use tensorzero_inference_types::ProviderToolCallConfig;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Test edge case: explicit allowed_tools but empty list
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.allowed_tools = AllowedTools {
            tools: vec![],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["test".to_string().into()],
            }],
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let openai_responses_request = OpenAIResponsesRequest::new(
            "gpt-4o-2024-08-06",
            PROVIDER_TYPE,
            &request,
            false,
            &[],
            "test_model",
            "openai",
        )
        .await
        .unwrap();

        assert!(openai_responses_request.tool_choice.is_some());
        let tool_choice = openai_responses_request.tool_choice.unwrap();
        match tool_choice {
            OpenAIResponsesToolChoice::AllowedTools(allowed_tools) => {
                assert_eq!(allowed_tools.tools.len(), 0);
            }
            _ => {
                panic!("Expected AllowedTools variant with empty list")
            }
        }
    }

    #[test]
    fn test_openai_responses_tool_choice_serialization_allowed_tools() {
        // Test that AllowedTools serializes correctly to match OpenAI spec
        let tool_choice = OpenAIResponsesToolChoice::AllowedTools(OpenAIResponsesAllowedTools {
            mode: OpenAIResponsesAllowedToolsMode::Required,
            tools: vec![
                OpenAIResponsesToolReference::Function {
                    name: "get_weather".to_string(),
                },
                OpenAIResponsesToolReference::Function {
                    name: "search".to_string(),
                },
            ],
            r#type: StaticTypeAllowedTools,
        });

        let json = serde_json::to_value(&tool_choice).unwrap();

        // Verify structure matches OpenAI spec
        assert_eq!(json["type"], "allowed_tools");
        assert_eq!(json["mode"], "required");
        assert_eq!(json["tools"].as_array().unwrap().len(), 2);
        assert_eq!(json["tools"][0]["type"], "function");
        assert_eq!(json["tools"][0]["name"], "get_weather");
        assert_eq!(json["tools"][1]["type"], "function");
        assert_eq!(json["tools"][1]["name"], "search");
    }

    #[gtest]
    fn test_deserialize_reasoning_text_delta_deepseek() {
        // DeepSeek streams full thinking text via `response.reasoning_text.*`
        // events (OpenAI uses `reasoning_summary_text.*`).
        let json = r#"{
            "type": "response.reasoning_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "Let me think step by step",
            "sequence_number": 5
        }"#;
        let event: OpenAIResponsesStreamEvent =
            serde_json::from_str(json).expect("reasoning_text.delta should deserialize");
        let OpenAIResponsesStreamEvent::ResponseReasoningTextDelta { delta, .. } = event else {
            panic!("expected ResponseReasoningTextDelta, got {event:?}");
        };
        expect_that!(delta, eq("Let me think step by step"));
    }

    #[gtest]
    fn test_deserialize_reasoning_text_delta_without_indices() {
        // Be lenient about missing index fields.
        let json = r#"{
            "type": "response.reasoning_text.delta",
            "delta": "thinking"
        }"#;
        let event: OpenAIResponsesStreamEvent =
            serde_json::from_str(json).expect("reasoning_text.delta without indices should parse");
        expect_that!(
            matches!(
                event,
                OpenAIResponsesStreamEvent::ResponseReasoningTextDelta { .. }
            ),
            eq(true)
        );
    }

    #[gtest]
    fn test_reasoning_text_delta_conversion() {
        let event = OpenAIResponsesStreamEvent::ResponseReasoningTextDelta {
            delta: "step one".to_string(),
            item_id: "rs_1".to_string(),
            output_index: 1,
            content_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .expect("conversion should succeed")
        .expect("delta should produce a chunk");

        assert_that!(result.content.len(), eq(1));
        let ContentBlockChunk::Thought(thought_chunk) = &result.content[0] else {
            panic!("Expected Thought chunk, got {:?}", result.content[0]);
        };
        // Full thinking text goes in `text` (not `summary_text`), mirroring the
        // DeepSeek chat `reasoning_content` handling.
        expect_that!(thought_chunk.text.as_deref(), some(eq("step one")));
        expect_that!(thought_chunk.summary_text, none());
        expect_that!(thought_chunk.id, eq("1"));
    }

    #[gtest]
    fn test_reasoning_text_done_is_skipped() {
        // `reasoning_text.done` repeats the full text already delivered via
        // deltas; emitting it would double the reasoning content.
        let event = OpenAIResponsesStreamEvent::ResponseReasoningTextDone {
            text: "full text".to_string(),
            item_id: "rs_1".to_string(),
            output_index: 0,
            content_index: 0,
        };

        let mut tool_id = None;
        let mut tool_name = None;

        let result = openai_responses_to_tensorzero_chunk(
            "raw_json".to_string(),
            event,
            Duration::from_millis(100),
            &mut tool_id,
            &mut tool_name,
            false,
            "test_model",
            "test_provider",
            "",
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .expect("conversion should succeed");
        expect_that!(result, none());
    }

    #[gtest]
    fn test_non_streaming_reasoning_content_maps_to_thought_text() {
        // DeepSeek non-streaming reasoning items carry the full thinking text
        // in `content` parts of type `reasoning_text`.
        let json = r#"{
            "output": [
                {
                    "id": "rs_1",
                    "type": "reasoning",
                    "summary": [],
                    "content": [
                        {"type": "reasoning_text", "text": "The user wants "},
                        {"type": "reasoning_text", "text": "a short answer."}
                    ]
                },
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "Answer.", "annotations": []}
                    ]
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }"#;

        let response: OpenAIResponsesResponse =
            serde_json::from_str(json).expect("DeepSeek-shaped response should deserialize");
        let generic_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            ..Default::default()
        };

        let provider_response = response
            .into_provider_response(
                Latency::NonStreaming {
                    response_time: Duration::from_millis(100),
                },
                "test_request".to_string(),
                "test_response".to_string(),
                &generic_request,
                "test-model",
                "test-provider",
                Uuid::now_v7(),
            )
            .expect("into_provider_response should succeed");

        assert_that!(provider_response.output.len(), eq(2));
        let ContentBlockOutput::Thought(thought) = &provider_response.output[0] else {
            panic!(
                "Expected Thought block, got {:?}",
                provider_response.output[0]
            );
        };
        expect_that!(
            thought.text.as_deref(),
            some(eq("The user wants a short answer."))
        );
    }

    #[test]
    fn test_openai_responses_tool_choice_serialization_string() {
        // Test that String variants serialize correctly
        let tool_choice_auto =
            OpenAIResponsesToolChoice::String(OpenAIResponsesToolChoiceString::Auto);
        let json_auto = serde_json::to_value(&tool_choice_auto).unwrap();
        assert_eq!(json_auto, "auto");

        let tool_choice_required =
            OpenAIResponsesToolChoice::String(OpenAIResponsesToolChoiceString::Required);
        let json_required = serde_json::to_value(&tool_choice_required).unwrap();
        assert_eq!(json_required, "required");

        let tool_choice_none =
            OpenAIResponsesToolChoice::String(OpenAIResponsesToolChoiceString::None);
        let json_none = serde_json::to_value(&tool_choice_none).unwrap();
        assert_eq!(json_none, "none");
    }
}
