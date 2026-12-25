// Modified by Delta-AI under Apache 2.0
use async_trait::async_trait;
use futures::future::try_join_all;
use futures::{Stream, StreamExt, TryStreamExt};
use lazy_static::lazy_static;
use reqwest::StatusCode;
use reqwest::multipart::{Form, Part};
use reqwest_sse_stream::Event;
use responses::stream_openai_responses;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::borrow::{Cow, ToOwned};
use std::collections::HashMap;
use std::io::Write;
use std::pin::Pin;
use std::time::Duration;
// TODO: Remove this import after migrating OpenAI streaming chunk types to `tensorzero-types-providers`
use tensorzero_types_providers::serde_util::empty_string_as_none;
use tokio::time::Instant;
use tracing::instrument;
use url::Url;
use uuid::Uuid;

use crate::providers::helpers::{
    InjectedResponse, convert_stream_error, inject_extra_request_data_and_send,
    inject_extra_request_data_and_send_eventsource_with_headers,
    inject_extra_request_data_and_send_with_headers,
};
use crate::providers::openai::responses::{
    OpenAIResponsesInput, OpenAIResponsesInputInner, OpenAIResponsesInputMessage,
    OpenAIResponsesInputMessageContent, OpenAIResponsesRequest, OpenAIResponsesResponse,
    get_responses_url,
};
use tensorzero_error::{
    DelayedError, DisplayOrDebugGateway, Error, ErrorDetails, IMPOSSIBLE_ERROR_MESSAGE,
    warn_discarded_thought_block,
};
use tensorzero_http::TensorzeroHttpClient;
use tensorzero_inference_types::EmbeddingEncodingFormat;
use tensorzero_inference_types::credentials::Credential;
use tensorzero_inference_types::credentials::{ModelProviderRequestInfo, ProviderInferenceRequest};
use tensorzero_inference_types::embeddings::{
    Embedding, EmbeddingInput, EmbeddingProvider, EmbeddingProviderRequestInfo,
    EmbeddingProviderResponse, EmbeddingRequest,
};
use tensorzero_inference_types::extra_body::FullExtraBodyConfig;
use tensorzero_inference_types::provider_trait::InferenceProvider;
use tensorzero_inference_types::raw_usage_entries_from_value;
use tensorzero_inference_types::utils::warn_inference_parameter_not_supported;
use tensorzero_inference_types::{BatchRequestRow, PollBatchInferenceResponse};
use tensorzero_inference_types::{
    ContentBlock, ContentBlockChunk, ContentBlockOutput, Latency, ModelInferenceRequest,
    ModelInferenceRequestJsonMode, PeekableProviderInferenceResponseStream,
    ProviderInferenceResponse, ProviderInferenceResponseArgs, ProviderInferenceResponseChunk,
    RequestMessage, TextChunk, Usage, {BatchStatus, StartBatchProviderInferenceResponse},
};
use tensorzero_inference_types::{FileUrl, LazyFile, LazyFileExt};
use tensorzero_inference_types::{FunctionToolDef, ProviderToolCallConfig};
use tensorzero_inference_types::{ProviderBatchInferenceOutput, ProviderBatchInferenceResponse};
use tensorzero_inference_types::{ProviderInferenceResponseStreamInner, ThoughtChunk};
use tensorzero_inference_types::{mime_type_to_audio_format, mime_type_to_ext};
use tensorzero_types::ApiType;
use tensorzero_types::Detail;
use tensorzero_types::ObjectStorageFile;
use tensorzero_types::inference_params::InferenceCredentials;
use tensorzero_types::inference_params::{ChatCompletionInferenceParamsV2, ServiceTier};
use tensorzero_types::{Role, Text, Thought, Unknown};

use tensorzero_inference_types::tool::FunctionTool;
use tensorzero_inference_types::{OpenAICustomTool, ToolCallChunk, ToolConfigRef};
use tensorzero_types::{File, ToolCall, ToolChoice, ToolResult, ToolResultPart};

use super::helpers::{JsonlBatchFileInfo, parse_jsonl_batch_file};
use tensorzero_inference_types::provider_trait::TensorZeroEventError;
use tensorzero_inference_types::provider_trait::WrappedProvider;

pub mod grader;
pub(crate) mod responses;

lazy_static! {
    pub static ref OPENAI_DEFAULT_BASE_URL: Url = {
        #[expect(clippy::expect_used)]
        Url::parse("https://api.openai.com/v1/").expect("Failed to parse OPENAI_DEFAULT_BASE_URL")
    };
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum AudioCompatibility {
    #[default]
    OpenAI,
    Alibaba,
    Volcengine,
}

tokio::task_local! {
    static AUDIO_COMPATIBILITY: AudioCompatibility;
}

fn audio_compatibility() -> AudioCompatibility {
    AUDIO_COMPATIBILITY
        .try_with(|value| *value)
        .unwrap_or_default()
}

const PROVIDER_NAME: &str = "OpenAI";
pub const PROVIDER_TYPE: &str = "openai";

type PreparedOpenAIToolsResult<'a> = (
    Option<Vec<OpenAITool<'a>>>,
    Option<OpenAIToolChoice<'a>>,
    Option<bool>,
);

#[derive(Debug, Default, Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
#[derive(ts_rs::TS)]
#[ts(export)]
pub enum OpenAIAPIType {
    #[default]
    ChatCompletions,
    Responses,
}

impl From<OpenAIAPIType> for ApiType {
    fn from(api_type: OpenAIAPIType) -> Self {
        match api_type {
            OpenAIAPIType::ChatCompletions => ApiType::ChatCompletions,
            OpenAIAPIType::Responses => ApiType::Responses,
        }
    }
}

/// Controls which OpenAI content block type to use for a given MIME type.
///
/// By default, TensorZero maps `image/*` → `image_url`, `audio/*` → `input_audio`,
/// and everything else → `file`. Some OpenAI-compatible providers (e.g. Vertex AI)
/// don't support `file` blocks but accept PDFs as `image_url`. Use
/// `content_type_overrides` on the provider config to override the default mapping.
#[derive(ts_rs::TS, Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum ContentBlockType {
    ImageUrl,
    File,
    InputAudio,
}

#[derive(ts_rs::TS, Debug, Serialize)]
#[ts(export)]
pub struct OpenAIProvider {
    model_name: String,
    api_base: Option<Url>,
    #[serde(skip)]
    credentials: OpenAICredentials,
    include_encrypted_reasoning: bool,
    api_type: OpenAIAPIType,
    provider_tools: Vec<Value>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    content_type_overrides: HashMap<String, ContentBlockType>,
    /// Provider-specific audio wire format; scoped to request preparation.
    #[serde(skip)]
    #[ts(skip)]
    audio_compatibility: AudioCompatibility,
    /// Set for endpoints whose Responses API does not honor structured-output
    /// constraints (e.g. Alibaba Bailian's `/compatible-mode/v1/responses`
    /// silently ignores `text.format`): an inbound Responses request that
    /// asks for a response format goes out over chat completions instead,
    /// where `response_format` is enforced.
    #[serde(skip)]
    #[ts(skip)]
    responses_structured_output_fallback_to_chat: bool,
    /// Set for endpoints whose Responses API accepts `text.format` `json_object`
    /// but rejects `json_schema` (Xiaomi MiMo returns
    /// `responses_feature_not_supported`). Strict schema requests go out over
    /// chat completions, where `response_format.json_schema` is enforced.
    /// `json_object` stays on the Responses API.
    #[serde(skip)]
    #[ts(skip)]
    responses_json_schema_fallback_to_chat: bool,
}

impl OpenAIProvider {
    pub fn new(
        model_name: String,
        api_base: Option<Url>,
        credentials: OpenAICredentials,
        api_type: OpenAIAPIType,
        include_encrypted_reasoning: bool,
        provider_tools: Vec<Value>,
        content_type_overrides: HashMap<String, ContentBlockType>,
    ) -> Result<Self, Error> {
        if !matches!(api_type, OpenAIAPIType::Responses) && include_encrypted_reasoning {
            return Err(Error::new(ErrorDetails::Config {
                message:
                    "include_encrypted_reasoning is only supported when api_type = \"responses\""
                        .to_string(),
            }));
        }
        // Check if the api_base has the `/chat/completions` suffix and warn if it does
        if let Some(api_base) = &api_base {
            check_api_base_suffix(api_base);
        }

        if !provider_tools.is_empty() && !matches!(api_type, OpenAIAPIType::Responses) {
            return Err(ErrorDetails::Config{message: "`provider_tools` are provided for an OpenAI provider but Responses API is not enabled. These will be ignored.".to_string()}.into());
        }

        // DashScope accepts HTTP URLs or data URLs, not OpenAI's bare base64.
        // Detect only official endpoints; custom Alibaba endpoints use the builder.
        let audio_compatibility = if api_base
            .as_ref()
            .and_then(Url::host_str)
            .is_some_and(|host| {
                host == "dashscope.aliyuncs.com"
                    || host.starts_with("dashscope-") && host.ends_with(".aliyuncs.com")
                    || host.ends_with(".maas.aliyuncs.com")
            }) {
            AudioCompatibility::Alibaba
        } else {
            AudioCompatibility::OpenAI
        };

        Ok(OpenAIProvider {
            model_name,
            api_base,
            credentials,

            include_encrypted_reasoning,
            api_type,

            provider_tools,
            content_type_overrides,
            audio_compatibility,
            responses_structured_output_fallback_to_chat: false,
            responses_json_schema_fallback_to_chat: false,
        })
    }

    pub fn with_responses_structured_output_fallback_to_chat(mut self) -> Self {
        self.responses_structured_output_fallback_to_chat = true;
        self
    }

    pub fn with_responses_json_schema_fallback_to_chat(mut self) -> Self {
        self.responses_json_schema_fallback_to_chat = true;
        self
    }

    pub fn responses_json_schema_fallback_to_chat(&self) -> bool {
        self.responses_json_schema_fallback_to_chat
    }

    pub fn with_volcengine_audio_compat(mut self) -> Self {
        self.audio_compatibility = AudioCompatibility::Volcengine;
        self
    }

    pub fn with_alibaba_audio_compat(mut self) -> Self {
        self.audio_compatibility = AudioCompatibility::Alibaba;
        self
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn api_type(&self) -> OpenAIAPIType {
        self.api_type
    }

    /// The protocol to use for this specific request: the inbound protocol
    /// preference (`request.requested_api_type`, set by the gateway's
    /// OpenAI-compatible endpoints) takes precedence so that
    /// `/openai/v1/responses` stays Responses outbound and
    /// `/openai/v1/chat/completions` stays chat outbound; otherwise the
    /// provider's configured `api_type` is used.
    fn effective_api_type(&self, request: &ModelInferenceRequest) -> OpenAIAPIType {
        let api_type = match request.requested_api_type {
            Some(ApiType::Responses) => OpenAIAPIType::Responses,
            Some(ApiType::ChatCompletions) => OpenAIAPIType::ChatCompletions,
            _ => self.api_type,
        };
        if api_type != OpenAIAPIType::Responses {
            return api_type;
        }
        // Endpoints flagged via `responses_structured_output_fallback_to_chat`
        // (e.g. Alibaba Bailian) silently ignore `text.format` on their
        // Responses API, so any structured-output request goes out over chat
        // completions, where `response_format` is enforced.
        if self.responses_structured_output_fallback_to_chat
            && (request.json_mode != ModelInferenceRequestJsonMode::Off
                || request.output_schema.is_some())
        {
            tracing::warn!(
                provider_model_name = %self.model_name,
                "This provider's Responses API does not support structured output \
                 (json_schema / text.format is ignored); downgrading the outbound \
                 request to chat completions where response_format is honored \
                 (config: responses_structured_output_fallback_to_chat)"
            );
            return OpenAIAPIType::ChatCompletions;
        }
        // Endpoints flagged via `responses_json_schema_fallback_to_chat`
        // (Xiaomi MiMo) accept `text.format` `json_object` but reject
        // `json_schema` with HTTP 400. Only strict schema requests move to
        // chat completions; JSON mode stays on the Responses API.
        if self.responses_json_schema_fallback_to_chat
            && request.json_mode == ModelInferenceRequestJsonMode::Strict
            && request.output_schema.is_some()
        {
            tracing::warn!(
                provider_model_name = %self.model_name,
                "This provider's Responses API rejects text.format json_schema \
                 (only text and json_object are allowed); downgrading the outbound \
                 request to chat completions where response_format json_schema is \
                 enforced (config: responses_json_schema_fallback_to_chat)"
            );
            return OpenAIAPIType::ChatCompletions;
        }
        OpenAIAPIType::Responses
    }

    /// Builds the outbound body for `api_type`. `InferenceProvider::infer`
    /// passes the effective (request-aware) type; the `WrappedProvider`
    /// entry point passes the configured type.
    async fn make_body_with_api_type<'a>(
        &'a self,
        request: &'a ModelInferenceRequest<'a>,
        model_name: &str,
        provider_name: &str,
        api_type: OpenAIAPIType,
    ) -> Result<serde_json::Value, Error> {
        match api_type {
            OpenAIAPIType::Responses => Ok(serde_json::to_value(
                OpenAIResponsesRequest::new(
                    &self.model_name,
                    PROVIDER_TYPE,
                    request,
                    self.include_encrypted_reasoning,
                    &self.provider_tools,
                    model_name,
                    provider_name,
                )
                .await?,
            )
            .map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!(
                        "Error serializing OpenAI request: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                })
            })?),
            OpenAIAPIType::ChatCompletions => Ok(serde_json::to_value(
                AUDIO_COMPATIBILITY
                    .scope(
                        self.audio_compatibility,
                        OpenAIRequest::new(
                            &self.model_name,
                            request,
                            Some(&self.content_type_overrides),
                        ),
                    )
                    .await?,
            )
            .map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!(
                        "Error serializing OpenAI request: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                })
            })?),
        }
    }

    /// Returns whether this OpenAI provider supports provider tools.
    /// Only the Responses API supports provider tools.
    pub fn supports_provider_tools(&self) -> bool {
        matches!(self.api_type, OpenAIAPIType::Responses)
    }

    pub fn provider_tools(&self) -> &[Value] {
        &self.provider_tools
    }
}

/// Checks if the provided OpenAI API base URL has `/chat/completions` suffix and warns if it does.
///
/// This check exists because a common mistake when configuring OpenAI API endpoints is to include
/// `/chat/completions` in the base URL. The gateway automatically appends this path when making requests,
/// so including it in the base URL results in an invalid endpoint like:
/// `http://localhost:1234/v1/chat/completions/chat/completions`
///
/// For example:
/// - Correct: `http://localhost:1234/v1` or `http://localhost:1234/openai/v1/`
/// - Incorrect: `http://localhost:1234/v1/chat/completions`
pub fn check_api_base_suffix(api_base: &Url) {
    let path = api_base.path();
    if path.ends_with("/chat/completions") || path.ends_with("/chat/completions/") {
        tracing::warn!(
            "The gateway automatically appends `/chat/completions` to the `api_base`. You provided `{api_base}` which is likely incorrect. Please remove the `/chat/completions` suffix from `api_base`.",
        );
    }
}

#[derive(Clone, Debug)]
pub enum OpenAICredentials {
    Static(SecretString),
    Dynamic(String),
    None,
    WithFallback {
        default: Box<OpenAICredentials>,
        fallback: Box<OpenAICredentials>,
    },
}

impl TryFrom<Credential> for OpenAICredentials {
    type Error = Error;

    fn try_from(credentials: Credential) -> Result<Self, Error> {
        match credentials {
            Credential::Static(key) => Ok(OpenAICredentials::Static(key)),
            Credential::Dynamic(key_name) => Ok(OpenAICredentials::Dynamic(key_name)),
            Credential::None => Ok(OpenAICredentials::None),
            Credential::Missing => Ok(OpenAICredentials::None),
            Credential::WithFallback { default, fallback } => Ok(OpenAICredentials::WithFallback {
                default: Box::new((*default).try_into()?),
                fallback: Box::new((*fallback).try_into()?),
            }),
            _ => Err(Error::new(ErrorDetails::Config {
                message: "Invalid api_key_location for OpenAI provider".to_string(),
            })),
        }
    }
}

impl OpenAICredentials {
    pub fn get_api_key<'a>(
        &'a self,
        dynamic_api_keys: &'a InferenceCredentials,
    ) -> Result<Option<&'a SecretString>, DelayedError> {
        match self {
            OpenAICredentials::Static(api_key) => Ok(Some(api_key)),
            OpenAICredentials::Dynamic(key_name) => {
                Some(dynamic_api_keys.get(key_name).ok_or_else(|| {
                    DelayedError::new(ErrorDetails::ApiKeyMissing {
                        provider_name: PROVIDER_NAME.to_string(),
                        message: format!("Dynamic api key `{key_name}` is missing"),
                    })
                }))
                .transpose()
            }
            OpenAICredentials::WithFallback { default, fallback } => {
                // Try default first, fall back to fallback if it fails
                match default.get_api_key(dynamic_api_keys) {
                    Ok(key) => Ok(key),
                    Err(e) => {
                        e.log_at_level(
                            "Using fallback credential, as default credential is unavailable: ",
                            tracing::Level::WARN,
                        );
                        fallback.get_api_key(dynamic_api_keys)
                    }
                }
            }
            OpenAICredentials::None => Ok(None),
        }
    }
}

#[async_trait]
impl WrappedProvider for OpenAIProvider {
    fn thought_block_provider_type_suffix(&self) -> Cow<'static, str> {
        Cow::Borrowed("openai")
    }

    async fn make_body<'a>(
        &'a self,
        ProviderInferenceRequest {
            request,
            provider_name,
            model_name,
            model_inference_id: _,
        }: ProviderInferenceRequest<'a>,
    ) -> Result<serde_json::Value, Error> {
        // This is also the WrappedProvider entry point used by hosting
        // providers (e.g. AWS SageMaker). Those endpoints only speak the
        // protocol declared by the configured `api_type`, so the per-request
        // inbound preference must not upgrade them.
        self.make_body_with_api_type(request, model_name, provider_name, self.api_type)
            .await
    }

    fn parse_response(
        &self,
        request: &ModelInferenceRequest,
        raw_request: String,
        raw_response: String,
        latency: Latency,
        model_name: &str,
        provider_name: &str,
        model_inference_id: Uuid,
    ) -> Result<ProviderInferenceResponse, Error> {
        // WrappedProvider entry point (used by hosting providers such as AWS
        // SageMaker): the hosted endpoint only speaks the configured
        // `api_type`, so the per-request inbound preference must not change
        // how its responses are parsed.
        let api_type = self.api_type;
        match api_type {
            OpenAIAPIType::Responses => {
                // TODO - include 'responses' somewhere in the error message
                let response: OpenAIResponsesResponse = serde_json::from_str(&raw_response)
                    .map_err(|e| {
                        Error::new(ErrorDetails::InferenceServer {
                            message: format!(
                                "Error parsing JSON response: {}",
                                DisplayOrDebugGateway::new(e)
                            ),
                            raw_request: Some(raw_request.clone()),
                            raw_response: Some(raw_response.clone()),
                            provider_type: PROVIDER_TYPE.to_string(),
                            api_type: api_type.into(),
                        })
                    })?;

                response.into_provider_response(
                    latency,
                    raw_request,
                    raw_response.clone(),
                    request,
                    model_name,
                    provider_name,
                    model_inference_id,
                )
            }
            OpenAIAPIType::ChatCompletions => {
                let response = serde_json::from_str(&raw_response).map_err(|e| {
                    Error::new(ErrorDetails::InferenceServer {
                        message: format!(
                            "Error parsing JSON response: {}",
                            DisplayOrDebugGateway::new(e)
                        ),
                        raw_request: Some(raw_request.clone()),
                        raw_response: Some(raw_response.clone()),
                        provider_type: PROVIDER_TYPE.to_string(),
                        api_type: api_type.into(),
                    })
                })?;

                OpenAIResponseWithMetadata {
                    response,
                    raw_response,
                    latency,
                    raw_request,
                    generic_request: request,
                    model_inference_id,
                }
                .try_into()
            }
        }
    }

    fn stream_events(
        &self,
        event_source: Pin<
            Box<dyn Stream<Item = Result<Event, TensorZeroEventError>> + Send + 'static>,
        >,
        start_time: Instant,
        raw_request: &str,
        model_inference_id: Uuid,
    ) -> ProviderInferenceResponseStreamInner {
        // No per-request protocol preference is available in this context
        // (used by the AWS SageMaker wrapper), so follow the configured
        // `api_type` instead of always streaming as chat completions.
        match self.api_type {
            OpenAIAPIType::Responses => stream_openai_responses(
                PROVIDER_TYPE.to_string(),
                model_inference_id,
                event_source,
                start_time,
                false,
                "",
                "",
                None,
                raw_request,
            ),
            OpenAIAPIType::ChatCompletions => stream_openai(
                PROVIDER_TYPE.to_string(),
                model_inference_id,
                event_source,
                start_time,
                None,
                raw_request,
            ),
        }
    }
}

impl InferenceProvider for OpenAIProvider {
    async fn infer<'a>(
        &'a self,
        request: ProviderInferenceRequest<'a>,
        http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
        model_provider: &'a ModelProviderRequestInfo,
    ) -> Result<ProviderInferenceResponse, Error> {
        let openai_api_type = self.effective_api_type(request.request);
        let request_url = match openai_api_type {
            OpenAIAPIType::Responses => {
                get_responses_url(self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL))?
            }
            OpenAIAPIType::ChatCompletions => {
                get_chat_url(self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL))?
            }
        };
        let api_key = self
            .credentials
            .get_api_key(dynamic_api_keys)
            .map_err(|e| e.log())?;
        let start_time = Instant::now();
        let request_body = self
            .make_body_with_api_type(
                request.request,
                request.model_name,
                request.provider_name,
                openai_api_type,
            )
            .await?;
        let mut request_builder = http_client.post(request_url);

        if let Some(api_key) = api_key {
            request_builder = request_builder.bearer_auth(api_key.expose_secret());
        }

        let api_type: ApiType = openai_api_type.into();
        let InjectedResponse {
            response: res,
            raw_request,
            headers,
        } = inject_extra_request_data_and_send_with_headers(
            PROVIDER_TYPE,
            api_type,
            &request.request.extra_body,
            &request.request.extra_headers,
            model_provider,
            request.model_name,
            request_body,
            request_builder,
        )
        .await
        .map_err(|(e, headers)| {
            let request_id = headers.as_ref().and_then(extract_request_id);
            with_request_id(e, request_id.as_deref())
        })?;

        let status = res.status();
        let request_id = extract_request_id(&headers);

        if status.is_success() {
            let raw_response = res.text().await.map_err(|e| {
                Error::new(ErrorDetails::InferenceServer {
                    message: format!(
                        "Error parsing text response: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                    raw_request: Some(raw_request.clone()),
                    raw_response: None,
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type,
                })
            })?;

            match openai_api_type {
                OpenAIAPIType::Responses => {
                    let response: OpenAIResponsesResponse = serde_json::from_str(&raw_response)
                        .map_err(|e| {
                            Error::new(ErrorDetails::InferenceServer {
                                message: format!(
                                    "Error parsing JSON response: {}",
                                    DisplayOrDebugGateway::new(e)
                                ),
                                raw_request: Some(raw_request.clone()),
                                raw_response: Some(raw_response.clone()),
                                provider_type: PROVIDER_TYPE.to_string(),
                                api_type,
                            })
                        })?;
                    let latency = Latency::NonStreaming {
                        response_time: start_time.elapsed(),
                    };
                    response.into_provider_response(
                        latency,
                        raw_request,
                        raw_response.clone(),
                        request.request,
                        request.model_name,
                        request.provider_name,
                        request.model_inference_id,
                    )
                }
                OpenAIAPIType::ChatCompletions => {
                    let response = serde_json::from_str(&raw_response).map_err(|e| {
                        Error::new(ErrorDetails::InferenceServer {
                            message: format!(
                                "Error parsing JSON response: {}",
                                DisplayOrDebugGateway::new(e)
                            ),
                            raw_request: Some(raw_request.clone()),
                            raw_response: Some(raw_response.clone()),
                            provider_type: PROVIDER_TYPE.to_string(),
                            api_type,
                        })
                    })?;

                    let latency = Latency::NonStreaming {
                        response_time: start_time.elapsed(),
                    };
                    Ok(OpenAIResponseWithMetadata {
                        response,
                        raw_response,
                        latency,
                        raw_request: raw_request.clone(),
                        generic_request: request.request,
                        model_inference_id: request.model_inference_id,
                    }
                    .try_into()?)
                }
            }
            .inspect(|response: &ProviderInferenceResponse| {
                if response.output.is_empty() {
                    tracing::warn!(
                        provider = %PROVIDER_TYPE,
                        request_id = request_id.as_deref(),
                        "OpenAI non-streaming response returned no content blocks"
                    );
                }
            })
        } else {
            let raw_response = res.text().await.map_err(|e| {
                Error::new(ErrorDetails::InferenceServer {
                    message: format!(
                        "Error parsing error response: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                    raw_request: Some(raw_request.clone()),
                    raw_response: None,
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type,
                })
            })?;
            Err(handle_openai_error(
                &raw_request,
                status,
                &raw_response,
                PROVIDER_TYPE,
                request_id.as_deref(),
                api_type,
            ))
        }
    }

    async fn infer_stream<'a>(
        &'a self,
        ProviderInferenceRequest {
            request,
            provider_name,
            model_name,
            model_inference_id,
        }: ProviderInferenceRequest<'a>,
        http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
        model_provider: &'a ModelProviderRequestInfo,
    ) -> Result<(PeekableProviderInferenceResponseStream, String), Error> {
        let api_key = self
            .credentials
            .get_api_key(dynamic_api_keys)
            .map_err(|e| e.log())?;
        let start_time = Instant::now();

        match self.effective_api_type(request) {
            OpenAIAPIType::Responses => {
                let request_url =
                    get_responses_url(self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL))?;

                let request_body = serde_json::to_value(
                    OpenAIResponsesRequest::new(
                        &self.model_name,
                        PROVIDER_TYPE,
                        request,
                        self.include_encrypted_reasoning,
                        &self.provider_tools,
                        model_name,
                        provider_name,
                    )
                    .await?,
                )
                .map_err(|e| {
                    Error::new(ErrorDetails::Serialization {
                        message: format!(
                            "Error serializing OpenAI Responses request: {}",
                            DisplayOrDebugGateway::new(e)
                        ),
                    })
                })?;

                let mut request_builder = http_client.post(request_url);
                if let Some(api_key) = api_key {
                    request_builder = request_builder.bearer_auth(api_key.expose_secret());
                }

                let InjectedResponse {
                    response: event_source,
                    raw_request,
                    headers,
                } = inject_extra_request_data_and_send_eventsource_with_headers(
                    PROVIDER_TYPE,
                    ApiType::Responses,
                    &request.extra_body,
                    &request.extra_headers,
                    model_provider,
                    model_name,
                    request_body,
                    request_builder,
                )
                .await
                .map_err(|(e, headers)| {
                    let request_id = headers.as_ref().and_then(extract_request_id);
                    with_request_id(e, request_id.as_deref())
                })?;

                let request_id = extract_request_id(&headers);
                let stream = stream_openai_responses(
                    PROVIDER_TYPE.to_string(),
                    model_inference_id,
                    event_source.map_err(TensorZeroEventError::EventSource),
                    start_time,
                    model_provider.discard_unknown_chunks,
                    model_name,
                    provider_name,
                    request_id,
                    &raw_request,
                )
                .peekable();
                Ok((stream, raw_request))
            }
            OpenAIAPIType::ChatCompletions => {
                // Use Chat Completions API for streaming
                let request_url =
                    get_chat_url(self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL))?;

                let request_body = serde_json::to_value(
                    AUDIO_COMPATIBILITY
                        .scope(
                            self.audio_compatibility,
                            OpenAIRequest::new(
                                &self.model_name,
                                request,
                                Some(&self.content_type_overrides),
                            ),
                        )
                        .await?,
                )
                .map_err(|e| {
                    Error::new(ErrorDetails::Serialization {
                        message: format!(
                            "Error serializing OpenAI request: {}",
                            DisplayOrDebugGateway::new(e)
                        ),
                    })
                })?;

                let mut request_builder = http_client.post(request_url);
                if let Some(api_key) = api_key {
                    request_builder = request_builder.bearer_auth(api_key.expose_secret());
                }

                let InjectedResponse {
                    response: event_source,
                    raw_request,
                    headers,
                } = inject_extra_request_data_and_send_eventsource_with_headers(
                    PROVIDER_TYPE,
                    ApiType::ChatCompletions,
                    &request.extra_body,
                    &request.extra_headers,
                    model_provider,
                    model_name,
                    request_body,
                    request_builder,
                )
                .await
                .map_err(|(e, headers)| {
                    let request_id = headers.as_ref().and_then(extract_request_id);
                    with_request_id(e, request_id.as_deref())
                })?;

                let request_id = extract_request_id(&headers);
                let stream = stream_openai(
                    PROVIDER_TYPE.to_string(),
                    model_inference_id,
                    event_source.map_err(TensorZeroEventError::EventSource),
                    start_time,
                    request_id,
                    &raw_request,
                )
                .peekable();
                Ok((stream, raw_request))
            }
        }
    }

    /// 1. Upload the requests to OpenAI as a File
    /// 2. Start the batch inference
    ///    We do them in sequence here.
    async fn start_batch_inference<'a>(
        &'a self,
        requests: &'a [ModelInferenceRequest<'_>],
        client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
    ) -> Result<StartBatchProviderInferenceResponse, Error> {
        // A batch file targets a single endpoint, so pick the protocol once for
        // the whole batch: an explicit per-request protocol (protocol
        // preservation) wins, otherwise the provider `api_type` config applies.
        // Rows currently all carry the same `requested_api_type` (the batch
        // entrypoint leaves it unset); if that ever changes, refuse instead of
        // silently letting one row's preference decide for the whole file.
        let batch_api_type = requests
            .first()
            .map(|request| self.effective_api_type(request))
            .unwrap_or(self.api_type);
        if requests
            .iter()
            .any(|request| self.effective_api_type(request) != batch_api_type)
        {
            return Err(Error::new(ErrorDetails::InternalError {
                message: "Batch rows disagree on the requested API type; a batch file must \
                          target a single endpoint."
                    .to_string(),
            }));
        }
        let api_type: ApiType = batch_api_type.into();
        let api_key = self
            .credentials
            .get_api_key(dynamic_api_keys)
            .map_err(|e| e.log())?;
        let mut batch_requests = Vec::with_capacity(requests.len());
        for request in requests {
            batch_requests.push(
                OpenAIBatchFileInput::new(
                    request.inference_id,
                    &self.model_name,
                    request,
                    batch_api_type,
                    self.include_encrypted_reasoning,
                    &self.provider_tools,
                )
                .await?,
            );
        }
        let raw_requests: Result<Vec<String>, serde_json::Error> = batch_requests
            .iter()
            .map(|b| serde_json::to_string(&b.body))
            .collect();
        let raw_requests = raw_requests.map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: e.to_string(),
            })
        })?;
        let file_id = upload_openai_file(
            &batch_requests,
            client,
            api_key,
            self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL),
            "batch".to_string(),
        )
        .await?;
        let batch_endpoint = match batch_api_type {
            OpenAIAPIType::Responses => "/v1/responses",
            OpenAIAPIType::ChatCompletions => "/v1/chat/completions",
        };
        let batch_request = OpenAIBatchRequest::new(&file_id, batch_endpoint);
        let raw_request = serde_json::to_string(&batch_request).map_err(|_| Error::new(ErrorDetails::Serialization { message: "Error serializing OpenAI batch request. This should never happen. Please file a bug report: https://github.com/tensorzero/tensorzero/issues/new".to_string() }))?;
        let request_url =
            get_batch_url(self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL))?;
        let mut request_builder = client.post(request_url);
        if let Some(api_key) = api_key {
            request_builder = request_builder.bearer_auth(api_key.expose_secret());
        }
        // Now let's actually start the batch inference
        let res = request_builder
            .json(&batch_request)
            .send()
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InferenceClient {
                    status_code: e.status(),
                    message: format!(
                        "Error sending request to OpenAI: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type,
                    raw_request: Some(serde_json::to_string(&batch_request).unwrap_or_default()),
                    raw_response: None,
                })
            })?;
        let text = res.text().await.map_err(|e| {
            Error::new(ErrorDetails::InferenceServer {
                message: format!(
                    "Error retrieving batch response: {}",
                    DisplayOrDebugGateway::new(e)
                ),
                raw_request: Some(serde_json::to_string(&batch_request).unwrap_or_default()),
                raw_response: None,
                provider_type: PROVIDER_TYPE.to_string(),
                api_type,
            })
        })?;
        let response: OpenAIBatchResponse = serde_json::from_str(&text).map_err(|e| {
            Error::new(ErrorDetails::InferenceServer {
                message: format!("Error parsing JSON response: {e}, text: {text}"),
                raw_request: Some(serde_json::to_string(&batch_request).unwrap_or_default()),
                raw_response: Some(text.clone()),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type,
            })
        })?;
        let batch_params = OpenAIBatchParams {
            file_id: Cow::Owned(file_id),
            batch_id: Cow::Owned(response.id),
        };
        let batch_params = serde_json::to_value(batch_params).map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!(
                    "Error serializing OpenAI batch params: {}",
                    DisplayOrDebugGateway::new(e)
                ),
            })
        })?;
        let errors = match response.errors {
            Some(errors) => errors
                .data
                .into_iter()
                .map(|error| {
                    serde_json::to_value(&error).map_err(|e| {
                        Error::new(ErrorDetails::Serialization {
                            message: format!(
                                "Error serializing batch error: {}",
                                DisplayOrDebugGateway::new(e)
                            ),
                        })
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            None => vec![],
        };
        Ok(StartBatchProviderInferenceResponse {
            batch_id: Uuid::now_v7(),
            batch_params,
            raw_requests,
            raw_request,
            raw_response: text,
            status: BatchStatus::Pending,
            errors,
        })
    }

    #[instrument(skip_all, fields(batch_request = ?batch_request))]
    async fn poll_batch_inference<'a>(
        &'a self,
        batch_request: &'a BatchRequestRow<'a>,
        http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
    ) -> Result<PollBatchInferenceResponse, Error> {
        let api_type: ApiType = self.api_type.into();
        let batch_params = OpenAIBatchParams::from_ref(&batch_request.batch_params)?;
        let mut request_url =
            get_batch_url(self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL))?;
        request_url
            .path_segments_mut()
            .map_err(|()| {
                Error::new(ErrorDetails::Inference {
                    message: "Failed to get mutable path segments".to_string(),
                })
            })?
            .push(&batch_params.batch_id);
        let api_key = self
            .credentials
            .get_api_key(dynamic_api_keys)
            .map_err(|e| e.log())?;
        let raw_request = request_url.to_string();
        let mut request_builder = http_client.get(request_url);
        if let Some(api_key) = api_key {
            request_builder = request_builder.bearer_auth(api_key.expose_secret());
        }
        let res = request_builder.send().await.map_err(|e| {
            Error::new(ErrorDetails::InferenceClient {
                status_code: e.status(),
                message: format!(
                    "Error sending request to OpenAI: {}",
                    DisplayOrDebugGateway::new(e)
                ),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type,
                raw_request: Some(serde_json::to_string(&batch_request).unwrap_or_default()),
                raw_response: None,
            })
        })?;
        let text = res.text().await.map_err(|e| {
            Error::new(ErrorDetails::InferenceServer {
                message: format!(
                    "Error parsing JSON response: {}",
                    DisplayOrDebugGateway::new(e)
                ),
                raw_request: Some(serde_json::to_string(&batch_request).unwrap_or_default()),
                raw_response: None,
                provider_type: PROVIDER_TYPE.to_string(),
                api_type,
            })
        })?;
        let response: OpenAIBatchResponse = match serde_json::from_str(&text) {
            Ok(response) => response,
            Err(e) => {
                // The response didn't match the expected batch status schema.
                // This can happen when the batch was deleted and the API returns
                // an error JSON, or due to other unexpected response formats.
                tracing::warn!(
                    "Failed to deserialize OpenAI batch response as OpenAIBatchResponse: {e}. \
                     Raw response: {text}"
                );
                return Ok(PollBatchInferenceResponse::Failed {
                    raw_request,
                    raw_response: text,
                });
            }
        };
        let status: BatchStatus = response.status.into();
        let raw_response = text;
        match status {
            BatchStatus::Pending => Ok(PollBatchInferenceResponse::Pending {
                raw_request,
                raw_response,
            }),
            BatchStatus::Completed => {
                // If error_file_id is set but there's no output_file_id, the entire
                // batch failed — no usable results exist. If both are set, it's a
                // partial failure and we should still process the available output.
                if response.error_file_id.is_some() && response.output_file_id.is_none() {
                    tracing::warn!(
                        "OpenAI batch completed with error_file_id but no output_file_id. \
                         Marking as failed. Raw response: {raw_response}"
                    );
                    return Ok(PollBatchInferenceResponse::Failed {
                        raw_request,
                        raw_response,
                    });
                }
                let output_file_id = response.output_file_id.as_ref().ok_or_else(|| {
                    Error::new(ErrorDetails::InferenceServer {
                        message: "Output file ID is missing".to_string(),
                        raw_request: Some(
                            serde_json::to_string(&batch_request).unwrap_or_default(),
                        ),
                        raw_response: Some(raw_response.clone()),
                        provider_type: PROVIDER_TYPE.to_string(),
                        api_type,
                    })
                })?;
                let response = self
                    .collect_finished_batch(
                        output_file_id,
                        http_client,
                        dynamic_api_keys,
                        raw_request,
                        raw_response,
                    )
                    .await?;
                Ok(PollBatchInferenceResponse::Completed(response))
            }
            BatchStatus::Failed => Ok(PollBatchInferenceResponse::Failed {
                raw_request,
                raw_response,
            }),
        }
    }
}

fn apply_inference_params(
    request: &mut OpenAIRequest,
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
        request.reasoning_effort = Some(effort);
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
        request.verbosity.clone_from(verbosity);
    }
}

/// Delta-AI fork: chat models whose upstream rejects `reasoning_effort = "none"`,
/// paired with the lowest effort they do accept. Add a row when another model
/// starts rejecting `none`.
///
/// Matched against the model name sent upstream (the provider's `model_name`),
/// so each model is listed under both its upstream name and its alias name.
///
/// Values come from the upstream docs. Models that still accept `none`
/// (Volcengine Ark, Xiaomi MiMo, Qwen on Bailian) are deliberately left out:
/// mapping them would turn thinking back on.
///
/// Shared by both Chat Completions and the Responses API.
const LOWEST_EFFORT_FOR_MODELS_WITHOUT_NONE: &[(&str, &str)] = &[
    // DeepSeek V4 on Bailian: only `high` and `max`.
    ("deepseek-v4-flash", "high"),
    ("deepseek-v4.1-flash", "high"),
    ("deepseek-v4-pro", "high"),
    ("deepseek-v4-pro-0813", "high"),
    // GLM-5.3 on Bailian: `low`, `high` and `max`; thinking cannot be turned off.
    ("ZHIPU/GLM-5.3", "low"),
    ("glm-5.3", "low"),
    // Kimi K3: `kimi/kimi-k3` on Bailian accepts only `max`; Moonshot's own
    // `kimi-k3` accepts `low`, `high` and `max`.
    ("kimi/kimi-k3", "max"),
    ("kimi-k3", "low"),
    // GPT-6 family on Bedrock: `low`, `medium`, `high`, `xhigh` and `max`.
    ("global.openai.gpt-6-luna", "low"),
    ("openai/gpt-6-luna", "low"),
    ("global.openai.gpt-6.1-sol", "low"),
    ("openai/gpt-6.1-sol", "low"),
    ("global.openai.gpt-6.2-sol", "low"),
    ("openai/gpt-6.2-sol", "low"),
    ("global.openai.gpt-6.1-terra", "low"),
    ("openai/gpt-6.1-terra", "low"),
    ("global.openai.gpt-6.3-astra", "low"),
    ("openai/gpt-6.3-astra", "low"),
];

/// The effort to send instead of `none`, if `model` rejects `none`.
pub(crate) fn lowest_effort_instead_of_none(model: &str) -> Option<&'static str> {
    LOWEST_EFFORT_FOR_MODELS_WITHOUT_NONE
        .iter()
        .find(|(name, _)| *name == model)
        .map(|(_, lowest)| *lowest)
}

impl EmbeddingProvider for OpenAIProvider {
    async fn embed(
        &self,
        request: &EmbeddingRequest,
        client: &TensorzeroHttpClient,
        dynamic_api_keys: &InferenceCredentials,
        model_provider_data: &EmbeddingProviderRequestInfo,
    ) -> Result<EmbeddingProviderResponse, Error> {
        let api_key = self
            .credentials
            .get_api_key(dynamic_api_keys)
            .map_err(|e| e.log())?;
        let request_body = OpenAIEmbeddingRequest::new(
            &self.model_name,
            &request.input,
            request.dimensions,
            request.encoding_format,
        );
        let request_url =
            get_embedding_url(self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL))?;
        let start_time = Instant::now();
        let mut request_builder = client.post(request_url);
        if let Some(api_key) = api_key {
            request_builder = request_builder.bearer_auth(api_key.expose_secret());
        }

        let request_body_value = serde_json::to_value(&request_body).map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!(
                    "Error serializing OpenAI embedding request: {}",
                    DisplayOrDebugGateway::new(e)
                ),
            })
        })?;

        let (res, raw_request) = inject_extra_request_data_and_send(
            PROVIDER_TYPE,
            ApiType::Embeddings,
            &FullExtraBodyConfig::default(), // No overrides supported
            &Default::default(),             // No extra headers for embeddings yet
            model_provider_data,
            &self.model_name,
            request_body_value,
            request_builder,
        )
        .await?;
        if res.status().is_success() {
            let raw_response = res.text().await.map_err(|e| {
                Error::new(ErrorDetails::InferenceServer {
                    message: format!(
                        "Error parsing text response: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                    raw_request: Some(raw_request.clone()),
                    raw_response: None,
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type: ApiType::Embeddings,
                })
            })?;

            let response: OpenAIEmbeddingResponse =
                serde_json::from_str(&raw_response).map_err(|e| {
                    Error::new(ErrorDetails::InferenceServer {
                        message: format!(
                            "Error parsing JSON response: {}",
                            DisplayOrDebugGateway::new(e)
                        ),
                        raw_request: Some(raw_request.clone()),
                        raw_response: Some(raw_response.clone()),
                        provider_type: PROVIDER_TYPE.to_string(),
                        api_type: ApiType::Embeddings,
                    })
                })?;
            let latency = Latency::NonStreaming {
                response_time: start_time.elapsed(),
            };

            Ok(OpenAIEmbeddingResponseWithMetadata {
                response,
                latency,
                request: request_body,
                raw_response,
            }
            .try_into()?)
        } else {
            Err(handle_openai_error(
                &raw_request,
                res.status(),
                &res.text().await.map_err(|e| {
                    Error::new(ErrorDetails::InferenceServer {
                        message: format!(
                            "Error parsing error response: {}",
                            DisplayOrDebugGateway::new(e)
                        ),
                        raw_request: Some(raw_request.clone()),
                        raw_response: None,
                        provider_type: PROVIDER_TYPE.to_string(),
                        api_type: ApiType::Embeddings,
                    })
                })?,
                PROVIDER_TYPE,
                None,
                ApiType::Embeddings,
            ))
        }
    }
}

pub fn stream_openai(
    provider_type: String,
    model_inference_id: Uuid,
    event_source: impl Stream<Item = Result<Event, TensorZeroEventError>> + Send + 'static,
    start_time: Instant,
    request_id: Option<String>,
    raw_request: &str,
) -> ProviderInferenceResponseStreamInner {
    let raw_request = raw_request.to_string();
    let mut saw_content_block = false;
    let mut encountered_error = false;
    let mut tool_call_ids = Vec::new();
    Box::pin(async_stream::stream! {
        futures::pin_mut!(event_source);
        while let Some(ev) = event_source.next().await {
            match ev {
                Err(e) => {
                    let request_id_for_error = match &e {
                        TensorZeroEventError::TensorZero(_) => request_id.clone(),
                        TensorZeroEventError::EventSource(inner) => {
                            request_id.clone().or_else(|| request_id_from_event_source_error(inner))
                        }
                    };
                    match e {
                        TensorZeroEventError::TensorZero(e) => {
                            encountered_error = true;
                            yield Err(with_request_id(e, request_id_for_error.as_deref()));
                        }
                        TensorZeroEventError::EventSource(e) => {
                            encountered_error = true;
                            yield Err(convert_stream_error(raw_request.clone(), provider_type.clone(), ApiType::ChatCompletions, *e, request_id_for_error.as_deref()).await);
                        }
                    }
                }
                Ok(event) => match event {
                    Event::Open => continue,
                    Event::Message(message) => {
                        if message.data == "[DONE]" {
                            break;
                        }
                        let data: Result<OpenAIChatChunk, Error> =
                            serde_json::from_str(&message.data).map_err(|e| {
                                let error_message = match &request_id {
                                    Some(id) => format!("Error parsing chunk. Error: {e} [request_id: {id}]"),
                                    None => format!("Error parsing chunk. Error: {e}"),
                                };
                                Error::new(ErrorDetails::InferenceServer {
                                    message: error_message,
                                    raw_request: Some(raw_request.clone()),
                                    raw_response: Some(message.data.clone()),
                                    provider_type: provider_type.clone(),
                                    api_type: ApiType::ChatCompletions,
                                })
                            });

                        let latency = start_time.elapsed();
                        let stream_message = data.and_then(|d| {
                            openai_to_tensorzero_chunk(
                                message.data,
                                d,
                                latency,
                                &mut tool_call_ids,
                                model_inference_id,
                                &provider_type,
                            )
                        });
                        if stream_message.as_ref().is_ok_and(|chunk| !chunk.content.is_empty()) {
                            saw_content_block = true;
                        }
                        yield stream_message;
                    }
                },
            }
        }
        if !saw_content_block && !encountered_error {
            tracing::warn!(
                provider = %provider_type,
                request_id = request_id.as_deref(),
                "OpenAI streaming response returned no content blocks"
            );
        }
    })
}

impl OpenAIProvider {
    // Once a batch has been completed we need to retrieve the results from OpenAI using the files API
    #[instrument(skip_all, fields(file_id = file_id))]
    async fn collect_finished_batch(
        &self,
        file_id: &str,
        client: &TensorzeroHttpClient,
        credentials: &InferenceCredentials,
        raw_request: String,
        raw_response: String,
    ) -> Result<ProviderBatchInferenceResponse, Error> {
        let file_url = get_file_url(
            self.api_base.as_ref().unwrap_or(&OPENAI_DEFAULT_BASE_URL),
            Some(file_id),
        )?;
        let api_key = self
            .credentials
            .get_api_key(credentials)
            .map_err(|e| e.log())?;
        let mut request_builder = client.get(file_url);
        if let Some(api_key) = api_key {
            request_builder = request_builder.bearer_auth(api_key.expose_secret());
        }
        let res = request_builder.send().await.map_err(|e| {
            Error::new(ErrorDetails::InferenceServer {
                message: format!(
                    "Error downloading batch results from OpenAI for file {file_id}: {e}"
                ),
                raw_request: None,
                raw_response: None,
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: self.api_type.into(),
            })
        })?;

        if res.status() != StatusCode::OK {
            return Err(handle_openai_error(
                &raw_request,
                res.status(),
                &res.text().await.map_err(|e| {
                    Error::new(ErrorDetails::InferenceServer {
                        message: format!(
                            "Error parsing error response for file {file_id}: {}",
                            DisplayOrDebugGateway::new(e)
                        ),
                        raw_request: None,
                        raw_response: None,
                        provider_type: PROVIDER_TYPE.to_string(),
                        api_type: self.api_type.into(),
                    })
                })?,
                PROVIDER_TYPE,
                None,
                self.api_type.into(),
            ));
        }

        parse_jsonl_batch_file::<OpenAIBatchFileRow, _>(
            res.bytes().await,
            JsonlBatchFileInfo {
                file_id: file_id.to_string(),
                raw_request,
                raw_response,
                provider_type: PROVIDER_TYPE.to_string(),
            },
            self.api_type.into(),
            TryInto::try_into,
        )
        .await
    }
}

pub(super) fn get_chat_url(base_url: &Url) -> Result<Url, Error> {
    let mut url = base_url.clone();
    if !url.path().ends_with('/') {
        url.set_path(&format!("{}/", url.path()));
    }
    url.join("chat/completions").map_err(|e| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: e.to_string(),
        })
    })
}

fn get_file_url(base_url: &Url, file_id: Option<&str>) -> Result<Url, Error> {
    let mut url = base_url.clone();
    if !url.path().ends_with('/') {
        url.set_path(&format!("{}/", url.path()));
    }
    let path = if let Some(id) = file_id {
        format!("files/{id}/content")
    } else {
        "files".to_string()
    };
    url.join(&path).map_err(|e| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: e.to_string(),
        })
    })
}

fn get_batch_url(base_url: &Url) -> Result<Url, Error> {
    let mut url = base_url.clone();
    if !url.path().ends_with('/') {
        url.set_path(&format!("{}/", url.path()));
    }
    url.join("batches").map_err(|e| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: e.to_string(),
        })
    })
}

fn get_embedding_url(base_url: &Url) -> Result<Url, Error> {
    let mut url = base_url.clone();
    if !url.path().ends_with('/') {
        url.set_path(&format!("{}/", url.path()));
    }
    url.join("embeddings").map_err(|e| {
        Error::new(ErrorDetails::InvalidBaseUrl {
            message: e.to_string(),
        })
    })
}

fn extract_request_id(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .map(ToOwned::to_owned)
}

pub(super) fn request_id_from_event_source_error(
    error: &reqwest_sse_stream::ReqwestSseStreamError,
) -> Option<String> {
    match error {
        reqwest_sse_stream::ReqwestSseStreamError::InvalidStatusCode(_, resp)
        | reqwest_sse_stream::ReqwestSseStreamError::InvalidContentType(_, resp) => {
            extract_request_id(resp.headers())
        }
        _ => None,
    }
}

/// Append a request_id to an error's message.
/// Handles FatalStreamError, InferenceClient, and InferenceServer errors.
/// Other error types are returned unchanged.
pub(super) fn with_request_id(error: Error, request_id: Option<&str>) -> Error {
    let Some(request_id) = request_id else {
        return error;
    };
    match error.get_details() {
        ErrorDetails::FatalStreamError {
            message,
            status_code,
            provider_type,
            api_type,
            raw_request,
            raw_response,
        } => Error::new(ErrorDetails::FatalStreamError {
            message: format!("{message} [request_id: {request_id}]"),
            status_code: *status_code,
            provider_type: provider_type.clone(),
            api_type: *api_type,
            raw_request: raw_request.clone(),
            raw_response: raw_response.clone(),
        }),
        ErrorDetails::InferenceClient {
            status_code,
            message,
            raw_request,
            raw_response,
            provider_type,
            api_type,
        } => Error::new(ErrorDetails::InferenceClient {
            status_code: *status_code,
            message: format!("{message} [request_id: {request_id}]"),
            raw_request: raw_request.clone(),
            raw_response: raw_response.clone(),
            provider_type: provider_type.clone(),
            api_type: *api_type,
        }),
        ErrorDetails::InferenceServer {
            message,
            raw_request,
            raw_response,
            provider_type,
            api_type,
        } => Error::new(ErrorDetails::InferenceServer {
            message: format!("{message} [request_id: {request_id}]"),
            raw_request: raw_request.clone(),
            raw_response: raw_response.clone(),
            provider_type: provider_type.clone(),
            api_type: *api_type,
        }),
        _ => error,
    }
}

pub(super) fn handle_openai_error(
    raw_request: &str,
    response_code: StatusCode,
    response_body: &str,
    provider_type: &str,
    request_id: Option<&str>,
    api_type: ApiType,
) -> Error {
    let message = match request_id {
        Some(id) => format!("{response_body} [request_id: {id}]"),
        None => response_body.to_string(),
    };
    match response_code {
        StatusCode::BAD_REQUEST
        | StatusCode::UNAUTHORIZED
        | StatusCode::FORBIDDEN
        | StatusCode::TOO_MANY_REQUESTS => ErrorDetails::InferenceClient {
            status_code: Some(response_code),
            message,
            raw_request: Some(raw_request.to_string()),
            raw_response: Some(response_body.to_string()),
            provider_type: provider_type.to_string(),
            api_type,
        }
        .into(),
        _ => ErrorDetails::InferenceServer {
            message,
            raw_request: Some(raw_request.to_string()),
            raw_response: Some(response_body.to_string()),
            provider_type: provider_type.to_string(),
            api_type,
        }
        .into(),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAISystemRequestMessage<'a> {
    pub content: Cow<'a, str>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAIUserRequestMessage<'a> {
    #[serde(serialize_with = "serialize_text_content_vec")]
    pub content: Vec<OpenAIContentBlock<'a>>,
}

pub type OpenAIFileID = String;

pub async fn upload_openai_file<T>(
    items: &[T],
    client: &TensorzeroHttpClient,
    api_key: Option<&SecretString>,
    api_base: &Url,
    purpose: String,
) -> Result<OpenAIFileID, Error>
where
    T: Serialize,
{
    let mut jsonl_data = Vec::new();
    for item in items {
        serde_json::to_writer(&mut jsonl_data, item).map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!("Error writing to JSONL: {}", DisplayOrDebugGateway::new(e)),
            })
        })?;
        jsonl_data.write_all(b"\n").map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!("Error writing to JSONL: {}", DisplayOrDebugGateway::new(e)),
            })
        })?;
    }
    let form = Form::new().text("purpose", purpose).part(
        "file",
        Part::bytes(jsonl_data)
            .file_name("data.jsonl")
            .mime_str("application/json")
            .map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!("Error setting MIME type: {}", DisplayOrDebugGateway::new(e)),
                })
            })?,
    );
    let request_url = get_file_url(api_base, None)?;
    let mut request_builder = client.post(request_url);
    if let Some(api_key) = api_key {
        request_builder = request_builder.bearer_auth(api_key.expose_secret());
    }
    let res = request_builder.multipart(form).send().await.map_err(|e| {
        Error::new(ErrorDetails::InferenceClient {
            status_code: e.status(),
            message: format!(
                "Error sending request to OpenAI: {}",
                DisplayOrDebugGateway::new(e)
            ),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
            raw_request: None,
            raw_response: None,
        })
    })?;
    let text = res.text().await.map_err(|e| {
        Error::new(ErrorDetails::InferenceServer {
            message: format!(
                "Error retrieving text response: {}",
                DisplayOrDebugGateway::new(e)
            ),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
            raw_request: None,
            raw_response: None,
        })
    })?;
    let response: OpenAIFileResponse = serde_json::from_str(&text).map_err(|e| {
        Error::new(ErrorDetails::InferenceServer {
            message: format!("Error parsing JSON response: {e}, text: {text}"),
            raw_request: None,
            raw_response: Some(text.clone()),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
        })
    })?;
    Ok(response.id)
}

pub(super) fn serialize_text_content_vec<S>(
    content: &Vec<OpenAIContentBlock<'_>>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    // If we have a single text block, serialize it as a string
    // to stay compatible with older providers which may not support content blocks
    if let [OpenAIContentBlock::Text { text }] = &content.as_slice() {
        text.serialize(serializer)
    } else {
        content.serialize(serializer)
    }
}

// Signature dictated by Serde
#[expect(clippy::ref_option)]
pub(super) fn serialize_optional_text_content_vec<S>(
    content: &Option<Vec<OpenAIContentBlock<'_>>>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match content {
        Some(vec) => serialize_text_content_vec(vec, serializer),
        None => serializer.serialize_none(),
    }
}

#[derive(Clone, Deserialize, Debug, PartialEq, Serialize)]
pub struct OpenAIFile<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    file_data: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    filename: Option<Cow<'a, str>>,
}

#[derive(Clone, Deserialize, Debug, PartialEq, Serialize)]
pub struct OpenAIInputAudio<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<Cow<'a, str>>,
    /// Volcengine Ark (and similar) accept a remote audio URL here. OpenAI's
    /// native API uses `data` (base64) instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<Cow<'a, str>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum OpenAIContentBlock<'a> {
    Text { text: Cow<'a, str> },
    ImageUrl { image_url: OpenAIImageUrl },
    File { file: OpenAIFile<'a> },
    InputAudio { input_audio: OpenAIInputAudio<'a> },
    Unknown { data: Cow<'a, Value> },
}

impl Serialize for OpenAIContentBlock<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        #[derive(Serialize)]
        #[serde(tag = "type", rename_all = "snake_case")]
        enum Helper<'a> {
            Text {
                text: &'a str,
            },
            ImageUrl {
                image_url: &'a OpenAIImageUrl,
            },
            File {
                file: &'a OpenAIFile<'a>,
            },
            InputAudio {
                input_audio: &'a OpenAIInputAudio<'a>,
            },
        }
        match self {
            OpenAIContentBlock::Text { text } => Helper::Text { text }.serialize(serializer),
            OpenAIContentBlock::ImageUrl { image_url } => {
                Helper::ImageUrl { image_url }.serialize(serializer)
            }
            OpenAIContentBlock::File { file } => Helper::File { file }.serialize(serializer),
            OpenAIContentBlock::InputAudio { input_audio } => {
                Helper::InputAudio { input_audio }.serialize(serializer)
            }
            OpenAIContentBlock::Unknown { data } => data.serialize(serializer),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct OpenAIImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<Detail>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OpenAIRequestFunctionCall<'a> {
    pub name: Cow<'a, str>,
    pub arguments: Cow<'a, str>,
}

#[derive(Serialize, Debug, Clone, PartialEq, Deserialize)]
pub struct OpenAIRequestToolCall<'a> {
    pub id: Cow<'a, str>,
    pub r#type: OpenAIToolType,
    pub function: OpenAIRequestFunctionCall<'a>,
}

impl<'a> From<&'a ToolCall> for OpenAIRequestToolCall<'a> {
    fn from(tool_call: &'a ToolCall) -> Self {
        OpenAIRequestToolCall {
            id: Cow::Borrowed(&tool_call.id),
            r#type: OpenAIToolType::Function,
            function: OpenAIRequestFunctionCall {
                name: Cow::Borrowed(&tool_call.name),
                arguments: Cow::Borrowed(&tool_call.arguments),
            },
        }
    }
}

impl From<ToolCall> for OpenAIRequestToolCall<'static> {
    fn from(tool_call: ToolCall) -> Self {
        OpenAIRequestToolCall {
            id: Cow::Owned(tool_call.id),
            r#type: OpenAIToolType::Function,
            function: OpenAIRequestFunctionCall {
                name: Cow::Owned(tool_call.name),
                arguments: Cow::Owned(tool_call.arguments),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAIAssistantRequestMessage<'a> {
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_optional_text_content_vec"
    )]
    pub content: Option<Vec<OpenAIContentBlock<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAIRequestToolCall<'a>>>,
    /// Used by OpenAI and most providers (the original field name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<Cow<'a, str>>,
    /// Used by vLLM >=0.8 (the renamed field).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Cow<'a, str>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAIToolRequestMessage<'a> {
    pub content: OpenAIToolContent<'a>,
    pub tool_call_id: &'a str,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum OpenAIToolContent<'a> {
    Text(&'a str),
    /// A tool result that contains files
    Parts(Vec<OpenAIContentBlock<'a>>),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "role")]
#[serde(rename_all = "lowercase")]
pub enum OpenAIRequestMessage<'a> {
    Developer(OpenAISystemRequestMessage<'a>),
    System(OpenAISystemRequestMessage<'a>),
    User(OpenAIUserRequestMessage<'a>),
    Assistant(OpenAIAssistantRequestMessage<'a>),
    Tool(OpenAIToolRequestMessage<'a>),
}

impl OpenAIRequestMessage<'_> {
    pub fn no_content(&self) -> bool {
        match self {
            OpenAIRequestMessage::System(_) => false,
            OpenAIRequestMessage::Developer(_) => false,
            OpenAIRequestMessage::User(OpenAIUserRequestMessage { content }) => content.is_empty(),
            // reasoning_content alone is not enough — most providers require at least
            // one content element or tool call in assistant messages.
            OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
                content,
                tool_calls,
                reasoning_content: _,
                reasoning: _,
            }) => content.is_none() && tool_calls.is_none(),
            OpenAIRequestMessage::Tool(_) => false,
        }
    }
    pub fn content_contains_case_insensitive(&self, value: &str) -> bool {
        match self {
            OpenAIRequestMessage::System(msg) => msg.content.to_lowercase().contains(value),
            OpenAIRequestMessage::Developer(msg) => msg.content.to_lowercase().contains(value),
            OpenAIRequestMessage::User(msg) => msg.content.iter().any(|c| match c {
                OpenAIContentBlock::Text { text } => text.to_lowercase().contains(value),
                OpenAIContentBlock::ImageUrl { .. }
                | OpenAIContentBlock::File { .. }
                | OpenAIContentBlock::InputAudio { .. } => false,
                // Don't inspect the contents of 'unknown' blocks
                OpenAIContentBlock::Unknown { data: _ } => false,
            }),
            OpenAIRequestMessage::Assistant(msg) => {
                if let Some(content) = &msg.content {
                    content.iter().any(|c| match c {
                        OpenAIContentBlock::Text { text } => text.to_lowercase().contains(value),
                        OpenAIContentBlock::ImageUrl { .. }
                        | OpenAIContentBlock::File { .. }
                        | OpenAIContentBlock::InputAudio { .. } => false,
                        // Don't inspect the contents of 'unknown' blocks
                        OpenAIContentBlock::Unknown { data: _ } => false,
                    })
                } else {
                    false
                }
            }
            OpenAIRequestMessage::Tool(msg) => match &msg.content {
                OpenAIToolContent::Text(text) => text.to_lowercase().contains(value),
                OpenAIToolContent::Parts(parts) => parts.iter().any(|part| {
                    matches!(part, OpenAIContentBlock::Text { text } if text.to_lowercase().contains(value))
                }),
            },
        }
    }
}

impl<'a> SystemOrDeveloper<'a> {
    pub fn into_openai_request_message(self) -> OpenAIRequestMessage<'a> {
        match self {
            SystemOrDeveloper::System(msg) => {
                OpenAIRequestMessage::System(OpenAISystemRequestMessage { content: msg })
            }
            SystemOrDeveloper::Developer(msg) => {
                OpenAIRequestMessage::Developer(OpenAISystemRequestMessage { content: msg })
            }
        }
    }
    pub fn into_openai_responses_input(self) -> OpenAIResponsesInput<'a> {
        let role = match self {
            SystemOrDeveloper::System(_) => "system",
            SystemOrDeveloper::Developer(_) => "developer",
        };
        let text = match self {
            SystemOrDeveloper::System(msg) => msg,
            SystemOrDeveloper::Developer(msg) => msg,
        };
        OpenAIResponsesInput::Known(OpenAIResponsesInputInner::Message(
            OpenAIResponsesInputMessage {
                role,
                id: None,
                content: vec![OpenAIResponsesInputMessageContent::InputText {
                    text,
                    prompt_cache_breakpoint: None,
                }],
            },
        ))
    }
}

/// Controls which field name to use for reasoning content in request messages.
///
/// vLLM >=0.8 renamed `reasoning_content` to `reasoning`. This enum lets each
/// provider choose which field name to serialize when sending assistant messages
/// back in multi-turn conversations.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum ReasoningFieldName {
    #[default]
    ReasoningContent,
    Reasoning,
}

#[derive(Copy, Clone, Debug)]
pub struct OpenAIMessagesConfig<'a> {
    pub json_mode: Option<&'a ModelInferenceRequestJsonMode>,
    pub provider_type: &'a str,
    pub fetch_and_encode_input_files_before_inference: bool,
    #[doc(hidden)]
    pub content_type_overrides: Option<&'a HashMap<String, ContentBlockType>>,
    pub reasoning_field_name: ReasoningFieldName,
}

fn supports_detail_parameter(provider_type: &str) -> bool {
    matches!(provider_type, "openai" | "azure" | "xai")
}

pub async fn prepare_openai_messages<'a>(
    system_or_developer: Option<SystemOrDeveloper<'a>>,
    messages: &'a [RequestMessage],
    config: OpenAIMessagesConfig<'a>,
) -> Result<Vec<OpenAIRequestMessage<'a>>, Error> {
    let mut openai_messages: Vec<_> = try_join_all(
        messages
            .iter()
            .map(|msg| tensorzero_to_openai_messages(msg, config)),
    )
    .await?
    .into_iter()
    .flatten()
    .collect();

    if let Some(system_msg) =
        prepare_system_or_developer_message(system_or_developer, config.json_mode, &openai_messages)
    {
        openai_messages.insert(0, system_msg);
    }

    Ok(openai_messages)
}

/// Helper function to prepare allowed_tools constraint when dynamic allowed_tools are set.
/// This returns the AllowedToolsChoice struct with the appropriate mode and tool references.
///
/// This is shared logic across OpenAI-compatible providers (OpenAI, Groq, OpenRouter).
pub(crate) fn prepare_allowed_tools_constraint<'a>(
    tool_config: &'a ProviderToolCallConfig,
) -> Option<AllowedToolsChoice<'a>> {
    // OpenAI-compatible providers don't allow both tool-choice "none" and tool-choice "allowed_tools",
    // since they're both set via the top-level "tool_choice" field.
    // We make `ToolChoice::None` take priority - that is, we allow "none" of the allowed tools.
    if tool_config.tool_choice == ToolChoice::None {
        return None;
    }
    let allowed_tools_list = tool_config.allowed_tools.as_dynamic_allowed_tools()?;

    // Construct the OpenAI spec-compliant allowed_tools structure
    let mode = match &tool_config.tool_choice {
        ToolChoice::Required => AllowedToolsMode::Required,
        _ => AllowedToolsMode::Auto,
    };

    // For each allowed tool name, determine if it's a function or custom tool
    let tool_refs: Vec<ToolReference> = allowed_tools_list
        .iter()
        .map(|name| {
            // Check if this tool name belongs to a custom tool
            let is_custom = tool_config
                .openai_custom_tools
                .iter()
                .any(|custom_tool| custom_tool.name == *name);

            if is_custom {
                ToolReference::Custom {
                    custom: SpecificToolCustom { name },
                }
            } else {
                ToolReference::Function {
                    function: SpecificToolFunction { name },
                }
            }
        })
        .collect();

    Some(AllowedToolsChoice {
        r#type: "allowed_tools",
        allowed_tools: AllowedToolsConstraint {
            mode,
            tools: tool_refs,
        },
    })
}

/// If there are no tools passed or the tools are empty, return None for both tools and tool_choice
/// Otherwise convert the tool choice and tools to OpenAI format
fn prepare_openai_tools<'a>(request: &'a ModelInferenceRequest) -> PreparedOpenAIToolsResult<'a> {
    match &request.tool_config {
        None => (None, None, None),
        Some(tool_config) => {
            if !tool_config.any_tools_available() && tool_config.openai_custom_tools.is_empty() {
                return (None, None, None);
            }
            // This is the only place where we add OpenAI custom tools
            let tools = Some(
                tool_config
                    .tools_available_with_openai_custom()
                    .map(|tool_ref| match tool_ref {
                        ToolConfigRef::Function(func) => func.into(),
                        ToolConfigRef::OpenAICustom(custom) => OpenAITool::Custom { custom },
                    })
                    .collect(),
            );
            let parallel_tool_calls = tool_config.parallel_tool_calls;

            let tool_choice =
                if let Some(allowed_tools_choice) = prepare_allowed_tools_constraint(tool_config) {
                    Some(OpenAIToolChoice::AllowedTools(allowed_tools_choice))
                } else {
                    // No allowed_tools constraint, use regular tool_choice
                    Some((&tool_config.tool_choice).into())
                };

            (tools, tool_choice, parallel_tool_calls)
        }
    }
}

pub enum SystemOrDeveloper<'a> {
    System(Cow<'a, str>),
    Developer(Cow<'a, str>),
}

/// Prepares a system or developer message for OpenAI APIs with JSON mode handling.
///
/// When JSON mode is `On`, OpenAI/Azure require "JSON" to appear in either the system/developer
/// message or conversation. This function adds "Respond using JSON." when needed.
///
/// # System vs Developer Role
/// OpenAI is transitioning from "system" to "developer" role. Both work on most endpoints,
/// but newer features (e.g., reinforcement fine-tuning) only accept "developer".
/// This function preserves the specified role type for backward compatibility.
///
/// # Returns
/// * `Some(message)` - When content exists or JSON mode is On
/// * `None` - When no content and JSON mode is Off/Strict/None
///
/// # Behavior
/// - Checks for existing "JSON" mentions before adding instructions
/// - Only adds "Respond using JSON." prefix when necessary
/// - Preserves the original message role type
///
/// # Example
/// ```rust,ignore
/// let system_msg = prepare_system_or_developer_message(
///     Some(SystemOrDeveloper::System("You are a helpful assistant".into())),
///     Some(&ModelInferenceRequestJsonMode::On),
///     &messages
/// );
/// // Returns: System message with "Respond using JSON.\n\nYou are a helpful assistant"
/// ```
pub(super) fn prepare_system_or_developer_message<'a>(
    system_or_developer: Option<SystemOrDeveloper<'a>>,
    json_mode: Option<&'_ ModelInferenceRequestJsonMode>,
    messages: &[OpenAIRequestMessage<'a>],
) -> Option<OpenAIRequestMessage<'a>> {
    prepare_system_or_developer_message_helper(system_or_developer, json_mode, |content| {
        should_add_json_instruction_chat_completion(content, messages)
    })
    .map(SystemOrDeveloper::into_openai_request_message)
}

pub(super) fn prepare_system_or_developer_message_helper<'a>(
    system_or_developer: Option<SystemOrDeveloper<'a>>,
    json_mode: Option<&'_ ModelInferenceRequestJsonMode>,
    contains_content: impl FnOnce(&str) -> bool,
) -> Option<SystemOrDeveloper<'a>> {
    let (content, is_system) = match system_or_developer {
        Some(SystemOrDeveloper::System(content)) => (Some(content), true),
        Some(SystemOrDeveloper::Developer(content)) => (Some(content), false),
        None => (None, true), // Default to system message for JSON mode fallback
    };

    let final_content = match (content, json_mode) {
        // No content and no JSON mode - return None
        (
            None,
            None | Some(ModelInferenceRequestJsonMode::Off | ModelInferenceRequestJsonMode::Strict),
        ) => return None,

        // No content but JSON mode is on - create JSON instruction
        (None, Some(ModelInferenceRequestJsonMode::On)) => {
            Cow::Owned("Respond using JSON.".to_string())
        }

        // Has content and JSON mode is on - conditionally add JSON instruction
        (Some(content), Some(ModelInferenceRequestJsonMode::On)) => {
            if contains_content(&content) {
                Cow::Owned(format!("Respond using JSON.\n\n{content}"))
            } else {
                content
            }
        }

        // Has content, no JSON mode or JSON mode off/strict - use as-is
        (Some(content), _) => content,
    };

    Some(if is_system {
        SystemOrDeveloper::System(final_content)
    } else {
        SystemOrDeveloper::Developer(final_content)
    })
}

fn should_add_json_instruction_chat_completion(
    content: &str,
    messages: &[OpenAIRequestMessage<'_>],
) -> bool {
    !content.to_lowercase().contains("json")
        && !messages
            .iter()
            .any(|msg| msg.content_contains_case_insensitive("json"))
}

pub(super) async fn tensorzero_to_openai_messages<'a>(
    message: &'a RequestMessage,
    messages_config: OpenAIMessagesConfig<'a>,
) -> Result<Vec<OpenAIRequestMessage<'a>>, Error> {
    match message.role {
        Role::User => tensorzero_to_openai_user_messages(&message.content, messages_config).await,
        Role::Assistant => {
            let message = tensorzero_to_openai_assistant_message(
                Cow::Borrowed(&message.content),
                messages_config,
            )
            .await?;
            if message.no_content() {
                Ok(vec![])
            } else {
                Ok(vec![message])
            }
        }
    }
}

pub(super) async fn prepare_file_message(
    file: &LazyFile,
    messages_config: OpenAIMessagesConfig<'_>,
) -> Result<OpenAIContentBlock<'static>, Error> {
    match file {
        // If we have all of the following:
        // * The user passed in an image URL (not base64-encoded file data)
        // * The user explicitly specified an image mime type
        // * The `fetch_and_encode_input_files_before_inference` config setting is off (so we're allowed to forward image urls)
        //
        // Then, we can forward the image url directly to OpenAI. Unfortunately, we need to know the mime type for this to work,
        // since we need to map images to "image_url" content blocks.
        // Without downloading the file, we cannot guarantee that we guess the mime type correctly, so we don't try.
        //
        // OpenAI doesn't support passing in urls for 'file' content blocks, so we can only forward image urls.
        LazyFile::Url {
            file_url:
                FileUrl {
                    mime_type,
                    url,
                    detail,
                    filename: _,
                },
            future: _,
        } if !messages_config.fetch_and_encode_input_files_before_inference
        // If the mime type was provided by the caller we know we should only forward image URLs and fetch the rest
        && matches!(mime_type.as_ref().map(mime::MediaType::type_), Some(mime::IMAGE) | None) =>
        {
            let detail_to_use = if detail.is_some()
                && !supports_detail_parameter(messages_config.provider_type)
            {
                tracing::warn!(
                    "The image detail setting is not supported by `{}`. The `detail` field will be ignored.",
                    messages_config.provider_type
                );
                None
            } else {
                detail.clone()
            };
            Ok(OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: url.to_string(),
                    detail: detail_to_use,
                },
            })
        }
        LazyFile::Url {
            file_url:
                FileUrl {
                    mime_type,
                    url,
                    detail: _,
                    filename: _,
                },
            future: _,
        } if matches!(
            audio_compatibility(),
            AudioCompatibility::Volcengine | AudioCompatibility::Alibaba
        ) && matches!(url.scheme(), "http" | "https")
            && mime_type
                .as_ref()
                .is_some_and(|mime| mime.type_() == mime::AUDIO) =>
        {
            // Preserve remote audio URLs for providers that fetch audio themselves.
            let format = mime_type
                .as_ref()
                .and_then(|mime| mime_type_to_audio_format(mime).ok())
                .map(ToOwned::to_owned);
            Ok(OpenAIContentBlock::InputAudio {
                input_audio: OpenAIInputAudio {
                    data: (audio_compatibility() == AudioCompatibility::Alibaba)
                        .then(|| Cow::Owned(url.to_string())),
                    format: format.map(Cow::Owned),
                    url: (audio_compatibility() == AudioCompatibility::Volcengine)
                        .then(|| Cow::Owned(url.to_string())),
                },
            })
        }
        _ => {
            let resolved_file = file.resolve().await?;
            let ObjectStorageFile { file, data } = &*resolved_file;
            let base64_url = format!("data:{};base64,{}", file.mime_type, data);

            // Check for a content_type_override for this MIME type.
            // If present, it takes precedence over the default MIME → content block mapping.
            let override_block_type = messages_config
                .content_type_overrides
                .and_then(|m| m.get(&file.mime_type.to_string()));

            let effective_block_type = match override_block_type {
                Some(&block_type) => block_type,
                None if file.mime_type.type_() == mime::IMAGE => ContentBlockType::ImageUrl,
                None if file.mime_type.type_() == mime::AUDIO => ContentBlockType::InputAudio,
                None => ContentBlockType::File,
            };

            match effective_block_type {
                ContentBlockType::ImageUrl => {
                    let detail_to_use = if file.detail.is_some()
                        && !supports_detail_parameter(messages_config.provider_type)
                    {
                        tracing::warn!(
                            "The image detail setting is not supported by `{}`. The `detail` field will be ignored.",
                            messages_config.provider_type
                        );
                        None
                    } else {
                        file.detail.clone()
                    };
                    Ok(OpenAIContentBlock::ImageUrl {
                        image_url: OpenAIImageUrl {
                            url: base64_url,
                            detail: detail_to_use,
                        },
                    })
                }
                ContentBlockType::InputAudio => {
                    if audio_compatibility() == AudioCompatibility::Volcengine
                        && let Some(source_url) = file.source_url.as_ref()
                        && matches!(source_url.scheme(), "http" | "https")
                    {
                        let format = mime_type_to_audio_format(&file.mime_type)?;
                        return Ok(OpenAIContentBlock::InputAudio {
                            input_audio: OpenAIInputAudio {
                                data: None,
                                format: Some(Cow::Owned(format.to_string())),
                                url: Some(Cow::Owned(source_url.to_string())),
                            },
                        });
                    }
                    let format = mime_type_to_audio_format(&file.mime_type)?;
                    Ok(OpenAIContentBlock::InputAudio {
                        input_audio: OpenAIInputAudio {
                            data: Some(Cow::Owned(
                                if audio_compatibility() == AudioCompatibility::Alibaba {
                                    base64_url
                                } else {
                                    data.clone()
                                },
                            )),
                            format: Some(Cow::Owned(format.to_string())),
                            url: None,
                        },
                    })
                }
                ContentBlockType::File => {
                    let filename = if let Some(ref user_filename) = file.filename {
                        Cow::Owned(user_filename.clone())
                    } else {
                        let suffix = mime_type_to_ext(&file.mime_type)?.ok_or_else(|| {
                            Error::new(ErrorDetails::InvalidMessage {
                                message: format!(
                                    "Mime type {} has no filetype suffix",
                                    file.mime_type
                                ),
                            })
                        })?;
                        Cow::Owned(format!("input.{suffix}"))
                    };
                    Ok(OpenAIContentBlock::File {
                        file: OpenAIFile {
                            file_data: Some(Cow::Owned(base64_url)),
                            filename: Some(filename),
                        },
                    })
                }
            }
        }
    }
}

/// Converts everything a tool returned, in order, for a tool result that contains files.
pub(super) async fn prepare_tool_result_parts<'a>(
    tool_result: &'a ToolResult,
    messages_config: OpenAIMessagesConfig<'_>,
) -> Result<Vec<OpenAIContentBlock<'a>>, Error> {
    let mut parts = Vec::with_capacity(tool_result.parts.len());
    for part in &tool_result.parts {
        parts.push(match part {
            ToolResultPart::Text(Text { text }) => OpenAIContentBlock::Text {
                text: Cow::Borrowed(text),
            },
            ToolResultPart::File(file) => {
                let File::ObjectStorage(file) = &**file else {
                    return Err(Error::new(ErrorDetails::InternalError {
                        message: format!(
                            "A file in a tool result reached the provider without its data. {IMPOSSIBLE_ERROR_MESSAGE}"
                        ),
                    }));
                };
                prepare_file_message(&LazyFile::ObjectStorage(file.clone()), messages_config)
                    .await?
            }
        });
    }
    Ok(parts)
}

async fn tensorzero_to_openai_user_messages<'a>(
    content_blocks: &'a [ContentBlock],
    messages_config: OpenAIMessagesConfig<'a>,
) -> Result<Vec<OpenAIRequestMessage<'a>>, Error> {
    // We need to separate the tool result messages from the user content blocks.

    let mut messages = Vec::new();
    let mut user_content_blocks = Vec::new();

    for block in content_blocks {
        match block {
            ContentBlock::Text(Text { text }) => {
                user_content_blocks.push(OpenAIContentBlock::Text {
                    text: Cow::Borrowed(text),
                });
            }
            ContentBlock::ToolCall(_) => {
                return Err(Error::new(ErrorDetails::InvalidMessage {
                    message: "Tool calls are not supported in user messages".to_string(),
                }));
            }
            ContentBlock::ToolResult(tool_result) => {
                let content = if tool_result.parts.is_empty() {
                    OpenAIToolContent::Text(&tool_result.result)
                } else {
                    OpenAIToolContent::Parts(
                        prepare_tool_result_parts(tool_result, messages_config).await?,
                    )
                };
                messages.push(OpenAIRequestMessage::Tool(OpenAIToolRequestMessage {
                    content,
                    tool_call_id: &tool_result.id,
                }));
            }
            ContentBlock::File(file) => {
                user_content_blocks.push(prepare_file_message(file, messages_config).await?);
            }
            ContentBlock::Thought(thought) => {
                warn_discarded_thought_block(messages_config.provider_type, thought);
            }
            ContentBlock::Unknown(Unknown { data, .. }) => {
                user_content_blocks.push(OpenAIContentBlock::Unknown {
                    data: Cow::Borrowed(data),
                });
            }
        };
    }

    // If there are any user content blocks, combine them into a single user message.
    if !user_content_blocks.is_empty() {
        messages.push(OpenAIRequestMessage::User(OpenAIUserRequestMessage {
            content: user_content_blocks,
        }));
    }

    Ok(messages)
}

pub async fn tensorzero_to_openai_assistant_message<'a>(
    content_blocks: Cow<'a, [ContentBlock]>,
    messages_config: OpenAIMessagesConfig<'a>,
) -> Result<OpenAIRequestMessage<'a>, Error> {
    let content_block_cows: Vec<Cow<'_, ContentBlock>> = match content_blocks {
        Cow::Borrowed(content_blocks) => content_blocks.iter().map(Cow::Borrowed).collect(),
        Cow::Owned(content_blocks) => content_blocks.into_iter().map(Cow::Owned).collect(),
    };

    // We need to separate the tool result messages from the assistant content blocks.
    let mut assistant_content_blocks = Vec::new();
    let mut assistant_tool_calls = Vec::new();
    let mut reasoning_content: Option<Cow<'_, str>> = None;
    let mut thought_blocks: Vec<Cow<'_, Thought>> = Vec::new();

    for block in content_block_cows {
        match block {
            Cow::Borrowed(ContentBlock::Text(Text { text })) => {
                assistant_content_blocks.push(OpenAIContentBlock::Text {
                    text: Cow::Borrowed(text),
                });
            }
            Cow::Owned(ContentBlock::Text(Text { text })) => {
                assistant_content_blocks.push(OpenAIContentBlock::Text {
                    text: Cow::Owned(text),
                });
            }
            Cow::Borrowed(ContentBlock::ToolCall(tool_call)) => {
                let tool_call = OpenAIRequestToolCall {
                    id: Cow::Borrowed(&tool_call.id),
                    r#type: OpenAIToolType::Function,
                    function: OpenAIRequestFunctionCall {
                        name: Cow::Borrowed(&tool_call.name),
                        arguments: Cow::Borrowed(&tool_call.arguments),
                    },
                };

                assistant_tool_calls.push(tool_call);
            }
            Cow::Owned(ContentBlock::ToolCall(tool_call)) => {
                let tool_call = OpenAIRequestToolCall {
                    id: Cow::Owned(tool_call.id),
                    r#type: OpenAIToolType::Function,
                    function: OpenAIRequestFunctionCall {
                        name: Cow::Owned(tool_call.name),
                        arguments: Cow::Owned(tool_call.arguments),
                    },
                };

                assistant_tool_calls.push(tool_call);
            }
            Cow::Borrowed(ContentBlock::ToolResult(_))
            | Cow::Owned(ContentBlock::ToolResult(_)) => {
                return Err(Error::new(ErrorDetails::InvalidMessage {
                    message: "Tool results are not supported in assistant messages".to_string(),
                }));
            }
            Cow::Borrowed(ContentBlock::File(file)) => {
                assistant_content_blocks.push(prepare_file_message(file, messages_config).await?);
            }
            Cow::Owned(ContentBlock::File(ref file)) => {
                assistant_content_blocks.push(prepare_file_message(file, messages_config).await?);
            }
            Cow::Borrowed(ContentBlock::Thought(thought)) => {
                // Thought blocks from other providers are already filtered at the model layer.
                debug_assert!(
                    thought.provider_type.as_deref().is_none()
                        || thought.provider_type.as_deref() == Some(messages_config.provider_type)
                );

                thought_blocks.push(Cow::Borrowed(thought));
                if let Some(text) = &thought.text {
                    match &mut reasoning_content {
                        Some(existing) => {
                            let combined = format!("{}\n\n{}", existing.as_ref(), text);
                            reasoning_content = Some(Cow::Owned(combined));
                        }
                        None => {
                            reasoning_content = Some(Cow::Borrowed(text));
                        }
                    }
                }
            }
            Cow::Owned(ContentBlock::Thought(thought)) => {
                // Thought blocks from other providers are already filtered at the model layer.
                debug_assert!(
                    thought.provider_type.as_deref().is_none()
                        || thought.provider_type.as_deref() == Some(messages_config.provider_type)
                );

                if let Some(text) = &thought.text {
                    match &mut reasoning_content {
                        Some(existing) => {
                            let combined = format!("{}\n\n{}", existing.as_ref(), text);
                            reasoning_content = Some(Cow::Owned(combined));
                        }
                        None => {
                            reasoning_content = Some(Cow::Owned(text.clone()));
                        }
                    }
                }
                thought_blocks.push(Cow::Owned(thought));
            }
            Cow::Borrowed(ContentBlock::Unknown(Unknown { data, .. })) => {
                assistant_content_blocks.push(OpenAIContentBlock::Unknown {
                    data: Cow::Borrowed(data),
                });
            }
            Cow::Owned(ContentBlock::Unknown(Unknown { data, .. })) => {
                assistant_content_blocks.push(OpenAIContentBlock::Unknown {
                    data: Cow::Owned(data),
                });
            }
        }
    }

    let content = match assistant_content_blocks.len() {
        0 => None,
        _ => Some(assistant_content_blocks),
    };

    let tool_calls = match assistant_tool_calls.len() {
        0 => None,
        _ => Some(assistant_tool_calls),
    };

    // Most providers require at least one content element or tool call in
    // assistant messages, so reasoning_content alone is not enough.
    // Drop reasoning_content and warn when there's nothing else to carry it.
    if content.is_none() && tool_calls.is_none() {
        for thought in &thought_blocks {
            warn_discarded_thought_block(messages_config.provider_type, thought);
        }
    }
    let reasoning_content = if content.is_some() || tool_calls.is_some() {
        reasoning_content
    } else {
        None
    };

    let (reasoning_content_field, reasoning_field) = match messages_config.reasoning_field_name {
        ReasoningFieldName::ReasoningContent => (reasoning_content, None),
        ReasoningFieldName::Reasoning => (None, reasoning_content),
    };

    let message = OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
        content,
        tool_calls,
        reasoning_content: reasoning_content_field,
        reasoning: reasoning_field,
    });

    Ok(message)
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
enum OpenAIResponseFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema {
        json_schema: Value,
    },
}

impl OpenAIResponseFormat {
    fn new(
        json_mode: ModelInferenceRequestJsonMode,
        output_schema: Option<&Value>,
        model: &str,
    ) -> Option<Self> {
        if model.contains("3.5") && json_mode == ModelInferenceRequestJsonMode::Strict {
            return Some(OpenAIResponseFormat::JsonObject);
        }

        match json_mode {
            ModelInferenceRequestJsonMode::On => Some(OpenAIResponseFormat::JsonObject),
            // For now, we never explicitly send `OpenAIResponseFormat::Text`
            ModelInferenceRequestJsonMode::Off => None,
            ModelInferenceRequestJsonMode::Strict => match output_schema {
                Some(schema) => {
                    let json_schema = json!({"name": "response", "strict": true, "schema": schema});
                    Some(OpenAIResponseFormat::JsonSchema { json_schema })
                }
                None => Some(OpenAIResponseFormat::JsonObject),
            },
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAIToolType {
    Function,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct OpenAIFunction<'a> {
    pub name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<&'a str>,
    pub parameters: &'a Value,
}

#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAITool<'a> {
    Function {
        function: OpenAIFunction<'a>,
        strict: bool,
    },
    Custom {
        custom: &'a OpenAICustomTool,
    },
}

impl<'a> From<&'a FunctionToolDef> for OpenAITool<'a> {
    fn from(tool: &'a FunctionToolDef) -> Self {
        OpenAITool::Function {
            function: OpenAIFunction {
                name: &tool.name,
                description: Some(&tool.description),
                parameters: &tool.parameters,
            },
            strict: tool.strict,
        }
    }
}

#[derive(Debug, PartialEq, Serialize)]
pub struct OpenAISFTTool<'a> {
    pub r#type: OpenAIToolType,
    pub function: OpenAIFunction<'a>,
}

impl<'a> From<&'a FunctionTool> for OpenAISFTTool<'a> {
    fn from(tool: &'a FunctionTool) -> Self {
        OpenAISFTTool {
            r#type: OpenAIToolType::Function,
            function: OpenAIFunction {
                name: &tool.name,
                description: Some(&tool.description),
                parameters: &tool.parameters,
            },
        }
    }
}

impl<'a> From<&'a FunctionTool> for OpenAITool<'a> {
    fn from(tool: &'a FunctionTool) -> Self {
        OpenAITool::Function {
            function: OpenAIFunction {
                name: &tool.name,
                description: Some(&tool.description),
                parameters: &tool.parameters,
            },
            strict: tool.strict,
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct OpenAIBatchParams<'a> {
    file_id: Cow<'a, str>,
    batch_id: Cow<'a, str>,
}

impl<'a> OpenAIBatchParams<'a> {
    #[instrument(name = "OpenAIBatchParams::from_ref", skip_all, fields(%value))]
    fn from_ref(value: &'a Value) -> Result<Self, Error> {
        let file_id = value
            .get("file_id")
            .ok_or_else(|| {
                Error::new(ErrorDetails::InvalidBatchParams {
                    message: "Missing file_id in batch params".to_string(),
                })
            })?
            .as_str()
            .ok_or_else(|| {
                Error::new(ErrorDetails::InvalidBatchParams {
                    message: "file_id must be a string".to_string(),
                })
            })?;
        let batch_id = value
            .get("batch_id")
            .ok_or_else(|| {
                Error::new(ErrorDetails::InvalidBatchParams {
                    message: "Missing batch_id in batch params".to_string(),
                })
            })?
            .as_str()
            .ok_or_else(|| {
                Error::new(ErrorDetails::InvalidBatchParams {
                    message: "batch_id must be a string".to_string(),
                })
            })?;
        Ok(Self {
            file_id: Cow::Borrowed(file_id),
            batch_id: Cow::Borrowed(batch_id),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub(super) enum OpenAIToolChoice<'a> {
    String(OpenAIToolChoiceString),
    Specific(SpecificToolChoice<'a>),
    AllowedTools(AllowedToolsChoice<'a>),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum OpenAIToolChoiceString {
    None,
    Auto,
    Required,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct SpecificToolChoice<'a> {
    pub(super) r#type: OpenAIToolType,
    pub(super) function: SpecificToolFunction<'a>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct SpecificToolFunction<'a> {
    pub name: &'a str,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct SpecificToolCustom<'a> {
    pub name: &'a str,
}

/// Represents the OpenAI API's allowed_tools constraint for tool_choice.
/// This matches the OpenAI spec structure:
/// {
///   "type": "allowed_tools",
///   "allowed_tools": {
///     "mode": "auto" | "required",
///     "tools": [
///       {"type": "function", "function": {"name": "..."}},
///       {"type": "custom", "custom": {"name": "..."}}
///     ]
///   }
/// }
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AllowedToolsChoice<'a> {
    pub r#type: &'static str, // Always "allowed_tools"
    pub allowed_tools: AllowedToolsConstraint<'a>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AllowedToolsConstraint<'a> {
    pub mode: AllowedToolsMode,
    pub tools: Vec<ToolReference<'a>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AllowedToolsMode {
    Auto,
    Required,
}

/// A reference to a tool by name, used in allowed_tools constraint.
/// Can reference either a function tool or a custom tool.
/// Serializes as:
///   - Function: {"type": "function", "function": {"name": "tool_name"}}
///   - Custom: {"type": "custom", "custom": {"name": "tool_name"}}
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolReference<'a> {
    Function { function: SpecificToolFunction<'a> },
    Custom { custom: SpecificToolCustom<'a> },
}

impl Default for OpenAIToolChoice<'_> {
    fn default() -> Self {
        OpenAIToolChoice::String(OpenAIToolChoiceString::None)
    }
}

impl<'a> From<&'a ToolChoice> for OpenAIToolChoice<'a> {
    fn from(tool_choice: &'a ToolChoice) -> Self {
        match tool_choice {
            ToolChoice::None => OpenAIToolChoice::String(OpenAIToolChoiceString::None),
            ToolChoice::Auto => OpenAIToolChoice::String(OpenAIToolChoiceString::Auto),
            ToolChoice::Required => OpenAIToolChoice::String(OpenAIToolChoiceString::Required),
            ToolChoice::Specific(tool_name) => OpenAIToolChoice::Specific(SpecificToolChoice {
                r#type: OpenAIToolType::Function,
                function: SpecificToolFunction { name: tool_name },
            }),
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct StreamOptions {
    pub(super) include_usage: bool,
}

/// This struct defines the supported parameters for the OpenAI API
/// See the [OpenAI API documentation](https://platform.openai.com/docs/api-reference/chat/create)
/// for more details.
/// We are not handling logprobs, top_logprobs, n,
/// presence_penalty, seed, service_tier, stop, user,
/// or the deprecated function_call and functions arguments.
#[derive(Debug, Default, Serialize)]
struct OpenAIRequest<'a> {
    messages: Vec<OpenAIRequestMessage<'a>>,
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<OpenAIResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<OpenAITool<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<OpenAIToolChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<Cow<'a, [String]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    service_tier: Option<ServiceTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verbosity: Option<String>,
    /// Always `false`: the gateway persists inference data itself, so there is
    /// no reason to retain outputs on OpenAI's side (`previous_response_id` is
    /// not supported by the gateway either). `extra_body` can still override
    /// this for models that genuinely need server-side storage.
    store: bool,
}

impl<'a> OpenAIRequest<'a> {
    pub async fn new(
        model: &'a str,
        request: &'a ModelInferenceRequest<'_>,
        content_type_overrides: Option<&'a HashMap<String, ContentBlockType>>,
    ) -> Result<OpenAIRequest<'a>, Error> {
        let response_format =
            OpenAIResponseFormat::new(request.json_mode, request.output_schema, model);
        let stream_options = if request.stream {
            Some(StreamOptions {
                include_usage: true,
            })
        } else {
            None
        };
        let mut messages = prepare_openai_messages(
            request
                .system
                .as_deref()
                .map(|m| SystemOrDeveloper::System(Cow::Borrowed(m))),
            &request.messages,
            OpenAIMessagesConfig {
                json_mode: Some(&request.json_mode),
                provider_type: PROVIDER_TYPE,
                fetch_and_encode_input_files_before_inference: request
                    .fetch_and_encode_input_files_before_inference,
                content_type_overrides,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await?;

        let (tools, tool_choice, mut parallel_tool_calls) = prepare_openai_tools(request);
        if model.to_lowercase().starts_with("o1") && parallel_tool_calls == Some(false) {
            parallel_tool_calls = None;
        }

        if model.to_lowercase().starts_with("o1-mini")
            && let Some(OpenAIRequestMessage::System(_)) = messages.first()
            && let OpenAIRequestMessage::System(system_msg) = messages.remove(0)
        {
            let user_msg = OpenAIRequestMessage::User(OpenAIUserRequestMessage {
                content: vec![OpenAIContentBlock::Text {
                    text: system_msg.content,
                }],
            });
            messages.insert(0, user_msg);
        }

        let mut openai_request = OpenAIRequest {
            messages,
            model,
            temperature: request.temperature,
            max_completion_tokens: request.max_tokens,
            seed: request.seed,
            top_p: request.top_p,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            stream: request.stream,
            stream_options,
            response_format,
            tools,
            tool_choice,
            parallel_tool_calls,
            // allowed_tools is now part of tool_choice (AllowedToolsChoice variant)
            stop: request.borrow_stop_sequences(),
            reasoning_effort: None, // handled below
            service_tier: None,     // handled below
            verbosity: None,        // handled below
            store: false,
        };

        apply_inference_params(&mut openai_request, &request.inference_params_v2);

        Ok(openai_request)
    }
}

#[derive(Debug, Serialize)]
struct OpenAIBatchFileInput<'a> {
    custom_id: String,
    method: String,
    url: String,
    body: OpenAIBatchFileBody<'a>,
}

/// The per-line batch request body: chat completions or Responses API shape,
/// matching the batch file's target endpoint.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum OpenAIBatchFileBody<'a> {
    ChatCompletions(Box<OpenAIRequest<'a>>),
    Responses(Box<OpenAIResponsesRequest<'a>>),
}

impl<'a> OpenAIBatchFileInput<'a> {
    async fn new(
        inference_id: Uuid,
        model: &'a str,
        request: &'a ModelInferenceRequest<'_>,
        api_type: OpenAIAPIType,
        include_encrypted_reasoning: bool,
        provider_tools: &'a [Value],
    ) -> Result<Self, Error> {
        let (url, body) = match api_type {
            OpenAIAPIType::Responses => (
                "/v1/responses",
                OpenAIBatchFileBody::Responses(Box::new(
                    OpenAIResponsesRequest::new(
                        model,
                        PROVIDER_TYPE,
                        request,
                        include_encrypted_reasoning,
                        provider_tools,
                        // No TensorZero model/provider names are available on the
                        // batch path; they are only used for scoped provider tools
                        // and `Unknown` block attribution.
                        "",
                        "",
                    )
                    .await?,
                )),
            ),
            OpenAIAPIType::ChatCompletions => (
                "/v1/chat/completions",
                OpenAIBatchFileBody::ChatCompletions(Box::new(
                    OpenAIRequest::new(model, request, None).await?,
                )),
            ),
        };
        Ok(Self {
            custom_id: inference_id.to_string(),
            method: "POST".to_string(),
            url: url.to_string(),
            body,
        })
    }
}

#[derive(Debug, Serialize)]
struct OpenAIBatchRequest<'a> {
    input_file_id: &'a str,
    endpoint: &'a str,
    completion_window: &'a str,
    // metadata: HashMap<String, String>
}

impl<'a> OpenAIBatchRequest<'a> {
    fn new(input_file_id: &'a str, endpoint: &'a str) -> Self {
        Self {
            input_file_id,
            endpoint,
            completion_window: "24h",
        }
    }
}

pub(crate) use tensorzero_types_providers::openai::{
    OpenAIFinishReason, OpenAIResponseToolCall, OpenAIUsage,
};

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(super) struct OpenAIEmbeddingUsage {
    pub prompt_tokens: Option<u32>,
}

impl From<OpenAIEmbeddingUsage> for Usage {
    fn from(usage: OpenAIEmbeddingUsage) -> Self {
        Usage {
            input_tokens: usage.prompt_tokens,
            output_tokens: Some(0), // this is always zero for embeddings
            provider_cache_read_input_tokens: None,
            provider_cache_write_input_tokens: None,
            cost: None,
            currency: None,
        }
    }
}

pub(super) fn openai_response_tool_call_to_tensorzero_tool_call(
    openai_tool_call: OpenAIResponseToolCall,
) -> ToolCall {
    match openai_tool_call {
        OpenAIResponseToolCall::Function { id, function } => ToolCall {
            id,
            name: function.name,
            arguments: function.arguments,
        },
        OpenAIResponseToolCall::Custom { id, custom } => ToolCall {
            id,
            name: custom.name,
            arguments: custom.input,
        },
    }
}

/// Raw helper for deserializing both `reasoning` and `reasoning_content` fields.
/// vLLM renamed `reasoning_content` to `reasoning` in v0.8. Between v0.8 and v0.18,
/// both fields are sent simultaneously (typically one null) for backwards compatibility.
/// `reasoning_content` was fully removed in v0.19.
/// We prefer `reasoning` (the new name) and fall back to `reasoning_content`.
/// We can't use `#[serde(alias)]` because it errors on duplicate keys.
#[derive(Deserialize)]
struct OpenAIResponseMessageRaw {
    content: Option<String>,
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    tool_calls: Option<Vec<OpenAIResponseToolCall>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct OpenAIResponseMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tool_calls: Option<Vec<OpenAIResponseToolCall>>,
}

impl<'de> serde::Deserialize<'de> for OpenAIResponseMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = OpenAIResponseMessageRaw::deserialize(deserializer)?;
        Ok(OpenAIResponseMessage {
            content: raw.content,
            reasoning_content: raw.reasoning.or(raw.reasoning_content),
            tool_calls: raw.tool_calls,
        })
    }
}

// Leaving out logprobs and finish_reason for now
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub(super) struct OpenAIResponseChoice {
    pub(super) index: u8,
    pub(super) message: OpenAIResponseMessage,
    pub(super) finish_reason: OpenAIFinishReason,
}

// Leaving out id, created, model, service_tier, system_fingerprint, object for now
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub(super) struct OpenAIResponse {
    pub(super) choices: Vec<OpenAIResponseChoice>,
    #[serde(default)]
    pub(super) usage: Option<OpenAIUsage>,
}

struct OpenAIResponseWithMetadata<'a> {
    response: OpenAIResponse,
    latency: Latency,
    raw_request: String,
    generic_request: &'a ModelInferenceRequest<'a>,
    raw_response: String,
    model_inference_id: Uuid,
}

impl<'a> TryFrom<OpenAIResponseWithMetadata<'a>> for ProviderInferenceResponse {
    type Error = Error;
    fn try_from(value: OpenAIResponseWithMetadata<'a>) -> Result<Self, Self::Error> {
        let OpenAIResponseWithMetadata {
            mut response,
            latency,
            raw_request,
            raw_response,
            generic_request,
            model_inference_id,
        } = value;
        if response.choices.len() != 1 {
            return Err(ErrorDetails::InferenceServer {
                message: format!(
                    "Response has invalid number of choices: {}. Expected 1.",
                    response.choices.len()
                ),
                raw_request: Some(raw_request),
                raw_response: Some(serde_json::to_string(&response).unwrap_or_default()),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
            }
            .into());
        }
        let OpenAIResponseChoice {
            message,
            finish_reason,
            ..
        } = response
            .choices
            .pop()
            .ok_or_else(|| Error::new(ErrorDetails::InferenceServer {
                message: "Response has no choices (this should never happen). Please file a bug report: https://github.com/tensorzero/tensorzero/issues/new".to_string(),
                raw_request: Some(raw_request.clone()),
                raw_response: Some(serde_json::to_string(&response).unwrap_or_default()),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
            }))?;
        let mut content: Vec<ContentBlockOutput> = Vec::new();
        if let Some(reasoning) = message.reasoning_content {
            content.push(ContentBlockOutput::Thought(Thought {
                text: Some(reasoning),
                signature: None,
                summary: None,
                provider_type: Some(PROVIDER_TYPE.to_string()),
                extra_data: None,
            }));
        }
        if let Some(text) = message.content {
            content.push(text.into());
        }
        if let Some(tool_calls) = message.tool_calls {
            for tool_call in tool_calls {
                content.push(ContentBlockOutput::ToolCall(
                    openai_response_tool_call_to_tensorzero_tool_call(tool_call),
                ));
            }
        };
        let raw_usage = openai_usage_from_raw_response(&raw_response).map(|usage| {
            raw_usage_entries_from_value(
                model_inference_id,
                PROVIDER_TYPE,
                ApiType::ChatCompletions,
                usage,
            )
        });
        let usage = response.usage.into();
        let system = generic_request.system.clone();
        let messages = generic_request.messages.clone();
        Ok(ProviderInferenceResponse::new(
            ProviderInferenceResponseArgs {
                id: model_inference_id,
                output: content,
                system,
                input_messages: messages,
                raw_request,
                raw_response: raw_response.clone(),
                raw_usage,
                relay_raw_response: None,
                usage,
                provider_latency: latency,
                finish_reason: Some(finish_reason.into()),
            },
        ))
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct OpenAIFunctionCallChunk {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct OpenAIToolCallChunk {
    index: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    // NOTE: these are externally tagged enums, for now we're gonna just keep this hardcoded as there's only one option
    // If we were to do this better, we would need to check the `type` field
    function: OpenAIFunctionCallChunk,
}

/// Raw helper for deserializing both `reasoning` and `reasoning_content` fields in streaming deltas.
/// See `OpenAIResponseMessageRaw` for details on the field name transition.
#[derive(Deserialize)]
struct OpenAIDeltaRaw {
    content: Option<String>,
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    tool_calls: Option<Vec<OpenAIToolCallChunk>>,
}

// This doesn't include role
#[derive(Clone, Debug, PartialEq, Serialize)]
struct OpenAIDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAIToolCallChunk>>,
}

impl<'de> serde::Deserialize<'de> for OpenAIDelta {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = OpenAIDeltaRaw::deserialize(deserializer)?;
        Ok(OpenAIDelta {
            content: raw.content,
            reasoning_content: raw.reasoning.or(raw.reasoning_content),
            tool_calls: raw.tool_calls,
        })
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct OpenAIChatChunkChoice {
    delta: OpenAIDelta,
    #[serde(default)]
    #[serde(deserialize_with = "empty_string_as_none")]
    finish_reason: Option<OpenAIFinishReason>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct OpenAIChatChunk {
    choices: Vec<OpenAIChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<OpenAIUsage>,
}

/// Maps an OpenAI chunk to a TensorZero chunk for streaming inferences
fn openai_to_tensorzero_chunk(
    raw_message: String,
    mut chunk: OpenAIChatChunk,
    latency: Duration,
    tool_call_ids: &mut Vec<String>,
    model_inference_id: Uuid,
    provider_type: &str,
) -> Result<ProviderInferenceResponseChunk, Error> {
    if chunk.choices.len() > 1 {
        return Err(ErrorDetails::InferenceServer {
            message: "Response has invalid number of choices: {}. Expected 1.".to_string(),
            raw_request: None,
            raw_response: Some(serde_json::to_string(&chunk).unwrap_or_default()),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
        }
        .into());
    }
    let raw_usage = openai_usage_from_raw_response(&raw_message).map(|usage| {
        raw_usage_entries_from_value(
            model_inference_id,
            provider_type,
            ApiType::ChatCompletions,
            usage,
        )
    });
    let usage = chunk.usage.map(Into::into);
    let mut content = vec![];
    let mut finish_reason = None;
    if let Some(choice) = chunk.choices.pop() {
        if let Some(choice_finish_reason) = choice.finish_reason {
            finish_reason = Some(choice_finish_reason.into());
        }
        if let Some(reasoning) = choice.delta.reasoning_content {
            // We don't have real chunk ids, so always use chunk id 1 for reasoning content
            // (which should get concatenated into a single ContentBlock by the client)
            content.push(ContentBlockChunk::Thought(ThoughtChunk {
                text: Some(reasoning),
                signature: None,
                provider_type: Some(PROVIDER_TYPE.to_string()),
                id: "1".to_string(),
                summary_id: None,
                summary_text: None,
                extra_data: None,
            }));
        }
        if let Some(text) = choice.delta.content {
            content.push(ContentBlockChunk::Text(TextChunk {
                text,
                id: "0".to_string(),
            }));
        }
        if let Some(tool_calls) = choice.delta.tool_calls {
            for tool_call in tool_calls {
                let index = tool_call.index;
                let id = match tool_call.id {
                    Some(id) => {
                        tool_call_ids.push(id.clone());
                        id
                    }
                    None => {
                        tool_call_ids
                            .get(index as usize)
                            .ok_or_else(|| Error::new(ErrorDetails::InferenceServer {
                                message: "Tool call index out of bounds (meaning we haven't seen this many ids in the stream)".to_string(),
                                raw_request: None,
                                raw_response: None,
                                provider_type: PROVIDER_TYPE.to_string(),
                                api_type: ApiType::ChatCompletions,
                            }))?
                            .clone()
                    }
                };

                content.push(ContentBlockChunk::ToolCall(ToolCallChunk {
                    id,
                    raw_name: tool_call.function.name,
                    raw_arguments: tool_call.function.arguments.unwrap_or_default(),
                }));
            }
        }
    }

    Ok(match raw_usage {
        Some(entries) => ProviderInferenceResponseChunk::new_with_raw_usage(
            content,
            usage,
            raw_message,
            latency,
            finish_reason,
            Some(entries),
        ),
        None => {
            ProviderInferenceResponseChunk::new(content, usage, raw_message, latency, finish_reason)
        }
    })
}

fn openai_usage_from_raw_response(raw_response: &str) -> Option<Value> {
    serde_json::from_str::<Value>(raw_response)
        .ok()
        .and_then(|value| value.get("usage").filter(|v| !v.is_null()).cloned())
}

#[derive(Debug, Serialize)]
struct OpenAIEmbeddingRequest<'a> {
    model: &'a str,
    input: &'a EmbeddingInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
    encoding_format: EmbeddingEncodingFormat,
}

impl<'a> OpenAIEmbeddingRequest<'a> {
    fn new(
        model: &'a str,
        input: &'a EmbeddingInput,
        dimensions: Option<u32>,
        encoding_format: EmbeddingEncodingFormat,
    ) -> Self {
        Self {
            model,
            input,
            dimensions,
            encoding_format,
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct OpenAIEmbeddingResponse {
    data: Vec<OpenAIEmbeddingData>,
    usage: Option<OpenAIEmbeddingUsage>,
}

struct OpenAIEmbeddingResponseWithMetadata<'a> {
    response: OpenAIEmbeddingResponse,
    latency: Latency,
    request: OpenAIEmbeddingRequest<'a>,
    raw_response: String,
}

#[derive(Debug, Deserialize, Serialize)]
struct OpenAIEmbeddingData {
    embedding: Embedding,
}

impl<'a> TryFrom<OpenAIEmbeddingResponseWithMetadata<'a>> for EmbeddingProviderResponse {
    type Error = Error;
    fn try_from(response: OpenAIEmbeddingResponseWithMetadata<'a>) -> Result<Self, Self::Error> {
        let OpenAIEmbeddingResponseWithMetadata {
            response,
            latency,
            request,
            raw_response,
        } = response;
        let raw_request = serde_json::to_string(&request).map_err(|e| {
            Error::new(ErrorDetails::InferenceServer {
                message: format!(
                    "Error serializing request body as JSON: {}",
                    DisplayOrDebugGateway::new(e)
                ),
                raw_request: Some(serde_json::to_string(&request).unwrap_or_default()),
                raw_response: None,
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::Embeddings,
            })
        })?;

        let embeddings = response
            .data
            .into_iter()
            .map(|embedding| embedding.embedding)
            .collect();
        let provider_usage = response.usage;
        let usage = provider_usage.clone().map(Into::into).unwrap_or_default();
        let raw_usage_value = openai_usage_from_raw_response(&raw_response);
        let mut embedding_response = EmbeddingProviderResponse::new(
            embeddings,
            request.input.clone(),
            raw_request,
            raw_response,
            usage,
            latency,
            None,
        );
        embedding_response.raw_usage = raw_usage_value.map(|usage| {
            raw_usage_entries_from_value(
                embedding_response.id,
                PROVIDER_TYPE,
                ApiType::Embeddings,
                usage,
            )
        });
        Ok(embedding_response)
    }
}

#[derive(Debug, Deserialize)]
struct OpenAIFileResponse {
    id: String,
}

#[derive(Debug, Deserialize)]
struct OpenAIBatchResponse {
    id: String,
    // object: String,
    // endpoint: String,
    errors: Option<OpenAIBatchErrors>,
    // input_file_id: String,
    // completion_window: String,
    status: OpenAIBatchStatus,
    output_file_id: Option<String>,
    error_file_id: Option<String>,
    // created_at: i64,
    // in_progress_at: Option<i64>,
    // expires_at: i64,
    // finalizing_at: Option<i64>,
    // completed_at: Option<i64>,
    // failed_at: Option<i64>,
    // expired_at: Option<i64>,
    // cancelling_at: Option<i64>,
    // cancelled_at: Option<i64>,
    // request_counts: OpenAIBatchRequestCounts,
    // metadata: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum OpenAIBatchStatus {
    Validating,
    Failed,
    InProgress,
    Finalizing,
    Completed,
    Expired,
    Cancelling,
    Cancelled,
}

impl From<OpenAIBatchStatus> for BatchStatus {
    fn from(status: OpenAIBatchStatus) -> Self {
        match status {
            OpenAIBatchStatus::Completed => BatchStatus::Completed,
            OpenAIBatchStatus::Validating
            | OpenAIBatchStatus::InProgress
            | OpenAIBatchStatus::Finalizing => BatchStatus::Pending,
            OpenAIBatchStatus::Failed
            | OpenAIBatchStatus::Expired
            | OpenAIBatchStatus::Cancelling
            | OpenAIBatchStatus::Cancelled => BatchStatus::Failed,
        }
    }
}

impl TryFrom<OpenAIBatchFileRow> for ProviderBatchInferenceOutput {
    type Error = Error;

    fn try_from(row: OpenAIBatchFileRow) -> Result<Self, Self::Error> {
        // Batch output rows carry whichever body shape the target endpoint
        // produced: Responses API bodies have `"object": "response"` and an
        // `output` array; chat completion bodies have `choices`.
        let is_responses_body = row.response.body.get("object").and_then(Value::as_str)
            == Some("response")
            || (row.response.body.get("output").is_some()
                && row.response.body.get("choices").is_none());
        if is_responses_body {
            let body = serde_json::to_string(&row.response.body).map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!(
                        "Error serializing batch responses body: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                })
            })?;
            let response: OpenAIResponsesResponse = serde_json::from_str(&body).map_err(|e| {
                Error::new(ErrorDetails::InferenceServer {
                    message: format!(
                        "Error parsing batch responses body: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                    raw_request: None,
                    raw_response: Some(body.clone()),
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type: ApiType::Responses,
                })
            })?;
            return response.into_batch_output(row.inference_id, body.clone());
        }
        let mut response: OpenAIResponse =
            serde_json::from_value(row.response.body).map_err(|e| {
                Error::new(ErrorDetails::InferenceServer {
                    message: format!(
                        "Error parsing batch chat completion body: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                    raw_request: None,
                    raw_response: None,
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type: ApiType::ChatCompletions,
                })
            })?;
        // Validate we have exactly one choice
        if response.choices.len() != 1 {
            return Err(ErrorDetails::InferenceServer {
                message: format!(
                    "Response has invalid number of choices: {}. Expected 1.",
                    response.choices.len()
                ),
                raw_request: None,
                raw_response: Some(serde_json::to_string(&response).unwrap_or_default()),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
            }
            .into());
        }

        // Convert response to raw string for storage
        let raw_response = serde_json::to_string(&response).map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!("Error parsing response: {}", DisplayOrDebugGateway::new(e)),
            })
        })?;

        // Extract the message from choices
        let OpenAIResponseChoice {
            message,
            finish_reason,
            ..
        } = response
            .choices
            .pop()
            .ok_or_else(|| Error::new(ErrorDetails::InferenceServer {
                message: "Response has no choices (this should never happen). Please file a bug report: https://github.com/tensorzero/tensorzero/issues/new".to_string(),
                raw_request: None,
                raw_response: Some(raw_response.clone()),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
            }))?;

        // Convert message content to ContentBlocks
        let mut content: Vec<ContentBlockOutput> = Vec::new();
        if let Some(text) = message.content {
            content.push(text.into());
        }
        if let Some(tool_calls) = message.tool_calls {
            for tool_call in tool_calls {
                content.push(ContentBlockOutput::ToolCall(
                    openai_response_tool_call_to_tensorzero_tool_call(tool_call),
                ));
            }
        }

        Ok(Self {
            id: row.inference_id,
            output: content,
            raw_response,
            usage: response.usage.into(),
            finish_reason: Some(finish_reason.into()),
        })
    }
}

#[derive(Debug, Deserialize)]
struct OpenAIBatchErrors {
    // object: String,
    data: Vec<OpenAIBatchError>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OpenAIBatchError {
    code: String,
    message: String,
    param: Option<String>,
    line: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct OpenAIBatchFileRow {
    #[serde(rename = "custom_id")]
    inference_id: Uuid,
    response: OpenAIBatchFileResponse,
}

#[derive(Debug, Deserialize)]
struct OpenAIBatchFileResponse {
    // status_code: u16,
    // request_id: String,
    // Kept as a raw value so we can detect the body shape (chat completions vs
    // Responses API) before parsing.
    body: Value,
}

#[cfg(test)]
mod tests {
    use base64::Engine;
    use base64::prelude::*;
    use futures::FutureExt;
    use googletest::prelude::*;
    use googletest_matchers::matches_json_literal;
    use serde_json::json;
    use std::borrow::Cow;

    use crate::providers::test_helpers::ToolCallConfig;
    use crate::providers::test_helpers::{
        MULTI_PROVIDER_TOOL_CONFIG, MULTI_TOOL_CONFIG, QUERY_TOOL, WEATHER_PROVIDER_TOOL_CONFIG,
        WEATHER_TOOL, WEATHER_TOOL_CONFIG, picture_tool_result_message,
    };
    use crate::utils::testing::capture_logs;
    use tensorzero_inference_types::{FinishReason, PendingObjectStoreFile, RequestMessage};
    use tensorzero_types::Detail;
    use tensorzero_types::storage::{StorageKind, StoragePath};
    use tensorzero_types::{FunctionType, ObjectStorageFile, ObjectStoragePointer};
    use tensorzero_types_providers::openai::OpenAIResponseFunctionCall;

    use super::*;

    static FERRIS_PNG: &[u8] =
        include_bytes!("../../../../tensorzero-core/tests/e2e/providers/ferris.png");

    #[test]
    fn test_openai_input_audio_url_serializes_without_data() {
        let block = OpenAIContentBlock::InputAudio {
            input_audio: OpenAIInputAudio {
                data: None,
                format: Some(Cow::Borrowed("wav")),
                url: Some(Cow::Borrowed("https://audio.test/a.wav")),
            },
        };
        let value = serde_json::to_value(&block).unwrap();
        assert_eq!(value["type"], "input_audio");
        assert_eq!(value["input_audio"]["url"], "https://audio.test/a.wav");
        assert_eq!(value["input_audio"]["format"], "wav");
        assert!(value["input_audio"].get("data").is_none());
    }

    #[gtest]
    #[tokio::test]
    async fn test_alibaba_audio_wire_format() {
        for (endpoint, alibaba, volcengine) in [
            (
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                true,
                false,
            ),
            (
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                true,
                false,
            ),
            (
                "https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                true,
                false,
            ),
            ("https://api.openai.com/v1", false, false),
            (
                "https://dashscope.aliyuncs.com.example.com/v1",
                false,
                false,
            ),
            ("https://custom-alibaba.example.com/v1", true, false),
            ("https://ark.cn-beijing.volces.com/api/v3", false, true),
        ] {
            let provider = OpenAIProvider::new(
                "qwen3.5-omni-plus".to_owned(),
                Some(Url::parse(endpoint).expect("valid test endpoint")),
                OpenAICredentials::None,
                OpenAIAPIType::ChatCompletions,
                false,
                vec![],
                HashMap::new(),
            )
            .expect("provider should construct");
            let provider = if volcengine {
                provider.with_volcengine_audio_compat()
            } else if endpoint.contains("custom-alibaba") {
                provider.with_alibaba_audio_compat()
            } else {
                provider
            };
            for remote in [false, true] {
                let data = BASE64_STANDARD.encode(b"audio fixture");
                let resolved = ObjectStorageFile {
                    file: ObjectStoragePointer {
                        source_url: None,
                        mime_type: "audio/mpeg".parse().expect("valid MIME"),
                        storage_path: StoragePath {
                            kind: StorageKind::Disabled,
                            path: object_store::path::Path::from("audio.mp3"),
                        },
                        detail: None,
                        filename: None,
                    },
                    data: data.clone(),
                };
                let url = "https://audio.example.com/fixture.mp3";
                let file = if remote {
                    LazyFile::Url {
                        file_url: FileUrl {
                            url: Url::parse(url).expect("valid fixture URL"),
                            mime_type: Some("audio/mpeg".parse().expect("valid MIME")),
                            detail: None,
                            filename: None,
                        },
                        future: async move {
                            assert!(
                                !alibaba && !volcengine,
                                "URL-compatible providers must not download remote audio"
                            );
                            Ok(resolved)
                        }
                        .boxed()
                        .shared(),
                    }
                } else {
                    LazyFile::Base64(PendingObjectStoreFile(resolved))
                };
                let request = ModelInferenceRequest {
                    messages: vec![RequestMessage {
                        role: Role::User,
                        content: vec![ContentBlock::File(Box::new(file))],
                    }],
                    ..Default::default()
                };
                let body = provider
                    .make_body_with_api_type(
                        &request,
                        "audio",
                        "alibaba",
                        OpenAIAPIType::ChatCompletions,
                    )
                    .await
                    .expect("audio request should serialize");
                let expected_data = if alibaba && remote {
                    url.to_owned()
                } else if alibaba {
                    format!("data:audio/mpeg;base64,{data}")
                } else {
                    data
                };
                let expected_audio = if volcengine && remote {
                    json!({"url": url, "format": "mp3"})
                } else {
                    json!({"data": expected_data, "format": "mp3"})
                };
                expect_that!(
                    body["messages"][0]["content"][0],
                    eq(&json!({"type": "input_audio", "input_audio": expected_audio}))
                );
            }
        }
    }

    #[gtest]
    fn test_effective_api_type_request_override() {
        let make_provider = |api_type| {
            OpenAIProvider::new(
                "gpt-4.1-mini".to_string(),
                None,
                OpenAICredentials::None,
                api_type,
                false,
                vec![],
                HashMap::new(),
            )
            .expect("provider should construct")
        };
        let provider_chat = make_provider(OpenAIAPIType::ChatCompletions);
        let provider_responses = make_provider(OpenAIAPIType::Responses);

        // No inbound preference: the configured `api_type` wins.
        let request = ModelInferenceRequest::default();
        expect_that!(
            provider_chat.effective_api_type(&request),
            eq(OpenAIAPIType::ChatCompletions)
        );
        expect_that!(
            provider_responses.effective_api_type(&request),
            eq(OpenAIAPIType::Responses)
        );

        // Inbound `/openai/v1/responses`: Responses outbound even for a
        // chat-configured provider (protocol preservation).
        let request = ModelInferenceRequest {
            requested_api_type: Some(ApiType::Responses),
            ..Default::default()
        };
        expect_that!(
            provider_chat.effective_api_type(&request),
            eq(OpenAIAPIType::Responses)
        );

        // Inbound `/openai/v1/chat/completions`: chat outbound even for a
        // responses-configured provider (downgrade conversion).
        let request = ModelInferenceRequest {
            requested_api_type: Some(ApiType::ChatCompletions),
            ..Default::default()
        };
        expect_that!(
            provider_responses.effective_api_type(&request),
            eq(OpenAIAPIType::ChatCompletions)
        );
    }

    #[tokio::test]
    async fn test_wrapped_provider_make_body_uses_configured_api_type() {
        // Hosting providers (e.g. AWS SageMaker) pin the OpenAI provider to
        // the configured protocol regardless of the inbound preference: the
        // `WrappedProvider` entry point must follow `self.api_type`, not
        // `requested_api_type` (that override only applies on the
        // provider-owned `infer`/`infer_stream` paths).
        let provider = OpenAIProvider::new(
            "gpt-4.1-mini".to_string(),
            None,
            OpenAICredentials::None,
            OpenAIAPIType::ChatCompletions,
            false,
            vec![],
            HashMap::new(),
        )
        .expect("provider should construct");

        let request = ModelInferenceRequest {
            requested_api_type: Some(ApiType::Responses),
            ..Default::default()
        };
        let provider_request = ProviderInferenceRequest {
            request: &request,
            model_name: "model",
            provider_name: "provider",
            model_inference_id: Uuid::now_v7(),
        };
        let body = provider.make_body(provider_request).await.unwrap();
        // Chat-completions shape: `messages` present, Responses-only `input` absent.
        assert!(body.get("messages").is_some());
        assert!(body.get("input").is_none());
    }

    #[gtest]
    fn test_effective_api_type_structured_output_fallback_to_chat() {
        let make_provider = |fallback| {
            let provider = OpenAIProvider::new(
                "gpt-4.1-mini".to_string(),
                None,
                OpenAICredentials::None,
                OpenAIAPIType::ChatCompletions,
                false,
                vec![],
                HashMap::new(),
            )
            .expect("provider should construct");
            if fallback {
                provider.with_responses_structured_output_fallback_to_chat()
            } else {
                provider
            }
        };
        let flagged = make_provider(true);
        let plain = make_provider(false);

        // Inbound Responses WITHOUT a response format: stays on Responses
        // (streaming/reasoning benefits keep working).
        let request = ModelInferenceRequest {
            requested_api_type: Some(ApiType::Responses),
            ..Default::default()
        };
        expect_that!(
            flagged.effective_api_type(&request),
            eq(OpenAIAPIType::Responses)
        );

        // Inbound Responses WITH structured output (json_schema -> json_mode
        // Strict, json_object -> On): downgraded to chat completions.
        for json_mode in [
            ModelInferenceRequestJsonMode::Strict,
            ModelInferenceRequestJsonMode::On,
        ] {
            let request = ModelInferenceRequest {
                requested_api_type: Some(ApiType::Responses),
                json_mode,
                ..Default::default()
            };
            expect_that!(
                flagged.effective_api_type(&request),
                eq(OpenAIAPIType::ChatCompletions)
            );
            // Without the flag: no downgrade (protocol preservation).
            expect_that!(
                plain.effective_api_type(&request),
                eq(OpenAIAPIType::Responses)
            );
        }
    }

    #[gtest]
    fn test_effective_api_type_json_schema_fallback_keeps_json_object_on_responses() {
        let provider = OpenAIProvider::new(
            "mimo-v2.6-pro".to_string(),
            None,
            OpenAICredentials::None,
            OpenAIAPIType::ChatCompletions,
            false,
            vec![],
            HashMap::new(),
        )
        .expect("provider should construct")
        .with_responses_json_schema_fallback_to_chat();
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
        });

        // JSON mode stays on Responses: MiMo honors text.format json_object.
        let json_object = ModelInferenceRequest {
            requested_api_type: Some(ApiType::Responses),
            json_mode: ModelInferenceRequestJsonMode::On,
            ..Default::default()
        };
        expect_that!(
            provider.effective_api_type(&json_object),
            eq(OpenAIAPIType::Responses)
        );

        // Strict mode without a schema is sent as json_object, which MiMo accepts.
        let strict_without_schema = ModelInferenceRequest {
            requested_api_type: Some(ApiType::Responses),
            json_mode: ModelInferenceRequestJsonMode::Strict,
            ..Default::default()
        };
        expect_that!(
            provider.effective_api_type(&strict_without_schema),
            eq(OpenAIAPIType::Responses)
        );

        // Strict mode with a schema would be text.format json_schema, which
        // MiMo rejects. Send it over chat completions instead.
        let strict_with_schema = ModelInferenceRequest {
            requested_api_type: Some(ApiType::Responses),
            json_mode: ModelInferenceRequestJsonMode::Strict,
            output_schema: Some(&schema),
            ..Default::default()
        };
        expect_that!(
            provider.effective_api_type(&strict_with_schema),
            eq(OpenAIAPIType::ChatCompletions)
        );

        // Inbound chat completions stay on chat even when a schema is present.
        let inbound_chat = ModelInferenceRequest {
            requested_api_type: Some(ApiType::ChatCompletions),
            json_mode: ModelInferenceRequestJsonMode::Strict,
            output_schema: Some(&schema),
            ..Default::default()
        };
        expect_that!(
            provider.effective_api_type(&inbound_chat),
            eq(OpenAIAPIType::ChatCompletions)
        );
    }

    #[test]
    fn test_get_chat_url() {
        // Test with custom base URL
        let custom_base = "https://custom.openai.com/api/";
        let custom_url = get_chat_url(&Url::parse(custom_base).unwrap()).unwrap();
        assert_eq!(
            custom_url.as_str(),
            "https://custom.openai.com/api/chat/completions"
        );

        // Test with URL without trailing slash
        let unjoinable_url = get_chat_url(&Url::parse("https://example.com").unwrap());
        assert!(unjoinable_url.is_ok());
        assert_eq!(
            unjoinable_url.unwrap().as_str(),
            "https://example.com/chat/completions"
        );
        // Test with URL that can't be joined
        let unjoinable_url = get_chat_url(&Url::parse("https://example.com/foo").unwrap());
        assert!(unjoinable_url.is_ok());
        assert_eq!(
            unjoinable_url.unwrap().as_str(),
            "https://example.com/foo/chat/completions"
        );
    }

    #[test]
    fn test_handle_openai_error() {
        use reqwest::StatusCode;

        // Test unauthorized error without request_id
        let unauthorized = handle_openai_error(
            "Request Body",
            StatusCode::UNAUTHORIZED,
            "Unauthorized access",
            PROVIDER_TYPE,
            None,
            ApiType::ChatCompletions,
        );
        let details = unauthorized.get_details();
        assert!(matches!(details, ErrorDetails::InferenceClient { .. }));
        if let ErrorDetails::InferenceClient {
            status_code,
            message,
            raw_request,
            raw_response,
            provider_type: provider,
            ..
        } = details
        {
            assert_eq!(message, "Unauthorized access");
            assert_eq!(*status_code, Some(StatusCode::UNAUTHORIZED));
            assert_eq!(provider, PROVIDER_TYPE);
            assert_eq!(*raw_request, Some("Request Body".to_string()));
            assert_eq!(*raw_response, Some("Unauthorized access".to_string()));
        }

        // Test unauthorized error with request_id
        let unauthorized_with_id = handle_openai_error(
            "Request Body",
            StatusCode::UNAUTHORIZED,
            "Unauthorized access",
            PROVIDER_TYPE,
            Some("req_abc123"),
            ApiType::ChatCompletions,
        );
        let details = unauthorized_with_id.get_details();
        if let ErrorDetails::InferenceClient { message, .. } = details {
            assert_eq!(message, "Unauthorized access [request_id: req_abc123]");
        }

        // Test forbidden error
        let forbidden = handle_openai_error(
            "Request Body",
            StatusCode::FORBIDDEN,
            "Forbidden access",
            PROVIDER_TYPE,
            None,
            ApiType::ChatCompletions,
        );
        let details = forbidden.get_details();
        assert!(matches!(details, ErrorDetails::InferenceClient { .. }));
        if let ErrorDetails::InferenceClient {
            message,
            status_code,
            raw_request,
            raw_response,
            provider_type: provider,
            ..
        } = details
        {
            assert_eq!(message, "Forbidden access");
            assert_eq!(*status_code, Some(StatusCode::FORBIDDEN));
            assert_eq!(provider, PROVIDER_TYPE);
            assert_eq!(*raw_request, Some("Request Body".to_string()));
            assert_eq!(*raw_response, Some("Forbidden access".to_string()));
        }

        // Test rate limit error
        let rate_limit = handle_openai_error(
            "Request Body",
            StatusCode::TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            PROVIDER_TYPE,
            None,
            ApiType::ChatCompletions,
        );
        let details = rate_limit.get_details();
        assert!(matches!(details, ErrorDetails::InferenceClient { .. }));
        if let ErrorDetails::InferenceClient {
            message,
            status_code,
            raw_request,
            raw_response,
            provider_type: provider,
            ..
        } = details
        {
            assert_eq!(message, "Rate limit exceeded");
            assert_eq!(*status_code, Some(StatusCode::TOO_MANY_REQUESTS));
            assert_eq!(provider, PROVIDER_TYPE);
            assert_eq!(*raw_request, Some("Request Body".to_string()));
            assert_eq!(*raw_response, Some("Rate limit exceeded".to_string()));
        }

        // Test server error
        let server_error = handle_openai_error(
            "Request Body",
            StatusCode::INTERNAL_SERVER_ERROR,
            "Server error",
            PROVIDER_TYPE,
            None,
            ApiType::ChatCompletions,
        );
        let details = server_error.get_details();
        assert!(matches!(details, ErrorDetails::InferenceServer { .. }));
        if let ErrorDetails::InferenceServer {
            message,
            raw_request,
            raw_response,
            provider_type: provider,
            ..
        } = details
        {
            assert_eq!(message, "Server error");
            assert_eq!(provider, PROVIDER_TYPE);
            assert_eq!(*raw_request, Some("Request Body".to_string()));
            assert_eq!(*raw_response, Some("Server error".to_string()));
        }
    }

    #[tokio::test]
    async fn test_openai_request_new() {
        // Test basic request
        let basic_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![
                RequestMessage {
                    role: Role::User,
                    content: vec!["Hello".to_string().into()],
                },
                RequestMessage {
                    role: Role::Assistant,
                    content: vec!["Hi there!".to_string().into()],
                },
            ],
            system: None,
            tool_config: None,
            temperature: Some(0.7),
            max_tokens: Some(100),
            seed: Some(69),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            stream: true,
            json_mode: ModelInferenceRequestJsonMode::Off,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let openai_request = OpenAIRequest::new("gpt-4.1-mini", &basic_request, None)
            .await
            .unwrap();

        assert_eq!(openai_request.model, "gpt-4.1-mini");
        assert_eq!(openai_request.messages.len(), 2);
        assert_eq!(openai_request.temperature, Some(0.7));
        assert_eq!(openai_request.max_completion_tokens, Some(100));
        assert_eq!(openai_request.seed, Some(69));
        assert_eq!(openai_request.top_p, Some(0.9));
        assert_eq!(openai_request.presence_penalty, Some(0.1));
        assert_eq!(openai_request.frequency_penalty, Some(0.2));
        assert!(openai_request.stream);
        assert_eq!(openai_request.response_format, None);
        assert!(openai_request.tools.is_none());
        assert_eq!(openai_request.tool_choice, None);
        assert!(openai_request.parallel_tool_calls.is_none());
        // `store` is always false on the wire: the gateway persists inference
        // data itself, so OpenAI-side storage is never wanted by default.
        assert!(!openai_request.store);
        assert_eq!(
            serde_json::to_value(&openai_request).unwrap()["store"],
            serde_json::json!(false)
        );

        // Test request with tools and JSON mode
        let request_with_tools = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["What's the weather?".to_string().into()],
            }],
            system: None,
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::On,
            tool_config: Some(Cow::Borrowed(&*WEATHER_PROVIDER_TOOL_CONFIG)),
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let openai_request = OpenAIRequest::new("gpt-4", &request_with_tools, None)
            .await
            .unwrap();

        assert_eq!(openai_request.model, "gpt-4");
        assert_eq!(openai_request.messages.len(), 2); // We'll add a system message containing Json to fit OpenAI requirements
        assert_eq!(openai_request.temperature, None);
        assert_eq!(openai_request.max_completion_tokens, None);
        assert_eq!(openai_request.seed, None);
        assert_eq!(openai_request.top_p, None);
        assert_eq!(openai_request.presence_penalty, None);
        assert_eq!(openai_request.frequency_penalty, None);
        assert!(!openai_request.stream);
        assert_eq!(
            openai_request.response_format,
            Some(OpenAIResponseFormat::JsonObject)
        );
        assert!(openai_request.tools.is_some());
        let tools = openai_request.tools.as_ref().unwrap();
        match &tools[0] {
            OpenAITool::Function { function, .. } => {
                assert_eq!(function.name, WEATHER_TOOL.name());
                assert_eq!(function.parameters, WEATHER_TOOL.parameters());
            }
            OpenAITool::Custom { .. } => panic!("Expected Function tool"),
        }
        assert_eq!(
            openai_request.tool_choice,
            Some(OpenAIToolChoice::Specific(SpecificToolChoice {
                r#type: OpenAIToolType::Function,
                function: SpecificToolFunction {
                    name: WEATHER_TOOL.name(),
                }
            }))
        );

        // Test request with strict JSON mode with no output schema
        let request_with_tools = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["What's the weather?".to_string().into()],
            }],
            system: None,
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Strict,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let openai_request = OpenAIRequest::new("gpt-4", &request_with_tools, None)
            .await
            .unwrap();

        assert_eq!(openai_request.model, "gpt-4");
        assert_eq!(openai_request.messages.len(), 1);
        assert_eq!(openai_request.temperature, None);
        assert_eq!(openai_request.max_completion_tokens, None);
        assert_eq!(openai_request.seed, None);
        assert!(!openai_request.stream);
        assert_eq!(openai_request.top_p, None);
        assert_eq!(openai_request.presence_penalty, None);
        assert_eq!(openai_request.frequency_penalty, None);
        // Resolves to normal JSON mode since no schema is provided (this shouldn't really happen in practice)
        assert_eq!(
            openai_request.response_format,
            Some(OpenAIResponseFormat::JsonObject)
        );

        // Test request with strict JSON mode with an output schema
        let output_schema = json!({});
        let request_with_tools = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["What's the weather?".to_string().into()],
            }],
            system: None,
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Strict,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: Some(&output_schema),
            extra_body: Default::default(),
            ..Default::default()
        };

        let openai_request = OpenAIRequest::new("gpt-4", &request_with_tools, None)
            .await
            .unwrap();

        assert_eq!(openai_request.model, "gpt-4");
        assert_eq!(openai_request.messages.len(), 1);
        assert_eq!(openai_request.temperature, None);
        assert_eq!(openai_request.max_completion_tokens, None);
        assert_eq!(openai_request.seed, None);
        assert!(!openai_request.stream);
        assert_eq!(openai_request.top_p, None);
        assert_eq!(openai_request.presence_penalty, None);
        assert_eq!(openai_request.frequency_penalty, None);
        let expected_schema = serde_json::json!({"name": "response", "strict": true, "schema": {}});
        assert_eq!(
            openai_request.response_format,
            Some(OpenAIResponseFormat::JsonSchema {
                json_schema: expected_schema,
            })
        );
    }

    #[tokio::test]
    async fn test_openai_new_request_o1() {
        let request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["Hello".to_string().into()],
            }],
            system: None,
            temperature: Some(0.5),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            max_tokens: Some(100),
            seed: Some(69),
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let openai_request = OpenAIRequest::new("o1-preview", &request, None)
            .await
            .unwrap();

        assert_eq!(openai_request.model, "o1-preview");
        assert_eq!(openai_request.messages.len(), 1);
        assert!(!openai_request.stream);
        assert_eq!(openai_request.response_format, None);
        assert_eq!(openai_request.temperature, Some(0.5));
        assert_eq!(openai_request.max_completion_tokens, Some(100));
        assert_eq!(openai_request.seed, Some(69));
        assert_eq!(openai_request.top_p, Some(0.9));
        assert_eq!(openai_request.presence_penalty, Some(0.1));
        assert_eq!(openai_request.frequency_penalty, Some(0.2));
        assert!(openai_request.tools.is_none());

        // Test case: System message is converted to User message
        let request_with_system = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["Hello".to_string().into()],
            }],
            system: Some("This is the system message".to_string()),
            temperature: Some(0.5),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            max_tokens: Some(100),
            seed: Some(69),
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let openai_request_with_system = OpenAIRequest::new("o1-mini", &request_with_system, None)
            .await
            .unwrap();

        // Check that the system message was converted to a user message
        assert_eq!(openai_request_with_system.messages.len(), 2);
        assert!(
            matches!(
                openai_request_with_system.messages[0],
                OpenAIRequestMessage::User(ref msg) if msg.content == [OpenAIContentBlock::Text { text: "This is the system message".into() }]
            ),
            "Unexpected messages: {:?}",
            openai_request_with_system.messages
        );

        assert_eq!(openai_request_with_system.model, "o1-mini");
        assert!(!openai_request_with_system.stream);
        assert_eq!(openai_request_with_system.response_format, None);
        assert_eq!(openai_request_with_system.temperature, Some(0.5));
        assert_eq!(openai_request_with_system.max_completion_tokens, Some(100));
        assert_eq!(openai_request_with_system.seed, Some(69));
        assert!(openai_request_with_system.tools.is_none());
        assert_eq!(openai_request_with_system.top_p, Some(0.9));
        assert_eq!(openai_request_with_system.presence_penalty, Some(0.1));
        assert_eq!(openai_request_with_system.frequency_penalty, Some(0.2));
    }

    #[test]
    fn test_try_from_openai_response() {
        // Test case 1: Valid response with content
        let valid_response = OpenAIResponse {
            choices: vec![OpenAIResponseChoice {
                index: 0,
                message: OpenAIResponseMessage {
                    content: Some("Hello, world!".to_string()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: OpenAIFinishReason::Stop,
            }],
            usage: Some(OpenAIUsage {
                prompt_tokens: Some(10),
                completion_tokens: Some(20),
                prompt_tokens_details: None,
            }),
        };
        let generic_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["test_user".to_string().into()],
            }],
            system: None,
            temperature: Some(0.5),
            max_tokens: Some(100),
            seed: Some(69),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::On,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let request_body = OpenAIRequest {
            messages: vec![],
            model: "gpt-4.1-mini",
            temperature: Some(0.5),
            top_p: Some(0.5),
            presence_penalty: Some(0.5),
            frequency_penalty: Some(0.5),
            max_completion_tokens: Some(100),
            seed: Some(69),
            response_format: Some(OpenAIResponseFormat::Text),
            ..Default::default()
        };
        let raw_request = serde_json::to_string(&request_body).unwrap();
        let raw_response = "test_response".to_string();
        let result = ProviderInferenceResponse::try_from(OpenAIResponseWithMetadata {
            response: valid_response,
            latency: Latency::NonStreaming {
                response_time: Duration::from_millis(100),
            },
            raw_request: raw_request.clone(),
            generic_request: &generic_request,
            raw_response: raw_response.clone(),
            model_inference_id: Uuid::now_v7(),
        });
        assert!(result.is_ok());
        let inference_response = result.unwrap();
        assert_eq!(
            inference_response.output,
            vec!["Hello, world!".to_string().into()]
        );
        assert_eq!(inference_response.usage.input_tokens, Some(10));
        assert_eq!(inference_response.usage.output_tokens, Some(20));
        assert_eq!(inference_response.finish_reason, Some(FinishReason::Stop));
        assert_eq!(
            inference_response.provider_latency,
            Latency::NonStreaming {
                response_time: Duration::from_millis(100)
            }
        );
        assert_eq!(inference_response.raw_request, raw_request);
        assert_eq!(inference_response.raw_response, raw_response);
        assert_eq!(inference_response.system, None);
        assert_eq!(
            inference_response.input_messages,
            vec![RequestMessage {
                role: Role::User,
                content: vec!["test_user".to_string().into()],
            }]
        );
        // Test case 2: Valid response with tool calls
        let valid_response_with_tools = OpenAIResponse {
            choices: vec![OpenAIResponseChoice {
                index: 0,
                finish_reason: OpenAIFinishReason::ToolCalls,
                message: OpenAIResponseMessage {
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OpenAIResponseToolCall::Function {
                        id: "call1".to_string(),
                        function: OpenAIResponseFunctionCall {
                            name: "test_function".to_string(),
                            arguments: "{}".to_string(),
                        },
                    }]),
                },
            }],
            usage: Some(OpenAIUsage {
                prompt_tokens: Some(15),
                completion_tokens: Some(25),
                prompt_tokens_details: None,
            }),
        };
        let generic_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::Assistant,
                content: vec!["test_assistant".to_string().into()],
            }],
            system: Some("test_system".to_string()),
            temperature: Some(0.5),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            max_tokens: Some(100),
            seed: Some(69),
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::On,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let request_body = OpenAIRequest {
            messages: vec![],
            model: "gpt-4.1-mini",
            temperature: Some(0.5),
            top_p: Some(0.5),
            presence_penalty: Some(0.5),
            frequency_penalty: Some(0.5),
            max_completion_tokens: Some(100),
            seed: Some(69),
            response_format: Some(OpenAIResponseFormat::Text),
            ..Default::default()
        };
        let raw_request = serde_json::to_string(&request_body).unwrap();
        let result = ProviderInferenceResponse::try_from(OpenAIResponseWithMetadata {
            response: valid_response_with_tools,
            latency: Latency::NonStreaming {
                response_time: Duration::from_millis(110),
            },
            raw_request: raw_request.clone(),
            generic_request: &generic_request,
            raw_response: raw_response.clone(),
            model_inference_id: Uuid::now_v7(),
        });
        assert!(result.is_ok());
        let inference_response = result.unwrap();
        assert_eq!(
            inference_response.output,
            vec![ContentBlockOutput::ToolCall(ToolCall {
                id: "call1".to_string(),
                name: "test_function".to_string(),
                arguments: "{}".to_string(),
            })]
        );
        assert_eq!(inference_response.usage.input_tokens, Some(15));
        assert_eq!(inference_response.usage.output_tokens, Some(25));
        assert_eq!(
            inference_response.finish_reason,
            Some(FinishReason::ToolCall)
        );
        assert_eq!(
            inference_response.provider_latency,
            Latency::NonStreaming {
                response_time: Duration::from_millis(110)
            }
        );
        assert_eq!(inference_response.raw_request, raw_request);
        assert_eq!(inference_response.raw_response, raw_response);
        assert_eq!(inference_response.system, Some("test_system".to_string()));
        assert_eq!(
            inference_response.input_messages,
            vec![RequestMessage {
                role: Role::Assistant,
                content: vec!["test_assistant".to_string().into()],
            }]
        );
        // Test case 3: Invalid response with no choices
        let invalid_response_no_choices = OpenAIResponse {
            choices: vec![],
            usage: Some(OpenAIUsage {
                prompt_tokens: Some(5),
                completion_tokens: Some(0),
                prompt_tokens_details: None,
            }),
        };
        let request_body = OpenAIRequest {
            messages: vec![],
            model: "gpt-4.1-mini",
            temperature: Some(0.5),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            max_completion_tokens: Some(100),
            seed: Some(69),
            response_format: Some(OpenAIResponseFormat::Text),
            ..Default::default()
        };
        let result = ProviderInferenceResponse::try_from(OpenAIResponseWithMetadata {
            response: invalid_response_no_choices,
            latency: Latency::NonStreaming {
                response_time: Duration::from_millis(120),
            },
            raw_request: serde_json::to_string(&request_body).unwrap(),
            generic_request: &generic_request,
            raw_response: raw_response.clone(),
            model_inference_id: Uuid::now_v7(),
        });
        assert!(result.is_err());
        let err = result.unwrap_err();
        let details = err.get_details();
        assert!(matches!(details, ErrorDetails::InferenceServer { .. }));

        // Test case 4: Invalid response with multiple choices
        let invalid_response_multiple_choices = OpenAIResponse {
            choices: vec![
                OpenAIResponseChoice {
                    index: 0,
                    message: OpenAIResponseMessage {
                        content: Some("Choice 1".to_string()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: OpenAIFinishReason::Stop,
                },
                OpenAIResponseChoice {
                    index: 1,
                    finish_reason: OpenAIFinishReason::Stop,
                    message: OpenAIResponseMessage {
                        content: Some("Choice 2".to_string()),
                        reasoning_content: None,
                        tool_calls: None,
                    },
                },
            ],
            usage: Some(OpenAIUsage {
                prompt_tokens: Some(10),
                completion_tokens: Some(10),
                prompt_tokens_details: None,
            }),
        };

        let request_body = OpenAIRequest {
            messages: vec![],
            model: "gpt-4.1-mini",
            temperature: Some(0.5),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            max_completion_tokens: Some(100),
            seed: Some(69),
            response_format: Some(OpenAIResponseFormat::Text),
            ..Default::default()
        };
        let result = ProviderInferenceResponse::try_from(OpenAIResponseWithMetadata {
            response: invalid_response_multiple_choices,
            latency: Latency::NonStreaming {
                response_time: Duration::from_millis(130),
            },
            raw_request: serde_json::to_string(&request_body).unwrap(),
            generic_request: &generic_request,
            raw_response: raw_response.clone(),
            model_inference_id: Uuid::now_v7(),
        });
        assert!(result.is_err());
        let err = result.unwrap_err();
        let details = err.get_details();
        assert!(matches!(details, ErrorDetails::InferenceServer { .. }));
    }

    #[test]
    fn test_prepare_openai_tools() {
        let request_with_tools = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["What's the weather?".to_string().into()],
            }],
            system: None,
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::On,
            tool_config: Some(Cow::Borrowed(&*MULTI_PROVIDER_TOOL_CONFIG)),
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let (tools, tool_choice, parallel_tool_calls) = prepare_openai_tools(&request_with_tools);
        let tools = tools.unwrap();
        assert_eq!(tools.len(), 2);
        match &tools[0] {
            OpenAITool::Function { function, .. } => {
                assert_eq!(function.name, WEATHER_TOOL.name());
                assert_eq!(function.parameters, WEATHER_TOOL.parameters());
            }
            OpenAITool::Custom { .. } => panic!("Expected Function tool"),
        }
        match &tools[1] {
            OpenAITool::Function { function, .. } => {
                assert_eq!(function.name, QUERY_TOOL.name());
                assert_eq!(function.parameters, QUERY_TOOL.parameters());
            }
            OpenAITool::Custom { .. } => panic!("Expected Function tool"),
        }
        let tool_choice = tool_choice.unwrap();
        assert_eq!(
            tool_choice,
            OpenAIToolChoice::String(OpenAIToolChoiceString::Required)
        );
        let parallel_tool_calls = parallel_tool_calls.unwrap();
        assert!(parallel_tool_calls);
        let tool_config = ToolCallConfig {
            tool_choice: ToolChoice::Required,
            parallel_tool_calls: Some(true),
            ..Default::default()
        };
        let provider_tool_config = ProviderToolCallConfig::from(&tool_config);

        // Test no tools but a tool choice and make sure tool choice output is None
        let request_without_tools = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["What's the weather?".to_string().into()],
            }],
            system: None,
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::On,
            tool_config: Some(Cow::Borrowed(&provider_tool_config)),
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let (tools, tool_choice, parallel_tool_calls) =
            prepare_openai_tools(&request_without_tools);
        assert!(tools.is_none());
        assert!(tool_choice.is_none());
        assert!(parallel_tool_calls.is_none());
    }

    #[gtest]
    #[tokio::test]
    async fn test_tool_result_with_picture_is_sent_as_content_parts() {
        let message = picture_tool_result_message();
        let openai_messages = tensorzero_to_openai_messages(
            &message,
            OpenAIMessagesConfig {
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                fetch_and_encode_input_files_before_inference: false,
                content_type_overrides: None,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .expect("a tool result with a picture should convert");
        expect_that!(
            serde_json::to_value(&openai_messages).expect("messages should serialize"),
            matches_json_literal!([
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [
                        {"type": "text", "text": "before"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
                        {"type": "text", "text": "after"}
                    ]
                }
            ])
        );
    }

    #[tokio::test]
    async fn test_tensorzero_to_openai_messages() {
        let content_blocks = vec!["Hello".to_string().into()];
        let openai_messages = tensorzero_to_openai_user_messages(
            &content_blocks,
            OpenAIMessagesConfig {
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                fetch_and_encode_input_files_before_inference: false,
                content_type_overrides: None,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();
        assert_eq!(openai_messages.len(), 1);
        match &openai_messages[0] {
            OpenAIRequestMessage::User(content) => {
                assert_eq!(
                    content.content,
                    &[OpenAIContentBlock::Text {
                        text: "Hello".into()
                    }]
                );
            }
            _ => panic!("Expected a user message"),
        }

        // Message with multiple blocks
        let content_blocks = vec![
            "Hello".to_string().into(),
            "How are you?".to_string().into(),
        ];
        let openai_messages = tensorzero_to_openai_user_messages(
            &content_blocks,
            OpenAIMessagesConfig {
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                fetch_and_encode_input_files_before_inference: false,
                content_type_overrides: None,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();
        assert_eq!(openai_messages.len(), 1);
        match &openai_messages[0] {
            OpenAIRequestMessage::User(content) => {
                assert_eq!(
                    content.content,
                    vec![
                        OpenAIContentBlock::Text {
                            text: "Hello".into()
                        },
                        OpenAIContentBlock::Text {
                            text: "How are you?".into()
                        }
                    ]
                );
            }
            _ => panic!("Expected a user message"),
        }

        // User message with one string and one tool call block
        // Since user messages in OpenAI land can't contain tool calls (nor should they honestly),
        // We split the tool call out into a separate assistant message
        let tool_block = ContentBlock::ToolCall(ToolCall {
            id: "call1".to_string(),
            name: "test_function".to_string(),
            arguments: "{}".to_string(),
        });
        let content_blocks = vec!["Hello".to_string().into(), tool_block];
        let openai_message = tensorzero_to_openai_assistant_message(
            Cow::Borrowed(&content_blocks),
            OpenAIMessagesConfig {
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                fetch_and_encode_input_files_before_inference: false,
                content_type_overrides: None,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();
        match &openai_message {
            OpenAIRequestMessage::Assistant(content) => {
                assert_eq!(
                    content.content,
                    Some(vec![OpenAIContentBlock::Text {
                        text: "Hello".into()
                    }])
                );
                let tool_calls = content.tool_calls.as_ref().unwrap();
                assert_eq!(tool_calls.len(), 1);
                assert_eq!(tool_calls[0].id, "call1");
                assert_eq!(tool_calls[0].function.name, "test_function");
                assert_eq!(tool_calls[0].function.arguments, "{}");
            }
            _ => panic!("Expected an assistant message"),
        }
    }

    #[test]
    fn test_openai_to_tensorzero_chunk() {
        let chunk = OpenAIChatChunk {
            choices: vec![OpenAIChatChunkChoice {
                delta: OpenAIDelta {
                    content: Some("Hello".to_string()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some(OpenAIFinishReason::Stop),
            }],
            usage: None,
        };
        let mut tool_call_ids = vec!["id1".to_string()];
        let message = openai_to_tensorzero_chunk(
            "my_raw_chunk".to_string(),
            chunk.clone(),
            Duration::from_millis(50),
            &mut tool_call_ids,
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap();
        assert_eq!(
            message.content,
            vec![ContentBlockChunk::Text(TextChunk {
                text: "Hello".to_string(),
                id: "0".to_string(),
            })],
        );
        assert_eq!(message.finish_reason, Some(FinishReason::Stop));
        // Test what an intermediate tool chunk should look like
        let chunk = OpenAIChatChunk {
            choices: vec![OpenAIChatChunkChoice {
                finish_reason: Some(OpenAIFinishReason::ToolCalls),
                delta: OpenAIDelta {
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OpenAIToolCallChunk {
                        index: 0,
                        id: None,
                        function: OpenAIFunctionCallChunk {
                            name: None,
                            arguments: Some("{\"hello\":\"world\"}".to_string()),
                        },
                    }]),
                },
            }],
            usage: None,
        };
        let message = openai_to_tensorzero_chunk(
            "my_raw_chunk".to_string(),
            chunk.clone(),
            Duration::from_millis(50),
            &mut tool_call_ids,
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap();
        assert_eq!(
            message.content,
            vec![ContentBlockChunk::ToolCall(ToolCallChunk {
                id: "id1".to_string(),
                raw_name: None,
                raw_arguments: "{\"hello\":\"world\"}".to_string(),
            })]
        );
        assert_eq!(message.finish_reason, Some(FinishReason::ToolCall));
        // Test what a bad tool chunk would do (new ID but no names)
        let chunk = OpenAIChatChunk {
            choices: vec![OpenAIChatChunkChoice {
                finish_reason: None,
                delta: OpenAIDelta {
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OpenAIToolCallChunk {
                        index: 1,
                        id: None,
                        function: OpenAIFunctionCallChunk {
                            name: None,
                            arguments: Some("{\"hello\":\"world\"}".to_string()),
                        },
                    }]),
                },
            }],
            usage: None,
        };
        let error = openai_to_tensorzero_chunk(
            "my_raw_chunk".to_string(),
            chunk.clone(),
            Duration::from_millis(50),
            &mut tool_call_ids,
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap_err();
        let details = error.get_details();
        assert_eq!(
            *details,
            ErrorDetails::InferenceServer {
                message: "Tool call index out of bounds (meaning we haven't seen this many ids in the stream)".to_string(),
                raw_request: None,
                raw_response: None,
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
            }
        );
        // Test a correct new tool chunk
        let chunk = OpenAIChatChunk {
            choices: vec![OpenAIChatChunkChoice {
                finish_reason: Some(OpenAIFinishReason::Stop),
                delta: OpenAIDelta {
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OpenAIToolCallChunk {
                        index: 1,
                        id: Some("id2".to_string()),
                        function: OpenAIFunctionCallChunk {
                            name: Some("name2".to_string()),
                            arguments: Some("{\"hello\":\"world\"}".to_string()),
                        },
                    }]),
                },
            }],
            usage: None,
        };
        let message = openai_to_tensorzero_chunk(
            "my_raw_chunk".to_string(),
            chunk.clone(),
            Duration::from_millis(50),
            &mut tool_call_ids,
            Uuid::now_v7(),
            PROVIDER_TYPE,
        )
        .unwrap();
        assert_eq!(
            message.content,
            vec![ContentBlockChunk::ToolCall(ToolCallChunk {
                id: "id2".to_string(),
                raw_name: Some("name2".to_string()),
                raw_arguments: "{\"hello\":\"world\"}".to_string(),
            })]
        );
        assert_eq!(message.finish_reason, Some(FinishReason::Stop));
        // Check that the lists were updated
        assert_eq!(tool_call_ids, vec!["id1".to_string(), "id2".to_string()]);

        // Check a chunk with no choices and only usage
        // Test a correct new tool chunk
        let usage = OpenAIUsage {
            prompt_tokens: Some(10),
            completion_tokens: Some(20),
            prompt_tokens_details: None,
        };
        let chunk = OpenAIChatChunk {
            choices: vec![],
            usage: Some(usage.clone()),
        };
        let model_inference_id = Uuid::now_v7();
        let raw_message = serde_json::json!({
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "prompt_tokens_details": {
                    "cached_tokens": 2
                },
                "completion_tokens_details": {
                    "reasoning_tokens": 1
                }
            }
        })
        .to_string();
        let message = openai_to_tensorzero_chunk(
            raw_message,
            chunk.clone(),
            Duration::from_millis(50),
            &mut tool_call_ids,
            model_inference_id,
            PROVIDER_TYPE,
        )
        .unwrap();
        let expected_raw_usage = Some(raw_usage_entries_from_value(
            model_inference_id,
            PROVIDER_TYPE,
            ApiType::ChatCompletions,
            serde_json::json!({
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "prompt_tokens_details": {
                    "cached_tokens": 2
                },
                "completion_tokens_details": {
                    "reasoning_tokens": 1
                }
            }),
        ));
        assert_eq!(message.content, vec![]);
        assert_eq!(
            message.usage,
            Some(Usage {
                input_tokens: Some(10),
                output_tokens: Some(20),
                provider_cache_read_input_tokens: None,
                provider_cache_write_input_tokens: None,
                cost: None,
                currency: None,
            }),
            "expected usage to include provider raw_usage entries"
        );
        assert_eq!(
            message.raw_usage, expected_raw_usage,
            "expected raw_usage to include provider raw_usage entries"
        );
    }

    #[test]
    fn test_new_openai_response_format() {
        // Test JSON mode On
        let json_mode = ModelInferenceRequestJsonMode::On;
        let output_schema = None;
        let format = OpenAIResponseFormat::new(json_mode, output_schema, "gpt-4o");
        assert_eq!(format, Some(OpenAIResponseFormat::JsonObject));

        // Test JSON mode Off
        let json_mode = ModelInferenceRequestJsonMode::Off;
        let format = OpenAIResponseFormat::new(json_mode, output_schema, "gpt-4o");
        assert_eq!(format, None);

        // Test JSON mode Strict with no schema
        let json_mode = ModelInferenceRequestJsonMode::Strict;
        let format = OpenAIResponseFormat::new(json_mode, output_schema, "gpt-4o");
        assert_eq!(format, Some(OpenAIResponseFormat::JsonObject));

        // Test JSON mode Strict with schema
        let json_mode = ModelInferenceRequestJsonMode::Strict;
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "foo": {"type": "string"}
            }
        });
        let output_schema = Some(&schema);
        let format = OpenAIResponseFormat::new(json_mode, output_schema, "gpt-4o");
        match format {
            Some(OpenAIResponseFormat::JsonSchema { json_schema }) => {
                assert_eq!(json_schema["schema"], schema);
                assert_eq!(json_schema["name"], "response");
                assert_eq!(json_schema["strict"], true);
            }
            _ => panic!("Expected JsonSchema format"),
        }

        // Test JSON mode Strict with schema but gpt-3.5-turbo (does not support strict mode)
        let json_mode = ModelInferenceRequestJsonMode::Strict;
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "foo": {"type": "string"}
            }
        });
        let output_schema = Some(&schema);
        let format = OpenAIResponseFormat::new(json_mode, output_schema, "gpt-3.5-turbo");
        assert_eq!(format, Some(OpenAIResponseFormat::JsonObject));
    }

    #[test]
    fn test_openai_api_base() {
        assert_eq!(
            OPENAI_DEFAULT_BASE_URL.as_str(),
            "https://api.openai.com/v1/"
        );
    }

    #[test]
    fn test_prepare_system_or_developer_message() {
        // Test Case 1: system_or_developer is None, json_mode is Off
        let system_or_developer = None;
        let json_mode = ModelInferenceRequestJsonMode::Off;
        let messages: Vec<OpenAIRequestMessage> = vec![];
        let result =
            prepare_system_or_developer_message(system_or_developer, Some(&json_mode), &messages);
        assert_eq!(result, None);

        // Test Case 2: system is Some, json_mode is On, messages contain "json"
        let system_or_developer = Some(SystemOrDeveloper::System("System instructions".into()));
        let json_mode = ModelInferenceRequestJsonMode::On;
        let messages = vec![
            OpenAIRequestMessage::User(OpenAIUserRequestMessage {
                content: vec![OpenAIContentBlock::Text {
                    text: "Please respond in JSON format.".into(),
                }],
            }),
            OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
                content: Some(vec![OpenAIContentBlock::Text {
                    text: "Sure, here is the data.".into(),
                }]),
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            }),
        ];
        let expected = Some(OpenAIRequestMessage::System(OpenAISystemRequestMessage {
            content: Cow::Borrowed("System instructions"),
        }));
        let result =
            prepare_system_or_developer_message(system_or_developer, Some(&json_mode), &messages);
        assert_eq!(result, expected);

        // Test Case 3: system is Some, json_mode is On, messages do not contain "json"
        let system_or_developer = Some(SystemOrDeveloper::System("System instructions".into()));
        let json_mode = ModelInferenceRequestJsonMode::On;
        let messages = vec![
            OpenAIRequestMessage::User(OpenAIUserRequestMessage {
                content: vec![OpenAIContentBlock::Text {
                    text: "Hello, how are you?".into(),
                }],
            }),
            OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
                content: Some(vec![OpenAIContentBlock::Text {
                    text: "I am fine, thank you!".into(),
                }]),
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            }),
        ];
        let expected_content = "Respond using JSON.\n\nSystem instructions".to_string();
        let expected = Some(OpenAIRequestMessage::System(OpenAISystemRequestMessage {
            content: Cow::Owned(expected_content),
        }));
        let result =
            prepare_system_or_developer_message(system_or_developer, Some(&json_mode), &messages);
        assert_eq!(result, expected);

        // Test Case 4: developer is Some, json_mode is Off
        let system_or_developer = Some(SystemOrDeveloper::Developer(
            "Developer instructions".into(),
        ));
        let json_mode = ModelInferenceRequestJsonMode::Off;
        let messages = vec![
            OpenAIRequestMessage::User(OpenAIUserRequestMessage {
                content: vec![OpenAIContentBlock::Text {
                    text: "Hello, how are you?".into(),
                }],
            }),
            OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
                content: Some(vec![OpenAIContentBlock::Text {
                    text: "I am fine, thank you!".into(),
                }]),
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            }),
        ];
        let expected = Some(OpenAIRequestMessage::Developer(
            OpenAISystemRequestMessage {
                content: Cow::Borrowed("Developer instructions"),
            },
        ));
        let result =
            prepare_system_or_developer_message(system_or_developer, Some(&json_mode), &messages);
        assert_eq!(result, expected);

        // Test Case 5: developer is Some, json_mode is On, messages do not contain "json"
        let system_or_developer = Some(SystemOrDeveloper::Developer(
            "Developer instructions".into(),
        ));
        let json_mode = ModelInferenceRequestJsonMode::On;
        let messages = vec![OpenAIRequestMessage::User(OpenAIUserRequestMessage {
            content: vec![OpenAIContentBlock::Text {
                text: "Hello, how are you?".into(),
            }],
        })];
        let expected_content = "Respond using JSON.\n\nDeveloper instructions".to_string();
        let expected = Some(OpenAIRequestMessage::Developer(
            OpenAISystemRequestMessage {
                content: Cow::Owned(expected_content),
            },
        ));
        let result =
            prepare_system_or_developer_message(system_or_developer, Some(&json_mode), &messages);
        assert_eq!(result, expected);

        // Test Case 6: system is None, json_mode is On
        let system_or_developer = None;
        let json_mode = ModelInferenceRequestJsonMode::On;
        let messages = vec![
            OpenAIRequestMessage::User(OpenAIUserRequestMessage {
                content: vec![OpenAIContentBlock::Text {
                    text: "Tell me a joke.".into(),
                }],
            }),
            OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
                content: Some(vec![OpenAIContentBlock::Text {
                    text: "Sure, here's one for you.".into(),
                }]),
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            }),
        ];
        let expected = Some(OpenAIRequestMessage::System(OpenAISystemRequestMessage {
            content: Cow::Owned("Respond using JSON.".to_string()),
        }));
        let result =
            prepare_system_or_developer_message(system_or_developer, Some(&json_mode), &messages);
        assert_eq!(result, expected);

        // Test Case 7: system is None, json_mode is Strict
        let system_or_developer = None;
        let json_mode = ModelInferenceRequestJsonMode::Strict;
        let messages = vec![
            OpenAIRequestMessage::User(OpenAIUserRequestMessage {
                content: vec![OpenAIContentBlock::Text {
                    text: "Provide a summary of the news.".into(),
                }],
            }),
            OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
                content: Some(vec![OpenAIContentBlock::Text {
                    text: "Here's the summary.".into(),
                }]),
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            }),
        ];

        let result =
            prepare_system_or_developer_message(system_or_developer, Some(&json_mode), &messages);
        assert!(result.is_none());
    }

    #[test]
    fn test_create_file_url() {
        use url::Url;

        // Test Case 1: Base URL without trailing slash
        let base_url = Url::parse("https://api.openai.com/v1").unwrap();
        let file_id = Some("file123");
        let result = get_file_url(&base_url, file_id).unwrap();
        assert_eq!(
            result.as_str(),
            "https://api.openai.com/v1/files/file123/content"
        );

        // Test Case 2: Base URL with trailing slash
        let base_url = Url::parse("https://api.openai.com/v1/").unwrap();
        let file_id = Some("file456");
        let result = get_file_url(&base_url, file_id).unwrap();
        assert_eq!(
            result.as_str(),
            "https://api.openai.com/v1/files/file456/content"
        );

        // Test Case 3: Base URL with custom domain
        let base_url = Url::parse("https://custom-openai.example.com").unwrap();
        let file_id = Some("file789");
        let result = get_file_url(&base_url, file_id).unwrap();
        assert_eq!(
            result.as_str(),
            "https://custom-openai.example.com/files/file789/content"
        );

        // Test Case 4: Base URL without trailing slash, no file ID
        let base_url = Url::parse("https://api.openai.com/v1").unwrap();
        let result = get_file_url(&base_url, None).unwrap();
        assert_eq!(result.as_str(), "https://api.openai.com/v1/files");

        // Test Case 5: Base URL with trailing slash, no file ID
        let base_url = Url::parse("https://api.openai.com/v1/").unwrap();
        let result = get_file_url(&base_url, None).unwrap();
        assert_eq!(result.as_str(), "https://api.openai.com/v1/files");

        // Test Case 6: Custom domain base URL, no file ID
        let base_url = Url::parse("https://custom-openai.example.com").unwrap();
        let result = get_file_url(&base_url, None).unwrap();
        assert_eq!(result.as_str(), "https://custom-openai.example.com/files");
    }

    #[test]
    fn test_try_from_openai_credentials() {
        // Test Static credentials
        let generic = Credential::Static(SecretString::from("test_key"));
        let creds = OpenAICredentials::try_from(generic).unwrap();
        assert!(matches!(creds, OpenAICredentials::Static(_)));

        // Test Dynamic credentials
        let generic = Credential::Dynamic("key_name".to_string());
        let creds = OpenAICredentials::try_from(generic).unwrap();
        assert!(matches!(creds, OpenAICredentials::Dynamic(_)));

        // Test None credentials
        let generic = Credential::None;
        let creds = OpenAICredentials::try_from(generic).unwrap();
        assert!(matches!(creds, OpenAICredentials::None));

        // Test Missing credentials
        let generic = Credential::Missing;
        let creds = OpenAICredentials::try_from(generic).unwrap();
        assert!(matches!(creds, OpenAICredentials::None));

        // Test invalid credential type
        let generic = Credential::FileContents(SecretString::from("test"));
        let result = OpenAICredentials::try_from(generic);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err().get_details(),
            ErrorDetails::Config { message } if message.contains("Invalid api_key_location")
        ));
    }

    #[test]
    fn test_serialize_user_messages() {
        // Test that a single message is serialized as 'content: string'
        let message = OpenAIUserRequestMessage {
            content: vec![OpenAIContentBlock::Text {
                text: "My single message".into(),
            }],
        };
        let serialized = serde_json::to_string(&message).unwrap();
        assert_eq!(serialized, r#"{"content":"My single message"}"#);

        // Test that a multiple messages are serialized as an array of content blocks
        let message = OpenAIUserRequestMessage {
            content: vec![
                OpenAIContentBlock::Text {
                    text: "My first message".into(),
                },
                OpenAIContentBlock::Text {
                    text: "My second message".into(),
                },
            ],
        };
        let serialized = serde_json::to_string(&message).unwrap();
        assert_eq!(
            serialized,
            r#"{"content":[{"type":"text","text":"My first message"},{"type":"text","text":"My second message"}]}"#
        );
    }

    #[tokio::test]
    async fn test_prepare_resolved_file_message() {
        let dummy_storage_path = StoragePath {
            kind: StorageKind::Disabled,
            path: object_store::path::Path::parse("dummy-path").unwrap(),
        };
        let file = LazyFile::Base64(PendingObjectStoreFile(ObjectStorageFile {
            file: ObjectStoragePointer {
                source_url: None,
                mime_type: mime::TEXT_PLAIN,
                storage_path: dummy_storage_path.clone(),
                detail: None,
                filename: None,
            },
            data: BASE64_STANDARD.encode(b"Hello, world!"),
        }));
        let first_res = prepare_file_message(
            &file,
            OpenAIMessagesConfig {
                fetch_and_encode_input_files_before_inference: true,
                content_type_overrides: None,
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();

        assert_eq!(
            first_res,
            OpenAIContentBlock::File {
                file: OpenAIFile {
                    file_data: Some(Cow::Owned(format!(
                        "data:text/plain;base64,{}",
                        BASE64_STANDARD.encode("Hello, world!")
                    ))),
                    filename: Some(Cow::Owned("input.txt".to_string())),
                },
            }
        );

        let second_res = prepare_file_message(
            &file,
            OpenAIMessagesConfig {
                fetch_and_encode_input_files_before_inference: false,
                content_type_overrides: None,
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();

        // Since the file is already resolved, 'fetch_and_encode_input_files_before_inference' should have no effect
        assert_eq!(second_res, first_res);
    }

    #[tokio::test]
    async fn test_prepare_resolved_file_message_with_detail() {
        let dummy_storage_path = StoragePath {
            kind: StorageKind::Disabled,
            path: object_store::path::Path::parse("dummy-path").unwrap(),
        };
        let file = LazyFile::Base64(PendingObjectStoreFile(ObjectStorageFile {
            file: ObjectStoragePointer {
                source_url: None,
                mime_type: mime::IMAGE_PNG,
                storage_path: dummy_storage_path.clone(),
                detail: Some(Detail::High),
                filename: None,
            },
            data: BASE64_STANDARD.encode(b"fake image data"),
        }));
        let res = prepare_file_message(
            &file,
            OpenAIMessagesConfig {
                fetch_and_encode_input_files_before_inference: true,
                content_type_overrides: None,
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();

        assert_eq!(
            res,
            OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: format!(
                        "data:image/png;base64,{}",
                        BASE64_STANDARD.encode(b"fake image data")
                    ),
                    detail: Some(Detail::High),
                },
            }
        );
    }

    #[tokio::test]
    async fn test_file_url_no_mime_type_fetch_and_encode() {
        let logs_contain = capture_logs();
        let fetch_and_encode = OpenAIMessagesConfig {
            fetch_and_encode_input_files_before_inference: true,
            content_type_overrides: None,
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };
        let dummy_storage_path = StoragePath {
            kind: StorageKind::Disabled,
            path: object_store::path::Path::parse("dummy-path").unwrap(),
        };
        let url = Url::parse("https://raw.githubusercontent.com/tensorzero/tensorzero/ff3e17bbd3e32f483b027cf81b54404788c90dc1/tensorzero-internal/tests/e2e/providers/ferris.png").unwrap();
        let res = prepare_file_message(
            &LazyFile::Url {
                file_url: FileUrl {
                    url: url.clone(),
                    mime_type: None,
                    detail: None,
                    filename: None,
                },
                future: async move {
                    Ok(ObjectStorageFile {
                        file: ObjectStoragePointer {
                            source_url: None,
                            // Deliberately use a different mime type to make sure we adjust the input filename
                            mime_type: mime::IMAGE_JPEG,
                            storage_path: dummy_storage_path.clone(),
                            detail: None,
                            filename: None,
                        },
                        data: BASE64_STANDARD.encode(FERRIS_PNG),
                    })
                }
                .boxed()
                .shared(),
            },
            fetch_and_encode,
        )
        .await
        .unwrap();

        assert_eq!(
            res,
            OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: format!(
                        "data:image/jpeg;base64,{}",
                        BASE64_STANDARD.encode(FERRIS_PNG)
                    ),
                    detail: None,
                },
            }
        );

        // We're encoding the file, so don't produce a warning about the user not providing an explicit mime_type
        assert!(!logs_contain("mime_type"));
    }

    #[tokio::test]
    async fn test_file_url_warn_mime_type() {
        let fetch_and_encode = OpenAIMessagesConfig {
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };
        let dummy_storage_path = StoragePath {
            kind: StorageKind::Disabled,
            path: object_store::path::Path::parse("dummy-path").unwrap(),
        };
        let url = Url::parse("https://raw.githubusercontent.com/tensorzero/tensorzero/ff3e17bbd3e32f483b027cf81b54404788c90dc1/tensorzero-internal/tests/e2e/providers/ferris.png").unwrap();
        let res = prepare_file_message(
            &LazyFile::Url {
                file_url: FileUrl {
                    url: url.clone(),
                    mime_type: None,
                    detail: None,
                    filename: None,
                },
                future: async move {
                    Ok(ObjectStorageFile {
                        file: ObjectStoragePointer {
                            source_url: None,
                            // Deliberately use a different mime type to make sure we adjust the input filename
                            mime_type: mime::IMAGE_JPEG,
                            storage_path: dummy_storage_path.clone(),
                            detail: None,
                            filename: None,
                        },
                        data: BASE64_STANDARD.encode(FERRIS_PNG),
                    })
                }
                .boxed()
                .shared(),
            },
            fetch_and_encode,
        )
        .await
        .unwrap();

        // We didn't provide an input mime_type, so we'll go ahead and forward it
        assert_eq!(
            res,
            OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: url.to_string(),
                    detail: None,
                },
            }
        );
    }

    #[tokio::test]
    async fn test_forward_image_url() {
        let logs_contain = capture_logs();
        let fetch_and_encode = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };
        let url = Url::parse("https://raw.githubusercontent.com/tensorzero/tensorzero/ff3e17bbd3e32f483b027cf81b54404788c90dc1/tensorzero-internal/tests/e2e/providers/ferris.png").unwrap();
        let res = prepare_file_message(
            &LazyFile::Url {
                file_url: FileUrl {
                    url: url.clone(),
                    mime_type: Some(mime::IMAGE_JPEG),
                    detail: None,
                    filename: None,
                },
                future: async { panic!("File future should not be resolved") }
                    .boxed()
                    .shared(),
            },
            fetch_and_encode,
        )
        .await
        .unwrap();

        // We provided an input mime_type, so we should forward the image url
        assert_eq!(
            res,
            OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: url.to_string(),
                    detail: None,
                },
            }
        );

        assert!(!logs_contain("mime_type"));
    }

    #[tokio::test]
    async fn test_forward_image_url_with_detail_low() {
        let fetch_and_encode = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };
        let url = Url::parse("https://raw.githubusercontent.com/tensorzero/tensorzero/ff3e17bbd3e32f483b027cf81b54404788c90dc1/tensorzero-internal/tests/e2e/providers/ferris.png").unwrap();
        let res = prepare_file_message(
            &LazyFile::Url {
                file_url: FileUrl {
                    url: url.clone(),
                    mime_type: Some(mime::IMAGE_JPEG),
                    detail: Some(Detail::Low),
                    filename: None,
                },
                future: async { panic!("File future should not be resolved") }
                    .boxed()
                    .shared(),
            },
            fetch_and_encode,
        )
        .await
        .unwrap();

        assert_eq!(
            res,
            OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: url.to_string(),
                    detail: Some(Detail::Low),
                },
            }
        );
    }

    #[tokio::test]
    async fn test_forward_image_url_with_detail_high() {
        let fetch_and_encode = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };
        let url = Url::parse("https://raw.githubusercontent.com/tensorzero/tensorzero/ff3e17bbd3e32f483b027cf81b54404788c90dc1/tensorzero-internal/tests/e2e/providers/ferris.png").unwrap();
        let res = prepare_file_message(
            &LazyFile::Url {
                file_url: FileUrl {
                    url: url.clone(),
                    mime_type: Some(mime::IMAGE_JPEG),
                    detail: Some(Detail::High),
                    filename: None,
                },
                future: async { panic!("File future should not be resolved") }
                    .boxed()
                    .shared(),
            },
            fetch_and_encode,
        )
        .await
        .unwrap();

        assert_eq!(
            res,
            OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: url.to_string(),
                    detail: Some(Detail::High),
                },
            }
        );
    }

    #[tokio::test]
    async fn test_forward_image_url_with_detail_auto() {
        let fetch_and_encode = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };
        let url = Url::parse("https://raw.githubusercontent.com/tensorzero/tensorzero/ff3e17bbd3e32f483b027cf81b54404788c90dc1/tensorzero-internal/tests/e2e/providers/ferris.png").unwrap();
        let res = prepare_file_message(
            &LazyFile::Url {
                file_url: FileUrl {
                    url: url.clone(),
                    mime_type: Some(mime::IMAGE_JPEG),
                    detail: Some(Detail::Auto),
                    filename: None,
                },
                future: async { panic!("File future should not be resolved") }
                    .boxed()
                    .shared(),
            },
            fetch_and_encode,
        )
        .await
        .unwrap();

        assert_eq!(
            res,
            OpenAIContentBlock::ImageUrl {
                image_url: OpenAIImageUrl {
                    url: url.to_string(),
                    detail: Some(Detail::Auto),
                },
            }
        );
    }

    #[tokio::test]
    async fn test_cannot_forward_file_url() {
        let logs_contain = capture_logs();
        let fetch_and_encode = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };
        let url = Url::parse("https://raw.githubusercontent.com/tensorzero/tensorzero/ff3e17bbd3e32f483b027cf81b54404788c90dc1/tensorzero-internal/tests/e2e/providers/ferris.png").unwrap();
        let res = prepare_file_message(
            &LazyFile::Url {
                file_url: FileUrl {
                    url: url.clone(),
                    // By specifying a non-image mime type, we should end up using a 'file' content block
                    mime_type: Some(mime::APPLICATION_PDF),
                    detail: None,
                    filename: None,
                },
                future: async {
                    Ok(ObjectStorageFile {
                        file: ObjectStoragePointer {
                            source_url: None,
                            mime_type: mime::APPLICATION_PDF,
                            storage_path: StoragePath {
                                kind: StorageKind::Disabled,
                                path: object_store::path::Path::parse("dummy-path").unwrap(),
                            },
                            detail: None,
                            filename: None,
                        },
                        data: BASE64_STANDARD.encode(FERRIS_PNG),
                    })
                }
                .boxed()
                .shared(),
            },
            fetch_and_encode,
        )
        .await
        .unwrap();

        // We provided an input mime_type, so we should forward the image url
        assert_eq!(
            res,
            OpenAIContentBlock::File {
                file: OpenAIFile {
                    file_data: Some(Cow::Owned(format!(
                        "data:application/pdf;base64,{}",
                        BASE64_STANDARD.encode(FERRIS_PNG)
                    ))),
                    filename: Some(Cow::Owned("input.pdf".to_string())),
                },
            }
        );

        assert!(!logs_contain("mime_type"));
    }

    #[test]
    fn test_check_api_base_suffix() {
        let logs_contain = capture_logs();
        // Valid cases (should not warn)
        check_api_base_suffix(&Url::parse("http://localhost:1234/").unwrap());
        check_api_base_suffix(&Url::parse("http://localhost:1234/openai/").unwrap());
        check_api_base_suffix(&Url::parse("http://localhost:1234/openai/v1").unwrap());
        check_api_base_suffix(&Url::parse("http://localhost:1234/openai/v1/").unwrap());
        check_api_base_suffix(&Url::parse("http://localhost:1234/v1/").unwrap());
        check_api_base_suffix(&Url::parse("http://localhost:1234/v2").unwrap());
        check_api_base_suffix(&Url::parse("http://localhost:1234/v2/").unwrap());

        // Invalid cases (should warn)
        let url1 = Url::parse("http://localhost:1234/chat/completions").unwrap();
        check_api_base_suffix(&url1);
        assert!(logs_contain("automatically appends `/chat/completions`"));
        assert!(logs_contain(url1.as_ref()));

        let url2 = Url::parse("http://localhost:1234/chat/completions/").unwrap();
        check_api_base_suffix(&url2);
        assert!(logs_contain("automatically appends `/chat/completions`"));
        assert!(logs_contain(url2.as_ref()));

        let url3 = Url::parse("http://localhost:1234/v1/chat/completions").unwrap();
        check_api_base_suffix(&url3);
        assert!(logs_contain("automatically appends `/chat/completions`"));
        assert!(logs_contain(url3.as_ref()));

        let url4 = Url::parse("http://localhost:1234/v1/chat/completions/").unwrap();
        check_api_base_suffix(&url4);
        assert!(logs_contain("automatically appends `/chat/completions`"));
        assert!(logs_contain(url4.as_ref()));
    }

    #[test]
    fn test_openai_provider_new_api_base_check() {
        let logs_contain = capture_logs();
        let model_name = "test-model".to_string();

        // Valid cases (should not warn)
        let _ = OpenAIProvider::new(
            model_name.clone(),
            Some(Url::parse("http://localhost:1234/v1/").unwrap()),
            OpenAICredentials::None,
            OpenAIAPIType::ChatCompletions,
            false,
            Vec::new(),
            HashMap::new(),
        );

        let _ = OpenAIProvider::new(
            model_name.clone(),
            Some(Url::parse("http://localhost:1234/v1").unwrap()),
            OpenAICredentials::None,
            OpenAIAPIType::ChatCompletions,
            false,
            Vec::new(),
            HashMap::new(),
        );

        // Invalid cases (should warn)
        let invalid_url_1 = Url::parse("http://localhost:1234/chat/completions").unwrap();
        let _ = OpenAIProvider::new(
            model_name.clone(),
            Some(invalid_url_1.clone()),
            OpenAICredentials::None,
            OpenAIAPIType::ChatCompletions,
            false,
            Vec::new(),
            HashMap::new(),
        );
        assert!(logs_contain("automatically appends `/chat/completions`"));
        assert!(logs_contain(invalid_url_1.as_ref()));

        let invalid_url_2 = Url::parse("http://localhost:1234/v1/chat/completions/").unwrap();
        let _ = OpenAIProvider::new(
            model_name.clone(),
            Some(invalid_url_2.clone()),
            OpenAICredentials::None,
            OpenAIAPIType::ChatCompletions,
            false,
            Vec::new(),
            HashMap::new(),
        );
        assert!(logs_contain("automatically appends `/chat/completions`"));
        assert!(logs_contain(invalid_url_2.as_ref()));
    }

    #[tokio::test]
    async fn test_openai_apply_inference_params_called() {
        let logs_contain = capture_logs();
        let request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["Test".to_string().into()],
            }],
            system: None,
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: None,
            seed: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            tool_config: None,
            function_type: FunctionType::Chat,
            output_schema: None,
            inference_params_v2: ChatCompletionInferenceParamsV2 {
                reasoning_effort: Some("high".to_string()),
                service_tier: None,
                thinking_budget_tokens: Some(1024),
                verbosity: Some("low".to_string()),
            },
            extra_body: Default::default(),
            ..Default::default()
        };

        let openai_request = OpenAIRequest::new("gpt-4o", &request, None)
            .await
            .expect("Failed to create OpenAI request");

        // Test that reasoning_effort is applied correctly
        assert_eq!(openai_request.reasoning_effort, Some("high".to_string()));

        // Test that thinking_budget_tokens warns with tip about reasoning_effort
        assert!(logs_contain(
            "OpenAI does not support the inference parameter `thinking_budget_tokens`, so it will be ignored. Tip: You might want to use `reasoning_effort` for this provider."
        ));

        // Test that verbosity is applied correctly
        assert_eq!(openai_request.verbosity, Some("low".to_string()));
    }

    #[gtest]
    #[tokio::test]
    async fn test_openai_reasoning_effort_none_falls_back_to_lowest_supported() {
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
            let openai_request = OpenAIRequest::new(model, &request, None)
                .await
                .expect("building the OpenAI request should succeed");
            openai_request.reasoning_effort
        };

        expect_that!(
            effort_sent_upstream("deepseek-v4.1-flash", "none")
                .await
                .as_deref(),
            some(eq("high")),
            "`none` should become the lowest effort for a model that rejects `none`"
        );
        expect_that!(
            effort_sent_upstream("kimi/kimi-k3", "none")
                .await
                .as_deref(),
            some(eq("max")),
            "each model should use its own lowest effort"
        );
        expect_that!(
            effort_sent_upstream("global.openai.gpt-6.2-sol", "none")
                .await
                .as_deref(),
            some(eq("low")),
            "Bedrock GPT-6 models should fall back to `low`"
        );
        expect_that!(
            effort_sent_upstream("global.openai.gpt-6.3-astra", "none")
                .await
                .as_deref(),
            some(eq("low")),
            "Bedrock GPT-6.3 Astra should fall back to `low`"
        );
        expect_that!(
            effort_sent_upstream("openai/gpt-6.3-astra", "none")
                .await
                .as_deref(),
            some(eq("low")),
            "GPT-6.3 Astra alias should also fall back to `low`"
        );
        expect_that!(
            effort_sent_upstream("ZHIPU/GLM-5.3", "high")
                .await
                .as_deref(),
            some(eq("high")),
            "efforts other than `none` should be forwarded unchanged"
        );
        expect_that!(
            effort_sent_upstream("mimo-v2.6-pro", "none")
                .await
                .as_deref(),
            some(eq("none")),
            "`none` should be forwarded unchanged for models not in the map"
        );
    }

    #[tokio::test]
    async fn test_prepare_file_message_with_custom_filename() {
        // Test that custom filename is preserved and used instead of fallback
        let dummy_storage_path = StoragePath {
            kind: StorageKind::Disabled,
            path: object_store::path::Path::parse("dummy-path").unwrap(),
        };
        let file = LazyFile::Base64(PendingObjectStoreFile(ObjectStorageFile {
            file: ObjectStoragePointer {
                source_url: None,
                mime_type: mime::TEXT_PLAIN,
                storage_path: dummy_storage_path.clone(),
                detail: None,
                filename: Some("my_document.txt".to_string()),
            },
            data: BASE64_STANDARD.encode(b"Hello, world!"),
        }));

        let res = prepare_file_message(
            &file,
            OpenAIMessagesConfig {
                fetch_and_encode_input_files_before_inference: true,
                content_type_overrides: None,
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();

        assert_eq!(
            res,
            OpenAIContentBlock::File {
                file: OpenAIFile {
                    file_data: Some(Cow::Owned(format!(
                        "data:text/plain;base64,{}",
                        BASE64_STANDARD.encode("Hello, world!")
                    ))),
                    filename: Some(Cow::Owned("my_document.txt".to_string())),
                },
            }
        );
    }

    #[tokio::test]
    async fn test_prepare_file_message_with_custom_pdf_filename() {
        // Test custom filename with PDF file
        let dummy_storage_path = StoragePath {
            kind: StorageKind::Disabled,
            path: object_store::path::Path::parse("dummy-path").unwrap(),
        };
        let file = LazyFile::Base64(PendingObjectStoreFile(ObjectStorageFile {
            file: ObjectStoragePointer {
                source_url: None,
                mime_type: mime::APPLICATION_PDF,
                storage_path: dummy_storage_path.clone(),
                detail: None,
                filename: Some("report_2024.pdf".to_string()),
            },
            data: BASE64_STANDARD.encode(b"%PDF-1.4"),
        }));

        let res = prepare_file_message(
            &file,
            OpenAIMessagesConfig {
                fetch_and_encode_input_files_before_inference: true,
                content_type_overrides: None,
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .unwrap();

        assert_eq!(
            res,
            OpenAIContentBlock::File {
                file: OpenAIFile {
                    file_data: Some(Cow::Owned(format!(
                        "data:application/pdf;base64,{}",
                        BASE64_STANDARD.encode(b"%PDF-1.4")
                    ))),
                    filename: Some(Cow::Owned("report_2024.pdf".to_string())),
                },
            }
        );
    }

    #[tokio::test]
    async fn test_prepare_file_message_with_content_type_override() {
        // Test that content_type_overrides can force a PDF to use image_url (e.g. for Vertex AI)
        let dummy_storage_path = StoragePath {
            kind: StorageKind::Disabled,
            path: object_store::path::Path::parse("dummy-path").unwrap(),
        };
        let file = LazyFile::Base64(PendingObjectStoreFile(ObjectStorageFile {
            file: ObjectStoragePointer {
                source_url: None,
                mime_type: mime::APPLICATION_PDF,
                storage_path: dummy_storage_path.clone(),
                detail: None,
                filename: None,
            },
            data: BASE64_STANDARD.encode(b"%PDF-1.4"),
        }));

        // Without override: PDF should become a File block
        let res_no_override = prepare_file_message(
            &file,
            OpenAIMessagesConfig {
                fetch_and_encode_input_files_before_inference: true,
                content_type_overrides: None,
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .expect("prepare_file_message should succeed without override");

        assert!(
            matches!(res_no_override, OpenAIContentBlock::File { .. }),
            "PDF without override should produce a File block"
        );

        // With override: PDF should become an ImageUrl block
        let mut overrides = HashMap::new();
        overrides.insert("application/pdf".to_string(), ContentBlockType::ImageUrl);
        let res_with_override = prepare_file_message(
            &file,
            OpenAIMessagesConfig {
                fetch_and_encode_input_files_before_inference: true,
                content_type_overrides: Some(&overrides),
                json_mode: None,
                provider_type: PROVIDER_TYPE,
                reasoning_field_name: ReasoningFieldName::ReasoningContent,
            },
        )
        .await
        .expect("prepare_file_message should succeed with override");

        let expected_url = format!(
            "data:application/pdf;base64,{}",
            BASE64_STANDARD.encode(b"%PDF-1.4")
        );
        match res_with_override {
            OpenAIContentBlock::ImageUrl { image_url } => {
                assert_eq!(
                    image_url.url, expected_url,
                    "image_url should contain the base64 PDF data URI"
                );
                assert_eq!(image_url.detail, None, "detail should be None");
            }
            other => panic!("Expected ImageUrl block with content_type_override, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_prepare_file_message_fallback_various_mime_types() {
        // Test that None filename falls back to "input.{ext}" for various MIME types
        let test_cases = vec![
            (mime::APPLICATION_PDF, "pdf"),
            (mime::IMAGE_JPEG, "jpg"),
            (mime::IMAGE_PNG, "png"),
        ];

        for (mime_type, expected_ext) in test_cases {
            let dummy_storage_path = StoragePath {
                kind: StorageKind::Disabled,
                path: object_store::path::Path::parse("dummy-path").unwrap(),
            };
            let file = LazyFile::Base64(PendingObjectStoreFile(ObjectStorageFile {
                file: ObjectStoragePointer {
                    source_url: None,
                    mime_type: mime_type.clone(),
                    storage_path: dummy_storage_path.clone(),
                    detail: None,
                    filename: None,
                },
                data: BASE64_STANDARD.encode(b"test data"),
            }));

            let res = prepare_file_message(
                &file,
                OpenAIMessagesConfig {
                    fetch_and_encode_input_files_before_inference: true,
                    content_type_overrides: None,
                    json_mode: None,
                    provider_type: PROVIDER_TYPE,
                    reasoning_field_name: ReasoningFieldName::ReasoningContent,
                },
            )
            .await
            .unwrap();

            let expected_filename = format!("input.{expected_ext}");
            match res {
                OpenAIContentBlock::File { file } => {
                    assert_eq!(
                        file.filename,
                        Some(Cow::Owned(expected_filename)),
                        "Failed for MIME type: {mime_type}"
                    );
                }
                OpenAIContentBlock::ImageUrl { .. } => {
                    // Images use data URLs without filename field, which is fine
                    continue;
                }
                _ => panic!("Unexpected content block type for MIME type: {mime_type}"),
            }
        }
    }

    #[test]
    fn test_openai_chunk_missing_usage_block() {
        // Test that an OpenAI streaming chunk with no usage field is handled correctly
        let chunk_json = json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": "Hello, world!"
                },
                "finish_reason": null
            }]
        });

        // Parse as OpenAIChatChunk
        let chunk: OpenAIChatChunk = serde_json::from_value(chunk_json).unwrap();

        // Verify the chunk was parsed successfully
        assert_eq!(chunk.choices.len(), 1);

        // Verify usage is None when the field is missing
        assert!(chunk.usage.is_none());
    }

    #[test]
    fn test_openai_chunk_null_token_values() {
        // Test that an OpenAI chunk with null prompt_tokens and/or completion_tokens is handled correctly

        // Test with both tokens null
        let chunk_both_null = json!({
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": null,
                "completion_tokens": null
            }
        });

        let chunk: OpenAIChatChunk = serde_json::from_value(chunk_both_null).unwrap();
        assert!(chunk.usage.is_some());
        let usage = chunk.usage.unwrap();
        assert_eq!(usage.prompt_tokens, None);
        assert_eq!(usage.completion_tokens, None);

        // Test with only prompt_tokens null
        let chunk_input_null = json!({
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": null,
                "completion_tokens": 20
            }
        });

        let chunk2: OpenAIChatChunk = serde_json::from_value(chunk_input_null).unwrap();
        let usage2 = chunk2.usage.unwrap();
        assert_eq!(usage2.prompt_tokens, None);
        assert_eq!(usage2.completion_tokens, Some(20));

        // Test with only completion_tokens null
        let chunk_output_null = json!({
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": null
            }
        });

        let chunk3: OpenAIChatChunk = serde_json::from_value(chunk_output_null).unwrap();
        let usage3 = chunk3.usage.unwrap();
        assert_eq!(usage3.prompt_tokens, Some(10));
        assert_eq!(usage3.completion_tokens, None);
    }

    #[test]
    fn test_prepare_openai_tools_with_no_tools() {
        // Test when no tool_config is provided
        let request = ModelInferenceRequest {
            tool_config: None,
            ..Default::default()
        };

        let (tools, tool_choice, parallel_tool_calls) = prepare_openai_tools(&request);

        assert_eq!(tools, None);
        assert_eq!(tool_choice, None);
        assert_eq!(parallel_tool_calls, None);
    }

    #[test]
    fn test_prepare_openai_tools_with_allowed_tools_auto() {
        use std::borrow::Cow;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Create a tool config with explicit allowed_tools and auto tool choice
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.tool_choice = ToolChoice::Auto;
        tool_config.allowed_tools = AllowedTools {
            tools: vec!["get_temperature".to_string()],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let (tools, tool_choice, parallel_tool_calls) = prepare_openai_tools(&request);

        // Verify tools are present
        assert!(tools.is_some());
        let tools = tools.unwrap();
        assert_eq!(tools.len(), 2); // get_temperature and query_articles

        // Verify tool_choice is AllowedTools variant with Auto mode
        assert!(tool_choice.is_some());
        let tool_choice = tool_choice.unwrap();
        match tool_choice {
            OpenAIToolChoice::AllowedTools(allowed_tools_choice) => {
                assert_eq!(allowed_tools_choice.r#type, "allowed_tools");
                assert_eq!(
                    allowed_tools_choice.allowed_tools.mode,
                    AllowedToolsMode::Auto
                );
                assert_eq!(allowed_tools_choice.allowed_tools.tools.len(), 1);
                match &allowed_tools_choice.allowed_tools.tools[0] {
                    ToolReference::Function { function } => {
                        assert_eq!(function.name, "get_temperature");
                    }
                    ToolReference::Custom { .. } => panic!("Expected Function variant"),
                }
            }
            _ => panic!("Expected AllowedTools variant"),
        }

        assert_eq!(parallel_tool_calls, Some(true));
    }

    #[test]
    fn test_prepare_openai_tools_with_allowed_tools_required() {
        use std::borrow::Cow;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Create a tool config with explicit allowed_tools and required tool choice
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.tool_choice = ToolChoice::Required;
        tool_config.allowed_tools = AllowedTools {
            tools: vec!["query_articles".to_string(), "get_temperature".to_string()],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let (tools, tool_choice, _parallel_tool_calls) = prepare_openai_tools(&request);

        // Verify tools are present
        assert!(tools.is_some());

        // Verify tool_choice is AllowedTools variant with Required mode
        assert!(tool_choice.is_some());
        let tool_choice = tool_choice.unwrap();
        match tool_choice {
            OpenAIToolChoice::AllowedTools(allowed_tools_choice) => {
                assert_eq!(allowed_tools_choice.r#type, "allowed_tools");
                assert_eq!(
                    allowed_tools_choice.allowed_tools.mode,
                    AllowedToolsMode::Required
                );
                assert_eq!(allowed_tools_choice.allowed_tools.tools.len(), 2);
                // Verify both tools are in the list
                let tool_names: Vec<&str> = allowed_tools_choice
                    .allowed_tools
                    .tools
                    .iter()
                    .map(|t| match t {
                        ToolReference::Function { function } => function.name,
                        ToolReference::Custom { .. } => panic!("Expected Function variant"),
                    })
                    .collect();
                assert!(tool_names.contains(&"query_articles"));
                assert!(tool_names.contains(&"get_temperature"));
            }
            _ => panic!("Expected AllowedTools variant"),
        }
    }

    #[test]
    fn test_prepare_openai_tools_with_allowed_tools_none_tool_choice() {
        use std::borrow::Cow;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Test that when tool_choice is None but allowed_tools is set,
        // we still use AllowedTools variant with Auto mode
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.tool_choice = ToolChoice::None;
        tool_config.allowed_tools = AllowedTools {
            tools: vec!["get_temperature".to_string()],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let (_tools, tool_choice, _parallel_tool_calls) = prepare_openai_tools(&request);

        assert!(tool_choice.is_some());
        let tool_choice = tool_choice.unwrap();
        // ToolChoice::None with allowed_tools should map to None mode
        assert_eq!(
            tool_choice,
            OpenAIToolChoice::String(OpenAIToolChoiceString::None)
        );
    }

    #[test]
    fn test_prepare_openai_tools_with_allowed_tools_specific_tool_choice() {
        use std::borrow::Cow;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Test that Specific tool choice with allowed_tools uses Auto mode
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.tool_choice = ToolChoice::Specific("get_temperature".to_string());
        tool_config.allowed_tools = AllowedTools {
            tools: vec!["get_temperature".to_string()],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let (_tools, tool_choice, _parallel_tool_calls) = prepare_openai_tools(&request);

        assert!(tool_choice.is_some());
        let tool_choice = tool_choice.unwrap();
        match tool_choice {
            OpenAIToolChoice::AllowedTools(allowed_tools_choice) => {
                // ToolChoice::Specific with allowed_tools should map to Auto mode
                assert_eq!(
                    allowed_tools_choice.allowed_tools.mode,
                    AllowedToolsMode::Auto
                );
            }
            _ => panic!("Expected AllowedTools variant"),
        }
    }

    #[test]
    fn test_prepare_openai_tools_without_allowed_tools() {
        use std::borrow::Cow;

        // Test that when allowed_tools is not set (FunctionDefault),
        // we use the regular tool_choice conversion
        let tool_config = MULTI_TOOL_CONFIG.clone();
        // MULTI_TOOL_CONFIG has ToolChoice::Required but no explicit allowed_tools

        let request = ModelInferenceRequest {
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let (_tools, tool_choice, _parallel_tool_calls) = prepare_openai_tools(&request);

        assert!(tool_choice.is_some());
        let tool_choice = tool_choice.unwrap();
        // Without allowed_tools, should use regular String variant
        match tool_choice {
            OpenAIToolChoice::String(OpenAIToolChoiceString::Required) => {
                // This is expected
            }
            _ => panic!("Expected String(Required) variant, got {tool_choice:?}"),
        }
    }

    #[test]
    fn test_prepare_openai_tools_with_specific_tool_without_allowed_tools() {
        use std::borrow::Cow;

        // Test regular specific tool choice without allowed_tools
        let tool_config = WEATHER_TOOL_CONFIG.clone();
        // This has ToolChoice::Specific and no explicit allowed_tools

        let request = ModelInferenceRequest {
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let (_tools, tool_choice, _parallel_tool_calls) = prepare_openai_tools(&request);

        assert!(tool_choice.is_some());
        let tool_choice = tool_choice.unwrap();
        // Without allowed_tools, Specific should convert to Specific variant
        match tool_choice {
            OpenAIToolChoice::Specific(specific) => {
                assert_eq!(specific.function.name, "get_temperature");
                assert_eq!(specific.r#type, OpenAIToolType::Function);
            }
            _ => panic!("Expected Specific variant, got {tool_choice:?}"),
        }
    }

    #[test]
    fn test_prepare_openai_tools_empty_allowed_tools_list() {
        use std::borrow::Cow;
        use tensorzero_inference_types::{AllowedTools, AllowedToolsChoice};

        // Test edge case: explicit allowed_tools but empty list
        let mut tool_config = MULTI_TOOL_CONFIG.clone();
        tool_config.allowed_tools = AllowedTools {
            tools: vec![],
            choice: AllowedToolsChoice::Explicit,
        };

        let request = ModelInferenceRequest {
            tool_config: Some(Cow::Owned(ProviderToolCallConfig::from(&tool_config))),
            ..Default::default()
        };

        let (_tools, tool_choice, _parallel_tool_calls) = prepare_openai_tools(&request);

        assert!(tool_choice.is_some());
        let tool_choice = tool_choice.unwrap();
        match tool_choice {
            OpenAIToolChoice::AllowedTools(allowed_tools_choice) => {
                assert_eq!(allowed_tools_choice.allowed_tools.tools.len(), 0);
            }
            _ => panic!("Expected AllowedTools variant with empty list"),
        }
    }

    #[test]
    fn test_with_request_id() {
        // Test with FatalStreamError
        let error = Error::new(ErrorDetails::FatalStreamError {
            message: "Stream error".to_string(),
            status_code: None,
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
            raw_request: Some("request".to_string()),
            raw_response: Some("response".to_string()),
        });
        let error_with_id = with_request_id(error, Some("req_123"));
        if let ErrorDetails::FatalStreamError { message, .. } = error_with_id.get_details() {
            assert_eq!(message, "Stream error [request_id: req_123]");
        } else {
            panic!("Expected FatalStreamError");
        }

        // Test with InferenceClient
        let error = Error::new(ErrorDetails::InferenceClient {
            status_code: Some(reqwest::StatusCode::BAD_REQUEST),
            message: "Bad request".to_string(),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
            raw_request: Some("request".to_string()),
            raw_response: Some("response".to_string()),
        });
        let error_with_id = with_request_id(error, Some("req_456"));
        if let ErrorDetails::InferenceClient { message, .. } = error_with_id.get_details() {
            assert_eq!(message, "Bad request [request_id: req_456]");
        } else {
            panic!("Expected InferenceClient");
        }

        // Test with InferenceServer
        let error = Error::new(ErrorDetails::InferenceServer {
            message: "Server error".to_string(),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
            raw_request: Some("request".to_string()),
            raw_response: Some("response".to_string()),
        });
        let error_with_id = with_request_id(error, Some("req_789"));
        if let ErrorDetails::InferenceServer { message, .. } = error_with_id.get_details() {
            assert_eq!(message, "Server error [request_id: req_789]");
        } else {
            panic!("Expected InferenceServer");
        }

        // Test with None request_id - should return error unchanged
        let error = Error::new(ErrorDetails::InferenceServer {
            message: "Server error".to_string(),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
            raw_request: Some("request".to_string()),
            raw_response: Some("response".to_string()),
        });
        let error_unchanged = with_request_id(error, None);
        if let ErrorDetails::InferenceServer { message, .. } = error_unchanged.get_details() {
            assert_eq!(message, "Server error");
        } else {
            panic!("Expected InferenceServer");
        }

        // Test with unsupported error type - should return unchanged
        let error = Error::new(ErrorDetails::InvalidRequest {
            message: "Invalid".to_string(),
        });
        let error_unchanged = with_request_id(error, Some("req_abc"));
        if let ErrorDetails::InvalidRequest { message, .. } = error_unchanged.get_details() {
            assert_eq!(message, "Invalid"); // unchanged
        } else {
            panic!("Expected InvalidRequest");
        }
    }

    #[test]
    fn test_openai_response_with_null_usage() {
        let json = r#"{
            "choices": [{
                "index": 0,
                "message": {"content": "Hello"},
                "finish_reason": "stop"
            }],
            "usage": null
        }"#;
        let response: OpenAIResponse =
            serde_json::from_str(json).expect("Should deserialize response with null usage");
        assert!(
            response.usage.is_none(),
            "usage should be None when JSON has null"
        );
    }

    #[test]
    fn test_openai_response_with_missing_usage() {
        let json = r#"{
            "choices": [{
                "index": 0,
                "message": {"content": "Hello"},
                "finish_reason": "stop"
            }]
        }"#;
        let response: OpenAIResponse = serde_json::from_str(json)
            .expect("Should deserialize response with missing usage field");
        assert!(
            response.usage.is_none(),
            "usage should be None when field is missing"
        );
    }

    #[test]
    fn test_usage_from_none_openai_usage() {
        let usage: Usage = None::<OpenAIUsage>.into();
        assert_eq!(usage.input_tokens, None, "input_tokens should be None");
        assert_eq!(usage.output_tokens, None, "output_tokens should be None");
    }

    #[test]
    fn test_usage_from_some_openai_usage() {
        let openai_usage = Some(OpenAIUsage {
            prompt_tokens: Some(10),
            completion_tokens: Some(20),
            prompt_tokens_details: None,
        });
        let usage: Usage = openai_usage.into();
        assert_eq!(usage.input_tokens, Some(10), "input_tokens should be 10");
        assert_eq!(usage.output_tokens, Some(20), "output_tokens should be 20");
        assert_eq!(
            usage.provider_cache_read_input_tokens, None,
            "cache_read should be None without prompt_tokens_details"
        );
        assert_eq!(
            usage.provider_cache_write_input_tokens, None,
            "OpenAI doesn't report cache_write"
        );
    }

    #[test]
    fn test_usage_from_openai_usage_with_cached_tokens() {
        use tensorzero_types_providers::openai::OpenAIPromptTokensDetails;

        // OpenAI reports cached tokens in prompt_tokens_details.cached_tokens
        let openai_usage = Some(OpenAIUsage {
            prompt_tokens: Some(5000),
            completion_tokens: Some(100),
            prompt_tokens_details: Some(OpenAIPromptTokensDetails {
                cached_tokens: Some(4500),
            }),
        });
        let usage: Usage = openai_usage.into();
        assert_eq!(usage.input_tokens, Some(5000));
        assert_eq!(usage.output_tokens, Some(100));
        assert_eq!(
            usage.provider_cache_read_input_tokens,
            Some(4500),
            "cache_read should come from prompt_tokens_details.cached_tokens"
        );
        assert_eq!(
            usage.provider_cache_write_input_tokens, None,
            "OpenAI doesn't report cache_write"
        );
    }

    #[test]
    fn test_openai_usage_deserialization_with_cached_tokens() {
        // Simulate a real OpenAI API response usage block with caching
        let json = r#"{
            "prompt_tokens": 5000,
            "completion_tokens": 100,
            "prompt_tokens_details": {
                "cached_tokens": 4500
            }
        }"#;
        let openai_usage: OpenAIUsage =
            serde_json::from_str(json).expect("should deserialize OpenAI usage with cached_tokens");
        let usage: Usage = openai_usage.into();
        assert_eq!(usage.input_tokens, Some(5000));
        assert_eq!(usage.provider_cache_read_input_tokens, Some(4500));
        assert_eq!(usage.provider_cache_write_input_tokens, None);

        // Without prompt_tokens_details
        let json = r#"{
            "prompt_tokens": 100,
            "completion_tokens": 50
        }"#;
        let openai_usage: OpenAIUsage =
            serde_json::from_str(json).expect("should deserialize without cached_tokens");
        let usage: Usage = openai_usage.into();
        assert_eq!(usage.provider_cache_read_input_tokens, None);
        assert_eq!(usage.provider_cache_write_input_tokens, None);

        // With prompt_tokens_details but no cached_tokens
        let json = r#"{
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "prompt_tokens_details": {}
        }"#;
        let openai_usage: OpenAIUsage =
            serde_json::from_str(json).expect("should deserialize with empty details");
        let usage: Usage = openai_usage.into();
        assert_eq!(usage.provider_cache_read_input_tokens, None);
    }

    #[test]
    fn test_openai_response_with_partial_null_usage() {
        let json = r#"{
            "choices": [{
                "index": 0,
                "message": {"content": "Hello"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": null,
                "completion_tokens": 50
            }
        }"#;
        let response: OpenAIResponse = serde_json::from_str(json)
            .expect("Should deserialize response with partial null usage");
        assert!(response.usage.is_some(), "usage should be Some");
        let usage = response.usage.unwrap();
        assert_eq!(usage.prompt_tokens, None, "prompt_tokens should be None");
        assert_eq!(
            usage.completion_tokens,
            Some(50),
            "completion_tokens should be 50"
        );
    }

    #[tokio::test]
    async fn test_openai_assistant_message_with_reasoning_content() {
        // Test that Thought blocks with provider_type = "openai" are included as reasoning_content
        let content_blocks = vec![
            ContentBlock::Text(Text {
                text: "Hello, world!".to_string(),
            }),
            ContentBlock::Thought(Thought {
                text: Some("I'm thinking about this...".to_string()),
                signature: None,
                summary: None,
                provider_type: Some("openai".to_string()),
                extra_data: None,
            }),
        ];

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };

        let result =
            tensorzero_to_openai_assistant_message(Cow::Borrowed(&content_blocks), messages_config)
                .await
                .expect("failed to convert assistant message");

        match &result {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(msg.content.is_some(), "content should be present");
                assert!(
                    msg.reasoning_content.is_some(),
                    "reasoning_content should be present"
                );
                assert_eq!(
                    msg.reasoning_content.as_deref(),
                    Some("I'm thinking about this..."),
                    "reasoning_content should match thought text"
                );
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[tokio::test]
    async fn test_openai_assistant_message_with_no_provider_type_thought() {
        // Test that Thought blocks with provider_type = None are included as reasoning_content
        let content_blocks = vec![
            ContentBlock::Text(Text {
                text: "Response text".to_string(),
            }),
            ContentBlock::Thought(Thought {
                text: Some("Generic reasoning".to_string()),
                signature: None,
                summary: None,
                provider_type: None,
                extra_data: None,
            }),
        ];

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };

        let result =
            tensorzero_to_openai_assistant_message(Cow::Borrowed(&content_blocks), messages_config)
                .await
                .expect("failed to convert assistant message");

        match &result {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(
                    msg.reasoning_content.is_some(),
                    "reasoning_content should be included for None provider_type"
                );
                assert_eq!(
                    msg.reasoning_content.as_deref(),
                    Some("Generic reasoning"),
                    "reasoning_content should match thought text"
                );
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[tokio::test]
    async fn test_openai_assistant_message_concatenates_multiple_thoughts() {
        // Test that multiple Thought blocks are concatenated with "\n\n"
        let content_blocks = vec![
            ContentBlock::Text(Text {
                text: "Response text".to_string(),
            }),
            ContentBlock::Thought(Thought {
                text: Some("First thought".to_string()),
                signature: None,
                summary: None,
                provider_type: Some("openai".to_string()),
                extra_data: None,
            }),
            ContentBlock::Thought(Thought {
                text: Some("Second thought".to_string()),
                signature: None,
                summary: None,
                provider_type: None,
                extra_data: None,
            }),
        ];

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };

        let result =
            tensorzero_to_openai_assistant_message(Cow::Borrowed(&content_blocks), messages_config)
                .await
                .expect("failed to convert assistant message");

        match &result {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(msg.content.is_some(), "content should be present");
                assert!(
                    msg.reasoning_content.is_some(),
                    "reasoning_content should be present"
                );
                assert_eq!(
                    msg.reasoning_content.as_deref(),
                    Some("First thought\n\nSecond thought"),
                    "multiple thoughts should be concatenated with double newline"
                );
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[tokio::test]
    async fn test_openai_assistant_message_drops_reasoning_content_without_other_content() {
        // When an assistant message has only thought blocks (no text or tool calls),
        // reasoning_content should be dropped since most providers require at least
        // one content element in assistant messages.
        let content_blocks = vec![ContentBlock::Thought(Thought {
            text: Some("A thought".to_string()),
            signature: None,
            summary: None,
            provider_type: Some("openai".to_string()),
            extra_data: None,
        })];

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };

        let result =
            tensorzero_to_openai_assistant_message(Cow::Borrowed(&content_blocks), messages_config)
                .await
                .expect("failed to convert assistant message");

        match &result {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(msg.content.is_none(), "content should be None");
                assert!(msg.tool_calls.is_none(), "tool_calls should be None");
                assert!(
                    msg.reasoning_content.is_none(),
                    "reasoning_content should be dropped when there is no other content"
                );
            }
            _ => panic!("expected assistant message"),
        }
        assert!(
            result.no_content(),
            "message with only thought blocks should be considered empty"
        );
    }

    #[tokio::test]
    async fn test_openai_assistant_message_skips_signature_only_thought() {
        // Test that a Thought with text = None (signature-only) results in reasoning_content = None
        let content_blocks = vec![
            ContentBlock::Text(Text {
                text: "Hello".to_string(),
            }),
            ContentBlock::Thought(Thought {
                text: None,
                signature: Some("sig123".to_string()),
                summary: None,
                provider_type: Some("openai".to_string()),
                extra_data: None,
            }),
        ];

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };

        let result =
            tensorzero_to_openai_assistant_message(Cow::Borrowed(&content_blocks), messages_config)
                .await
                .expect("failed to convert assistant message");

        match &result {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(
                    msg.reasoning_content.is_none(),
                    "reasoning_content should be None for signature-only thought"
                );
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[test]
    fn test_openai_assistant_message_serialization_reasoning_content() {
        // Test that serialized JSON includes reasoning_content when present and omits it when None
        let msg_with_reasoning = OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
            content: Some(vec![OpenAIContentBlock::Text {
                text: "Hello".into(),
            }]),
            tool_calls: None,
            reasoning_content: Some(Cow::Borrowed("I'm thinking...")),
            reasoning: None,
        });

        let serialized =
            serde_json::to_string(&msg_with_reasoning).expect("failed to serialize message");

        assert!(
            serialized.contains("reasoning_content"),
            "serialized message should contain reasoning_content"
        );
        assert!(
            serialized.contains("I'm thinking..."),
            "serialized message should contain reasoning text"
        );
        assert!(
            serialized.contains("\"role\":\"assistant\""),
            "serialized message should have assistant role"
        );

        let msg_without_reasoning =
            OpenAIRequestMessage::Assistant(OpenAIAssistantRequestMessage {
                content: Some(vec![OpenAIContentBlock::Text {
                    text: "Hello".into(),
                }]),
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            });

        let serialized =
            serde_json::to_string(&msg_without_reasoning).expect("failed to serialize message");

        assert!(
            !serialized.contains("reasoning_content"),
            "serialized message should not contain reasoning_content when None"
        );
    }

    #[tokio::test]
    async fn test_openai_assistant_message_with_non_openai_provider_type_thought() {
        // Test that Thought blocks with a non-OpenAI provider_type (e.g. "deepseek") are
        // included as reasoning_content when messages_config.provider_type matches.
        let content_blocks = vec![
            ContentBlock::Text(Text {
                text: "Response from DeepSeek".to_string(),
            }),
            ContentBlock::Thought(Thought {
                text: Some("DeepSeek reasoning".to_string()),
                signature: None,
                summary: None,
                provider_type: Some("deepseek".to_string()),
                extra_data: None,
            }),
        ];

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: "deepseek",
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };

        let result =
            tensorzero_to_openai_assistant_message(Cow::Borrowed(&content_blocks), messages_config)
                .await
                .expect("should convert assistant message with non-OpenAI provider type");

        match &result {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(msg.content.is_some(), "content should be present");
                assert_eq!(
                    msg.reasoning_content.as_deref(),
                    Some("DeepSeek reasoning"),
                    "reasoning_content should match thought text for non-OpenAI provider"
                );
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[tokio::test]
    async fn test_tensorzero_to_openai_messages_assistant_with_thought() {
        // Test the full path: RequestMessage with Thought blocks → tensorzero_to_openai_messages
        // → output includes reasoning_content. This exercises the multi-turn input path.
        let message = RequestMessage {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Text(Text {
                    text: "Here's the answer.".to_string(),
                }),
                ContentBlock::Thought(Thought {
                    text: Some("Let me reason about this...".to_string()),
                    signature: None,
                    summary: None,
                    provider_type: Some("openai".to_string()),
                    extra_data: None,
                }),
            ],
        };

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: PROVIDER_TYPE,
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::ReasoningContent,
        };

        let result = tensorzero_to_openai_messages(&message, messages_config)
            .await
            .expect("failed to convert messages");

        assert_eq!(result.len(), 1, "should produce one assistant message");

        match &result[0] {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(msg.content.is_some(), "content should be present");
                assert_eq!(
                    msg.reasoning_content.as_deref(),
                    Some("Let me reason about this..."),
                    "reasoning_content should be extracted from Thought block"
                );

                // Verify the JSON serialization includes reasoning_content
                let serialized = serde_json::to_string(&result[0]).expect("failed to serialize");
                assert!(
                    serialized.contains("\"reasoning_content\""),
                    "serialized request should include reasoning_content field"
                );
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[test]
    fn test_batch_response_deserialization_error_json() {
        // When the API returns an error JSON (e.g. batch was deleted),
        // deserialization into OpenAIBatchResponse should fail.
        let error_json = r#"{"error":{"message":"No such batch: batch_abc123","type":"invalid_request_error","param":null,"code":null}}"#;
        let result = serde_json::from_str::<OpenAIBatchResponse>(error_json);
        assert!(
            result.is_err(),
            "error JSON should not deserialize as OpenAIBatchResponse"
        );
    }

    #[test]
    fn test_batch_response_deserialization_valid() {
        // A valid batch response should deserialize successfully.
        let valid_json = json!({
            "id": "batch_abc123",
            "status": "completed",
            "output_file_id": "file-output-123",
            "error_file_id": null,
            "errors": null
        });
        let result = serde_json::from_value::<OpenAIBatchResponse>(valid_json);
        assert!(
            result.is_ok(),
            "valid batch JSON should deserialize as OpenAIBatchResponse"
        );
        let response = result.expect("should deserialize");
        assert_eq!(response.id, "batch_abc123");
        assert!(matches!(response.status, OpenAIBatchStatus::Completed));
        assert_eq!(response.output_file_id.as_deref(), Some("file-output-123"));
        assert!(response.error_file_id.is_none());
    }

    #[test]
    fn test_batch_response_completed_with_error_file_only() {
        // Completed batch with error_file_id but no output_file_id — total failure.
        let json_val = json!({
            "id": "batch_fail",
            "status": "completed",
            "output_file_id": null,
            "error_file_id": "file-error-456",
            "errors": null
        });
        let response: OpenAIBatchResponse =
            serde_json::from_value(json_val).expect("should deserialize");
        assert!(
            response.error_file_id.is_some(),
            "error_file_id should be set"
        );
        assert!(
            response.output_file_id.is_none(),
            "output_file_id should be None"
        );
        // This combination should trigger the Failed path in poll_batch_inference.
    }

    #[test]
    fn test_batch_response_completed_with_both_files() {
        // Completed batch with both output_file_id and error_file_id — partial failure.
        // Should NOT be treated as total failure; output should be processed.
        let json_val = json!({
            "id": "batch_partial",
            "status": "completed",
            "output_file_id": "file-output-789",
            "error_file_id": "file-error-789",
            "errors": null
        });
        let response: OpenAIBatchResponse =
            serde_json::from_value(json_val).expect("should deserialize");
        assert!(
            response.error_file_id.is_some(),
            "error_file_id should be set"
        );
        assert!(
            response.output_file_id.is_some(),
            "output_file_id should also be set for partial failures"
        );
        // This combination should NOT trigger the Failed path — output is still usable.
    }

    #[tokio::test]
    async fn test_tensorzero_to_openai_messages_assistant_with_thought_reasoning_field() {
        // When reasoning_field_name is Reasoning (vLLM >=0.8), the serialized request
        // should use `reasoning` instead of `reasoning_content`.
        let message = RequestMessage {
            role: Role::Assistant,
            content: vec![
                ContentBlock::Text(Text {
                    text: "Here's the answer.".to_string(),
                }),
                ContentBlock::Thought(Thought {
                    text: Some("Let me reason about this...".to_string()),
                    signature: None,
                    summary: None,
                    provider_type: Some("vllm".to_string()),
                    extra_data: None,
                }),
            ],
        };

        let messages_config = OpenAIMessagesConfig {
            json_mode: None,
            provider_type: "vllm",
            fetch_and_encode_input_files_before_inference: false,
            content_type_overrides: None,
            reasoning_field_name: ReasoningFieldName::Reasoning,
        };

        let result = tensorzero_to_openai_messages(&message, messages_config)
            .await
            .expect("failed to convert messages");

        assert_eq!(result.len(), 1, "should produce one assistant message");

        match &result[0] {
            OpenAIRequestMessage::Assistant(msg) => {
                assert!(msg.content.is_some(), "content should be present");
                assert_eq!(
                    msg.reasoning.as_deref(),
                    Some("Let me reason about this..."),
                    "reasoning should be extracted from Thought block"
                );
                assert!(
                    msg.reasoning_content.is_none(),
                    "reasoning_content should not be set when using Reasoning field name"
                );

                // Verify the JSON serialization uses `reasoning` not `reasoning_content`
                let serialized = serde_json::to_string(&result[0]).expect("failed to serialize");
                assert!(
                    serialized.contains("\"reasoning\""),
                    "serialized request should include reasoning field"
                );
                assert!(
                    !serialized.contains("\"reasoning_content\""),
                    "serialized request should NOT include reasoning_content field"
                );
            }
            _ => panic!("expected assistant message"),
        }
    }

    #[gtest]
    fn test_openai_response_message_reasoning_field() {
        // vLLM >=0.8 uses `reasoning` instead of `reasoning_content`.
        // Verify both field names deserialize correctly.
        let json_with_reasoning_content = serde_json::json!({
            "content": "Hello",
            "reasoning_content": "thinking via reasoning_content"
        });
        let msg: OpenAIResponseMessage =
            serde_json::from_value(json_with_reasoning_content).expect("should deserialize");
        expect_that!(
            msg.reasoning_content.as_deref(),
            some(eq("thinking via reasoning_content"))
        );

        let json_with_reasoning = serde_json::json!({
            "content": "Hello",
            "reasoning": "thinking via reasoning"
        });
        let msg: OpenAIResponseMessage =
            serde_json::from_value(json_with_reasoning).expect("should deserialize");
        expect_that!(
            msg.reasoning_content.as_deref(),
            some(eq("thinking via reasoning"))
        );

        // vLLM may send both fields simultaneously with one null — must not error.
        let json_with_both = serde_json::json!({
            "content": "Hello",
            "reasoning": null,
            "reasoning_content": null
        });
        let msg: OpenAIResponseMessage =
            serde_json::from_value(json_with_both).expect("should deserialize with both null");
        expect_that!(msg.reasoning_content, none());

        // When both are present, `reasoning` (new name) takes priority.
        let json_with_both_set = serde_json::json!({
            "content": "Hello",
            "reasoning": "from reasoning",
            "reasoning_content": "from reasoning_content"
        });
        let msg: OpenAIResponseMessage =
            serde_json::from_value(json_with_both_set).expect("should deserialize with both set");
        expect_that!(msg.reasoning_content.as_deref(), some(eq("from reasoning")));

        // When reasoning_content is null but reasoning is set, use reasoning.
        let json_rc_null_r_set = serde_json::json!({
            "content": "Hello",
            "reasoning": "from reasoning",
            "reasoning_content": null
        });
        let msg: OpenAIResponseMessage =
            serde_json::from_value(json_rc_null_r_set).expect("should deserialize");
        expect_that!(msg.reasoning_content.as_deref(), some(eq("from reasoning")));
    }

    #[gtest]
    fn test_openai_delta_reasoning_field() {
        // Verify streaming delta also accepts `reasoning` field.
        let json_with_reasoning = serde_json::json!({
            "reasoning": "streaming reasoning"
        });
        let delta: OpenAIDelta =
            serde_json::from_value(json_with_reasoning).expect("should deserialize");
        expect_that!(
            delta.reasoning_content.as_deref(),
            some(eq("streaming reasoning"))
        );

        let json_with_reasoning_content = serde_json::json!({
            "reasoning_content": "streaming reasoning_content"
        });
        let delta: OpenAIDelta =
            serde_json::from_value(json_with_reasoning_content).expect("should deserialize");
        expect_that!(
            delta.reasoning_content.as_deref(),
            some(eq("streaming reasoning_content"))
        );

        // Both fields present with one null — must not error.
        let json_with_both_null = serde_json::json!({
            "reasoning": null,
            "reasoning_content": null
        });
        let delta: OpenAIDelta =
            serde_json::from_value(json_with_both_null).expect("should deserialize with both null");
        expect_that!(delta.reasoning_content, none());
    }

    #[tokio::test]
    async fn test_batch_file_input_responses_api_shape() {
        // A Responses-protocol batch row targets `/v1/responses` with a
        // Responses API body (`input`, no `messages`).
        let request = ModelInferenceRequest::default();
        let input = OpenAIBatchFileInput::new(
            Uuid::now_v7(),
            "gpt-4.1-mini",
            &request,
            OpenAIAPIType::Responses,
            false,
            &[],
        )
        .await
        .expect("responses batch file input should build");
        let value = serde_json::to_value(&input).expect("should serialize");
        assert_eq!(value["url"], json!("/v1/responses"));
        assert_eq!(value["method"], json!("POST"));
        assert_eq!(value["body"]["model"], json!("gpt-4.1-mini"));
        assert!(
            value["body"].get("input").is_some(),
            "responses body should have `input`"
        );
        assert!(
            value["body"].get("messages").is_none(),
            "responses body should not have `messages`"
        );
    }

    #[tokio::test]
    async fn test_batch_file_input_chat_completions_shape() {
        // A chat-protocol batch row keeps the existing behavior:
        // `/v1/chat/completions` with a chat completions body.
        let request = ModelInferenceRequest::default();
        let input = OpenAIBatchFileInput::new(
            Uuid::now_v7(),
            "gpt-4.1-mini",
            &request,
            OpenAIAPIType::ChatCompletions,
            false,
            &[],
        )
        .await
        .expect("chat batch file input should build");
        let value = serde_json::to_value(&input).expect("should serialize");
        assert_eq!(value["url"], json!("/v1/chat/completions"));
        assert_eq!(value["method"], json!("POST"));
        assert!(
            value["body"].get("messages").is_some(),
            "chat body should have `messages`"
        );
        assert!(
            value["body"].get("input").is_none(),
            "chat body should not have `input`"
        );
    }

    #[gtest]
    fn test_batch_file_row_parses_responses_body() {
        // Output-file rows from a `/v1/responses` batch are detected by body
        // shape and parsed as Responses API bodies (including reasoning content).
        let inference_id = Uuid::now_v7();
        let row_json = json!({
            "custom_id": inference_id.to_string(),
            "response": {
                "status_code": 200,
                "body": {
                    "id": "resp_123",
                    "object": "response",
                    "output": [
                        {
                            "type": "reasoning",
                            "summary": [],
                            "content": [{"type": "reasoning_text", "text": "thinking hard"}]
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "Hello from batch"}]
                        }
                    ],
                    "usage": {"input_tokens": 3, "output_tokens": 4},
                    "incomplete_details": null
                }
            }
        });
        let row: OpenAIBatchFileRow =
            serde_json::from_value(row_json).expect("row should deserialize");
        let output: ProviderBatchInferenceOutput =
            row.try_into().expect("responses row should convert");
        expect_that!(output.id, eq(inference_id));
        expect_that!(output.usage.input_tokens, some(eq(3)));
        expect_that!(output.usage.output_tokens, some(eq(4)));
        let has_text = output.output.iter().any(
            |block| matches!(block, ContentBlockOutput::Text(text) if text.text == "Hello from batch"),
        );
        let has_thought = output.output.iter().any(|block| {
            matches!(block, ContentBlockOutput::Thought(thought) if thought.text.as_deref() == Some("thinking hard"))
        });
        expect_that!(has_text, eq(true), "expected a text output block");
        expect_that!(has_thought, eq(true), "expected a thought output block");
    }

    #[gtest]
    fn test_batch_file_row_parses_chat_body() {
        // Regression: chat completions output rows still parse as before.
        let inference_id = Uuid::now_v7();
        let row_json = json!({
            "custom_id": inference_id.to_string(),
            "response": {
                "status_code": 200,
                "body": {
                    "id": "chatcmpl-123",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "chat hello"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 6}
                }
            }
        });
        let row: OpenAIBatchFileRow =
            serde_json::from_value(row_json).expect("row should deserialize");
        let output: ProviderBatchInferenceOutput = row.try_into().expect("chat row should convert");
        expect_that!(output.id, eq(inference_id));
        expect_that!(output.usage.input_tokens, some(eq(5)));
        expect_that!(output.usage.output_tokens, some(eq(6)));
        expect_that!(output.finish_reason, some(eq(FinishReason::Stop)));
        let has_text = output.output.iter().any(
            |block| matches!(block, ContentBlockOutput::Text(text) if text.text == "chat hello"),
        );
        expect_that!(has_text, eq(true), "expected a text output block");
    }
}
