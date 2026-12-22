// Modified by Delta-AI under Apache 2.0
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::stored_cost::{StoredCostConfig, StoredUnifiedCostConfig};
use crate::stored_credential_location::{
    StoredCredentialLocation, StoredCredentialLocationOrHardcoded,
    StoredCredentialLocationWithFallback, StoredEndpointLocation,
};
use crate::{StoredExtraBodyConfig, StoredExtraHeadersConfig, StoredTimeoutsConfig};

pub const STORED_MODEL_CONFIG_SCHEMA_REVISION: i32 = 1;

// --- Top-level model config ---

#[serde_with::skip_serializing_none]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredModelConfig {
    pub routing: Vec<String>,
    pub providers: BTreeMap<String, StoredModelProvider>,
    pub timeouts: Option<StoredTimeoutsConfig>,
    pub skip_relay: Option<bool>,
    pub namespace: Option<String>,
}

// --- Model provider ---

#[serde_with::skip_serializing_none]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StoredModelProvider {
    pub provider: StoredProviderConfig,
    pub extra_body: Option<StoredExtraBodyConfig>,
    pub extra_headers: Option<StoredExtraHeadersConfig>,
    pub timeouts: Option<StoredTimeoutsConfig>,
    pub discard_unknown_chunks: Option<bool>,
    pub cost: Option<StoredCostConfig>,
    pub batch_cost: Option<StoredUnifiedCostConfig>,
    #[serde(default)]
    pub timezone: Option<String>,
    #[serde(default)]
    pub currency: Option<String>,
}

// --- Provider config (large tagged enum) ---

#[serde_with::skip_serializing_none]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum StoredProviderConfig {
    Anthropic {
        model_name: String,
        api_base: Option<String>,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
        beta_structured_outputs: Option<bool>,
        provider_tools: Option<Vec<Value>>,
    },
    #[serde(rename = "aws_bedrock")]
    AWSBedrock {
        model_id: String,
        region: Option<StoredCredentialLocationOrHardcoded>,
        allow_auto_detect_region: Option<bool>,
        endpoint_url: Option<StoredCredentialLocationOrHardcoded>,
        api_key: Option<StoredCredentialLocation>,
        access_key_id: Option<StoredCredentialLocation>,
        secret_access_key: Option<StoredCredentialLocation>,
        session_token: Option<StoredCredentialLocation>,
    },
    #[serde(rename = "aws_sagemaker")]
    AWSSagemaker {
        endpoint_name: String,
        model_name: String,
        region: Option<StoredCredentialLocationOrHardcoded>,
        allow_auto_detect_region: Option<bool>,
        hosted_provider: StoredHostedProviderKind,
        endpoint_url: Option<StoredCredentialLocationOrHardcoded>,
        access_key_id: Option<StoredCredentialLocation>,
        secret_access_key: Option<StoredCredentialLocation>,
        session_token: Option<StoredCredentialLocation>,
    },
    Azure {
        deployment_id: String,
        endpoint: StoredEndpointLocation,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    #[serde(rename = "gcp_vertex_anthropic")]
    GCPVertexAnthropic {
        model_id: String,
        location: String,
        project_id: String,
        credential_location: Option<StoredCredentialLocationWithFallback>,
        provider_tools: Option<Vec<Value>>,
    },
    #[serde(rename = "gcp_vertex_gemini")]
    GCPVertexGemini {
        model_id: Option<String>,
        endpoint_id: Option<String>,
        location: String,
        project_id: String,
        credential_location: Option<StoredCredentialLocationWithFallback>,
    },
    #[serde(rename = "google_ai_studio_gemini")]
    GoogleAIStudioGemini {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
        /// Delta-AI fork: which Gemini Live protocol carries realtime
        /// (`/v1/realtime`) sessions. Defaults to Live Interactions.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        realtime_transport: Option<StoredGeminiRealtimeTransport>,
    },
    #[serde(rename = "groq")]
    Groq {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
        reasoning_format: Option<String>,
    },
    Hyperbolic {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    #[serde(rename = "fireworks")]
    Fireworks {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
        parse_think_blocks: Option<bool>,
    },
    Mistral {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
        prompt_mode: Option<String>,
    },
    OpenAI {
        model_name: String,
        api_base: Option<String>,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
        api_type: Option<StoredOpenAIAPIType>,
        include_encrypted_reasoning: Option<bool>,
        provider_tools: Option<Vec<Value>>,
        content_type_overrides: Option<BTreeMap<String, StoredContentBlockType>>,
        /// Delta-AI fork: for endpoints whose Responses API ignores
        /// `text.format` (e.g. Alibaba Bailian), downgrade inbound Responses
        /// requests with a response format to chat completions outbound.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        responses_structured_output_fallback_to_chat: Option<bool>,
        /// Delta-AI fork: Xiaomi MiMo accepts Responses `json_object` but
        /// rejects `json_schema`. Strict schema requests go out over chat.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        responses_json_schema_fallback_to_chat: Option<bool>,
    },
    OpenRouter {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    Together {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
        parse_think_blocks: Option<bool>,
    },
    VLLM {
        model_name: String,
        api_base: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    XAI {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    TGI {
        api_base: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    SGLang {
        model_name: String,
        api_base: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    DeepSeek {
        model_name: String,
        api_key_location: Option<StoredCredentialLocationWithFallback>,
    },
    #[cfg(any(test, feature = "e2e_tests"))]
    Dummy {
        model_name: String,
        api_key_location: Option<Value>,
    },
}

// --- Stored versions of core-private types ---

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StoredHostedProviderKind {
    OpenAI,
    TGI,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoredOpenAIAPIType {
    ChatCompletions,
    Responses,
}

/// Delta-AI fork: Gemini Live protocol used for realtime sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoredGeminiRealtimeTransport {
    /// Live Interactions API (v1beta preview): REST create + WebSocket.
    #[default]
    LiveInteractions,
    /// `BidiGenerateContent` WebSocket (GA).
    BidiGenerateContent,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoredContentBlockType {
    ImageUrl,
    File,
    InputAudio,
}
