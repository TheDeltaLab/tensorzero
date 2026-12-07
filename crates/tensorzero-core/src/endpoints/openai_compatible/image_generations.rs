// Modified by Delta-AI under Apache 2.0
use std::collections::HashMap;
use std::time::Instant;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tensorzero_types::Currency;

use super::synapse::{SynapseRequestContext, overlay_compat_headers, run_with_request_timeout};
use super::{OpenAICompatibleError, OpenAIStructuredJson};
use crate::endpoints::standalone_inference::{
    IMAGE_GENERATION_ENDPOINT, StandaloneInferenceRecord, StandaloneInput,
    maybe_write_standalone_inference, usage_from_json,
};
use crate::error::{Error, ErrorDetails};
use crate::inference::types::{ApiType, Latency, Usage};
use crate::model::{
    ALIBABA_DEFAULT_API_ROOT, VOLCENGINE_DEFAULT_API_ROOT, openai_compatible_shorthand_api_base,
};
use crate::utils::gateway::AppState;

#[derive(Deserialize, Serialize)]
pub(super) struct ImageGenerationParams {
    model: String,
    prompt: String,
    #[serde(default, skip_serializing)]
    stream: bool,
    #[serde(flatten)]
    options: Map<String, Value>,
}

#[derive(Deserialize, Serialize)]
struct ImageGenerationResponse {
    data: Vec<Value>,
    #[serde(flatten)]
    metadata: Map<String, Value>,
}

pub(super) async fn image_generations_handler(
    State(state): AppState,
    headers: HeaderMap,
    OpenAIStructuredJson(mut params): OpenAIStructuredJson<ImageGenerationParams>,
) -> Result<Response, OpenAICompatibleError> {
    let mut context = SynapseRequestContext::try_from_headers(&headers)?;
    if params.stream {
        return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: "Streaming image generation is not supported".into(),
        })
        .into());
    }
    let mut tags = HashMap::new();
    let mut episode_id = None;
    overlay_compat_headers(&headers, &mut episode_id, &mut tags)?;
    let target = state
        .config
        .models
        .model_aliases
        .resolve(&params.model, Some(IMAGE_GENERATION_ENDPOINT))
        .filter(|alias| alias.task.as_deref() == Some(IMAGE_GENERATION_ENDPOINT))
        .and_then(|alias| alias.targets.first())
        .ok_or_else(|| {
            Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
                message: format!("Unknown image generation model `{}`", params.model),
            })
        })?;
    if context
        .provider
        .as_deref()
        .is_some_and(|p| p != target.provider_type.as_ref())
    {
        return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: format!(
                "Image generation model `{}` is configured for {}",
                params.model, target.provider_type
            ),
        })
        .into());
    }

    let variant_name = std::mem::replace(&mut params.model, target.model_name.to_string());
    let provider = target.provider_type.clone();
    context.served_by = Some(format!("{provider}/{}", params.model));
    let (base, path, key_env) = match provider.as_ref() {
        "alibaba" => (
            openai_compatible_shorthand_api_base(
                "ALIBABA_BASE_URL",
                ALIBABA_DEFAULT_API_ROOT,
                true,
            )?,
            "images/generations",
            "ALIBABA_API_KEY",
        ),
        "volcengine" => (
            openai_compatible_shorthand_api_base(
                "VOLCENGINE_BASE_URL",
                VOLCENGINE_DEFAULT_API_ROOT,
                false,
            )?,
            "images/generations",
            "VOLCENGINE_API_KEY",
        ),
        "openrouter" => (
            openai_compatible_shorthand_api_base(
                "OPENROUTER_BASE_URL",
                "https://openrouter.ai/api",
                true,
            )?,
            "images",
            "OPENROUTER_API_KEY",
        ),
        other => {
            return Err(Error::new(ErrorDetails::Config {
                message: format!("Unsupported image generation provider `{other}`"),
            })
            .into());
        }
    };
    let key = std::env::var(key_env).map_err(|_| {
        Error::new(ErrorDetails::ApiKeyMissing {
            provider_name: provider.to_string(),
            message: format!("{key_env} is not set"),
        })
    })?;
    let start = Instant::now();
    let result: ImageGenerationResponse =
        run_with_request_timeout(context.request_timeout, async {
            Ok(state
                .http_client
                .post(format!("{base}/{path}"))
                .bearer_auth(key)
                .json(&params)
                .send_and_parse_json(&provider, ApiType::Other)
                .await?)
        })
        .await?;
    let latency = Latency::NonStreaming {
        response_time: start.elapsed(),
    };
    // Keep image bytes and signed URLs in the client response only.
    let summary = json!({"kind": IMAGE_GENERATION_ENDPOINT, "count": result.data.len(), "usage": result.metadata.get("usage")});
    let raw_request = json!({"model": params.model, "prompt": params.prompt}).to_string();
    maybe_write_standalone_inference(
        state.config,
        state.clickhouse_connection_info,
        state.postgres_connection_info,
        state.deferred_tasks,
        false,
        StandaloneInferenceRecord {
            endpoint: IMAGE_GENERATION_ENDPOINT,
            variant_name,
            model_name: params.model,
            model_provider_name: provider.to_string(),
            provider_type: provider.to_string(),
            input: StandaloneInput::ImageGeneration {
                prompt: params.prompt,
            },
            output_text: summary.to_string(),
            raw_request,
            raw_response: summary.to_string(),
            usage: image_usage(&provider, &summary),
            latency,
            cached: false,
            extra_internal_tags: context.observability_tags(&headers),
            tags,
            episode_id,
        },
    )
    .await;
    let mut response = Json(result).into_response();
    context.apply_to_response(&mut response);
    Ok(response)
}

fn image_usage(provider: &str, body: &Value) -> Usage {
    if provider == "openrouter" {
        let mut usage = usage_from_json(body);
        usage.cost = body
            .pointer("/usage/cost")
            .and_then(|value| serde_json::from_value(value.clone()).ok());
        usage.currency = usage.cost.map(|_| Currency::USD);
        return usage;
    }
    // Ark reports output_tokens and total_tokens with the same value. Qwen
    // reports image counts and resolution tiers, which remain in the raw usage.
    let tokens = |name: &str| {
        body["usage"][name]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
    };
    Usage {
        input_tokens: tokens("input_tokens"),
        output_tokens: tokens("output_tokens"),
        ..Usage::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use rust_decimal::Decimal;

    #[gtest]
    fn uses_reported_cost_including_zero_without_estimating_from_tokens() {
        for (value, cost) in [
            (json!(0.020005), Some(Decimal::new(20005, 6))),
            (json!(0), Some(Decimal::ZERO)),
            (Value::Null, None),
        ] {
            let usage = image_usage(
                "openrouter",
                &json!({"usage":{"prompt_tokens":17,"completion_tokens":664,"cost":value}}),
            );
            expect_eq!(usage.cost, cost);
            expect_eq!(usage.currency, cost.map(|_| Currency::USD));
            expect_eq!(usage.input_tokens, Some(17));
            expect_eq!(usage.output_tokens, Some(664));
        }
    }

    #[gtest]
    fn ark_counts_output_tokens_once_and_qwen_reports_images() {
        let ark = image_usage(
            "volcengine",
            &json!({"usage":{"output_tokens":16384,"total_tokens":16384,"generated_images":1}}),
        );
        expect_eq!(ark.input_tokens, None);
        expect_eq!(ark.output_tokens, Some(16384));
        expect_eq!(ark.cost, None);
        let qwen = image_usage(
            "alibaba",
            &json!({"usage":{"input_image_count":0,"output_image_count":1}}),
        );
        expect_eq!(qwen.input_tokens, None);
        expect_eq!(qwen.output_tokens, None);
        expect_eq!(qwen.cost, None);
    }
}
