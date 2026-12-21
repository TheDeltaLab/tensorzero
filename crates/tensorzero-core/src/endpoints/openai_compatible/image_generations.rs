// Modified by Delta-AI under Apache 2.0
use std::collections::HashMap;
use std::time::Instant;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tensorzero_http::{TensorzeroHttpClient, TensorzeroRequestBuilder};
use tensorzero_providers::providers::gcp_vertex_gemini::PROVIDER_TYPE as VERTEX_GEMINI;
use tensorzero_types::Currency;
use tensorzero_types::cost::{ImageOutputRates, ImagePricing, ImageRates, ImageTokenRates};
use uuid::Uuid;

use super::infer::error_response;
use super::join_path;
use super::synapse::{SynapseRequestContext, overlay_compat_headers, run_with_request_timeout};
use super::types::input_files::parse_base64_file_data_url;
use super::{OpenAICompatibleError, OpenAIStructuredJson};
use crate::endpoints::standalone_inference::{
    IMAGE_GENERATION_ENDPOINT, StandaloneInferenceRecord, StandaloneInput,
    maybe_write_standalone_inference, overlay_standalone_usage,
};
use crate::endpoints::validate_tags;
use crate::error::{Error, ErrorDetails};
use crate::inference::types::{ApiType, Latency, Usage, current_timestamp};
use crate::model::{
    ALIBABA_DEFAULT_API_ROOT, BYTEPLUS_DEFAULT_API_ROOT, ProviderConfig,
    VOLCENGINE_DEFAULT_API_ROOT, openai_compatible_shorthand_api_base,
};
use crate::utils::gateway::{AppState, AppStateData};

#[derive(Deserialize, Serialize)]
pub(super) struct ImageGenerationParams {
    model: String,
    prompt: String,
    #[serde(default, skip_serializing)]
    stream: Option<bool>,
    #[serde(default, rename = "tensorzero::tags", skip_serializing)]
    tags: HashMap<String, String>,
    #[serde(rename = "tensorzero::episode_id", skip_serializing)]
    episode_id: Option<Uuid>,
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
    params: Result<OpenAIStructuredJson<ImageGenerationParams>, OpenAICompatibleError>,
) -> Response {
    let mut context = match SynapseRequestContext::try_from_headers(&headers) {
        Ok(context) => context,
        Err(error) => {
            return error_response(error, false, &SynapseRequestContext::from_headers(&headers));
        }
    };
    let result = match params {
        Ok(OpenAIStructuredJson(params)) => {
            generate_images(state, &headers, &mut context, params).await
        }
        Err(error) => Err(error.0),
    };
    match result {
        Ok(mut response) => {
            context.apply_to_response(&mut response);
            response
        }
        Err(error) => error_response(error, false, &context),
    }
}

async fn generate_images(
    state: AppStateData,
    headers: &HeaderMap,
    context: &mut SynapseRequestContext,
    mut params: ImageGenerationParams,
) -> Result<Response, Error> {
    if params.stream == Some(true) {
        return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: "Streaming image generation is not supported".into(),
        }));
    }
    if let Some(field) = params
        .options
        .keys()
        .find(|key| key.starts_with("tensorzero::"))
    {
        return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: format!("Unsupported image generation field `{field}`"),
        }));
    }
    overlay_compat_headers(headers, &mut params.episode_id, &mut params.tags)?;
    validate_tags(&params.tags, false)?;
    let requested = params.model.trim();
    let (provider_prefix, alias_name) = requested
        .split_once("::")
        .map_or((None, requested), |(provider, alias)| {
            (Some(provider), alias)
        });
    let (target, pricing) = state
        .config
        .models
        .model_aliases
        .resolve(alias_name, Some(IMAGE_GENERATION_ENDPOINT))
        .filter(|alias| alias.task.as_deref() == Some(IMAGE_GENERATION_ENDPOINT))
        .and_then(|alias| {
            alias
                .targets
                .first()
                .map(|target| (target, alias.image_pricing.as_ref()))
        })
        .ok_or_else(|| {
            Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
                message: format!("Unknown image generation model `{}`", params.model),
            })
        })?;
    if [provider_prefix, context.provider.as_deref()]
        .into_iter()
        .flatten()
        .any(|p| p != target.provider_type.as_ref())
    {
        return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: format!(
                "Image generation model `{}` is configured for {}",
                params.model, target.provider_type
            ),
        }));
    }

    params.model = target.model_name.to_string();
    let provider = target.provider_type.clone();
    context.served_by = Some(format!("{provider}/{}", params.model));
    let start = Instant::now();
    let upstream_error = |message: String| {
        Error::new(ErrorDetails::InferenceServer {
            message,
            provider_type: provider.to_string(),
            api_type: ApiType::Other,
            raw_request: None,
            raw_response: None,
        })
    };
    let (status, bytes) = run_with_request_timeout(context.request_timeout, async {
        let request = if provider.as_ref() == VERTEX_GEMINI {
            let body = vertex_image_body(&params)?;
            let model = state.config.get_model(&target.model_name, None).await?;
            let Some(ProviderConfig::GCPVertexGemini(vertex)) =
                model.providers.get(&provider).map(|p| &p.config)
            else {
                return Err(Error::new(ErrorDetails::Config {
                    message: format!(
                        "Missing Vertex Gemini provider for image model `{}`",
                        params.model
                    ),
                }));
            };
            vertex
                .generate_content_request(&state.http_client, &Default::default())
                .await?
                .json(&body)
        } else {
            openai_image_request(&state.http_client, &provider)?.json(&params)
        };
        let response = request
            .send()
            .await
            .map_err(|e| upstream_error(e.without_url().to_string()))?;
        Ok((
            response.status(),
            response
                .bytes()
                .await
                .map_err(|e| upstream_error(e.without_url().to_string()))?,
        ))
    })
    .await?;
    if !status.is_success() {
        return Ok((status, Json(provider_error_body(&provider, status, &bytes))).into_response());
    }
    let mut result = if provider.as_ref() == VERTEX_GEMINI {
        vertex_image_response(&bytes).map_err(upstream_error)?
    } else {
        serde_json::from_slice(&bytes)
            .map_err(|e| upstream_error(format!("Invalid image generation response: {e}")))?
    };
    let latency = Latency::NonStreaming {
        response_time: start.elapsed(),
    };
    // Keep image bytes and signed URLs in the client response only.
    let successful = result.data.iter().filter(|item| item["error"].is_null());
    let mut summary = json!({"kind": IMAGE_GENERATION_ENDPOINT, "count": successful.clone().count(), "usage": result.metadata.get("usage")});
    if reports_output_sizes(&provider) {
        summary["output_sizes"] = json!(
            successful
                .map(|item| item["size"].as_str())
                .collect::<Vec<_>>()
        );
    }
    let has_input_image = params.options.get("image").is_some_and(|v| !v.is_null());
    let usage = image_usage(&provider, &summary, pricing, has_input_image);
    if pricing.is_some() && usage.cost.is_none() {
        tracing::warn!(
            %provider, model = %params.model,
            tier = ?summary.pointer("/usage/output_image_type").and_then(|v| v.as_str()),
            input_images = ?summary.pointer("/usage/input_images").or_else(|| summary.pointer("/usage/input_image_count")).and_then(|v| v.as_u64()),
            output_images = ?summary.pointer("/usage/generated_images").or_else(|| summary.pointer("/usage/output_image_count")).and_then(|v| v.as_u64()),
            output_sizes = ?summary.get("output_sizes"),
            "Incomplete image metering data for configured pricing"
        );
    }
    overlay_standalone_usage(&mut result.metadata, &usage);
    let raw_request = json!({"model": params.model, "prompt": params.prompt}).to_string();
    maybe_write_standalone_inference(
        state.config,
        state.clickhouse_connection_info,
        state.postgres_connection_info,
        state.deferred_tasks,
        false,
        StandaloneInferenceRecord {
            endpoint: IMAGE_GENERATION_ENDPOINT,
            variant_name: format!("{provider}::{}", params.model),
            model_name: params.model,
            model_provider_name: provider.to_string(),
            provider_type: provider.to_string(),
            input: StandaloneInput::ImageGeneration {
                prompt: params.prompt,
            },
            output_text: summary.to_string(),
            raw_request,
            raw_response: summary.to_string(),
            usage,
            latency,
            cached: false,
            extra_internal_tags: context.observability_tags(headers),
            tags: params.tags,
            episode_id: params.episode_id,
        },
    )
    .await;
    Ok(Json(result).into_response())
}

/// Volcengine Ark and BytePlus ModelArk report each generated image or layer at
/// its own resolution in `data[].size`; pixel-tier prices need all of them.
fn reports_output_sizes(provider: &str) -> bool {
    matches!(provider, "volcengine" | "byteplus")
}

fn openai_image_request<'a>(
    http_client: &'a TensorzeroHttpClient,
    provider: &str,
) -> Result<TensorzeroRequestBuilder<'a>, Error> {
    let (base, path, key_env) = match provider {
        "alibaba" => (
            openai_compatible_shorthand_api_base(
                "ALIBABA_BASE_URL",
                ALIBABA_DEFAULT_API_ROOT,
                true,
            )?,
            "images/generations",
            "ALIBABA_API_KEY",
        ),
        // BytePlus ModelArk is the international Volcengine Ark: the same `/api/v3`
        // root (no `/v1` suffix) and the same request, response and metering protocol.
        "volcengine" | "byteplus" => {
            let (base_url_env, default_root, api_key_env) = if provider == "byteplus" {
                (
                    "BYTEPLUS_BASE_URL",
                    BYTEPLUS_DEFAULT_API_ROOT,
                    "BYTEPLUS_API_KEY",
                )
            } else {
                (
                    "VOLCENGINE_BASE_URL",
                    VOLCENGINE_DEFAULT_API_ROOT,
                    "VOLCENGINE_API_KEY",
                )
            };
            (
                openai_compatible_shorthand_api_base(base_url_env, default_root, false)?,
                "images/generations",
                api_key_env,
            )
        }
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
            }));
        }
    };
    let key = std::env::var(key_env).map_err(|_| {
        Error::new(ErrorDetails::ApiKeyMissing {
            provider_name: provider.to_string(),
            message: format!("{key_env} is not set"),
        })
    })?;
    Ok(http_client.post(join_path(&base, path)?).bearer_auth(key))
}

fn vertex_image_body(params: &ImageGenerationParams) -> Result<Value, Error> {
    let mut image_config = json!({});
    let mut parts = Vec::new();
    for (field, value) in &params.options {
        match (field.as_str(), value.as_str()) {
            ("n", _) if value.as_u64() == Some(1) => {}
            ("response_format", Some("b64_json")) | ("size", Some("auto")) => {}
            ("size", Some(size)) => image_config["imageSize"] = json!(size),
            ("output_format", Some(format @ ("png" | "jpeg"))) => {
                image_config["imageOutputOptions"] = json!({"mimeType": format!("image/{format}")});
            }
            ("image", _) => parts = vertex_input_images(value)?,
            _ => {
                return Err(Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
                    message: format!(
                        "Unsupported Vertex image generation option `{field}` or value"
                    ),
                }));
            }
        }
    }
    parts.push(json!({"text": params.prompt}));
    Ok(json!({
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"], "imageConfig": image_config}
    }))
}

/// The pictures the prompt works from: one `data:image/...;base64,` URL or a list of them.
fn vertex_input_images(value: &Value) -> Result<Vec<Value>, Error> {
    let images = match value {
        Value::Array(images) => images.as_slice(),
        image => std::slice::from_ref(image),
    };
    let not_an_image = || {
        Error::new(ErrorDetails::InvalidOpenAICompatibleRequest {
            message: "Vertex image generation option `image` must be a `data:image/...;base64,` URL or a list of them".into(),
        })
    };
    images
        .iter()
        .map(|image| {
            let url = image.as_str().ok_or_else(not_an_image)?;
            let (mime, data) = parse_base64_file_data_url(url)?;
            if mime.type_() != mime::IMAGE {
                return Err(not_an_image());
            }
            Ok(json!({"inlineData": {"mimeType": mime.to_string(), "data": data}}))
        })
        .collect()
}

fn vertex_image_response(bytes: &[u8]) -> Result<ImageGenerationResponse, String> {
    let mut body: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("Invalid Vertex image generation response: {e}"))?;
    let mut data = Vec::new();
    for candidate in body
        .get_mut("candidates")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        for part in candidate
            .pointer_mut("/content/parts")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if part["thought"] != true
                && part["inlineData"]["mimeType"]
                    .as_str()
                    .is_some_and(|mime| mime.starts_with("image/"))
                && part["inlineData"]["data"]
                    .as_str()
                    .is_some_and(|data| !data.is_empty())
            {
                data.push(json!({"b64_json": part["inlineData"]["data"].take()}));
            }
        }
    }
    if data.is_empty() {
        let reason = body
            .pointer("/promptFeedback/blockReason")
            .or_else(|| body.pointer("/candidates/0/finishReason"))
            .and_then(Value::as_str)
            .unwrap_or("unknown finish reason");
        return Err(format!("Vertex returned no image ({reason})"));
    }
    let mut metadata = Map::new();
    metadata.insert("created".into(), json!(current_timestamp()));
    if let Some(usage) = body["usageMetadata"].as_object() {
        let input = usage.get("promptTokenCount").and_then(Value::as_u64);
        let total = usage.get("totalTokenCount").and_then(Value::as_u64);
        let output = total.zip(input).and_then(|(t, i)| t.checked_sub(i));
        metadata.insert(
            "usage".into(),
            json!({
                "input_tokens": input,
                "output_tokens": output,
                "total_tokens": total,
                "vertex": usage,
            }),
        );
    }
    Ok(ImageGenerationResponse { data, metadata })
}

/// Forward the public error fields, including DashScope's top-level error format.
fn provider_error_body(provider: &str, status: StatusCode, bytes: &[u8]) -> Value {
    let body = serde_json::from_slice::<Value>(bytes).unwrap_or_default();
    let fields = body.get("error").unwrap_or(&body);
    let Some(message) = fields["message"]
        .as_str()
        .or_else(|| body.get("error").and_then(Value::as_str))
    else {
        return json!({"error":{"message": format!("{provider} returned HTTP {}", status.as_u16())}});
    };
    let mut error = json!({"message":message});
    for key in ["code", "type", "param"] {
        if let Some(value) = fields.get(key) {
            error[key] = value.clone();
        }
    }
    json!({"error":error})
}

fn configured_image_cost(
    pricing: &ImagePricing,
    body: &Value,
    has_input_image: bool,
) -> Option<Decimal> {
    let billed = &body["usage"];
    let (input_per_image, output_per_image) = match &pricing.rates {
        ImageRates::PerToken { per_million_tokens } => {
            return vertex_image_cost(&billed["vertex"], per_million_tokens);
        }
        ImageRates::PerImage {
            input_per_image,
            output_per_image,
        } => (input_per_image, output_per_image),
    };
    let input_count = |field: &str| match &billed[field] {
        Value::Null if !has_input_image => Some(0),
        count => count.as_u64(),
    };
    let (input_count, output_cost) = match output_per_image {
        ImageOutputRates::ByTier(rates) => {
            let count = billed["output_image_count"].as_u64()?;
            let cost = if count == 0 {
                Decimal::ZERO
            } else {
                rates
                    .get(billed["output_image_type"].as_str()?)?
                    .checked_mul(count.into())?
            };
            (input_count("input_image_count")?, cost)
        }
        ImageOutputRates::ByPixels(rates) => {
            let sizes = body["output_sizes"].as_array()?;
            if billed["generated_images"].as_u64()? != sizes.len() as u64 {
                return None;
            }
            let cost = sizes.iter().try_fold(Decimal::ZERO, |sum, size| {
                let (width, height) = size.as_str()?.split_once('x')?;
                let pixels = width.parse::<u32>().ok()? as u64 * height.parse::<u32>().ok()? as u64;
                let tier = rates
                    .iter()
                    .filter(|tier| pixels <= tier.up_to_pixels)
                    .min_by_key(|tier| tier.up_to_pixels)?;
                sum.checked_add(tier.price)
            })?;
            (input_count("input_images")?, cost)
        }
    };
    input_per_image
        .checked_mul(input_count.into())?
        .checked_add(output_cost)
}

/// Vertex includes cached tokens in the prompt count and reports thinking separately
/// from candidate text and image tokens. Use the modality counts at the actual resolution.
fn vertex_image_cost(usage: &Value, rates: &ImageTokenRates) -> Option<Decimal> {
    let input = usage["promptTokenCount"].as_u64()?;
    let cached = usage
        .get("cachedContentTokenCount")
        .map_or(Some(0), Value::as_u64)?;
    let thoughts = usage
        .get("thoughtsTokenCount")
        .map_or(Some(0), Value::as_u64)?;
    let mut text = 0_u64;
    let mut image = 0_u64;
    for detail in usage["candidatesTokensDetails"].as_array()? {
        let count = detail["tokenCount"].as_u64()?;
        let subtotal = match detail["modality"].as_str()? {
            "TEXT" => &mut text,
            "IMAGE" => &mut image,
            _ => return None,
        };
        *subtotal = subtotal.checked_add(count)?;
    }
    if image == 0 || text.checked_add(image)? != usage["candidatesTokenCount"].as_u64()? {
        return None;
    }
    let charges = [
        (input.checked_sub(cached)?, rates.input),
        (cached, rates.cached_input),
        (text.checked_add(thoughts)?, rates.text_output),
        (image, rates.image_output),
    ];
    charges
        .into_iter()
        .try_fold(Decimal::ZERO, |sum, (count, rate)| {
            sum.checked_add(rate.checked_mul(count.into())?)
        })?
        .checked_div(Decimal::from(1_000_000))
}

fn image_usage(
    provider: &str,
    body: &Value,
    pricing: Option<&ImagePricing>,
    has_input_image: bool,
) -> Usage {
    let tokens = |name: &str| {
        body["usage"][name]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
    };
    let (cost, currency) = if provider == "openrouter" {
        let cost = body
            .pointer("/usage/cost")
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        (cost, Some(Currency::USD))
    } else {
        (
            pricing.and_then(|p| configured_image_cost(p, body, has_input_image)),
            pricing.map(|p| p.currency),
        )
    };
    Usage {
        cost,
        currency: currency.filter(|_| cost.is_some()),
        input_tokens: tokens("input_tokens").or_else(|| tokens("prompt_tokens")),
        output_tokens: tokens("output_tokens").or_else(|| tokens("completion_tokens")),
        ..Usage::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use googletest_matchers::matches_json_literal;

    #[gtest]
    fn vertex_returns_only_final_images_and_counts_thinking_tokens() {
        let response = vertex_image_response(
            br#"{
            "candidates": [{"content": {"parts": [
                {"thought": true, "inlineData":{"mimeType":"image/jpeg","data":"preview"}},
                {"text":"done"}, {"inlineData":{"mimeType":"image/png","data":"final"}}
            ]}}],
            "usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":1120,
                "thoughtsTokenCount":1190,"totalTokenCount":2322}
        }"#,
        )
        .expect("Vertex should return the final image");
        expect_eq!(response.data, vec![json!({"b64_json": "final"})]);
        expect_eq!(response.metadata["usage"]["input_tokens"], 12);
        expect_eq!(response.metadata["usage"]["output_tokens"], 2310);
        expect_true!(
            vertex_image_response(br#"{"promptFeedback":{"blockReason":"SAFETY"}}"#).is_err()
        );
    }

    #[gtest]
    fn vertex_sends_input_images_with_the_prompt() {
        let body = |image: Value| {
            let params: ImageGenerationParams = serde_json::from_value(json!({
                "model": "image-model", "prompt": "make the sweater blue", "image": image
            }))
            .expect("valid image generation request");
            vertex_image_body(&params).map(|body| body["contents"][0]["parts"].clone())
        };
        let text = json!({"text": "make the sweater blue"});
        let first = json!({"inlineData": {"mimeType": "image/jpeg", "data": "Zmlyc3Q="}});
        let second = json!({"inlineData": {"mimeType": "image/png", "data": "c2Vjb25k"}});
        expect_that!(
            body(json!("data:image/jpeg;base64,Zmlyc3Q=")).expect("one image is accepted"),
            matches_json_literal!([first, text])
        );
        expect_that!(
            body(json!([
                "data:image/jpeg;base64,Zmlyc3Q=",
                "data:image/png;base64,c2Vjb25k"
            ]))
            .expect("a list of images is accepted"),
            matches_json_literal!([first, second, text])
        );
        // An image Vertex cannot be given inline must be refused, not dropped.
        for (image, reason) in [
            (json!("https://example.com/picture.png"), "`data:` prefix"),
            (Value::Null, "must be a `data:image/"),
            (
                json!("data:text/plain;base64,Zmlyc3Q="),
                "must be a `data:image/",
            ),
        ] {
            let error = body(image.clone()).expect_err("the image must be refused");
            expect_that!(
                error.to_string(),
                contains_substring(reason),
                "refusing `{image}` should say what is wrong with it"
            );
        }
    }

    #[gtest]
    fn vertex_bills_actual_modalities_and_cached_input() {
        let pricing = serde_json::from_value(json!({
            "currency": "USD",
            "per_million_tokens": {"input": "1.50", "cached_input": "0.15", "text_output": "7.50", "image_output": "30"}
        })).expect("valid Vertex token pricing");
        let mut body = json!({"usage":{"vertex":{
            "promptTokenCount": 23, "candidatesTokenCount": 1120, "thoughtsTokenCount": 956,
            "candidatesTokensDetails": [{"modality":"IMAGE","tokenCount":1120}]
        }}});
        let quote = |body: &Value| image_usage(VERTEX_GEMINI, body, Some(&pricing), false);
        expect_eq!(quote(&body).cost, Some(Decimal::new(408045, 7)));
        expect_eq!(quote(&body).currency, Some(Currency::USD));
        body["usage"]["vertex"]["cachedContentTokenCount"] = json!(10);
        body["usage"]["vertex"]["candidatesTokenCount"] = json!(1123);
        body["usage"]["vertex"]["candidatesTokensDetails"] = json!([
            {"modality":"TEXT","tokenCount":3},{"modality":"IMAGE","tokenCount":1120}
        ]);
        expect_eq!(quote(&body).cost, Some(Decimal::new(408135, 7)));
        body["usage"]["vertex"]["candidatesTokensDetails"] = json!([]);
        expect_eq!(quote(&body).cost, None);
    }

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
                None,
                false,
            );
            expect_eq!(usage.cost, cost);
            expect_eq!(usage.currency, cost.map(|_| Currency::USD));
            expect_eq!(usage.input_tokens, Some(17));
            expect_eq!(usage.output_tokens, Some(664));
        }
    }

    #[gtest]
    fn qwen_bills_reported_image_count_and_tier() {
        let pricing = serde_json::from_value(json!({
            "currency": "USD", "input_per_image": "0.002750",
            "output_per_image": {"qima_output_1k":"0.034380","qima_output_2k":"0.068761"}
        }))
        .expect("valid Qwen rates");
        let mut body = json!({"usage":{"input_image_count":1,"output_image_count":2,"output_image_type":"qima_output_2k"}});
        let usage = image_usage("alibaba", &body, Some(&pricing), false);
        expect_eq!(usage.cost, Some(Decimal::new(140272, 6)));
        expect_eq!(usage.currency, Some(Currency::USD));
        body["usage"]["output_image_type"] = Value::Null;
        expect_eq!(
            image_usage("alibaba", &body, Some(&pricing), false).cost,
            None
        );
    }

    #[gtest]
    fn ark_bills_each_generated_layer_at_its_own_resolution() {
        // BytePlus ModelArk meters exactly like Volcengine Ark, in USD.
        for (provider, currency) in [("volcengine", Currency::CNY), ("byteplus", Currency::USD)] {
            let pricing = serde_json::from_value(json!({
                "currency":currency, "input_per_image":"0.05",
                "output_per_image":[{"up_to_pixels":2610000,"price":"0.13"},{"up_to_pixels":4630000,"price":"0.23"},{"up_to_pixels":8300000,"price":"0.52"}]
            }))
            .expect("valid Ark rates");
            let mut body = json!({"usage":{"input_images":2,"generated_images":3},
                "output_sizes":["1800x1450","2048x2048","2880x2880"]});
            let usage = image_usage(provider, &body, Some(&pricing), false);
            expect_eq!(usage.cost, Some(Decimal::new(98, 2)));
            expect_eq!(usage.currency, Some(currency));
            body["output_sizes"][2] = Value::Null;
            expect_eq!(
                image_usage(provider, &body, Some(&pricing), false).cost,
                None
            );
        }
    }

    #[gtest]
    fn byteplus_sends_ark_image_requests_with_its_own_key_and_base_url() {
        // `googletest::prelude::*` shadows `Result`, so spell out `std::result::Result`.
        // `unreachable!` is denied workspace-wide; `panic!` is allowed in tests.
        fn missing_key_error(
            request: std::result::Result<TensorzeroRequestBuilder<'_>, Error>,
        ) -> Error {
            let Err(error) = request else {
                panic!("the image request must fail without its API key")
            };
            error
        }

        for provider in ["volcengine", "byteplus"] {
            expect_true!(reports_output_sizes(provider));
        }
        expect_false!(reports_output_sizes("alibaba"));

        let http_client = TensorzeroHttpClient::new_testing().expect("test HTTP client");
        tensorzero_unsafe_helpers::remove_env_var_tests_only("BYTEPLUS_BASE_URL");
        tensorzero_unsafe_helpers::remove_env_var_tests_only("BYTEPLUS_API_KEY");
        let missing = missing_key_error(openai_image_request(&http_client, "byteplus"));
        let ErrorDetails::ApiKeyMissing { message, .. } = missing.get_details() else {
            panic!("BytePlus without a key must fail with ApiKeyMissing")
        };
        expect_that!(
            message.as_str(),
            contains_substring("BYTEPLUS_API_KEY is not set")
        );

        tensorzero_unsafe_helpers::set_env_var_tests_only("BYTEPLUS_API_KEY", "test-byteplus-key");
        let request = openai_image_request(&http_client, "byteplus")
            .expect("BytePlus image request")
            .build_for_test()
            .expect("built BytePlus image request");
        expect_eq!(
            request.url().as_str(),
            "https://ark.ap-southeast.bytepluses.com/api/v3/images/generations"
        );
        expect_eq!(
            request
                .headers()
                .get("authorization")
                .and_then(|value| value.to_str().ok()),
            Some("Bearer test-byteplus-key")
        );

        tensorzero_unsafe_helpers::set_env_var_tests_only(
            "BYTEPLUS_BASE_URL",
            "http://127.0.0.1:3030/api/v3/",
        );
        let request = openai_image_request(&http_client, "byteplus")
            .expect("BytePlus image request")
            .build_for_test()
            .expect("built BytePlus image request");
        expect_eq!(
            request.url().as_str(),
            "http://127.0.0.1:3030/api/v3/images/generations"
        );

        // Volcengine keeps its own credential; the BytePlus key must not leak to it.
        tensorzero_unsafe_helpers::remove_env_var_tests_only("VOLCENGINE_API_KEY");
        let missing = missing_key_error(openai_image_request(&http_client, "volcengine"));
        let ErrorDetails::ApiKeyMissing { message, .. } = missing.get_details() else {
            panic!("Volcengine without a key must fail with ApiKeyMissing")
        };
        expect_that!(
            message.as_str(),
            contains_substring("VOLCENGINE_API_KEY is not set")
        );
    }

    #[gtest]
    fn absent_input_meter_is_zero_only_for_text_to_image() {
        for (provider, mut body, output_rates, input_field) in [
            (
                "alibaba",
                json!({"usage":{"output_image_count":1,"output_image_type":"qima_output_1k"}}),
                json!({"qima_output_1k":"0.18"}),
                "input_image_count",
            ),
            (
                "volcengine",
                json!({"usage":{"generated_images":1},"output_sizes":["1024x1024"]}),
                json!([{"up_to_pixels":2610000,"price":"0.18"}]),
                "input_images",
            ),
            (
                "byteplus",
                json!({"usage":{"generated_images":1},"output_sizes":["1024x1024"]}),
                json!([{"up_to_pixels":2610000,"price":"0.18"}]),
                "input_images",
            ),
        ] {
            let pricing = serde_json::from_value(
                json!({"currency":"CNY","input_per_image":"0.02","output_per_image":output_rates}),
            )
            .expect("valid prices");
            for field in [None, Some(Value::Null), Some(json!("invalid"))] {
                if let Some(value) = field {
                    body["usage"][input_field] = value;
                }
                let cost = image_usage(provider, &body, Some(&pricing), false).cost;
                expect_eq!(
                    cost,
                    body["usage"][input_field]
                        .is_null()
                        .then_some(Decimal::new(18, 2))
                );
                expect_eq!(
                    image_usage(provider, &body, Some(&pricing), true).cost,
                    None
                );
            }
        }
    }

    #[gtest]
    fn public_provider_errors_keep_the_reason_and_drop_unrelated_fields() {
        let expected =
            json!({"error":{"code":"InvalidSize","message":"Unsupported image dimensions"}});
        for body in [
            json!({"error":{"code":"InvalidSize","message":"Unsupported image dimensions","metadata":{"attempt":2}}}),
            json!({"code":"InvalidSize","message":"Unsupported image dimensions","request_id":"upstream"}),
        ] {
            expect_eq!(
                provider_error_body(
                    "alibaba",
                    StatusCode::BAD_REQUEST,
                    &serde_json::to_vec(&body).expect("error JSON")
                ),
                expected
            );
        }
        expect_eq!(
            provider_error_body("alibaba", StatusCode::BAD_GATEWAY, b"internal proxy detail"),
            json!({"error":{"message":"alibaba returned HTTP 502"}})
        );
    }

    #[gtest]
    fn image_usage_accepts_both_token_conventions() {
        for provider in ["openrouter", "alibaba", "volcengine", "byteplus"] {
            for metering in [
                json!({"input_tokens":10,"output_tokens":30,"total_tokens":40}),
                json!({"prompt_tokens":10,"completion_tokens":30,"total_tokens":40}),
            ] {
                let usage = image_usage(provider, &json!({"usage":metering}), None, false);
                expect_eq!(usage.input_tokens, Some(10));
                expect_eq!(usage.output_tokens, Some(30));
            }
        }
    }

    #[gtest]
    fn ark_counts_output_tokens_once_and_qwen_reports_images() {
        let ark = image_usage(
            "volcengine",
            &json!({"usage":{"output_tokens":16384,"total_tokens":16384,"generated_images":1}}),
            None,
            false,
        );
        expect_eq!(ark.input_tokens, None);
        expect_eq!(ark.output_tokens, Some(16384));
        expect_eq!(ark.cost, None);
        let qwen = image_usage(
            "alibaba",
            &json!({"usage":{"input_image_count":0,"output_image_count":1}}),
            None,
            false,
        );
        expect_eq!(qwen.input_tokens, None);
        expect_eq!(qwen.output_tokens, None);
        expect_eq!(qwen.cost, None);
    }
}
