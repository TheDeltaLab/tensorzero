// Modified by Delta-AI under Apache 2.0
//! Settlement billing event construction and asynchronous delivery.
//!
//! TensorZero deliberately keeps billing delivery out of the provider and
//! persistence layers.  Once a model inference has reached a terminal result,
//! this module builds the settlement payload and schedules the HTTP consume
//! request on the gateway's existing deferred task tracker.  Delivery is
//! best-effort and never changes the model response.

use std::time::Duration;

use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio_util::task::TaskTracker;

use crate::http::TensorzeroHttpClient;
use crate::inference::types::{InferenceResult, ModelInferenceResponseWithMetadata};

const BUSINESS_TYPE: &str = "eavone";
const DEFAULT_CONSUME_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, Serialize)]
pub struct SettlementBillingEvent {
    pub user_id: String,
    pub model_name: String,
    pub model_type: String,
    pub related_id: String,
    pub usage_event_id: String,
    pub prompt_id: String,
    pub business_type: String,
    pub business_sub_type: String,
    pub react_id: String,
    pub is_free: bool,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_creation_input_tokens: i64,
    pub cache_read_input_tokens: i64,
    pub provider: String,
    pub request_metadata: Value,
}

/// Builds one settlement event per non-cached provider inference that reports
/// usage.  A cache hit has no provider usage and therefore produces no consume
/// event.  `model_inference_id` is the provider-attempt UUID and is stable
/// across HTTP/Kafka retries once the event is handed to the delivery layer.
pub fn events_for_result(
    result: &InferenceResult,
    request_metadata: &Value,
    request_id: &str,
) -> Vec<SettlementBillingEvent> {
    let metadata = request_metadata.as_object().cloned().unwrap_or_default();
    let Some(user_id) = metadata_string(&metadata, "user_id") else {
        tracing::warn!(
            request_id,
            "Skipping settlement event because user_id is missing"
        );
        return Vec::new();
    };
    let react_id = metadata_string(&metadata, "react_id")
        .or_else(|| metadata_string(&metadata, "req_id"))
        .or_else(|| metadata_string(&metadata, "request_id"))
        .unwrap_or_else(|| request_id.to_string());
    let related_id = if react_id.is_empty() {
        request_id.to_string()
    } else {
        react_id.clone()
    };
    let upstream_model_name = metadata_string(&metadata, "model_name");
    let is_free = metadata
        .get("is_free")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let business_sub_type = metadata_string(&metadata, "business_sub_type").unwrap_or_else(|| {
        if is_free {
            "consume_free".to_string()
        } else {
            "consume_verdent".to_string()
        }
    });

    result
        .model_inference_results()
        .iter()
        .filter(|model| !model.cached)
        .filter_map(|model| {
            event_for_model(
                model,
                &metadata,
                &user_id,
                &react_id,
                &related_id,
                &business_sub_type,
                upstream_model_name.as_deref(),
                is_free,
                request_id,
            )
        })
        .collect()
}

fn event_for_model(
    model: &ModelInferenceResponseWithMetadata,
    metadata: &Map<String, Value>,
    user_id: &str,
    react_id: &str,
    related_id: &str,
    business_sub_type: &str,
    upstream_model_name: Option<&str>,
    is_free: bool,
    request_id: &str,
) -> Option<SettlementBillingEvent> {
    let usage = model.usage;
    let input_tokens = i64::from(usage.input_tokens?);
    let output_tokens = i64::from(usage.output_tokens.unwrap_or_default());
    let model_invocation_id = model.id.to_string();
    let usage_event_id = stable_usage_event_id(user_id, request_id, &model_invocation_id);
    let prompt_id = stable_prompt_id(user_id, request_id, &model_invocation_id);
    let mut request_metadata = metadata.clone();
    request_metadata.insert(
        "request_id".to_string(),
        Value::String(request_id.to_string()),
    );
    request_metadata.insert(
        "model_invocation_id".to_string(),
        Value::String(model_invocation_id.clone()),
    );
    request_metadata.insert(
        "provider".to_string(),
        Value::String(model.provider_type.to_string()),
    );
    request_metadata.insert("model_type".to_string(), Value::String("llm".to_string()));
    if let Some(cost) = usage.cost {
        request_metadata.insert("provider_cost".to_string(), json!(cost));
    }

    Some(SettlementBillingEvent {
        user_id: user_id.to_string(),
        model_name: upstream_model_name
            .unwrap_or(model.model_name.as_ref())
            .to_string(),
        model_type: "llm".to_string(),
        related_id: related_id.to_string(),
        usage_event_id,
        prompt_id,
        business_type: BUSINESS_TYPE.to_string(),
        business_sub_type: business_sub_type.to_string(),
        react_id: react_id.to_string(),
        is_free,
        input_tokens,
        output_tokens,
        cache_creation_input_tokens: i64::from(
            usage.provider_cache_write_input_tokens.unwrap_or_default(),
        ),
        cache_read_input_tokens: i64::from(
            usage.provider_cache_read_input_tokens.unwrap_or_default(),
        ),
        provider: model.provider_type.to_string(),
        request_metadata: Value::Object(request_metadata),
    })
}

pub fn stable_usage_event_id(user_id: &str, request_id: &str, model_invocation_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"model-usage:v1|");
    hasher.update(user_id.as_bytes());
    hasher.update(b"|");
    hasher.update(request_id.as_bytes());
    hasher.update(b"|");
    hasher.update(model_invocation_id.as_bytes());
    format!("sha256:{}", hex::encode(hasher.finalize()))
}

pub fn stable_prompt_id(user_id: &str, request_id: &str, model_invocation_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"model-consume:v1|");
    hasher.update(user_id.as_bytes());
    hasher.update(b"|");
    hasher.update(request_id.as_bytes());
    hasher.update(b"|");
    hasher.update(model_invocation_id.as_bytes());
    format!("sha256:{}", hex::encode(hasher.finalize()))
}

/// Schedule Settlement consume without delaying the model response.  The URL
/// is opt-in through `TENSORZERO_SETTLEMENT_CONSUME_URL`.  Keeping delivery
/// disabled when the URL is absent lets local TensorZero deployments run
/// unchanged while making the integration explicit in production manifests.
pub fn dispatch_async(
    client: TensorzeroHttpClient,
    deferred_tasks: &TaskTracker,
    events: Vec<SettlementBillingEvent>,
) {
    let url = std::env::var_os("TENSORZERO_SETTLEMENT_CONSUME_URL")
        .map(|value| value.to_string_lossy().into_owned());
    let kafka_url = std::env::var_os("TENSORZERO_SETTLEMENT_KAFKA_URL")
        .map(|value| value.to_string_lossy().into_owned());
    for event in events {
        let client = client.clone();
        let url = url.clone();
        let kafka_url = kafka_url.clone();
        deferred_tasks.spawn(async move {
            // The two transports deliberately use the same serialized event.
            // HTTP consume is attempted first, then the identical payload is
            // sent to the configured Kafka bridge for durable compensation.
            let payload = event;
            if let Some(url) = url {
                let result = client
                    .post(url)
                    .timeout(DEFAULT_CONSUME_TIMEOUT)
                    .json(&payload)
                    .send()
                    .await;
                match result {
                    Ok(response) if response.status().is_success() => {}
                    Ok(response) => tracing::warn!(
                        status = %response.status(),
                        prompt_id = %payload.prompt_id,
                        "Settlement consume returned an error status"
                    ),
                    Err(error) => tracing::warn!(
                        prompt_id = %payload.prompt_id,
                        error = %error,
                        "Settlement consume request failed"
                    ),
                }
            }
            if let Some(kafka_url) = kafka_url {
                match client
                    .post(kafka_url)
                    .timeout(DEFAULT_CONSUME_TIMEOUT)
                    .header("x-kafka-topic", "settlement.consume.v1")
                    .json(&payload)
                    .send()
                    .await
                {
                    Ok(response) if response.status().is_success() => {}
                    Ok(response) => tracing::warn!(
                        status = %response.status(),
                        prompt_id = %payload.prompt_id,
                        "Kafka billing bridge returned an error status"
                    ),
                    Err(error) => tracing::warn!(
                        prompt_id = %payload.prompt_id,
                        error = %error,
                        "Kafka billing bridge request failed"
                    ),
                }
            }
        });
    }
}

fn metadata_string(metadata: &Map<String, Value>, key: &str) -> Option<String> {
    metadata.get(key).and_then(|value| match value {
        Value::String(value) if !value.is_empty() => Some(value.clone()),
        Value::Number(value) => Some(value.to_string()),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_id_is_stable() {
        let first = stable_prompt_id("user", "request", "invocation");
        let second = stable_prompt_id("user", "request", "invocation");
        assert_eq!(first, second);
        assert!(first.starts_with("sha256:"));
    }
}
