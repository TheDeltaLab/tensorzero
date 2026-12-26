// Modified by Delta-AI under Apache 2.0
//! Ephemeral Realtime tokens: `POST /v1/realtime/client_secrets` and the
//! storage backing them.
//!
//! A server-side caller trades its API key for a short-lived opaque token bound
//! to a session (model, instructions, tools, …). A browser then connects to
//! `GET /v1/realtime` with the token (WebSocket subprotocol
//! `openai-insecure-api-key.<token>`, or `Authorization: Bearer ek_…`).
//!
//! Tokens live in Valkey (`SETEX`, so they are shared across gateway replicas
//! and expire on their own). When Valkey is not configured they fall back to an
//! in-process cache, which is enough for single-replica / local development.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use moka::sync::Cache;
use rand::distr::{Alphanumeric, SampleString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::db::valkey::ValkeyConnectionInfo;
use crate::endpoints::openai_compatible::realtime::{openai_error_with_param, resolve_model};
use crate::endpoints::openai_compatible::types::realtime::RealtimeSessionState;
use crate::utils::gateway::AppState;
use tensorzero_auth::ephemeral::{
    EPHEMERAL_TOKEN_PREFIX, EphemeralTokenError, EphemeralTokenValidator, RealtimeEphemeralAuth,
    is_ephemeral_token, token_fingerprint, token_storage_hash,
};
use tensorzero_auth::middleware::RequestApiKeyExtension;

/// Default token lifetime: 30 minutes.
const DEFAULT_TTL_SECONDS: u64 = 30 * 60;
/// OpenAI's client secrets accept 10 s .. 2 h.
const MIN_TTL_SECONDS: u64 = 10;
const MAX_TTL_SECONDS: u64 = 7200;

const TOKEN_RANDOM_LENGTH: usize = 48;
const VALKEY_KEY_PREFIX: &str = "tensorzero:realtime:ephemeral:";

/// The fields of an ephemeral token that persist across requests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredRealtimeToken {
    /// TensorZero model the token is bound to; must match `?model=`.
    pub model: String,
    /// The session the token was minted for. `model`, `instructions` and
    /// `tools` are locked; the browser may merge other fields on top.
    pub session: Value,
    /// Public ID of the API key that minted the token.
    pub issued_by_public_id: Option<String>,
    /// Unix seconds after which the token is rejected.
    pub expires_at: i64,
}

/// Issues and validates ephemeral Realtime tokens.
#[derive(Clone)]
pub struct RealtimeTokenStore {
    valkey_connection_info: ValkeyConnectionInfo,
    /// Used when Valkey is not configured. Entries carry their own expiry, which
    /// is checked on read.
    fallback: Arc<Cache<String, Arc<StoredRealtimeToken>>>,
}

impl std::fmt::Debug for RealtimeTokenStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeTokenStore")
            .field(
                "valkey",
                &self.valkey_connection_info.get_connection().is_some(),
            )
            .finish()
    }
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs() as i64)
        .unwrap_or(0)
}

/// Storage key is derived from the token's hash so the raw credential never
/// appears in Valkey keys, slowlogs or dumps.
fn valkey_key(token: &str) -> String {
    format!("{VALKEY_KEY_PREFIX}{}", token_storage_hash(token))
}

fn fresh_token() -> String {
    let mut rng = rand::rng();
    let random = Alphanumeric.sample_string(&mut rng, TOKEN_RANDOM_LENGTH);
    format!("{EPHEMERAL_TOKEN_PREFIX}{random}")
}

impl RealtimeTokenStore {
    pub fn new(valkey_connection_info: ValkeyConnectionInfo) -> Self {
        Self {
            valkey_connection_info,
            // Entries above the max lifetime are never valid; time_to_live keeps
            // expired tokens from crowding out live ones before expiry checks.
            fallback: Arc::new(
                Cache::builder()
                    .max_capacity(10_000)
                    .time_to_live(std::time::Duration::from_secs(MAX_TTL_SECONDS + 60))
                    .build(),
            ),
        }
    }

    /// Stores a token and returns its opaque value.
    pub async fn issue(&self, stored: StoredRealtimeToken) -> Result<String, String> {
        let token = fresh_token();
        // Valkey rejects SETEX with a non-positive TTL: clamp to 1 s.
        let ttl_seconds = (stored.expires_at - unix_now()).max(1) as u64;
        let key = valkey_key(&token);
        if let Some(connection) = self.valkey_connection_info.get_connection() {
            let payload = serde_json::to_string(&stored)
                .map_err(|error| format!("Failed to serialize ephemeral token: {error}"))?;
            let mut connection = connection.clone();
            let result = redis::cmd("SETEX")
                .arg(&key)
                .arg(ttl_seconds as i64)
                .arg(&payload)
                .query_async::<()>(&mut connection)
                .await;
            if let Err(error) = result {
                return Err(format!(
                    "Failed to store ephemeral token in Valkey: {error}"
                ));
            }
            return Ok(token);
        }
        self.fallback.insert(key, Arc::new(stored));
        Ok(token)
    }

    /// Returns the stored token unless it is missing or expired.
    pub async fn lookup(&self, token: &str) -> Result<Option<StoredRealtimeToken>, String> {
        if !is_ephemeral_token(token) {
            return Ok(None);
        }
        let key = valkey_key(token);
        let stored = if let Some(connection) = self.valkey_connection_info.get_connection() {
            let mut connection = connection.clone();
            let raw: Option<String> = redis::cmd("GET")
                .arg(&key)
                .query_async(&mut connection)
                .await
                .map_err(|error| format!("Failed to read ephemeral token from Valkey: {error}"))?;
            match raw {
                Some(raw) => serde_json::from_str::<StoredRealtimeToken>(&raw)
                    .map_err(|error| format!("Corrupt ephemeral token payload: {error}"))?,
                None => return Ok(None),
            }
        } else {
            match self.fallback.get(&key) {
                Some(stored) => (*stored).clone(),
                None => return Ok(None),
            }
        };
        if stored.expires_at <= unix_now() {
            // Drop the expired fallback entry so it does not take up capacity.
            self.fallback.invalidate(&key);
            return Ok(None);
        }
        Ok(Some(stored))
    }
}

impl EphemeralTokenValidator for RealtimeTokenStore {
    fn validate<'a>(
        &'a self,
        token: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<RealtimeEphemeralAuth, EphemeralTokenError>> + Send + 'a>>
    {
        Box::pin(async move {
            match self.lookup(token).await {
                Ok(Some(stored)) => Ok(RealtimeEphemeralAuth {
                    token_id: token_fingerprint(token),
                    session: stored.session,
                    model: stored.model,
                    issued_by_public_id: stored.issued_by_public_id,
                }),
                Ok(None) => Err(EphemeralTokenError::Invalid),
                Err(message) => Err(EphemeralTokenError::Unavailable(message)),
            }
        })
    }
}

// =============================================================================
// POST /v1/realtime/client_secrets
// =============================================================================

/// Body of `POST /v1/realtime/client_secrets`.
#[derive(Debug, Deserialize)]
struct ClientSecretsRequest {
    #[serde(default)]
    session: Option<Value>,
    #[serde(default)]
    expires_after: Option<ExpiresAfter>,
}

#[derive(Debug, Deserialize)]
struct ExpiresAfter {
    #[serde(default)]
    anchor: Option<String>,
    #[serde(default)]
    seconds: Option<u64>,
}

/// `POST /v1/realtime/client_secrets` (+ `/openai/v1/...`): exchanges the caller's
/// API key for a short-lived token bound to a Realtime session.
pub async fn client_secrets_handler(
    State(state): AppState,
    api_key_ext: Option<axum::Extension<RequestApiKeyExtension>>,
    Json(body): Json<Value>,
) -> Response {
    let body: ClientSecretsRequest = match serde_json::from_value(body) {
        Ok(body) => body,
        Err(error) => {
            return openai_error_with_param(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                &format!("Invalid request body: {error}"),
                None,
            );
        }
    };
    let Some(Value::Object(session)) = body.session else {
        return openai_error_with_param(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Missing required parameter: `session`",
            Some("session"),
        );
    };
    let Some(Value::String(model)) = session.get("model") else {
        return openai_error_with_param(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Missing required parameter: `session.model`",
            Some("session.model"),
        );
    };
    let model_name = match resolve_model(Some(&format!(
        "model={}",
        url::form_urlencoded::byte_serialize(model.as_bytes()).collect::<String>()
    ))) {
        Ok(model_name) => model_name,
        Err(message) => {
            return openai_error_with_param(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                &message,
                Some("session.model"),
            );
        }
    };
    let model_config = match state
        .config
        .models
        .get(&model_name, state.config.gateway.relay.as_ref())
        .await
    {
        Ok(Some(model)) => model,
        Ok(None) => {
            return openai_error_with_param(
                StatusCode::NOT_FOUND,
                "model_not_found",
                &format!("The model `{model_name}` does not exist"),
                Some("session.model"),
            );
        }
        Err(error) => {
            return openai_error_with_param(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                &format!("Invalid model name: {error}"),
                Some("session.model"),
            );
        }
    };
    if !model_config.supports_realtime() {
        return openai_error_with_param(
            StatusCode::BAD_REQUEST,
            "model_not_supported",
            &format!("The model `{model_name}` has no provider that supports realtime sessions"),
            Some("session.model"),
        );
    }

    // Validate the session exactly as `session.update` would, and use the merged
    // echo as the locked session: the browser only gets what this describes.
    let mut session_state = RealtimeSessionState::for_model(&model_name, &model_config);
    let outcome = session_state.handle_client_event(json!({
        "type": "session.update",
        "session": Value::Object(session),
    }));
    if let Some(error) = outcome.events.iter().find(|event| event["type"] == "error") {
        let message = error["error"]["message"]
            .as_str()
            .unwrap_or("Invalid session configuration");
        let code = error["error"]["code"].as_str().unwrap_or("invalid_request");
        let param = error["error"]["param"].as_str();
        return openai_error_with_param(StatusCode::BAD_REQUEST, code, message, param);
    }
    let mut session_json = match session_state.session_created_event()["session"].clone() {
        Value::Object(session_json) => session_json,
        _ => Map::new(),
    };

    let seconds = body
        .expires_after
        .as_ref()
        .and_then(|expires| expires.seconds)
        .unwrap_or(DEFAULT_TTL_SECONDS);
    if !(MIN_TTL_SECONDS..=MAX_TTL_SECONDS).contains(&seconds) {
        return openai_error_with_param(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            &format!(
                "`expires_after.seconds` must be between {MIN_TTL_SECONDS} and {MAX_TTL_SECONDS}"
            ),
            Some("expires_after.seconds"),
        );
    }
    if let Some(anchor) = body
        .expires_after
        .as_ref()
        .and_then(|expires| expires.anchor.as_deref())
        && anchor != "created_at"
    {
        return openai_error_with_param(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "`expires_after.anchor` must be `created_at`",
            Some("expires_after.anchor"),
        );
    }
    let expires_at = unix_now() + seconds as i64;
    session_json.insert("expires_at".to_string(), json!(expires_at));
    let session_value = Value::Object(session_json);

    let store = &state.realtime_token_store;
    let stored = StoredRealtimeToken {
        model: model_name.clone(),
        session: session_value.clone(),
        issued_by_public_id: api_key_ext
            .as_ref()
            .map(|ext| ext.0.api_key.get_public_id().to_string()),
        expires_at,
    };
    let token = match store.issue(stored).await {
        Ok(token) => token,
        Err(message) => {
            tracing::error!(%message, "Failed to issue a realtime ephemeral token");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": "Failed to issue an ephemeral token",
                        "type": "server_error",
                        "param": null,
                        "code": "server_error",
                    }
                })),
            )
                .into_response();
        }
    };
    (
        StatusCode::OK,
        Json(json!({
            "value": token,
            "expires_at": expires_at,
            "session": session_value,
        })),
    )
        .into_response()
}

/// Splits a stored token into the pieces the realtime handler needs, checking
/// that it is bound to `model_name`.
pub fn check_token_model(auth: &RealtimeEphemeralAuth, model_name: &str) -> Result<(), String> {
    if auth.model != model_name {
        return Err(format!(
            "The ephemeral token is bound to model `{}`, not `{model_name}`",
            auth.model
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;

    use super::*;

    fn store() -> RealtimeTokenStore {
        RealtimeTokenStore::new(ValkeyConnectionInfo::Disabled)
    }

    fn stored(ttl_seconds: i64) -> StoredRealtimeToken {
        StoredRealtimeToken {
            model: "gemini-live-1".to_string(),
            session: json!({"model": "gemini-live-1", "instructions": "Be terse."}),
            issued_by_public_id: Some("abc123".to_string()),
            expires_at: unix_now() + ttl_seconds,
        }
    }

    #[gtest]
    #[tokio::test]
    async fn tokens_round_trip_through_the_fallback_store() {
        let store = store();
        let token = store.issue(stored(60)).await.expect("issue should succeed");
        assert!(token.starts_with(EPHEMERAL_TOKEN_PREFIX));
        let found = store
            .lookup(&token)
            .await
            .expect("lookup should succeed")
            .expect("token should exist");
        expect_eq!(found.model, "gemini-live-1");
        expect_eq!(found.issued_by_public_id.as_deref(), Some("abc123"));
        assert!(store.lookup("ek_does-not-exist").await.unwrap().is_none());
        assert!(store.lookup("not-a-token").await.unwrap().is_none());
    }

    #[gtest]
    #[tokio::test]
    async fn expired_tokens_are_rejected() {
        let store = store();
        let token = store.issue(stored(-1)).await.expect("issue should succeed");
        assert!(store.lookup(&token).await.unwrap().is_none());
    }

    #[gtest]
    fn storage_keys_and_ids_never_contain_the_raw_token() {
        let token = "ek_super_secret_value";
        let key = valkey_key(token);
        assert!(!key.contains(token), "Valkey key leaked the token");
        assert!(key.starts_with(VALKEY_KEY_PREFIX));
        expect_eq!(
            key,
            format!("{VALKEY_KEY_PREFIX}{}", token_storage_hash(token))
        );

        let fingerprint = token_fingerprint(token);
        assert!(!fingerprint.contains(token));
        expect_eq!(fingerprint.len(), 16);
        // A token's debug output must not include the token-derived id.
        let auth = RealtimeEphemeralAuth {
            token_id: fingerprint.clone(),
            session: json!({}),
            model: "gemini-live-1".to_string(),
            issued_by_public_id: Some("key1".to_string()),
        };
        let debug = format!("{auth:?}");
        assert!(!debug.contains(&fingerprint), "Debug leaked the token id");
        assert!(!debug.contains(token));
    }

    #[gtest]
    #[tokio::test]
    async fn validator_reports_invalid_tokens() {
        let store = store();
        let error = EphemeralTokenValidator::validate(&store, "ek_missing")
            .await
            .expect_err("missing token should be invalid");
        assert!(matches!(error, EphemeralTokenError::Invalid));

        let token = store.issue(stored(60)).await.expect("issue should succeed");
        let auth = EphemeralTokenValidator::validate(&store, &token)
            .await
            .expect("token should validate");
        expect_eq!(auth.model, "gemini-live-1");
        expect_eq!(auth.api_key_public_id(), Some("abc123"));
        assert!(check_token_model(&auth, "gemini-live-1").is_ok());
        assert!(check_token_model(&auth, "other-model").is_err());
    }

    /// A tiny router with the auth middleware in front of a route that reports
    /// whether the ephemeral auth extension was attached.
    #[expect(clippy::disallowed_methods)]
    async fn spawn_auth_router(validator: Arc<dyn EphemeralTokenValidator>) -> String {
        use axum::Router;
        use axum::extract::Extension;
        use axum::middleware::from_fn_with_state;
        use axum::routing::get;
        use tensorzero_auth::ephemeral::RequestRealtimeEphemeralAuth;
        use tensorzero_auth::middleware::TensorzeroAuthMiddlewareStateInner;

        async fn realtime_probe(
            Extension(auth): Extension<RequestRealtimeEphemeralAuth>,
        ) -> String {
            auth.0.token_id
        }
        let state = tensorzero_auth::middleware::TensorzeroAuthMiddlewareState::new(
            TensorzeroAuthMiddlewareStateInner {
                unauthenticated_routes: &[],
                auth_cache: None,
                pool: None,
                error_json: false,
                base_path: None,
                auth_header: None,
                ephemeral_token_validator: Some(
                    tensorzero_auth::ephemeral::SharedEphemeralTokenValidator::new(validator),
                ),
            },
        );
        let router = Router::new()
            .route("/v1/realtime", get(realtime_probe))
            .layer(from_fn_with_state(
                state,
                tensorzero_auth::middleware::tensorzero_auth_middleware,
            ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        format!("http://{addr}")
    }

    #[gtest]
    #[tokio::test]
    async fn middleware_accepts_the_token_subprotocol_and_rejects_bad_tokens() {
        let store = Arc::new(store());
        let token = store.issue(stored(60)).await.expect("issue should succeed");
        let base = spawn_auth_router(store).await;
        let client = reqwest::Client::new();

        // The WebSocket subprotocol carries the token.
        let response = client
            .get(format!("{base}/v1/realtime"))
            .header(
                "sec-websocket-protocol",
                format!("realtime, openai-insecure-api-key.{token}"),
            )
            .send()
            .await
            .expect("request");
        expect_eq!(response.status(), reqwest::StatusCode::OK);
        // The handler sees a token fingerprint, never the token itself.
        expect_eq!(
            response.text().await.expect("body"),
            tensorzero_auth::ephemeral::token_fingerprint(&token)
        );

        // `Authorization: Bearer ek_...` works too.
        let response = client
            .get(format!("{base}/v1/realtime"))
            .header("authorization", format!("Bearer {token}"))
            .send()
            .await
            .expect("request");
        expect_eq!(response.status(), reqwest::StatusCode::OK);

        // Unknown / missing tokens are rejected.
        let response = client
            .get(format!("{base}/v1/realtime"))
            .header(
                "sec-websocket-protocol",
                "openai-insecure-api-key.ek_unknown",
            )
            .send()
            .await
            .expect("request");
        expect_eq!(response.status(), reqwest::StatusCode::UNAUTHORIZED);
        let response = client
            .get(format!("{base}/v1/realtime"))
            .send()
            .await
            .expect("request");
        expect_eq!(response.status(), reqwest::StatusCode::UNAUTHORIZED);
    }

    struct UnavailableStore;

    impl EphemeralTokenValidator for UnavailableStore {
        fn validate<'a>(
            &'a self,
            _token: &'a str,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = std::result::Result<RealtimeEphemeralAuth, EphemeralTokenError>,
                    > + Send
                    + 'a,
            >,
        > {
            Box::pin(async {
                Err(EphemeralTokenError::Unavailable(
                    "redis://internal-host:6379 connection refused".to_string(),
                ))
            })
        }
    }

    #[gtest]
    #[tokio::test]
    async fn middleware_reports_store_failures_as_503_without_leaking_details() {
        let base = spawn_auth_router(Arc::new(UnavailableStore)).await;
        let response = reqwest::Client::new()
            .get(format!("{base}/v1/realtime"))
            .header("sec-websocket-protocol", "openai-insecure-api-key.ek_any")
            .send()
            .await
            .expect("request");
        expect_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let body = response.text().await.expect("body");
        assert!(
            !body.contains("internal-host"),
            "leaked store detail: {body}"
        );
        assert!(!body.contains("redis"), "leaked store detail: {body}");
    }
}
