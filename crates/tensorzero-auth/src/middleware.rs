// Modified by Delta-AI under Apache 2.0
use std::sync::Arc;

use axum::{
    Json,
    extract::{MatchedPath, Request, State},
    http::{self, HeaderName, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use chrono::Utc;
use moka::sync::Cache;
use serde_json::{Value, json};
use tracing::{Instrument, field::Empty};

use crate::{
    ephemeral::{
        RealtimeEphemeralAuth, RequestRealtimeEphemeralAuth, SharedEphemeralTokenValidator,
        token_from_bearer, token_from_protocols,
    },
    key::{TensorZeroApiKey, TensorZeroAuthError},
    postgres::{AuthResult, KeyInfo},
};

/// Builds an error response body in either TensorZero or OpenAI format.
///
/// When `openai_format` is true, returns `{"error": {"message": "..."}}`.
/// When `openai_format` is false, returns `{"error": "..."}`.
///
/// If `error_json` is provided, includes structured error details.
fn build_error_response_body(
    message: &str,
    openai_format: bool,
    error_json: Option<Value>,
) -> Value {
    let mut body = if openai_format {
        json!({"error": {"message": message}})
    } else {
        json!({"error": message})
    };
    if let Some(error_json) = error_json {
        if openai_format {
            body["error"]["error_json"] = error_json.clone(); // DEPRECATED (#5821 / 2026.4+)
            body["error"]["tensorzero_error_json"] = error_json;
        } else {
            body["error_json"] = error_json;
        }
    }
    body
}

fn is_openai_compatible_route(matched_path: Option<&MatchedPath>, base_path: Option<&str>) -> bool {
    matched_path.is_some_and(|p| {
        let path = p.as_str();
        match base_path {
            Some(base) => {
                path.starts_with(&format!("{base}/openai/v1"))
                    || path.starts_with(&format!("{base}/v1"))
                    || path.starts_with(&format!("{base}/anthropic/v1"))
            }
            None => {
                path.starts_with("/openai/v1")
                    || path.starts_with("/v1")
                    || path.starts_with("/anthropic/v1")
            }
        }
    })
}

#[derive(Clone)]
pub struct TensorzeroAuthMiddlewareState(Arc<TensorzeroAuthMiddlewareStateInner>);

impl TensorzeroAuthMiddlewareState {
    pub fn new(inner: TensorzeroAuthMiddlewareStateInner) -> Self {
        Self(Arc::new(inner))
    }
}

pub struct TensorzeroAuthMiddlewareStateInner {
    /// Routes that should not require authentication
    /// We apply authentication to all routes *except* these ones, to make it difficult
    /// to accidentally skip running authentication on a route, especially if we later refactor
    /// how we build up our router.
    pub unauthenticated_routes: &'static [&'static str],
    pub auth_cache: Option<Cache<String, AuthResult>>,
    pub pool: Option<sqlx::PgPool>,
    pub error_json: bool,
    /// Optional base path prefix for all routes (e.g., "/custom/prefix")
    pub base_path: Option<String>,
    /// Header to read the API key from. Defaults to `Authorization` when `None`.
    /// The value must be prefixed with `Bearer ` if the header is `Authorization`
    /// or `Proxy-Authorization`.
    pub auth_header: Option<HeaderName>,
    /// Validator for ephemeral Realtime tokens (`ek_...`) presented by browsers
    /// on the realtime WebSocket routes. `None` rejects them (no store to check).
    pub ephemeral_token_validator: Option<SharedEphemeralTokenValidator>,
}

/// Real-time WebSocket routes that accept an ephemeral token instead of an API key.
fn is_realtime_route(matched_path: Option<&str>, base_path: Option<&str>) -> bool {
    let Some(path) = matched_path else {
        return false;
    };
    let path = match base_path {
        Some(base) => match path.strip_prefix(base) {
            Some(rest) => rest,
            None => return false,
        },
        None => path,
    };
    matches!(path, "/openai/v1/realtime" | "/v1/realtime")
}

/// Reads an ephemeral token from the WebSocket subprotocol
/// (`openai-insecure-api-key.<token>`) or an `Authorization: Bearer ek_...` header.
/// Only considered when no standard API key header is present: a request that
/// carries an API key always authenticates with it.
fn extract_ephemeral_token<'a>(
    headers: &'a http::HeaderMap,
    auth_header: Option<&HeaderName>,
) -> Option<&'a str> {
    let standard_header = auth_header.unwrap_or(&http::header::AUTHORIZATION);
    if let Some(value) = headers.get(standard_header) {
        // A standard credential always takes precedence over subprotocols; only a
        // Bearer `ek_` token is ephemeral.
        if standard_header == http::header::AUTHORIZATION
            || standard_header == http::header::PROXY_AUTHORIZATION
        {
            return value.to_str().ok().and_then(token_from_bearer);
        }
        return None;
    }
    // `extract_raw_api_key` falls back to `x-api-key` when no header is configured;
    // that is a standard API key too.
    if auth_header.is_none() && headers.contains_key("x-api-key") {
        return None;
    }
    // `Sec-WebSocket-Protocol` may be split over several header lines.
    for value in headers.get_all(http::header::SEC_WEBSOCKET_PROTOCOL) {
        if let Ok(protocols) = value.to_str()
            && let Some(token) = token_from_protocols(protocols)
        {
            return Some(token);
        }
    }
    None
}

#[axum::debug_middleware]
pub async fn tensorzero_auth_middleware(
    State(state): State<TensorzeroAuthMiddlewareState>,
    mut request: Request,
    next: Next,
) -> Response {
    let state = &*state.0;
    let matched_path = request.extensions().get::<MatchedPath>().cloned();
    let route = matched_path.as_ref().map(MatchedPath::as_str);
    if let Some(route) = route
        && state.unauthenticated_routes.contains(&route)
    {
        return next.run(request).await;
    }
    // Browsers present an ephemeral token (minted by `POST /v1/realtime/client_secrets`)
    // on the realtime WebSocket routes instead of an API key.
    if is_realtime_route(route, state.base_path.as_deref())
        && let Some(token) = extract_ephemeral_token(request.headers(), state.auth_header.as_ref())
    {
        return match validate_ephemeral_token(state, token).await {
            Ok(auth) => {
                request
                    .extensions_mut()
                    .insert(RequestRealtimeEphemeralAuth(auth));
                next.run(request).await
            }
            Err(ephemeral_error) => {
                // The store may report internal connection details: log them here
                // and give the browser only a generic message.
                let (status, message) = match &ephemeral_error {
                    crate::ephemeral::EphemeralTokenError::Invalid => (
                        StatusCode::UNAUTHORIZED,
                        "TensorZero authentication error: The provided ephemeral token is invalid or expired".to_string(),
                    ),
                    crate::ephemeral::EphemeralTokenError::Unavailable(detail) => {
                        tracing::error!(%detail, "Ephemeral token validation failed");
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            "TensorZero authentication error: ephemeral token validation is temporarily unavailable".to_string(),
                        )
                    }
                };
                let body = build_error_response_body(&message, true, None);
                (status, Json(body)).into_response()
            }
        };
    }
    let headers = request.headers();

    let auth_span = tracing::info_span!(
        "tensorzero_auth",
        otel.name = "tensorzero_auth",
        key.public_id = Empty,
        key.organization = Empty,
        key.workspace = Empty,
    );
    // This block holds all of the actual authentication logic.
    // We use `.instrument` on this future, so that we don't include the '.next.run(request)' inside
    // of our `tensorzero_auth` OpenTelemetry span.
    let do_auth = async {
        let raw_api_key = extract_raw_api_key(headers, state.auth_header.as_ref())?;
        let parsed_key = if TensorZeroApiKey::is_synapse_key(raw_api_key) {
            TensorZeroApiKey::from_synapse_plaintext(raw_api_key)
        } else {
            TensorZeroApiKey::parse(raw_api_key)?
        };

        // Record the public ID immediately, in case we fail to look up the key in the database/cache
        let span = tracing::Span::current();
        span.record("key.public_id", parsed_key.get_public_id());

        let Some(pool) = &state.pool else {
            return Err(TensorZeroAuthError::Middleware {
                message: "Postgres connection is disabled".to_string(),
                key_info: None,
            });
        };

        // Check cache first if available
        if let Some(cache) = &state.auth_cache {
            let cache_key = parsed_key.cache_key();
            if let Some(cached_result) = cache.get(&cache_key) {
                return match cached_result {
                    AuthResult::Success(key_info) => {
                        // The cache entry may have been stored before the key expired,
                        // so we re-check expiration here.
                        if let Some(expires_at) = key_info.expires_at
                            && expires_at <= Utc::now()
                        {
                            return Err(TensorZeroAuthError::Middleware {
                                message: format!("API key expired at: {expires_at}"),
                                key_info: Some(Box::new(key_info)),
                            });
                        }
                        let key_info = if TensorZeroApiKey::is_synapse_key(raw_api_key) {
                            crate::postgres::align_synapse_key_public_id(
                                parsed_key.get_public_id(),
                                key_info,
                                pool,
                            )
                            .await?
                        } else {
                            key_info
                        };
                        Ok((parsed_key, key_info))
                    }
                    AuthResult::Disabled(disabled_at, key_info) => {
                        Err(TensorZeroAuthError::Middleware {
                            message: format!("API key was disabled at: {disabled_at}"),
                            key_info: Some(Box::new(key_info)),
                        })
                    }
                    AuthResult::Expired(expired_at, key_info) => {
                        Err(TensorZeroAuthError::Middleware {
                            message: format!("API key expired at: {expired_at}"),
                            key_info: Some(Box::new(key_info)),
                        })
                    }
                    AuthResult::MissingKey => Err(TensorZeroAuthError::Middleware {
                        message: "Provided API key does not exist in the database".to_string(),
                        key_info: None,
                    }),
                };
            }
        }

        // Cache miss or no cache - query database
        let postgres_key = if TensorZeroApiKey::is_synapse_key(raw_api_key) {
            crate::postgres::check_synapse_key(raw_api_key, pool).await?
        } else {
            crate::postgres::check_key(&parsed_key, pool).await?
        };

        // Store result in cache if available
        if let Some(cache) = &state.auth_cache {
            let cache_key = parsed_key.cache_key();
            cache.insert(cache_key, postgres_key.clone());
        }

        match postgres_key {
            AuthResult::Success(key_info) => Ok((parsed_key, key_info)),
            AuthResult::Disabled(disabled_at, key_info) => Err(TensorZeroAuthError::Middleware {
                message: format!("API key was disabled at: {disabled_at}"),
                key_info: Some(Box::new(key_info)),
            }),
            AuthResult::Expired(expired_at, key_info) => Err(TensorZeroAuthError::Middleware {
                message: format!("API key expired at: {expired_at}"),
                key_info: Some(Box::new(key_info)),
            }),
            AuthResult::MissingKey => Err(TensorZeroAuthError::Middleware {
                message: "Provided API key does not exist in the database".to_string(),
                key_info: None,
            }),
        }
    }
    .instrument(auth_span.clone());

    match do_auth.await {
        Ok((parsed_key, key_info)) => {
            auth_span.record("key.organization", &key_info.organization);
            auth_span.record("key.workspace", &key_info.workspace);
            request.extensions_mut().insert(RequestApiKeyExtension {
                api_key: Arc::new(parsed_key),
                key_info: key_info.clone(),
            });
            next.run(request).await
        }
        Err(e) => {
            if let TensorZeroAuthError::Middleware {
                key_info: Some(key_info),
                ..
            } = &e
            {
                auth_span.record("key.organization", &key_info.organization);
                auth_span.record("key.workspace", &key_info.workspace);
            }
            let message = format!("TensorZero authentication error: {e}");
            let matched_path = request.extensions().get::<MatchedPath>();
            let is_openai_format =
                is_openai_compatible_route(matched_path, state.base_path.as_deref());
            let error_json = state.error_json.then(|| json!(e.to_string()));
            let body = build_error_response_body(&message, is_openai_format, error_json);
            let mut response = (StatusCode::UNAUTHORIZED, Json(body)).into_response();
            // Attach the error to the response, so that we can set a nice message in our
            // `apply_otel_http_trace_layer` middleware
            response.extensions_mut().insert(e);
            response
        }
    }
}

async fn validate_ephemeral_token(
    state: &TensorzeroAuthMiddlewareStateInner,
    token: &str,
) -> Result<RealtimeEphemeralAuth, crate::ephemeral::EphemeralTokenError> {
    let Some(validator) = &state.ephemeral_token_validator else {
        return Err(crate::ephemeral::EphemeralTokenError::Invalid);
    };
    validator.0.validate(token).await
}

/// Reads the API key from the configured request header.
/// When `auth_header` is `None` or `Authorization`, the value must start with `Bearer `
/// and the prefix is stripped. For any other header, the raw value is returned as-is.
fn extract_raw_api_key<'a>(
    headers: &'a http::HeaderMap,
    auth_header: Option<&HeaderName>,
) -> Result<&'a str, TensorZeroAuthError> {
    let header_name = auth_header.unwrap_or(&http::header::AUTHORIZATION);
    if let Some(auth_header_value) = headers.get(header_name) {
        let auth_header_value =
            auth_header_value
                .to_str()
                .map_err(|e| TensorZeroAuthError::Middleware {
                    message: format!("Invalid {header_name} header: {e}"),
                    key_info: None,
                })?;
        if header_name == http::header::AUTHORIZATION
            || header_name == http::header::PROXY_AUTHORIZATION
        {
            return auth_header_value.strip_prefix("Bearer ").ok_or_else(|| {
                TensorZeroAuthError::Middleware {
                    message: format!("{header_name} header must start with 'Bearer '"),
                    key_info: None,
                }
            });
        }
        return Ok(auth_header_value);
    }
    if auth_header.is_none()
        && let Some(api_key) = headers.get("x-api-key")
    {
        return api_key
            .to_str()
            .map_err(|e| TensorZeroAuthError::Middleware {
                message: format!("Invalid x-api-key header: {e}"),
                key_info: None,
            });
    }
    Err(TensorZeroAuthError::Middleware {
        message: format!("{header_name} header is required"),
        key_info: None,
    })
}

// Our auth middleware stores this in the request extensions when auth is enabled,
// *and* the API key is valid.
// This is used to get access to the API key (e.g. for rate-limiting), *not* to require that a route is authenticated -
// the `auth` middleware itself rejects requests without API keys
#[derive(Debug, Clone)]
pub struct RequestApiKeyExtension {
    pub api_key: Arc<TensorZeroApiKey>,
    pub key_info: KeyInfo,
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;
    use http::{HeaderMap, HeaderValue};

    fn headers_with(name: HeaderName, value: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(name, HeaderValue::from_str(value).unwrap());
        h
    }

    #[gtest]
    fn extracts_authorization_header_by_default() {
        let headers = headers_with(http::header::AUTHORIZATION, "Bearer my-key");
        let result = extract_raw_api_key(&headers, None).expect("should succeed");
        assert_that!(result, eq("my-key"));
    }

    #[gtest]
    fn missing_default_header_errors_with_authorization_name() {
        let headers = HeaderMap::new();
        let err = extract_raw_api_key(&headers, None).expect_err("should fail");
        let message = err.to_string();
        assert_that!(message, contains_substring("authorization"));
    }

    #[gtest]
    fn default_header_without_bearer_prefix_errors() {
        let headers = headers_with(http::header::AUTHORIZATION, "my-key");
        let err = extract_raw_api_key(&headers, None).expect_err("should fail");
        assert_that!(err.to_string(), contains_substring("Bearer"));
    }

    #[gtest]
    fn explicit_authorization_header_still_requires_bearer_prefix() {
        let headers = headers_with(http::header::AUTHORIZATION, "my-key");
        let err = extract_raw_api_key(&headers, Some(&http::header::AUTHORIZATION))
            .expect_err("should fail");
        assert_that!(err.to_string(), contains_substring("Bearer"));
    }

    #[gtest]
    fn custom_header_returns_raw_value_without_bearer_prefix() {
        let custom = HeaderName::from_static("x-api-key");
        let headers = headers_with(custom.clone(), "my-key");
        let result = extract_raw_api_key(&headers, Some(&custom)).expect("should succeed");
        assert_that!(result, eq("my-key"));
    }

    #[gtest]
    fn custom_header_does_not_strip_bearer_prefix() {
        let custom = HeaderName::from_static("x-api-key");
        let headers = headers_with(custom.clone(), "Bearer my-key");
        let result = extract_raw_api_key(&headers, Some(&custom)).expect("should succeed");
        assert_that!(result, eq("Bearer my-key"));
    }

    #[gtest]
    fn missing_custom_header_errors_with_custom_name() {
        let custom = HeaderName::from_static("x-api-key");
        let headers = HeaderMap::new();
        let err = extract_raw_api_key(&headers, Some(&custom)).expect_err("should fail");
        assert_that!(err.to_string(), contains_substring("x-api-key"));
    }

    #[gtest]
    fn default_auth_falls_back_to_x_api_key() {
        let headers = headers_with(HeaderName::from_static("x-api-key"), "sk-syn-v1-key");
        let result = extract_raw_api_key(&headers, None).expect("should succeed");
        assert_that!(result, eq("sk-syn-v1-key"));
    }

    #[gtest]
    fn ephemeral_tokens_come_from_the_subprotocol_or_a_bearer_ek_header() {
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("realtime, openai-insecure-api-key.ek_abc"),
        );
        expect_eq!(extract_ephemeral_token(&headers, None), Some("ek_abc"));

        let mut headers = HeaderMap::new();
        headers.append(
            http::header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("realtime"),
        );
        headers.append(
            http::header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("openai-insecure-api-key.ek_split"),
        );
        expect_eq!(extract_ephemeral_token(&headers, None), Some("ek_split"));

        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::AUTHORIZATION,
            HeaderValue::from_static("Bearer ek_bearer"),
        );
        expect_eq!(extract_ephemeral_token(&headers, None), Some("ek_bearer"));
    }

    #[gtest]
    fn a_standard_api_key_takes_precedence_over_ephemeral_credentials() {
        // A request carrying an API key must not be diverted to the ephemeral path.
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::AUTHORIZATION,
            HeaderValue::from_static(
                "Bearer sk-t0-aaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
        );
        headers.insert(
            http::header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("openai-insecure-api-key.ek_abc"),
        );
        expect_eq!(extract_ephemeral_token(&headers, None), None);

        // Subprotocol values that are not `ek_` tokens are ignored.
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("openai-insecure-api-key.sk-t0-not-ephemeral"),
        );
        expect_eq!(extract_ephemeral_token(&headers, None), None);

        // The `x-api-key` fallback is a standard credential too.
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-api-key"),
            HeaderValue::from_static("sk-syn-v1-key"),
        );
        headers.insert(
            http::header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("openai-insecure-api-key.ek_abc"),
        );
        expect_eq!(extract_ephemeral_token(&headers, None), None);
    }

    #[gtest]
    fn realtime_route_matching_handles_base_paths() {
        assert!(is_realtime_route(Some("/v1/realtime"), None));
        assert!(is_realtime_route(Some("/openai/v1/realtime"), None));
        assert!(!is_realtime_route(
            Some("/v1/realtime/client_secrets"),
            None
        ));
        assert!(!is_realtime_route(Some("/v1/inference"), None));
        assert!(is_realtime_route(Some("/api/v1/realtime"), Some("/api")));
        assert!(!is_realtime_route(Some("/other/v1/realtime"), Some("/api")));
    }
}
