// Modified by Delta-AI under Apache 2.0
//! Ephemeral ("client secret") tokens for browser Realtime sessions.
//!
//! Browsers cannot keep a TensorZero API key: a server-side caller exchanges its
//! key for a short-lived opaque token with `POST /v1/realtime/client_secrets`
//! and the browser presents it on the WebSocket instead. The token carries the
//! session it was minted for, so the browser cannot widen the session it holds.
//!
//! Validation is pluggable ([`EphemeralTokenValidator`]) because the storage
//! (Valkey, with an in-process fallback) lives outside this crate and depends on
//! the gateway's database setup.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::Value;

/// Prefix of ephemeral Realtime tokens, mirroring OpenAI's client secret ids.
pub const EPHEMERAL_TOKEN_PREFIX: &str = "ek_";

/// The WebSocket subprotocol OpenAI clients use to present a client secret:
/// `openai-insecure-api-key.<token>`. Also accepted as a bare
/// `Sec-WebSocket-Protocol` value is `realtime` itself (`WebSocketUpgrade::protocols`).
pub const EPHEMERAL_TOKEN_PROTOCOL_PREFIX: &str = "openai-insecure-api-key.";

/// A validated ephemeral Realtime token.
#[derive(Clone)]
pub struct RealtimeEphemeralAuth {
    /// Short non-reversible id for logs and metrics: a prefix of the token's
    /// SHA-256, never the token itself.
    pub token_id: String,
    /// The session the token was minted for, exactly as submitted to
    /// `client_secrets`. Locked: the browser may merge other fields but cannot
    /// override `model`, `instructions` or `tools`.
    pub session: Value,
    /// The model the token is bound to. It must match the WebSocket `?model=`.
    pub model: String,
    /// Public ID of the API key that minted the token; the realtime rows are
    /// tagged with it, as they are for requests authenticated with the key itself.
    pub issued_by_public_id: Option<String>,
}

/// Debug output deliberately omits the token-derived id: the token is a live
/// credential for its lifetime and must not end up in logs.
impl std::fmt::Debug for RealtimeEphemeralAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeEphemeralAuth")
            .field("model", &self.model)
            .field("issued_by_public_id", &self.issued_by_public_id)
            .finish_non_exhaustive()
    }
}

/// `token_id` from a token: the first 16 hex chars of its SHA-256. Non-reversible,
/// but enough to correlate logs for one token.
pub fn token_fingerprint(token: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = hex::encode(Sha256::digest(token.as_bytes()));
    digest[..16].to_string()
}

/// SHA-256 of a token, used as the storage key so the raw credential never lands
/// in Valkey keys, slowlogs or dumps.
pub fn token_storage_hash(token: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(token.as_bytes()))
}

impl RealtimeEphemeralAuth {
    /// Public ID of the key that minted the token, for inference tags.
    pub fn api_key_public_id(&self) -> Option<&str> {
        self.issued_by_public_id.as_deref()
    }

    /// The locked session fields, as `(field, value)`.
    pub fn locked_fields(&self) -> impl Iterator<Item = (&'static str, &Value)> {
        ["model", "instructions", "tools"]
            .into_iter()
            .filter_map(|field| self.session.get(field).map(|value| (field, value)))
    }
}

/// Error returned when a presented ephemeral token is not valid.
#[derive(Debug, Clone)]
pub enum EphemeralTokenError {
    /// The token does not exist, has expired, or was never issued.
    Invalid,
    /// The token store could not be reached.
    Unavailable(String),
}

impl std::fmt::Display for EphemeralTokenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid => write!(f, "The provided ephemeral token is invalid or expired"),
            Self::Unavailable(message) => write!(f, "Ephemeral token validation failed: {message}"),
        }
    }
}

impl std::error::Error for EphemeralTokenError {}

/// Looks up and validates an ephemeral Realtime token.
///
/// Implemented by the gateway (backed by Valkey and an in-process fallback) and
/// injected into the auth middleware; this crate never talks to the store.
pub trait EphemeralTokenValidator: Send + Sync {
    fn validate<'a>(
        &'a self,
        token: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<RealtimeEphemeralAuth, EphemeralTokenError>> + Send + 'a>>;
}

/// Newtype so the validator can be held as a trait object inside the (Clone)
/// auth middleware state.
#[derive(Clone)]
pub struct SharedEphemeralTokenValidator(pub Arc<dyn EphemeralTokenValidator>);

impl SharedEphemeralTokenValidator {
    pub fn new(validator: Arc<dyn EphemeralTokenValidator>) -> Self {
        Self(validator)
    }
}

/// Inserted into request extensions when a connection authenticated with an
/// ephemeral token instead of a standard API key.
#[derive(Debug, Clone)]
pub struct RequestRealtimeEphemeralAuth(pub RealtimeEphemeralAuth);

/// Extracts the ephemeral token from an `openai-insecure-api-key.<token>`
/// WebSocket subprotocol. Only `ek_`-prefixed values are ephemeral tokens; any
/// other value is ignored so the normal API key path handles the request.
pub fn token_from_protocols(protocols: &str) -> Option<&str> {
    protocols
        .split(',')
        .map(str::trim)
        .find_map(|protocol| protocol.strip_prefix(EPHEMERAL_TOKEN_PROTOCOL_PREFIX))
        .filter(|token| is_ephemeral_token(token))
}

/// Extracts an ephemeral token from `Authorization: Bearer ek_...`.
pub fn token_from_bearer(header: &str) -> Option<&str> {
    header
        .strip_prefix("Bearer ")
        .map(str::trim)
        .filter(|token| token.starts_with(EPHEMERAL_TOKEN_PREFIX))
}

/// Whether `token` looks like an ephemeral token (regardless of whether it is
/// valid).
pub fn is_ephemeral_token(token: &str) -> bool {
    token.starts_with(EPHEMERAL_TOKEN_PREFIX)
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;

    use super::*;

    #[gtest]
    fn token_from_protocols_finds_the_api_key_protocol() {
        expect_eq!(
            token_from_protocols("realtime, openai-insecure-api-key.ek_abc"),
            Some("ek_abc")
        );
        expect_eq!(
            token_from_protocols("openai-insecure-api-key.ek_abc"),
            Some("ek_abc")
        );
        expect_eq!(token_from_protocols("realtime"), None);
        expect_eq!(token_from_protocols("openai-insecure-api-key."), None);
        expect_eq!(token_from_protocols(""), None);
    }

    #[gtest]
    fn token_from_bearer_requires_the_ephemeral_prefix() {
        expect_eq!(token_from_bearer("Bearer ek_abc"), Some("ek_abc"));
        expect_eq!(token_from_bearer("Bearer sk-t0-abc"), None);
        expect_eq!(token_from_bearer("ek_abc"), None);
        expect_eq!(token_from_bearer("Bearer "), None);
    }

    #[gtest]
    fn ephemeral_tokens_are_recognized_by_prefix() {
        assert!(is_ephemeral_token("ek_abc"));
        assert!(!is_ephemeral_token("sk-t0-abc"));
        assert!(!is_ephemeral_token(""));
    }
}
