// Modified by Delta-AI under Apache 2.0
//! OpenAI Realtime API endpoint: `GET /v1/realtime?model=...`.
//!
//! Also served at `/openai/v1/realtime`. The WebSocket speaks the OpenAI Realtime
//! protocol; `types::realtime` translates between those events and the
//! provider-neutral realtime messages, and this module owns the sockets.
//!
//! The provider session opens lazily, on the first client event that needs it,
//! so the client can `session.update` before anything upstream exists. Every
//! finished response is stored as one model inference and one chat inference;
//! the episode is the WebSocket connection.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Extension;
use axum::Json;
use axum::extract::FromRequestParts;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use futures::{SinkExt, StreamExt};
use metrics::{counter, gauge};
use serde_json::Value;
use tokio::time::{MissedTickBehavior, interval};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing_futures::Instrument;
use url::form_urlencoded;
use uuid::Uuid;

use crate::cache::{CacheManager, CacheOptions};
use crate::config::Config;
use crate::cost::{CostConfig, ResponseMode, apply_computed_cost};
use crate::db::clickhouse::ClickHouseConnectionInfo;
use crate::db::delegating_connection::{DelegatingDatabaseConnection, PrimaryDatastore};
use crate::db::inferences::InferenceQueries;
use crate::db::model_inferences::ModelInferenceQueries;
use crate::db::postgres::PostgresConnectionInfo;
use crate::endpoints::inference::{InferenceClients, InferenceParams};
use crate::endpoints::openai_compatible::realtime_tokens::check_token_model;
use crate::endpoints::openai_compatible::types::realtime::{
    REALTIME_ENDPOINT_TAG, RealtimeSessionState, RealtimeTurnRecord, realtime_error_event,
};
use crate::error::{Error, ErrorDetails};
use crate::http::TensorzeroHttpClient;
use crate::inference::types::{
    ChatInferenceDatabaseInsert, ContentBlock, ContentBlockChatOutput, ContentBlockOutput, Latency,
    ModelInferenceResponseWithMetadata, RequestMessage, RequestMessagesOrBatch, StoredInput,
    StoredInputMessage, StoredInputMessageContent, StoredModelInference, System, Text, Usage,
};
use crate::model::RealtimeModelResponse;
use crate::observability::internal_metrics::TENSORZERO_INFERENCES_TOTAL;
use crate::observability_tags::{
    API_KEY_PUBLIC_ID_TAG, STATUS_CODE_TAG, apply_usage_observability_tags,
};
use crate::rate_limiting::{RateLimitingManager, ScopeInfo};
use crate::utils::gateway::AppState;
use tensorzero_auth::ephemeral::{
    EPHEMERAL_TOKEN_PROTOCOL_PREFIX, EphemeralTokenError, EphemeralTokenValidator,
    RealtimeEphemeralAuth, RequestRealtimeEphemeralAuth,
};
use tensorzero_auth::middleware::RequestApiKeyExtension;
use tensorzero_inference_types::realtime::{
    RealtimeClientMessage, RealtimeProviderEvent, RealtimeProviderEventStream,
    RealtimeSessionConfig,
};
use tensorzero_types::inference_params::InferenceCredentials;
use tensorzero_types::{FinishReason, InferenceResponseToolCall, Role, ToolCall};

const REALTIME_ENDPOINT: &str = "realtime";
/// Keeps proxies from idling out a quiet session.
const CLIENT_PING_INTERVAL: Duration = Duration::from_secs(20);
/// A base64 image or a long tool result must fit.
const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;
/// How long a close frame may wait for the client before the socket is dropped.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(2);
/// Client messages held while the provider session is still connecting.
const MAX_BACKLOG_MESSAGES: usize = 512;

/// Everything a live session needs, cloned out of `AppStateData` at upgrade.
#[derive(Clone)]
struct RealtimeContext {
    config: Arc<Config>,
    http_client: TensorzeroHttpClient,
    clickhouse_connection_info: ClickHouseConnectionInfo,
    postgres_connection_info: PostgresConnectionInfo,
    cache_manager: CacheManager,
    deferred_tasks: TaskTracker,
    rate_limiting_manager: Arc<RateLimitingManager>,
    primary_datastore: PrimaryDatastore,
    shutdown_token: CancellationToken,
    api_key_ext: Option<Extension<RequestApiKeyExtension>>,
    /// Set when the browser authenticated with an ephemeral token instead of an
    /// API key; the token's issuer is tagged as the API key.
    ephemeral_auth: Option<RealtimeEphemeralAuth>,
    model_name: Arc<str>,
    /// One episode per WebSocket connection.
    episode_id: Uuid,
}

impl RealtimeContext {
    /// The API key public ID to tag rows with: the request's own key, or the key
    /// that minted the ephemeral token this connection authenticated with.
    fn api_key_public_id(&self) -> Option<String> {
        self.api_key_ext
            .as_ref()
            .map(|ext| ext.0.api_key.get_public_id().to_string())
            .or_else(|| {
                self.ephemeral_auth
                    .as_ref()
                    .and_then(|auth| auth.issued_by_public_id.clone())
            })
    }
}

/// A handler for the OpenAI Realtime endpoint. The model is resolved before the
/// upgrade is extracted, so a bad `model` gets an HTTP error instead of a
/// WebSocket rejection.
#[tracing::instrument(name = "realtime_handler", skip_all, fields(model_name = tracing::field::Empty))]
pub async fn realtime_handler(
    State(state): AppState,
    api_key_ext: Option<Extension<RequestApiKeyExtension>>,
    request: Request,
) -> Response {
    let (mut parts, _body) = request.into_parts();
    let query = parts.uri.query().map(str::to_owned);
    let model_name = match resolve_model(query.as_deref()) {
        Ok(model_name) => model_name,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request", &message);
        }
    };
    let model = match state
        .config
        .models
        .get(&model_name, state.config.gateway.relay.as_ref())
        .await
    {
        Ok(model) => model,
        Err(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "model_not_found",
                &format!("Invalid model name: {error}"),
            );
        }
    };
    let Some(model) = model else {
        return openai_error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            &format!("The model `{model_name}` does not exist"),
        );
    };
    if !model.supports_realtime() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "model_not_supported",
            &format!("The model `{model_name}` has no provider that supports realtime sessions"),
        );
    }
    // The auth middleware validates ephemeral tokens when gateway auth is on;
    // with auth off it never runs, so validate the token here as well. Either
    // way the token's session and model binding apply to the connection.
    // A request authenticated with a standard API key is never re-routed to the
    // ephemeral path, matching the middleware's precedence.
    let ephemeral_auth = match parts
        .extensions
        .get::<RequestRealtimeEphemeralAuth>()
        .map(|ext| ext.0.clone())
    {
        Some(auth) => Some(auth),
        None if api_key_ext.is_none() => match ephemeral_token_from_headers(&parts.headers) {
            Some(token) => match state.realtime_token_store.validate(token).await {
                Ok(auth) => Some(auth),
                Err(EphemeralTokenError::Invalid) => {
                    return openai_error_with_param(
                        StatusCode::UNAUTHORIZED,
                        "invalid_ephemeral_token",
                        "The provided ephemeral token is invalid or expired",
                        None,
                    );
                }
                Err(EphemeralTokenError::Unavailable(detail)) => {
                    tracing::error!(%detail, "Ephemeral token validation failed");
                    return openai_error_with_param(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "ephemeral_token_unavailable",
                        "Ephemeral token validation is temporarily unavailable",
                        None,
                    );
                }
            },
            None => None,
        },
        None => None,
    };
    if let Some(auth) = &ephemeral_auth
        && let Err(message) = check_token_model(auth, &model_name)
    {
        return openai_error(StatusCode::FORBIDDEN, "token_model_mismatch", &message);
    }
    tracing::Span::current().record("model_name", model_name.as_str());

    let session_state = RealtimeSessionState::for_model(&model_name, &model);
    let ctx = RealtimeContext {
        config: state.config.clone(),
        http_client: state.http_client.clone(),
        clickhouse_connection_info: state.clickhouse_connection_info.clone(),
        postgres_connection_info: state.postgres_connection_info.clone(),
        cache_manager: state.cache_manager.clone(),
        deferred_tasks: state.deferred_tasks.clone(),
        rate_limiting_manager: state.rate_limiting_manager.clone(),
        primary_datastore: state.primary_datastore,
        shutdown_token: state.shutdown_token.clone(),
        api_key_ext,
        ephemeral_auth,
        model_name: Arc::from(model_name.as_str()),
        episode_id: Uuid::now_v7(),
    };
    // Prefer echoing plain `realtime` so the token-bearing subprotocol is never
    // reflected into the 101 response headers; fall back to it only when the
    // client offered nothing else.
    let protocols = offered_subprotocols(&parts.headers);
    let upgrade = match WebSocketUpgrade::from_request_parts(&mut parts, &state).await {
        Ok(upgrade) => upgrade,
        Err(rejection) => return rejection.into_response(),
    };
    upgrade
        .protocols(protocols)
        .max_message_size(MAX_MESSAGE_BYTES)
        .max_frame_size(MAX_MESSAGE_BYTES)
        .on_upgrade(|socket| run_session(socket, ctx, session_state))
}

/// The `model` query parameter, with the same prefixes chat completions accept.
/// The reason a request was rejected, as an OpenAI `invalid_request_error`.
pub(super) fn resolve_model(query: Option<&str>) -> Result<String, String> {
    let model = query
        .and_then(|query| {
            form_urlencoded::parse(query.as_bytes())
                .find(|(key, _)| key == "model")
                .map(|(_, value)| value.into_owned())
        })
        .ok_or_else(|| "Missing required query parameter `model`".to_string())?;
    let model = super::synapse::resolve_openai_compatible_model(&model, None)
        .map_err(|error| error.to_string())?;
    if model.starts_with("tensorzero::function_name::") {
        return Err(
            "Realtime sessions need a model: pass `?model=<model name>` or `tensorzero::model_name::<name>`"
                .to_string(),
        );
    }
    Ok(model
        .strip_prefix("tensorzero::model_name::")
        .unwrap_or(&model)
        .to_string())
}

/// An error body in the OpenAI shape, for failures before the upgrade.
pub(super) fn openai_error(status: StatusCode, code: &str, message: &str) -> Response {
    openai_error_with_param(status, code, message, Some("model"))
}

/// Like [`openai_error`], with an explicit `param`.
pub(super) fn openai_error_with_param(
    status: StatusCode,
    code: &str,
    message: &str,
    param: Option<&str>,
) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": code,
            }
        })),
    )
        .into_response()
}

/// The ephemeral token presented on a realtime WebSocket request (if any):
/// `openai-insecure-api-key.<token>` subprotocol or `Authorization: Bearer ek_…`.
/// A request carrying a standard `Authorization` header is not ephemeral.
fn ephemeral_token_from_headers(headers: &axum::http::HeaderMap) -> Option<&str> {
    if let Some(value) = headers.get(axum::http::header::AUTHORIZATION) {
        return value
            .to_str()
            .ok()
            .and_then(tensorzero_auth::ephemeral::token_from_bearer);
    }
    headers
        .get_all(axum::http::header::SEC_WEBSOCKET_PROTOCOL)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .find_map(tensorzero_auth::ephemeral::token_from_protocols)
}

/// Subprotocols to negotiate, in order: plain `realtime` first, then (only if the
/// client offered nothing else) the credential-bearing subprotocol.
fn offered_subprotocols(headers: &axum::http::HeaderMap) -> Vec<String> {
    let offered: Vec<&str> = headers
        .get_all(axum::http::header::SEC_WEBSOCKET_PROTOCOL)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .collect();
    if offered.contains(&REALTIME_ENDPOINT) {
        return vec![REALTIME_ENDPOINT.to_string()];
    }
    offered
        .into_iter()
        .filter(|protocol| protocol.starts_with(EPHEMERAL_TOKEN_PROTOCOL_PREFIX))
        .map(str::to_string)
        .collect()
}

type ConnectFuture = Pin<Box<dyn Future<Output = Result<RealtimeModelResponse, Error>> + Send>>;

/// The live provider session.
struct Upstream {
    sender: tokio::sync::mpsc::UnboundedSender<RealtimeClientMessage>,
    provider_name: Arc<str>,
    provider_type: Arc<str>,
    cost_config: Option<CostConfig>,
    raw_request: String,
}

#[derive(Debug, PartialEq)]
enum Flow {
    Continue,
    /// The connection is over; `Drop` closes the socket and the provider session.
    Closed,
}

/// One WebSocket connection.
struct LiveSession {
    ctx: RealtimeContext,
    state: RealtimeSessionState,
    sink: futures::stream::SplitSink<WebSocket, Message>,
    upstream: Option<Upstream>,
    upstream_events: Option<RealtimeProviderEventStream>,
    connecting: Option<ConnectFuture>,
    /// The configuration the in-flight connection was opened with.
    connecting_config: RealtimeSessionConfig,
    /// Client messages waiting for the provider session.
    backlog: VecDeque<RealtimeClientMessage>,
}

async fn run_session(socket: WebSocket, ctx: RealtimeContext, state: RealtimeSessionState) {
    let span = tracing::info_span!(
        "realtime_session",
        model_name = %ctx.model_name,
        episode_id = %ctx.episode_id,
        session_id = tracing::field::Empty,
    );
    run_session_inner(socket, ctx, state).instrument(span).await;
}

async fn run_session_inner(
    socket: WebSocket,
    ctx: RealtimeContext,
    mut state: RealtimeSessionState,
) {
    let (sink, mut stream) = socket.split();
    if let Some(auth) = &ctx.ephemeral_auth {
        state.apply_locked_session(&auth.session);
    }
    tracing::Span::current().record("session_id", state.session_id());
    let mut session = LiveSession {
        ctx,
        state,
        sink,
        upstream: None,
        upstream_events: None,
        connecting: None,
        connecting_config: RealtimeSessionConfig::default(),
        backlog: VecDeque::new(),
    };
    let shutdown_token = session.ctx.shutdown_token.clone();
    let mut ping = interval(CLIENT_PING_INTERVAL);
    ping.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let model_name = session.ctx.model_name.clone();
    counter!(
        "tensorzero_requests_total",
        "endpoint" => REALTIME_ENDPOINT,
        "model_name" => model_name.to_string(),
    )
    .increment(1);
    counter!(
        "tensorzero_realtime_sessions_total",
        "model_name" => model_name.to_string(),
    )
    .increment(1);
    gauge!(
        "tensorzero_realtime_active_sessions",
        "model_name" => model_name.to_string(),
    )
    .increment(1.0);

    let mut open = session
        .emit([
            session.state.session_created_event(),
            session.state.conversation_created_event(),
        ])
        .await
        .is_ok();
    while open {
        tokio::select! {
            biased;
            () = shutdown_token.cancelled() => {
                session.close(1011, "gateway shutting down").await;
                break;
            }
            result = connecting_result(session.connecting.as_mut()) => {
                open = session.on_connected(result).await == Flow::Continue;
            }
            event = upstream_event(session.upstream_events.as_mut()) => {
                open = session.on_upstream_event(event).await == Flow::Continue;
            }
            frame = stream.next() => {
                open = session.on_client_frame(frame).await == Flow::Continue;
            }
            _ = ping.tick() => {
                open = session.sink.send(Message::Ping(Vec::new().into())).await.is_ok();
            }
        }
    }
    gauge!(
        "tensorzero_realtime_active_sessions",
        "model_name" => model_name.to_string(),
    )
    .decrement(1.0);
    if session.state.is_duplex() {
        session.finish_duplex().await;
    }
}

/// The in-flight upstream connection; pending forever while there is none, so
/// the branch stays disabled.
async fn connecting_result(
    connecting: Option<&mut ConnectFuture>,
) -> Result<RealtimeModelResponse, Error> {
    match connecting {
        Some(future) => future.as_mut().await,
        None => std::future::pending().await,
    }
}

/// The next provider event; pending forever until the session is live, `None`
/// once the provider stream has ended.
async fn upstream_event(
    events: Option<&mut RealtimeProviderEventStream>,
) -> Option<Result<RealtimeProviderEvent, Error>> {
    match events {
        Some(events) => events.as_mut().next().await,
        None => std::future::pending().await,
    }
}

async fn connect_upstream(
    ctx: RealtimeContext,
    config: RealtimeSessionConfig,
) -> Result<RealtimeModelResponse, Error> {
    let model = ctx
        .config
        .models
        .get(&ctx.model_name, ctx.config.gateway.relay.as_ref())
        .await?
        .ok_or_else(|| {
            Error::new(ErrorDetails::InvalidInferenceTarget {
                message: format!("Invalid model name: {}", ctx.model_name),
            })
        })?;
    let tags = Arc::new(HashMap::new());
    let observability = &ctx.config.gateway.observability;
    let clients = InferenceClients {
        http_client: ctx.http_client.clone(),
        clickhouse_connection_info: ctx.clickhouse_connection_info.clone(),
        postgres_connection_info: ctx.postgres_connection_info.clone(),
        credentials: Arc::new(InferenceCredentials::new()),
        cache_options: CacheOptions::default(),
        cache_manager: ctx.cache_manager.clone(),
        tags: tags.clone(),
        rate_limiting_manager: ctx.rate_limiting_manager.clone(),
        otlp_config: ctx.config.gateway.export.otlp.clone().unwrap_or_default(),
        deferred_tasks: ctx.deferred_tasks.clone(),
        scope_info: ScopeInfo {
            tags,
            api_key_public_id: ctx.api_key_public_id().map(Arc::from),
        },
        relay: ctx.config.gateway.relay.clone(),
        include_raw_usage: false,
        include_raw_response: false,
        include_aggregated_response: false,
        failed_model_inference_datastore: if observability.writes_enabled()
            && observability.failed_writes_enabled()
        {
            Some(ctx.primary_datastore)
        } else {
            None
        },
    };
    let inference_id = Uuid::now_v7();
    Box::pin(model.connect_realtime(
        &config,
        &clients,
        &ctx.model_name,
        Some(&ctx.model_name),
        inference_id,
    ))
    .await
}

impl LiveSession {
    async fn emit(&mut self, events: impl IntoIterator<Item = Value>) -> Result<(), ()> {
        for event in events {
            self.sink
                .send(Message::Text(event.to_string().into()))
                .await
                .map_err(|_| ())?;
        }
        Ok(())
    }

    /// Best-effort close frame, bounded so a dead peer cannot stall the session.
    async fn close(&mut self, code: u16, reason: &'static str) {
        let _ = tokio::time::timeout(
            CLOSE_TIMEOUT,
            self.sink.send(Message::Close(Some(CloseFrame {
                code,
                reason: reason.into(),
            }))),
        )
        .await;
    }

    async fn on_client_frame(&mut self, frame: Option<Result<Message, axum::Error>>) -> Flow {
        let text = match frame {
            Some(Ok(Message::Text(text))) => text,
            Some(Ok(Message::Binary(bytes))) => match std::str::from_utf8(&bytes) {
                Ok(text) => text.to_owned().into(),
                Err(_) => {
                    return self
                        .reject("invalid_event", "Binary frames must be UTF-8 JSON")
                        .await;
                }
            },
            // axum answers pings itself.
            Some(Ok(Message::Ping(_))) | Some(Ok(Message::Pong(_))) => return Flow::Continue,
            // tungstenite already queued the close reply; flushing it sends the
            // handshake back so the client sees a clean close, not 1006.
            Some(Ok(Message::Close(_))) => {
                let _ = tokio::time::timeout(CLOSE_TIMEOUT, self.sink.flush()).await;
                return Flow::Closed;
            }
            None | Some(Err(_)) => return Flow::Closed,
        };
        let event: Value = match serde_json::from_str(&text) {
            Ok(event) => event,
            Err(error) => {
                return self
                    .reject(
                        "invalid_event",
                        &format!("Client events must be JSON: {error}"),
                    )
                    .await;
            }
        };
        let outcome = self.state.handle_client_event(event);
        if self.emit(outcome.events).await.is_err() {
            return Flow::Closed;
        }
        for record in outcome.finished {
            self.record_turn(record).await;
        }
        if outcome.connect && self.connecting.is_none() && self.upstream.is_none() {
            let config = self.state.config().clone();
            self.connecting_config = config.clone();
            self.connecting = Some(Box::pin(connect_upstream(self.ctx.clone(), config)));
        }
        self.forward(outcome.to_provider)
    }

    /// Tells the client about a malformed frame and keeps the session.
    async fn reject(&mut self, code: &str, message: &str) -> Flow {
        if self
            .emit([realtime_error_event("invalid_request_error", code, message)])
            .await
            .is_err()
        {
            return Flow::Closed;
        }
        Flow::Continue
    }

    async fn on_connected(&mut self, result: Result<RealtimeModelResponse, Error>) -> Flow {
        self.connecting = None;
        let response = match result {
            Ok(response) => response,
            Err(error) => {
                self.count_upstream_error();
                tracing::warn!(
                    %error,
                    model_name = %self.ctx.model_name,
                    "Realtime session failed to connect upstream"
                );
                return self
                    .close_with_error(
                        "realtime_connect_failed",
                        "The realtime session could not be opened",
                        1011,
                    )
                    .await;
            }
        };
        let outcome = self.state.provider_ready(
            &self.connecting_config,
            response.session.supports_session_update,
        );
        if self.emit(outcome.events).await.is_err() {
            return Flow::Closed;
        }
        self.upstream = Some(Upstream {
            sender: response.session.to_provider,
            provider_name: response.model_provider_name,
            provider_type: response.provider_type,
            cost_config: response.cost_config,
            raw_request: response.session.raw_request,
        });
        self.upstream_events = Some(response.session.events);
        // Session changes made while connecting go ahead of what the client queued.
        if self.forward(outcome.to_provider) == Flow::Closed {
            return Flow::Closed;
        }
        let backlog = std::mem::take(&mut self.backlog);
        self.forward(backlog)
    }

    async fn on_upstream_event(
        &mut self,
        event: Option<Result<RealtimeProviderEvent, Error>>,
    ) -> Flow {
        let event = match event {
            Some(Ok(RealtimeProviderEvent::Ready)) => return Flow::Continue,
            Some(Ok(RealtimeProviderEvent::Reconnected)) => {
                tracing::info!(
                    model_name = %self.ctx.model_name,
                    "Realtime provider session reconnected"
                );
                return Flow::Continue;
            }
            Some(Ok(event)) => event,
            Some(Err(error)) => {
                self.count_upstream_error();
                tracing::warn!(
                    %error,
                    model_name = %self.ctx.model_name,
                    "Realtime provider stream failed"
                );
                return self
                    .close_with_error(
                        "realtime_upstream_error",
                        "The realtime session hit an upstream error",
                        1011,
                    )
                    .await;
            }
            None => {
                return self
                    .close_with_error(
                        "realtime_upstream_closed",
                        "The realtime session ended upstream",
                        1011,
                    )
                    .await;
            }
        };
        let outcome = self.state.handle_provider_event(event);
        // The state machine describes the failure itself; only close the socket.
        let fatal = outcome.fatal;
        if self.emit(outcome.events).await.is_err() {
            return Flow::Closed;
        }
        if let Some(record) = outcome.finished {
            self.record_turn(record).await;
        }
        if self.forward(outcome.to_provider) == Flow::Closed {
            return Flow::Closed;
        }
        if fatal {
            self.close(1011, "upstream error").await;
            return Flow::Closed;
        }
        Flow::Continue
    }

    /// Sends the error event, then a close frame.
    async fn close_with_error(&mut self, code: &str, message: &str, close_code: u16) -> Flow {
        if self
            .emit([realtime_error_event("server_error", code, message)])
            .await
            .is_err()
        {
            return Flow::Closed;
        }
        self.close(close_code, "upstream error").await;
        Flow::Closed
    }

    /// Hands messages to the provider session, or queues them until it is live.
    fn forward(&mut self, messages: impl IntoIterator<Item = RealtimeClientMessage>) -> Flow {
        let Some(upstream) = &self.upstream else {
            for message in messages {
                if self.backlog.len() >= MAX_BACKLOG_MESSAGES {
                    tracing::warn!(
                        model_name = %self.ctx.model_name,
                        "Realtime session backlog is full; dropping client message"
                    );
                    return Flow::Continue;
                }
                self.backlog.push_back(message);
            }
            return Flow::Continue;
        };
        for message in messages {
            if upstream.sender.send(message).is_err() {
                return Flow::Closed;
            }
        }
        Flow::Continue
    }

    fn count_upstream_error(&self) {
        counter!(
            "tensorzero_realtime_upstream_errors_total",
            "model_name" => self.ctx.model_name.to_string(),
        )
        .increment(1);
    }

    /// Duplex has no per-turn idle boundary. Ask for the final cumulative usage
    /// before dropping the provider, including for short calls with no updates.
    async fn finish_duplex(&mut self) {
        let (Some(upstream), Some(events)) = (&self.upstream, &mut self.upstream_events) else {
            return;
        };
        if upstream.sender.send(RealtimeClientMessage::Finish).is_ok() {
            let drain = async {
                while let Some(Ok(event)) = events.next().await {
                    if let RealtimeProviderEvent::Usage(_) = event {
                        self.state.handle_provider_event(event);
                    }
                }
            };
            if tokio::time::timeout(CLOSE_TIMEOUT, drain).await.is_err() {
                tracing::warn!("Timed out waiting for final Duplex usage");
            }
        }
        if let Some(record) = self.state.finish_duplex() {
            self.record_turn(record).await;
        }
    }

    /// Persists a finished response and bumps the inference counters.
    async fn record_turn(&mut self, record: RealtimeTurnRecord) {
        let Some(upstream) = &self.upstream else {
            return;
        };
        let model_name = self.ctx.model_name.to_string();
        counter!(
            "tensorzero_inferences_total",
            "endpoint" => REALTIME_ENDPOINT,
            "model_name" => model_name,
        )
        .increment(1);
        counter!(
            "tensorzero_realtime_turns_total",
            "model_name" => self.ctx.model_name.to_string(),
            "status" => record.status,
        )
        .increment(1);
        TENSORZERO_INFERENCES_TOTAL.fetch_add(1, Ordering::Relaxed);
        let mut tags = HashMap::new();
        if let Some(public_id) = self.ctx.api_key_public_id() {
            tags.insert(API_KEY_PUBLIC_ID_TAG.to_string(), public_id);
        }
        tags.insert(
            REALTIME_ENDPOINT_TAG.to_string(),
            REALTIME_ENDPOINT.to_string(),
        );
        maybe_write_realtime_turn(
            self.ctx.clone(),
            RealtimeTurnWrite {
                record,
                provider_name: upstream.provider_name.clone(),
                provider_type: upstream.provider_type.clone(),
                cost_config: upstream.cost_config.clone(),
                raw_request: upstream.raw_request.clone(),
                instructions: self.state.config().instructions.clone(),
                model_name: self.ctx.model_name.clone(),
                tags,
            },
        )
        .await;
    }
}

// =============================================================================
// Persistence
// =============================================================================

/// One finished response, in the shape persistence needs.
struct RealtimeTurnWrite {
    record: RealtimeTurnRecord,
    provider_name: Arc<str>,
    provider_type: Arc<str>,
    cost_config: Option<CostConfig>,
    raw_request: String,
    /// Session instructions in force when the turn ran.
    instructions: Option<String>,
    model_name: Arc<str>,
    tags: HashMap<String, String>,
}

/// Writes a finished realtime turn as a model inference and a chat inference,
/// unless observability writes are off.
async fn maybe_write_realtime_turn(ctx: RealtimeContext, write: RealtimeTurnWrite) {
    if !ctx.config.gateway.observability.writes_enabled() {
        return;
    }
    let primary_datastore = match PrimaryDatastore::resolve(
        &ctx.config.gateway.observability,
        &ctx.clickhouse_connection_info,
        &ctx.postgres_connection_info,
    ) {
        Ok(primary_datastore) => primary_datastore,
        Err(error) => {
            let _ = error.log();
            return;
        }
    };
    if primary_datastore == PrimaryDatastore::Disabled {
        return;
    }
    let inference_id = Uuid::now_v7();
    let episode_id = ctx.episode_id;
    let async_writes = ctx.config.gateway.observability.async_writes();
    let parent_span = tracing::Span::current();
    let write_future = async move {
        if let Err(error) = write_realtime_turn(
            &ctx.config,
            ctx.clickhouse_connection_info,
            ctx.postgres_connection_info,
            primary_datastore,
            inference_id,
            episode_id,
            write,
        )
        .await
        {
            tracing::error!(%error, %inference_id, "Failed to persist realtime turn");
        }
    }
    .instrument(tracing::debug_span!(
        parent: &parent_span,
        "write_inference",
        otel.name = "write_inference",
        stream = false,
        inference_id = %inference_id,
        async_writes = async_writes
    ));
    if async_writes {
        ctx.deferred_tasks.spawn(write_future);
    } else {
        write_future.await;
    }
}

/// `(call_id, name, arguments)` of each function the model called.
fn tool_call_parts(tool_calls: &[Value]) -> Vec<(String, String, String)> {
    tool_calls
        .iter()
        .filter_map(|call| {
            let arguments = match &call["arguments"] {
                Value::String(raw) => raw.clone(),
                other => other.to_string(),
            };
            Some((
                call["call_id"].as_str()?.to_string(),
                call["name"].as_str()?.to_string(),
                arguments,
            ))
        })
        .collect()
}

async fn write_realtime_turn(
    config: &Config,
    clickhouse_connection_info: ClickHouseConnectionInfo,
    postgres_connection_info: PostgresConnectionInfo,
    primary_datastore: PrimaryDatastore,
    inference_id: Uuid,
    episode_id: Uuid,
    write: RealtimeTurnWrite,
) -> Result<(), Error> {
    let database = DelegatingDatabaseConnection::new(
        clickhouse_connection_info,
        postgres_connection_info,
        primary_datastore,
    );
    let RealtimeTurnWrite {
        record,
        provider_name,
        provider_type,
        cost_config,
        raw_request,
        instructions,
        model_name,
        mut tags,
    } = write;
    crate::routing::apply_cached_observability_tag(&mut tags, false);
    // The model name doubles as function and variant, as for chat completions
    // addressed to a model.
    let function_name = model_name.to_string();
    let variant_name = model_name.to_string();
    let tool_calls = tool_call_parts(&record.tool_calls);
    let RealtimeTurnRecord {
        response_id: _,
        status,
        input_summary,
        output_transcript,
        tool_calls: _,
        usage,
        latency,
        ttft,
    } = record;
    let failed = status == "failed";
    let finish_reason = if failed {
        None
    } else if tool_calls.is_empty() {
        Some(FinishReason::Stop)
    } else {
        Some(FinishReason::ToolCall)
    };

    // The cost config points into the per-modality token counts.
    let mut model_usage = Usage {
        input_tokens: (!usage.is_zero()).then_some(usage.input_tokens()),
        output_tokens: (!usage.is_zero()).then_some(usage.output_tokens()),
        provider_cache_read_input_tokens: (usage.cached_input_tokens > 0)
            .then_some(usage.cached_input_tokens),
        provider_cache_write_input_tokens: None,
        cost: None,
        currency: None,
    };
    if let Some(cost_config) = &cost_config {
        let raw_usage = serde_json::to_string(&usage).unwrap_or_else(|_| "{}".to_string());
        apply_computed_cost(
            &mut model_usage,
            &raw_usage,
            cost_config,
            ResponseMode::NonStreaming,
        );
    }

    let output: Vec<ContentBlockOutput> = (!output_transcript.is_empty())
        .then_some(ContentBlockOutput::Text(Text {
            text: output_transcript.clone(),
        }))
        .into_iter()
        .chain(tool_calls.iter().map(|(id, name, arguments)| {
            ContentBlockOutput::ToolCall(ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: arguments.clone(),
            })
        }))
        .collect();
    let input_messages = vec![RequestMessage {
        role: Role::User,
        content: vec![ContentBlock::Text(Text {
            text: input_summary.clone(),
        })],
    }];
    let model_inference = if failed {
        StoredModelInference::failed(
            inference_id,
            function_name.clone(),
            function_name.clone(),
            model_name.to_string(),
            provider_name.to_string(),
            &Error::new(ErrorDetails::Inference {
                message: "The upstream realtime session failed".to_string(),
            }),
            Some(latency),
            Some(config.hash.clone()),
        )
    } else {
        StoredModelInference::new(
            ModelInferenceResponseWithMetadata {
                id: inference_id,
                output,
                system: instructions.clone(),
                input_messages: RequestMessagesOrBatch::Message(input_messages),
                raw_request,
                raw_response: output_transcript.clone(),
                usage: model_usage,
                latency: match ttft {
                    Some(ttft) => Latency::Streaming {
                        ttft,
                        response_time: latency,
                    },
                    None => Latency::NonStreaming {
                        response_time: latency,
                    },
                },
                model_provider_name: provider_name.clone(),
                provider_type,
                model_name,
                cached: false,
                finish_reason,
                raw_usage: None,
                relay_raw_response: None,
                failed_raw_response: vec![],
            },
            inference_id,
            function_name.clone(),
            function_name.clone(),
            config.hash.clone(),
        )
        .await?
    };
    let chat_output: Vec<ContentBlockChatOutput> = (!output_transcript.is_empty())
        .then_some(ContentBlockChatOutput::Text(Text {
            text: output_transcript.clone(),
        }))
        .into_iter()
        .chain(tool_calls.iter().map(|(id, name, arguments)| {
            ContentBlockChatOutput::ToolCall(InferenceResponseToolCall {
                id: id.clone(),
                raw_name: name.clone(),
                raw_arguments: arguments.clone(),
                name: Some(name.clone()),
                arguments: serde_json::from_str(arguments).ok(),
            })
        }))
        .collect();
    let mut chat_inference = ChatInferenceDatabaseInsert {
        id: inference_id,
        function_name,
        variant_name,
        episode_id,
        input: Some(StoredInput {
            system: instructions.map(System::Text),
            messages: vec![StoredInputMessage {
                role: Role::User,
                content: vec![StoredInputMessageContent::Text(Text {
                    text: input_summary,
                })],
            }],
        }),
        output: Some(chat_output),
        tool_params: None,
        inference_params: Some(InferenceParams::default()),
        processing_time_ms: Some(latency.as_millis() as u32),
        ttft_ms: ttft.map(|ttft| ttft.as_millis() as u32),
        tags,
        extra_body: Some(Default::default()),
        snapshot_hash: Some(config.hash.clone()),
        error: failed.then(|| "The upstream realtime session failed".to_string()),
    };

    // Mirror the usage-derived tags (status, tokens, cost) used across the rest of
    // the gateway so cost dashboards see realtime turns too.
    apply_usage_observability_tags(
        &mut chat_inference.tags,
        [(
            model_inference.input_tokens,
            model_inference.output_tokens,
            model_inference.cost,
            model_inference.currency.as_deref(),
        )],
    );
    if failed {
        // `apply_usage_observability_tags` defaults the status to 200; a failed
        // turn is recorded with the upstream-style server error instead.
        chat_inference
            .tags
            .insert(STATUS_CODE_TAG.to_string(), "502".to_string());
    }
    database.insert_model_inferences(&[model_inference]).await?;
    database.insert_chat_inferences(&[chat_inference]).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderMap, HeaderValue};
    use googletest::prelude::*;

    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.append(
                axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        headers
    }

    #[gtest]
    fn ephemeral_token_ignores_requests_with_a_standard_authorization_header() {
        let with_key = headers(&[
            (
                "authorization",
                "Bearer sk-t0-aaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
            ("sec-websocket-protocol", "openai-insecure-api-key.ek_abc"),
        ]);
        expect_eq!(ephemeral_token_from_headers(&with_key), None);

        let with_bearer_token = headers(&[("authorization", "Bearer ek_abc")]);
        expect_eq!(
            ephemeral_token_from_headers(&with_bearer_token),
            Some("ek_abc")
        );

        let with_subprotocol = headers(&[(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.ek_abc",
        )]);
        expect_eq!(
            ephemeral_token_from_headers(&with_subprotocol),
            Some("ek_abc")
        );
    }

    #[gtest]
    fn offered_subprotocols_prefer_plain_realtime_over_the_token_protocol() {
        let both = headers(&[(
            "sec-websocket-protocol",
            "openai-insecure-api-key.ek_abc, realtime",
        )]);
        expect_eq!(offered_subprotocols(&both), vec!["realtime".to_string()]);

        // Only the token subprotocol: echo it, since the browser offered nothing else.
        let only_token = headers(&[("sec-websocket-protocol", "openai-insecure-api-key.ek_abc")]);
        expect_eq!(
            offered_subprotocols(&only_token),
            vec!["openai-insecure-api-key.ek_abc".to_string()]
        );

        let split = headers(&[
            ("sec-websocket-protocol", "realtime"),
            ("sec-websocket-protocol", "openai-insecure-api-key.ek_abc"),
        ]);
        expect_eq!(offered_subprotocols(&split), vec!["realtime".to_string()]);
    }
}
