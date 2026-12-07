// Modified by Delta-AI under Apache 2.0
//! Synapse-compatible Analysis dashboard aggregations over Postgres observability.

use std::collections::BTreeMap;

use axum::Json;
use axum::extract::{Query, State};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use sqlx::QueryBuilder;
use tracing::instrument;

use crate::error::{Error, ErrorDetails};
use crate::function::{
    EMBEDDING_FUNCTION_NAME, IMAGE_GENERATION_FUNCTION_NAME, RERANK_FUNCTION_NAME,
    SYSTEMONE_FUNCTION_NAME,
};
use crate::observability_tags::API_KEY_PUBLIC_ID_TAG;
use crate::utils::gateway::{AppState, AppStateData};

const SUCCESS_STATUS_SQL: &str =
    "COALESCE(i.tags->>'tensorzero::status_code', '200') ~ '^2[0-9]{2}$'";

/// Prompt-side input tokens. DeepSeek cost pointers may overwrite stored
/// `input_tokens` to cache-miss only, so cache-read can exceed input. In that
/// case the true prompt is miss + hit.
const PROMPT_INPUT_TOKENS_SQL: &str = "CASE \
    WHEN COALESCE(mi.provider_cache_read_input_tokens, 0) > COALESCE(mi.input_tokens, 0) \
    THEN COALESCE(mi.input_tokens, 0) + COALESCE(mi.provider_cache_read_input_tokens, 0) \
    ELSE COALESCE(mi.input_tokens, 0) \
END";

const CANONICAL_MODEL_NAME_SQL: &str = "regexp_replace(mi.model_name, '^.*::', '')";

/// Billed currency, normalized for display: missing/empty defaults to `USD`,
/// and the legacy `RMB` spelling is normalized to `CNY`. Currencies are never
/// converted; each is summed independently.
const CURRENCY_SQL: &str = "UPPER(CASE \
    WHEN mi.currency IS NULL OR btrim(mi.currency) = '' THEN 'USD' \
    WHEN UPPER(mi.currency) = 'RMB' THEN 'CNY' \
    ELSE mi.currency \
END)";

/// Tag value bucket for inferences that do not carry the requested tag key.
const NO_TAG_BUCKET: &str = "(no tag)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalysisRange {
    FifteenMinutes,
    OneHour,
    TwentyFourHours,
    SevenDays,
    ThirtyDays,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalysisKind {
    Chat,
    Embedding,
}

#[derive(Debug, Deserialize)]
pub struct AnalysisQuery {
    #[serde(default = "default_range")]
    pub range: String,
    /// Absolute window start (RFC 3339). When set, `to` must be set too and
    /// the pair takes precedence over the `range` preset.
    #[serde(default)]
    pub from: Option<DateTime<Utc>>,
    /// Absolute window end (RFC 3339), exclusive.
    #[serde(default)]
    pub to: Option<DateTime<Utc>>,
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub cache_miss_only: bool,
    #[serde(default)]
    pub tag_key: Option<String>,
}

fn default_range() -> String {
    "24h".to_string()
}

fn default_kind() -> String {
    "chat".to_string()
}

#[derive(Debug, Serialize)]
pub struct AnalysisProviderStats {
    pub provider: String,
    pub count: i64,
    pub percentage: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnalysisModelStats {
    pub model: String,
    pub provider: String,
    pub count: i64,
    pub avg_latency: Option<f64>,
    pub p50: Option<f64>,
    pub p90: Option<f64>,
    pub p99: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct AnalysisCountPoint {
    pub date: String,
    pub count: i64,
}

#[derive(Debug, Serialize)]
pub struct AnalysisPercentilePoint {
    pub date: String,
    pub p50: Option<f64>,
    pub p90: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p99: Option<f64>,
    pub avg: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct AnalysisTokenPoint {
    pub date: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub count: i64,
}

#[derive(Debug, Serialize)]
pub struct AnalysisResponse {
    pub total_requests: i64,
    pub total_responses: i64,
    pub success_rate: f64,
    pub cache_hit_rate: f64,
    pub input_cache_hit_rate: f64,
    pub cache_read_input_tokens: i64,
    pub unique_providers: i64,
    pub unique_models: i64,
    pub avg_latency: Option<f64>,
    pub total_tokens: i64,
    pub total_input_tokens: i64,
    pub total_output_tokens: i64,
    pub total_cost_by_currency: BTreeMap<String, f64>,
    pub provider_stats: Vec<AnalysisProviderStats>,
    pub model_stats: Vec<AnalysisModelStats>,
    pub model_latency_stats: Vec<AnalysisModelStats>,
    pub token_usage_over_time: Vec<AnalysisTokenPoint>,
    pub requests_over_time: Vec<AnalysisCountPoint>,
    pub latency_over_time: Vec<AnalysisPercentilePoint>,
    pub ttft_over_time: Vec<AnalysisPercentilePoint>,
    pub output_tps_over_time: Vec<AnalysisPercentilePoint>,
    /// Distinct user tag keys (excluding `tensorzero::` system keys) seen in
    /// the selected time window, for the cost-by-tag dropdown.
    pub tag_keys: Vec<String>,
    /// Cost grouped by the requested `tag_key` value, split per billed
    /// currency. Empty when no `tag_key` was requested. Rows without the tag
    /// are bucketed as `(no tag)`.
    pub cost_by_tag: Vec<AnalysisCostByTag>,
}

#[derive(Debug, Serialize)]
pub struct AnalysisCostByTag {
    pub tag_value: String,
    pub currency: String,
    pub total: f64,
}

#[derive(sqlx::FromRow)]
struct TotalsRow {
    total_requests: i64,
    total_responses: i64,
    cached_requests: i64,
    unique_providers: i64,
    unique_models: i64,
    avg_latency: Option<f64>,
    total_input_tokens: i64,
    total_output_tokens: i64,
    cache_read_input_tokens: i64,
}

#[derive(sqlx::FromRow)]
struct CostByCurrencyRow {
    currency: String,
    total: f64,
}

#[derive(sqlx::FromRow)]
struct CostByTagRow {
    tag_value: String,
    currency: String,
    total: f64,
}

#[derive(sqlx::FromRow)]
struct ProviderRow {
    provider: String,
    count: i64,
}

#[derive(sqlx::FromRow)]
struct ModelRow {
    model: String,
    provider: String,
    count: i64,
    avg: Option<f64>,
    p50: Option<f64>,
    p90: Option<f64>,
    p99: Option<f64>,
}

#[derive(sqlx::FromRow)]
struct SeriesRow {
    bucket: DateTime<Utc>,
    requests: i64,
    input_tokens: i64,
    output_tokens: i64,
    avg_latency: Option<f64>,
    latency_p50: Option<f64>,
    latency_p90: Option<f64>,
    latency_p99: Option<f64>,
    ttft_avg: Option<f64>,
    ttft_p50: Option<f64>,
    ttft_p90: Option<f64>,
    tps_avg: Option<f64>,
    tps_p50: Option<f64>,
    tps_p90: Option<f64>,
}

struct AnalysisParams {
    granularity: TimeGranularity,
    kind: AnalysisKind,
    from: DateTime<Utc>,
    to: DateTime<Utc>,
    api_key: Option<String>,
    model: Option<String>,
    cache_miss_only: bool,
    tag_key: Option<String>,
}

impl AnalysisRange {
    pub fn parse(raw: &str) -> Result<Self, Error> {
        match raw {
            "15m" => Ok(Self::FifteenMinutes),
            "1h" => Ok(Self::OneHour),
            "24h" => Ok(Self::TwentyFourHours),
            "7d" => Ok(Self::SevenDays),
            "30d" => Ok(Self::ThirtyDays),
            other => Err(Error::new(ErrorDetails::InvalidRequest {
                message: format!(
                    "Invalid `range` `{other}`. Must be one of: 15m, 1h, 24h, 7d, 30d"
                ),
            })),
        }
    }

    fn duration(self) -> Duration {
        match self {
            Self::FifteenMinutes => Duration::minutes(15),
            Self::OneHour => Duration::hours(1),
            Self::TwentyFourHours => Duration::hours(24),
            Self::SevenDays => Duration::days(7),
            Self::ThirtyDays => Duration::days(30),
        }
    }
}

/// Timeseries bucket granularity for the selected window. Derived from the
/// window length so preset and custom ranges share one rule; the thresholds
/// reproduce the legacy per-preset mapping (15m/1h -> minute, 24h -> hour,
/// 7d/30d -> day).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimeGranularity {
    Minute,
    Hour,
    Day,
}

impl TimeGranularity {
    fn for_window(duration: Duration) -> Self {
        if duration <= Duration::hours(6) {
            Self::Minute
        } else if duration <= Duration::hours(72) {
            Self::Hour
        } else {
            Self::Day
        }
    }

    fn trunc_unit(self) -> &'static str {
        match self {
            Self::Minute => "minute",
            Self::Hour => "hour",
            Self::Day => "day",
        }
    }

    fn format_bucket(self, ts: DateTime<Utc>) -> String {
        match self {
            Self::Minute => ts.format("%Y-%m-%dT%H:%M:00Z").to_string(),
            Self::Hour => ts.format("%Y-%m-%dT%H:00:00Z").to_string(),
            Self::Day => ts.format("%Y-%m-%d").to_string(),
        }
    }
}

impl AnalysisKind {
    fn parse(raw: &str) -> Result<Self, Error> {
        match raw {
            "chat" => Ok(Self::Chat),
            "embedding" => Ok(Self::Embedding),
            other => Err(Error::new(ErrorDetails::InvalidRequest {
                message: format!("Invalid `kind` `{other}`. Must be `chat` or `embedding`"),
            })),
        }
    }
}

/// Bare model name, stripping a leading `provider::` shorthand prefix.
fn canonical_model_name(name: &str) -> &str {
    match name.rsplit_once("::") {
        Some((_, rest)) if !rest.is_empty() => rest,
        _ => name,
    }
}

/// Trimmed, non-empty tag key requested for cost grouping.
fn normalize_tag_key(raw: Option<String>) -> Option<String> {
    let key = raw?.trim().to_string();
    if key.is_empty() { None } else { Some(key) }
}

/// Input cache hit rate as a percentage: cache-read input tokens / prompt input tokens.
fn input_cache_hit_rate_pct(cache_read_input_tokens: i64, total_input_tokens: i64) -> f64 {
    if total_input_tokens > 0 {
        ((cache_read_input_tokens as f64 / total_input_tokens as f64) * 100.0).min(100.0)
    } else {
        0.0
    }
}

fn require_pool(app_state: &AppStateData) -> Result<&sqlx::PgPool, Error> {
    app_state
        .postgres_connection_info
        .get_pool()
        .ok_or_else(|| {
            Error::new(ErrorDetails::PostgresConnection {
                message: "Postgres is disabled; Analysis requires observability.backend = postgres"
                    .to_string(),
            })
        })
}

fn exclude_non_chat_functions(query_builder: &mut QueryBuilder<sqlx::Postgres>) {
    for function_name in [
        EMBEDDING_FUNCTION_NAME,
        IMAGE_GENERATION_FUNCTION_NAME,
        RERANK_FUNCTION_NAME,
        SYSTEMONE_FUNCTION_NAME,
    ] {
        query_builder.push(" AND i.function_name <> ");
        query_builder.push_bind(function_name);
    }
}

fn push_from_and_filters(
    query_builder: &mut QueryBuilder<sqlx::Postgres>,
    params: &AnalysisParams,
    successful_only: bool,
) {
    query_builder.push(
        " FROM tensorzero.model_inferences mi \
         INNER JOIN ( \
            SELECT id, tags, function_name FROM tensorzero.chat_inferences \
            UNION ALL \
            SELECT id, tags, function_name FROM tensorzero.json_inferences \
         ) i ON mi.inference_id = i.id \
         WHERE mi.created_at >= ",
    );
    query_builder.push_bind(params.from);
    query_builder.push(" AND mi.created_at < ");
    query_builder.push_bind(params.to);
    match params.kind {
        AnalysisKind::Chat => exclude_non_chat_functions(query_builder),
        AnalysisKind::Embedding => {
            query_builder.push(" AND i.function_name = ");
            query_builder.push_bind(EMBEDDING_FUNCTION_NAME);
        }
    }
    if let Some(api_key) = params
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        query_builder.push(" AND i.tags ->> ");
        query_builder.push_bind(API_KEY_PUBLIC_ID_TAG);
        query_builder.push(" = ");
        query_builder.push_bind(api_key);
    }
    if let Some(model) = params
        .model
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        let canonical = canonical_model_name(model);
        query_builder.push(" AND (mi.model_name = ");
        query_builder.push_bind(model.to_string());
        query_builder.push(" OR mi.model_name = ");
        query_builder.push_bind(canonical.to_string());
        query_builder.push(" OR regexp_replace(mi.model_name, '^.*::', '') = ");
        query_builder.push_bind(canonical.to_string());
        query_builder.push(")");
    }
    if params.cache_miss_only {
        query_builder.push(" AND mi.cached = FALSE");
    }
    if successful_only {
        query_builder.push(" AND ");
        query_builder.push(SUCCESS_STATUS_SQL);
    }
}

async fn fetch_totals(pool: &sqlx::PgPool, params: &AnalysisParams) -> Result<TotalsRow, Error> {
    let mut query_builder: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(format!(
        "SELECT \
            COUNT(*) FILTER (WHERE {SUCCESS_STATUS_SQL})::BIGINT as total_requests, \
            COUNT(*)::BIGINT as total_responses, \
            COUNT(*) FILTER (WHERE mi.cached AND {SUCCESS_STATUS_SQL})::BIGINT as cached_requests, \
            COUNT(DISTINCT mi.model_provider_name) FILTER (WHERE {SUCCESS_STATUS_SQL})::BIGINT as unique_providers, \
            COUNT(DISTINCT {CANONICAL_MODEL_NAME_SQL}) FILTER (WHERE {SUCCESS_STATUS_SQL})::BIGINT as unique_models, \
            AVG(mi.response_time_ms) FILTER (WHERE {SUCCESS_STATUS_SQL})::FLOAT8 as avg_latency, \
            COALESCE(SUM({PROMPT_INPUT_TOKENS_SQL}) FILTER (WHERE {SUCCESS_STATUS_SQL}), 0)::BIGINT as total_input_tokens, \
            COALESCE(SUM(mi.output_tokens) FILTER (WHERE {SUCCESS_STATUS_SQL}), 0)::BIGINT as total_output_tokens, \
            COALESCE(SUM(mi.provider_cache_read_input_tokens) FILTER (WHERE {SUCCESS_STATUS_SQL}), 0)::BIGINT as cache_read_input_tokens"
    ));
    push_from_and_filters(&mut query_builder, params, false);
    query_builder
        .build_query_as()
        .fetch_one(pool)
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::PostgresQuery {
                message: format!("Failed to load Analysis totals: {e}"),
            })
        })
}

async fn fetch_costs_by_currency(
    pool: &sqlx::PgPool,
    params: &AnalysisParams,
) -> Result<BTreeMap<String, f64>, Error> {
    let mut query_builder: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(format!(
        "SELECT {CURRENCY_SQL} as currency, COALESCE(SUM(mi.cost), 0)::FLOAT8 as total"
    ));
    push_from_and_filters(&mut query_builder, params, true);
    query_builder.push(" AND mi.cost IS NOT NULL GROUP BY 1 ORDER BY 1");
    let rows: Vec<CostByCurrencyRow> = query_builder
        .build_query_as()
        .fetch_all(pool)
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::PostgresQuery {
                message: format!("Failed to load Analysis costs: {e}"),
            })
        })?;
    Ok(rows
        .into_iter()
        .map(|row| (row.currency, row.total))
        .collect())
}

/// Distinct user tag keys (excluding `tensorzero::` system keys) in the time
/// window. Reads the inference tables directly, so the `model` and
/// `cache_miss_only` filters (defined on `model_inferences`) do not apply.
async fn fetch_tag_keys(
    pool: &sqlx::PgPool,
    params: &AnalysisParams,
) -> Result<Vec<String>, Error> {
    let mut query_builder: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(
        "SELECT DISTINCT k.key FROM ( \
            SELECT tags, function_name, created_at FROM tensorzero.chat_inferences \
            UNION ALL \
            SELECT tags, function_name, created_at FROM tensorzero.json_inferences \
         ) i \
         CROSS JOIN LATERAL jsonb_object_keys(i.tags) AS k(key) \
         WHERE i.created_at >= ",
    );
    query_builder.push_bind(params.from);
    query_builder.push(" AND i.created_at < ");
    query_builder.push_bind(params.to);
    match params.kind {
        AnalysisKind::Chat => exclude_non_chat_functions(&mut query_builder),
        AnalysisKind::Embedding => {
            query_builder.push(" AND i.function_name = ");
            query_builder.push_bind(EMBEDDING_FUNCTION_NAME);
        }
    }
    if let Some(api_key) = params
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        query_builder.push(" AND i.tags ->> ");
        query_builder.push_bind(API_KEY_PUBLIC_ID_TAG);
        query_builder.push(" = ");
        query_builder.push_bind(api_key);
    }
    query_builder.push(" AND k.key NOT LIKE 'tensorzero::%' ORDER BY k.key LIMIT 200");
    query_builder
        .build_query_scalar::<String>()
        .fetch_all(pool)
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::PostgresQuery {
                message: format!("Failed to load Analysis tag keys: {e}"),
            })
        })
}

/// Cost grouped by the requested tag key value, split per billed currency.
/// Inferences without the tag fall into the `(no tag)` bucket.
async fn fetch_costs_by_tag(
    pool: &sqlx::PgPool,
    params: &AnalysisParams,
) -> Result<Vec<CostByTagRow>, Error> {
    let Some(tag_key) = params.tag_key.as_deref() else {
        return Ok(Vec::new());
    };
    let mut query_builder: QueryBuilder<sqlx::Postgres> =
        QueryBuilder::new("SELECT COALESCE(i.tags ->> ");
    query_builder.push_bind(tag_key);
    query_builder.push(", ");
    query_builder.push_bind(NO_TAG_BUCKET);
    query_builder.push(format!(
        ") as tag_value, {CURRENCY_SQL} as currency, \
         COALESCE(SUM(mi.cost), 0)::FLOAT8 as total"
    ));
    push_from_and_filters(&mut query_builder, params, true);
    query_builder.push(" AND mi.cost IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2");
    query_builder
        .build_query_as()
        .fetch_all(pool)
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::PostgresQuery {
                message: format!("Failed to load Analysis costs by tag: {e}"),
            })
        })
}

async fn fetch_providers(
    pool: &sqlx::PgPool,
    params: &AnalysisParams,
) -> Result<Vec<ProviderRow>, Error> {
    let mut query_builder: QueryBuilder<sqlx::Postgres> =
        QueryBuilder::new("SELECT mi.model_provider_name as provider, COUNT(*)::BIGINT as count");
    push_from_and_filters(&mut query_builder, params, true);
    query_builder.push(" GROUP BY mi.model_provider_name ORDER BY count DESC, provider");
    query_builder
        .build_query_as()
        .fetch_all(pool)
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::PostgresQuery {
                message: format!("Failed to load Analysis provider stats: {e}"),
            })
        })
}

async fn fetch_models(
    pool: &sqlx::PgPool,
    params: &AnalysisParams,
) -> Result<Vec<ModelRow>, Error> {
    let mut query_builder: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(format!(
        "SELECT {CANONICAL_MODEL_NAME_SQL} as model, \
                mi.model_provider_name as provider, \
                COUNT(*)::BIGINT as count, \
                AVG(mi.response_time_ms)::FLOAT8 as avg, \
                percentile_cont(0.5) WITHIN GROUP (ORDER BY mi.response_time_ms) \
                    FILTER (WHERE mi.response_time_ms IS NOT NULL) as p50, \
                percentile_cont(0.9) WITHIN GROUP (ORDER BY mi.response_time_ms) \
                    FILTER (WHERE mi.response_time_ms IS NOT NULL) as p90, \
                percentile_cont(0.99) WITHIN GROUP (ORDER BY mi.response_time_ms) \
                    FILTER (WHERE mi.response_time_ms IS NOT NULL) as p99",
    ));
    push_from_and_filters(&mut query_builder, params, true);
    query_builder.push(" GROUP BY 1, mi.model_provider_name ORDER BY count DESC, model, provider");
    query_builder
        .build_query_as()
        .fetch_all(pool)
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::PostgresQuery {
                message: format!("Failed to load Analysis model stats: {e}"),
            })
        })
}

async fn fetch_series(
    pool: &sqlx::PgPool,
    params: &AnalysisParams,
) -> Result<Vec<SeriesRow>, Error> {
    let trunc = params.granularity.trunc_unit();
    let tps_expr = "(mi.output_tokens::FLOAT8 * 1000.0) \
         / NULLIF((mi.response_time_ms - COALESCE(mi.ttft_ms, 0)), 0)::FLOAT8";
    let mut query_builder: QueryBuilder<sqlx::Postgres> = QueryBuilder::new(format!(
        "SELECT date_trunc('{trunc}', mi.created_at) as bucket, \
                COUNT(*)::BIGINT as requests, \
                COALESCE(SUM({PROMPT_INPUT_TOKENS_SQL}), 0)::BIGINT as input_tokens, \
                COALESCE(SUM(mi.output_tokens), 0)::BIGINT as output_tokens, \
                AVG(mi.response_time_ms)::FLOAT8 as avg_latency, \
                percentile_cont(0.5) WITHIN GROUP (ORDER BY mi.response_time_ms) \
                    FILTER (WHERE mi.response_time_ms IS NOT NULL) as latency_p50, \
                percentile_cont(0.9) WITHIN GROUP (ORDER BY mi.response_time_ms) \
                    FILTER (WHERE mi.response_time_ms IS NOT NULL) as latency_p90, \
                percentile_cont(0.99) WITHIN GROUP (ORDER BY mi.response_time_ms) \
                    FILTER (WHERE mi.response_time_ms IS NOT NULL) as latency_p99, \
                AVG(mi.ttft_ms)::FLOAT8 as ttft_avg, \
                percentile_cont(0.5) WITHIN GROUP (ORDER BY mi.ttft_ms) \
                    FILTER (WHERE mi.ttft_ms IS NOT NULL) as ttft_p50, \
                percentile_cont(0.9) WITHIN GROUP (ORDER BY mi.ttft_ms) \
                    FILTER (WHERE mi.ttft_ms IS NOT NULL) as ttft_p90, \
                AVG({tps_expr}) as tps_avg, \
                percentile_cont(0.5) WITHIN GROUP (ORDER BY {tps_expr}) \
                    FILTER (WHERE mi.output_tokens > 0 AND mi.response_time_ms IS NOT NULL) as tps_p50, \
                percentile_cont(0.9) WITHIN GROUP (ORDER BY {tps_expr}) \
                    FILTER (WHERE mi.output_tokens > 0 AND mi.response_time_ms IS NOT NULL) as tps_p90"
    ));
    push_from_and_filters(&mut query_builder, params, true);
    query_builder.push(format!(
        " GROUP BY date_trunc('{trunc}', mi.created_at) ORDER BY 1"
    ));
    query_builder
        .build_query_as()
        .fetch_all(pool)
        .await
        .map_err(|e| {
            Error::new(ErrorDetails::PostgresQuery {
                message: format!("Failed to load Analysis timeseries: {e}"),
            })
        })
}

/// Handler for `GET /internal/synapse/analysis`
#[instrument(name = "synapse.analysis", skip_all)]
pub async fn analysis_handler(
    State(app_state): AppState,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<AnalysisResponse>, Error> {
    let kind = AnalysisKind::parse(&query.kind)?;
    let (from, to) = match (query.from, query.to) {
        (Some(from), Some(to)) => {
            if to <= from {
                return Err(Error::new(ErrorDetails::InvalidRequest {
                    message: "Invalid custom range: `to` must be after `from`".to_string(),
                }));
            }
            (from, to)
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err(Error::new(ErrorDetails::InvalidRequest {
                message: "Invalid custom range: `from` and `to` must be provided together"
                    .to_string(),
            }));
        }
        (None, None) => {
            let range = AnalysisRange::parse(&query.range)?;
            let to = Utc::now();
            let from = to - range.duration();
            (from, to)
        }
    };
    let params = AnalysisParams {
        granularity: TimeGranularity::for_window(to - from),
        kind,
        from,
        to,
        api_key: query.api_key,
        model: query.model,
        cache_miss_only: query.cache_miss_only,
        tag_key: normalize_tag_key(query.tag_key),
    };
    let pool = require_pool(&app_state)?;

    let (totals, providers, models, series, total_cost_by_currency, tag_keys, cost_by_tag_rows) = tokio::try_join!(
        fetch_totals(pool, &params),
        fetch_providers(pool, &params),
        fetch_models(pool, &params),
        fetch_series(pool, &params),
        fetch_costs_by_currency(pool, &params),
        fetch_tag_keys(pool, &params),
        fetch_costs_by_tag(pool, &params),
    )?;

    let total_requests = totals.total_requests;
    let success_rate = if totals.total_responses > 0 {
        (total_requests as f64 / totals.total_responses as f64) * 100.0
    } else {
        0.0
    };
    let cache_hit_rate = if total_requests > 0 {
        (totals.cached_requests as f64 / total_requests as f64) * 100.0
    } else {
        0.0
    };
    let input_cache_hit_rate =
        input_cache_hit_rate_pct(totals.cache_read_input_tokens, totals.total_input_tokens);
    let provider_stats = providers
        .into_iter()
        .map(|row| AnalysisProviderStats {
            percentage: if total_requests > 0 {
                (row.count as f64 / total_requests as f64) * 100.0
            } else {
                0.0
            },
            provider: row.provider,
            count: row.count,
        })
        .collect();
    let model_stats: Vec<AnalysisModelStats> = models
        .into_iter()
        .map(|row| AnalysisModelStats {
            model: row.model,
            provider: row.provider,
            count: row.count,
            avg_latency: row.avg,
            p50: row.p50,
            p90: row.p90,
            p99: row.p99,
        })
        .collect();

    let mut requests_over_time = Vec::with_capacity(series.len());
    let mut token_usage_over_time = Vec::with_capacity(series.len());
    let mut latency_over_time = Vec::with_capacity(series.len());
    let mut ttft_over_time = Vec::new();
    let mut output_tps_over_time = Vec::new();
    for row in series {
        let date = params.granularity.format_bucket(row.bucket);
        requests_over_time.push(AnalysisCountPoint {
            date: date.clone(),
            count: row.requests,
        });
        token_usage_over_time.push(AnalysisTokenPoint {
            date: date.clone(),
            input_tokens: row.input_tokens,
            output_tokens: row.output_tokens,
            total_tokens: row.input_tokens + row.output_tokens,
            count: row.requests,
        });
        latency_over_time.push(AnalysisPercentilePoint {
            date: date.clone(),
            p50: row.latency_p50,
            p90: row.latency_p90,
            p99: row.latency_p99,
            avg: row.avg_latency,
        });
        if row.ttft_p50.is_some() || row.ttft_p90.is_some() || row.ttft_avg.is_some() {
            ttft_over_time.push(AnalysisPercentilePoint {
                date: date.clone(),
                p50: row.ttft_p50,
                p90: row.ttft_p90,
                p99: None,
                avg: row.ttft_avg,
            });
        }
        if row.tps_p50.is_some() || row.tps_p90.is_some() || row.tps_avg.is_some() {
            output_tps_over_time.push(AnalysisPercentilePoint {
                date,
                p50: row.tps_p50,
                p90: row.tps_p90,
                p99: None,
                avg: row.tps_avg,
            });
        }
    }

    Ok(Json(AnalysisResponse {
        total_requests,
        total_responses: totals.total_responses,
        success_rate,
        cache_hit_rate,
        input_cache_hit_rate,
        cache_read_input_tokens: totals.cache_read_input_tokens,
        unique_providers: totals.unique_providers,
        unique_models: totals.unique_models,
        avg_latency: totals.avg_latency,
        total_tokens: totals.total_input_tokens + totals.total_output_tokens,
        total_input_tokens: totals.total_input_tokens,
        total_output_tokens: totals.total_output_tokens,
        total_cost_by_currency,
        provider_stats,
        model_latency_stats: model_stats.clone(),
        model_stats,
        token_usage_over_time,
        requests_over_time,
        latency_over_time,
        ttft_over_time,
        output_tps_over_time,
        tag_keys,
        cost_by_tag: cost_by_tag_rows
            .into_iter()
            .map(|row| AnalysisCostByTag {
                tag_value: row.tag_value,
                currency: row.currency,
                total: row.total,
            })
            .collect(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use googletest::prelude::*;

    /// Legacy per-preset granularity, kept explicit so the duration-derived
    /// rule in `TimeGranularity::for_window` cannot silently drift from it.
    fn range_expected_granularity(range: AnalysisRange) -> TimeGranularity {
        match range {
            AnalysisRange::FifteenMinutes | AnalysisRange::OneHour => TimeGranularity::Minute,
            AnalysisRange::TwentyFourHours => TimeGranularity::Hour,
            AnalysisRange::SevenDays | AnalysisRange::ThirtyDays => TimeGranularity::Day,
        }
    }

    #[gtest]
    fn input_cache_hit_rate_is_cache_read_over_input() {
        expect_eq!(input_cache_hit_rate_pct(0, 0), 0.0);
        expect_eq!(input_cache_hit_rate_pct(25, 100), 25.0);
        expect_eq!(input_cache_hit_rate_pct(100, 100), 100.0);
        expect_eq!(input_cache_hit_rate_pct(200, 100), 100.0);
        expect_eq!(input_cache_hit_rate_pct(99_000, 100_000), 99.0);
    }

    #[gtest]
    fn canonical_model_name_strips_provider_prefix() {
        expect_eq!(canonical_model_name("deepseek-v4-pro"), "deepseek-v4-pro");
        expect_eq!(
            canonical_model_name("deepseek::deepseek-v4-pro"),
            "deepseek-v4-pro"
        );
        expect_eq!(canonical_model_name("openai::gpt-4o"), "gpt-4o");
    }

    #[gtest]
    fn parses_ranges_and_bucket_formats() {
        expect_eq!(
            AnalysisRange::parse("15m").expect("15m"),
            AnalysisRange::FifteenMinutes
        );
        expect_eq!(
            AnalysisRange::parse("30d").expect("30d"),
            AnalysisRange::ThirtyDays
        );
        expect_true!(AnalysisRange::parse("year").is_err());

        let ts = Utc
            .with_ymd_and_hms(2026, 8, 21, 5, 7, 9)
            .single()
            .expect("timestamp");
        expect_eq!(
            TimeGranularity::Minute.format_bucket(ts),
            "2026-08-21T05:07:00Z"
        );
        expect_eq!(
            TimeGranularity::Hour.format_bucket(ts),
            "2026-08-21T05:00:00Z"
        );
        expect_eq!(TimeGranularity::Day.format_bucket(ts), "2026-08-21");
    }

    #[gtest]
    fn granularity_matches_presets_and_boundaries() {
        use TimeGranularity::{Day, Hour, Minute};
        // The duration rule must reproduce the legacy per-preset mapping.
        for range in [
            AnalysisRange::FifteenMinutes,
            AnalysisRange::OneHour,
            AnalysisRange::TwentyFourHours,
            AnalysisRange::SevenDays,
            AnalysisRange::ThirtyDays,
        ] {
            expect_eq!(
                TimeGranularity::for_window(range.duration()),
                range_expected_granularity(range)
            );
        }
        expect_eq!(TimeGranularity::for_window(Duration::hours(6)), Minute);
        expect_eq!(
            TimeGranularity::for_window(Duration::hours(6) + Duration::seconds(1)),
            Hour
        );
        expect_eq!(TimeGranularity::for_window(Duration::hours(72)), Hour);
        expect_eq!(
            TimeGranularity::for_window(Duration::hours(72) + Duration::seconds(1)),
            Day
        );
        expect_eq!(TimeGranularity::for_window(Duration::days(365)), Day);
    }

    #[gtest]
    fn parses_kind() {
        expect_eq!(
            AnalysisKind::parse("chat").expect("chat"),
            AnalysisKind::Chat
        );
        expect_eq!(
            AnalysisKind::parse("embedding").expect("embedding"),
            AnalysisKind::Embedding
        );
        expect_true!(AnalysisKind::parse("rerank").is_err());
    }

    #[gtest]
    fn normalize_tag_key_trims_and_drops_empty() {
        expect_eq!(normalize_tag_key(None), None);
        expect_eq!(normalize_tag_key(Some(String::new())), None);
        expect_eq!(normalize_tag_key(Some("   ".to_string())), None);
        expect_eq!(
            normalize_tag_key(Some("  feature ".to_string())),
            Some("feature".to_string())
        );
    }
}
