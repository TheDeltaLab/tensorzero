// Modified by Delta-AI under Apache 2.0
#![recursion_limit = "256"]
#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::unwrap_used
)]
mod aggregated_response;
mod async_inference;
mod best_of_n;
mod built_in;
mod cache;
mod clickhouse;
mod common;
mod config;
mod config_editing;
mod cost;
mod db;
mod db_only_boot;
mod dicl;
mod dynamic_variants;
mod endpoints;
mod fallback;
mod feedback;
mod health;
mod howdy;
mod image_url;
mod inference;
mod inference_clickhouse;
mod mixture_of_n;
mod object_storage;
mod openai_compatible;
mod otel;
mod otel_config_headers;
mod otel_export;
mod prometheus;
mod protocol_preservation;
mod provider_tools;
mod providers;
mod proxy;
mod rate_limiting;
mod rate_limiting_startup;
mod raw_response;
mod raw_usage;
mod realtime;
mod render_inferences;
mod retries;
mod streaming_errors;
mod synapse_compat;
mod template;
mod timeouts;
mod utils;
