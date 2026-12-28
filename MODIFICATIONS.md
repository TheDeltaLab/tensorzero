# MODIFICATIONS.md

This file tracks modifications to **non-source-code files** in this fork.

Source code files (`.rs`, `.ts`, `.tsx`, `.py`, `.js`, `.jsx`, `.css`, `.scss`, `.sql`, `.sh`) carry per-file modification notices in their headers and are **not** listed here.

See `NOTICE` for the overall attribution statement.

---

## Modified non-source-code files

- `crates/Cargo.toml`, `crates/Cargo.lock` — Update the internal observability crate for the reserved code and employee attributes.

- `docs/integrations/model-providers/gcp-vertex-ai-gemini.mdx`, `docs/gateway/configuration-reference.mdx`, `examples/guides/providers/gcp-vertex-ai-gemini/config/api-key.toml` — Document and demonstrate Vertex Gemini API key authentication for online inference.

- `examples/guides/synapse-compat/config/tensorzero.toml` — Alias `qwen3.7-text-rerank` to DashScope rerank (`alibaba` provider), which honors forwarded `instruct` / `return_documents` (Delta-AI fork).
- `docs/integrations/model-providers/openrouter.mdx` — Document `POST /v1/systemone` for TypeSafe Jev via OpenRouter (Delta-AI fork).
- `examples/guides/synapse-compat/config/tensorzero.toml` — Alias `jev`, `jev-latest`, and `jev-1.13` to OpenRouter System One models (Delta-AI fork).
- `crates/tensorzero-providers/Cargo.toml` — Made the AWS SDK deps and `google-cloud-auth` optional behind new `aws` / `google` cargo features, **off by default**; removed the dead `pyo3` feature/dep (Python SDK stripped in #60) (Delta-AI fork).
- `crates/tensorzero-core/Cargo.toml` — Forward `aws` / `google` provider features to `tensorzero-providers` (off by default); removed the now-unused direct AWS/GCP dependencies, swapped `aws_smithy_types::base64` helpers for the `base64` crate, and removed the dead `pyo3` feature/dep plus the dangling `pyo3_helpers` module declaration (Delta-AI fork).
- `crates/gateway/Cargo.toml` — `aws` / `google` features (off by default) forwarded through `tensorzero-core`, `async-inference`, and `tensorzero-client`; plain `cargo build -p gateway` is now lean (Delta-AI fork).
- `crates/async-inference/Cargo.toml` — Forward `aws` / `google` features (off by default) so lean gateway builds propagate through this crate (Delta-AI fork).
- `crates/tensorzero-client/Cargo.toml` — Forward `aws` / `google` features (off by default); removed the dead `pyo3` feature/dep and stale cargo-machete/cargo-shear ignores (Delta-AI fork).
- `AGENTS.md` — Documented the lean-by-default provider cargo features and the gateway-core-only testing scope (Delta-AI fork).
- `crates/.cargo/config.toml` — e2e/test/run/tsbuild aliases now pass `--features e2e_tests,aws,google` explicitly since provider features are off by default; new `test-e2e-delta` alias for the gateway-core daily-driver subset (Delta-AI fork).
- `crates/tensorzero-http/Cargo.toml`, `crates/tensorzero-types/Cargo.toml`, `crates/tensorzero-inference-types/Cargo.toml` — Removed the dead `pyo3` feature/dep (Python SDK stripped in #60); `tensorzero-types` also swaps `aws-smithy-types` base64 for the `base64` crate so the lean graph drops it entirely (Delta-AI fork).
- `crates/Cargo.toml` — Workspace `unexpected_cfgs` check-cfg allowlist for the leftover `pyo3` / `autopilot-client` cfg references (Delta-AI fork).
- `AGENTS.md` — Added Modification Notice (Delta-AI fork) section.
- `AGENTS.md` — Require `CARGO_TARGET_DIR=~/.tensorzero-cargo-dir` for all `cargo` commands so checkouts/worktrees share one build cache (Delta-AI fork).
- `crates/.config/nextest.toml` — Longer slow-timeout override for the env-gated live-gateway async inference e2e tests (`client::async_inference::tests::e2e`); new `delta` profile selecting the gateway-core subset for daily runs (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/tests.rs` — Mounted the previously-orphaned `async_inference` module (stripped in #60, not re-added when async endpoints returned in #61) (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/auth.rs`, `crates/tensorzero-core/tests/e2e/mcp/` — Deleted orphaned test files left unmounted by the #60 strip (datasets/MCP functionality) (Delta-AI fork).
- `crates/tensorzero-python/tensorzero/tensorzero.pyi` — Type stubs for the async task / status / health gateway methods (Delta-AI fork).
- `CLA.md` — Changed Company from TensorZero, Inc. to Delta-AI; removed legacy hello@tensorzero.com contact.
- `SECURITY.md` — Changed security contact to security@thebrainly.ai.
- `crates/tensorzero-stored-config/src/postgres/migrations/20260622000001_model_aliases.sql` — New model_aliases DB migration table (Delta-AI fork).
- `docs/synapse-migration-plan.md` — Synapse → TensorZero migration plan (Delta-AI fork).
- `docs/superpowers/plans/2026-06-22-model-alias.md` — Model alias implementation plan (Delta-AI fork).
- `.github/workflows/general.yml` — Changed lint-rust from 4-partition `cargo hack --each-feature` to single `cargo clippy --all-features` (Delta-AI fork).
- `.github/workflows/publish-ghcr.yml` — Publish gateway and UI images to GHCR for this fork; runs on self-hosted `tensorzero-ci` runner with host-disk buildx layer cache under `/mnt/runner/buildx-cache` and a persistent named builder (Delta-AI fork). Gateway LTO level is selectable: `push` builds use plain `release` (no LTO), release builds use thin LTO, and `workflow_dispatch` accepts `lto` (none/thin/fat) and `ref` inputs; non-default LTO builds get `-thin`/`-fat` image tag suffixes. A 03:00 Asia/Shanghai schedule backfills a fat-LTO image for the latest release when missing.
- `crates/gateway/Dockerfile` — Default container bind address `0.0.0.0:3720`; cargo registry/target BuildKit cache mounts for faster rebuilds; `CARGO_BUILD_JOBS=4` default to cap parallelism on the shared CI runner; `PROFILE` defaults to `release` (no LTO) so ad-hoc local builds stay fast — CI passes an explicit `PROFILE` for thin/fat LTO images (Delta-AI fork).
- `package.json`, `ui/package.json`, `pnpm-lock.yaml` — Update UI server and transitive dependencies within compatible release lines. Keep Vite plugins in development dependencies and update Zod to 4.6.6.
- `ui/Dockerfile` — Ship the Node executable with updated Debian libraries and leave package managers in build stages. Read optional Git credentials from BuildKit during the native build. Default UI listen port `3721`; cargo registry/target BuildKit cache mounts in the tensorzero-node build stage; `CARGO_BUILD_JOBS=4` default to cap parallelism on the shared CI runner (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.model_aliases.toml` — E2E alias failover fixtures (Delta-AI fork).
- `examples/guides/synapse-compat/config/tensorzero.toml` — Synapse-compatible `[model_aliases]` for public providers, including Xiaomi MiMo (Delta-AI fork).
- `crates/Cargo.lock` — Workspace lockfile for Synapse-compat auth (bcrypt) and HTTP timeout deps (Delta-AI fork).
- `.github/workflows/modification-notice-check.yml` — Exclude generated ts-rs bindings from header notice check (Delta-AI fork).
- `crates/Cargo.toml` — Added chrono-tz for peak/off-peak cost windows (Delta-AI fork).
- `crates/Cargo.toml` — Added `profile.thin` (thin LTO release build) for faster GHCR image builds (Delta-AI fork).
- `crates/tensorzero-core/Cargo.toml` — Added chrono-tz for peak/off-peak cost windows (Delta-AI fork).
- `docs/operations/track-usage-and-cost.mdx` — Documented per-provider usage pointers, peak windows, pointer lists, token-length tiers, currency, and tag filters (Delta-AI fork).
- `docs/gateway/api-reference/inference-openai-compatible.mdx` — Documented `x-tensorzero-*` header aliases, episode-id header, and `x-tensorzero-tags` (Delta-AI fork).
- `docs/gateway/configuration-reference.mdx` — Documented `usage`, `peak`, `timezone`, `currency`, pointer lists, and token-length tiers (Delta-AI fork).
- `examples/docs/guides/operations/track-usage-and-cost/config/tensorzero.toml` — Peak/off-peak, GLM-5.1-style bucket cost, and CNY examples (Delta-AI fork).
- `crates/tensorzero-http/Cargo.toml` — Added tokio for per-request timeout override (Delta-AI fork).
- `crates/tensorzero-auth/Cargo.toml` — Added bcrypt for imported Synapse API keys (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/tensorzero.toml` — Dummy-backed Synapse-compat load-test gateway config, Postgres observability (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/tensorzero.no-obs.toml` — Same load-test config with observability off (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/tensorzero.postgres.batch.toml` — Postgres batch-write variant of the Synapse-compat load-test config (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/docker-compose.yml` — Dedicated Postgres 16 on host port 5433 for Synapse-compat load tests (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/README.md` — How to run Synapse-compat vegeta concurrency sweeps (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/chat.json` — Load-test body (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/chat-stream.json` — Load-test body (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/chat-long-stream.json` — 40k-thinking + 10k-text streaming chat body (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/messages.json` — Load-test body (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/embeddings.json` — Load-test body (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/rerank.json` — Load-test body (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/completions.json` — Load-test body (Delta-AI fork).
- `crates/tensorzero-core/tests/load/synapse-compat/bodies/responses.json` — Load-test body (Delta-AI fork).
- `.github/workflows/codeql.yml` — Disabled automatic push/PR/scheduled triggers; manual `workflow_dispatch` only (Delta-AI fork).

- `crates/Cargo.toml` — Added `async-inference` workspace member for the async inference API worker (Delta-AI fork).
- `crates/Cargo.lock` — Workspace lockfile updated for the `async-inference` crate and its deps (Delta-AI fork).
- `crates/async-inference/Cargo.toml` — New crate manifest for the async inference durable worker (Delta-AI fork).
- `crates/durable-tools-spawn/Cargo.toml` — Added chrono for task timing reads used by the async inference status endpoint (Delta-AI fork).
- `crates/gateway/Cargo.toml` — Added `async-inference` dependency for the embedded async inference worker (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/async-inference.gateway.toml` — E2E config override enabling `[gateway.async_inference]` for the async inference API tests (Delta-AI fork).
- `crates/Cargo.toml` — Enabled redis `tls-rustls-insecure` feature so `rediss://...#insecure` URLs work for Aliyun Tair, whose TLS cert is signed by an internal CA (Delta-AI fork).
- `crates/.sqlx/query-163a79b376e88675aa684f9d7c9ece4dbcce1e739931950d83e5bb63b9cc7337.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `crates/.sqlx/query-203c3c5c22d937daa6e6e87e1ed5bfd03f309b943b9f60ee3187e57d76cb80c6.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `crates/.sqlx/query-3eb37353d1fed4eddc84bfb252ab9e998911167292de1afdea4cc82266bf918b.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `crates/.sqlx/query-5f9e9a43f47eff49fa1b9db80fa1e61b192425c3315b37fca58ea3be58ee021e.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `crates/.sqlx/query-6c68ff37b0cceda3789e94dbf8c7a34d077f5f852b88d4d6ba82c4c7bd3b266a.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `crates/.sqlx/query-6a3696a3de56d6051d1d47a9bb6748a8d640914b43c1ab07ca5b8e6a0a8ecef3.json` — Regenerated sqlx offline cache for the failed-inference `error` column queries (Delta-AI fork).
- `crates/.sqlx/query-cd05554b23fc43577847556dadd63ce1d9bc9bcbd0b1d61665abcee866c9fd2a.json` — Regenerated sqlx offline cache for the failed-inference `error` column queries (Delta-AI fork).
- `crates/.sqlx/query-c285d5cf693d465e61454a15bc0512656418e71fbadb4a905ab401900d417b95.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `crates/.sqlx/query-d52d769116fa2588c6a1078dd9522333e3824c604cf94fb442e686edc7033c52.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `crates/.sqlx/query-e5a7e556f0c133cddff0613af6d60cf7f13c688d9f80f6aa92112dcb9796e1a2.json` — Regenerated sqlx offline cache for inference storage/protection queries (Delta-AI fork).
- `.github/workflows/general.yml` — Gate lint-rust/rust-build/rust-test/validate-node/validate-python on language-specific path filters in detect-changes (Delta-AI fork).

---

_To add an entry: append a bullet item above. The CI workflow (`modification-notice-check`) will verify that every non-source-code file modified in a PR is listed here._

- `crates/Cargo.toml` — Added `tensorzero-providers` workspace member (Delta-AI fork).
- `crates/Cargo.lock` — Workspace lockfile updated for the `tensorzero-providers` crate (Delta-AI fork).
- `crates/tensorzero-providers/Cargo.toml` — New crate: model provider implementations extracted from `tensorzero-core` so provider-only changes don't recompile all of core (Delta-AI fork).
- `crates/tensorzero-core/Cargo.toml` — Depends on `tensorzero-providers`; forwards the `e2e_tests`/`pyo3` features and enables `test-helpers` in dev-dependencies (Delta-AI fork).
- `crates/tensorzero-optimizers/Cargo.toml` — Depends on `tensorzero-providers` for GCP Vertex Gemini fine-tuning API types (Delta-AI fork).
- `crates/tensorzero-core/src/providers/AGENTS.md` — Moved to `crates/tensorzero-providers/src/providers/AGENTS.md` with the providers split (Delta-AI fork).
- `crates/tensorzero-core/src/providers/CLAUDE.md` — Moved to `crates/tensorzero-providers/src/providers/CLAUDE.md` with the providers split (Delta-AI fork).
- `sdk/go/client.go` — New Go SDK: async-task HTTP client (submit/getTask) (Delta-AI fork).
- `sdk/go/errors.go` — New Go SDK: typed errors (TaskNotFoundError, HTTPError) (Delta-AI fork).
- `sdk/go/sse.go` — New Go SDK: SSE parser over the raw response body (Delta-AI fork).
- `sdk/go/stream.go` — New Go SDK: wire-faithful StreamTask with reconnect/dedup and 410 poll fallback (Delta-AI fork).
- `sdk/go/tasks.go` — New Go SDK: TaskStatus discriminated union types (Delta-AI fork).
- `sdk/go/wait.go` — New Go SDK: WaitForCompletion exponential-backoff polling (Delta-AI fork).
- `sdk/go/sse_test.go` — New Go SDK: SSE parser unit tests (Delta-AI fork).
- `sdk/go/stream_test.go` — New Go SDK: StreamTask unit tests (Delta-AI fork).
- `sdk/go/tasks_test.go` — New Go SDK: task status parsing unit tests (Delta-AI fork).
- `sdk/go/wait_test.go` — New Go SDK: WaitForCompletion unit tests (Delta-AI fork).
- `sdk/go/e2e_test.go` — New Go SDK: env-gated e2e tests (TZ_E2E_GATEWAY + TZ_E2E_KEY required) (Delta-AI fork).
- `sdk/go/go.mod` — New Go SDK submodule `github.com/TheDeltaLab/tensorzero/sdk/go` (Delta-AI fork).
- `sdk/go/README.md` — New Go SDK README (Delta-AI fork).
- `sdk/typescript/.gitignore` — New TypeScript SDK workspace gitignore (node_modules/dist) (Delta-AI fork).
- `sdk/typescript/package.json` — New TypeScript SDK private workspace root (Delta-AI fork).
- `sdk/typescript/pnpm-workspace.yaml` — New TypeScript SDK pnpm workspace (Delta-AI fork).
- `sdk/typescript/pnpm-lock.yaml` — New TypeScript SDK lockfile (Delta-AI fork).
- `sdk/typescript/tsconfig.base.json` — New TypeScript SDK shared tsconfig (Delta-AI fork).
- `sdk/typescript/README.md` — New TypeScript SDK README (Delta-AI fork).
- `sdk/typescript/packages/tensorzero-sdk/package.json` — New package `@thedeltalab/tensorzero-sdk`, published to GitHub Packages (Delta-AI fork).
- `sdk/typescript/packages/tensorzero-sdk/tsconfig.json` — New package tsconfig (Delta-AI fork).
- `sdk/typescript/packages/ai-sdk-provider/package.json` — New package `@thedeltalab/ai-sdk-provider`, published to GitHub Packages (Delta-AI fork).
- `sdk/typescript/packages/ai-sdk-provider/tsconfig.json` — New package tsconfig (Delta-AI fork).
- `.github/workflows/publish-sdk-typescript.yml` — Publish `@delta-ai/tensorzero-sdk` and `@delta-ai/ai-sdk-provider` to Nexus npm-hosted with `NEXUS_NPM_PUBLISH_TOKEN` (`npm-release` environment) on `sdk/ts/v*` tags (Delta-AI fork).
- `crates/Cargo.toml` — Added `opentelemetry-appender-tracing` for OTLP logs export (Delta-AI fork).
- `crates/tensorzero-otel/Cargo.toml` — Added `opentelemetry-appender-tracing` dependency for the tracing-to-OTLP logs bridge (Delta-AI fork).
- `crates/Cargo.lock` — Workspace lockfile updated for `opentelemetry-appender-tracing` (Delta-AI fork).
- `docs/operations/export-opentelemetry-logs.mdx` — Documented `gateway.export.otlp.logs` OTLP logs export (Delta-AI fork).
- `docs/docs.json` — Registered the `operations/export-opentelemetry-logs` nav entry (Delta-AI fork).

- `.github/workflows/client-tests.yml` — Removed the Python PyO3 client pytest steps (Python SDK stripped from the fork).
- `.github/workflows/dispatch-autopilot-e2e.yml` — Deleted workflow (autopilot removed from the fork).
- `.github/workflows/optimization-test-cron.yml` — Deleted workflow (optimization removed from the fork).
- `.github/workflows/slash-command-autopilot-e2e.yml` — Deleted workflow (autopilot removed from the fork).
- `.github/workflows/python-client-build.yml` — Deleted workflow (Python SDK stripped from the fork).
- `crates/.cargo/config.toml` — Removed cargo aliases referencing the deleted evaluations/optimizers/autopilot/durable-tools crates and python load-test packages (Delta-AI fork).
- `crates/tensorzero-client/Cargo.toml` — Dropped the evaluations and tensorzero-optimizers dependencies (Delta-AI fork).
- `crates/tensorzero-error/Cargo.toml` — Removed the optional autopilot-client feature (Delta-AI fork).
- `crates/tensorzero-core/fixtures/client_tests/` — Relocated client smoke-test configs (previously in the deleted tensorzero-client tests) for ClickHouse/Postgres observability startup checks (Delta-AI fork).
- `crates/tensorzero-core/fixtures/config/tensorzero.toml` — Removed [evaluations]/[optimizers] sections and per-function experimentation/evaluators sections from the sample config (Delta-AI fork).
- `crates/tensorzero-core/fixtures/config/tensorzero.test.toml` — Removed [evaluations] section from the test fixture (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions*.toml` — Removed evaluator/experimentation sections from the e2e configs (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.misc.toml` — Batch-writes e2e config retained; evaluations/optimization sections removed (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.models.toml` — Retained model fixtures after the evals/optimization strip (Delta-AI fork).
- `crates/tensorzero-core/fixtures/client_tests/templates/system_template.minijinja` — Client smoke-test template (Delta-AI fork).
- `crates/tensorzero-core/fixtures/client_tests/templates/user_template.minijinja` — Client smoke-test template (Delta-AI fork).
- `crates/tensorzero-core/fixtures/client_tests/test_config.toml` — Client smoke-test config for the ClickHouse observability startup check (Delta-AI fork).
- `crates/tensorzero-core/fixtures/client_tests/test_config_postgres.toml` — Client smoke-test config for the Postgres observability startup check (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions.basic_test.toml` — Removed evaluator/experimentation sections from the e2e config (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions.dynamic_json.toml` — Removed evaluator sections from the e2e config (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions.extract_entities.toml` — Removed evaluator sections from the e2e config (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions.json_success.toml` — Removed evaluator sections from the e2e config (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions.toml` — Removed evaluator/experimentation sections from the e2e config (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions.weather_helper.toml` — Removed evaluator/experimentation sections from the e2e config (Delta-AI fork).
- `crates/tensorzero-core/tests/e2e/config/tensorzero.functions.write_haiku.toml` — Removed evaluator sections from the e2e config (Delta-AI fork).

- `crates/async-inference/Cargo.toml` — Add regression test dependencies for lease isolation during Redis outages.

- `docs/gateway/configuration-reference.mdx` — Documented `[gateway.cleanup]` (`enabled`, `interval_secs`) for the scheduled tag-based payload cleanup feature (Delta-AI fork).

- `crates/.sqlx/query-35f5a3b23ac6f67c5cb2079ac3af556a48ff7a5977c8e922ea46f6513578403e.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-3a13ad79efc4a8ca78efee618e4d52f863a332f2354a72d3a6af7394c1eb6306.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-3e375207f06ad8f3c87804dacb232a92775bfefc106e80c6406007630d03cb30.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-3f528cb252ee27a0a58fba67c84aad230fcca279f8039271bc032d640292473e.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-428c050a96e020f707b5fdf44d5711044b8400d3bde7faedc8aa9cf8be2cda35.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-4ed41f1cdca4bd102a14e6d7c65871e33b84136f18285f23d673f6c1de614097.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-592bc7d24877bad8313156cda53d62029b9543e10b57471359b5e97168e8ac2d.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-5ba1512ac63cae54f22d8843e77dcb65073c6aa1a7e520c005a26f14d0eb7c58.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-5e9af0cc0bfd765519fe3c40b997a739ffc5f406c9223e3ac0f6f952ed48cb0b.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-64313546e5ce09f3ed29a173e85053cb9f412ebc21667cd8fe86d3d0b31ef39d.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-a50d150017b73eb402c90c8a3557cec9ed5c7c8102a74f9318565f49f237dc35.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-a5525fde8bd12a3006c871f373877ee33358f8ad095a35c4829da015761d012e.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-b6a5ee658d1e1a30b37e85436960d8cc4e43477d0a6879595262617043113ddb.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-bd7d5477cf4b5bc650d6f05c70a8bff512a606a1e54cc8dcba87f757a0c86772.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-c5afea1a752f1357a60612512e161503796d74836834575a3bf4be837451feea.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-c79861dd7634addafdd37c81299a3549a5ae57ea6560e176871a0b3f67958b3c.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-c89da02b3b28583c065a22d440cb724c11cc3eb000b1ee423ca0f1e277fcff39.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-cd0e6292b5ad88f00b9dd829fe663971ca3cb8ea2cbc47d87f890d7d6e8d944d.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-e7873d3c49dfbfdf1218827738218c58c5998aaa5288a47fd7d7362e22a6544f.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-e8ebf72e6d2e89cc5da56da8674955561077770ff199dbf173f92cd9b510d96a.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-ef3776cb7fe99915301e863b3cc591938f8f459b424c1c0e7ac3380e95eab1ad.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).
- `crates/.sqlx/query-f7224d415441d3018000525d3f6d319463a71f8e8a3b92649c168f7f9771cfa1.json` — New sqlx offline cache entry for tag-based cleanup queries (Delta-AI fork).

## Formatter baseline for RDS IAM work

- `sdk/go/README.md` — Apply the repository-pinned oxfmt formatter without changing behavior.
- `sdk/typescript/README.md` — Apply the repository-pinned oxfmt formatter without changing behavior.
- `sdk/typescript/packages/ai-sdk-provider/package.json` — Apply the repository-pinned oxfmt formatter without changing behavior.
- `sdk/typescript/packages/tensorzero-sdk/package.json` — Apply the repository-pinned oxfmt formatter without changing behavior.

## Optional RDS IAM authentication

- `crates/tensorzero-core/Cargo.toml` — Add the independent optional AWS RDS IAM signer feature and test clock support.
- `crates/gateway/Cargo.toml` — Forward the optional `aws-rds-iam` feature without enabling model-provider SDKs.
- `crates/Cargo.lock` — Lock the direct IAM signer dependencies already present in the workspace.
- `docs/deployment/postgres.mdx` — Document IAM prerequisites, SQLx token rotation, migration ownership, validation, and rollback.

## Realtime (Gemini Live): OpenAI Realtime endpoint

- `crates/Cargo.toml` — Add the `tokio-tungstenite` workspace dependency (outbound WebSocket client for Gemini Live) and enable axum's `ws` feature for the inbound Realtime WebSocket endpoint (Delta-AI fork).
- `crates/Cargo.lock` — Lock `tokio-tungstenite` / `tungstenite` / `rustls` WebSocket client dependencies for the Realtime endpoint (Delta-AI fork).
- `crates/tensorzero-providers/Cargo.toml` — Depend on `tokio-tungstenite` for the Gemini Live transports (Delta-AI fork).
- `crates/tensorzero-core/Cargo.toml` — Add `tokio-tungstenite` as a dev-dependency for the Realtime e2e WebSocket client (Delta-AI fork).
- `crates/.config/nextest.toml` — Include `test(realtime::)` in the `delta` profile so the Realtime e2e tests run in the gateway-core subset (Delta-AI fork).
