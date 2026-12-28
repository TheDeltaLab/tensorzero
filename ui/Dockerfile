# Global build args
ARG DEBUG_BUILD=0

# ========== base ==========

FROM node:24-trixie-slim AS base

RUN npm install -g pnpm@10.33.0

# ========== development-dependencies-env ==========

FROM base AS development-dependencies-env

WORKDIR /app

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY ui/package.json ./ui/
COPY crates/tensorzero-node/package.json ./crates/tensorzero-node/

RUN pnpm install --frozen-lockfile

# ========== production-dependencies-env ==========

FROM base AS production-dependencies-env

WORKDIR /app

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY ui/package.json ./ui/
COPY crates/tensorzero-node/package.json ./crates/tensorzero-node/

RUN pnpm install --frozen-lockfile --prod

# ========== tensorzero-node-build-env ==========

FROM rust:1.94.0 AS tensorzero-node-build-env
ARG DEBUG_BUILD
# Cap cargo parallelism: the CI runner is an 8-core VM shared by concurrent
# image builds, and uncapped parallel rustc exhausted it (Delta-AI fork).
ARG CARGO_BUILD_JOBS=4
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS}
# Cargo uses Git for the private observability dependency. Read the optional
# BuildKit secret only during the native build, never into a cached layer.
ENV CARGO_NET_GIT_FETCH_WITH_CLI=true
RUN git config --global credential.https://github.com.helper \
    '!f() { if [ "$1" = get ] && [ -s /run/secrets/git_token ]; then echo username=x-access-token; printf "password=%s\n" "$(cat /run/secrets/git_token)"; fi; }; f'

# Install Node.js 24 (required by @napi-rs/cli v3)
RUN curl -fsSL https://deb.nodesource.com/setup_24.x | bash - && \
    apt-get install -y nodejs && \
    rm -rf /var/lib/apt/lists/*
RUN npm install -g pnpm@10.33.0

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml /build/
COPY crates/ /build/crates/
WORKDIR /build/crates/tensorzero-node

RUN --mount=type=secret,id=git_token,required=false \
    --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/build/crates/target,sharing=locked \
    pnpm install --frozen-lockfile && if [ "$DEBUG_BUILD" = "1" ]; then pnpm run build:debug; else pnpm run build; fi

# ========== build-env ==========

FROM base AS build-env

WORKDIR /app

# Copy dependencies from development-dependencies-env
COPY --from=development-dependencies-env /app/node_modules /app/node_modules
COPY --from=development-dependencies-env /app/ui/node_modules* /app/ui/node_modules
# Copy tensorzero-node binding
COPY --from=tensorzero-node-build-env /build/crates/tensorzero-node/dist /app/crates/tensorzero-node/dist
COPY --from=tensorzero-node-build-env /build/crates/tensorzero-node/index.cjs /app/crates/tensorzero-node/index.cjs
COPY --from=tensorzero-node-build-env /build/crates/tensorzero-node/*linux*.node /app/crates/tensorzero-node/

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY crates/tensorzero-node/package.json ./crates/tensorzero-node/
COPY ui/ ./ui/

RUN pnpm --filter=tensorzero-ui run build

# ========== ui ==========

FROM debian:trixie-slim AS ui
COPY --from=base /usr/local/bin/node /usr/local/bin/node

RUN useradd -m -s /bin/sh ui

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends bash ca-certificates libstdc++6 wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy package.json files for workspace structure
COPY package.json ./
COPY ui/package.json ./ui/
COPY crates/tensorzero-node/package.json ./crates/tensorzero-node/

# Copy production dependencies
COPY --from=production-dependencies-env /app/node_modules /app/node_modules
COPY --from=production-dependencies-env /app/ui/node_modules /app/ui/node_modules

# Copy the built UI
COPY --from=build-env /app/ui/build /app/ui/build

# Copy tensorzero-node bindings for runtime (from build-env which has complete node modules)
COPY --from=build-env /app/crates/tensorzero-node/index.cjs /app/ui/build/index.cjs
COPY --from=build-env /app/crates/tensorzero-node/*.node /app/ui/build/

# Copy entrypoint script
# The entrypoint runs react-router-serve directly from ui/node_modules.
COPY ./ui/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

USER ui

EXPOSE 3721

ENV HOST=0.0.0.0
ENV NODE_ENV=production
ENV PORT=3721
ENV RUST_LOG=warn

ENTRYPOINT ["./entrypoint.sh"]
HEALTHCHECK --start-period=10s --start-interval=1s --timeout=1s CMD wget --no-verbose --tries=1 --spider http://localhost:3721/health
