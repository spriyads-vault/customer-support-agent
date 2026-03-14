# Multi-stage Dockerfile for the Customer Support Intelligence Agent.
# Stage 1 (builder): installs Python dependencies into a virtual environment.
# Stage 2 (runtime): copies the venv and application code into a slim image.
# Runs as a non-root user and exposes a health check endpoint at /health.

# ---------------------------------------------------------------------------
# Stage 1: Builder
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies first (layer caching optimisation)
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Copy application source
COPY src/ ./src/
COPY evals/ ./evals/
COPY scripts/ ./scripts/

# ---------------------------------------------------------------------------
# Stage 2: Runtime
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Security: run as non-root user
RUN groupadd --gid 1000 agent && \
    useradd --uid 1000 --gid agent --shell /bin/bash --create-home agent

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY --chown=agent:agent src/ ./src/
COPY --chown=agent:agent evals/ ./evals/
COPY --chown=agent:agent scripts/ ./scripts/
COPY --chown=agent:agent pyproject.toml ./

# Configuration via environment variables (no secrets baked into the image)
ENV AGENT_ENVIRONMENT=prod \
    AGENT_LOG_LEVEL=INFO \
    LANGSMITH_TRACING_V2=true \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Expose health check port
EXPOSE 8080

# Health check: lightweight HTTP GET against the built-in health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8080/health'); assert r.status_code == 200" || exit 1

# Switch to non-root user
USER agent

# Default command: run the agent CLI
CMD ["python", "scripts/run_agent.py", "serve", "--port", "8080"]
