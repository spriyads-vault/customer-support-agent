"""
Configuration management for the Customer Support Intelligence Agent.

Provides environment-aware configuration with cascading overrides:
defaults -> .env file -> environment variables -> CLI flags.
Includes environment-specific presets for dev, staging, and production.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

__all__ = [
    "AgentConfig",
    "load_config",
    "configure_logging",
    "ENVIRONMENT_DEFAULTS",
]

# Environment-specific default overrides keyed by environment name.
# These are applied on top of the AgentConfig defaults when loading config.
ENVIRONMENT_DEFAULTS: dict[str, dict[str, Any]] = {
    "dev": {
        "cache_enabled": False,
        "online_evals_enabled": False,
        "log_level": "DEBUG",
        "rate_limit_rpm": 10,
        "tracing_sample_rate": 1.0,
    },
    "staging": {
        "cache_enabled": True,
        "online_evals_enabled": True,
        "log_level": "INFO",
        "rate_limit_rpm": 30,
        "tracing_sample_rate": 1.0,
    },
    "prod": {
        "cache_enabled": True,
        "online_evals_enabled": True,
        "log_level": "INFO",
        "rate_limit_rpm": 50,
        "tracing_sample_rate": 1.0,
    },
}


class AgentConfig(BaseModel):
    """Runtime configuration for the Customer Support Intelligence Agent.

    All settings can be overridden via environment variables prefixed with
    ``AGENT_`` (e.g., ``AGENT_ENVIRONMENT=prod``). The configuration is
    validated by Pydantic at construction time.

    Attributes:
        environment: Deployment environment (dev/staging/prod).
        main_model: Anthropic model ID for the primary agent.
        judge_model: Anthropic model ID for evaluation judges and insights.
        max_tokens: Maximum tokens per Anthropic API response.
        temperature: Sampling temperature for the primary model.
        rate_limit_rpm: Maximum requests per minute to the Anthropic API.
        rate_limit_tpm: Maximum tokens per minute to the Anthropic API.
        cache_enabled: Whether to cache agent responses in memory.
        cache_ttl_seconds: Time-to-live for cached responses in seconds.
        tracing_enabled: Whether LangSmith tracing is active.
        tracing_sample_rate: Fraction of requests to trace (1.0 = all).
        online_evals_enabled: Whether to run online evaluators on every request.
        log_level: Python logging level.
        langsmith_project: LangSmith project name for trace grouping.
    """

    environment: Literal["dev", "staging", "prod"] = "dev"
    main_model: str = "claude-3-5-sonnet-20241022"
    judge_model: str = "claude-3-5-haiku-20241022"
    max_tokens: int = 1024
    temperature: float = 0.0
    rate_limit_rpm: int = 50
    rate_limit_tpm: int = 40000
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    tracing_enabled: bool = True
    tracing_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    online_evals_enabled: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    langsmith_project: str = "customer-support-agent"


def load_config(
    env_override: str | None = None,
    **kwargs: Any,
) -> AgentConfig:
    """Load agent configuration with cascading overrides.

    The loading order is:
    1. Hardcoded defaults in AgentConfig.
    2. Values from .env file (loaded via python-dotenv).
    3. ``AGENT_*`` environment variables.
    4. Environment-specific presets from ``ENVIRONMENT_DEFAULTS``.
    5. Explicit ``kwargs`` overrides (e.g., from CLI flags).

    Args:
        env_override: Force a specific environment instead of reading from
            the ``AGENT_ENVIRONMENT`` variable. Useful for CLI ``--env`` flag.
        **kwargs: Arbitrary field overrides applied last.

    Returns:
        A fully validated AgentConfig instance.

    Raises:
        pydantic.ValidationError: If the resulting configuration is invalid.
    """
    # Step 1-2: load .env file (does not overwrite existing env vars)
    load_dotenv()

    # Step 3: read AGENT_* environment variables into a dict
    env_values: dict[str, Any] = {}
    env_mapping: dict[str, str] = {
        "AGENT_ENVIRONMENT": "environment",
        "AGENT_MODEL": "main_model",
        "AGENT_JUDGE_MODEL": "judge_model",
        "AGENT_RATE_LIMIT_RPM": "rate_limit_rpm",
        "AGENT_CACHE_ENABLED": "cache_enabled",
        "AGENT_LOG_LEVEL": "log_level",
        "LANGSMITH_PROJECT": "langsmith_project",
    }

    for env_var, config_field in env_mapping.items():
        value = os.environ.get(env_var)
        if value is not None:
            # Convert string booleans and integers
            if config_field == "cache_enabled":
                env_values[config_field] = value.lower() in ("true", "1", "yes")
            elif config_field == "rate_limit_rpm":
                env_values[config_field] = int(value)
            else:
                env_values[config_field] = value

    # Step 4: determine the target environment
    if env_override is not None:
        env_values["environment"] = env_override
    environment = env_values.get("environment", "dev")

    # Apply environment-specific defaults (only for fields not already set)
    env_defaults = ENVIRONMENT_DEFAULTS.get(environment, {})
    for key, default_value in env_defaults.items():
        if key not in env_values and key not in kwargs:
            env_values[key] = default_value

    # Step 5: merge kwargs on top of everything
    env_values.update(kwargs)

    return AgentConfig(**env_values)


def configure_logging(config: AgentConfig) -> logging.Logger:
    """Set up structured logging based on the agent configuration.

    Configures a logger named ``customer-support-agent`` with a JSON-like
    formatter that includes timestamp, level, and message fields. The log
    level is determined by ``config.log_level``.

    Args:
        config: The agent configuration specifying the log level.

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger("customer-support-agent")
    logger.setLevel(getattr(logging, config.log_level))

    # Avoid adding duplicate handlers on repeated calls
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(getattr(logging, config.log_level))
        formatter = _StructuredFormatter()
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


class _StructuredFormatter(logging.Formatter):
    """JSON-structured log formatter for production observability.

    Emits log records as single-line JSON objects with consistent field names,
    making them parseable by log aggregation systems.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as a JSON-structured string.

        Args:
            record: The log record to format.

        Returns:
            A single-line JSON string representing the log entry.
        """
        import json
        from datetime import datetime, timezone

        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }

        # Include any extra fields attached to the record
        for key in ("ticket_id", "intent", "latency_ms", "environment", "trace_id"):
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value

        return json.dumps(log_entry)
