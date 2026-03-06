"""
LangSmith tracing decorators and observability helpers.

Provides decorators for tracing agent runs, tool calls, and LLM calls
to LangSmith. Uses contextvars for propagating the current trace context
through async call chains so that child spans nest correctly under the
root agent span.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar
from uuid import uuid4

from agent.config import AgentConfig
from agent.models import SupportTicket
from agent.prompts import PROMPT_VERSION

__all__ = [
    "get_langsmith_client",
    "trace_agent_run",
    "trace_tool_call",
    "trace_llm_call",
    "build_run_metadata",
    "get_trace_url",
    "TracingContext",
]

logger = logging.getLogger("customer-support-agent")

# Context variable to hold the current LangSmith RunTree for nested spans
_current_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_run_id", default=None
)
_current_project: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_project", default=None
)

F = TypeVar("F", bound=Callable[..., Any])


def get_langsmith_client() -> Any:
    """Create and return a LangSmith Client instance.

    Reads the LANGSMITH_API_KEY from environment variables. If the key
    is not set, returns None and logs a warning.

    Returns:
        A langsmith.Client instance, or None if credentials are unavailable.
    """
    api_key = os.environ.get("LANGSMITH_API_KEY")
    if not api_key:
        logger.warning(
            "LANGSMITH_API_KEY not set. Tracing will be disabled."
        )
        return None

    try:
        import langsmith
        return langsmith.Client()
    except Exception as exc:
        logger.warning("Failed to create LangSmith client: %s", exc)
        return None


def build_run_metadata(
    ticket: SupportTicket,
    config: AgentConfig,
    intent: str | None = None,
    confidence: float | None = None,
    escalated: bool = False,
    cache_hit: bool = False,
    tools_used: list[str] | None = None,
) -> dict[str, Any]:
    """Build structured metadata dict for LangSmith runs.

    This metadata is attached to every root-level trace to enable filtering
    and analysis in the LangSmith dashboard.

    Args:
        ticket: The support ticket being processed.
        config: The agent configuration.
        intent: The classified intent (populated after classification step).
        confidence: The classification confidence (populated after classification).
        escalated: Whether the ticket was escalated.
        cache_hit: Whether the response was served from cache.
        tools_used: List of tool names invoked during processing.

    Returns:
        A flat dictionary of metadata suitable for LangSmith run attachment.
    """
    return {
        "ticket_id": ticket.id,
        "customer_id": ticket.customer_id,
        "channel": ticket.channel,
        "environment": config.environment,
        "model": config.main_model,
        "prompt_version": PROMPT_VERSION,
        "intent": intent,
        "confidence": confidence,
        "escalated": escalated,
        "cache_hit": cache_hit,
        "tools_used": tools_used or [],
    }


def get_trace_url(run_id: str, project: str = "customer-support-agent") -> str:
    """Construct a LangSmith trace URL for a given run.

    Args:
        run_id: The unique run identifier.
        project: The LangSmith project name.

    Returns:
        A URL string pointing to the trace in the LangSmith dashboard.
    """
    return f"https://smith.langchain.com/o/default/projects/p/{project}/r/{run_id}"


class TracingContext:
    """Context manager for creating nested LangSmith spans.

    Manages the lifecycle of a LangSmith run (span), including creation,
    output attachment, and finalisation. Uses contextvars to propagate the
    parent run ID to child spans.

    Attributes:
        name: The name of the span.
        run_type: The type of run (chain, tool, llm).
        inputs: Input data for the span.
        metadata: Additional metadata for the span.
        run_id: The unique ID of this run.
    """

    def __init__(
        self,
        name: str,
        run_type: str = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        project_name: str | None = None,
    ) -> None:
        """Initialise the tracing context.

        Args:
            name: Display name for the span in LangSmith.
            run_type: Run type (chain, tool, llm, evaluator).
            inputs: Input data to record on the span.
            metadata: Metadata to attach to the span.
            tags: Tags for filtering in the LangSmith UI.
            project_name: LangSmith project name override.
        """
        self.name = name
        self.run_type = run_type
        self.inputs = inputs or {}
        self.metadata = metadata or {}
        self.tags = tags or []
        self.project_name = project_name
        self.run_id = str(uuid4())
        self._parent_run_id: str | None = None
        self._token: contextvars.Token[str | None] | None = None
        self._start_time: float = 0.0
        self._client: Any = None

    def __enter__(self) -> "TracingContext":
        """Enter the tracing context and create the LangSmith run.

        Returns:
            Self, for use in ``with`` statements.
        """
        self._start_time = time.monotonic()
        self._parent_run_id = _current_run_id.get()

        # Set this run as the current run for child spans
        self._token = _current_run_id.set(self.run_id)

        # Try to create the run in LangSmith
        self._client = get_langsmith_client()
        if self._client is not None:
            try:
                project = self.project_name or _current_project.get() or "customer-support-agent"
                self._client.create_run(
                    name=self.name,
                    run_type=self.run_type,
                    inputs=self.inputs,
                    run_id=self.run_id,
                    parent_run_id=self._parent_run_id,
                    project_name=project,
                    tags=self.tags,
                    extra={"metadata": self.metadata},
                    start_time=datetime.now(timezone.utc),
                )
            except Exception as exc:
                logger.debug("Failed to create LangSmith run: %s", exc)

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit the tracing context and finalise the LangSmith run.

        Args:
            exc_type: Exception type, if an exception occurred.
            exc_val: Exception value, if an exception occurred.
            exc_tb: Exception traceback, if an exception occurred.
        """
        # Restore parent run context
        if self._token is not None:
            _current_run_id.reset(self._token)

        latency_ms = (time.monotonic() - self._start_time) * 1000

        if self._client is not None:
            try:
                error = str(exc_val) if exc_val else None
                self._client.update_run(
                    run_id=self.run_id,
                    end_time=datetime.now(timezone.utc),
                    outputs=self._outputs if hasattr(self, "_outputs") else {},
                    error=error,
                    extra={"metadata": {**self.metadata, "latency_ms": latency_ms}},
                )
            except Exception as exc:
                logger.debug("Failed to update LangSmith run: %s", exc)

    def set_outputs(self, outputs: dict[str, Any]) -> None:
        """Attach output data to the span before exiting.

        Args:
            outputs: Output data to record on the span.
        """
        self._outputs = outputs


def trace_agent_run(func: F) -> F:
    """Decorator for the top-level agent process_ticket method.

    Creates a root LangSmith run of type "chain" that encompasses the
    entire ticket processing pipeline. Attaches ticket metadata, intent,
    confidence, and other run details.

    Args:
        func: The async function to wrap (expected to be process_ticket).

    Returns:
        The wrapped function with LangSmith tracing.
    """
    @functools.wraps(func)
    async def wrapper(self: Any, ticket: SupportTicket, *args: Any, **kwargs: Any) -> Any:
        config: AgentConfig = self.config
        run_id = str(uuid4())

        # Set run context for child spans
        token = _current_run_id.set(run_id)
        project_token = _current_project.set(config.langsmith_project)

        start_time = time.monotonic()
        client = get_langsmith_client() if config.tracing_enabled else None

        # Create root run
        if client is not None:
            try:
                client.create_run(
                    name="customer_support_agent",
                    run_type="chain",
                    inputs={"ticket": ticket.model_dump(mode="json")},
                    run_id=run_id,
                    project_name=config.langsmith_project,
                    tags=[config.environment],
                    extra={"metadata": build_run_metadata(ticket, config)},
                    start_time=datetime.now(timezone.utc),
                )
            except Exception as exc:
                logger.debug("Failed to create root LangSmith run: %s", exc)

        try:
            result = await func(self, ticket, *args, **kwargs)

            # Update the result with trace_id
            if hasattr(result, "trace_id"):
                object.__setattr__(result, "trace_id", run_id)

            # Finalise run
            if client is not None:
                try:
                    metadata = build_run_metadata(
                        ticket, config,
                        intent=getattr(result, "intent", None),
                        confidence=getattr(result, "confidence", None),
                        escalated=getattr(result, "escalated", False),
                        tools_used=getattr(result, "tools_used", []),
                    )
                    metadata["latency_ms"] = (time.monotonic() - start_time) * 1000

                    client.update_run(
                        run_id=run_id,
                        end_time=datetime.now(timezone.utc),
                        outputs=result.model_dump(mode="json") if hasattr(result, "model_dump") else {},
                        extra={"metadata": metadata},
                        tags=[config.environment, getattr(result, "intent", "unknown")],
                    )
                except Exception as exc:
                    logger.debug("Failed to update root LangSmith run: %s", exc)

            return result

        except Exception as exc:
            # Record error on the run
            if client is not None:
                try:
                    client.update_run(
                        run_id=run_id,
                        end_time=datetime.now(timezone.utc),
                        error=str(exc),
                    )
                except Exception as update_exc:
                    logger.debug("Failed to record error on LangSmith run: %s", update_exc)
            raise

        finally:
            _current_run_id.reset(token)
            _current_project.reset(project_token)

    return wrapper  # type: ignore[return-value]


def trace_tool_call(func: F) -> F:
    """Decorator for individual tool executions.

    Creates a child LangSmith run of type "tool" under the current root
    span. Records tool inputs, outputs, latency, and any errors.

    Args:
        func: The async function to wrap (expected to be _execute_tool).

    Returns:
        The wrapped function with LangSmith tracing.
    """
    @functools.wraps(func)
    async def wrapper(self: Any, tool_name: str, tool_input: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        config: AgentConfig = self.config
        parent_run_id = _current_run_id.get()
        run_id = str(uuid4())
        client = get_langsmith_client() if config.tracing_enabled else None

        start_time = time.monotonic()

        # Create child tool run
        if client is not None and parent_run_id is not None:
            try:
                client.create_run(
                    name=tool_name,
                    run_type="tool",
                    inputs=tool_input,
                    run_id=run_id,
                    parent_run_id=parent_run_id,
                    project_name=config.langsmith_project,
                    start_time=datetime.now(timezone.utc),
                )
            except Exception as exc:
                logger.debug("Failed to create tool LangSmith run: %s", exc)

        try:
            result = await func(self, tool_name, tool_input, *args, **kwargs)

            latency_ms = (time.monotonic() - start_time) * 1000

            # Finalise tool run
            if client is not None and parent_run_id is not None:
                try:
                    client.update_run(
                        run_id=run_id,
                        end_time=datetime.now(timezone.utc),
                        outputs=result.model_dump(mode="json") if hasattr(result, "model_dump") else {},
                        extra={"metadata": {"latency_ms": latency_ms}},
                    )
                except Exception as exc:
                    logger.debug("Failed to update tool LangSmith run: %s", exc)

            return result

        except Exception as exc:
            if client is not None and parent_run_id is not None:
                try:
                    client.update_run(
                        run_id=run_id,
                        end_time=datetime.now(timezone.utc),
                        error=str(exc),
                    )
                except Exception as update_exc:
                    logger.debug("Failed to record tool error: %s", update_exc)
            raise

    return wrapper  # type: ignore[return-value]


def trace_llm_call(func: F) -> F:
    """Decorator for Anthropic API calls.

    Creates a child LangSmith run of type "llm" under the current root span.
    Records messages, response content, token counts, and stop reason.

    Args:
        func: The async function to wrap (expected to be _call_anthropic).

    Returns:
        The wrapped function with LangSmith tracing.
    """
    @functools.wraps(func)
    async def wrapper(self: Any, messages: list[dict[str, Any]], *args: Any, **kwargs: Any) -> Any:
        config: AgentConfig = self.config
        parent_run_id = _current_run_id.get()
        run_id = str(uuid4())
        client = get_langsmith_client() if config.tracing_enabled else None

        start_time = time.monotonic()

        # Create child LLM run
        if client is not None and parent_run_id is not None:
            try:
                # Serialise messages for logging (handle non-serialisable content)
                serialisable_messages = _serialise_messages(messages)
                client.create_run(
                    name=config.main_model,
                    run_type="llm",
                    inputs={"messages": serialisable_messages},
                    run_id=run_id,
                    parent_run_id=parent_run_id,
                    project_name=config.langsmith_project,
                    start_time=datetime.now(timezone.utc),
                )
            except Exception as exc:
                logger.debug("Failed to create LLM LangSmith run: %s", exc)

        try:
            result = await func(self, messages, *args, **kwargs)

            latency_ms = (time.monotonic() - start_time) * 1000

            # Finalise LLM run with response metadata
            if client is not None and parent_run_id is not None:
                try:
                    outputs: dict[str, Any] = {
                        "stop_reason": getattr(result, "stop_reason", None),
                    }
                    # Extract text content from response
                    if hasattr(result, "content"):
                        text_parts = []
                        for block in result.content:
                            if hasattr(block, "text"):
                                text_parts.append(block.text)
                            elif hasattr(block, "name"):
                                text_parts.append(f"[tool_use: {block.name}]")
                        outputs["content"] = " ".join(text_parts)

                    # Extract usage
                    if hasattr(result, "usage"):
                        outputs["usage"] = {
                            "input_tokens": getattr(result.usage, "input_tokens", 0),
                            "output_tokens": getattr(result.usage, "output_tokens", 0),
                        }

                    client.update_run(
                        run_id=run_id,
                        end_time=datetime.now(timezone.utc),
                        outputs=outputs,
                        extra={"metadata": {
                            "latency_ms": latency_ms,
                            "stop_reason": getattr(result, "stop_reason", None),
                        }},
                    )
                except Exception as exc:
                    logger.debug("Failed to update LLM LangSmith run: %s", exc)

            return result

        except Exception as exc:
            if client is not None and parent_run_id is not None:
                try:
                    client.update_run(
                        run_id=run_id,
                        end_time=datetime.now(timezone.utc),
                        error=str(exc),
                    )
                except Exception as update_exc:
                    logger.debug("Failed to record LLM error: %s", update_exc)
            raise

    return wrapper  # type: ignore[return-value]


def _serialise_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert message objects to JSON-serialisable dicts.

    Anthropic API message content can include non-serialisable objects
    (e.g., ContentBlock instances). This function converts them to plain
    dicts for LangSmith logging.

    Args:
        messages: List of message dicts, potentially containing non-serialisable
            content blocks.

    Returns:
        A list of fully serialisable message dicts.
    """
    serialised = []
    for msg in messages:
        entry: dict[str, Any] = {"role": msg.get("role", "unknown")}
        content = msg.get("content")

        if isinstance(content, str):
            entry["content"] = content
        elif isinstance(content, list):
            content_parts = []
            for block in content:
                if isinstance(block, dict):
                    content_parts.append(block)
                elif hasattr(block, "model_dump"):
                    content_parts.append(block.model_dump())
                elif hasattr(block, "text"):
                    content_parts.append({"type": "text", "text": block.text})
                elif hasattr(block, "name"):
                    content_parts.append({
                        "type": "tool_use",
                        "name": getattr(block, "name", ""),
                        "id": getattr(block, "id", ""),
                    })
                else:
                    content_parts.append(str(block))
            entry["content"] = content_parts
        else:
            entry["content"] = str(content) if content is not None else ""

        serialised.append(entry)
    return serialised
