"""
Core agent logic for the Customer Support Intelligence Agent.

Contains the CustomerSupportAgent class which orchestrates the full ticket
processing pipeline: intent classification, knowledge retrieval, response
drafting, and conditional escalation. All interactions with the Anthropic API
use the async tool_use loop pattern.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from typing import Any

import anthropic

from agent.config import AgentConfig, load_config
from agent.models import AgentResponse, SupportTicket, ToolResult
from agent.observability import trace_agent_run, trace_llm_call, trace_tool_call
from agent.prompts import PROMPT_VERSION, SYSTEM_PROMPT
from agent.tools import TOOL_DEFINITIONS, execute_tool

__all__ = ["CustomerSupportAgent"]

logger = logging.getLogger("customer-support-agent")


# ---------------------------------------------------------------------------
# In-memory response cache
# ---------------------------------------------------------------------------

_cache: dict[str, tuple[AgentResponse, float]] = {}
"""Module-level response cache mapping hash keys to (response, expiry_timestamp)."""


def _cache_key(text: str, model: str) -> str:
    """Generate a deterministic cache key from ticket text and model identifier.

    Args:
        text: The ticket text to hash.
        model: The model identifier to include in the hash.

    Returns:
        A hex-encoded SHA-256 hash string.
    """
    return hashlib.sha256(f"{text}:{model}".encode()).hexdigest()


def _cache_get(key: str) -> AgentResponse | None:
    """Retrieve a cached response if it exists and has not expired.

    Args:
        key: The cache key to look up.

    Returns:
        The cached AgentResponse, or None if the key is missing or expired.
    """
    entry = _cache.get(key)
    if entry is None:
        return None
    response, expiry = entry
    if time.monotonic() > expiry:
        # Entry has expired; remove it
        _cache.pop(key, None)
        return None
    return response


def _cache_set(key: str, response: AgentResponse, ttl: int) -> None:
    """Store a response in the cache with a TTL.

    Args:
        key: The cache key.
        response: The AgentResponse to cache.
        ttl: Time-to-live in seconds.
    """
    _cache[key] = (response, time.monotonic() + ttl)


# ---------------------------------------------------------------------------
# Simple async rate limiter using token bucket pattern
# ---------------------------------------------------------------------------

class _RateLimiter:
    """Async rate limiter using a semaphore-based token bucket.

    Controls the rate of Anthropic API calls to stay within the configured
    requests-per-minute limit. Tokens are replenished at a fixed interval.

    Attributes:
        rpm: Maximum requests per minute.
        _semaphore: Asyncio semaphore controlling concurrent access.
        _interval: Minimum interval between requests in seconds.
        _last_request: Timestamp of the last request.
        _lock: Asyncio lock for thread-safe timestamp updates.
    """

    def __init__(self, rpm: int) -> None:
        """Initialise the rate limiter.

        Args:
            rpm: Maximum requests per minute.
        """
        self.rpm = rpm
        self._semaphore = asyncio.Semaphore(rpm)
        self._interval = 60.0 / max(rpm, 1)
        self._last_request = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Acquire a rate limit slot, waiting if necessary.

        Blocks until a slot is available, enforcing the minimum interval
        between consecutive requests.
        """
        await self._semaphore.acquire()
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request
            if elapsed < self._interval:
                await asyncio.sleep(self._interval - elapsed)
            self._last_request = time.monotonic()

    def release(self) -> None:
        """Release a rate limit slot back to the pool."""
        self._semaphore.release()


# ---------------------------------------------------------------------------
# CustomerSupportAgent
# ---------------------------------------------------------------------------

class CustomerSupportAgent:
    """Main agent class that processes customer support tickets.

    Uses the Anthropic tool_use loop to classify intent, search the knowledge
    base, draft a response, and optionally escalate. Every step is traced
    to LangSmith when tracing is enabled.

    Attributes:
        config: Agent configuration settings.
        client: Async Anthropic API client.
        _rate_limiter: Rate limiter for API calls.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        """Initialise the agent with configuration and API clients.

        Args:
            config: Optional AgentConfig. If not provided, configuration
                is loaded from environment variables and .env file.
        """
        self.config = config or load_config()
        self.client = anthropic.AsyncAnthropic()
        self._rate_limiter = _RateLimiter(self.config.rate_limit_rpm)

        logger.info(
            "CustomerSupportAgent initialised",
            extra={"environment": self.config.environment, "model": self.config.main_model},
        )

    @trace_agent_run
    async def process_ticket(self, ticket: SupportTicket) -> AgentResponse:
        """Process a single support ticket through the full agent pipeline.

        This is the main entry point for ticket processing. It checks the cache,
        runs the agent loop, constructs the response, caches it, and fires
        online evaluations asynchronously.

        Args:
            ticket: The support ticket to process.

        Returns:
            An AgentResponse containing the agent's classification, drafted
            response, and metadata.

        Raises:
            agent.models.AgentError: If the agent loop fails after retries.
        """
        start_time = time.monotonic()
        trace_id: str | None = None

        # Check cache first
        if self.config.cache_enabled:
            cache_key = _cache_key(ticket.text, self.config.main_model)
            cached = _cache_get(cache_key)
            if cached is not None:
                logger.info(
                    "Cache hit for ticket",
                    extra={"ticket_id": ticket.id},
                )
                return cached

        # Run the agent loop
        try:
            response_text, tools_used, intent, confidence, escalated, escalation_reason, \
                knowledge_articles = await self._run_agent_loop(ticket)
        except Exception as exc:
            # On total failure, auto-escalate
            logger.error(
                "Agent loop failed, auto-escalating",
                extra={"ticket_id": ticket.id, "error": str(exc)},
            )
            latency_ms = (time.monotonic() - start_time) * 1000
            return AgentResponse(
                ticket_id=ticket.id,
                response_text=(
                    "We apologise for the inconvenience. Your ticket has been escalated "
                    "to our support team for immediate review. A team member will reach "
                    "out to you shortly."
                ),
                intent="escalation",
                confidence=0.0,
                tools_used=[],
                escalated=True,
                escalation_reason=f"system_error: {str(exc)}",
                latency_ms=latency_ms,
                model=self.config.main_model,
            )

        latency_ms = (time.monotonic() - start_time) * 1000

        agent_response = AgentResponse(
            ticket_id=ticket.id,
            response_text=response_text,
            intent=intent,
            confidence=confidence,
            tools_used=tools_used,
            knowledge_articles=knowledge_articles,
            escalated=escalated,
            escalation_reason=escalation_reason,
            trace_id=trace_id,
            latency_ms=latency_ms,
            model=self.config.main_model,
        )

        # Cache the response
        if self.config.cache_enabled:
            cache_key = _cache_key(ticket.text, self.config.main_model)
            _cache_set(cache_key, agent_response, self.config.cache_ttl_seconds)

        # Fire online evaluations asynchronously (non-blocking)
        if self.config.online_evals_enabled:
            try:
                from agent.online_evals import evaluate_online
                asyncio.create_task(
                    evaluate_online(ticket, agent_response)
                )
            except ImportError:
                logger.debug("Online evals module not available, skipping")

        logger.info(
            "Ticket processed",
            extra={
                "ticket_id": ticket.id,
                "intent": intent,
                "confidence": confidence,
                "latency_ms": latency_ms,
                "escalated": escalated,
            },
        )

        return agent_response

    async def _run_agent_loop(
        self, ticket: SupportTicket
    ) -> tuple[str, list[str], str, float, bool, str | None, list[str]]:
        """Execute the Anthropic tool_use loop for a ticket.

        Sends the ticket to the model with available tools, then iterates
        on tool_use responses until the model emits a final text response
        (end_turn).

        Args:
            ticket: The support ticket to process.

        Returns:
            A tuple of (response_text, tools_used, intent, confidence,
            escalated, escalation_reason, knowledge_articles).
        """
        messages = self._build_messages(ticket)
        tools_used: list[str] = []
        intent = "general"
        confidence = 0.5
        escalated = False
        escalation_reason: str | None = None
        knowledge_articles: list[str] = []

        # Maximum iterations to prevent infinite loops
        max_iterations = 10

        for iteration in range(max_iterations):
            # Rate limiting
            await self._rate_limiter.acquire()
            try:
                response = await self._call_anthropic(messages)
            finally:
                self._rate_limiter.release()

            # Process the response content blocks
            tool_use_blocks = []
            text_content = ""

            for block in response.content:
                if block.type == "text":
                    text_content += block.text
                elif block.type == "tool_use":
                    tool_use_blocks.append(block)

            # If the model wants to use tools, execute them
            if response.stop_reason == "tool_use" and tool_use_blocks:
                # Add the assistant message with all content blocks
                messages.append({"role": "assistant", "content": response.content})

                # Execute each tool and build tool_result messages
                tool_results_content: list[dict[str, Any]] = []

                for tool_block in tool_use_blocks:
                    tool_name = tool_block.name
                    tool_input = tool_block.input  # type: ignore[union-attr]
                    tool_use_id = tool_block.id

                    # Inject ticket_id for escalation tool
                    if tool_name == "escalate_ticket" and "ticket_id" not in tool_input:
                        tool_input["ticket_id"] = ticket.id

                    tool_result = await self._execute_tool(tool_name, tool_input)
                    tools_used.append(tool_name)

                    # Extract metadata from tool results
                    if tool_name == "classify_intent" and tool_result.success:
                        intent = tool_result.data.get("intent", "general")
                        confidence = tool_result.data.get("confidence", 0.5)

                    if tool_name == "search_knowledge_base" and tool_result.success:
                        articles = tool_result.data.get("articles", [])
                        knowledge_articles = [a.get("id", "") for a in articles]

                    if tool_name == "escalate_ticket" and tool_result.success:
                        escalated = True
                        escalation_reason = tool_result.data.get("reason", "")

                    # Build tool_result content block
                    result_content = json.dumps(
                        {"success": tool_result.success, "data": tool_result.data,
                         "error": tool_result.error}
                    )
                    tool_results_content.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result_content,
                    })

                # Add user message with all tool results
                messages.append({"role": "user", "content": tool_results_content})

            elif response.stop_reason == "end_turn":
                # Model has finished -- extract the final text
                return (
                    text_content.strip(),
                    tools_used,
                    intent,
                    confidence,
                    escalated,
                    escalation_reason,
                    knowledge_articles,
                )
            else:
                # Unexpected stop reason -- break and use whatever text we have
                logger.warning(
                    "Unexpected stop_reason: %s at iteration %d",
                    response.stop_reason,
                    iteration,
                )
                break

        # If we exhausted iterations, return the last text content we have
        return (
            text_content.strip() if text_content else (
                "Thank you for reaching out. Our team is reviewing your request "
                "and will follow up shortly."
            ),
            tools_used,
            intent,
            confidence,
            escalated,
            escalation_reason,
            knowledge_articles,
        )

    @trace_llm_call
    async def _call_anthropic(
        self,
        messages: list[dict[str, Any]],
    ) -> Any:
        """Make a single call to the Anthropic API with retry logic.

        Retries on rate limit (429) errors with exponential backoff and on
        server errors (5xx) with linear backoff.

        Args:
            messages: The message history to send.

        Returns:
            The Anthropic API response object.

        Raises:
            anthropic.APIError: If all retries are exhausted.
        """
        max_retries = 3
        base_delay = 1.0

        for attempt in range(max_retries + 1):
            try:
                response = await self.client.messages.create(
                    model=self.config.main_model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=SYSTEM_PROMPT,
                    tools=TOOL_DEFINITIONS,
                    messages=messages,
                )
                return response

            except anthropic.RateLimitError:
                if attempt < max_retries:
                    # Exponential backoff: 1s, 2s, 4s
                    delay = base_delay * (2 ** attempt)
                    logger.warning(
                        "Rate limited by Anthropic, retrying in %.1fs (attempt %d/%d)",
                        delay, attempt + 1, max_retries,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise

            except anthropic.InternalServerError:
                if attempt < max_retries:
                    # Linear backoff: 2s
                    delay = 2.0
                    logger.warning(
                        "Anthropic server error, retrying in %.1fs (attempt %d/%d)",
                        delay, attempt + 1, max_retries,
                    )
                    await asyncio.sleep(delay)
                else:
                    raise

        # Should not reach here, but satisfy type checker
        raise anthropic.APIError(message="Exhausted retries", request=None, body=None)  # type: ignore[call-arg]

    @trace_tool_call
    async def _execute_tool(
        self, tool_name: str, tool_input: dict[str, Any]
    ) -> ToolResult:
        """Execute a single tool and return the result.

        Dispatches the tool call to the tools module and wraps execution
        in error handling. Tool implementations are synchronous, so this
        method runs them directly (they do no I/O).

        Args:
            tool_name: The name of the tool to execute.
            tool_input: The input arguments for the tool.

        Returns:
            A ToolResult with the tool's output or error information.
        """
        try:
            result = execute_tool(tool_name, tool_input)
            return result
        except Exception as exc:
            logger.error(
                "Tool execution failed: %s - %s", tool_name, str(exc),
            )
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unexpected error: {str(exc)}",
            )

    def _build_messages(self, ticket: SupportTicket) -> list[dict[str, Any]]:
        """Build the initial message list for the Anthropic API call.

        Constructs a user message containing the ticket details in a
        structured format that the model can parse.

        Args:
            ticket: The support ticket to convert into messages.

        Returns:
            A list containing a single user message with the ticket details.
        """
        ticket_content = (
            f"Support Ticket ID: {ticket.id}\n"
            f"Customer ID: {ticket.customer_id or 'Anonymous'}\n"
            f"Channel: {ticket.channel}\n"
            f"Priority: {ticket.priority or 'Not specified'}\n"
            f"---\n"
            f"{ticket.text}"
        )
        return [{"role": "user", "content": ticket_content}]

    async def process_batch(
        self, tickets: list[SupportTicket], max_concurrency: int | None = None
    ) -> list[AgentResponse]:
        """Process multiple tickets concurrently with controlled concurrency.

        Uses an asyncio.Semaphore to cap concurrent requests, analogous to
        GPU batch size in inference workloads.

        Args:
            tickets: List of support tickets to process.
            max_concurrency: Maximum number of concurrent ticket processing
                tasks. Defaults to the configured rate_limit_rpm.

        Returns:
            List of AgentResponse objects in the same order as input tickets.
        """
        concurrency = max_concurrency or self.config.rate_limit_rpm
        semaphore = asyncio.Semaphore(concurrency)

        async def _process_with_semaphore(ticket: SupportTicket) -> AgentResponse:
            async with semaphore:
                return await self.process_ticket(ticket)

        tasks = [_process_with_semaphore(t) for t in tickets]
        return list(await asyncio.gather(*tasks))
