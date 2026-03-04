"""
Customer Support Intelligence Agent.

A production-grade AI agent that processes customer support tickets through a
four-stage pipeline: intent classification, knowledge base retrieval, response
drafting, and conditional escalation. Fully instrumented with LangSmith tracing.
"""

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CustomerSupportAgent",
    "AgentConfig",
    "SupportTicket",
    "AgentResponse",
]


def __getattr__(name: str) -> object:
    """Lazy imports to avoid circular dependencies at module load time."""
    if name == "CustomerSupportAgent":
        from agent.core import CustomerSupportAgent

        return CustomerSupportAgent
    if name == "AgentConfig":
        from agent.config import AgentConfig

        return AgentConfig
    if name in ("SupportTicket", "AgentResponse"):
        from agent import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
