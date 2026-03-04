"""
Tool definitions and implementations for the Customer Support Intelligence Agent.

Contains four agent tools (classify_intent, search_knowledge_base, draft_response,
escalate_ticket), their Anthropic tool_use JSON schemas, and a mock knowledge base
of 20 articles covering billing, technical, general, and policy topics.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from agent.models import KnowledgeArticle, ToolResult

__all__ = [
    "TOOL_DEFINITIONS",
    "KNOWLEDGE_BASE",
    "classify_intent",
    "search_knowledge_base",
    "draft_response",
    "escalate_ticket",
    "execute_tool",
]

logger = logging.getLogger("customer-support-agent")

# ---------------------------------------------------------------------------
# Anthropic tool_use JSON schemas
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "classify_intent",
        "description": (
            "Classify the customer's intent into one of four categories. "
            "Call this first for every ticket."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticket_text": {
                    "type": "string",
                    "description": "The full text of the customer's support ticket",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Step-by-step reasoning for the classification",
                },
                "intent": {
                    "type": "string",
                    "enum": ["billing", "technical", "general", "escalation"],
                    "description": "The classified intent category",
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "Confidence score for the classification",
                },
            },
            "required": ["ticket_text", "reasoning", "intent", "confidence"],
        },
    },
    {
        "name": "search_knowledge_base",
        "description": (
            "Search the knowledge base for articles relevant to the customer's issue. "
            "Returns the top matching articles."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query derived from the customer's ticket",
                },
                "intent": {
                    "type": "string",
                    "enum": ["billing", "technical", "general", "escalation"],
                    "description": "The classified intent to filter articles",
                },
                "max_results": {
                    "type": "integer",
                    "default": 3,
                    "description": "Maximum number of articles to return",
                },
            },
            "required": ["query", "intent"],
        },
    },
    {
        "name": "draft_response",
        "description": (
            "Draft a customer-facing response based on the classified intent "
            "and retrieved knowledge base articles. The response should be "
            "empathetic, accurate, and actionable."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": ["billing", "technical", "general", "escalation"],
                },
                "relevant_articles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Titles or IDs of relevant KB articles",
                },
                "draft": {
                    "type": "string",
                    "description": "The drafted customer-facing response",
                },
                "tone": {
                    "type": "string",
                    "enum": ["empathetic", "professional", "urgent"],
                    "description": "The tone of the response",
                },
            },
            "required": ["intent", "relevant_articles", "draft", "tone"],
        },
    },
    {
        "name": "escalate_ticket",
        "description": (
            "Escalate a ticket to human review. Use this when the ticket is "
            "ambiguous, high-risk (legal, safety), or the confidence is below 0.7."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The ticket ID to escalate",
                },
                "reason": {
                    "type": "string",
                    "description": "Detailed reason for escalation",
                },
                "severity": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                    "description": "Severity level of the escalation",
                },
                "suggested_team": {
                    "type": "string",
                    "enum": ["billing", "engineering", "legal", "management"],
                    "description": "Suggested team to handle the escalation",
                },
            },
            "required": ["ticket_id", "reason", "severity"],
        },
    },
]

# ---------------------------------------------------------------------------
# Mock Knowledge Base (20 articles)
# ---------------------------------------------------------------------------

KNOWLEDGE_BASE: list[KnowledgeArticle] = [
    # --- Billing (5) ---
    KnowledgeArticle(
        id="KB-001",
        title="Refund Policy and Process",
        content=(
            "Our refund policy allows customers to request a full refund within 30 days "
            "of purchase for any reason. After 30 days, refunds are evaluated on a "
            "case-by-case basis. To request a refund, navigate to Settings > Billing > "
            "Request Refund, or contact our support team. Refunds are processed within "
            "5-7 business days and credited back to the original payment method. "
            "Partial refunds are available for annual subscriptions if the request is "
            "made within 90 days. Enterprise customers should contact their account "
            "manager for refund requests. Please note that refunds for add-on services "
            "are handled separately and may have different timelines. We strive to make "
            "our refund process as smooth as possible and appreciate your patience during "
            "processing."
        ),
        category="billing",
        tags=["refund", "return", "money-back", "billing", "payment"],
    ),
    KnowledgeArticle(
        id="KB-002",
        title="Subscription Plans Overview",
        content=(
            "We offer three subscription tiers: Starter ($29/month), Professional "
            "($79/month), and Enterprise (custom pricing). The Starter plan includes "
            "up to 5 users, 10GB storage, and email support. Professional adds unlimited "
            "users, 100GB storage, priority support, and API access. Enterprise includes "
            "everything in Professional plus SSO, custom integrations, dedicated account "
            "manager, and 99.99% SLA. Annual billing provides a 20% discount on all plans. "
            "You can upgrade or downgrade at any time from Settings > Subscription. "
            "Downgrades take effect at the end of the current billing cycle. Upgrades "
            "are prorated and take effect immediately. All plans include a 14-day free trial."
        ),
        category="billing",
        tags=["plans", "pricing", "upgrade", "subscription", "downgrade", "trial"],
    ),
    KnowledgeArticle(
        id="KB-003",
        title="Payment Methods and Updates",
        content=(
            "We accept Visa, Mastercard, American Express, and PayPal for subscription "
            "payments. To update your payment method, go to Settings > Billing > Payment "
            "Methods. You can add multiple payment methods and set a default. If a payment "
            "fails, we retry automatically after 3, 7, and 14 days. After three failed "
            "attempts, the account enters a grace period of 7 days before suspension. "
            "Wire transfers are available for Enterprise annual plans (minimum $5,000). "
            "All payment data is encrypted using PCI DSS Level 1 compliant systems. "
            "You will receive email notifications for all payment events including "
            "successful charges, failed attempts, and upcoming renewals."
        ),
        category="billing",
        tags=["payment", "credit-card", "billing", "paypal", "wire-transfer"],
    ),
    KnowledgeArticle(
        id="KB-004",
        title="Understanding Your Invoice",
        content=(
            "Invoices are generated on the first day of each billing cycle and are "
            "available in Settings > Billing > Invoices. Each invoice includes a "
            "breakdown of charges: base subscription fee, any add-on services, "
            "usage-based charges (if applicable), and applicable taxes. Invoices are "
            "sent via email in PDF format. You can download invoices for any previous "
            "billing period from your account dashboard. For Enterprise customers, "
            "invoices can be customised with purchase order numbers, billing addresses, "
            "and tax IDs. If you notice a discrepancy on your invoice, please contact "
            "support within 30 days. We also provide annual invoice summaries for tax "
            "reporting purposes upon request."
        ),
        category="billing",
        tags=["invoice", "receipt", "charges", "tax", "billing"],
    ),
    KnowledgeArticle(
        id="KB-005",
        title="Billing Cycle and Proration",
        content=(
            "Your billing cycle starts on the day you first subscribe. Monthly plans "
            "are billed on the same date each month. If that date does not exist in "
            "a given month (e.g., the 31st), billing occurs on the last day of the month. "
            "When upgrading mid-cycle, you are charged the prorated difference for the "
            "remaining days. Downgrades do not generate refunds; instead, the lower rate "
            "applies at the next renewal. Annual subscriptions are billed as a single "
            "charge at the start of each year. You can view your next billing date and "
            "projected charges in Settings > Billing > Overview. Changes to your plan "
            "are reflected in your next invoice with clear line items showing proration "
            "calculations."
        ),
        category="billing",
        tags=["billing-cycle", "proration", "renewal", "upgrade", "annual"],
    ),
    # --- Technical (5) ---
    KnowledgeArticle(
        id="KB-006",
        title="Password Reset Guide",
        content=(
            "To reset your password, click 'Forgot Password' on the login page. Enter "
            "your registered email address and we will send a reset link valid for 24 "
            "hours. If you do not receive the email, check your spam folder or verify "
            "your email address in account settings. For security, password reset links "
            "are single-use. Your new password must be at least 12 characters with a mix "
            "of uppercase, lowercase, numbers, and special characters. If you have two-factor "
            "authentication enabled, you will need your authenticator app or backup codes "
            "after resetting your password. Enterprise accounts with SSO should use their "
            "corporate identity provider for password management. If you are locked out "
            "and cannot access your email, contact support with your account verification "
            "details."
        ),
        category="technical",
        tags=["password", "reset", "login", "authentication", "2fa", "security"],
    ),
    KnowledgeArticle(
        id="KB-007",
        title="API Error Troubleshooting",
        content=(
            "Common API errors and their solutions: HTTP 400 (Bad Request) -- check your "
            "request payload against the API documentation. HTTP 401 (Unauthorized) -- "
            "verify your API key is valid and has not expired. HTTP 403 (Forbidden) -- "
            "ensure your plan includes API access (Professional or higher). HTTP 429 "
            "(Rate Limited) -- you have exceeded the rate limit; implement exponential "
            "backoff. HTTP 500 (Internal Server Error) -- this is on our side; check the "
            "status page and retry after 30 seconds. HTTP 503 (Service Unavailable) -- "
            "our service is temporarily down for maintenance; check the status page for "
            "estimated recovery time. For persistent errors, include the X-Request-ID "
            "header value when contacting support. Our API supports idempotency keys "
            "for safe retries on POST requests."
        ),
        category="technical",
        tags=["api", "error", "500", "timeout", "rate-limit", "401", "troubleshooting"],
    ),
    KnowledgeArticle(
        id="KB-008",
        title="Integration Setup Guide",
        content=(
            "Our platform integrates with popular tools via webhooks and native connectors. "
            "Supported integrations include Slack, Jira, Salesforce, Zapier, and GitHub. "
            "To set up a new integration: 1) Go to Settings > Integrations. 2) Select your "
            "target platform. 3) Authorise the connection via OAuth or provide an API key. "
            "4) Configure event triggers and data mapping. 5) Test the integration with a "
            "sample event. Webhook endpoints must accept POST requests with JSON payloads. "
            "We sign all webhook payloads with HMAC-SHA256; verify the X-Signature header "
            "to ensure authenticity. If an integration fails, check the integration logs "
            "at Settings > Integrations > Logs for detailed error messages. Rate limits "
            "for webhook delivery are 100 events per second per endpoint."
        ),
        category="technical",
        tags=["integration", "setup", "webhook", "slack", "api", "oauth"],
    ),
    KnowledgeArticle(
        id="KB-009",
        title="Performance Optimization",
        content=(
            "If you are experiencing slow performance, try these steps: 1) Check the status "
            "page for any ongoing incidents. 2) Clear your browser cache and cookies. "
            "3) Disable browser extensions that may interfere with our application. "
            "4) Test with a different browser or incognito mode. 5) Check your network "
            "connection speed. For API users: enable response compression by setting "
            "Accept-Encoding: gzip. Use pagination for large result sets (max 100 items "
            "per page). Cache frequently accessed data on your side. Use our batch "
            "endpoints for bulk operations instead of individual requests. If problems "
            "persist, contact support with your browser version, network speed test results, "
            "and screenshots of the developer console network tab."
        ),
        category="technical",
        tags=["slow", "performance", "latency", "speed", "optimization", "cache"],
    ),
    KnowledgeArticle(
        id="KB-010",
        title="Data Export and Backup",
        content=(
            "You can export your data at any time from Settings > Data > Export. We support "
            "CSV, JSON, and XML formats. Exports include: user data, project data, activity "
            "logs, and configuration settings. Large exports are processed asynchronously; "
            "you will receive an email with a download link when ready. Download links "
            "expire after 7 days. For automated backups, use our API's /export endpoint "
            "to schedule recurring exports. Enterprise customers have access to daily "
            "automated backups with 90-day retention. All exports are encrypted in transit "
            "and at rest. To request a complete data export for GDPR compliance (right of "
            "access), submit a request through Settings > Privacy > Data Request. These "
            "requests are processed within 30 days as required by regulation."
        ),
        category="technical",
        tags=["export", "backup", "download", "csv", "json", "data", "gdpr"],
    ),
    # --- General (5) ---
    KnowledgeArticle(
        id="KB-011",
        title="Account Deletion Request",
        content=(
            "To delete your account, go to Settings > Account > Delete Account. You will "
            "be asked to confirm your decision and enter your password. Account deletion "
            "is irreversible: all your data, projects, and history will be permanently "
            "removed within 30 days. During the 30-day grace period, you can contact "
            "support to cancel the deletion. After deletion, your email address can be "
            "used to create a new account but no previous data will be recovered. If you "
            "are on a paid plan, your subscription will be cancelled and any remaining "
            "prepaid balance will be refunded per our refund policy. Enterprise customers "
            "must have the account owner initiate deletion. For GDPR right-to-erasure "
            "requests, we ensure complete data removal from all systems including backups "
            "within the legally required timeframe."
        ),
        category="general",
        tags=["delete", "account", "gdpr", "cancellation", "erasure"],
    ),
    KnowledgeArticle(
        id="KB-012",
        title="Feature Request Process",
        content=(
            "We love hearing from our users! To submit a feature request: 1) Visit our "
            "feedback portal at Settings > Feedback. 2) Search for existing requests to "
            "avoid duplicates. 3) Submit a detailed description of the feature and the "
            "problem it solves. 4) Vote on existing requests to help us prioritise. "
            "Our product team reviews all requests monthly. Features with the most votes "
            "and alignment with our roadmap are prioritised for development. You will "
            "receive status updates via email when your request is reviewed, planned, "
            "or shipped. Please note that while we consider all feedback, we cannot "
            "guarantee implementation of any specific feature. Enterprise customers can "
            "discuss custom feature development with their account manager."
        ),
        category="general",
        tags=["feature", "request", "roadmap", "feedback", "voting"],
    ),
    KnowledgeArticle(
        id="KB-013",
        title="Contact and Support Channels",
        content=(
            "You can reach our support team through multiple channels: Email support is "
            "available at support@example.com for all plans. Live chat is available for "
            "Professional and Enterprise plans during business hours (9 AM - 6 PM EST, "
            "Monday to Friday). Enterprise customers have access to a dedicated phone "
            "line and Slack channel. Our community forum at community.example.com is "
            "available 24/7 for peer support and knowledge sharing. For urgent production "
            "issues, Enterprise customers can use the emergency hotline (available 24/7). "
            "Response time targets: Starter -- 24 hours, Professional -- 4 hours, "
            "Enterprise -- 1 hour (critical issues: 15 minutes). All support interactions "
            "are logged and traceable via your ticket history in Settings > Support."
        ),
        category="general",
        tags=["contact", "support", "hours", "email", "chat", "phone"],
    ),
    KnowledgeArticle(
        id="KB-014",
        title="Service Status and Incidents",
        content=(
            "Check our real-time service status at status.example.com. The status page "
            "shows the current state of all major components: API, Web Application, "
            "Database, Integrations, and CDN. During incidents, we post updates every "
            "15 minutes until resolution. You can subscribe to status updates via email, "
            "SMS, or RSS. Historical incident reports are available for the past 90 days. "
            "Each incident report includes: timeline, root cause analysis, affected "
            "services, customer impact, and preventive measures. Our target uptime is "
            "99.9% for Professional and 99.99% for Enterprise plans. If an incident "
            "causes downtime exceeding our SLA commitments, affected customers are "
            "eligible for service credits as described in our SLA document."
        ),
        category="general",
        tags=["status", "outage", "incident", "uptime", "downtime", "maintenance"],
    ),
    KnowledgeArticle(
        id="KB-015",
        title="Getting Started Onboarding",
        content=(
            "Welcome to our platform! Here is how to get started: 1) Complete your profile "
            "at Settings > Profile. 2) Set up your first project using the setup wizard "
            "on the dashboard. 3) Invite your team members via Settings > Team > Invite. "
            "4) Configure your notification preferences at Settings > Notifications. "
            "5) Explore our interactive tutorials accessible from the Help menu. We also "
            "offer free onboarding webinars every Tuesday and Thursday at 2 PM EST. "
            "Enterprise customers receive a dedicated onboarding specialist for their "
            "first 90 days. Our documentation portal has step-by-step guides for every "
            "feature. If you need hands-on help, our support team is happy to schedule "
            "a 30-minute walkthrough call."
        ),
        category="general",
        tags=["onboarding", "setup", "welcome", "getting-started", "tutorial"],
    ),
    # --- Policy (5) ---
    KnowledgeArticle(
        id="KB-016",
        title="Service Level Agreement",
        content=(
            "Our Service Level Agreement defines uptime commitments and remedies. "
            "Professional plan: 99.9% monthly uptime guarantee. Enterprise plan: 99.99% "
            "monthly uptime guarantee. Uptime is measured as the percentage of minutes "
            "in a calendar month that the core API and web application are available. "
            "Scheduled maintenance windows (announced 48 hours in advance) are excluded "
            "from uptime calculations. If we fail to meet our SLA, affected customers "
            "receive service credits: 10% credit for uptime between 99.0-99.9%, 25% "
            "credit for uptime between 95.0-99.0%, and 50% credit for uptime below 95%. "
            "Credit requests must be submitted within 30 days of the incident. Credits "
            "are applied to future invoices and do not exceed 50% of monthly fees."
        ),
        category="policy",
        tags=["sla", "uptime", "guarantee", "service-level", "credits"],
    ),
    KnowledgeArticle(
        id="KB-017",
        title="Data Privacy and GDPR",
        content=(
            "We are committed to protecting your data privacy. We are GDPR compliant and "
            "adhere to the EU-US Data Privacy Framework. Your data is stored in EU data "
            "centres (Frankfurt) with encryption at rest (AES-256) and in transit (TLS 1.3). "
            "We act as a data processor for your customer data and as a data controller "
            "for account data. Under GDPR, you have the right to: access your data, "
            "rectify inaccurate data, erase your data, restrict processing, data "
            "portability, and object to processing. To exercise these rights, visit "
            "Settings > Privacy > Data Request. We respond to all GDPR requests within "
            "30 days. Our Data Protection Officer can be contacted at dpo@example.com. "
            "We conduct annual third-party security audits and publish the results."
        ),
        category="policy",
        tags=["privacy", "gdpr", "data-protection", "encryption", "compliance"],
    ),
    KnowledgeArticle(
        id="KB-018",
        title="Acceptable Use Policy",
        content=(
            "Our Acceptable Use Policy outlines prohibited activities on our platform. "
            "You may not: use the service for illegal activities, transmit malware or "
            "malicious code, attempt to gain unauthorized access to other accounts, "
            "use the service to send spam or bulk unsolicited messages, mine "
            "cryptocurrency using our infrastructure, store or transmit content that "
            "violates intellectual property rights, or exceed published rate limits "
            "intentionally. Violations may result in: warning, temporary suspension, "
            "or permanent account termination depending on severity. We reserve the "
            "right to investigate suspicious activity and cooperate with law enforcement. "
            "If you believe your account was terminated in error, you may appeal by "
            "contacting legal@example.com within 14 days."
        ),
        category="policy",
        tags=["acceptable-use", "terms", "violations", "policy", "prohibited"],
    ),
    KnowledgeArticle(
        id="KB-019",
        title="Escalation Procedures",
        content=(
            "If you are unsatisfied with a support response, you can escalate through "
            "these channels: Level 1 -- Reply to your support ticket requesting "
            "escalation. A senior support agent will review within 4 hours. Level 2 -- "
            "Request a manager review by emailing escalations@example.com. Response "
            "within 24 hours. Level 3 -- For unresolved critical issues, Enterprise "
            "customers can contact the VP of Customer Success directly. Each escalation "
            "level involves a fresh review of the issue by a more senior team member. "
            "Escalated tickets are tracked separately and included in our quality metrics. "
            "We aim to resolve 95% of escalated issues within 48 hours. If an escalation "
            "involves a product defect, it is linked to an engineering ticket for tracking."
        ),
        category="policy",
        tags=["escalation", "manager", "complaint", "review", "support"],
    ),
    KnowledgeArticle(
        id="KB-020",
        title="Support Hours and Response Times",
        content=(
            "Our support team operates during the following hours: Standard support "
            "(Starter plan): Monday to Friday, 9 AM - 6 PM EST. Extended support "
            "(Professional plan): Monday to Friday, 7 AM - 10 PM EST, plus Saturday "
            "9 AM - 3 PM EST. 24/7 support (Enterprise plan): Around-the-clock coverage "
            "including holidays. Target response times by priority: Critical (service "
            "down) -- 15 minutes (Enterprise), 1 hour (Professional), 4 hours (Starter). "
            "High (major feature impacted) -- 1 hour, 4 hours, 8 hours respectively. "
            "Medium (minor issue) -- 4 hours, 8 hours, 24 hours. Low (question/request) "
            "-- 8 hours, 24 hours, 48 hours. Response times are measured during business "
            "hours for non-Enterprise plans."
        ),
        category="policy",
        tags=["hours", "response-time", "availability", "sla", "priority"],
    ),
]

# Pre-build a lookup for article IDs and titles for fast validation
_ARTICLE_INDEX: dict[str, KnowledgeArticle] = {
    article.id: article for article in KNOWLEDGE_BASE
}
_ARTICLE_TITLE_INDEX: dict[str, KnowledgeArticle] = {
    article.title.lower(): article for article in KNOWLEDGE_BASE
}


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------


def classify_intent(tool_input: dict[str, Any]) -> ToolResult:
    """Process the intent classification produced by the model.

    The model performs the actual classification via its reasoning. This tool
    validates the structured output and returns the intent and confidence in
    a standardised ToolResult format.

    Args:
        tool_input: Dict containing ticket_text, reasoning, intent, and confidence
            as produced by the Anthropic tool_use response.

    Returns:
        ToolResult with success=True and data containing the classification,
        or success=False if validation fails.
    """
    start = time.monotonic()

    try:
        intent = tool_input.get("intent", "")
        confidence = tool_input.get("confidence", 0.0)
        reasoning = tool_input.get("reasoning", "")
        ticket_text = tool_input.get("ticket_text", "")

        # Validate intent is one of the allowed categories
        valid_intents = {"billing", "technical", "general", "escalation"}
        if intent not in valid_intents:
            return ToolResult(
                tool_name="classify_intent",
                success=False,
                error=f"Invalid intent '{intent}'. Must be one of: {valid_intents}",
                latency_ms=(time.monotonic() - start) * 1000,
            )

        # Validate confidence is in range
        confidence = max(0.0, min(1.0, float(confidence)))

        logger.info(
            "Intent classified",
            extra={"intent": intent, "confidence": confidence},
        )

        return ToolResult(
            tool_name="classify_intent",
            success=True,
            data={
                "intent": intent,
                "confidence": confidence,
                "reasoning": reasoning,
                "ticket_text_length": len(ticket_text),
            },
            latency_ms=(time.monotonic() - start) * 1000,
        )

    except Exception as exc:
        return ToolResult(
            tool_name="classify_intent",
            success=False,
            error=f"Classification failed: {str(exc)}",
            latency_ms=(time.monotonic() - start) * 1000,
        )


def search_knowledge_base(tool_input: dict[str, Any]) -> ToolResult:
    """Search the in-memory knowledge base using keyword matching.

    Implements a simple scoring algorithm:
    1. Tokenise the query into lowercase keywords.
    2. For each article, count keyword matches in title, content, and tags.
    3. Apply a 2x boost if the article category matches the classified intent.
    4. Return the top-N articles sorted by descending score.

    Args:
        tool_input: Dict containing query (str), intent (str), and optional
            max_results (int, default 3).

    Returns:
        ToolResult with data containing matched articles and their scores.
    """
    start = time.monotonic()

    try:
        query = tool_input.get("query", "")
        intent = tool_input.get("intent", "general")
        max_results = tool_input.get("max_results", 3)

        if not query.strip():
            return ToolResult(
                tool_name="search_knowledge_base",
                success=False,
                error="Search query cannot be empty",
                latency_ms=(time.monotonic() - start) * 1000,
            )

        # Tokenise query: split on non-alphanumeric chars and lowercase
        query_tokens = set(re.split(r"\W+", query.lower()))
        # Remove short words that add noise (articles, prepositions)
        query_tokens = {t for t in query_tokens if len(t) > 2}

        scored_articles: list[tuple[float, KnowledgeArticle]] = []

        for article in KNOWLEDGE_BASE:
            score = 0.0

            # Match against title tokens
            title_tokens = set(re.split(r"\W+", article.title.lower()))
            title_matches = query_tokens & title_tokens
            score += len(title_matches) * 3.0  # title matches are weighted higher

            # Match against content tokens
            content_lower = article.content.lower()
            for token in query_tokens:
                # Count occurrences in content (capped at 5 to prevent long-doc bias)
                occurrences = min(content_lower.count(token), 5)
                score += occurrences * 1.0

            # Match against tags
            article_tags = {tag.lower().replace("-", "") for tag in article.tags}
            # Also check hyphenated forms
            article_tags_hyphen = {tag.lower() for tag in article.tags}
            for token in query_tokens:
                if token in article_tags or token in article_tags_hyphen:
                    score += 2.0

            # Category boost: if the article category matches the intent,
            # apply a 2x multiplier. For "escalation" intent, boost "policy" articles.
            intent_to_category = {
                "billing": "billing",
                "technical": "technical",
                "general": "general",
                "escalation": "policy",
            }
            target_category = intent_to_category.get(intent, "general")
            if article.category == target_category:
                score *= 2.0

            if score > 0:
                scored_articles.append((score, article))

        # Sort by score descending and take top N
        scored_articles.sort(key=lambda x: x[0], reverse=True)
        top_articles = scored_articles[:max_results]

        results = [
            {
                "id": article.id,
                "title": article.title,
                "content": article.content,
                "category": article.category,
                "relevance_score": round(score, 2),
            }
            for score, article in top_articles
        ]

        logger.info(
            "Knowledge base search completed",
            extra={"query": query, "results_count": len(results)},
        )

        return ToolResult(
            tool_name="search_knowledge_base",
            success=True,
            data={
                "query": query,
                "results_count": len(results),
                "articles": results,
            },
            latency_ms=(time.monotonic() - start) * 1000,
        )

    except Exception as exc:
        return ToolResult(
            tool_name="search_knowledge_base",
            success=False,
            error=f"Knowledge base search failed: {str(exc)}",
            latency_ms=(time.monotonic() - start) * 1000,
        )


def draft_response(tool_input: dict[str, Any]) -> ToolResult:
    """Validate and return the model's drafted customer-facing response.

    The model generates the draft via its reasoning. This tool validates
    that the draft is non-empty and that referenced articles exist in the
    knowledge base.

    Args:
        tool_input: Dict containing intent, relevant_articles (list of IDs
            or titles), draft (the response text), and tone.

    Returns:
        ToolResult with the validated draft and metadata.
    """
    start = time.monotonic()

    try:
        intent = tool_input.get("intent", "general")
        relevant_articles = tool_input.get("relevant_articles", [])
        draft = tool_input.get("draft", "")
        tone = tool_input.get("tone", "professional")

        if not draft.strip():
            return ToolResult(
                tool_name="draft_response",
                success=False,
                error="Draft response cannot be empty",
                latency_ms=(time.monotonic() - start) * 1000,
            )

        # Validate referenced articles exist in the knowledge base
        validated_articles: list[str] = []
        unmatched_articles: list[str] = []

        for ref in relevant_articles:
            ref_str = str(ref).strip()
            # Check by ID first, then by title (case-insensitive)
            if ref_str in _ARTICLE_INDEX:
                validated_articles.append(ref_str)
            elif ref_str.lower() in _ARTICLE_TITLE_INDEX:
                article = _ARTICLE_TITLE_INDEX[ref_str.lower()]
                validated_articles.append(article.id)
            else:
                unmatched_articles.append(ref_str)

        word_count = len(draft.split())

        logger.info(
            "Response drafted",
            extra={"intent": intent, "word_count": word_count, "tone": tone},
        )

        return ToolResult(
            tool_name="draft_response",
            success=True,
            data={
                "draft": draft,
                "intent": intent,
                "tone": tone,
                "word_count": word_count,
                "validated_articles": validated_articles,
                "unmatched_articles": unmatched_articles,
            },
            latency_ms=(time.monotonic() - start) * 1000,
        )

    except Exception as exc:
        return ToolResult(
            tool_name="draft_response",
            success=False,
            error=f"Draft response failed: {str(exc)}",
            latency_ms=(time.monotonic() - start) * 1000,
        )


def escalate_ticket(tool_input: dict[str, Any]) -> ToolResult:
    """Flag a ticket for human review and return escalation metadata.

    In production, this would integrate with a ticketing system (e.g., Jira,
    Zendesk). In this implementation, it logs the escalation and returns
    structured escalation data.

    Args:
        tool_input: Dict containing ticket_id, reason, severity, and
            optional suggested_team.

    Returns:
        ToolResult with escalation details.
    """
    start = time.monotonic()

    try:
        ticket_id = tool_input.get("ticket_id", "unknown")
        reason = tool_input.get("reason", "")
        severity = tool_input.get("severity", "medium")
        suggested_team = tool_input.get("suggested_team", "management")

        if not reason.strip():
            return ToolResult(
                tool_name="escalate_ticket",
                success=False,
                error="Escalation reason cannot be empty",
                latency_ms=(time.monotonic() - start) * 1000,
            )

        valid_severities = {"low", "medium", "high", "critical"}
        if severity not in valid_severities:
            severity = "medium"  # Default to medium if invalid

        valid_teams = {"billing", "engineering", "legal", "management"}
        if suggested_team not in valid_teams:
            suggested_team = "management"

        logger.warning(
            "Ticket escalated to human review",
            extra={
                "ticket_id": ticket_id,
                "severity": severity,
                "suggested_team": suggested_team,
            },
        )

        return ToolResult(
            tool_name="escalate_ticket",
            success=True,
            data={
                "ticket_id": ticket_id,
                "escalated": True,
                "reason": reason,
                "severity": severity,
                "suggested_team": suggested_team,
                "status": "pending_human_review",
            },
            latency_ms=(time.monotonic() - start) * 1000,
        )

    except Exception as exc:
        return ToolResult(
            tool_name="escalate_ticket",
            success=False,
            error=f"Escalation failed: {str(exc)}",
            latency_ms=(time.monotonic() - start) * 1000,
        )


def execute_tool(tool_name: str, tool_input: dict[str, Any]) -> ToolResult:
    """Dispatch a tool call to the appropriate implementation.

    This is the central dispatcher used by the agent loop to route tool_use
    requests from the Anthropic API to the correct Python function.

    Args:
        tool_name: Name of the tool to execute (must match a TOOL_DEFINITIONS entry).
        tool_input: Input arguments for the tool.

    Returns:
        ToolResult from the executed tool, or an error result if the tool name
        is not recognised.
    """
    tool_map: dict[str, Any] = {
        "classify_intent": classify_intent,
        "search_knowledge_base": search_knowledge_base,
        "draft_response": draft_response,
        "escalate_ticket": escalate_ticket,
    }

    handler = tool_map.get(tool_name)
    if handler is None:
        return ToolResult(
            tool_name=tool_name,
            success=False,
            error=f"Unknown tool: {tool_name}",
        )

    return handler(tool_input)
