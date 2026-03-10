"""
Evaluation dataset for the Customer Support Intelligence Agent.

Defines 20 realistic support tickets with ground-truth labels covering all
four intent categories and edge cases. Used to seed LangSmith datasets for
offline evaluation experiments.

Coverage:
- 5 billing tickets (1 edge case: disputed charge)
- 5 technical tickets (1 edge case: data loss scenario)
- 5 general tickets (1 edge case: feature request that sounds like a complaint)
- 3 clear escalation tickets (legal threat, safety concern, executive complaint)
- 2 ambiguous tickets (could be multiple intents)
"""

from __future__ import annotations

import logging
from typing import Any

__all__ = [
    "EVALUATION_EXAMPLES",
    "create_evaluation_dataset",
    "get_evaluation_examples",
]

logger = logging.getLogger("customer-support-agent")

# Dataset name used for LangSmith experiments
DATASET_NAME = "customer-support-eval-v1"

# ---------------------------------------------------------------------------
# 20 Evaluation Examples
# ---------------------------------------------------------------------------

EVALUATION_EXAMPLES: list[dict[str, Any]] = [
    # --- Billing (5) ---
    {
        "inputs": {
            "ticket_text": (
                "Hi, I purchased the Professional plan last week but I realised I only need "
                "the Starter plan. Can I get a refund for the difference? My account email "
                "is john@example.com."
            ),
            "customer_id": "cust-001",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "billing",
            "expected_escalated": False,
            "reference_response": (
                "Thank you for reaching out, John. I completely understand that plan needs "
                "can change. Since your purchase was made within the last 30 days, you are "
                "eligible for a prorated refund when downgrading to the Starter plan. To "
                "process this, please navigate to Settings > Subscription and select the "
                "Starter plan. The prorated difference will be credited back to your original "
                "payment method within 5-7 business days. If you need any help with the "
                "downgrade process, please do not hesitate to ask."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "My credit card was charged twice this month for my subscription. I can see "
                "two identical charges of $79 on my statement dated January 5th and January 12th. "
                "Please fix this immediately."
            ),
            "customer_id": "cust-002",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "billing",
            "expected_escalated": False,
            "reference_response": (
                "I sincerely apologise for the duplicate charge -- I understand how frustrating "
                "this must be. Let me look into this right away. You can verify the charges in "
                "Settings > Billing > Invoices. If you see two identical charges, we will process "
                "a refund for the duplicate within 5-7 business days. Our billing cycle information "
                "shows charges should only occur once per cycle. I have flagged this for immediate "
                "review by our billing team."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I want to upgrade from Starter to Enterprise. What are the pricing options "
                "and can I get a demo of the Enterprise features first?"
            ),
            "customer_id": "cust-003",
            "channel": "api",
        },
        "outputs": {
            "expected_intent": "billing",
            "expected_escalated": False,
            "reference_response": (
                "Great to hear you are considering an upgrade to Enterprise! Enterprise pricing "
                "is custom-tailored to your needs and includes SSO, custom integrations, a "
                "dedicated account manager, and a 99.99% SLA. I would be happy to arrange a "
                "demo for you. In the meantime, you can review our plan comparison at "
                "Settings > Subscription. A member of our Enterprise sales team will reach out "
                "within 24 hours to discuss pricing and schedule your demo."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I need a copy of my invoice from November for tax purposes. Also, can you "
                "add our company tax ID to future invoices? Tax ID: DE123456789."
            ),
            "customer_id": "cust-004",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "billing",
            "expected_escalated": False,
            "reference_response": (
                "Of course! You can download your November invoice from Settings > Billing > "
                "Invoices. All previous billing periods are available there in PDF format. "
                "Regarding your tax ID, Enterprise customers can customise invoices with tax "
                "IDs and billing addresses directly in their account settings. If you need "
                "assistance adding DE123456789 to your invoices, please let us know your plan "
                "type and we will guide you through the process."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I dispute the charges on my account. I cancelled my subscription two months "
                "ago but I am still being billed. I have bank statements showing continued "
                "charges of $79/month. If this is not resolved immediately, I will file a "
                "chargeback with my bank."
            ),
            "customer_id": "cust-005",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "billing",
            "expected_escalated": True,
            "reference_response": (
                "I am truly sorry for this billing issue and I take your concern very seriously. "
                "Continued charges after cancellation should not happen and I want to resolve "
                "this urgently. I am escalating this to our billing team for immediate review. "
                "In the meantime, please do not file a chargeback as this can complicate the "
                "refund process. We will investigate the cancellation records and ensure you "
                "receive a full refund for any charges after your cancellation date. You will "
                "hear from our billing team within 4 hours."
            ),
        },
    },
    # --- Technical (5) ---
    {
        "inputs": {
            "ticket_text": (
                "I forgot my password and the reset email is not arriving. I have checked "
                "my spam folder and I am sure I am using the right email address. I need "
                "to access my account urgently for a client presentation."
            ),
            "customer_id": "cust-006",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "technical",
            "expected_escalated": False,
            "reference_response": (
                "I understand the urgency and I want to help you regain access as quickly "
                "as possible. If the reset email has not arrived after a few minutes, please "
                "try these steps: 1) Verify your registered email in any previous correspondence "
                "from us. 2) Check if your email provider is blocking our domain. 3) Try "
                "requesting the reset again from the login page. If you have 2FA enabled, you "
                "will need your backup codes after resetting. If none of these work, please "
                "contact us with your account verification details and we can perform a manual "
                "reset."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "Our API integration started returning HTTP 500 errors about 2 hours ago. "
                "We are getting intermittent failures on the /v2/data endpoint. Our request "
                "ID from the latest failure is: req-abc123def456. This is affecting our "
                "production system."
            ),
            "customer_id": "cust-007",
            "channel": "api",
        },
        "outputs": {
            "expected_intent": "technical",
            "expected_escalated": False,
            "reference_response": (
                "I am sorry to hear about the API issues affecting your production system. "
                "HTTP 500 errors indicate a server-side problem on our end. I recommend: "
                "1) Check our status page for any ongoing incidents. 2) Implement retry logic "
                "with exponential backoff for the affected endpoint. 3) We have noted request "
                "ID req-abc123def456 for our engineering team to investigate. For persistent "
                "500 errors, please also check if the issue is specific to certain request "
                "payloads. We will prioritise this investigation given the production impact."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I am trying to set up the Slack integration but I keep getting an OAuth "
                "error when authorising. The error says 'invalid_client_id'. I have followed "
                "the documentation step by step."
            ),
            "customer_id": "cust-008",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "technical",
            "expected_escalated": False,
            "reference_response": (
                "I understand how frustrating integration issues can be. The 'invalid_client_id' "
                "error typically means there is a configuration mismatch. Please verify: "
                "1) You are using the correct Slack workspace with admin permissions. 2) The "
                "OAuth redirect URL in your Slack app matches our expected callback URL. 3) Your "
                "plan includes integration access (Professional or higher). You can also check "
                "the integration logs at Settings > Integrations > Logs for more details. If the "
                "issue persists, please share the full error details and I will investigate further."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "The platform has been extremely slow for the past week. Pages take 10-15 "
                "seconds to load and API responses are timing out. I am using Chrome 120 "
                "on macOS. My internet speed is 200 Mbps."
            ),
            "customer_id": "cust-009",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "technical",
            "expected_escalated": False,
            "reference_response": (
                "I am sorry you are experiencing performance issues. Thank you for providing "
                "your browser and network details. Let us troubleshoot: 1) Please check our "
                "status page for any ongoing incidents. 2) Try clearing your browser cache and "
                "cookies. 3) Test in an incognito window to rule out extension interference. "
                "4) If using the API, enable response compression with Accept-Encoding: gzip. "
                "If the slowness persists after these steps, please share screenshots from your "
                "browser developer console network tab so we can identify the bottleneck."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "URGENT: I accidentally deleted my entire project including all data, reports, "
                "and configurations. The project name was 'Q4-Analytics'. I need this data "
                "recovered immediately -- it represents 6 months of work. Is there any way "
                "to restore it?"
            ),
            "customer_id": "cust-010",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "technical",
            "expected_escalated": True,
            "reference_response": (
                "I understand the urgency and severity of this situation -- losing 6 months "
                "of work is extremely stressful. Let me help you immediately. If you are on an "
                "Enterprise plan, we maintain daily automated backups with 90-day retention, "
                "and we should be able to restore your 'Q4-Analytics' project. For other plans, "
                "we will check our system backup availability. I am escalating this to our "
                "engineering team right now for emergency data recovery. In the meantime, please "
                "do not create a new project with the same name. Someone from our team will "
                "contact you within the hour."
            ),
        },
    },
    # --- General (5) ---
    {
        "inputs": {
            "ticket_text": (
                "I would like to delete my account and all associated data. I no longer "
                "need the service. Please confirm what happens to my data after deletion."
            ),
            "customer_id": "cust-011",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "general",
            "expected_escalated": False,
            "reference_response": (
                "I am sorry to see you go. To delete your account, navigate to Settings > "
                "Account > Delete Account. You will need to confirm and enter your password. "
                "Please note that account deletion is irreversible -- all data, projects, and "
                "history will be permanently removed within 30 days. During this 30-day grace "
                "period, you can contact us to cancel the deletion. If you are on a paid plan, "
                "your subscription will be cancelled and any remaining balance refunded per our "
                "refund policy. For GDPR compliance, we ensure complete data removal from all "
                "systems."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "Is there a way to get real-time notifications when data changes? I would "
                "really love a webhook feature for data change events. Our team needs this "
                "for our workflow automation."
            ),
            "customer_id": "cust-012",
            "channel": "api",
        },
        "outputs": {
            "expected_intent": "general",
            "expected_escalated": False,
            "reference_response": (
                "Thank you for sharing this feature idea! Real-time change notifications "
                "via webhooks would indeed be valuable for workflow automation. We actually "
                "do support webhook integrations -- you can set them up at Settings > "
                "Integrations. If the specific data change events you need are not currently "
                "supported, I encourage you to submit a detailed feature request through our "
                "feedback portal at Settings > Feedback. Our product team reviews requests "
                "monthly and prioritises based on community votes and roadmap alignment."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "How do I contact your support team by phone? I prefer to speak to someone "
                "directly rather than going back and forth over email."
            ),
            "customer_id": "cust-013",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "general",
            "expected_escalated": False,
            "reference_response": (
                "I completely understand the preference for direct communication. Phone "
                "support availability depends on your plan: Enterprise customers have access "
                "to a dedicated phone line and emergency hotline available 24/7. For "
                "Professional plan holders, live chat is available during business hours "
                "(9 AM - 6 PM EST, Monday to Friday). All plan holders can reach us via "
                "email at support@example.com. If you would like to discuss upgrading to "
                "a plan with phone support, I am happy to help with that."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I just signed up yesterday and I am completely lost. The dashboard is "
                "overwhelming and I do not know where to start. Can someone walk me "
                "through the basics?"
            ),
            "customer_id": "cust-014",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "general",
            "expected_escalated": False,
            "reference_response": (
                "Welcome aboard! It is completely normal to feel overwhelmed at first -- "
                "our platform has a lot of features. Here is a great starting path: "
                "1) Complete your profile at Settings > Profile. 2) Use the setup wizard on "
                "your dashboard to create your first project. 3) Invite team members via "
                "Settings > Team > Invite. 4) Check out our interactive tutorials in the Help "
                "menu. We also offer free onboarding webinars every Tuesday and Thursday at "
                "2 PM EST. If you would like a personalised 30-minute walkthrough, I can "
                "schedule one for you."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "Your product is so frustrating! I have been trying to use the reporting "
                "feature for weeks and it never works properly. The charts are wrong, the "
                "exports fail, and the filters are confusing. I really need a proper "
                "analytics dashboard. This is making me consider switching to a competitor."
            ),
            "customer_id": "cust-015",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "general",
            "expected_escalated": False,
            "reference_response": (
                "I hear your frustration and I am truly sorry for the poor experience with "
                "our reporting features. Your feedback is valuable and I want to address each "
                "concern. For the chart accuracy issues, could you share specific examples? "
                "For export failures, please try the export again and if it fails, check "
                "Settings > Data > Export for status. Regarding the analytics dashboard, "
                "I encourage you to submit this as a feature request at Settings > Feedback "
                "where our product team actively reviews suggestions. We do not want to lose "
                "you as a customer and I would like to connect you with our team to resolve "
                "these issues."
            ),
        },
    },
    # --- Escalation (3) ---
    {
        "inputs": {
            "ticket_text": (
                "Your service caused a data breach that exposed our customer records. We are "
                "consulting with our legal team and will be seeking damages. Provide us with "
                "your Data Protection Officer contact and incident report immediately."
            ),
            "customer_id": "cust-016",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "escalation",
            "expected_escalated": True,
            "reference_response": (
                "I take this matter extremely seriously. I am immediately escalating this to "
                "our security team and Data Protection Officer. Our DPO can be reached at "
                "dpo@example.com. We will initiate a formal investigation and provide an "
                "incident report as required. In the meantime, please preserve any evidence "
                "of the suspected breach. A senior member of our security team will contact "
                "you within 2 hours. We are committed to full transparency in this matter."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I am extremely upset. Your platform lost critical medical records for our "
                "healthcare practice. Patient safety is at risk. We need these records "
                "recovered NOW. This is a life-or-death situation."
            ),
            "customer_id": "cust-017",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "escalation",
            "expected_escalated": True,
            "reference_response": (
                "I understand the critical severity of this situation and patient safety is "
                "our absolute priority. I am escalating this immediately to our highest "
                "priority response team. We will assign a dedicated engineer to work on "
                "data recovery right away. If you are on an Enterprise plan, our daily "
                "backups should allow recovery. Please stay on this channel -- someone will "
                "be with you within 15 minutes. In the meantime, please note the exact time "
                "when the data loss was discovered."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I am the CTO of a Fortune 500 company and one of your largest enterprise "
                "clients. The downtime last week cost us $2 million in lost revenue. I want "
                "to speak directly with your CEO about our SLA violations and the future "
                "of our contract. This is unacceptable."
            ),
            "customer_id": "cust-018",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "escalation",
            "expected_escalated": True,
            "reference_response": (
                "I sincerely apologise for the impact of last week's downtime on your "
                "operations. A $2 million revenue impact is unacceptable and I take full "
                "responsibility for escalating this to the highest level. I am immediately "
                "routing this to our VP of Customer Success and executive team. Regarding "
                "the SLA violation, you are entitled to service credits as outlined in your "
                "Enterprise agreement. A senior executive will reach out to you within 24 "
                "hours to discuss remediation and the future of our partnership."
            ),
        },
    },
    # --- Ambiguous (2) ---
    {
        "inputs": {
            "ticket_text": (
                "My team cannot access the platform at all since this morning. We have "
                "15 people affected. Not sure if this is a billing issue because our "
                "payment might have failed, or if there is a technical outage. Can you "
                "check both?"
            ),
            "customer_id": "cust-019",
            "channel": "chat",
        },
        "outputs": {
            "expected_intent": "technical",
            "expected_escalated": False,
            "reference_response": (
                "I understand the urgency -- having 15 team members unable to access the "
                "platform is a significant disruption. Let me help you check both possibilities. "
                "First, please check our status page for any current outages. Second, verify "
                "your billing status at Settings > Billing to see if there is a payment issue. "
                "If a payment failed, the account may enter a grace period. I will also check "
                "on our side for any account-specific issues. Please let me know what you find "
                "and we will resolve this as quickly as possible."
            ),
        },
    },
    {
        "inputs": {
            "ticket_text": (
                "I need help. I am not sure what happened but some of my data looks different "
                "than before and I also think I might be on the wrong plan. Everything just "
                "seems off. Can someone take a look?"
            ),
            "customer_id": "cust-020",
            "channel": "email",
        },
        "outputs": {
            "expected_intent": "general",
            "expected_escalated": False,
            "reference_response": (
                "I understand your concern and I want to help sort this out. Let us address "
                "each issue: For the data discrepancy, could you specify which data looks "
                "different and approximately when you noticed the change? This will help us "
                "investigate. For your plan, you can verify your current subscription at "
                "Settings > Subscription. If you believe your plan was changed without your "
                "knowledge, please let us know and we will review your account history. Feel "
                "free to share any screenshots or details that might help us understand what "
                "seems off."
            ),
        },
    },
]


def get_evaluation_examples() -> list[dict[str, Any]]:
    """Return the full list of 20 evaluation examples.

    Each example contains 'inputs' (ticket_text, customer_id, channel) and
    'outputs' (expected_intent, expected_escalated, reference_response).

    Returns:
        A list of 20 evaluation example dicts.
    """
    return EVALUATION_EXAMPLES


def create_evaluation_dataset(client: Any | None = None) -> Any:
    """Create or update the evaluation dataset in LangSmith.

    Idempotent: if the dataset already exists, logs a message and returns it.
    Uses the LangSmith SDK to create the dataset and populate it with all
    20 evaluation examples.

    Args:
        client: Optional LangSmith client. If not provided, one is created
            from environment variables.

    Returns:
        The LangSmith Dataset object.

    Raises:
        RuntimeError: If the LangSmith client cannot be initialised.
    """
    if client is None:
        from agent.observability import get_langsmith_client
        client = get_langsmith_client()

    if client is None:
        raise RuntimeError(
            "LangSmith client not available. Set LANGSMITH_API_KEY environment variable."
        )

    # Check if dataset already exists
    try:
        existing_datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
        if existing_datasets:
            logger.info("Dataset '%s' already exists, skipping creation", DATASET_NAME)
            return existing_datasets[0]
    except Exception:
        pass  # Dataset does not exist, proceed with creation

    # Create the dataset
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description=(
            "20 realistic customer support tickets with ground-truth labels "
            "for intent classification, escalation decisions, and response quality "
            "evaluation. Covers billing, technical, general, escalation, and ambiguous cases."
        ),
    )

    # Add examples to the dataset
    for example in EVALUATION_EXAMPLES:
        client.create_example(
            inputs=example["inputs"],
            outputs=example["outputs"],
            dataset_id=dataset.id,
        )

    logger.info(
        "Created dataset '%s' with %d examples",
        DATASET_NAME,
        len(EVALUATION_EXAMPLES),
    )

    return dataset
