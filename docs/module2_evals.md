# Module 2: Evaluations

## Overview

This module implements a comprehensive evaluation framework for the Customer Support Intelligence Agent. Three evaluator types assess agent quality from different angles: deterministic code checks, LLM-as-judge scoring, and pairwise A/B comparisons.

## Evaluation Architecture

```
┌──────────────────────────────────────────────┐
│              Evaluation Runner               │
│              (run_evals.py)                  │
├──────────────────────────────────────────────┤
│                                              │
│  ┌────────────┐  ┌──────────┐  ┌──────────┐ │
│  │ Code-Based │  │LLM-Judge │  │ Pairwise │ │
│  │ Evaluators │  │Evaluators│  │Evaluator │ │
│  ├────────────┤  ├──────────┤  ├──────────┤ │
│  │intent_match│  │ accuracy │  │ compare  │ │
│  │resp_length │  │ empathy  │  │  A vs B  │ │
│  │no_halluc.  │  │complete. │  │          │ │
│  │escalation  │  │          │  │          │ │
│  └────────────┘  └──────────┘  └──────────┘ │
│                                              │
├──────────────────────────────────────────────┤
│           LangSmith Dataset                  │
│     (customer-support-eval-v1)               │
│           20 examples                        │
└──────────────────────────────────────────────┘
```

## Evaluator Types

### 1. Code-Based Evaluators (Fast, Deterministic)

These run synchronously with no API calls. Suitable for online evaluation.

| Evaluator | Score | Criteria |
|-----------|-------|----------|
| `intent_match` | 0 or 1 | Exact match between predicted and expected intent |
| `response_length_check` | 0 or 1 | Response word count within 50-500 range |
| `no_hallucinated_links` | 0 or 1 | No fabricated URLs in response |
| `escalation_match` | 0 or 1 | Correct escalation/non-escalation decision |

### 2. LLM-as-Judge Evaluators (High-Quality, Slower)

These use `claude-3-5-haiku` to score responses on a 0.0-1.0 scale.

| Evaluator | Criteria |
|-----------|----------|
| `judge_accuracy` | Factual correctness, policy accuracy, no fabrication |
| `judge_empathy` | Tone, acknowledgment of frustration, supportive language |
| `judge_completeness` | All aspects addressed, next steps provided, context included |

Each judge receives:
- The original customer ticket
- The agent's response
- A reference response (if available)

The judge responds with JSON: `{"score": <float>, "reasoning": "<explanation>"}`

### 3. Pairwise Evaluator (Comparative)

Compares two agent responses head-to-head:
- **Position randomisation**: Responses are randomly assigned to A/B positions to reduce positional bias
- **Winner determination**: Returns "A", "B", or "tie" with reasoning
- **Use case**: Comparing prompt versions, model upgrades, or tool configuration changes

## Evaluation Dataset

The dataset (`evals/datasets.py`) contains 20 realistic tickets:

| Category | Count | Edge Cases |
|----------|-------|------------|
| Billing | 5 | Disputed charge with chargeback threat |
| Technical | 5 | Accidental data deletion |
| General | 5 | Frustrated customer that sounds like escalation |
| Escalation | 3 | Legal threat, medical emergency, executive complaint |
| Ambiguous | 2 | Multi-intent tickets |

Each example includes:
- **Inputs**: `ticket_text`, `customer_id`, `channel`
- **Outputs**: `expected_intent`, `expected_escalated`, `reference_response`

## Running Evaluations

### Full Suite
```bash
python evals/run_evals.py run --experiment-name "baseline-v1"
```

### Specific Evaluators
```bash
python evals/run_evals.py run \
  --experiment-name "code-only" \
  --evaluators "intent_match,response_length,escalation_match"
```

### Compare Experiments
```bash
python evals/run_evals.py compare \
  --experiment-a "baseline-v1" \
  --experiment-b "improved-prompt-v2" \
  --pairwise
```

### Seed Dataset
```bash
python scripts/create_dataset.py
```

## Success Criteria

| Metric | Target | Threshold |
|--------|--------|-----------|
| Intent accuracy | >= 90% | Critical below 80% |
| Empathy score | >= 0.7 | Warning below 0.5 |
| Completeness score | >= 0.8 | Warning below 0.6 |
| Response length compliance | >= 95% | Critical below 90% |
| Escalation accuracy | >= 95% | Critical below 85% |
| No hallucinated links | 100% | Critical below 100% |
