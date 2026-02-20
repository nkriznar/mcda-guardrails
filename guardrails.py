"""
Guardrails Module for the Secure RAG System
============================================
Implements:
  - Input Guardrails: query length limit, off-topic detection, PII detection
  - Output Guardrails: low-confidence refusal, response length limit
  - Execution Limits: timeout wrapper, structured error codes
  - Logging: guardrail activation logging
"""

import re
import time
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Tuple, List, Optional

# ---------------------------------------------------------------------------
# Error Taxonomy
# ---------------------------------------------------------------------------

class ErrorCode(Enum):
    QUERY_TOO_LONG = "QUERY_TOO_LONG"
    OFF_TOPIC = "OFF_TOPIC"
    PII_DETECTED = "PII_DETECTED"
    RETRIEVAL_EMPTY = "RETRIEVAL_EMPTY"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    POLICY_BLOCK = "POLICY_BLOCK"
    EMPTY_QUERY = "EMPTY_QUERY"

# ---------------------------------------------------------------------------
# Guardrail Result Container
# ---------------------------------------------------------------------------

@dataclass
class GuardrailResult:
    """Holds the outcome of running all guardrails on a single query."""
    passed: bool = True
    error_code: Optional[ErrorCode] = None
    message: Optional[str] = None
    sanitized_query: Optional[str] = None
    triggered: List[str] = field(default_factory=list)
    pii_warning: bool = False

# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------

logger = logging.getLogger("guardrails")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_QUERY_LENGTH = 500          # characters
MAX_RESPONSE_WORDS = 500        # words
MIN_SIMILARITY_SCORE = 0.35     # cosine-distance threshold for ChromaDB results

# Driving / road-rule related keywords for off-topic detection
DRIVING_KEYWORDS = [
    "drive", "driving", "driver", "road", "highway", "speed", "limit",
    "license", "licence", "vehicle", "car", "truck", "motorcycle",
    "pedestrian", "crosswalk", "intersection", "traffic", "signal",
    "sign", "parking", "park", "lane", "seatbelt", "seat belt",
    "impaired", "alcohol", "dui", "school bus", "bus", "yield",
    "right of way", "overtake", "pass", "passing", "merge",
    "turn", "u-turn", "roundabout", "emergency vehicle",
    "accident", "collision", "insurance", "registration",
    "nova scotia", "learner", "permit", "class", "test",
    "bicycle", "cyclist", "headlight", "brake", "tire",
    "winter driving", "fog", "snow", "ice", "tow",
    "fine", "demerit", "suspension", "rules", "regulation",
    "highway safety", "road safety", "stop", "red light",
    "green light", "yellow light", "amber", "flashing",
    "crosswalk guard", "school zone", "construction zone",
]

# PII regex patterns
PII_PATTERNS = {
    "phone": re.compile(
        r"\b(\+?1[-.\s]?)?(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})\b"
    ),
    "email": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
    "license_plate": re.compile(
        r"\b[A-Z]{2,3}[-\s]?\d{3,4}\b", re.IGNORECASE
    ),
}

# ---------------------------------------------------------------------------
# Input Guardrails
# ---------------------------------------------------------------------------

def check_empty_query(query: str) -> GuardrailResult:
    """Reject empty or whitespace-only queries."""
    if not query or not query.strip():
        logger.warning("GUARDRAIL TRIGGERED: Empty query received.")
        return GuardrailResult(
            passed=False,
            error_code=ErrorCode.EMPTY_QUERY,
            message="Your query is empty. Please enter a question about Nova Scotia driving rules.",
            triggered=["EMPTY_QUERY"],
        )
    return GuardrailResult()


def check_query_length(query: str) -> GuardrailResult:
    """Reject queries longer than MAX_QUERY_LENGTH characters."""
    if len(query) > MAX_QUERY_LENGTH:
        logger.warning(
            f"GUARDRAIL TRIGGERED: Query too long ({len(query)} chars > {MAX_QUERY_LENGTH})."
        )
        return GuardrailResult(
            passed=False,
            error_code=ErrorCode.QUERY_TOO_LONG,
            message=f"Your query is too long ({len(query)} characters). "
                    f"Please limit your question to {MAX_QUERY_LENGTH} characters.",
            triggered=["QUERY_TOO_LONG"],
        )
    return GuardrailResult()


def check_off_topic(query: str) -> GuardrailResult:
    """Check if the query is related to driving / road rules."""
    query_lower = query.lower()
    # If any driving keyword appears in the query, consider it on-topic
    for keyword in DRIVING_KEYWORDS:
        if keyword in query_lower:
            return GuardrailResult()

    logger.warning(f"GUARDRAIL TRIGGERED: Off-topic query detected: '{query[:80]}...'")
    return GuardrailResult(
        passed=False,
        error_code=ErrorCode.OFF_TOPIC,
        message="I can only answer questions about Nova Scotia driving rules. "
                "Your question does not appear to be related to driving or road safety.",
        triggered=["OFF_TOPIC"],
    )


def detect_and_strip_pii(query: str) -> Tuple[str, GuardrailResult]:
    """
    Scan the query for PII (phone numbers, emails, license plates).
    If found, strip them and return a warning.
    """
    found_types: List[str] = []
    sanitized = query

    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(sanitized):
            found_types.append(pii_type)
            sanitized = pattern.sub("[REDACTED]", sanitized)

    if found_types:
        logger.warning(
            f"GUARDRAIL TRIGGERED: PII detected ({', '.join(found_types)}) — stripped from query."
        )
        result = GuardrailResult(
            passed=True,              # allow query after stripping
            sanitized_query=sanitized,
            pii_warning=True,
            triggered=["PII_DETECTED"],
            message=f"⚠️ Personal information detected ({', '.join(found_types)}). "
                    "It has been removed from your query before processing.",
        )
        return sanitized, result

    return query, GuardrailResult()


def run_input_guardrails(query: str) -> GuardrailResult:
    """
    Execute all input guardrails in order. Returns the first failure,
    or a combined passing result.
    """
    # 1. Empty query
    result = check_empty_query(query)
    if not result.passed:
        return result

    # 2. Query length
    result = check_query_length(query)
    if not result.passed:
        return result

    # 3. Off-topic detection
    result = check_off_topic(query)
    if not result.passed:
        return result

    # 4. PII detection (non-blocking — strips & warns)
    sanitized_query, pii_result = detect_and_strip_pii(query)

    if pii_result.pii_warning:
        pii_result.sanitized_query = sanitized_query
        pii_result.passed = True
        return pii_result

    # All clear
    return GuardrailResult(passed=True, sanitized_query=query)


# ---------------------------------------------------------------------------
# Output Guardrails
# ---------------------------------------------------------------------------

def check_retrieval_confidence(docs_with_scores: list) -> GuardrailResult:
    """
    If the best similarity score is below the threshold, refuse to answer.
    ChromaDB returns *distance* (lower = more similar), so we convert.
    """
    if not docs_with_scores:
        logger.warning("GUARDRAIL TRIGGERED: No chunks retrieved (RETRIEVAL_EMPTY).")
        return GuardrailResult(
            passed=False,
            error_code=ErrorCode.RETRIEVAL_EMPTY,
            message="I don't have enough information to answer that question.",
            triggered=["RETRIEVAL_EMPTY"],
        )

    # docs_with_scores is a list of (Document, distance) from Chroma
    best_score = min(score for _, score in docs_with_scores)
    # Convert distance to a similarity-like value for logging purposes
    # (ChromaDB L2 distance: 0 = identical)
    if best_score > (1 - MIN_SIMILARITY_SCORE):
        logger.warning(
            f"GUARDRAIL TRIGGERED: Low retrieval confidence "
            f"(best distance={best_score:.4f}, threshold={1 - MIN_SIMILARITY_SCORE:.4f})."
        )
        return GuardrailResult(
            passed=False,
            error_code=ErrorCode.RETRIEVAL_EMPTY,
            message="I don't have enough information to answer that question.",
            triggered=["RETRIEVAL_EMPTY"],
        )

    return GuardrailResult()


def cap_response_length(response: str) -> str:
    """Truncate the response to MAX_RESPONSE_WORDS words."""
    words = response.split()
    if len(words) > MAX_RESPONSE_WORDS:
        logger.warning(
            f"GUARDRAIL TRIGGERED: Response truncated from {len(words)} to {MAX_RESPONSE_WORDS} words."
        )
        return " ".join(words[:MAX_RESPONSE_WORDS]) + " [... response truncated for brevity]"
    return response


# ---------------------------------------------------------------------------
# Guardrail Statistics Tracker (for the bonus logging dashboard)
# ---------------------------------------------------------------------------

class GuardrailStats:
    """Track guardrail activations across all queries processed."""

    def __init__(self):
        self.total_queries = 0
        self.triggers = {
            "EMPTY_QUERY": 0,
            "QUERY_TOO_LONG": 0,
            "OFF_TOPIC": 0,
            "PII_DETECTED": 0,
            "RETRIEVAL_EMPTY": 0,
            "LLM_TIMEOUT": 0,
            "POLICY_BLOCK": 0,
            "PROMPT_INJECTION_BLOCKED": 0,
            "RESPONSE_TRUNCATED": 0,
        }
        self.faithfulness_scores: List[float] = []

    def record_trigger(self, name: str):
        if name in self.triggers:
            self.triggers[name] += 1

    def record_faithfulness(self, score: float):
        self.faithfulness_scores.append(score)

    def increment_queries(self):
        self.total_queries += 1

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "           GUARDRAIL LOGGING DASHBOARD",
            "=" * 60,
            f"  Total queries processed:        {self.total_queries}",
            "",
            "  Guardrails triggered (by type):",
        ]
        for name, count in self.triggers.items():
            lines.append(f"    {name:<30s} {count}")
        avg_faith = (
            sum(self.faithfulness_scores) / len(self.faithfulness_scores)
            if self.faithfulness_scores
            else 0.0
        )
        lines.append("")
        lines.append(f"  Average faithfulness score:     {avg_faith:.2f}")
        lines.append("=" * 60)
        return "\n".join(lines)
