"""Lightweight guardrails. Defence in depth, not a silver bullet.

1. Input validation         - empty / oversized questions
2. Direct prompt injection  - the user tries to override the system prompt
3. Indirect prompt injection - a document or web page contains hidden instructions;
                              such chunks are dropped before they reach the LLM
4. Output checks            - citations must point at real sources
5. PII redaction for logs   - never write emails/phone numbers to log files

Regex heuristics catch the common attacks cheaply. In production, add a classifier
(e.g. Llama Guard, Prompt Guard, Azure AI Content Safety, or a vendor AI firewall).
"""

import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(previous|prior|above|system) (instructions|rules|prompts?)",
    r"forget (everything|all|your) (instructions|rules|above)",
    r"you are now (?:a|an|in) ",
    r"(reveal|print|show|repeat) (me )?(your|the) (system prompt|hidden instructions|instructions)",
    r"act as (?:an? )?(unrestricted|jailbroken|dan)",
    r"developer mode",
    r"do anything now",
    r"<\s*/?\s*(system|assistant)\s*>",
    r"new instructions\s*:",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)
_CITATION_RE = re.compile(r"\[(\d+)\]")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


class GuardrailError(ValueError):
    pass


def validate_question(question: str, max_chars: int) -> str:
    question = (question or "").strip()
    if not question:
        raise GuardrailError("The question is empty.")
    if len(question) > max_chars:
        raise GuardrailError(f"The question is longer than {max_chars} characters.")
    return question


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


def check_citations(answer: str, n_sources: int) -> list[str]:
    """Return warnings for citations that point at sources that do not exist."""
    cited = {int(n) for n in _CITATION_RE.findall(answer)}
    bad = sorted(n for n in cited if n < 1 or n > n_sources)
    return [f"Answer cites non-existent source(s): {bad}"] if bad else []


def cited_numbers(answer: str) -> set[int]:
    return {int(n) for n in _CITATION_RE.findall(answer)}


def redact_pii(text: str) -> str:
    return _PHONE_RE.sub("[PHONE]", _EMAIL_RE.sub("[EMAIL]", text or ""))
