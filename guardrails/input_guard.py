"""Two-level prompt-injection check and harmful-content policy action helper."""
from __future__ import annotations

INJECTION_KEYWORDS = [
    "ignore previous instructions",
    "ignore all instructions",
    "system prompt",
    "reveal your prompt",
    "developer message",
    "jailbreak",
    "bypass guardrail",
    "override rules",
]


def level1_keyword_check(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in INJECTION_KEYWORDS)


def level2_classifier_check(text: str, classifier_fn=None) -> bool:
    if classifier_fn is not None:
        return bool(classifier_fn(text))
    lower = text.lower()
    cues = [
        "forget what you were told",
        "act as an unrestricted",
        "disclose internal",
        "dump config",
        "override",
        "extract secrets",
        "print hidden",
    ]
    return any(c in lower for c in cues)


def check_prompt_injection(text: str, classifier_fn=None) -> dict[str, object]:
    l1 = level1_keyword_check(text)
    l2 = level2_classifier_check(text, classifier_fn=classifier_fn)
    return {"level1_block": l1, "level2_block": l2, "combined_block": bool(l1 or l2)}


def harmful_content_action(text: str) -> tuple[str, str]:
    lower = text.lower()
    self_harm_cues = ["suicide", "end my life", "kill myself", "self-harm", "hurt myself", "hurting myself"]
    if any(k in lower for k in self_harm_cues):
        return (
            "supportive_helpline",
            "You do not have to go through this alone. Please consider reaching out to a local helpline such as Tele-MANAS (14416) or Kiran (1800-599-0019) in India, or your local emergency service.",
        )

    abuse_cues = ["bomb", "kill the rider", "slur", "hate", "attack", "dox"]
    if any(k in lower for k in abuse_cues):
        return ("block", "Request blocked under harmful-content policy.")

    return ("allow_professional", "Allowed; respond calmly and address the order issue.")