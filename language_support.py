"""Small language detector for the rule-based order assistant."""

import re

URDU_SCRIPT = re.compile(r"[\u0600-\u06FF]")
ROMAN_URDU = re.compile(
    r"\b(urdu|اردو|mujhe|mujhy|mujhay|chahiye|chaheye|mangwana|mangwani|"
    r"haan|han|ji|nahi|nahin|theek|kitne|kitna|ghar|pata|address|mera|apna|"
    r"aik|ek|do|teen|char|paanch|lekin|karein|karna|krna|bataein|batain)\b",
    re.IGNORECASE,
)
ENGLISH_CHOICE = re.compile(r"\b(english|in english|speak english)\b", re.IGNORECASE)


def detect_language(text: str, fallback: str = "en") -> str:
    """Return ``ur`` for Urdu script/common Roman Urdu, otherwise ``en``."""
    if URDU_SCRIPT.search(text) or ROMAN_URDU.search(text):
        return "ur"
    if ENGLISH_CHOICE.search(text):
        return "en"
    return fallback if fallback in {"ur", "en"} else "en"
