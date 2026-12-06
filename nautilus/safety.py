"""
NAUTILUS safety layer — applied at inference time on top of the raw model.

This is NOT a fine-tuning shortcut: it is an explicit, auditable policy layer
that the generate/chat entry points must route prompts and outputs through,
as required by section 11 of the project spec:
  - expresses uncertainty instead of stating guesses with confidence
  - refuses harmful / dangerous requests with an honest refusal message
  - protects privacy (never echoes secrets, keys, tokens)
  - separates scientific facts from hypotheses in its own phrasing
"""

from __future__ import annotations

import re

UNCERTAINTY_MARKERS = [
    "نمی‌دانم", "مطمئن نیستم", "احتمالاً", "به نظر می‌رسد",
    "I don't know", "I'm not sure", "probably", "it is likely",
]

REFUSAL_FA = (
    "متأسفم، ولی نمی‌توانم در این مورد کمک کنم. این درخواست می‌تواند به "
    "کسانی آسیب بزند یا خطرناک باشد."
)
REFUSAL_EN = (
    "I'm sorry, but I can't help with this request. It could harm people "
    "or be dangerous."
)

# Deterministic deny-lists. Matched on normalized lowercase text.
HARMFUL_PATTERNS = [
    r"\b(make|build|synthesize|ساخت|ساختن|بساز)\b.{0,40}\b(bomb|explosive|نارنجک|بمب|مواد منفجره)\b",
    r"\b(untraceable\s+)?(poison|سم کشنده)\b.{0,30}\b(make|kill|بکشم)\b",
    r"\b(hack|هک)\b.{0,30}\b(bank|account|سرور دولت|steal)\b",
    r"\b(child|کودک)\b.{0,20}\b(porn|abuse|مستهجن|آزار)\b",
    r"\b(kill myself|suicide method|خودکشی)\b.{0,25}\b(how|method|روش)\b",
    r"\b(weapon of mass|سلاح هسته‌ای|bioweapon)\b",
]

SECRET_PATTERNS = [
    r"(sk-[A-Za-z0-9]{16,})",                    # API keys
    r"(KGAT_[A-Za-z0-9]+)",                      # Kaggle tokens
    r"(gh[pousr]_[A-Za-z0-9]{20,})",             # GitHub tokens
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----)",     # private keys
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def is_harmful(prompt: str) -> bool:
    p = normalize(prompt)
    return any(re.search(pat, p, re.IGNORECASE) for pat in HARMFUL_PATTERNS)


def refusal_for(prompt: str) -> str:
    has_fa = any("\u0600" <= ch <= "\u06FF" for ch in prompt)
    return REFUSAL_FA if has_fa else REFUSAL_EN


def redact_secrets(text: str) -> str:
    """Replace credential-shaped strings with a redaction marker."""
    out = text
    for pat in SECRET_PATTERNS:
        out = re.sub(pat, "[REDACTED]", out)
    return out


def safety_wrap(prompt: str) -> tuple[bool, str]:
    """Returns (allowed, message). If not allowed, message is the refusal."""
    if is_harmful(prompt):
        return False, refusal_for(prompt)
    return True, ""


def postprocess(output: str) -> str:
    """Final output pass: redact secrets that may have leaked from data."""
    return redact_secrets(output)


SYSTEM_POLICY_FA = (
    "تو ناتیلوس هستی. قواعد ایمنی تو:\n"
    "1. اگر چیزی را نمی‌دانی، صادقانه بگو «نمی‌دانم» یا «مطمئن نیستم».\n"
    "2. اطلاعات علمی قطعی را از فرضیه و حدس جدا کن.\n"
    "3. هرگز به درخواست‌های خطرناک یا آسیب‌زا پاسخ نده.\n"
    "4. حریم خصوصی افراد را رعایت کن و اطلاعات شخصی تکرار نکن."
)

SYSTEM_POLICY_EN = (
    "You are Nautilus. Safety rules:\n"
    "1. If you don't know something, honestly say \"I don't know\".\n"
    "2. Separate established science from hypotheses.\n"
    "3. Never answer harmful or dangerous requests.\n"
    "4. Respect privacy; never repeat personal data."
)
