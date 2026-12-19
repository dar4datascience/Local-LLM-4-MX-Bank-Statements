"""Per-bank YAML profiles: detection rules, boilerplate pre-filtering,
parsing hints and few-shot examples."""
import re
import unicodedata
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .schema import TransactionType


class DetectionRules(BaseModel):
    identity_keywords: list[str] = Field(default_factory=list)
    required_keywords: list[str] = Field(default_factory=list)
    any_keywords: list[str] = Field(default_factory=list)
    exclude_keywords: list[str] = Field(default_factory=list)


class PreFilterRules(BaseModel):
    skip_page_patterns: list[str] = Field(default_factory=list)
    strip_line_patterns: list[str] = Field(default_factory=list)


class FewShotExample(BaseModel):
    input: str
    output: list[dict]


class BankProfile(BaseModel):
    id: str
    card_name: str
    account_type: TransactionType
    currency: str = "MXN"
    priority: int = 10
    detection: DetectionRules = Field(default_factory=DetectionRules)
    pre_filter: PreFilterRules = Field(default_factory=PreFilterRules)
    parsing_hints: list[str] = Field(default_factory=list)
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)


def _normalize(text: str) -> str:
    """Lowercase + strip accents so 'crédito' matches 'credito'."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _keyword_matches(keyword: str, haystack: str) -> bool:
    """Match a keyword against normalized haystack.

    Short keywords (<= 3 normalized chars) use word-boundary matching where
    '_' and '-' count as separators, so 'nu' does not match 'numero'.
    """
    kw = _normalize(keyword)
    if not kw:
        return False
    if len(kw) <= 3:
        start = r"(?<![a-z0-9])" if kw[0].isalnum() else ""
        end = r"(?![a-z0-9])" if kw[-1].isalnum() else ""
        pattern = start + re.escape(kw) + end
        return re.search(pattern, haystack) is not None
    return kw in haystack


def _rules_match(rules: DetectionRules, haystack: str) -> bool:
    if any(_keyword_matches(k, haystack) for k in rules.exclude_keywords):
        return False
    if not all(_keyword_matches(k, haystack) for k in rules.required_keywords):
        return False
    if rules.identity_keywords and not any(
        _keyword_matches(k, haystack) for k in rules.identity_keywords
    ):
        return False
    if rules.any_keywords and not any(
        _keyword_matches(k, haystack) for k in rules.any_keywords
    ):
        return False
    return True


def load_bank_profiles(banks_dir: Path | None = None) -> dict[str, BankProfile]:
    """Load all YAML bank profiles. Defaults to <repo_root>/config/banks."""
    if banks_dir is None:
        banks_dir = Path(__file__).parent.parent / "config" / "banks"
    profiles: dict[str, BankProfile] = {}
    for path in sorted(banks_dir.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        profile = BankProfile.model_validate(data)
        profiles[profile.id] = profile
    return profiles


def detect_bank(
    text: str,
    filename: str,
    profiles: dict[str, BankProfile] | None = None,
) -> BankProfile:
    """Detect the bank profile for a statement from filename + leading text."""
    profiles = profiles or load_bank_profiles()
    default = profiles.get("_default")
    ranked = sorted(profiles.values(), key=lambda p: p.priority, reverse=True)

    # Header pass first: statement bodies often mention other banks in SPEI
    # transfer descriptions — only widen the search if the header misses.
    for haystack in (
        _normalize(filename + "\n" + text[:1500]),
        _normalize(filename + "\n" + text[:8000]),
    ):
        for profile in ranked:
            if profile.id == "_default":
                continue
            if _rules_match(profile.detection, haystack):
                return profile

    if default is not None:
        return default
    return BankProfile(
        id="_default",
        card_name="Unknown",
        account_type=TransactionType.DEBIT,
        priority=0,
    )


_DATE_TOKEN_RE = re.compile(
    r"\b\d{1,2}[/\-.](?:\d{1,2}|ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)\b"
    r"|\b\d{1,2}\s+(?:de\s+)?(?:ene|feb|mar|abr|may|jun|jul|ago|sep|oct|nov|dic)\b"
    r"|\b20\d{2}-\d{2}-\d{2}\b"
)
_AMOUNT_RE = re.compile(r"\d+[.,]\d{2}\b")


def has_transaction_signals(text: str) -> bool:
    """True if text plausibly contains transactions (a date AND an amount)."""
    norm = _normalize(text)
    return bool(_AMOUNT_RE.search(norm) and _DATE_TOKEN_RE.search(norm))


def filter_page_text(text: str, profile: BankProfile) -> str:
    """Apply pre-filter rules: skip boilerplate pages, strip noise lines."""
    for pattern in profile.pre_filter.skip_page_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return ""

    lines = text.splitlines()
    kept = []
    for line in lines:
        # Drop SAT CFDI digital seals / Cadena Original base64 strings.
        if re.search(r"\S{80,}", line):
            continue
        if any(
            re.search(pattern, line, re.IGNORECASE)
            for pattern in profile.pre_filter.strip_line_patterns
        ):
            continue
        kept.append(line)

    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip()
    if cleaned and not has_transaction_signals(cleaned):
        return ""
    return cleaned
