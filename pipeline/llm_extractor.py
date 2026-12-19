"""LLM-based statement extraction: bank detection, pre-filtering,
page-by-page chunking, and dual-output (transactions + installment plans)
structured extraction via the shared client."""
import json as _json
import re
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

from .bank_profiles import (
    BankProfile,
    detect_bank,
    filter_page_text,
    load_bank_profiles,
)
from .config import Settings, get_settings
from .llm_client import (
    LLMConnectionError,
    LLMTimeoutError,
    extract_structured,
)
from .pdf_loader import PageText
from .schema import (
    InstallmentPlan,
    StatementExtractionResult,
    Transaction,
    TransactionBatch,
)


SYSTEM_PROMPT_TEMPLATE = """You are a financial data extraction assistant. Extract ALL data from a Mexican bank statement.

Bank: {card_name}
Account type: {account_type}
Currency: {currency}
{parsing_hints_section}
Return ONLY valid JSON matching this schema:
{{
  "transactions": [{{"date": "YYYY-MM-DD", "description": "...", "amount": 123.45, "currency": "MXN"}}],
  "installment_plans": [{{"purchase_date": "YYYY-MM-DD", "description": "...", "installment_number": 1, "total_installments": 12, "monthly_amount": 123.45, "total_amount": 1481.40, "remaining_balance": 1111.05, "currency": "MXN"}}]
}}

Rules:
- "transactions": regular purchases, debit/credit movements, fees, and payments (PAGO RECIBIDO, SU PAGO GRACIAS, SPEI, COMPRA, RETIRO, DEPOSITO). Positive amounts. Ignore summary/balance/footer rows.
- "installment_plans": active monthly payment plans / MSI (Meses Sin Intereses, Compras a Plazos, Pagos Diferidos, Mensualidad X de Y). Do NOT duplicate MSI summary rows into "transactions".
- Use null for unknown optional fields; both arrays may be empty.{few_shot_section}"""


def chunk_text(text: str, max_chars: int = 4500) -> list[str]:
    """Split text on line boundaries into chunks <= max_chars.

    A single line longer than max_chars is hard-split.
    """
    chunks: list[str] = []
    current = ""
    for line in text.splitlines():
        while len(line) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:max_chars])
            line = line[max_chars:]
        if current and len(current) + len(line) + 1 > max_chars:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


_YEAR_RE = re.compile(r"\b(20(?:1[5-9]|2\d|3[0-5]))\b")
_PERIOD_KEYWORDS = (
    "periodo", "corte", "fecha de corte", "estado de cuenta",
    "emision", "del", "al",
)


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def extract_statement_year(pages: list[PageText]) -> int | None:
    """Infer the statement year from page 1-2 headers.

    Prefers a 4-digit year (2015-2035) appearing within +/-80 chars of a
    period keyword (periodo, corte, estado de cuenta, emision, del, al);
    otherwise the most frequent valid year; else None.
    """
    for page in pages[:2]:
        norm = _normalize_text(page.text)
        years = [int(m.group(1)) for m in _YEAR_RE.finditer(norm)]
        if not years:
            continue
        for m in _YEAR_RE.finditer(norm):
            window = norm[max(0, m.start() - 80):m.end() + 80]
            if any(k in window for k in _PERIOD_KEYWORDS):
                return int(m.group(1))
        return Counter(years).most_common(1)[0][0]
    return None


def sanitize_date_year(d: date, statement_year: int | None) -> date | None:
    """Fix obviously wrong years (e.g. 1054, 2099) using the statement year."""
    if 2000 <= d.year <= 2035:
        return d
    if statement_year is None:
        return None
    try:
        return d.replace(year=statement_year)
    except ValueError:
        # Feb 29 on a non-leap statement year -> Feb 28
        return d.replace(year=statement_year, day=28)


def _split_in_half(text: str) -> tuple[str, str]:
    """Split text near its midpoint on a line boundary (hard-split if needed)."""
    mid = len(text) // 2
    nl = text.find("\n", mid)
    if nl != -1 and nl - mid < 300:
        return text[:nl], text[nl + 1:]
    back = text.rfind("\n", 0, mid)
    if back != -1 and mid - back < 300:
        return text[:back], text[back + 1:]
    return text[:mid], text[mid:]


def extract_chunk_with_retry(
    chunk: str,
    profile: BankProfile,
    page_number: int | None,
    statement_year: int | None,
    model: str | None,
    client,
    settings: Settings,
) -> tuple[TransactionBatch, dict]:
    """Extract one chunk; on timeout, split oversized chunks in half and retry."""
    try:
        return extract_structured(
            build_extraction_messages(chunk, profile, page_number, statement_year),
            TransactionBatch, model=model, client=client, settings=settings,
        )
    except LLMConnectionError:
        raise
    except LLMTimeoutError:
        if len(chunk) <= 600:
            raise
        merged_txns, merged_plans = [], []
        elapsed = 0.0
        prompt_toks = 0
        completion_toks = 0
        resolved = None
        for half in _split_in_half(chunk):
            if not half.strip():
                continue
            batch, meta = extract_structured(
                build_extraction_messages(
                    half, profile, page_number, statement_year
                ),
                TransactionBatch, model=model, client=client, settings=settings,
            )
            merged_txns.extend(batch.transactions)
            merged_plans.extend(batch.installment_plans)
            elapsed += meta.get("elapsed_s") or 0.0
            prompt_toks += meta.get("prompt_tokens") or 0
            completion_toks += meta.get("completion_tokens") or 0
            resolved = meta.get("model")
        return (
            TransactionBatch(
                transactions=merged_txns, installment_plans=merged_plans
            ),
            {
                "model": resolved,
                "prompt_tokens": prompt_toks,
                "completion_tokens": completion_toks,
                "elapsed_s": elapsed,
                "split_retry": True,
            },
        )


def build_extraction_messages(
    text_chunk: str,
    profile: BankProfile,
    page_number: int | None = None,
    statement_year: int | None = None,
) -> list[dict]:
    """Build [system, user] messages for one chunk."""
    hints = ""
    if profile.parsing_hints:
        hints = "Bank-specific parsing hints:\n" + "\n".join(
            f"- {h}" for h in profile.parsing_hints
        ) + "\n"

    shots = ""
    for i, ex in enumerate(profile.few_shot_examples, start=1):
        shots += (
            f"\n\nExample {i} input:\n{ex.input}\n"
            f"Example {i} output:\n{_json.dumps({'transactions': ex.output}, ensure_ascii=False)}"
        )
    few_shot_section = f"\nFew-shot examples:{shots}" if shots else ""

    system = SYSTEM_PROMPT_TEMPLATE.format(
        card_name=profile.card_name,
        account_type=profile.account_type.value,
        currency=profile.currency,
        parsing_hints_section=hints,
        few_shot_section=few_shot_section,
    )

    page_note = f" (page {page_number})" if page_number else ""
    year_note = (
        f"Statement period year: {statement_year}. Use {statement_year} for "
        f"any date missing a 4-digit year; never output years outside "
        f"2000-2035.\n"
        if statement_year
        else ""
    )
    user = (
        f"Bank statement text{page_note}:\n{text_chunk}\n\n"
        f"{year_note}JSON:"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def extract_statement_from_pages(
    pages: list[PageText],
    source_file: Path,
    model: str | None = None,
    bank_id: str | None = None,
    client=None,
    settings: Settings | None = None,
    verbose: bool = False,
) -> StatementExtractionResult:
    """Extract transactions AND installment plans page-by-page."""
    settings = settings or get_settings()
    profiles = load_bank_profiles()

    full_text = "\n".join(p.text for p in pages)
    if bank_id:
        profile = profiles.get(bank_id)
        if profile is None:
            raise ValueError(
                f"Unknown bank id '{bank_id}'. Available: {sorted(profiles)}"
            )
    else:
        profile = detect_bank(full_text, source_file.name, profiles)

    statement_year = extract_statement_year(pages)
    print(f"  → Detected bank: {profile.card_name} ({profile.account_type.value})")

    result = StatementExtractionResult(
        bank_id=profile.id, card_name=profile.card_name
    )

    for page in pages:
        filtered = filter_page_text(page.text, profile)
        if not filtered:
            if verbose:
                print(f"  → Page {page.page_number}: skipped (boilerplate/empty)")
            continue

        for chunk in chunk_text(filtered, settings.max_chars_per_chunk):
            try:
                batch, meta = extract_chunk_with_retry(
                    chunk, profile, page.page_number, statement_year,
                    model, client, settings,
                )
            except LLMConnectionError:
                raise
            except Exception as e:
                print(f"  → Page {page.page_number}: extraction failed: {type(e).__name__}")
                continue

            if verbose:
                print(
                    f"  → Page {page.page_number}: {len(batch.transactions)} txns, "
                    f"{len(batch.installment_plans)} plans "
                    f"(model={meta['model']}, {meta['elapsed_s']}s)"
                )

            for item in batch.transactions:
                try:
                    sane_date = sanitize_date_year(item.date, statement_year)
                    if sane_date is None:
                        continue
                    result.transactions.append(
                        Transaction(
                            date=sane_date,
                            description=item.description,
                            amount=float(item.amount),
                            currency=item.currency or profile.currency,
                            type=profile.account_type,
                            card_name=profile.card_name,
                            source_file=source_file.name,
                        )
                    )
                except Exception:
                    continue

            for item in batch.installment_plans:
                try:
                    sane_purchase = (
                        sanitize_date_year(item.purchase_date, statement_year)
                        if item.purchase_date
                        else None
                    )
                    result.installment_plans.append(
                        InstallmentPlan(
                            purchase_date=sane_purchase,
                            description=item.description,
                            installment_number=item.installment_number,
                            total_installments=item.total_installments,
                            monthly_amount=float(item.monthly_amount),
                            total_amount=item.total_amount,
                            remaining_balance=item.remaining_balance,
                            currency=item.currency or profile.currency,
                            card_name=profile.card_name,
                            source_file=source_file.name,
                        )
                    )
                except Exception:
                    continue

    print(
        f"  → Extracted {len(result.transactions)} transactions, "
        f"{len(result.installment_plans)} installment plans"
    )
    return result


def extract_transactions_from_pages(
    pages: list[PageText],
    source_file: Path,
    model: str | None = None,
    bank_id: str | None = None,
    client=None,
    settings: Settings | None = None,
    verbose: bool = False,
) -> list[Transaction]:
    """Backwards-compatible: returns only the transactions list."""
    return extract_statement_from_pages(
        pages, source_file, model=model, bank_id=bank_id,
        client=client, settings=settings, verbose=verbose,
    ).transactions


def extract_transactions(
    text: str,
    source_file: Path,
    model: str | None = None,
    bank_id: str | None = None,
    client=None,
    settings: Settings | None = None,
) -> list[Transaction]:
    """Backwards-compatible entry point taking raw statement text."""
    pages = [PageText(page_number=1, text=text, used_ocr=False)]
    return extract_transactions_from_pages(
        pages, source_file, model=model, bank_id=bank_id,
        client=client, settings=settings,
    )
