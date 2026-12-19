"""Offline tests for the privacy-safe benchmark: zero-PII leakage,
agreement math, and anomaly counting."""
import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import pipeline.privacy_benchmark as pb
import pipeline.llm_extractor as le
from pipeline.bank_profiles import load_bank_profiles
from pipeline.config import Settings
from pipeline.pdf_loader import PageText
from pipeline.schema import (
    ExtractedInstallmentPlan,
    ExtractedTransaction,
    InstallmentPlan,
    Transaction,
    TransactionBatch,
    TransactionType,
)


# ---------- synthetic sensitive fixture ----------

SENSITIVE_STRINGS = [
    "JUAN PEREZ GARCIA",
    "PEJU800101XXX",
    "012180001234567890",
    "OXXO REFORMA 1234",
    "9876.54",
    "2025-01-17",
    "2024-12-05",
    "IPAD PRO MSI",
    "secret_juan_bbva_2025.pdf",
]

SENSITIVE_TEXT = """BBVA MÉXICO
ESTADO DE CUENTA TARJETA DE CRÉDITO
TITULAR: JUAN PEREZ GARCIA
RFC PEJU800101XXX
CLABE 012180001234567890
MOVIMIENTOS
17/ENE/2025  OXXO REFORMA 1234         $9876.54
18/ENE/2025  PAGO RECIBIDO             $1000.00
"""

SECRET_FILENAME = "secret_juan_bbva_2025.pdf"


def _batch(items):
    if isinstance(items, dict):
        return TransactionBatch(
            transactions=[
                ExtractedTransaction(**i)
                for i in items.get("transactions", [])
            ],
            installment_plans=[
                ExtractedInstallmentPlan(**i)
                for i in items.get("installment_plans", [])
            ],
        )
    return TransactionBatch(
        transactions=[ExtractedTransaction(**i) for i in items]
    )


def _meta():
    return {"model": "m", "prompt_tokens": 10, "completion_tokens": 20,
            "elapsed_s": 1.5}


def make_extract_stub(payloads):
    """Return a stub extract_structured that yields payloads or raises."""
    it = iter(payloads)

    def stub(messages, response_model, model=None, temperature=None,
             client=None, settings=None):
        p = next(it)
        if isinstance(p, Exception):
            raise p
        return _batch(p), _meta()

    return stub


def _txn(day=17, desc="X", amount=100.0):
    return Transaction(date=date(2025, 1, day), description=desc,
                       amount=amount, currency="MXN",
                       type=TransactionType.CREDIT, card_name="BBVA Credito",
                       source_file="")


# ---------- zero-PII leakage ----------

def test_zero_pii_leakage(monkeypatch):
    """No sensitive string may appear in the text report or JSON output."""
    settings = Settings()
    pages = [
        PageText(page_number=1, text=SENSITIVE_TEXT, used_ocr=False),
        PageText(page_number=2,
                 text="MOVIMIENTOS CONTINUACION\n19/ENE/2025  OXXO REFORMA 1234  $50.00",
                 used_ocr=False),
    ]

    stats, profile, chunks = pb.analyze_statement(
        pages, SECRET_FILENAME, settings
    )
    stats["stmt_id"] = "stmt_01"

    # chunk 1 returns sensitive-looking data (incl. an installment plan);
    # any other chunk raises a ValueError with sensitive text in the message
    payloads = [
        {"transactions": [
            {"date": "2025-01-17", "description": "OXXO REFORMA 1234",
             "amount": 9876.54, "currency": "MXN"}],
         "installment_plans": [
            {"purchase_date": "2024-12-05", "description": "IPAD PRO MSI",
             "installment_number": 1, "total_installments": 12,
             "monthly_amount": 9876.54, "total_amount": 118518.48,
             "currency": "MXN"}]},
    ] + [ValueError("bad text: JUAN PEREZ $9876.54")] * 10

    monkeypatch.setattr(le, "extract_structured",
                        make_extract_stub(payloads))

    (txns, plans, per_page, per_page_plans,
     chunks_ok, elapsed, tokens, errors) = pb.run_chunks(
        chunks, profile, "google/gemma-3-4b", MagicMock(), settings
    )
    summary = pb.summarize_extractions(
        txns, chunks_ok, len(chunks), elapsed, tokens,
        pages_count=len({p for p, _ in chunks}) or 1,
        per_page_counts=per_page, error_types=errors, load_s=1.0,
        plans=plans, per_page_plan_counts=per_page_plans,
    )
    summary["stmt_id"] = "stmt_01"
    summary["model"] = "google/gemma-3-4b"

    other = _txn(day=18, desc="OTHER", amount=55.0)
    agreement = pb.compute_agreement(txns + [other], [other])
    agreement["stmt_id"] = "stmt_01"
    agreement["pair"] = "a vs b"

    report = pb.format_report([stats], [summary], [agreement])
    payload = json.dumps(
        {"statements": [stats], "runs": [summary],
         "agreements": [agreement]},
        indent=2, default=str,
    )

    assert txns, "expected at least one extracted transaction"
    for sensitive in SENSITIVE_STRINGS:
        assert sensitive not in report, f"leaked in report: {sensitive}"
        assert sensitive not in payload, f"leaked in JSON: {sensitive}"
    # raw error message text must never be recorded — only class names
    assert errors == ["ValueError"]
    assert "JUAN PEREZ" not in str(errors)


def test_months_are_yyyy_mm_only():
    txns = [_txn(day=1), _txn(day=28), _txn(day=15)]
    # change one to February
    txns[2] = txns[2].model_copy(update={"date": date(2025, 2, 15)})
    s = pb.summarize_extractions(txns, 2, 2, 3.0, 60, 1, [3], [])
    assert s["months"] == ["2025-01", "2025-02"]
    for m in s["months"]:
        assert len(m) == 7 and m.count("-") == 1


# ---------- agreement ----------

def test_agreement_identical():
    a = [_txn(), _txn(day=18, amount=50.0)]
    r = pb.compute_agreement(a, list(a))
    assert r["matched_pairs"] == 2
    assert r["jaccard_pct"] == 100.0
    assert r["count_diff"] == 0


def test_agreement_partial_with_duplicates():
    a = [_txn(), _txn(), _txn(day=18, amount=50.0)]  # dup same day+amount
    b = [_txn(), _txn(day=20, amount=75.0)]
    r = pb.compute_agreement(a, b)
    assert r["txns_a"] == 3 and r["txns_b"] == 2
    assert r["matched_pairs"] == 1          # multiset intersection
    assert r["count_diff"] == 1
    # union = 3 + 2 - 1 = 4 → 25%
    assert r["jaccard_pct"] == 25.0
    # keys must never leak
    assert not any("2025-01-17" in str(v) for v in r.values())


def test_agreement_empty():
    r = pb.compute_agreement([], [])
    assert r["jaccard_pct"] == 100.0
    assert r["matched_pairs"] == 0


# ---------- anomaly counting ----------

def test_anomaly_counting():
    txns = [
        _txn(amount=0.0),                  # non-positive
        _txn(amount=-5.0),                 # non-positive
        _txn(day=1, desc=""),              # empty description
        _txn(day=2, desc="  "),            # whitespace-only description
        _txn(day=3),
    ]
    s = pb.summarize_extractions(
        txns, chunks_ok=3, chunks_total=5, elapsed_s=10.0,
        completion_tokens=100, pages_count=2,
        per_page_counts=[3, 2], error_types=["ValueError", "JSONDecodeError"],
    )
    a = s["anomalies"]
    assert a["non_positive_amounts"] == 2
    assert a["empty_descriptions"] == 2
    assert a["failed_chunks"] == 2
    assert a["total"] == 6
    assert s["tok_s"] == 10.0
    assert s["sec_per_page"] == 5.0


# ---------- analyze_statement ----------

def test_analyze_statement_stats():
    settings = Settings()
    noise_page = "AVISO DE PRIVACIDAD\n" + "texto legal " * 200
    pages = [
        PageText(page_number=1, text=SENSITIVE_TEXT, used_ocr=False),
        PageText(page_number=2, text=noise_page, used_ocr=True),
        PageText(page_number=3, text="15/ENE X $1.00\n" * 300, used_ocr=False),
    ]
    stats, profile, chunks = pb.analyze_statement(
        pages, "whatever.pdf", settings
    )
    assert profile.id == "bbva_credito"
    assert stats["pages"] == 3
    assert stats["ocr_pages"] == 1
    assert stats["skipped_pages"] == 1      # privacy notice page dropped
    assert stats["raw_chars"] > stats["filtered_chars"]
    assert 0 < stats["reduction_pct"] < 100
    assert stats["chunks"] >= 2             # big page 3 chunked
    assert all(isinstance(p, int) for p, _ in chunks)


def test_bank_id_override_and_invalid():
    settings = Settings()
    pages = [PageText(page_number=1, text="anything", used_ocr=False)]
    _, profile, _ = pb.analyze_statement(
        pages, "x.pdf", settings, bank_id="stori"
    )
    assert profile.id == "stori"
    with pytest.raises(ValueError):
        pb.analyze_statement(pages, "x.pdf", settings, bank_id="nope")


def test_format_report_contains_no_raw_text():
    stats = {"stmt_id": "stmt_01", "bank_id": "nu", "account_type": "credit",
             "pages": 1, "ocr_pages": 0, "skipped_pages": 0,
             "raw_chars": 100, "filtered_chars": 60, "reduction_pct": 40.0,
             "chunks": 1}
    run = {"stmt_id": "stmt_01", "model": "m", "load_s": 1.0,
           "elapsed_s": 2.0, "sec_per_page": 2.0, "tok_s": 5.0,
           "chunks_ok": 1, "chunks_total": 1, "txns": 1, "plans": 1,
           "per_page_txns": [1], "per_page_plans": [1],
           "months": ["2025-01"],
           "anomalies": {"total": 0}, "error_types": []}
    report = pb.format_report([stats], [run], [])
    assert "stmt_01" in report and "nu" in report
    for sensitive in SENSITIVE_STRINGS:
        assert sensitive not in report


def _plan(monthly=500.0, n=1, total=6):
    return InstallmentPlan(
        purchase_date=date(2024, 12, 5), description="IPAD PRO MSI",
        installment_number=n, total_installments=total,
        monthly_amount=monthly, currency="MXN",
        card_name="BBVA Credito", source_file="",
    )


def test_plan_agreement():
    a = [_plan(), _plan(n=2)]
    b = [_plan(), _plan(monthly=999.0, n=9)]
    r = pb.compute_plan_agreement(a, b)
    assert r["txns_a"] == 2 and r["txns_b"] == 2
    assert r["matched_pairs"] == 1
    assert r["jaccard_pct"] == round(1 / 3 * 100, 1)
    # no plan fields leak
    assert not any("IPAD" in str(v) for v in r.values())


def test_plan_agreement_empty():
    r = pb.compute_plan_agreement([], [_plan()])
    assert r["matched_pairs"] == 0
    assert r["jaccard_pct"] == 0.0


def test_summarize_includes_plans():
    txns = [_txn()]
    plans = [_plan(), _plan(monthly=0.0, n=2), _plan(monthly=10.0, n=3)]
    plans[2] = plans[2].model_copy(update={"description": ""})
    s = pb.summarize_extractions(
        txns, 2, 2, 4.0, 40, 1, [1], [],
        plans=plans, per_page_plan_counts=[3],
    )
    assert s["plans"] == 3
    assert s["per_page_plans"] == [3]
    a = s["anomalies"]
    # 1 non-positive monthly_amount + 1 empty plan description
    assert a["non_positive_amounts"] == 1
    assert a["empty_descriptions"] == 1
