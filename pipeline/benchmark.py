#!/usr/bin/env python3
"""Benchmark LM Studio models on synthetic Mexican bank statement fixtures.

Usage:
    uv run python -m pipeline.benchmark [--models m1 m2 ...]
        [--auto-load] [--context 4096] [--pdf path/to/statement.pdf]
"""
import argparse
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .bank_profiles import load_bank_profiles, detect_bank, filter_page_text
from .config import get_settings
from .llm_client import get_client, resolve_model, extract_structured, LLMConnectionError
from .llm_extractor import build_extraction_messages, chunk_text
from .pdf_loader import extract_pages_from_pdf
from .schema import TransactionBatch


@dataclass
class Fixture:
    bank_id: str
    filename: str
    text: str
    expected: list[dict] = field(default_factory=list)  # {date, amount, description}


def _fixture_text(header: str, txn_lines: list[str], noise_lines: list[str]) -> str:
    return "\n".join([header, *noise_lines[:2], *txn_lines, *noise_lines[2:]])


def synthetic_fixtures() -> list[Fixture]:
    noise = [
        "SALDO ANTERIOR                                        $5,432.10",
        "PAGO MINIMO                                             $350.00",
        "Página 1 de 3",
        "Este documento es informativo, consulte términos y condiciones.",
    ]
    return [
        Fixture(
            bank_id="bbva_credito",
            filename="bbva_credito_ene2025.pdf",
            text=_fixture_text(
                "BBVA MÉXICO\nESTADO DE CUENTA TARJETA DE CRÉDITO\nPERIODO: ENE 2025",
                [
                    "15/ENE/2025  OXXO COMPRA CENTRO           $125.50",
                    "16/ENE/2025  UBER TRIP CDMX                $89.00",
                    "20/ENE/2025  PAGO RECIBIDO            $1,000.00",
                ],
                noise,
            ),
            expected=[
                {"date": "2025-01-15", "amount": 125.50, "description": "OXXO COMPRA CENTRO"},
                {"date": "2025-01-16", "amount": 89.00, "description": "UBER TRIP CDMX"},
                {"date": "2025-01-20", "amount": 1000.00, "description": "PAGO RECIBIDO"},
            ],
        ),
        Fixture(
            bank_id="bbva_nomina",
            filename="bbva_nomina_ene2025.pdf",
            text=_fixture_text(
                "BBVA MÉXICO\nESTADO DE CUENTA - CUENTA DE NÓMINA\nCLABE INTERBANCARIA 0123456789",
                [
                    "05/ENE  DEPOSITO NOMINA EMPRESA SA     $8,500.00",
                    "06/ENE  RETIRO CAJERO 1234            $1,000.00",
                    "10/ENE  COMPRA SORIANA                  $432.10",
                ],
                noise,
            ),
            expected=[
                {"date": "2025-01-05", "amount": 8500.00, "description": "DEPOSITO NOMINA"},
                {"date": "2025-01-06", "amount": 1000.00, "description": "RETIRO CAJERO"},
                {"date": "2025-01-10", "amount": 432.10, "description": "COMPRA SORIANA"},
            ],
        ),
        Fixture(
            bank_id="hsbc_credito",
            filename="hsbc_credito_ene2025.pdf",
            text=_fixture_text(
                "HSBC MÉXICO\nESTADO DE CUENTA TARJETA DE CRÉDITO",
                [
                    "02-ENE-2025  WALMART SUPERCENTER      $1,540.20",
                    "03-ENE-2025  SPOTIFY PREMIUM            $129.00",
                    "07-ENE-2025  PAGO RECIBIDO GRACIAS    $2,000.00",
                ],
                noise,
            ),
            expected=[
                {"date": "2025-01-02", "amount": 1540.20, "description": "WALMART"},
                {"date": "2025-01-03", "amount": 129.00, "description": "SPOTIFY"},
                {"date": "2025-01-07", "amount": 2000.00, "description": "PAGO RECIBIDO"},
            ],
        ),
        Fixture(
            bank_id="nu",
            filename="nu_ene2025.pdf",
            text=_fixture_text(
                "NU MEXICO FINANCIERA\nESTADO DE CUENTA TARJETA NU",
                [
                    "03 ENE 2025  AMAZON MX COMPRA         $420.00",
                    "08 ENE 2025  NETFLIX                 $299.00",
                    "12 ENE 2025  PAGO RECIBIDO           $800.00",
                ],
                noise,
            ),
            expected=[
                {"date": "2025-01-03", "amount": 420.00, "description": "AMAZON"},
                {"date": "2025-01-08", "amount": 299.00, "description": "NETFLIX"},
                {"date": "2025-01-12", "amount": 800.00, "description": "PAGO RECIBIDO"},
            ],
        ),
    ]


def lms_unload_all():
    subprocess.run(["lms", "unload", "--all"], capture_output=True)


def lms_load(model: str, context: int) -> float:
    started = time.monotonic()
    res = subprocess.run(
        ["lms", "load", "--gpu", "off", "-c", str(context),
         "--parallel", "1", model, "-y"],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise LLMConnectionError(
            f"`lms load {model}` failed: {res.stderr.strip() or res.stdout.strip()}"
        )
    return time.monotonic() - started


def _description_matches(expected_desc: str, actual_desc: str) -> bool:
    e = expected_desc.lower()
    a = actual_desc.lower()
    return e in a or a in e or e.split()[0] in a


def evaluate(batch: TransactionBatch, expected: list[dict]) -> tuple[float, float]:
    """Return (recall, exact_match) over expected transactions."""
    if not expected:
        return 1.0, 1.0
    remaining = list(batch.transactions)
    hits = 0
    for exp in expected:
        found = None
        for i, t in enumerate(remaining):
            if (
                str(t.date) == exp["date"]
                and abs(float(t.amount) - exp["amount"]) <= 0.01
                and _description_matches(exp["description"], t.description)
            ):
                found = i
                break
        if found is not None:
            hits += 1
            remaining.pop(found)
    recall = hits / len(expected)
    return recall, recall  # exact_match == recall (date+amount within 0.01)


def run_fixture(client, model, fixture, profiles, settings) -> dict:
    profile = profiles.get(fixture.bank_id) or detect_bank(
        fixture.text, fixture.filename, profiles
    )
    filtered = filter_page_text(fixture.text, profile) or fixture.text
    total_prompt = total_completion = 0
    elapsed = 0.0
    all_txns = []
    json_valid = True
    try:
        for chunk in chunk_text(filtered, settings.max_chars_per_chunk):
            messages = build_extraction_messages(chunk, profile)
            batch, meta = extract_structured(
                messages, TransactionBatch, model=model,
                client=client, settings=settings,
            )
            all_txns.extend(batch.transactions)
            total_prompt += meta.get("prompt_tokens") or 0
            total_completion += meta.get("completion_tokens") or 0
            elapsed += meta.get("elapsed_s") or 0
    except (LLMConnectionError, Exception) as e:
        print(f"    {fixture.bank_id}: failed: {e}")
        return {"elapsed_s": 0.0, "gen_tok_s": 0.0, "json_valid": False,
                "recall": 0.0, "exact_match": 0.0}

    merged = TransactionBatch(transactions=all_txns)
    recall, exact = evaluate(merged, fixture.expected)
    return {
        "elapsed_s": elapsed,
        "gen_tok_s": (total_completion / elapsed) if elapsed > 0 else 0.0,
        "json_valid": json_valid,
        "recall": recall,
        "exact_match": exact,
        "n_txns": len(all_txns),
        "completion_tokens": total_completion,
    }


def main():
    parser = argparse.ArgumentParser(description="LLM extraction benchmark")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Model ids (default: currently loaded model)")
    parser.add_argument("--auto-load", action="store_true",
                        help="Use lms unload --all / lms load per model")
    parser.add_argument("--context", type=int, default=4096,
                        help="Context size for lms load -c")
    parser.add_argument("--pdf", help="Also run a real PDF through the pipeline")
    args = parser.parse_args()

    settings = get_settings()
    client = get_client(settings)
    profiles = load_bank_profiles()
    fixtures = synthetic_fixtures()

    if args.auto_load and not args.models:
        parser.error("--auto-load requires --models")
    models = args.models or [None]

    print(f"{'model':<28} {'load_s':>7} {'elapsed_s':>9} {'tok/s':>6} "
          f"{'json':>5} {'recall':>6} {'exact':>6}")
    print("-" * 72)

    for m in models:
        load_s = None
        if args.auto_load:
            lms_unload_all()
            load_s = lms_load(m, args.context)

        try:
            resolved = resolve_model(client, m, settings)
        except LLMConnectionError as e:
            print(f"{m or 'auto':<28} ERROR: {e}")
            continue

        tot_elapsed = 0.0
        tot_toks = 0
        json_ok = True
        recalls, exacts = [], []

        for fixture in fixtures:
            res = run_fixture(client, resolved, fixture, profiles, settings)
            tot_elapsed += res["elapsed_s"]
            tot_toks += res.get("completion_tokens") or 0
            json_ok = json_ok and res["json_valid"]
            recalls.append(res["recall"])
            exacts.append(res["exact_match"])

        tok_s = f"{tot_toks / tot_elapsed:.1f}" if tot_elapsed > 0 else "-"
        load_str = f"{load_s:.1f}" if load_s is not None else "-"
        print(f"{resolved:<28} "
              f"{load_str:>7} "
              f"{tot_elapsed:>9.1f} "
              f"{tok_s:>6} "
              f"{'yes' if json_ok else 'no':>5} "
              f"{sum(recalls)/len(recalls):>6.2f} "
              f"{sum(exacts)/len(exacts):>6.2f}")

        if args.pdf:
            pdf_path = Path(args.pdf)
            print(f"\nRunning PDF: {pdf_path.name}")
            pages = extract_pages_from_pdf(pdf_path)
            from .llm_extractor import extract_transactions_from_pages
            started = time.monotonic()
            txns = extract_transactions_from_pages(
                pages, pdf_path, model=resolved, verbose=True
            )
            print(f"  → {len(txns)} transactions in "
                  f"{time.monotonic()-started:.1f}s")


if __name__ == "__main__":
    main()
