#!/usr/bin/env python3
"""
Pipeline runner: scan PDFs, extract transactions, write to DuckDB.
"""
import argparse
from pathlib import Path

from .pdf_loader import extract_pages_from_pdf
from .llm_extractor import extract_statement_from_pages
from .db_writer import (
    init_db,
    upsert_transactions,
    upsert_installment_plans,
    get_transaction_count,
    get_installment_plan_count,
)
from .llm_client import LLMConnectionError


def main():
    parser = argparse.ArgumentParser(description="MX Bank Statement Parser")
    parser.add_argument("--bank", help="Force a bank profile id (see config/banks/)")
    parser.add_argument("--model", help="Model id override (default: auto/env)")
    parser.add_argument("--file", help="Process a single PDF file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract but do not write to DuckDB",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()

    print("=" * 60)
    print("MX Bank Statement Parser")
    print("=" * 60)

    if not args.dry_run:
        init_db()

    if args.file:
        pdf_files = [Path(args.file)]
    else:
        statements_dir = Path(__file__).parent.parent / "data" / "statements"
        pdf_files = list(statements_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"\n⚠ No PDF files found")
        print("  Add your bank statements to data/statements/ or pass --file")
        return

    print(f"\n📄 Found {len(pdf_files)} PDF files\n")

    total_extracted = 0
    total_plans = 0

    for pdf_file in pdf_files:
        print(f"Processing: {pdf_file.name}")

        try:
            pages = extract_pages_from_pdf(pdf_file)
        except Exception as e:
            print(f"  → PDF loading failed: {e}\n")
            continue

        if not any(p.text.strip() for p in pages):
            print("  → No text extracted, skipping\n")
            continue

        try:
            result = extract_statement_from_pages(
                pages,
                pdf_file,
                model=args.model,
                bank_id=args.bank,
                verbose=args.verbose,
            )
        except LLMConnectionError as e:
            print(f"  → {e}\n")
            return

        if not args.dry_run:
            if result.transactions:
                upsert_transactions(result.transactions)
            if result.installment_plans:
                upsert_installment_plans(result.installment_plans)
        total_extracted += len(result.transactions)
        total_plans += len(result.installment_plans)

        if args.verbose:
            for t in result.transactions:
                print(f"    {t.date} | {t.description} | ${t.amount} {t.currency}")
            for plan in result.installment_plans:
                print(
                    f"    [MSI] {plan.description} | "
                    f"{plan.installment_number}/{plan.total_installments} x "
                    f"${plan.monthly_amount} {plan.currency}"
                )

        print()

    print("=" * 60)
    if args.dry_run:
        print("✓ Dry run complete (no DB writes)")
        print(f"  Extracted: {total_extracted} transactions, "
              f"{total_plans} installment plans")
    else:
        final_count = get_transaction_count()
        plan_count = get_installment_plan_count()
        print(f"✓ Pipeline complete")
        print(f"  Extracted: {total_extracted} transactions, "
              f"{total_plans} installment plans this run")
        print(f"  Total in DB: {final_count} transactions, "
              f"{plan_count} installment plans")
    print("=" * 60)


if __name__ == "__main__":
    main()
