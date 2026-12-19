#!/usr/bin/env python3
"""Privacy-safe real-statement benchmark.

Compares local LLM models on real Mexican bank statements while guaranteeing
zero sensitive data in output: no filenames, raw text, descriptions, amounts,
full dates, prompts, or raw exception messages — only aggregate metrics.

Usage:
    uv run python -m pipeline.privacy_benchmark \
        [--dir data/statements] [--pdf path/to/file.pdf] \
        [--models google/gemma-3-4b qwen2.5-3b-instruct] \
        [--auto-load | --no-auto-load] [--context 4096] [--out report.json]
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .bank_profiles import (
    BankProfile,
    detect_bank,
    filter_page_text,
    load_bank_profiles,
)
from .benchmark import lms_load, lms_unload_all
from .config import Settings, get_settings
from .llm_client import (
    LLMConnectionError,
    extract_structured,
    get_client,
    resolve_model,
)
from .llm_extractor import (
    build_extraction_messages,
    chunk_text,
    extract_chunk_with_retry,
    extract_statement_year,
    sanitize_date_year,
)
from .pdf_loader import PageText, extract_pages_from_pdf
from .schema import InstallmentPlan, Transaction, TransactionBatch


def analyze_statement(
    pages: list[PageText],
    filename: str,
    settings: Settings,
    bank_id: str | None = None,
) -> tuple[dict, BankProfile, list[tuple[int, str]]]:
    """Profile a statement: detect bank, apply pre-filter, build chunks.

    Returns (stats_dict, profile, [(page_number, chunk_text), ...]).
    stats_dict contains only aggregate metrics — no text content.
    """
    profiles = load_bank_profiles()
    if bank_id:
        profile = profiles.get(bank_id)
        if profile is None:
            raise ValueError(f"Unknown bank id '{bank_id}'")
    else:
        profile = detect_bank("\n".join(p.text for p in pages), filename, profiles)

    raw_chars = sum(len(p.text) for p in pages)
    filtered_chars = 0
    skipped_pages = 0
    chunks: list[tuple[int, str]] = []

    for page in pages:
        filtered = filter_page_text(page.text, profile)
        if not filtered.strip():
            skipped_pages += 1
            continue
        filtered_chars += len(filtered)
        for chunk in chunk_text(filtered, settings.max_chars_per_chunk):
            chunks.append((page.page_number, chunk))

    stats = {
        "bank_id": profile.id,
        "account_type": profile.account_type.value,
        "pages": len(pages),
        "ocr_pages": sum(1 for p in pages if p.used_ocr),
        "skipped_pages": skipped_pages,
        "raw_chars": raw_chars,
        "filtered_chars": filtered_chars,
        "reduction_pct": (
            round((1 - filtered_chars / raw_chars) * 100, 1) if raw_chars else 0.0
        ),
        "chunks": len(chunks),
    }
    return stats, profile, chunks


def _group_pages(chunks: list[tuple[int, str]]) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = {}
    for page_number, chunk in chunks:
        grouped.setdefault(page_number, []).append(chunk)
    return grouped


def run_chunks(
    chunks: list[tuple[int, str]],
    profile: BankProfile,
    model: str,
    client,
    settings: Settings,
) -> tuple[
    list[Transaction],
    list[InstallmentPlan],
    list[int],
    list[int],
    int,
    float,
    int,
    list[str],
]:
    """Run extraction over all chunks for one model.

    Returns (txns, plans, per_page_txns, per_page_plans, chunks_ok,
    elapsed_s, completion_tokens, error_types).
    Only exception CLASS NAMES are ever recorded.
    """
    txns: list[Transaction] = []
    plans: list[InstallmentPlan] = []
    per_page_txns: list[int] = []
    per_page_plans: list[int] = []
    chunks_ok = 0
    elapsed_s = 0.0
    completion_tokens = 0
    error_types: list[str] = []

    pages = [PageText(page_number=p, text="\n".join(cs), used_ocr=False)
             for p, cs in _group_pages(chunks).items()]
    statement_year = extract_statement_year(pages)

    chunks_by_page: dict[int, list[str]] = {}
    for page_number, chunk in chunks:
        chunks_by_page.setdefault(page_number, []).append(chunk)

    for page_number in sorted(chunks_by_page):
        page_txn_count = 0
        page_plan_count = 0
        for chunk in chunks_by_page[page_number]:
            try:
                batch, meta = extract_chunk_with_retry(
                    chunk, profile, page_number, statement_year,
                    model, client, settings,
                )
            except Exception as e:
                error_types.append(type(e).__name__)
                continue
            chunks_ok += 1
            elapsed_s += meta.get("elapsed_s") or 0.0
            completion_tokens += meta.get("completion_tokens") or 0
            for item in batch.transactions:
                try:
                    sane_date = sanitize_date_year(item.date, statement_year)
                    if sane_date is None:
                        error_types.append("UnfixableDate")
                        continue
                    txns.append(
                        Transaction(
                            date=sane_date,
                            description=item.description,
                            amount=float(item.amount),
                            currency=item.currency or profile.currency,
                            type=profile.account_type,
                            card_name=profile.card_name,
                            source_file="",
                        )
                    )
                    page_txn_count += 1
                except Exception:
                    error_types.append("InvalidTransaction")
            for item in batch.installment_plans:
                try:
                    sane_purchase = (
                        sanitize_date_year(item.purchase_date, statement_year)
                        if item.purchase_date
                        else None
                    )
                    plans.append(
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
                            source_file="",
                        )
                    )
                    page_plan_count += 1
                except Exception:
                    error_types.append("InvalidInstallmentPlan")
        per_page_txns.append(page_txn_count)
        per_page_plans.append(page_plan_count)

    return (
        txns,
        plans,
        per_page_txns,
        per_page_plans,
        chunks_ok,
        elapsed_s,
        completion_tokens,
        error_types,
    )


def summarize_extractions(
    txns: list[Transaction],
    chunks_ok: int,
    chunks_total: int,
    elapsed_s: float,
    completion_tokens: int,
    pages_count: int,
    per_page_counts: list[int],
    error_types: list[str],
    load_s: float | None = None,
    plans: list[InstallmentPlan] | None = None,
    per_page_plan_counts: list[int] | None = None,
) -> dict:
    """Aggregate extraction results into privacy-safe metrics."""
    plans = plans or []
    months = sorted({t.date.strftime("%Y-%m") for t in txns})
    non_positive = sum(1 for t in txns if float(t.amount) <= 0) + sum(
        1 for p in plans if float(p.monthly_amount) <= 0
    )
    empty_desc = sum(1 for t in txns if not str(t.description).strip()) + sum(
        1 for p in plans if not str(p.description).strip()
    )
    failed = chunks_total - chunks_ok
    return {
        "load_s": round(load_s, 2) if load_s is not None else None,
        "elapsed_s": round(elapsed_s, 1),
        "sec_per_page": round(elapsed_s / pages_count, 1) if pages_count else 0.0,
        "tok_s": round(completion_tokens / elapsed_s, 1) if elapsed_s > 0 else 0.0,
        "chunks_ok": chunks_ok,
        "chunks_total": chunks_total,
        "txns": len(txns),
        "plans": len(plans),
        "per_page_txns": per_page_counts,
        "per_page_plans": per_page_plan_counts or [],
        "months": months,
        "anomalies": {
            "non_positive_amounts": non_positive,
            "empty_descriptions": empty_desc,
            "failed_chunks": failed,
            "total": non_positive + empty_desc + failed,
        },
        "error_types": error_types,
    }


def compute_agreement(
    txns_a: list[Transaction], txns_b: list[Transaction]
) -> dict:
    """Multiset overlap on (date, amount) pairs — returns counts only."""
    counter_a = Counter(
        (t.date.isoformat(), round(float(t.amount), 2)) for t in txns_a
    )
    counter_b = Counter(
        (t.date.isoformat(), round(float(t.amount), 2)) for t in txns_b
    )
    return _agreement_counters(counter_a, counter_b)


def compute_plan_agreement(
    plans_a: list[InstallmentPlan], plans_b: list[InstallmentPlan]
) -> dict:
    """Multiset overlap on (monthly_amount, n/total) — counts only."""
    def key(p: InstallmentPlan):
        return (
            round(float(p.monthly_amount), 2),
            p.installment_number,
            p.total_installments,
        )

    return _agreement_counters(
        Counter(key(p) for p in plans_a), Counter(key(p) for p in plans_b)
    )


def _agreement_counters(counter_a: Counter, counter_b: Counter) -> dict:
    matched = sum((counter_a & counter_b).values())
    union = sum(counter_a.values()) + sum(counter_b.values()) - matched
    return {
        "txns_a": sum(counter_a.values()),
        "txns_b": sum(counter_b.values()),
        "count_diff": sum(counter_a.values()) - sum(counter_b.values()),
        "matched_pairs": matched,
        "jaccard_pct": round(matched / union * 100, 1) if union else 100.0,
    }


def _fmt_row(cols: list[str], widths: list[int]) -> str:
    return " ".join(str(c)[:w].ljust(w) for c, w in zip(cols, widths)).rstrip()


def format_report(
    doc_stats: list[dict], run_results: list[dict], agreements: list[dict]
) -> str:
    """Render the three privacy-safe tables as text."""
    out: list[str] = []

    out.append("=== Statement Profile & Pre-Filter ===")
    header = ["stmt_id", "bank_id", "type", "pages", "ocr", "skip",
              "raw_chars", "filt_chars", "red_%", "chunks"]
    widths = [8, 14, 6, 5, 3, 4, 9, 10, 6, 6]
    out.append(_fmt_row(header, widths))
    for s in doc_stats:
        out.append(_fmt_row([
            s["stmt_id"], s["bank_id"], s["account_type"], s["pages"],
            s["ocr_pages"], s["skipped_pages"], s["raw_chars"],
            s["filtered_chars"], s["reduction_pct"], s["chunks"],
        ], widths))
    out.append("")

    out.append("=== Model Extraction Summary ===")
    header = ["stmt_id", "model", "load_s", "elapsed_s", "s/page", "tok/s",
              "chunks", "txns", "plans", "per_pg_txn", "per_pg_plan",
              "months", "anom", "errors"]
    widths = [8, 22, 7, 9, 6, 6, 7, 5, 5, 14, 14, 12, 4, 18]
    out.append(_fmt_row(header, widths))
    for r in run_results:
        anom = r["anomalies"]["total"] if isinstance(r["anomalies"], dict) else r["anomalies"]
        out.append(_fmt_row([
            r["stmt_id"], r["model"],
            r["load_s"] if r["load_s"] is not None else "-",
            r["elapsed_s"], r["sec_per_page"], r["tok_s"],
            f"{r['chunks_ok']}/{r['chunks_total']}", r["txns"], r["plans"],
            str(r["per_page_txns"]),
            str(r.get("per_page_plans", [])),
            ",".join(r["months"]),
            anom, ",".join(r["error_types"]),
        ], widths))
    out.append("")

    if agreements:
        out.append("=== Cross-Model Agreement ===")
        header = ["stmt_id", "kind", "pair", "a", "b", "diff", "overlap_%"]
        widths = [8, 6, 30, 5, 5, 5, 9]
        out.append(_fmt_row(header, widths))
        for a in agreements:
            out.append(_fmt_row([
                a["stmt_id"], a.get("kind", "txns"), a["pair"],
                a["txns_a"], a["txns_b"], a["count_diff"], a["jaccard_pct"],
            ], widths))
        out.append("")

    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(
        description="Privacy-safe real-statement model benchmark"
    )
    parser.add_argument("--dir", default="data/statements",
                        help="Directory to scan for PDFs")
    parser.add_argument("--pdf", help="Single PDF to benchmark")
    parser.add_argument("--models", nargs="*",
                        default=["google/gemma-3-4b", "qwen2.5-3b-instruct"])
    parser.add_argument("--auto-load", dest="auto_load",
                        action="store_true", default=None)
    parser.add_argument("--no-auto-load", dest="auto_load",
                        action="store_false")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--bank", help="Force bank profile id for all PDFs")
    parser.add_argument("--out", help="Write JSON report to this path")
    args = parser.parse_args()

    auto_load = args.auto_load
    if auto_load is None:
        auto_load = len(args.models) > 1

    settings = get_settings()
    client = get_client(settings)

    if args.pdf:
        pdf_paths = [Path(args.pdf)]
    else:
        pdf_paths = sorted(Path(args.dir).glob("*.pdf"))
    if not pdf_paths:
        print("No PDF files found.")
        return

    doc_stats: list[dict] = []
    stmt_data: list[tuple[str, BankProfile, list[tuple[int, str]]]] = []
    for i, pdf_path in enumerate(pdf_paths, start=1):
        stmt_id = f"stmt_{i:02d}"
        pages = extract_pages_from_pdf(pdf_path)
        stats, profile, chunks = analyze_statement(
            pages, pdf_path.name, settings, bank_id=args.bank
        )
        stats["stmt_id"] = stmt_id
        doc_stats.append(stats)
        stmt_data.append((stmt_id, profile, chunks))

    # Print the statement profile table up-front (no inference yet).
    print(format_report(doc_stats, [], []), flush=True)

    def save_report():
        if not args.out:
            return
        payload = {
            "statements": doc_stats,
            "runs": run_results,
            "agreements": agreements,
        }
        tmp = Path(args.out + ".tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        os.replace(tmp, args.out)

    run_results: list[dict] = []
    agreements: list[dict] = []
    run_txns: dict[tuple[str, str], list[Transaction]] = {}
    run_plans: dict[tuple[str, str], list[InstallmentPlan]] = {}
    n_stmts = len(stmt_data)

    for model in args.models:
        load_s = None
        if auto_load:
            print(f"[load] {model} ...", flush=True)
            lms_unload_all()
            load_s = lms_load(model, args.context)
            print(f"[load] {model} ready in {load_s:.1f}s", flush=True)
        try:
            resolved = resolve_model(client, model, settings)
        except LLMConnectionError:
            for stmt_id, profile, chunks in stmt_data:
                run_results.append({
                    "stmt_id": stmt_id, "model": model,
                    **summarize_extractions([], 0, len(chunks), 0.0, 0,
                                            1, [], ["LLMConnectionError"], load_s),
                })
            save_report()
            continue

        for idx, (stmt_id, profile, chunks) in enumerate(stmt_data, start=1):
            (txns, plans, per_page_txns, per_page_plans,
             chunks_ok, elapsed, tokens, errors) = run_chunks(
                chunks, profile, resolved, client, settings
            )
            summary = summarize_extractions(
                txns, chunks_ok, len(chunks), elapsed, tokens,
                pages_count=len({p for p, _ in chunks}) or 1,
                per_page_counts=per_page_txns,
                error_types=errors,
                load_s=load_s,
                plans=plans,
                per_page_plan_counts=per_page_plans,
            )
            summary["stmt_id"] = stmt_id
            summary["model"] = resolved
            run_results.append(summary)
            run_txns[(stmt_id, resolved)] = txns
            run_plans[(stmt_id, resolved)] = plans
            print(
                f"[{idx}/{n_stmts}] {stmt_id} ({profile.id}) | {resolved} | "
                f"{chunks_ok}/{len(chunks)} chunks | "
                f"{len(txns)} txns, {len(plans)} plans | {elapsed:.1f}s",
                flush=True,
            )
            save_report()

    if len(args.models) >= 2:
        resolved_models = list(dict.fromkeys(r["model"] for r in run_results))
        for stmt_id, _, _ in stmt_data:
            for i in range(len(resolved_models)):
                for j in range(i + 1, len(resolved_models)):
                    a, b = resolved_models[i], resolved_models[j]
                    key_a, key_b = (stmt_id, a), (stmt_id, b)
                    if key_a not in run_txns or key_b not in run_txns:
                        continue
                    ag = compute_agreement(run_txns[key_a], run_txns[key_b])
                    ag["stmt_id"] = stmt_id
                    ag["kind"] = "txns"
                    ag["pair"] = f"{a} vs {b}"
                    agreements.append(ag)
                    pag = compute_plan_agreement(
                        run_plans[key_a], run_plans[key_b]
                    )
                    pag["stmt_id"] = stmt_id
                    pag["kind"] = "plans"
                    pag["pair"] = f"{a} vs {b}"
                    agreements.append(pag)

    report = format_report(doc_stats, run_results, agreements)
    print(report, flush=True)

    if args.out:
        save_report()
        print(f"Report written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
