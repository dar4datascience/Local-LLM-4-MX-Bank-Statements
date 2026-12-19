"""Offline unit tests: bank profiles, detection, pre-filtering, chunked
extraction with a mocked OpenAI client, and DuckDB writer behaviour."""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import duckdb
import httpx2 as httpx
import openai
import pytest
import yaml

from pipeline.bank_profiles import (
    BankProfile,
    detect_bank,
    filter_page_text,
    has_transaction_signals,
    load_bank_profiles,
)
from pipeline.config import Settings
from pipeline.db_writer import init_db, upsert_transactions, get_transaction_count
from pipeline.llm_client import clean_json_text, extract_structured
from pipeline.llm_extractor import chunk_text, extract_transactions
from pipeline.pdf_loader import PageText
from pipeline.llm_extractor import extract_transactions_from_pages
from pipeline.schema import (
    InstallmentPlan,
    Transaction,
    TransactionBatch,
    TransactionType,
)
from pipeline.db_writer import (
    upsert_installment_plans,
    get_installment_plan_count,
)
from pipeline.llm_extractor import (
    extract_chunk_with_retry,
    extract_statement_from_pages,
    extract_statement_year,
    sanitize_date_year,
    _split_in_half,
)
from pipeline.llm_client import LLMConnectionError, LLMTimeoutError
from pipeline.schema import ExtractedInstallmentPlan, ExtractedTransaction
from pipeline.pdf_loader import compact_page_text, is_garbled_text


BANKS_DIR = Path(__file__).parent.parent / "config" / "banks"
EXPECTED_IDS = {
    "_default", "bbva_credito", "bbva_nomina", "hsbc_credito",
    "rappi", "plataka", "invex", "stori", "nu", "mercado_pago",
    "banorte_credito", "banorte_debito", "banamex_credito",
    "banamex_debito", "banregio_credito", "banregio_debito",
    "banjercito_credito", "banjercito_debito", "santander_credito",
    "santander_debito", "monex_credito", "monex_debito",
    "azteca_credito", "azteca_debito",
}


# ---------- fixtures ----------

@pytest.fixture(scope="module")
def profiles():
    return load_bank_profiles()


def make_mock_client(payload: str):
    """Mock OpenAI client returning `payload` as message content."""
    client = MagicMock()
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    client.chat.completions.create.return_value = response
    return client


def make_badrequest_then(payload: str):
    """Mock client that rejects json_schema once, then returns payload."""
    client = MagicMock()
    req = httpx.Request("POST", "http://localhost:1234/v1/chat/completions")
    err = openai.BadRequestError(
        "json_schema not supported",
        response=httpx.Response(400, request=req),
        body=None,
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    client.chat.completions.create.side_effect = [err, response]
    return client


# ---------- YAML profile loading ----------

def test_all_profiles_load_and_validate(profiles):
    assert set(profiles) == EXPECTED_IDS
    for pid, profile in profiles.items():
        assert profile.id == pid
        assert profile.card_name
        assert profile.account_type in (TransactionType.CREDIT, TransactionType.DEBIT)


def test_yaml_files_on_disk():
    files = {p.stem for p in BANKS_DIR.glob("*.yaml")}
    assert files == EXPECTED_IDS


# ---------- bank detection ----------

def test_detect_bbva_credito(profiles):
    text = "BBVA MÉXICO\nESTADO DE CUENTA TARJETA DE CRÉDITO\nPAGO MÍNIMO $350"
    p = detect_bank(text, "statement.pdf", profiles)
    assert p.id == "bbva_credito"


def test_detect_bbva_nomina(profiles):
    text = "BBVA MÉXICO\nESTADO DE CUENTA - CUENTA DE NÓMINA\nCLABE INTERBANCARIA"
    p = detect_bank(text, "statement.pdf", profiles)
    assert p.id == "bbva_nomina"


def test_detect_bbva_credito_vs_nomina_disambiguation(profiles):
    # Credit statement mentioning nothing about nomina
    credit_text = "BBVA\nTarjeta de Crédito\nLímite de crédito $50,000"
    assert detect_bank(credit_text, "x.pdf", profiles).id == "bbva_credito"
    # Nomina statement must not be claimed by credito despite 'bbva' + 'tarjeta'
    nomina_text = "BBVA\nCuenta de Nómina\nTarjeta de débito"
    assert detect_bank(nomina_text, "x.pdf", profiles).id == "bbva_nomina"


@pytest.mark.parametrize("bank_id,text,filename", [
    ("hsbc_credito", "HSBC MÉXICO\nESTADO DE CUENTA TARJETA DE CRÉDITO", "x.pdf"),
    ("rappi", "RappiCard estado de cuenta", "x.pdf"),
    ("plataka", "PLATAKA estado de cuenta de tu tarjeta", "x.pdf"),
    ("invex", "INVEX BANCO\nTarjeta de crédito", "x.pdf"),
    ("stori", "STORI\nEstado de cuenta tarjeta de crédito", "x.pdf"),
    ("nu", "NU MEXICO FINANCIERA\nEstado de cuenta Tarjeta Nu", "x.pdf"),
])
def test_detect_each_bank(profiles, bank_id, text, filename):
    assert detect_bank(text, filename, profiles).id == bank_id


@pytest.mark.parametrize("bank_id,text,filename", [
    ("banorte_credito",
     "BANORTE MEXICO\nESTADO DE CUENTA TARJETA DE CREDITO\nPAGO MINIMO $900", "x.pdf"),
    ("banorte_debito",
     "BANORTE MEXICO\nESTADO DE CUENTA CUENTA ENLACE\nCLABE 0123", "x.pdf"),
    ("banamex_credito",
     "CITIBANAMEX\nTARJETA DE CREDITO\nLIMITE DE CREDITO $80,000", "x.pdf"),
    ("banamex_debito",
     "BANAMEX\nCUENTA MAESTRO\nESTADO DE CUENTA", "x.pdf"),
    ("banregio_credito",
     "BANREGIO GRUPO FINANCIERO\nTARJETA DE CREDITO\nFECHA LIMITE DE PAGO", "x.pdf"),
    ("banregio_debito",
     "BANREGIO GRUPO FINANCIERO\nCUENTA DE DEBITO\nSALDO DISPONIBLE", "x.pdf"),
    ("banjercito_credito",
     "BANCO DEL EJERCITO\nTARJETA DE CREDITO\nPAGO MINIMO", "x.pdf"),
    ("banjercito_debito",
     "BANJERCITO\nCUENTA DE NOMINA\nESTADO DE CUENTA", "x.pdf"),
    ("santander_credito",
     "SANTANDER\nTARJETA DE CREDITO\nMESES SIN INTERESES", "x.pdf"),
    ("santander_debito",
     "SANTANDER MEXICO\nCUENTA LIKE\nESTADO DE CUENTA", "x.pdf"),
    ("monex_credito",
     "BANCO MONEX S.A.\nTARJETA DE CREDITO\nPAGO MINIMO", "x.pdf"),
    ("monex_debito",
     "MONEX GRUPO FINANCIERO\nCUENTA DE CHEQUES\nCLABE", "x.pdf"),
    ("azteca_credito",
     "BANCO AZTECA S.A.\nTARJETA DE CREDITO\nPAGO MINIMO", "x.pdf"),
    ("azteca_debito",
     "BANCO AZTECA S.A.\nCUENTA GUARDADITO\nESTADO DE CUENTA", "x.pdf"),
])
def test_detect_new_bank_profiles(profiles, bank_id, text, filename):
    """Every new bank profile must detect its own statement text."""
    p = detect_bank(text, filename, profiles)
    assert p.id == bank_id


@pytest.mark.parametrize("bank_id,text,filename", [
    ("banorte_credito", "BANORTE TARJETA DE CREDITO", "x.pdf"),
    ("banorte_debito", "BANORTE CUENTA ENLACE DEBITO", "x.pdf"),
    ("banamex_credito", "CITIBANAMEX TARJETA DE CREDITO", "x.pdf"),
    ("banamex_debito", "BANAMEX CUENTA MAESTRO", "x.pdf"),
    ("banregio_credito", "BANREGIO TARJETA DE CREDITO", "x.pdf"),
    ("banregio_debito", "BANREGIO CUENTA DE DEBITO", "x.pdf"),
    ("banjercito_credito", "BANCO DEL EJERCITO TARJETA DE CREDITO", "x.pdf"),
    ("banjercito_debito", "BANCO DEL EJERCITO CUENTA DE NOMINA", "x.pdf"),
    ("santander_credito", "SANTANDER TARJETA DE CREDITO", "x.pdf"),
    ("santander_debito", "SANTANDER CUENTA DE DEBITO", "x.pdf"),
    ("monex_credito", "MONEX TARJETA DE CREDITO", "x.pdf"),
    ("monex_debito", "MONEX CUENTA DE CHEQUES", "x.pdf"),
    ("azteca_credito", "BANCO AZTECA TARJETA DE CREDITO", "x.pdf"),
    ("azteca_debito", "BANCO AZTECA CUENTA GUARDADITO", "x.pdf"),
])
def test_new_banks_credit_debit_disambiguation(profiles, bank_id, text, filename):
    """Credit profiles must win over debit (and vice versa) per bank."""
    p = detect_bank(text, filename, profiles)
    assert p.id == bank_id


def test_detect_nu_no_false_positive(profiles):
    # 'nu' must not match inside 'numero', 'continuacion', 'anual'
    text = "BANCO GENERICO\nnumero de cuenta 1234\nanual\ncontinuacion de movimientos"
    p = detect_bank(text, "movimientos_mensuales.pdf", profiles)
    assert p.id == "_default"


def test_detect_nu_from_filename(profiles):
    p = detect_bank("Estado de cuenta", "nu_ene2025.pdf", profiles)
    assert p.id == "nu"


def test_detect_default_fallback(profiles):
    p = detect_bank("Some random bank statement", "foo.pdf", profiles)
    assert p.id == "_default"
    assert p.card_name == "Unknown"


# ---------- pre-filtering ----------

def test_filter_skip_page(profiles):
    profile = profiles["bbva_credito"]
    text = "AVISO DE PRIVACIDAD\nEste aviso describe el tratamiento de datos."
    assert filter_page_text(text, profile) == ""


def test_filter_strip_lines(profiles):
    profile = profiles["bbva_credito"]
    text = "MOVIMIENTOS\nPágina 2 de 5\n15/ENE/2025 OXXO $125.50\nwww.bbva.mx/aviso\nOTRA LINEA"
    out = filter_page_text(text, profile)
    assert "Página" not in out
    assert "www.bbva" not in out
    assert "OXXO" in out
    assert "OTRA LINEA" in out


def test_filter_collapses_newlines(profiles):
    profile = profiles["_default"]
    out = filter_page_text("15/ENE/2025 A $1.00\n\n\n\n\nb $2.00", profile)
    assert out == "15/ENE/2025 A $1.00\n\nb $2.00"


# ---------- clean_json_text ----------

def test_clean_json_text_strips_think_and_fences():
    raw = "<think>reasoning here</think>\n```json\n{\"transactions\": []}\n```"
    assert clean_json_text(raw) == '{"transactions": []}'
    raw2 = "<THINK>x</THINK>```\n[1,2]\n```"
    assert clean_json_text(raw2) == "[1,2]"


# ---------- chunk_text ----------

def test_chunk_text_line_boundaries():
    lines = ["x" * 100] * 100
    text = "\n".join(lines)
    chunks = chunk_text(text, max_chars=4500)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= 4500 + 1  # +1 safety for newline join


def test_chunk_text_huge_line_hard_split():
    text = "y" * 10000
    chunks = chunk_text(text, max_chars=3000)
    assert len(chunks) == 4
    assert "".join(chunks) == text


# ---------- extraction with mocked client ----------

BATCH_JSON = json.dumps({
    "transactions": [
        {"date": "2025-01-15", "description": "OXXO COMPRA", "amount": 125.50, "currency": "MXN"},
        {"date": "2025-01-16", "description": "UBER TRIP", "amount": 89.00, "currency": "MXN"},
    ]
})


def test_extract_structured_json_schema():
    client = make_mock_client(BATCH_JSON)
    batch, meta = extract_structured(
        [{"role": "user", "content": "x"}],
        TransactionBatch,
        model="test-model",
        client=client,
        settings=Settings(),
    )
    assert len(batch.transactions) == 2
    assert meta["model"] == "test-model"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["response_format"]["type"] == "json_schema"


def test_extract_structured_fallback_on_badrequest():
    client = make_badrequest_then("<think>thinking</think>```json\n" + BATCH_JSON + "\n```")
    batch, meta = extract_structured(
        [{"role": "user", "content": "x"}],
        TransactionBatch,
        model="test-model",
        client=client,
        settings=Settings(),
    )
    assert len(batch.transactions) == 2
    assert client.chat.completions.create.call_count == 2
    # second call must not request json_schema
    second_kwargs = client.chat.completions.create.call_args.kwargs
    assert "response_format" not in second_kwargs


def test_extract_structured_wraps_bare_list():
    client = make_mock_client(json.dumps(json.loads(BATCH_JSON)["transactions"]))
    batch, _ = extract_structured(
        [{"role": "user", "content": "x"}],
        TransactionBatch,
        model="test-model",
        client=client,
        settings=Settings(),
    )
    assert len(batch.transactions) == 2


def test_extract_transactions_no_truncation():
    """A >8000-char statement is chunked, never truncated."""
    # Build a big statement: 300 lines of ~40 chars = ~12000 chars
    txn_line = "{:02d}/ENE/2025  COMPRA TIENDA {:>4}            $100.00"
    body = "\n".join(txn_line.format((i % 28) + 1, i) for i in range(300))
    text = "BBVA\nCUENTA DE NÓMINA\n" + body

    client = make_mock_client(BATCH_JSON)
    txns = extract_transactions(
        text, Path("bbva_nomina.pdf"),
        model="test-model", client=client, settings=Settings(),
    )
    # 300 lines * ~42 chars ≈ 12.6k chars → multiple chunks → multiple calls
    assert client.chat.completions.create.call_count >= 2
    assert len(txns) >= 2
    assert txns[0].card_name == "BBVA Nomina"
    assert txns[0].type == TransactionType.DEBIT
    assert txns[0].source_file == "bbva_nomina.pdf"


def test_extract_transactions_from_pages_skips_boilerplate():
    pages = [
        PageText(page_number=1, text="BBVA\nTARJETA DE CRÉDITO\nPAGO MÍNIMO $100.00\n15/ENE OXXO $50.00", used_ocr=False),
        PageText(page_number=2, text="AVISO DE PRIVACIDAD texto legal", used_ocr=False),
    ]
    client = make_mock_client(BATCH_JSON)
    txns = extract_transactions_from_pages(
        pages, Path("bbva_credito.pdf"),
        model="test-model", client=client, settings=Settings(),
    )
    # Only page 1 should produce an LLM call (page 2 skipped)
    assert client.chat.completions.create.call_count == 1
    assert all(t.type == TransactionType.CREDIT for t in txns)


# ---------- DuckDB ----------

def _txn(desc, amount, day=15, source="test.pdf"):
    return Transaction(
        date=date(2025, 1, day), description=desc, amount=amount,
        currency="MXN", type=TransactionType.DEBIT,
        card_name="Test", source_file=source,
    )


def test_init_db_and_upsert(tmp_path):
    db = tmp_path / "test.duckdb"
    init_db(db)
    upsert_transactions([_txn("A", 1.0), _txn("B", 2.0)], db_path=db)
    assert get_transaction_count(db) == 2


def test_upsert_preserves_duplicate_same_day(tmp_path):
    """Legitimately identical same-day transactions must be preserved."""
    db = tmp_path / "test.duckdb"
    init_db(db)
    dup = _txn("OXXO", 100.0)
    upsert_transactions([dup, dup, _txn("OTHER", 5.0)], db_path=db)
    with duckdb.connect(str(db)) as conn:
        n = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE description='OXXO'"
        ).fetchone()[0]
    assert n == 2  # both identical rows kept


def test_upsert_file_scoped_replacement(tmp_path):
    db = tmp_path / "test.duckdb"
    init_db(db)
    upsert_transactions([_txn("A", 1.0, source="f1.pdf")], db_path=db)
    upsert_transactions([_txn("B", 2.0, source="f2.pdf")], db_path=db)
    # Re-running f1 replaces only its own rows
    upsert_transactions([_txn("C", 3.0, source="f1.pdf")], db_path=db)
    with duckdb.connect(str(db)) as conn:
        rows = conn.execute(
            "SELECT description FROM transactions ORDER BY description"
        ).fetchall()
    assert [r[0] for r in rows] == ["B", "C"]


def test_init_db_migrates_off_primary_key(tmp_path):
    """Existing table with the lossy composite PK is migrated cleanly."""
    db = tmp_path / "test.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("""
            CREATE TABLE transactions (
                date DATE NOT NULL, description VARCHAR NOT NULL,
                amount DOUBLE NOT NULL, currency VARCHAR NOT NULL,
                type VARCHAR NOT NULL, card_name VARCHAR NOT NULL,
                source_file VARCHAR NOT NULL,
                PRIMARY KEY (date, description, amount, card_name, source_file)
            )
        """)
        conn.execute(
            "INSERT INTO transactions VALUES ('2025-01-01','OLD',9.9,'MXN','debit','X','old.pdf')"
        )
    init_db(db)
    with duckdb.connect(str(db)) as conn:
        pk = conn.execute("""
            SELECT COUNT(*) FROM duckdb_constraints()
            WHERE table_name='transactions' AND constraint_type='PRIMARY KEY'
        """).fetchone()[0]
        old = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE description='OLD'"
        ).fetchone()[0]
    assert pk == 0
    assert old == 1  # existing rows preserved
    # duplicates now allowed
    upsert_transactions([_txn("D", 1.0), _txn("D", 1.0)], db_path=db)
    assert get_transaction_count(db) == 3


def test_detect_nu_with_numero_de_cuenta(profiles):
    """Real Nu statements contain 'Número de cuenta' — must still detect nu."""
    text = "NU MÉXICO\nNúmero de cuenta: 5551234\nEstado de cuenta Tarjeta Nu"
    assert detect_bank(text, "x.pdf", profiles).id == "nu"


def test_detect_nubank_only(profiles):
    text = "Nubank\nEstado de cuenta de tu tarjeta"
    assert detect_bank(text, "x.pdf", profiles).id == "nu"


def test_detect_numero_de_cuenta_not_nu(profiles):
    """A generic statement with 'Número de cuenta' is not Nu."""
    text = "BANCO REGIONAL\nNúmero de cuenta: 998877\nMovimientos del periodo"
    p = detect_bank(text, "x.pdf", profiles)
    assert p.id != "nu"


def test_extract_propagates_llm_connection_error():
    """LLMConnectionError must abort extraction instead of retrying per chunk."""
    from pipeline.llm_client import LLMConnectionError

    client = MagicMock()
    req = httpx.Request("POST", "http://localhost:1234/v1/chat/completions")
    client.chat.completions.create.side_effect = openai.APIConnectionError(
        request=req
    )
    pages = [
        PageText(page_number=1, text="BBVA\nTARJETA DE CRÉDITO\n15/ENE/2025 OXXO $10.00", used_ocr=False),
        PageText(page_number=2, text="16/ENE OXXO $50.00", used_ocr=False),
    ]
    with pytest.raises(LLMConnectionError):
        extract_transactions_from_pages(
            pages, Path("bbva_credito.pdf"),
            model="test-model", client=client, settings=Settings(),
        )
    # Aborted on the first chunk, not retried on page 2
    assert client.chat.completions.create.call_count == 1


# ---------- dual-output (transactions + installment_plans) ----------

DUAL_JSON = json.dumps({
    "transactions": [
        {"date": "2025-01-15", "description": "OXXO COMPRA", "amount": 125.50, "currency": "MXN"},
    ],
    "installment_plans": [
        {"purchase_date": "2024-12-01", "description": "LIVERPOOL MSI",
         "installment_number": 2, "total_installments": 12,
         "monthly_amount": 500.0, "total_amount": 6000.0,
         "remaining_balance": 5500.0, "currency": "MXN"},
    ],
})


def test_dual_output_extraction():
    pages = [PageText(page_number=1,
                      text="BBVA\nTARJETA DE CRÉDITO\n15/ENE/2025 OXXO $125.50",
                      used_ocr=False)]
    client = make_mock_client(DUAL_JSON)
    result = extract_statement_from_pages(
        pages, Path("bbva_credito.pdf"),
        model="test-model", client=client, settings=Settings(),
    )
    assert result.bank_id == "bbva_credito"
    assert len(result.transactions) == 1
    plan = result.installment_plans[0]
    assert plan.monthly_amount == 500.0
    assert plan.installment_number == 2
    assert plan.total_installments == 12
    assert plan.card_name == "BBVA Credito"
    assert plan.source_file == "bbva_credito.pdf"


def _plan(desc="MSI PLAN", monthly=500.0, source="test.pdf"):
    return InstallmentPlan(
        purchase_date=date(2025, 1, 1), description=desc,
        installment_number=1, total_installments=6,
        monthly_amount=monthly, total_amount=monthly * 6,
        remaining_balance=monthly * 5, currency="MXN",
        card_name="Test", source_file=source,
    )


def test_installment_plans_db(tmp_path):
    db = tmp_path / "test.duckdb"
    init_db(db)
    upsert_installment_plans([_plan(), _plan(monthly=250.0)], db_path=db)
    assert get_installment_plan_count(db) == 2
    # file-scoped replacement
    upsert_installment_plans([_plan(desc="NEW", source="test.pdf")], db_path=db)
    with duckdb.connect(str(db)) as conn:
        n = conn.execute(
            "SELECT COUNT(*) FROM installment_plans WHERE description='NEW'"
        ).fetchone()[0]
    assert n == 1
    assert get_installment_plan_count(db) == 1


# ---------- detection fixes ----------

def test_detect_bbva_credito_with_clabe(profiles):
    """BBVA Crédito statement listing a CLABE must not be excluded."""
    text = ("BBVA MÉXICO\nTARJETA DE CRÉDITO\n"
            "CLABE INTERBANCARIA 012345678901234567\nPAGO MÍNIMO $400")
    assert detect_bank(text, "x.pdf", profiles).id == "bbva_credito"


def test_detect_mercado_pago(profiles):
    text = "MERCADO PAGO\nEstado de cuenta\nMovimientos del periodo"
    p = detect_bank(text, "x.pdf", profiles)
    assert p.id == "mercado_pago"
    assert p.account_type == TransactionType.DEBIT


def test_detect_header_first_over_body_mention(profiles):
    """Body mentioning another bank (SPEI transfer) must not hijack detection."""
    header = "BBVA MÉXICO\nCUENTA DE NÓMINA\nESTADO DE CUENTA\nMOVIMIENTOS\n"
    body = "SPEI ENVIADO A HSBC 4455            $500.00\n" * 60
    text = header + body
    p = detect_bank(text, "estado.pdf", profiles)
    assert p.id == "bbva_nomina"


def test_plataka_is_credit(profiles):
    assert profiles["plataka"].account_type == TransactionType.CREDIT


# ---------- compact_page_text ----------

def test_compact_page_text():
    raw = "A          B        C\n\n\n   \nD\t\t\t\tE"
    out = compact_page_text(raw)
    assert "A  B  C" == out.splitlines()[0]
    assert "D  E" == out.splitlines()[1]
    assert len(out.splitlines()) == 2  # blank lines dropped


def test_compact_page_text_reduces_size():
    padded = "X" + " " * 50 + "Y"
    assert len(compact_page_text(padded)) < len(padded) / 2


# ---------- garbled font-encoding detection ----------

def test_is_garbled_text_cid_soup():
    text = "".join(f"(cid:{i})" for i in range(60))
    assert is_garbled_text(text) is True


def test_is_garbled_text_no_spaces():
    text = "".join(str(i % 10) for i in range(500))  # 0% spaces, >200 chars
    assert is_garbled_text(text) is True


def test_is_garbled_text_normal_spanish():
    text = ("BBVA MÉXICO\nESTADO DE CUENTA\n"
            "15/ENE/2025  OXXO COMPRA CENTRO  $125.50\n" * 5)
    assert is_garbled_text(text) is False


def test_is_garbled_text_short():
    assert is_garbled_text("short") is False


# ---------- SAT CFDI seal stripping ----------

def test_filter_strips_sat_seal_lines(profiles):
    seal = "A" * 200  # base64-like blob, no whitespace
    text = ("MOVIMIENTOS\n15/ENE/2025 OXXO $125.50\n"
            f"Sello Digital del CFDI: {seal}\n"
            f"{seal}\n"
            "OTRA LINEA")
    out = filter_page_text(text, profiles["bbva_credito"])
    assert seal not in out
    assert "OXXO" in out
    assert "OTRA LINEA" in out


# ---------- has_transaction_signals ----------

def test_has_transaction_signals_legal_page():
    text = ("AVISO LEGAL\nEl presente documento es informativo.\n"
            "Para mayor información consulte nuestros términos y condiciones "
            "en sucursal o portal web.\n" * 5)
    assert has_transaction_signals(text) is False


def test_has_transaction_signals_cover_page():
    # numbers but no dates, or dates but no amounts → False
    assert has_transaction_signals("CUENTA 123456 TARJETA 9876\nRESUMEN") is False
    assert has_transaction_signals("PERIODO: ENERO 2025\nBIENVENIDO") is False


def test_has_transaction_signals_txn_page():
    text = "MOVIMIENTOS\n15/ENE/2025  OXXO COMPRA   $125.50\n16/ENE/2025  UBER  $89.00"
    assert has_transaction_signals(text) is True


def test_has_transaction_signals_msi_page():
    text = ("COMPRAS A PLAZOS\nMensualidad 3 de 12\n"
            "LIVERPOOL   $500.00\n05/12/2024")
    assert has_transaction_signals(text) is True


def test_filter_page_skips_signal_free_pages(profiles):
    """A non-boilerplate legal page (no skip pattern) is dropped by signals."""
    legal = ("CONDICIONES GENERALES DEL CONTRATO\n" + "texto legal " * 200)
    out = filter_page_text(legal, profiles["_default"])
    assert out == ""


# ---------- extract_statement_year ----------

def test_extract_statement_year_period_header():
    pages = [PageText(page_number=1,
                      text="BBVA\nESTADO DE CUENTA\nPERIODO: 01/ENE/2025 AL 31/ENE/2025",
                      used_ocr=False)]
    assert extract_statement_year(pages) == 2025


def test_extract_statement_year_fallback_frequency():
    pages = [PageText(page_number=1,
                      text="X\nfoo 2024 bar 2024 baz 2024 qux 2019",
                      used_ocr=False)]
    # 'al'/'del' keywords may match near a year; either way a valid year wins
    y = extract_statement_year(pages)
    assert y in (2024, 2019)


def test_extract_statement_year_page2_and_none():
    pages = [PageText(page_number=1, text="no years here", used_ocr=False),
             PageText(page_number=2, text="PERIODO CORTE 2024", used_ocr=False)]
    assert extract_statement_year(pages) == 2024
    assert extract_statement_year(
        [PageText(page_number=1, text="nada", used_ocr=False)]
    ) is None


# ---------- sanitize_date_year ----------

def test_sanitize_date_year_valid_passthrough():
    assert sanitize_date_year(date(2025, 1, 15), 2025) == date(2025, 1, 15)


def test_sanitize_date_year_repairs_bad_year():
    assert sanitize_date_year(date(1054, 5, 12), 2025) == date(2025, 5, 12)
    assert sanitize_date_year(date(2099, 1, 1), 2025) == date(2025, 1, 1)


def test_sanitize_date_year_leap_feb29():
    # 1924-02-29 is a real leap date but out of range; 2025 is not a leap
    # year, so repair must clamp to Feb 28.
    assert sanitize_date_year(date(1924, 2, 29), 2025) == date(2025, 2, 28)


def test_sanitize_date_year_unfixable():
    assert sanitize_date_year(date(1054, 5, 12), None) is None


# ---------- LLMTimeoutError vs LLMConnectionError ----------

def _req():
    import httpx2
    return httpx2.Request("POST", "http://localhost:1234/v1/chat/completions")


def test_timeout_raises_llmtimeout_not_connection():
    client = MagicMock()
    client.chat.completions.create.side_effect = openai.APITimeoutError(
        request=_req()
    )
    with pytest.raises(LLMTimeoutError):
        extract_structured([{"role": "user", "content": "x"}],
                           TransactionBatch, model="m",
                           client=client, settings=Settings())


def test_connection_error_still_llmconnection():
    client = MagicMock()
    client.chat.completions.create.side_effect = openai.APIConnectionError(
        request=_req()
    )
    with pytest.raises(LLMConnectionError):
        extract_structured([{"role": "user", "content": "x"}],
                           TransactionBatch, model="m",
                           client=client, settings=Settings())


def test_extract_chunk_with_retry_split_on_timeout():
    """Timeout on a big chunk -> splits in half and merges results."""
    chunk = "15/ENE/2025 A $1.00\n" * 100  # ~1900 chars > 600
    profile = load_bank_profiles()["_default"]

    client = MagicMock()
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=BATCH_JSON))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    client.chat.completions.create.side_effect = [
        openai.APITimeoutError(request=_req()),  # first (full) call times out
        response,                                # half 1 ok
        response,                                # half 2 ok
    ]
    batch, meta = extract_chunk_with_retry(
        chunk, profile, 1, 2025, "m", client, Settings()
    )
    assert len(batch.transactions) == 4  # 2 per half
    assert meta.get("split_retry") is True
    assert client.chat.completions.create.call_count == 3


def test_extract_chunk_with_retry_small_chunk_reraises():
    profile = load_bank_profiles()["_default"]
    client = MagicMock()
    client.chat.completions.create.side_effect = openai.APITimeoutError(
        request=_req()
    )
    with pytest.raises(LLMTimeoutError):
        extract_chunk_with_retry(
            "tiny $1.00", profile, 1, 2025, "m", client, Settings()
        )


def test_split_in_half():
    text = "a" * 100 + "\n" + "b" * 100
    a, b = _split_in_half(text)
    assert a + "\n" + b == text or a + b == text
    big = "x" * 500
    a, b = _split_in_half(big)
    assert a + b == big


# ---------- amount normalization ----------

def test_extracted_transaction_negative_amount_normalized():
    t = ExtractedTransaction(
        date="2025-01-15", description="X", amount=-1250.50
    )
    assert t.amount == 1250.50


def test_extracted_transaction_string_amount_normalized():
    t = ExtractedTransaction(
        date="2025-01-15", description="X", amount="-$1,250.50"
    )
    assert t.amount == 1250.50


def test_extracted_installment_plan_amounts_normalized():
    p = ExtractedInstallmentPlan(
        description="MSI", monthly_amount=-500.0,
        total_amount="-$6,000.00", remaining_balance=-5500.0,
    )
    assert p.monthly_amount == 500.0
    assert p.total_amount == 6000.0
    assert p.remaining_balance == 5500.0


def test_extracted_amount_zero_stays_zero():
    t = ExtractedTransaction(
        date="2025-01-15", description="X", amount=-0.0
    )
    assert t.amount == 0.0
