import duckdb
from pathlib import Path
from .schema import Transaction, InstallmentPlan


_COLUMNS = "date, description, amount, currency, type, card_name, source_file"


def get_db_path() -> Path:
    """Get path to DuckDB file."""
    return Path(__file__).parent.parent / "db" / "transactions.duckdb"


def _has_primary_key(conn: duckdb.DuckDBPyConnection) -> bool:
    row = conn.execute("""
        SELECT COUNT(*) FROM duckdb_constraints()
        WHERE table_name = 'transactions' AND constraint_type = 'PRIMARY KEY'
    """).fetchone()
    return bool(row and row[0] > 0)


def _table_exists(conn: duckdb.DuckDBPyConnection) -> bool:
    row = conn.execute("""
        SELECT COUNT(*) FROM information_schema.tables
        WHERE table_name = 'transactions'
    """).fetchone()
    return bool(row and row[0] > 0)


def init_db(db_path: Path | None = None):
    """Create transactions table if needed; migrate off the lossy composite PK."""
    db_path = db_path or get_db_path()

    with duckdb.connect(str(db_path)) as conn:
        if _table_exists(conn) and _has_primary_key(conn):
            conn.execute("BEGIN TRANSACTION")
            try:
                conn.execute(f"""
                    CREATE TABLE transactions_new (
                        date DATE NOT NULL,
                        description VARCHAR NOT NULL,
                        amount DOUBLE NOT NULL,
                        currency VARCHAR NOT NULL,
                        type VARCHAR NOT NULL,
                        card_name VARCHAR NOT NULL,
                        source_file VARCHAR NOT NULL
                    )
                """)
                conn.execute(
                    f"INSERT INTO transactions_new SELECT {_COLUMNS} FROM transactions"
                )
                conn.execute("DROP TABLE transactions")
                conn.execute("ALTER TABLE transactions_new RENAME TO transactions")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            print(f"✓ Migrated {db_path} off composite PRIMARY KEY")
        else:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    date DATE NOT NULL,
                    description VARCHAR NOT NULL,
                    amount DOUBLE NOT NULL,
                    currency VARCHAR NOT NULL,
                    type VARCHAR NOT NULL,
                    card_name VARCHAR NOT NULL,
                    source_file VARCHAR NOT NULL
                )
            """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS installment_plans (
                purchase_date DATE,
                description VARCHAR NOT NULL,
                installment_number INTEGER,
                total_installments INTEGER,
                monthly_amount DOUBLE NOT NULL,
                total_amount DOUBLE,
                remaining_balance DOUBLE,
                currency VARCHAR NOT NULL,
                card_name VARCHAR NOT NULL,
                source_file VARCHAR NOT NULL
            )
        """)
        print(f"✓ Database initialized at {db_path}")


def upsert_transactions(
    transactions: list[Transaction],
    source_file: str | None = None,
    db_path: Path | None = None,
):
    """File-scoped transactional replacement of rows.

    Deletes existing rows for the affected source_file(s) and inserts the
    new rows atomically, preserving identical same-day transactions.
    """
    if not transactions:
        return

    db_path = db_path or get_db_path()
    source_files = sorted(
        {source_file} if source_file else {t.source_file for t in transactions}
    )

    with duckdb.connect(str(db_path)) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(
                "DELETE FROM transactions WHERE source_file IN "
                f"({', '.join('?' * len(source_files))})",
                source_files,
            )
            conn.executemany(
                f"INSERT INTO transactions ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    [
                        txn.date,
                        txn.description,
                        txn.amount,
                        txn.currency,
                        txn.type.value,
                        txn.card_name,
                        txn.source_file,
                    ]
                    for txn in transactions
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        print(f"✓ Upserted {len(transactions)} transactions")


def get_transaction_count(db_path: Path | None = None) -> int:
    """Get total transaction count."""
    db_path = db_path or get_db_path()

    with duckdb.connect(str(db_path)) as conn:
        result = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()
        return result[0] if result else 0


def upsert_installment_plans(
    plans: list[InstallmentPlan],
    source_file: str | None = None,
    db_path: Path | None = None,
):
    """File-scoped transactional replacement of installment plan rows."""
    if not plans:
        return

    db_path = db_path or get_db_path()
    source_files = sorted(
        {source_file} if source_file else {p.source_file for p in plans}
    )

    with duckdb.connect(str(db_path)) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(
                "DELETE FROM installment_plans WHERE source_file IN "
                f"({', '.join('?' * len(source_files))})",
                source_files,
            )
            conn.executemany(
                """
                INSERT INTO installment_plans (
                    purchase_date, description, installment_number,
                    total_installments, monthly_amount, total_amount,
                    remaining_balance, currency, card_name, source_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    [
                        p.purchase_date,
                        p.description,
                        p.installment_number,
                        p.total_installments,
                        p.monthly_amount,
                        p.total_amount,
                        p.remaining_balance,
                        p.currency,
                        p.card_name,
                        p.source_file,
                    ]
                    for p in plans
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        print(f"✓ Upserted {len(plans)} installment plans")


def get_installment_plan_count(db_path: Path | None = None) -> int:
    """Get total installment plan count."""
    db_path = db_path or get_db_path()

    with duckdb.connect(str(db_path)) as conn:
        result = conn.execute(
            "SELECT COUNT(*) FROM installment_plans"
        ).fetchone()
        return result[0] if result else 0
