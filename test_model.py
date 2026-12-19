#!/usr/bin/env python3
"""Quick smoke test of the LM Studio OpenAI-compatible extraction path."""
import json
from pathlib import Path

from pipeline.llm_client import LLMConnectionError
from pipeline.llm_extractor import extract_transactions

test_text = """
BBVA Bancomer
Estado de Cuenta - Tarjeta de Crédito
Periodo: Enero 2024

Movimientos:
15/01/2024  OXXO COMPRA CENTRO           $125.50 MXN
16/01/2024  UBER TRIP CDMX               $89.00 MXN
18/01/2024  LIVERPOOL COMPRA             $1,250.00 MXN
20/01/2024  PAGO RECIBIDO                $2,000.00 MXN
"""

print("Testing extraction against LM Studio (http://localhost:1234/v1)...\n")
print("=" * 60)

try:
    transactions = extract_transactions(test_text, Path("bbva_credito_test.pdf"))
except LLMConnectionError as e:
    print(f"✗ {e}")
    raise SystemExit(1)

print("=" * 60)
print(f"\n✓ Extracted {len(transactions)} transactions")
for txn in transactions:
    print(f"  {txn.date} | {txn.description} | ${txn.amount} {txn.currency} "
          f"({txn.type.value}, {txn.card_name})")
