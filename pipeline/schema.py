from datetime import date
from enum import Enum
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionType(str, Enum):
    CREDIT = "credit"
    DEBIT = "debit"


class Transaction(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "date": "2024-01-15",
                "description": "OXXO COMPRA",
                "amount": 125.50,
                "currency": "MXN",
                "type": "debit",
                "card_name": "BBVA Nomina",
                "source_file": "bbva_nomina_2024_01.pdf"
            }
        }
    )
    
    date: date
    description: str
    amount: float
    currency: str = "MXN"
    type: TransactionType
    card_name: str
    source_file: str


def _abs_amount(v):
    """Normalize an amount to a positive float (tolerates '-$1,234.50')."""
    if v is None:
        return v
    if isinstance(v, str):
        v = v.replace("$", "").replace(",", "").strip()
    return abs(float(v))


class ExtractedTransaction(BaseModel):
    """LLM-facing transaction model (type/card_name/source_file added later)."""

    date: date
    description: str
    amount: float
    currency: str = "MXN"

    @field_validator("amount", mode="before")
    @classmethod
    def _positive_amount(cls, v):
        return _abs_amount(v)


class ExtractedInstallmentPlan(BaseModel):
    """LLM-facing installment plan (MSI / monthly payments) model."""

    purchase_date: Optional[date] = None
    description: str
    installment_number: Optional[int] = None
    total_installments: Optional[int] = None
    monthly_amount: float
    total_amount: Optional[float] = None
    remaining_balance: Optional[float] = None
    currency: str = "MXN"

    @field_validator("monthly_amount", "total_amount", "remaining_balance",
                     mode="before")
    @classmethod
    def _positive_amounts(cls, v):
        return _abs_amount(v)


class InstallmentPlan(ExtractedInstallmentPlan):
    """Installment plan with provenance metadata."""

    card_name: str
    source_file: str


class TransactionBatch(BaseModel):
    """Wrapper for strict JSON Schema structured output."""

    transactions: list[ExtractedTransaction] = Field(default_factory=list)
    installment_plans: list[ExtractedInstallmentPlan] = Field(default_factory=list)


class StatementExtractionResult(BaseModel):
    """Aggregated dual-output result for one statement."""

    transactions: list[Transaction] = Field(default_factory=list)
    installment_plans: list[InstallmentPlan] = Field(default_factory=list)
    bank_id: str = "_default"
    card_name: str = "Unknown"
