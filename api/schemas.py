from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ClaimIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    payer: str = Field(min_length=1, examples=["Aetna"])
    provider: str = Field(min_length=1, examples=["Dr. Rao"])
    cpt_code: str = Field(min_length=1, examples=["99213"])
    diagnosis_code: str = Field(min_length=1, examples=["M54.5"])
    billed_amount: float = Field(gt=0, le=10_000, examples=[220.00])
    patient_age: int = Field(ge=0, le=101, examples=[45])

    @field_validator("billed_amount", "patient_age", mode="before")
    @classmethod
    def _reject_text(cls, value):
        # Pydantic would coerce "220.00" into a float; the task asks for a clear
        # error when a number arrives as text.
        if isinstance(value, (str, bool)):
            raise ValueError("must be a number, not text")
        return value


class PredictionOut(BaseModel):
    predicted_status: str
    probabilities: dict[str, float]


class AppealGuidanceIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    denial_reason: str = Field(min_length=1, examples=["missing_auth"])


class AppealGuidanceOut(BaseModel):
    matched: bool
    reason_id: str | None
    score: int
    guidance: str
