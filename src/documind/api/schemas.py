"""Strict Pydantic v2 request and response schemas for the DocuMind FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FormatParam = Literal["json", "csv"]
ReviewStatusFilter = Literal["pending", "validated", "rejected", "auto", "all"]
ReviewSettableStatus = Literal["pending", "validated", "rejected"]


class Register(BaseModel):
    """Account registration payload."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., max_length=120)
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=256)


class Login(BaseModel):
    """Account sign-in payload."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=1, max_length=254)
    password: str = Field(..., min_length=1, max_length=256)


class Rename(BaseModel):
    """Display-name update payload."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., max_length=120)


class Password(BaseModel):
    """Password rotation payload."""

    model_config = ConfigDict(extra="forbid")

    current: str = Field(..., min_length=1, max_length=256)
    new: str = Field(..., max_length=256)


class Delete(BaseModel):
    """Account deletion confirmation payload."""

    model_config = ConfigDict(extra="forbid")

    password: str = Field(..., min_length=1, max_length=256)


class ReviewIn(BaseModel):
    """Review queue decision payload."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(..., min_length=1, max_length=32)
    note: str = Field(default="", max_length=500)


class OkResponse(BaseModel):
    """Simple acknowledgment response."""

    ok: bool


class UserOut(BaseModel):
    """Public user profile fields."""

    id: int
    name: str
    email: str
    created: float | None = None


class SessionOut(BaseModel):
    """Authentication session response."""

    token: str
    user: UserOut


class HealthResponse(BaseModel):
    """API health and model/database readiness payload."""

    status: str
    model_present: bool
    models: dict[str, bool]
    model_loaded: bool
    database: str


class ReviewUpdateOut(BaseModel):
    """Response returned after updating a document review decision."""

    ok: bool
    status: str
    counts: dict[str, int]


class ReviewQueueOut(BaseModel):
    """Review queue listing and per-status counts."""

    counts: dict[str, int]
    items: list[dict[str, Any]]


class BatchJsonResponse(BaseModel):
    """Batch extraction summary when ``format=json`` is requested."""

    results: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    csv_files: dict[str, int]


__all__ = [
    "BatchJsonResponse",
    "Delete",
    "FormatParam",
    "HealthResponse",
    "Login",
    "OkResponse",
    "Password",
    "Register",
    "Rename",
    "ReviewIn",
    "ReviewQueueOut",
    "ReviewSettableStatus",
    "ReviewStatusFilter",
    "ReviewUpdateOut",
    "SessionOut",
    "UserOut",
]
