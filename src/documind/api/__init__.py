"""FastAPI application factory, dependency providers, and persistence router."""

from __future__ import annotations

from .main import app, create_app, get_document_service, get_history_recorder

__all__ = ["app", "create_app", "get_document_service", "get_history_recorder"]
