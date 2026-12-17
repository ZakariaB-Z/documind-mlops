"""Abstract OCR contracts separating inference capabilities from training pipelines."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from PIL import Image


@runtime_checkable
class CropTextRecognizer(Protocol):
    """Protocol for batched text-line crop recognizers used during inference."""

    def read(self, images: list[Image.Image], batch_size: int = 32) -> list[str]:
        """Recognize text for a batch of PIL crop images."""
        ...


@runtime_checkable
class NBestCropRecognizer(CropTextRecognizer, Protocol):
    """Optional extension for recognizers supporting n-best beam search candidates."""

    def read_nbest(self, image: Image.Image, n: int = 5) -> list[str]:
        """Return up to ``n`` distinct candidate transcriptions ordered by score."""
        ...


__all__ = ["CropTextRecognizer", "NBestCropRecognizer"]
