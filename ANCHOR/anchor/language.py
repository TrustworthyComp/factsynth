"""Deterministic bilingual prompt routing."""

from __future__ import annotations

from enum import Enum

from .datasets import DatasetName, DatasetSample, normalize_dataset


class PromptLanguage(str, Enum):
    ZH = "zh"
    EN = "en"


def _is_cjk(character: str) -> bool:
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x2FA1F
    )


def _fallback(dataset: DatasetName | str | None) -> PromptLanguage:
    if dataset is None:
        return PromptLanguage.EN
    return (
        PromptLanguage.ZH
        if normalize_dataset(dataset) is DatasetName.FAKESV
        else PromptLanguage.EN
    )


def detect_language(
    title: str | None,
    ocr: str | None = None,
    transcript: str | None = None,
    *,
    dataset: DatasetName | str | None = None,
) -> PromptLanguage:
    """Use Chinese prompts only when CJK characters outnumber Latin letters.

    Punctuation, whitespace, emoji, and digits are neutral.  If there is no
    linguistic evidence, use the declared dataset-majority fallback.
    """

    combined = "\n".join(
        part.strip() for part in (title, ocr, transcript) if part and part.strip()
    )
    cjk_count = sum(1 for character in combined if _is_cjk(character))
    latin_count = sum(
        1 for character in combined if character.isascii() and character.isalpha()
    )
    if cjk_count == 0 and latin_count == 0:
        return _fallback(dataset)
    return PromptLanguage.ZH if cjk_count > latin_count else PromptLanguage.EN


def route_sample_language(sample: DatasetSample) -> PromptLanguage:
    return detect_language(
        sample.title,
        sample.ocr,
        sample.transcript,
        dataset=sample.dataset,
    )
