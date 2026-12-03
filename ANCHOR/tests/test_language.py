from pathlib import Path

from anchor.datasets import DatasetSample
from anchor.language import PromptLanguage, detect_language, route_sample_language


def test_cjk_must_strictly_outnumber_latin_letters() -> None:
    assert detect_language("突发新闻", "现场画面") is PromptLanguage.ZH
    assert detect_language("Breaking News", "现场") is PromptLanguage.EN
    assert detect_language("中", "A") is PromptLanguage.EN
    assert detect_language("中文", "A") is PromptLanguage.ZH


def test_transcript_participates_in_language_route() -> None:
    assert detect_language("123", None, "这是中文语音") is PromptLanguage.ZH
    assert (
        detect_language("新闻", None, "this is a long English transcript")
        is PromptLanguage.EN
    )


def test_empty_text_uses_dataset_majority_fallback() -> None:
    assert detect_language("", None, None, dataset="FakeSV") is PromptLanguage.ZH
    assert detect_language(None, "  ", "", dataset="WildFake") is PromptLanguage.EN
    assert detect_language("123 !!!", dataset=None) is PromptLanguage.EN


def test_route_sample_uses_title_ocr_and_optional_asr() -> None:
    sample = DatasetSample(
        vid="vid",
        dataset="FakeSV",
        split="test",
        frames=tuple(Path(f"{index}.png") for index in range(8)),
        frames_complete=True,
        title="",
        ocr=None,
        text="",
        annotation="真",
        label=0,
        transcript="",
    )
    assert route_sample_language(sample) is PromptLanguage.ZH
