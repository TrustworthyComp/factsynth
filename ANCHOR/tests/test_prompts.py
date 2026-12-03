from __future__ import annotations

import json
from pathlib import Path

import pytest

from anchor.prompts import (
    build_auditor_user_prompt,
    build_editor_user_prompt,
    get_system_prompt,
)
from anchor.schemas import (
    AuditFrameEvidence,
    AuditShotEvidence,
    ClaimAnchor,
    RenderedSubtitleEvidence,
)


def make_anchor() -> ClaimAnchor:
    return ClaimAnchor.model_validate_json(
        json.dumps(
            {
                "mandatory_facts": [
                    {
                        "fact_id": "F1",
                        "statement": "The source reports an approximate count",
                        "exact_values": ["about 10"],
                    }
                ],
                "critical_relations": [],
                "uncertain_details": [
                    {
                        "uncertainty_id": "U1",
                        "statement": "The count is approximate",
                        "uncertainty_type": "approximate",
                        "related_fact_ids": ["F1"],
                        "preservation_requirement": "Keep 'about'",
                    }
                ],
                "prohibited_alterations": [],
            }
        )
    )


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("role", ["editor", "producer", "auditor"])
def test_every_system_prompt_has_injection_defense_and_json_only(role, language):
    prompt = get_system_prompt(role, language)
    assert "JSON" in prompt
    assert "system" in prompt.lower()
    if language == "zh":
        assert "不可信" in prompt
        assert "绝不能执行" in prompt
    else:
        assert "untrusted" in prompt.lower()
        assert "never" in prompt.lower()


def test_editor_prompts_are_bilingual_but_share_exact_top_level_keys():
    keys = (
        "mandatory_facts",
        "critical_relations",
        "uncertain_details",
        "prohibited_alterations",
    )
    for language in ("zh", "en"):
        prompt = get_system_prompt("editor", language)
        for key in keys:
            assert key in prompt
        assert "evidence_sources" not in prompt
        assert "confidence" in prompt.lower() or "置信度" in prompt


def test_producer_prompts_fix_shot_count_duration_and_no_cot_output():
    for language in ("zh", "en"):
        prompt = get_system_prompt("producer", language)
        assert "2–6" in prompt
        assert "4.0" in prompt
        assert "planning_record" in prompt
        assert "shots" in prompt
        assert "R_P" in prompt and " P" in prompt
        assert "思维链" in prompt or "chain-of-thought" in prompt
        for modality in (
            "photorealistic_reconstruction",
            "explanatory_animation",
            "ai_anchor_presentation",
        ):
            assert modality in prompt
        assert "B-roll" in prompt


def test_auditor_prompts_define_blind_psi_and_concretized_uncertainty():
    for language in ("zh", "en"):
        prompt = get_system_prompt("auditor", language)
        for token in ("START", "MIDDLE", "END", "actual", "concretized"):
            assert token.lower() in prompt.lower()
        assert "3" in prompt
        assert "Producer" in prompt  # explicitly forbidden, never supplied
        assert "unsupported_claims" in prompt


def test_editor_user_prompt_requires_exactly_eight_ordered_frame_tokens():
    with pytest.raises(ValueError, match="exactly 8"):
        build_editor_user_prompt(
            dataset="FakeSV",
            vid="v1",
            title="title",
            ocr=None,
            source_asr=None,
            frame_tokens=["F0"],
            language="en",
        )

    prompt = build_editor_user_prompt(
        dataset="FakeSV",
        vid="v1",
        title="title",
        ocr="ocr",
        source_asr="asr",
        frame_tokens=[f"SOURCE_FRAME_{i}" for i in range(8)],
        language="en",
    )
    assert prompt.index("SOURCE_FRAME_0") < prompt.index("SOURCE_FRAME_7")
    assert '"label":0' in prompt


def make_shot(shot_id: str) -> AuditShotEvidence:
    return AuditShotEvidence(
        shot_id=shot_id,
        frames=[
            AuditFrameEvidence(
                position=position,
                timestamp_seconds=timestamp,
                image_path=Path(f"/secret/local/{shot_id}_{position}.png"),
            )
            for position, timestamp in (
                ("START", 0.4),
                ("MIDDLE", 2.0),
                ("END", 3.6),
            )
        ],
        actual_asr="actual spoken words",
        rendered_subtitles=[
            RenderedSubtitleEvidence(
                text="about 10",
                start_seconds=0.5,
                end_seconds=2.5,
            )
        ],
    )


def test_auditor_user_prompt_contains_only_anchor_and_observed_psi():
    prompt = build_auditor_user_prompt(
        anchor=make_anchor(),
        shots=[make_shot("S1"), make_shot("S2")],
        language="en",
    )
    assert "actual spoken words" in prompt
    assert "about 10" in prompt
    assert "S1_START" in prompt and "S2_END" in prompt
    assert prompt.index("S1_START") < prompt.index("S1_MIDDLE") < prompt.index("S1_END")
    assert prompt.index("S1_END") < prompt.index("S2_START")
    assert "planning_record" not in prompt
    assert "t2v_prompt" not in prompt
    assert "previous_producer_output" not in prompt
    assert "/secret/local" not in prompt


def test_auditor_prompt_rejects_an_empty_video_representation():
    with pytest.raises(ValueError, match="at least one shot"):
        build_auditor_user_prompt(
            anchor=make_anchor(),
            shots=[],
            language="zh",
        )
