from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from anchor.schemas import (
    AuditFrameEvidence,
    AuditReport,
    AuditShotEvidence,
    ClaimAnchor,
    ProducerOutput,
    recompute_audit_decision,
    validate_audit_against_anchor,
    validate_producer_against_anchor,
    validate_revision_output,
)


def parse(model, payload):
    return model.model_validate_json(json.dumps(payload))


def anchor_payload(*, uncertainty: bool = False, two_facts: bool = False):
    facts = [
        {"fact_id": "F1", "statement": "A happened", "exact_values": []}
    ]
    if two_facts:
        facts.append(
            {"fact_id": "F2", "statement": "B happened", "exact_values": []}
        )
    return {
        "mandatory_facts": facts,
        "critical_relations": (
            [
                {
                    "relation_id": "R1",
                    "statement": "A preceded B",
                    "fact_ids": ["F1", "F2"],
                }
            ]
            if two_facts
            else []
        ),
        "uncertain_details": (
            [
                {
                    "uncertainty_id": "U1",
                    "statement": "The count is approximate",
                    "uncertainty_type": "approximate",
                    "related_fact_ids": ["F1"],
                    "preservation_requirement": "Keep the approximation qualifier",
                }
            ]
            if uncertainty
            else []
        ),
        "prohibited_alterations": [],
    }


def shot_payload(shot_id: str, *, fact_ids: list[str], duration: float = 4.0):
    return {
        "shot_id": shot_id,
        "covered_fact_ids": fact_ids,
        "covered_relation_ids": [],
        "preserved_uncertainty_ids": [],
        "protected_prohibition_ids": [],
        "generation_modality": "explanatory_animation",
        "visual_description": "A single visible action",
        "audio_plan": "disabled",
        "exact_subtitles": [],
        "t2v_prompt": "Show one unambiguous factual action with natural sound.",
        "negative_constraints": [],
        "duration_seconds": duration,
        "continuity_from_previous": "No previous shot",
        "continuity_to_next": "Preserve subject appearance",
    }


def producer_payload(*, duration: float = 4.0):
    return {
        "planning_record": {
            "risk_assessments": [
                {
                    "anchor_item_id": "F1",
                    "risk_level": "low",
                    "risk": "The action may be visually ambiguous",
                    "mitigation": "Use one clear action",
                    "selected_modality": "explanatory_animation",
                }
            ],
            "relation_plans": [],
            "coverage_checks": [
                {
                    "anchor_item_id": "F1",
                    "item_type": "mandatory_fact",
                    "planned_shot_ids": ["S1"],
                    "coverage_plan": "Show the action in S1",
                }
            ],
        },
        "shots": [
            shot_payload("S1", fact_ids=["F1"], duration=duration),
            shot_payload("S2", fact_ids=[], duration=duration),
        ],
    }


def faithful_audit_payload():
    return {
        "fact_checks": [
            {
                "fact_id": "F1",
                "status": "conveyed",
                "observed_evidence": "Visible in S1",
                "implicated_shot_ids": ["S1"],
            }
        ],
        "relation_checks": [],
        "uncertainty_checks": [],
        "prohibition_checks": [],
        "unsupported_claims": [],
        "continuity_issues": [],
        "failed_shot_ids": [],
        "revision_instructions": [],
        "decision": "faithful",
    }


def test_claim_anchor_has_only_four_top_level_fields_and_no_evidence_sources():
    anchor = parse(ClaimAnchor, anchor_payload())
    assert set(anchor.model_dump()) == {
        "mandatory_facts",
        "critical_relations",
        "uncertain_details",
        "prohibited_alterations",
    }

    invalid = anchor_payload()
    invalid["evidence_sources"] = ["frame 0"]
    with pytest.raises(ValidationError, match="Extra inputs"):
        parse(ClaimAnchor, invalid)


def test_uncertain_detail_is_source_uncertainty_not_model_confidence():
    anchor = parse(ClaimAnchor, anchor_payload(uncertainty=True))
    assert anchor.uncertain_details[0].uncertainty_type == "approximate"

    invalid = anchor_payload(uncertainty=True)
    invalid["uncertain_details"][0]["uncertainty_type"] = "low_confidence"
    with pytest.raises(ValidationError):
        parse(ClaimAnchor, invalid)


def test_claim_anchor_rejects_dangling_relation_reference():
    invalid = anchor_payload(two_facts=True)
    invalid["critical_relations"][0]["fact_ids"] = ["F1", "F9"]
    with pytest.raises(ValidationError, match="unknown facts"):
        parse(ClaimAnchor, invalid)


def test_producer_requires_two_to_six_ordered_four_second_shots():
    output = parse(ProducerOutput, producer_payload())
    assert [shot.shot_id for shot in output.shots] == ["S1", "S2"]
    assert {shot.duration_seconds for shot in output.shots} == {4.0}
    assert output.shots[0].generation_modality == "explanatory_animation"
    assert (
        output.planning_record.risk_assessments[0].selected_modality
        == "explanatory_animation"
    )

    wrong_duration = producer_payload(duration=3.0)
    with pytest.raises(ValidationError):
        parse(ProducerOutput, wrong_duration)

    wrong_order = producer_payload()
    wrong_order["shots"][1]["shot_id"] = "S3"
    with pytest.raises(ValidationError, match="ordered and named"):
        parse(ProducerOutput, wrong_order)

    invalid_modality = producer_payload()
    invalid_modality["shots"][0]["generation_modality"] = "generic_b_roll"
    with pytest.raises(ValidationError):
        parse(ProducerOutput, invalid_modality)


def test_producer_is_checked_against_the_anchor():
    anchor = parse(ClaimAnchor, anchor_payload())
    output = parse(ProducerOutput, producer_payload())
    assert validate_producer_against_anchor(output, anchor) is output

    missing = producer_payload()
    missing["shots"][0]["covered_fact_ids"] = []
    missing_output = parse(ProducerOutput, missing)
    with pytest.raises(ValueError, match="does not cover"):
        validate_producer_against_anchor(missing_output, anchor)


def test_producer_rejects_rp_coverage_that_disagrees_with_shot_declarations():
    anchor = parse(ClaimAnchor, anchor_payload())
    inconsistent = producer_payload()
    inconsistent["planning_record"]["coverage_checks"][0]["planned_shot_ids"] = [
        "S2"
    ]
    output = parse(ProducerOutput, inconsistent)

    with pytest.raises(
        ValueError,
        match=r"coverage check and shot declarations disagree for F1: "
        r"expected=\['S1'\], got=\['S2'\]",
    ):
        validate_producer_against_anchor(output, anchor)


def test_producer_risk_id_error_lists_missing_and_unexpected_ids():
    anchor = parse(ClaimAnchor, anchor_payload())
    missing = producer_payload()
    missing["planning_record"]["risk_assessments"] = []
    output = parse(ProducerOutput, missing)

    with pytest.raises(
        ValueError,
        match=r"risk_assessments must contain every anchor item exactly once: "
        r"missing=\['F1'\], unexpected=\[\]",
    ):
        validate_producer_against_anchor(output, anchor)


def test_producer_rejects_risk_modality_that_disagrees_with_covered_shot():
    anchor = parse(ClaimAnchor, anchor_payload())
    inconsistent = producer_payload()
    inconsistent["planning_record"]["risk_assessments"][0][
        "selected_modality"
    ] = "photorealistic_reconstruction"
    output = parse(ProducerOutput, inconsistent)

    with pytest.raises(ValueError) as error:
        validate_producer_against_anchor(output, anchor)
    assert "selected modality disagrees with shots for F1" in str(error.value)
    assert "expected=photorealistic_reconstruction" in str(error.value)
    assert "S1=explanatory_animation" in str(error.value)


def test_revision_cannot_change_a_passing_shot():
    previous = parse(ProducerOutput, producer_payload())
    revised_payload = producer_payload()
    revised_payload["shots"][1]["visual_description"] = "Changed passing shot"
    revised = parse(ProducerOutput, revised_payload)
    with pytest.raises(ValueError, match="non-failing shot S2"):
        validate_revision_output(revised, previous, ["S1"])


def test_faithful_audit_decision_is_deterministically_recomputed():
    report = parse(AuditReport, faithful_audit_payload())
    assert recompute_audit_decision(report) == "faithful"

    inconsistent = faithful_audit_payload()
    inconsistent["decision"] = "unfaithful"
    with pytest.raises(ValidationError, match="inconsistent"):
        parse(AuditReport, inconsistent)


def test_pure_omission_does_not_force_auditor_to_guess_a_shot():
    payload = faithful_audit_payload()
    payload["fact_checks"][0].update(
        status="omitted",
        observed_evidence="The fact is absent from all supplied evidence",
        implicated_shot_ids=[],
    )
    payload["decision"] = "unfaithful"
    payload["revision_instructions"] = [
        {
            "instruction_id": "I1",
            "issue_type": "missing_fact",
            "target_shot_ids": [],
            "anchor_item_ids": ["F1"],
            "instruction": "Make F1 observable without adding facts",
        }
    ]
    report = parse(AuditReport, payload)
    assert report.failed_shot_ids == []
    assert recompute_audit_decision(report) == "unfaithful"


def test_pure_omission_rejects_guessed_implicated_shot():
    payload = faithful_audit_payload()
    payload["fact_checks"][0].update(
        status="omitted",
        observed_evidence="The fact is absent from all supplied evidence",
        implicated_shot_ids=["S1"],
    )
    payload["failed_shot_ids"] = ["S1"]
    payload["decision"] = "unfaithful"
    payload["revision_instructions"] = [
        {
            "instruction_id": "I1",
            "issue_type": "missing_fact",
            "target_shot_ids": [],
            "anchor_item_ids": ["F1"],
            "instruction": "Make F1 observable without adding facts",
        }
    ]

    with pytest.raises(ValidationError, match="cannot guess implicated shots"):
        parse(AuditReport, payload)


def test_pure_omission_rejects_guessed_revision_target():
    payload = faithful_audit_payload()
    payload["fact_checks"][0].update(
        status="omitted",
        observed_evidence="The fact is absent from all supplied evidence",
        implicated_shot_ids=[],
    )
    payload["decision"] = "unfaithful"
    payload["revision_instructions"] = [
        {
            "instruction_id": "I1",
            "issue_type": "missing_fact",
            "target_shot_ids": ["S1"],
            "anchor_item_ids": ["F1"],
            "instruction": "Make F1 observable without adding facts",
        }
    ]

    with pytest.raises(ValidationError, match="cannot guess target shots"):
        parse(AuditReport, payload)


def test_observed_contradiction_requires_shot_localization():
    payload = faithful_audit_payload()
    payload["fact_checks"][0].update(
        status="contradicted",
        observed_evidence="The opposite action is visible",
        implicated_shot_ids=[],
    )
    payload["decision"] = "unfaithful"
    payload["revision_instructions"] = [
        {
            "instruction_id": "I1",
            "issue_type": "contradicted_fact",
            "target_shot_ids": [],
            "anchor_item_ids": ["F1"],
            "instruction": "Remove the contradiction",
        }
    ]
    with pytest.raises(ValidationError, match="identify implicated shots"):
        parse(AuditReport, payload)


def test_concretized_uncertainty_makes_the_report_unfaithful():
    payload = faithful_audit_payload()
    payload["uncertainty_checks"] = [
        {
            "uncertainty_id": "U1",
            "status": "concretized",
            "observed_evidence": "ASR states the approximate count as exact",
            "implicated_shot_ids": ["S1"],
        }
    ]
    payload["decision"] = "unfaithful"
    payload["failed_shot_ids"] = ["S1"]
    payload["revision_instructions"] = [
        {
            "instruction_id": "I1",
            "issue_type": "uncertainty_concretized",
            "target_shot_ids": ["S1"],
            "anchor_item_ids": ["U1"],
            "instruction": "Restore the approximation qualifier",
        }
    ]
    report = parse(AuditReport, payload)
    anchor = parse(ClaimAnchor, anchor_payload(uncertainty=True))
    assert validate_audit_against_anchor(report, anchor) is report


def test_audit_must_check_every_anchor_item_exactly_once():
    anchor = parse(ClaimAnchor, anchor_payload(two_facts=True))
    report = parse(AuditReport, faithful_audit_payload())
    with pytest.raises(ValueError, match="exactly match"):
        validate_audit_against_anchor(report, anchor)


def test_audit_shot_evidence_requires_three_ordered_frames():
    frames = [
        AuditFrameEvidence(
            position=position,
            timestamp_seconds=timestamp,
            image_path=Path(f"/tmp/{position}.png"),
        )
        for position, timestamp in (
            ("START", 0.4),
            ("MIDDLE", 2.0),
            ("END", 3.6),
        )
    ]
    evidence = AuditShotEvidence(
        shot_id="S1",
        frames=frames,
        actual_asr=None,
        rendered_subtitles=[],
    )
    assert [frame.position for frame in evidence.frames] == [
        "START",
        "MIDDLE",
        "END",
    ]

    with pytest.raises(ValidationError, match="START, MIDDLE, END"):
        AuditShotEvidence(
            shot_id="S1",
            frames=[frames[1], frames[0], frames[2]],
            actual_asr=None,
            rendered_subtitles=[],
        )
