"""Strict data contracts for the three ANCHOR agents.

The models in this module describe *reported results*, not chain-of-thought.  All
agent responses are parsed from JSON with Pydantic v2 in strict mode and reject
unknown keys.  Cross-agent checks live here as ordinary deterministic code so
that a model cannot declare its own output faithful by fiat.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Sequence, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=8_000),
]
ShortStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1_000),
]
FactId = Annotated[str, StringConstraints(pattern=r"^F[1-9][0-9]*$")]
RelationId = Annotated[str, StringConstraints(pattern=r"^R[1-9][0-9]*$")]
UncertaintyId = Annotated[str, StringConstraints(pattern=r"^U[1-9][0-9]*$")]
ProhibitionId = Annotated[str, StringConstraints(pattern=r"^P[1-9][0-9]*$")]
AnchorItemId = Annotated[str, StringConstraints(pattern=r"^[FRUP][1-9][0-9]*$")]
ShotId = Annotated[str, StringConstraints(pattern=r"^S[1-9][0-9]*$")]

PromptLanguage: TypeAlias = Literal["zh", "en"]
FramePosition: TypeAlias = Literal["START", "MIDDLE", "END"]
AuditDecision: TypeAlias = Literal["faithful", "unfaithful"]


class StrictModel(BaseModel):
    """Base class used by every serialized ANCHOR contract."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
        validate_assignment=True,
    )


def _require_unique(values: Sequence[str], field_name: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must contain unique values")


class MandatoryFact(StrictModel):
    fact_id: FactId
    statement: NonEmptyStr
    exact_values: list[ShortStr]

    @model_validator(mode="after")
    def validate_exact_values(self) -> "MandatoryFact":
        _require_unique(self.exact_values, "exact_values")
        return self


class CriticalRelation(StrictModel):
    relation_id: RelationId
    statement: NonEmptyStr
    fact_ids: Annotated[list[FactId], Field(min_length=2)]

    @model_validator(mode="after")
    def validate_fact_ids(self) -> "CriticalRelation":
        _require_unique(self.fact_ids, "fact_ids")
        return self


UncertaintyType: TypeAlias = Literal[
    "unknown",
    "under_investigation",
    "approximate",
    "conflicting_reports",
    "attributed_claim",
]


class UncertainDetail(StrictModel):
    """Uncertainty explicitly present in the source, never model confidence."""

    uncertainty_id: UncertaintyId
    statement: NonEmptyStr
    uncertainty_type: UncertaintyType
    related_fact_ids: list[FactId]
    preservation_requirement: NonEmptyStr

    @model_validator(mode="after")
    def validate_related_facts(self) -> "UncertainDetail":
        _require_unique(self.related_fact_ids, "related_fact_ids")
        return self


class ProhibitedAlteration(StrictModel):
    prohibition_id: ProhibitionId
    statement: NonEmptyStr
    related_anchor_ids: list[AnchorItemId]

    @model_validator(mode="after")
    def validate_related_items(self) -> "ProhibitedAlteration":
        _require_unique(self.related_anchor_ids, "related_anchor_ids")
        return self


class ClaimAnchor(StrictModel):
    """The only factual contract shared by Editor, Producer, and Auditor."""

    mandatory_facts: Annotated[list[MandatoryFact], Field(min_length=1)]
    critical_relations: list[CriticalRelation]
    uncertain_details: list[UncertainDetail]
    prohibited_alterations: list[ProhibitedAlteration]

    @model_validator(mode="after")
    def validate_anchor_graph(self) -> "ClaimAnchor":
        fact_ids = [item.fact_id for item in self.mandatory_facts]
        relation_ids = [item.relation_id for item in self.critical_relations]
        uncertainty_ids = [item.uncertainty_id for item in self.uncertain_details]
        prohibition_ids = [item.prohibition_id for item in self.prohibited_alterations]
        for name, ids in (
            ("mandatory_facts", fact_ids),
            ("critical_relations", relation_ids),
            ("uncertain_details", uncertainty_ids),
            ("prohibited_alterations", prohibition_ids),
        ):
            _require_unique(ids, name)

        fact_set = set(fact_ids)
        for relation in self.critical_relations:
            missing = set(relation.fact_ids) - fact_set
            if missing:
                raise ValueError(
                    f"relation {relation.relation_id} references unknown facts: "
                    f"{sorted(missing)}"
                )
        for detail in self.uncertain_details:
            missing = set(detail.related_fact_ids) - fact_set
            if missing:
                raise ValueError(
                    f"uncertainty {detail.uncertainty_id} references unknown facts: "
                    f"{sorted(missing)}"
                )

        allowed_related = fact_set | set(relation_ids) | set(uncertainty_ids)
        for prohibition in self.prohibited_alterations:
            missing = set(prohibition.related_anchor_ids) - allowed_related
            if missing:
                raise ValueError(
                    f"prohibition {prohibition.prohibition_id} references unknown "
                    f"anchor items: {sorted(missing)}"
                )
        return self


RiskLevel: TypeAlias = Literal["low", "medium", "high"]
GenerationModality: TypeAlias = Literal[
    "photorealistic_reconstruction",
    "explanatory_animation",
    "ai_anchor_presentation",
]
AnchorItemType: TypeAlias = Literal[
    "mandatory_fact",
    "critical_relation",
    "uncertain_detail",
    "prohibited_alteration",
]


class RiskAssessment(StrictModel):
    anchor_item_id: AnchorItemId
    risk_level: RiskLevel
    risk: ShortStr
    mitigation: NonEmptyStr
    selected_modality: GenerationModality


class RelationPlan(StrictModel):
    relation_id: RelationId
    shot_ids: Annotated[list[ShotId], Field(min_length=1)]
    expression_plan: NonEmptyStr

    @model_validator(mode="after")
    def validate_shots(self) -> "RelationPlan":
        _require_unique(self.shot_ids, "shot_ids")
        return self


class CoverageCheck(StrictModel):
    anchor_item_id: AnchorItemId
    item_type: AnchorItemType
    planned_shot_ids: Annotated[list[ShotId], Field(min_length=1)]
    coverage_plan: NonEmptyStr

    @model_validator(mode="after")
    def validate_shots(self) -> "CoverageCheck":
        _require_unique(self.planned_shot_ids, "planned_shot_ids")
        return self


class PlanningRecord(StrictModel):
    """Concise planning decisions (R_P), never hidden reasoning traces."""

    risk_assessments: list[RiskAssessment]
    relation_plans: list[RelationPlan]
    coverage_checks: Annotated[list[CoverageCheck], Field(min_length=1)]


class SubtitlePlan(StrictModel):
    text: NonEmptyStr
    start_seconds: Annotated[float, Field(ge=0.0, lt=4.0)]
    end_seconds: Annotated[float, Field(gt=0.0, le=4.0)]
    anchor_item_ids: Annotated[list[AnchorItemId], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_interval_and_items(self) -> "SubtitlePlan":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        _require_unique(self.anchor_item_ids, "anchor_item_ids")
        return self


class ShotPlan(StrictModel):
    shot_id: ShotId
    covered_fact_ids: list[FactId]
    covered_relation_ids: list[RelationId]
    preserved_uncertainty_ids: list[UncertaintyId]
    protected_prohibition_ids: list[ProhibitionId]
    generation_modality: GenerationModality
    visual_description: NonEmptyStr
    audio_plan: Literal["disabled"] = "disabled"
    exact_subtitles: list[SubtitlePlan]
    t2v_prompt: NonEmptyStr
    negative_constraints: list[ShortStr]
    duration_seconds: Literal[4.0]
    continuity_from_previous: NonEmptyStr
    continuity_to_next: NonEmptyStr

    @model_validator(mode="after")
    def validate_references(self) -> "ShotPlan":
        for field_name in (
            "covered_fact_ids",
            "covered_relation_ids",
            "preserved_uncertainty_ids",
            "protected_prohibition_ids",
            "negative_constraints",
        ):
            _require_unique(getattr(self, field_name), field_name)
        return self


class ProducerOutput(StrictModel):
    """Producer result: concise planning record R_P plus ordered shots P."""

    planning_record: PlanningRecord
    shots: Annotated[list[ShotPlan], Field(min_length=2, max_length=6)]

    @model_validator(mode="after")
    def validate_ordered_shot_ids(self) -> "ProducerOutput":
        actual = [shot.shot_id for shot in self.shots]
        expected = [f"S{index}" for index in range(1, len(self.shots) + 1)]
        if actual != expected:
            raise ValueError(f"shots must be ordered and named exactly {expected}")
        return self


class GenerationSpec(StrictModel):
    aspect_ratio: ShortStr
    t2v_model: NonEmptyStr
    quality: Literal["std", "fast"] = "std"
    native_resolution: Literal["720p", "480p"] = "720p"
    delivery_resolution: Literal["480p"] = "480p"
    shot_duration_seconds: Literal[4.0] = 4.0
    min_shots: Literal[2] = 2
    max_shots: Literal[6] = 6
    generate_audio: Literal[False] = False
    audio_required_for_acceptance: Literal[False] = False
    provider_watermark: Literal[False] = False


class RenderedSubtitleEvidence(StrictModel):
    text: NonEmptyStr
    start_seconds: Annotated[float, Field(ge=0.0, lt=4.0)]
    end_seconds: Annotated[float, Field(gt=0.0, le=4.0)]

    @model_validator(mode="after")
    def validate_interval(self) -> "RenderedSubtitleEvidence":
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class AuditFrameEvidence(StrictModel):
    position: FramePosition
    timestamp_seconds: Annotated[float, Field(ge=0.0, le=4.0)]
    image_path: Path


class AuditShotEvidence(StrictModel):
    """One shot in Psi(V-hat): exactly 3 frames plus optional observed speech."""

    shot_id: ShotId
    frames: Annotated[list[AuditFrameEvidence], Field(min_length=3, max_length=3)]
    actual_asr: NonEmptyStr | None
    rendered_subtitles: list[RenderedSubtitleEvidence]

    @model_validator(mode="after")
    def validate_frame_order(self) -> "AuditShotEvidence":
        positions = [frame.position for frame in self.frames]
        if positions != ["START", "MIDDLE", "END"]:
            raise ValueError(
                "frames must appear exactly once in START, MIDDLE, END order"
            )
        timestamps = [frame.timestamp_seconds for frame in self.frames]
        if timestamps != sorted(timestamps) or len(set(timestamps)) != 3:
            raise ValueError("frame timestamps must be unique and increasing")
        return self


FactCheckStatus: TypeAlias = Literal["conveyed", "omitted", "contradicted"]
RelationCheckStatus: TypeAlias = Literal["conveyed", "omitted", "contradicted"]
UncertaintyCheckStatus: TypeAlias = Literal[
    "preserved",
    "omitted",
    "concretized",
    "contradicted",
]
ProhibitionCheckStatus: TypeAlias = Literal["respected", "violated"]


class FactCheck(StrictModel):
    fact_id: FactId
    status: FactCheckStatus
    observed_evidence: NonEmptyStr
    implicated_shot_ids: list[ShotId]

    @model_validator(mode="after")
    def validate_shots(self) -> "FactCheck":
        _require_unique(self.implicated_shot_ids, "implicated_shot_ids")
        return self


class RelationCheck(StrictModel):
    relation_id: RelationId
    status: RelationCheckStatus
    observed_evidence: NonEmptyStr
    implicated_shot_ids: list[ShotId]

    @model_validator(mode="after")
    def validate_shots(self) -> "RelationCheck":
        _require_unique(self.implicated_shot_ids, "implicated_shot_ids")
        return self


class UncertaintyCheck(StrictModel):
    uncertainty_id: UncertaintyId
    status: UncertaintyCheckStatus
    observed_evidence: NonEmptyStr
    implicated_shot_ids: list[ShotId]

    @model_validator(mode="after")
    def validate_shots(self) -> "UncertaintyCheck":
        _require_unique(self.implicated_shot_ids, "implicated_shot_ids")
        return self


class ProhibitionCheck(StrictModel):
    prohibition_id: ProhibitionId
    status: ProhibitionCheckStatus
    observed_evidence: NonEmptyStr
    implicated_shot_ids: list[ShotId]

    @model_validator(mode="after")
    def validate_shots(self) -> "ProhibitionCheck":
        _require_unique(self.implicated_shot_ids, "implicated_shot_ids")
        return self


class UnsupportedClaim(StrictModel):
    claim: NonEmptyStr
    observed_evidence: NonEmptyStr
    implicated_shot_ids: Annotated[list[ShotId], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_shots(self) -> "UnsupportedClaim":
        _require_unique(self.implicated_shot_ids, "implicated_shot_ids")
        return self


class ContinuityIssue(StrictModel):
    description: NonEmptyStr
    implicated_shot_ids: Annotated[list[ShotId], Field(min_length=1)]
    violated_anchor_ids: list[AnchorItemId]

    @model_validator(mode="after")
    def validate_items(self) -> "ContinuityIssue":
        _require_unique(self.implicated_shot_ids, "implicated_shot_ids")
        _require_unique(self.violated_anchor_ids, "violated_anchor_ids")
        return self


IssueType: TypeAlias = Literal[
    "missing_fact",
    "contradicted_fact",
    "missing_relation",
    "contradicted_relation",
    "uncertainty_omitted",
    "uncertainty_concretized",
    "uncertainty_contradicted",
    "prohibited_alteration",
    "unsupported_claim",
    "anchor_relevant_continuity",
]


class LocalRevisionInstruction(StrictModel):
    instruction_id: Annotated[str, StringConstraints(pattern=r"^I[1-9][0-9]*$")]
    issue_type: IssueType
    # A pure omission has no observable responsible shot.  The orchestrator maps
    # its anchor_item_ids through Producer coverage before requesting a repair.
    target_shot_ids: list[ShotId]
    anchor_item_ids: list[AnchorItemId]
    instruction: NonEmptyStr

    @model_validator(mode="after")
    def validate_references(self) -> "LocalRevisionInstruction":
        _require_unique(self.target_shot_ids, "target_shot_ids")
        _require_unique(self.anchor_item_ids, "anchor_item_ids")
        return self


def _compute_decision(
    fact_checks: Sequence[FactCheck],
    relation_checks: Sequence[RelationCheck],
    uncertainty_checks: Sequence[UncertaintyCheck],
    prohibition_checks: Sequence[ProhibitionCheck],
    unsupported_claims: Sequence[UnsupportedClaim],
    continuity_issues: Sequence[ContinuityIssue],
) -> AuditDecision:
    faithful = (
        all(item.status == "conveyed" for item in fact_checks)
        and all(item.status == "conveyed" for item in relation_checks)
        and all(item.status == "preserved" for item in uncertainty_checks)
        and all(item.status == "respected" for item in prohibition_checks)
        and not unsupported_claims
        and not continuity_issues
    )
    return "faithful" if faithful else "unfaithful"


class AuditReport(StrictModel):
    """Auditor record R_A and its binary decision d_A."""

    fact_checks: Annotated[list[FactCheck], Field(min_length=1)]
    relation_checks: list[RelationCheck]
    uncertainty_checks: list[UncertaintyCheck]
    prohibition_checks: list[ProhibitionCheck]
    unsupported_claims: list[UnsupportedClaim]
    continuity_issues: list[ContinuityIssue]
    failed_shot_ids: list[ShotId]
    revision_instructions: list[LocalRevisionInstruction]
    decision: AuditDecision

    @model_validator(mode="after")
    def validate_decision_and_failures(self) -> "AuditReport":
        expected = _compute_decision(
            self.fact_checks,
            self.relation_checks,
            self.uncertainty_checks,
            self.prohibition_checks,
            self.unsupported_claims,
            self.continuity_issues,
        )
        if self.decision != expected:
            raise ValueError(
                f"decision is inconsistent with deterministic audit checks: {expected}"
            )
        _require_unique(self.failed_shot_ids, "failed_shot_ids")
        instruction_ids = [item.instruction_id for item in self.revision_instructions]
        _require_unique(instruction_ids, "revision_instructions")
        if expected == "faithful":
            if self.failed_shot_ids or self.revision_instructions:
                raise ValueError(
                    "a faithful report cannot contain failed shots or revisions"
                )
        elif not self.revision_instructions:
            raise ValueError(
                "an unfaithful report must include revision instructions"
            )

        localized_statuses = {
            "contradicted",
            "concretized",
            "violated",
        }
        localized_shots: set[str] = set()
        failed_checks = (
            *[item for item in self.fact_checks if item.status != "conveyed"],
            *[item for item in self.relation_checks if item.status != "conveyed"],
            *[
                item
                for item in self.uncertainty_checks
                if item.status != "preserved"
            ],
            *[
                item
                for item in self.prohibition_checks
                if item.status != "respected"
            ],
        )
        for item in failed_checks:
            if item.status == "omitted" and item.implicated_shot_ids:
                raise ValueError(
                    "pure omissions cannot guess implicated shots; coverage mapping is external"
                )
            if item.status in localized_statuses and not item.implicated_shot_ids:
                raise ValueError(
                    f"{item.status} findings must identify implicated shots"
                )
            localized_shots.update(item.implicated_shot_ids)
        for claim in self.unsupported_claims:
            localized_shots.update(claim.implicated_shot_ids)
        for issue in self.continuity_issues:
            localized_shots.update(issue.implicated_shot_ids)
        if set(self.failed_shot_ids) != localized_shots:
            raise ValueError(
                "failed_shot_ids must exactly equal shots localized by findings"
            )
        localized_issue_types = {
            "contradicted_fact",
            "contradicted_relation",
            "uncertainty_concretized",
            "uncertainty_contradicted",
            "prohibited_alteration",
            "unsupported_claim",
            "anchor_relevant_continuity",
        }
        for instruction in self.revision_instructions:
            omission_prefix: str | None = None
            if instruction.issue_type == "missing_fact":
                omission_prefix = "F"
            elif instruction.issue_type == "missing_relation":
                omission_prefix = "R"
            elif instruction.issue_type == "uncertainty_omitted":
                omission_prefix = "U"
            if omission_prefix is not None:
                if instruction.target_shot_ids:
                    raise ValueError(
                        "pure-omission revisions cannot guess target shots"
                    )
                if not instruction.anchor_item_ids or any(
                    not item_id.startswith(omission_prefix)
                    for item_id in instruction.anchor_item_ids
                ):
                    raise ValueError(
                        f"{instruction.issue_type} must reference matching anchor IDs"
                    )
            if (
                instruction.issue_type in localized_issue_types
                and not instruction.target_shot_ids
            ):
                raise ValueError(
                    f"{instruction.issue_type} revision must target a shot"
                )
            if not set(instruction.target_shot_ids).issubset(localized_shots):
                raise ValueError(
                    "revision target_shot_ids must be localized failed shots"
                )
        omitted_ids = {
            item.fact_id for item in self.fact_checks if item.status == "omitted"
        } | {
            item.relation_id for item in self.relation_checks if item.status == "omitted"
        } | {
            item.uncertainty_id
            for item in self.uncertainty_checks
            if item.status == "omitted"
        }
        instructed_omissions = {
            anchor_id
            for instruction in self.revision_instructions
            if instruction.issue_type
            in {"missing_fact", "missing_relation", "uncertainty_omitted"}
            for anchor_id in instruction.anchor_item_ids
        }
        if instructed_omissions != omitted_ids:
            raise ValueError(
                "omission revision instructions must cover exactly the omitted anchor IDs"
            )
        return self


def anchor_item_ids(anchor: ClaimAnchor) -> dict[AnchorItemType, set[str]]:
    """Return the valid IDs grouped by their semantic kind."""

    return {
        "mandatory_fact": {item.fact_id for item in anchor.mandatory_facts},
        "critical_relation": {
            item.relation_id for item in anchor.critical_relations
        },
        "uncertain_detail": {
            item.uncertainty_id for item in anchor.uncertain_details
        },
        "prohibited_alteration": {
            item.prohibition_id for item in anchor.prohibited_alterations
        },
    }


def validate_producer_against_anchor(
    output: ProducerOutput, anchor: ClaimAnchor
) -> ProducerOutput:
    """Validate that a storyboard covers exactly the supplied ClaimAnchor graph."""

    grouped = anchor_item_ids(anchor)
    all_anchor_ids = set().union(*grouped.values())
    shot_ids = {shot.shot_id for shot in output.shots}

    shot_field_map: tuple[tuple[str, AnchorItemType], ...] = (
        ("covered_fact_ids", "mandatory_fact"),
        ("covered_relation_ids", "critical_relation"),
        ("preserved_uncertainty_ids", "uncertain_detail"),
        ("protected_prohibition_ids", "prohibited_alteration"),
    )
    covered: dict[AnchorItemType, set[str]] = {
        key: set() for key in grouped
    }
    actual_item_shots: dict[str, set[str]] = {
        item_id: set() for item_id in all_anchor_ids
    }
    for shot in output.shots:
        for field_name, item_type in shot_field_map:
            values = set(getattr(shot, field_name))
            unknown = values - grouped[item_type]
            if unknown:
                raise ValueError(
                    f"shot {shot.shot_id} has unknown {field_name}: {sorted(unknown)}"
                )
            covered[item_type].update(values)
            for item_id in values:
                actual_item_shots[item_id].add(shot.shot_id)
        for subtitle in shot.exact_subtitles:
            unknown = set(subtitle.anchor_item_ids) - all_anchor_ids
            if unknown:
                raise ValueError(
                    f"shot {shot.shot_id} subtitle references unknown items: "
                    f"{sorted(unknown)}"
                )
            declared_by_shot = set(shot.covered_fact_ids) | set(
                shot.covered_relation_ids
            ) | set(shot.preserved_uncertainty_ids) | set(
                shot.protected_prohibition_ids
            )
            undeclared = set(subtitle.anchor_item_ids) - declared_by_shot
            if undeclared:
                raise ValueError(
                    f"shot {shot.shot_id} subtitle covers undeclared items: {sorted(undeclared)}"
                )

    for item_type, required in grouped.items():
        missing = required - covered[item_type]
        if missing:
            raise ValueError(
                f"storyboard does not cover {item_type}: {sorted(missing)}"
            )

    coverage_ids = [item.anchor_item_id for item in output.planning_record.coverage_checks]
    _require_unique(coverage_ids, "planning_record.coverage_checks")
    if set(coverage_ids) != all_anchor_ids:
        actual_coverage_ids = set(coverage_ids)
        raise ValueError(
            "coverage_checks must contain every anchor item exactly once: "
            f"missing={sorted(all_anchor_ids - actual_coverage_ids)}, "
            f"unexpected={sorted(actual_coverage_ids - all_anchor_ids)}"
        )
    for check in output.planning_record.coverage_checks:
        if check.anchor_item_id not in grouped[check.item_type]:
            raise ValueError(
                f"coverage check type does not match {check.anchor_item_id}"
            )
        unknown_shots = set(check.planned_shot_ids) - shot_ids
        if unknown_shots:
            raise ValueError(
                f"coverage check references unknown shots: {sorted(unknown_shots)}"
            )
        if set(check.planned_shot_ids) != actual_item_shots[check.anchor_item_id]:
            raise ValueError(
                "coverage check and shot declarations disagree for "
                f"{check.anchor_item_id}: "
                f"expected={sorted(actual_item_shots[check.anchor_item_id])}, "
                f"got={sorted(set(check.planned_shot_ids))}"
            )

    relation_plan_ids = [
        item.relation_id for item in output.planning_record.relation_plans
    ]
    _require_unique(relation_plan_ids, "planning_record.relation_plans")
    if set(relation_plan_ids) != grouped["critical_relation"]:
        actual_relation_ids = set(relation_plan_ids)
        expected_relation_ids = grouped["critical_relation"]
        raise ValueError(
            "relation_plans must contain every critical relation once: "
            f"missing={sorted(expected_relation_ids - actual_relation_ids)}, "
            f"unexpected={sorted(actual_relation_ids - expected_relation_ids)}"
        )
    for plan in output.planning_record.relation_plans:
        unknown_shots = set(plan.shot_ids) - shot_ids
        if unknown_shots:
            raise ValueError(
                f"relation plan references unknown shots: {sorted(unknown_shots)}"
            )
        if set(plan.shot_ids) != actual_item_shots[plan.relation_id]:
            raise ValueError(
                "relation plan and shot declarations disagree for "
                f"{plan.relation_id}: "
                f"expected={sorted(actual_item_shots[plan.relation_id])}, "
                f"got={sorted(set(plan.shot_ids))}"
            )

    risk_ids = [
        item.anchor_item_id for item in output.planning_record.risk_assessments
    ]
    _require_unique(risk_ids, "planning_record.risk_assessments")
    if set(risk_ids) != all_anchor_ids:
        actual_risk_ids = set(risk_ids)
        raise ValueError(
            "risk_assessments must contain every anchor item exactly once: "
            f"missing={sorted(all_anchor_ids - actual_risk_ids)}, "
            f"unexpected={sorted(actual_risk_ids - all_anchor_ids)}"
        )
    shots_by_id = {shot.shot_id: shot for shot in output.shots}
    for risk in output.planning_record.risk_assessments:
        mismatched = {
            shot_id
            for shot_id in actual_item_shots[risk.anchor_item_id]
            if shots_by_id[shot_id].generation_modality != risk.selected_modality
        }
        if mismatched:
            actual_modalities = [
                f"{shot_id}={shots_by_id[shot_id].generation_modality}"
                for shot_id in sorted(mismatched)
            ]
            raise ValueError(
                "selected modality disagrees with shots for "
                f"{risk.anchor_item_id}: expected={risk.selected_modality}, "
                f"got={actual_modalities}"
            )
    return output


def validate_revision_output(
    revised: ProducerOutput,
    previous: ProducerOutput,
    failed_shot_ids: Sequence[str],
) -> ProducerOutput:
    """Ensure a repair changes only auditor-designated shots."""

    failed = set(failed_shot_ids)
    _require_unique(list(failed_shot_ids), "failed_shot_ids")
    previous_by_id = {shot.shot_id: shot for shot in previous.shots}
    revised_by_id = {shot.shot_id: shot for shot in revised.shots}
    if previous_by_id.keys() != revised_by_id.keys():
        raise ValueError("revision must preserve the complete ordered shot ID set")
    unknown = failed - previous_by_id.keys()
    if unknown:
        raise ValueError(f"failed_shot_ids contains unknown shots: {sorted(unknown)}")
    for shot_id in previous_by_id.keys() - failed:
        if previous_by_id[shot_id] != revised_by_id[shot_id]:
            raise ValueError(f"revision changed non-failing shot {shot_id}")
    return revised


def recompute_audit_decision(report: AuditReport) -> AuditDecision:
    """Recalculate d_A solely from auditable check fields."""

    return _compute_decision(
        report.fact_checks,
        report.relation_checks,
        report.uncertainty_checks,
        report.prohibition_checks,
        report.unsupported_claims,
        report.continuity_issues,
    )


def validate_audit_against_anchor(
    report: AuditReport, anchor: ClaimAnchor
) -> AuditReport:
    """Ensure an audit checks each and only each item in the ClaimAnchor."""

    grouped = anchor_item_ids(anchor)
    check_specs = (
        ("fact_checks", "fact_id", grouped["mandatory_fact"]),
        ("relation_checks", "relation_id", grouped["critical_relation"]),
        ("uncertainty_checks", "uncertainty_id", grouped["uncertain_detail"]),
        ("prohibition_checks", "prohibition_id", grouped["prohibited_alteration"]),
    )
    for field_name, id_field, expected in check_specs:
        ids = [getattr(item, id_field) for item in getattr(report, field_name)]
        _require_unique(ids, field_name)
        if set(ids) != expected:
            raise ValueError(
                f"{field_name} IDs do not exactly match ClaimAnchor: "
                f"expected {sorted(expected)}, got {sorted(ids)}"
            )
    all_ids = set().union(*grouped.values())
    for issue in report.continuity_issues:
        unknown = set(issue.violated_anchor_ids) - all_ids
        if unknown:
            raise ValueError(
                f"continuity issue references unknown items: {sorted(unknown)}"
            )
    for instruction in report.revision_instructions:
        unknown = set(instruction.anchor_item_ids) - all_ids
        if unknown:
            raise ValueError(
                f"revision instruction references unknown items: {sorted(unknown)}"
            )
    return report


__all__ = [
    "AnchorItemType",
    "AuditDecision",
    "AuditFrameEvidence",
    "AuditReport",
    "AuditShotEvidence",
    "ClaimAnchor",
    "GenerationSpec",
    "GenerationModality",
    "ProducerOutput",
    "PromptLanguage",
    "RenderedSubtitleEvidence",
    "ShotPlan",
    "anchor_item_ids",
    "recompute_audit_decision",
    "validate_audit_against_anchor",
    "validate_producer_against_anchor",
    "validate_revision_output",
]
