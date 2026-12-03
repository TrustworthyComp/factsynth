from __future__ import annotations

import json
from pathlib import Path

import pytest

from anchor.datasets import DatasetBatch, DatasetName, DatasetSample, SkippedSample
from anchor.pipeline import AnchorPipeline, SampleOutcome
from anchor.storage import RunStatus
from anchor.schemas import (
    AuditReport,
    ClaimAnchor,
    FactCheck,
    ProducerOutput,
    validate_producer_against_anchor,
)


def parse(model, payload):
    return model.model_validate_json(json.dumps(payload))


def make_plan(*, fact_shot_ids: list[str]) -> ProducerOutput:
    anchor = parse(
        ClaimAnchor,
        {
            "mandatory_facts": [
                {"fact_id": "F1", "statement": "A happened", "exact_values": []}
            ],
            "critical_relations": [],
            "uncertain_details": [],
            "prohibited_alterations": [],
        },
    )
    shots = []
    for shot_id in ("S1", "S2"):
        shots.append(
            {
                "shot_id": shot_id,
                "covered_fact_ids": ["F1"] if shot_id in fact_shot_ids else [],
                "covered_relation_ids": [],
                "preserved_uncertainty_ids": [],
                "protected_prohibition_ids": [],
                "generation_modality": "explanatory_animation",
                "visual_description": "A single visible action",
                "audio_plan": "disabled",
                "exact_subtitles": [],
                "t2v_prompt": "Show one unambiguous factual action with natural sound.",
                "negative_constraints": [],
                "duration_seconds": 4.0,
                "continuity_from_previous": "Preserve the established context",
                "continuity_to_next": "Preserve the established context",
            }
        )
    output = parse(
        ProducerOutput,
        {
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
                        "planned_shot_ids": fact_shot_ids,
                        "coverage_plan": "Make F1 observable in its declared shots",
                    }
                ],
            },
            "shots": shots,
        },
    )
    return validate_producer_against_anchor(output, anchor)


def pure_omission_audit() -> AuditReport:
    return parse(
        AuditReport,
        {
            "fact_checks": [
                {
                    "fact_id": "F1",
                    "status": "omitted",
                    "observed_evidence": "F1 is absent from all supplied evidence",
                    "implicated_shot_ids": [],
                }
            ],
            "relation_checks": [],
            "uncertainty_checks": [],
            "prohibition_checks": [],
            "unsupported_claims": [],
            "continuity_issues": [],
            "failed_shot_ids": [],
            "revision_instructions": [
                {
                    "instruction_id": "I1",
                    "issue_type": "missing_fact",
                    "target_shot_ids": [],
                    "anchor_item_ids": ["F1"],
                    "instruction": "Make F1 observable without adding facts",
                }
            ],
            "decision": "unfaithful",
        },
    )


def localized_contradiction_audit() -> AuditReport:
    return parse(
        AuditReport,
        {
            "fact_checks": [
                {
                    "fact_id": "F1",
                    "status": "contradicted",
                    "observed_evidence": "The opposite action is visible in S1",
                    "implicated_shot_ids": ["S1"],
                }
            ],
            "relation_checks": [],
            "uncertainty_checks": [],
            "prohibition_checks": [],
            "unsupported_claims": [],
            "continuity_issues": [],
            "failed_shot_ids": ["S1"],
            "revision_instructions": [
                {
                    "instruction_id": "I1",
                    "issue_type": "contradicted_fact",
                    "target_shot_ids": ["S1"],
                    "anchor_item_ids": ["F1"],
                    "instruction": "Remove the observable contradiction in S1",
                }
            ],
            "decision": "unfaithful",
        },
    )


def test_repair_shots_map_pure_omission_through_exact_rp_coverage():
    plan = make_plan(fact_shot_ids=["S2"])

    assert AnchorPipeline._repair_shot_ids(plan, pure_omission_audit()) == ("S2",)


def test_repair_shots_do_not_expand_localized_contradiction_through_coverage():
    plan = make_plan(fact_shot_ids=["S1", "S2"])

    assert AnchorPipeline._repair_shot_ids(
        plan, localized_contradiction_audit()
    ) == ("S1",)


def test_repair_shots_reject_unlocalized_non_omission():
    plan = make_plan(fact_shot_ids=["S1"])
    malformed_audit = AuditReport.model_construct(
        fact_checks=[
            FactCheck(
                fact_id="F1",
                status="contradicted",
                observed_evidence="A contradiction was reported without localization",
                implicated_shot_ids=[],
            )
        ],
        relation_checks=[],
        uncertainty_checks=[],
        prohibition_checks=[],
        unsupported_claims=[],
        continuity_issues=[],
        failed_shot_ids=[],
        revision_instructions=[],
        decision="unfaithful",
    )

    with pytest.raises(ValueError, match="no valid localized or omission-mapped shots"):
        AnchorPipeline._repair_shot_ids(plan, malformed_audit)

async def test_run_batch_tqdm_includes_skipped_and_audit_round(monkeypatch):
    updates: list[int] = []
    postfixes: list[dict[str, object]] = []
    progress_kwargs: dict[str, object] = {}

    class FakeProgress:
        def __init__(self, **kwargs):
            progress_kwargs.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def update(self, value):
            updates.append(value)

        def set_postfix(self, **kwargs):
            postfixes.append(kwargs)

    monkeypatch.setattr("anchor.pipeline.tqdm", lambda **kwargs: FakeProgress(**kwargs))

    frames = tuple(Path(f"/unused/{index}.png") for index in range(8))
    ready = DatasetSample(
        vid="ready-vid",
        dataset=DatasetName.FAKESV,
        split="test",
        frames=frames,
        frames_complete=True,
        title="headline",
        text="headline",
        annotation="真",
        label=0,
    )
    skipped = SkippedSample(
        vid="skipped-vid",
        dataset=DatasetName.FAKESV,
        split="test",
        status="skipped_missing_frames",
        reason="missing frame",
        missing_frames=(3,),
    )
    batch = DatasetBatch(
        dataset=DatasetName.FAKESV,
        split="test",
        ready=(ready,),
        skipped=(skipped,),
        candidate_count=2,
        metadata_sha256="m" * 64,
        split_sha256="s" * 64,
    )

    recorded: list[SkippedSample] = []

    async def record_skipped(items):
        recorded.extend(items)

    async def guarded_sample(sample):
        return SampleOutcome(
            dataset=sample.dataset.value,
            vid=sample.vid,
            status=RunStatus.ACCEPTED.value,
            audit_attempt=2,
        )

    class FakeStates:
        async def arebuild_manifest(self, _dataset):
            return Path("/unused/manifest.jsonl")

    pipeline = AnchorPipeline.__new__(AnchorPipeline)
    pipeline._record_skipped = record_skipped
    pipeline._guarded_sample = guarded_sample
    pipeline.states = FakeStates()

    outcome = await pipeline.run_batch(batch, description="monitor-test")

    assert progress_kwargs["total"] == 2
    assert updates == [1, 1]
    assert len(recorded) == 1
    assert postfixes[0]["skipped"] == 1
    assert postfixes[-1]["skipped"] == 1
    assert postfixes[-1]["audit_round"] == 2
    assert outcome.accepted == 1
    assert outcome.skipped == 1


async def test_run_batch_continues_after_one_retryable_sample(monkeypatch):
    class FakeProgress:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def update(self, _value):
            return None

        def set_postfix(self, **_kwargs):
            return None

    monkeypatch.setattr(
        "anchor.pipeline.tqdm",
        lambda **_kwargs: FakeProgress(),
    )

    frames = tuple(Path(f"/unused/{index}.png") for index in range(8))

    def sample(vid: str) -> DatasetSample:
        return DatasetSample(
            vid=vid,
            dataset=DatasetName.WILDFAKE,
            split="test",
            frames=frames,
            frames_complete=True,
            title="headline",
            text="headline",
            annotation="真",
            label=0,
        )

    batch = DatasetBatch(
        dataset=DatasetName.WILDFAKE,
        split="test",
        ready=(sample("retryable-vid"), sample("accepted-vid")),
        skipped=(),
        candidate_count=2,
        metadata_sha256="m" * 64,
        split_sha256="s" * 64,
    )
    visited: list[str] = []

    async def guarded_sample(item):
        visited.append(item.vid)
        status = (
            RunStatus.RETRYABLE_ERROR.value
            if item.vid == "retryable-vid"
            else RunStatus.ACCEPTED.value
        )
        return SampleOutcome(
            dataset=item.dataset.value,
            vid=item.vid,
            status=status,
            audit_attempt=1,
        )

    class FakeStates:
        async def arebuild_manifest(self, _dataset):
            return Path("/unused/manifest.jsonl")

    pipeline = AnchorPipeline.__new__(AnchorPipeline)
    pipeline._record_skipped = lambda _items: _async_none()
    pipeline._guarded_sample = guarded_sample
    pipeline.states = FakeStates()

    outcome = await pipeline.run_batch(batch, description="retryable-continues")

    assert set(visited) == {"retryable-vid", "accepted-vid"}
    assert outcome.retryable_error == 1
    assert outcome.accepted == 1


async def _async_none() -> None:
    return None
