"""Resumable, bounded-concurrency implementation of the ANCHOR framework."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from tqdm import tqdm

from .asr import FasterWhisperASR, ShotTranscript
from .config import Settings
from .datasets import DatasetBatch, DatasetName, DatasetSample, SkippedSample, normalize_dataset
from .errors import (
    AmbiguousSubmissionError,
    AnchorError,
    MediaValidationError,
    T2VPollTimeout,
    T2VSubmissionRejected,
    T2VTaskFailed,
)
from .io_utils import atomic_write_json, read_json, sha256_file, sha256_json, utc_now
from .language import detect_language
from .llm import AnchorLLMClient, LLM_OUTPUT_CONTRACT_VERSION
from .media import NORMALIZER_VERSION, AuditFrame, MediaProcessor, SubtitleCue
from .prompts import (
    SYSTEM_PROMPTS,
    build_auditor_user_prompt,
    build_editor_user_prompt,
    build_producer_user_prompt,
    build_revision_user_prompt,
)
from .schemas import (
    AuditFrameEvidence,
    AuditReport,
    AuditShotEvidence,
    ClaimAnchor,
    GenerationSpec,
    ProducerOutput,
    RenderedSubtitleEvidence,
    ShotPlan,
    recompute_audit_decision,
    validate_audit_against_anchor,
    validate_producer_against_anchor,
    validate_revision_output,
)
from .storage import ResumeAction, RunStage, RunStatus, StateStore
from .kling_t2v import FAILURE_STATES as KLING_FAILURE_STATES, KLING_PROVIDER, KlingClient
from .seedance_t2v import FAILURE_STATES as SEEDANCE_FAILURE_STATES, SEEDANCE_PROVIDER, SeedanceClient


PIPELINE_CONTRACT_VERSION = (
    "anchor-portable-routed-4s-audio-off-v1"
)
FAILURE_STATES = KLING_FAILURE_STATES | SEEDANCE_FAILURE_STATES
OBSERVED_AUDIO_POLICY_VERSION = "preserve-returned-audio-conditional-asr-v1"


@dataclass(frozen=True)
class RenderedShot:
    shot_id: str
    video_path: Path
    transcript: ShotTranscript | dict[str, Any]
    frames: tuple[AuditFrame, AuditFrame, AuditFrame]
    subtitles: tuple[SubtitleCue, ...]
    video_sha256: str


async def _gather_shots_fail_fast_on_timeout(
    shot_tasks: Sequence[asyncio.Task[RenderedShot]],
) -> list[RenderedShot | BaseException]:
    """Stop local sibling polls as soon as any shot exhausts its wait budget."""
    if not shot_tasks:
        return []
    done, pending = await asyncio.wait(
        shot_tasks,
        return_when=asyncio.FIRST_EXCEPTION,
    )
    done_errors = [
        task.exception()
        for task in done
        if not task.cancelled() and task.exception() is not None
    ]
    # An ambiguous POST remains higher priority because cancelling a sibling
    # while its submission result is unknown could hide a billable task.
    if not any(isinstance(error, AmbiguousSubmissionError) for error in done_errors):
        timeout = next(
            (error for error in done_errors if isinstance(error, T2VPollTimeout)),
            None,
        )
        if timeout is not None:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise timeout
    return list(await asyncio.gather(*shot_tasks, return_exceptions=True))


@dataclass(frozen=True)
class SampleOutcome:
    dataset: str
    vid: str
    status: str
    audit_attempt: int
    final_path: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class BatchOutcome:
    total: int
    accepted: int
    discarded_unfaithful: int
    skipped: int
    deferred_timeout: int
    retryable_error: int
    submit_unknown: int
    outcomes: tuple[SampleOutcome, ...]
    manifest_path: str

    @property
    def technically_successful(self) -> bool:
        return self.retryable_error == 0 and self.submit_unknown == 0 and all(
            item.status in {
                RunStatus.ACCEPTED.value,
                RunStatus.DISCARDED_UNFAITHFUL.value,
                RunStatus.DEFERRED_TIMEOUT.value,
                RunStatus.SKIPPED_MISSING_FRAMES.value,
                RunStatus.SKIPPED_FILTERED.value,
            }
            for item in self.outcomes
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "accepted": self.accepted,
            "discarded_unfaithful": self.discarded_unfaithful,
            "skipped": self.skipped,
            "deferred_timeout": self.deferred_timeout,
            "retryable_error": self.retryable_error,
            "submit_unknown": self.submit_unknown,
            "technically_successful": self.technically_successful,
            "outcomes": [item.__dict__ for item in self.outcomes],
            "manifest_path": self.manifest_path,
        }


class AnchorPipeline:
    """Three GPT-5.4 agents plus a routed T2V adapter, postprocessing, ASR, and audit repair."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: AnchorLLMClient | None = None,
        t2v: KlingClient | SeedanceClient | None = None,
        media: MediaProcessor | None = None,
        asr: FasterWhisperASR | None = None,
        state_store: StateStore | None = None,
    ) -> None:
        settings.require_credentials()
        assert settings.gpt_api_key is not None and settings.t2v_api_key is not None
        self.settings = settings
        self.llm = llm or AnchorLLMClient(
            api_key=settings.gpt_api_key.get_secret_value(),
            base_url=settings.gpt_base_url,
            model=settings.gpt_model,
            max_concurrency=settings.llm_concurrency,
            timeout_seconds=settings.request_timeout_seconds,
            max_retries=settings.max_network_attempts - 1,
        )
        if t2v is not None:
            self.t2v = t2v
        elif settings.t2v_provider == SEEDANCE_PROVIDER:
            self.t2v = SeedanceClient(
                api_key=settings.t2v_api_key.get_secret_value(),
                base_url=settings.t2v_base_url,
                model=settings.t2v_model,
                provider_id=settings.t2v_provider,
                native_resolution=settings.t2v_native_resolution,
                duration_seconds=settings.shot_duration,
                generate_audio=settings.generate_audio,
                provider_watermark=settings.provider_watermark,
                submit_concurrency=settings.t2v_concurrency,
                poll_concurrency=settings.download_concurrency,
                poll_interval_seconds=settings.t2v_poll_interval_seconds,
                max_poll_seconds=settings.t2v_max_poll_seconds,
                request_timeout_seconds=settings.request_timeout_seconds,
                allow_new_submissions=settings.t2v_allow_new_submissions,
            )
        else:
            self.t2v = KlingClient(
                api_key=settings.t2v_api_key.get_secret_value(),
                base_url=settings.t2v_base_url,
                model=settings.t2v_model,
                provider_id=settings.t2v_provider,
                native_resolution=settings.t2v_native_resolution,
                quality=settings.t2v_quality,
                duration_seconds=settings.shot_duration,
                generate_audio=settings.generate_audio,
                provider_watermark=settings.provider_watermark,
                submit_concurrency=settings.t2v_concurrency,
                poll_concurrency=settings.download_concurrency,
                poll_interval_seconds=settings.t2v_poll_interval_seconds,
                request_timeout_seconds=settings.request_timeout_seconds,
            )
        self._owns_t2v = t2v is None
        self.media = media or MediaProcessor(concurrency=settings.ffmpeg_concurrency)
        self.asr = asr or FasterWhisperASR(
            model_name=settings.asr_model,
            model_root=settings.asr_cache_root,
            hf_cache_root=settings.hf_cache_root,
            concurrency=settings.asr_concurrency,
            prefer_cuda=settings.asr_device != "cpu",
        )
        self.states = state_store or StateStore(settings.work_root, settings.manifests_root)
        self.sample_sem = asyncio.Semaphore(settings.sample_concurrency)
        self._contract_sha256 = self._build_contract_fingerprint()

    async def __aenter__(self) -> "AnchorPipeline":
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._owns_t2v:
            await self.t2v.aclose()

    async def run_batch(self, batch: DatasetBatch, *, description: str | None = None) -> BatchOutcome:
        """Run every selected vid concurrently while preserving per-vid resume state."""
        await self._record_skipped(batch.skipped)
        tasks = [asyncio.create_task(self._guarded_sample(sample)) for sample in batch.ready]
        outcomes: list[SampleOutcome] = []
        skipped_count = len(batch.skipped)
        counts = {
            "accepted": 0,
            "discarded": 0,
            "skipped": skipped_count,
            "error": 0,
            "unknown": 0,
            "deferred": 0,
        }
        with tqdm(
            total=len(tasks) + skipped_count,
            desc=description or f"ANCHOR {batch.dataset.value}",
            dynamic_ncols=True,
            unit="video",
        ) as progress:
            if skipped_count:
                progress.update(skipped_count)
                progress.set_postfix(
                    accepted=0,
                    discarded=0,
                    skipped=skipped_count,
                    errors=0,
                    deferred=0,
                    submit_unknown=0,
                    audit_round="-",
                    refresh=True,
                )
            for future in asyncio.as_completed(tasks):
                outcome = await future
                outcomes.append(outcome)
                if outcome.status == RunStatus.ACCEPTED.value:
                    counts["accepted"] += 1
                elif outcome.status == RunStatus.DISCARDED_UNFAITHFUL.value:
                    counts["discarded"] += 1
                elif outcome.status == RunStatus.SUBMIT_UNKNOWN.value:
                    counts["unknown"] += 1
                elif outcome.status == RunStatus.DEFERRED_TIMEOUT.value:
                    counts["deferred"] += 1
                elif outcome.status not in {
                    RunStatus.SKIPPED_MISSING_FRAMES.value,
                    RunStatus.SKIPPED_FILTERED.value,
                }:
                    counts["error"] += 1
                progress.update(1)
                progress.set_postfix(
                    accepted=counts["accepted"],
                    discarded=counts["discarded"],
                    skipped=counts["skipped"],
                    errors=counts["error"],
                    deferred=counts["deferred"],
                    submit_unknown=counts["unknown"],
                    audit_round=outcome.audit_attempt,
                    refresh=True,
                )

        outcomes.sort(key=lambda item: item.vid)
        manifest = await self.states.arebuild_manifest(batch.dataset)
        skipped_count = len(batch.skipped)
        return BatchOutcome(
            total=len(outcomes) + skipped_count,
            accepted=sum(item.status == RunStatus.ACCEPTED.value for item in outcomes),
            discarded_unfaithful=sum(
                item.status == RunStatus.DISCARDED_UNFAITHFUL.value for item in outcomes
            ),
            skipped=skipped_count,
            deferred_timeout=sum(
                item.status == RunStatus.DEFERRED_TIMEOUT.value
                for item in outcomes
            ),
            retryable_error=sum(item.status == RunStatus.RETRYABLE_ERROR.value for item in outcomes),
            submit_unknown=sum(item.status == RunStatus.SUBMIT_UNKNOWN.value for item in outcomes),
            outcomes=tuple(outcomes),
            manifest_path=str(manifest),
        )

    async def _guarded_sample(self, sample: DatasetSample) -> SampleOutcome:
        async with self.sample_sem:
            try:
                with self.states.run_lease(sample.dataset, sample.vid):
                    return await self.run_sample(sample)
            except BlockingIOError as exc:
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    "already_running",
                    self._audit_attempt(sample),
                    error=self._safe_error(exc),
                )
            except AmbiguousSubmissionError as exc:
                error = self._safe_error(exc)
                await asyncio.to_thread(
                    self.states.mark_submit_unknown,
                    sample.dataset,
                    sample.vid,
                    last_error=error,
                )
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    RunStatus.SUBMIT_UNKNOWN.value,
                    self._audit_attempt(sample),
                    error=error,
                )
            except T2VTaskFailed as exc:
                error = self._safe_error(exc)
                await self.states.amark_terminal(
                    sample.dataset,
                    sample.vid,
                    RunStatus.FAILED_PERMANENT,
                    media_validated=False,
                    last_error=error,
                    audit_attempt=self._audit_attempt(sample),
                )
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    RunStatus.FAILED_PERMANENT.value,
                    self._audit_attempt(sample),
                    error=error,
                )
            except T2VSubmissionRejected as exc:
                error = self._safe_error(exc)
                await self.states.amark_terminal(
                    sample.dataset,
                    sample.vid,
                    RunStatus.FAILED_PERMANENT,
                    media_validated=False,
                    last_error=error,
                    audit_attempt=self._audit_attempt(sample),
                )
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    RunStatus.FAILED_PERMANENT.value,
                    self._audit_attempt(sample),
                    error=error,
                )
            except T2VPollTimeout as exc:
                error = self._safe_error(exc)
                await self.states.aupdate(
                    sample.dataset,
                    sample.vid,
                    status=RunStatus.DEFERRED_TIMEOUT,
                    last_error=error,
                )
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    RunStatus.DEFERRED_TIMEOUT.value,
                    self._audit_attempt(sample),
                    error=error,
                )
            except Exception as exc:
                error = self._safe_error(exc)
                state = await self.states.aread(sample.dataset, sample.vid)
                if state is not None and state.stage is RunStage.TERMINAL:
                    return SampleOutcome(
                        sample.dataset.value,
                        sample.vid,
                        "terminal_resume_error",
                        state.audit_attempt,
                        state.final_path,
                        error,
                    )
                retry_count = (state.retry_count if state else 0) + 1
                await self.states.aupdate(
                    sample.dataset,
                    sample.vid,
                    status=RunStatus.RETRYABLE_ERROR,
                    retry_count=retry_count,
                    last_error=error,
                )
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    RunStatus.RETRYABLE_ERROR.value,
                    self._audit_attempt(sample),
                    error=error,
                )

    async def run_sample(self, sample: DatasetSample) -> SampleOutcome:
        if sample.label != 0 or sample.annotation != "真":
            raise ValueError("Pipeline accepts only true-news label 0 samples")
        if not sample.frames_complete:
            existing = await self.states.aread(sample.dataset, sample.vid)
            if self._is_stronger_terminal(existing):
                assert existing is not None
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    existing.status.value,
                    existing.audit_attempt,
                    existing.final_path,
                    existing.last_error,
                )
            await self.states.astart_or_resume(sample.dataset, sample.vid)
            await self.states.amark_terminal(
                sample.dataset,
                sample.vid,
                RunStatus.SKIPPED_MISSING_FRAMES,
                last_error=f"missing frames: {sample.missing_frames}",
            )
            return SampleOutcome(
                sample.dataset.value,
                sample.vid,
                RunStatus.SKIPPED_MISSING_FRAMES.value,
                0,
            )

        fingerprint = await self._sample_fingerprint(sample)
        ratio, target_dimensions = self.media.infer_ratio(sample.frames[0])
        root = self.settings.work_root / sample.dataset.value / sample.vid
        final_metadata_path = root / "final.json"
        watermark_metadata_path = root / "watermark.json"
        action = self.states.resume_action(sample.dataset, sample.vid)
        if action is ResumeAction.INSPECT_SUBMISSION:
            raise AmbiguousSubmissionError("Existing submit_unknown state requires reconciliation")
        if action is ResumeAction.SKIP_TERMINAL:
            state = self.states.read(sample.dataset, sample.vid)
            assert state is not None
            if state.data_fingerprint and state.data_fingerprint != fingerprint:
                raise RuntimeError(
                    "Persisted source/prompt contract fingerprint changed; refusing to reuse terminal artifacts"
                )
            if not state.data_fingerprint:
                state = await self.states.aupdate(
                    sample.dataset,
                    sample.vid,
                    data_fingerprint=fingerprint,
                    config_summary=self.settings.safe_summary(),
                )
            if state.status is RunStatus.SKIPPED_MISSING_FRAMES and sample.frames_complete:
                action = ResumeAction.RESUME
            elif (
                state.status is RunStatus.FAILED_PERMANENT
                and self._sample_has_recoverable_seedance_480p_rejection(root)
            ):
                action = ResumeAction.RESUME
            elif state.status is RunStatus.ACCEPTED and state.final_path:
                final_path = Path(state.final_path)
                try:
                    final_metadata = await self._validate_accepted_final(
                        final_path=final_path,
                        metadata_path=final_metadata_path,
                        ratio=ratio,
                        target_dimensions=target_dimensions,
                    )
                except MediaValidationError:
                    action = ResumeAction.RESUME
                else:
                    watermarked_path = (
                        self.settings.watermarked_root
                        / sample.dataset.value
                        / f"{sample.vid}.mp4"
                    )
                    await self._ensure_watermark(
                        final_path=final_path,
                        final_sha256=str(final_metadata["final_sha256"]),
                        watermarked_path=watermarked_path,
                        metadata_path=watermark_metadata_path,
                        expected_duration=float(final_metadata["expected_duration"]),
                        ratio=ratio,
                        target_dimensions=target_dimensions,
                    )
                    await self.states.arecord_artifact(
                        sample.dataset, sample.vid, "watermarked_final", watermarked_path
                    )
                    await self.states.arecord_artifact(
                        sample.dataset, sample.vid, "final_metadata", final_metadata_path
                    )
                    await self.states.arecord_artifact(
                        sample.dataset,
                        sample.vid,
                        "watermark_metadata",
                        watermark_metadata_path,
                    )
                    return SampleOutcome(
                        sample.dataset.value,
                        sample.vid,
                        state.status.value,
                        state.audit_attempt,
                        state.final_path,
                        state.last_error,
                    )
            else:
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    state.status.value,
                    state.audit_attempt,
                    state.final_path,
                    state.last_error,
                )

        source_dir = root / "source"
        editor_dir = root / "editor"
        rounds_dir = root / "rounds"
        source_dir.mkdir(parents=True, exist_ok=True)
        editor_dir.mkdir(parents=True, exist_ok=True)
        rounds_dir.mkdir(parents=True, exist_ok=True)

        run_state = await self.states.astart_or_resume(
            sample.dataset,
            sample.vid,
            split=sample.split,
            label=sample.label,
            config_summary=self.settings.safe_summary(),
            data_fingerprint=fingerprint,
        )
        if run_state.data_fingerprint and run_state.data_fingerprint != fingerprint:
            raise RuntimeError(
                "Persisted source/prompt contract fingerprint changed; refusing to mix artifacts"
            )
        if not run_state.data_fingerprint:
            await self.states.aupdate(
                sample.dataset,
                sample.vid,
                data_fingerprint=fingerprint,
                config_summary=self.settings.safe_summary(),
            )
        language = detect_language(
            sample.title,
            sample.ocr,
            sample.transcript,
            dataset=sample.dataset.value,
        )
        source_path = source_dir / "input.json"
        if not source_path.exists():
            atomic_write_json(
                source_path,
                {
                    "dataset": sample.dataset.value,
                    "vid": sample.vid,
                    "split": sample.split,
                    "annotation": sample.annotation,
                    "label": sample.label,
                    "language": language,
                    "frames": [str(path) for path in sample.frames],
                    "title": sample.title,
                    "ocr": sample.ocr,
                    "source_asr": sample.transcript,
                },
            )
        await self.states.amark_stage(sample.dataset, sample.vid, RunStage.SOURCE)

        spec = GenerationSpec(
            aspect_ratio=ratio,
            t2v_model=self.settings.t2v_model,
            quality=self.settings.t2v_quality,
            native_resolution=self.settings.t2v_native_resolution.lower(),
            delivery_resolution=self.settings.t2v_delivery_resolution.lower(),
            shot_duration_seconds=float(self.settings.shot_duration),
            generate_audio=self.settings.generate_audio,
            provider_watermark=self.settings.provider_watermark,
        )
        anchor_path = editor_dir / "claim_anchor.json"
        anchor_inputs_path = editor_dir / "claim_anchor.inputs.json"
        anchor_fingerprint = sha256_json(
            {
                "dataset": sample.dataset.value,
                "vid": sample.vid,
                "language": language,
                "label": 0,
                "source_fingerprint": fingerprint,
            }
        )
        anchor: ClaimAnchor | None = None
        if anchor_path.exists() and anchor_inputs_path.exists():
            try:
                anchor_cache = read_json(anchor_inputs_path)
                if not isinstance(anchor_cache, dict):
                    raise ValueError("invalid ClaimAnchor input sidecar")
                if anchor_cache.get("fingerprint") != anchor_fingerprint:
                    raise ValueError("ClaimAnchor inputs changed")
                if anchor_cache.get("output_sha256") != sha256_file(anchor_path):
                    raise ValueError("ClaimAnchor output hash changed")
                anchor = ClaimAnchor.model_validate_json(
                    anchor_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError, json.JSONDecodeError, AttributeError):
                anchor = None
        if anchor is None:
            if self._tree_has_files(rounds_dir):
                raise RuntimeError(
                    "ClaimAnchor cache is missing or invalid while downstream round artifacts "
                    "exist; manual reconciliation required"
                )
            anchor_path.unlink(missing_ok=True)
            anchor_inputs_path.unlink(missing_ok=True)
            await self.states.amark_stage(sample.dataset, sample.vid, RunStage.EDITOR)
            anchor = await self.llm.create_claim_anchor(
                dataset=sample.dataset.value,
                vid=sample.vid,
                language=language,
                title=sample.title,
                ocr=sample.ocr,
                source_asr=sample.transcript,
                frame_paths=sample.frames,
                label=0,
            )
            self._write_model(anchor_path, anchor)
            atomic_write_json(
                anchor_inputs_path,
                {
                    "fingerprint": anchor_fingerprint,
                    "output_sha256": sha256_file(anchor_path),
                },
            )
        await self.states.arecord_artifact(sample.dataset, sample.vid, "claim_anchor", anchor_path)
        await self.states.arecord_artifact(
            sample.dataset, sample.vid, "claim_anchor_inputs", anchor_inputs_path
        )

        previous_plan: ProducerOutput | None = None
        previous_audit: AuditReport | None = None
        previous_round_dir: Path | None = None
        for attempt in range(1, self.settings.max_audit_attempts + 1):
            round_dir = rounds_dir / f"{attempt:02d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            producer_path = round_dir / "producer.json"
            producer_inputs_path = round_dir / "producer.inputs.json"
            audit_path = round_dir / "audit.json"
            audit_inputs_path = round_dir / "audit.inputs.json"
            assembled_path = round_dir / "assembled.mp4"
            assembled_inputs_path = round_dir / "assembled.inputs.json"
            if self._later_round_exists(
                rounds_dir, attempt, self.settings.max_audit_attempts
            ) and (not audit_path.exists() or not audit_inputs_path.exists()):
                raise RuntimeError(
                    f"Audit cache for round {attempt:02d} is missing after a later repair "
                    "round was created; manual reconciliation required"
                )
            failed_ids: tuple[str, ...] = ()
            if attempt > 1:
                assert previous_plan is not None and previous_audit is not None
                failed_ids = self._repair_shot_ids(previous_plan, previous_audit)

            producer_dependencies: dict[str, Any] = {
                "mode": "initial" if attempt == 1 else "revision",
                "claim_anchor": anchor.model_dump(mode="json"),
                "language": language,
                "generation_spec": spec.model_dump(mode="json"),
            }
            if attempt > 1:
                assert previous_plan is not None and previous_audit is not None
                producer_dependencies.update(
                    {
                        "previous_producer": previous_plan.model_dump(mode="json"),
                        "previous_audit": previous_audit.model_dump(mode="json"),
                        "failed_shot_ids": list(failed_ids),
                    }
                )
            producer_fingerprint = sha256_json(producer_dependencies)
            plan: ProducerOutput | None = None
            if producer_path.exists() and producer_inputs_path.exists():
                try:
                    producer_cache = read_json(producer_inputs_path)
                    if not isinstance(producer_cache, dict):
                        raise ValueError("invalid Producer input sidecar")
                    if producer_cache.get("fingerprint") != producer_fingerprint:
                        raise ValueError("Producer inputs changed")
                    if producer_cache.get("output_sha256") != sha256_file(producer_path):
                        raise ValueError("Producer output hash changed")
                    candidate_plan = ProducerOutput.model_validate_json(
                        producer_path.read_text(encoding="utf-8")
                    )
                    plan = validate_producer_against_anchor(candidate_plan, anchor)
                    if attempt > 1:
                        assert previous_plan is not None
                        plan = validate_revision_output(plan, previous_plan, failed_ids)
                except (OSError, ValueError, json.JSONDecodeError, AttributeError):
                    plan = None
            if plan is None:
                if self._later_round_exists(
                    rounds_dir, attempt, self.settings.max_audit_attempts
                ) or self._round_has_derived_artifacts(
                    round_dir, excluded=(producer_path, producer_inputs_path)
                ):
                    raise RuntimeError(
                        f"Producer cache for round {attempt:02d} is missing or invalid while "
                        "dependent artifacts exist; manual reconciliation required"
                    )
                producer_path.unlink(missing_ok=True)
                producer_inputs_path.unlink(missing_ok=True)
                await self.states.amark_stage(
                    sample.dataset,
                    sample.vid,
                    RunStage.PRODUCER,
                    audit_attempt=attempt,
                )
                if attempt == 1:
                    plan = await self.llm.produce_initial(
                        anchor=anchor,
                        language=language,
                        generation_spec=spec,
                    )
                else:
                    assert previous_plan is not None and previous_audit is not None
                    plan = await self.llm.revise_production(
                        anchor=anchor,
                        language=language,
                        generation_spec=spec,
                        previous=previous_plan,
                        audit=previous_audit,
                        failed_shot_ids=failed_ids,
                    )
                plan = validate_producer_against_anchor(plan, anchor)
                if attempt > 1:
                    assert previous_plan is not None
                    plan = validate_revision_output(plan, previous_plan, failed_ids)
                self._write_model(producer_path, plan)
                atomic_write_json(
                    producer_inputs_path,
                    {
                        "fingerprint": producer_fingerprint,
                        "output_sha256": sha256_file(producer_path),
                    },
                )

            await self.states.amark_stage(
                sample.dataset,
                sample.vid,
                RunStage.GENERATION,
                audit_attempt=attempt,
            )
            previous_by_id = (
                {item.shot_id: item for item in previous_plan.shots} if previous_plan else {}
            )
            shot_tasks = [
                asyncio.create_task(
                    self._render_shot(
                        sample=sample,
                        attempt=attempt,
                        shot=shot,
                        ratio=ratio,
                        target_dimensions=target_dimensions,
                        round_dir=round_dir,
                        reuse_from=(
                            previous_round_dir
                            if attempt > 1
                            and shot.shot_id not in failed_ids
                            and previous_by_id.get(shot.shot_id) == shot
                            else None
                        ),
                    )
                )
                for shot in plan.shots
            ]
            shot_results = await _gather_shots_fail_fast_on_timeout(shot_tasks)
            shot_errors = [item for item in shot_results if isinstance(item, BaseException)]
            if shot_errors:
                # Waiting for all siblings lets already-submitted task IDs settle
                # and prevents a late state update from overwriting submit_unknown.
                ambiguous = next(
                    (item for item in shot_errors if isinstance(item, AmbiguousSubmissionError)),
                    None,
                )
                if ambiguous is not None:
                    raise ambiguous
                raise shot_errors[0]
            rendered = [item for item in shot_results if isinstance(item, RenderedShot)]
            if len(rendered) != len(plan.shots):
                raise RuntimeError("Shot rendering returned an invalid result set")

            await self.states.amark_stage(
                sample.dataset,
                sample.vid,
                RunStage.POSTPROCESS,
                audit_attempt=attempt,
            )
            assembly_inputs = [
                {"shot_id": item.shot_id, "video_sha256": item.video_sha256}
                for item in rendered
            ]
            assembly_fingerprint = sha256_json(assembly_inputs)
            assembled_valid = False
            if assembled_path.exists() and assembled_inputs_path.exists():
                try:
                    assembled_cache = read_json(assembled_inputs_path)
                    if not isinstance(assembled_cache, dict):
                        raise MediaValidationError("Invalid assembly input sidecar")
                    cached_inputs = assembled_cache.get("shots")
                    if (
                        cached_inputs != assembly_inputs
                        or sha256_json(cached_inputs) != assembly_fingerprint
                        or assembled_cache.get("fingerprint") != assembly_fingerprint
                    ):
                        raise MediaValidationError("Assembly inputs changed")
                    assembled_sha256 = await asyncio.to_thread(
                        sha256_file, assembled_path
                    )
                    if assembled_cache.get("assembled_sha256") != assembled_sha256:
                        raise MediaValidationError("Assembled output hash changed")
                    await self.media.validate_video(
                        assembled_path,
                        require_audio=True,
                        expected_duration=4.0 * len(rendered),
                        duration_tolerance=max(0.8, len(rendered) * 0.15),
                        require_480p=True,
                        expected_ratio=ratio,
                        expected_dimensions=target_dimensions,
                        decode=True,
                    )
                    assembled_valid = True
                except (MediaValidationError, OSError, ValueError, TypeError, json.JSONDecodeError, AttributeError):
                    assembled_path.unlink(missing_ok=True)
                    assembled_inputs_path.unlink(missing_ok=True)
            if not assembled_valid:
                await self.media.assemble(
                    [item.video_path for item in rendered],
                    assembled_path,
                    list_path=round_dir / "concat.txt",
                )
                assembled_sha256 = await asyncio.to_thread(sha256_file, assembled_path)
                atomic_write_json(
                    assembled_inputs_path,
                    {
                        "fingerprint": assembly_fingerprint,
                        "shots": assembly_inputs,
                        "assembled_sha256": assembled_sha256,
                    },
                )
            expected_duration = 4.0 * len(rendered)
            await self.media.validate_video(
                assembled_path,
                require_audio=True,
                expected_duration=expected_duration,
                duration_tolerance=max(0.8, len(rendered) * 0.15),
                require_480p=True,
                expected_ratio=ratio,
                expected_dimensions=target_dimensions,
                decode=True,
                report_path=round_dir / "assembled.media.json",
            )

            audit_fingerprint = sha256_json(
                {
                    "claim_anchor": anchor.model_dump(mode="json"),
                    "shots": [
                        {
                            "shot_id": item.shot_id,
                            "video_sha256": item.video_sha256,
                            "actual_asr": (
                                item.transcript.to_dict()
                                if isinstance(item.transcript, ShotTranscript)
                                else item.transcript
                            ),
                            "subtitles": [cue.__dict__ for cue in item.subtitles],
                        }
                        for item in rendered
                    ],
                }
            )
            audit: AuditReport | None = None
            if audit_path.exists() and audit_inputs_path.exists():
                try:
                    audit_cache = read_json(audit_inputs_path)
                    if not isinstance(audit_cache, dict):
                        raise ValueError("invalid Auditor input sidecar")
                    if audit_cache.get("fingerprint") != audit_fingerprint:
                        raise ValueError("Auditor inputs changed")
                    if audit_cache.get("output_sha256") != sha256_file(audit_path):
                        raise ValueError("Auditor output hash changed")
                    candidate_audit = AuditReport.model_validate_json(
                        audit_path.read_text(encoding="utf-8")
                    )
                    audit = validate_audit_against_anchor(candidate_audit, anchor)
                    if recompute_audit_decision(audit) != audit.decision:
                        raise ValueError(
                            "Auditor decision failed local deterministic recomputation"
                        )
                except (OSError, ValueError, json.JSONDecodeError, AttributeError):
                    audit = None
            if audit is None:
                if self._later_round_exists(
                    rounds_dir, attempt, self.settings.max_audit_attempts
                ):
                    raise RuntimeError(
                        f"Audit cache for round {attempt:02d} cannot be reused verbatim "
                        "after a later repair round was created; manual reconciliation required"
                    )
                audit_path.unlink(missing_ok=True)
                audit_inputs_path.unlink(missing_ok=True)
                await self.states.amark_stage(
                    sample.dataset,
                    sample.vid,
                    RunStage.AUDITOR,
                    audit_attempt=attempt,
                )
                evidence = [self._audit_evidence(item) for item in rendered]
                audit = await self.llm.audit(anchor=anchor, language=language, shots=evidence)
                audit = validate_audit_against_anchor(audit, anchor)
                if recompute_audit_decision(audit) != audit.decision:
                    raise ValueError("Auditor decision failed local deterministic recomputation")
                self._write_model(audit_path, audit)
                atomic_write_json(
                    audit_inputs_path,
                    {
                        "fingerprint": audit_fingerprint,
                        "output_sha256": sha256_file(audit_path),
                    },
                )

            if audit.decision == "faithful":
                final_path = self.settings.final_root(sample.dataset.value) / f"{sample.vid}.mp4"
                watermarked_path = (
                    self.settings.watermarked_root / sample.dataset.value / f"{sample.vid}.mp4"
                )
                await self._finalize(
                    assembled=assembled_path,
                    assembled_inputs_path=assembled_inputs_path,
                    assembly_fingerprint=assembly_fingerprint,
                    final_path=final_path,
                    final_metadata_path=final_metadata_path,
                    watermarked_path=watermarked_path,
                    watermark_metadata_path=watermark_metadata_path,
                    expected_duration=expected_duration,
                    ratio=ratio,
                    target_dimensions=target_dimensions,
                )
                await self.states.arecord_artifact(
                    sample.dataset, sample.vid, "watermarked_final", watermarked_path
                )
                await self.states.arecord_artifact(
                    sample.dataset, sample.vid, "final_metadata", final_metadata_path
                )
                await self.states.arecord_artifact(
                    sample.dataset,
                    sample.vid,
                    "watermark_metadata",
                    watermark_metadata_path,
                )
                await self.states.amark_terminal(
                    sample.dataset,
                    sample.vid,
                    RunStatus.ACCEPTED,
                    final_path=final_path,
                    media_validated=True,
                    audit_attempt=attempt,
                )
                return SampleOutcome(
                    sample.dataset.value,
                    sample.vid,
                    RunStatus.ACCEPTED.value,
                    attempt,
                    str(final_path),
                )

            previous_plan = plan
            previous_audit = audit
            previous_round_dir = round_dir

        await self.states.amark_terminal(
            sample.dataset,
            sample.vid,
            RunStatus.DISCARDED_UNFAITHFUL,
            media_validated=False,
            last_error="maximum generation-audit attempts reached",
            audit_attempt=self.settings.max_audit_attempts,
        )
        return SampleOutcome(
            sample.dataset.value,
            sample.vid,
            RunStatus.DISCARDED_UNFAITHFUL.value,
            self.settings.max_audit_attempts,
        )

    async def _render_shot(
        self,
        *,
        sample: DatasetSample,
        attempt: int,
        shot: ShotPlan,
        ratio: str,
        target_dimensions: tuple[int, int],
        round_dir: Path,
        reuse_from: Path | None,
    ) -> RenderedShot:
        shot_dir = round_dir / "shots" / shot.shot_id
        shot_dir.mkdir(parents=True, exist_ok=True)
        video_path = shot_dir / "video.mp4"
        asr_path = shot_dir / "asr.json"
        frames_dir = round_dir / "audit_frames" / shot.shot_id
        mapping_path = frames_dir / "mapping.json"
        subtitles = tuple(
            SubtitleCue(
                text=item.text,
                start_seconds=item.start_seconds,
                end_seconds=item.end_seconds,
                covered_fact_ids=tuple(
                    anchor_id for anchor_id in item.anchor_item_ids if anchor_id.startswith("F")
                ),
            )
            for item in shot.exact_subtitles
        )

        if video_path.exists():
            try:
                await self.media.validate_video(
                    video_path,
                    require_audio=True,
                    expected_duration=4.0,
                    require_480p=True,
                    expected_ratio=ratio,
                    expected_dimensions=target_dimensions,
                    decode=True,
                )
            except MediaValidationError:
                video_path.unlink(missing_ok=True)
                asr_path.unlink(missing_ok=True)
                if frames_dir.exists():
                    await asyncio.to_thread(shutil.rmtree, frames_dir)

        if reuse_from is not None and not video_path.exists():
            previous_shot = reuse_from / "shots" / shot.shot_id
            previous_video = previous_shot / "video.mp4"
            previous_asr = previous_shot / "asr.json"
            await self.media.validate_video(
                previous_video,
                require_audio=True,
                expected_duration=4.0,
                require_480p=True,
                expected_ratio=ratio,
                expected_dimensions=target_dimensions,
                decode=True,
            )
            await asyncio.to_thread(self._hardlink_or_copy, previous_video, video_path)
            if previous_asr.exists():
                await asyncio.to_thread(self._hardlink_or_copy, previous_asr, asr_path)
            atomic_write_json(
                shot_dir / "reused_from.json",
                {"round": reuse_from.name, "shot_id": shot.shot_id, "path": str(previous_video)},
            )

        if not video_path.exists():
            raw_path = shot_dir / "raw.mp4"
            if raw_path.exists():
                try:
                    await self.media.validate_video(
                        raw_path,
                        require_audio=False,
                        expected_duration=4.0,
                        expected_short_edge=self._raw_expected_short_edge(),
                        expected_ratio=ratio,
                        decode=True,
                    )
                except MediaValidationError:
                    raw_path.unlink(missing_ok=True)
            if not raw_path.exists():
                await self._acquire_raw_shot(
                    sample=sample,
                    attempt=attempt,
                    shot=shot,
                    ratio=ratio,
                    shot_dir=shot_dir,
                    raw_path=raw_path,
                )
            try:
                await self.media.validate_video(
                    raw_path,
                    require_audio=False,
                    expected_duration=4.0,
                    expected_short_edge=self._raw_expected_short_edge(),
                    expected_ratio=ratio,
                    decode=True,
                    report_path=shot_dir / "raw.media.json",
                )
            except MediaValidationError:
                raw_path.unlink(missing_ok=True)
                raise
            await self.media.burn_subtitles(
                raw_path,
                video_path,
                subtitles,
                ass_path=shot_dir / "subtitles.ass",
                target_dimensions=target_dimensions,
            )

        await self.media.validate_video(
            video_path,
            require_audio=True,
            expected_duration=4.0,
            require_480p=True,
            expected_ratio=ratio,
            expected_dimensions=target_dimensions,
            decode=True,
            report_path=shot_dir / "video.media.json",
        )
        video_sha256 = await asyncio.to_thread(sha256_file, video_path)
        transcript = await self._transcribe_observed_audio(
            video_path=video_path,
            asr_path=asr_path,
            video_sha256=video_sha256,
        )

        if mapping_path.exists() and all(
            (frames_dir / f"{shot.shot_id}_{position}.jpg").exists()
            for position in ("START", "MIDDLE", "END")
        ):
            try:
                mapping = read_json(mapping_path)
                if (
                    not isinstance(mapping, dict)
                    or mapping.get("source_video_sha256") != video_sha256
                ):
                    raise ValueError("frame mapping belongs to another video")
                rows = mapping.get("frames")
                if not isinstance(rows, list):
                    raise ValueError("invalid frame mapping")
                frames_list = [
                    AuditFrame(
                        frame_id=row["frame_id"],
                        shot_id=row["shot_id"],
                        position=row["position"],
                        timestamp_seconds=float(row["timestamp_seconds"]),
                        path=Path(row["path"]),
                    )
                    for row in rows
                ]
                if [frame.position for frame in frames_list] != ["START", "MIDDLE", "END"]:
                    raise ValueError("invalid frame mapping order")
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                if frames_dir.exists():
                    await asyncio.to_thread(shutil.rmtree, frames_dir)
                frames_list = await self.media.sample_audit_frames(
                    video_path,
                    shot.shot_id,
                    frames_dir,
                    mapping_path=mapping_path,
                )
        else:
            frames_list = await self.media.sample_audit_frames(
                video_path,
                shot.shot_id,
                frames_dir,
                mapping_path=mapping_path,
            )
        if len(frames_list) != 3:
            raise MediaValidationError(f"Expected exactly 3 audit frames for {shot.shot_id}")
        return RenderedShot(
            shot_id=shot.shot_id,
            video_path=video_path,
            transcript=transcript,
            frames=(frames_list[0], frames_list[1], frames_list[2]),
            subtitles=subtitles,
            video_sha256=video_sha256,
        )

    async def _acquire_raw_shot(
        self,
        *,
        sample: DatasetSample,
        attempt: int,
        shot: ShotPlan,
        ratio: str,
        shot_dir: Path,
        raw_path: Path,
    ) -> None:
        """Resume a provider task or make at most one new task after a terminal failure."""
        last_failure: Exception | None = None
        for generation_try in (1, 2):
            suffix = "" if generation_try == 1 else f".retry_{generation_try:02d}"
            task_path = shot_dir / f"task{suffix}.json"
            request_path = shot_dir / f"request{suffix}.json"
            if task_path.exists():
                record = read_json(task_path)
                status = str(record.get("status", "")).lower()
                if (
                    status in FAILURE_STATES
                    or (
                        status == "invalid_media"
                        and not self._is_recoverable_seedance_480p_rejection(record)
                    )
                ):
                    last_failure = T2VTaskFailed(
                        f"Existing provider generation try {generation_try} ended as {status}"
                    )
                    continue
            task_id = await self.t2v.submit(
                prompt=self._generation_prompt(shot),
                ratio=ratio,
                request_path=request_path,
                task_path=task_path,
            )
            await self.states.arecord_task(
                sample.dataset,
                sample.vid,
                f"round_{attempt:02d}_{shot.shot_id}_try_{generation_try}",
                task_id,
            )
            try:
                result = await self.t2v.poll(task_id, task_path=task_path)
            except T2VTaskFailed as exc:
                last_failure = exc
                continue
            await self.t2v.download(
                result.video_url,
                raw_path,
                attempts=self.settings.max_network_attempts,
            )
            try:
                await self.media.validate_video(
                    raw_path,
                    require_audio=False,
                    expected_duration=4.0,
                    expected_short_edge=self._raw_expected_short_edge(),
                    expected_ratio=ratio,
                    decode=True,
                )
            except MediaValidationError as exc:
                raw_path.unlink(missing_ok=True)
                task_record = read_json(task_path)
                task_record.update(
                    status="invalid_media",
                    media_error=self._safe_error(exc),
                    updated_at=utc_now(),
                )
                atomic_write_json(task_path, task_record, mode=0o600)
                last_failure = T2VTaskFailed(
                    f"Provider generation try {generation_try} returned invalid media"
                )
                continue
            return
        if last_failure is not None:
            raise last_failure
        raise RuntimeError("Kling raw-shot acquisition exhausted without a result")

    def _audit_evidence(self, rendered: RenderedShot) -> AuditShotEvidence:
        if isinstance(rendered.transcript, ShotTranscript):
            actual_asr = rendered.transcript.text or None
        else:
            actual_asr = str(rendered.transcript.get("text") or "").strip() or None
        return AuditShotEvidence(
            shot_id=rendered.shot_id,
            frames=[
                AuditFrameEvidence(
                    position=frame.position,
                    timestamp_seconds=frame.timestamp_seconds,
                    image_path=frame.path,
                )
                for frame in rendered.frames
            ],
            actual_asr=actual_asr,
            rendered_subtitles=[
                RenderedSubtitleEvidence(
                    text=cue.text,
                    start_seconds=cue.start_seconds,
                    end_seconds=cue.end_seconds,
                )
                for cue in rendered.subtitles
            ],
        )

    @staticmethod
    def _repair_shot_ids(plan: ProducerOutput, audit: AuditReport) -> tuple[str, ...]:
        """Use observed failures first, then privately map omissions through R_P coverage."""
        targets = set(audit.failed_shot_ids)
        omitted_anchor_ids: set[str] = set()
        omitted_anchor_ids.update(
            item.fact_id for item in audit.fact_checks if item.status == "omitted"
        )
        omitted_anchor_ids.update(
            item.relation_id for item in audit.relation_checks if item.status == "omitted"
        )
        omitted_anchor_ids.update(
            item.uncertainty_id
            for item in audit.uncertainty_checks
            if item.status == "omitted"
        )
        for check in plan.planning_record.coverage_checks:
            if check.anchor_item_id in omitted_anchor_ids:
                targets.update(check.planned_shot_ids)
        valid_order = [shot.shot_id for shot in plan.shots]
        if not targets:
            raise ValueError("Unfaithful audit has no valid localized or omission-mapped shots")
        return tuple(shot_id for shot_id in valid_order if shot_id in targets)

    @staticmethod
    def _later_round_exists(rounds_dir: Path, attempt: int, maximum: int) -> bool:
        return any(
            (rounds_dir / f"{later:02d}").exists()
            for later in range(attempt + 1, maximum + 1)
        )

    @staticmethod
    def _tree_has_files(root: Path) -> bool:
        return root.exists() and any(path.is_file() for path in root.rglob("*"))

    @staticmethod
    def _round_has_derived_artifacts(
        round_dir: Path, *, excluded: Sequence[Path]
    ) -> bool:
        ignored = set(excluded)
        return any(
            path.is_file() and path not in ignored for path in round_dir.rglob("*")
        )

    @staticmethod
    def _is_stronger_terminal(state: Any | None) -> bool:
        return bool(
            state is not None
            and state.terminal
            and state.status
            not in {
                RunStatus.SKIPPED_MISSING_FRAMES,
                RunStatus.SKIPPED_FILTERED,
            }
        )

    async def _validate_accepted_final(
        self,
        *,
        final_path: Path,
        metadata_path: Path,
        ratio: str,
        target_dimensions: tuple[int, int],
    ) -> dict[str, Any]:
        try:
            metadata = read_json(metadata_path)
            if not isinstance(metadata, dict) or metadata.get("version") != 2:
                raise ValueError("invalid final metadata version")
            if metadata.get("pipeline_contract_sha256") != self._contract_sha256:
                raise ValueError("final belongs to another pipeline contract")
            if metadata.get("provider_generate_audio") is not False:
                raise ValueError("final audio request policy changed")
            if metadata.get("audio_handling") != "preserve-if-returned-else-silence":
                raise ValueError("final audio normalization policy changed")
            if Path(metadata["final_path"]) != final_path:
                raise ValueError("final metadata path does not match state")
            if metadata.get("ratio") != ratio:
                raise ValueError("final aspect ratio changed")
            dimensions = tuple(int(item) for item in metadata["target_dimensions"])
            if dimensions != target_dimensions:
                raise ValueError("final dimensions changed")
            expected_duration = float(metadata["expected_duration"])
            if expected_duration not in {4.0 * count for count in range(2, 7)}:
                raise ValueError("invalid final duration")

            final_sha256 = str(metadata["final_sha256"])
            actual_final_sha256 = await asyncio.to_thread(sha256_file, final_path)
            if actual_final_sha256 != final_sha256:
                raise ValueError("final output hash changed")

            assembled_path = Path(metadata["assembled_path"])
            assembled_inputs_path = Path(metadata["assembled_inputs_path"])
            assembly_fingerprint = str(metadata["assembled_fingerprint"])
            assembled_sha256 = str(metadata["assembled_sha256"])
            actual_assembled_sha256 = await asyncio.to_thread(
                sha256_file, assembled_path
            )
            if actual_assembled_sha256 != assembled_sha256:
                raise ValueError("assembled output hash changed")
            if assembled_sha256 != final_sha256:
                raise ValueError("final output is not the recorded assembly")

            assembled_inputs = read_json(assembled_inputs_path)
            if not isinstance(assembled_inputs, dict):
                raise ValueError("invalid assembly input sidecar")
            shots = assembled_inputs.get("shots")
            if not isinstance(shots, list) or not 2 <= len(shots) <= 6:
                raise ValueError("invalid assembly shot list")
            if (
                sha256_json(shots) != assembly_fingerprint
                or assembled_inputs.get("fingerprint") != assembly_fingerprint
                or assembled_inputs.get("assembled_sha256") != assembled_sha256
                or expected_duration != 4.0 * len(shots)
            ):
                raise ValueError("assembly provenance does not match final metadata")
        except MediaValidationError:
            raise
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise MediaValidationError(
                "Accepted final provenance is missing or inconsistent"
            ) from exc

        await self.media.validate_video(
            final_path,
            require_audio=True,
            expected_duration=expected_duration,
            duration_tolerance=1.0,
            require_480p=True,
            expected_ratio=ratio,
            expected_dimensions=target_dimensions,
            decode=True,
        )
        return metadata

    async def _ensure_watermark(
        self,
        *,
        final_path: Path,
        final_sha256: str,
        watermarked_path: Path,
        metadata_path: Path,
        expected_duration: float,
        ratio: str,
        target_dimensions: tuple[int, int],
    ) -> None:
        actual_final_sha256 = await asyncio.to_thread(sha256_file, final_path)
        if actual_final_sha256 != final_sha256:
            raise MediaValidationError("Final output changed before watermarking")

        watermark_valid = False
        if watermarked_path.exists() and metadata_path.exists():
            try:
                metadata = read_json(metadata_path)
                if not isinstance(metadata, dict) or metadata.get("version") != 1:
                    raise ValueError("invalid watermark metadata version")
                if Path(metadata["watermarked_path"]) != watermarked_path:
                    raise ValueError("watermark metadata path changed")
                if metadata.get("source_final_sha256") != final_sha256:
                    raise ValueError("watermark belongs to another final output")
                if float(metadata["expected_duration"]) != expected_duration:
                    raise ValueError("watermark duration provenance changed")
                if metadata.get("ratio") != ratio:
                    raise ValueError("watermark aspect ratio provenance changed")
                dimensions = tuple(
                    int(item) for item in metadata["target_dimensions"]
                )
                if dimensions != target_dimensions:
                    raise ValueError("watermark dimensions provenance changed")
                watermarked_sha256 = await asyncio.to_thread(
                    sha256_file, watermarked_path
                )
                if metadata.get("watermarked_sha256") != watermarked_sha256:
                    raise ValueError("watermarked output hash changed")
                await self.media.validate_video(
                    watermarked_path,
                    require_audio=True,
                    expected_duration=expected_duration,
                    duration_tolerance=1.0,
                    require_480p=True,
                    expected_ratio=ratio,
                    expected_dimensions=target_dimensions,
                    decode=True,
                )
                watermark_valid = True
            except (
                MediaValidationError,
                OSError,
                ValueError,
                TypeError,
                KeyError,
                json.JSONDecodeError,
            ):
                watermark_valid = False
        if watermark_valid:
            return

        watermarked_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        await self.media.add_watermark(final_path, watermarked_path)
        await self.media.validate_video(
            watermarked_path,
            require_audio=True,
            expected_duration=expected_duration,
            duration_tolerance=1.0,
            require_480p=True,
            expected_ratio=ratio,
            expected_dimensions=target_dimensions,
            decode=True,
        )
        watermarked_sha256 = await asyncio.to_thread(sha256_file, watermarked_path)
        atomic_write_json(
            metadata_path,
            {
                "version": 1,
                "watermarked_path": str(watermarked_path),
                "watermarked_sha256": watermarked_sha256,
                "source_final_sha256": final_sha256,
                "expected_duration": expected_duration,
                "ratio": ratio,
                "target_dimensions": list(target_dimensions),
            },
        )

    async def _finalize(
        self,
        *,
        assembled: Path,
        assembled_inputs_path: Path,
        assembly_fingerprint: str,
        final_path: Path,
        final_metadata_path: Path,
        watermarked_path: Path,
        watermark_metadata_path: Path,
        expected_duration: float,
        ratio: str,
        target_dimensions: tuple[int, int],
    ) -> None:
        try:
            assembled_inputs = read_json(assembled_inputs_path)
            if not isinstance(assembled_inputs, dict):
                raise ValueError("invalid assembly input sidecar")
            shots = assembled_inputs.get("shots")
            if (
                not isinstance(shots, list)
                or sha256_json(shots) != assembly_fingerprint
                or assembled_inputs.get("fingerprint") != assembly_fingerprint
                or expected_duration != 4.0 * len(shots)
            ):
                raise ValueError("assembly provenance changed before finalization")
            assembled_sha256 = await asyncio.to_thread(sha256_file, assembled)
            if assembled_inputs.get("assembled_sha256") != assembled_sha256:
                raise ValueError("assembled output hash changed before finalization")
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise MediaValidationError(
                "Assembly provenance is missing or inconsistent"
            ) from exc

        await asyncio.to_thread(self._copy_atomic, assembled, final_path)
        await self.media.validate_video(
            final_path,
            require_audio=True,
            expected_duration=expected_duration,
            duration_tolerance=1.0,
            require_480p=True,
            expected_ratio=ratio,
            expected_dimensions=target_dimensions,
            decode=True,
        )
        final_sha256 = await asyncio.to_thread(sha256_file, final_path)
        if final_sha256 != assembled_sha256:
            raise MediaValidationError("Final output differs from its recorded assembly")
        atomic_write_json(
            final_metadata_path,
            {
                "version": 2,
                "pipeline_contract_sha256": self._contract_sha256,
                "provider_generate_audio": False,
                "audio_handling": "preserve-if-returned-else-silence",
                "final_path": str(final_path),
                "final_sha256": final_sha256,
                "expected_duration": expected_duration,
                "ratio": ratio,
                "target_dimensions": list(target_dimensions),
                "assembled_path": str(assembled),
                "assembled_sha256": assembled_sha256,
                "assembled_fingerprint": assembly_fingerprint,
                "assembled_inputs_path": str(assembled_inputs_path),
            },
        )
        await self._ensure_watermark(
            final_path=final_path,
            final_sha256=final_sha256,
            watermarked_path=watermarked_path,
            metadata_path=watermark_metadata_path,
            expected_duration=expected_duration,
            ratio=ratio,
            target_dimensions=target_dimensions,
        )

    async def _record_skipped(self, skipped: Sequence[SkippedSample]) -> None:
        for item in skipped:
            try:
                with self.states.run_lease(item.dataset, item.vid):
                    existing = await self.states.aread(item.dataset, item.vid)
                    if self._is_stronger_terminal(existing):
                        continue
                    await self.states.astart_or_resume(
                        item.dataset, item.vid, split=item.split
                    )
                    status = (
                        RunStatus.SKIPPED_MISSING_FRAMES
                        if item.status == "skipped_missing_frames"
                        else RunStatus.SKIPPED_FILTERED
                    )
                    await self.states.amark_terminal(
                        item.dataset,
                        item.vid,
                        status,
                        last_error=item.reason,
                    )
            except BlockingIOError:
                continue

    def _audit_attempt(self, sample: DatasetSample) -> int:
        state = self.states.read(sample.dataset, sample.vid)
        return state.audit_attempt if state else 0

    @staticmethod
    def _generation_prompt(shot: ShotPlan) -> str:
        negative = "; ".join(shot.negative_constraints)
        return (
            f"{shot.t2v_prompt.strip()}\n"
            "Audio generation is disabled. Do not request speech, dialogue, narration, music, "
            "or ambient sound.\n"
            f"Avoid: {negative}\n"
            "One continuous shot lasting exactly four seconds. Do not render captions, labels, "
            "logos, timestamps, or watermarks; deterministic subtitles are added later."
        )

    def _raw_expected_short_edge(self) -> int:
        native_resolution = self.settings.t2v_native_resolution.strip().lower()
        expected_by_provider = {
            SEEDANCE_PROVIDER: ("480p", 480),
            KLING_PROVIDER: ("720p", 720),
        }
        try:
            expected_resolution, short_edge = expected_by_provider[
                self.settings.t2v_provider
            ]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported T2V provider: {self.settings.t2v_provider}"
            ) from exc
        if native_resolution != expected_resolution:
            raise ValueError(
                f"T2V native resolution {native_resolution!r} does not match "
                f"{self.settings.t2v_provider} contract {expected_resolution!r}"
            )
        return short_edge

    def _is_recoverable_seedance_480p_rejection(
        self, task_record: dict[str, Any]
    ) -> bool:
        if (
            self.settings.t2v_provider != SEEDANCE_PROVIDER
            or self.settings.t2v_native_resolution.strip().lower() != "480p"
            or str(task_record.get("status", "")).lower() != "invalid_media"
            or not task_record.get("task_id")
        ):
            return False
        last_query = task_record.get("last_query")
        if (
            not isinstance(last_query, dict)
            or str(last_query.get("status", "")).lower() != "succeeded"
            or not isinstance(last_query.get("content"), dict)
            or not last_query["content"].get("video_url")
        ):
            return False
        media_error = str(task_record.get("media_error") or "")
        if (
            "Video is not 720p-class (864x496):" in media_error
            or "Video is not 720p-class (496x864):" in media_error
        ):
            return True
        match = re.search(
            r"Video is not 480p-class \((\d+)x(\d+)\):", media_error
        )
        if match is None:
            return False
        width, height = (int(value) for value in match.groups())
        return min(width, height) >= 480 - 32

    def _sample_has_recoverable_seedance_480p_rejection(
        self, sample_root: Path
    ) -> bool:
        for task_path in sample_root.glob("rounds/*/shots/*/task*.json"):
            try:
                task_record = read_json(task_path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if (
                isinstance(task_record, dict)
                and self._is_recoverable_seedance_480p_rejection(task_record)
            ):
                return True
        return False

    async def _transcribe_observed_audio(
        self,
        *,
        video_path: Path,
        asr_path: Path,
        video_sha256: str,
    ) -> dict[str, Any]:
        """Transcribe only audible provider output while keeping silence valid."""

        try:
            should_transcribe = await self.media.has_non_silent_audio(video_path)
            audio_activity = "non_silent" if should_transcribe else "silent_or_absent"
        except MediaValidationError:
            # Detection failure is not proof of silence. Conservatively run ASR;
            # a local ASR failure remains retryable without resubmitting T2V.
            should_transcribe = True
            audio_activity = "detection_error_asr_fallback"

        cached: dict[str, Any] | None = None
        if asr_path.exists():
            try:
                candidate = read_json(asr_path)
                if not isinstance(candidate, dict):
                    raise ValueError("invalid ASR cache")
                status = candidate.get("status")
                cache_matches_mode = (
                    should_transcribe
                    and status in {"transcribed", "transcribed_empty"}
                ) or (not should_transcribe and status == "skipped_silent")
                if (
                    candidate.get("policy_version")
                    != OBSERVED_AUDIO_POLICY_VERSION
                    or candidate.get("source_video_sha256") != video_sha256
                    or "text" not in candidate
                    or not cache_matches_mode
                ):
                    raise ValueError("invalid ASR cache")
                cached = candidate
            except (OSError, ValueError, json.JSONDecodeError):
                asr_path.unlink(missing_ok=True)
        if cached is not None:
            return cached

        if should_transcribe:
            observed = await self.asr.transcribe(video_path)
            result = observed.to_dict()
            result.update(
                {
                    "policy_version": OBSERVED_AUDIO_POLICY_VERSION,
                    "audio_activity": audio_activity,
                    "status": "transcribed" if observed.text else "transcribed_empty",
                }
            )
        else:
            result = ShotTranscript(
                text="",
                language=None,
                language_probability=None,
                segments=(),
                backend="skipped-silent-or-absent",
                source_video_sha256=video_sha256,
            ).to_dict()
            result.update(
                {
                    "policy_version": OBSERVED_AUDIO_POLICY_VERSION,
                    "audio_activity": audio_activity,
                    "status": "skipped_silent",
                }
            )
        atomic_write_json(asr_path, result)
        return result

    @staticmethod
    def _write_model(path: Path, value: Any) -> None:
        atomic_write_json(path, value.model_dump(mode="json"))

    @staticmethod
    def _hardlink_or_copy(source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        partial.unlink(missing_ok=True)
        try:
            os.link(source, partial)
        except OSError:
            shutil.copy2(source, partial)
        os.replace(partial, destination)

    @staticmethod
    def _copy_atomic(source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        partial.unlink(missing_ok=True)
        shutil.copy2(source, partial)
        os.replace(partial, destination)

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        # API wrappers already sanitize provider bodies; still cap persisted text
        # and avoid serializing reprs that may contain request headers.
        message = str(exc).replace("\n", " ").strip()
        return f"{type(exc).__name__}: {message[:800]}"

    async def _sample_fingerprint(self, sample: DatasetSample) -> dict[str, str]:
        frame_hashes = await asyncio.gather(
            *(asyncio.to_thread(sha256_file, path) for path in sample.frames)
        )
        return {
            "source_sha256": sha256_json(
                {
                    "title": sample.title,
                    "ocr": sample.ocr,
                    "source_asr": sample.transcript,
                    "frames": list(frame_hashes),
                }
            ),
            "pipeline_contract_sha256": self._contract_sha256,
        }

    def _build_contract_fingerprint(self) -> str:
        safe_contract_method = getattr(self.t2v, "safe_contract", None)
        if callable(safe_contract_method):
            t2v_contract = safe_contract_method()
        else:
            t2v_contract = {
                "provider_id": self.settings.t2v_provider,
                "model": self.settings.t2v_model,
                "base_url": self.settings.t2v_base_url,
                "native_resolution": self.settings.t2v_native_resolution,
                "delivery_resolution": self.settings.t2v_delivery_resolution,
            }
        return sha256_json(
            {
                "pipeline_contract_version": PIPELINE_CONTRACT_VERSION,
                "system_prompts": SYSTEM_PROMPTS,
                "user_prompt_builders": {
                    function.__name__: inspect.getsource(function)
                    for function in (
                        build_editor_user_prompt,
                        build_producer_user_prompt,
                        build_revision_user_prompt,
                        build_auditor_user_prompt,
                    )
                },
                "generation_prompt_builder": inspect.getsource(
                    type(self)._generation_prompt
                ),
                "claim_anchor_schema": ClaimAnchor.model_json_schema(),
                "producer_schema": ProducerOutput.model_json_schema(),
                "audit_schema": AuditReport.model_json_schema(),
                "gpt_model": self.settings.gpt_model,
                "llm_output_contract": LLM_OUTPUT_CONTRACT_VERSION,
                "t2v_contract": t2v_contract,
                "asr_policy": (
                    f"{OBSERVED_AUDIO_POLICY_VERSION}-faster-whisper-"
                    f"{self.settings.asr_model}"
                ),
                "normalizer_version": NORMALIZER_VERSION,
                "shot_duration": self.settings.shot_duration,
                "audit_frames": [0.10, 0.50, 0.90],
            }
        )


__all__ = ["AnchorPipeline", "BatchOutcome", "SampleOutcome"]
