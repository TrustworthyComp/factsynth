"""Command-line entry points for setup validation, smoke, pilot, resume, and full runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from .asr import FasterWhisperASR
from .config import Settings
from .datasets import DatasetBatch, DatasetLoader, DatasetName, normalize_dataset
from .io_utils import atomic_write_json, read_json, sha256_file, utc_now
from .media import MediaProcessor
from .pipeline import AnchorPipeline, BatchOutcome
from .storage import StateStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anchor",
        description="ANCHOR fact-faithful synthetic-video pipeline",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="secret environment file (default: .env)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-data", help="read-only dataset contract validation")
    validate.add_argument("--dataset", choices=("FakeSV", "WildFake", "both"), default="both")

    subparsers.add_parser("warmup-asr", help="download/load faster-whisper small locally")

    subparsers.add_parser(
        "prepare-fakesv-full",
        help="validate completed outputs and persist the pending FakeSV test-real list",
    )
    subparsers.add_parser(
        "prepare-wildfake-full",
        help="persist the WildFake test-real ready/missing-frame lists",
    )

    pilot = subparsers.add_parser("pilot", help="run/resume deterministic FakeSV test-real pilot")
    pilot.add_argument("--size", type=int, default=30)
    pilot.add_argument("--seed", type=int, default=42)
    pilot.add_argument(
        "--max-samples",
        type=int,
        help="process only the first N vids from the persisted pilot list (for staged validation)",
    )
    pilot.add_argument(
        "--direct-without-smoke",
        action="store_true",
        help="deprecated compatibility flag; paid smoke gates are disabled",
    )

    full = subparsers.add_parser("full", help="run/resume eligible real samples")
    full.add_argument("--dataset", choices=("FakeSV", "WildFake", "both"), required=True)
    full.add_argument(
        "--yes-run-full",
        action="store_true",
        help="required safety acknowledgement; full mode is never launched implicitly",
    )
    full.add_argument(
        "--selection-file",
        type=Path,
        help="exact persisted eligible vid list to run instead of the complete test-real split",
    )
    full.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="declared split for --selection-file (default: test)",
    )
    full.add_argument(
        "--direct-without-smoke",
        action="store_true",
        help="deprecated compatibility flag; paid smoke gates are disabled",
    )

    status = subparsers.add_parser("status", help="summarize resumable per-vid states")
    status.add_argument("--dataset", choices=("FakeSV", "WildFake", "both"), default="both")

    subparsers.add_parser("rebuild-manifest", help="rebuild JSONL manifests from state.json files")

    reconcile = subparsers.add_parser(
        "reconcile-submit",
        help="manually reconcile a submit_unknown task after provider/billing inspection",
    )
    reconcile.add_argument("--task-file", type=Path, required=True)
    reconcile.add_argument("--dataset", choices=("FakeSV", "WildFake"))
    reconcile.add_argument("--vid")
    reconcile.add_argument("--task-id")
    reconcile.add_argument("--confirm-not-created", action="store_true")
    return parser


def _datasets(value: str) -> tuple[DatasetName, ...]:
    if value == "both":
        return (DatasetName.FAKESV, DatasetName.WILDFAKE)
    return (normalize_dataset(value),)


async def _run_batch(settings: Settings, batch: DatasetBatch, label: str) -> BatchOutcome:
    async with AnchorPipeline(settings) as pipeline:
        return await pipeline.run_batch(batch, description=label)


def _read_state(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    value = read_json(path)
    return value if isinstance(value, dict) else None


async def _prepare_fakesv_full(settings: Settings) -> dict[str, object]:
    """Create a deterministic pending list without issuing any API request."""

    loader = DatasetLoader(settings)
    batch = await asyncio.to_thread(loader.load_test_real, DatasetName.FAKESV)
    media = MediaProcessor(concurrency=settings.ffmpeg_concurrency)
    legacy_work_root = settings.factsynth_root / "work" / "FakeSV"
    current_work_root = settings.work_root / "FakeSV"

    async def valid_completed(sample: object, final_path: Path) -> bool:
        vid = str(getattr(sample, "vid"))
        expected_final = final_path.resolve()
        accepted_state = False
        for root in (current_work_root, legacy_work_root):
            state = _read_state(root / vid / "state.json")
            if state is None:
                continue
            state_final = state.get("final_path")
            if (
                state.get("stage") == "terminal"
                and state.get("status") == "accepted"
                and state.get("media_validated") is True
                and state_final
                and Path(str(state_final)).resolve() == expected_final
            ):
                accepted_state = True
                break
        if not accepted_state:
            return False
        try:
            ratio, dimensions = media.infer_ratio(getattr(sample, "frames")[0])
            info = await media.validate_video(
                final_path,
                require_audio=True,
                require_480p=True,
                expected_ratio=ratio,
                expected_dimensions=dimensions,
                decode=True,
            )
            if not 7.5 <= info.duration_seconds <= 24.8:
                return False
            metadata_path = legacy_work_root / vid / "final.json"
            if not metadata_path.is_file():
                metadata_path = current_work_root / vid / "final.json"
            metadata = read_json(metadata_path)
            if not isinstance(metadata, dict):
                return False
            if Path(str(metadata.get("final_path"))).resolve() != expected_final:
                return False
            return metadata.get("final_sha256") == await asyncio.to_thread(
                sha256_file, final_path
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            return False

    existing_rows = []
    for sample in batch.ready:
        final_path = settings.final_root("FakeSV") / f"{sample.vid}.mp4"
        if final_path.is_file() and final_path.stat().st_size > 0:
            existing_rows.append((sample, final_path))
    checks = await asyncio.gather(
        *(valid_completed(sample, path) for sample, path in existing_rows)
    )
    completed_valid = {
        sample.vid
        for (sample, _path), valid in zip(existing_rows, checks, strict=True)
        if valid
    }
    invalid_existing = {
        sample.vid
        for (sample, _path), valid in zip(existing_rows, checks, strict=True)
        if not valid
    }

    terminal_no_video: set[str] = set()
    legacy_partial: set[str] = set()
    for sample in batch.ready:
        if sample.vid in completed_valid:
            continue
        states = [
            _read_state(current_work_root / sample.vid / "state.json"),
            _read_state(legacy_work_root / sample.vid / "state.json"),
        ]
        terminal = next(
            (
                state
                for state in states
                if state is not None
                and state.get("stage") == "terminal"
                and state.get("status")
                in {"discarded_unfaithful", "discarded_unplannable"}
            ),
            None,
        )
        if terminal is not None:
            terminal_no_video.add(sample.vid)
        elif (legacy_work_root / sample.vid).exists():
            legacy_partial.add(sample.vid)

    ordered = tuple(sample.vid for sample in batch.ready)
    completed_vids = tuple(vid for vid in ordered if vid in completed_valid)
    terminal_vids = tuple(vid for vid in ordered if vid in terminal_no_video)
    pending_vids = tuple(
        vid
        for vid in ordered
        if vid not in completed_valid and vid not in terminal_no_video
    )
    pending_path = settings.splits_root / (
        "fakesv_test_real_pending.txt"
    )
    completed_path = settings.splits_root / (
        "fakesv_full_test_real_completed_valid.txt"
    )
    terminal_path = settings.splits_root / (
        "fakesv_full_test_real_terminal_no_video.txt"
    )
    loader.persist_vids(pending_path, pending_vids)
    loader.persist_vids(completed_path, completed_vids)
    loader.persist_vids(terminal_path, terminal_vids)
    summary_path = settings.splits_root / (
        "fakesv_test_real.summary.json"
    )
    summary: dict[str, object] = {
        "mode": "prepare_fakesv_full_pending",
        "created_at": utc_now(),
        "dataset": "FakeSV",
        "split": "test",
        "annotation": "真",
        "label": 0,
        "model": settings.t2v_model,
        "run_namespace": settings.run_namespace,
        "eligible": len(ordered),
        "completed_valid_final": len(completed_vids),
        "terminal_no_video": len(terminal_vids),
        "pending": len(pending_vids),
        "pending_legacy_partial": len(legacy_partial),
        "pending_never_started": len(pending_vids) - len(legacy_partial),
        "invalid_existing_final": sorted(invalid_existing),
        "legacy_partial_vids": sorted(legacy_partial),
        "pending_path": str(pending_path),
        "pending_sha256": sha256_file(pending_path),
        "completed_path": str(completed_path),
        "terminal_path": str(terminal_path),
        "source_split_path": str(loader.paths_for(DatasetName.FAKESV).split("test")),
        "source_split_sha256": batch.split_sha256,
        "metadata_sha256": batch.metadata_sha256,
        "work_root": str(settings.work_root),
        "manifests_root": str(settings.manifests_root),
        "no_generation_started": True,
    }
    atomic_write_json(summary_path, summary)
    summary["summary_path"] = str(summary_path)
    return summary


async def _prepare_wildfake_full(settings: Settings) -> dict[str, object]:
    """Persist the fixed WildFake test-real population without any API call."""

    loader = DatasetLoader(settings)
    batch = await asyncio.to_thread(loader.load_test_real, DatasetName.WILDFAKE)
    ready_vids = tuple(sample.vid for sample in batch.ready)
    missing_vids = tuple(
        item.vid
        for item in batch.skipped
        if item.status == "skipped_missing_frames"
    )
    ready_path = (
        settings.splits_root
        / "wildfake_test_real_ready.txt"
    )
    missing_path = (
        settings.splits_root
        / "wildfake_test_real_missing_frames.txt"
    )
    loader.persist_vids(ready_path, ready_vids)
    loader.persist_vids(missing_path, missing_vids)

    existing_final = tuple(
        sample.vid
        for sample in batch.ready
        if (settings.final_root("WildFake") / f"{sample.vid}.mp4").is_file()
    )
    prior_state_count = sum(
        1
        for _ in (settings.work_root / "WildFake").glob("*/state.json")
    )
    summary_path = (
        settings.splits_root
        / "wildfake_test_real.summary.json"
    )
    summary: dict[str, object] = {
        "mode": "prepare_wildfake_full_kling_v3",
        "created_at": utc_now(),
        "dataset": "WildFake",
        "split": "test",
        "annotation": "真",
        "label": 0,
        "model": settings.t2v_model,
        "quality": settings.t2v_quality,
        "run_namespace": settings.run_namespace,
        "test_real_candidates": batch.candidate_count,
        "ready_complete_8_frames": len(ready_vids),
        "skipped_missing_frames": len(missing_vids),
        "ready_with_source_asr": sum(
            sample.transcript is not None for sample in batch.ready
        ),
        "ready_without_source_asr": sum(
            sample.transcript is None for sample in batch.ready
        ),
        "existing_final_mp4": len(existing_final),
        "prior_state_files": prior_state_count,
        "ready_path": str(ready_path),
        "ready_sha256": sha256_file(ready_path),
        "missing_frames_path": str(missing_path),
        "missing_frames_sha256": sha256_file(missing_path),
        "source_split_path": str(
            loader.paths_for(DatasetName.WILDFAKE).split("test")
        ),
        "source_split_sha256": batch.split_sha256,
        "metadata_sha256": batch.metadata_sha256,
        "work_root": str(settings.work_root),
        "manifests_root": str(settings.manifests_root),
        "no_generation_started": True,
    }
    atomic_write_json(summary_path, summary)
    summary["summary_path"] = str(summary_path)
    return summary


async def _async_main(args: argparse.Namespace) -> int:
    credentials_needed = args.command in {"pilot", "full"}
    settings = Settings.from_env(
        dotenv_path=args.env_file,
        require_api_keys=credentials_needed,
    )

    if args.command == "validate-data":
        loader = DatasetLoader(settings)
        reports = []
        for dataset in _datasets(args.dataset):
            batch = await asyncio.to_thread(loader.load_test_real, dataset)
            reports.append(
                {
                    "dataset": dataset.value,
                    "split": "test",
                    "test_real_candidates": batch.candidate_count,
                    "ready": len(batch.ready),
                    "skipped": len(batch.skipped),
                    "metadata_sha256": batch.metadata_sha256,
                    "split_sha256": batch.split_sha256,
                }
            )
        print(json.dumps(reports, ensure_ascii=False, indent=2))
        return 0

    if args.command == "prepare-fakesv-full":
        summary = await _prepare_fakesv_full(settings)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "prepare-wildfake-full":
        summary = await _prepare_wildfake_full(settings)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "warmup-asr":
        asr = FasterWhisperASR(
            model_name=settings.asr_model,
            model_root=settings.asr_cache_root,
            hf_cache_root=settings.hf_cache_root,
            concurrency=settings.asr_concurrency,
            prefer_cuda=settings.asr_device != "cpu",
        )
        backend = await asr.warmup()
        print(json.dumps({"status": "ready", "model": settings.asr_model, "backend": backend}))
        return 0

    if args.command == "pilot":
        loader = DatasetLoader(settings)
        batch = await asyncio.to_thread(
            loader.select_fakesv_pilot,
            size=args.size,
            seed=args.seed,
        )
        if args.max_samples is not None:
            if args.max_samples <= 0 or args.max_samples > len(batch.ready):
                raise ValueError("--max-samples must be between 1 and pilot size")
            batch = batch.model_copy(
                update={
                    "ready": batch.ready[: args.max_samples],
                    "candidate_count": args.max_samples,
                }
            )
        outcome = await _run_batch(
            settings,
            batch,
            f"FakeSV pilot selected={len(batch.ready)}/{args.size} seed={args.seed}",
        )
        suffix = f"_first{args.max_samples}" if args.max_samples is not None else ""
        report_path = (
            settings.manifests_root
            / "FakeSV"
            / f"pilot_seed{args.seed}_{args.size}{suffix}.json"
        )
        atomic_write_json(
            report_path,
            {
                "mode": "pilot",
                "created_at": utc_now(),
                "selection_path": str(batch.selection_path),
                "metadata_sha256": batch.metadata_sha256,
                "split_sha256": batch.split_sha256,
                "config": settings.safe_summary(),
                "result": outcome.to_dict(),
            },
        )
        print(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2))
        return 0 if outcome.technically_successful else 2

    if args.command == "full":
        if not args.yes_run_full:
            raise RuntimeError("Refusing to start full generation without --yes-run-full")
        if args.selection_file is not None and args.dataset == "both":
            raise ValueError("--selection-file requires one explicit dataset")
        if args.selection_file is None and args.split != "test":
            raise ValueError("--split train/val requires --selection-file")
        loader = DatasetLoader(settings)
        exit_code = 0
        for dataset in _datasets(args.dataset):
            if args.selection_file is None:
                batch = await asyncio.to_thread(loader.load_full, dataset)
                label = f"{dataset.value} full test-real"
            else:
                batch = await asyncio.to_thread(
                    loader.load_selection,
                    dataset,
                    args.selection_file,
                    split=args.split,
                )
                label = (
                    f"{dataset.value} pending {args.split}-real "
                    f"selected={len(batch.ready)}"
                )
            outcome = await _run_batch(settings, batch, label)
            report_path = settings.manifests_root / dataset.value / "full_last_run.json"
            atomic_write_json(
                report_path,
                {
                    "mode": f"full_{args.split}_real_selected"
                    if args.selection_file is not None
                    else "full_test_real",
                    "direct_without_smoke": bool(args.direct_without_smoke),
                    "created_at": utc_now(),
                    "selection_path": str(batch.selection_path),
                    "metadata_sha256": batch.metadata_sha256,
                    "split_sha256": batch.split_sha256,
                    "config": settings.safe_summary(),
                    "result": outcome.to_dict(),
                },
            )
            print(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2))
            if not outcome.technically_successful:
                exit_code = 2
        return exit_code

    store = StateStore(settings.work_root, settings.manifests_root)
    if args.command == "status":
        rows = []
        for dataset in _datasets(args.dataset):
            states = list(store.iter_states(dataset))
            rows.append(
                {
                    "dataset": dataset.value,
                    "total_states": len(states),
                    "status_counts": dict(sorted(Counter(state.status.value for state in states).items())),
                    "audit_attempt_counts": dict(
                        sorted(Counter(str(state.audit_attempt) for state in states).items())
                    ),
                }
            )
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0

    if args.command == "rebuild-manifest":
        path = await store.arebuild_manifest()
        print(path)
        return 0

    if args.command == "reconcile-submit":
        if bool(args.task_id) == bool(args.confirm_not_created):
            raise ValueError("Choose exactly one of --task-id or --confirm-not-created")
        task_file = args.task_file.expanduser().resolve()
        work_root = settings.work_root.resolve()
        try:
            relative_task = task_file.relative_to(work_root)
        except ValueError as exc:
            raise ValueError(f"task file must be under {work_root}") from exc
        detected_dataset: str | None = None
        detected_vid: str | None = None
        if len(relative_task.parts) >= 3 and relative_task.parts[0] in {"FakeSV", "WildFake"}:
            detected_dataset, detected_vid = relative_task.parts[0], relative_task.parts[1]
        dataset_value = args.dataset or detected_dataset
        vid_value = args.vid or detected_vid
        if (args.dataset and args.dataset != detected_dataset) or (
            args.vid and args.vid != detected_vid
        ):
            raise ValueError("--dataset/--vid do not match the task-file path")
        if bool(dataset_value) != bool(vid_value):
            raise ValueError("Cannot determine both dataset and vid from arguments/path")
        state = None
        if dataset_value and vid_value:
            state = store.read(dataset_value, vid_value)
            if state is None or state.status.value != "submit_unknown":
                raise ValueError("per-vid state is not submit_unknown")
        if not task_file.is_file():
            raise FileNotFoundError(task_file)
        record = read_json(task_file)
        if not isinstance(record, dict) or record.get("status") not in {
            "submitting",
            "submit_unknown",
        }:
            raise ValueError("task file is not in an ambiguous submission state")
        reconciliation = {
            "reconciled_at": utc_now(),
            "operator_assertion": (
                "provider_task_found" if args.task_id else "provider_confirmed_not_created"
            ),
        }
        if args.task_id:
            record.update(
                status="submitted",
                task_id=args.task_id.strip(),
                reconciliation=reconciliation,
                updated_at=utc_now(),
            )
            atomic_write_json(task_file, record, mode=0o600)
        else:
            record.update(
                status="reconciled_not_created",
                reconciliation=reconciliation,
                updated_at=utc_now(),
            )
            atomic_write_json(task_file, record, mode=0o600)
            stamp = reconciliation["reconciled_at"].replace(":", "-")
            archive = task_file.with_name(f"{task_file.name}.{stamp}.reconciled")
            os.replace(task_file, archive)
        if dataset_value and vid_value:
            if args.task_id:
                store.record_task(
                    dataset_value,
                    vid_value,
                    f"reconciled_{task_file.parent.parent.name}_{task_file.parent.name}",
                    args.task_id.strip(),
                )
            else:
                store.update(
                    dataset_value,
                    vid_value,
                    status="retryable_error",
                    last_error="ambiguous submission manually confirmed not created",
                )
        print(json.dumps({"status": "reconciled", **reconciliation}, ensure_ascii=False))
        return 0

    raise AssertionError(f"unhandled command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        print("Interrupted; completed per-vid state is preserved.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR {type(exc).__name__}: {str(exc)[:1000]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
