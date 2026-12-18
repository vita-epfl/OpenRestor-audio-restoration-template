"""Run inference locally from a downloaded OpenRestor sample or archive set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from run_config import load_run_config

TRACKS = {
    "simple-informed": "simple",
    "simple-blind": "simple",
    "multiple-blind": "multiple-blind",
    "live-real": "live-real",
}
EXPECTED_COUNTS = {"test": 100, "evaluation": 2389}


def split_rows(root: Path, prefix: tuple[str, ...], output: Path, selected_ids=None):
    """Read rows and extract the requested WAVs from local TARs if needed."""
    archives = sorted(root.joinpath(*prefix).glob("part-*.tar"))
    sample_manifest = root / "manifest.jsonl"
    if not archives and not sample_manifest.is_file():
        raise ValueError(f"No archives or sample manifest for {'/'.join(prefix)}")

    def read_rows(manifest, archive=None):
        for line in manifest:
            if not line.strip():
                continue
            row = json.loads(line)
            if selected_ids is not None and row["id"] not in selected_ids:
                continue
            path = PurePosixPath(row["audio_path"])
            if path.parts[:-1] != prefix:
                if archive:
                    raise ValueError(f"Unexpected entry in {archive.name}: {path}")
                continue
            if not re.fullmatch(r"[a-zA-Z0-9_-]+[.]wav", path.name):
                raise ValueError(f"Unexpected audio filename: {path}")
            if archive:
                member = archive.getmember(path.as_posix())
                if not member.isfile() or not 0 < member.size <= 16 * 1024**2:
                    raise ValueError(f"Invalid WAV entry: {path}")
                with archive.extractfile(member) as stream:
                    audio = stream.read()
                if hashlib.sha256(audio).hexdigest() != row["sha256"]:
                    raise ValueError(f"Invalid checksum: {path}")
                local = output.joinpath(*path.parts)
                if not local.resolve().is_relative_to(output):
                    raise ValueError(f"Output path escapes {output}: {path}")
                local.parent.mkdir(parents=True, exist_ok=True)
                partial = local.with_suffix(".partial")
                partial.write_bytes(audio)
                partial.replace(local)
            else:
                local = root.joinpath(*path.parts)
                if not local.is_file():
                    raise FileNotFoundError(local)
            yield row, local.resolve()

    if archives:
        for path in archives:
            with tarfile.open(path, "r:") as archive:
                with archive.extractfile("manifest.jsonl") as manifest:
                    yield from read_rows(manifest, archive)
    else:
        with sample_manifest.open(encoding="utf-8") as manifest:
            yield from read_rows(manifest)


def live_rows(root: Path, manifest_path: Path, split: str):
    with manifest_path.open(encoding="utf-8") as manifest:
        for line in manifest:
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = row["clip_id"]
            if row["split"] != split or not re.fullmatch(r"[a-zA-Z0-9_.-]+", item_id):
                raise ValueError(f"Unexpected Live Real clip or split: {item_id}")
            audio = root / "clips" / (item_id + ".wav")
            if not audio.is_file():
                raise FileNotFoundError(audio)
            yield {
                "id": item_id,
                "sample_rate_hz": 44100,
                "channels": 2,
                "duration_seconds": row["duration_seconds"],
            }, audio.resolve()


def write_manifest(path: Path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


def prepare(root: Path, track: str, split: str, degradation: str | None, output: Path, live_manifest=None):
    dataset = TRACKS[track]
    prefix = (dataset, split, degradation) if degradation else (dataset, split)
    inputs, clean_ids, seen = [], {}, set()
    rows = live_rows(root, live_manifest, split) if live_manifest else split_rows(root, prefix, output / "inputs")
    for row, audio in rows:
        item_id = row["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", item_id) or item_id in seen:
            raise ValueError(f"Invalid or duplicate clip ID: {item_id}")
        seen.add(item_id)
        inputs.append({
            "id": item_id,
            "degraded_path": audio,
            "sample_rate": row["sample_rate_hz"],
            "channels": row["channels"],
            "duration_seconds": row["duration_seconds"],
        })
        if track == "simple-informed":
            inputs[-1]["degradation_class"] = degradation
        clean_ids[item_id] = row.get("clean_id")
    if not inputs:
        raise ValueError(f"No audio selected for {'/'.join(prefix)}")
    if any(not path["degraded_path"].is_relative_to(output) and
           not path["degraded_path"].is_relative_to(root) for path in inputs):
        raise ValueError("Input audio must be inside the dataset or output directory")
    return inputs, clean_ids


def prepare_training_pairs(root, output, input_root, inputs, clean_ids):
    clean = {}
    for row, audio in split_rows(root, ("clean", "train"), output / "inputs", set(clean_ids.values())):
        if row["id"] in clean:
            raise ValueError(f"Duplicate clean clip ID: {row['id']}")
        clean[row["id"]] = audio
    pairs = []
    for row in inputs:
        item_id = row["id"]
        if clean_ids[item_id] not in clean:
            raise ValueError(f"No matching clean reference for {item_id}")
        pairs.append({
            "id": item_id,
            "degraded_path": str(input_root / row["degraded_path"]),
            "clean_path": str(clean[clean_ids[item_id]]),
            "model_metadata": {key: value for key, value in row.items() if key != "degraded_path"},
        })
    manifest = output / "training_pairs.jsonl"
    write_manifest(manifest, pairs)
    print(f"Training pairs: {manifest}", flush=True)
    return manifest


def run(args, submission_dir=None, run_context=None):
    root, output = args.dataset_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scope = {"track": args.track, "degradation_class": args.degradation_class, "split": args.split}
    scope_path = output / "run_profile.json"
    try:
        with scope_path.open("x", encoding="utf-8") as stream:
            json.dump(scope, stream, indent=2)
            stream.write("\n")
    except FileExistsError:
        if json.loads(scope_path.read_text(encoding="utf-8")) != scope:
            raise ValueError(f"{output} is assigned to another track, class or split. Choose a new output folder.")
    inputs, clean_ids = prepare(
        root, args.track, args.split, args.degradation_class, output, args.live_manifest
    )
    required_count = EXPECTED_COUNTS.get(args.split)
    if args.live_manifest and args.split == "evaluation":
        required_count = 500
    if required_count and len(inputs) != required_count:
        raise ValueError(f"{args.split.capitalize()} requires {required_count} clips, got {len(inputs)}")
    restored_manifest = output / "restoration_outputs.jsonl"

    # Keep paths relative to the selected input directory.
    input_root = Path(os.path.commonpath([item["degraded_path"].parent for item in inputs]))
    for row in inputs:
        row["degraded_path"] = row["degraded_path"].relative_to(input_root).as_posix()
    manifest = output / "inference_inputs.jsonl"
    write_manifest(manifest, inputs)
    if args.split == "train":
        return prepare_training_pairs(root, output, input_root, inputs, clean_ids)

    from run_inference import run_inference

    run_inference(manifest, input_root, output / "restored", restored_manifest)

    if args.split == "test":
        zip_path = (submission_dir / "restored_test.zip" if submission_dir is not None
                    else output / "restored-test.zip")
        with ZipFile(zip_path, "w", ZIP_DEFLATED) as bundle:
            if run_context is not None:
                bundle.writestr("submission_manifest.json", json.dumps({
                    **run_context, "schema_version": 1, "split": "test",
                }))
            for line in restored_manifest.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                bundle.write(output / row["restored_audio_path"], row["id"] + ".wav")

    if args.metrics_config or (submission_dir is not None and args.split == "evaluation"):
        wanted = set(clean_ids.values())
        clean = {}
        for row, audio in split_rows(root, ("clean", args.split), output / "inputs", wanted):
            if row["id"] in clean:
                raise ValueError(f"Duplicate clean clip ID: {row['id']}")
            clean[row["id"]] = audio
        scoring = []
        for row in inputs:
            item_id = row["id"]
            if clean_ids[item_id] not in clean:
                raise ValueError(f"No matching clean reference for {item_id}")
            scoring.append({
                **row,
                "clean_path": str(clean[clean_ids[item_id]]),
                **({"degradation_recipe_id": "single_" + args.degradation_class}
                   if args.degradation_class else {}),
                "dataset": TRACKS[args.track],
                "split": args.split,
            })
        scoring_manifest = output / "scoring_inputs.jsonl"
        write_manifest(scoring_manifest, scoring)
        (output / "scoring_context.json").write_text(json.dumps({
            "track": args.track, "degradation_class": args.degradation_class,
            "degraded_root": str(input_root), "clean_root": str(root),
        }, indent=2) + "\n", encoding="utf-8")
        scoring_args = [
            "--degraded-root", str(input_root),
            "--clean-root", str(root),
            "--restored-manifest", str(restored_manifest),
        ]
        if submission_dir is None:
            subprocess.run([
                "openrestor-score", "score", *scoring_args,
                "--degraded-manifest", str(scoring_manifest),
                "--config", str(args.metrics_config.resolve()),
                "--output-dir", str(output / "metrics"),
            ], check=True)
        else:
            scorer(
                "score-submission", *track_args(args), *scoring_args,
                "--evaluation-manifest", str(scoring_manifest),
                "--output", str(submission_dir),
            )
    return manifest


def track_args(args):
    flags = ["--track", args.track]
    if args.degradation_class:
        flags += ["--degradation-class", args.degradation_class]
    return flags


def scorer(*command, stdout=None):
    subprocess.run(
        [sys.executable, "-m", "openrestor.metrics.cli", *command], check=True, stdout=stdout
    )


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_sha256(checkpoint):
    components = [file_sha256(Path(__file__).with_name("model.py"))]
    if checkpoint:
        components.append(file_sha256(checkpoint))
    return hashlib.sha256(" ".join(components).encode("ascii")).hexdigest()


def run_submission(args):
    output = args.output.resolve()
    destination = output / "upload"
    try:
        from openrestor.metrics.submission import RELEASE, TEST_RECEIPT
    except ImportError as error:
        raise ValueError(
            "Install the OpenRestor scorer with linked submission support in this Python environment."
        ) from error
    if TEST_RECEIPT != "submission_manifest.json":
        raise ValueError("The scorer uses an unsupported Test manifest format.")
    checkpoint = getattr(args, "checkpoint", None)
    run_context = {
        "run_id": uuid4().hex, "track": args.track, "degradation_class": args.degradation_class,
        "data_release": RELEASE, "model_sha256": model_sha256(checkpoint),
    }
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".submission-in-progress"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Another run uses {output}. Choose a separate --output folder.") from error
    try:
        if destination.exists():
            raise FileExistsError(f"{destination} already exists. Choose a new --output folder.")
        with TemporaryDirectory(prefix=".submission-", dir=output) as staging:
            directory = Path(staging)
            test = argparse.Namespace(**{**vars(args), "split": "test", "output": output / "test"})
            evaluation = argparse.Namespace(
                **{**vars(args), "split": "evaluation", "output": output / "evaluation"}
            )
            test_manifest = run(test, submission_dir=directory, run_context=run_context)
            evaluation_manifest = run(evaluation, submission_dir=directory)
            if model_sha256(checkpoint) != run_context["model_sha256"]:
                raise ValueError("The model adapter or checkpoint changed during the submission run.")
            metrics = directory / "evaluation_metrics.json"
            report = json.loads(metrics.read_text(encoding="utf-8"))
            for key in ("track", "degradation_class", "data_release"):
                if report.get(key) != run_context[key]:
                    raise ValueError(f"The Evaluation report has a different {key} from the Test run.")
            report.update(run_context, test_zip_sha256=file_sha256(directory / "restored_test.zip"))
            metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            scorer(
                "validate-submission", *track_args(args),
                "--test-manifest", str(test_manifest),
                "--evaluation-manifest", str(evaluation_manifest),
                "--submission", str(directory),
            )
            directory.rename(destination)
    finally:
        lock.rmdir()
    print(f"Submission files: {destination}")


def run_all_classes(args):
    try:
        from openrestor.metrics.submission import SIMPLE_CLASSES
        from openrestor.metrics.submission_batch import bundle_submissions
    except ImportError as error:
        raise ValueError("Install the scorer revision pinned in the README for all-class runs.") from error
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".all-classes-in-progress"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Another all-class run uses {output}.") from error
    try:
        if (output / "submission.zip").exists():
            raise FileExistsError(f"{output / 'submission.zip'} already exists. Choose a new --output.")
        checkpoint = getattr(args, "checkpoint", None)
        fingerprint = None if args.split == "train" else model_sha256(checkpoint)
        for index, cls in enumerate(SIMPLE_CLASSES, 1):
            print(f"Class {index}/{len(SIMPLE_CLASSES)}: {cls}", flush=True)
            child = argparse.Namespace(**{
                **vars(args), "degradation_class": cls, "output": output / cls,
            })
            upload = child.output / "upload"
            if args.split == "submission" and upload.exists():
                report = json.loads((upload / "evaluation_metrics.json").read_text())
                if (report.get("track") != args.track or report.get("degradation_class") != cls
                        or report.get("model_sha256") != fingerprint):
                    raise ValueError(f"{upload} belongs to a different model or track.")
                scorer(
                    "validate-submission", *track_args(child),
                    "--test-manifest", str(child.output / "test/inference_inputs.jsonl"),
                    "--evaluation-manifest", str(child.output / "evaluation/scoring_inputs.jsonl"),
                    "--submission", str(upload),
                )
                print(f"Reusing validated export: {upload}", flush=True)
            elif args.split == "submission":
                run_submission(child)
            else:
                run(child)
            if args.split == "submission":
                report = json.loads((upload / "evaluation_metrics.json").read_text())
                if report.get("model_sha256") != fingerprint:
                    raise ValueError("The model adapter or checkpoint changed during the all-class run.")
            elif args.split != "train" and model_sha256(checkpoint) != fingerprint:
                raise ValueError("The model adapter or checkpoint changed during the all-class run.")
        if args.split == "submission":
            bundle_submissions(output, output / "submission.zip", args.track)
            print("Upload submission.zip for all classes, or an individual class's upload files.")
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Shared benchmark TOML profile")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--track", choices=TRACKS)
    parser.add_argument(
        "--split", choices=("submission", "train", "validation", "test", "evaluation"), default="submission"
    )
    parser.add_argument("--degradation-class", help="One Simple class slug, or all for all 19 classes")
    parser.add_argument("--output", type=Path, help="Override the output folder for this command.")
    parser.add_argument("--metrics-config", type=Path, help="OpenRestor YAML config for paired evaluation")
    parser.add_argument("--live-manifest", type=Path, help="Published Live Real Test or Evaluation manifest.")
    args = parser.parse_args()
    args.checkpoint = None
    profile = None
    if args.config:
        keys = ("dataset_root", "track", "degradation_class", "live_manifest")
        if any(getattr(args, key) is not None for key in keys):
            parser.error("Set the dataset, track, class and Live Real manifest only in the shared profile.")
        try:
            profile = load_run_config(args.config)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        for key in keys:
            setattr(args, key, profile.get(key))
        args.checkpoint = profile.get("checkpoint")
    if args.track not in TRACKS or args.dataset_root is None:
        parser.error("Provide a shared --config or supply --dataset-root and --track.")
    is_simple = TRACKS[args.track] == "simple"
    if is_simple != bool(args.degradation_class):
        parser.error("--degradation-class is required for Simple and omitted for Multiple Blind")
    if is_simple and not re.fullmatch(r"[a-z0-9_]+", args.degradation_class):
        parser.error("Invalid degradation class")
    if (args.track == "live-real") != bool(args.live_manifest):
        parser.error("--live-manifest is required for Live Real and omitted for synthetic tracks")
    if args.live_manifest and (args.split not in {"test", "evaluation"} or args.metrics_config):
        parser.error("Live Real supports Test and Evaluation inference without paired metrics")
    if args.metrics_config and args.split in {"train", "test", "submission"}:
        parser.error("Use Evaluation or Validation for paired metrics")
    if profile:
        group = profile.get("output_root", args.config.resolve().parent / "outputs")
        args.output = args.output or group / args.track / (args.degradation_class or "all") / args.split
    else:
        args.output = args.output or Path("outputs") / args.split
    if args.checkpoint and args.split != "train":
        if not args.checkpoint.is_file():
            parser.error(f"Checkpoint file not found: {args.checkpoint}")
        os.environ["OPENRESTOR_CHECKPOINT"] = str(args.checkpoint)
    try:
        if args.degradation_class == "all":
            run_all_classes(args)
        elif args.split == "submission":
            run_submission(args)
        else:
            run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
