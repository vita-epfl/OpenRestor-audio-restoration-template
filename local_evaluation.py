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
from zipfile import ZIP_DEFLATED, ZipFile

from run_inference import run_inference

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


def run(args, submission_dir=None):
    root, output = args.dataset_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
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
    run_inference(manifest, input_root, output / "restored", restored_manifest)

    if args.split == "test":
        zip_path = (submission_dir / "restored_test.zip" if submission_dir is not None
                    else output / "restored-test.zip")
        with ZipFile(zip_path, "w", ZIP_DEFLATED) as bundle:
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


def run_submission(args):
    output = args.output.resolve()
    destination = output / "upload"
    try:
        scorer("score-submission", "--help", stdout=subprocess.DEVNULL)
    except subprocess.CalledProcessError as error:
        raise ValueError(
            "Install the OpenRestor scorer with submission support in this Python environment."
        ) from error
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
            test_manifest = run(test, submission_dir=directory)
            evaluation_manifest = run(evaluation, submission_dir=directory)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument(
        "--split", choices=("submission", "test", "evaluation", "validation"), default="submission"
    )
    parser.add_argument("--degradation-class")
    parser.add_argument("--output", type=Path, help="Defaults to outputs/<split>.")
    parser.add_argument("--metrics-config", type=Path, help="OpenRestor YAML config for paired evaluation")
    parser.add_argument("--live-manifest", type=Path, help="Published Live Real Test or Evaluation manifest.")
    args = parser.parse_args()
    args.output = args.output or Path("outputs") / args.split
    is_simple = TRACKS[args.track] == "simple"
    if is_simple != bool(args.degradation_class):
        parser.error("--degradation-class is required for Simple and omitted for Multiple Blind")
    if is_simple and not re.fullmatch(r"[a-z0-9_]+", args.degradation_class):
        parser.error("Invalid degradation class")
    if (args.track == "live-real") != bool(args.live_manifest):
        parser.error("--live-manifest is required for Live Real and omitted for synthetic tracks")
    if args.live_manifest and (args.split not in {"test", "evaluation"} or args.metrics_config):
        parser.error("Live Real supports Test and Evaluation inference without paired metrics")
    if args.metrics_config and args.split in {"test", "submission"}:
        parser.error("Use Evaluation or Validation for paired metrics")
    try:
        if args.split == "submission":
            run_submission(args)
        else:
            run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
