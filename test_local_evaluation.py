"""Regression checks for class selection, batch export and interrupted runs."""

import argparse
import json
import tempfile
import unittest
import io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import local_evaluation as runner
from run_config import load_run_config


class AllClassTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.args = argparse.Namespace(output=self.root / "results", split="submission",
                                       track="simple-blind", degradation_class="all", checkpoint=None)

    def fake_run(self, child):
        upload = child.output / "upload"
        upload.mkdir(parents=True)
        (upload / "evaluation_metrics.json").write_text(json.dumps({
            "track": child.track, "degradation_class": child.degradation_class,
            "model_sha256": "a" * 64,
        }))

    def test_profile_uses_one_scope_setting(self):
        profile = self.root / "benchmark.toml"
        for value in ("noise", "all"):
            profile.write_text(f'track = "simple-blind"\ndataset_root = "./data"\ndegradation_class = "{value}"\n')
            result = load_run_config(profile)
            self.assertEqual(result["degradation_class"], value)
            self.assertEqual(result["dataset_root"], self.root / "data")

    def test_all_classes_export_and_resume(self):
        from openrestor.metrics.submission import SIMPLE_CLASSES
        with patch.object(runner, "model_sha256", return_value="a" * 64):
            with patch.object(runner, "run_submission", side_effect=self.fake_run) as execute:
                with patch("openrestor.metrics.submission_batch.bundle_submissions") as bundle:
                    runner.run_all_classes(self.args)
                    self.assertEqual([call.args[0].degradation_class for call in execute.call_args_list],
                                     list(SIMPLE_CLASSES))
                    bundle.assert_called_once_with(self.args.output, self.args.output / "submission.zip",
                                                   self.args.track)
            with patch.object(runner, "run_submission") as execute:
                with patch.object(runner, "scorer") as validate:
                    with patch("openrestor.metrics.submission_batch.bundle_submissions"):
                        runner.run_all_classes(self.args)
            execute.assert_not_called()
            self.assertEqual(validate.call_count, 19)
        self.assertFalse((self.args.output / ".all-classes-in-progress").exists())

    def test_failure_keeps_completed_classes_without_packaging(self):
        def incomplete(child):
            if child.degradation_class == "hum":
                raise ValueError("inference interrupted")
            self.fake_run(child)
        with patch.object(runner, "model_sha256", return_value="a" * 64):
            with patch.object(runner, "run_submission", side_effect=incomplete):
                with patch("openrestor.metrics.submission_batch.bundle_submissions") as bundle:
                    with self.assertRaisesRegex(ValueError, "interrupted"):
                        runner.run_all_classes(self.args)
                    bundle.assert_not_called()
        self.assertTrue((self.args.output / "noise/upload/evaluation_metrics.json").is_file())
        self.assertFalse((self.args.output / "submission.zip").exists())
        self.assertFalse((self.args.output / ".all-classes-in-progress").exists())

    def test_changed_model_rejects_old_class_exports(self):
        child = argparse.Namespace(**{**vars(self.args), "output": self.args.output / "spectral_eq",
                                      "degradation_class": "spectral_eq"})
        self.fake_run(child)
        with patch.object(runner, "model_sha256", return_value="b" * 64):
            with self.assertRaisesRegex(ValueError, "different model"):
                runner.run_all_classes(self.args)

    def test_validation_dispatches_all_classes_without_packaging(self):
        self.args.split = "validation"
        with patch.object(runner, "model_sha256", return_value="a" * 64):
            with patch.object(runner, "run") as execute:
                with patch("openrestor.metrics.submission_batch.bundle_submissions") as bundle:
                    runner.run_all_classes(self.args)
                    self.assertEqual(execute.call_count, 19)
                    bundle.assert_not_called()

    def test_training_preparation_can_precede_checkpoint_creation(self):
        self.args.split = "train"
        self.args.checkpoint = self.root / "future-checkpoint.pt"
        with patch.object(runner, "run") as execute:
            with patch.object(runner, "model_sha256") as fingerprint:
                runner.run_all_classes(self.args)
        self.assertEqual(execute.call_count, 19)
        fingerprint.assert_not_called()

    def test_real_inference_scoring_and_package_for_all_classes(self):
        import numpy as np
        import soundfile as sf
        from zipfile import ZipFile
        from openrestor.metrics import submission
        from openrestor.metrics.cli import build_parser
        data = self.root / "dataset"
        data.mkdir()
        waveform = np.sin(np.arange(1323000, dtype=np.float64) * (2 * np.pi * 440 / 44100)) * .1
        waveform = np.repeat(waveform[:, None], 2, axis=1).astype("float32")
        reference = data / "reference.wav"
        degraded = data / "degraded.wav"
        sf.write(reference, waveform, 44100, subtype="PCM_24")
        sf.write(degraded, waveform * .8, 44100, subtype="PCM_24")
        test_id, evaluation_id = "item-" + "1" * 24, "item-" + "2" * 24
        rows = []
        for cls in submission.SIMPLE_CLASSES:
            for split, item in (("test", test_id), ("evaluation", evaluation_id)):
                relative = f"simple/{split}/{cls}/{item}.wav"
                destination = data / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(degraded)
                rows.append(dict(id=item, clean_id=item, audio_path=relative, split=split,
                                 sample_rate_hz=44100, channels=2, duration_seconds=30))
        clean = data / f"clean/evaluation/{evaluation_id}.wav"
        clean.parent.mkdir(parents=True)
        clean.symlink_to(reference)
        rows.append(dict(id=evaluation_id, audio_path=f"clean/evaluation/{evaluation_id}.wav",
                         split="evaluation", sample_rate_hz=44100, channels=2, duration_seconds=30))
        (data / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.args.dataset_root = data
        self.args.metrics_config = None
        self.args.live_manifest = None
        def score(*command, **kwargs):
            args = build_parser().parse_args(command)
            args.submission_command(args)
        with patch.dict(submission.COUNTS, test=1, evaluation=1):
            with patch.dict(runner.EXPECTED_COUNTS, test=1, evaluation=1):
                with patch.object(runner, "scorer", side_effect=score):
                    with redirect_stdout(io.StringIO()):
                        runner.run_all_classes(self.args)
                        rescored = self.root / "rescored"
                        submission.score_submission(argparse.Namespace(
                            track="simple-blind", degradation_class="all",
                            runs_root=self.args.output, degraded_root=data, clean_root=data,
                            output=rescored,
                        ))
        with ZipFile(self.args.output / "submission.zip") as archive:
            self.assertEqual(len(archive.namelist()), 39)
        reports = [json.loads(path.read_text()) for path in
                   self.args.output.glob("*/upload/evaluation_metrics.json")]
        self.assertEqual(len(reports), 19)
        self.assertEqual(len({report["run_id"] for report in reports}), 19)
        self.assertEqual(len({report["model_sha256"] for report in reports}), 1)
        with ZipFile(rescored / "submission.zip") as archive:
            self.assertEqual(len(archive.namelist()), 39)


if __name__ == "__main__":
    unittest.main()
