# OpenRestor audio restoration template

Run your restoration model and the benchmark tools locally with Python 3.11 or later. Replace the identity baseline in `model.py` with your model. It receives 44.1 kHz stereo `float32` audio and must return finite audio of the same shape.

## Try a sample

Download and extract one paired Validation ZIP from the [OpenRestor datasets page](https://vita-epfl.github.io/openrestor-site-mockup/designs/datasets.html). Copy `benchmark.example.toml` to `benchmark.toml`, set `dataset_root` to the extracted folder, and choose your track.

```bash
python -m pip install -r requirements.txt
python local_evaluation.py --config benchmark.toml --split validation
```

Use `simple-informed` or `simple-blind` with one `degradation_class` such as `noise`. For `multiple-blind`, remove the `degradation_class` setting. Paths in the profile are relative to the profile file. With a profile, the CLI takes the dataset, track and class from that file.

## Prepare training data

With the degraded and clean Train archives installed, use the same profile:

```bash
python local_evaluation.py --config benchmark.toml --split train
```

This writes `training_pairs.jsonl` with the clean and degraded WAV paths and `model_metadata` for each pair. Use those metadata in your own training loader. The runner supplies the class in `model_metadata` and through the inference hook only for Simple Informed. Simple Blind runs still select one class and preserve the official clip IDs. For Simple Blind, keep the same inference system across classes and do not route by the known class; the class selects the data to report. The template prepares input pairs and leaves training to your code.

## Prepare a synthetic submission

Download the degraded **Test** archives and the degraded and matching clean
**Evaluation** archives into the same launcher dataset directory. Install the
matching [OpenRestor scorer](https://github.com/vita-epfl/OpenRestor) with linked
submission support in the same Python environment. The pinned install requires Git:

```bash
python -m pip install -r requirements.txt
python -m pip install "openrestor @ git+https://github.com/vita-epfl/OpenRestor.git@2e6ad1f9a2e884dd970685288cedb5d0005388ba"
```

[Source code for this scorer revision](https://github.com/vita-epfl/OpenRestor/tree/2e6ad1f9a2e884dd970685288cedb5d0005388ba)

Connect your model and weights in `model.py` through the existing `restore` hook.
If you set `checkpoint` in the profile, read its path from the
`OPENRESTOR_CHECKPOINT` environment variable in your model adapter. The
identity example needs no checkpoint.

```bash
python local_evaluation.py --config benchmark.toml
```

The command restores all 100 Test inputs, scores all 2,389 Evaluation inputs
and verifies both files. For the example profile, submit
`outputs/simple-blind/noise/submission/upload/restored_test.zip` and
`outputs/simple-blind/noise/submission/upload/evaluation_metrics.json`.
Use the two files from the same export. The upload form detects their track and
class. The ZIP manifest and the report share a run ID and an adapter fingerprint
covering `model.py` and the declared checkpoint. The report also records the
checksum of the exact ZIP.

### Choose one class or the whole Synthetic Simple dataset

Keep the choice in the same `benchmark.toml` used for training preparation,
inference and evaluation.

| Profile setting | What the runner processes | What to upload |
| --- | --- | --- |
| `degradation_class = "noise"` | Noise only | That class's `upload/restored_test.zip` and `upload/evaluation_metrics.json` |
| `degradation_class = "all"` | All 19 degradation classes on the selected Simple track | One `submission.zip` containing every class export |

For the complete dataset, change the existing setting and run the same command.

```bash
# benchmark.toml
# track = "simple-blind"
# degradation_class = "all"
python local_evaluation.py --config benchmark.toml
```

With the example output root, the package is
`outputs/simple-blind/all/submission/submission.zip`. It contains 19 class folders,
each with its own Test ZIP, Evaluation JSON, unique run ID and linked checksum.
Each class covers 100 Test clips and 2,389 Evaluation clips. Select
**Submission package ZIP** when creating or updating a card on the site.
The uploader detects the track and all classes.

You can also upload any individual class from
`outputs/simple-blind/all/submission/CLASS/upload/`, or select several export
folders. Add them to the same model version and track. Updating an existing class
replaces that class's previous result. Overall becomes available once all 19
classes have complete, comparable results.

All-class runs use 19 times the source coverage and require all corresponding
degraded archives plus the shared clean Evaluation data. Classes run sequentially.
Completed class exports are validated and reused when you rerun the same command
after an interruption. A changed adapter or checkpoint requires a new output folder.
For Simple Blind, all classes use the same adapter and checkpoint fingerprint.
The class is supplied to the model only in Simple Informed.

The same `"all"` setting also prepares all Train classes or runs all classes for
`--split validation`, `test` or `evaluation`. The combined submission ZIP is
produced by the default `--split submission` command.
Synthetic Multiple Blind already has one combined-degradation set and one export.
Omit `degradation_class` for that track. Live Real keeps its separate inference flow.

Set `--output` to keep additional runs for the same track and class. With TAR
inputs, allow about 50 GB of additional space for extracted audio, restorations
and the final ZIP.

If you already have inference outputs, [the scorer's submission commands](https://github.com/vita-epfl/OpenRestor/blob/2e6ad1f9a2e884dd970685288cedb5d0005388ba/docs/local_evaluation_protocol.md)
can export metrics from your output manifest and check an existing ZIP and JSON.

## Run a published synthetic split

Download the TAR archives into the directory structure generated by the [dataset download launchers](https://vita-epfl.github.io/openrestor-site-mockup/designs/datasets.html). Use that folder as `dataset_root` in the shared profile and select the split with `--split`. The runner reads the archive manifests, extracts the selected WAVs into the output directory, and preserves clip IDs.

- **Test** uses all 100 degraded inputs for the chosen track and class. It produces a standalone `restored-test.zip` for local listening. Use the combined submission command for model-card exports.
- **Evaluation** uses all 2,389 degraded inputs for the chosen track and class. To score the paired outputs, also download the matching clean archives, install the [OpenRestor scorer](https://github.com/vita-epfl/OpenRestor), and pass `--metrics-config "/path/to/OpenRestor/configs/evaluation/metrics_v0_3.yaml"`. The command writes the scorer’s `metrics/scores.json` and detailed reports.
- **Validation** supports the small paired sample and local smoke checks with the optional scorer.

Use a dedicated output folder for each run. The restored WAVs and `restoration_outputs.jsonl` stay there. In the planned benchmark platform, the metrics file and restored Test ZIP are the result artifacts for the model card.

## Run Live Real

Use the [Live Real instructions](https://vita-epfl.github.io/openrestor-site-mockup/designs/datasets.html#ds-live) to reconstruct the selected split. Pass the output folder containing `clips/` as the dataset root, and pass the same downloaded manifest.

```bash
python local_evaluation.py --dataset-root ./live-real-test --track live-real --split test --live-manifest ./test.jsonl --output outputs/live-test
```

Live Real supports Test and Evaluation inference. Its unpaired scoring protocol is still provisional.

## Custom inference environments

`run_inference.py` also works with your own JSONL input. Each row has `id`, `degraded_path`, `sample_rate`, `channels` and `duration_seconds`. It reads `OPENRESTOR_INPUT_MANIFEST`, `OPENRESTOR_INPUT_ROOT`, `OPENRESTOR_OUTPUT_ROOT` and `OPENRESTOR_OUTPUT_MANIFEST`. Relative input paths resolve from the input root, and output paths in the output manifest resolve from that manifest.

The existing Dockerfile remains available for users who prefer to manage dependencies in a container. It runs the standalone `run_inference.py` interface with the same input and output mounts.
