# SQC-Guard: A Statistical Quality Control Based Monitoring Framework for NLP Pipelines

## 🚀 Introduction

SQC-Guard monitors batches of NLP reports, detects changes in the pipeline's behaviour and assigns reports to review tiers. This package implements the methods in the [SQC-Guard paper](https://doi.org/10.1007/978-3-032-37682-4_15). It provides a Python API, command-line tools and Docker/Podman build targets.

You can use the supplied NLP adapter with your own trained models, or connect an existing pipeline through the Python API. A synthetic example lets you explore the inputs and outputs without model downloads or custom data.

The workflow combines five stages:

1. Prepare chronological reports and a reference vocabulary.
2. Screen the baseline in Phase 0 and record review evidence.
3. Fit and lock statistical limits using shuffled Phase-I batches.
4. Monitor chronological Phase-II batches using individual charts and the Adaptive Baseline Reference Statistic (ABRS).
5. Explain flagged batches with signed MYT contributions and assign report-level IAS review tiers.

### How the framework works

SQC-Guard treats an NLP pipeline as a process whose behaviour can be measured over time. A change in report vocabulary, extraction behaviour or model confidence may propagate through several stages. Monitoring their joint behaviour helps identify unusual combinations of signals, including changes that remain within each metric's individual control limits.

![SQC-Guard framework: signals from relevance classification, diagnosis extraction, confirmed diagnosis and NLI verification form a multivariate process state vector, which feeds ABRS monitoring and IAS review triage.](docs/images/sqc-framework.png)

*Figure 2 from the [SQC-Guard paper](https://doi.org/10.1007/978-3-032-37682-4_15), rendered from the accepted manuscript's original artwork. First published in Lecture Notes in Computer Science, vol. 16949, pp. 250–267, 2027 by Springer Nature. The upper panel shows the monitored histopathology pipeline. The lower panel shows how its signals feed the monitoring framework. [Open the full-size figure](docs/images/sqc-framework.png).*

#### Representing pipeline behaviour

Each batch becomes a **Multivariate Process State Vector (MPSV)**: a set of measurements describing the inputs, individual model stages and agreement between stages. The supplied adapter collects these signal families:

| Signal family | Examples | What a change can help investigate |
|---|---|---|
| Input characteristics | Report length and out-of-vocabulary rate | Changes in report composition, terminology or preprocessing |
| Classification | Class proportions and confidence scores | Changes in relevance decisions or positive/negative findings |
| Entity extraction | Entity counts and extraction confidence | Changes in the amount or certainty of extracted information |
| Cross-stage consistency | NLI entailment, contradiction and neutral proportions | Changes in agreement between extracted and generated diagnoses |
| Language-model generation | Confidence, perplexity and entropy | Changes in the model's response to incoming reports |

The final vector contains the metrics eligible for the particular baseline, after screening and correlation selection. Its size can therefore differ between pipelines and datasets.

#### Establishing a reference and monitoring new batches

1. **Phase 0: assess the candidate baseline.** Inspect chronological outputs for distributional problems, restricted confidence ranges, dominant classes and temporal instability. Statistical checks and documented review evidence guide which signals are suitable for monitoring.
2. **Phase I: establish and lock the baseline.** Shuffle the baseline reports into batches, refine the reference using individual control-chart limits, and select eligible metrics. Exponentially weighted moving averages (EWMA) smooth the selected signals. The package fits their reference centre and Ledoit-Wolf covariance estimate, then derives an empirical ABRS upper control limit from the retained baseline.
3. **Phase II: monitor against that reference.** Process subsequent batches chronologically, keeping the fitted reference and limits fixed. Individual charts identify departures in particular metrics, while ABRS checks their joint behaviour. Either type of signal raises the combined batch flag.

**ABRS measures how far the batch's smoothed state lies from the reference, accounting for the baseline relationships between metrics.** The default EWMA weight is 0.1, and the upper control limit is the 99.73rd percentile of the fitted baseline scores. New batches update the smoothed state without automatically refitting the baseline. This gives reviewers a consistent reference for investigating sustained changes.

#### Explaining signals and directing review

For an ABRS alarm, the **MYT-inspired decomposition** assigns signed contributions to the metrics making up the squared score. It helps reviewers see which measurements account for the departure; negative contributions are possible because the measurements are correlated. These contributions guide investigation, while the underlying reports and pipeline stages provide the evidence needed to establish a cause.

The **Integrated Action Strategy (IAS)** combines the batch's ABRS status with each report's NLI result and confidence to assign four review tiers: **urgent review, priority review, logging or pass**. The current implementation uses those batch and report signals directly; MYT contributions are provided separately for investigation. A statistical signal identifies unusual behaviour, and review determines its significance for the task.

The monitoring layer can also receive outputs from another NLP pipeline through the Python adapter described below. Choose metrics that represent that pipeline's stages, establish its own reference history and define the review evidence relevant to its use.

## ⚡ Usage

Start in the directory containing this README, `pyproject.toml` and `Dockerfile`. This is a standalone repository with its own Git history. It contains the paper implementation, tests, examples and container definitions. No surrounding SQC checkout is required.

After [local installation](#run-without-podmandocker), run the offline example once in a new or empty directory. The installation steps include this command.

```sh
sqc-guard-example --output example-output-local
```

For containers, follow the installation commands below. The example writes `input_reports.csv`, `frozen_outputs.jsonl`, `example_config.json`, `expected_summary.json` and `ARTIFACTS.txt` into the chosen output directory. Ordinary run artifacts are inside its `workflow/` subdirectory; `example_validation.json` records the example checks. Use a fresh output directory for a new run.

The example generates 2,400 synthetic reports, with 1,440 baseline reports and 960 monitoring reports in batches of 30. It plants changes in report length and language-model perplexity. It checks the split, 32 monitoring batches, nonempty fitted coordinates, a positive control limit, at least one multivariate signal and report-level decisions. The baseline screening may exclude individual candidate metrics, as it does with your own data.

For your own NLP pipeline, follow the [inference workflow](#inference-workflow). For applications that already collect numerical metrics, see [monitoring different ML models](#monitoring-different-ml-models).

**Protect report data.** Use synthetic data for testing. Keep real reports, model weights, configuration, logs and outputs in access-controlled storage. The inference caches contain report text, identifiers, predictions and embeddings. Run summaries can also contain identifiers. Never upload those files as CI artifacts or attach them to public issues. Keep local inputs in `input/` and outputs in `results/`, which Git ignores. Use only trusted model files, configuration and saved baselines.

### Finetuning Workflow

SQC-Guard monitors a pipeline whose models you supply. Model training is performed separately. The bundled adapter uses two SetFit classifiers, GLiNER, a causal language model and an NLI classifier. See the [SetFit classification-head guide](https://huggingface.co/docs/setfit/how_to/classification_heads) and [GLiNER fine-tuning example](https://github.com/urchade/GLiNER/blob/main/examples/finetune.ipynb) for the respective training interfaces.

Prepare these model directories. Copy the template as shown below, then edit `local_config.json` for local use or `input/container_config.json` for mounted container paths.

| Configuration key           | Required model or tokenizer                                                           |
| --------------------------- | ------------------------------------------------------------------------------------- |
| `model_paths.st_relevance`  | SetFit relevance model with an embedding body and a head exposing `decision_function` |
| `model_paths.gliner`        | GLiNER entity-extraction model                                                        |
| `model_paths.st_positivity` | SetFit positive/negative classifier                                                   |
| `model_paths.tokenizer`     | Tokenizer compatible with the GLiNER model                                            |
| `model_paths.nli_model`     | Transformers text-classification model for entailment, neutral and contradiction      |
| `model_paths.llm_model`     | Causal language model and tokenizer in one directory                                  |

Use absolute model paths when running locally. Container paths refer to the container filesystem. Replace the `model_identity` placeholder with an identifier for the complete pipeline release. Include the model weights, preprocessing, label mappings and adapter revision in your versioning scheme. Give each release a separate output directory.

Canonical relevance labels are `Relevant` and `Non-Relevant`; positivity labels are `Positive` and `Negative`. Configure `relevance_label_map` or `positivity_label_map` if your model uses different labels. For example, `{"TRUE": "Relevant", "FALSE": "Non-Relevant"}` maps the relevance labels used by HistoReports. NLI labels must resolve to `Entailment`, `Neutral` and `Contradiction`; generic labels such as `LABEL_0` require an explicit `nli_label_map` based on your model's label order.

The adapter currently uses the diagnosis entity and prompts in `pipeline.py`. Review those conventions for your task, including how negative findings and absent extractions are represented. Weights and clinical datasets are not bundled.

### Inference Workflow

**Input.** Supply a CSV or TSV with one report per row:

| Default column | Meaning                                         | Example                                      |
| -------------- | ----------------------------------------------- | -------------------------------------------- |
| `Spec_ID`      | Unique, nonempty report identifier              | `report-001`                                 |
| `FullText`     | Report text                                     | `Synthetic tissue report for demonstration.` |
| `timestamp`    | Valid timestamp used for chronological ordering | `2026-01-01T09:00:00Z`                       |

```csv
Spec_ID,FullText,timestamp
report-001,Synthetic tissue report for demonstration.,2026-01-01T09:00:00Z
report-002,Another synthetic report for demonstration.,2026-01-01T10:00:00Z
```

These two rows illustrate the schema; they are too few to fit a baseline. The default workflow uses 30-report batches, a 60/40 chronological split and at least 20 retained Phase-I batches. Supply enough baseline history to remain above that minimum after refinement. Incomplete batch tails are buffered and their IDs recorded.

To use existing column names, pass `--id-column`, `--text-column` and `--timestamp-column`. XLSX input additionally requires the `excel` extra.

**Configuration and baseline review.** With the `inference` extra installed, prepare the input directory and copy the template once.

```sh
mkdir -p input
cp example_config.json local_config.json
```

Place your CSV at `input/reports.csv` and edit `local_config.json` with your model paths, model identity and label maps. You can supply `baseline_vocabulary` as a list of reference tokens. Otherwise the workflow builds it from baseline reports only, making baseline OOV zero. The selected vocabulary source is recorded.

The `phase0_review_evidence` entries cover calibration, severe bimodality, cross-component consistency and discriminative effect size. Each completed check needs `passed: true` and a nonempty `evidence` description from your review. The template starts unresolved. On an unresolved review, the run writes `phase0_report.json` and stops before fitting. Inspect it, complete the applicable review and rerun with `--resume` using the same data and model identity. Setting `phase0_require_review: false` permits exploration and explicitly records incomplete review.

```sh
sqc-guard --input input/reports.csv --config local_config.json --output results/first-run
```

After you document the completed review in `local_config.json`, resume the same run.

```sh
sqc-guard --input input/reports.csv --config local_config.json --output results/first-run --resume
```

Resume reuses complete inference batches and replays statistical fitting and monitoring from the beginning. Both phases are checked before earlier results are updated. A changed model identity, input text, label mapping, embedding dimension or cache checksum prevents reuse. Completing a review does not invalidate predictions.

The cache cannot detect weights replaced in place or changes inside a custom adapter. Update `model_identity` whenever those change. Use a new output directory for a new release or for caches written by older versions without checksums.

**Outputs.** Start with the run summary and batch monitoring results:

| File                                                     | What to inspect                                                                          |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `run_summary.json`                                       | Processed counts, selected metrics, UCL, alarm totals and review/monitoring completeness |
| `phase0_report.json`                                     | Screening results, excluded metrics and review evidence                                  |
| `monitoring_results.json`                                | ABRS, separate univariate/multivariate alarms and the combined batch flag                |
| `report_tiers.jsonl`                                     | Report-level IAS decisions; Tier 1 urgent, Tier 2 priority, Tier 3 logged, Tier 4 pass   |
| `myt_attributions.json`                                  | Signed metric contributions for ABRS signals                                             |
| `myt_matches.json`                                       | Similarity of the first five ABRS alarms to removed Phase-I profiles, where available   |
| `paper_config.json`, `baseline_objects.pkl`              | Saved configuration and locked baseline; load only trusted baseline files                |
| `baseline_processed.jsonl`, `monitoring_processed.jsonl` | Model outputs and associated inference-cache manifests                                   |
| `buffered_reports.json`                                  | Reports omitted from incomplete batches                                                  |

Use `--plots` with the `plots` extra for offline Plotly charts. Keep `plots/plotly.min.js` alongside the HTML files when moving them. MYT charts show signed contributions, which can be negative or exceed 100%.

**Restoring a saved baseline.** The CLI and `MonitoringConfig(path)` read JSON settings only. The CLI refits from cached predictions on resume. To restore a fitted analyzer through the Python API, use `MonitoringConfig("results/first-run/paper_config.json", load_trusted_baseline=True)` only with a configuration and pickle you control. Loading a pickle can execute code. The SHA-256 check detects a mismatch between the two files but cannot establish their origin. Restore or refit before saving a previously fitted configuration.

**Connect your existing NLP pipeline.** Pass a runner to `paper_sqc.application.run_workflow` using the `pipeline_runner` argument. Its `process_batch(batch)` method must return a pandas DataFrame with one row per input `report_id`. The application restores input text, timestamps and batch membership. The [executable adapter example](examples/run_example.py) implements this contract in `FrozenOutputPipeline` and calls it from `run_example`. The offline command above runs this code.

The standard metric inventory reads `pred_rel`, `conf_rel`, `ner_entity_count`, `avg_ner_conf`, `pred_pos`, `conf_pos`, `final_diagnosis_pred`, `nli_pred`, `nli_conf`, `llm_confidence_score`, `llm_perplexity` and `llm_avg_entropy`. Confidence values must be finite and in [0, 1]. Counts must be nonnegative. Embedding diagnostics additionally consume `embeddings_rel`, `embeddings_ner`, `embeddings_pos` and `embeddings_nli`. Match `embedding_dims` to your outputs. The full workflow uses NLP-specific Phase 0 checks and NLI results for report triage. Changing the metric list alone cannot replace those inputs.

### Monitoring different ML models

If your application already computes batch summaries, use [`SQCAnalyzer`](monitoring.py) directly. The model can run in a separate service. Only the numerical summaries need to reach the monitor. This route runs statistical fitting and monitoring. You supply the baseline review, metric definitions and response to alerts.

After installing the package, run the [two-model example](examples/monitor_models.py) without downloading any weights.

```sh
python -m paper_sqc.examples.monitor_models
```

Each model fits a separate baseline from 30 synthetic batches of 30 observations. The example then alternates between the two models. Both stable batches pass. The classifier flags a change from 15 to 28 positive predictions out of 30, and the regressor flags an increase in mean absolute error from 1.0 to 2.2. The JSON output includes each model's score (`ABRS`), control limit (`UCL_R`) and alarm flag (`Signal_SQCGuard`). A successful run reports `validation_passed` as `true`.

| Application | Example batch metric | When it is available |
| --- | --- | --- |
| Binary classifier | Fraction of predictions above a fixed threshold | At prediction time |
| Regressor | Mean absolute error in the target's units | Once true outcomes are available |
| Object detector | Detections per image at a fixed confidence threshold | At prediction time |

1. Choose a metric definition and a population for each model version. Route batches by that key in your application. Setting `model_identity` alone does not separate the in-memory state.
2. Create a separate configuration for each stream. The [classifier](examples/classifier.json) and [regressor](examples/regressor.json) templates define a proportion chart for `positive_rate` and an EWMA chart for `mae`, respectively. From the repository root, load one with `config = MonitoringConfig("examples/classifier.json")` and create `analyzer = SQCAnalyzer(config)`. Both classes are available from `paper_sqc`.
3. Call `analyzer.fit_batch_statistics(history)` with a pandas DataFrame of reviewed reference batches in the intended order. Supply a unique `batch_id`, the actual `batch_size` and one finite numeric column per metric. Use at least 30 observations per batch and enough history to retain at least 20 batches after screening. Check the selected `mpsv_components` before monitoring.
4. Pass each subsequent batch once, in time order, to the same analyzer. For example, `analyzer.monitor_batch_statistics({"positive_rate": 0.6}, batch_size=30)` represents 18 positive predictions. Check `monitoring_complete` and `unavailable_charts` before interpreting `Signal_SQCGuard`, `Signal_ABRS` and `Signal_Univariate`.

A change in prediction rate can reflect a change in the input population. Use labelled outcomes to investigate any loss of accuracy. When a new model goes live, run it alongside the old version on comparable inputs and establish its own reference. Keep delayed outcome metrics aligned with the original prediction batches.

## 📚 Installations

### Run without podman/docker

Use Python 3.11. From this package directory:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
sqc-guard --help
sqc-guard-example --output example-output-local
```

The commands above use a POSIX shell. For real model inference, install the optional libraries before following the [inference workflow](#inference-workflow).

```sh
python -m pip install '.[inference,plots,excel]'
```

The default installation includes the statistical workflow and example. The `inference` extra adds the NLP libraries; `plots` adds Plotly and `excel` adds XLSX support. The package name is `sqc-guard-paper`; its Python import is `paper_sqc`. Install from this source directory.

For source verification in an environment with the statistical dependencies:

```sh
mkdir -p results
python verify.py --report results/verification.json
```

`requirements-container.txt` pins the container statistical environment, including SciPy 1.11.4. `requirements-core.txt` records the earlier SciPy 1.11.0 environment used for the paper checks. Use the package installation above for a new environment. Validate the optional dependencies in `requirements-inference.txt` with your own weights.

### Run with podman/docker by mounting external volumes

The commands below use a Linux or macOS shell, from this package directory. Install your chosen container engine first. Docker needs a running engine and the Compose plugin for the Compose commands. [Podman's installation guide](https://podman.io/docs/installation) covers its supported platforms. Builds download dependencies; the example and test runs use local images with container networking disabled.

**Docker Compose example and tests.** Create an empty `example-output` directory, then build and run:

```sh
mkdir -p example-output
SQC_UID=$(id -u)
SQC_GID=$(id -g)
export SQC_UID SQC_GID
docker compose build example
docker compose run --rm example
docker compose run --rm test
```

Inspect `example-output/example_validation.json` and `example-output/workflow/run_summary.json` on the host. UID/GID settings keep output ownership aligned with your host account; creating the output directory first is required. The test service prints its results and does not mount the example output, so either service can run first. For a second independent example run, use another empty output directory with the direct command below. The example refuses a nonempty directory.

**Docker without Compose.** Build the same example target, run a fresh example, then run the tests without an output mount:

```sh
docker build --target example -t sqc-guard-paper:example .
mkdir -p example-output-2
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$(pwd)/example-output-2,dst=/output" \
  sqc-guard-paper:example
docker run --rm --network none --user "$(id -u):$(id -g)" \
  sqc-guard-paper:example python verify.py
```

**Podman example and tests.** Run Podman as your ordinary account. On native Linux, use rootless Podman. On macOS, install Podman using `brew install podman` or the [Podman installer](https://podman.io/docs/installation). Inspect `podman machine list`, run `podman machine init` only when creating your first machine and start a stopped machine with `podman machine start`. Keep this package and mounted directories in a location shared with the [Podman VM](https://docs.podman.io/en/latest/markdown/podman-machine.1.html). Check that `podman info` can reach the engine before building.

Build using the same Dockerfile. The fully qualified base image avoids an interactive registry choice:

```sh
podman build --target example \
  --build-arg PYTHON_IMAGE=docker.io/library/python:3.11.11-slim-bookworm \
  -t localhost/sqc-guard-paper:example .
SQC_PODMAN_LABEL=""
```

Keep `SQC_PODMAN_LABEL=""` on macOS or Linux without SELinux. On native Linux with SELinux enabled, set `SQC_PODMAN_LABEL=",Z"` before the following commands. `Z` relabels the dedicated mounted directories for private container access. The user namespace maps the rootless Podman account to the image's UID/GID 1000; `--user` selects that mapped account. On macOS the mapping applies to the VM account, so it does not assume your macOS UID matches the VM UID. See [Podman's user namespace and volume options](https://docs.podman.io/en/latest/markdown/podman-run.1.html#userns-mode).

```sh
mkdir -p podman-example-output
podman run --rm --pull=never --network none \
  --userns=keep-id:uid=1000,gid=1000 --user 1000:1000 \
  -v "$(pwd)/podman-example-output:/output:rw${SQC_PODMAN_LABEL}" \
  localhost/sqc-guard-paper:example
podman run --rm --pull=never --network none \
  --userns=keep-id:uid=1000,gid=1000 --user 1000:1000 \
  localhost/sqc-guard-paper:example python verify.py
```

Inspect `podman-example-output/example_validation.json` and `podman-example-output/workflow/run_summary.json`. For another run, create a new empty directory and replace the host path before `:/output` in the example command. The test command prints its results and needs no bind mount. The `--pull=never` option requires the image built above to be present locally.

**Real inference with Docker.** Build the separate CPU inference target. Prepare the mounted directories and copy the configuration template once:

```sh
docker build --target inference -t sqc-guard-paper:inference .
mkdir -p input models results/first-run
cp container_config.json input/container_config.json
```

Put `reports.csv` in `input/`. Place your models under `models/st_relevance_model`, `models/gliner_model`, `models/st_positivity_model`, `models/nli_model`, `models/tokenizer` and `models/tinyllama`, or edit the corresponding `/models/...` paths in `input/container_config.json`. Complete its model identity, label maps and review evidence.

```sh
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$(pwd)/models,dst=/models,readonly" \
  --mount "type=bind,src=$(pwd)/input,dst=/input,readonly" \
  --mount "type=bind,src=$(pwd)/results/first-run,dst=/output" \
  sqc-guard-paper:inference \
  --input /input/reports.csv --config /input/container_config.json --output /output
```

**Real inference with Podman.** Use the same populated `input/` and `models/` directories and edited `input/container_config.json` described above. If starting with Podman, create them with `mkdir -p input models` and copy the template with `cp container_config.json input/container_config.json` before editing it. Choose `SQC_PODMAN_LABEL` for your platform as in the example, then build and run:

```sh
podman build --target inference \
  --build-arg PYTHON_IMAGE=docker.io/library/python:3.11.11-slim-bookworm \
  -t localhost/sqc-guard-paper:inference .
mkdir -p results/podman-first-run
podman run --rm --pull=never \
  --userns=keep-id:uid=1000,gid=1000 --user 1000:1000 \
  -v "$(pwd)/models:/models:ro${SQC_PODMAN_LABEL}" \
  -v "$(pwd)/input:/input:ro${SQC_PODMAN_LABEL}" \
  -v "$(pwd)/results/podman-first-run:/output:rw${SQC_PODMAN_LABEL}" \
  localhost/sqc-guard-paper:inference \
  --input /input/reports.csv --config /input/container_config.json --output /output
```

For either engine, append `--resume` after the application arguments to reuse matching inference results after completing Phase-0 review. Keep the same output mount, input data and model identity. Use a new host output directory for a different experiment. Both inference commands mount models and inputs read-only and write results under the selected host output directory. Container networking remains available for real inference; fully local model assets can be run with `--network none` before the image name.

The image contains libraries and source code. Models and report data remain in mounted directories. Image builds need network access for dependencies; local model directories must include the assets their loaders require. GPU deployment is not configured by this CPU image.

## Testing and delivery

The [Verify SQC-Guard workflow](.github/workflows/verify.yml) runs on pushes and pull requests. It builds the example with Docker Compose and rootless Podman, runs the tests and both synthetic examples with container networking disabled and checks the output on the host. The package job checks README shell syntax, builds a source distribution and wheel, verifies the MIT licence and runs both installed examples outside the checkout. It also installs the `plots` and `excel` dependencies for the full test suite. A core-only environment skips those optional tests.

For a release candidate, select **Actions → Verify SQC-Guard → Run workflow** on the default branch. A manual run also builds both CPU inference images and checks the command line and installed dependencies without model weights. On success, download `sqc-guard-<commit SHA>` from the run's **Artifacts** section within 14 days. It contains the wheel, source archive and `SHA256SUMS`. Check the hashes with `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS. Publishing to PyPI, a container registry or GitHub Releases is a separate decision.

The checked-in `verification.json` and `packaging_verification.json` describe earlier test runs against the file hashes they record. See the workflow run for the commit under review. The synthetic checks use frozen predictions. They do not validate live model inference, establish clinical performance or reproduce the published experiment.

## 🤝 Acknowledgements

- **Great Ormond Street Hospital NHS Foundation Trust** and **Roche Products Ltd.** completed this project under a collaborative working agreement (M-GB-00026957 | June 2026).
- We thank **Dr Jonathan Kennedy** for sharing his clinical expertise with the team.
- We also thank the reviewers for their constructive comments, which helped us improve the paper.

## 🤝 Contributors

| Affiliation | Authors of the [SQC-Guard paper](https://doi.org/10.1007/978-3-032-37682-4_15) |
| --- | --- |
| Great Ormond Street Hospital for Children NHS Foundation Trust | Jaskaran Kawatra (corresponding author), Sanjana Rajamani, Sebin Sabu, Ewart Jonathan Sheldon, Nick James, John Booth, Alex Eze, Daniel Key, Shiren Patel, Neil Sebire and Pavithra Rajendran |
| Roche Products Ltd. | Alexandros Zenonos and Rebecca Pope |

## Citing & Authors

### Primary Citation

If you use SQC-Guard in your research, please cite our ECML PKDD 2026 paper.

Kawatra, J., et al. (2027). [SQC-Guard: A Statistical Quality Control Based Monitoring Framework for NLP Pipelines](https://doi.org/10.1007/978-3-032-37682-4_15). In M. Baratchi et al. (Eds.), *Machine Learning and Knowledge Discovery in Databases. Applied Data Science Track*. Lecture Notes in Computer Science, vol. 16949, pp. 250–267. Springer, Cham.

```bibtex
@inproceedings{kawatra2027sqcguard,
  author = {Kawatra, Jaskaran and
            Rajamani, Sanjana and
            Sabu, Sebin and
            Sheldon, Ewart Jonathan and
            James, Nick and
            Booth, John and
            Eze, Alex and
            Key, Daniel and
            Patel, Shiren and
            Zenonos, Alexandros and
            Pope, Rebecca and
            Sebire, Neil and
            Rajendran, Pavithra},
  editor = {Baratchi, Mitra and
            Bonchi, Francesco and
            Guidotti, Riccardo and
            Gullo, Francesco and
            Flach, Peter and
            Manco, Giuseppe and
            Spiliopoulou, Myra and
            Masciari, Elio},
  title = {{SQC-Guard}: A Statistical Quality Control Based Monitoring Framework for {NLP} Pipelines},
  booktitle = {Machine Learning and Knowledge Discovery in Databases. Applied Data Science Track},
  series = {Lecture Notes in Computer Science},
  volume = {16949},
  pages = {250--267},
  year = {2027},
  publisher = {Springer Nature Switzerland},
  address = {Cham},
  isbn = {978-3-032-37682-4},
  doi = {10.1007/978-3-032-37682-4_15},
  url = {https://doi.org/10.1007/978-3-032-37682-4_15}
}
```

### Related Work

- [HistoReports](https://github.com/gosh-dre/AIMedHealth2025_HistoReports), the paediatric histopathology NLP pipeline described in [Minimal Data Maximum Impact: Lessons Learned from Real-World Unstructured Data in Paediatric Care](https://proceedings.mlr.press/v281/kawatra25a.html).
- [SetFit](https://arxiv.org/abs/2209.11055), the few-shot classification approach used by the built-in adapter.
- [GLiNER](https://aclanthology.org/2024.naacl-long.300/), the entity extraction approach used by the built-in adapter.

### 📃 Licence

The SQC-Guard source code is licensed under the [MIT License](LICENSE).
