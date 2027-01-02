# FUCK™ — Failure Understanding & Classification Kit

**FUCK™** (full name: **Failure Understanding & Classification Kit**) is a general-purpose, modular failure analysis toolkit.

Its long-term objective is to accept failure information from different domains — software, infrastructure, industrial systems, networks, databases, and other systems — understand the supplied information, classify failures, identify anomalies, and eventually provide evidence-based explanations.

> **Development status:** Sprints 1–13 are implemented; Sprints 1–12 are owner-accepted. Sprint 8: owner-accepted 29 December 2026. Sprint 9: owner-accepted 31 December 2026. Sprint 10: owner-accepted 31 December 2026. Sprints 11 and 12: owner-accepted. Sprint 13: implemented and verified; pending owner acceptance. The package foundation, the `FailureRecord` data model and input validation, deterministic preprocessing (normalization, tokenization, keyword extraction, and `PreprocessingResult`), the deterministic rule engine foundation (`ClassificationRule`, `RuleEngine`, `RuleMatch`, and `ClassificationResult`), an initial bounded default failure taxonomy and rule library (`FailureCategory` and `DEFAULT_RULES`), deterministic rule-match evidence (`observed_tokens`, supporting `matched_tokens`, `other_matches`, and `selection_reason`), the optional supervised machine-learning engine (`fuckkit.ml`), the optional independent unsupervised anomaly-detection engine (`fuckkit.anomaly`), the root-cause analysis foundation (`fuckkit.root_cause`: immutable, validated `Evidence`, `HypothesisEvidence`, and `RootCauseHypothesis` models with explicit assessment-status and evidence-role semantics and provenance), the deterministic root-cause reasoning engine (`RootCauseReasoner` plus immutable assessment, contribution, ranking, and result models using a transparent unit evidence-balance heuristic), the root-cause explanation and reporting engine (`RootCauseReporter`, immutable reports, evidence traceability, ranking explanations, and explicit versioned JSON serialization), and the deterministic integration/orchestration layer (`fuckkit.integration`: `FailureAnalysisPipeline`, immutable `PipelineConfig` and results, and explicit stage outcomes) are implemented. Sprint 13 validates complete integration workflows end to end and hardens the Sprint 12 contracts with targeted preprocessing-result and failure-policy fixes; it adds no new engines, algorithms, report schema, public types, or fused decision logic. Sprints 14+ remain planned/not started and separately authorized. The default rule library is a small lexical starting point, not a comprehensive failure classification system. Rule matches and precedence reasons are lexical evidence only; ML probabilities and confidence are model-relative estimates within the built-in taxonomy, not calibrated real-world reliability or root-cause diagnoses. Anomaly results measure deviation relative to a caller-supplied reference dataset; an anomaly is not proof of an error, danger, severity, business impact, or root cause. Root-cause reasoning assesses only caller-supplied evidence roles with equal unit contributions; its integer comparative score is a transparent ranking heuristic, not a probability, confidence level, or proof of causation, and no `CONFIRMED` or `PROVEN` outcome exists. Root-cause reports restate those reasoning results with explicit identity, traceability, ranking, and limitations; they do not interpret evidence content or establish causation. Sprint 12 only coordinates existing engines and preserves their native outputs side by side; it adds no fused decision logic or new scoring, and Sprint 13 preserves those boundaries. Remediation, monitoring, fused rule/ML/anomaly decision logic, causal discovery, LLM reasoning, and diagnostic features beyond structured root-cause reporting and deterministic orchestration are **not** implemented.

## Table of Contents

- [Project Overview](#project-overview)
- [Long-Term Objectives](#long-term-objectives)
- [Current Development Status](#current-development-status)
- [Architecture Direction](#architecture-direction)
- [Technology Choices](#technology-choices)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Tests](#running-the-tests)
- [Usage](#usage)
- [Preprocessing](#preprocessing)
- [Rule-Based Classification](#rule-based-classification)
- [Initial Default Failure Taxonomy and Rule Library](#initial-default-failure-taxonomy-and-rule-library)
- [Machine Learning Classification](#machine-learning-classification)
- [Anomaly Detection](#anomaly-detection)
- [Root-Cause Analysis, Reasoning, and Reporting](#root-cause-analysis-reasoning-and-reporting)
- [Integration and Orchestration](#integration-and-orchestration)
- [Input Constraints](#input-constraints)
- [Current Limitations](#current-limitations)
- [Planned Development Roadmap](#planned-development-roadmap)

## Project Overview

FUCK™ is designed around a **modular, hybrid** analysis approach in which independent engines can be used separately or coordinated side by side:

- **Rule-based analysis** for deterministic, explainable checks.
- **Machine learning-based analysis** for pattern recognition where rules are insufficient.
- **Unsupervised anomaly detection** for deviation from a caller-supplied reference profile.
- **Evidence-based explanations** that connect outcomes back to the supplied failure information.
- **Deterministic integration** that optionally coordinates the independent engines without fusing their outputs into a new score or decision.

The current scope covers Sprints 1–13. Sprints 1–12 are implemented and owner-accepted (Sprint 8: owner-accepted 29 December 2026; Sprint 9 and 10: owner-accepted 31 December 2026; Sprints 11 and 12: owner-accepted). Sprint 13 is implemented and verified, pending owner acceptance. The toolkit can validate raw failure descriptions, preserve the original and validated text in an immutable `FailureRecord`, transform descriptions into deterministic normalized text, tokens, and keywords via an immutable `PreprocessingResult`, define explicit classification rules, evaluate them with `RuleEngine`, use a bounded initial `FailureCategory`/`DEFAULT_RULES` library, report deterministic rule-match evidence through immutable `ClassificationResult` values, independently train, evaluate, use, and save/load a supervised machine-learning classifier through `fuckkit.ml`, independently learn and apply an unsupervised anomaly-detection baseline through `fuckkit.anomaly`, represent potential root causes with traceable evidence through the immutable root-cause foundation in `fuckkit.root_cause`, assess and rank competing hypotheses through the deterministic `RootCauseReasoner` in the same package, and turn those reasoning results into immutable, evidence-traceable explanations and reports through `RootCauseReporter` (with explicit versioned JSON serialization). Sprint 12 adds `fuckkit.integration`, which deterministically orchestrates validation, preprocessing, optional rule classification, optional caller-supplied trained ML classifiers, optional caller-supplied fitted anomaly detectors, root-cause reasoning over caller-supplied hypotheses, and root-cause reporting. It preserves each engine's native output and provenance, explicitly records skipped/unavailable/failed stages, and never trains models, infers hypotheses from engine outputs, or fuses outputs into a new score or decision. Sprint 13 adds end-to-end workflow validation, edge/failure resilience tests, deterministic and bounded stress coverage, optional-dependency import-isolation checks, and limited Sprint 12 contract hardening without changing engine behavior or output schemas. Sprints 14+ remain planned/not started and separately authorized. Rule matches, supporting tokens, observed tokens, and precedence reasons are lexical evidence only; no confidence score, causal claim, or root-cause diagnosis is produced by the rule engine. ML predictions expose class probabilities and a model-relative confidence value, but those are not calibrated real-world reliability or root-cause claims. Anomaly results describe how strongly a description deviates from a reference dataset; they do not label it as erroneous, dangerous, severe, or causal. The root-cause foundation stores caller-supplied hypotheses, evidence, roles, and categorical statuses; the Sprint 10 reasoning engine derives contributions, separate reasoning statuses, deterministic rankings, ties, and explanations only from those supplied roles and associations; and the Sprint 11 reporting engine restates validated reasoning results with complete evidence traceability, ranking explanations, summaries, and explicit limitations. None of these root-cause stages performs causal discovery, text-based reliability inference, or probability estimation, and comparative scores are not proof of causation. The rule, ML, anomaly, and root-cause engines remain independent; Sprint 12 coordinates them only when selected, does not add decision fusion, and does not implement automated remediation, monitoring, or diagnostic features beyond structured root-cause reporting and deterministic orchestration.

## Long-Term Objectives

- Accept failure information from varied domains and systems.
- Validate, preprocess, and structure raw failure descriptions into consistent representations.
- Classify failures and identify anomalies using hybrid rule-based and machine learning methods.
- Provide evidence-based explanations for analysis outcomes.

## Current Development Status

| Area | Part / Sprint | Status |
| --- | --- | --- |
| Project foundation, packaging, test setup | Part I — Sprint 1 | Complete — owner accepted |
| `FailureRecord` data model and input validation | Part I — Sprint 2 | Complete — owner accepted |
| Preprocessing and structuring | Part I — Sprint 3 | Complete — owner accepted |
| Rule-based classification foundation | Part I — Sprint 4 | Complete — owner accepted |
| Initial failure taxonomy and default rule library | Part I — Sprint 5 | Complete — owner accepted |
| Rule-match evidence and ambiguity reporting | Part I — Sprint 6 | Complete — owner accepted |
| Supervised machine-learning engine | Part I — Sprint 7 | Complete — owner accepted (optional `ml` extra) |
| Unsupervised anomaly-detection engine | Part I — Sprint 8 | Complete — owner accepted 29 December 2026 (optional `ml` extra) |
| Root-cause analysis foundation (hypotheses and evidence models) | Part V — Sprint 9 | Complete — owner accepted 31 December 2026 |
| Deterministic root-cause reasoning, assessment, ranking, ties, and explanations | Part V — Sprint 10 | Complete — owner accepted 31 December 2026 |
| Root-cause explanation and reporting engine (immutable reports, traceability, ranking explanations, explicit JSON) | Part V — Sprint 11 | Complete — owner accepted |
| Integration foundation and deterministic orchestration (`FailureAnalysisPipeline`, explicit stage results, optional-stage availability, partial completion) | Integration — Sprint 12 | Complete — owner accepted |
| End-to-end workflow validation and integration hardening (workflows A–F, edge/failure resilience, cross-engine contracts, determinism, bounded stress, optional-dependency isolation) | Integration — Sprint 13 | Complete — implemented and verified; pending owner acceptance |
| Causal discovery, LLM reasoning, fused rule/ML/anomaly decision logic, remediation, monitoring, diagnostics beyond root-cause reporting and deterministic orchestration | Later parts | Not started |

Current version: **0.1.0** (pre-alpha).

## Architecture Direction

Responsibilities are separated by module so that later sprints can extend the toolkit without concentrating logic in one place:

| Module | Responsibility |
| --- | --- |
| `fuckkit.models` | Structured data representation (`FailureRecord`, `ClassificationStatus`, `RuleMatch`, `ClassificationResult` with observed-token evidence and precedence explanation). |
| `fuckkit.validation` | Input validation and validation exceptions. |
| `fuckkit.preprocessing` | Deterministic normalization, tokenization, keyword extraction, and `PreprocessingResult`. |
| `fuckkit.rules` | Immutable `ClassificationRule` definitions and deterministic `RuleEngine` evaluation. |
| `fuckkit.default_rules` | Bounded initial `FailureCategory` taxonomy and immutable `DEFAULT_RULES` collection. |
| `fuckkit.ml` | Optional, independent supervised ML engine: validated training data (`data`), model configuration (`config`), preprocessing-based feature extraction (`features`), lazy optional-dependency access (`dependencies`), stratified splitting and evaluated metrics (`evaluation`), prediction results (`results`), `MLClassifier` (`engine`), explicit artifact persistence (`persistence`), and ML exceptions (`errors`). |
| `fuckkit.anomaly` | Optional, independent unsupervised anomaly-detection engine: validated unlabelled reference data (`data`), configuration (`config`), preprocessing-based TF-IDF profile features (`features`), lazy optional-dependency access (`dependencies`), `AnomalyDetector` (`engine`), immutable anomaly results (`results`), independently labelled evaluation helpers (`evaluation`), explicit versioned artifact persistence (`persistence`), and anomaly exceptions (`errors`). |
| `fuckkit.root_cause` | Root-cause analysis, reasoning, and reporting: immutable evidence (`Evidence`, `EvidenceType`, `EvidenceRole`), hypothesis-evidence association (`HypothesisEvidence`), immutable hypothesis model (`RootCauseHypothesis`, `HypothesisStatus`), domain validation (`validation`), root-cause exceptions (`errors`), stateless deterministic `RootCauseReasoner` (`reasoning`), immutable contribution, assessment, ranking, tie, and explanation results (`results`), immutable report models and traceability (`reports`), stateless deterministic `RootCauseReporter` (`reporting`), and explicit versioned standard-library JSON serialization (`serialization`). No causal discovery or external inference is implemented. |
| `fuckkit.integration` | Deterministic integration and orchestration foundation: immutable, validated `PipelineConfig` (`config`), `PipelineStage`, `StageStatus`, `StageReason`, and `FailurePolicy` enums (`enums`), integration exceptions (`errors`), immutable `StageResult` and `FailureAnalysisResult` contracts (`results`), and `FailureAnalysisPipeline` (`pipeline`). It coordinates existing engines through their public APIs without reimplementing, retraining, fusing, or replacing their outputs. |
| `fuckkit.cli` | Reserved for future CLI functionality; only a placeholder `main` entry point exists. |

Dependencies flow in one direction: `validation` has no internal dependencies, `models` uses `validation`, `preprocessing` uses both `models` and `validation`, `rules` uses `models` and `preprocessing`, and `default_rules` uses `rules` (and the standard library only otherwise). `fuckkit.ml` depends only on lower-level validation, taxonomy, preprocessing, and failure-record modules; it never imports or invokes `RuleEngine`. `fuckkit.anomaly` independently reuses validation, preprocessing conventions, and failure records; it never imports or invokes `RuleEngine` or `MLClassifier`, never consumes classification labels or confidence, and has no combined classification/anomaly decision logic. `fuckkit.root_cause` uses only the standard library and the existing validation helpers; it never imports or invokes `RuleEngine`, `MLClassifier`, or `AnomalyDetector`. Its Sprint 9 models and validation are unchanged; its Sprint 10 `RootCauseReasoner` evaluates only the association roles already stored in `RootCauseHypothesis` objects using a fixed unit evidence-balance heuristic and produces separate immutable results without mutating inputs; its Sprint 11 `RootCauseReporter` consumes only an already validated `ReasoningResult` and produces an immutable `RootCauseReport` without re-running reasoning or changing rankings. `fuckkit.root_cause` serialization uses only the standard-library `json` module and does not modify Sprint 9/10 models or APIs. `fuckkit.integration` depends on the existing engines and models through their documented public APIs; no lower-level engine imports the integration package, so the dependency direction remains acyclic. `FailureAnalysisPipeline` always runs validation and preprocessing first, then selected optional stages in fixed canonical order, preserves each completed engine's native output and provenance, and accepts root-cause hypotheses only as explicit per-call inputs (never derived from rule, ML, or anomaly outputs). Importing `fuckkit.integration` uses only the standard library and existing modules; it never imports NumPy, SciPy, or scikit-learn, and selecting an ML or anomaly stage without a supplied ready engine produces an explicit unavailable result without loading optional dependencies. Scikit-learn is imported lazily inside ML and anomaly operations, so importing `fuckkit`, `fuckkit.ml`, `fuckkit.anomaly`, `fuckkit.root_cause`, or `fuckkit.integration` does not require the optional `ml` extra. Public names are re-exported through `__init__.py`, including the separate ML, anomaly, root-cause, and integration public interfaces. Neither lower layer imports a higher one, so there are no circular imports. Preprocessing integrates with `FailureRecord` via `preprocess(record)`, and the rule engine consumes `PreprocessingResult` and returns `ClassificationResult`, giving a one-way data flow: `FailureRecord → preprocess() → PreprocessingResult → RuleEngine.evaluate() → ClassificationResult`. The ML engine separately maps validated `TrainingExample`/`str`/`FailureRecord` inputs through preprocessing to feature tokens, a fitted scikit-learn `Pipeline`, held-out `EvaluationResult` values, and `PredictionResult` values. The anomaly engine maps unlabelled reference descriptions and query `str`/`FailureRecord` inputs through the same preprocessing tokens to a fitted TF-IDF profile, isolation-forest and profile-novelty features, calibrated boundaries, and immutable `AnomalyResult` values. The root-cause foundation stores independent `Evidence` records, `HypothesisEvidence` associations with explicit roles, and `RootCauseHypothesis` values with explicit categorical statuses. `RootCauseReasoner.evaluate()` maps those hypotheses and links to immutable `EvidenceContribution`, `HypothesisAssessment`, `HypothesisRanking`, and `ReasoningResult` values; `RootCauseReporter.generate()` maps a `ReasoningResult` to an immutable `RootCauseReport`; and explicit serialization maps a report to and from schema-v1 JSON without touching the other engines. The root-cause pipeline has no automated data flow into or out of the other engines; Sprint 12 orchestration calls it only with caller-supplied hypotheses and explicit source text, without feeding classification or anomaly results into root-cause reasoning. `RuleEngine.evaluate()` also records the actual observed tokens and keywords on the result as auxiliary evidence. The existing `FailureRecord` and `PreprocessingResult` fields, validation behavior, preprocessing behavior, rule-engine public behavior, ML behavior, anomaly behavior, and root-cause behavior remain unchanged. Sprint 13 keeps this architecture intact: it adds no engine behavior and hardens only narrow integration edges (readiness-probe failures under the configured failure policy, precise root-cause input-error propagation, and deterministic preprocessing-stage verification in integrated results).

The `fuck` console script entry point is registered in `pyproject.toml` and points to `fuckkit.cli:main`. It currently prints a notice that the CLI is not implemented yet; ML, anomaly, root-cause, and integration functionality are available through the Python API only.

## Technology Choices

- **Python 3.11+** as the minimum supported Python version. Local development and verification ran on **Python 3.15.2** with pytest 9.2.0 on Windows.
- **Standard library only** for the base runtime; validation, preprocessing, rule-engine, root-cause, and integration orchestration features require no third-party packages.
- **Optional ML/anomaly dependencies** through the `ml` extra: `scikit-learn>=1.5`. The local verification environment installed `scikit-learn 1.10.0` from native `cp315` wheels (with NumPy 2.5.5, SciPy 1.18.1, joblib 1.6.0, threadpoolctl 3.8.0, narwhals 2.31.0, and cloudpickle 3.1.3). Other Python/scikit-learn combinations are not executed by this project's local verification; scikit-learn is imported only lazily when ML or anomaly operations requiring it are performed.
- **dataclasses** for immutable, slotted models: `FailureRecord`, `PreprocessingResult`, `ClassificationRule`, `RuleMatch`, `ClassificationResult`, `MLModelConfig`, `TrainingExample`, `TrainingDataset`, `ClassProbability`, `PredictionResult`, `PerClassMetrics`, `EvaluationResult`, `TrainingSplit`, `AnomalyModelConfig`, `ReferenceDataset`, `AnomalyResult`, `AnomalyEvaluationExample`, `AnomalyEvaluationResult`, `Evidence`, `HypothesisEvidence`, and `RootCauseHypothesis`, plus Sprint 10 `EvidenceContribution`, `HypothesisAssessment`, `HypothesisRanking`, and `ReasoningResult`, plus Sprint 11 `EvidenceTrace`, `HypothesisExplanation`, `RankingExplanation`, `ReportSummary`, and `RootCauseReport`, plus Sprint 12 `PipelineConfig`, `StageResult`, and `FailureAnalysisResult`; `RuleEngine`, `MLClassifier`, and `AnomalyDetector` hold immutable configuration/rules with explicit validation, `RootCauseReasoner` and `RootCauseReporter` are stateless, and `FailureAnalysisPipeline` holds its immutable configuration and optional engines without training or fitting them. `EvidenceType`, `EvidenceRole`, and `HypothesisStatus` are string enums with explicit Sprint 9 semantics; `ReasoningStatus` and `RankingStatus` are separate string enums for Sprint 10 results; `PipelineStage`, `StageStatus`, `StageReason`, and `FailurePolicy` are separate string enums for Sprint 12 orchestration. Rule precedence explanations and anomaly score components are deterministic computed values, not probabilities or causal diagnoses. Sprint 9 root-cause hypotheses deliberately have no numerical confidence field; the Sprint 10 integer comparative score is a transparent unit evidence-count heuristic, not a probability, confidence level, or proof; Sprint 11 report explanations are derived from those scores, statuses, associations, and rankings and add no new scoring inference. Sprint 12 stage results preserve native engine values and add no score, probability, or causal interpretation. Sprint 13 adds no public types, serialization contracts, scoring, or model behavior; it adds validation tests and targeted integration hardening only. Reports use explicit standard-library `json` serialization with a versioned schema and strict validation rather than a dependency or automatic persistence.
- **Regular expressions** (`re` from the standard library) for lightweight tokenization. Rule matching uses exact whole-token membership, not regular expressions.
- **Explicit data rules** (`ClassificationRule`): plain immutable values with deterministic membership checks. No `eval()`, arbitrary expressions, callbacks, or dynamic code execution are involved in rule evaluation.
- **scikit-learn `Pipeline`** (optional ML extra): a TF-IDF vectorizer with a picklable custom analyzer over preprocessing keywords combined with L2-regularized logistic regression (`solver="lbfgs"`, `class_weight="balanced"` by default). Configuration is validated by `MLModelConfig`; token n-grams are expanded by the analyzer so `ngram_range` is honored. Model artifacts use a versioned header plus pickle and are explicitly saved only to caller-supplied local paths.
- **scikit-learn `IsolationForest` with TF-IDF profile features** (optional ML extra): the anomaly engine fits one shared TF-IDF vectorizer over token-distinct effective reference keywords, represents each description with full-centroid `centroid_novelty` and normalized `token_rarity` using an implicit orthogonal out-of-vocabulary subspace, and calibrates one joint threshold from deterministic five-fold out-of-fold combined isolation/profile-novelty scores before fitting the final isolation forest. `AnomalyModelConfig` validates `n_estimators`, `max_samples`, `contamination`, and `random_state`. Anomaly artifacts use a separate `FUCKANOMALY` format version 2 header plus pickle and are explicitly saved only to caller-supplied local paths.
- **`StrEnum` taxonomy** (`FailureCategory`): a small stable vocabulary of lowercase category identifiers used by the built-in rules and required for ML training labels; custom rule categories remain free-form because `ClassificationRule.category` is intentionally free-form.
- **setuptools** (PEP 517/518 build backend) configured through `pyproject.toml`, with a `src` package layout.
- **pytest** as the test framework (development dependency only).

No external NLP, embedding, or data-science library beyond the optional scikit-learn ML stack is installed or required at this stage.

## Project Structure

```text
FUCK/
├── src/
│   └── fuckkit/
│       ├── __init__.py        # Public package API and version
│       ├── cli.py             # Placeholder CLI entry point (future sprint)
│       ├── default_rules.py   # Initial FailureCategory taxonomy and DEFAULT_RULES
│       ├── models.py          # FailureRecord and classification result models
│       ├── preprocessing.py   # Normalization, tokenization, keywords, result
│       ├── rules.py           # ClassificationRule and deterministic RuleEngine
│       ├── validation.py      # validate_description and exceptions
│       ├── ml/
│       │   ├── __init__.py      # Separate ML public API
│       │   ├── config.py        # MLModelConfig validation and defaults
│       │   ├── data.py          # TrainingExample/Dataset and data validation
│       │   ├── dependencies.py  # Lazy scikit-learn imports and pipeline builder
│       │   ├── engine.py        # MLClassifier train/evaluate/predict/save/load
│       │   ├── errors.py        # ML exception hierarchy
│       │   ├── evaluation.py    # Stratified splitting and structured metrics
│       │   ├── features.py      # Preprocessing-based feature tokens/analyzer
│       │   ├── persistence.py   # Versioned artifact save/load validation
│       │   └── results.py       # ClassProbability and PredictionResult
│       ├── anomaly/
│       │   ├── __init__.py      # Separate anomaly public API
│       │   ├── config.py        # AnomalyModelConfig validation and defaults
│       │   ├── data.py          # ReferenceDataset validation and de-duplication
│       │   ├── dependencies.py  # Lazy scikit-learn imports for anomaly scoring
│       │   ├── engine.py        # AnomalyDetector fit/predict/evaluate/save/load
│       │   ├── errors.py        # Anomaly exception hierarchy
│       │   ├── evaluation.py    # Independently labelled anomaly evaluation
│       │   ├── features.py      # Preprocessing tokens and TF-IDF profile features
│       │   ├── persistence.py   # Versioned anomaly artifact save/load validation
│       │   ├── results.py       # AnomalyResult, status, and decision semantics
│       │   └── state.py         # Internal fitted profile state
│       ├── root_cause/
│       │   ├── __init__.py      # Separate root-cause public API
│       │   ├── enums.py         # EvidenceType, EvidenceRole, HypothesisStatus
│       │   ├── errors.py        # Root-cause, reasoning, report exception hierarchy
│       │   ├── models.py        # Evidence, HypothesisEvidence, RootCauseHypothesis
│       │   ├── reasoning.py     # Stateless deterministic RootCauseReasoner
│       │   ├── reporting.py     # Stateless deterministic RootCauseReporter
│       │   ├── reports.py       # Immutable report, trace, ranking, and summary models
│       │   ├── results.py       # Reasoning enums, contributions, assessments, rankings
│       │   ├── serialization.py # Explicit versioned JSON report serialization
│       │   └── validation.py    # Internal model validation helpers
│       └── integration/
│           ├── __init__.py      # Separate integration/orchestration public API
│           ├── config.py        # PipelineConfig, stage order and selection constants
│           ├── enums.py         # PipelineStage, StageStatus, StageReason, FailurePolicy
│           ├── errors.py        # Integration exception hierarchy
│           ├── pipeline.py      # FailureAnalysisPipeline orchestration
│           └── results.py       # Immutable StageResult and FailureAnalysisResult
├── tests/
│   ├── conftest.py            # Deterministic synthetic ML/anomaly test fixtures
│   ├── test_anomaly_core.py   # Config, data, features, inference, evaluation
│   ├── test_anomaly_methodology.py  # Revised anomaly methodology/calibration
│   ├── test_anomaly_persistence.py  # Explicit anomaly save/load validation
│   ├── test_anomaly_public_api.py  # Anomaly public API and workflow tests
│   ├── test_default_rules.py  # Taxonomy and default rule library tests
│   ├── test_evidence.py       # Classification evidence and ambiguity tests
│   ├── test_integration_config_results.py  # Config, stage, and result contracts
│   ├── test_integration_pipeline.py  # Pipeline execution, availability, failures, E2E
│   ├── test_integration_public_api.py  # Integration exports, isolation, packaging
│   ├── test_integration_workflows.py  # Sprint 13 workflows A–F and cross-engine contracts
│   ├── test_integration_resilience.py  # Sprint 13 edge, failure, determinism, stress, isolation
│   ├── test_ml_config_results.py  # ML config, results, and error hierarchy
│   ├── test_ml_data.py        # ML training-data validation and preparation
│   ├── test_ml_evaluation.py  # Stratified splitting and held-out metrics
│   ├── test_ml_features.py    # Feature token extraction and preservation
│   ├── test_ml_persistence.py # Explicit save/load and artifact validation
│   ├── test_ml_public_api.py  # Public imports, dependency, integration tests
│   ├── test_ml_training.py    # Supervised training, prediction, reproducibility
│   ├── test_models.py         # FailureRecord tests
│   ├── test_preprocessing.py  # Preprocessing tests
│   ├── test_root_cause_models.py  # Sprint 9 hypothesis/evidence model tests
│   ├── test_root_cause_public_api.py  # Sprint 9 exports and import isolation
│   ├── test_root_cause_reasoning.py   # Sprint 10 engine, results, rankings, edge cases
│   ├── test_root_cause_reasoning_public_api.py  # Sprint 10 exports and regressions
│   ├── test_root_cause_reporting.py   # Sprint 11 reports, explanations, ranking, APIs
│   ├── test_root_cause_reporting_serialization.py  # Explicit JSON schema/round trips
│   ├── test_rules.py          # Rule engine and classification result tests
│   └── test_validation.py     # Input validation tests
├── examples/                  # Reserved for usage examples
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Installation

### Prerequisites

- Python 3.11 or newer.

### Recommended: virtual environment

Create and activate a virtual environment from the repository root:

```bash
python -m venv .venv
```

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the package in editable mode with development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Alternatively, install from `requirements.txt` (editable install plus pytest):

```bash
python -m pip install -r requirements.txt
```

For runtime use only, without test dependencies:

```bash
python -m pip install -e .
```

### Optional Machine-Learning and Anomaly Dependencies

The supervised ML engine in `fuckkit.ml` and the unsupervised anomaly-detection engine in `fuckkit.anomaly` are optional and share the same `ml` extra. The base install above still supports validation, preprocessing, the deterministic rule engine, the default taxonomy, and evidence APIs without scikit-learn. To enable ML training, evaluation, prediction, and artifact loading or anomaly fitting, detection, evaluation, and artifact loading, install the `ml` extra:

```bash
python -m pip install -e ".[ml]"
```

To install development/test dependencies together with ML dependencies:

```bash
python -m pip install -e ".[dev,ml]"
```

The only direct optional dependency is `scikit-learn>=1.5`; NumPy, SciPy, joblib, and other supporting packages are installed transitively by pip. In the local verification environment on **Python 3.15.2** (Windows), `pip install -e ".[dev,ml]"` installed `scikit-learn 1.10.0` from a native `cp315` Windows wheel. Base functionality, `import fuckkit`, `import fuckkit.ml`, `import fuckkit.anomaly`, `import fuckkit.root_cause`, and `import fuckkit.integration` do not import scikit-learn; the root-cause package (models, reasoning, reporting, and serialization) and integration layer use only the standard library and existing validation helpers, and an orchestration run using only validation, preprocessing, rule classification, and root-cause stages also runs without optional dependencies. Sprint 13 verifies this in an isolated subprocess with no site-packages available: rule-only and root-cause-only workflows, report serialization, unconfigured/untrained unavailable stages, missing-dependency unavailable stages, and the existing `MLDependencyError`/`AnomalyDependencyError` errors all work without importing NumPy, SciPy, or scikit-learn. If an ML operation is called without the `ml` extra installed, it raises `MLDependencyError`; if an anomaly operation requiring scikit-learn is called, it raises `AnomalyDependencyError`; both include the install command instead of failing obscurely. `requirements.txt` intentionally covers the base editable install and development/test tooling only; use the `ml` extra for ML and anomaly dependencies.

## Running the Tests

Install `.[dev,ml]` to run the complete suite including all ML and anomaly training/evaluation/persistence tests and the root-cause model tests, then run from the repository root:

```bash
python -m pytest
```

The suite covers input validation (`tests/test_validation.py`), the data models (`tests/test_models.py`), preprocessing (`tests/test_preprocessing.py`), the rule engine and classification results (`tests/test_rules.py`), the initial taxonomy and default rule library (`tests/test_default_rules.py`), and rule-match evidence and ambiguity reporting (`tests/test_evidence.py`). The ML tests cover training-data validation (`tests/test_ml_data.py`), feature extraction and technical-token preservation (`tests/test_ml_features.py`), configuration/result/exception validation (`tests/test_ml_config_results.py`), training and prediction (`tests/test_ml_training.py`), stratified splitting and held-out evaluation (`tests/test_ml_evaluation.py`), explicit persistence and artifact validation (`tests/test_ml_persistence.py`), and public imports, lazy optional-dependency behavior, rule-engine regression, and end-to-end workflow (`tests/test_ml_public_api.py`). The anomaly tests cover configuration, reference-data validation, feature extraction and technical-token preservation, fitting, reproducibility, inference, result semantics, separately labelled evaluation, explicit persistence and artifact validation, lazy optional-dependency behavior, independence from both classification engines, and public API/full workflow (`tests/test_anomaly_core.py`, `tests/test_anomaly_methodology.py`, `tests/test_anomaly_persistence.py`, `tests/test_anomaly_public_api.py`). The root-cause foundation tests cover enum values, evidence validation and provenance, evidence-to-hypothesis role associations, hypothesis validation and status/evidence consistency, duplicate evidence-reference rejection, immutability, public exports, import isolation, and regression compatibility (`tests/test_root_cause_models.py`, `tests/test_root_cause_public_api.py`). The Sprint 10 reasoning tests cover result-model validation and immutability, contribution calculations, all evidence profiles, explanations, deterministic ranking and competition ranks, top and lower ties, no-hypothesis and single-hypothesis cases, reused evidence, duplicate hypothesis/evidence identifiers, custom evidence types, invalid inputs/results, repeated execution, large collections, public exports, lazy ML import isolation, CLI stability, and Sprint 1–9 regression behavior (`tests/test_root_cause_reasoning.py`, `tests/test_root_cause_reasoning_public_api.py`). Sprint 11 reporting tests cover empty, single, multiple, and large hypothesis sets; all four reasoning statuses; contextual evidence exclusion; complete evidence traceability and reused evidence; unique leaders, tied leaders, non-leading hypotheses, competition ranks, score differences, and all-zero ties; per-hypothesis and report limitations; narrative non-interpretation of evidence content and rationale; deterministic ordering, immutability, value equality, and hashability; report/reporter validation failures and wrong types; public exports, error hierarchy, and lazy optional-dependency isolation; and explicit schema-v1 dictionary/JSON round trips with strict malformed-input rejection for wrong keys, types, enums, duplicates, ordering, associations, summaries, rankings, non-finite numbers, and invalid JSON (`tests/test_root_cause_reporting.py`, `tests/test_root_cause_reporting_serialization.py`). Sprint 12 integration tests cover configuration validation, immutability, stage/reason consistency, result cross-validation and malformed construction (`tests/test_integration_config_results.py`); deterministic default and full end-to-end pipeline runs, invalid/empty/unmatched inputs, missing/untrained/unavailable engines, dependency errors, no-hypothesis and reporting-prerequisite skips, partial completion, unselected-engine isolation, failure-policy recording/reraise with exception identity, report JSON round trips, determinism, and immutability (`tests/test_integration_pipeline.py`); and public exports and error hierarchy, isolated subprocess import checks with no NumPy/SciPy/scikit-learn, existing-engine regression, and package-discovery/layout checks (`tests/test_integration_public_api.py`). Sprint 13 adds end-to-end workflow tests for rule-only, trained-ML-only, fitted-anomaly-only, root-cause reasoning/reporting, the combined full pipeline, and mixed partial execution under both failure policies, with spies/doubles checking native object identity/types, original-description preservation, canonical stage order, unselected-stage isolation, caller-owned engine immutability, and repeated-call consistency (`tests/test_integration_workflows.py`), plus edge/resilience tests covering maximum-length, Unicode, technical, and whitespace-varied descriptions, unmatched rules, real insufficient-data fit failures, empty/duplicate hypotheses, conflicting/tied/insufficient evidence, dependency-unavailable and readiness-probe errors, invalid native engine outputs, tampered preprocessing results, malformed report serialization, every valid stage-selection combination, repeated long-input/many-hypothesis stress, and standalone subprocess workflows with optional ML packages unavailable (`tests/test_integration_resilience.py`). Tests that require scikit-learn skip if the optional `ml` extra is not installed; the suite uses only deterministic synthetic fixtures and no internet access or external datasets.

## Usage

### Validating a Failure Description

```python
from fuckkit import validate_description

raw = "  Pump P-17 overheated (92 °C).\n"
text = validate_description(raw)
print(repr(text))  # 'Pump P-17 overheated (92 °C).'
```

Validation trims surrounding whitespace and preserves case, punctuation, internal whitespace, line breaks, and Unicode content.

Invalid input raises a clear exception:

```python
from fuckkit import (
    DescriptionTooLongError,
    EmptyDescriptionError,
    NonAlphanumericDescriptionError,
    validate_description,
)

try:
    validate_description("   \n\t")
except EmptyDescriptionError as exc:
    print(exc)  # description must not contain only whitespace

try:
    validate_description("a" * 10_001)
except DescriptionTooLongError as exc:
    print(exc)  # description must not exceed 10,000 characters after trimming (got 10,001)

try:
    validate_description("!!! --- ???")
except NonAlphanumericDescriptionError as exc:
    print(exc)  # description must contain at least one alphanumeric character

try:
    validate_description(123)  # type: ignore[arg-type]
except TypeError as exc:
    print(exc)  # description must be a str, got int
```

### Creating a Failure Record

`FailureRecord.from_description` validates the input and keeps both the exact original text and the validated text:

```python
from fuckkit import FailureRecord

raw = "  Database connection refused after 3 retries.\n"
record = FailureRecord.from_description(raw)

print(repr(record.original_description))
# '  Database connection refused after 3 retries.\n'

print(repr(record.validated_description))
# 'Database connection refused after 3 retries.'
```

`FailureRecord` is an immutable (frozen) dataclass with two fields: `original_description` and `validated_description`. It remains focused on preserving input text; preprocessing output is represented separately by the immutable `PreprocessingResult` returned from `preprocess()`.

### Preprocessing a Failure Description

`preprocess()` accepts either a description string or a `FailureRecord` and returns an immutable `PreprocessingResult`:

```python
from fuckkit import FailureRecord, preprocess

raw = "  The HTTP server   returned 404 on 10.0.0.1;\tretry=3.\n"
result = preprocess(raw)

result.original_description
# '  The HTTP server   returned 404 on 10.0.0.1;\tretry=3.\n'
result.validated_description
# 'The HTTP server   returned 404 on 10.0.0.1;\tretry=3.'
result.normalized_description
# 'The HTTP server returned 404 on 10.0.0.1; retry=3.'
result.tokens
# ('The', 'HTTP', 'server', 'returned', '404', 'on', '10.0.0.1', 'retry=3')
result.keywords
# ('HTTP', 'server', 'returned', '404', '10.0.0.1', 'retry=3')

record = FailureRecord.from_description(raw)
preprocess(record) == result  # True; preprocess also accepts a FailureRecord
```

### Preprocessing Helpers and Custom Stopwords

The underlying steps are available as small, deterministic functions:

```python
from fuckkit import extract_keywords, normalize_description, tokenize

normalize_description("  Disk\tfailure\n")
# 'Disk failure'

tokens = tokenize("ERR_CONNECTION_RESET on 10.0.0.1 (timeout=5000ms)")
# ('ERR_CONNECTION_RESET', 'on', '10.0.0.1', 'timeout=5000ms')

extract_keywords(tokens)
# ('ERR_CONNECTION_RESET', '10.0.0.1', 'timeout=5000ms')

extract_keywords(tokens, stopwords={"on", "10.0.0.1"})
# ('ERR_CONNECTION_RESET', 'timeout=5000ms')
```

Custom `stopwords` replace `DEFAULT_STOPWORDS`; pass an empty collection to disable stopword filtering. Invalid inputs raise `TypeError` or the corresponding validation exception.

### Classifying with Demonstration Rules

`RuleEngine` evaluates immutable `ClassificationRule` definitions against a `PreprocessingResult` and returns an immutable `ClassificationResult`:

```python
from fuckkit import (
    ClassificationRule,
    ClassificationStatus,
    FailureRecord,
    RuleEngine,
    preprocess,
)

# Demonstration rules only. This is a minimal usage example, not a
# built-in or comprehensive failure-classification rule library.
engine = RuleEngine(
    [
        ClassificationRule(
            rule_id="demo-db-connection-refused",
            category="database",
            description="Demonstration: database connection refused.",
            required_tokens=("database", "connection", "refused"),
            excluded_tokens=("timeout",),
            priority=5,
        ),
        ClassificationRule(
            rule_id="demo-timeout",
            category="network",
            description="Demonstration: a timeout was reported.",
            required_tokens=("timeout",),
            priority=3,
        ),
    ]
)

record = FailureRecord.from_description(
    "  Database connection refused after 3 retries.\n"
)
result = engine.evaluate(preprocess(record))

result.status is ClassificationStatus.MATCHED  # True
result.category                                 # 'database'
result.matched_rule_id                          # 'demo-db-connection-refused'
result.selected_match.matched_tokens
# ('Database', 'connection', 'refused')
result.other_matches                            # ()
result.observed_tokens
# ('Database', 'connection', 'refused', 'after', '3', 'retries')
result.selection_reason
# "Selected 'demo-db-connection-refused': only matching rule."
```

When no rule matches, the result is explicitly unmatched and no category is invented; only actual observed tokens are retained as available evidence:

```python
unmatched = engine.evaluate(preprocess("Disk usage at 95% on /dev/sda."))

unmatched.status is ClassificationStatus.UNMATCHED  # True
unmatched.category                                  # None
unmatched.matched_rule_id                           # None
unmatched.matches                                   # ()
unmatched.selected_match                            # None
unmatched.observed_tokens
# ('Disk', 'usage', 'at', '95', 'on', '/dev/sda')
unmatched.selection_reason                          # 'No rule matched.'
```

## Preprocessing

Preprocessing is implemented in `fuckkit.preprocessing` using only the Python standard library. It turns failure descriptions into deterministic structured representations consumed by the rule engine and the ML engine's feature extraction. It does not classify failures, detect anomalies, or produce diagnoses.

### Validation vs. Preprocessing

| Aspect | Validation | Preprocessing |
| --- | --- | --- |
| Entry points | `validate_description()` | `preprocess()`, `normalize_description()`, `tokenize()`, `extract_keywords()` |
| Purpose | Decide whether input is acceptable and trim surrounding whitespace. | Derive normalized text, tokens, and keywords for analysis. |
| Output | A validated `str`. | An immutable `PreprocessingResult` (or `str` / `tuple[str, ...]` from helper functions). |
| Whitespace | Trims leading and trailing whitespace only; internal whitespace and line breaks are preserved exactly. | The normalized form collapses every whitespace run (spaces, tabs, newlines, Unicode whitespace) into one space. Original and validated text remain available unchanged. |
| Case, punctuation, identifiers | Preserved exactly. | Preserved in normalized text. Tokens keep case, numbers, and internal technical connectors; surrounding punctuation is dropped from tokens. |
| Failure handling | Raises `TypeError` or `DescriptionValidationError` subclasses. | Re-applies validation and raises the same exceptions; invalid `preprocess()` source types raise `TypeError`. |

Preprocessing never replaces the original description. `original_description` remains verbatim, `validated_description` is preserved alongside it, and only `normalized_description`, `tokens`, and `keywords` are derived.

### What Preprocessing Does

1. **Normalization** (`normalize_description(description)`): validates the description (so invalid input raises the same errors as Sprint 2), removes leading and trailing whitespace, and collapses every internal run of whitespace into a single space. It never lowercases text and never removes punctuation, numbers, identifiers, or technical symbols. It is deterministic and idempotent.
2. **Tokenization** (`tokenize(description)`): validates and normalizes the description, then extracts tokens with a lightweight regular-expression tokenizer. Tokens preserve letter case and numeric information, and keep common technical connectors inside a token: underscores, dots, hyphens, slashes, colons, at signs, plus signs, equals signs, and bracketed alphanumeric segments such as `[08006]`. A leading slash is kept for paths such as `/dev/sda`. Separating punctuation around tokens is discarded. This is a lexical helper, not a programming-language parser.
3. **Keyword extraction** (`extract_keywords(tokens, stopwords=None)`): processes tokens in order, strips surrounding whitespace, skips tokens without alphanumeric characters, removes stopwords case-insensitively, and removes duplicates case-insensitively so the first spelling wins. Numbers, identifiers, and technical terms are kept unless explicitly listed as stopwords.
4. **Structuring** (`preprocess(source, stopwords=None)`): validates the input, runs normalization, tokenization, and keyword extraction, and returns an immutable `PreprocessingResult`. `source` may be a description string (raw or already validated) or a `FailureRecord`; for a record, the original description is preserved verbatim and the record's validated description is re-validated.

### Tokenization Examples

| Input | Tokens |
| --- | --- |
| `HTTP 404` | `('HTTP', '404')` |
| `ERR_CONNECTION_RESET` | `('ERR_CONNECTION_RESET',)` |
| `SQLSTATE[08006]` | `('SQLSTATE[08006]',)` |
| `NullPointerException` | `('NullPointerException',)` |
| `v2.0` | `('v2.0',)` |
| `10.0.0.1` | `('10.0.0.1',)` |
| `timeout=5000ms` | `('timeout=5000ms',)` |
| `connection refused` | `('connection', 'refused')` |

### Stopwords

`DEFAULT_STOPWORDS` is a `frozenset` of common English function words: articles and determiners, basic prepositions, coordinating conjunctions, forms of *be*, *have*, and *do*, pronouns, and a few common adverbs. It deliberately excludes domain terms such as `error`, `failure`, and `timeout`, negations such as `not` and `no`, and temporal or relational words such as `after`; filtering is kept conservative.

Pass `stopwords=...` to `extract_keywords()` or `preprocess()` to replace the default set with your own iterable of words. Matching is case-insensitive. Passing an empty collection disables stopword filtering. Stopwords are matched against whole tokens, not substrings: filtering `in` does not remove `index`, and filtering `timeout` does not remove `timeout=5000ms`.

### Result and Retained Information

`PreprocessingResult` is a frozen, slotted dataclass whose sequence fields are tuples; preprocessing never mutates the caller's input or the result.

| Field | Type | Content retained |
| --- | --- | --- |
| `original_description` | `str` | The exact text supplied by the caller, including surrounding whitespace. |
| `validated_description` | `str` | The description after validation, with surrounding whitespace trimmed. |
| `normalized_description` | `str` | The validated description with all whitespace runs collapsed to single spaces. Case, punctuation, numbers, identifiers, and technical symbols are preserved. |
| `tokens` | `tuple[str, ...]` | Tokens in order of appearance, preserving case, numbers, identifiers, error codes, IP-address and version-like strings, and technical connectors. |
| `keywords` | `tuple[str, ...]` | Deduplicated tokens in first-occurrence order after stopword filtering. |

## Rule-Based Classification

Rule-based classification is implemented in `fuckkit.rules` and `fuckkit.models`. It provides the deterministic, explainable side of FUCK™'s hybrid analysis direction: callers define explicit rules as plain immutable data, and the engine evaluates them against a `PreprocessingResult`. Sprint 4 provides the rule representation, engine, and immutable result models. Sprint 5 adds the bounded initial taxonomy and default rule library in `fuckkit.default_rules`; it is a starting point for common lexical cues, not a comprehensive failure classification system. Sprint 6 adds actual observed-token evidence and deterministic precedence explanations to `ClassificationResult`, without adding confidence scores or causal claims. Rules in the example above are explicitly **demonstration rules**. See [Initial Default Failure Taxonomy and Rule Library](#initial-default-failure-taxonomy-and-rule-library) for the built-in library.

### Rule Representation

`ClassificationRule` is a frozen, slotted dataclass with six inspectable fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `rule_id` | `str` | Unique rule identifier. `RuleEngine` rejects duplicate IDs using exact string equality. |
| `category` | `str` | Failure category assigned when the rule matches. |
| `description` | `str` | Human-readable description of what the rule detects. |
| `required_tokens` | `frozenset[str]` | Non-empty set of terms that must all be present. |
| `excluded_tokens` | `frozenset[str]` | Terms of which none may be present; defaults to an empty set. |
| `priority` | `int` | Evaluation precedence; higher values win. Defaults to `0`; booleans are rejected. |

Rule construction validates and normalizes the definition:

- `rule_id`, `category`, and `description` must be non-empty strings; surrounding whitespace is stripped.
- `required_tokens` and `excluded_tokens` accept any iterable of strings except a single string, and are stored as immutable `frozenset` instances. `required_tokens` must contain at least one term.
- Each term has surrounding whitespace stripped, must contain no internal whitespace, and must contain at least one alphanumeric character. Case-insensitive duplicate terms within a collection and case-insensitive overlap between required and excluded terms are rejected.
- Rules are plain data: no expressions are evaluated and no callbacks or dynamic code are executed. `"R-1"` and `"r-1"` are distinct rule IDs; category names are free-form strings.

### Evaluation Semantics

`RuleEngine(rules=())` stores its own immutable tuple of rules and exposes it as `engine.rules`. Duplicate `rule_id` values, non-rule items, and non-iterable rule collections are rejected. `RuleEngine.evaluate(preprocessing_result)` accepts a `PreprocessingResult` whose original description is a string and whose `tokens` and `keywords` are tuples of strings; other inputs raise `TypeError`.

Matching is deterministic, whole-token, and case-insensitive:

1. Terms are compared against the union of `preprocessing_result.tokens` and `preprocessing_result.keywords`. For results produced by `preprocess()`, `keywords` is a filtered, deduplicated subset of `tokens`, so every token is visible to rules, including stopwords.
2. Comparison uses Unicode case folding (`str.casefold()`): `Timeout` matches `timeout`, and `Überhitzung` matches `überhitzung`. Observed token spellings are preserved in match evidence.
3. Matching is exact whole-token membership only. There is no substring matching, stemming, lemmatization, wildcard matching, regular-expression matching, negation parsing, or natural-language inference. For example, a rule term `timeout` does not match the token `timeout=5000ms` or `timeouts`; `disk` does not match `disk-0`; `error` does not match `errors`.
4. A rule matches exactly when every term in `required_tokens` is present and no term in `excluded_tokens` is present.
5. All rules are evaluated independently. Matching rules are ordered by descending `priority`, with ties broken by ascending `rule_id` using standard Python string ordering (for example, `"Rule-1"` < `"rule-10"` < `"rule-2"`). The first match is selected. Results are independent of the order in which rules were supplied to the engine.
6. For each matching rule, `RuleMatch.matched_tokens` contains the observed token/keyword spellings that satisfied its required terms, deduplicated case-insensitively and ordered by first appearance in the observed tokens and keywords (not by the rule's set order). Unrelated tokens are ignored.

Evaluation is a pure deterministic operation over the engine's immutable rules and the supplied `PreprocessingResult`: it does not mutate either input and uses no hidden global state. An empty engine or a set of non-matching rules is a normal case, not an error.

### Classification Results

`RuleEngine.evaluate()` returns an immutable, slotted `ClassificationResult`:

| Field or property | Type | Meaning |
| --- | --- | --- |
| `original_description` | `str` | Original description from the preprocessing result, preserved verbatim. |
| `status` | `ClassificationStatus` | `ClassificationStatus.MATCHED` or `ClassificationStatus.UNMATCHED`. |
| `category` | `str` or `None` | Category of the selected (highest-precedence) matching rule, or `None` when unmatched. |
| `matched_rule_id` | `str` or `None` | Rule ID of the selected matching rule, or `None` when unmatched. |
| `matches` | `tuple[RuleMatch, ...]` | All matching rules in precedence order (selected rule first); empty when unmatched. |
| `selected_match` | `RuleMatch` or `None` | Property for the first entry in `matches`, or `None` when unmatched. |
| `other_matches` | `tuple[RuleMatch, ...]` | Property for all entries in `matches` after the selected one, in precedence order. |
| `observed_tokens` | `tuple[str, ...]` | Actual unique token and keyword spellings considered during evaluation, in first-appearance order, preserving first observed spelling. Engine-produced results include this evidence for matched and unmatched outcomes; direct construction defaults it to `()`. Excluded from equality comparisons for backward compatibility. |
| `selection_reason` | `str` | Property giving a deterministic explanation of rule precedence (or `"No rule matched."` when unmatched). It describes ordering policy only and is not a confidence score or root-cause diagnosis. |

Each `RuleMatch` is also an immutable, slotted dataclass exposing `rule_id`, `category`, `description`, `priority`, and `matched_tokens`. For a matching rule, `matched_tokens` is the supporting evidence: the actual observed token or keyword spellings that satisfied that rule's required terms. It contains no rule-authored placeholder text and no excluded tokens. `ClassificationResult` enforces its consistency invariants: an unmatched result cannot carry a category, matched rule ID, or matches; a matched result must contain at least one match whose category and rule ID agree with the result's `category` and `matched_rule_id`; `observed_tokens` must be a tuple of strings. The trailing `observed_tokens` field defaults to `()` and is excluded from equality comparisons so results built with the original five constructor fields retain their existing equality behavior.

### Evidence and Ambiguity Resolution

Every result reports only evidence that was actually evaluated:

- **Matching rule and category:** `matched_rule_id` and `category` identify the selected rule, while `selected_match` exposes its `rule_id`, `category`, `description`, and `priority`.
- **Supporting required tokens:** `selected_match.matched_tokens` lists the actual observed token/keyword spellings satisfying that rule's required terms, in first-appearance order. Each entry in `other_matches` similarly carries its own `matched_tokens`.
- **Other matching rules:** `matches` retains every matching rule in precedence order; `other_matches` contains all matches after the selected one.
- **Precedence reason:** `selection_reason` deterministically states whether the selected rule was the only match, won on higher priority, or won an equal-priority tie by ascending `rule_id`.
- **Available unmatched evidence:** Engine-produced matched and unmatched results both expose `observed_tokens`, the unique token/keyword spellings actually examined. An unmatched result has no matches invented and reports `selection_reason` as `"No rule matched."`.

`selection_reason` formats are deterministic:

- Unmatched: `"No rule matched."`
- Single match: `"Selected '<rule_id>': only matching rule."`
- Higher priority: `"Selected '<rule_id>': higher priority than N other matching rule(s) (P > nextP)."`
- Equal-priority tie: `"Selected '<rule_id>': highest priority (P) tied with N other matching rule(s); smaller rule_id sorts first ('<rule_id>' < '<next_rule_id>')."`
- For a manually constructed result whose stored matches are not in precedence order, the property falls back to identifying the first entry in `matches` rather than asserting a false priority comparison.

Ambiguity is resolved deterministically from stored rule definitions and observed tokens:

| Situation | Deterministic behavior | Reported evidence |
| --- | --- | --- |
| Multiple matches with different priorities | Highest `priority` is selected; all matches remain sorted by descending priority. | Selected match, ordered `other_matches`, priorities, and the higher-priority `selection_reason`. |
| Multiple matches with equal priority | Ascending `rule_id` using standard Python string ordering selects the first; all tied matches remain present. | `selection_reason` names the tie and compares the selected `rule_id` with the next tied `rule_id`. |
| Related categories or same-category rules | Precedence does not merge categories or suppress alternatives; each `RuleMatch` keeps its own category and priority. | Selected category plus each match's category in `matches` and `other_matches`. |
| Required and excluded tokens both present | The rule does not match and is omitted from `matches` and `other_matches`; a lower-precedence eligible rule may be selected instead. | `observed_tokens` still shows the actual tokens present; the excluded rule is absent from match evidence. |
| No rule matches | The result is explicitly unmatched with no category, rule ID, confidence, or fabricated match. | `observed_tokens` and `"No rule matched."`; `matches` is `()`. |

A high priority is a deterministic ordering policy, not evidence of greater probability, severity, or causal importance. Different rules and categories may match the same description; lexical token matches only support that the supplied text contains the matched terms. They do not prove an underlying root cause.

### Unmatched Behavior

When the rule collection is empty or no rule matches, evaluation returns an explicit unmatched result: `status` is `ClassificationStatus.UNMATCHED`, `category` and `matched_rule_id` are `None`, `matches` is `()`, `selected_match` is `None`, and `other_matches` is `()`. `selection_reason` is `"No rule matched."` and engine-produced results still expose the actual `observed_tokens` considered; direct construction defaults `observed_tokens` to `()`. No fallback category is invented, and ordinary non-matches do not raise an exception. `original_description` is still preserved verbatim. Invalid engine inputs raise `TypeError` instead. Near-miss or excluded-rule diagnostics are not included.

`ClassificationStatus` is a string enum with the values `"matched"` and `"unmatched"`. Rule-based results contain no confidence score, no machine-learning fields, and no root-cause diagnosis; those capabilities are outside Sprints 4–6.

## Initial Default Failure Taxonomy and Rule Library

`fuckkit.default_rules` provides the initial built-in vocabulary and a bounded, inspectable starting collection for common software and infrastructure failures. The public package exports `FailureCategory` and `DEFAULT_RULES`. This library is intentionally an **initial bounded collection**: it is not exhaustive, not a complete failure ontology, and not a root-cause detector.

### Failure Categories

`FailureCategory` is a `StrEnum` of eight stable lowercase identifiers:

| Category value | Illustrative lexical cues |
| --- | --- |
| `network_connectivity` | `connection refused`, `connection reset`, `network unreachable` |
| `timeout` | `timeout`, `timed out`, `deadline exceeded` |
| `authentication_authorization` | `access denied`, `authentication failed`, `invalid credentials`, `login failed` |
| `database_connectivity` | `database connection failed`, `database connection refused`, `database unreachable` |
| `resource_exhaustion` | `disk full`, `no space`, `OOM`, `out of memory` |
| `application_runtime` | `traceback`, `NullPointerException`, `unhandled exception`, unmatched `exception` |
| `configuration` | `configuration error`, `configuration invalid`, `configuration missing`, `configuration validation failed` |
| `input_data_validation` | `field required`, `invalid input`, `missing field`, `validation error`, `validation failed` |

These examples illustrate the lexicon; matching still uses whole-token, case-insensitive membership only. For example, `timeout=5000ms` is one token and does not match the term `timeout`, and `errors` does not match `error`.

### Default Rule Collection

`DEFAULT_RULES` is an immutable tuple of 30 `ClassificationRule` instances covering all eight categories. Each rule has a unique `rule_id`, a category value from `FailureCategory`, a description, explicit required tokens, deliberate optional exclusions, and a priority from a consistent specificity band:

| Required-token count | Priority band |
| --- | --- |
| 1 | `40` |
| 2 | `60` |
| 3 or more | `80` |

Rules use only plain immutable data and exact token membership; there are no expressions, callbacks, dynamic execution, or hidden state. `DEFAULT_RULES` can be inspected directly (for example, `DEFAULT_RULES[0].required_tokens` or `rule.description`). Two deliberate exclusion patterns keep cues scoped:

- `runtime-exception` requires `exception` but excludes `handled` and `expected`; `runtime-unhandled-exception` has higher priority and requires both `unhandled` and `exception`.
- The five `input_*` rules exclude `configuration` and `config`, so configuration-related descriptions are not misclassified as input validation; configuration rules classify those cues instead.

Priority and tie resolution are the same as the engine semantics above: higher priority wins; equal priority is resolved by ascending `rule_id`. `RuleEngine()` still defaults to an empty rule collection for backward compatibility. Use `RuleEngine(DEFAULT_RULES)` explicitly (or combine `DEFAULT_RULES` with custom rules).

### Using the Default Rules

```python
from fuckkit import (
    DEFAULT_RULES,
    ClassificationStatus,
    RuleEngine,
    preprocess,
)

engine = RuleEngine(DEFAULT_RULES)
result = engine.evaluate(preprocess("Database connection refused"))

result.status is ClassificationStatus.MATCHED  # True
result.category                                 # 'database_connectivity'
result.matched_rule_id                          # 'database-connection-refused'
result.selected_match.matched_tokens
# ('Database', 'connection', 'refused')
[match.rule_id for match in result.matches]
# ['database-connection-refused', 'network-connection-refused']
result.observed_tokens
# ('Database', 'connection', 'refused')
result.selection_reason
# "Selected 'database-connection-refused': higher priority than 1 "
# "other matching rule (80 > 60)."
```

The database rule wins because its priority is `80`, higher than the network rule's `60`. Both matches remain inspectable in `matches`; `selected_match` is the first and `other_matches` contains the rest. For each match, `matched_tokens` contains only the observed spellings satisfying that rule's required terms, while `observed_tokens` contains all actual observed token/keyword spellings considered.

Equal priorities are resolved deterministically without treating the choice as a root cause:

```python
tie = engine.evaluate(preprocess("Login authentication failed"))

tie.matched_rule_id  # 'auth-authentication-failed'
[match.rule_id for match in tie.matches]
# ['auth-authentication-failed', 'auth-login-failed']
[match.priority for match in tie.matches]  # [60, 60]
tie.observed_tokens
# ('Login', 'authentication', 'failed')
tie.selection_reason
# "Selected 'auth-authentication-failed': highest priority (60) tied "
# "with 1 other matching rule; smaller rule_id sorts first "
# "('auth-authentication-failed' < 'auth-login-failed')."
```

Unmatched descriptions return an explicit unmatched result rather than inventing a category:

```python
unmatched = engine.evaluate(preprocess("Host unreachable"))
unmatched.status is ClassificationStatus.UNMATCHED  # True
unmatched.category                                  # None
unmatched.matched_rule_id                           # None
unmatched.matches                                   # ()
unmatched.observed_tokens                           # ('Host', 'unreachable')
unmatched.selection_reason                          # 'No rule matched.'

excluded = engine.evaluate(preprocess("Exception handled successfully"))
excluded.status is ClassificationStatus.UNMATCHED  # True
excluded.observed_tokens
# ('Exception', 'handled', 'successfully')
excluded.selection_reason                           # 'No rule matched.'
```

Here `Host unreachable` is a deliberate gap in this bounded library, and `Exception handled successfully` is unmatched because the `runtime-exception` rule excludes `handled`.

### Extending or Overriding the Default Rules

Custom rules are still ordinary `ClassificationRule` values. Combine them with `DEFAULT_RULES` to extend coverage or override precedence; a custom priority higher than a default rule's priority wins, and duplicate `rule_id` values are rejected by `RuleEngine`:

```python
from fuckkit import (
    DEFAULT_RULES,
    ClassificationRule,
    FailureCategory,
    RuleEngine,
    preprocess,
)

custom = ClassificationRule(
    rule_id="custom-host-unreachable",
    category=FailureCategory.NETWORK_CONNECTIVITY.value,
    description="Custom demonstration: host was reported as unreachable.",
    required_tokens=("host", "unreachable"),
    priority=60,
)
engine = RuleEngine((*DEFAULT_RULES, custom))
result = engine.evaluate(preprocess("Host unreachable"))

result.matched_rule_id  # 'custom-host-unreachable'
result.category         # 'network_connectivity'
```

Custom categories remain free-form strings; only the built-in `DEFAULT_RULES` use `FailureCategory` values.

### Purpose and Limits

The initial library provides a deterministic, explainable baseline for recognisable software and infrastructure failure wording. It distinguishes its scope from a future comprehensive rule system: it has only 30 lexical rules, no morphological or multilingual expansion, no negation parsing beyond explicit exclusions, no semantic inference, no confidence scores, and no domain-specific coverage beyond the cues listed above. A lexical match is evidence that the description contains the required terms; it does not prove the underlying root cause.

## Machine Learning Classification

Sprint 7 adds an optional, supervised machine-learning engine in `fuckkit.ml`; its public names are also re-exported from `fuckkit`. It is deliberately **separate** from the deterministic rule engine: it never invokes `RuleEngine`, never learns from rule-engine labels, does not combine rule and ML decisions, and has no fused decision logic. Sprint 12's separate `fuckkit.integration` layer can run a caller-supplied trained `MLClassifier` alongside other engines and records its native `PredictionResult` unchanged; it never merges rule and ML outputs or uses one to alter the other. The ML engine learns category patterns only from caller-supplied labelled descriptions using the existing eight-category `FailureCategory` taxonomy, and predictions come from the trained statistical model rather than hardcoded category mappings.

### Preparing Labelled Training Data

`TrainingExample` is an immutable record with two fields: `description` and `label`.

- `TrainingExample.from_description(description, label)` validates immediately. The description is validated and trimmed by the existing `validate_description()` rules (type, non-empty, maximum length 10,000, at least one alphanumeric character). The label may be a `FailureCategory` member or its exact string value; surrounding whitespace is trimmed and the canonical lowercase string label is stored.
- Direct `TrainingExample(description, label)` construction stores raw fields without validation, mirroring `FailureRecord`; `prepare_training_data()` always re-validates every record before use.
- Supported labels are exactly the eight `FailureCategory` values: `network_connectivity`, `timeout`, `authentication_authorization`, `database_connectivity`, `resource_exhaustion`, `application_runtime`, `configuration`, and `input_data_validation`. Missing, empty, non-string, or unknown labels raise `InvalidLabelError`; invalid descriptions raise `InvalidTrainingExampleError`.
- `prepare_training_data(examples)` accepts any iterable of `TrainingExample` records (not a single example or string), validates and trims every field, and returns an immutable `TrainingDataset` with `examples`, `duplicates_removed`, `size`, `labels`, and `class_counts`.
- **Duplicate handling:** exact duplicates after validation (same canonical description and same label) are dropped, keeping the first occurrence and counting the removals in `duplicates_removed`. If the same validated description appears with two different labels, `ConflictingTrainingLabelsError` is raised rather than silently choosing a label.
- **Minimum representation:** after de-duplication, at least **two distinct labels** and at least **two unique examples per label** are required (`MIN_DISTINCT_LABELS = 2`, `MIN_EXAMPLES_PER_CLASS = 2`). Empty input raises `EmptyTrainingDataError`; too few labels or under-represented labels raise `InsufficientTrainingDataError`.

All examples in this README and the test suite are clearly marked synthetic demonstration data; FUCK ships no built-in real-world training dataset. Do not train on rule-engine output labels and present the resulting accuracy as independent ML performance.

```python
from fuckkit import FailureCategory, TrainingExample, prepare_training_data

# Synthetic demonstration examples only — not real-world data.
examples = [
    TrainingExample.from_description(
        "request timeout after 5000ms", FailureCategory.TIMEOUT
    ),
    TrainingExample.from_description(
        "deadline exceeded while waiting", FailureCategory.TIMEOUT
    ),
    TrainingExample.from_description(
        "database connection failed", FailureCategory.DATABASE_CONNECTIVITY
    ),
    TrainingExample.from_description(
        "database unreachable", FailureCategory.DATABASE_CONNECTIVITY
    ),
]
dataset = prepare_training_data(examples)

dataset.size          # 4
dataset.duplicates_removed  # 0
dataset.labels        # ('database_connectivity', 'timeout')
dataset.class_counts  # {'database_connectivity': 2, 'timeout': 2}
```

### Feature Extraction and Technical Tokens

The ML engine does not replace the existing preprocessing pipeline. `extract_feature_tokens(source)` runs `preprocess(source)` (accepting `str` or `FailureRecord`), takes `PreprocessingResult.keywords`, and case-folds each whole token for case-insensitive learning. Stopwords are therefore removed and duplicate keywords collapse, while technical punctuation, digits, identifiers, and connectors inside a token remain intact. The trained pipeline uses this same feature extraction through a picklable analyzer.

```python
from fuckkit import extract_feature_tokens

extract_feature_tokens(
    "HTTP 404 ERR_CONNECTION_RESET SQLSTATE[08006] "
    "NullPointerException timeout=5000ms 10.0.0.1"
)
# ('http', '404', 'err_connection_reset', 'sqlstate[08006]',
#  'nullpointerexception', 'timeout=5000ms', '10.0.0.1')
```

Technical tokens are preserved as whole features rather than shattered into punctuation fragments. Case is normalized by case-folding (`HTTP` becomes `http`), which keeps features case-insensitive while preserving the token's identity. Invalid, empty, non-alphanumeric, or overly long inputs raise the same exceptions as preprocessing.

### Model Configuration and Training

`MLModelConfig` is an immutable, validated configuration for the scikit-learn `Pipeline`:

| Field | Default | Meaning |
| --- | --- | --- |
| `C` | `1.0` | Positive finite inverse regularization strength for logistic regression. Mapped internally to `alpha = 1 / C` on scikit-learn versions that expose `alpha`, otherwise passed as `C`. |
| `max_features` | `None` | Optional positive maximum TF-IDF vocabulary size; `None` keeps all features observed in training. |
| `ngram_range` | `(1, 1)` | Tuple `(min_n, max_n)` of positive ints with `min_n <= max_n`; token n-grams are expanded by the preprocessing-based analyzer. |
| `class_weight` | `"balanced"` | `"balanced"` compensates for class imbalance by default; `None` uses unweighted logistic regression. |
| `max_iter` | `1000` | Positive maximum solver iterations. |

Unsupported configurations raise `ModelConfigurationError`. The pipeline is `TfidfVectorizer` (custom analyzer over preprocessing keywords) → `LogisticRegression` (`solver="lbfgs"`), stored as a reusable scikit-learn `Pipeline` and inspectable via `classifier.pipeline` after training.

`MLClassifier(config=None)` starts untrained: `is_trained` is `False`, `classes` and `pipeline` are `None`, and calling `predict()` or `save()` raises `ModelNotTrainedError`. `fit(training_data, random_state=42)` validates and prepares the data, fits a new pipeline only on the supplied examples, and returns the classifier itself. Training never calls `RuleEngine` and never saves a model automatically. A failed validation or fit leaves any previously trained model state unchanged.

```python
from fuckkit import MLClassifier, MLModelConfig

# Reusing the synthetic `dataset` from the previous example.
model = MLClassifier(MLModelConfig(C=1.0, class_weight="balanced"))
model.is_trained          # False
model.fit(dataset, random_state=42)
model.is_trained          # True
model.classes             # ('database_connectivity', 'timeout')
```

`random_state` must be `None` or an int from `0` through `2**32 - 1`. Training and prediction are reproducible for the same dataset, configuration, and seed within the same Python/scikit-learn environment. The trained pipeline is fit on the classes present in the training data; if a taxonomy category is absent from training, it is not a model-supported output class. If the training descriptions produce no usable non-stopword feature tokens (for example, descriptions containing only stopwords), training raises `TrainingDataError` rather than leaking a raw scikit-learn error, and any previously trained model state is preserved.

### Evaluation on Held-Out Data

`fit_and_evaluate(training_data, test_size=0.25, random_state=42)` performs a reproducible stratified split, fits only on the training portion, and evaluates once on the held-out test portion. It returns an immutable `EvaluationResult` and leaves the classifier trained on the **training split** (it does not silently refit on the full dataset; call `fit()` on the full dataset when you want the final model). Training accuracy is never substituted for held-out accuracy.

`EvaluationResult` exposes:

- `train_size`, `test_size`, `random_state`, and `labels` (sorted labels aligned with per-class metrics and matrix axes).
- `accuracy`.
- `macro_precision`, `macro_recall`, `macro_f1` (unweighted per-class averages).
- `weighted_precision`, `weighted_recall`, `weighted_f1` (support-weighted averages).
- `per_class_metrics`: tuple of `PerClassMetrics(label, precision, recall, f1, support)`.
- `confusion_matrix`: square integer matrix where rows are true labels and columns are predicted labels, both in `labels` order.

Splitting uses scikit-learn's stratified shuffle with the supplied seed. `split_training_data(training_data, test_size=0.25, random_state=42)` exposes the same deterministic split directly (`TrainingSplit.train_examples`/`test_examples`). Datasets too small to place at least one example of every label in both the training and held-out portions raise `InsufficientEvaluationDataError`; no fabricated metrics are returned. Use `fit()` without evaluation if you only need to train. Default `class_weight="balanced"` and both macro/weighted metrics help account for class imbalance.

### Prediction and Confidence Semantics

`predict(source)` accepts a `str` or an existing `FailureRecord`, runs the input through existing validation/preprocessing, and returns an immutable `PredictionResult`:

- `original_description`: preserved input description.
- `category`: predicted taxonomy label.
- `probabilities`: tuple of `ClassProbability(label, probability)` entries covering every class supported by the trained model, ordered by descending probability then ascending label.
- `confidence`: property equal to the model probability assigned to the predicted `category`.
- `probability_for(label)` and `as_dict()` helpers.

Probabilities are model-relative estimates for the trained classes and sum to approximately 1. **Confidence is not a calibrated guarantee or a measure of real-world reliability.** It can be high even when a prediction is wrong, especially with sparse, noisy, duplicated, or unrepresentative training data; it is not a root-cause diagnosis. Real-world performance depends on training-data quality, quantity, diversity, and representativeness for the intended domain—not merely on the model's confidence value.

Empty or whitespace-only descriptions raise `EmptyDescriptionError`, punctuation-only descriptions raise `NonAlphanumericDescriptionError`, overlong descriptions raise `DescriptionTooLongError` (all subclasses of `DescriptionValidationError`), and unsupported input types raise `TypeError`. Predictions are unavailable until the classifier is trained via `fit()`, `fit_and_evaluate()`, or `MLClassifier.load()`.

### Explicit Save and Load

`classifier.save(path, overwrite=False)` and `MLClassifier.load(path)` require an explicit filesystem path; there is no default location and nothing is auto-saved during training, evaluation, or prediction. Saving requires a trained classifier and an existing parent directory (parent directories are not created automatically). Existing files are never overwritten unless `overwrite=True` is explicitly supplied; otherwise `ModelSaveError` is raised and the file is left untouched. Writes use an exclusive create or an atomic temporary-file replacement.

Artifacts have a versioned `FUCKML` header and contain the validated configuration plus the fitted scikit-learn `Pipeline` using Python pickle. Loading validates the header, format version, configuration, pipeline type, and supported class labels, raising `ModelLoadError` for missing, malformed, truncated, incompatible, or invalid artifacts. **Only load trusted local artifacts you created yourself:** pickle can execute arbitrary code, and artifact compatibility is tied to this package version, Python, and scikit-learn/library versions; compatibility across environments is not guaranteed. Loading also requires the optional `ml` extra (otherwise `MLDependencyError` is raised). Do not commit model artifacts to the repository; `.gitignore` excludes common local model artifact patterns, and examples use temporary directories.

### End-to-End Executable Example (Synthetic Data)

The following complete example is runnable after installing `.[ml]`. All descriptions are synthetic demonstration data, not real-world failure records. Output comments show the locally verified Python 3.15.2 / scikit-learn 1.10.0 results; exact probabilities and metrics can vary with data and library versions.

```python
from pathlib import Path
import tempfile

from fuckkit import (
    FailureCategory,
    MLClassifier,
    MLModelConfig,
    TrainingExample,
    extract_feature_tokens,
    prepare_training_data,
)

# Synthetic demonstration data only — not real-world data.
labelled = [
    ("SQLSTATE[08006] database connection failed on 10.0.0.5",
     FailureCategory.DATABASE_CONNECTIVITY),
    ("SQLSTATE[08006] database connection refused by server",
     FailureCategory.DATABASE_CONNECTIVITY),
    ("database connection failed during failover",
     FailureCategory.DATABASE_CONNECTIVITY),
    ("database unreachable while opening connection",
     FailureCategory.DATABASE_CONNECTIVITY),
    ("ERR_CONNECTION_RESET while reading response",
     FailureCategory.NETWORK_CONNECTIVITY),
    ("ERR_CONNECTION_RESET from peer 10.0.0.1",
     FailureCategory.NETWORK_CONNECTIVITY),
    ("HTTP 404 after connection refused by upstream",
     FailureCategory.NETWORK_CONNECTIVITY),
    ("network unreachable from worker host",
     FailureCategory.NETWORK_CONNECTIVITY),
    ("request timeout after 5000ms waiting",
     FailureCategory.TIMEOUT),
    ("timeout=5000ms exceeded during read",
     FailureCategory.TIMEOUT),
    ("gateway timeout waiting for response",
     FailureCategory.TIMEOUT),
    ("operation timed out before deadline",
     FailureCategory.TIMEOUT),
    ("NullPointerException in worker thread",
     FailureCategory.APPLICATION_RUNTIME),
    ("NullPointerException while handling request",
     FailureCategory.APPLICATION_RUNTIME),
    ("unhandled exception in background task",
     FailureCategory.APPLICATION_RUNTIME),
    ("traceback from application exception handler",
     FailureCategory.APPLICATION_RUNTIME),
]

dataset = prepare_training_data(
    [TrainingExample.from_description(text, label)
     for text, label in labelled]
)
print(dataset.size, dataset.class_counts)
# 16 {'application_runtime': 4, 'database_connectivity': 4,
#     'network_connectivity': 4, 'timeout': 4}

model = MLClassifier(MLModelConfig(C=1.0, class_weight="balanced"))
evaluation = model.fit_and_evaluate(
    dataset, test_size=0.25, random_state=42
)
print(evaluation.train_size, evaluation.test_size)
# 12 4
print(evaluation.accuracy, evaluation.macro_f1)
# 0.75 0.6666666666666666  (held-out; verified environment)
print(evaluation.confusion_matrix)
# ((1, 0, 0, 0), (0, 1, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))

unseen = "SQLSTATE[08006] database connection failed after migration"
prediction = model.predict(unseen)
print(prediction.category)
# database_connectivity
print(round(prediction.confidence, 4))
# 0.4388  (illustrative model probability; not real-world reliability)
print([(entry.label, round(entry.probability, 4))
       for entry in prediction.probabilities])
# [('database_connectivity', 0.4388), ('timeout', 0.2185),
#  ('network_connectivity', 0.1715), ('application_runtime', 0.1712)]

print(extract_feature_tokens(
    "HTTP 404 ERR_CONNECTION_RESET SQLSTATE[08006] "
    "NullPointerException timeout=5000ms 10.0.0.1"
))
# ('http', '404', 'err_connection_reset', 'sqlstate[08006]',
#  'nullpointerexception', 'timeout=5000ms', '10.0.0.1')

with tempfile.TemporaryDirectory() as directory:
    artifact = Path(directory) / "failure-classifier.fuckml"
    model.save(artifact)  # explicit path; never saved automatically
    restored = MLClassifier.load(artifact)
    restored_prediction = restored.predict(unseen)
    print(restored_prediction.category)
    # database_connectivity

# To deliberately replace an existing file, pass overwrite=True:
# model.save(artifact, overwrite=True)
# Without overwrite=True an existing file raises ModelSaveError.
```

### ML Errors and Limitations

All ML-specific exceptions inherit from `MLError`; `MLDependencyError` is also an `ImportError`, `TrainingDataError` and `ModelConfigurationError` are `ValueError` subclasses, `ModelNotTrainedError`/`PredictionError` are `RuntimeError` subclasses, and `ModelSaveError`/`ModelLoadError` are `ModelPersistenceError` (`OSError`) subclasses.

ML-specific limitations:

- The ML engine is independent of the rule engine and never invokes it; there is no fused decision logic or rule/ML voting. Sprint 12 orchestration can execute both independently and expose their native outputs side by side without combining them or deriving one from the other.
- Only the eight built-in taxonomy labels are supported, and every class present in the evaluation split must have enough examples for both stratified portions; tiny datasets are rejected explicitly.
- Features are deterministic whole-token TF-IDF features from existing preprocessing (with optional token n-grams). There are no embeddings, semantic inference, stemming/lemmatization beyond existing preprocessing, or cross-lingual modeling.
- Class probabilities are uncalibrated model outputs. `PredictionResult.confidence` is only the probability of the predicted category under that model, not a guarantee, severity score, or root-cause claim. Validate performance on representative real-world labelled data before relying on it.
- The ML engine itself has no anomaly detection, anomaly scoring, root-cause analysis, remediation, monitoring, external API/database integration, incremental/online learning, batch prediction API, or automatic model management. Sprint 12 orchestration is a separate layer, does not train or fit models, and requires an already trained classifier to be supplied by the caller.
- Model artifacts are local trusted-only pickle-based files; they may not load across incompatible Python/scikit-learn/library versions and must never be loaded from untrusted sources.
- No model artifacts are generated automatically or committed; saving always uses an explicit path.

## Anomaly Detection

Sprint 8 adds an optional, unsupervised anomaly-detection engine in `fuckkit.anomaly`; its public names are also re-exported from `fuckkit`. Sprint 8: Complete — owner accepted 29 December 2026. Sprint 9 adds the root-cause data-model foundation (owner-accepted 31 December 2026), Sprint 10 adds the deterministic root-cause reasoning engine (owner-accepted 31 December 2026), Sprint 11 adds the root-cause explanation and reporting engine (owner-accepted), and Sprint 12 adds deterministic integration and orchestration (owner-accepted); Sprint 13 adds end-to-end workflow validation and integration hardening (implemented and verified; pending owner acceptance), as described below. Sprints 14+ remain planned/not started and separately authorized. The anomaly engine is an independently usable subsystem: it never invokes `RuleEngine` or `MLClassifier`, never uses classification labels or classification confidence, and has no combined classification/anomaly decision logic. Sprint 12's separate orchestration layer can run a caller-supplied fitted `AnomalyDetector` and preserves its native `AnomalyResult` alongside other engine outputs; it never uses rule matches, ML predictions, or root-cause reasoning to alter anomaly scoring, and never treats an anomaly result as causal evidence. The anomaly engine accepts failure descriptions through the existing validation and preprocessing pipeline, learns a reference profile from unlabelled descriptions, and flags descriptions that deviate significantly from that profile. It shares the optional `ml` extra (`scikit-learn>=1.5`) with the ML engine, and scikit-learn is imported lazily only when fitting, scoring, evaluating, or loading an artifact.

### What "Anomaly" Means Here

An anomaly in FUCK is **a description that looks statistically unusual relative to the caller-supplied reference dataset**. The reference dataset defines the baseline distribution; "unusual" is therefore relative to that profile, not an absolute property of a failure description.

- Fitting is **unsupervised**: no category labels, anomaly labels, or root-cause labels are required or accepted during fitting.
- An anomaly flag does **not** mean the description is erroneous, dangerous, harmful, severe, high-impact, likely to recur, or a root cause. An unusual description can be harmless, and a familiar description can still be a serious failure.
- No classification engine is consulted. Rule-engine matches, ML class probabilities, and ML confidence are never used as anomaly labels or combined with anomaly scores.
- The reference dataset should represent the "normal" baseline you care about. If it is unrepresentative, tiny, or dominated by one kind of description, anomaly results reflect that baseline rather than any universal notion of abnormality.

**Difference from classification and root-cause analysis:** Classification (`RuleEngine` and `MLClassifier`) assigns a named category or rule match using explicit rules or labelled examples. Anomaly detection produces no category; it learns only from unlabelled reference descriptions and returns a binary normal/unusual status plus a relative deviation score. Root-cause reasoning in Sprint 10 operates only on explicitly supplied hypotheses and their caller-associated evidence roles; it is not invoked by the anomaly engine. Neither rule matches, ML probabilities, nor anomaly scores identify why a failure happened or what caused it.

### Reference Data

`prepare_reference_data(reference_data)` validates and prepares unlabelled reference descriptions and returns an immutable `ReferenceDataset`:

- `reference_data` must be an **iterable** of `str` and/or `FailureRecord` values, or an existing `ReferenceDataset` (not a single string or record). Invalid outer types raise `TypeError`.
- Every description is validated with the existing `validate_description()` rules (non-empty, at most 10,000 characters, at least one alphanumeric character) and trimmed. Invalid entries raise `InvalidReferenceDescriptionError`.
- **Duplicate handling is deterministic:** exact duplicates after validation are removed, keeping the first occurrence in input order, and the count is recorded in `duplicates_removed`. Re-preparing a `ReferenceDataset` removes nothing further.
- At least **5 unique descriptions** are required by preparation (`MIN_REFERENCE_DESCRIPTIONS = 5`) so that the baseline profile has meaningful structure. No descriptions raise `EmptyReferenceDataError`; too few unique descriptions raise `InsufficientReferenceDataError`.
- `ReferenceDataset` exposes `descriptions` (tuple in first-occurrence order), `duplicates_removed`, `size`, and `len(dataset)`. These describe exact-string preparation only.
- **Fit-time token-equivalence de-duplication:** `fit()` additionally tokenizes every prepared description, rejects any description that produces no usable feature tokens with `AnomalyFeatureError`, canonicalizes each token sequence as an order-insensitive multiset (`tuple(sorted(tokens))`), and keeps the first occurrence deterministically. At least **5 token-distinct effective descriptions** must remain, otherwise `InsufficientReferenceDataError` is raised. This effective count is exposed as `detector.reference_size` and on every `AnomalyResult`, and is used for `max_samples` validation, calibration fold count, the out-of-vocabulary weight, derived thresholds, and persistence. `ReferenceDataset.size` remains the exact-unique prepared count and may be larger than the effective count.

All reference data must come from the caller. The package ships no fabricated or built-in real-world reference dataset; every example in this README and the test suite is clearly labelled synthetic demonstration data.

```python
from fuckkit import FailureRecord, prepare_reference_data

# Synthetic demonstration descriptions only — not real-world data.
dataset = prepare_reference_data(
    [
        "HTTP 503 from gateway while routing request to catalog service",
        FailureRecord.from_description(
            "HTTP 502 from gateway while routing request to orders service"
        ),
        "HTTP 504 from gateway while waiting for inventory service",
        "HTTP 500 from catalog service while loading product page",
        "HTTP 429 from gateway while rate limiting client requests",
        "HTTP 503 from gateway while routing request to catalog service",
    ]
)
dataset.size                 # 5
dataset.duplicates_removed   # 1
```

### Feature Extraction and Token Preservation

The anomaly engine reuses the existing preprocessing and feature conventions rather than replacing them. `extract_anomaly_feature_tokens(source)` accepts a `str` or `FailureRecord`, runs the existing `preprocess()` pipeline, takes `PreprocessingResult.keywords`, and case-folds each whole token. Stopwords are removed and duplicate keywords collapse, while technical punctuation, digits, identifiers, and connectors inside a token stay intact:

```python
from fuckkit import extract_anomaly_feature_tokens

extract_anomaly_feature_tokens(
    "HTTP 404 ERR_CONNECTION_RESET SQLSTATE[08006] "
    "NullPointerException timeout=5000ms 10.0.0.1"
)
# ('http', '404', 'err_connection_reset', 'sqlstate[08006]',
#  'nullpointerexception', 'timeout=5000ms', '10.0.0.1')
```

Case is normalized by case-folding (`HTTP 404` contributes `http` and `404`), preserving token identity while making matching case-insensitive. Technical terms such as `HTTP 404`, `ERR_CONNECTION_RESET`, `SQLSTATE[08006]`, `NullPointerException`, `timeout=5000ms`, and `10.0.0.1` are preserved as whole tokens rather than split into punctuation fragments.

Feature extraction and scoring work as follows:

1. **One shared TF-IDF space.** During `fit()`, a single TF-IDF vectorizer is fitted over the effective token-distinct, preprocessed, case-folded reference token sequences using a picklable analyzer (tokens are pre-encoded so scikit-learn does not preprocess them a second time). The fitted vectorizer is retained in the detector and shared by calibration folds, final training, and prediction.
2. **Two bounded profile features.** Let `N` be the effective token-distinct reference count and `w_unseen = log(1 + N) + 1`. For a description with tokens and per-token counts `n_t`, a vocabulary token has known contribution `a_t = n_t * idf_t`, while an unseen token occupies an implicit orthogonal out-of-vocabulary subspace with weight `n_t * w_unseen`. Let `r_K^2 = sum(a_t^2)` over known tokens, `r_U^2 = sum((n_t * w_unseen)^2)` over unseen tokens, `R = sqrt(r_K^2 + r_U^2)`, and `d_K = sum(a_t * c_t)` over known tokens, where `c` is the normalized full-reference TF-IDF centroid. Each description is summarized by:
   - `centroid_novelty = 1 - clip(d_K / R, 0, 1)`, or `1` when `R = 0`. Training features for each fitted centroid and inference features use the same full-centroid transform; there is no leave-one-out construction. Because unseen tokens enlarge `R` without changing `d_K`, out-of-vocabulary content cannot reduce centroid novelty by diluting only the known-token vector.
   - `token_rarity = clip(sum_t w_R(t) / (len(tokens) * w_unseen), 0, 1)`, where `w_R(t)` is `a_t` for a known token and `n_t * w_unseen` for an unseen token. Unseen tokens contribute the full unseen weight, so adding unseen tokens cannot decrease token rarity.
3. **Reused transformation.** Prediction transforms the description with the already fitted vectorizer, vocabulary, IDF weights, centroid, and same feature function. No new vectorizer or model is ever fitted during `predict()`; training and inference transformations match exactly. The vectorizer never sees raw unvalidated input.

Because preprocessing collapses duplicate keywords, token counts are normally one per extracted keyword; the formulas above are defined for token counts generally. The description's **profile novelty** is `max(centroid_novelty, token_rarity)`. Both profile features are also the two-dimensional input to the isolation forest.

### Model Configuration

`AnomalyModelConfig` is an immutable, validated configuration that exposes only the project-level parameters and hides unnecessary scikit-learn details:

| Field | Default | Meaning |
| --- | --- | --- |
| `n_estimators` | `100` | Positive integer number of isolation trees. |
| `max_samples` | `"auto"` | `"auto"`, a positive integer, or a finite float in `(0, 1]` controlling the sample size per tree. An integer larger than the effective token-distinct reference count is rejected at `fit()` time with `AnomalyConfigurationError`; calibration-fold forests cap an integer limit to their smaller training-fold size. |
| `contamination` | `0.05` | `"auto"` or a finite number in `(0, 0.5]` giving the nominal upper-tail fraction of the out-of-fold combined calibration distribution used to select one joint threshold. The conservative default is `0.05`. With `"auto"`, the threshold is the maximum out-of-fold combined calibration score. This is a nominal calibration target, not a guaranteed real-world false-positive rate. |
| `random_state` | `42` | `None` or an integer from `0` through `2**32 - 1`; with a fixed seed, fitting and prediction are reproducible for the same data, configuration, and library environment. |

Invalid values raise `AnomalyConfigurationError` (a `ValueError` subclass). The default seed is also exposed as `DEFAULT_ANOMALY_RANDOM_STATE = 42`. The detector performs no automatic hyperparameter tuning.

### Fitting and Detection

`AnomalyDetector(config=None)` starts untrained: `is_trained` is `False`, and `reference_size`, `vocabulary_size`, `score_threshold`, `isolation_threshold`, and `novelty_threshold` are `None`. `fit(reference_data)` validates and prepares the reference dataset through `prepare_reference_data()`, collapses token-equivalent descriptions deterministically, verifies that at least five effective descriptions remain and that every description yields usable feature tokens, lazily imports the optional dependencies, fits the shared TF-IDF space, runs deterministic cross-fitted calibration, fits the final full-reference profile and scikit-learn `IsolationForest`, validates all scales and thresholds, and only then stores the fitted state. Fitting is fully unsupervised and never modifies or consults classification engines. A failed validation, calibration, or fit preserves any previously fitted state; invalid/non-finite/non-positive component medians or thresholds raise `AnomalyFitError` without an epsilon tolerance.

How cross-fitted calibration and the final decision score are computed:

1. **Deterministic folds.** With effective count `N`, the fold count is `K = min(5, N)`. Description indices are zero-based: fold `k` for `k = 0, ..., K - 1` contains every zero-based index `i` with `i mod K == k` (equivalently, for one-based fold number `f = 1, ..., K` and one-based description index `i = 1, ..., N`, `(i - 1) mod K == f - 1`), giving `K` deterministic folds with no shuffle.
2. **Out-of-fold models.** Each fold uses the same shared vectorizer and fits its own IsolationForest on its training fold's profile features, which use a normalized full centroid built only from that fold's training rows. Integer `max_samples` values larger than a fold's training size are capped for that fold. Each fold's two normalization scales are the medians of its training-fold isolation scores (`-score_samples`) and training-fold profile novelties; both medians must be finite and strictly positive. Held-out fold descriptions are scored with that fold's centroid and forest, and their combined score is `max(fold_isolation / fold_isolation_median, fold_novelty / fold_novelty_median)`.
3. **Joint threshold `T`.** The `N` held-out combined scores form the out-of-fold calibration distribution. For numeric `contamination`, let `k = min(N, ceil((N + 1) * (1 - contamination)))`; `T` is the `k`-th ascending out-of-fold score (one-based, i.e. sorted index `k - 1`), so tied scores are handled deterministically by order statistics. With `contamination="auto"`, `T` is the maximum out-of-fold combined score. `T` must be finite and positive.
4. **Final profile and derived thresholds.** The final model is fitted on all `N` effective reference descriptions using their full-reference centroid and the configured `max_samples`. Final component medians are the median of the final model's reference isolation scores and the median of the final reference profile novelties. The public thresholds are derived from the same joint threshold: `isolation_threshold = final_isolation_median * T` and `novelty_threshold = final_novelty_median * T`. Both must be finite and positive.
5. **Decision score.** For any description, `isolation_score = -IsolationForest.score_samples(features)` and `profile_novelty = max(centroid_novelty, token_rarity)`. The final normalized score is:

```text
anomaly_score = max(
    isolation_score / isolation_threshold,
    profile_novelty / novelty_threshold,
)
              = max(isolation_score / final_isolation_median,
                    profile_novelty / final_novelty_median) / T
```

`score_threshold` is always `1.0`, and `status` is `AnomalyStatus.ANOMALY` exactly when `anomaly_score > 1.0` (equality is `NORMAL`). The combined score lets the transparent TF-IDF novelty boundary catch out-of-vocabulary or highly unfamiliar descriptions even when the two-feature isolation forest alone is uncertain, while the isolation forest contributes multivariate isolation evidence.

**Calibration scope:** `contamination` is a nominal upper-tail setting on the cross-fitted calibration scores, not a formal finite-sample confidence guarantee or a guaranteed real-world false-positive rate for the deployed final model. The folds use smaller/different training centroids and forests than the final model, the shared vectorizer was fitted over all effective references, and the final model is scored on the same references it was fitted on. Calibration quality depends on the reference descriptions being exchangeable with future queries from the intended baseline distribution. Out-of-vocabulary text, distribution shift, duplicates, tiny or homogeneous references, and tied/degenerate component scores can all make actual anomaly rates differ substantially from the nominal `contamination` value.

`predict(source)` accepts a `str` or `FailureRecord`, validates and preprocesses it through the existing pipeline, transforms it with the fitted profile, and returns an immutable `AnomalyResult`:

- `original_description`: the caller's original description.
- `status`: `AnomalyStatus.NORMAL` or `AnomalyStatus.ANOMALY`.
- `is_anomaly`: boolean property derived from `status`.
- `anomaly_score`: dimensionless normalized deviation; higher means more unusual relative to the reference profile.
- `score_threshold`: always `1.0`.
- `config`, `reference_size`, and `algorithm` (`"tfidf_profile_isolation_forest"`).
- Component diagnostics for inspection: `isolation_score`, `isolation_threshold`, `profile_novelty`, and `novelty_threshold`.

**Score interpretation:** `anomaly_score` is a model-relative, dimensionless deviation score, not a probability. A value of `1.2` means one component exceeded its jointly calibrated decision boundary by 20%; it does not mean a 20% chance of failure, and it is not a severity score, business-impact estimate, failure-likelihood estimate, or root-cause diagnosis. The `AnomalyResult` intentionally provides no probability, confidence, category, or severity field.

Inference errors are explicit: calling `predict()` on an untrained detector raises `AnomalyModelNotTrainedError`; unsupported input types raise `TypeError`; invalid descriptions raise the existing `DescriptionValidationError` subclasses; descriptions with no usable non-stopword tokens or failed feature transformation raise `AnomalyFeatureError`; invalid model output raises `AnomalyPredictionError`; and missing scikit-learn raises `AnomalyDependencyError` (also an `ImportError`) with the `.[ml]` install command. Detectors can be trained and used without either `RuleEngine` or `MLClassifier` being imported or invoked.

### Explicit Save and Load

`detector.save(path, overwrite=False)` and `AnomalyDetector.load(path)` require an explicit filesystem path. Nothing is saved automatically, there is no default location, and repository model artifacts are never generated. Saving requires a trained detector and an existing parent directory (parent directories are not created automatically).

- Existing files are protected by default: `save()` raises `AnomalySaveError` and leaves the file untouched unless `overwrite=True` is explicitly supplied. New files use exclusive creation; explicit overwrites write a temporary file in the same directory and atomically replace the target where the platform supports it, cleaning up the temporary file on failure.
- Artifacts start with the header `FUCKANOMALY\n2\n` and contain a pickled payload with exactly `format_version`, `config`, and `state` entries (`vectorizer`, `model`, `centroid`, `reference_size`, `isolation_threshold`, `novelty_threshold`). Here `reference_size` is the effective token-distinct count. Format version 1 artifacts are explicitly incompatible and rejected with `AnomalyLoadError` before deserialization. The format is versioned separately from ML's `FUCKML` format.
- Loading validates the header, format version, payload shape, configuration, fitted vectorizer (type, vocabulary, IDF weights), isolation-forest type and fitted attributes, centroid shape/normalization, reference size, and positive finite thresholds. Missing, truncated, corrupted, incompatible (including version 1), or invalid artifacts raise `AnomalyLoadError`; missing scikit-learn raises `AnomalyDependencyError`.
- **Only load trusted local artifacts you created yourself.** Artifacts use Python pickle, which can execute arbitrary code during deserialization. Compatibility is tied to this package version, Python, and supporting library versions and is not guaranteed across environments. Do not commit artifacts; `.gitignore` excludes `*.fuckanomaly` and related local model artifact patterns.

### Evaluation with Independent Labels

The detector is unsupervised and its cross-fitted threshold calibration does not require held-out labels. Consequently there is **no held-out accuracy metric available without independently labelled examples**, and the engine does not manufacture classification metrics from training scores, calibration folds, reference membership, classification predictions, or rule-engine labels. Cross-fitted calibration is part of fitting and is not an evaluation metric; reference descriptions fitted into the profile are not a held-out test set.

When—and only when—you have a separate collection of examples with independently known binary anomaly labels (for example, manual review or an external incident log), `detector.evaluate(examples)` or `evaluate_anomaly_detector(detector, examples)` computes structured metrics without refitting the detector or tuning its threshold:

- `AnomalyEvaluationExample(description, is_anomaly)` is an immutable pair; `AnomalyEvaluationExample.from_description(description, is_anomaly)` validates immediately. Labels must be real booleans and must be independent of the detector being evaluated and of classification-engine outputs. Direct construction is re-validated during evaluation.
- Identical descriptions with identical labels are de-duplicated deterministically; conflicting labels for the same validated description raise `AnomalyEvaluationDataError`. Empty input raises `EmptyAnomalyEvaluationDataError`; malformed entries raise `InvalidAnomalyEvaluationExampleError`; lacking either a normal or an anomalous example raises `InsufficientAnomalyEvaluationDataError` so score-ranking metrics are meaningful.
- Each example is scored through the normal `predict()` path with the existing score threshold (`1.0`). The anomalous class (`is_anomaly=True`) is positive.
- `AnomalyEvaluationResult` exposes `example_count`, `normal_count`, `anomaly_count`, `precision`, `recall`, `f1`, `roc_auc`, `average_precision`, `score_threshold`, and `confusion_matrix`. Confusion-matrix rows are true labels and columns are predicted labels, both ordered `(normal, anomaly)`, so the tuple is `((tn, fp), (fn, tp))`. ROC-AUC and average precision use the continuous `anomaly_score`.

Metrics only describe the supplied labelled examples under the supplied reference profile and threshold. Controlled synthetic fixtures in the tests verify metric computation and score ordering; they are not evidence of real-world anomaly-detection accuracy. Real deployment requires representative reference data and representative, independently labelled evaluation data.

### End-to-End Executable Example (Synthetic Data)

The following complete example is runnable after installing `.[ml]`. Every description is synthetic demonstration data, not real-world failure data. Commented outputs were verified locally with Python 3.15.2 and scikit-learn 1.10.0; exact floating-point values can vary slightly across library versions.

```python
from pathlib import Path
import tempfile

from fuckkit import (
    AnomalyDetector,
    AnomalyEvaluationExample,
    AnomalyModelConfig,
    extract_anomaly_feature_tokens,
    prepare_reference_data,
)

# Synthetic demonstration baseline only — not real-world failure data.
references = [
    "HTTP 503 from gateway while routing request to catalog service",
    "HTTP 502 from gateway while routing request to orders service",
    "HTTP 504 from gateway while waiting for inventory service",
    "HTTP 500 from catalog service while loading product page",
    "HTTP 500 from orders service while loading checkout page",
    "HTTP 503 from search service while indexing catalog",
    "HTTP 429 from gateway while rate limiting client requests",
    "HTTP 401 from gateway while checking authentication token",
    "HTTP 403 from gateway while checking authorization scope",
    "HTTP 404 from catalog service while loading missing product",
    "HTTP 404 from orders service while loading missing invoice",
    "HTTP 404 from gateway while routing unknown endpoint",
]
dataset = prepare_reference_data(references)
print(dataset.size, dataset.duplicates_removed)
# 12 0

detector = AnomalyDetector(AnomalyModelConfig(random_state=42)).fit(dataset)
print(detector.is_trained, detector.reference_size, detector.vocabulary_size)
# True 12 37
print(
    detector.score_threshold,
    round(detector.isolation_threshold, 4),
    round(detector.novelty_threshold, 4),
)
# 1.0 0.7464 0.8565

for description in [
    "HTTP 404 from catalog service while loading missing product",
    "HTTP 503 from gateway while routing request to billing service",
    "ERR_CONNECTION_RESET while reading upstream response",
    "SQLSTATE[08006] database connection failed to host 10.0.0.1",
]:
    result = detector.predict(description)
    print(
        result.status.value,
        round(result.anomaly_score, 4),
        round(result.isolation_score, 4),
        round(result.profile_novelty, 4),
        description,
    )
# normal 0.6715 0.5012 0.5046 HTTP 404 from catalog service while loading missing product
# normal 0.6357 0.4574 0.5445 HTTP 503 from gateway while routing request to billing service
# anomaly 1.1095 0.6729 0.9503 ERR_CONNECTION_RESET while reading upstream response
# anomaly 1.1675 0.6729 1.0 SQLSTATE[08006] database connection failed to host 10.0.0.1

print(extract_anomaly_feature_tokens(
    "HTTP 404 ERR_CONNECTION_RESET SQLSTATE[08006] "
    "NullPointerException timeout=5000ms 10.0.0.1"
))
# ('http', '404', 'err_connection_reset', 'sqlstate[08006]',
#  'nullpointerexception', 'timeout=5000ms', '10.0.0.1')

# Labels below are synthetic and independent of the detector; they only
# demonstrate the optional evaluation API.
evaluation = detector.evaluate([
    AnomalyEvaluationExample.from_description(
        "HTTP 503 from gateway while routing request to billing service", False
    ),
    AnomalyEvaluationExample.from_description(
        "HTTP 404 from catalog service while loading missing product", False
    ),
    AnomalyEvaluationExample.from_description(
        "ERR_CONNECTION_RESET while reading upstream response", True
    ),
    AnomalyEvaluationExample.from_description(
        "SQLSTATE[08006] database connection failed to host 10.0.0.1", True
    ),
    AnomalyEvaluationExample.from_description(
        "NullPointerException in billing worker after timeout=5000ms", True
    ),
])
print(evaluation.example_count, evaluation.confusion_matrix)
# 5 ((2, 0), (0, 3))
print(
    round(evaluation.precision, 4),
    round(evaluation.recall, 4),
    round(evaluation.f1, 4),
)
# 1.0 1.0 1.0
print(round(evaluation.roc_auc, 4), round(evaluation.average_precision, 4))
# 1.0 1.0

with tempfile.TemporaryDirectory() as directory:
    artifact = Path(directory) / "failure-anomaly.fuckanomaly"
    detector.save(artifact)  # explicit path; never saved automatically
    restored = AnomalyDetector.load(artifact)
    query = "ERR_CONNECTION_RESET while reading upstream response"
    print(restored.predict(query) == detector.predict(query))
    # True

# To deliberately replace an existing file, pass overwrite=True:
# detector.save(artifact, overwrite=True)
# Without overwrite=True an existing file raises AnomalySaveError.
```

### Anomaly Errors and Limitations

All anomaly-specific exceptions inherit from `AnomalyError`. `AnomalyDependencyError` is also an `ImportError`; `AnomalyConfigurationError`, `ReferenceDataError` (with `EmptyReferenceDataError`, `InvalidReferenceDescriptionError`, `InsufficientReferenceDataError`), `AnomalyFeatureError`, and `AnomalyEvaluationDataError` (with its specific subclasses) are also `ValueError` subclasses; `AnomalyFitError`, `AnomalyModelNotTrainedError`, and `AnomalyPredictionError` are also `RuntimeError` subclasses; and `AnomalySaveError`/`AnomalyLoadError` derive from `AnomalyPersistenceError` (also `OSError`).

Anomaly-specific limitations and scope boundaries:

- The engine only detects **deviation from the supplied reference profile**. It has no notion of correctness, danger, severity, business impact, failure likelihood, or root cause, and it cannot tell whether an unusual description is desirable or harmful. Reference-data quality and representativeness determine what counts as anomalous.
- It is deliberately **not** a root-cause analyzer, remediation system, monitoring service, real-time alerting system, or fused classification/anomaly decision engine. There is no combined classification and anomaly decision logic, no alert dispatching, no background monitoring, and no automated action. Sprint 12 orchestration is a separate deterministic layer that runs already-fitted detectors one description at a time and exposes native outputs side by side; it does not change anomaly semantics, derive root-cause hypotheses from anomaly results, or turn anomalies into error, severity, or causal claims.
- Features are lexical, deterministic whole-token TF-IDF profile features over existing preprocessing. There are no embeddings, semantic inference, stemming/lemmatization beyond existing preprocessing, multilingual expansion, or sequence modeling. Descriptions that are semantically similar but lexically disjoint may be scored as unusual, while lexically familiar descriptions may be scored as normal regardless of meaning. The implicit orthogonal out-of-vocabulary subspace ensures unseen tokens cannot lower `centroid_novelty` or `token_rarity` relative to the same known-token content, but it does not make every out-of-vocabulary description an anomaly: the calibrated threshold depends on reference scale and homogeneity, and a high threshold can leave all-unseen descriptions normal. Conversely, unseen tokens (for example a new numeric ID or slot in an otherwise homogeneous baseline) can dominate lexical novelty and be flagged.
- Cross-fitted calibration is nominal, not a formal finite-sample false-positive guarantee. Out-of-fold models use smaller training folds and centroids than the final model; the shared vectorizer is fitted over all effective references; and the final model is scored against references it was fitted on. Thresholds assume reference and query descriptions are exchangeable with the intended baseline distribution; distribution shift, tiny or homogeneous baselines, token-equivalent duplicates, tied calibration scores, and lexical out-of-vocabulary effects can make actual anomaly rates differ substantially from nominal `contamination`. The minimum of five token-distinct effective descriptions is a validity floor, not a guarantee of a representative baseline.
- Evaluation metrics require independently labelled examples; without them the correct statement is that held-out anomaly performance is unknown, not that the detector is accurate. The engine produces no fabricated accuracy, precision, recall, ROC-AUC, or training-score substitutes, and does not tune thresholds during evaluation. Cross-fitted calibration scores are not evaluation metrics.
- Anomaly artifacts are trusted-local pickle-based files (format version 2; version 1 artifacts are rejected) and may not load across incompatible Python/scikit-learn/library versions. No artifact is generated automatically, and nothing is committed.
- There is no batch scoring API, incremental/online fitting, streaming detector, persistence of reference descriptions themselves, or real-world reference dataset included in the package.

## Root-Cause Analysis, Reasoning, and Reporting

Sprint 9 adds an immutable, validated data-model foundation for root-cause hypotheses and evidence in `fuckkit.root_cause`; its public names are also re-exported from `fuckkit`. Sprint 9 is complete and owner-accepted as of 31 December 2026. Sprint 10 adds a deterministic reasoning engine in the same package (`RootCauseReasoner` and immutable result models); it is complete and owner-accepted as of 31 December 2026. Sprint 11 adds a deterministic explanation and reporting engine (`RootCauseReporter`, immutable report models, and explicit JSON serialization); it is owner-accepted. Sprint 12 adds a separate integration layer that can invoke root-cause reasoning over caller-supplied hypotheses and reporting over its reasoning result; it does not change the models, reasoning, or reporting rules, and is owner-accepted. All Sprint 9–11 root-cause modules use only the Python standard library and the existing description-validation helpers, and none imports or invokes `RuleEngine`, `MLClassifier`, or `AnomalyDetector`. The reasoning engine assesses and ranks *supplied* hypotheses and generates explanations from their actual evidence associations; the reporting engine restates an already validated reasoning result with complete traceability and explicit limitations. Neither performs causal discovery, evidence-content interpretation, probability estimation, or statistical confidence calculation.

### Concepts and Relationships

The foundation uses simple, flat, immutable structures rather than a graph database or knowledge graph:

- **`Evidence`** is an independently identifiable observation with four fields: `evidence_id` (non-empty identity string), `evidence_type` (evidence kind), `content` (validated observation text), and `source` (non-empty provenance such as a log name, operator report, or test run). `evidence_id` and `source` are stripped of surrounding whitespace; IDs are compared with exact case-sensitive equality. `content` follows the existing `validate_description()` rules: it is trimmed, at most 10,000 characters, contains at least one alphanumeric character, and preserves internal whitespace and line breaks. The model does not reinterpret or fabricate content.
- **`EvidenceType`** is a `StrEnum` of built-in evidence kinds: `observation`, `symptom`, `log`, `metric`, `error_message`, `configuration`, `trace`, `test_result`, and `other`. `Evidence.evidence_type` stores a stripped non-empty string, so callers may also supply a custom domain-specific type string; matching is exact and case-sensitive. Passing an `EvidenceType` member stores its canonical string value.
- **`EvidenceRole`** is a `StrEnum` describing the directional meaning of an evidence-to-hypothesis relationship: `supports`, `contradicts`, or `contextual` (neutral background that neither supports nor contradicts the hypothesis).
- **`HypothesisEvidence`** is the immutable association between one `Evidence` and one `EvidenceRole`. It exposes an `evidence_id` property. Keeping the role in the association lets the same independent `Evidence` record be reused across hypotheses (with potentially different roles) without duplicating its content or provenance.
- **`RootCauseHypothesis`** represents a *potential* cause, not a confirmed diagnosis. It stores `hypothesis_id`, `description`, an optional free-form `category` (deliberately not restricted to `FailureCategory`), `status` (`HypothesisStatus`), a tuple of `HypothesisEvidence` associations in caller order, and an optional caller-supplied `rationale`. Evidence may be reused across different hypotheses; within one hypothesis, duplicate evidence IDs are rejected. Convenience properties `supporting_evidence`, `contradicting_evidence`, and `contextual_evidence` return the corresponding `Evidence` objects in association order.

Failure observations and symptoms are represented as evidence entries (for example with `EvidenceType.OBSERVATION` or `EvidenceType.SYMPTOM`); a potential cause is represented by the hypothesis description and optional category; and the explicit `HypothesisEvidence` role records how each piece of evidence relates to that hypothesis. No separate symptom, graph, or causal-link store is introduced.

### Assessment Status Semantics

`HypothesisStatus` defines categorical assessment states. A status records only the presence of directional evidence in the model; it is **not** a probability, severity score, business impact, or proof of causation:

| Status | Meaning | Required linked evidence |
| --- | --- | --- |
| `UNASSESSED` | No assessment claim has been made. | Any combination, including none; no role-consistency rule is imposed. |
| `SUPPORTED` | The hypothesis has supporting evidence and no contradicting evidence. **Not confirmed.** | At least one `SUPPORTS` link; zero `CONTRADICTS` links. |
| `CONTRADICTED` | The hypothesis has contradicting evidence and no supporting evidence. **Not proven impossible.** | At least one `CONTRADICTS` link; zero `SUPPORTS` links. |
| `INSUFFICIENT_EVIDENCE` | No decisive evidence has been linked. | Zero `SUPPORTS` and zero `CONTRADICTS` links; `CONTEXTUAL` links may be present or evidence may be empty. |
| `CONFLICTING_EVIDENCE` | Evidence exists on both sides and the conflict is unresolved. | At least one `SUPPORTS` and at least one `CONTRADICTS` link. |

`CONFIRMED` and `REJECTED` are deliberately **not** defined: this foundation has no proof, weighting, or assessment calculus that could legitimately support those states. Likewise, there is no numerical confidence or uncertainty field. Any future numeric score must document its own interpretation and must not be presented as a calibrated probability or invented statistical certainty.

The status/evidence consistency rules are enforced at construction for every non-`UNASSESSED` status, so inconsistent states such as `SUPPORTED` with no supporting evidence, or `SUPPORTED` alongside contradicting evidence, raise `InvalidHypothesisError` rather than silently existing. Use `UNASSESSED` when evidence is collected but not yet assessed. `rationale` is an optional caller-provided explanation; Sprint 9 never generates one.

```python
from fuckkit import (
    Evidence,
    EvidenceRole,
    EvidenceType,
    HypothesisEvidence,
    HypothesisStatus,
    RootCauseHypothesis,
)

log_evidence = Evidence(
    evidence_id="ev-log-1",
    evidence_type=EvidenceType.LOG,
    content="Pump P-17 reported a seal leak before shutdown.",
    source="pump-controller.log",
)
pressure = Evidence(
    evidence_id="ev-metric-1",
    evidence_type=EvidenceType.METRIC,
    content="Coolant pressure stayed normal at 4.2 bar.",
    source="sensor bus",
)

hypothesis = RootCauseHypothesis(
    hypothesis_id="hyp-pump-seal",
    description="Cooling pump seal leak caused overheating",
    category="mechanical_failure",
    status=HypothesisStatus.CONFLICTING_EVIDENCE,
    evidence=(
        HypothesisEvidence(
            evidence=log_evidence, role=EvidenceRole.SUPPORTS
        ),
        HypothesisEvidence(
            evidence=pressure, role=EvidenceRole.CONTRADICTS
        ),
    ),
    rationale="The log supports a leak, but pressure evidence contradicts it.",
)

hypothesis.status is HypothesisStatus.CONFLICTING_EVIDENCE  # True
hypothesis.supporting_evidence == (log_evidence,)  # True
hypothesis.contradicting_evidence == (pressure,)  # True
hypothesis.contextual_evidence  # ()
```

### Validation, Immutability, and Errors

- `Evidence`, `HypothesisEvidence`, and `RootCauseHypothesis` are frozen, slotted dataclasses; all collection fields are tuples, and all values are immutable. Surrounding whitespace is trimmed from text fields, while internal content is preserved. Wrong field types raise `TypeError`; invalid domain values and inconsistent states raise domain-specific exceptions. No list-to-tuple or string-to-enum coercion is performed for `HypothesisStatus`, `EvidenceRole`, or `evidence` collections.
- IDs use exact case-sensitive equality. Duplicate `evidence_id` references within one hypothesis raise `DuplicateEvidenceReferenceError` (including duplicates across roles or with different evidence content).
- Error hierarchy:

```text
RootCauseError
└── RootCauseValidationError (also ValueError)
    ├── InvalidEvidenceError
    ├── InvalidHypothesisError
    │   └── DuplicateEvidenceReferenceError
    ├── InvalidReasoningInputError
    │   └── DuplicateHypothesisError
    └── InvalidReasoningResultError
```

Sprint 9 foundation limitations and scope boundaries:

- The Sprint 9 models themselves perform no automated assessment, weighting, ranking, causal discovery, rule-based or ML/LLM inference, explanation generation, remediation, or cross-engine orchestration. Sprint 10 adds deterministic reasoning over these models without modifying them.
- Evidence roles and hypothesis statuses are caller-supplied assertions. The models do not verify that evidence is truthful, current, relevant, or causally connected to a failure, and `SUPPORTED` does not mean the hypothesis is confirmed. `CONTRADICTED` records conflicting evidence rather than proving a cause impossible.
- Numerical root-cause confidence is deliberately absent from Sprint 9; no statistical certainty is claimed or inferred from rule matches, ML probabilities, or anomaly scores.
- Evidence types include built-in labels plus custom non-empty strings. The foundation does not interpret custom types; the Sprint 10 engine treats them as opaque labels and never scores from them.

### Sprint 10: Deterministic Root-Cause Reasoning

Sprint 10 adds a stateless, deterministic reasoning engine in `fuckkit.root_cause` (public names re-exported from `fuckkit`). It consumes the immutable Sprint 9 `RootCauseHypothesis` objects directly and returns separate, immutable reasoning results. It does not modify `Evidence`, `HypothesisEvidence`, `RootCauseHypothesis`, `HypothesisStatus`, or any Sprint 9 validation behavior.

#### Architecture and Public API

- **`RootCauseReasoner`** (`fuckkit.root_cause.reasoning`) is stateless and slotted. Its `methodology` property returns the fixed identifier `REASONING_METHODOLOGY` (`"unit_evidence_balance_v1"`). `evaluate(hypotheses)` accepts any iterable of `RootCauseHypothesis` objects and returns a new `ReasoningResult`.
- **`ReasoningStatus`** is a separate `StrEnum` for reasoning assessments (`supported_by_evidence`, `contradicted_by_evidence`, `insufficient_evidence`, `conflicting_evidence`). It is not `HypothesisStatus` and does not include `UNASSESSED`, `CONFIRMED`, `PROVEN`, or `REJECTED`.
- **`RankingStatus`** is a separate `StrEnum` (`no_hypotheses`, `unique_leader`, `tied_leaders`) describing the top of a ranked set.
- **`EvidenceContribution`** records one evidence-to-hypothesis association, its role, original position, fixed unit `contribution`, and a grounded explanation.
- **`HypothesisAssessment`** records the original Sprint 9 hypothesis, its reasoning status, ordered contributions, and integer `comparative_score`.
- **`HypothesisRanking`** records one hypothesis's ID, competition `rank`, copied score and status, and `tied` flag.
- **`ReasoningResult`** aggregates canonical `assessments`, canonical `rankings`, `ranking_status`, `leader_ids`, and `methodology`, with deterministic explanations and lookup helpers (`assessment_for`, `ranking_for`, `leader`, `is_tied`, `hypothesis_count`).
- The package imports only the standard library and existing validation helpers; it still never imports `RuleEngine`, `MLClassifier`, `AnomalyDetector`, `sklearn`, or `numpy`.

#### Methodology and Scoring Interpretation

The only implemented methodology is `unit_evidence_balance_v1`:

| Association role | Directional meaning | Contribution |
| --- | --- | --- |
| `EvidenceRole.SUPPORTS` | Caller asserts the evidence supports this hypothesis | `+1` |
| `EvidenceRole.CONTRADICTS` | Caller asserts the evidence contradicts this hypothesis | `-1` |
| `EvidenceRole.CONTEXTUAL` | Caller supplies background only | `0` (excluded from directional counts and score) |

- For each hypothesis, `comparative_score = supporting_association_count - contradicting_association_count`. Each association has equal unit weight; there are no arbitrary weights, fractional scores, strength/relevance fields, or implicit role inference. No scoring configuration is exposed because the methodology and unit scale are fixed.
- The engine never infers reliability, strength, relevance, severity, or causal weight from evidence content, `evidence_type`, source, hypothesis description, category, rationale, or the Sprint 9 `HypothesisStatus`. The caller-supplied `EvidenceRole` is authoritative. Custom evidence types are preserved verbatim as labels and do not affect scoring.
- Evidence may be reused across hypotheses; each association is evaluated in its own hypothesis context with its own role. The engine does not globally deduplicate evidence records or IDs across hypotheses. Within one hypothesis, duplicate evidence IDs remain impossible because Sprint 9 rejects them.
- `comparative_score` is a **transparent comparative heuristic**, not a probability, confidence level, calibrated measurement, severity score, or proof. Its magnitude reflects only the count difference of the supplied associations: redundant or dependent supporting links still count individually, contradictory links cancel support one-for-one, and absence of directional evidence yields `0`. It is meaningful only for comparing hypotheses under the same supplied evidence roles, not as an absolute measure of truth or real-world likelihood.

`ReasoningStatus` is derived only from the presence of directional associations:

| Reasoning status | Condition | Interpretation (and non-interpretation) |
| --- | --- | --- |
| `SUPPORTED_BY_EVIDENCE` | At least one `SUPPORTS`, zero `CONTRADICTS` | Evidence supplied for this hypothesis includes support and no contradiction. Supporting evidence is **not proof** that the hypothesis is true or the root cause. |
| `CONTRADICTED_BY_EVIDENCE` | At least one `CONTRADICTS`, zero `SUPPORTS` | Evidence supplied includes contradiction and no support. This does **not** prove the hypothesis impossible or reject it. |
| `INSUFFICIENT_EVIDENCE` | Zero `SUPPORTS`, zero `CONTRADICTS` (contextual links may exist) | No directional evidence is available for assessment; this does not mean the hypothesis is harmless or false. |
| `CONFLICTING_EVIDENCE` | At least one `SUPPORTS` and at least one `CONTRADICTS` | Both directions are present and the conflict is explicitly unresolved. A nonzero score does not remove the conflict. |

Status and score are deliberately distinct: two hypotheses can share the same score yet have different statuses (for example, support-only at `+1` versus three supports and two contradictions at `+1`, the latter still `CONFLICTING_EVIDENCE`). Stored Sprint 9 statuses are neither consulted nor overwritten; an `UNASSESSED` input hypothesis can receive a Sprint 10 reasoning status while remaining `UNASSESSED` in its original object.

#### Ranking, Ties, and Determinism

- Assessments are stored in ascending `hypothesis_id` order (exact case-sensitive code-point ordering). Rankings are ordered by **descending `comparative_score`**, then ascending `hypothesis_id`. Identifier order is a canonical output order only and never breaks a tie.
- Ranks use one-based competition ordering: hypotheses with equal scores share a rank, and the next lower score skips the occupied positions (for example `1, 2, 2, 4`). `tied` is `True` exactly when at least one other supplied hypothesis has the same score, whether at the top or lower in the ranking.
- `leader_ids` contains every hypothesis at the highest score in ascending ID order, and never encodes a preference. `ranking_status` is `NO_HYPOTHESES` for an empty input, `UNIQUE_LEADER` when exactly one hypothesis has the top score, and `TIED_LEADERS` otherwise. `result.leader` returns the unique top assessment or `None` if tied/empty; `result.is_tied` is true only for a top tie.
- Ranking compares only the integer score. A conflicting hypothesis can tie with a supported one, an `INSUFFICIENT_EVIDENCE` hypothesis with score `0` can rank above a purely contradicted hypothesis with a negative score, and a hypothesis with one support and one contradiction ties another with no evidence.
- Results are independent of input order and deterministic across repeated calls: equal inputs (as sets of hypotheses) produce equal canonical results with equal hashes and identical explanation text. Each `evaluate()` call returns an immutable result; no caches, randomness, clocks, or global state are used. An empty iterable is a valid explicit `NO_HYPOTHESES` result.

#### Grounded Explanations

`EvidenceContribution.explanation`, `HypothesisAssessment.explanation`, and `ReasoningResult.explanation` are deterministic computed properties that reference only actual data from the assessed result: hypothesis IDs, evidence IDs and types from the actual contributions, association roles, positions, counts, scores, reasoning statuses, rankings, ties, and fixed methodology disclaimers. Explanations never invent evidence, references, or causes, and they do not quote free-form evidence `content`, `source`, hypothesis description, category, or caller rationale. Each `HypothesisAssessment` retains the full original hypothesis and `Evidence` objects in its contributions for callers that need those details. Assessment explanations for `SUPPORTED_BY_EVIDENCE` explicitly state that support does not prove the hypothesis is the root cause; result explanations state that ranking is not a probability, confidence level, or proof of causation.

#### Sprint 10 Example

```python
from fuckkit import (
    Evidence,
    EvidenceRole,
    EvidenceType,
    HypothesisEvidence,
    RankingStatus,
    ReasoningStatus,
    RootCauseHypothesis,
    RootCauseReasoner,
)

log_evidence = Evidence(
    evidence_id="ev-log-1",
    evidence_type=EvidenceType.LOG,
    content="Pump P-17 reported a seal leak before shutdown.",
    source="pump-controller.log",
)
pressure = Evidence(
    evidence_id="ev-metric-1",
    evidence_type=EvidenceType.METRIC,
    content="Coolant pressure stayed normal at 4.2 bar.",
    source="sensor bus",
)
operator = Evidence(
    evidence_id="ev-obs-1",
    evidence_type=EvidenceType.OBSERVATION,
    content="Operator stated the coolant pump was still running.",
    source="operator report",
)

pump_seal = RootCauseHypothesis(
    hypothesis_id="hyp-pump-seal",
    description="Cooling pump seal leak caused overheating",
    evidence=(
        HypothesisEvidence(log_evidence, EvidenceRole.SUPPORTS),
        HypothesisEvidence(pressure, EvidenceRole.CONTRADICTS),
    ),
)
sensor_fault = RootCauseHypothesis(
    hypothesis_id="hyp-sensor-fault",
    description="Temperature sensor drift caused the reported overheating",
    evidence=(
        HypothesisEvidence(pressure, EvidenceRole.SUPPORTS),
        HypothesisEvidence(operator, EvidenceRole.SUPPORTS),
    ),
)
unknown = RootCauseHypothesis(
    hypothesis_id="hyp-unknown",
    description="An unidentified transient thermal event occurred",
    evidence=(HypothesisEvidence(operator, EvidenceRole.CONTEXTUAL),),
)

result = RootCauseReasoner().evaluate((unknown, pump_seal, sensor_fault))

result.methodology == "unit_evidence_balance_v1"  # True
result.ranking_status is RankingStatus.UNIQUE_LEADER  # True
result.leader_ids == ("hyp-sensor-fault",)  # True
result.leader.hypothesis_id == "hyp-sensor-fault"  # True
result.assessment_for("hyp-sensor-fault").comparative_score == 2  # True
result.assessment_for("hyp-pump-seal").comparative_score == 0  # True
result.assessment_for("hyp-pump-seal").status is (
    ReasoningStatus.CONFLICTING_EVIDENCE
)  # True
result.assessment_for("hyp-unknown").status is (
    ReasoningStatus.INSUFFICIENT_EVIDENCE
)  # True
tuple((r.hypothesis_id, r.rank, r.tied) for r in result.rankings)
# (('hyp-sensor-fault', 1, False), ('hyp-pump-seal', 2, True), ('hyp-unknown', 2, True))
result.assessment_for("hyp-pump-seal").supporting_evidence_ids == (
    "ev-log-1",
)  # True
result.assessment_for("hyp-pump-seal").contradicting_evidence_ids == (
    "ev-metric-1",
)  # True
print(result.assessment_for("hyp-sensor-fault").explanation)
```

The unique top rank above means only that `hyp-sensor-fault` has the highest supplied evidence-balance count: two assertions of support. It is `SUPPORTED_BY_EVIDENCE`, not proven, and the two tied rank-2 hypotheses differ in status (`CONFLICTING_EVIDENCE` versus `INSUFFICIENT_EVIDENCE`) while sharing score `0`.

#### Sprint 10 Validation, Immutability, and Errors

- `EvidenceContribution`, `HypothesisAssessment`, `HypothesisRanking`, and `ReasoningResult` are frozen, slotted, value-comparable, hashable dataclasses; collections are tuples. Wrong field types (including booleans for integer fields) raise `TypeError`. Missing, reordered, or mismatched contributions, a score not equal to supporting minus contradicting counts, a status inconsistent with the contributions, invalid rank/tie data, rankings inconsistent with assessments, duplicate or out-of-order assessment IDs, wrong `leader_ids`/`ranking_status`, or unknown `methodology` raise `InvalidReasoningResultError`. No list-to-tuple or enum coercion occurs.
- `ReasoningResult` re-derives and validates rankings, top status, and leader IDs so inconsistent combinations cannot be constructed. `HypothesisRanking` validates only its local fields; full cross-entry consistency is enforced when it is placed in a `ReasoningResult`.
- `RootCauseReasoner.evaluate()` raises `TypeError` for non-iterable inputs (including `None`, strings, bytes, and a single `RootCauseHypothesis`), for non-`RootCauseHypothesis` entries (reported with their index), and `DuplicateHypothesisError` when two supplied hypotheses share the same normalized case-sensitive `hypothesis_id`. Evidence reuse across hypotheses is allowed.
- All Sprint 10 errors derive from the existing hierarchy: `InvalidReasoningInputError` and `InvalidReasoningResultError` are `RootCauseValidationError` subclasses, and `DuplicateHypothesisError` derives from `InvalidReasoningInputError`; hence they are also `RootCauseError` and `ValueError` instances.

Sprint 10 reasoning limitations and scope boundaries:

- The engine assesses only caller-supplied association roles. It does not verify that evidence is truthful, independent, current, sufficient, or causally connected to the failure, and repeated or redundant supporting links count equally with independent ones. Different evidence types, sources, wording, and Sprint 9 statuses carry no implicit weight.
- There is no reliability/relevance/strength scale, weighted scoring, statistical significance, calibration, uncertainty propagation, probability, or confidence value. The integer score supports only relative ordering within one supplied set of hypotheses and associations; scores should not be compared across unrelated calls or treated as effect sizes.
- Ties are intentionally not broken by any secondary criterion; `leader_ids` and canonical ID ordering never express a preference. Changing the supplied hypothesis set or evidence roles can change ranks and tie status without changing any individual score's definition.
- `SUPPORTED_BY_EVIDENCE` does not confirm a cause; `CONTRADICTED_BY_EVIDENCE` does not reject one; `INSUFFICIENT_EVIDENCE` does not mean low risk; `CONFLICTING_EVIDENCE` is not automatically resolved by a net-positive or net-negative score. The engine does not alter Sprint 9 hypothesis statuses or produce `CONFIRMED`/`PROVEN` outcomes.
- Within Sprint 10 itself there is no causal discovery, temporal ordering, counterfactual analysis, LLM/ML/NLP reasoning, automatic evidence extraction, cross-engine orchestration with rules/ML/anomaly, remediation recommendation, automatic persistence, or CLI integration. Sprint 11 adds explicit reporting and JSON serialization separately without changing the reasoning methodology. Sprint 12 adds optional external orchestration that calls reasoning only with explicit caller-supplied hypotheses, without changing the reasoning methodology or feeding classification/anomaly results into it. The CLI remains a placeholder.

### Sprint 11: Root-Cause Explanation and Reporting

Sprint 11 adds a deterministic reporting layer in `fuckkit.root_cause` (public names re-exported from `fuckkit`). Its purpose is to turn an already validated Sprint 10 `ReasoningResult` into an immutable, evidence-traceable report that can be inspected, archived, or exchanged. It does not re-run reasoning, change assessments or rankings, alter Sprint 9/10 models, or introduce new causal claims. Sprint 11 is owner-accepted.

#### Architecture and Workflow

The reporting pipeline is one-way and uses the existing models directly:

```text
Evidence / HypothesisEvidence / RootCauseHypothesis
    → RootCauseReasoner.evaluate()
    → ReasoningResult (Sprint 10, frozen)
    → RootCauseReporter.generate()
    → RootCauseReport (Sprint 11, frozen)
    → report_to_dict() / report_to_json()
```

- **`reports.py`** defines the immutable report models and `REPORT_LIMITATIONS`. It reuses Sprint 9/10 objects rather than copying their data: `HypothesisExplanation` holds the original `HypothesisAssessment` and `HypothesisRanking`; `EvidenceTrace` wraps the original `EvidenceContribution`; `RootCauseReport` holds the canonical ranking explanation and summary.
- **`reporting.py`** defines the stateless, slotted `RootCauseReporter`. `generate(result)` accepts only a `ReasoningResult` (otherwise `TypeError`) and reads it without mutating it. It emits `HypothesisExplanation` objects in ascending hypothesis-ID order, a canonical `RankingExplanation`, a `ReportSummary`, and the result's fixed methodology.
- **`serialization.py`** defines the explicit versioned JSON schema and strict loaders. It uses only the standard-library `json` module.
- No module imports `RuleEngine`, `MLClassifier`, `AnomalyDetector`, scikit-learn, or NumPy. Importing and using reporting/serialization does not require the optional `ml` extra.

#### Public API

- **`RootCauseReporter`** - stateless deterministic reporter. `methodology` returns `REASONING_METHODOLOGY`; `generate(result: ReasoningResult) -> RootCauseReport` validates the input type and builds the report. Repeated calls are deterministic and independent of hypothesis input order after reasoning.
- **`EvidenceTrace`** - immutable traceability view wrapping one `EvidenceContribution`. Exposes `evidence_contribution`, `evidence` (the original `Evidence` object), `evidence_id`, `evidence_type`, `role`, `source` (provenance), `content`, `hypothesis_id`, `position`, `contribution`, and a deterministic `explanation`.
- **`HypothesisExplanation`** - pairs one `HypothesisAssessment` with its `HypothesisRanking` and validates that both describe the same hypothesis with matching status and comparative score. Exposes `hypothesis`, `hypothesis_id`, `description`, `category`, `rationale`, `hypothesis_status` (preserved Sprint 9 status), `status` (Sprint 10 reasoning status), `comparative_score`, `rank`, `tied`, `is_leader` (rank 1, unique or tied), ordered `evidence_traces`, `supporting_evidence`, `contradicting_evidence`, `contextual_evidence`, the corresponding `*_evidence_ids` tuples, `assessment_explanation` (delegating to Sprint 10), `limitations`, and a deterministic `explanation`.
- **`RankingExplanation`** - immutable explanation of the canonical ranking. Exposes `ranking_status`, `leader_ids`, `rankings`, `top_score` (`None` when empty), `unique_leader_id` (`None` unless there is one unique leader), `non_leader_ids` (ranked IDs outside rank 1), `score_difference_from_top(hypothesis_id)` (top score minus that hypothesis's score; `KeyError` for unknown IDs), and a deterministic `explanation`.
- **`ReportSummary`** - immutable report-level counts and ranking outcome: `hypothesis_count`, counts for each of the four reasoning statuses, `evidence_association_count`, counts for supporting/contradicting/contextual associations, `ranking_status`, `leader_ids`, and a deterministic `explanation`.
- **`RootCauseReport`** - immutable top-level report with canonical `explanations`, `ranking_explanation`, `summary`, and `methodology` (which must equal `REASONING_METHODOLOGY`). Provides `limitations` (the fixed `REPORT_LIMITATIONS` tuple), `hypothesis_ids`, `hypothesis_count`, `ranking_status`, `leader_ids`, all `evidence_traces` in hypothesis-ID then association order, `explanation_for(hypothesis_id)` (`KeyError` if absent), and a deterministic full `explanation`.
- **`REPORT_LIMITATIONS`** - fixed tuple of report-wide methodological limitations. `REPORT_SCHEMA` (`"fuckkit.root_cause.report"`) and `REPORT_SCHEMA_VERSION` (`1`) identify the serialization schema.
- **Serialization functions** - `report_to_dict(report)`, `report_from_dict(data)`, `report_to_json(report, *, indent=2)`, and `report_from_json(payload)`.

#### Explanation, Traceability, and Ranking Semantics

- Every supplied hypothesis receives an explanation containing its identity, caller description/category, preserved Sprint 9 status, Sprint 10 reasoning status, comparative score, competition rank, tie flag, leader/non-leader role, all supporting/contradicting/contextual associations, the Sprint 10 assessment explanation, and explicit limitations.
- Every evidence association is preserved in original hypothesis association order. `EvidenceTrace` retains evidence ID, evidence type, role, provenance source, original evidence object and content, associated hypothesis ID, association position, and fixed unit contribution. Evidence is never dropped or merged; the same `Evidence` record reused across hypotheses appears once per association, with each hypothesis's own role. Within a hypothesis, Sprint 9's duplicate-evidence rule still applies.
- Reasoning statuses are preserved exactly: `SUPPORTED_BY_EVIDENCE`, `CONTRADICTED_BY_EVIDENCE`, `INSUFFICIENT_EVIDENCE`, and `CONFLICTING_EVIDENCE`. Reports repeat the Sprint 10 disclaimers and add status-specific limitations: support does not prove truth or causation, contradiction does not prove impossibility, insufficient evidence does not mean low risk, and conflicting evidence remains unresolved even when the net score is nonzero. Scores are never presented as probabilities, confidence levels, or proof.
- Explanations cover empty collections (`no_hypotheses`, no positions, leaders, or differences), single hypotheses, unique leaders, tied leaders, and non-leading hypotheses. Competition ranks and score differences are derived from the canonical rankings. A top tie is always reported as a tie with all tied leader IDs; canonical ID order is never used to select a winner.
- Report narratives are deterministic human-readable text derived only from stored identities, hypothesis descriptions/categories, reasoning statuses, comparative scores, competition ranks, tie flags, counts, association metadata (evidence IDs, type labels, provenance labels, roles, positions, contributions), and fixed disclaimers. They do not quote evidence `content` or hypothesis `rationale`, do not interpret wording, and do not infer reliability, importance, strength, or meaning from evidence type/source/content. The structured report still preserves evidence content verbatim for traceability.
- The summary includes contextual association counts and excludes contextual evidence from scores, matching Sprint 10. All counts, rankings, leaders, and statuses are re-derived and cross-validated at construction.

#### Determinism, Immutability, Validation, and Errors

- `EvidenceTrace`, `HypothesisExplanation`, `RankingExplanation`, `ReportSummary`, and `RootCauseReport` are frozen, slotted, value-comparable, hashable dataclasses; collections are tuples and narrative properties are computed on demand. `RootCauseReporter` is stateless with empty `__slots__`.
- Reports are independent of hypothesis input order (given the same reasoning result content): explanations use ascending hypothesis IDs, rankings use descending comparative score then ascending hypothesis ID, and evidence traces preserve each hypothesis's association order. Repeated generation and serialization are deterministic.
- Wrong field types (including `bool` for integer fields) raise `TypeError`. Missing, duplicate, reordered, or inconsistent ranking entries, explanation IDs, ranking statuses, leader IDs, score/status pairings, summary counts, or methodology values raise `InvalidReportError`. `RootCauseReport` validates all cross-component relationships so inconsistent combinations cannot be constructed.
- Sprint 11 extends the existing error hierarchy without changing earlier errors:

```text
RootCauseError
└── RootCauseValidationError (also ValueError)
    ├── InvalidEvidenceError
    ├── InvalidHypothesisError
    │   └── DuplicateEvidenceReferenceError
    ├── InvalidReasoningInputError
    │   └── DuplicateHypothesisError
    ├── InvalidReasoningResultError
    └── InvalidReportError
        └── ReportSerializationError
```

- Sprint 9 and Sprint 10 public APIs, model semantics, validation invariants, statuses, methodology, scoring, and ranking behavior are unchanged. Sprint 11 additions are additive exports only.

#### Serialization Design Decision and Schema

Standard-library JSON serialization was evaluated and implemented because root-cause reports are portable, auditable artifacts that benefit from deterministic archival and interchange without adding dependencies or automatic file I/O. Serialization is explicit: callers invoke the functions; no report is saved automatically.

The explicit schema (`REPORT_SCHEMA = "fuckkit.root_cause.report"`, `REPORT_SCHEMA_VERSION = 1`) has this structure, with keys emitted in this stable order:

```json
{
  "schema": "fuckkit.root_cause.report",
  "schema_version": 1,
  "methodology": "unit_evidence_balance_v1",
  "summary": {
    "hypothesis_count": 1,
    "supported_by_evidence_count": 0,
    "contradicted_by_evidence_count": 0,
    "insufficient_evidence_count": 1,
    "conflicting_evidence_count": 0,
    "evidence_association_count": 1,
    "supporting_association_count": 0,
    "contradicting_association_count": 0,
    "contextual_association_count": 1,
    "ranking_status": "unique_leader",
    "leader_ids": ["hyp-1"]
  },
  "ranking_explanation": {
    "ranking_status": "unique_leader",
    "leader_ids": ["hyp-1"],
    "rankings": [
      {
        "hypothesis_id": "hyp-1",
        "rank": 1,
        "comparative_score": 0,
        "status": "insufficient_evidence",
        "tied": false
      }
    ]
  },
  "explanations": [
    {
      "hypothesis_id": "hyp-1",
      "description": "Candidate cause",
      "category": null,
      "rationale": null,
      "hypothesis_status": "unassessed",
      "reasoning_status": "insufficient_evidence",
      "comparative_score": 0,
      "rank": 1,
      "tied": false,
      "evidence": [
        {
          "evidence_id": "ev-1",
          "evidence_type": "observation",
          "content": "Observed condition",
          "source": "test fixture",
          "role": "contextual",
          "position": 0,
          "contribution": 0
        }
      ]
    }
  ],
  "limitations": ["...fixed REPORT_LIMITATIONS entries..."]
}
```

- Rank entries contain `hypothesis_id`, `rank`, `comparative_score`, `status`, and `tied`. Each explanation preserves hypothesis fields plus each evidence association's ID, type, content, source, role, position, and contribution, so identity and association semantics survive a round trip even for evidence shared across hypotheses. Narrative explanation strings are derived properties and are intentionally not serialized, avoiding duplicate/stale prose; they are regenerated identically after loading.
- `report_to_dict()` returns newly allocated JSON-compatible containers and stable ordering. `report_to_json()` uses standard-library `json.dumps` with `ensure_ascii=False`, `allow_nan=False`, and deterministic key insertion order; `indent` defaults to `2` and may be `None` or a non-negative integer.
- Loading is strict. Exact key sets are required at every level; missing or extra keys, wrong JSON/Python types, booleans used as integers, wrong enum values, non-canonical strings (empty or with surrounding whitespace), duplicate entries, out-of-order explanations/rankings/leaders, inconsistent associations, mismatched scores/statuses/ranks/ties, invalid summaries, wrong schema identifier/version, wrong methodology, or changed limitations are rejected with `ReportSerializationError` (or `TypeError` for a wrong argument type). `report_from_dict()` rejects non-dict inputs; `report_from_json()` rejects malformed JSON, trailing data, non-object top-level values, duplicate JSON object keys, and non-finite numbers (`NaN`, `Infinity`). No silent coercion, truncation, or fallback is performed.
- `report_from_json(report_to_json(report)) == report` and `report_from_dict(report_to_dict(report)) == report` preserve equality, hashes, statuses, rankings, traceability, and regenerated narrative text. Neither loader accepts arbitrary older or future schema versions; there is no migration layer.

#### Sprint 11 Example

```python
from fuckkit import (
    Evidence,
    EvidenceRole,
    EvidenceType,
    HypothesisEvidence,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    report_from_json,
    report_to_json,
)

log_evidence = Evidence(
    evidence_id="ev-log-1",
    evidence_type=EvidenceType.LOG,
    content="Pump P-17 reported a seal leak before shutdown.",
    source="pump-controller.log",
)
pressure = Evidence(
    evidence_id="ev-metric-1",
    evidence_type=EvidenceType.METRIC,
    content="Coolant pressure stayed normal at 4.2 bar.",
    source="sensor bus",
)
operator = Evidence(
    evidence_id="ev-obs-1",
    evidence_type=EvidenceType.OBSERVATION,
    content="Operator stated the coolant pump was still running.",
    source="operator report",
)
pump_seal = RootCauseHypothesis(
    hypothesis_id="hyp-pump-seal",
    description="Cooling pump seal leak caused overheating",
    evidence=(
        HypothesisEvidence(log_evidence, EvidenceRole.SUPPORTS),
        HypothesisEvidence(pressure, EvidenceRole.CONTRADICTS),
        HypothesisEvidence(operator, EvidenceRole.SUPPORTS),
    ),
)
sensor_fault = RootCauseHypothesis(
    hypothesis_id="hyp-sensor-fault",
    description="Temperature sensor drift caused the reported overheating",
    evidence=(HypothesisEvidence(pressure, EvidenceRole.SUPPORTS),),
)

result = RootCauseReasoner().evaluate((sensor_fault, pump_seal))
report = RootCauseReporter().generate(result)

report.ranking_status.value == "tied_leaders"  # True
report.leader_ids == ("hyp-pump-seal", "hyp-sensor-fault")  # True
report.explanation_for("hyp-pump-seal").status.value == (
    "conflicting_evidence"
)  # True
report.explanation_for("hyp-pump-seal").comparative_score == 1  # True
report.explanation_for("hyp-sensor-fault").status.value == (
    "supported_by_evidence"
)  # True
report.explanation_for("hyp-sensor-fault").rank == 1  # True
report.explanation_for("hyp-sensor-fault").tied is True  # True
tuple(
    trace.role.value
    for trace in report.explanation_for("hyp-pump-seal").evidence_traces
)
# ('supports', 'contradicts', 'supports')
print(report.ranking_explanation.explanation)

payload = report_to_json(report)
restored = report_from_json(payload)
assert restored == report
assert restored.explanation == report.explanation
```

The report explains both hypotheses as tied at comparative score `+1` with different reasoning statuses (`CONFLICTING_EVIDENCE` and `SUPPORTED_BY_EVIDENCE`) and asserts no winner, even though their scores match. It preserves every evidence association and its provenance while making no claim that either hypothesis is confirmed.

#### Sprint 11 Limitations

- Reporting is a presentation and traceability layer over caller-supplied hypotheses and Sprint 10 results. It does not discover causes, extract evidence, verify truth or independence, weigh reliability, prioritize business impact, or convert scores into probabilities or confidence. It emits no `CONFIRMED` or `PROVEN` outcome.
- Report narratives are deterministic English text only. They include association metadata and hypothesis descriptions for identification, but do not quote or analyze evidence content or rationale; semantic conclusions from text are out of scope.
- Ties, conflicts, insufficient evidence, and negative scores receive the same unresolved interpretation as in Sprint 10. Canonical ID ordering exists only to make output deterministic and is never a preference.
- Serialization is explicit JSON for schema version 1 only. It provides no automatic save/load, encryption, digital signature, authenticity/integrity protection, schema migration, or cross-version conversion; callers are responsible for storage and access control of serialized evidence content. There is no CLI integration, remediation recommendation, or monitoring.

## Integration and Orchestration

Sprint 12 adds `fuckkit.integration`, a deterministic coordination layer over the existing validation, preprocessing, rule-classification, optional ML-classification, optional anomaly-detection, root-cause reasoning, and root-cause reporting engines. Its public names are re-exported from `fuckkit`. Sprint 12 is owner-accepted. The layer does not reimplement or change engine math, does not train or fit models, does not infer hypotheses or evidence from engine outputs, and does not create a combined score, vote, diagnosis, or causal claim. No deployment, server, dashboard, background job, distributed execution, external service, or Sprint 14+ feature is included. Sprint 13 builds on this layer without changing its public API or adding engine/schema functionality.

### Architecture and Data Flow

```text
failure description (str or FailureRecord) + optional caller-supplied hypotheses
    → validation (always runs)
    → preprocessing (always runs)
    → rule_classification       (if selected; deterministic RuleEngine)
    → ml_classification         (if selected; caller-supplied trained MLClassifier)
    → anomaly_detection         (if selected; caller-supplied fitted AnomalyDetector)
    → root_cause_reasoning      (if selected; caller-supplied RootCauseHypothesis values)
    → root_cause_reporting      (if selected; requires completed reasoning)
    → FailureAnalysisResult (every stage outcome + original native engine objects)
```

- **`integration/config.py`** defines `PipelineConfig`, the canonical `STAGE_ORDER`, `OPTIONAL_STAGES`, and `DEFAULT_PIPELINE_STAGES`. Stage selection is order-independent; execution and result ordering always follow `STAGE_ORDER`.
- **`integration/enums.py`** defines `PipelineStage`, `StageStatus`, `StageReason`, and `FailurePolicy`.
- **`integration/results.py`** defines immutable `StageResult` and `FailureAnalysisResult` values with cross-stage validation.
- **`integration/pipeline.py`** defines `FailureAnalysisPipeline`, which invokes only existing public engine APIs and never duplicates their logic.
- **`integration/errors.py`** defines the integration exception hierarchy.
- Validation and preprocessing are core stages: they always run and cannot be listed in configuration. Optional stages run only when selected; unselected engines are never invoked. Completed stages retain the exact native engine objects (`FailureRecord`, `PreprocessingResult`, `ClassificationResult`, `PredictionResult`, `AnomalyResult`, `ReasoningResult`, `RootCauseReport`) without copying, rescoring, or reinterpreting them.
- Rule classification, ML classification, and anomaly detection remain independent. Their outputs are exposed side by side and are never used to generate root-cause hypotheses, evidence, or causal claims. Root-cause hypotheses must be supplied by the caller for each `analyze()` call, and root-cause reporting consumes only the reasoning result.
- Importing `fuckkit` or `fuckkit.integration` does not import NumPy, SciPy, or scikit-learn. Pipeline runs that do not execute ML or anomaly stages work without the optional `ml` extra; selecting those stages without a ready supplied engine yields explicit unavailable results instead of loading optional dependencies. Optional dependencies are imported lazily only by the existing ML and anomaly engines when a fitted/trained engine actually executes.

### Public API

- **`PipelineStage`** (`StrEnum`): `VALIDATION = "validation"`, `PREPROCESSING = "preprocessing"`, `RULE_CLASSIFICATION = "rule_classification"`, `ML_CLASSIFICATION = "ml_classification"`, `ANOMALY_DETECTION = "anomaly_detection"`, `ROOT_CAUSE_REASONING = "root_cause_reasoning"`, `ROOT_CAUSE_REPORTING = "root_cause_reporting"`.
- **`StageStatus`** (`StrEnum`): `COMPLETED`, `SKIPPED`, `UNAVAILABLE`, `FAILED`.
- **`StageReason`** (`StrEnum`): `COMPLETED`, `NOT_SELECTED`, `NO_HYPOTHESES`, `PREREQUISITE_NOT_COMPLETED`, `ENGINE_NOT_CONFIGURED`, `ENGINE_NOT_READY`, `DEPENDENCY_UNAVAILABLE`, `ENGINE_ERROR`.
- **`FailurePolicy`** (`StrEnum`): `RECORD` (default) and `RAISE`.
- **`PipelineConfig(stages=None, *, failure_policy=FailurePolicy.RECORD)`** - immutable, validated, hashable configuration. `stages` is any iterable of optional `PipelineStage` values; duplicates collapse into a `frozenset`; `None` defaults to `DEFAULT_PIPELINE_STAGES` (rule classification only); an empty iterable runs only the two core stages. Listing `VALIDATION` or `PREPROCESSING`, or selecting `ROOT_CAUSE_REPORTING` without `ROOT_CAUSE_REASONING`, raises `IntegrationConfigurationError`. Wrong types raise `TypeError`. `includes(stage)` checks optional-stage selection.
- **`STAGE_ORDER`**, **`OPTIONAL_STAGES`**, **`DEFAULT_PIPELINE_STAGES`** - immutable constants for the canonical seven-stage order, the five selectable stages, and the default rule-only selection.
- **`FailureAnalysisPipeline(config=None, *, rule_engine=None, ml_classifier=None, anomaly_detector=None)`** - immutable-configuration orchestrator. The rule engine defaults to `RuleEngine(DEFAULT_RULES)`; supplied ML/anomaly engines must be `MLClassifier`/`AnomalyDetector` instances, and executing those stages requires them to be already trained/fitted (otherwise the stage is explicitly unavailable). The pipeline never calls `fit`, `fit_and_evaluate`, or any persistence operation. Properties expose the supplied `config`, `rule_engine`, `ml_classifier`, and `anomaly_detector`. `analyze(source, *, hypotheses=())` accepts a raw description string or `FailureRecord`, preserves the original description, revalidates input through the existing validation rules, and returns a `FailureAnalysisResult`.
- **`StageResult`** - frozen, slotted, value-comparable, hashable result for one stage with `stage`, `status`, `reason`, non-empty `detail`, optional native `value`, and for failures `error_type`/`error_message` (exception class name and message only; the exception object is not retained). Completed results require the matching native output type; skipped/unavailable/failed results carry no value; inaccessible or inconsistent combinations raise `InvalidStageResultError` or `TypeError`.
- **`FailureAnalysisResult`** - frozen, slotted, value-comparable, hashable integrated result containing `config` and a tuple of exactly seven `StageResult` values in canonical `STAGE_ORDER`. `stage_for(stage)` returns one stage result. Typed properties expose `failure_record`, `preprocessing_result`, and, when completed otherwise `None`, `classification_result`, `ml_prediction`, `anomaly_result`, `reasoning_result`, and `root_cause_report`. Status properties provide ordered `completed_stages`, `skipped_stages`, `unavailable_stages`, `failed_stages`, plus `has_failures`. Construction validates stage completeness/order, core completion, config/status consistency, validation-to-preprocessing provenance (including equality with deterministic preprocessing of the validated `FailureRecord`), native-output original-description preservation, failure-policy consistency, and reasoning-to-report correspondence; malformed results raise `InvalidAnalysisResultError` or `TypeError`.
- **Errors**:
  ```text
  IntegrationError (Exception)
  ├── IntegrationConfigurationError (IntegrationError, ValueError)
  ├── InvalidStageResultError (IntegrationError, ValueError)
  └── InvalidAnalysisResultError (IntegrationError, ValueError)
  ```
  Existing engine and validation exceptions retain their original types and hierarchies; the integration layer does not wrap or replace them.

### Stage Outcomes and Availability

| Status | Reason(s) | Meaning and value |
| --- | --- | --- |
| `COMPLETED` | `COMPLETED` | Core stage ran, or selected optional stage ran successfully. `value` is the original native engine object. |
| `SKIPPED` | `NOT_SELECTED` | Stage was not selected in `PipelineConfig`. No value; engine not invoked. |
| `SKIPPED` | `NO_HYPOTHESES` | Root-cause reasoning was selected, but the caller supplied no hypotheses. No reasoning is fabricated. |
| `SKIPPED` | `PREREQUISITE_NOT_COMPLETED` | Root-cause reporting was selected, but reasoning ended skipped or failed. No report is fabricated. |
| `UNAVAILABLE` | `ENGINE_NOT_CONFIGURED` | ML classification or anomaly detection was selected but no corresponding engine was supplied. No value. |
| `UNAVAILABLE` | `ENGINE_NOT_READY` | The supplied classifier is not trained or the supplied detector is not fitted (or the engine reports its not-ready error). No fitting occurs. |
| `UNAVAILABLE` | `DEPENDENCY_UNAVAILABLE` | Executing an optional engine raised `MLDependencyError` or `AnomalyDependencyError`. No value and no partial output. |
| `FAILED` | `ENGINE_ERROR` | A selected optional stage raised a genuine execution exception. Under `FailurePolicy.RECORD`, `value` is `None`, `error_type` is the exception class name, and `error_message` is its stripped message (or class name if blank). Under `FailurePolicy.RAISE`, no result is returned because the original exception is re-raised unchanged. |

- **Missing/unavailable is not failure:** missing engines, untrained/unfitted engines, and unavailable optional dependencies produce `UNAVAILABLE` stages with `has_failures == False` under both `RECORD` and `RAISE`. Callers must inspect stage status and reason rather than treating `None` typed properties as errors. Readiness probes (`is_trained`) run under the configured failure policy: `MLDependencyError`/`AnomalyDependencyError` produce `DEPENDENCY_UNAVAILABLE`, `ModelNotTrainedError`/`AnomalyModelNotTrainedError` and a `False` readiness result produce `ENGINE_NOT_READY`, while an unexpected readiness-probe exception is a genuine stage failure.
- **Input/validation errors propagate unchanged:** invalid source text raises the existing `TypeError` or `DescriptionValidationError` subclasses. Invalid `FailureRecord` fields are revalidated. When root-cause reasoning is selected, a single hypothesis, non-iterable, non-hypothesis entry, or duplicate hypothesis ID raises the existing `TypeError` or `InvalidReasoningInputError` (including `DuplicateHypothesisError`) unchanged under both policies. Other `RootCauseValidationError` subclasses raised by the reasoning engine during execution are treated as genuine stage failures. Exceptions raised by a caller-supplied hypotheses iterator also propagate. Empty hypotheses are an expected skip, not an error.
- **Failure policy behavior:** `RECORD` isolates genuine optional-stage failures and continues independent stages, so results can be partial. `RAISE` stops at the first genuine optional-stage failure and re-raises the original exception object unchanged. Expected skips/unavailable outcomes never trigger `RAISE`. A `FailureAnalysisResult` cannot record a `FAILED` stage under `RAISE`.
- **No fabricated results:** skipped, unavailable, and failed stages have `value=None`; completed outputs are never synthesized, retried, replaced, or derived from another stage. A partial result always exposes exactly what completed and why every other stage did not.

### Sprint 12 Example

Using the default rule-only configuration:

```python
from fuckkit import FailureAnalysisPipeline, PipelineStage, StageStatus

result = FailureAnalysisPipeline().analyze(
    "  Database connection refused after 3 retries.  "
)
result.failure_record.original_description
# '  Database connection refused after 3 retries.  '
result.classification_result.category  # 'database_connectivity'
result.ml_prediction is None           # True
result.stage_for(PipelineStage.ML_CLASSIFICATION).status is (
    StageStatus.SKIPPED
)  # True
result.has_failures  # False
```

Selected optional stages remain explicit when engines or hypotheses are absent:

```python
from fuckkit import (
    FailureAnalysisPipeline,
    PipelineConfig,
    PipelineStage,
    StageReason,
    StageStatus,
)

config = PipelineConfig([
    PipelineStage.ML_CLASSIFICATION,
    PipelineStage.ANOMALY_DETECTION,
    PipelineStage.ROOT_CAUSE_REASONING,
    PipelineStage.ROOT_CAUSE_REPORTING,
])
partial = FailureAnalysisPipeline(config).analyze(
    "Database connection refused after 3 retries."
)
partial.stage_for(PipelineStage.ML_CLASSIFICATION).status is (
    StageStatus.UNAVAILABLE
)  # True
partial.stage_for(PipelineStage.ML_CLASSIFICATION).reason is (
    StageReason.ENGINE_NOT_CONFIGURED
)  # True
partial.stage_for(PipelineStage.ROOT_CAUSE_REASONING).reason is (
    StageReason.NO_HYPOTHESES
)  # True
partial.stage_for(PipelineStage.ROOT_CAUSE_REPORTING).reason is (
    StageReason.PREREQUISITE_NOT_COMPLETED
)  # True
partial.has_failures  # False
```

Using the trained `model`, fitted `detector`, and `sensor_fault`/`pump_seal` hypotheses from the earlier examples, all stages can run together and the resulting report still uses the existing schema-v1 serialization:

```python
from fuckkit import (
    FailureAnalysisPipeline,
    PipelineConfig,
    PipelineStage,
    STAGE_ORDER,
    report_from_json,
    report_to_json,
)

full = FailureAnalysisPipeline(
    PipelineConfig([
        PipelineStage.RULE_CLASSIFICATION,
        PipelineStage.ML_CLASSIFICATION,
        PipelineStage.ANOMALY_DETECTION,
        PipelineStage.ROOT_CAUSE_REASONING,
        PipelineStage.ROOT_CAUSE_REPORTING,
    ]),
    ml_classifier=model,
    anomaly_detector=detector,
)
analysis = full.analyze(
    "SQLSTATE[08006] database connection failed after migration",
    hypotheses=(sensor_fault, pump_seal),
)
analysis.completed_stages == STAGE_ORDER  # True
analysis.classification_result.category   # 'database_connectivity'
assert analysis.ml_prediction is not None
assert analysis.anomaly_result is not None
assert analysis.root_cause_report is not None
restored = report_from_json(report_to_json(analysis.root_cause_report))
assert restored == analysis.root_cause_report
```

### Sprint 12 Limitations and Non-Goals

- **Coordination only:** the integration layer adds no scoring, probabilities, rankings, causal claims, or anomaly-as-causal-evidence logic. Native outputs remain independent and side by side; there is no rule/ML/anomaly voting, ensemble, fusion, or hybrid decision. The engine-level limitations documented above still apply to every output.
- **Caller-supplied engines and hypotheses:** the pipeline never trains or fits models, loads artifacts, selects models, generates hypotheses, or extracts evidence. Supplied engines must already be ready; hypotheses are explicit per-call inputs and remain caller assertions.
- **One description per call:** there is no batch orchestrator, streaming, caching, monitoring loop, background execution, concurrency model, retry, or distributed processing. No automatic persistence or integrated-result JSON schema exists; the only integration-adjacent serialization is the existing explicit schema-v1 root-cause report serialization described in Sprint 11.
- **Failure recording is not recovery:** `FailurePolicy.RECORD` captures only exception type name and message and lets independent stages continue; it does not retry, roll back, mask dependencies, or store tracebacks. `FailurePolicy.RAISE` re-raises the first genuine optional-stage failure unchanged.
- **No new inputs or services:** descriptions remain plain text; no file upload, web/API server, dashboard, database, cloud deployment, network call, external service, secret management, or CLI integration is implemented.
- **Future work not implemented:** Sprints 14–19, deployment/cloud infrastructure, web/API servers, dashboards, background or distributed jobs, LLM diagnosis, automated remediation, causal discovery, external services, fused decision logic, and automatic model/hypothesis generation remain unimplemented and out of scope. The package remains pre-alpha and is not production-ready.

### Sprint 13: End-to-End Workflow Validation and Integration Hardening

Sprint 13 is implemented and verified but pending owner acceptance. Its purpose is to validate Sprint 12 orchestration end to end and harden only genuine integration-contract edges. It adds **no** engines, rules, taxonomy changes, ML algorithms, anomaly math, root-cause reasoning/reporting methodology, report schema or serialization contracts, new public names, causal claims, confidence/reliability scores, fused decisions, caching, concurrency, background jobs, or external integrations. It does not modify any Sprint 1–11 engine or Sprint 12 public API.

#### Targeted Integration Hardening

Only three narrow integration behaviors were changed, each covered by regression tests:

1. **Readiness-probe exceptions follow the configured failure policy.** Checking `is_trained` on a supplied optional engine now executes inside the stage failure-policy boundary. An unexpected exception from the readiness property is recorded as `FAILED`/`ENGINE_ERROR` (exception type name and stripped message) under `FailurePolicy.RECORD` and re-raised unchanged under `FailurePolicy.RAISE`, instead of bypassing the policy. A `False` result or `ModelNotTrainedError`/`AnomalyModelNotTrainedError` still yields `UNAVAILABLE`/`ENGINE_NOT_READY`; `MLDependencyError`/`AnomalyDependencyError` still yields `UNAVAILABLE`/`DEPENDENCY_UNAVAILABLE` without failing the pipeline.
2. **Root-cause reasoning input errors are identified precisely.** Only `TypeError` and `InvalidReasoningInputError` (including `DuplicateHypothesisError`) are treated as caller input errors that propagate unchanged. Other `RootCauseValidationError` subclasses raised while the reasoning engine executes (for example `InvalidReasoningResultError`) are genuine engine failures under the configured policy; under `RECORD`, reporting then skips with `PREREQUISITE_NOT_COMPLETED`. This prevents engine validation failures from being misclassified as invalid caller input.
3. **Preprocessing stage values are verified against deterministic preprocessing.** `FailureAnalysisResult` construction now checks that the completed preprocessing value equals `preprocess(record)` for its validated `FailureRecord`, including normalized text, tokens, and keywords, not only matching original/validated description fields. A tampered or inconsistent preprocessing stage raises `InvalidAnalysisResultError`.

#### Validated Workflows and Cross-Engine Contracts

Sprint 13 tests validate complete workflows A–F using real engines, spies, monkeypatched call wrappers, and deterministic synthetic fixtures:

- **A — Rule-only:** validation → preprocessing → rule classification, with skipped optional stages, preserved original text, native `FailureRecord`/`PreprocessingResult`/`ClassificationResult` identity and types, and unchanged rule engine state.
- **B — Trained ML only:** validation → preprocessing → ML classification over a caller-trained `MLClassifier`; rule and anomaly engines are never invoked, readiness of unselected engines is not probed, no training/persistence methods run, and the native `PredictionResult` and engine state are preserved.
- **C — Fitted anomaly only:** validation → preprocessing → anomaly detection over a caller-fitted `AnomalyDetector`; unselected engines are not invoked, orchestrator does not fit or save detectors, and the native `AnomalyResult` and fitted thresholds/state are preserved.
- **D — Root-cause reasoning/reporting:** caller-supplied hypotheses with conflicting evidence, ties, insufficient/contextual evidence, no evidence, reused evidence, and all supported/contradicted statuses flow through reasoning and reporting with original hypothesis objects, deterministic canonical ordering, complete evidence traceability, schema-v1 report round trips, and no hypothesis inference from other engine outputs.
- **E — Combined full pipeline:** all seven stages complete in canonical order with both failure policies, each completed stage retaining the exact native object returned by its engine; original descriptions remain unchanged across stages; caller-owned engine and hypothesis states remain unchanged; repeated calls with reversed hypothesis order produce equal results, hashes, and report JSON.
- **F — Partial/mixed execution:** missing engines, untrained/unfitted engines, dependency-unavailable engines, no hypotheses, failed rule/ML/anomaly/reasoning/reporting stages, skipped reporting prerequisites, and invalid native engine outputs are tested under both `RECORD` and `RAISE`, including short-circuiting after the first `RAISE` failure and continued independent stages under `RECORD`.

Additional contract checks cover noncanonical `FailureRecord` input revalidation without mutating the caller's object, unselected-stage isolation (including hypotheses generators not being consumed and invalid hypotheses ignored when reasoning is unselected), and exhaustive consistency across all 24 valid optional-stage selection combinations.

#### Edge, Failure, and Resilience Coverage

Tests cover empty, whitespace-only, punctuation-only, non-string, over-limit, exactly-10,000-character, padded-over-10,000-character (trimmed within limit), unmatched, Unicode (CJK, Cyrillic, accented Latin), technical (URLs, Windows paths, HTTP/error codes), multi-line, and internal-whitespace-varied inputs. They also cover real insufficient-data failures during `MLClassifier.fit`/`AnomalyDetector.fit` (leaving engines untrained and pipeline stages `UNAVAILABLE`/`ENGINE_NOT_READY` rather than failed), empty and duplicate hypotheses with reporting selected, conflicting/tied/insufficient/no-evidence hypotheses, dependency errors, readiness-probe exceptions, not-ready errors raised during prediction, unexpected exceptions, invalid engine return types (`InvalidStageResultError`), invalid preprocessing stage values (`InvalidAnalysisResultError`), and malformed report serialization (`ReportSerializationError`). All input/validation errors continue to propagate unchanged under both policies.

#### Optional Dependencies, Import Isolation, and Packaging

Sprint 13 adds an isolated subprocess check run with no site-packages available. It verifies that importing `fuckkit`, `fuckkit.integration`, `fuckkit.ml`, `fuckkit.anomaly`, and `fuckkit.root_cause` does not import NumPy, SciPy, or scikit-learn; rule-only and root-cause-only workflows and report serialization succeed without optional packages; unconfigured, untrained, and simulated missing-dependency ML/anomaly stages produce explicit `UNAVAILABLE` results; real `MLClassifier.fit`/`AnomalyDetector.fit` attempts raise `MLDependencyError`/`AnomalyDependencyError`; and optional packages remain unimported. Existing package-discovery/layout tests confirm `pyproject.toml` still exposes the unchanged `src/fuckkit` package set, and `pip check` reports no broken requirements in the verification environment.

#### Determinism and Bounded Performance

Determinism is verified through repeated calls on the same pipeline, fresh calls across engine combinations, reversed hypothesis input order, repeated failure outcomes, and repeated report dictionary/JSON round trips; equal results are distinct immutable objects with equal hashes and identical serialized report payloads. Bounded stress tests exercise all 24 valid stage selections, a 10,000-character description through the combined pipeline, 60 hypotheses with repeated evidence associations and report serialization, repeated full-pipeline runs over a shared engine pair, and a near-10,000-character technical-token description. No wall-clock timing thresholds are asserted, and no caching, concurrency, background work, retries, or distributed execution was added. Observed locally on Windows with Python 3.15.2: the Sprint 13 stress workloads complete within the regular test suite, and the full suite of 1,118 tests completed in about 68 seconds; these are single-machine observations, not performance guarantees or benchmarks for other inputs/hardware.

#### Sprint 13 Limitations and Future Work

Sprint 13 provides behavioral tests and narrow contract hardening, not a formal proof, production validation, real-world dataset evaluation, or benchmark. Tests requiring scikit-learn skip when the optional `ml` extra is absent; the isolated subprocess test does not require it. The underlying engine and integration limitations documented above remain: one description per call, no batch orchestration, caching, concurrency, background/distributed execution, automatic persistence, fused decision logic, causal discovery, remediation, or deployment. Sprint 13 remains pending independent owner acceptance; Sprints 14+ are not started.

## Input Constraints

`validate_description(description: str) -> str` applies the following rules:

| Aspect | Behavior |
| --- | --- |
| Accepted input type | `str` only. Any non-string value raises `TypeError`. |
| Maximum character length | 10,000 characters (`MAX_DESCRIPTION_LENGTH`), measured after surrounding whitespace is trimmed. |
| Empty input | `""` raises `EmptyDescriptionError` with the message `description must not be empty`. |
| Whitespace-only input | Raises `EmptyDescriptionError` with the message `description must not contain only whitespace`. |
| Missing alphanumeric content | Punctuation-only or symbol-only text raises `NonAlphanumericDescriptionError`. Unicode letters and digits count as alphanumeric. |
| Input exceeding maximum length | Raises `DescriptionTooLongError`. |
| Normalization | Leading and trailing whitespace is trimmed. Nothing else is changed: case, punctuation, internal whitespace, and line breaks are preserved. |
| Expected output | A `str`: the validated, trimmed description. |
| Original text | The caller's string is never mutated. `FailureRecord` preserves the raw `original_description` alongside `validated_description`. |

Validation checks run in this order: type, trimming, empty/whitespace-only, maximum length, alphanumeric content.

Preprocessing entry points that accept a description (`normalize_description`, `tokenize`, and `preprocess` with a string) re-apply validation, so the same constraints and exceptions apply. `preprocess()` with a `FailureRecord` re-validates the record's `validated_description`.

### Exception Hierarchy

```text
TypeError                                # non-string input
ValueError
└── DescriptionValidationError
    ├── EmptyDescriptionError            # empty or whitespace-only input
    ├── DescriptionTooLongError          # trimmed length exceeds 10,000
    └── NonAlphanumericDescriptionError  # no alphanumeric characters
```

All content validation errors inherit from `DescriptionValidationError`, which is a `ValueError`, so callers can catch either the specific error or the general category.

## Current Limitations

- Failure inputs are plain-text descriptions only. File uploads, API endpoints, databases, and external integrations do not exist. ML and anomaly model artifacts can be persisted only through explicit local `save()`/`load()` calls; root-cause reports can be converted only through explicit JSON serialization functions; `FailureAnalysisResult` itself has no JSON schema or serializer; there is no default location or automatic persistence.
- Validation, the `FailureRecord` model, deterministic preprocessing, the rule engine foundation, the bounded initial taxonomy/default rules, rule-match evidence, and the optional independent supervised ML engine are implemented. The optional independent unsupervised anomaly-detection engine, the immutable root-cause data-model foundation, and the deterministic root-cause reasoning engine are also implemented, so Sprints 1–12 are implemented and owner-accepted; Sprint 8: owner-accepted 29 December 2026, Sprint 9: owner-accepted 31 December 2026, Sprint 10: owner-accepted 31 December 2026, and Sprints 11 and 12: owner-accepted. Sprint 13 adds end-to-end workflow validation, edge/failure resilience coverage, determinism and bounded stress tests, optional-dependency import isolation, and narrow Sprint 12 contract hardening without adding engines, algorithms, schemas, or new scoring; it is implemented and verified but pending owner acceptance. Sprints 14+ remain planned/not started and separately authorized. The default rule library is intentionally small and is not a comprehensive rule system or root-cause catalogue. The ML engine uses only the eight built-in taxonomy labels and requires sufficiently represented labelled data; the anomaly engine learns only from caller-supplied unlabelled reference descriptions; no built-in real-world dataset exists for either engine.
- Preprocessing is lexical and deterministic, not statistical: there is no stemming, lemmatization, spell correction, part-of-speech tagging, named-entity recognition, embeddings, or language model.
- The tokenizer is regular-expression based and is not a programming-language parser. Punctuation outside the connector set separates tokens, so complex URLs, Windows-style paths, and contractions such as `doesn't` may split; writing systems without word separators (for example Chinese or Japanese) remain one token per uninterrupted run. Separating punctuation is dropped from tokens but retained in `normalized_description`.
- `DEFAULT_STOPWORDS` covers common English function words only; pass custom stopwords for other languages or domains. Keyword deduplication is case-insensitive and keeps the first spelling.
- Classification uses caller-supplied or default explicit rules with exact whole-token, case-insensitive matching. There are no wildcards, regular expressions, stemming, negation parsing, or natural-language inference. The highest-precedence matching rule is selected for `category` and `matched_rule_id`, while all matching rules remain available in `matches`.
- Custom rule category names are free-form strings and are not validated against `FailureCategory` (only the built-in `DEFAULT_RULES` use taxonomy values); rule IDs are only checked for uniqueness within a `RuleEngine`. Rules are manually authored and immutable. The built-in taxonomy is deliberately bounded to eight categories and 30 rules and does not cover many failure domains or phrasings.
- Rule-match evidence is limited to actual observed tokens, supporting `matched_tokens`, ordered matches, and deterministic `selection_reason` text. A match or high priority does not establish probability, severity, or root cause, and different categories may share lexical cues. Unmatched results include actual `observed_tokens` but do not report near-miss rules or which rules were blocked by exclusions. For manually constructed results whose stored matches are not ordered by engine precedence, `selection_reason` identifies only the first stored entry.
- The Sprint 9 root-cause foundation provides immutable, validated data models for hypotheses, evidence, and evidence roles; Sprint 10 adds deterministic assessment, ranking, tie handling, and grounded explanation generation over caller-supplied roles; and Sprint 11 adds immutable reports, complete evidence traceability, ranking/summary explanations, and explicit versioned JSON serialization over Sprint 10 results. There is no evidence weighting, reliability/strength/relevance scale, probability or confidence estimate, causal discovery, automatic evidence extraction, or remediation; evidence roles and statuses are caller-supplied assertions. Reasoning statuses and integer comparative scores are evidence-relative heuristics, not proof: support does not confirm a cause, contradiction does not reject one, conflicting evidence is not silently resolved, and ties are not broken by fabricated criteria. Report narratives do not quote or interpret evidence content or rationale, and serialization is schema-v1 JSON only with no automatic persistence, encryption, signing, integrity authentication, or cross-version migration. Automated remediation, monitoring infrastructure, real-time monitoring service, alerting infrastructure, fused rule/ML/anomaly decision logic, combined classification/anomaly decision engines, LLM reasoning, and diagnostic features beyond structured root-cause reporting and deterministic orchestration are not implemented. Sprint 12 orchestration coordinates independent engines only when selected and exposes native outputs side by side; it does not feed classification or anomaly outputs into root-cause reasoning, derive hypotheses, or merge outputs into a new decision or score. Rule-precedence explanations are not causal diagnoses. ML predictions expose model-relative class probabilities and a confidence property (the probability assigned to the predicted category), but these are not calibrated real-world reliability, severity, or root-cause claims; real-world performance depends on training-data quality, quantity, diversity, and representativeness. Anomaly results describe deviation from a caller-supplied reference profile only; an anomaly is not proof of error, danger, severity, business impact, failure likelihood, or root cause. Root-cause reasoning operates only on the supplied Sprint 9 hypothesis objects, root-cause reporting operates only on the supplied Sprint 10 reasoning result, and neither invokes the rule, ML, or anomaly engines.
- ML training requires at least two taxonomy labels and at least two unique examples per label after de-duplication; held-out evaluation additionally requires a stratified split with every label in both portions, so tiny datasets raise explicit errors rather than producing fabricated metrics. Features are whole-token TF-IDF features from existing preprocessing with optional token n-grams; no embeddings, semantic inference, or online learning are provided. Saved model artifacts are trusted-local pickle-based files tied to compatible Python/scikit-learn versions and are never created automatically.
- Anomaly fitting requires at least five token-distinct effective validated reference descriptions after exact-string preparation de-duplication, token-equivalence collapsing, and rejection of empty-token descriptions, plus a usable non-stopword vocabulary. Features are two bounded full-centroid TF-IDF profile features with an implicit orthogonal out-of-vocabulary subspace over existing preprocessing tokens, paired with an isolation forest and a joint threshold cross-fitted on deterministic out-of-fold median-normalized scores; there are no embeddings, semantic inference, real-world benchmark datasets, streaming/incremental fits, batch scoring, or built-in monitoring. Calibration is nominal rather than a formal false-positive guarantee, and out-of-vocabulary or distribution-shifted descriptions can behave differently from calibration folds. Evaluation metrics are available only from independently labelled examples; without them, anomaly performance is unknown, and scores are model-relative dimensionless deviations rather than probabilities, severity, or causal claims. Anomaly artifacts use a separate format-version-2 trusted-local pickle format, reject version 1, and are never created automatically.
- The Sprint 12 integration layer runs validation and preprocessing unconditionally, then selected optional stages in a fixed order. It never trains or fits models, never infers hypotheses or evidence from rule/ML/anomaly outputs, and never produces fused scores or decisions. Missing engines, untrained/unfitted engines, and unavailable optional dependencies are explicit unavailable stages rather than failures; `RECORD` captures only exception type name/message for genuine optional-stage failures, while `RAISE` re-raises the original exception. It orchestrates one description per call with no batch orchestration, caching, background/distributed execution, monitoring, or automatic persistence; integrated results have no dedicated serialization schema beyond the native engines and the existing root-cause report JSON format. Sprint 13 adds deterministic preprocessing-stage verification in integrated results and makes readiness-probe failures follow the configured failure policy while preserving all earlier engine behavior and output semantics. The pipeline does not change any earlier engine behavior or output semantics.
- The `fuck` CLI entry point exists but only prints a placeholder notice; `cli.py` is otherwise a placeholder and does not expose ML, anomaly, root-cause, or integration commands.
- `FailureRecord.from_description` is the validated entry point. Direct dataclass construction stores the supplied fields without re-validating them; `preprocess(record)` and the integration pipeline re-validate the record's `validated_description` before use.

## Planned Development Roadmap

| Part | Sprint | Scope | Status |
| --- | --- | --- | --- |
| Part I | Sprint 1 | Project foundation, packaging, test framework | Complete — owner accepted |
| Part I | Sprint 2 | `FailureRecord` data model and input validation | Complete — owner accepted |
| Part I | Sprint 3 | Preprocessing and structuring | Complete — owner accepted |
| Part I | Sprint 4 | Rule engine foundation and classification results | Complete — owner accepted |
| Part I | Sprint 5 | Initial failure taxonomy and default rule library | Complete — owner accepted |
| Part I | Sprint 6 | Rule-match evidence and ambiguity reporting | Complete — owner accepted |
| Part I | Sprint 7 | Optional supervised machine-learning engine (`fuckkit.ml`) | Complete — owner accepted |
| Part I | Sprint 8 | Optional unsupervised anomaly-detection engine (`fuckkit.anomaly`) | Complete — owner accepted 29 December 2026 |
| Part V | Sprint 9 | Root-cause analysis foundation: immutable hypotheses, evidence, roles, and status models (`fuckkit.root_cause`) | Complete — owner accepted 31 December 2026 |
| Part V | Sprint 10 | Deterministic root-cause reasoning: evidence contributions, assessments, comparison ranking, ties, and grounded explanations (`RootCauseReasoner`, `ReasoningResult`) | Complete — owner accepted 31 December 2026 |
| Part V | Sprint 11 | Root-cause explanation and reporting: immutable reports, traceability, ranking explanations, summary, and explicit versioned JSON (`RootCauseReporter`, `RootCauseReport`) | Complete — owner accepted |
| Integration | Sprint 12 | Integration foundation and deterministic orchestration: immutable config and results, explicit stage status/reason/failure policy, optional engine availability, partial completion, report serialization integration (`FailureAnalysisPipeline`, `FailureAnalysisResult`) | Complete — owner accepted |
| Integration | Sprint 13 | End-to-end workflow validation and integration hardening: workflows A–F, edge/failure resilience, cross-engine provenance and immutability contracts, determinism, bounded stress, optional-dependency isolation, targeted Sprint 12 contract validation fixes | Complete — implemented and verified; pending owner acceptance |
| Later parts | TBD | Sprints 14–19, causal discovery, LLM reasoning, comprehensive rule-library expansion, diagnostics beyond root-cause reporting and deterministic orchestration, fused rule/ML/anomaly decision logic, remediation, monitoring, deployment, web/API servers, dashboards, background/distributed jobs, CLI features | Planned — not started |

The roadmap is indicative. Sprints 1–13 are implemented; Sprints 1–12 are owner-accepted (Sprint 8: owner-accepted 29 December 2026; Sprint 9: owner-accepted 31 December 2026; Sprint 10: owner-accepted 31 December 2026; Sprints 11 and 12: owner-accepted). Sprint 13 is implemented and verified but pending owner acceptance. Sprints 14+ remain planned/not started and separately authorized. Nothing beyond Sprint 13 is implemented in this codebase. Causal discovery, LLM reasoning, fused rule/ML/anomaly decision logic, remediation, monitoring, and diagnostic features beyond structured root-cause reporting and deterministic orchestration have not been started.
