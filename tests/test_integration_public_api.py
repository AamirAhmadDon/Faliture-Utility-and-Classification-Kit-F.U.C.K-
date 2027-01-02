"""Public API, import isolation, regression, and packaging tests for Sprint 12."""

from __future__ import annotations

import importlib
import subprocess
import sys
import tomllib
from pathlib import Path

import fuckkit
import fuckkit.anomaly as anomaly
import fuckkit.integration as integration
import fuckkit.ml as ml
import fuckkit.root_cause as root_cause
from fuckkit import (
    DEFAULT_RULES,
    AnomalyDetector,
    Evidence,
    EvidenceRole,
    EvidenceType,
    FailureAnalysisPipeline,
    HypothesisEvidence,
    IntegrationConfigurationError,
    IntegrationError,
    InvalidAnalysisResultError,
    InvalidStageResultError,
    MLClassifier,
    RootCauseHypothesis,
    RootCauseReasoner,
    RootCauseReporter,
    RuleEngine,
    preprocess,
    report_from_json,
    report_to_json,
    validate_description,
)

BASELINE_PUBLIC_NAMES = {
    "DEFAULT_ANOMALY_RANDOM_STATE",
    "DEFAULT_RANDOM_STATE",
    "DEFAULT_RULES",
    "DEFAULT_STOPWORDS",
    "MAX_DESCRIPTION_LENGTH",
    "MIN_DISTINCT_LABELS",
    "MIN_EXAMPLES_PER_CLASS",
    "MIN_REFERENCE_DESCRIPTIONS",
    "SUPPORTED_LABELS",
    "AnomalyConfigurationError",
    "AnomalyDependencyError",
    "AnomalyDetector",
    "AnomalyError",
    "AnomalyEvaluationDataError",
    "AnomalyEvaluationExample",
    "AnomalyEvaluationResult",
    "AnomalyFeatureError",
    "AnomalyFitError",
    "AnomalyLoadError",
    "AnomalyModelConfig",
    "AnomalyModelNotTrainedError",
    "AnomalyPersistenceError",
    "AnomalyPredictionError",
    "AnomalyResult",
    "AnomalySaveError",
    "AnomalyStatus",
    "ClassProbability",
    "ClassificationResult",
    "ClassificationRule",
    "ClassificationStatus",
    "ConflictingTrainingLabelsError",
    "DescriptionTooLongError",
    "DescriptionValidationError",
    "DuplicateEvidenceReferenceError",
    "DuplicateHypothesisError",
    "EmptyAnomalyEvaluationDataError",
    "EmptyDescriptionError",
    "EmptyReferenceDataError",
    "EmptyTrainingDataError",
    "EvaluationResult",
    "Evidence",
    "EvidenceContribution",
    "EvidenceRole",
    "EvidenceTrace",
    "EvidenceType",
    "FailureCategory",
    "FailureRecord",
    "HypothesisAssessment",
    "HypothesisEvidence",
    "HypothesisExplanation",
    "HypothesisRanking",
    "HypothesisStatus",
    "InsufficientAnomalyEvaluationDataError",
    "InsufficientEvaluationDataError",
    "InsufficientReferenceDataError",
    "InsufficientTrainingDataError",
    "InvalidAnomalyEvaluationExampleError",
    "InvalidEvidenceError",
    "InvalidHypothesisError",
    "InvalidLabelError",
    "InvalidReasoningInputError",
    "InvalidReasoningResultError",
    "InvalidReferenceDescriptionError",
    "InvalidReportError",
    "InvalidTrainingExampleError",
    "MLError",
    "MLClassifier",
    "MLDependencyError",
    "MLModelConfig",
    "ModelConfigurationError",
    "ModelLoadError",
    "ModelNotTrainedError",
    "ModelPersistenceError",
    "ModelSaveError",
    "NonAlphanumericDescriptionError",
    "PerClassMetrics",
    "PredictionError",
    "PredictionResult",
    "PreprocessingResult",
    "REASONING_METHODOLOGY",
    "REPORT_LIMITATIONS",
    "REPORT_SCHEMA",
    "REPORT_SCHEMA_VERSION",
    "RankingExplanation",
    "RankingStatus",
    "ReasoningResult",
    "ReasoningStatus",
    "ReferenceDataError",
    "ReferenceDataset",
    "ReportSerializationError",
    "ReportSummary",
    "RootCauseError",
    "RootCauseHypothesis",
    "RootCauseReasoner",
    "RootCauseReporter",
    "RootCauseReport",
    "RootCauseValidationError",
    "RuleEngine",
    "RuleMatch",
    "TrainingDataError",
    "TrainingDataset",
    "TrainingExample",
    "TrainingSplit",
    "__version__",
    "evaluate_anomaly_detector",
    "extract_anomaly_feature_tokens",
    "extract_feature_tokens",
    "extract_keywords",
    "normalize_description",
    "prepare_reference_data",
    "prepare_training_data",
    "preprocess",
    "report_from_dict",
    "report_from_json",
    "report_to_dict",
    "report_to_json",
    "split_training_data",
    "tokenize",
    "validate_description",
}

SPRINT_12_PUBLIC_NAMES = {
    "DEFAULT_PIPELINE_STAGES",
    "OPTIONAL_STAGES",
    "STAGE_ORDER",
    "FailureAnalysisPipeline",
    "FailureAnalysisResult",
    "FailurePolicy",
    "IntegrationConfigurationError",
    "IntegrationError",
    "InvalidAnalysisResultError",
    "InvalidStageResultError",
    "PipelineConfig",
    "PipelineStage",
    "StageReason",
    "StageResult",
    "StageStatus",
}


def test_sprint_12_public_exports_preserve_existing_api() -> None:
    assert fuckkit.__version__ == "0.1.0"
    assert fuckkit.integration is integration
    assert fuckkit.ml is ml
    assert fuckkit.anomaly is anomaly
    assert fuckkit.root_cause is root_cause
    assert len(fuckkit.__all__) == len(set(fuckkit.__all__))
    assert len(integration.__all__) == len(set(integration.__all__))
    assert set(integration.__all__) == SPRINT_12_PUBLIC_NAMES
    assert BASELINE_PUBLIC_NAMES <= set(fuckkit.__all__)
    assert SPRINT_12_PUBLIC_NAMES <= set(fuckkit.__all__)
    assert set(fuckkit.__all__) == (
        BASELINE_PUBLIC_NAMES | SPRINT_12_PUBLIC_NAMES
    )

    for name in fuckkit.__all__:
        assert hasattr(fuckkit, name), f"missing top-level export: {name}"
    for name in integration.__all__:
        assert hasattr(
            integration, name
        ), f"missing integration export: {name}"
        assert getattr(fuckkit, name) is getattr(integration, name)


def test_integration_error_hierarchy() -> None:
    assert issubclass(IntegrationError, Exception)
    for error_type in (
        IntegrationConfigurationError,
        InvalidStageResultError,
        InvalidAnalysisResultError,
    ):
        assert issubclass(error_type, IntegrationError)
        assert issubclass(error_type, ValueError)


def test_importing_and_using_integration_does_not_import_ml_dependencies() -> (
    None
):
    package_root = str(Path(fuckkit.__file__).resolve().parent.parent)
    search_paths = [package_root]
    for path in sys.path:
        if path and path not in search_paths and Path(path).is_dir():
            search_paths.append(path)
    script = (
        "import sys\n"
        "for path in reversed(sys.argv[1:]):\n"
        "    if path not in sys.path:\n"
        "        sys.path.insert(0, path)\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
        "import fuckkit\n"
        "import fuckkit.integration\n"
        "from fuckkit import (\n"
        "    Evidence, EvidenceRole, EvidenceType,\n"
        "    FailureAnalysisPipeline, FailurePolicy, HypothesisEvidence,\n"
        "    PipelineConfig, PipelineStage, RootCauseHypothesis,\n"
        "    StageReason, StageStatus, report_from_json, report_to_json,\n"
        ")\n"
        "rule_result = FailureAnalysisPipeline().analyze(\n"
        "    'Database connection refused'\n"
        ")\n"
        "assert rule_result.classification_result.category == (\n"
        "    'database_connectivity'\n"
        ")\n"
        "assert rule_result.ml_prediction is None\n"
        "assert rule_result.anomaly_result is None\n"
        "evidence = Evidence(\n"
        "    evidence_id='ev-1',\n"
        "    evidence_type=EvidenceType.LOG,\n"
        "    content='Database connection refused before query execution.',\n"
        "    source='integration-isolation-test.log',\n"
        ")\n"
        "hypothesis = RootCauseHypothesis(\n"
        "    hypothesis_id='hyp-1',\n"
        "    description='Database outage caused the failure.',\n"
        "    evidence=(\n"
        "        HypothesisEvidence(evidence=evidence, role=EvidenceRole.SUPPORTS),\n"
        "    ),\n"
        ")\n"
        "reasoning_config = PipelineConfig((\n"
        "    PipelineStage.ROOT_CAUSE_REASONING,\n"
        "    PipelineStage.ROOT_CAUSE_REPORTING,\n"
        "))\n"
        "report_result = FailureAnalysisPipeline(reasoning_config).analyze(\n"
        "    'Database connection refused', hypotheses=(hypothesis,)\n"
        ")\n"
        "report = report_result.root_cause_report\n"
        "assert report is not None\n"
        "assert report_from_json(report_to_json(report)) == report\n"
        "unavailable = FailureAnalysisPipeline(PipelineConfig((\n"
        "    PipelineStage.ML_CLASSIFICATION,\n"
        "    PipelineStage.ANOMALY_DETECTION,\n"
        "))).analyze('Database connection refused')\n"
        "assert unavailable.stage_for(\n"
        "    PipelineStage.ML_CLASSIFICATION\n"
        ").status is StageStatus.UNAVAILABLE\n"
        "assert unavailable.stage_for(\n"
        "    PipelineStage.ML_CLASSIFICATION\n"
        ").reason is StageReason.ENGINE_NOT_CONFIGURED\n"
        "assert unavailable.stage_for(\n"
        "    PipelineStage.ANOMALY_DETECTION\n"
        ").status is StageStatus.UNAVAILABLE\n"
        "assert 'sklearn' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, *search_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_existing_engine_behavior_remains_available_after_integration() -> None:
    assert validate_description("  Database connection refused  ") == (
        "Database connection refused"
    )
    preprocessing = preprocess("HTTP 404 on 10.0.0.1")
    assert preprocessing.keywords == ("HTTP", "404", "10.0.0.1")
    rule_result = RuleEngine(DEFAULT_RULES).evaluate(
        preprocess("Database connection refused")
    )
    assert rule_result.category == "database_connectivity"
    assert MLClassifier().pipeline is None
    assert AnomalyDetector().is_trained is False

    evidence = Evidence(
        evidence_id="ev-public",
        evidence_type=EvidenceType.OBSERVATION,
        content="Observed condition for public API regression test.",
        source="public-api-test",
    )
    hypothesis = RootCauseHypothesis(
        hypothesis_id="hyp-public",
        description="Candidate cause for public API regression test.",
        evidence=(
            HypothesisEvidence(
                evidence=evidence, role=EvidenceRole.SUPPORTS
            ),
        ),
    )
    report = RootCauseReporter().generate(
        RootCauseReasoner().evaluate((hypothesis,))
    )
    assert report_from_json(report_to_json(report)) == report

    pipeline_result = FailureAnalysisPipeline().analyze(
        "Database connection refused"
    )
    assert pipeline_result.classification_result == rule_result


def test_pyproject_packaging_discovers_integration_package() -> None:
    repository_root = Path(__file__).resolve().parent.parent
    configuration = tomllib.loads(
        (repository_root / "pyproject.toml").read_text(encoding="utf-8")
    )
    project = configuration["project"]
    assert project["name"] == "fuck-kit"
    assert project["requires-python"] == ">=3.11"
    assert project["dependencies"] == []
    assert project["optional-dependencies"] == {
        "dev": ["pytest>=8.0"],
        "ml": ["scikit-learn>=1.5"],
    }
    assert project["scripts"] == {"fuck": "fuckkit.cli:main"}

    setuptools_configuration = configuration["tool"]["setuptools"]
    assert setuptools_configuration["package-dir"] == {"": "src"}
    find_configuration = setuptools_configuration["packages"]["find"]
    assert find_configuration["where"] == ["src"]
    assert "exclude" not in find_configuration

    source_root = repository_root / setuptools_configuration["package-dir"][""]
    integration_root = source_root / "fuckkit" / "integration"
    assert (integration_root / "__init__.py").is_file()
    assert {path.name for path in integration_root.glob("*.py")} == {
        "__init__.py",
        "config.py",
        "enums.py",
        "errors.py",
        "pipeline.py",
        "results.py",
    }

    discovered_packages = {
        ".".join(
            path.parent.relative_to(source_root).parts
        )
        for path in source_root.rglob("__init__.py")
    }
    assert "fuckkit.integration" in discovered_packages
    for package_name in sorted(discovered_packages):
        module = importlib.import_module(package_name)
        assert Path(module.__file__).resolve().is_relative_to(
            source_root.resolve()
        )
    assert Path(integration.__file__).resolve() == (
        integration_root / "__init__.py"
    ).resolve()
