"""Shared deterministic fixtures for the ML test suite.

All examples here are synthetic strings authored only for testing. They are
not presented as real-world failure data and are never labelled by or
generated from the deterministic rule engine.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from fuckkit import FailureCategory, TrainingExample


@pytest.fixture
def synthetic_training_examples() -> Callable[[], list[TrainingExample]]:
    """Return a factory for a clearly synthetic, balanced labelled dataset."""

    def build() -> list[TrainingExample]:
        return [
            # database_connectivity (6)
            TrainingExample.from_description(
                "SQLSTATE[08006] database connection failed to host 10.0.0.5",
                FailureCategory.DATABASE_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "SQLSTATE[08006] fatal database link failure during query",
                FailureCategory.DATABASE_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "SQLSTATE[08006] database connection refused by server",
                FailureCategory.DATABASE_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "cannot open database connection after failover",
                FailureCategory.DATABASE_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "database connection refused at primary node 10.0.0.5",
                FailureCategory.DATABASE_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "database unreachable from application worker",
                FailureCategory.DATABASE_CONNECTIVITY,
            ),
            # network_connectivity (6)
            TrainingExample.from_description(
                "ERR_CONNECTION_RESET while reading upstream response",
                FailureCategory.NETWORK_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "ERR_CONNECTION_RESET from peer 10.0.0.1",
                FailureCategory.NETWORK_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "ERR_CONNECTION_RESET during tls handshake",
                FailureCategory.NETWORK_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "HTTP 404 returned after connection reset",
                FailureCategory.NETWORK_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "connection refused by remote endpoint",
                FailureCategory.NETWORK_CONNECTIVITY,
            ),
            TrainingExample.from_description(
                "network unreachable from host 10.0.0.2",
                FailureCategory.NETWORK_CONNECTIVITY,
            ),
            # timeout (6)
            TrainingExample.from_description(
                "request timeout after 5000ms waiting for response",
                FailureCategory.TIMEOUT,
            ),
            TrainingExample.from_description(
                "operation timed out with timeout=5000ms",
                FailureCategory.TIMEOUT,
            ),
            TrainingExample.from_description(
                "socket wait ended at timeout=5000ms",
                FailureCategory.TIMEOUT,
            ),
            TrainingExample.from_description(
                "deadline exceeded while waiting for upstream",
                FailureCategory.TIMEOUT,
            ),
            TrainingExample.from_description(
                "gateway timeout exceeded after retry",
                FailureCategory.TIMEOUT,
            ),
            TrainingExample.from_description(
                "read operation timed out before response",
                FailureCategory.TIMEOUT,
            ),
            # application_runtime (6)
            TrainingExample.from_description(
                "NullPointerException thrown in worker thread",
                FailureCategory.APPLICATION_RUNTIME,
            ),
            TrainingExample.from_description(
                "NullPointerException during request handling",
                FailureCategory.APPLICATION_RUNTIME,
            ),
            TrainingExample.from_description(
                "NullPointerException crashed background task",
                FailureCategory.APPLICATION_RUNTIME,
            ),
            TrainingExample.from_description(
                "unhandled exception while processing order",
                FailureCategory.APPLICATION_RUNTIME,
            ),
            TrainingExample.from_description(
                "traceback shows application exception in handler",
                FailureCategory.APPLICATION_RUNTIME,
            ),
            TrainingExample.from_description(
                "runtime traceback in background worker",
                FailureCategory.APPLICATION_RUNTIME,
            ),
        ]

    return build


@pytest.fixture
def synthetic_anomaly_references() -> Callable[[], list[str]]:
    """Return a factory for clearly synthetic unlabelled baseline descriptions."""

    def build() -> list[str]:
        return [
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

    return build
