"""Validation and deterministic preparation of unlabelled reference data.

The anomaly detector learns a baseline profile from a collection of failure
descriptions. No category, anomaly, or root-cause labels are used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..models import FailureRecord
from ..validation import DescriptionValidationError, validate_description
from .errors import (
    EmptyReferenceDataError,
    InsufficientReferenceDataError,
    InvalidReferenceDescriptionError,
)

__all__ = [
    "MIN_REFERENCE_DESCRIPTIONS",
    "ReferenceDataset",
    "prepare_reference_data",
]

MIN_REFERENCE_DESCRIPTIONS = 5
"""Minimum number of descriptions required for a baseline.

Preparation enforces it on exact-unique descriptions; fitting enforces it
again on token-distinct effective descriptions after token-equivalence
de-duplication.
"""


def _validate_reference_source(value: object, *, index: int) -> str:
    prefix = f"reference description {index}: "
    if isinstance(value, FailureRecord):
        raw: object = value.validated_description
    elif isinstance(value, str):
        raw = value
    else:
        raise InvalidReferenceDescriptionError(
            f"{prefix}expected a str or FailureRecord, got "
            f"{type(value).__name__}"
        )
    try:
        return validate_description(raw)  # type: ignore[arg-type]
    except (TypeError, DescriptionValidationError) as exc:
        raise InvalidReferenceDescriptionError(
            f"{prefix}invalid description: {exc}"
        ) from exc


@dataclass(frozen=True, slots=True)
class ReferenceDataset:
    """Validated, de-duplicated reference descriptions for fitting.

    Instances are normally created through :func:`prepare_reference_data`,
    which validates every description. Direct construction checks structure
    only; the detector re-validates reference data before fitting.

    Attributes:
        descriptions: Immutable unique validated descriptions in
            first-occurrence order.
        duplicates_removed: Number of exact duplicate descriptions dropped.
    """

    descriptions: tuple[str, ...]
    duplicates_removed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.descriptions, tuple) or not all(
            isinstance(description, str)
            for description in self.descriptions
        ):
            raise TypeError(
                "descriptions must be a tuple of strings"
            )
        if not self.descriptions:
            raise EmptyReferenceDataError(
                "reference data must contain at least one description"
            )
        if (
            isinstance(self.duplicates_removed, bool)
            or not isinstance(self.duplicates_removed, int)
            or self.duplicates_removed < 0
        ):
            raise TypeError(
                "duplicates_removed must be a non-negative int"
            )

    @property
    def size(self) -> int:
        """Number of unique reference descriptions."""
        return len(self.descriptions)

    def __len__(self) -> int:
        return len(self.descriptions)


def prepare_reference_data(
    reference_data: Iterable[str | FailureRecord] | ReferenceDataset,
) -> ReferenceDataset:
    """Validate and de-duplicate unlabelled reference descriptions.

    The input must be an iterable of strings or :class:`FailureRecord`
    values (not a single description or record). Every description is
    validated with the existing :func:`validate_description` rules and
    trimmed. Exact duplicates after validation are dropped, keeping the
    first occurrence, and counted in ``duplicates_removed``. At least
    :data:`MIN_REFERENCE_DESCRIPTIONS` unique descriptions must remain.
    :meth:`AnomalyDetector.fit` additionally collapses descriptions whose
    preprocessed token sequences are equal ignoring token order and requires
    the same minimum number of token-distinct effective descriptions; the
    exact-string deduplication contract of this function is unchanged.

    Args:
        reference_data: Iterable of strings and/or ``FailureRecord`` values,
            or an existing :class:`ReferenceDataset`.

    Returns:
        A :class:`ReferenceDataset` with validated unique descriptions.

    Raises:
        TypeError: If the outer value is not a valid iterable.
        EmptyReferenceDataError: If no descriptions are supplied.
        InvalidReferenceDescriptionError: If any entry is unsupported or
            fails description validation.
        InsufficientReferenceDataError: If fewer than
            :data:`MIN_REFERENCE_DESCRIPTIONS` unique descriptions remain.
    """
    if isinstance(reference_data, ReferenceDataset):
        return prepare_reference_data(reference_data.descriptions)
    if isinstance(reference_data, (str, bytes, FailureRecord)):
        raise TypeError(
            "reference_data must be an iterable of descriptions or "
            f"FailureRecord instances, not a single "
            f"{type(reference_data).__name__}"
        )
    try:
        iterator = iter(reference_data)
    except TypeError:
        raise TypeError(
            "reference_data must be an iterable of descriptions or "
            f"FailureRecord instances, got "
            f"{type(reference_data).__name__}"
        ) from None

    validated: list[str] = []
    seen: set[str] = set()
    duplicates_removed = 0
    for index, entry in enumerate(iterator):
        description = _validate_reference_source(entry, index=index)
        if description in seen:
            duplicates_removed += 1
            continue
        seen.add(description)
        validated.append(description)

    if not validated:
        raise EmptyReferenceDataError(
            "reference data must contain at least one description"
        )
    if len(validated) < MIN_REFERENCE_DESCRIPTIONS:
        raise InsufficientReferenceDataError(
            f"at least {MIN_REFERENCE_DESCRIPTIONS} non-duplicate reference "
            f"descriptions are required; got {len(validated)} unique "
            f"description(s) after validation"
        )
    return ReferenceDataset(
        descriptions=tuple(validated),
        duplicates_removed=duplicates_removed,
    )
