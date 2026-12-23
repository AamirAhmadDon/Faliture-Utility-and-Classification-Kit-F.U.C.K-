"""Command-line interface for FUCK™.

The CLI is reserved for a future sprint. This module currently exposes only the
``main`` entry point required by the ``fuck`` console script.
"""

from __future__ import annotations

import sys

_NOT_IMPLEMENTED_NOTICE = (
    "The FUCK CLI is not implemented yet and is reserved for a future sprint."
)


def main() -> int:
    """Run the placeholder CLI entry point.

    Returns:
        Exit status code (``0``).
    """
    print(_NOT_IMPLEMENTED_NOTICE, file=sys.stderr)
    return 0
