"""The build gate of the Python tests: solver code is compiled only on a machine that says it may.

A machine declares that with HHEMT_COMPILE_VENUE=toolchain. A compiler being present does not.
Every function of test/ that starts a build calls require_build_venue() first.
"""

import os
import sys


def require_build_venue():
    """Return where this machine may build; otherwise skip under pytest, or exit 2 in a plain script."""
    if os.environ.get("HHEMT_COMPILE_VENUE") == "toolchain":
        return
    reason = "nothing is built unless HHEMT_COMPILE_VENUE=toolchain is set"
    if "pytest" in sys.modules:
        import pytest

        pytest.skip(reason)
    print("REFUSED: " + reason, file=sys.stderr)
    sys.exit(2)
