#!/usr/bin/env python3
"""REVIEW-F5-NODE-VOLUME-SIDECAR -- every swmm_node_volume.bin has its swmm_node_volume.nodes.

    python test/test_review_f5_node_volume_sidecar.py
    TRITON_CAPTURE_DIR=<capture dir of a coupled run> python test/test_review_f5_node_volume_sidecar.py

The defect predicate, over every run that declares swmm_node_volume.bin: the bin exists and the
.nodes list beside it is absent, or its line count differs from the width in the bin's 16-byte
header (magic, version, value width, item count; the item count is the non-outfall node count).

The coupled solver's own capture needs a TRITON host build (MPI and Kokkos), which this test
does not have. The predicate is therefore applied here to
  * the open-loop driver's capture, which writes the same pair in the same layout (it is the
    driver's writer under test there, NOT declare_node_volume in src/swmm_triton.h), and
  * the directory named by TRITON_CAPTURE_DIR when set: point it at the capture directory of a
    coupled run with swmm_diag_node_volume=1 (a Rivanna build) to apply the predicate to the
    file declare_node_volume writes. Without it only that build can show the fix in the solver.
Controls: a bin with no list, and a bin whose list is one name short, must each be reported.

Needs cc and cmake for the driver part; no MPI and no TRITON host build.
"""

import os
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BIN = "swmm_node_volume.bin"
LIST = "swmm_node_volume.nodes"


def defect(capture_dir):
    """The defect predicate over one capture directory; None when it has no node-volume bin."""
    d = Path(capture_dir)
    b = d / BIN
    if not b.is_file():
        return None
    n_items = struct.unpack_from("<4i", b.read_bytes(), 0)[3]
    names = d / LIST
    if not names.is_file():
        return "%s exists and %s is absent" % (BIN, LIST)
    lines = [ln for ln in names.read_text().splitlines() if ln.strip()]
    if len(lines) != n_items:
        return "%s lists %d names but the %s header width is %d" % (LIST, len(lines), BIN, n_items)
    return None


def _capture(tmp, names):
    d = Path(tmp)
    (d / BIN).write_bytes(struct.pack("<4i", 0x444E5632, 1, 8, len(names)))
    return d


def test_control_bin_without_list_is_reported():
    with tempfile.TemporaryDirectory() as t:
        assert defect(_capture(t, ["J1", "J2"])) is not None


def test_control_list_one_name_short_is_reported():
    with tempfile.TemporaryDirectory() as t:
        d = _capture(t, ["J1", "J2"])
        (d / LIST).write_text("J1\n")
        assert defect(d) is not None


def test_control_matching_list_is_clean():
    with tempfile.TemporaryDirectory() as t:
        d = _capture(t, ["J1", "J2"])
        (d / LIST).write_text("J1\nJ2\n")
        assert defect(d) is None


def test_open_loop_driver_capture_has_no_defect():
    import test_review_f5_openloop_capture as f5
    run = f5.recorded(f5.SIGNAL)
    w = f5.run_driver(run, "recorded", f5.PRINT_INTERVAL, "sidecar")
    assert (w / BIN).is_file(), "the driver wrote no node-volume bin"
    assert defect(w) is None, defect(w)


def test_coupled_run_capture_has_no_defect():
    d = os.environ.get("TRITON_CAPTURE_DIR")
    if not d:
        print("skip  TRITON_CAPTURE_DIR unset: only a Rivanna build shows declare_node_volume's output")
        return
    assert (Path(d) / BIN).is_file(), "no %s in %s" % (BIN, d)
    assert defect(d) is None, defect(d)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:
                fails += 1
                print("FAIL ", name, repr(e)[:600])
    print("PASS REVIEW-F5-NODE-VOLUME-SIDECAR" if not fails else "FAIL REVIEW-F5-NODE-VOLUME-SIDECAR")
    sys.exit(1 if fails else 0)
