#!/usr/bin/env python3
"""REVIEW-F2-STOCK-PONDING -- the oracle of the swmm_stock_ponding switch and of the
standalone runner's lengthening report.

    python test/test_review_f2_stock_ponding.py

Two parts, one command, both against the fork's SWMM library built from this tree.

A  the ponding switch (cfg swmm_stock_ponding, engine setter swmm_setStockPonding). The
   fork forces canPond=1 at every node, so a node's depth is not capped at its rim; the
   switch hands the choice back to stock SWMM's rule, canPond = AllowPonding and a nonzero
   ponded area. test/coupled_case_node_volume's J1 is filled by a 12 cfs pulse past its
   2.0 ft rim and the case has no ponded area, so the two rules must part ways there:

     P1  default (setter never called): J1's depth rises above the rim, as every earlier
         build did;
     P2  setter(1), stock rule: no node's depth ever exceeds its rim and the water that did
         not fit is reported as node overflow (flooding) at J1;
     P3  setter(0) is the default: the depth and overflow series are bit-identical to the
         run that never called the setter, so a cfg that does not carry the key (or carries
         0) changes nothing;

B  the lengthening report (`runswmm --lengthening-report <inp> <rpt> [step]`). It opens the
   project without running it, with LENGTHENING_STEP replaced by [step] when given, and
   prints one CONDUIT line per conduit: name, input length, length after SWMM's own
   lengthening rule. The expected modified length is computed here from the rule's published
   form (link.c conduit_getLengthFactor: L' = max(L, t (sqrt(g yFull) + vFull)) with
   t = min(RouteStep, LengtheningStep), vFull from Manning at the unmodified slope), on a
   conduit short enough that the rule lengthens it:

     L1  a step of 0 leaves every length at its input value;
     L2  a step of 0.1 gives the rule's length on the short conduit and leaves the 100 ft
         conduit of the fixture's own geometry unchanged (it is longer than the Courant
         length), so the report names exactly the conduits that differ;
     L3  the given step REPLACES the input file's own LENGTHENING_STEP in both directions.

Controls: the expected length is rejected when the step the rule used is wrong by 10 percent.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import atexit
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from build_venue import require_build_venue

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SWMM = ROOT / "external" / "swmm"
CASE = HERE / "coupled_case_node_volume"
SWMM_INC = SWMM / "src" / "solver" / "include"
CC = os.environ.get("CC", "cc")
CMAKE = os.environ.get("CMAKE", "cmake")

GRAVITY, PHI = 32.2, 1.486          # consts.h, US units

DRIVER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include "swmm5.h"

/* ponddrv <inp> <rpt> <mode> <dt> <out>: mode -1 never calls swmm_setStockPonding, 0 and 1 call it.
   One row per non-outfall node per step: step node depth overflow rim. */
int main(int argc, char **argv)
{
    double elapsed = 0.0, prev;
    int mode, step = 0, i, n;
    if (argc < 6) return 2;
    mode = atoi(argv[3]);
    if (swmm_open(argv[1], argv[2], argv[5]) != 0) return 3;
    if (mode >= 0) swmm_setStockPonding(mode);
    if (swmm_start(0) != 0)
    {
        char msg[256];
        swmm_getError(msg, (int)sizeof msg);
        fprintf(stderr, "swmm_start: %s\n", msg);
        return 4;
    }
    n = swmm_getCount(swmm_NODE);
    for (;;)
    {
        prev = elapsed;
        swmm_step(&elapsed, NULL, NULL, atof(argv[4]));
        if (elapsed <= prev) break;
        for (i = 0; i < n; ++i)
        {
            if ((int)swmm_getValue(swmm_NODE_TYPE, i) == swmm_OUTFALL) continue;
            printf("%d %d %.17g %.17g %.17g\n", step, i, swmm_getValue(swmm_NODE_DEPTH, i),
                   swmm_getValue(swmm_NODE_OVERFLOW, i), swmm_getValue(swmm_NODE_MAXDEPTH, i));
        }
        ++step;
    }
    swmm_end();
    swmm_close();
    return 0;
}
"""


def tempdir(prefix):
    """A short absolute working directory: swmm_open's realpath overflows on deep paths."""
    d = Path(tempfile.mkdtemp(prefix=prefix, dir=tempfile.gettempdir()))
    atexit.register(shutil.rmtree, str(d), True)
    return d


def sh(cmd, cwd=None):
    p = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError("%s failed (%d):\n%s"
                           % (" ".join(str(c) for c in cmd), p.returncode, p.stdout[-3000:]))
    return p.stdout


_CACHE = {}


def built():
    """Build the library, the runner and the ponding driver once."""
    if _CACHE:
        return _CACHE
    require_build_venue()
    tmp = tempdir("f2p")
    build = tmp / "build"
    sh([CMAKE, "-S", SWMM, "-B", build, "-DCMAKE_BUILD_TYPE=Release"])
    sh([CMAKE, "--build", build, "-j", os.cpu_count() or 1])
    lib = build / "src" / "solver"
    runners = [p for p in build.rglob("runswmm") if p.is_file()]
    if not list(lib.glob("libswmm5.*")) or not runners:
        raise RuntimeError("the build left no libswmm5 or no runswmm under %s" % build)
    src = tmp / "ponddrv.c"
    src.write_text(DRIVER_C)
    drv = tmp / "ponddrv"
    sh([CC, "-fopenmp", "-O2", "-o", drv, src, "-I", SWMM_INC, "-L", lib, "-lswmm5", "-lm",
        "-Wl,-rpath," + str(lib)])
    _CACHE.update(tmp=tmp, runswmm=runners[0], drv=drv)
    return _CACHE


# ---------------------------------------------------------------------------
# A: the ponding switch
# ---------------------------------------------------------------------------

def pond_run(mode):
    """Rows (step, node, depth, overflow, rim) of the fixture under mode -1, 0 or 1."""
    b = built()
    work = b["tmp"] / ("pond%d" % (mode + 1))
    work.mkdir(exist_ok=True)
    inp = work / "case.inp"
    inp.write_bytes((CASE / "swmm" / "hydraulics.inp").read_bytes())
    out = sh([b["drv"], inp, work / "case.rpt", mode, "10", work / "case.out"])
    rows = []
    for line in out.splitlines():
        f = line.split()
        if len(f) == 5:
            rows.append((int(f[0]), int(f[1]), float(f[2]), float(f[3]), float(f[4])))
    assert rows, "the driver printed no step rows:\n" + out[-500:]
    return rows


def test_default_lets_depth_rise_above_the_rim():
    rows = pond_run(-1)
    over = [r for r in rows if r[2] > r[4] + 1e-6]
    assert over, "no node ever rose above its rim under the forced rule; the case does not reach P1"
    assert {r[1] for r in over} >= {0}, "J1 (the pulsed node) must be among them"


def test_stock_rule_caps_depth_at_the_rim_and_reports_overflow():
    rows = pond_run(1)
    assert all(r[2] <= r[4] + 1e-9 for r in rows), \
        "a node's depth exceeded its rim under the stock rule: %s" \
        % max(rows, key=lambda r: r[2] - r[4])[:4]
    assert any(r[1] == 0 and r[3] > 0.0 for r in rows), "J1 reported no overflow under the stock rule"


def test_setter_zero_is_the_default():
    assert pond_run(0) == pond_run(-1)


# ---------------------------------------------------------------------------
# B: the lengthening report
# ---------------------------------------------------------------------------

SHORT_L = 0.5       # ft: short enough that the Courant length exceeds it at 0.1 s


def make_inp(work, name, short_conduit, lengthening_step=None):
    """The fixture, optionally with its conduit cut to SHORT_L and a LENGTHENING_STEP line."""
    text = (CASE / "swmm" / "hydraulics.inp").read_text()
    if short_conduit:
        old = "C1      J1    J2  100.0   0.013"
        assert old in text
        text = text.replace(old, "C1      J1    J2  %.1f     0.013" % SHORT_L)
    if lengthening_step is not None:
        old = "VARIABLE_STEP        0.0\n"
        assert old in text
        text = text.replace(old, old + "LENGTHENING_STEP    %s\n" % lengthening_step)
    p = work / name
    p.write_text(text)
    return p


def report(inp, step=None):
    """{name: (input length, modified length)} from the runner's report."""
    b = built()
    cmd = [b["runswmm"], "--lengthening-report", inp, inp.with_suffix(".rpt")]
    if step is not None:
        cmd.append(step)
    out = sh(cmd)
    rep = {}
    for line in out.splitlines():
        f = line.split("\t")
        if f[0] == "CONDUIT":
            rep[f[1]] = (float(f[2]), float(f[3]))
    assert rep, "the runner printed no CONDUIT line:\n" + out[-500:]
    return rep


def courant_length(length, step):
    """The rule's modified length for the fixture's conduit C1 (RECT_OPEN 1.0 x 1.0 ft,
    n = 0.013, invert drop 0.2 ft over its length) at the given lengthening step; the fixture routes at 10 s,
    so t = min(10, step)."""
    t = min(10.0, step)
    y_full, width, drop, n = 1.0, 1.0, 0.2, 0.013
    area = y_full * width
    hyd_radius = area / (2.0 * y_full + width)          # open rectangle: no top wall
    s_full = area * hyd_radius ** (2.0 / 3.0)
    slope = drop / math.sqrt(length ** 2 - drop ** 2)    # conduit_getSlope: drop over the run
    v_full = PHI / n * s_full * math.sqrt(slope) / area
    ratio = (math.sqrt(GRAVITY * y_full) + v_full) * t / length
    return length * max(1.0, ratio)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(abs(a), abs(b))


def test_step_zero_leaves_every_length_at_its_input_value():
    work = built()["tmp"]
    for short in (False, True):
        rep = report(make_inp(work, "l1_%d.inp" % short, short), "0")
        for length, mod in rep.values():
            assert mod == length, rep


def test_step_point_one_matches_the_rule_and_only_the_short_conduit_changes():
    work = built()["tmp"]
    short = report(make_inp(work, "l2s.inp", True), "0.1")["C1"]
    assert short[0] == SHORT_L
    expected = courant_length(SHORT_L, 0.1)
    assert expected > SHORT_L * 1.5, "the case does not lengthen; fix the fixture"
    assert close(short[1], expected), (short, expected)
    # control: a rule evaluated at a step 10 percent off is not what the engine returned
    assert not close(short[1], courant_length(SHORT_L, 0.11)), short
    # the fixture's own 100 ft conduit is longer than its Courant length: unchanged
    base = report(make_inp(work, "l2b.inp", False), "0.1")["C1"]
    assert base == (100.0, 100.0), base


def test_given_step_replaces_the_input_files_step():
    work = built()["tmp"]
    # the input asks for 0.1 and the runner is told 0: no lengthening
    off = report(make_inp(work, "l3a.inp", True, "0.1"), "0")["C1"]
    assert off == (SHORT_L, SHORT_L), off
    # the input asks for 0 and the runner is told 0.1: lengthened; and with no step given the
    # input file's own value stands
    on = report(make_inp(work, "l3b.inp", True, "0"), "0.1")["C1"]
    assert close(on[1], courant_length(SHORT_L, 0.1)), on
    own = report(make_inp(work, "l3c.inp", True, "0.1"))["C1"]
    assert close(own[1], courant_length(SHORT_L, 0.1)), own


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:      # a failed build is a failure of the arm, not a crash
                fails += 1
                print("FAIL ", name, e)
    print("PASS REVIEW-F2-STOCK-PONDING" if not fails else "FAIL REVIEW-F2-STOCK-PONDING")
    sys.exit(1 if fails else 0)
