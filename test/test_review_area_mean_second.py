#!/usr/bin/env python3
"""REVIEW-AREA-MEAN-SECOND -- DR-1 at a junction whose next estimate passes the rim.

    HHEMT_COMPILE_VENUE=toolchain python test/test_review_area_mean_second.py

DR-1 chooses the mean area by the level at the start of the step and in the present trial only. A
trial whose level is at or below the rim divides by the mean, also when the estimate that results
is above the rim. The fixture of test_review_node_area_mean.py stays far below its rim, so it
cannot tell. Here the rim is the pipe crown, the area falls towards the rim, and one step of two
trials is driven by a range of inflows.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_review_node_area_mean as a1          # noqa: E402  (areas, driver run, trace decoding)

RIM = a1.D                                       # ft: the rim is the pipe crown
TABLE_TOP = 0.98 * a1.D                          # below SWMM's SLOT crown cutoff: W_Circ applies
MIN_SURF = 12.566
STEP = 2.0
RECORDS = 12


def model(q):
    text = a1.OPTIONS % "SLOT"
    text = text.replace("MAX_TRIALS           8", "MAX_TRIALS           2")
    text = text.replace("MIN_SURFAREA         200", "MIN_SURFAREA         %g" % MIN_SURF)
    return text + """
[JUNCTIONS]
J1      %g          %g        0.5        0               0

[OUTFALLS]
O1      %g          FIXED  %g           NO

[CONDUITS]
C1      J1    O1  %g      0.013      0         0          0         0

[XSECTIONS]
C1      CIRCULAR  %g     0      0      0      1

[INFLOWS]
J1      FLOW         ""          FLOW  1.0      1.0      %.17g
""" % (a1.INVERT, RIM, a1.INVERT, a1.STAGE_PART, a1.L, a1.D, q) + a1.TAIL


def test_mean_area_does_not_depend_on_where_the_estimate_lands():
    used_mean, present_only = 0, []
    for k in range(8, 121):
        q = 0.5 * k
        res = a1.run_driver("rim_%d" % k, model(q), 1, RECORDS * STEP, dt=STEP)
        for i, rec in enumerate(a1.recs_of(res)):
            v = rec["nodes"][0]
            if v["yOld"] > TABLE_TOP or v["yLast"] > TABLE_TOP:
                continue
            a0, a9 = a1.area_at(v["yOld"]), a1.area_at(v["yLast"])
            present = max(a9, MIN_SURF)
            mean = 0.5 * (max(a0, MIN_SURF) + present)
            if abs(mean - present) <= 0.01 * present:
                continue
            if a1.close(v["surfArea"], mean):
                used_mean += 1
            elif a1.close(v["surfArea"], present):
                estimate = v["yOld"] + v["dV"] / mean
                if rec["trials"] > 1:
                    estimate = 0.5 * v["yLast"] + 0.5 * estimate
                present_only.append((q, i, round(v["yOld"], 4), round(v["yLast"], 4), round(estimate, 4)))
    assert used_mean > 0, "no record of the sweep used the mean area: the fixture reads nothing"
    assert not present_only, (
        "%d trials with start and present level at or below the rim %g ft divided by the present area "
        "alone; (inflow, record, yOld, yLast, estimate from the mean): %s"
        % (len(present_only), RIM, present_only[:5]))


if __name__ == "__main__":
    try:
        test_mean_area_does_not_depend_on_where_the_estimate_lands()
        print("PASS REVIEW-AREA-MEAN-SECOND")
    except Exception as e:                       # engine/build error is a failure, not a crash
        print("FAIL REVIEW-AREA-MEAN-SECOND", repr(e)[:1500])
        sys.exit(1)
