#!/usr/bin/env python3
"""REVIEW-M4-SWITCHES -- the oracle of the four M4 test switches (cfg swmm_test_ponded_state_consistent,
swmm_test_store_drop_booked, swmm_test_min_surfarea_off, swmm_test_relaxation_converged) and of the
engine calls that carry them (swmm_setTestSwitches, swmm_setNodeEffectiveArea).

    python test/test_review_m4_switches.py

Runs on Rivanna only (DR-2): it builds the fork's SWMM library, and the library of the landing just
before the switches, from this repository and steps them. On a machine without cc and cmake it fails
at once, naming that; the run is owed on Rivanna and no result from any other machine stands for it.

The oracle reads the engine's own per-routing-step node trace (swmm_getNodeTrace, layout in
test_review_m1_node_trace.py): for the one coupling node J1 the terms of the step's last trial
(dV, oldVolume, newVolume, yOld, yLast, yPre, yNew, surfArea, newSurfArea, overflow, branch, flags).
Every expectation is a relation among those recorded terms and the cfg inputs, written here from the
switch's description, not read from dynwave.c.

One node, J1 (full depth 3.3 ft, pondedArea 0, so the fork's forced canPond holds), fed a gentle inflow,
then a 3 s flood, then a drain. MIN_SURFAREA is 200 ft2 so the floor is above every link area.

A  ponded_state_consistent (a). A flooded record's depth minus the first flooded record's depth, times
   A_eff, equals the difference of their stored volumes (depth = full depth + V_p / A_eff); an isPonded
   record steps with surfArea = A_eff (A_eff = pi d^2 / 4, d in metres, converted to ft2).
B  store_drop_booked (b). A ponded record on the non-flooded branch books its store drop as overflow:
   overflow = max(0, oldVolume + dV - newVolume) / dt, zero below the engine's 1e-4 cfs fudge; with the
   switch off the same records carry overflow 0. The node's reported flood volume grows.
C  min_surfarea_off (c). surfArea = newSurfArea where newSurfArea > 0, the 200 ft2 floor elsewhere; off:
   surfArea = max(newSurfArea, 200) everywhere.
D  relaxation_converged (d). On a normal-branch record yPre = yOld + dV / surfArea; off it is
   0.5 yLast + 0.5 (yOld + dV / surfArea) (the engine's Omega, 0.5).
E  one term each: with one switch on, the other three terms' relations hold in their off form.
F  neutrality: switches never handed over, handed over as 0 with an area, and the landing before the
   switches all give bit-equal depths, trace records, .out bytes and .rpt lines.
G  refusals: swmm_setNodeEffectiveArea refuses an outfall, a zero area, a NULL list and a negative
   index and then holds no area, so switch (a) leaves the run equal to the default one.

Controls that must fail: each checker reports the default run when it is held to a switch's relation,
and reports a doctored record.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import copy
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"          # the neutrality arms compare bit for bit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (build and fixture helpers)
import test_review_m1_node_trace as m1        # noqa: E402  (fixture text, TSV parser, trace field names)

FULL_DEPTH = 3.3
FUDGE = 1e-4
MIN_SURF = 200.0
OMEGA = 0.5
DIAMETER = 2.0                                # metres
FT_PER_M = 1.0 / 0.3048
BRANCH_FLOODED = 2
FLAG_IS_PONDED = 2
HEADER = 4

INP = m1.ONE_INP.replace("HEAD_TOLERANCE       0.0001\n", "HEAD_TOLERANCE       0.0001\nMIN_SURFAREA         %g\n" % MIN_SURF)
assert "MIN_SURFAREA" in INP


def a_eff_ft2(d=DIAMETER):
    return 0.25 * math.pi * d * d * FT_PER_M * FT_PER_M


def series():
    return ([(0.5, [1.0])] * 40 + [(0.5, [1500.0])] * 6 + [(0.5, [-1500.0])] * 30 + [(0.5, [0.0])] * 20)


# ---------------------------------------------------------------------------
# harness: one coupling node J1, traced; the M4 calls made as the host and the open-loop driver make them
# ---------------------------------------------------------------------------

# m4run <inp> <rpt> <out> <series> <tsv> <a> <b> <c> <d> <area_mode> <diam_m> <setters> <probe>
# area_mode 0 none, 1 A_eff for J1, 2 A_eff for J1 then a refused call, 3 only a refused call.
HARNESS_C = r"""
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "swmm5.h"
extern int routing_setCouplingNodes(const int *nodeIndex, int n);

static void die(const char *w, int rc)
{
    char m[512]; m[0] = 0; swmm_getError(m, 512);
    fprintf(stderr, "m4run: %s %d %s\n", w, rc, m);
    exit(3);
}

int main(int argc, char **argv)
{
    int j1, o1, rc, rec = 0, steps, w, s, j, trials, nnc, mode, setters, probe, stride = HDR + 20;
    double q[1], depth[1], elapsed = 0.0, t = 0.0, dt, area, pp, pn, lv, *buf = NULL;
    size_t cap = 0, need;
    FILE *out, *ser;
    char *line = NULL; size_t linecap = 0;

    if (argc < 14) return 2;
    mode = atoi(argv[10]); setters = atoi(argv[12]); probe = atoi(argv[13]);
    area = 0.25 * 3.14159265358979323846 * atof(argv[11]) * atof(argv[11]);
    out = fopen(argv[5], "w");
    if (!out) return 2;
    if (swmm_open(argv[1], argv[2], argv[3]) != 0) die("open", 1);
    if (swmm_start(1) != 0) die("start", 1);
    j1 = swmm_getIndex(swmm_NODE, "J1"); o1 = swmm_getIndex(swmm_NODE, "O1");
    if (routing_setCouplingNodes(&j1, 1) != 0) die("slots", 1);
    swmm_setCoupledSubstep(0); swmm_setSurfaceFloodBooking(0); swmm_setStockPonding(0);
#ifndef NO_M4
    if (setters)
    {
        int neg = -1;
        if (probe)
        {
            fprintf(out, "P\toutfall\t%d\n", swmm_setNodeEffectiveArea(&o1, &area, 1));
            { double z = 0.0; fprintf(out, "P\tzero_area\t%d\n", swmm_setNodeEffectiveArea(&j1, &z, 1)); }
            fprintf(out, "P\tnull_list\t%d\n", swmm_setNodeEffectiveArea(NULL, NULL, 1));
            fprintf(out, "P\tnegative\t%d\n", swmm_setNodeEffectiveArea(&neg, &area, 1));
        }
        rc = swmm_setTestSwitches(atoi(argv[6]), atoi(argv[7]), atoi(argv[8]), atoi(argv[9]));
        fprintf(out, "P\tswitches\t%d\n", rc);
        if (rc != 0) die("switches", rc);
        if (mode == 1 || mode == 2) { rc = swmm_setNodeEffectiveArea(&j1, &area, 1); if (rc != 0) die("area", rc); }
        if (mode == 2 || mode == 3) fprintf(out, "P\trefused\t%d\n", swmm_setNodeEffectiveArea(&o1, &area, 1));
    }
#endif
#ifndef NO_TRACE
    if (swmm_setNodeTrace(&j1, 1) != 0) die("settrace", 1);
#endif

    ser = fopen(argv[4], "r");
    if (!ser) return 2;
    while (getline(&line, &linecap, ser) > 0)
    {
        char *tok = strtok(line, " \t\r\n");
        if (!tok) continue;
        dt = atof(tok);
        tok = strtok(NULL, " \t\r\n");
        q[0] = atof(tok);
        rc = swmm_step(&elapsed, q, depth, dt);
        if (rc != 0) die("step", rc);
        if (elapsed <= 0.0) break;
        t += dt;
        fprintf(out, "S\t%d\t%.17g\t%.17g\n", rec, dt, t);
        swmm_getStepDiagnostics(&trials, &nnc, &pp, &pn, &lv);
        fprintf(out, "G\t%d\t%d\t%d\t\n", rec, trials, nnc);
#ifdef NO_TRACE
        steps = 0;
#else
        steps = swmm_getNodeTraceSteps();
#endif
        fprintf(out, "T\t%d\t%d\n", rec, steps);
        if (steps > 0)
        {
            need = (size_t)steps * stride;
            if (need > cap) { buf = realloc(buf, need * sizeof(double)); cap = need; }
            w = swmm_getNodeTrace(buf, (int)need);
            fprintf(out, "W\t%d\t%d\n", rec, w);
            for (s = 0; s < steps; ++s)
            {
                fprintf(out, "R\t%d\t%d", rec, s);
                for (j = 0; j < stride; ++j) fprintf(out, "\t%.17g", buf[(size_t)s * stride + j]);
                fprintf(out, "\n");
            }
        }
        fprintf(out, "D\t%d\t0\t%.17g\n", rec, swmm_getValue(swmm_NODE_DEPTH, j1));
        ++rec;
    }
    fclose(ser); fclose(out);
    if ((rc = swmm_end()) != 0) die("end", rc);
    if ((rc = swmm_close()) != 0) die("close", rc);
    return 0;
}
""".replace("HDR", str(HEADER))

_B = {}


def require_build():
    missing = [t for t in (f3.CC, f3.CMAKE, "git") if shutil.which(t) is None]
    if missing:
        raise RuntimeError("REVIEW-M4 cannot run here: %s not found. This oracle compiles the fork's SWMM library "
                           "and runs it (DR-2); its run is owed on Rivanna." % ", ".join(missing))


def _compile(tmp, lib, inc, name, defines):
    src = tmp / (name + ".c")
    src.write_text(HARNESS_C)
    exe = tmp / name
    f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src] + defines + ["-I", inc, "-L", lib, "-lswmm5", "-lm",
           "-Wl,-rpath," + str(lib)])
    return exe


def exe_new():
    if "new" not in _B:
        require_build()
        b = f3.built()
        _B["new"] = _compile(b["tmp"], b["tmp"] / "build" / "src" / "solver", f3.SWMM_INC, "m4run_new", [])
    return _B["new"]


def previous_rev():
    """The landing just before the switches: the parent of the first commit that carries swmm_setTestSwitches."""
    rev = os.environ.get("M4_PREVIOUS_REV")
    if rev:
        return rev
    out = f3.sh(["git", "-C", ROOT, "log", "-S", "swmm_setTestSwitches", "--format=%H", "--reverse", "--",
                 "external/swmm/src/solver/swmm5.c"]).split()
    if not out:
        raise RuntimeError("no commit of this history adds swmm_setTestSwitches; set M4_PREVIOUS_REV")
    return out[0] + "^"


def exe_prev():
    if "prev" not in _B:
        require_build()
        b = f3.built()
        tmp = b["tmp"] / "prev"
        tmp.mkdir()
        tar = tmp / "prev.tar"
        f3.sh(["git", "-C", ROOT, "archive", "-o", tar, previous_rev(), "external/swmm"])
        f3.sh(["tar", "-xf", tar, "-C", tmp])
        src = tmp / "external" / "swmm"
        build = tmp / "build"
        f3.sh([f3.CMAKE, "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release"])
        f3.sh([f3.CMAKE, "--build", build, "-j", os.cpu_count() or 1])
        lib = build / "src" / "solver"
        _B["prev_traced"] = "swmm_setNodeTrace" in (src / "src" / "solver" / "include" / "swmm5.h").read_text()
        _B["prev"] = _compile(tmp, lib, src / "src" / "solver" / "include", "m4run_prev",
                              ["-DNO_M4"] + ([] if _B["prev_traced"] else ["-DNO_TRACE"]))
    return _B["prev"]


_RUNS = {}


def run(key, sw=(0, 0, 0, 0), area_mode=0, setters=None, prev=False, probe=False):
    """One harness run, memoised. sw = (a, b, c, d) in the cfg's order. The M4 calls are made unless `setters` is
    False; by default only when a switch, an area or a probe is asked for, so run("base") never hands them over."""
    if setters is None:
        setters = bool(any(sw) or area_mode or probe)
    k = (key, sw, area_mode, setters, prev, probe)
    if k in _RUNS:
        return _RUNS[k]
    exe = exe_prev() if prev else exe_new()
    d = m1.workdir("m4")
    (d / "swmm").mkdir()
    inp = d / "swmm" / "hydraulics.inp"
    inp.write_text(INP)
    (d / "series.txt").write_text(m1.fmt_series(series()))
    f3.sh([exe, inp, d / "o.rpt", d / "o.out", d / "series.txt", d / "run.tsv"] + [str(x) for x in sw]
          + [str(area_mode), str(DIAMETER), "1" if setters else "0", "1" if probe else "0"])
    parsed = m1.parse_tsv((d / "run.tsv").read_text())
    parsed.update(dir=d, rpt=d / "o.rpt", out=d / "o.out")
    _RUNS[k] = parsed
    return parsed


def records(r):
    """Every routing record of the run: (header dict, node dict by m1.FIELDS), in order."""
    out = []
    for st in r["steps"]:
        for row in st["routing"]:
            hdr = dict(t_end=row[0], dt=row[1], trials=row[2])
            out.append((hdr, dict(zip(m1.FIELDS, row[HEADER:HEADER + 20]))))
    return out


def close(a, b, rel=1e-12, ab=1e-14):
    return abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))


# ---------------------------------------------------------------------------
# checkers: each returns a list of findings, empty when the run obeys the relation
# ---------------------------------------------------------------------------

def check_ponded(recs, aeff=None, on=True):
    aeff = a_eff_ft2() if aeff is None else aeff
    bad = []
    flooded = [n for _, n in recs if int(n["branch"]) == BRANCH_FLOODED]
    if len(flooded) < 3:
        return ["the fixture flooded %d record(s); the relation is not exercised" % len(flooded)]
    base = flooded[0]
    for n in flooded[1:]:
        lhs = (n["yNew"] - base["yNew"]) * aeff
        rhs = n["newVolume"] - base["newVolume"]
        if abs(lhs - rhs) > 1e-9 * max(1.0, abs(rhs)):
            bad.append("flooded depth step %.9g ft2*ft is not the stored volume step %.9g ft3" % (lhs, rhs))
    ponded = [n for _, n in recs if int(n["flags"]) & FLAG_IS_PONDED and int(n["branch"]) != 1]
    if not ponded:
        return bad + ["no isPonded record; the stepping area is not exercised"]
    for n in ponded:
        if not close(n["surfArea"], aeff):
            bad.append("an isPonded record steps with %.9g ft2, not A_eff %.9g" % (n["surfArea"], aeff))
    return bad


def booked_candidate(n):
    """A non-flooded record whose node held a store at the step's start (yOld above the full depth) or whose trial
    iterate is ponded: the records on which the switch's booking is owed."""
    return int(n["branch"]) != BRANCH_FLOODED and (n["yOld"] > FULL_DEPTH or bool(int(n["flags"]) & FLAG_IS_PONDED))


def check_booked(recs, on):
    bad, exercised = [], 0
    for hdr, n in recs:
        if not booked_candidate(n):
            continue
        drop = max(0.0, n["oldVolume"] + n["dV"] - n["newVolume"])
        want = drop / hdr["dt"] if on else 0.0
        if want < FUDGE:
            want = 0.0
        if want > 0.0:
            exercised += 1
        if abs(n["overflow"] - want) > 1e-9 * max(1.0, want):
            bad.append("a non-flooded record ponded at its step start books overflow %.9g, expected %.9g"
                       % (n["overflow"], want))
    if on and exercised == 0:
        bad.append("no ponded record released a store drop above the fudge; booking is not exercised")
    return bad


def check_minsurf(recs, on, skip_ponded=False):
    bad, exercised = [], 0
    for _, n in recs:
        if skip_ponded and int(n["flags"]) & FLAG_IS_PONDED:
            continue
        area = n["newSurfArea"]
        want = area if (on and area > 0.0) else max(area, MIN_SURF)
        if 0.0 < area < MIN_SURF:
            exercised += 1
        if not close(n["surfArea"], want):
            bad.append("surfArea %.9g with link area %.9g, expected %.9g" % (n["surfArea"], area, want))
    if exercised == 0:
        bad.append("no record had a link area between 0 and the floor; the floor is not exercised")
    return bad


def check_relax(recs, on):
    bad, exercised = [], 0
    for hdr, n in recs:
        if int(n["branch"]) != 0 or hdr["trials"] < 2:
            continue
        y0 = n["yOld"] + n["dV"] / n["surfArea"]
        want = y0 if on else (1.0 - OMEGA) * n["yLast"] + OMEGA * y0
        if abs(y0 - n["yLast"]) > 1e-9:
            exercised += 1
        if not close(n["yPre"], want, 1e-11, 1e-12):
            bad.append("yPre %.12g, expected %.12g (yOld %.9g yLast %.9g y0 %.12g)"
                       % (n["yPre"], want, n["yOld"], n["yLast"], y0))
    if exercised == 0:
        bad.append("no normal-branch record had an estimate that differs from the last trial's depth")
    return bad


def rest_off(r, skip_ponded=False, booked_off=True, minsurf_off=True, relax_off=True):
    recs = records(r)
    bad = []
    if booked_off:
        bad += ["booked: " + x for x in check_booked(recs, False) if "not exercised" not in x]
    if minsurf_off:
        bad += ["minsurf: " + x for x in check_minsurf(recs, False, skip_ponded)]
    if relax_off:
        bad += ["relax: " + x for x in check_relax(recs, False)]
    return bad


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_a_ponded_depth_comes_from_the_store_and_steps_with_a_eff():
    r = run("a", sw=(1, 0, 0, 0), area_mode=1)
    assert check_ponded(records(r)) == []


def test_a_off_the_flooded_depth_is_not_the_store_depth():
    assert check_ponded(records(run("base"))), "the default run already obeys the switch's relation"


def test_b_store_drop_leaves_as_a_booked_overflow():
    r = run("b", sw=(0, 1, 0, 0))
    assert check_booked(records(r), True) == []


def test_b_off_no_overflow_is_booked_on_a_non_flooded_record():
    assert check_booked(records(run("base")), False) == []
    on = check_booked(records(run("b", sw=(0, 1, 0, 0))), False)
    assert on and all("not exercised" not in x for x in on), "the switch-on run books nothing the off relation forbids"


def test_b_the_booked_volume_is_reported_as_flooding():
    from_off = f3.flooded_nodes(run("base")["rpt"]).get("J1")
    from_on = f3.flooded_nodes(run("b", sw=(0, 1, 0, 0))["rpt"]).get("J1")
    assert from_off and from_on, (from_off, from_on)
    assert from_on[1] > from_off[1], "booking the store drop did not raise J1's reported flood volume"


def test_c_the_floor_is_off_where_the_link_area_is_positive():
    r = run("c", sw=(0, 0, 1, 0))
    assert check_minsurf(records(r), True) == []


def test_c_off_the_floor_holds_everywhere():
    assert check_minsurf(records(run("base")), False) == []
    assert check_minsurf(records(run("base")), True), "the default run already skips the floor"


def test_d_the_depth_estimate_is_not_under_relaxed():
    r = run("d", sw=(0, 0, 0, 1))
    assert check_relax(records(r), True) == []


def test_d_off_the_estimate_is_relaxed_with_omega_one_half():
    assert check_relax(records(run("base")), False) == []
    assert check_relax(records(run("base")), True), "the default run is already unrelaxed"


def test_each_switch_changes_one_term_only():
    arms = {
        "a": dict(sw=(1, 0, 0, 0), area_mode=1, kw=dict(skip_ponded=True, booked_off=True, minsurf_off=True, relax_off=True)),
        "b": dict(sw=(0, 1, 0, 0), area_mode=0, kw=dict(minsurf_off=True, relax_off=True, booked_off=False)),
        "c": dict(sw=(0, 0, 1, 0), area_mode=0, kw=dict(booked_off=True, minsurf_off=False, relax_off=True)),
        "d": dict(sw=(0, 0, 0, 1), area_mode=0, kw=dict(booked_off=True, minsurf_off=True, relax_off=False)),
    }
    for key, arm in arms.items():
        found = rest_off(run(key, sw=arm["sw"], area_mode=arm["area_mode"]), **arm["kw"])
        assert found == [], (key, found[:3])


def depths_and_trace(r):
    return [(st["depth"], st["routing"], st["trials"]) for st in r["steps"]]


def assert_same_run(a, b, what, traced=True):
    if traced:
        assert depths_and_trace(a) == depths_and_trace(b), "%s: depths, trace records or trial counts differ" % what
    else:
        assert [(s["depth"], s["trials"]) for s in a["steps"]] == [(s["depth"], s["trials"]) for s in b["steps"]], \
            "%s: depths or trial counts differ" % what
    assert a["out"].read_bytes() == b["out"].read_bytes(), "%s: .out bytes differ" % what
    assert f3.rpt_lines(a["rpt"]) == f3.rpt_lines(b["rpt"]), "%s: .rpt differs" % what


def test_all_off_is_bit_equal_to_switches_never_handed_over():
    assert_same_run(run("base"), run("zeros", sw=(0, 0, 0, 0), area_mode=1), "zeros with an area vs never handed over")
    assert len(records(run("base"))) > 90


def test_all_off_is_bit_equal_to_the_previous_landing():
    prev = run("prev", setters=False, prev=True)
    assert_same_run(run("base"), prev, "new build vs the previous landing", traced=_B["prev_traced"])


def test_every_switch_on_changes_the_series():
    base = depths_and_trace(run("base"))
    for key, sw, mode in (("a", (1, 0, 0, 0), 1), ("b", (0, 1, 0, 0), 0), ("c", (0, 0, 1, 0), 0),
                          ("d", (0, 0, 0, 1), 0)):
        assert depths_and_trace(run(key, sw=sw, area_mode=mode)) != base, "switch %s changed nothing" % key


def test_refused_areas_leave_no_area_and_the_switch_idle():
    r = run("probe", sw=(1, 0, 0, 0), area_mode=3, probe=True)
    for name in ("outfall", "zero_area", "null_list", "negative", "refused"):
        assert r["probes"][name] != 0, "swmm_setNodeEffectiveArea accepted %s" % name
    assert r["probes"]["switches"] == 0
    assert depths_and_trace(r) == depths_and_trace(run("base")), "a refused area still reached the engine"
    r2 = run("probe2", sw=(1, 0, 0, 0), area_mode=2, probe=True)
    assert depths_and_trace(r2) == depths_and_trace(run("base")), "a refused call left the earlier area held"


def test_control_a_doctored_flooded_depth_is_reported():
    recs = copy.deepcopy(records(run("a", sw=(1, 0, 0, 0), area_mode=1)))
    flooded = [n for _, n in recs if int(n["branch"]) == BRANCH_FLOODED]
    flooded[-1]["yNew"] *= 1 + 1e-6
    assert check_ponded(recs), "a flooded depth off by one part in a million went unreported"


def test_control_a_doctored_booked_overflow_is_reported():
    recs = copy.deepcopy(records(run("b", sw=(0, 1, 0, 0))))
    hit = [n for _, n in recs if n["overflow"] > 0.0 and booked_candidate(n)]
    assert hit
    hit[0]["overflow"] *= 1 + 1e-6
    assert check_booked(recs, True), "a booked overflow off by one part in a million went unreported"


def test_control_a_doctored_surface_area_and_estimate_are_reported():
    recs = copy.deepcopy(records(run("c", sw=(0, 0, 1, 0))))
    recs[60][1]["surfArea"] *= 1 + 1e-6
    assert check_minsurf(recs, True), "a surfArea off by one part in a million went unreported"
    recs = copy.deepcopy(records(run("d", sw=(0, 0, 0, 1))))
    for _, n in recs:
        if int(n["branch"]) == 0 and abs(n["yOld"] + n["dV"] / n["surfArea"] - n["yLast"]) > 1e-9:
            n["yPre"] *= 1 + 1e-6
            break
    assert check_relax(recs, True), "a yPre off by one part in a million went unreported"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:      # an engine or build failure is a failure, not a crash
                fails += 1
                print("FAIL ", name, repr(e)[:800])
    print("PASS REVIEW-M4-SWITCHES" if not fails else "FAIL REVIEW-M4-SWITCHES")
    sys.exit(1 if fails else 0)
