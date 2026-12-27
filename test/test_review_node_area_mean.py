#!/usr/bin/env python3
"""REVIEW-NODE-AREA-MEAN -- the AC-A1-1 oracle of swmm_node_area_mean (DR-1, DR-2, DR-3).

    python test/test_review_node_area_mean.py

Runs on Rivanna only (DR-2): it builds the fork's SWMM library, the open-loop driver
(test/openloop/openloop_driver.c) and a small snapshot harness from this tree. On a machine without cc
and cmake it fails at once, naming that; the run is owed on Rivanna.

A  part-full rule. One junction J1 on one part-full circular pipe whose width changes with depth, at
   a FIXED stage outfall, with MIN_SURFAREA 200 above every link area so the floor and the raw value
   differ, and a varying inflow so a step takes several trials. For SLOT and for EXTRAN, in the last
   trial of every step, the head move and both traced means equal DR-1: the two areas are worked out
   here from the traced start depth (yOld) and the traced last-trial depth (yLast) and the circular
   pipe's width table (xsect.dat W_Circ, the shape of the pipe), raised to MinSurfArea for
   surfArea_S and unraised for newSurfArea, and dV divided by their mean (then the engine's Omega
   under-relaxation when the step took more than one trial). The same checker rejects two wrong
   first-trial areas computed here: the area of the previous trial (f(yLast)) and the last area of
   the previous step (f(previous record's yLast)).

B  ponded and full EXTRAN junctions are unchanged. A junction that starts at its rim and ponds under
   a large inflow (branch 2) and a full-pipe EXTRAN junction (branch 1) each give the same trace
   record bytes with the key on as with it off.

C  refusals. The driver refuses --node-area-mean 2. The coupled solver's cfg key swmm_node_area_mean
   parses with default 0, refuses any other value before swmm_model.initialize with a message naming
   the key and the value, and hands the value to swmm_setNodeAreaMean (checked in the sources; the
   coupled cfg path needs a TRITON host build).

D  stop and resume. A run stopped at a step and resumed from SWMM's state snapshot (snapshot_save /
   snapshot_load, the coupled resume route) with the key on equals the uninterrupted run from that
   step on. The first-trial area is scratch memory of one step; no restart file carries it.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"          # engine runs compared bit for bit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (build and fixture helpers)
import test_review_m1_node_trace as m1        # noqa: E402  (trace decoder, replay writer)

FT = 0.3048
DT = 0.36
D = 1.6
L = 130.0
Y2 = 0.5                                     # FIXED outfall depth below its invert (ft)
MIN_SURF = 200.0
INVERT = 4.5
RIM_PART = 3.3
RIM_FULL = 10.0
RIM_POND = 2.0
STAGE_PART = INVERT + Y2
STAGE_FULL = INVERT + 2.0                    # full pipe above crown D = 1.6 ft, below rim 3.3 ft
STAGE_POND = INVERT + 0.5


# ---------------------------------------------------------------------------
# the circular pipe's width table (xsect.dat W_Circ), as the engine reads it
# ---------------------------------------------------------------------------

def load_width_table():
    text = (ROOT / "external" / "swmm" / "src" / "solver" / "xsect.dat").read_text()
    m = re.search(r"double\s+W_Circ\[51\]\s*=\s*//[^\n]*\n\{(.*?)\}\s*;", text, re.S)
    assert m, "W_Circ[51] not found in xsect.dat"
    vals = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", m.group(1))]
    assert len(vals) == 51, len(vals)
    return vals


W_CIRC = load_width_table()


def swmm_lookup(x, table):
    """xsect.c lookup(): linear interpolation, quadratic for the first two segments."""
    n = len(table)
    delta = 1.0 / (n - 1.0)
    i = int(x / delta)
    if i >= n - 1:
        return table[n - 1]
    x0 = i * delta
    x1 = (i + 1.0) * delta
    y = table[i] + (x - x0) * (table[i + 1] - table[i]) / delta
    if 0 <= i < 2:
        y2 = y + (x - x0) * (x - x1) / (delta * delta) * \
            (table[i] / 2.0 - table[i + 1] + table[i + 2] / 2.0)
        if y2 > 0.0:
            y = y2
    return y


def width_at(y):
    """getWidth for the circular pipe: wMax * lookup(y/yFull, W_Circ), below CrownCutoff."""
    return D * swmm_lookup(y / D, W_CIRC)


def area_at(y, y2=Y2):
    """J1's surface area from one subcritical circular pipe end (findSurfArea, SUBCRITICAL)."""
    y1 = max(y, 1e-4)
    y2 = max(y2, 1e-4)
    mid = max(0.5 * (y1 + y2), 1e-4)
    return (width_at(y1) + width_at(mid)) * L / 4.0


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

OPTIONS = """[TITLE]
AC-A1-1 node area mean fixture

[OPTIONS]
FLOW_UNITS           CFS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
LINK_OFFSETS         DEPTH
IGNORE_QUALITY       YES
START_DATE           01/01/2000
START_TIME           00:00:00
REPORT_START_DATE    01/01/2000
REPORT_START_TIME    00:00:00
END_DATE             01/01/2000
END_TIME             23:00:00
REPORT_STEP          00:01:00
WET_STEP             00:00:10
DRY_STEP             00:00:10
ROUTING_STEP         00:00:01
VARIABLE_STEP        0
MAX_TRIALS           8
HEAD_TOLERANCE       0.0001
MIN_SURFAREA         200
INERTIAL_DAMPING     NONE
SURCHARGE_METHOD     %s
"""

TAIL = """
[REPORT]
INPUT      NO
CONTROLS   NO
NODES ALL
LINKS ALL

[COORDINATES]
J1      0.0    0.0
O1      130.0  0.0
"""


def part_inp(method):
    ts = []
    for k in range(40):                     # 0 .. 19.5 min, every 30 s
        t = 30 * k
        hh, mm, ss = t // 3600, (t % 3600) // 60, t % 60
        val = 0.8 + 0.4 * (1.0 if k % 2 == 0 else -1.0) * 0.5 + 0.15 * (1.0 if (k // 2) % 2 == 0 else -1.0)
        ts.append("TS1     %02d:%02d:%02d  %.17g" % (hh, mm, ss, val))
    return (OPTIONS % method) + """
[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
J1      %g          %g        0.6        0               0

[OUTFALLS]
;;Name  InvertElev  Type   Stage        Gated
O1      %g          FIXED  %g           NO

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
C1      J1    O1  %g      0.013      0         0          0         0

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
C1      CIRCULAR  %g     0      0      0      1

[TIMESERIES]
;;Name  Time      Value
%s

[INFLOWS]
;;Node  Constituent  TimeSeries  Type  Mfactor  Sfactor  Baseline
J1      FLOW         TS1         FLOW  1.0      1.0      0.0
""" % (INVERT, RIM_PART, INVERT, STAGE_PART, L, D, "\n".join(ts)) + TAIL


def full_extran_inp():
    return (OPTIONS % "EXTRAN") + """
[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
J1      %g          %g        %g         0               0

[OUTFALLS]
;;Name  InvertElev  Type   Stage        Gated
O1      %g          FIXED  %g           NO

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
C1      J1    O1  %g      0.013      0         0          0         0

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
C1      CIRCULAR  %g     0      0      0      1

[INFLOWS]
;;Node  Constituent  TimeSeries  Type  Mfactor  Sfactor  Baseline
J1      FLOW         ""          FLOW  1.0      1.0      0.3
""" % (INVERT, RIM_FULL, 2.0, INVERT, STAGE_FULL, L, D) + TAIL


def ponded_inp():
    return (OPTIONS % "EXTRAN") + """
[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
J1      %g          %g        %g         0               0

[OUTFALLS]
;;Name  InvertElev  Type   Stage        Gated
O1      %g          FIXED  %g           NO

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
C1      J1    O1  %g      0.013      0         0          0         0

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
C1      CIRCULAR  %g     0      0      0      1

[INFLOWS]
;;Node  Constituent  TimeSeries  Type  Mfactor  Sfactor  Baseline
J1      FLOW         ""          FLOW  1.0      1.0      20.0
""" % (INVERT, RIM_POND, RIM_POND, INVERT, STAGE_POND, L, D) + TAIL


# ---------------------------------------------------------------------------
# driver runs and trace decoding
# ---------------------------------------------------------------------------

_RUNS = {}


def run_driver(tag, text, key, seconds, nodes=("J1",), dt=DT):
    """(workdir, outdir, rc, output) of one driver run over a model text."""
    if tag in _RUNS:
        return _RUNS[tag]
    f3.built()
    d = f3.built()["tmp"] / ("anm_" + tag)
    if d.exists():
        shutil.rmtree(str(d))
    (d / "swmm").mkdir(parents=True)
    (d / "swmm" / "hydraulics.inp").write_text(text)
    (d / "out").mkdir()
    (d / "rep").mkdir()
    n = len(nodes)
    n_rec = max(1, int(round(seconds / dt)))
    replay = d / "replay.bin"
    m1.write_replay(replay, [(dt, [0.0] * n)] * n_rec, n)
    trace_list = d / "traced.txt"
    f3.write_lines(trace_list, list(nodes))
    cmd = [str(f3.built()["driver"]), "--inp", str(d / "swmm" / "hydraulics.inp"),
           "--rpt", str(d / "out" / "o.rpt"), "--out", str(d / "out" / "o.out"),
           "--replay", str(replay), "--log", str(d / "out" / "log.tsv"), "--arm", "recorded",
           "--report-prefix", str(d / "rep") + "/", "--node-trace", str(trace_list),
           "--node-area-mean", str(key), "--print-interval", "60"]
    p = subprocess.run(cmd, cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    res = dict(dir=d, out=d / "out", rc=p.returncode, log=p.stdout, n=n)
    _RUNS[tag] = res
    return res


def recs_of(res):
    assert res["rc"] == 0, "driver exit %d:\n%s" % (res["rc"], res["log"][-2000:])
    path = res["out"] / "swmm_node_trace.bin"
    assert path.exists(), "no trace file in %s" % res["out"]
    hdr, recs = m1.decode_dnt1(path.read_bytes(), res["n"])
    assert hdr == (m1.MAGIC_DNT1, 1, 8, res["n"]), hdr
    assert recs is not None and len(recs) > 10, "bad trace length"
    return recs


def close(a, b, rel=1e-9, abs_=1e-9):
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def check_mean_rule(recs, first_area):
    """Findings where a record's last trial does not follow DR-1 with `first_area`."""
    out = []
    for i, rec in enumerate(recs):
        v = rec["nodes"][0]
        if int(v["branch"]) != 0:
            out.append("record %d: branch %g is not normal" % (i, v["branch"]))
            continue
        yOld, yLast, yPre, yNew, dV = v["yOld"], v["yLast"], v["yPre"], v["yNew"], v["dV"]
        a0 = first_area(i, recs, yOld, yLast)
        a1 = area_at(yLast)
        mean_floor = 0.5 * (max(a0, MIN_SURF) + max(a1, MIN_SURF))
        mean_raw = 0.5 * (a0 + a1)
        if not close(v["surfArea"], mean_floor):
            out.append("record %d: surfArea %r != mean with minimum %r" % (i, v["surfArea"], mean_floor))
        if not close(v["newSurfArea"], mean_raw):
            out.append("record %d: newSurfArea %r != mean without minimum %r" % (i, v["newSurfArea"], mean_raw))
        want = yOld + dV / mean_floor
        if rec["trials"] > 1:
            want = 0.5 * yLast + 0.5 * want
        if not close(v["yPre"], want):
            out.append("record %d: head move %r != dV/mean rule %r" % (i, v["yPre"], want))
        if ((int(v["flags"]) >> 3) & 0x1F) == 0 and not close(v["yNew"], v["yPre"], rel=0.0, abs_=1e-12):
            out.append("record %d: yNew %r != yPre %r with no clamp" % (i, v["yNew"], v["yPre"]))
    return out


def records_equal(a, b):
    """Every record header and node value exactly equal between two traces."""
    if len(a) != len(b):
        return ["record counts differ: %d vs %d" % (len(a), len(b))]
    out = []
    for i, (ra, rb) in enumerate(zip(a, b)):
        if (ra["t_end"], ra["dt"], ra["trials"]) != (rb["t_end"], rb["dt"], rb["trials"]):
            out.append("record %d header differs" % i)
            break
        if any(ra["nodes"][0][f] != rb["nodes"][0][f] for f in m1.FIELDS):
            out.append("record %d node values differ" % i)
            break
    return out


# ---------------------------------------------------------------------------
# A: the averaged-area rule on a part-full circular pipe
# ---------------------------------------------------------------------------

def test_a_the_rule_holds_for_slot_and_extran():
    for method in ("SLOT", "EXTRAN"):
        recs = recs_of(run_driver("part_" + method, part_inp(method), 1, 600.0))
        multi = sum(1 for r in recs if r["trials"] > 1 and r["nodes"][0]["yLast"] != r["nodes"][0]["yOld"])
        assert multi > 20, "%s: only %d records take more than one trial with a moved depth" % (method, multi)
        found = check_mean_rule(recs, lambda i, rs, yo, yl: area_at(yo))
        assert not found, "%s: %s" % (method, found[:4])


def test_a_wrong_forms_are_rejected():
    recs = recs_of(run_driver("part_EXTRAN", part_inp("EXTRAN"), 1, 600.0))
    correct = check_mean_rule(recs, lambda i, rs, yo, yl: area_at(yo))
    assert not correct, correct[:3]

    def prev_trial(i, rs, yo, yl):
        return area_at(yl)                    # the area of the previous trial, in place of the first

    def prev_step(i, rs, yo, yl):
        if i == 0:
            return area_at(yo)
        return area_at(rs[i - 1]["nodes"][0]["yLast"])   # the last area of the previous step

    bad1 = check_mean_rule(recs, prev_trial)
    bad2 = check_mean_rule(recs, prev_step)
    assert bad1, "the checker accepted the previous trial's area in place of the first-trial area"
    assert bad2, "the checker accepted the previous step's last area in place of the first-trial area"


# ---------------------------------------------------------------------------
# B: ponded and full EXTRAN junctions are unchanged
# ---------------------------------------------------------------------------

def test_b_full_extran_junction_is_unchanged():
    r0 = recs_of(run_driver("full_off", full_extran_inp(), 0, 120.0))
    r1 = recs_of(run_driver("full_on", full_extran_inp(), 1, 120.0))
    assert all(int(r["nodes"][0]["branch"]) == 1 for r in r1), \
        "the full-pipe EXTRAN fixture did not take the surcharge branch on every record"
    diff = records_equal(r0, r1)
    assert not diff, "full EXTRAN junction changed with the key on: %s" % diff


def test_b_ponded_junction_is_unchanged():
    r0 = recs_of(run_driver("pond_off", ponded_inp(), 0, 60.0))
    r1 = recs_of(run_driver("pond_on", ponded_inp(), 1, 60.0))
    ponded = [r for r in r1 if int(r["nodes"][0]["branch"]) == 2 or r["nodes"][0]["yOld"] > RIM_POND
              or r["nodes"][0]["yLast"] > RIM_POND]
    assert ponded, "the ponded fixture never took the flooded branch"
    diff = records_equal(r0, r1)
    assert not diff, "ponded junction changed with the key on: %s" % diff


# ---------------------------------------------------------------------------
# C: refusals (driver, and the coupled cfg path in the sources)
# ---------------------------------------------------------------------------

def test_c_driver_refuses_value_2():
    res = run_driver("badkey", part_inp("EXTRAN"), 2, 10.0)
    assert res["rc"] != 0, "the driver accepted --node-area-mean 2"
    assert "--node-area-mean must be 0 or 1" in res["log"], res["log"][-400:]


def test_c_coupled_cfg_refusal_is_wired():
    cfg = (ROOT / "src" / "config_utils.h").read_text()
    assert re.search(r'argsd\("swmm_node_area_mean",\s*argmap,\s*"0"\)', cfg), \
        "config_utils.h does not read swmm_node_area_mean with default 0"
    triton = (ROOT / "src" / "triton.h").read_text()
    m = re.search(r"node_area_mean_cfg_error\(arglist\.swmm_node_area_mean\)", triton)
    assert m, "triton.h does not refuse swmm_node_area_mean through node_area_mean_cfg_error"
    block = triton[max(0, m.start() - 600):m.start() + 900]
    assert "MPI_Barrier(ENSIFY_COMM_WORLD)" in block and \
        "MPI_Abort(ENSIFY_COMM_WORLD, EXIT_FAILURE)" in block, "refusal does not stop every rank"
    assert "area_mean_cfg_err" in block and \
        "coupled_node_area_mean = arglist.swmm_node_area_mean" in block, \
        "the refusal block does not print and hand the cfg value to the model"
    assert m.start() < triton.find("swmm_model.initialize("), \
        "the refusal is after SWMM starts"
    sw = (ROOT / "src" / "swmm_triton.h").read_text()
    i = sw.find("node_area_mean_cfg_error(int")
    assert i >= 0, "swmm_triton.h has no node_area_mean_cfg_error"
    body = sw[i:sw.find("}", i) + 1]
    assert "swmm_node_area_mean must be 0 or 1, read " in body and "std::to_string(" in body, \
        "the refusal message does not name the key and the value"
    assert "swmm_setNodeAreaMean(coupled_node_area_mean)" in sw, \
        "init_swmm does not hand the key to the engine"


# ---------------------------------------------------------------------------
# D: stop and resume with the key on equals an uninterrupted run
# ---------------------------------------------------------------------------

SNAP_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "swmm5.h"
extern int routing_setCouplingNodes(const int *nodeIndex, int n);
extern int snapshot_save(const char *path);
extern int snapshot_load(const char *path, char *errMsg, int errMsgLen);

static void die(const char *w, int rc)
{
    char m[512]; m[0] = 0; swmm_getError(m, 512);
    fprintf(stderr, "snaprun: %s %d %s\n", w, rc, m);
    exit(3);
}

int main(int argc, char **argv)
{
    /* argv: inp rpt out mode(0 normal, 1 save at split, 2 load) split total snap dt */
    int j1, mode, split, total, k, s, w, ts, rc;
    double q = 0.0, depth[1], elapsed = 0.0, dt, buf[64];
    if (argc < 9) return 2;
    mode = atoi(argv[4]); split = atoi(argv[5]); total = atoi(argv[6]);
    dt = atof(argv[8]);
    if (swmm_open(argv[1], argv[2], argv[3]) != 0) die("open", 1);
    if (swmm_start(0) != 0) die("start", 1);
    j1 = swmm_getIndex(swmm_NODE, "J1");
    if (j1 < 0) die("index", 1);
    if (routing_setCouplingNodes(&j1, 1) != 0) die("slots", 1);
    swmm_setCoupledSubstep(0); swmm_setSurfaceFloodBooking(0); swmm_setStockPonding(0);
    swmm_setNodeAreaMean(1);
    if (swmm_setNodeTrace(&j1, 1) != 0) die("trace", 1);
    if (mode == 2) {
        char msg[512]; msg[0] = 0;
        rc = snapshot_load(argv[7], msg, (int)sizeof msg);
        if (rc != 0) { fprintf(stderr, "snapshot_load rc=%d %s\n", rc, msg); return 4; }
    }
    for (k = (mode == 2 ? split : 0) + 1; k <= total; ++k) {
        rc = swmm_step(&elapsed, &q, depth, dt);
        if (rc != 0) die("step", rc);
        ts = swmm_getNodeTraceSteps();
        if (ts != 1) { fprintf(stderr, "trace steps %d at step %d\n", ts, k); return 5; }
        w = swmm_getNodeTrace(buf, 64);
        if (w != 1) { fprintf(stderr, "trace getter %d at step %d\n", w, k); return 6; }
        printf("S %d", k);
        for (s = 0; s < 24; ++s) printf(" %.17g", buf[s]);
        printf("\n");
        if (mode == 1 && k == split) {
            rc = snapshot_save(argv[7]);
            if (rc != 0) { fprintf(stderr, "snapshot_save rc=%d\n", rc); return 7; }
        }
    }
    swmm_end();
    swmm_close();
    return 0;
}
"""


def snap_exe():
    f3.built()
    b = f3.built()
    exe = b["tmp"] / "snaprun_a1"
    if not exe.exists():
        src = b["tmp"] / "snaprun_a1.c"
        src.write_text(SNAP_C)
        lib = b["tmp"] / "build" / "src" / "solver"
        f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src, "-I", f3.SWMM_INC,
               "-L", lib, "-lswmm5", "-lm", "-Wl,-rpath," + str(lib)])
    return exe


def snap_run(tag, mode, split, total, dt=DT):
    f3.built()
    d = f3.built()["tmp"] / ("anm_snap_" + tag)
    if d.exists():
        shutil.rmtree(str(d))
    (d / "swmm").mkdir(parents=True)
    (d / "swmm" / "hydraulics.inp").write_text(part_inp("EXTRAN"))
    snap = d / "state.bin"
    cmd = [str(snap_exe()), str(d / "swmm" / "hydraulics.inp"), str(d / "o.rpt"), str(d / "o.out"),
           str(mode), str(split), str(total), str(snap), "%.17g" % dt]
    p = subprocess.run(cmd, cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.returncode == 0, "snapshot harness (%s) exit %d:\n%s" % (tag, p.returncode, p.stdout[-2000:])
    return p.stdout.splitlines(), d


def test_d_resumed_run_equals_uninterrupted():
    split, total = 80, 160
    lines_plain, _ = snap_run("plain", 0, split, total)
    lines_save, d_save = snap_run("save", 1, split, total)
    assert len(lines_plain) == total and len(lines_save) == total
    assert lines_plain == lines_save, "taking the snapshot changed the run"
    snap_path = d_save / "state.bin"
    assert snap_path.exists(), "snapshot_save wrote no file"
    # Resume from the snapshot in a fresh workdir and a fresh process, using the saved file.
    d = f3.built()["tmp"] / "anm_snap_load"
    if d.exists():
        shutil.rmtree(str(d))
    (d / "swmm").mkdir(parents=True)
    (d / "swmm" / "hydraulics.inp").write_text(part_inp("EXTRAN"))
    shutil.copyfile(str(snap_path), str(d / "state.bin"))
    cmd = [str(snap_exe()), str(d / "swmm" / "hydraulics.inp"), str(d / "o.rpt"), str(d / "o.out"),
           "2", str(split), str(total), str(d / "state.bin"), "%.17g" % DT]
    p = subprocess.run(cmd, cwd=str(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.returncode == 0, "snapshot harness (load) exit %d:\n%s" % (p.returncode, p.stdout[-2000:])
    lines_load = p.stdout.splitlines()
    expected = lines_plain[split:]
    assert lines_load == expected, \
        "a run resumed from the snapshot with the key on differs from the uninterrupted run"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:          # engine/build error is a failure, not a crash
                fails += 1
                print("FAIL ", name, repr(e)[:1200])
    print("PASS REVIEW-NODE-AREA-MEAN" if not fails else "FAIL REVIEW-NODE-AREA-MEAN")
    sys.exit(1 if fails else 0)
