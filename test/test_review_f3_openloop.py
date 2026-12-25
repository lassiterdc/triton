#!/usr/bin/env python3
"""REVIEW-F3-OPENLOOP -- the AC-F3-1 oracle of the open-loop driver (test/openloop/openloop_driver.c).

    python test/test_review_f3_openloop.py

The driver feeds the fork's SWMM library one recorded exchange series (and, with driven outfalls,
one recorded outfall-stage series) through swmm_step, one record at a time, and an ARM changes
exactly one input beside that series. Every part below runs the driver built from this tree against
the SWMM library built from this tree.

A  the recorded arm. Fed a series at its recorded dt, the driver reproduces the run that recorded
   it: the .rpt of the two runs (the node-flooding table, the flow-routing continuity and the rest,
   without the two wall-clock lines) is identical, on test/coupled_case (flooding at J1) and on
   test/coupled_case_driven_outfall (driven outfalls, stages from outfall_stage.bin). "The run that
   recorded it" is a harness in this file that steps the engine with a synthetic exchange and stage
   series and writes the two side files in the coupled solver's formats; a TRITON host build needs
   MPI and Kokkos, which this test does not have. A series recorded by a real coupled run is
   graded the same way by running the driver's recorded arm over it and comparing its .rpt with
   the coupled run's; that comparison is not made here.

B  the four-sub-step arm. For every record the integrated exchange volume the driver handed the
   engine equals the recorded q x dt within 1e-12 relative, and the stage handed to the setter and
   the engine's first-step head equal the recorded stage at every sub-step. A constant-flow
   control, 2 flow units over 1 s split in four, integrates to 2, not 8.

C  one input per arm. Each changed arm's log differs from the recorded arm's only in its named
   input: substep4 in the number of steps per record, zeroexch in the exchange volumes (all 0),
   ponding in the ponding flag, and in each the engine's output actually moves.

D  the value width. A float32 series (the coupled solver's default value_t) is read to the same
   volumes as the double it widens to.

Controls: a log whose volumes are scaled by 1 + 1e-6, or whose volumes are the four-fold
overcount, or whose stage is off by 1e-6, must be reported.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import atexit
import copy
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from build_venue import require_build_venue

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SWMM = ROOT / "external" / "swmm"
SWMM_INC = SWMM / "src" / "solver" / "include"
DRIVER_C = HERE / "openloop" / "openloop_driver.c"
CASE = HERE / "coupled_case"
CASE_DRIVEN = HERE / "coupled_case_driven_outfall"
CC = os.environ.get("CC", "cc")
CMAKE = os.environ.get("CMAKE", "cmake")

MAGIC_V2 = 0x53574D32
MAGIC_STAGE = 0x444F5331
REL = 1e-12
STAGE_REL = 1e-12

# The harness standing in for the host: it steps the engine with a synthetic series and writes
# the two side files the way the coupled solver does, for the driver to be fed back.
#   recorder <inp> <rpt> <out> <replay> <coupled-nodes|-> <stage|-> <stage-nodes|-> <seconds> <rpt-prefix>
RECORDER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "swmm5.h"
extern int routing_setCouplingNodes(const int *nodeIndex, int n);

static void die(const char *w, int rc) { char m[512]; m[0]=0; swmm_getError(m, 512); fprintf(stderr, "%s %d %s\n", w, rc, m); exit(3); }
static int names(const char *p, char ***out) {
    FILE *f = fopen(p, "r"); char line[512]; int n = 0; *out = malloc(64 * sizeof(char *));
    if (!f) exit(2);
    while (fgets(line, sizeof line, f)) {
        size_t l = strlen(line); while (l && (line[l-1]=='\n' || line[l-1]=='\r')) line[--l] = 0;
        if (!l || line[0] == ';') continue;
        (*out)[n++] = strdup(line);
    }
    fclose(f); return n;
}

int main(int argc, char **argv)
{
    static const double DTS[4] = {1.0, 0.5, 0.25, 0.25};
    char **cn = NULL, **sn = NULL;
    int n, nd = 0, k, tot, cnt = 0, *slot, *dn = NULL, rc;
    double *q, *depth, *st = NULL, t = 0, elapsed = 0, seconds, dt;
    int32_t hdr[3], shdr[4];
    FILE *fr, *fs = NULL;
    long rec = 0;
    if (argc < 10) return 2;
    seconds = atof(argv[8]);
    if (swmm_open(argv[1], argv[2], argv[3]) != 0) die("open", 1);
    if (swmm_start(1) != 0) die("start", 1);
    tot = swmm_getCount(swmm_NODE);
    if (strcmp(argv[5], "-")) n = names(argv[5], &cn);
    else { n = 0; for (k = 0; k < tot; ++k) if ((int)swmm_getValue(swmm_NODE_TYPE, k) != swmm_OUTFALL) ++n; }
    slot = malloc(n * sizeof(int));
    if (cn) for (k = 0; k < n; ++k) slot[k] = swmm_getIndex(swmm_NODE, cn[k]);
    else for (k = 0; k < tot; ++k) if ((int)swmm_getValue(swmm_NODE_TYPE, k) != swmm_OUTFALL) slot[cnt++] = k;
    if (routing_setCouplingNodes(slot, n) != 0) die("slots", 1);
    swmm_setCoupledSubstep(0); swmm_setSurfaceFloodBooking(0); swmm_setStockPonding(0);
    if (strcmp(argv[6], "-")) {
        nd = names(argv[7], &sn); dn = malloc(nd * sizeof(int)); st = malloc(nd * sizeof(double));
        for (k = 0; k < nd; ++k) dn[k] = swmm_getIndex(swmm_NODE, sn[k]);
        fs = fopen(argv[6], "wb"); shdr[0] = 0x444F5331; shdr[1] = 1; shdr[2] = 8; shdr[3] = nd;
        fwrite(shdr, 4, 4, fs);
    }
    fr = fopen(argv[4], "wb"); hdr[0] = 0x53574D32; hdr[1] = n; hdr[2] = 8; fwrite(hdr, 4, 3, fr);
    q = malloc(n * sizeof(double)); depth = malloc(n * sizeof(double));
    while (t < seconds) {
        dt = DTS[rec % 4];
        for (k = 0; k < n; ++k) q[k] = ((rec + 3 * k) % 7 < 3) ? 0.2 * (k + 1) : -0.1 * (k + 1);
        for (k = 0; k < nd; ++k) {
            double inv = swmm_getValue(swmm_NODE_ELEV, dn[k]);
            st[k] = inv + 0.05 * (double)((rec / 3 + k) % 7);
            swmm_setValue(swmm_NODE_HEAD, dn[k], st[k]);
        }
        rc = swmm_step(&elapsed, q, depth, dt);
        if (rc != 0) die("step", rc);
        if (elapsed <= 0.0) break;
        t += dt;
        fwrite(&dt, 8, 1, fr); fwrite(q, 8, n, fr);
        if (fs) {
            double zq[8] = {0};
            fwrite(&t, 8, 1, fs); fwrite(&dt, 8, 1, fs); fwrite(st, 8, nd, fs);
            fwrite(zq, 8, nd, fs); fwrite(zq, 8, nd, fs);
        }
        ++rec;
    }
    fclose(fr); if (fs) fclose(fs);
    if ((rc = swmm_end()) != 0) die("end", rc);
    if ((rc = swmm_report(argv[9])) != 0) die("report", rc);
    if ((rc = swmm_close()) != 0) die("close", rc);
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
    """The SWMM library, the driver and the recorder, built once."""
    if _CACHE:
        return _CACHE
    require_build_venue()
    tmp = tempdir("f3o")
    build = tmp / "build"
    sh([CMAKE, "-S", SWMM, "-B", build, "-DCMAKE_BUILD_TYPE=Release"])
    sh([CMAKE, "--build", build, "-j", os.cpu_count() or 1])
    lib = build / "src" / "solver"
    if not list(lib.glob("libswmm5.*")):
        raise RuntimeError("the build left no libswmm5 in %s" % lib)
    rec_c = tmp / "recorder.c"
    rec_c.write_text(RECORDER_C)
    exes = {}
    for name, src in (("driver", DRIVER_C), ("recorder", rec_c)):
        exe = tmp / name
        sh([CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src, "-I", SWMM_INC, "-L", lib, "-lswmm5", "-lm",
            "-Wl,-rpath," + str(lib)])
        exes[name] = exe
    _CACHE.update(tmp=tmp, **exes)
    return _CACHE


# ---------------------------------------------------------------------------
# cases: one directory per fixture copy, so the relative TIMESERIES path resolves
# ---------------------------------------------------------------------------

_n = [0]


def case_dir(src):
    """A short temp copy of a fixture's swmm/ directory; returns (dir, inp path)."""
    _n[0] += 1
    d = built()["tmp"] / ("c%d" % _n[0])
    shutil.copytree(src / "swmm", d / "swmm")
    d = d.resolve()
    return d, d / "swmm" / "hydraulics.inp"


COUPLED_NODES = ["J1", "J3"]                 # the fixture's FLOW-inflow nodes: the host's default list
DRIVEN_NODES = ["O1", "O2"]
DRIVEN_INVERTS = [0.75, 0.6873]               # the fixture's [OUTFALLS] inverts


def write_lines(path, lines):
    Path(path).write_text("".join(s + "\n" for s in lines))


def run_recorder(case, seconds, nodes, driven):
    """Step the case with the synthetic series; returns the paths the run left."""
    b = built()
    d, inp = case_dir(case)
    cn = "-"
    if nodes:
        cn = d / "coupled.txt"
        write_lines(cn, nodes)
    stage, snodes = "-", "-"
    if driven:
        stage, snodes = d / "outfall_stage.bin", d / "outfall_stage.nodes"
        write_lines(snodes, DRIVEN_NODES)
    (d / "ref").mkdir()
    sh([b["recorder"], inp, d / "ref.rpt", d / "ref.out", d / "replay.bin", cn, stage, snodes,
        "%.17g" % seconds, str(d / "ref") + "/"])
    return dict(dir=d, inp=inp, rpt=d / "ref.rpt", replay=d / "replay.bin",
                coupled=None if cn == "-" else cn,
                stage=None if not driven else stage, stage_nodes=None if not driven else snodes)


_DRIVEN = {}


def run_driver(run, arm, tag=None, replay=None):
    """The driver over a recorded run, in its own directory, once per (run, tag).

    Returns (parsed log, rpt path); the log is a copy a caller may alter.
    """
    tag = tag or arm
    key = (str(run["dir"]), tag)
    if key not in _DRIVEN:
        _DRIVEN[key] = _run_driver(run, arm, tag, replay)
    log, rpt = _DRIVEN[key]
    return copy.deepcopy(log), rpt


def _run_driver(run, arm, tag, replay):
    b = built()
    w = run["dir"] / ("arm_" + tag)
    shutil.copytree(run["dir"] / "swmm", w / "swmm")
    (w / "rep").mkdir()
    cmd = [b["driver"], "--inp", w / "swmm" / "hydraulics.inp", "--rpt", w / "o.rpt",
           "--out", w / "o.out", "--replay", replay or run["replay"], "--log", w / "log.tsv",
           "--arm", arm, "--report-prefix", str(w / "rep") + "/"]
    if run["coupled"]:
        cmd += ["--coupled-nodes", run["coupled"]]
    if run["stage"]:
        cmd += ["--stage", run["stage"], "--stage-nodes", run["stage_nodes"]]
    sh(cmd)
    return parse_log((w / "log.tsv").read_text()), w / "o.rpt"


# ---------------------------------------------------------------------------
# readers: written from the file layouts, not from the driver
# ---------------------------------------------------------------------------

def read_replay(path):
    """(n, width, flags, [(dt, [q...])]) of an exchange replay file."""
    raw = Path(path).read_bytes()
    magic, n, width = struct.unpack("<3i", raw[:12])
    assert magic in (MAGIC_V2, 0x53574D33), hex(magic)
    pos, flags = 12, 0
    if magic == 0x53574D33:
        flags = struct.unpack("<i", raw[12:16])[0]
        pos = 16
    fmt = "<%d%s" % (1 + n, "d" if width == 8 else "f")
    size = struct.calcsize(fmt)
    recs = []
    while pos + size <= len(raw):
        vals = struct.unpack(fmt, raw[pos:pos + size])
        recs.append((vals[0], list(vals[1:])))
        pos += size
    assert pos == len(raw), "the replay file ends inside a record"
    return n, width, flags, recs


def read_stages(path):
    """[(dt, [stage_m...])] of an outfall_stage.bin."""
    raw = Path(path).read_bytes()
    magic, _, width, n = struct.unpack("<4i", raw[:16])
    assert magic == MAGIC_STAGE and width == 8
    fmt = "<%dd" % (2 + 3 * n)
    size = struct.calcsize(fmt)
    out, pos = [], 16
    while pos + size <= len(raw):
        v = struct.unpack(fmt, raw[pos:pos + size])
        out.append((v[1], list(v[2:2 + n])))
        pos += size
    return out


def parse_log(text):
    """The driver's log as {meta, R: [...], E: {rec: [vol]}, T: [(rec, sub, node, set, read)], C: [...]}."""
    log = dict(meta={}, R=[], E={}, T=[], C=[])
    for line in text.splitlines():
        if line.startswith("#"):
            for tok in line[1:].split():
                key, _, val = tok.partition("=")
                log["meta"][key] = val
            continue
        f = line.split("\t")
        if f[0] == "R":
            log["R"].append((int(f[1]), float(f[2]), int(f[3])))
        elif f[0] == "E":
            log["E"].setdefault(int(f[1]), {})[int(f[2])] = float(f[3])
        elif f[0] == "T":
            log["T"].append((int(f[1]), int(f[2]), int(f[3]), float(f[4]), float(f[5])))
        elif f[0] == "C":
            log["C"].append((int(f[1]), int(f[2]), float(f[3])))
    return log


def close(a, b, rel):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300) or a == b


def check_exchange(log, recs, rel=REL):
    """Findings where a record's integrated exchange volume is not the recorded q x dt."""
    out = []
    if len(log["R"]) != len(recs):
        out.append("the log holds %d records, the series %d" % (len(log["R"]), len(recs)))
    for k, (dt, q) in enumerate(recs[:len(log["R"])]):
        for s, qv in enumerate(q):
            got = log["E"].get(k, {}).get(s)
            want = qv * dt
            if got is None or not close(got, want, rel) and not (want == 0.0 and abs(got) <= 1e-300):
                out.append("record %d slot %d: integrated %r, recorded q x dt %r" % (k, s, got, want))
    return out


def check_stages(log, stages, nsub, rel=STAGE_REL):
    """Findings where the stage handed to the setter differs from the recorded stage, at any sub-step.

    The engine's head after the step is logged beside it but is not graded here: SWMM's outfall
    rule lifts an outfall's depth above its fixed stage while the link discharges critically.
    """
    out = []
    seen = {}
    for rec, sub, node, set_v, _read_v in log["T"]:
        want = stages[rec][1][node]
        seen[(rec, node)] = seen.get((rec, node), 0) + 1
        if not close(set_v, want, rel):
            out.append("record %d sub %d node %d: set %r, recorded %r" % (rec, sub, node, set_v, want))
    for rec, stg in enumerate(stages[:len(log["R"])]):
        for node in range(len(stg[1])):
            if seen.get((rec, node)) != nsub:
                out.append("record %d node %d: %s stage steps of %d" % (rec, node, seen.get((rec, node)), nsub))
    return out


def check_setter_reaches_engine(log, stages, invert):
    """Findings where the first record's head read back is not the recorded stage.

    Before any flow the outfall's depth is its fixed stage minus its invert, so the head the
    engine reads is the stage the setter gave it; a setter that never reached the engine would
    read the invert. Only nodes whose recorded stage lies above the invert can tell the two apart.
    """
    out, told_apart = [], 0
    for rec, sub, node, set_v, read_v in log["T"]:
        if rec != 0:
            continue
        want = stages[0][1][node]
        if want > invert[node] + 1e-6:
            told_apart += 1
        if not close(read_v, want, STAGE_REL):
            out.append("node %d: engine head %r after the first step, recorded stage %r" % (node, read_v, want))
    if not told_apart:
        out.append("no outfall's first stage lies above its invert, so the check tells nothing")
    return out


def rpt_lines(path):
    """The .rpt without its wall-clock lines (the rule test/neutrality_compare.py applies)."""
    return [ln for ln in Path(path).read_text(errors="replace").splitlines()
            if not ln.strip().startswith(("Analysis begun on:", "Analysis ended on:", "Total elapsed time:"))]


def flooded_nodes(path):
    """{node: (hours flooded, total flood volume)} of the report's Node Flooding Summary."""
    out, on = {}, False
    for ln in Path(path).read_text(errors="replace").splitlines():
        if "Node Flooding Summary" in ln:
            on = True
            continue
        if on and ln.strip().startswith("*"):
            if out:
                break
            continue
        f = ln.split()
        if on and len(f) == 7:
            try:
                out[f[0]] = (float(f[1]), float(f[5]))
            except ValueError:
                continue                    # the column headings
    return out


_RUNS = {}


def recorded_run(kind):
    if kind not in _RUNS:
        if kind == "plain":
            _RUNS[kind] = run_recorder(CASE, 600.0, COUPLED_NODES, False)
        else:
            _RUNS[kind] = run_recorder(CASE_DRIVEN, 300.0, None, True)
    return _RUNS[kind]


# ---------------------------------------------------------------------------
# A: the recorded arm reproduces the run that recorded the series
# ---------------------------------------------------------------------------

def test_recorded_arm_reproduces_the_plain_run():
    run = recorded_run("plain")
    log, rpt = run_driver(run, "recorded")
    flood = flooded_nodes(run["rpt"])
    assert flood.get("J1", (0.0, 0.0))[1] > 0.0, \
        "J1 floods nothing, so the node-flooding comparison proves nothing: %s" % flood
    assert rpt_lines(rpt) == rpt_lines(run["rpt"]), "the recorded arm's .rpt differs from the recording run's"
    assert int(log["meta"]["records"]) > 1000


def test_recorded_arm_reproduces_the_driven_outfall_run():
    run = recorded_run("driven")
    log, rpt = run_driver(run, "recorded")
    assert rpt_lines(rpt) == rpt_lines(run["rpt"]), "the recorded arm's .rpt differs from the recording run's"
    stages = read_stages(run["stage"])
    assert check_stages(log, stages, 1) == []
    assert check_setter_reaches_engine(log, stages, DRIVEN_INVERTS) == []
    assert int(log["meta"]["n_driven"]) == 2


# ---------------------------------------------------------------------------
# B: the four-sub-step arm
# ---------------------------------------------------------------------------

def test_four_substep_arm_integrates_q_times_dt_and_holds_the_stage():
    run = recorded_run("driven")
    log, _ = run_driver(run, "substep4")
    n, width, flags, recs = read_replay(run["replay"])
    assert width == 8 and flags == 0
    assert [r[2] for r in log["R"]] == [4] * len(recs)
    assert check_exchange(log, recs) == []
    assert check_stages(log, read_stages(run["stage"]), 4) == []


def test_four_substep_arm_advances_the_clock_as_the_recorded_arm_does():
    run = recorded_run("driven")
    base, _ = run_driver(run, "recorded")
    four, _ = run_driver(run, "substep4")
    n, width, flags, recs = read_replay(run["replay"])
    end_base = {rec: t for rec, sub, t in base["C"]}
    end_four = {rec: t for rec, sub, t in four["C"] if sub == 3}
    assert len(end_base) == len(recs) == len(end_four)
    for rec in end_base:
        assert abs(end_base[rec] - end_four[rec]) <= 1e-6 * max(1.0, end_base[rec]), rec
    assert abs(end_base[len(recs) - 1] - sum(dt for dt, _ in recs)) <= 1e-6 * end_base[len(recs) - 1]


def test_constant_flow_control_integrates_to_two_not_eight():
    run = recorded_run("plain")
    d = run["dir"]
    p = d / "const.bin"
    p.write_bytes(struct.pack("<3i", MAGIC_V2, 2, 8) + struct.pack("<3d", 1.0, 2.0, 0.0))
    log, _ = run_driver(run, "substep4", tag="const", replay=p)
    assert log["R"] == [(0, 1.0, 4)]
    assert abs(log["E"][0][0] - 2.0) <= 2e-12, log["E"]
    assert log["E"][0][1] == 0.0
    # the four-fold overcount this control exists to catch is reported by the comparison
    bad = {"R": log["R"], "E": {0: {0: 8.0, 1: 0.0}}, "T": [], "C": [], "meta": {}}
    assert check_exchange(bad, [(1.0, [2.0, 0.0])]), "a four-fold overcount went unreported"


# ---------------------------------------------------------------------------
# B: controls on the comparison itself
# ---------------------------------------------------------------------------

def test_control_scaled_volume_is_reported():
    run = recorded_run("driven")
    log, _ = run_driver(run, "recorded")
    n, width, flags, recs = read_replay(run["replay"])
    assert check_exchange(log, recs) == []
    log["E"][5][1] *= 1.0 + 1e-6
    found = check_exchange(log, recs)
    assert len(found) == 1 and found[0].startswith("record 5 slot 1"), found


def test_control_off_stage_is_reported():
    run = recorded_run("driven")
    log, _ = run_driver(run, "recorded")
    stages = read_stages(run["stage"])
    assert check_stages(log, stages, 1) == []
    rec, sub, node, set_v, read_v = log["T"][7]
    log["T"][7] = (rec, sub, node, set_v * (1.0 + 1e-6), read_v)
    assert len(check_stages(log, stages, 1)) == 1


# ---------------------------------------------------------------------------
# C: each arm differs from the recorded arm only in its named input
# ---------------------------------------------------------------------------

def other_meta(log, drop):
    return {k: v for k, v in log["meta"].items() if k not in drop}


def test_each_arm_changes_only_its_named_input():
    run = recorded_run("driven")
    base, base_rpt = run_driver(run, "recorded")
    n, width, flags, recs = read_replay(run["replay"])
    stages = read_stages(run["stage"])

    four, four_rpt = run_driver(run, "substep4")
    assert other_meta(four, {"arm", "substeps"}) == other_meta(base, {"arm", "substeps"})
    assert base["meta"]["substeps"] == "1" and four["meta"]["substeps"] == "4"
    assert four["E"].keys() == base["E"].keys()
    for rec in base["E"]:
        for s in base["E"][rec]:
            assert close(four["E"][rec][s], base["E"][rec][s], REL), (rec, s)
    assert [(r, dt) for r, dt, _ in four["R"]] == [(r, dt) for r, dt, _ in base["R"]]
    assert {x[2] for x in four["R"]} == {4} and {x[2] for x in base["R"]} == {1}
    assert {(r, nd, st) for r, sub, nd, st, _ in four["T"]} == {(r, nd, st) for r, sub, nd, st, _ in base["T"]}
    assert rpt_lines(four_rpt) != rpt_lines(base_rpt), "splitting the step changed nothing in the engine's report"

    zero, zero_rpt = run_driver(run, "zeroexch")
    assert other_meta(zero, {"arm"}) == other_meta(base, {"arm"})
    assert all(v == 0.0 for r in zero["E"].values() for v in r.values())
    assert any(v != 0.0 for r in base["E"].values() for v in r.values())
    assert [t[:4] for t in zero["T"]] == [t[:4] for t in base["T"]] and zero["R"] == base["R"]
    assert rpt_lines(zero_rpt) != rpt_lines(base_rpt), "removing the exchange changed nothing in the engine's report"


def test_ponding_arm_changes_only_the_ponding_flag():
    run = recorded_run("plain")
    base, base_rpt = run_driver(run, "recorded")
    pond, pond_rpt = run_driver(run, "ponding")
    assert base["meta"]["ponding"] == "0" and pond["meta"]["ponding"] == "1"
    assert other_meta(pond, {"arm", "ponding"}) == other_meta(base, {"arm", "ponding"})
    assert pond["E"] == base["E"] and pond["R"] == base["R"]
    assert rpt_lines(pond_rpt) != rpt_lines(base_rpt), "the stock rule changed nothing at a flooding node"


# ---------------------------------------------------------------------------
# D: the value width
# ---------------------------------------------------------------------------

def test_float32_series_reads_to_the_widened_volumes():
    run = recorded_run("plain")
    d = run["dir"]
    # dyadic values: exact in float32, so q x dt is exact in double
    series = [(0.5 if k % 2 else 0.25, [0.25 * (k % 5), -0.125 * (k % 3)]) for k in range(80)]
    p = d / "f32.bin"
    raw = struct.pack("<3i", MAGIC_V2, 2, 4)
    for dt, q in series:
        raw += struct.pack("<3f", dt, *q)
    p.write_bytes(raw)
    n, width, flags, recs = read_replay(p)
    assert width == 4 and recs == series
    for arm in ("recorded", "substep4"):
        log, _ = run_driver(run, arm, tag="f32" + arm, replay=p)
        assert log["meta"]["width"] == "4"
        assert check_exchange(log, recs) == [], arm


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:      # an engine or build failure is a failure, not a crash
                fails += 1
                print("FAIL ", name, e)
    print("PASS REVIEW-F3-OPENLOOP" if not fails else "FAIL REVIEW-F3-OPENLOOP")
    sys.exit(1 if fails else 0)
