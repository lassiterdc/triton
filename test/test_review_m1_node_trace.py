#!/usr/bin/env python3
"""REVIEW-M1-NODE-TRACE -- the AC-A1-1 oracle of the node trace (DNT1, cfg swmm_diag_node_trace).

    python test/test_review_m1_node_trace.py

Runs on Rivanna only (DR-2): it builds the fork's SWMM library and the open-loop driver from this
tree and steps them. On a machine without cc and cmake it fails at once, naming that; the run is owed
on Rivanna and no result from any other machine stands for it.

What the trace promises (src/swmm_triton.h node_trace_record_bytes, dynwave.c TraceCap):
one record per ROUTING step (per sub-step when sub-stepping) for the listed nodes, in list order,
24 + 152 n bytes: {f64 t_end, f64 dt, i32 trials, i32 reserved, n x {i32 branch, i32 flags, f64[18]}},
the terms of the step's last trial, flag bits 0 canPond, 1 isPonded, 2 converged, 3 clamp_ponded_drop,
4 clamp_crown, 5 clamp_newly_ponded, 6 clamp_zero, 7 floor_created. It changes no hydraulic value.

A  layout. The open-loop driver's swmm_node_trace.bin has the DNT1 header {magic, 1, 8, n}, a size of
   16 + records x (24 + 152 n) bytes, the sidecar swmm_node_trace.nodes in list order, and the same
   values, record by record, as an independent harness reading the engine's getters (the harness stands
   in for the host: a TRITON host build needs MPI and Kokkos). The decoder and the reference encoder
   below are written from the layout, not from the driver.
B  clock. The records of one swmm_step sum their dt to the step's dt, the last t_end is the running
   sum of the series' dt, one record per step without sub-stepping, two or more with it; the trial
   count equals the engine's own swmm_getStepDiagnostics; the last record's yNew is the engine's node
   depth after the step; q_exchange_applied is the exchange the series gave the node (0 off the
   coupling list); consecutive records chain (yOld = previous yNew).
C  flag bits. On a one-node case that withdraws water from an empty node every record carries
   clamp_zero with yNew 0; on a one-node case that floods and then drains the first record is the
   flooded branch with overflow and a later one carries clamp_ponded_drop and, after it, clamp_zero.
   On a two-pipe network every record obeys the flag implications (each clamp bit only where its
   branch and its depth change allow), and the converged bit equals the engine's own non-converged
   node list.
D  cross-check against the node volume capture. Summed over the routing steps of a swmm_step, the
   trace's dV, newVolume - oldVolume and d_link_volume equal swmm_getNodeVolumeStep's dv, dvol and
   dlink for the node, and the branch values count into swmm_getNodeVolumeBranches.
E  neutrality (DR-4). With the trace on and off, and with the node volume capture on and off, the
   engine's node depths, trial counts, non-converged lists, node volume sums, .out bytes and .rpt
   are equal; the open-loop driver's other capture files are byte-equal with and without --node-trace.
F  refusals. swmm_setNodeTrace refuses an outfall, a repeat, an index out of range and a NULL list and
   leaves the trace off; n = 0 switches it off; a buffer one double short leaves the caller's memory
   untouched; the driver exits 2 on an outfall, a repeat and an unknown name.
G  the driver's substep4 arm writes four records per recorded record, each a quarter of its dt.

Controls that must fail: a clamp_zero bit set on a record whose depth is not zero, a file one record
byte longer than the layout, a depth off by one part in a million against the engine, and an exchange
that is not the series' -- each runs through the same checker the arms use.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import copy
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"          # the neutrality arms compare bit for bit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (the build and fixture helpers this oracle shares)

MAGIC_DNT1 = 0x444E5431
MAGIC_REPLAY_V2 = 0x53574D32
HEADER_BYTES = 16
REL = 1e-12
ABS = 1e-14

FIELDS = ("branch", "flags", "dV", "oldVolume", "newVolume", "yOld", "yLast", "yPre", "yNew", "surfArea",
          "newSurfArea", "ownArea", "overflow", "q_lost", "q_in", "q_out", "q_lat", "q_ex", "dLink", "head_inc")
NODE_VALUES = len(FIELDS)                     # 20 doubles in the engine's getter; 2 int32 + 18 f64 on disk
HEADER_VALUES = 4


def record_bytes(n):
    """The layout's size, written here from the layout (not read from the sources): 24 + 152 n."""
    return 8 + 8 + 4 + 4 + n * (4 + 4 + 18 * 8)


# ---------------------------------------------------------------------------
# fixtures: CFS, so the engine's depths are in feet as the records are
# ---------------------------------------------------------------------------

OPTIONS = """[TITLE]
M1 node trace fixture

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
END_TIME             01:00:00
REPORT_STEP          00:01:00
WET_STEP             00:00:10
DRY_STEP             00:01:00
ROUTING_STEP         00:00:01
MAX_TRIALS           8
HEAD_TOLERANCE       0.0001

"""

TAIL = """
[REPORT]
INPUT      NO
CONTROLS   NO
NODES ALL
LINKS ALL
"""

NETWORK_INP = OPTIONS + """[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
J1      4.5         3.3       0          0               0
J2      3.7         3.3       0          0               0
J3      4.0         3.3       0          0               0
J4      3.2         3.3       0          0               0

[OUTFALLS]
;;Name  InvertElev  Type
O1      2.7         FREE
O2      2.2         FREE

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
C1      J1    J2  130.0   0.013      0         0          0         0
C2      J2    O1  130.0   0.013      0         0          0         0
C3      J3    J4  130.0   0.013      0         0          0         0
C4      J4    O2  130.0   0.013      0         0          0         0

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
C1      CIRCULAR  1.6    0      0      0      1
C2      CIRCULAR  1.6    0      0      0      1
C3      CIRCULAR  1.6    0      0      0      1
C4      CIRCULAR  1.6    0      0      0      1
""" + TAIL + """
[COORDINATES]
J1      100.0  160.0
J2      140.0  160.0
J3      100.0  200.0
J4      140.0  200.0
O1      180.0  160.0
O2      180.0  200.0
"""

NETWORK_INP = NETWORK_INP.replace("MAX_TRIALS           8", "MAX_TRIALS           2")   # transients leave some nodes non-converged

ONE_INP = OPTIONS + """[JUNCTIONS]
;;Name  InvertElev  MaxDepth  InitDepth  SurchargeDepth  PondedArea
J1      4.5         3.3       0          0               0

[OUTFALLS]
;;Name  InvertElev  Type
O1      2.7         FREE

[CONDUITS]
;;Name  From  To  Length  Roughness  InOffset  OutOffset  InitFlow  MaxFlow
C1      J1    O1  130.0   0.013      0         0          0         0

[XSECTIONS]
;;Link  Shape     Geom1  Geom2  Geom3  Geom4  Barrels
C1      CIRCULAR  1.6    0      0      0      1
""" + TAIL + """
[COORDINATES]
J1      100.0  160.0
O1      180.0  160.0
"""

COUPLED = ["J1", "J3"]                        # the coupling list: node-index order, as the host builds it
TRACED = ["J3", "J1", "J2"]                   # list order is not index order, and J2 is not a coupling node


def network_series(n_rec=200, dts=(1.0, 0.5, 0.25, 0.25), phase_len=40):
    """Per record (dt, [q J1, q J3]) in cfs: fill, flood, drain, small drain, rest, J3 a phase behind."""
    a1 = (14.0, 60.0, -60.0, -2.0, 0.0)
    a3 = (0.0, 14.0, 60.0, -60.0, -2.0)
    rows = []
    for r in range(n_rec):
        p = (r // phase_len) % 5
        rows.append((dts[r % len(dts)], [a1[p], a3[p]]))
    return rows


def substep_series(n_rec=100, dts=(2.0, 3.0, 1.5, 2.5), phase_len=20):
    a1 = (14.0, 60.0, -60.0, -2.0, 0.0)
    a3 = (0.0, 14.0, 60.0, -60.0, -2.0)
    return [(dts[r % len(dts)], [a1[(r // phase_len) % 5], a3[(r // phase_len) % 5]]) for r in range(n_rec)]


def withdraw_series():
    return [(0.5, [-0.5]) for _ in range(30)]


def flood_series():
    return [(0.5, [1500.0]) for _ in range(6)] + [(0.5, [-1500.0]) for _ in range(30)]


# ---------------------------------------------------------------------------
# build: the engine harness, which reads the getters the host reads
# ---------------------------------------------------------------------------

# tracer <inp> <rpt> <out> <series> <coupled|-> <trace|-> <volcap 0|1> <substep 0|1> <probe 0|1> <tsv> <rpt-prefix>
# series: one line per swmm_step, `dt q_1 ... q_n` for the n coupling nodes. TSV lines:
#   N ord name index        the non-outfall nodes in node-index order
#   P key value             probes
#   S rec dt t              a swmm_step that advanced, t the running sum of dt
#   G rec trials nnc ords   swmm_getStepDiagnostics and swmm_getNonConvergedNodes
#   T rec steps             swmm_getNodeTraceSteps
#   W rec w                 swmm_getNodeTrace's return
#   R rec s <4 + 20n values>  one routing step's raw doubles
#   D rec ord depth         swmm_getValue(swmm_NODE_DEPTH) of every non-outfall node
#   V rec ord dv dvol dlink bn bs bf   swmm_getNodeVolumeStep and swmm_getNodeVolumeBranches
TRACER_C = r"""
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "swmm5.h"
extern int routing_setCouplingNodes(const int *nodeIndex, int n);

_Static_assert(SWMM_NODE_TRACE_HEADER_VALUES == 4, "the trace step header is four doubles");
_Static_assert(SWMM_NODE_TRACE_NODE_VALUES == 20, "the trace node block is twenty doubles");

static void die(const char *w, int rc)
{
    char m[512]; m[0] = 0; swmm_getError(m, 512);
    fprintf(stderr, "tracer: %s %d %s\n", w, rc, m);
    exit(3);
}

static int names(const char *p, char ***out)
{
    FILE *f = fopen(p, "r"); char line[512]; int n = 0; *out = malloc(64 * sizeof(char *));
    if (!f) exit(2);
    while (fgets(line, sizeof line, f)) {
        size_t l = strlen(line); while (l && (line[l-1] == '\n' || line[l-1] == '\r')) line[--l] = 0;
        if (!l || line[0] == ';') continue;
        (*out)[n++] = strdup(line);
    }
    fclose(f); return n;
}

int main(int argc, char **argv)
{
    char **cn = NULL, **tn = NULL;
    int ncp = 0, ntr = 0, k, tot, nno = 0, rc, rec = 0, probe, volcap, substep, steps, w, s, j, g, probed = 0;
    int *slot, *tidx = NULL, *nonout, *ord, *brb;
    double *q, *depth, *vb, *buf = NULL, elapsed = 0.0, t = 0.0, dt;
    size_t stride = 0, cap = 0, need;
    FILE *out, *ser;
    char *line = NULL; size_t linecap = 0;

    if (argc < 12) return 2;
    volcap = atoi(argv[7]); substep = atoi(argv[8]); probe = atoi(argv[9]);
    out = fopen(argv[10], "w");
    if (!out) return 2;
    if (swmm_open(argv[1], argv[2], argv[3]) != 0) die("open", 1);
    if (swmm_start(1) != 0) die("start", 1);
    tot = swmm_getCount(swmm_NODE);
    nonout = malloc(tot * sizeof(int));
    for (k = 0; k < tot; ++k)
        if ((int)swmm_getValue(swmm_NODE_TYPE, k) != swmm_OUTFALL) nonout[nno++] = k;
    for (k = 0; k < nno; ++k) {
        char name[512]; name[0] = 0; swmm_getName(swmm_NODE, nonout[k], name, 512);
        fprintf(out, "N\t%d\t%s\t%d\n", k, name, nonout[k]);
    }
    if (strcmp(argv[5], "-")) {
        ncp = names(argv[5], &cn);
        slot = malloc(ncp * sizeof(int));
        for (k = 0; k < ncp; ++k) slot[k] = swmm_getIndex(swmm_NODE, cn[k]);
    } else {
        ncp = nno;
        slot = malloc(nno * sizeof(int));
        memcpy(slot, nonout, nno * sizeof(int));
    }
    if (routing_setCouplingNodes(slot, ncp) != 0) die("slots", 1);
    swmm_setCoupledSubstep(substep); swmm_setSurfaceFloodBooking(0); swmm_setStockPonding(0);
    swmm_setNodeVolumeCapture(volcap);

    if (probe) {
        int o = swmm_getIndex(swmm_NODE, "O1"), j1 = swmm_getIndex(swmm_NODE, "J1");
        int outfall[1], dup[2], oob[1], neg[1];
        outfall[0] = o; dup[0] = j1; dup[1] = j1; oob[0] = tot + 5; neg[0] = -1;
        fprintf(out, "P\toutfall\t%d\n", swmm_setNodeTrace(outfall, 1));
        fprintf(out, "P\toutfall_steps\t%d\n", swmm_getNodeTraceSteps());
        fprintf(out, "P\trepeat\t%d\n", swmm_setNodeTrace(dup, 2));
        fprintf(out, "P\trepeat_steps\t%d\n", swmm_getNodeTraceSteps());
        fprintf(out, "P\tout_of_range\t%d\n", swmm_setNodeTrace(oob, 1));
        fprintf(out, "P\tnegative\t%d\n", swmm_setNodeTrace(neg, 1));
        fprintf(out, "P\tnull_list\t%d\n", swmm_setNodeTrace(NULL, 1));
        fprintf(out, "P\tnull_steps\t%d\n", swmm_getNodeTraceSteps());
        fprintf(out, "P\tzero\t%d\n", swmm_setNodeTrace(dup, 0));
        fprintf(out, "P\tzero_steps\t%d\n", swmm_getNodeTraceSteps());
    }
    if (strcmp(argv[6], "-")) {
        ntr = names(argv[6], &tn);
        tidx = malloc(ntr * sizeof(int));
        for (k = 0; k < ntr; ++k) tidx[k] = swmm_getIndex(swmm_NODE, tn[k]);
        rc = swmm_setNodeTrace(tidx, ntr);
        fprintf(out, "P\tset\t%d\n", rc);
        if (rc != 0) die("settrace", rc);
        stride = SWMM_NODE_TRACE_HEADER_VALUES + (size_t)ntr * SWMM_NODE_TRACE_NODE_VALUES;
    }
    fprintf(out, "P\tsteps_before\t%d\n", swmm_getNodeTraceSteps());

    q = calloc(ncp > 0 ? ncp : 1, sizeof(double));
    depth = calloc(ncp > 0 ? ncp : 1, sizeof(double));
    vb = malloc(5 * nno * sizeof(double)); brb = malloc(3 * nno * sizeof(int)); ord = malloc(nno * sizeof(int));
    ser = fopen(argv[4], "r");
    if (!ser) return 2;
    while (getline(&line, &linecap, ser) > 0) {
        char *tok;
        int trials = 0, nnc = 0;
        double pp = 0, pn = 0, lv = 0;
        tok = strtok(line, " \t\r\n");
        if (!tok) continue;
        dt = atof(tok);
        for (k = 0; k < ncp; ++k) {
            tok = strtok(NULL, " \t\r\n");
            if (!tok) die("the series line is short", 1);
            q[k] = atof(tok);
        }
        rc = swmm_step(&elapsed, q, depth, dt);
        if (rc != 0) die("step", rc);
        if (elapsed <= 0.0) break;
        t += dt;
        fprintf(out, "S\t%d\t%.17g\t%.17g\n", rec, dt, t);
        swmm_getStepDiagnostics(&trials, &nnc, &pp, &pn, &lv);
        g = swmm_getNonConvergedNodes(ord, nno); if (g < 0) g = 0;
        fprintf(out, "G\t%d\t%d\t%d\t", rec, trials, nnc);
        for (j = 0; j < g; ++j) fprintf(out, j ? ",%d" : "%d", ord[j]);
        fprintf(out, "\n");

        steps = swmm_getNodeTraceSteps();
        fprintf(out, "T\t%d\t%d\n", rec, steps);
        if (ntr == 0 && rec == 0) {
            double dummy[4];
            fprintf(out, "P\toff_get\t%d\n", swmm_getNodeTrace(dummy, 4));
        }
        if (steps > 0) {
            need = (size_t)steps * stride;
            if (need > cap) { buf = realloc(buf, need * sizeof(double)); cap = need; }
            if (probe && !probed) {
                size_t i; int untouched = 1;
                for (i = 0; i < need; ++i) buf[i] = -777.0;
                w = swmm_getNodeTrace(buf, (int)need - 1);
                for (i = 0; i < need; ++i) if (buf[i] != -777.0) untouched = 0;
                fprintf(out, "P\tshort\t%d\n", w);
                fprintf(out, "P\tshort_untouched\t%d\n", untouched);
                fprintf(out, "P\tnull_buffer\t%d\n", swmm_getNodeTrace(NULL, (int)need));
                probed = 1;
            }
            w = swmm_getNodeTrace(buf, (int)need);
            fprintf(out, "W\t%d\t%d\n", rec, w);
            for (s = 0; s < steps; ++s) {
                fprintf(out, "R\t%d\t%d", rec, s);
                for (j = 0; j < (int)stride; ++j) fprintf(out, "\t%.17g", buf[(size_t)s * stride + j]);
                fprintf(out, "\n");
            }
        }
        for (k = 0; k < nno; ++k)
            fprintf(out, "D\t%d\t%d\t%.17g\n", rec, k, swmm_getValue(swmm_NODE_DEPTH, nonout[k]));
        if (volcap) {
            if (swmm_getNodeVolumeStep(vb, 5 * nno) < 0) memset(vb, 0, 5 * nno * sizeof(double));
            if (swmm_getNodeVolumeBranches(brb, 3 * nno) < 0) memset(brb, 0, 3 * nno * sizeof(int));
            for (k = 0; k < nno; ++k)
                fprintf(out, "V\t%d\t%d\t%.17g\t%.17g\t%.17g\t%d\t%d\t%d\n", rec, k,
                        vb[5*k], vb[5*k+1], vb[5*k+2], brb[3*k], brb[3*k+1], brb[3*k+2]);
        }
        ++rec;
    }
    fclose(ser); fclose(out);
    if ((rc = swmm_end()) != 0) die("end", rc);
    if ((rc = swmm_report(argv[11])) != 0) die("report", rc);
    if ((rc = swmm_close()) != 0) die("close", rc);
    return 0;
}
"""

_B = {}


def require_build():
    missing = [t for t in (f3.CC, f3.CMAKE) if shutil.which(t) is None]
    if missing:
        raise RuntimeError("REVIEW-M1 cannot run here: %s not found. This oracle compiles the fork's SWMM library "
                           "and runs it (DR-2); its run is owed on Rivanna." % ", ".join(missing))


def tracer_exe():
    if "exe" not in _B:
        require_build()
        b = f3.built()
        lib = b["tmp"] / "build" / "src" / "solver"
        src = b["tmp"] / "tracer_m1.c"
        src.write_text(TRACER_C)
        exe = b["tmp"] / "tracer_m1"
        f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src, "-I", f3.SWMM_INC, "-L", lib, "-lswmm5",
               "-lm", "-Wl,-rpath," + str(lib)])
        _B["exe"] = exe
    return _B["exe"]


def workdir(prefix):
    require_build()
    d = f3.built()["tmp"] / ("%s_%d" % (prefix, len(list(f3.built()["tmp"].glob(prefix + "_*")))))
    d.mkdir()
    return d.resolve()


def fmt_series(rows):
    return "".join(" ".join(["%.17g" % dt] + ["%.17g" % x for x in qs]) + "\n" for dt, qs in rows)


# ---------------------------------------------------------------------------
# the engine run and its TSV
# ---------------------------------------------------------------------------

def parse_tsv(text):
    names, steps, probes = [], [], {}
    cur = None
    for ln in text.splitlines():
        f = ln.split("\t")
        tag = f[0]
        if tag == "N":
            names.append(f[2])
        elif tag == "P":
            probes[f[1]] = int(f[2])
        elif tag == "S":
            cur = dict(rec=int(f[1]), dt=float(f[2]), t=float(f[3]), trace_steps=None, written=None, routing=[],
                       depth={}, vol={}, trials=0, nnc=0, nonconv=[])
            steps.append(cur)
        elif tag == "G":
            cur["trials"], cur["nnc"] = int(f[2]), int(f[3])
            cur["nonconv"] = [int(x) for x in f[4].split(",") if x] if len(f) > 4 else []
        elif tag == "T":
            cur["trace_steps"] = int(f[2])
        elif tag == "W":
            cur["written"] = int(f[2])
        elif tag == "R":
            cur["routing"].append([float(x) for x in f[3:]])
        elif tag == "D":
            cur["depth"][int(f[2])] = float(f[3])
        elif tag == "V":
            cur["vol"][int(f[2])] = (float(f[3]), float(f[4]), float(f[5]), int(f[6]), int(f[7]), int(f[8]))
    return dict(names=names, steps=steps, probes=probes)


_RUNS = {}


def engine(key, inp_text, rows, coupled, traced, volcap, substep=False, probe=False):
    """One harness run, memoised on `key`. Returns the parsed TSV plus the files the run left."""
    if key in _RUNS:
        return _RUNS[key]
    d = workdir("m1")
    (d / "swmm").mkdir()
    inp = d / "swmm" / "hydraulics.inp"
    inp.write_text(inp_text)
    (d / "series.txt").write_text(fmt_series(rows))
    cn = "-"
    if coupled:
        cn = d / "coupled.txt"
        f3.write_lines(cn, coupled)
    tr = "-"
    if traced:
        tr = d / "traced.txt"
        f3.write_lines(tr, traced)
    (d / "ref").mkdir()
    f3.sh([tracer_exe(), inp, d / "o.rpt", d / "o.out", d / "series.txt", cn, tr, "1" if volcap else "0",
           "1" if substep else "0", "1" if probe else "0", d / "run.tsv", str(d / "ref") + "/"])
    run = parse_tsv((d / "run.tsv").read_text())
    run.update(dir=d, inp=inp, rows=rows, coupled=coupled, traced=traced, volcap=volcap, substep=substep,
               rpt=d / "o.rpt", out=d / "o.out")
    _RUNS[key] = run
    return run


def network(trace=True, volcap=True, substep=False, probe=False):
    rows = substep_series() if substep else network_series()
    key = ("net", trace, volcap, substep, probe)
    return engine(key, NETWORK_INP, rows, COUPLED, TRACED if trace else None, volcap, substep, probe)


def one_node(kind):
    rows = withdraw_series() if kind == "withdraw" else flood_series()
    return engine(("one", kind), ONE_INP, rows, ["J1"], ["J1"], False)


# ---------------------------------------------------------------------------
# readers: written from the layout, not from the driver
# ---------------------------------------------------------------------------

def decode_dnt1(data, n):
    """-> (header tuple, [records]); a record is {t_end, dt, trials, reserved, nodes: [dict by FIELDS]}."""
    magic, version, width, count = struct.unpack_from("<4i", data, 0)
    hdr = (magic, version, width, count)
    size = record_bytes(n)
    body = len(data) - HEADER_BYTES
    recs = []
    if body % size != 0:
        return hdr, None
    for i in range(body // size):
        off = HEADER_BYTES + i * size
        t_end, dt, trials, reserved = struct.unpack_from("<ddii", data, off)
        off += 24
        nodes = []
        for _ in range(n):
            branch, flags = struct.unpack_from("<ii", data, off)
            vals = struct.unpack_from("<18d", data, off + 8)
            nodes.append(dict(zip(FIELDS, (float(branch), float(flags)) + vals)))
            off += 152
        recs.append(dict(t_end=t_end, dt=dt, trials=trials, reserved=reserved, nodes=nodes))
    return hdr, recs


def encode_dnt1_reference(run):
    """The bytes the layout gives for the harness's raw doubles."""
    n = len(run["traced"])
    out = bytearray(struct.pack("<4i", MAGIC_DNT1, 1, 8, n))
    for st in run["steps"]:
        for h in st["routing"]:
            out += struct.pack("<ddii", h[0], h[1], int(h[2]), 0)
            for k in range(n):
                r = h[HEADER_VALUES + k * NODE_VALUES: HEADER_VALUES + (k + 1) * NODE_VALUES]
                out += struct.pack("<ii", int(r[0]), int(r[1]))
                out += struct.pack("<18d", *r[2:])
    return bytes(out)


def view(h, k):
    r = h[HEADER_VALUES + k * NODE_VALUES: HEADER_VALUES + (k + 1) * NODE_VALUES]
    return dict(zip(FIELDS, r))


def close(a, b, rel=REL, abs_=ABS):
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


# ---------------------------------------------------------------------------
# checkers: each returns a list of findings; the controls run them over altered input
# ---------------------------------------------------------------------------

def bit(v, b):
    return bool(int(v["flags"]) >> b & 1)


def semantic_findings(v, label):
    """The implications each flag bit and branch carries, from the setNodeDepth rules the layout names."""
    f = []
    br, fl = v["branch"], v["flags"]
    if br not in (0.0, 1.0, 2.0):
        f.append("%s: branch %r is not 0, 1 or 2" % (label, br))
    if fl != int(fl) or not 0 <= fl < 256:
        f.append("%s: flags %r is not a byte" % (label, fl))
        return f
    yPre, yNew, yLast, yOld = v["yPre"], v["yNew"], v["yLast"], v["yOld"]
    if min(yOld, yLast, yNew) < 0:
        f.append("%s: a negative depth" % label)
    if bit(v, 6) and not (yNew == 0.0 and yPre < 0):
        f.append("%s: clamp_zero without yNew == 0 from a negative estimate" % label)
    if yPre < 0 and not (bit(v, 3) or bit(v, 4) or bit(v, 6)):
        f.append("%s: a negative depth estimate that no clamp reports" % label)
    if bit(v, 3) and not (bit(v, 1) and yPre < yNew + 2e-4):
        f.append("%s: clamp_ponded_drop on a node that is not ponded or did not rise" % label)
    if bit(v, 3) and (bit(v, 4) or bit(v, 5)):
        f.append("%s: the ponded-drop clamp together with a surcharge clamp" % label)
    if bit(v, 4) and not (br == 1.0 and yPre < yNew + 2e-4):
        f.append("%s: clamp_crown off the surcharged branch or without a rise" % label)
    if bit(v, 5) and not (bit(v, 0) and br == 2.0 and yPre > yNew - 2e-4):
        f.append("%s: clamp_newly_ponded without canPond, the flooded branch or a fall" % label)
    if bit(v, 7) and not (br == 2.0 and bit(v, 0)):
        f.append("%s: floor_created off the flooded branch" % label)
    if bit(v, 1) and not bit(v, 0):
        f.append("%s: isPonded without canPond" % label)
    if bit(v, 1) and br == 1.0:
        f.append("%s: a ponded node on the surcharged branch" % label)
    if br != 2.0 and (v["overflow"] != 0.0 or v["q_lost"] != 0.0):
        f.append("%s: overflow or q_lost off the flooded branch" % label)
    if v["q_lost"] not in (0.0, v["overflow"]):
        f.append("%s: q_lost is neither 0 nor the overflow" % label)
    if not close(v["head_inc"], yNew - yLast):
        f.append("%s: head_increment is not yNew - yLast" % label)
    return f


def all_semantic_findings(run):
    f = []
    for st in run["steps"]:
        for s, h in enumerate(st["routing"]):
            for k, nm in enumerate(run["traced"]):
                f += semantic_findings(view(h, k), "step %d routing %d %s" % (st["rec"], s, nm))
    return f


def clock_findings(run):
    f = []
    n_ord = {nm: i for i, nm in enumerate(run["names"])}
    for st in run["steps"]:
        recs = st["routing"]
        if st["trace_steps"] != len(recs) or st["written"] != len(recs):
            f.append("step %d: getNodeTraceSteps %s, getNodeTrace wrote %s, harness read %d"
                     % (st["rec"], st["trace_steps"], st["written"], len(recs)))
            continue
        if not recs:
            f.append("step %d: no routing record" % st["rec"])
            continue
        if not run["substep"] and len(recs) != 1:
            f.append("step %d: %d records without sub-stepping" % (st["rec"], len(recs)))
        if not close(sum(h[1] for h in recs), st["dt"], 1e-9, 1e-9):
            f.append("step %d: the records' dt sum to %.17g, not %.17g" % (st["rec"], sum(h[1] for h in recs), st["dt"]))
        if abs(recs[-1][0] - st["t"]) > 1e-6:
            f.append("step %d: last t_end %.9g, the running sum of dt is %.9g" % (st["rec"], recs[-1][0], st["t"]))
        for a, b in zip(recs, recs[1:]):
            if not b[0] > a[0]:
                f.append("step %d: t_end does not advance" % st["rec"])
        if not run["substep"] and int(recs[0][2]) != st["trials"]:
            f.append("step %d: record trials %d, swmm_getStepDiagnostics %d" % (st["rec"], int(recs[0][2]), st["trials"]))
        if any(int(h[2]) < 1 for h in recs):
            f.append("step %d: a record with no trial" % st["rec"])
        series_q = dict(zip(run["coupled"], run["rows"][st["rec"]][1]))
        for k, nm in enumerate(run["traced"]):
            for h in recs:
                qx = series_q.get(nm, 0.0)
                if view(h, k)["q_ex"] != qx:
                    f.append("step %d %s: q_exchange_applied %.17g, the series gave %.17g" % (st["rec"], nm, view(h, k)["q_ex"], qx))
            if not close(view(recs[-1], k)["yNew"], st["depth"][n_ord[nm]]):
                f.append("step %d %s: last yNew %.17g, the engine's depth %.17g"
                         % (st["rec"], nm, view(recs[-1], k)["yNew"], st["depth"][n_ord[nm]]))
    prev = None
    for st in run["steps"]:
        for h in st["routing"]:
            if prev is not None:
                for k, nm in enumerate(run["traced"]):
                    a, b = view(prev, k), view(h, k)
                    if not close(b["yOld"], a["yNew"]):
                        f.append("step %d %s: yOld %.17g does not chain from the last yNew %.17g" % (st["rec"], nm, b["yOld"], a["yNew"]))
                    if not close(b["oldVolume"], a["newVolume"]):
                        f.append("step %d %s: oldVolume does not chain from the last newVolume" % (st["rec"], nm))
            prev = h
    return f


def converged_findings(run):
    f = []
    n_ord = {nm: i for i, nm in enumerate(run["names"])}
    for st in run["steps"]:
        h = st["routing"][0]
        for k, nm in enumerate(run["traced"]):
            traced_conv = bit(view(h, k), 2)
            engine_conv = n_ord[nm] not in st["nonconv"]
            if traced_conv != engine_conv:
                f.append("step %d %s: converged bit %s, the engine's non-converged list says %s"
                         % (st["rec"], nm, traced_conv, engine_conv))
    return f


def volume_findings(run):
    f = []
    n_ord = {nm: i for i, nm in enumerate(run["names"])}
    for st in run["steps"]:
        for k, nm in enumerate(run["traced"]):
            o = n_ord[nm]
            dv, dvol, dlink, bn, bs, bf = st["vol"][o]
            vs = [view(h, k) for h in st["routing"]]
            tr = (sum(v["dV"] for v in vs), sum(v["newVolume"] - v["oldVolume"] for v in vs), sum(v["dLink"] for v in vs))
            for lab, a, b in zip(("dv", "dvol", "dlink"), tr, (dv, dvol, dlink)):
                if not close(a, b, 1e-9, 1e-9):
                    f.append("step %d %s: trace %s %.17g, node volume capture %.17g" % (st["rec"], nm, lab, a, b))
            counts = [sum(1 for v in vs if v["branch"] == c) for c in (0.0, 1.0, 2.0)]
            if counts != [bn, bs, bf]:
                f.append("step %d %s: trace branches %s, node volume capture %s" % (st["rec"], nm, counts, [bn, bs, bf]))
    return f


def file_findings(data, run):
    f = []
    n = len(run["traced"])
    nrec = sum(len(st["routing"]) for st in run["steps"])
    want = HEADER_BYTES + nrec * record_bytes(n)
    if len(data) != want:
        f.append("file is %d bytes, the layout gives %d for %d records of %d nodes" % (len(data), want, nrec, n))
    if len(data) >= HEADER_BYTES and struct.unpack_from("<4i", data, 0) != (MAGIC_DNT1, 1, 8, n):
        f.append("header %r, want %r" % (struct.unpack_from("<4i", data, 0), (MAGIC_DNT1, 1, 8, n)))
    return f


# ---------------------------------------------------------------------------
# the open-loop driver
# ---------------------------------------------------------------------------

def write_replay(path, rows, n):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<iii", MAGIC_REPLAY_V2, n, 8))
        for dt, qs in rows:
            fh.write(struct.pack("<d", dt))
            fh.write(struct.pack("<%dd" % n, *qs))


_DRV = {}


def driver_cmd(w, replay, coupled, arm, trace):
    cmd = [f3.built()["driver"], "--inp", w / "swmm" / "hydraulics.inp", "--rpt", w / "o.rpt", "--out", w / "o.out",
           "--replay", replay, "--log", w / "log.tsv", "--arm", arm, "--report-prefix", str(w / "rep") + "/",
           "--coupled-nodes", coupled]
    if trace:
        cmd += ["--node-trace", trace]
    return cmd


def driver_run(tag, rows, arm="recorded", trace=True):
    """The driver over NETWORK_INP and the plain series, with or without --node-trace. Returns its directory."""
    key = (tag, arm, trace)
    if key in _DRV:
        return _DRV[key]
    require_build()
    w = workdir("m1drv")
    (w / "swmm").mkdir()
    (w / "swmm" / "hydraulics.inp").write_text(NETWORK_INP)
    (w / "rep").mkdir()
    write_replay(w / "replay.bin", rows, 2)
    f3.write_lines(w / "coupled.txt", COUPLED)
    tr = None
    if trace:
        tr = w / "traced.txt"
        f3.write_lines(tr, TRACED)
    f3.sh(driver_cmd(w, w / "replay.bin", w / "coupled.txt", arm, tr))
    _DRV[key] = w
    return w


def rpt_body(path):
    return [ln for ln in f3.rpt_lines(path) if not ln.strip().startswith("Total elapsed time")]


# ---------------------------------------------------------------------------
# A  layout
# ---------------------------------------------------------------------------

def test_driver_file_has_the_layout_and_the_values_of_the_engine_getters():
    run = network()
    w = driver_run("plain", run["rows"])
    data = (w / "swmm_node_trace.bin").read_bytes()
    assert file_findings(data, run) == [], file_findings(data, run)
    assert (w / "swmm_node_trace.nodes").read_text().split() == TRACED
    hdr, recs = decode_dnt1(data, len(TRACED))
    assert recs is not None, "the body is not a whole number of records"
    ref = [h for st in run["steps"] for h in st["routing"]]
    assert len(recs) == len(ref) > 0
    for i, (rec, h) in enumerate(zip(recs, ref)):
        assert close(rec["t_end"], h[0]) and close(rec["dt"], h[1]) and rec["trials"] == int(h[2]) and rec["reserved"] == 0, \
            "record %d header differs from the engine's" % i
        for k, nm in enumerate(TRACED):
            want = view(h, k)
            for fld in FIELDS:
                got = rec["nodes"][k][fld]
                ok = got == want[fld] if fld in ("branch", "flags") else close(got, want[fld])
                assert ok, "record %d %s %s: driver %.17g, engine %.17g" % (i, nm, fld, got, want[fld])


# ---------------------------------------------------------------------------
# B  clock, trials, depth, exchange, chaining
# ---------------------------------------------------------------------------

def test_one_record_per_routing_step_with_clock_trials_depth_and_exchange():
    run = network()
    assert clock_findings(run) == [], clock_findings(run)


def test_substepped_steps_write_one_record_per_sub_step():
    run = network(substep=True)
    assert clock_findings(run) == [], clock_findings(run)
    assert max(len(st["routing"]) for st in run["steps"]) >= 2, "a 1.5 to 3 s step over a 1 s routing step never sub-stepped"
    assert all(len(st["routing"]) >= 2 for st in run["steps"]), "a step of 1.5 s or more ran as a single routing step"


# ---------------------------------------------------------------------------
# C  flag bits
# ---------------------------------------------------------------------------

def test_withdrawal_from_an_empty_node_is_clamp_zero_on_every_record():
    run = one_node("withdraw")
    recs = [view(h, 0) for st in run["steps"] for h in st["routing"]]
    assert len(recs) == 30
    for i, v in enumerate(recs):
        assert bit(v, 6) and v["yNew"] == 0.0 and v["yPre"] < 0 and v["branch"] == 0.0, "record %d: %r" % (i, v)
        assert bit(v, 0) and not (bit(v, 3) or bit(v, 4) or bit(v, 5) or bit(v, 7)), "record %d: flags %d" % (i, v["flags"])
        assert v["q_ex"] == -0.5
    assert all_semantic_findings(run) == []


def test_flood_then_drain_sets_the_flooded_branch_then_ponded_drop_then_clamp_zero():
    run = one_node("flood")
    recs = [view(h, 0) for st in run["steps"] for h in st["routing"]]
    assert len(recs) == 36
    first = recs[0]
    assert first["branch"] == 2.0 and first["overflow"] > 0 and bit(first, 0), "the first +1500 cfs record is not a flood: %r" % first
    # clamp_ponded_drop (bit 3) is taken by a trial that is never the last of a step, and the record carries the last
    # trial's flags, so the drain shows as the isPonded bit (bit 1) clearing after the flood records
    assert any(bit(v, 1) for v in recs[:6]), "the flooded node was never ponded: %s" % [int(v["flags"]) for v in recs]
    drop = next((i for i, v in enumerate(recs) if i >= 6 and not bit(v, 1)), None)
    assert drop is not None, "the draining node never left the ponded state: %s" % [int(v["flags"]) for v in recs]
    zero = next((i for i, v in enumerate(recs) if bit(v, 6)), None)
    assert zero is not None and zero >= drop, "no clamp_zero once the ponded state ends: %s" % [int(v["flags"]) for v in recs]
    assert all(bit(v, 6) for v in recs[zero:]), "the drained node left clamp_zero under a still-negative flow"
    assert all_semantic_findings(run) == []


def test_every_network_record_obeys_the_flag_implications_and_floods_and_clamps_somewhere():
    run = network()
    assert all_semantic_findings(run) == [], all_semantic_findings(run)[:5]
    seen = {int(v["flags"]) for st in run["steps"] for h in st["routing"] for v in (view(h, k) for k in range(len(TRACED)))}
    branches = {view(h, k)["branch"] for st in run["steps"] for h in st["routing"] for k in range(len(TRACED))}
    assert 2.0 in branches, "the +60 cfs phase never flooded a node"
    assert any(fl & 64 for fl in seen), "no clamp_zero in the drain phases"


def test_converged_bit_equals_the_engines_non_converged_list():
    run = network()
    assert converged_findings(run) == [], converged_findings(run)[:5]
    flags = {bit(view(h, k), 2) for st in run["steps"] for h in st["routing"] for k in range(len(TRACED))}
    assert flags == {True, False}, "MAX_TRIALS 2 should leave both converged and non-converged records: %s" % flags


# ---------------------------------------------------------------------------
# D  node volume capture cross-check
# ---------------------------------------------------------------------------

def test_trace_terms_sum_to_the_node_volume_capture():
    for sub in (False, True):
        run = network(substep=sub)
        assert volume_findings(run) == [], volume_findings(run)[:5]


# ---------------------------------------------------------------------------
# E  neutrality
# ---------------------------------------------------------------------------

def same_hydraulics(a, b, with_volumes):
    f = []
    if len(a["steps"]) != len(b["steps"]):
        return ["step counts %d and %d" % (len(a["steps"]), len(b["steps"]))]
    for x, y in zip(a["steps"], b["steps"]):
        for key in ("dt", "t", "trials", "nnc", "nonconv", "depth"):
            if x[key] != y[key]:
                f.append("step %d: %s differs" % (x["rec"], key))
        if with_volumes and x["vol"] != y["vol"]:
            f.append("step %d: node volume sums differ" % x["rec"])
    if a["out"].read_bytes() != b["out"].read_bytes():
        f.append(".out bytes differ")
    if rpt_body(a["rpt"]) != rpt_body(b["rpt"]):
        f.append(".rpt differs")
    return f


def test_trace_changes_no_hydraulic_value_with_the_volume_capture_on():
    assert same_hydraulics(network(trace=True, volcap=True), network(trace=False, volcap=True), True) == []


def test_trace_changes_no_hydraulic_value_with_the_volume_capture_off():
    assert same_hydraulics(network(trace=True, volcap=False), network(trace=False, volcap=False), False) == []


def test_volume_capture_is_unmoved_by_the_trace_and_the_trace_runs_without_it():
    on, off = network(trace=True, volcap=True), network(trace=True, volcap=False)
    assert same_hydraulics(on, off, False) == []
    assert clock_findings(off) == [] and all_semantic_findings(off) == []
    flat = [view(h, k) for st in off["steps"] for h in st["routing"] for k in range(len(TRACED))]
    ref = [view(h, k) for st in on["steps"] for h in st["routing"] for k in range(len(TRACED))]
    assert flat == ref, "the trace values depend on whether the node volume capture is on"


def test_driver_other_captures_are_byte_equal_with_and_without_the_trace():
    rows = network_series()
    a, b = driver_run("plain", rows, trace=True), driver_run("plain", rows, trace=False)
    skip = {"swmm_node_trace.bin", "swmm_node_trace.nodes", "log.tsv", "o.rpt", "traced.txt"}
    names_a = sorted(p.name for p in a.iterdir() if p.is_file() and p.name not in skip)
    names_b = sorted(p.name for p in b.iterdir() if p.is_file() and p.name not in skip)
    assert names_a == names_b, (names_a, names_b)
    for nm in names_a:
        if nm in ("replay.bin", "coupled.txt", "traced.txt"):
            continue
        assert (a / nm).read_bytes() == (b / nm).read_bytes(), nm + " differs with --node-trace"
    assert rpt_body(a / "o.rpt") == rpt_body(b / "o.rpt")
    assert not (b / "swmm_node_trace.bin").exists(), "a run without --node-trace wrote the trace file"


# ---------------------------------------------------------------------------
# F  refusals
# ---------------------------------------------------------------------------

def test_engine_refuses_bad_lists_leaves_the_trace_off_and_guards_its_buffer():
    run = network(probe=True)
    p = run["probes"]
    for key in ("outfall", "repeat", "out_of_range", "negative", "null_list"):
        assert p[key] != 0, "swmm_setNodeTrace accepted: " + key
    for key in ("outfall_steps", "repeat_steps", "null_steps", "zero_steps"):
        assert p[key] == -1, "a refused or empty list left the trace on: %s = %d" % (key, p[key])
    assert p["zero"] == 0
    assert p["set"] == 0 and p["steps_before"] == 0
    assert p["short"] == -1 and p["short_untouched"] == 1, "a buffer one double short was written"
    assert p["null_buffer"] == -1
    off = network(trace=False)
    assert off["probes"]["steps_before"] == -1 and off["probes"]["off_get"] == -1
    assert all(st["trace_steps"] == -1 and not st["routing"] for st in off["steps"])


def test_driver_exits_two_on_an_outfall_a_repeat_and_an_unknown_name():
    run = network()
    w = driver_run("plain", run["rows"], trace=False)
    for label, lines in (("outfall", ["J1", "O1"]), ("repeat", ["J1", "J2", "J1"]), ("unknown", ["J1", "NOPE"])):
        scratch = workdir("m1bad")
        lst = scratch / ("bad_%s.txt" % label)
        f3.write_lines(lst, lines)
        (scratch / "swmm").mkdir()
        (scratch / "swmm" / "hydraulics.inp").write_text(NETWORK_INP)
        (scratch / "rep").mkdir()
        cmd = driver_cmd(scratch, w / "replay.bin", w / "coupled.txt", "recorded", lst)
        p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.returncode == 2, "%s: driver exited %d, wanted 2\n%s" % (label, p.returncode, p.stdout[-400:])


# ---------------------------------------------------------------------------
# G  the driver's substep4 arm
# ---------------------------------------------------------------------------

def test_substep4_arm_writes_four_records_per_recorded_record():
    rows = network_series(n_rec=60)
    w = driver_run("sub4", rows, arm="substep4")
    n = len(TRACED)
    hdr, recs = decode_dnt1((w / "swmm_node_trace.bin").read_bytes(), n)
    assert hdr == (MAGIC_DNT1, 1, 8, n) and recs is not None
    assert len(recs) == 4 * len(rows), "%d records for %d recorded records" % (len(recs), len(rows))
    t = 0.0
    for i, (dt, _) in enumerate(rows):
        for s in range(4):
            r = recs[4 * i + s]
            t += dt / 4
            assert close(r["dt"], dt / 4, 1e-9, 1e-12) and abs(r["t_end"] - t) < 1e-6, "record %d.%d: dt %.9g t_end %.9g" % (i, s, r["dt"], r["t_end"])


# ---------------------------------------------------------------------------
# static: the constants the writer, the driver and the engine header share
# ---------------------------------------------------------------------------

def test_layout_constants_agree_across_the_writer_the_driver_and_the_engine_header():
    sw = (ROOT / "src" / "swmm_triton.h").read_text()
    m = re.search(r"node_trace_record_bytes\(int n\)\s*\{\s*return\s+(\d+)\s*\+\s*(\d+)\s*\*\s*\(std::size_t\)n", sw)
    assert m and (int(m.group(1)), int(m.group(2))) == (24, 152), "node_trace_record_bytes is not 24 + 152 n"
    assert re.search(r"MAGIC_SWMM_NODE_TRACE\s*=\s*0x444E5431", (ROOT / "src" / "diag_log.h").read_text())
    assert "#define MAGIC_DNT1 0x444E5431" in (HERE / "openloop" / "openloop_driver.c").read_text()
    hdr = (ROOT / "external" / "swmm" / "src" / "solver" / "include" / "swmm5.h").read_text()
    assert re.search(r"SWMM_NODE_TRACE_HEADER_VALUES\s+4\b", hdr) and re.search(r"SWMM_NODE_TRACE_NODE_VALUES\s+20\b", hdr)
    assert re.search(r"swmm_diag_node_trace", (ROOT / "src" / "config_utils.h").read_text())
    assert re.search(r"declare_node_trace\(arglist\.swmm_diag_node_trace\)", (ROOT / "src" / "triton.h").read_text())


# ---------------------------------------------------------------------------
# controls: the checkers must report what they are written to report
# ---------------------------------------------------------------------------

def test_control_clamp_zero_on_a_record_with_depth_is_reported():
    run = network()
    k = TRACED.index("J1")
    v = next(dict(view(h, k)) for s in run["steps"] for h in s["routing"]
             if view(h, k)["yNew"] > 0.05 and not bit(view(h, k), 6))
    assert semantic_findings(v, "control") == [], "the unaltered record is not clean"
    v["flags"] = float(int(v["flags"]) | 64)
    found = semantic_findings(v, "control")
    assert any("clamp_zero" in x for x in found), found


def test_control_a_file_longer_than_the_layout_is_reported():
    run = network()
    data = encode_dnt1_reference(run)
    assert file_findings(data, run) == []
    assert file_findings(data + b"\0", run), "a one-byte tail went unreported"
    assert file_findings(data[:-4], run), "a record short by one int went unreported"


def test_control_a_depth_off_by_one_part_in_a_million_is_reported():
    run = copy.deepcopy(network())
    n_k = TRACED.index("J1")
    h = run["steps"][5]["routing"][-1]
    h[HEADER_VALUES + n_k * NODE_VALUES + FIELDS.index("yNew")] *= 1 + 1e-6
    found = clock_findings(run)
    assert any("last yNew" in x for x in found), found[:3]


def test_control_an_exchange_that_is_not_the_series_is_reported():
    run = copy.deepcopy(network())
    n_k = TRACED.index("J3")
    h = run["steps"][50]["routing"][0]
    h[HEADER_VALUES + n_k * NODE_VALUES + FIELDS.index("q_ex")] += 0.5
    found = clock_findings(run)
    assert any("q_exchange_applied" in x for x in found), found[:3]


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
    print("PASS REVIEW-M1-NODE-TRACE" if not fails else "FAIL REVIEW-M1-NODE-TRACE")
    sys.exit(1 if fails else 0)
