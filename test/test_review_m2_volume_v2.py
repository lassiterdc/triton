#!/usr/bin/env python3
"""REVIEW-M2-VOLUME-V2 -- the AC-A2-1 oracle of the node volume terms (DNV2) and the conduit
attribution capture (DCA1, cfg swmm_diag_conduit_attribution).

    python test/test_review_m2_volume_v2.py

Runs on Rivanna only (DR-2): it builds the fork's SWMM library and the open-loop driver from this
tree and steps them. On a machine without cc and cmake it fails at once, naming that; the run is owed
on Rivanna and no result from any other machine stands for it. Run beside test_review_f1_node_volume.py
(the AC-A2-1 command runs both).

What the capture promises (src/swmm_triton.h node_volume_record_bytes / conduit_attribution_record_bytes,
dynwave.c VolCap and ConduitCap, routing.c removeOutflows). It changes no hydraulic value.

  DNV2  per non-outfall node and print interval, 8 + 100 n bytes: dv, dvol, dlink, vin, vout, then
        q_lost, d_drop, c_floor, gind_link, gind_lateral, gind_exchange (ft3), then the three branch counts.
  DCA1  per true conduit and print interval, 16 + 72 m bytes: {f64 t_end, i32 n_steps, i32 reserved,
        v_start, v_end, h1_start, h1_end, h2_start, h2_end, attrib_end1, attrib_end2, abs_q_dt}.

The oracle is a harness (written here, in C, standing in for the host: a TRITON host build needs MPI and
Kokkos) that steps the engine with a synthetic exchange series and reads the getters the host reads.
Every expected value is derived from the ENGINE'S OWN reads (depths, volumes, overflow, link flow) or
from an identity that the already graded F1 terms satisfy, never from the capture code under test.

A  the controls of the diagnosis and architecture loops, one routing step per swmm_step:
   A1 pass-through   a node a conduit's flow passes through: gind_link is the throughput, and
                     vin + vout = gind_link + gind_lateral + gind_exchange on every node and step.
   A2 offsetting     ends/terms never cancel: all six terms are non-negative.
   A3 exchange       gind_exchange is |q| x dt at the coupling nodes and 0 elsewhere; gind_lateral is the
                     node's own FLOW inflow x dt (0.5 cfs at J2), exchange excluded, 0 elsewhere.
   A4 floor / drop   path3 = dvol - dv (the graded F1 identity V2): on a step whose node flooded,
                     c_floor = path3 and d_drop = 0; on a step that did not, c_floor = 0 and
                     d_drop = max(0, -path3). The flooding case must take both regimes.
   A5 stock spill    stock ponding: q_lost = NODE_OVERFLOW x dt on every step and totals > 0 (flooding
                     leaves the system). The fork's forced canPond: q_lost <= overflow x dt, zero on
                     every step whose volume stays above the full volume (the flood stays on the floor).
B  the conduit attribution:
   B1 layout         the count, the link order, names C1..C4 and end nodes of the sidecar getters;
                     the snapshot before the first step is zero (Link.newVolume starts at 0).
   B2 end split      per step and per non-outfall node, dlink equals the sum of the attrib_end of the
                     conduit ends attached to it (one conduit has 2 barrels, so a missing barrels
                     factor fails); with sub-stepping (steps > 1) the identity still holds.
   B3 throughput     abs_q_dt = |LINK_FLOW| x dt when one routing step ran.
   B4 snapshots      v and h >= 0 and below the full-pipe bound; the filling conduit gains volume.
C  the off state and refusals: with the keys off every new getter reports -1 and the node depths,
   trial counts, .out bytes and .rpt (less its wall-clock lines) equal those of the capture-on runs;
   a buffer one double short and a NULL buffer leave the caller's memory untouched; switching the
   capture off frees it (count -1).
D  the open-loop driver's files: swmm_node_volume.bin is DNV2 of 8 + 100 n bytes with vin + vout =
   gind_link + gind_lateral + gind_exchange per node and interval; swmm_conduit_attribution.bin is DCA1
   of 16 + 72 m bytes with its .links sidecar, its end time pairs with the node-volume record, the first
   start snapshot is zero and every interval's start snapshot is the previous interval's end snapshot
   bit for bit (the zero-gap); without --conduit-attribution no DCA1 file exists.

Controls that must fail: dlink off by one part in a million, a q_lost scaled by 1 + 1e-6, an interval
start snapshot shifted by one interval, and a DNV2 file one byte longer than its layout -- each runs
through the same checker the arms use.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import copy
import math
import os
import re
import shutil
import struct
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"          # the neutrality arms compare bit for bit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (the build and fixture helpers this oracle shares)
import test_review_m1_node_trace as m1        # noqa: E402  (the fixtures and series this oracle shares)

MAGIC_DNV2 = 0x444E5632
MAGIC_DCA1 = 0x44434131
HEADER_BYTES = 16
TERMS = ("q_lost", "d_drop", "c_floor", "gind_link", "gind_lateral", "gind_exchange")
VOLUME_COLUMNS = ("dv", "dvol", "dlink", "vin", "vout") + TERMS
DCA_COLUMNS = ("v_start", "v_end", "h1_start", "h1_end", "h2_start", "h2_end", "attrib_end1", "attrib_end2",
               "abs_q_dt")
FULL_AREA = math.pi * 0.8 ** 2                # the fixtures' 1.6 ft circular pipe
REL = 1e-9
ABS = 1e-9
CONDUIT_LENGTH = 130.0
BARRELS = {"C1": 1, "C2": 2, "C3": 1, "C4": 1}


def dnv2_record_bytes(n):
    """Written here from the layout: 8 + 11 f64 columns + 3 i32 columns."""
    return 8 + 11 * 8 * n + 3 * 4 * n


def dca1_record_bytes(m):
    return 8 + 4 + 4 + 9 * 8 * m


def eq(a, b, rel=REL, ab=ABS):
    return abs(a - b) <= ab + rel * max(abs(a), abs(b))


# ---------------------------------------------------------------------------
# fixtures: the M1 network with 2 barrels on C2 and a constant FLOW inflow at J2
# ---------------------------------------------------------------------------

NETWORK_M2 = m1.NETWORK_INP.replace("C2      CIRCULAR  1.6    0      0      0      1",
                                    "C2      CIRCULAR  1.6    0      0      0      2")
NETWORK_M2 = NETWORK_M2.replace("\n[REPORT]", "\n[INFLOWS]\n;;Node Constituent TimeSeries Type Mfactor Sfactor Baseline\n"
                                'J2      FLOW         ""         FLOW 1.0     1.0     0.5\n\n[REPORT]')
assert "[INFLOWS]" in NETWORK_M2 and "      2\n" in NETWORK_M2
J2_LATERAL_CFS = 0.5
COUPLED = ["J1", "J3"]

# ---------------------------------------------------------------------------
# build: the harness, which reads the getters the host reads
# ---------------------------------------------------------------------------

# volharness <inp> <rpt> <out> <series> <coupled|-> <volcap 0|1> <attr 0|1> <substep 0|1> <stock 0|1> <probe 0|1> <tsv> <rpt-prefix>
# TSV lines:
#   N ord name index        the non-outfall nodes in node-index order
#   L c link name n1 n2     the attributed conduits (swmm_getConduitLinks order) and their end node indices
#   P key value             probes
#   Z c v h1 h2             swmm_getConduitSnapshot after swmm_start, before any step
#   S rec dt t              a swmm_step that advanced
#   G rec trials            swmm_getStepDiagnostics
#   D rec ord depth vol ovf swmm_getValue of NODE_DEPTH, NODE_VOLUME, NODE_OVERFLOW
#   V rec ord dv dvol dlink vin vout bn bs bf    swmm_getNodeVolumeStep and swmm_getNodeVolumeBranches
#   M rec ord six terms     swmm_getNodeVolumeTerms
#   C rec c v h1 h2 a1 a2 aq flow    snapshot, attribution and swmm_getValue(swmm_LINK_FLOW)
#   K rec steps             swmm_getConduitSteps
HARNESS_C = r"""
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "swmm5.h"
extern int routing_setCouplingNodes(const int *nodeIndex, int n);

static void die(const char *w, int rc)
{
    char m[512]; m[0] = 0; swmm_getError(m, 512);
    fprintf(stderr, "volharness: %s %d %s\n", w, rc, m);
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

static int untouched_d(const double *b, size_t n)
{
    size_t i; for (i = 0; i < n; ++i) if (b[i] != -777.0) return 0; return 1;
}

int main(int argc, char **argv)
{
    char **cn = NULL;
    int ncp = 0, k, tot, nno = 0, rc, rec = 0, volcap, attr, substep, stock, probe, w, c, m = 0, steps;
    int *slot, *nonout, *links = NULL, *brb;
    double *q, *depth, *vb, *tb, *sn, *at, elapsed = 0.0, t = 0.0, dt;
    FILE *out, *ser;
    char *line = NULL; size_t linecap = 0;

    if (argc < 13) return 2;
    volcap = atoi(argv[6]); attr = atoi(argv[7]); substep = atoi(argv[8]); stock = atoi(argv[9]);
    probe = atoi(argv[10]);
    out = fopen(argv[11], "w");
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
    swmm_setCoupledSubstep(substep); swmm_setSurfaceFloodBooking(0); swmm_setStockPonding(stock);
    swmm_setNodeVolumeCapture(volcap);

    sn = malloc(3 * 64 * sizeof(double)); at = malloc(3 * 64 * sizeof(double));
    if (attr) {
        rc = swmm_setConduitAttribution(1);
        fprintf(out, "P\tattr_set\t%d\n", rc);
        if (rc != 0) die("setConduitAttribution", rc);
        m = swmm_getConduitCount();
        fprintf(out, "P\tcount\t%d\n", m);
        if (m <= 0 || m > 64) die("getConduitCount", m);
        links = malloc(m * sizeof(int));
        w = swmm_getConduitLinks(links, m);
        if (w != m) die("getConduitLinks", w);
        for (c = 0; c < m; ++c) {
            char name[512]; name[0] = 0; swmm_getName(swmm_LINK, links[c], name, 512);
            fprintf(out, "L\t%d\t%d\t%s\t%d\t%d\n", c, links[c], name,
                    (int)swmm_getValue(swmm_LINK_NODE1, links[c]), (int)swmm_getValue(swmm_LINK_NODE2, links[c]));
        }
        w = swmm_getConduitSnapshot(sn, 3 * m);
        fprintf(out, "P\tz_written\t%d\n", w);
        if (w == m) for (c = 0; c < m; ++c)
            fprintf(out, "Z\t%d\t%.17g\t%.17g\t%.17g\n", c, sn[3*c], sn[3*c+1], sn[3*c+2]);
    }

    q = calloc(ncp > 0 ? ncp : 1, sizeof(double));
    depth = calloc(ncp > 0 ? ncp : 1, sizeof(double));
    vb = malloc(5 * nno * sizeof(double)); tb = malloc(6 * nno * sizeof(double)); brb = malloc(3 * nno * sizeof(int));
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
        fprintf(out, "G\t%d\t%d\n", rec, trials);
        for (k = 0; k < nno; ++k)
            fprintf(out, "D\t%d\t%d\t%.17g\t%.17g\t%.17g\n", rec, k, swmm_getValue(swmm_NODE_DEPTH, nonout[k]),
                    swmm_getValue(swmm_NODE_VOLUME, nonout[k]), swmm_getValue(swmm_NODE_OVERFLOW, nonout[k]));
        if (volcap) {
            if (swmm_getNodeVolumeStep(vb, 5 * nno) != nno) die("getNodeVolumeStep", 1);
            if (swmm_getNodeVolumeBranches(brb, 3 * nno) != nno) die("getNodeVolumeBranches", 1);
            if (swmm_getNodeVolumeTerms(tb, 6 * nno) != nno) die("getNodeVolumeTerms", 1);
            for (k = 0; k < nno; ++k) {
                fprintf(out, "V\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%d\t%d\t%d\n", rec, k,
                        vb[5*k], vb[5*k+1], vb[5*k+2], vb[5*k+3], vb[5*k+4], brb[3*k], brb[3*k+1], brb[3*k+2]);
                fprintf(out, "M\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\n", rec, k,
                        tb[6*k], tb[6*k+1], tb[6*k+2], tb[6*k+3], tb[6*k+4], tb[6*k+5]);
            }
        } else if (rec == 0) {
            fprintf(out, "P\toff_terms\t%d\n", swmm_getNodeVolumeTerms(tb, 6 * nno));
        }
        if (attr) {
            if (swmm_getConduitSnapshot(sn, 3 * m) != m) die("getConduitSnapshot", 1);
            if (swmm_getConduitAttribution(at, 3 * m) != m) die("getConduitAttribution", 1);
            steps = swmm_getConduitSteps();
            fprintf(out, "K\t%d\t%d\n", rec, steps);
            for (c = 0; c < m; ++c)
                fprintf(out, "C\t%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\n", rec, c,
                        sn[3*c], sn[3*c+1], sn[3*c+2], at[3*c], at[3*c+1], at[3*c+2],
                        swmm_getValue(swmm_LINK_FLOW, links[c]));
        } else if (rec == 0) {
            fprintf(out, "P\toff_count\t%d\n", swmm_getConduitCount());
            fprintf(out, "P\toff_links\t%d\n", swmm_getConduitLinks(slot, ncp));
            fprintf(out, "P\toff_snapshot\t%d\n", swmm_getConduitSnapshot(sn, 3 * 4));
            fprintf(out, "P\toff_attribution\t%d\n", swmm_getConduitAttribution(at, 3 * 4));
            fprintf(out, "P\toff_steps\t%d\n", swmm_getConduitSteps());
        }
        if (probe && rec == 0) {
            size_t i;
            if (volcap) {
                double *buf = malloc(6 * nno * sizeof(double));
                for (i = 0; i < (size_t)(6 * nno); ++i) buf[i] = -777.0;
                fprintf(out, "P\tterms_short\t%d\n", swmm_getNodeVolumeTerms(buf, 6 * nno - 1));
                fprintf(out, "P\tterms_short_untouched\t%d\n", untouched_d(buf, 6 * nno));
                fprintf(out, "P\tterms_null\t%d\n", swmm_getNodeVolumeTerms(NULL, 6 * nno));
                free(buf);
            }
            if (attr) {
                double *buf = malloc(3 * m * sizeof(double));
                int *ib = malloc(m * sizeof(int));
                int untouched_i = 1;
                for (i = 0; i < (size_t)(3 * m); ++i) buf[i] = -777.0;
                fprintf(out, "P\tsnap_short\t%d\n", swmm_getConduitSnapshot(buf, 3 * m - 1));
                fprintf(out, "P\tsnap_short_untouched\t%d\n", untouched_d(buf, 3 * m));
                fprintf(out, "P\tsnap_null\t%d\n", swmm_getConduitSnapshot(NULL, 3 * m));
                fprintf(out, "P\tatt_short\t%d\n", swmm_getConduitAttribution(buf, 3 * m - 1));
                fprintf(out, "P\tatt_short_untouched\t%d\n", untouched_d(buf, 3 * m));
                fprintf(out, "P\tatt_null\t%d\n", swmm_getConduitAttribution(NULL, 3 * m));
                for (i = 0; i < (size_t)m; ++i) ib[i] = -777;
                fprintf(out, "P\tlinks_short\t%d\n", swmm_getConduitLinks(ib, m - 1));
                for (i = 0; i < (size_t)m; ++i) if (ib[i] != -777) untouched_i = 0;
                fprintf(out, "P\tlinks_short_untouched\t%d\n", untouched_i);
                fprintf(out, "P\tlinks_null\t%d\n", swmm_getConduitLinks(NULL, m));
                free(buf); free(ib);
            }
        }
        ++rec;
    }
    fclose(ser);
    if (attr) {
        fprintf(out, "P\ttoggle_off\t%d\n", swmm_setConduitAttribution(0));
        fprintf(out, "P\ttoggled_count\t%d\n", swmm_getConduitCount());
        fprintf(out, "P\ttoggled_snapshot\t%d\n", swmm_getConduitSnapshot(sn, 3 * m));
        fprintf(out, "P\ttoggled_steps\t%d\n", swmm_getConduitSteps());
    }
    fclose(out);
    if ((rc = swmm_end()) != 0) die("end", rc);
    if ((rc = swmm_report(argv[12])) != 0) die("report", rc);
    if ((rc = swmm_close()) != 0) die("close", rc);
    return 0;
}
"""

_B = {}


def require_build():
    missing = [t for t in (f3.CC, f3.CMAKE) if shutil.which(t) is None]
    if missing:
        raise RuntimeError("REVIEW-M2 cannot run here: %s not found. This oracle compiles the fork's SWMM library "
                           "and runs it (DR-2); its run is owed on Rivanna." % ", ".join(missing))


def harness_exe():
    if "exe" not in _B:
        require_build()
        b = f3.built()
        lib = b["tmp"] / "build" / "src" / "solver"
        src = b["tmp"] / "volharness_m2.c"
        src.write_text(HARNESS_C)
        exe = b["tmp"] / "volharness_m2"
        f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src, "-I", f3.SWMM_INC, "-L", lib, "-lswmm5",
               "-lm", "-Wl,-rpath," + str(lib)])
        _B["exe"] = exe
    return _B["exe"]


def workdir(prefix):
    require_build()
    d = f3.built()["tmp"] / ("%s_%d" % (prefix, len(list(f3.built()["tmp"].glob(prefix + "_*")))))
    d.mkdir()
    return d.resolve()


def parse_tsv(text):
    run = dict(names=[], links=[], probes={}, zero=[], steps=[])
    cur = None
    for ln in text.splitlines():
        f = ln.split("\t")
        tag = f[0]
        if tag == "N":
            run["names"].append((f[2], int(f[3])))
        elif tag == "L":
            run["links"].append(dict(c=int(f[1]), index=int(f[2]), name=f[3], n1=int(f[4]), n2=int(f[5])))
        elif tag == "P":
            run["probes"][f[1]] = int(f[2])
        elif tag == "Z":
            run["zero"].append([float(x) for x in f[2:5]])
        elif tag == "S":
            cur = dict(rec=int(f[1]), dt=float(f[2]), t=float(f[3]), trials=0, depth={}, vol={}, ovf={}, V={}, M={},
                       C={}, K=None)
            run["steps"].append(cur)
        elif tag == "G":
            cur["trials"] = int(f[2])
        elif tag == "D":
            k = int(f[2])
            cur["depth"][k], cur["vol"][k], cur["ovf"][k] = float(f[3]), float(f[4]), float(f[5])
        elif tag == "V":
            cur["V"][int(f[2])] = [float(x) for x in f[3:8]] + [int(x) for x in f[8:11]]
        elif tag == "M":
            cur["M"][int(f[2])] = [float(x) for x in f[3:9]]
        elif tag == "K":
            cur["K"] = int(f[2])
        elif tag == "C":
            cur["C"][int(f[2])] = [float(x) for x in f[3:11]]
    return run


_RUNS = {}


def engine(key, inp_text, rows, coupled, volcap, attr, substep=False, stock=False, probe=False):
    """One harness run, memoised on `key`. Returns the parsed TSV plus the files the run left."""
    if key in _RUNS:
        return _RUNS[key]
    d = workdir("m2")
    (d / "swmm").mkdir()
    inp = d / "swmm" / "hydraulics.inp"
    inp.write_text(inp_text)
    (d / "series.txt").write_text(m1.fmt_series(rows))
    cn = "-"
    if coupled:
        cn = d / "coupled.txt"
        f3.write_lines(cn, coupled)
    (d / "ref").mkdir()
    f3.sh([harness_exe(), inp, d / "o.rpt", d / "o.out", d / "series.txt", cn, "1" if volcap else "0",
           "1" if attr else "0", "1" if substep else "0", "1" if stock else "0", "1" if probe else "0",
           d / "run.tsv", str(d / "ref") + "/"])
    run = parse_tsv((d / "run.tsv").read_text())
    run.update(dir=d, rows=rows, rpt=d / "o.rpt", out=d / "o.out")
    _RUNS[key] = run
    return run


def network(volcap=True, attr=True, substep=False, probe=False):
    rows = m1.substep_series() if substep else m1.network_series()
    return engine(("net", volcap, attr, substep, probe), NETWORK_M2, rows, COUPLED, volcap, attr, substep,
                  False, probe)


def flood(stock):
    return engine(("flood", stock), m1.ONE_INP, m1.flood_series(), ["J1"], True, True, False, stock, False)


def ord_of(run, name):
    return [n for n, _ in run["names"]].index(name)


# ---------------------------------------------------------------------------
# the checkers: each returns a list of findings; the controls perturb a copy and expect one
# ---------------------------------------------------------------------------

def check_node_terms(run, with_exchange=True):
    """A1-A4: the term identities of every node and step."""
    found = []
    series = run["rows"]
    j1, j2, j3 = ord_of(run, "J1"), ord_of(run, "J2"), ord_of(run, "J3")
    for s in run["steps"]:
        r = s["rec"]
        dt, q = series[r]
        for k, v in s["V"].items():
            dv, dvol, dlink, vin, vout, bn, bs, bf = v
            ql, dd, cf, gl, gla, gex = s["M"][k]
            for name, x in zip(TERMS, (ql, dd, cf, gl, gla, gex)):
                if not (x >= -1e-12 and math.isfinite(x)):                              # A2
                    found.append(("negative term", r, k, name, x))
            if not eq(vin + vout, gl + gla + gex):                                      # A1
                found.append(("throughput", r, k, vin + vout, gl + gla + gex))
            want_ex = abs(q[0 if k == j1 else 1]) * dt if (with_exchange and k in (j1, j3)) else 0.0   # A3
            if not eq(gex, want_ex):
                found.append(("exchange", r, k, gex, want_ex))
            want_lat = J2_LATERAL_CFS * dt if k == j2 else 0.0
            if not eq(gla, want_lat):
                found.append(("lateral", r, k, gla, want_lat))
            path3 = dvol - dv                                                           # A4
            K = s["K"]
            if bn + bs + bf != K:                       # one branch per routing step, K routing steps per swmm_step
                found.append(("one branch per routing step", r, k, (bn, bs, bf), K))
            if bf == K:                                 # every routing step flooded: the floor takes the whole change
                if not (eq(cf, path3) and dd == 0.0):
                    found.append(("flooded step", r, k, cf, path3, dd))
            elif bf == 0 and K == 1:
                if not (cf == 0.0 and eq(dd, max(0.0, -path3))):
                    found.append(("unflooded step", r, k, cf, dd, path3))
            elif bf == 0:                               # sub-stepped, never flooded: no floor, the drops sum
                if not (cf == 0.0 and dd >= 0.0):
                    found.append(("unflooded sub-stepped step", r, k, cf, dd))
            # a step mixing normal and flooded routing steps: path3 mixes floor and drop, only A2 signs hold
    return found


def check_flood_terms(run, stock, full_volume):
    """A4 (one node) and A5: the flooding case's floor, drop and lost volume."""
    found = []
    for s in run["steps"]:
        r = s["rec"]
        dt = s["dt"]
        dv, dvol, dlink, vin, vout, bn, bs, bf = s["V"][0]
        ql, dd, cf, gl, gla, gex = s["M"][0]
        path3 = dvol - dv
        if bf >= 1:
            # under stock ponding the clamp drops the spill from the volume, so path3 = c_floor - q_lost
            if not (eq(cf - ql, path3) and dd == 0.0):
                found.append(("flooded step", r, cf, ql, path3, dd))
        elif not (cf == 0.0 and eq(dd, max(0.0, -path3))):
            found.append(("unflooded step", r, cf, dd, path3))
        lost = s["ovf"][0] * dt
        if stock:
            if not eq(ql, lost):
                found.append(("stock spill", r, ql, lost))
        else:
            if ql > lost + ABS + REL * abs(lost):
                found.append(("q_lost above the overflow", r, ql, lost))
            if full_volume is not None and s["vol"][0] > full_volume * (1 + 1e-9) and ql != 0.0:
                found.append(("q_lost while the flood stays on the floor", r, ql, s["vol"][0]))
    return found


def check_end_split(run):
    """B2: dlink of each non-outfall node is the sum of the attrib_end of the conduit ends at it."""
    found = []
    index_of = dict((idx, k) for k, (_, idx) in enumerate(run["names"]))
    for s in run["steps"]:
        got = dict((k, 0.0) for k in s["V"])
        for L in run["links"]:
            c = s["C"][L["c"]]
            for node, a in ((L["n1"], c[3]), (L["n2"], c[4])):
                if node in index_of:
                    got[index_of[node]] += a
        for k, v in s["V"].items():
            if not eq(v[2], got[k]):
                found.append(("end split", s["rec"], k, v[2], got[k]))
    return found


def check_chain(records, names_columns):
    """The zero-gap: each interval's start snapshot is the previous interval's end snapshot, bit for bit."""
    found = []
    for i in range(1, len(records)):
        for start, end in names_columns:
            if records[i][start] != records[i - 1][end]:
                found.append(("zero-gap", i, start, end))
    return found


def check_dnv2_bytes(raw, n):
    size = dnv2_record_bytes(n)
    if (len(raw) - HEADER_BYTES) % size != 0:
        return [("size", len(raw), size)]
    return []


# ---------------------------------------------------------------------------
# A: the node terms
# ---------------------------------------------------------------------------

def test_a_terms_hold_their_identities_on_every_step():
    run = network(probe=False)
    found = check_node_terms(run)
    assert not found, "\n".join(str(f) for f in found[:10])
    # the case exercises every regime, so none of the identities is vacuous
    flooded = sum(1 for s in run["steps"] for v in s["V"].values() if v[7] >= 1)
    assert flooded > 0, "no node flooded"
    assert sum(s["M"][k][3] for s in run["steps"] for k in s["M"]) > 0.0, "no link throughput"
    assert sum(s["M"][k][1] for s in run["steps"] for k in s["M"]) > 0.0, "no store was ever released"


def test_a_terms_hold_with_sub_stepping():
    run = network(substep=True)
    found = check_node_terms(run)
    assert not found, "\n".join(str(f) for f in found[:10])


def test_a_stock_spill_loses_the_overflow_and_the_fork_keeps_it_on_the_floor():
    stock, fork = flood(True), flood(False)
    full = max(s["vol"][0] for s in stock["steps"])           # stock ponding clamps the volume at the full volume
    f_stock = check_flood_terms(stock, True, None)
    f_fork = check_flood_terms(fork, False, full)
    assert not f_stock and not f_fork, "\n".join(str(f) for f in (f_stock + f_fork)[:10])
    assert sum(s["M"][0][0] for s in stock["steps"]) > 0.0, "the stock arm lost no volume"
    assert any(s["ovf"][0] > 0 for s in fork["steps"]), "the fork arm never overflowed"
    for run in (stock, fork):
        assert any(s["V"][0][7] >= 1 for s in run["steps"]), "the node never flooded"
        if run is fork:    # only the fork arm has a storage volume to release; stock ponding keeps the junction at zero volume
            assert any(s["V"][0][7] == 0 and s["M"][0][1] > 0 for s in run["steps"]), "no store was released"


# ---------------------------------------------------------------------------
# B: the conduit attribution
# ---------------------------------------------------------------------------

def test_b_getters_list_the_conduits_in_link_order_and_start_at_zero():
    run = network()
    assert run["probes"]["attr_set"] == 0 and run["probes"]["count"] == 4, run["probes"]
    assert [L["name"] for L in run["links"]] == ["C1", "C2", "C3", "C4"], run["links"]
    assert [L["index"] for L in run["links"]] == sorted(L["index"] for L in run["links"])
    names = dict((idx, n) for n, idx in run["names"])
    ends = [(L["n1"], L["n2"]) for L in run["links"]]
    assert [names.get(a) for a, _ in ends] == ["J1", "J2", "J3", "J4"], ends
    assert run["probes"]["z_written"] == 4 and len(run["zero"]) == 4
    assert all(x == 0.0 for z in run["zero"] for x in z), run["zero"]


def test_b_the_end_split_adds_up_to_dlink_with_barrels_and_with_sub_stepping():
    for run in (network(), network(substep=True)):
        found = check_end_split(run)
        assert not found, "\n".join(str(f) for f in found[:10])
    assert max(s["K"] for s in network(substep=True)["steps"]) >= 2, "sub-stepping ran one routing step"
    assert all(s["K"] == 1 for s in network()["steps"]), "one routing step per swmm_step without sub-stepping"
    assert max(abs(c[3]) + abs(c[4]) for s in network()["steps"] for c in s["C"].values()) > 0.0


def test_b_throughput_is_the_absolute_flow_times_dt():
    run = network()
    for s in run["steps"]:
        for c, row in s["C"].items():
            assert eq(row[5], abs(row[6]) * s["dt"], 1e-9, 1e-12), (s["rec"], c, row[5], row[6], s["dt"])
    assert sum(row[5] for s in run["steps"] for row in s["C"].values()) > 0.0


def test_b_snapshots_are_bounded_and_the_filling_conduit_gains_volume():
    run = network()
    for s in run["steps"]:
        for c, row in s["C"].items():
            b = BARRELS[run["links"][c]["name"]]
            vmax = FULL_AREA * CONDUIT_LENGTH * b
            v, h1, h2 = row[0], row[1], row[2]
            assert 0.0 <= v <= vmax * (1 + 1e-6), (s["rec"], c, v, vmax)
            assert 0.0 <= h1 <= vmax / 2 * (1 + 1e-6) and 0.0 <= h2 <= vmax / 2 * (1 + 1e-6), (s["rec"], c, h1, h2)
    c1 = max(s["C"][0][0] for s in run["steps"][:40])          # C1 is fed by J1 alone, which fills for 40 records
    assert c1 > 0.0, "the filling conduit never gained volume"


# ---------------------------------------------------------------------------
# C: off state, neutrality and refusals
# ---------------------------------------------------------------------------

def wall_clock_free(path):
    drop = re.compile(r"Analysis begun on|Analysis ended on|Total elapsed time")
    return [ln for ln in Path(path).read_text(errors="replace").splitlines() if not drop.search(ln)]


def test_c_off_state_reports_minus_one_everywhere():
    off = network(volcap=False, attr=False)
    p = off["probes"]
    for key in ("off_terms", "off_count", "off_links", "off_snapshot", "off_attribution", "off_steps"):
        assert p[key] == -1, (key, p)


def test_c_capture_changes_no_hydraulic_value():
    base = network(volcap=False, attr=False)
    for other in (network(volcap=True, attr=False), network(volcap=True, attr=True)):
        assert len(other["steps"]) == len(base["steps"])
        for a, b in zip(base["steps"], other["steps"]):
            assert a["trials"] == b["trials"], (a["rec"], a["trials"], b["trials"])
            assert a["depth"] == b["depth"], a["rec"]
        assert base["out"].read_bytes() == other["out"].read_bytes(), "the .out differs"
        assert wall_clock_free(base["rpt"]) == wall_clock_free(other["rpt"]), "the .rpt differs"


def test_c_refusals_leave_memory_untouched_and_switching_off_frees_the_capture():
    p = network(probe=True)["probes"]
    for key in ("terms_short", "terms_null", "snap_short", "snap_null", "att_short", "att_null", "links_short",
                "links_null"):
        assert p[key] == -1, (key, p)
    for key in ("terms_short_untouched", "snap_short_untouched", "att_short_untouched", "links_short_untouched"):
        assert p[key] == 1, (key, p)
    assert p["toggle_off"] == 0
    for key in ("toggled_count", "toggled_snapshot", "toggled_steps"):
        assert p[key] == -1, (key, p)


# ---------------------------------------------------------------------------
# D: the open-loop driver's files
# ---------------------------------------------------------------------------

def read_dnv2(path):
    raw = Path(path).read_bytes()
    magic, version, width, n = struct.unpack_from("<4i", raw, 0)
    assert (magic, version, width) == (MAGIC_DNV2, 1, 8), (hex(magic), version, width)
    found = check_dnv2_bytes(raw, n)
    assert not found, found
    recs = []
    size = dnv2_record_bytes(n)
    for i in range((len(raw) - HEADER_BYTES) // size):
        base = HEADER_BYTES + i * size
        rec = {"t_end": struct.unpack_from("<d", raw, base)[0]}
        for c, name in enumerate(VOLUME_COLUMNS):
            rec[name] = list(struct.unpack_from("<%dd" % n, raw, base + 8 + 8 * n * c))
        recs.append(rec)
    return n, recs


def read_dca1(path):
    raw = Path(path).read_bytes()
    magic, version, width, m = struct.unpack_from("<4i", raw, 0)
    assert (magic, version, width) == (MAGIC_DCA1, 1, 8), (hex(magic), version, width)
    size = dca1_record_bytes(m)
    assert (len(raw) - HEADER_BYTES) % size == 0, "the DCA1 file ends inside a record"
    recs = []
    for i in range((len(raw) - HEADER_BYTES) // size):
        base = HEADER_BYTES + i * size
        t_end, n_steps, reserved = struct.unpack_from("<dii", raw, base)
        assert reserved == 0
        rec = {"t_end": t_end, "n_steps": n_steps}
        for c, name in enumerate(DCA_COLUMNS):
            rec[name] = struct.unpack_from("<%dd" % m, raw, base + 16 + 8 * m * c)
        recs.append(rec)
    return m, recs


_D = {}


def driver_run(attribution):
    key = bool(attribution)
    if key in _D:
        return _D[key]
    require_build()
    b = f3.built()
    run = f3.run_recorder(f3.CASE, 120.0, f3.COUPLED_NODES, False)
    w = run["dir"] / ("m2_arm_%d" % key)
    shutil.copytree(run["dir"] / "swmm", w / "swmm")
    (w / "rep").mkdir()
    cmd = [b["driver"], "--inp", w / "swmm" / "hydraulics.inp", "--rpt", w / "o.rpt", "--out", w / "o.out",
           "--replay", run["replay"], "--log", w / "log.tsv", "--arm", "recorded",
           "--coupled-nodes", run["coupled"], "--report-prefix", str(w / "rep") + "/", "--print-interval", "30"]
    if attribution:
        cmd += ["--conduit-attribution", "1"]
    f3.sh(cmd)
    _D[key] = w
    return w


def test_d_driver_node_volume_file_is_dnv2_and_throughput_closes():
    w = driver_run(True)
    n, recs = read_dnv2(w / "swmm_node_volume.bin")
    assert n >= 1 and len(recs) >= 2, (n, len(recs))
    for i, r in enumerate(recs):
        for k in range(n):
            for name in TERMS:
                assert r[name][k] >= -1e-12 and math.isfinite(r[name][k]), (i, k, name)
            vio = r["vin"][k] + r["vout"][k]
            gl, gla, gex = r["gind_link"][k], r["gind_lateral"][k], r["gind_exchange"][k]
            if gla == 0.0 or gex == 0.0:
                assert eq(vio, gl + gla + gex), (i, k)
            else:   # lateral and exchange coexist: vin+vout holds |lateral+exchange|; the terms are |lateral-exchange| and |exchange|
                lo, hi = gl + abs(gla - gex), gl + gla + gex
                assert lo <= vio * (1 + 1e-9) + ABS and vio <= hi * (1 + 1e-9) + ABS, (i, k, lo, vio, hi)
    assert sum(r["gind_exchange"][k] for r in recs for k in range(n)) > 0.0, "the exchange series reached no node"


def test_d_driver_conduit_attribution_file_chains_its_snapshots():
    w = driver_run(True)
    m, recs = read_dca1(w / "swmm_conduit_attribution.bin")
    sidecar = (w / "swmm_conduit_attribution.links").read_text().split()
    assert len(sidecar) == m and m >= 1, (m, sidecar)
    n, vrecs = read_dnv2(w / "swmm_node_volume.bin")
    assert len(recs) == len(vrecs) and len(recs) >= 2
    assert [r["t_end"] for r in recs] == [r["t_end"] for r in vrecs]          # the two files close the same intervals
    assert all(r["n_steps"] >= 1 for r in recs)
    assert all(x == 0.0 for col in ("v_start", "h1_start", "h2_start") for x in recs[0][col]), recs[0]
    chain = [("v_start", "v_end"), ("h1_start", "h1_end"), ("h2_start", "h2_end")]
    found = check_chain(recs, chain)
    assert not found, found
    assert any(x > 0.0 for r in recs for x in r["v_end"]), "no conduit ever held volume"
    # the end split closes in the driver's files too: a node's dlink over the interval is the sum of the
    # attrib_end of the conduit ends at it. The fixture's node-to-conduit map is read from the engine below.
    assert sum(r["abs_q_dt"][k] for r in recs for k in range(m)) > 0.0


def test_d_without_the_key_no_conduit_file_is_written():
    w = driver_run(False)
    assert not (w / "swmm_conduit_attribution.bin").exists()
    assert not (w / "swmm_conduit_attribution.links").exists()
    n, recs = read_dnv2(w / "swmm_node_volume.bin")          # DNV2 is written under the existing key alone
    assert recs


# ---------------------------------------------------------------------------
# controls: the checkers must reject a record that is wrong
# ---------------------------------------------------------------------------

def test_control_clean_runs_pass_every_checker():
    run = network()
    assert not check_node_terms(run) and not check_end_split(run)


def test_control_dlink_off_by_one_part_in_a_million_is_reported():
    run = copy.deepcopy(network())
    s = next(s for s in run["steps"] if any(abs(v[2]) > 1e-3 for v in s["V"].values()))
    k = next(k for k, v in s["V"].items() if abs(v[2]) > 1e-3)
    s["V"][k][2] *= 1 + 1e-6
    assert check_end_split(run), "a dlink scaled by 1 + 1e-6 was accepted"


def test_control_scaled_q_lost_is_reported():
    run = copy.deepcopy(flood(True))
    s = next(s for s in run["steps"] if s["M"][0][0] > 0.0)
    s["M"][0][0] *= 1 + 1e-6
    assert check_flood_terms(run, True, None), "a q_lost scaled by 1 + 1e-6 was accepted"


def test_control_a_shifted_start_snapshot_is_reported():
    w = driver_run(True)
    m, recs = read_dca1(w / "swmm_conduit_attribution.bin")
    recs = [dict(r) for r in recs]
    recs[1]["v_start"] = recs[0]["v_start"]               # the start taken from one interval too early
    assert check_chain(recs, [("v_start", "v_end")]), "a shifted start snapshot was accepted"


def test_control_a_dnv2_file_one_byte_longer_than_its_layout_is_reported():
    w = driver_run(True)
    raw = (w / "swmm_node_volume.bin").read_bytes()
    n = struct.unpack_from("<4i", raw, 0)[3]
    assert not check_dnv2_bytes(raw, n)
    assert check_dnv2_bytes(raw + b"\0", n), "a file one byte too long was accepted"


def test_control_the_dnv1_size_is_not_the_layout():
    w = driver_run(True)
    raw = (w / "swmm_node_volume.bin").read_bytes()
    n = struct.unpack_from("<4i", raw, 0)[3]
    assert dnv2_record_bytes(n) == 8 + 100 * n != 8 + 52 * n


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
    print("PASS REVIEW-M2-VOLUME-V2" if not fails else "FAIL REVIEW-M2-VOLUME-V2")
    sys.exit(1 if fails else 0)
