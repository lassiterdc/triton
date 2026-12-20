#!/usr/bin/env python3
"""REVIEW-F5-OPENLOOP-CAPTURE -- the AC-F5-1 oracle of the open-loop driver's capture files.

    python test/test_review_f5_openloop_capture.py

The driver (test/openloop/openloop_driver.c) calls swmm_setNodeVolumeCapture(1), reads the capture
getters after every swmm_step and writes, beside its --out file, the four files the toolkit's
pair reducer loads: swmm_step_diag.bin, swmm_node_diag.nodes, swmm_node_volume.bin and
swmm_node_volume.nodes, in the layouts the coupled solver writes.

"The coupled run's own files" are produced by a harness in this file that stands in for the host:
it steps the engine with a synthetic exchange (and, on the driven fixture, stage) series, reads
the same getters the host's capture_step_diag and capture_node_volume_step read, and writes the
raw per-step values to a TSV. The reference files are then built in Python from that TSV by the
coupled solver's rules, which this file states itself: a step record per recorded record stamped
with its end time; a node-volume record per print interval, every term summed over the interval's
steps, stamped with the end time of the record that closes it. A TRITON host build needs MPI and
Kokkos, which this test does not have. Neither the reference builder nor the two decoders below
share code with the driver; the decoders are written from the layouts of src/swmm_triton.h, not
from the driver.

A  the recorded arm. Against the reference, record by record: same step-record count, end time,
   trials, non-converged count and non-converged node NAMES (each ordinal resolved through its own
   file's sidecar, never compared as a raw ordinal); same node-volume interval end times and, per
   node per interval, every term within 1e-9 relative. The two sidecars equal each other and the
   engine's non-outfall node order. Run on test/coupled_case (flooding at J1; the end time is the
   running sum of dt) and test/coupled_case_driven_outfall (the end time is the stage file's stamp).

B  the substep4 arm. One DSP2 step record per recorded record (not one per sub-step), n_substeps
   4, with the recorded records' end times; its node-volume records keep the recorded intervals'
   end times, and each node takes exactly one branch in each of the four steps of every record.

C  the interval rule. Without --print-interval every record closes its own interval; with it the
   intervals close at the print instants, and a partial interval at the end of the series is
   written once.

Controls that must fail: a node-volume record shifted by one interval; one node's ordinal moved to
another record; the driver's sidecar with two node names swapped while the ordinals stay the same.
Each runs through the same comparison the arms use.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import copy
import math
import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (the harness helpers this oracle shares)

PRINT_INTERVAL = 2.0
SECONDS_PLAIN = 599.6        # the series ends 1.75 s into an interval: a partial tail interval of three records
SECONDS_DRIVEN = 299.6
SIGNAL = "trials8"           # the plain case with MAX_TRIALS 8: the non-converged set varies by record
REL = 1e-9
ABS = 1e-12

MAGIC_DSP1 = 0x44535031
MAGIC_DSP2 = 0x44535032
MAGIC_DNV2 = 0x444E5632

# The harness standing in for the host. After every swmm_step it reads the getters the host reads
# and writes them, unprocessed, to a TSV:
#   S rec dt trials nnc p3pos p3neg linkvol nsub nnonconvsub clock ordinals(comma list)
#   V rec k dv dvol dlink vin vout q_lost d_drop c_floor gind_link gind_lateral gind_exchange n_normal n_surcharged n_flooded
#   recorder <inp> <rpt> <out> <replay> <coupled-nodes|-> <stage|-> <stage-nodes|-> <seconds>
#            <rpt-prefix> <names-out> <raw-out>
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
    int n, nd = 0, k, tot, cnt = 0, *slot, *dn = NULL, rc, nno = 0, j;
    double *q, *depth, *st = NULL, t = 0, elapsed = 0, seconds, dt, *vb, *tb;
    int *ord, *brb;
    int32_t hdr[3], shdr[4];
    FILE *fr, *fs = NULL, *raw, *nm;
    long rec = 0;
    if (argc < 12) return 2;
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
    swmm_setNodeVolumeCapture(1);
    nno = swmm_getNonOutfallNodeCount();
    vb = malloc(5 * nno * sizeof(double)); tb = malloc(6 * nno * sizeof(double)); brb = malloc(3 * nno * sizeof(int)); ord = malloc(nno * sizeof(int));
    nm = fopen(argv[10], "w");
    for (k = 0; k < tot; ++k) if ((int)swmm_getValue(swmm_NODE_TYPE, k) != swmm_OUTFALL) {
        char name[512]; name[0] = 0; swmm_getName(swmm_NODE, k, name, 512); fprintf(nm, "%s\n", name); }
    fclose(nm);
    raw = fopen(argv[11], "w");
    if (strcmp(argv[6], "-")) {
        nd = names(argv[7], &sn); dn = malloc(nd * sizeof(int)); st = malloc(nd * sizeof(double));
        for (k = 0; k < nd; ++k) dn[k] = swmm_getIndex(swmm_NODE, sn[k]);
        fs = fopen(argv[6], "wb"); shdr[0] = 0x444F5331; shdr[1] = 1; shdr[2] = 8; shdr[3] = nd;
        fwrite(shdr, 4, 4, fs);
    }
    fr = fopen(argv[4], "wb"); hdr[0] = 0x53574D32; hdr[1] = n; hdr[2] = 8; fwrite(hdr, 4, 3, fr);
    q = malloc(n * sizeof(double)); depth = malloc(n * sizeof(double));
    while (t < seconds) {
        int trials = 0, nnc = 0, ns = 0, nns = 0, g;
        double pp = 0, pn = 0, lv = 0, clk = 0;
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
        swmm_getStepDiagnostics(&trials, &nnc, &pp, &pn, &lv);
        g = swmm_getNonConvergedNodes(ord, nno); if (g < 0) g = 0;
        swmm_getSubstepDiagnostics(&ns, &nns, &clk);
        fprintf(raw, "S\t%ld\t%.17g\t%d\t%d\t%.17g\t%.17g\t%.17g\t%d\t%d\t%.17g\t", rec, dt, trials, nnc, pp, pn, lv, ns, nns, clk);
        for (j = 0; j < g; ++j) fprintf(raw, j ? ",%d" : "%d", ord[j]);
        fprintf(raw, "\n");
        if (swmm_getNodeVolumeStep(vb, 5 * nno) < 0) memset(vb, 0, 5 * nno * sizeof(double));
        if (swmm_getNodeVolumeTerms(tb, 6 * nno) < 0) memset(tb, 0, 6 * nno * sizeof(double));
        if (swmm_getNodeVolumeBranches(brb, 3 * nno) < 0) memset(brb, 0, 3 * nno * sizeof(int));
        for (k = 0; k < nno; ++k)
            fprintf(raw, "V\t%ld\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%d\t%d\t%d\n", rec, k,
                    vb[5*k], vb[5*k+1], vb[5*k+2], vb[5*k+3], vb[5*k+4],
                    tb[6*k], tb[6*k+1], tb[6*k+2], tb[6*k+3], tb[6*k+4], tb[6*k+5],
                    brb[3*k], brb[3*k+1], brb[3*k+2]);
        t += dt;
        fwrite(&dt, 8, 1, fr); fwrite(q, 8, n, fr);
        if (fs) {
            double zq[8] = {0};
            fwrite(&t, 8, 1, fs); fwrite(&dt, 8, 1, fs); fwrite(st, 8, nd, fs);
            fwrite(zq, 8, nd, fs); fwrite(zq, 8, nd, fs);
        }
        ++rec;
    }
    fclose(fr); if (fs) fclose(fs); fclose(raw);
    if ((rc = swmm_end()) != 0) die("end", rc);
    if ((rc = swmm_report(argv[9])) != 0) die("report", rc);
    if ((rc = swmm_close()) != 0) die("close", rc);
    return 0;
}
"""

VOL_COLUMNS = ("dv", "dvol", "dlink", "vin", "vout", "q_lost", "d_drop", "c_floor",
               "gind_link", "gind_lateral", "gind_exchange")
VOL_TERMS = VOL_COLUMNS + ("n_normal", "n_surch", "n_flood")


# ---------------------------------------------------------------------------
# build and run
# ---------------------------------------------------------------------------

_B = {}


def recorder_exe():
    if "exe" not in _B:
        b = f3.built()
        lib = b["tmp"] / "build" / "src" / "solver"
        src = b["tmp"] / "recorder_f5.c"
        src.write_text(RECORDER_C)
        exe = b["tmp"] / "recorder_f5"
        f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src, "-I", f3.SWMM_INC, "-L", lib, "-lswmm5",
               "-lm", "-Wl,-rpath," + str(lib)])
        _B["exe"] = exe
    return _B["exe"]


_RUNS = {}


def recorded(kind):
    """The harness run: the case's files, the engine's non-outfall names, the raw step values."""
    if kind in _RUNS:
        return _RUNS[kind]
    driven = kind == "driven"
    case = f3.CASE_DRIVEN if driven else f3.CASE
    seconds = SECONDS_DRIVEN if driven else SECONDS_PLAIN
    b = f3.built()
    d, inp = f3.case_dir(case)
    if kind.startswith("trials"):
        # the fixture's own MAX_TRIALS 1 makes every node non-converged at every step; a larger
        # limit, in this copy only, lets the non-converged set vary from record to record
        text = (d / "swmm" / "hydraulics.inp").read_text()
        assert "MAX_TRIALS           1\n" in text
        (d / "swmm" / "hydraulics.inp").write_text(text.replace("MAX_TRIALS           1\n", "MAX_TRIALS           %s\n" % kind[6:]))
    cn = "-"
    if not driven:
        cn = d / "coupled.txt"
        f3.write_lines(cn, f3.COUPLED_NODES)
    stage, snodes = "-", "-"
    if driven:
        stage, snodes = d / "outfall_stage.bin", d / "outfall_stage.nodes"
        f3.write_lines(snodes, f3.DRIVEN_NODES)
    (d / "ref").mkdir()
    f3.sh([recorder_exe(), inp, d / "ref.rpt", d / "ref.out", d / "replay.bin", cn, stage, snodes,
           "%.17g" % seconds, str(d / "ref") + "/", d / "names.txt", d / "raw.tsv"])
    run = dict(dir=d, inp=inp, replay=d / "replay.bin", coupled=None if cn == "-" else cn,
               stage=stage if driven else None, stage_nodes=snodes if driven else None,
               names=(d / "names.txt").read_text().split(),
               raw=parse_raw((d / "raw.tsv").read_text()),
               stage_times=read_stage_times(stage) if driven else None)
    _RUNS[kind] = run
    return run


def read_stage_times(path):
    """The end time each record of an outfall_stage.bin is stamped with."""
    data = Path(path).read_bytes()
    magic, ver, width, n = struct.unpack_from("<4i", data, 0)
    assert magic == f3.MAGIC_STAGE and width == 8
    size = 16 + 8 * 3 * n
    return [struct.unpack_from("<d", data, 16 + i * size)[0] for i in range((len(data) - 16) // size)]


_DRIVER = {}


def run_driver(run, arm, print_interval, tag):
    """The driver over a recorded run; returns the directory of its capture files."""
    key = (str(run["dir"]), tag)
    if key in _DRIVER:
        return _DRIVER[key]
    b = f3.built()
    w = run["dir"] / ("arm_" + tag)
    shutil.copytree(run["dir"] / "swmm", w / "swmm")
    (w / "rep").mkdir()
    cmd = [b["driver"], "--inp", w / "swmm" / "hydraulics.inp", "--rpt", w / "o.rpt",
           "--out", w / "o.out", "--replay", run["replay"], "--log", w / "log.tsv",
           "--arm", arm, "--report-prefix", str(w / "rep") + "/"]
    if run["coupled"]:
        cmd += ["--coupled-nodes", run["coupled"]]
    if run["stage"]:
        cmd += ["--stage", run["stage"], "--stage-nodes", run["stage_nodes"]]
    if print_interval is not None:
        cmd += ["--print-interval", "%.17g" % print_interval]
    f3.sh(cmd)
    _DRIVER[key] = w
    return w


# ---------------------------------------------------------------------------
# the reference: built from the raw getter values by the coupled solver's rules
# ---------------------------------------------------------------------------

def parse_raw(text):
    """{'S': {rec: dict}, 'V': {rec: {k: dict}}} of the recorder's TSV."""
    steps, vols = {}, {}
    for ln in text.splitlines():
        f = ln.split("\t")
        if f[0] == "S":
            steps[int(f[1])] = dict(dt=float(f[2]), trials=int(f[3]), nnc=int(f[4]), p3pos=float(f[5]),
                                    p3neg=float(f[6]), lv=float(f[7]),
                                    ords=[int(x) for x in f[11].split(",")] if len(f) > 11 and f[11] else [])
        else:
            vols.setdefault(int(f[1]), {})[int(f[2])] = dict(
                **{c: float(f[3 + i]) for i, c in enumerate(VOL_COLUMNS)},
                n_normal=int(f[14]), n_surch=int(f[15]), n_flood=int(f[16]))
    return dict(S=steps, V=vols)


def end_times(run):
    """The end time of each recorded record: the stage stamp when there is one, else the sum of dt."""
    if run["stage_times"] is not None:
        return list(run["stage_times"])
    out, t = [], 0.0
    for r in sorted(run["raw"]["S"]):
        t += run["raw"]["S"][r]["dt"]
        out.append(t)
    return out


def reference_steps(run):
    """[{t, trials, nnc, nodes(set of names), p3pos, p3neg, lv}] per recorded record."""
    raw, names, ts = run["raw"], run["names"], end_times(run)
    out = []
    for r in sorted(raw["S"]):
        s = raw["S"][r]
        out.append(dict(t=ts[r], trials=s["trials"], nnc=s["nnc"], nodes={names[o] for o in s["ords"]},
                        p3pos=s["p3pos"], p3neg=s["p3neg"], lv=s["lv"]))
    return out


def interval_of(t, interval):
    """The index of the print interval a record ending at t closes inside: an end exactly on an
    instant belongs to the interval that instant closes."""
    return math.ceil(t / interval - 1e-9)


def reference_volumes(run, interval):
    """[{t, per_node: {name: {term: value}}, steps}] one per print interval (interval None: per record).

    t is the end time of the last record of the interval; a partial last interval is kept."""
    raw, names, ts = run["raw"], run["names"], end_times(run)
    groups, order = {}, []
    for r in sorted(raw["V"]):
        g = r if interval is None else interval_of(ts[r], interval)
        if g not in groups:
            groups[g] = dict(t=ts[r], recs=[], per_node={nm: dict.fromkeys(VOL_TERMS, 0.0) for nm in names})
            order.append(g)
        groups[g]["t"] = ts[r]
        groups[g]["recs"].append(r)
        for k, nm in enumerate(names):
            for term in VOL_TERMS:
                groups[g]["per_node"][nm][term] += raw["V"][r][k][term]
    return [groups[g] for g in order]


# ---------------------------------------------------------------------------
# the decoders: written from the layouts of src/swmm_triton.h
# ---------------------------------------------------------------------------

def read_sidecar(path):
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def decode_step_diag(path, names):
    """(magic, [{t, dt, trials, nnc, nodes(names), p3pos, p3neg, lv, nsub?, nnsub?, clock?}])."""
    data = Path(path).read_bytes()
    magic, version, width, n_items = struct.unpack_from("<4i", data, 0)
    assert (version, width, n_items) == (1, 8, 0), (version, width, n_items)
    assert magic in (MAGIC_DSP1, MAGIC_DSP2), hex(magic)
    fixed = 48 if magic == MAGIC_DSP1 else 64
    recs, pos = [], 16
    while pos < len(data):
        t, dt, trials, nnc, p3pos, p3neg, lv = struct.unpack_from("<ddiiddd", data, pos)
        rec = dict(t=t, dt=dt, trials=trials, nnc=nnc, p3pos=p3pos, p3neg=p3neg, lv=lv)
        if magic == MAGIC_DSP2:
            rec["nsub"], rec["nnsub"], rec["clock"] = struct.unpack_from("<iid", data, pos + 48)
        ords = struct.unpack_from("<%di" % nnc, data, pos + fixed)
        assert all(0 <= o < len(names) for o in ords), ords
        rec["nodes"] = {names[o] for o in ords}
        assert len(rec["nodes"]) == nnc, "an ordinal is listed twice in one record"
        recs.append(rec)
        pos += fixed + 4 * nnc
    assert pos == len(data), "the step file ends inside a record"
    return magic, recs


def decode_node_volume(path, names):
    """[{t, per_node: {name: {term: value}}}] of a swmm_node_volume.bin."""
    data = Path(path).read_bytes()
    magic, version, width, n = struct.unpack_from("<4i", data, 0)
    assert (magic, version, width) == (MAGIC_DNV2, 1, 8), (hex(magic), version, width)
    assert n == len(names), (n, len(names))
    size = 8 + 100 * n
    assert (len(data) - 16) % size == 0, "the node-volume file ends inside a record"
    out = []
    for i in range((len(data) - 16) // size):
        base = 16 + i * size
        t = struct.unpack_from("<d", data, base)[0]
        cols = [struct.unpack_from("<%dd" % n, data, base + 8 + 8 * n * c) for c in range(len(VOL_COLUMNS))]
        brs = [struct.unpack_from("<%di" % n, data, base + 8 + 88 * n + 4 * n * c) for c in range(3)]
        per = {}
        for k, nm in enumerate(names):
            per[nm] = {c: cols[i][k] for i, c in enumerate(VOL_COLUMNS)}
            per[nm].update(n_normal=brs[0][k], n_surch=brs[1][k], n_flood=brs[2][k])
        out.append(dict(t=t, per_node=per))
    return out


def load_driver_files(w):
    """The driver's four files, each node list read from the sidecar of its own file."""
    diag_names = read_sidecar(w / "swmm_node_diag.nodes")
    vol_names = read_sidecar(w / "swmm_node_volume.nodes")
    magic, steps = decode_step_diag(w / "swmm_step_diag.bin", diag_names)
    vols = decode_node_volume(w / "swmm_node_volume.bin", vol_names)
    return dict(diag_names=diag_names, vol_names=vol_names, magic=magic, steps=steps, vols=vols)


def close(a, b):
    return a == b or math.isclose(a, b, rel_tol=REL, abs_tol=ABS)


# ---------------------------------------------------------------------------
# the comparison the arms and the controls both run
# ---------------------------------------------------------------------------

def compare_steps(ref, got):
    out = []
    if len(ref) != len(got):
        return ["step record count %d != reference %d" % (len(got), len(ref))]
    for i, (r, g) in enumerate(zip(ref, got)):
        if not close(r["t"], g["t"]):
            out.append("record %d end time %r != %r" % (i, g["t"], r["t"]))
        for key in ("trials", "nnc"):
            if r[key] != g[key]:
                out.append("record %d %s %r != %r" % (i, key, g[key], r[key]))
        if r["nodes"] != g["nodes"]:
            out.append("record %d non-converged nodes %s != %s" % (i, sorted(g["nodes"]), sorted(r["nodes"])))
        for key in ("p3pos", "p3neg", "lv"):
            if not close(r[key], g[key]):
                out.append("record %d %s %r != %r" % (i, key, g[key], r[key]))
    return out


def compare_volumes(ref, got):
    out = []
    if len(ref) != len(got):
        return ["node-volume record count %d != reference %d" % (len(got), len(ref))]
    for i, (r, g) in enumerate(zip(ref, got)):
        if not close(r["t"], g["t"]):
            out.append("interval %d end time %r != %r" % (i, g["t"], r["t"]))
        if set(r["per_node"]) != set(g["per_node"]):
            out.append("interval %d node set differs" % i)
            continue
        for nm, rv in r["per_node"].items():
            for term in VOL_TERMS:
                if not close(rv[term], g["per_node"][nm][term]):
                    out.append("interval %d node %s %s %r != %r" % (i, nm, term, g["per_node"][nm][term], rv[term]))
    return out


def compare_all(run, files, interval):
    out = compare_steps(reference_steps(run), files["steps"])
    out += compare_volumes(reference_volumes(run, interval), files["vols"])
    if files["diag_names"] != run["names"]:
        out.append("swmm_node_diag.nodes %s != engine order %s" % (files["diag_names"], run["names"]))
    if files["vol_names"] != run["names"]:
        out.append("swmm_node_volume.nodes %s != engine order %s" % (files["vol_names"], run["names"]))
    if files["diag_names"] != files["vol_names"]:
        out.append("the two sidecars list different nodes or orders")
    return out


def require_signal(run):
    """The case must carry what the controls need to bite: non-converged nodes in some records and
    node terms that differ between nodes and between intervals."""
    ref = reference_steps(run)
    assert any(r["nodes"] for r in ref), "no record of the case has a non-converged node"
    assert any(r["trials"] > 1 for r in ref)
    vols = reference_volumes(run, PRINT_INTERVAL)
    assert len(vols) > 3
    terms = [tuple(round(v["per_node"][nm][t], 12) for nm in run["names"] for t in ("dv", "vin")) for v in vols]
    assert len(set(terms)) > 1, "every interval carries the same node terms"
    a = vols[1]["per_node"]
    assert any(abs(a[run["names"][0]]["vin"] - a[nm]["vin"]) > 1e-9 for nm in run["names"][1:]), \
        "every node carries the same throughput"


# ---------------------------------------------------------------------------
# A: the recorded arm against the reference
# ---------------------------------------------------------------------------

def test_recorded_arm_matches_the_reference_where_the_non_converged_set_varies():
    run = recorded(SIGNAL)
    require_signal(run)
    files = load_driver_files(run_driver(run, "recorded", PRINT_INTERVAL, "rec2"))
    found = compare_all(run, files, PRINT_INTERVAL)
    assert found == [], found[:5]


def test_recorded_arm_matches_the_reference_on_the_plain_case():
    run = recorded("plain")
    files = load_driver_files(run_driver(run, "recorded", PRINT_INTERVAL, "rec2"))
    assert files["magic"] == MAGIC_DSP1
    found = compare_all(run, files, PRINT_INTERVAL)
    assert found == [], found[:5]


def test_recorded_arm_matches_the_reference_on_the_driven_case():
    run = recorded("driven")
    files = load_driver_files(run_driver(run, "recorded", PRINT_INTERVAL, "rec2"))
    assert files["magic"] == MAGIC_DSP1
    found = compare_all(run, files, PRINT_INTERVAL)
    assert found == [], found[:5]
    # the driven fixture stamps with the stage file, whose values are not a running sum from 0
    assert files["vols"][0]["t"] == reference_volumes(run, PRINT_INTERVAL)[0]["t"]


def test_branch_counts_are_one_per_node_per_step():
    run = recorded(SIGNAL)
    files = load_driver_files(run_driver(run, "recorded", PRINT_INTERVAL, "rec2"))
    refs = reference_volumes(run, PRINT_INTERVAL)
    for ref, got in zip(refs, files["vols"]):
        for nm, v in got["per_node"].items():
            assert v["n_normal"] + v["n_surch"] + v["n_flood"] == len(ref["recs"]), (nm, v, len(ref["recs"]))


# ---------------------------------------------------------------------------
# B: the substep4 arm
# ---------------------------------------------------------------------------

def test_substep4_arm_writes_one_dsp2_record_per_recorded_record():
    run = recorded(SIGNAL)
    files = load_driver_files(run_driver(run, "substep4", PRINT_INTERVAL, "sub2"))
    ref = reference_steps(run)
    assert files["magic"] == MAGIC_DSP2
    assert len(files["steps"]) == len(ref), "one record per sub-step, or per interval, instead of per record"
    for i, (r, g) in enumerate(zip(ref, files["steps"])):
        assert close(r["t"], g["t"]), (i, r["t"], g["t"])
        assert g["nsub"] == 4, (i, g["nsub"])
        assert 0 <= g["nnsub"] <= 4, (i, g["nnsub"])
        assert g["nnsub"] >= 1 if g["nnc"] > 0 else True, (i, g)
        assert g["nnc"] == len(g["nodes"])
    assert files["diag_names"] == run["names"] and files["vol_names"] == run["names"]


def test_substep4_arm_node_volume_keeps_the_recorded_intervals_and_branches():
    run = recorded(SIGNAL)
    files = load_driver_files(run_driver(run, "substep4", PRINT_INTERVAL, "sub2"))
    refs = reference_volumes(run, PRINT_INTERVAL)
    assert [round(v["t"], 9) for v in files["vols"]] == [round(r["t"], 9) for r in refs]
    for ref, got in zip(refs, files["vols"]):
        for nm, v in got["per_node"].items():
            assert v["n_normal"] + v["n_surch"] + v["n_flood"] == 4 * len(ref["recs"]), (nm, v)


# ---------------------------------------------------------------------------
# C: the interval rule
# ---------------------------------------------------------------------------

def test_without_a_print_interval_every_record_closes_its_own_interval():
    run = recorded(SIGNAL)
    files = load_driver_files(run_driver(run, "recorded", None, "recnone"))
    found = compare_all(run, files, None)
    assert found == [], found[:5]
    assert len(files["vols"]) == len(files["steps"]) > 1000


def test_the_partial_tail_interval_is_written_once():
    run = recorded(SIGNAL)
    files = load_driver_files(run_driver(run, "recorded", PRINT_INTERVAL, "rec2"))
    last = reference_volumes(run, PRINT_INTERVAL)[-1]
    assert len(last["recs"]) == 3 and last["t"] % PRINT_INTERVAL != 0, "the series no longer ends mid-interval"
    assert close(files["vols"][-1]["t"], last["t"])
    assert files["vols"][-2]["t"] < files["vols"][-1]["t"]
    assert sum(1 for v in files["vols"] if close(v["t"], last["t"])) == 1


# ---------------------------------------------------------------------------
# controls: each must be reported by the comparison the arms use
# ---------------------------------------------------------------------------

def driver_files(tag="rec2"):
    run = recorded(SIGNAL)
    return run, load_driver_files(run_driver(run, "recorded", PRINT_INTERVAL, tag))


def test_control_untouched_driver_files_compare_clean():
    run, files = driver_files()
    require_signal(run)
    assert compare_all(run, copy.deepcopy(files), PRINT_INTERVAL) == []


def test_control_node_volume_record_shifted_by_one_interval_is_reported():
    run, files = driver_files()
    bad = copy.deepcopy(files)
    shifted = [v["per_node"] for v in bad["vols"]]
    shifted = shifted[-1:] + shifted[:-1]
    for v, per in zip(bad["vols"], shifted):
        v["per_node"] = per                   # the stamps stay; the contents move one interval
    found = compare_all(run, bad, PRINT_INTERVAL)
    assert found, "a node-volume record shifted by one interval went unreported"
    assert any("interval" in f for f in found)


def test_control_one_nodes_ordinal_moved_to_another_record_is_reported():
    run, files = driver_files()
    bad = copy.deepcopy(files)
    src = next(i for i, r in enumerate(bad["steps"]) if r["nodes"] and i + 1 < len(bad["steps"]))
    name = sorted(bad["steps"][src]["nodes"])[0]
    dst = next(i for i in range(src + 1, len(bad["steps"])) if name not in bad["steps"][i]["nodes"])
    bad["steps"][src]["nodes"].discard(name)
    bad["steps"][dst]["nodes"].add(name)
    found = compare_steps(reference_steps(run), bad["steps"])
    assert any("non-converged nodes" in f for f in found), found


def test_control_sidecar_with_two_names_swapped_is_reported():
    run, files = driver_files()
    ref_steps = reference_steps(run)
    # the file's ordinals are fixed; only the sidecar that resolves them changes
    bytes_ = (run["dir"] / "arm_rec2" / "swmm_step_diag.bin")
    swapped = list(files["diag_names"])
    swapped[0], swapped[1] = swapped[1], swapped[0]
    _, steps = decode_step_diag(bytes_, swapped)
    found = compare_steps(ref_steps, steps)
    assert any("non-converged nodes" in f for f in found), "a swapped step sidecar went unreported"
    vswapped = list(files["vol_names"])
    vswapped[0], vswapped[1] = vswapped[1], vswapped[0]
    vols = decode_node_volume(run["dir"] / "arm_rec2" / "swmm_node_volume.bin", vswapped)
    assert compare_volumes(reference_volumes(run, PRINT_INTERVAL), vols), "a swapped volume sidecar went unreported"
    bad = copy.deepcopy(files)
    bad["diag_names"] = swapped
    assert any("sidecar" in f or "swmm_node_diag.nodes" in f for f in compare_all(run, bad, PRINT_INTERVAL))


def test_control_a_term_off_by_one_part_in_a_million_is_reported():
    run, files = driver_files()
    bad = copy.deepcopy(files)
    nm = run["names"][0]
    for v in bad["vols"]:
        if abs(v["per_node"][nm]["vin"]) > 1e-6:
            v["per_node"][nm]["vin"] *= 1 + 1e-6
            break
    assert compare_volumes(reference_volumes(run, PRINT_INTERVAL), bad["vols"])


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:      # an engine or build failure is a failure, not a crash
                fails += 1
                print("FAIL ", name, repr(e)[:600])
    print("PASS REVIEW-F5-OPENLOOP-CAPTURE" if not fails else "FAIL REVIEW-F5-OPENLOOP-CAPTURE")
    sys.exit(1 if fails else 0)
