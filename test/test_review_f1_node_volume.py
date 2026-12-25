#!/usr/bin/env python3
"""REVIEW-F1-NODE-VOLUME -- the AC-F1-1 oracle of the per-node volume capture.

    python test/test_review_f1_node_volume.py

Three parts, one command.

A  the record contract. swmm_node_volume.bin (cfg swmm_diag_node_volume, DNV2) is read by the
   toolkit's node-volume reducer, which lives outside this repository, so the record layout is
   the whole of the contract between the two ends. The reader is written from the design and
   NOT from the C++ that encodes it: a 16-byte header (magic, version, value width, item
   count), then one fixed record per print interval,

       {f64 t_end, f64[n] dv, dvol, dlink, vin, vout, q_lost, d_drop, c_floor, gind_link,
        gind_lateral, gind_exchange, i32[n] n_normal, n_surcharged, n_flooded}

   with n the non-outfall node count in SWMM node-index order. The record size is pinned
   against src/swmm_triton.h, and the key's default and its wiring against the source.

B  the oracle proper. test/coupled_case_node_volume/oracle.c is compiled against the fork's
   SWMM library built from this tree and driven over test/coupled_case_node_volume with ONE
   routing step per print interval (dt2D = REPORT_STEP). After every swmm_step it reports the
   capture's per-node sums beside the engine's own reads -- NODE_DEPTH, NODE_VOLUME,
   NODE_INFLOW -- and each of these must hold, per node per interval, at 1e-9 relative /
   1e-12 ft3 absolute:

     V1  dvol is the engine's own volume change, V(t) - V(t-dt);
     V2  dV - dvol = -path3, the solver's own path-3 term, so the number the reducer grades
         is the one the engine accounted;
     V3  dlink = dy x 0.5 x W x L for the case's one conduit (W = 1.0 ft, L = 100 ft, so
         50 ft2 of link surface per end -- dwflow.c findLinkSurfArea);
     V4  vin = NODE_INFLOW x dt;
     V5  exactly one branch per node per routing step, flooded exactly when the step ends
         above the node's rim, surcharged only from a step that started above the conduit's
         crown;
     V6  vout is never negative.

   The case is shaped so all three branches are taken at both nodes and the arm asserts that,
   so a capture that only ever records the normal branch cannot pass.

   dV - dvol - dlink is NOT graded against any tolerance: it is the local closure the capture
   exists to MEASURE, and its bound is the F4 calibration (DR-2), not this test. Only the
   identity V2 above is checked, exactly like the other three terms.

C  the off state. AC-F1-1: with swmm_diag_node_volume=0 every output is byte-identical to the
   build before the chunk. The library is rebuilt from the tree as it stood before the commit
   that introduced the capture, the same case is run against it, and the .out of the
   capture-off run -- and of the capture-on run -- must be byte-identical to it. The .rpt is
   compared without its wall-clock lines, "Analysis begun on", "Analysis ended on" and "Total elapsed time",
   which is the rule test/neutrality_compare.py applies to the .rpt for the same reason. The
   off run also proves it records nothing: the getters report -1 there.

Controls: each compared term scaled by 1 + 1e-6 must be reported, and a record pairing +4 with
-4 against 0 and 0 must not read as closed.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import atexit
import os
import re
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
SWMM_SRC = SWMM / "src" / "solver"
SWMM_INC = SWMM_SRC / "include"
CASE = HERE / "coupled_case_node_volume"
ORACLE_C = CASE / "oracle.c"

MAGIC_DNV2 = 0x444E5632
VOLUME_COLUMNS = ("dv", "dvol", "dlink", "vin", "vout", "q_lost", "d_drop", "c_floor",
                  "gind_link", "gind_lateral", "gind_exchange")
NODE_NAMES = ["J1", "J2", "J3", "J4"]

# the fixture's own geometry, from its [CONDUITS] and [XSECTIONS] blocks
W, L = 1.0, 100.0
REPORT_STEP = 10.0
WET = 0.01          # above FUDGE (0.001) plus rounding; the conduit is wet above this
TOL_REL, TOL_ABS = 1e-9, 1e-12
CC = os.environ.get("CC", "cc")
CMAKE = os.environ.get("CMAKE", "cmake")


# ---------------------------------------------------------------------------
# A: the consumer's reader, from the design's record layout
# ---------------------------------------------------------------------------

def read_node_volume(path):
    """The records of an swmm_node_volume.bin as the reducer reads them.

    Returns (magic, n, records), records[k] a dict of the fourteen fields with the three count
    columns as lists of int. Raises ValueError on a header that does not match the layout.
    """
    raw = Path(path).read_bytes()
    if len(raw) < 16:
        raise ValueError("the file is shorter than its header")
    magic, version, value_width, n = struct.unpack("<4i", raw[:16])
    if magic != MAGIC_DNV2:
        raise ValueError("bad magic %#010x" % magic)
    if version != 1 or value_width != 8:
        raise ValueError("unexpected header (%d, %d)" % (version, value_width))
    size = 8 + 100 * n
    records = []
    pos = 16
    while pos + size <= len(raw):
        t_end = struct.unpack("<d", raw[pos:pos + 8])[0]
        p = pos + 8
        cols = []
        for _ in VOLUME_COLUMNS:
            cols.append(list(struct.unpack("<%dd" % n, raw[p:p + 8 * n])))
            p += 8 * n
        counts = []
        for _ in range(3):
            counts.append(list(struct.unpack("<%di" % n, raw[p:p + 4 * n])))
            p += 4 * n
        rec = {"t_end": t_end}
        rec.update(zip(VOLUME_COLUMNS, cols))
        rec.update({"n_normal": counts[0], "n_surch": counts[1], "n_flood": counts[2]})
        records.append(rec)
        pos += size
    return magic, n, records


def grade(records, tol):
    """The closure and branch-count findings of every record, as (t_end, finding) pairs.

    tol is a knob of THIS grader over a synthetic record, not a physical bound on the local
    closure in a run: what a real run may close to is the F4 calibration (DR-2), and part B
    below never routes a measured closure through here.
    """
    out = []
    for rec in records:
        for k in range(len(NODE_NAMES)):
            closure = rec["dv"][k] - rec["dvol"][k] - rec["dlink"][k] - rec["q_lost"][k]
            if abs(closure) > tol:
                out.append((rec["t_end"], "D1 %s: local closure %.6g ft3 beyond the tolerance %.6g"
                            % (NODE_NAMES[k], closure, tol)))
        totals = [rec["n_normal"][k] + rec["n_surch"][k] + rec["n_flood"][k]
                  for k in range(len(NODE_NAMES))]
        if len(set(totals)) > 1:
            out.append((rec["t_end"], "D2 branch counts disagree across nodes: %s" % totals))
    return out


def write_file(path, records, n=len(NODE_NAMES)):
    b = struct.pack("<4i", MAGIC_DNV2, 1, 8, n)
    for rec in records:
        b += struct.pack("<d", rec["t_end"])
        for name in VOLUME_COLUMNS:
            b += struct.pack("<%dd" % n, *rec[name])
        for name in ("n_normal", "n_surch", "n_flood"):
            b += struct.pack("<%di" % n, *rec[name])
    Path(path).write_bytes(b)


def clean_records(steps=60):
    """Two intervals of a run in which every node closes locally, with every branch taken.

    dv - dvol - dlink - q_lost is 0 for every node (J2 loses 0.5 ft3 to flooding), and each
    node's three counts add up to the same number of steps, which is what a run with one
    branch per node per routing step produces.
    """
    normal, surch = [26, 40, 13, 9], [20, 14, 31, 40]
    return [{"t_end": t_end,
             "dv": [10.0, 6.0, 4.0, 2.0],
             "dvol": [6.5, 3.5, 2.5, 1.5],
             "dlink": [3.5, 2.0, 1.5, 0.5],
             "vin": [12.0, 7.0, 5.0, 3.0],
             "vout": [2.0, 1.0, 1.0, 1.0],
             "q_lost": [0.0, 0.5, 0.0, 0.0],
             "d_drop": [0.0, 0.0, 0.25, 0.0],
             "c_floor": [0.0, 0.0, 0.0, 0.125],
             "gind_link": [14.0, 8.0, 6.0, 4.0],
             "gind_lateral": [0.0, 0.0, 0.0, 0.0],
             "gind_exchange": [1.0, 0.0, 0.0, 0.0],
             "n_normal": list(normal),
             "n_surch": list(surch),
             "n_flood": [steps - normal[k] - surch[k] for k in range(4)]}
            for t_end in (60.0, 120.0)]


# ---------------------------------------------------------------------------
# B: the harness, the engine run, and the comparison
# ---------------------------------------------------------------------------

def tempdir(prefix):
    """A short absolute working directory under the system temp dir.

    swmm_open resolves its paths through getAbsolutePath, which hands realpath a buffer a long
    path overflows: glibc aborts in __realpath_chk. A relative path aborts there too, even from
    a short cwd, so every path this test hands the engine is absolute and short.
    """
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


def build_solver(tree, build):
    """The SWMM library of the external/swmm tree at tree; returns its directory."""
    require_build_venue()
    sh([CMAKE, "-S", tree, "-B", build, "-DCMAKE_BUILD_TYPE=Release"])
    sh([CMAKE, "--build", build, "-j", os.cpu_count() or 1])
    lib = Path(build) / "src" / "solver"
    if not list(lib.glob("libswmm5.*")):
        raise RuntimeError("the build left no libswmm5 in %s" % lib)
    return lib


def build_oracle(lib, out, no_capture=False):
    cmd = [CC, "-fopenmp", "-O2", "-o", out, ORACLE_C, "-I", SWMM_INC, "-L", lib, "-lswmm5", "-lm",
           "-Wl,-rpath," + str(lib)]
    if no_capture:
        cmd.insert(1, "-DNO_CAPTURE")
    sh(cmd)
    return out


def run_case(exe, workdir, capture):
    """One run of the case in its own short absolute directory; returns the directory."""
    workdir.mkdir(parents=True, exist_ok=True)
    inp = workdir / "case.inp"
    inp.write_bytes((CASE / "swmm" / "hydraulics.inp").read_bytes())
    sh([exe, inp, workdir / "case.rpt", workdir / "case.out", workdir / "steps.tsv",
        1 if capture else 0, "%.17g" % REPORT_STEP])
    return workdir


def parse_tsv(path):
    """(meta, rows) of the harness's step table; meta is the '#' lines' key=value pairs."""
    meta, rows = {}, []
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        if line.startswith("#"):
            for tok in line[1:].split():
                if "=" in tok:
                    key, value = tok.split("=", 1)
                    try:
                        meta[key] = float(value)
                    except ValueError:
                        meta[key] = value
            continue
        f = line.split()
        rows.append({"step": int(f[0]), "dt": float(f[1]), "node": int(f[2]),
                     "depth": float(f[3]), "vol": float(f[4]), "inflow": float(f[5]),
                     "dv": float(f[6]), "dvol": float(f[7]), "dlink": float(f[8]),
                     "vin": float(f[9]), "vout": float(f[10]), "path3": float(f[11]),
                     "bn": int(f[12]), "bs": int(f[13]), "bf": int(f[14]),
                     "full_depth": float(f[15])})
    return meta, rows


_CACHE = {}


def oracle():
    """Build the fork's library and harness once, run the case twice, parse both tables."""
    if _CACHE:
        return _CACHE
    tmp = tempdir("dnv")
    lib = build_solver(SWMM, tmp / "build")
    exe = build_oracle(lib, tmp / "oracle")
    on = run_case(exe, tmp / "on", 1)
    off = run_case(exe, tmp / "off", 0)
    meta, rows = parse_tsv(on / "steps.tsv")
    off_meta, off_rows = parse_tsv(off / "steps.tsv")
    _CACHE.update(tmp=tmp, lib=lib, exe=exe, on=on, off=off, meta=meta, rows=rows,
                  off_meta=off_meta, off_rows=off_rows, crown=float(meta["crown"]))
    return _CACHE


def pairs(rows):
    """(prev, cur) for every engine row; prev is the same node's previous row."""
    out, last = [], {}
    for r in rows:
        if r["step"] < 0:
            last[r["node"]] = r
            continue
        if r["node"] not in last:
            raise AssertionError("node %d has no state row before its first step" % r["node"])
        out.append((last[r["node"]], r))
        last[r["node"]] = r
    return out


def close(a, b, tol_rel=TOL_REL, tol_abs=TOL_ABS):
    return abs(a - b) <= max(tol_abs, tol_rel * max(abs(a), abs(b)))


def compare(rows, crown, tol_rel=TOL_REL, tol_abs=TOL_ABS):
    """Every finding of a step table, as (step, node, tag, text) tuples.

    The tags are the arms named in the module docstring: V1, V2, V3, V4, V5, V6.
    """
    out = []
    for prev, r in pairs(rows):
        def emit(tag, text):
            out.append((r["step"], r["node"], tag, text))

        dvol_ref = r["vol"] - prev["vol"]
        if not close(r["dvol"], dvol_ref, tol_rel, tol_abs):
            emit("V1", "dvol %.17g is not the engine's volume change %.17g" % (r["dvol"], dvol_ref))

        lhs, rhs = r["dv"] - r["dvol"], -r["path3"]
        if not close(lhs, rhs, tol_rel, tol_abs):
            emit("V2", "dV - dvol = %.17g where -path3 = %.17g" % (lhs, rhs))

        if prev["depth"] > WET and r["depth"] > WET:
            dlink_ref = (r["depth"] - prev["depth"]) * 0.5 * W * L
            if not close(r["dlink"], dlink_ref, tol_rel, tol_abs):
                emit("V3", "dlink %.17g is not dy x 0.5 x W x L = %.17g" % (r["dlink"], dlink_ref))

        vin_ref = r["inflow"] * r["dt"]
        if not close(r["vin"], vin_ref, tol_rel, tol_abs):
            emit("V4", "vin %.17g is not NODE_INFLOW x dt = %.17g" % (r["vin"], vin_ref))

        count = r["bn"] + r["bs"] + r["bf"]
        if count != 1:
            emit("V5", "branch counts %d/%d/%d do not name exactly one branch"
                 % (r["bn"], r["bs"], r["bf"]))
        else:
            if (r["bf"] == 1) != (r["depth"] > r["full_depth"]):
                emit("V5", "flooded=%d with the step ending at depth %.17g against the rim %.17g"
                     % (r["bf"], r["depth"], r["full_depth"]))
            if r["bs"] == 1 and not prev["depth"] > crown:
                emit("V5", "surcharged from a start depth %.17g at or below the crown %.17g"
                     % (prev["depth"], crown))
            if r["bs"] == 1 and r["depth"] > r["full_depth"]:
                emit("V5", "surcharged at a depth %.17g above the rim %.17g"
                     % (r["depth"], r["full_depth"]))

        if r["vout"] < 0.0:
            emit("V6", "gross outflow %.17g is negative" % r["vout"])
    return out


# ---------------------------------------------------------------------------
# A: the reader and the grader over a synthetic record
# ---------------------------------------------------------------------------

def test_consistent_file_grades_clean():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "swmm_node_volume.bin"
        write_file(p, clean_records())
        magic, n, records = read_node_volume(p)
        assert magic == MAGIC_DNV2 and n == 4 and len(records) == 2
        assert records[0]["t_end"] == 60.0 and records[1]["vin"] == [12.0, 7.0, 5.0, 3.0]
        assert records[1]["q_lost"] == [0.0, 0.5, 0.0, 0.0] and records[0]["gind_exchange"][0] == 1.0
        assert grade(records, 0.0) == []


def test_d1_local_closure_breach_names_the_node():
    with tempfile.TemporaryDirectory() as tmp:
        recs = clean_records()
        recs[1]["dlink"][2] += 0.5      # node J3 stops closing locally
        p = Path(tmp) / "swmm_node_volume.bin"
        write_file(p, recs)
        _, _, records = read_node_volume(p)
        found = grade(records, 0.0)
        assert len(found) == 1, found
        t_end, text = found[0]
        assert t_end == 120.0 and text.startswith("D1 J3:"), text


def test_d2_branch_counts_must_agree_across_nodes():
    with tempfile.TemporaryDirectory() as tmp:
        recs = clean_records()
        recs[0]["n_surch"][3] += 1      # a fold that counted a trial, not a step, on one node
        p = Path(tmp) / "swmm_node_volume.bin"
        write_file(p, recs)
        _, _, records = read_node_volume(p)
        found = grade(records, 0.0)
        assert len(found) == 1, found
        assert found[0][1].startswith("D2 ") and "disagree across nodes" in found[0][1]


# ---------------------------------------------------------------------------
# B: the oracle over the real engine
# ---------------------------------------------------------------------------

def test_engine_identities_hold_on_every_step():
    o = oracle()
    found = compare(o["rows"], o["crown"])
    assert not found, "\n".join(str(f) for f in found[:10])
    assert int(o["meta"]["n"]) == 2, o["meta"]          # the case's J1 and J2
    steps = {r["step"] for r in o["rows"] if r["step"] >= 0}
    assert len(steps) >= 50, len(steps)
    ps = pairs(o["rows"])
    wet = sum(1 for p, r in ps if p["depth"] > WET and r["depth"] > WET)
    assert wet >= 100, wet      # V3 is exercised on nearly every node-step, not on a few
    assert sum(r["dv"] for _, r in ps) > 0.0, "the case moves no volume"


def test_engine_forces_every_branch():
    o = oracle()
    for node in range(int(o["meta"]["n"])):
        seq = [r for r in o["rows"] if r["node"] == node and r["step"] >= 0]
        counts = (sum(r["bn"] for r in seq), sum(r["bs"] for r in seq), sum(r["bf"] for r in seq))
        assert sum(counts) == len(seq), (node, counts, len(seq))
        assert all(c > 0 for c in counts), (node, counts)


def test_engine_off_records_nothing():
    o = oracle()
    for key in ("w", "c"):
        assert o["off_meta"].get(key) == -1.0, (key, o["off_meta"])


# ---------------------------------------------------------------------------
# B: the controls -- the comparison must reject a record that is not closed
# ---------------------------------------------------------------------------

def control_rows():
    """One node, two rows, every arm satisfied: the base the controls perturb."""
    return [{"step": -1, "dt": 0.0, "node": 0, "depth": 0.5, "vol": 5.0, "inflow": 0.0,
             "dv": 0.0, "dvol": 0.0, "dlink": 0.0, "vin": 0.0, "vout": 0.0, "path3": 0.0,
             "bn": 0, "bs": 0, "bf": 0, "full_depth": 2.0},
            {"step": 0, "dt": 10.0, "node": 0, "depth": 0.6, "vol": 6.0, "inflow": 0.1,
             "dv": 6.0, "dvol": 1.0, "dlink": 5.0, "vin": 1.0, "vout": 0.0, "path3": -5.0,
             "bn": 1, "bs": 0, "bf": 0, "full_depth": 2.0}]


def test_control_clean_rows_pass():
    assert compare(control_rows(), 1.0) == []


def test_control_each_scaled_term_is_reported():
    for field, tag in (("dvol", "V1"), ("dv", "V2"), ("dlink", "V3"), ("vin", "V4")):
        rows = control_rows()
        rows[1][field] = rows[1][field] * (1.0 + 1e-6)
        found = compare(rows, 1.0)
        assert any(f[2] == tag for f in found), (field, found)


def test_control_opposite_signs_are_reported():
    rows = control_rows()
    rows[1]["dv"], rows[1]["dvol"] = 4.0, -4.0     # +4 against -4 where 0 was expected
    found = compare(rows, 1.0)
    assert any(f[2] == "V2" for f in found), found


# ---------------------------------------------------------------------------
# C: the off state, against the library built before the chunk
# ---------------------------------------------------------------------------

def pre_chunk_tree(dest):
    """The external/swmm tree as it stood before the commit that introduced the capture."""
    log = sh(["git", "-C", ROOT, "log", "--reverse", "--format=%H", "-S", "VolCap",
              "--", "external/swmm/src/solver/dynwave.c"]).split()
    if not log:
        raise RuntimeError("no commit of external/swmm/src/solver/dynwave.c introduces VolCap: "
                           "the tree cannot be split from the chunk")
    base = sh(["git", "-C", ROOT, "rev-parse", log[0] + "^"]).strip()
    p1 = subprocess.Popen(["git", "-C", str(ROOT), "archive", base, "external/swmm"],
                          stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-x", "-C", str(dest)], stdin=p1.stdout)
    p1.stdout.close()
    if p2.wait() != 0 or p1.wait() != 0:
        raise RuntimeError("git archive %s external/swmm | tar -x -C %s failed" % (base, dest))
    return base


def report_lines(path):
    """The .rpt without its two wall-clock lines (the rule test/neutrality_compare.py applies)."""
    return [line for line in Path(path).read_text(errors="replace").splitlines()
            if not line.strip().startswith(("Analysis begun on:", "Analysis ended on:", "Total elapsed time:"))]


def test_off_state_outputs_equal_the_pre_chunk_build():
    o = oracle()
    tmp = tempdir("dnvbase")
    pre_chunk_tree(tmp)
    lib = build_solver(tmp / "external" / "swmm", tmp / "build")
    exe = build_oracle(lib, tmp / "oracle", no_capture=True)
    pre = run_case(exe, tmp / "pre", 0)

    want = (pre / "case.out").read_bytes()
    assert want, "the pre-chunk run wrote no binary output, so the comparison proves nothing"
    for tag, run in (("capture off", o["off"]), ("capture on", o["on"])):
        got = (run / "case.out").read_bytes()
        assert got == want, ("the .out of the %s run differs from the pre-chunk build's "
                             "(%d vs %d bytes)" % (tag, len(got), len(want)))
        assert report_lines(run / "case.rpt") == report_lines(pre / "case.rpt"), (
            "the .rpt of the %s run differs from the pre-chunk build's" % tag)


# ---------------------------------------------------------------------------
# A: the layout and the wiring, pinned in source
# ---------------------------------------------------------------------------

def host():
    return (ROOT / "src" / "swmm_triton.h").read_text()


def test_d3_record_size_matches_the_layout():
    m = re.findall(r"node_volume_record_bytes\(int n\) \{ return (\d+) \+ (\d+) \* \(std::size_t\)n; \}",
                   host())
    assert len(m) == 1, m
    fixed, per_node = int(m[0][0]), int(m[0][1])
    for n in (1, 7, 64):
        assert fixed + per_node * n == 8 + 100 * n, (n, fixed, per_node)


def test_d4_capture_is_off_by_default():
    cfg = (ROOT / "src" / "config_utils.h").read_text()
    line = r'arglist\.swmm_diag_node_volume = atoi\(\(argsd\("swmm_diag_node_volume", argmap, "0"\)\)\.c_str\(\)\);'
    assert len(re.findall(line, cfg)) == 1
    triton = (ROOT / "src" / "triton.h").read_text()
    assert len(re.findall(r"swmm_model\.declare_node_volume\(arglist\.swmm_diag_node_volume != 0\);",
                          triton)) == 1


def test_d5_capture_is_declared_and_folded_inside_the_execute():
    h = host()
    assert len(re.findall(r'capture_dir_ \+ "swmm_node_volume\.bin"', h)) == 1
    assert len(re.findall(r"void swmm_triton::declare_node_volume\(bool on\)", h)) == 1
    # the engine buffer is node-major, five values per node: the record's columns are gathered
    # from 5*k, never read as five separate columns off the getter's buffer.
    assert h.count("dv[k] += vol[5 * k];") == 1
    assert h.count("vout[k] += vol[5 * k + 4];") == 1
    src = (SWMM_SRC / "dynwave.c").read_text()
    fold = "VolCap.dV[k] += VolCap.trialDV[k];"
    assert src.count(fold) == 1
    start = src.index("int dynwave_execute(double tStep)")
    end = src.index("void updateConvergenceStats()")
    assert start < src.index(fold) < end, "the per-step fold must run inside dynwave_execute"
    # a trial's values are recorded where the depth was solved, and the sums are zeroed in the
    # reset the top of every swmm_step calls, so a step that routed nothing contributes nothing.
    record = src.index("VolCap.trialDV[i] = dV;")
    snd_start = src.index("void setNodeDepth(int i, double dt)")
    snd_end = src.index("double getFloodedDepth(int i, int canPond, double dV, double yNew,")
    assert snd_start < record < snd_end, "the trial is recorded where the depth was solved"
    assert "void dynwave_resetStepDiagnostics(void)" in src
    assert src.count("VolCap.nNormal[i] = 0;") == 1


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL ", name, e)
    print("PASS REVIEW-F1-NODE-VOLUME" if not fails else "FAIL REVIEW-F1-NODE-VOLUME")
    sys.exit(1 if fails else 0)
