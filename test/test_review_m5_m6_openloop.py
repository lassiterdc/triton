#!/usr/bin/env python3
"""REVIEW-M5-M6-OPENLOOP -- the AC-A4-1 oracle of the open-loop driver's permutation arms (M5), --substeps N (M6)
and the applied-exchange capture swmm_exchange_applied.bin (DEA1).

    python test/test_review_m5_m6_openloop.py

Runs on Rivanna only (DR-2): it builds the fork's SWMM library and the driver (test/openloop/openloop_driver.c) from
this repository and steps them. On a machine without cc and cmake it fails at once, naming that; the run is owed on
Rivanna and no result from any other machine stands for it.

Every expectation is written here from the option's description in the driver's header comment and from the layouts
fixed in the architecture (C05), not read from the driver's code: the recorded exchange is read back from the replay
file the harness of test_review_f5_openloop_capture.py wrote, the print windows are cut by the node-volume interval
rule that file states, and DEA1 is decoded by a reader written below.

The fixture is f5's "plain" case (coupling nodes J1 and J3, dt cycling 1, 0.5, 0.25, 0.25 s so a print window of
2 s holds four records of three distinct dt, the exchange changing sign by node and record, 599.6 s so the last
window is partial) and its "driven" case (outfall stages from a stage file).

A  DEA1 layout. Header {magic 0x44454131, version 1, width 8, c, n_steps, n_windows} (24 bytes) and a file size that
   is exactly header + n_steps x (8 + 8c) + n_windows x (8 + 16c); the window count and the window end times equal
   the node-volume file's; a step record per swmm_step (N per recorded record) stamped with the step's end time.
B  The recorded arm's applied exchange is the replay's, step for step; each window's into-sewer and to-surface
   volumes are the sums of max(q,0) x dt and max(-q,0) x dt over the recorded records.
C  Each permutation arm (circshift K for K = 1, 3, -2, reverse, frontload, backload) hands every node, window by
   window, the volumes of the records its order names, as q = volume / dt of the record it lands in (equal dt:
   the flow itself, bit for bit), the last window permuted over the records it holds; every window's directional
   volumes equal the recorded arm's; the driven stages, the record count, the dt and the stage digest do not move.
   circshift 0 is the recorded series byte for byte.
D  --substeps N for N = 1, 2, 4, 8: one DSP2 step record per recorded record with n_substeps N (DSP1 for N = 1),
   N equal swmm_steps per record, DEA1 steps in groups of N carrying one flow; N = 1 is the recorded arm byte for
   byte, N = 4 is --arm substep4 byte for byte; --arm substep4 with another N is refused.
E  Refusals and option reading: an order arm without --print-interval, two order arms, --substeps 0, and
   --arm substep4 --substeps 2 each end with a non-zero status; a bare order flag may sit before another option or
   at the end of the line; an explicit 0 after one selects nothing, an explicit 1 selects it.
F  The stage digest: the log's '# stage_sha256=' is the sha256 of the driven outfalls' recorded stages, record by
   record, as little-endian doubles; it is the same for every arm of one run and changes with one stage value;
   'none' where there is no stage file.
G  Neutrality: with every new option unset the driver's .out and .rpt, step file, node-volume file, sidecars and
   log records equal the driver of the landing just before (M5_PREVIOUS_REV overrides it), with and without
   --print-interval, on both fixtures and for the recorded and substep4 arms.
H  The existing arm-manifest test of test_review_f3_openloop.py still holds on the new log header.

Controls that must fail: a step flow off by one part in a million; a window volume off by one part in a million;
the recorded arm held to the reverse arm's expectation; circshift 1 held to circshift 2; a stage value changed.

Needs cc and cmake; no MPI and no TRITON host build.
"""

import copy
import hashlib
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"          # the neutrality arms compare bit for bit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import test_review_f3_openloop as f3          # noqa: E402  (build and fixture helpers)
import test_review_f5_openloop_capture as f5  # noqa: E402  (recorded runs, decoders, the interval rule)

MAGIC_DEA1 = 0x44454131
PI = 2.0
PERMS = (("circshift", 1), ("circshift", 3), ("circshift", -2), ("reverse", 0), ("frontload", 0), ("backload", 0))
REL = 1e-12


def require_build():
    missing = [t for t in (f3.CC, f3.CMAKE, "git") if shutil.which(t) is None]
    if missing:
        raise RuntimeError("REVIEW-M5-M6 cannot run here: %s not found. This oracle compiles the fork's SWMM library "
                           "and the open-loop driver and runs them (DR-2); its run is owed on Rivanna." % ", ".join(missing))


# ---------------------------------------------------------------------------
# driver runs
# ---------------------------------------------------------------------------

_B = {}


def previous_driver():
    """The open-loop driver of the landing just before M5 and M6, built against the current library."""
    if "prev" not in _B:
        require_build()
        b = f3.built()
        rev = os.environ.get("M5_PREVIOUS_REV")
        if not rev:
            out = f3.sh(["git", "-C", ROOT, "log", "-S--exchange-circshift", "--format=%H", "--reverse", "--",
                         "test/openloop/openloop_driver.c"]).split()
            if not out:
                raise RuntimeError("no commit of this history adds --exchange-circshift; set M5_PREVIOUS_REV")
            rev = out[0] + "^"
        src = b["tmp"] / "openloop_driver_prev.c"
        src.write_text(f3.sh(["git", "-C", ROOT, "show", "%s:test/openloop/openloop_driver.c" % rev]))
        exe = b["tmp"] / "driver_prev"
        lib = b["tmp"] / "build" / "src" / "solver"
        f3.sh([f3.CC, "-fopenmp", "-O2", "-Wall", "-o", exe, src, "-I", f3.SWMM_INC, "-L", lib, "-lswmm5", "-lm",
               "-Wl,-rpath," + str(lib)])
        _B["prev"] = exe
    return _B["prev"]


def new_driver():
    require_build()
    return f3.built()["driver"]


_RUNS = {}


def drive(run, tag, extra=(), arm="recorded", print_interval=PI, prev=False, expect_ok=True):
    """The driver over a recorded run, once per (run, tag). Returns dict(dir, rc, out, log)."""
    # the key is the whole call: a tag alone could return a run made with other arguments
    key = (str(run["dir"]), tag, prev, tuple(str(e) for e in extra), arm, print_interval)
    if key in _RUNS:
        return _RUNS[key]
    exe = previous_driver() if prev else new_driver()
    w = run["dir"] / ("m5_" + tag + ("_prev" if prev else ""))
    shutil.copytree(run["dir"] / "swmm", w / "swmm")
    (w / "rep").mkdir()
    cmd = [exe, "--inp", w / "swmm" / "hydraulics.inp", "--rpt", w / "o.rpt", "--out", w / "o.out",
           "--replay", run["replay"], "--log", w / "log.tsv", "--arm", arm, "--report-prefix", str(w / "rep") + "/"]
    if run["coupled"]:
        cmd += ["--coupled-nodes", run["coupled"]]
    if run["stage"]:
        cmd += ["--stage", run["stage"], "--stage-nodes", run["stage_nodes"]]
    if print_interval is not None:
        cmd += ["--print-interval", "%.17g" % print_interval]
    cmd += list(extra)
    p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if expect_ok and p.returncode != 0:
        raise RuntimeError("%s failed (%d):\n%s" % (" ".join(str(c) for c in cmd), p.returncode, p.stdout[-3000:]))
    res = dict(dir=w, rc=p.returncode, out=p.stdout)
    logp = w / "log.tsv"
    res["log"] = f3.parse_log(logp.read_text()) if p.returncode == 0 and logp.exists() else None
    res["stage_sha256"] = None
    if p.returncode == 0:
        for ln in logp.read_text().splitlines():
            if ln.startswith("# stage_sha256="):
                res["stage_sha256"] = ln.split("=", 1)[1].strip()
    _RUNS[key] = res
    return res


def plain():
    return f5.recorded("plain")


def driven():
    return f5.recorded("driven")


# ---------------------------------------------------------------------------
# the decoder: written from the layout in the architecture (C05)
# ---------------------------------------------------------------------------

def read_dea1(path):
    raw = Path(path).read_bytes()
    assert len(raw) >= 24, "the applied-exchange file is shorter than its header"
    magic, version, width, c, ns, nw = struct.unpack_from("<6i", raw, 0)
    size = 24 + ns * (8 + 8 * c) + nw * (8 + 16 * c)
    dea = dict(magic=magic, version=version, width=width, c=c, n_steps=ns, n_windows=nw, size=len(raw),
               want_size=size, steps=[], windows=[])
    if len(raw) != size:
        return dea
    pos = 24
    for _ in range(ns):
        v = struct.unpack_from("<%dd" % (1 + c), raw, pos)
        dea["steps"].append((v[0], list(v[1:])))
        pos += 8 * (1 + c)
    for _ in range(nw):
        v = struct.unpack_from("<%dd" % (1 + 2 * c), raw, pos)
        dea["windows"].append((v[0], list(v[1:1 + c]), list(v[1 + c:])))
        pos += 8 * (1 + 2 * c)
    return dea


def dea_of(res):
    return read_dea1(res["dir"] / "swmm_exchange_applied.bin")


# ---------------------------------------------------------------------------
# the reference: the replay, the windows, the permutations, from the description
# ---------------------------------------------------------------------------

def windows_of(ends, interval=PI):
    """Record indices per print window: an end exactly on a print instant closes the window that instant ends."""
    out, last = [], None
    for i, t in enumerate(ends):
        g = f5.interval_of(t, interval)
        if out and g == last:
            out[-1].append(i)
        else:
            out.append([i])
            last = g
    return out


def order_of(perm, shift, vols):
    """src[i]: the record whose volume record i takes, in a window of len(vols) records, for one node."""
    m = len(vols)
    if perm == "circshift":
        return [(i - shift) % m for i in range(m)]
    if perm == "reverse":
        return [m - 1 - i for i in range(m)]
    into = [i for i in range(m) if vols[i] > 0.0]
    rest = [i for i in range(m) if not vols[i] > 0.0]
    return into + rest if perm == "frontload" else rest + into


def expected_exchange(run, perm=None, shift=0, interval=PI):
    """[(dt, [q per node])] per record after the order arm, and the list of the windows."""
    n, _, _, recs = f3.read_replay(run["replay"])
    ends = f5.end_times(run)
    wins = windows_of(ends, interval)
    q = [list(r[1]) for r in recs]
    if perm:
        for win in wins:
            for k in range(n):
                vols = [recs[i][1][k] * recs[i][0] for i in win]
                src = order_of(perm, shift, vols)
                for pos, i in enumerate(win):
                    j = win[src[pos]]
                    q[i][k] = recs[j][1][k] if recs[j][0] == recs[i][0] else vols[src[pos]] / recs[i][0]
    return [(recs[i][0], q[i]) for i in range(len(recs))], wins


def close(a, b, rel=REL, ab=1e-300):
    return a == b or abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))


def check_header(dea, n_nodes):
    bad = []
    if (dea["magic"], dea["version"], dea["width"]) != (MAGIC_DEA1, 1, 8):
        bad.append("header magic/version/width %s %s %s, expected %s 1 8" % (hex(dea["magic"]), dea["version"], dea["width"], hex(MAGIC_DEA1)))
    if dea["c"] != n_nodes:
        bad.append("header n_nodes %d, expected the %d coupling slots" % (dea["c"], n_nodes))
    if dea["size"] != dea["want_size"]:
        bad.append("file size %d, the header's counts give %d" % (dea["size"], dea["want_size"]))
    return bad


def check_applied(run, dea, perm=None, shift=0, nsub=1):
    """Findings where the per-step applied exchange is not the (permuted) recorded exchange in nsub equal steps."""
    exp, _ = expected_exchange(run, perm, shift)
    ends = f5.end_times(run)
    bad = check_header(dea, len(exp[0][1]))
    if bad:
        return bad
    if len(dea["steps"]) != nsub * len(exp):
        return ["%d step records, expected %d records x %d steps" % (len(dea["steps"]), len(exp), nsub)]
    n, _, _, recs = f3.read_replay(run["replay"])
    for i, (dt, q) in enumerate(exp):
        for s in range(nsub):
            t, got = dea["steps"][i * nsub + s]
            want_t = ends[i] if s == nsub - 1 else ends[i] - dt + (s + 1) * dt / nsub
            if not close(t, want_t, 1e-12, 1e-9):
                bad.append("record %d step %d ends at %.17g, expected %.17g" % (i, s, t, want_t))
            for k in range(n):
                if not close(got[k], q[k]):
                    bad.append("record %d step %d node %d applies %.17g, expected %.17g" % (i, s, k, got[k], q[k]))
    return bad[:20]


def check_exact_moves(run, dea, perm, shift):
    """(findings, hits): where the moved volume lands on a record of the same dt, the flow is handed over bit for bit.
    hits counts those records; an arm may have none (circshift -2 on dt 1, .5, .25, .25 moves every volume across dt)."""
    exp, wins = expected_exchange(run, perm, shift)
    n, _, _, recs = f3.read_replay(run["replay"])
    bad, hits = [], 0
    for win in wins:
        for k in range(n):
            vols = [recs[i][1][k] * recs[i][0] for i in win]
            src = order_of(perm, shift, vols)
            for pos, i in enumerate(win):
                j = win[src[pos]]
                if recs[j][0] == recs[i][0]:
                    hits += 1
                    if dea["steps"][i][1][k] != recs[j][1][k]:
                        bad.append("record %d node %d took record %d's flow with rounding" % (i, k, j))
    return bad[:10], hits


def check_windows(run, dea, nsub=1):
    """Findings where a window's directional volumes are not the recorded exchange's (the same under every arm)."""
    n, _, _, recs = f3.read_replay(run["replay"])
    ends = f5.end_times(run)
    wins = windows_of(ends)
    bad = []
    if len(dea["windows"]) != len(wins):
        return ["%d window records, expected %d print windows" % (len(dea["windows"]), len(wins))]
    for wi, win in enumerate(wins):
        w_end, into, surf = dea["windows"][wi]
        if not close(w_end, ends[win[-1]], 1e-12, 1e-9):
            bad.append("window %d closes at %.17g, expected %.17g" % (wi, w_end, ends[win[-1]]))
        for k in range(n):
            wi_v = sum(max(recs[i][1][k], 0.0) * recs[i][0] for i in win)
            ws_v = sum(max(-recs[i][1][k], 0.0) * recs[i][0] for i in win)
            if not close(into[k], wi_v, 1e-11, 1e-14):
                bad.append("window %d node %d into-sewer volume %.17g, recorded %.17g" % (wi, k, into[k], wi_v))
            if not close(surf[k], ws_v, 1e-11, 1e-14):
                bad.append("window %d node %d to-surface volume %.17g, recorded %.17g" % (wi, k, surf[k], ws_v))
            if into[k] < 0.0 or surf[k] < 0.0:
                bad.append("window %d node %d carries a negative directional volume" % (wi, k))
    return bad[:20]


def check_window_ends_match_node_volume(res, dea):
    w = res["dir"]
    vols = f5.decode_node_volume(w / "swmm_node_volume.bin", f5.read_sidecar(w / "swmm_node_volume.nodes"))
    bad = []
    if len(vols) != len(dea["windows"]):
        return ["%d node-volume records, %d applied-exchange windows" % (len(vols), len(dea["windows"]))]
    for i, (v, win) in enumerate(zip(vols, dea["windows"])):
        if not close(v["t"], win[0], 1e-12, 1e-9):
            bad.append("window %d ends at %.17g, the node-volume record at %.17g" % (i, win[0], v["t"]))
    return bad


def sha_of_stages(path):
    h = hashlib.sha256()
    for _, st in f3.read_stages(path):
        h.update(struct.pack("<%dd" % len(st), *st))
    return h.hexdigest()


def read_bytes(res, name):
    return (res["dir"] / name).read_bytes()


CAPTURES = ("o.out", "swmm_step_diag.bin", "swmm_node_volume.bin", "swmm_node_diag.nodes", "swmm_node_volume.nodes")


def same_files(a, b, names=CAPTURES):
    return [nm for nm in names if read_bytes(a, nm) != read_bytes(b, nm)]


def volume_file(res):
    """swmm_node_volume.bin as the previous landing's DNV1 wrote it: header without its magic, then per record the
    end time, the five volume columns and the three branch counts. M2 (DNV2, this landing) added six volume columns
    between the two groups; a DNV2 file is cut back to the shared ones."""
    raw = read_bytes(res, "swmm_node_volume.bin")
    magic, _, _, n = struct.unpack_from("<4i", raw, 0)
    cols = {0x444E5631: 5, 0x444E5632: 11}[magic]
    size = 8 + 8 * n * cols + 12 * n
    assert (len(raw) - 16) % size == 0, "the node-volume file ends inside a record"
    return raw[4:16], [raw[o:o + 8 + 40 * n] + raw[o + size - 12 * n:o + size] for o in range(16, len(raw), size)]


def log_records(res):
    """The driver log's records, without its '#' lines."""
    return [ln for ln in (res["dir"] / "log.tsv").read_text().splitlines() if not ln.startswith("#")]


def require_signal(run):
    """The fixture must carry what the checks need to bite: unequal dt in a window, both flow directions at a node,
    a partial last window, and volumes that differ from record to record."""
    exp, wins = expected_exchange(run)
    n = len(exp[0][1])
    assert len(wins) > 3
    assert any(len({exp[i][0] for i in win}) > 1 for win in wins), "no window mixes dt"
    assert len(wins[-1]) < len(wins[0]), "the last window is not partial"
    for k in range(n):
        assert any(len({exp[i][1][k] > 0.0 for i in win}) == 2 for win in wins), "node %d never changes sign inside a window" % k
        assert any(len({round(exp[i][1][k] * exp[i][0], 12) for i in win}) > 2 for win in wins)


# ---------------------------------------------------------------------------
# A and B: DEA1 under the recorded arm
# ---------------------------------------------------------------------------

def test_a_dea1_layout_and_window_ends():
    run = plain()
    res = drive(run, "rec")
    dea = dea_of(res)
    n = f3.read_replay(run["replay"])[0]
    assert check_header(dea, n) == []
    assert dea["n_steps"] == len(f3.read_replay(run["replay"])[3])
    assert check_window_ends_match_node_volume(res, dea) == []


def test_b_recorded_arm_applies_the_replay_and_books_its_volumes():
    for run in (plain(), driven()):
        dea = dea_of(drive(run, "rec"))
        assert check_applied(run, dea) == []
        assert check_windows(run, dea) == []


# ---------------------------------------------------------------------------
# C: the permutation arms
# ---------------------------------------------------------------------------

def perm_args(perm, shift):
    return ["--exchange-circshift", str(shift)] if perm == "circshift" else ["--exchange-" + perm]


def perm_tag(perm, shift):
    return "%s%d" % (perm, shift)


def test_c_each_permutation_arm_reorders_the_exchange_in_time_inside_each_window():
    require_signal(plain())
    for run in (plain(), driven()):
        for perm, shift in PERMS:
            dea = dea_of(drive(run, perm_tag(perm, shift), perm_args(perm, shift)))
            found = check_applied(run, dea, perm, shift)
            assert found == [], (perm, shift, found[:5])


def test_c_moved_flow_is_handed_over_bit_for_bit_where_dt_is_equal():
    run = plain()
    total = 0
    for perm, shift in PERMS:
        dea = dea_of(drive(run, perm_tag(perm, shift), perm_args(perm, shift)))
        bad, hits = check_exact_moves(run, dea, perm, shift)
        assert bad == [], (perm, shift)
        total += hits
    assert total > 0, "no moved volume landed on an equal-dt record under any arm; the bit-for-bit rule is not exercised"


def test_c_every_arm_keeps_each_windows_directional_volumes():
    for run in (plain(), driven()):
        for perm, shift in PERMS:
            res = drive(run, perm_tag(perm, shift), perm_args(perm, shift))
            dea = dea_of(res)
            assert check_windows(run, dea) == [], (perm, shift)
            assert check_window_ends_match_node_volume(res, dea) == [], (perm, shift)


def test_c_the_arms_do_reorder_something():
    run = plain()
    base = [q for _, q in dea_of(drive(run, "rec"))["steps"]]
    for perm, shift in PERMS:
        got = [q for _, q in dea_of(drive(run, perm_tag(perm, shift), perm_args(perm, shift)))["steps"]]
        assert got != base, "%s %d left the recorded exchange as it was" % (perm, shift)


def test_c_frontload_puts_into_sewer_volumes_first_and_backload_last():
    run = plain()
    ends = f5.end_times(run)
    wins = windows_of(ends)
    for perm in ("frontload", "backload"):
        dea = dea_of(drive(run, perm_tag(perm, 0), perm_args(perm, 0)))
        n = dea["c"]
        for win in wins:
            for k in range(n):
                signs = [dea["steps"][i][1][k] > 0.0 for i in win]
                assert signs == sorted(signs, reverse=(perm == "frontload")), (perm, win, k, signs)


def test_c_circshift_zero_is_the_recorded_series_byte_for_byte():
    run = plain()
    a, b = drive(run, "rec"), drive(run, "cs0", ["--exchange-circshift", "0"])
    assert same_files(a, b, CAPTURES + ("swmm_exchange_applied.bin",)) == []


def test_c_permutation_leaves_stages_record_count_dt_and_digest_where_they_were():
    run = driven()
    base = drive(run, "rec")
    for perm, shift in PERMS:
        res = drive(run, perm_tag(perm, shift), perm_args(perm, shift))
        assert [(r, dt, ns) for r, dt, ns in res["log"]["R"]] == [(r, dt, ns) for r, dt, ns in base["log"]["R"]]
        assert [t[:4] for t in res["log"]["T"]] == [t[:4] for t in base["log"]["T"]], (perm, shift)
        assert res["stage_sha256"] == base["stage_sha256"]
        assert res["log"]["meta"]["records"] == base["log"]["meta"]["records"]


def test_c_the_log_names_the_arm_it_ran():
    run = plain()
    assert drive(run, "rec")["log"]["meta"]["exchange_perm"] == "none"
    meta = drive(run, perm_tag("circshift", 3), perm_args("circshift", 3))["log"]["meta"]
    assert (meta["exchange_perm"], meta["exchange_shift"]) == ("circshift", "3")
    for perm in ("reverse", "frontload", "backload"):
        assert drive(run, perm_tag(perm, 0), perm_args(perm, 0))["log"]["meta"]["exchange_perm"] == perm


# ---------------------------------------------------------------------------
# D: --substeps N
# ---------------------------------------------------------------------------

def test_d_substeps_run_n_equal_steps_per_record_and_write_one_step_record_per_record():
    run = plain()
    nrec = len(f3.read_replay(run["replay"])[3])
    for nsub in (1, 2, 4, 8):
        res = drive(run, "sub%d" % nsub, ["--substeps", str(nsub)])
        dea = dea_of(res)
        assert check_applied(run, dea, nsub=nsub) == [], nsub
        assert check_windows(run, dea, nsub) == [], nsub
        assert res["log"]["meta"]["substeps"] == str(nsub)
        assert {x[2] for x in res["log"]["R"]} == {nsub}
        magic, steps = f5.decode_step_diag(res["dir"] / "swmm_step_diag.bin", f5.read_sidecar(res["dir"] / "swmm_node_diag.nodes"))
        assert len(steps) == nrec
        assert magic == (f5.MAGIC_DSP2 if nsub > 1 else f5.MAGIC_DSP1), (nsub, hex(magic))
        if nsub > 1:
            assert {s["nsub"] for s in steps} == {nsub}, nsub


def test_d_substeps_one_is_the_recorded_arm_and_four_is_the_substep4_arm_byte_for_byte():
    run = plain()
    rec, one = drive(run, "rec"), drive(run, "sub1", ["--substeps", "1"])
    assert same_files(rec, one, CAPTURES + ("swmm_exchange_applied.bin",)) == []
    four, arm4 = drive(run, "sub4", ["--substeps", "4"]), drive(run, "arm4", arm="substep4")
    assert same_files(four, arm4, CAPTURES + ("swmm_exchange_applied.bin",)) == []
    both = drive(run, "arm4n4", ["--substeps", "4"], arm="substep4")
    assert same_files(both, arm4, CAPTURES + ("swmm_exchange_applied.bin",)) == []


def test_d_substeps_change_the_engine_result_where_the_step_is_split():
    run = plain()
    assert read_bytes(drive(run, "rec"), "o.out") != read_bytes(drive(run, "sub8", ["--substeps", "8"]), "o.out"), \
        "splitting every record eightfold changed nothing in the engine's output"


def test_d_a_permutation_arm_composes_with_substeps():
    run = plain()
    res = drive(run, "rev4", ["--exchange-reverse", "--substeps", "4"])
    assert check_applied(run, dea_of(res), "reverse", 0, 4) == []
    assert check_windows(run, dea_of(res), 4) == []


# ---------------------------------------------------------------------------
# E: refusals and option reading
# ---------------------------------------------------------------------------

def test_e_refusals_end_with_a_non_zero_status_and_name_the_cause():
    run = plain()
    cases = [("nopi", ["--exchange-reverse"], "recorded", None, "print-interval"),
             ("twoarms", ["--exchange-reverse", "--exchange-frontload"], "recorded", PI, "at most one"),
             ("circrev", ["--exchange-circshift", "1", "--exchange-reverse"], "recorded", PI, "at most one"),
             ("sub0", ["--substeps", "0"], "recorded", PI, "1 or more"),
             ("subneg", ["--substeps", "-3"], "recorded", PI, "1 or more"),
             ("s4n2", ["--substeps", "2"], "substep4", PI, "substep4")]
    for tag, extra, arm, pi, word in cases:
        res = drive(run, "ref_" + tag, extra, arm=arm, print_interval=pi, expect_ok=False)
        assert res["rc"] != 0, "%s was accepted" % tag
        assert word in res["out"], (tag, res["out"][-300:])


def test_e_bare_order_flags_read_in_any_position_and_an_explicit_value_is_honoured():
    run = plain()
    # in front of another option
    first = drive(run, "bare_first", ["--exchange-reverse", "--substeps", "1"])
    assert read_bytes(first, "swmm_exchange_applied.bin") == read_bytes(drive(run, "rev1", ["--exchange-reverse", "--substeps", "1"]), "swmm_exchange_applied.bin")
    # explicit 1 is the bare flag
    one = drive(run, "rev_explicit1", ["--exchange-reverse", "1"])
    assert read_bytes(one, "swmm_exchange_applied.bin") == read_bytes(drive(run, "rev", ["--exchange-reverse"]), "swmm_exchange_applied.bin")
    # explicit 0 selects nothing
    zero = drive(run, "rev_explicit0", ["--exchange-reverse", "0"])
    assert same_files(zero, drive(run, "rec"), CAPTURES + ("swmm_exchange_applied.bin",)) == []
    assert zero["log"]["meta"]["exchange_perm"] == "none"
    # explicit 0 followed by a value-taking option, and an order arm after it
    mix = drive(run, "mix", ["--exchange-backload", "0", "--exchange-frontload"])
    assert mix["log"]["meta"]["exchange_perm"] == "frontload"


def test_e_zero_flag_needs_no_print_interval():
    run = plain()
    res = drive(run, "zero_nopi", ["--exchange-reverse", "0"], print_interval=None)
    assert res["rc"] == 0 and res["log"]["meta"]["exchange_perm"] == "none"


# ---------------------------------------------------------------------------
# F: the stage digest
# ---------------------------------------------------------------------------

def test_f_stage_digest_is_the_sha256_of_the_recorded_stages_and_does_not_depend_on_the_arm():
    run = driven()
    want = sha_of_stages(run["stage"])
    for tag, extra, arm in (("rec", [], "recorded"), ("sub4", [], "substep4"), ("rev", ["--exchange-reverse"], "recorded"),
                            ("cs1", ["--exchange-circshift", "1"], "recorded"), ("sub8", ["--substeps", "8"], "recorded")):
        assert drive(run, tag, extra, arm=arm)["stage_sha256"] == want, tag


def test_f_stage_digest_is_none_without_a_stage_file():
    assert drive(plain(), "rec")["stage_sha256"] == "none"


def test_f_control_one_changed_stage_value_changes_the_digest():
    run = driven()
    data = bytearray(Path(run["stage"]).read_bytes())
    pos = 16 + 16 + 8                      # header, first record's {t, dt}, then the second stage value
    val = struct.unpack_from("<d", data, pos)[0]
    struct.pack_into("<d", data, pos, val + 1e-6)
    bad_stage = run["dir"] / "outfall_stage_doctored.bin"
    bad_stage.write_bytes(bytes(data))
    doc = dict(run, stage=bad_stage)
    res = drive(doc, "doctored")
    assert res["stage_sha256"] != drive(run, "rec")["stage_sha256"]
    assert res["stage_sha256"] == sha_of_stages(bad_stage)


# ---------------------------------------------------------------------------
# G: neutrality against the landing before
# ---------------------------------------------------------------------------

def test_g_new_options_unset_leave_every_previous_output_as_it_was():
    for run, name in ((plain(), "plain"), (driven(), "driven")):
        for pi in (PI, None):
            for arm in ("recorded", "substep4"):
                tag = "neu_%s_%s_%s" % (name, arm, pi)
                new = drive(run, tag, arm=arm, print_interval=pi)
                old = drive(run, tag, arm=arm, print_interval=pi, prev=True)
                assert same_files(new, old, [c for c in CAPTURES if c != "swmm_node_volume.bin"]) == [], (name, arm, pi)
                assert volume_file(new) == volume_file(old), (name, arm, pi)
                assert f3.rpt_lines(new["dir"] / "o.rpt") == f3.rpt_lines(old["dir"] / "o.rpt"), (name, arm, pi)
                assert log_records(new) == log_records(old), (name, arm, pi)


def test_g_control_a_permutation_arm_is_not_neutral():
    run = plain()
    assert same_files(drive(run, "rev", ["--exchange-reverse"]), drive(run, "rec")) != [], "a reversed exchange left the engine's output unchanged"


# ---------------------------------------------------------------------------
# H: the existing arm-manifest test
# ---------------------------------------------------------------------------

def test_h_existing_arm_manifest_comparison_holds_on_the_new_log_header():
    require_build()
    f3.test_each_arm_changes_only_its_named_input()


# ---------------------------------------------------------------------------
# controls: each checker must report what it is meant to catch
# ---------------------------------------------------------------------------

def test_control_a_doctored_step_flow_is_reported():
    run = plain()
    dea = copy.deepcopy(dea_of(drive(run, "rec")))
    t, q = dea["steps"][5]
    k = next(i for i, v in enumerate(q) if v != 0.0)
    q[k] *= 1 + 1e-6
    assert check_applied(run, dea), "a flow off by one part in a million went unreported"


def test_control_a_doctored_window_volume_is_reported():
    run = plain()
    dea = copy.deepcopy(dea_of(drive(run, "rec")))
    w_end, into, surf = dea["windows"][3]
    into[0] *= 1 + 1e-6
    assert check_windows(run, dea), "a window volume off by one part in a million went unreported"
    dea = copy.deepcopy(dea_of(drive(run, "rec")))
    dea["windows"][3][2][0] *= 1 + 1e-6
    assert check_windows(run, dea)


def test_control_the_recorded_arm_held_to_another_arms_expectation_is_reported():
    run = plain()
    dea = dea_of(drive(run, "rec"))
    assert check_applied(run, dea, "reverse", 0), "the recorded arm passed as a reversed one"
    assert check_applied(run, dea, "circshift", 1), "the recorded arm passed as circshift 1"
    cs1 = dea_of(drive(run, perm_tag("circshift", 1), perm_args("circshift", 1)))
    assert check_applied(run, cs1, "circshift", 2), "circshift 1 passed as circshift 2"
    assert check_applied(run, cs1) , "circshift 1 passed as the recorded arm"


def test_control_a_wrong_layout_is_reported():
    run = plain()
    dea = copy.deepcopy(dea_of(drive(run, "rec")))
    dea["want_size"] += 8
    assert check_header(dea, dea["c"])
    dea = copy.deepcopy(dea_of(drive(run, "rec")))
    dea["magic"] = 0x44454132
    assert check_header(dea, dea["c"])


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
    print("PASS REVIEW-M5-M6-OPENLOOP" if not fails else "FAIL REVIEW-M5-M6-OPENLOOP")
    sys.exit(1 if fails else 0)
